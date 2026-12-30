"""Planning pipeline: cache -> LLM (one repair attempt) -> deterministic fallback."""
from __future__ import annotations

import json
import time

from pydantic import ValidationError

from ..common.schemas import Plan, PlanMetrics, PlanRequest, PlanResponse
from ..common.validation import (PlanError, check_matches_command, unknown_colors,
                                 validate_plan)
from .cache import PlanCache
from .config import Settings
from .fallback import fallback_plan
from .llm import LLMClient, LLMError
from .prompt import build_messages, output_schema


class Infeasible(Exception):
    pass


class Planner:
    def __init__(self, settings: Settings, llm: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.cache = PlanCache(settings.cache_size)

    async def plan(self, req: PlanRequest) -> PlanResponse:
        start = time.perf_counter()
        metrics = PlanMetrics()
        use_llm = req.planner == "auto" and self.settings.provider != "none"
        res = PlanResponse(request_id=req.request_id, status="ok", cache="bypass",
                           planner="llm" if use_llm else "fallback",
                           model=self.settings.model if use_llm else None, metrics=metrics)
        key = self.cache.key(req.command, req.scene, res.model or "fallback")

        if req.feedback:                     # the last plan failed: never reuse it
            self.cache.evict(key)
        else:
            res.plan, res.cache = self.cache.get(key, req.scene)
            if res.plan:
                try:
                    validate_plan(res.plan, req.scene)
                except PlanError:
                    self.cache.evict(key)
                    res.plan, res.cache = None, "stale"

        if res.plan is None:
            try:
                if use_llm:
                    try:
                        res.plan = await self._ask_llm(req, metrics)
                    except (LLMError, PlanError) as e:
                        res.planner, res.model, res.fallback_reason = "fallback", None, str(e)
                if res.plan is None:
                    res.plan = fallback_plan(req.command, req.scene)
                    validate_plan(res.plan, req.scene)
                # Plans made while the LLM was failing are not cached, so the LLM is
                # tried again next time.
                if not res.fallback_reason:
                    self.cache.put(key, res.plan, req.command, req.scene)
            except (Infeasible, PlanError) as e:
                res.status, res.plan, res.message = "infeasible", None, str(e)
        metrics.service_total_ms = (time.perf_counter() - start) * 1000
        return res

    async def _ask_llm(self, req: PlanRequest, metrics: PlanMetrics) -> Plan:
        messages = build_messages(req.command, req.scene, req.feedback)
        schema = output_schema(req.scene, req.command)
        error = "no valid plan"
        for _ in range(2):
            out = await self.llm.generate(messages, schema)
            metrics.llm_calls += 1
            metrics.model_inference_ms = (metrics.model_inference_ms or 0) + out.latency_ms
            metrics.prompt_tokens = out.prompt_tokens
            metrics.output_tokens = out.output_tokens
            metrics.tokens_per_second = out.tokens_per_second
            # Constrained decoding cannot name a missing cube, so check the wording too.
            if missing := unknown_colors(req.command, req.scene):
                raise Infeasible(f"There is no {' or '.join(sorted(missing))} cube in the scene")
            if not out.data.get("feasible", True):
                raise Infeasible(out.data.get("reason") or "The robot cannot do this")
            try:
                plan = Plan(goal=out.data.get("goal") or req.command,
                            actions=out.data.get("actions") or [])
                validate_plan(plan, req.scene)
                check_matches_command(plan, req.command, req.scene)
                return plan
            except ValidationError as e:
                error = "; ".join(x["msg"] for x in e.errors()[:3])
            except PlanError as e:
                error = str(e)
            messages += [{"role": "assistant", "content": json.dumps(out.data)},
                         {"role": "user", "content": f"That plan is invalid. {error}. "
                                                     "Return a corrected plan."}]
        raise PlanError(f"LLM plan rejected: {error}")
