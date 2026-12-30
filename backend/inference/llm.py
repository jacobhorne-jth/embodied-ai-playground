"""Minimal LLM clients: native Ollama and any OpenAI-compatible endpoint."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from .config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    data: dict
    text: str
    latency_ms: float                       # wall-clock time of the model call
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self.http = httpx.AsyncClient(timeout=settings.timeout_s, headers=headers)

    async def generate(self, messages: list[dict], schema: dict) -> LLMResult:
        start = time.perf_counter()
        try:
            if self.s.provider == "ollama":
                result = await self._ollama(messages, schema)
            else:
                result = await self._openai(messages, schema)
        except httpx.TimeoutException:
            raise LLMError(f"model timed out after {self.s.timeout_s:.0f} s")
        except httpx.HTTPStatusError as e:
            raise LLMError(f"model server returned HTTP {e.response.status_code}")
        except httpx.HTTPError as e:
            raise LLMError(f"model server unreachable ({type(e).__name__})")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            raise LLMError("model returned malformed output")
        result.latency_ms = (time.perf_counter() - start) * 1000
        if not isinstance(result.data, dict):
            raise LLMError("model returned malformed output")
        return result

    async def _ollama(self, messages: list[dict], schema: dict) -> LLMResult:
        r = await self.http.post(f"{self.s.base_url}/api/chat", json={
            "model": self.s.model, "messages": messages, "format": schema, "stream": False,
            "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": 700, "num_ctx": 4096},
        })
        r.raise_for_status()
        body = r.json()
        text = body["message"]["content"]
        n, ns = body.get("eval_count"), body.get("eval_duration")
        return LLMResult(json.loads(text), text, 0, body.get("prompt_eval_count"), n,
                         n / ns * 1e9 if n and ns else None)

    async def _openai(self, messages: list[dict], schema: dict) -> LLMResult:
        r = await self.http.post(f"{self.s.base_url}/chat/completions", json={
            "model": self.s.model, "messages": messages, "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "robot_plan", "strict": True, "schema": schema}},
        })
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        return LLMResult(json.loads(text), text, 0, usage.get("prompt_tokens"),
                         usage.get("completion_tokens"))

    async def status(self) -> tuple[bool, str]:
        """Is the model available right now?"""
        if self.s.provider == "none":
            return False, "No LLM configured; using the fallback planner"
        try:
            if self.s.provider == "ollama":
                r = await self.http.get(f"{self.s.base_url}/api/tags", timeout=2)
                r.raise_for_status()
                names = {m["name"] for m in r.json().get("models", [])}
                if self.s.model in names or f"{self.s.model}:latest" in names:
                    return True, "Model available in Ollama"
                return False, f"Model not downloaded; run: ollama pull {self.s.model}"
            r = await self.http.get(f"{self.s.base_url}/models", timeout=4)
            r.raise_for_status()
            return True, "Endpoint reachable"
        except httpx.HTTPError:
            return False, f"{self.s.provider} is not reachable; using the fallback planner"
