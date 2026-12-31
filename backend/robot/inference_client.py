"""HTTP client for the inference service, with timing and optional simulated delay."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Optional

import httpx
from pydantic import ValidationError

from ..common.schemas import Health, PlanRequest, PlanResponse


class InferenceUnavailable(RuntimeError):
    pass


@dataclass
class Timing:
    total_ms: float          # everything the controller waited for
    simulated_ms: float      # artificial delay, configured by the user
    request_ms: float        # real HTTP round trip, without the artificial delay


class InferenceClient:
    def __init__(self, base_url: str, timeout_s: float, transport=None) -> None:
        self.base_url = base_url
        self.delay_ms = 0.0
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout_s, transport=transport)

    async def plan(self, req: PlanRequest) -> tuple[PlanResponse, Timing]:
        start = time.perf_counter()
        half = self.delay_ms / 2000                    # half on the way out, half back
        try:
            await asyncio.sleep(half)
            slept = time.perf_counter() - start
            t = time.perf_counter()
            r = await self.http.post("/plan", json=req.model_dump(),
                                     headers={"X-Request-ID": req.request_id})
            request = time.perf_counter() - t
            r.raise_for_status()
            res = PlanResponse.model_validate(r.json())
            t = time.perf_counter()
            await asyncio.sleep(half)
            slept += time.perf_counter() - t
        except httpx.TimeoutException:
            raise InferenceUnavailable("The inference service timed out")
        except httpx.HTTPStatusError as e:
            raise InferenceUnavailable(f"The inference service returned HTTP {e.response.status_code}")
        except httpx.HTTPError:
            raise InferenceUnavailable(f"The inference service is unreachable at {self.base_url}")
        except (ValidationError, ValueError):
            raise InferenceUnavailable("The inference service sent an invalid response")
        if res.request_id != req.request_id:
            raise InferenceUnavailable("The response does not match this request")
        return res, Timing((time.perf_counter() - start) * 1000,
                           slept * 1000 if half else 0.0, request * 1000)

    async def health(self) -> Optional[Health]:
        try:
            r = await self.http.get("/health", timeout=4)
            r.raise_for_status()
            return Health.model_validate(r.json())
        except (httpx.HTTPError, ValidationError, ValueError):
            return None

    async def clear_cache(self) -> None:
        try:
            (await self.http.delete("/cache", timeout=3)).raise_for_status()
        except httpx.HTTPError:
            raise InferenceUnavailable("The inference service is unreachable")
