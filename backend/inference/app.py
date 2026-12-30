"""AI inference service: natural language + scene in, validated plan out."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from ..common.schemas import CacheStats, Health, PlanRequest, PlanResponse
from .config import Settings
from .llm import LLMError
from .planner import Planner

log = logging.getLogger("uvicorn.error")
settings = Settings()
planner = Planner(settings)


async def warm_up() -> None:
    """Load the model into memory so the first command is not a cold start."""
    ready, detail = await planner.llm.status()
    if ready and settings.provider == "ollama":
        try:
            r = await planner.llm.generate([{"role": "user", "content": "Reply {}"}],
                                           {"type": "object"})
            detail = f"{settings.model} loaded in {r.latency_ms:.0f} ms"
        except LLMError as e:
            detail = f"warm-up failed: {e}"
    log.info("LLM: %s", detail)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(warm_up())
    yield
    task.cancel()
    await planner.llm.http.aclose()


app = FastAPI(title="Embodied AI Playground: inference service", lifespan=lifespan)


@app.post("/plan", response_model=PlanResponse)
async def plan(req: PlanRequest, response: Response) -> PlanResponse:
    result = await planner.plan(req)
    response.headers["X-Request-ID"] = req.request_id
    log.info("[%s] %s planner=%s cache=%s total=%.0fms", req.request_id, result.status,
             result.planner, result.cache, result.metrics.service_total_ms)
    return result


@app.get("/health", response_model=Health)
async def health() -> Health:
    ready, detail = await planner.llm.status()
    return Health(provider=settings.provider, llm_ready=ready, detail=detail,
                  model=settings.model if settings.provider != "none" else None,
                  cache=planner.cache.stats)


@app.delete("/cache", response_model=CacheStats)
async def clear_cache() -> CacheStats:
    planner.cache.clear()
    return planner.cache.stats
