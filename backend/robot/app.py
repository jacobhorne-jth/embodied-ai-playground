"""Robot controller service: owns the simulation and serves the dashboard."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from typing import Literal

import pybullet_data
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .inference_client import InferenceClient, InferenceUnavailable
from .orchestrator import Orchestrator, SimWorker

load_dotenv()
INFERENCE_URL = os.getenv("INFERENCE_URL", "http://127.0.0.1:8001")
INFERENCE_TIMEOUT_S = float(os.getenv("INFERENCE_TIMEOUT_S", "75"))
orch: Orchestrator


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    global orch
    worker = await asyncio.to_thread(SimWorker)
    orch = Orchestrator(worker, InferenceClient(INFERENCE_URL, INFERENCE_TIMEOUT_S))

    async def poll() -> None:
        while True:
            await orch.refresh_health()
            await asyncio.sleep(2)

    task = asyncio.create_task(poll())
    yield
    task.cancel()
    await asyncio.to_thread(worker.close)
    await orch.client.http.aclose()


app = FastAPI(title="Embodied AI Playground: robot controller", lifespan=lifespan)


class CommandBody(BaseModel):
    command: str = Field(min_length=1, max_length=500)
    planner: Literal["auto", "fallback"] = "auto"


class DelayBody(BaseModel):
    delay_ms: float = Field(ge=0, le=2000)


@app.post("/api/command")
async def command(body: CommandBody) -> dict:
    if not body.command.strip():
        raise HTTPException(422, "The instruction is empty")
    try:
        return {"request_id": orch.submit(body.command.strip(), body.planner)}
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/stop")
async def stop() -> dict:
    await orch.stop()
    return {"ok": True}


@app.post("/api/reset")
async def reset() -> dict:
    await orch.reset()
    return {"ok": True}


@app.post("/api/network-delay")
async def network_delay(body: DelayBody) -> dict:
    orch.client.delay_ms = body.delay_ms
    orch.touch()
    return {"delay_ms": body.delay_ms}


@app.delete("/api/cache")
async def clear_cache() -> dict:
    try:
        await orch.client.clear_cache()
    except InferenceUnavailable as e:
        raise HTTPException(503, str(e))
    await orch.refresh_health()
    return {"ok": True}


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "robot": orch.status, "inference": orch.health is not None}


@app.get("/api/scene")
async def scene() -> dict:
    return orch.worker.scene.model_dump()


@app.get("/api/state")
async def state() -> dict:
    return orch.state()


@app.get("/api/camera.jpg")
async def camera() -> Response:
    return Response(await orch.worker.camera(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.websocket("/ws")
async def live(ws: WebSocket) -> None:
    """Stream poses about 48 times a second, plus the run state whenever it changes."""
    await ws.accept()
    seen, last = -1, None

    async def listen() -> None:          # returns when the browser disconnects
        while True:
            await ws.receive_text()

    listener = asyncio.create_task(listen())
    try:
        while not listener.done():
            if orch.version != seen:
                seen = orch.version
                await ws.send_text(json.dumps(orch.state()))
            frame = orch.worker.frame
            if frame is not last:
                last = frame
                await ws.send_text(json.dumps({"type": "frame", **frame}))
            await asyncio.sleep(1 / 60)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        listener.cancel()
        with contextlib.suppress(BaseException):
            await listener


# The Panda meshes ship with PyBullet, so the browser draws the very same model.
app.mount("/assets/panda", StaticFiles(
    directory=Path(pybullet_data.getDataPath()) / "franka_panda" / "meshes"), name="panda")
dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
