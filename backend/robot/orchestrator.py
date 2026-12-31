"""Runs one instruction end to end: plan, validate, execute, verify, replan once."""
from __future__ import annotations

import asyncio
import queue
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from typing import Any, Callable, Optional

import numpy as np

from ..common.schemas import Health, PlanRequest, Scene
from ..common.validation import PlanError, validate_plan
from .controller import ArmController, ExecutionError, Stopped
from .inference_client import InferenceClient, InferenceUnavailable
from .simulation import Simulation
from .skills import SkillRunner


class SimWorker:
    """Owns PyBullet in one thread. Other threads submit jobs and read snapshots."""

    def __init__(self, realtime: bool = True) -> None:
        self.realtime = realtime
        self.jobs: queue.Queue[tuple[Callable, Future]] = queue.Queue()
        self.frame: dict = {}
        self.scene: Optional[Scene] = None
        self._camera: list[Future] = []
        self._alive, self._ready = True, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="simulation")
        self.thread.start()
        if not self._ready.wait(30):
            raise RuntimeError("The simulation did not start")

    def _loop(self) -> None:
        self.sim = Simulation(realtime=self.realtime)
        self.arm = ArmController(self.sim)
        self.sim.on_step = self._publish
        self._snapshot()
        self._ready.set()
        while self._alive:
            try:
                fn, future = self.jobs.get_nowait()
            except queue.Empty:
                if self.realtime:
                    self.sim.step()         # keep physics running while idle
                else:
                    time.sleep(0.001)
                continue
            try:
                future.set_result(fn())
            except BaseException as e:      # delivered to whoever awaits the job
                future.set_exception(e)
            self._snapshot()
        self.arm.close()
        self.sim.close()

    def _publish(self) -> None:
        if self.sim.steps % 5 == 0:         # 240 Hz physics, 48 Hz to the browser
            self._snapshot()
        while self._camera:
            self._camera.pop().set_result(self.sim.camera_jpeg())

    def _snapshot(self) -> None:
        self.scene = self.sim.scene()
        self.frame = self.sim.frame()

    async def run(self, fn: Callable[[], Any]) -> Any:
        future: Future = Future()
        self.jobs.put((fn, future))
        return await asyncio.wrap_future(future)

    async def camera(self) -> bytes:
        future: Future = Future()
        self._camera.append(future)
        return await asyncio.wait_for(asyncio.wrap_future(future), 3)

    def close(self) -> None:
        self._alive = False
        self.arm.stop_event.set()
        self.thread.join(5)


BUSY = ("planning", "executing", "verifying", "resetting")


class Orchestrator:
    def __init__(self, worker: SimWorker, client: InferenceClient) -> None:
        self.worker, self.client = worker, client
        self.status = "idle"
        self.run: Optional[dict] = None
        self.health: Optional[Health] = None
        self.log: deque[dict] = deque(maxlen=60)
        self.history: deque[dict] = deque(maxlen=8)
        self.version = 0
        self._task: Optional[asyncio.Task] = None
        self._log_id = 0
        self.say("info", "Robot controller ready")

    # -- state for the dashboard -------------------------------------------
    def touch(self) -> None:
        self.version += 1

    def say(self, level: str, text: str) -> None:
        self._log_id += 1
        self.log.append({"id": self._log_id, "time": time.strftime("%H:%M:%S"),
                         "level": level, "text": text})
        self.touch()

    def state(self) -> dict:
        return {"type": "state", "status": self.status, "run": self.run,
                "log": list(self.log), "history": list(self.history),
                "delay_ms": self.client.delay_ms, "inference_url": self.client.base_url,
                "health": self.health.model_dump() if self.health else None}

    async def refresh_health(self) -> None:
        health = await self.client.health()
        if health != self.health:
            if (health is None) != (self.health is None):
                self.say("info" if health else "error",
                         "Inference service connected" if health else "Inference service offline")
            self.health = health
            self.touch()

    # -- commands -----------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def submit(self, command: str, planner: str = "auto") -> str:
        if self.busy:
            raise RuntimeError("The robot is busy")
        request_id = uuid.uuid4().hex[:8]
        self.worker.arm.stop_event.clear()
        self._task = asyncio.create_task(self._execute(request_id, command, planner))
        return request_id

    async def stop(self) -> None:
        if self.busy:
            self.worker.arm.stop_event.set()
            if self.status == "planning":
                self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def reset(self) -> None:
        await self.stop()
        self.worker.arm.stop_event.clear()
        await self.worker.run(self.worker.arm.reset)
        self.status, self.run = "idle", None
        self.say("info", "Environment reset")

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _execute(self, request_id: str, command: str, planner: str) -> None:
        self.status = "planning"
        self.run = run = {"id": request_id, "command": command, "status": "planning",
                          "attempt": 1, "goal": "", "actions": [], "checks": [], "message": "",
                          "source": None, "metrics": {}}
        self.say("command", command)
        try:
            await self._attempts(run, planner)
        except (Stopped, asyncio.CancelledError):
            self._finish("stopped", "Stopped by user")
        except (InferenceUnavailable, PlanError) as e:
            self._finish("failed", str(e))
        except Exception as e:                      # keep the service alive and say why
            self._finish("failed", f"Unexpected error: {type(e).__name__}: {e}")
        self.history.append({"id": run["id"], "command": command, "status": run["status"],
                             "source": run["source"], **run["metrics"]})
        self.touch()

    async def _attempts(self, run: dict, planner: str) -> None:
        arm = self.worker.arm
        if self.worker.scene.held:
            self.say("info", "Putting down the cube left in the gripper")
            await self.worker.run(arm.recover)
        else:
            await self.worker.run(arm.sync)

        feedback: Optional[str] = None
        for attempt in (1, 2):                      # at most one replanning attempt
            run["attempt"] = attempt
            plan = await self._plan(run, planner, feedback)
            feedback = await self._run_plan(run, plan)
            if feedback is None:
                self._finish("succeeded", "Verified against simulator coordinates")
                return
            if attempt == 1:
                self.say("warn", f"{feedback}. Replanning once")
                if self.worker.scene.held:
                    await self.worker.run(arm.recover)
        self._finish("failed", feedback)

    async def _plan(self, run: dict, planner: str, feedback: Optional[str]):
        self._phase(run, "planning")
        scene = self.worker.scene
        res, timing = await self.client.plan(PlanRequest(
            request_id=run["id"], command=run["command"], scene=scene, planner=planner,
            feedback=feedback))
        m, old = res.metrics, run["metrics"]
        run["source"] = {"planner": res.planner, "cache": res.cache, "model": res.model,
                         "fallback_reason": res.fallback_reason}
        run["metrics"] = {
            "model_inference_ms": m.model_inference_ms,
            "service_total_ms": m.service_total_ms,
            "request_ms": timing.request_ms,
            "simulated_delay_ms": timing.simulated_ms,
            # Planning adds up over a replan so the totals stay truthful.
            "planning_ms": old.get("planning_ms", 0) + timing.total_ms,
            "output_tokens": m.output_tokens, "tokens_per_second": m.tokens_per_second,
            "execution_ms": old.get("execution_ms"), "ik_ms": old.get("ik_ms"),
        }
        if res.fallback_reason:
            self.say("warn", f"Fallback planner used: {res.fallback_reason}")
        if res.status != "ok" or res.plan is None:
            raise PlanError(res.message or "No plan was produced")
        # Never trust the network: validate again against the scene as it is now.
        validate_plan(res.plan, self.worker.scene)
        run["goal"] = res.plan.goal
        run["actions"] = [{**a.model_dump(), "status": "pending"} for a in res.plan.actions]
        who = res.model if res.planner == "llm" else "fallback planner"
        self.say("info", f"Plan from {who}{' (cached)' if res.cache == 'hit' else ''}: "
                         f"{len(res.plan.actions)} actions in {timing.total_ms:.0f} ms")
        return res.plan

    async def _run_plan(self, run: dict, plan) -> Optional[str]:
        """Execute and verify. Returns None on success, otherwise what went wrong."""
        self._phase(run, "executing")
        arm = self.worker.arm
        arm.ik_ms.clear()
        start = time.perf_counter()

        def substep(text: str) -> None:             # called from the simulation thread
            run["substep"] = text
            self.touch()

        skills = SkillRunner(arm, substep)
        problem: Optional[str] = None
        try:
            for action, view in zip(plan.actions, run["actions"]):
                view["status"] = "running"
                self.touch()
                try:
                    await self.worker.run(lambda a=action: skills.run(a))
                except (ExecutionError, PlanError) as e:
                    view["status"], problem = "failed", str(e)
                    return problem
                except Stopped:
                    view["status"] = "stopped"
                    raise
                view["status"] = "done"
                self.touch()
            self._phase(run, "verifying")
            run["checks"] = await self.worker.run(lambda: skills.verify(plan))
            bad = [c["label"] for c in run["checks"] if not c["ok"]]
            if bad:
                return f"Verification failed: expected that {'; '.join(bad)}"
            if not self.worker.scene.held and plan.actions[-1].tool != "move_to":
                await self.worker.run(arm.go_home)
            return None
        finally:
            run["substep"] = None
            run["metrics"]["execution_ms"] = ((run["metrics"].get("execution_ms") or 0)
                                              + (time.perf_counter() - start) * 1000)
            if arm.ik_ms:
                run["metrics"]["ik_ms"] = float(np.mean(arm.ik_ms))
            self.touch()

    def _phase(self, run: dict, status: str) -> None:
        self.status = run["status"] = status
        self.touch()

    def _finish(self, status: str, message: str) -> None:
        self.run["status"], self.run["message"] = status, message
        self.status = "idle"
        self.say({"succeeded": "success", "stopped": "warn"}.get(status, "error"),
                 {"succeeded": "Task complete. "}.get(status, "") + message)
