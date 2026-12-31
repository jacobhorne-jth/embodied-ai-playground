"""Headless physics tests: real commands, real contacts, no teleporting."""
import asyncio
import math

import httpx
import numpy as np
import pytest

from backend.common import workspace as ws
from backend.inference import app as inference_app
from backend.inference.config import Settings
from backend.inference.planner import Planner
from backend.robot import grounding as g
from backend.robot.controller import ExecutionError
from backend.robot.inference_client import InferenceClient
from backend.robot.orchestrator import Orchestrator, SimWorker

from conftest import make_scene


@pytest.fixture(scope="module")
def shared_worker():
    worker = SimWorker(realtime=False)
    yield worker
    worker.close()


@pytest.fixture
def worker(shared_worker):
    shared_worker.arm.stop_event.clear()
    asyncio.run(shared_worker.run(shared_worker.arm.reset))
    return shared_worker


def orchestrator(worker, monkeypatch) -> Orchestrator:
    """Controller talking to the real inference app over in-process HTTP."""
    monkeypatch.setattr(inference_app, "planner", Planner(Settings(provider="none")))
    return Orchestrator(worker, InferenceClient(
        "http://inference", 5, transport=httpx.ASGITransport(app=inference_app.app)))


def do(worker, monkeypatch, *commands):
    async def main():
        orch = orchestrator(worker, monkeypatch)
        for c in commands:
            orch.submit(c)
            await orch.wait()
            assert orch.run["status"] == "succeeded", (c, orch.run["message"])
            assert orch.run["checks"] and all(x["ok"] for x in orch.run["checks"])
        return orch
    return asyncio.run(main())


def pos(worker, color):
    return worker.scene.get(f"{color}_cube").position


# -- geometry (no physics) --------------------------------------------------
def test_directions_follow_the_camera_view(scene):
    blue = scene.get("blue_cube").position
    left = g.relative_target(scene, "red_cube", "blue_cube", "left")
    front = g.relative_target(scene, "red_cube", "blue_cube", "front")
    assert left[1] < blue[1] and front[0] > blue[0]


def test_swap_uses_a_free_parking_spot(scene):
    red, blue = ws.HOMES["red_cube"], ws.HOMES["blue_cube"]
    moves = g.rearrange(scene, {"red_cube": blue, "blue_cube": red})
    assert len(moves) == 3 and sum("park" in m.note for m in moves) == 1


def test_rearrange_random_scenes_never_collide():
    rng = np.random.default_rng(0)
    for _ in range(100):
        pts: list = []
        while len(pts) < 4:
            c = (rng.uniform(*ws.X_RANGE), rng.uniform(*ws.Y_RANGE))
            if all(math.dist(c, q) >= ws.MIN_SEPARATION for q in pts):
                pts.append(c)
        scene = make_scene(**dict(zip(["red", "blue", "green", "yellow"], pts)))
        for m in g.rearrange(scene, dict(ws.HOMES)):
            assert g.is_free(scene, m.target[:2], {m.object_id})
            scene.get(m.object_id).position = m.target
        for o in scene.objects:
            assert math.dist(o.position[:2], o.home) < 0.01


# -- commands end to end ----------------------------------------------------
def test_move_left_and_front(worker, monkeypatch):
    do(worker, monkeypatch, "Move the red cube to the left.", "Move the yellow cube to the front.")
    assert pos(worker, "red")[1] < -0.17
    assert pos(worker, "yellow")[0] > 0.58


def test_place_next_to(worker, monkeypatch):
    do(worker, monkeypatch, "Place the green cube next to the blue cube.")
    assert math.dist(pos(worker, "green"), pos(worker, "blue")) < 0.1


def test_swap(worker, monkeypatch):
    red, blue = pos(worker, "red"), pos(worker, "blue")
    do(worker, monkeypatch, "Swap the red and blue cubes.")
    assert math.dist(pos(worker, "red"), blue) < 0.02
    assert math.dist(pos(worker, "blue"), red) < 0.02


def test_row_then_return_home(worker, monkeypatch):
    do(worker, monkeypatch, "Arrange the cubes in a row.")
    assert np.ptp([o.position[0] for o in worker.scene.objects]) < 0.02
    do(worker, monkeypatch, "Return all cubes to their original positions.")
    for o in worker.scene.objects:
        assert math.dist(o.position[:2], o.home) < 0.02


def test_stack_then_move_the_lower_cube(worker, monkeypatch):
    do(worker, monkeypatch, "Stack the red cube on the blue cube.")
    assert worker.scene.get("red_cube").on_top_of == "blue_cube"
    do(worker, monkeypatch, "Move the blue cube to the right.")   # must unstack red first
    assert pos(worker, "blue")[1] > 0.17 and pos(worker, "red")[2] < 0.03


def test_multi_step(worker, monkeypatch):
    do(worker, monkeypatch,
       "Move the red cube to the right, then place the green cube behind the red cube")
    assert pos(worker, "green")[0] < pos(worker, "red")[0]


# -- failures ---------------------------------------------------------------
def test_grasp_depends_on_friction(worker):
    """Guards against a hidden attachment: without friction the cube must slip."""
    sim, cube = worker.sim, worker.sim.cubes["red_cube"]
    fingers = [(worker.sim.robot, 9), (worker.sim.robot, 10)]

    def slippery():
        for body, link in [(cube, -1), *fingers]:
            sim.c.changeDynamics(body, link, lateralFriction=0)
        try:
            worker.arm.pick("red_cube")
        finally:
            sim.c.changeDynamics(cube, -1, lateralFriction=1.0)
            for body, link in fingers:
                sim.c.changeDynamics(body, link, lateralFriction=1.5)

    with pytest.raises(ExecutionError, match="lost or missed"):
        asyncio.run(worker.run(slippery))


def _flaky_pick(worker, monkeypatch, failures):
    real, calls = worker.arm.pick, []

    def pick(name):
        calls.append(name)
        if len(calls) <= failures:
            raise ExecutionError(f"The gripper lost or missed {name}")
        real(name)
    monkeypatch.setattr(worker.arm, "pick", pick)
    return calls


def test_failure_triggers_one_replan(worker, monkeypatch):
    _flaky_pick(worker, monkeypatch, 1)
    orch = do(worker, monkeypatch, "Move the red cube to the left")
    assert orch.run["attempt"] == 2 and orch.run["source"]["cache"] == "bypass"


def test_gives_up_after_one_replan(worker, monkeypatch):
    calls = _flaky_pick(worker, monkeypatch, 99)

    async def main():
        orch = orchestrator(worker, monkeypatch)
        orch.submit("Move the red cube to the left")
        await orch.wait()
        return orch.run
    run = asyncio.run(main())
    assert run["status"] == "failed" and len(calls) == 2


def test_missing_object_and_offline_service(worker, monkeypatch):
    async def main():
        orch = orchestrator(worker, monkeypatch)
        orch.submit("Pick up the purple cube")
        await orch.wait()
        assert orch.run["status"] == "failed" and "no purple cube" in orch.run["message"]

        orch.client = InferenceClient("http://127.0.0.1:9", 2)
        orch.submit("Move the red cube to the left")
        await orch.wait()
        assert orch.run["status"] == "failed" and "unreachable" in orch.run["message"]
    asyncio.run(main())


def test_stop_mid_carry_then_continue(worker, monkeypatch):
    async def main():
        orch = orchestrator(worker, monkeypatch)
        orch.submit("Move the red cube to the right")
        while worker.scene.held is None:
            await asyncio.sleep(0.001)
        await orch.stop()
        assert orch.run["status"] == "stopped" and worker.scene.held == "red_cube"
        orch.submit("Move the blue cube to the left")      # puts red down first
        await orch.wait()
        assert orch.run["status"] == "succeeded", orch.run["message"]
    asyncio.run(main())
    assert worker.scene.held is None and pos(worker, "red")[2] < 0.03


def test_simulated_delay_is_reported_separately(worker, monkeypatch):
    async def main():
        orch = orchestrator(worker, monkeypatch)
        orch.client.delay_ms = 200
        orch.submit("Pick up the red cube")
        await orch.wait()
        return orch.run["metrics"]
    m = asyncio.run(main())
    assert m["simulated_delay_ms"] >= 200 and m["request_ms"] < 200
    assert m["planning_ms"] >= m["simulated_delay_ms"] + m["request_ms"] - 5
