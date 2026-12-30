"""Validation, fallback planner, cache and LLM pipeline. No physics, no model."""
import asyncio

import pytest

from backend.common.schemas import Plan, PlanRequest
from backend.common.validation import PlanError, check_matches_command, validate_plan
from backend.inference.cache import PlanCache, normalize
from backend.inference.config import Settings
from backend.inference.fallback import fallback_plan
from backend.inference.llm import LLMError, LLMResult
from backend.inference.planner import Planner

from conftest import make_scene


def plan_of(*actions) -> Plan:
    return Plan(goal="test", actions=list(actions))


PICK_RED = {"tool": "pick", "object_id": "red_cube"}
RED_LEFT = {"tool": "place_region", "object_id": "red_cube", "region": "left"}


# -- validation -------------------------------------------------------------
def test_valid_plan(scene):
    validate_plan(plan_of(PICK_RED, RED_LEFT), scene)


@pytest.mark.parametrize("actions, message", [
    ([{"tool": "pick", "object_id": "purple_cube"}], "does not exist"),
    ([RED_LEFT], "must be picked up first"),
    ([PICK_RED, {"tool": "pick", "object_id": "blue_cube"}], "already holds"),
    ([PICK_RED, {"tool": "place", "object_id": "red_cube", "x": 2.0, "y": 0}], "outside"),
    ([PICK_RED, {"tool": "place_relative", "object_id": "red_cube",
                 "reference_id": "red_cube", "relation": "left"}], "used twice"),
    ([PICK_RED, {"tool": "swap", "object_id": "red_cube", "other_id": "blue_cube"}], "still holds"),
])
def test_invalid_plans(scene, actions, message):
    with pytest.raises(PlanError, match=message):
        validate_plan(plan_of(*actions), scene)


def test_unknown_tool_is_rejected():
    with pytest.raises(ValueError):
        plan_of({"tool": "run_python", "code": "import os"})


def test_plan_must_use_named_cubes(scene):
    with pytest.raises(PlanError, match="blue_cube"):
        check_matches_command(plan_of(PICK_RED, RED_LEFT), "swap red and blue", scene)


# -- fallback planner -------------------------------------------------------
@pytest.mark.parametrize("command, tools, detail", [
    ("Move the red cube to the left.", ["pick", "place_region"], {"region": "left"}),
    ("Place the green cube next to the blue cube.", ["pick", "place_relative"],
     {"relation": "next_to", "reference_id": "blue_cube"}),
    ("Pick up the red cube and place it next to the blue cube.", ["pick", "place_relative"],
     {"object_id": "red_cube", "relation": "next_to"}),
    ("Put the red cube to the left of the blue cube", ["pick", "place_relative"],
     {"relation": "left"}),
    ("Move the yellow cube to the front.", ["pick", "place_region"], {"region": "front"}),
    ("Move the yellow cube in front of the red cube", ["pick", "place_relative"],
     {"relation": "front"}),
    ("Swap the red and blue cubes.", ["swap"], {"other_id": "blue_cube"}),
    ("Arrange the cubes in a row.", ["arrange_row"], {}),
    ("Arrange the cubes by color.", ["arrange_row"],
     {"object_ids": ["red_cube", "yellow_cube", "green_cube", "blue_cube"]}),
    ("Return all cubes to their original positions.", ["return_home"], {}),
    ("Stack the red cube on the blue cube.", ["pick", "place_relative"], {"relation": "on_top"}),
    ("Move the red cube to the left, then swap the blue and green cubes",
     ["pick", "place_region", "swap"], {}),
])
def test_fallback_commands(scene, command, tools, detail):
    plan = fallback_plan(command, scene)
    validate_plan(plan, scene)
    assert [a.tool for a in plan.actions] == tools
    last = plan.actions[-1].model_dump()
    assert {k: last[k] for k in detail} == detail


def test_fallback_rejects_missing_cube_and_nonsense(scene):
    with pytest.raises(PlanError, match="no purple cube"):
        fallback_plan("Pick up the purple cube", scene)
    with pytest.raises(PlanError, match="does not understand"):
        fallback_plan("Write me a poem", scene)


# -- cache ------------------------------------------------------------------
def test_equivalent_wording_shares_a_key():
    assert normalize("Please move the red cube to the left.") == normalize("move red to left")
    assert normalize("move red left") != normalize("move red right")


def test_symbolic_plan_survives_moves_but_positional_plan_goes_stale(scene):
    cache, moved = PlanCache(), make_scene(yellow=(0.6, 0.2))

    symbolic = "Move the red cube to the left"
    key = cache.key(symbolic, scene, "m")
    cache.put(key, plan_of(PICK_RED, RED_LEFT), symbolic, scene)
    assert cache.get(key, moved)[1] == "hit"

    # Same plan, but here "red" was chosen because of where it was.
    positional = "Move the rightmost cube to the left"
    key = cache.key(positional, scene, "m")
    cache.put(key, plan_of(PICK_RED, RED_LEFT), positional, scene)
    assert cache.get(key, scene)[1] == "hit"
    assert cache.get(key, moved)[1] == "stale"
    assert cache.get(key, moved)[1] == "miss"
    assert (cache.stats.hits, cache.stats.stale, cache.stats.misses) == (2, 1, 1)


def test_stacking_changes_the_key(scene):
    stacked = scene.model_copy(deep=True)
    stacked.get("red_cube").on_top_of = "blue_cube"
    assert PlanCache.key("x", scene, "m") != PlanCache.key("x", stacked, "m")


# -- LLM pipeline, with a scripted model ------------------------------------
class ScriptedLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    async def generate(self, messages, schema):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, "", 12.0)


def ask(planner, scene, command="Move the red cube to the left", **kw):
    return asyncio.run(planner.plan(PlanRequest(request_id="r1", command=command, scene=scene, **kw)))


def planner_with(*replies) -> Planner:
    return Planner(Settings(provider="ollama", model="m"), ScriptedLLM(*replies))


GOOD = {"feasible": True, "reason": "", "goal": "g", "actions": [PICK_RED, RED_LEFT]}
BAD = {**GOOD, "actions": [RED_LEFT]}


def test_llm_plan_then_cache_hit(scene):
    planner = planner_with(GOOD)
    first, second = ask(planner, scene), ask(planner, scene)
    assert (first.planner, first.cache, first.metrics.llm_calls) == ("llm", "miss", 1)
    assert (second.planner, second.cache, second.metrics.llm_calls) == ("llm", "hit", 0)
    assert second.metrics.model_inference_ms is None    # no model ran, so no number


def test_llm_repairs_an_invalid_plan(scene):
    planner = planner_with(BAD, GOOD)
    res = ask(planner, scene)
    assert (res.status, res.planner, res.metrics.llm_calls) == ("ok", "llm", 2)
    assert "must be picked up first" in planner.llm.calls[1][-1]["content"]


def test_llm_failure_falls_back_and_is_not_cached(scene):
    planner = planner_with(LLMError("model server unreachable"), GOOD)
    res = ask(planner, scene)
    assert (res.status, res.planner) == ("ok", "fallback")
    assert "unreachable" in res.fallback_reason
    assert ask(planner, scene).planner == "llm"


def test_missing_cube_is_infeasible(scene):
    res = ask(planner_with(GOOD), scene, "Move the purple cube to the left")
    assert res.status == "infeasible" and "purple" in res.message


def test_feedback_bypasses_the_cache(scene):
    planner = planner_with(GOOD, GOOD)
    ask(planner, scene)
    res = ask(planner, scene, feedback="The gripper missed red_cube")
    assert res.cache == "bypass" and res.metrics.llm_calls == 1
    assert "missed red_cube" in planner.llm.calls[1][-1]["content"]
