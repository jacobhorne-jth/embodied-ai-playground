"""Plan validation. Used by both services: the inference service checks what the
LLM wrote, and the controller checks again because it must not trust the network."""
from __future__ import annotations

import re

from . import workspace as ws
from .schemas import Plan, Scene

COLOR_WORDS = {"red", "blue", "green", "yellow", "orange", "purple", "pink", "black",
               "white", "brown", "grey", "gray", "cyan", "magenta", "violet", "teal"}


class PlanError(ValueError):
    """The plan cannot be executed. The message is written for user and LLM alike."""


def mentioned_colors(command: str) -> set[str]:
    return set(re.findall(r"[a-z]+", command.lower())) & COLOR_WORDS


def unknown_colors(command: str, scene: Scene) -> set[str]:
    return mentioned_colors(command) - {o.color for o in scene.objects}


def plan_objects(plan: Plan) -> set[str]:
    out: set[str] = set()
    for a in plan.actions:
        for field in ("object_id", "reference_id", "other_id"):
            if value := getattr(a, field, None):
                out.add(value)
        out.update(getattr(a, "object_ids", []))
    return out


def validate_plan(plan: Plan, scene: Scene) -> None:
    """Walk through the plan symbolically, tracking what the gripper holds."""
    known, held = set(scene.ids), scene.held
    for n, a in enumerate(plan.actions, 1):
        def fail(why: str) -> None:
            raise PlanError(f"Action {n} ({a.tool}): {why}")

        ids = [getattr(a, f) for f in ("object_id", "reference_id", "other_id") if hasattr(a, f)]
        ids += getattr(a, "object_ids", [])
        for i in ids:
            if i not in known:
                fail(f"object '{i}' does not exist. Available: {', '.join(sorted(known))}")
        if len(ids) != len(set(ids)):
            fail("the same object is used twice")

        if a.tool == "pick":
            if held:
                fail(f"the gripper already holds {held}")
            held = a.object_id
        elif a.tool in ("place", "place_region", "place_relative"):
            if held != a.object_id:
                fail(f"{a.object_id} must be picked up first")
            held = None
        elif a.tool in ("swap", "arrange_row", "return_home"):
            if held:
                fail(f"the gripper still holds {held}")
        elif a.tool == "reset_environment":
            held = None

        if a.tool in ("place", "move_to") and not ws.in_bounds(a.x, a.y):
            fail(f"position ({a.x:.2f}, {a.y:.2f}) is outside the reachable table area")
        if a.tool == "move_to" and not ws.Z_RANGE[0] <= a.z <= ws.Z_RANGE[1]:
            fail(f"height {a.z:.2f} m is outside the safe range")


def check_matches_command(plan: Plan, command: str, scene: Scene) -> None:
    """Cheap sanity check on meaning: every cube the user named must appear."""
    named = {o.id for o in scene.objects if o.color in mentioned_colors(command)}
    if missing := named - plan_objects(plan):
        if not any(a.tool == "reset_environment" for a in plan.actions):
            raise PlanError(f"The plan ignores {', '.join(sorted(missing))}, "
                            "which the instruction mentions")
