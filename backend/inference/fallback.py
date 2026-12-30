"""Deterministic rule-based planner. Covers the documented commands with no model."""
from __future__ import annotations

import re
from typing import Optional

from ..common.schemas import Plan, Scene
from ..common.validation import PlanError, unknown_colors

REGION_WORDS = {"left": "left", "right": "right", "front": "front", "forward": "front",
                "back": "back", "rear": "back", "center": "center", "centre": "center",
                "middle": "center"}
COLOR_ORDER = ["red", "yellow", "green", "blue"]
HELP = ("The fallback planner does not understand this. Try moving a cube to a side, placing it "
        "next to or on another cube, swapping two cubes, making a row, or returning home.")


def _relation(text: str) -> Optional[str]:
    patterns = [("on_top", r"\b(on top of|onto|stack\w*|on the \w+( cube)?$|on \w+$|above)\b"),
                ("left", r"\bleft (side )?of\b"), ("right", r"\bright (side )?of\b"),
                ("front", r"\bin front of\b"), ("back", r"\bbehind\b|\bin back of\b"),
                ("next_to", r"\b(next to|beside|near|by|alongside|adjacent to)\b")]
    return next((name for name, rx in patterns if re.search(rx, text)), None)


def _step(text: str, scene: Scene) -> list[dict]:
    by_color = {o.color: o.id for o in scene.objects}
    cubes = [by_color[w] for w in re.findall(r"[a-z]+", text) if w in by_color]
    cubes = list(dict.fromkeys(cubes))                      # unique, in spoken order
    everything = bool(re.search(r"\b(all|every\w*|cubes|blocks|them)\b", text)) and not cubes

    if re.search(r"\breset\b", text):
        return [{"tool": "reset_environment"}]
    if re.search(r"\b(return|original|home|put back|initial|starting)\b", text):
        if cubes or everything:
            return [{"tool": "return_home", "object_ids": cubes or scene.ids}]
    if re.search(r"\b(swap|switch|exchange)\b", text) and len(cubes) == 2:
        return [{"tool": "swap", "object_id": cubes[0], "other_id": cubes[1]}]
    if re.search(r"\b(row|line|arrange|sort|order)\b", text):
        order = cubes if len(cubes) >= 2 else None
        if not order and re.search(r"\bcolou?r", text):
            order = [by_color[c] for c in COLOR_ORDER if c in by_color]
        if not order:       # keep the current left-to-right order: least movement
            order = [o.id for o in sorted(scene.objects, key=lambda o: o.position[1])]
        return [{"tool": "arrange_row", "object_ids": order}]
    if len(cubes) == 2 and (rel := _relation(text)):
        return [{"tool": "pick", "object_id": cubes[0]},
                {"tool": "place_relative", "object_id": cubes[0], "reference_id": cubes[1],
                 "relation": rel}]
    if len(cubes) == 1:
        region = next((REGION_WORDS[w] for w in re.findall(r"[a-z]+", text)
                       if w in REGION_WORDS), None)
        if region:
            return [{"tool": "pick", "object_id": cubes[0]},
                    {"tool": "place_region", "object_id": cubes[0], "region": region}]
        if re.search(r"\b(pick|grab|lift|grasp)\b", text):
            return [{"tool": "pick", "object_id": cubes[0]}]
    raise PlanError(HELP)


def fallback_plan(command: str, scene: Scene) -> Plan:
    text = re.sub(r"\s+", " ", command.lower()).strip(" .!?")
    if missing := unknown_colors(text, scene):
        raise PlanError(f"There is no {' or '.join(sorted(missing))} cube in the scene")
    # "pick up red and place it left of blue" is one step, so "it" keeps its subject.
    text = re.sub(r"\b(pick up|grab|take|lift) (the )?(\w+)( cube| block)? and "
                  r"(place|put|move|stack|set) it\b", r"place the \3 cube", text)
    actions: list[dict] = []
    for part in re.split(r"(?:,|;|\.)?\s*(?:\band then\b|\bthen\b)\s*|[;.]\s*", text):
        if part.strip(" ,"):
            actions += _step(part.strip(" ,"), scene)
    if not actions:
        raise PlanError(HELP)
    return Plan(goal=command.strip(), actions=actions)
