"""LRU cache for validated plans.

Plans are symbolic ("put red left of blue"), and the controller computes coordinates
at execution time, so most plans stay correct after cubes have moved. An entry is
only tied to exact positions when the plan may depend on them:

* it contains raw coordinates (`place`, `move_to`), or
* the instruction picks objects by location ("the leftmost cube"), so the plan moves
  a cube the user never named.

Those entries are stale once any cube has moved more than about 2 cm.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Literal, Optional

from ..common.schemas import CacheStats, Plan, Scene
from ..common.validation import mentioned_colors, plan_objects

SPATIAL_WORDS = re.compile(
    r"\b(if|unless|whichever|\w+most|closest|nearest|farthest|furthest|between|other|current"
    r"|same|empty|not|already|except)\b")
FILLER = re.compile(r"\b(please|the|a|an|can|could|would|you|now|cubes?|blocks?)\b")
MOVE_TOLERANCE = 0.02


def normalize(command: str) -> str:
    text = FILLER.sub(" ", re.sub(r"[^a-z0-9.\- ]", " ", command.lower()))
    return " ".join(text.split()).strip(" .")


def geometry_dependent(plan: Plan, command: str, scene: Scene) -> bool:
    if any(a.tool in ("place", "move_to") for a in plan.actions):
        return True
    if SPATIAL_WORDS.search(command.lower()):
        return True
    named = {o.id for o in scene.objects if o.color in mentioned_colors(command)}
    used = plan_objects(plan)
    return not (used <= named or (not named and used == set(scene.ids)))


class PlanCache:
    def __init__(self, size: int = 128) -> None:
        self.size = size
        self.stats = CacheStats()
        self._data: OrderedDict[tuple, tuple[Plan, Optional[dict]]] = OrderedDict()

    @staticmethod
    def key(command: str, scene: Scene, model: str) -> tuple:
        """Same wording, same cubes, same stacking, same gripper content, same planner."""
        symbols = tuple(sorted((o.id, o.on_top_of or "") for o in scene.objects))
        return normalize(command), symbols, scene.held, model

    def get(self, key: tuple, scene: Scene) -> tuple[Optional[Plan], Literal["hit", "miss", "stale"]]:
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return None, "miss"
        plan, positions = entry
        if positions is not None and any(
                abs(a - b) > MOVE_TOLERANCE
                for o in scene.objects for a, b in zip(o.position, positions[o.id])):
            del self._data[key]
            self.stats.stale += 1
            self.stats.size = len(self._data)
            return None, "stale"
        self._data.move_to_end(key)
        self.stats.hits += 1
        return plan.model_copy(deep=True), "hit"

    def put(self, key: tuple, plan: Plan, command: str, scene: Scene) -> None:
        positions = ({o.id: o.position for o in scene.objects}
                     if geometry_dependent(plan, command, scene) else None)
        self._data[key] = (plan.model_copy(deep=True), positions)
        self._data.move_to_end(key)
        while len(self._data) > self.size:
            self._data.popitem(last=False)
        self.stats.size = len(self._data)

    def evict(self, key: tuple) -> None:
        self._data.pop(key, None)
        self.stats.size = len(self._data)

    def clear(self) -> None:
        self._data.clear()
        self.stats = CacheStats()
