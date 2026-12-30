"""Turn symbolic skills into coordinates using the current scene.

Pure functions with no physics, so they are quick to test. This runs just before
each action, so plans (including cached ones) always use fresh positions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from ..common import workspace as ws
from ..common.schemas import Scene
from ..common.validation import PlanError

XY = tuple[float, float]


@dataclass
class Move:
    """One pick-and-place: carry `object_id` to `target` (cube centre)."""
    object_id: str
    target: tuple[float, float, float]
    note: str = ""


def _xy(scene: Scene, oid: str) -> XY:
    return scene.get(oid).position[:2]


def is_free(scene: Scene, spot: XY, ignore: Iterable[str] = ()) -> bool:
    return all(math.dist(o.position[:2], spot) >= ws.MIN_SEPARATION
               for o in scene.objects if o.id not in ignore)


def nearest_free(scene: Scene, spot: XY, ignore: Iterable[str] = (),
                 allowed: Callable[[float, float], bool] = lambda x, y: True,
                 avoid: Iterable[XY] = ()) -> XY:
    """Closest unoccupied table position to `spot`, searched on a 2 cm grid."""
    ignore, avoid = set(ignore), list(avoid)
    xs = [ws.X_RANGE[0] + 0.02 * i for i in range(int((ws.X_RANGE[1] - ws.X_RANGE[0]) / 0.02) + 1)]
    ys = [ws.Y_RANGE[0] + 0.02 * i for i in range(int((ws.Y_RANGE[1] - ws.Y_RANGE[0]) / 0.02) + 1)]
    grid = [spot] + sorted(((x, y) for x in xs for y in ys), key=lambda c: math.dist(c, spot))
    for c in grid:
        if (ws.in_bounds(*c) and allowed(*c) and is_free(scene, c, ignore)
                and all(math.dist(c, a) >= ws.MIN_SEPARATION for a in avoid)):
            return c
    raise PlanError("There is no free space left at the requested position")


def object_above(scene: Scene, oid: str) -> Optional[str]:
    return next((o.id for o in scene.objects if o.on_top_of == oid), None)


def clear_top(scene: Scene, oid: str, avoid: Iterable[XY] = ()) -> list[Move]:
    """Moves that unstack everything resting on `oid`, topmost first."""
    moves: list[Move] = []
    scene = scene.model_copy(deep=True)
    while top := object_above(scene, oid):
        while higher := object_above(scene, top):
            top = higher
        x, y = nearest_free(scene, _xy(scene, top), avoid=avoid)
        moves.append(Move(top, (x, y, ws.HALF), f"clear {oid}"))
        _apply(scene, moves[-1])
    return moves


def _apply(scene: Scene, move: Move) -> None:
    obj = scene.get(move.object_id)
    obj.position, obj.on_top_of = move.target, None


def region_target(scene: Scene, oid: str, region: str) -> tuple[float, float, float]:
    """'To the left' changes only the left/right coordinate and keeps the other."""
    x, y = _xy(scene, oid)
    x = min(max(x, ws.X_RANGE[0]), ws.X_RANGE[1])
    y = min(max(y, ws.Y_RANGE[0]), ws.Y_RANGE[1])
    want = {"left": (x, -0.25), "right": (x, 0.25), "front": (0.63, y),
            "back": (0.35, y), "center": ws.CENTER}[region]
    spot = nearest_free(scene, want, {oid}, lambda a, b: ws.in_region(a, b, region))
    return (*spot, ws.HALF)


def relative_target(scene: Scene, oid: str, ref: str, relation: str) -> tuple[float, float, float]:
    r = scene.get(ref)
    if relation == "on_top":
        above = object_above(scene, ref)
        if above and above != oid:
            raise PlanError(f"{above} is already on top of {ref}")
        return (r.position[0], r.position[1], r.position[2] + ws.CUBE)

    names = ["left", "right", "front", "back"] if relation == "next_to" else [relation]
    here = _xy(scene, oid)
    for distance in (ws.SPACING, 0.11, 0.14):
        spots = [(r.position[0] + ws.DIRECTIONS[n][0] * distance,
                  r.position[1] + ws.DIRECTIONS[n][1] * distance) for n in names]
        spots = [s for s in spots if ws.in_bounds(*s) and is_free(scene, s, {oid})]
        if spots:
            return (*min(spots, key=lambda s: math.dist(s, here)), ws.HALF)
    raise PlanError(f"There is no free, reachable space {relation.replace('_', ' ')} "
                    f"relative to {ref}")


def rearrange(scene: Scene, targets: dict[str, XY]) -> list[Move]:
    """Order moves so every object reaches its target without collisions.

    Move anything whose destination is free. If everything is blocked (as in a
    swap), park one blocker at a free spot and carry on.
    """
    scene = scene.model_copy(deep=True)
    moves: list[Move] = []

    def do(move: Move) -> None:
        moves.append(move)
        _apply(scene, move)

    def done(oid: str) -> bool:
        o = scene.get(oid)
        return o.on_top_of is None and math.dist(o.position[:2], targets[oid]) < 0.008

    for oid in targets:
        for m in clear_top(scene, oid, targets.values()):
            do(m)
    for _ in range(4 * len(scene.objects)):
        todo = [oid for oid in targets if not done(oid)]
        if not todo:
            return moves
        ready = [oid for oid in todo if is_free(scene, targets[oid], {oid})]
        if ready:
            do(Move(ready[0], (*targets[ready[0]], ws.HALF)))
            continue
        blocker = next(o.id for o in scene.objects if o.id != todo[0]
                       and math.dist(o.position[:2], targets[todo[0]]) < ws.MIN_SEPARATION)
        spot = nearest_free(scene, _xy(scene, blocker), {blocker}, avoid=targets.values())
        do(Move(blocker, (*spot, ws.HALF), "park temporarily"))
    raise PlanError("Could not find an order of moves for this arrangement")


def row_targets(object_ids: list[str]) -> dict[str, XY]:
    step, n = 0.10, len(object_ids)
    return {oid: (ws.CENTER[0], (i - (n - 1) / 2) * step) for i, oid in enumerate(object_ids)}
