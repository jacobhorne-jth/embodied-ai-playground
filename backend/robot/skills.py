"""Execute plan actions on the robot and verify the outcome.

This is the bridge between symbolic actions and motion primitives. Everything here
runs in the simulation thread.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from ..common import workspace as ws
from ..common.schemas import Action, Plan, Scene
from ..common.validation import PlanError
from . import grounding as g
from .controller import ArmController, ExecutionError

TOLERANCE = 0.02      # metres


@dataclass
class Check:
    """A claim about the final scene, tested against real object coordinates."""
    label: str
    objects: set[str]
    test: Callable[[Scene], bool]


@dataclass
class SkillRunner:
    arm: ArmController
    on_substep: Callable[[str], None] = lambda text: None
    checks: list[Check] = field(default_factory=list)

    def scene(self) -> Scene:
        return self.arm.sim.scene()

    # -- execution ----------------------------------------------------------
    def run(self, a: Action) -> None:
        if a.tool == "pick":
            for m in g.clear_top(self.scene(), a.object_id):
                self._carry(m)
            self._pick(a.object_id)
        elif a.tool == "place":
            if not g.is_free(self.scene(), (a.x, a.y), {a.object_id}):
                raise PlanError(f"Position ({a.x:.2f}, {a.y:.2f}) is occupied")
            self._place(a.object_id, (a.x, a.y, ws.HALF))
            self._expect_at(a.object_id, (a.x, a.y, ws.HALF), f"at ({a.x:.2f}, {a.y:.2f})")
        elif a.tool == "place_region":
            self._place(a.object_id, g.region_target(self.scene(), a.object_id, a.region))
            self.checks.append(Check(
                f"{_n(a.object_id)} is in the {a.region} area", {a.object_id},
                lambda s: ws.in_region(*s.get(a.object_id).position[:2], a.region)))
        elif a.tool == "place_relative":
            target = g.relative_target(self.scene(), a.object_id, a.reference_id, a.relation)
            self._place(a.object_id, target)
            self.checks.append(Check(
                f"{_n(a.object_id)} is {_words(a.relation)} {_n(a.reference_id)}",
                {a.object_id, a.reference_id},
                lambda s: relation_holds(s, a.object_id, a.reference_id, a.relation)))
        elif a.tool == "swap":
            s = self.scene()
            before = {i: s.get(i).position[:2] for i in (a.object_id, a.other_id)}
            if any(s.get(i).on_top_of for i in before):
                raise PlanError("Cannot swap cubes while one is stacked on another")
            self._rearrange({a.object_id: before[a.other_id], a.other_id: before[a.object_id]},
                            "in the other cube's place")
        elif a.tool == "arrange_row":
            self._rearrange(g.row_targets(a.object_ids), "in its row position")
        elif a.tool == "return_home":
            self._rearrange({i: ws.HOMES[i] for i in a.object_ids}, "at its original position")
        elif a.tool == "move_to":
            self.on_substep("moving gripper")
            self.arm.move_to(a.x, a.y, a.z)
        elif a.tool == "reset_environment":
            self.arm.reset()
            self.checks.clear()

    def _pick(self, oid: str) -> None:
        self.on_substep(f"picking {_n(oid)}")
        self._forget(oid)
        self.arm.pick(oid)

    def _place(self, oid: str, target: tuple[float, float, float]) -> None:
        self.on_substep(f"placing {_n(oid)} at ({target[0]:.2f}, {target[1]:.2f})")
        self.arm.place(oid, target)

    def _carry(self, m: g.Move) -> None:
        self._pick(m.object_id)
        self._place(m.object_id, m.target)

    def _rearrange(self, targets: dict[str, g.XY], label: str) -> None:
        for m in g.rearrange(self.scene(), targets):
            self._carry(m)
        for oid, xy in targets.items():
            self._forget(oid)
            self._expect_at(oid, (*xy, ws.HALF), label)

    # -- verification -------------------------------------------------------
    def _forget(self, oid: str) -> None:
        """Moving a cube again cancels earlier claims about it."""
        self.checks = [c for c in self.checks if oid not in c.objects]

    def _expect_at(self, oid: str, target: tuple[float, float, float], label: str) -> None:
        self.checks.append(Check(f"{_n(oid)} is {label}", {oid},
                                 lambda s: math.dist(s.get(oid).position, target) < TOLERANCE))

    def verify(self, plan: Plan) -> list[dict]:
        self.arm.wait(0.15)                 # let the scene settle before measuring
        scene = self.scene()
        results = [{"label": c.label, "ok": c.test(scene)} for c in self.checks]
        if scene.held:
            results.append({"label": f"{_n(scene.held)} is held by the gripper",
                            "ok": self.arm.sim.finger_contacts(scene.held) == 2})
        if last := next((a for a in reversed(plan.actions) if a.tool == "move_to"), None):
            if plan.actions[-1] is last:
                d = math.dist(self.arm.sim.tcp(), (last.x, last.y, last.z))
                results.append({"label": "gripper is at the requested point", "ok": d < TOLERANCE})
        return results


def relation_holds(scene: Scene, oid: str, ref: str, relation: str) -> bool:
    a, b = scene.get(oid).position, scene.get(ref).position
    dx, dy, dz = (a[i] - b[i] for i in range(3))
    if relation == "on_top":
        return math.hypot(dx, dy) < ws.HALF and abs(dz - ws.CUBE) < 0.01
    if abs(dz) > 0.01 or math.hypot(dx, dy) > 0.17:
        return False
    if relation == "next_to":
        return True
    ux, uy = ws.DIRECTIONS[relation]
    along, across = dx * ux + dy * uy, abs(dx * uy) + abs(dy * ux)
    return along > ws.CUBE and across < ws.HALF


def _n(oid: str) -> str:
    return oid.replace("_", " ")


def _words(relation: str) -> str:
    return {"left": "left of", "right": "right of", "front": "in front of", "back": "behind",
            "next_to": "next to", "on_top": "on top of"}[relation]


__all__ = ["SkillRunner", "relation_holds", "ExecutionError", "PlanError"]
