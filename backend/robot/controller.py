"""Conventional robot control: inverse kinematics, smooth trajectories, grasping."""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils.bullet_client import BulletClient

from ..common import workspace as ws
from .grounding import nearest_free
from .simulation import ARM, DT, HOME_Q, TCP, Simulation

HOVER = 0.20                    # travel height of the fingertips (m)
OPEN, RELEASE = 0.04, 0.034     # finger travel; release stays narrow near neighbours
FAST, SLOW = 0.75, 0.25         # peak speeds (m/s)
# Joint limits, ranges and rest pose let the solver choose a natural elbow posture.
LOWER = [-2.9, -1.76, -2.9, -3.07, -2.9, 0.0, -2.9]
UPPER = [2.9, 1.76, 2.9, -0.07, 2.9, 3.75, 2.9]


class ExecutionError(RuntimeError):
    """A motion or grasp did not achieve its physical goal."""


class Stopped(RuntimeError):
    """The user pressed stop."""


class ArmController:
    def __init__(self, sim: Simulation) -> None:
        self.sim = sim
        self.stop_event = threading.Event()
        self.ik_ms: list[float] = []
        # A second, physics-free copy of the arm used purely for kinematics, so
        # solving IK never disturbs the simulated robot.
        self.k = BulletClient(p.DIRECT)
        self.k.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.model = self.k.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        self.q = list(HOME_Q)
        self.pos, self.yaw = sim.tcp(), 0.0

    # -- kinematics ---------------------------------------------------------
    def solve_ik(self, pos: np.ndarray, yaw: float) -> list[float]:
        """Joint angles that put the fingertips at `pos`, pointing straight down.

        Damped least squares, seeded with the previous solution: neighbouring path
        points then get neighbouring joint angles and the arm never jumps.
        """
        start = time.perf_counter()
        orn = p.getQuaternionFromEuler([math.pi, 0, yaw])
        q = self.q
        for _ in range(8):
            for j in ARM:
                self.k.resetJointState(self.model, j, q[j])
            q = list(self.k.calculateInverseKinematics(
                self.model, TCP, pos.tolist(), orn, lowerLimits=LOWER, upperLimits=UPPER,
                jointRanges=[u - l for l, u in zip(LOWER, UPPER)], restPoses=HOME_Q,
                maxNumIterations=20, residualThreshold=1e-5)[:7])
            for j in ARM:
                self.k.resetJointState(self.model, j, q[j])
            reached = self.k.getLinkState(self.model, TCP, computeForwardKinematics=1)[4]
            if math.dist(reached, pos) < 0.001:
                break
        else:
            raise ExecutionError(f"No inverse-kinematics solution for {np.round(pos, 3).tolist()}")
        self.ik_ms.append((time.perf_counter() - start) * 1000)
        return q

    # -- motion -------------------------------------------------------------
    def _step(self) -> None:
        if self.stop_event.is_set():
            self.halt()
            raise Stopped()
        self.sim.step()

    def halt(self) -> None:
        """Freeze the arm where it is. The gripper keeps holding its cube."""
        self.sync()
        self.sim.command_arm(self.q)

    def sync(self) -> None:
        """Re-read the commanded state from the simulated robot."""
        self.q = self.sim.joints()
        self.pos = self.sim.tcp()

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self._step()

    def move(self, target, yaw: float | None = None, speed: float = FAST) -> None:
        """Straight fingertip path with a minimum-jerk speed profile."""
        start, end = self.pos.copy(), np.array(target, float)
        yaw0, yaw1 = self.yaw, self.yaw if yaw is None else yaw
        # Peak speed of a minimum-jerk profile is 1.875 x its average speed.
        duration = max(np.linalg.norm(end - start) * 1.875 / speed, abs(yaw1 - yaw0) * 0.55, 0.15)
        n = math.ceil(duration / DT)
        for i in range(1, n + 1):
            t = i / n
            s = t * t * t * (10 - 15 * t + 6 * t * t)
            self.q = self.solve_ik(start + s * (end - start), yaw0 + s * (yaw1 - yaw0))
            self.sim.command_arm(self.q)
            self.pos, self.yaw = start + s * (end - start), yaw0 + s * (yaw1 - yaw0)
            self._step()
        for _ in range(120):    # let the motors settle on the final pose
            if np.linalg.norm(self.sim.tcp() - end) < 0.002:
                return
            self._step()
        error = float(np.linalg.norm(self.sim.tcp() - end))
        if error > 0.01:
            raise ExecutionError(f"The arm stopped {error * 100:.1f} cm from its target")

    def _grip_yaw(self, xy, ignore: str, base: float = 0.0) -> float:
        """Pick the finger direction with the most room between neighbouring cubes.

        yaw 0 opens the fingers left/right, yaw 90 opens them front/back.
        """
        def clearance(yaw: float) -> float:
            axis = np.array([-math.sin(yaw), math.cos(yaw)])
            side = np.array([math.cos(yaw), math.sin(yaw)])
            room = 1.0
            for name in self.sim.cubes:
                if name != ignore:
                    d = self.sim.cube_pose(name)[0][:2] - np.array(xy)
                    if abs(d @ side) < 0.05:          # lies in the fingers' path
                        room = min(room, abs(d @ axis))
            return min(room, 0.13)
        # On a tie keep the current wrist angle to avoid needless rotation.
        return max((base, base + math.pi / 2),
                   key=lambda y: (round(clearance(y), 2), -abs(y - self.yaw)))

    # -- primitives ---------------------------------------------------------
    def lift(self) -> None:
        if self.sim.tcp()[2] < HOVER - 0.01:
            self.move([self.pos[0], self.pos[1], HOVER], speed=FAST)

    def hover_for(self, z: float) -> float:
        return max(HOVER, z + 0.12)

    def pick(self, name: str) -> None:
        sim = self.sim
        self.lift()
        sim.command_gripper(OPEN)
        pos, cube_yaw = sim.cube_pose(name)
        if not self._reachable(pos):
            raise ExecutionError(f"{name} is out of reach")
        yaw = self._grip_yaw(pos[:2], name, cube_yaw)
        hover = self.hover_for(pos[2])
        self.move([pos[0], pos[1], hover], yaw)
        pos, _ = sim.cube_pose(name)                  # look again just before descending
        self.move([pos[0], pos[1], pos[2]], speed=SLOW * 1.6)
        # Purely frictional grasp: close until both fingers press on the cube.
        sim.command_gripper(0.0)
        for _ in range(180):
            self._step()
            if sim.finger_contacts(name) == 2:
                break
        self.wait(0.12)
        sim.held = name
        self.move([pos[0], pos[1], hover], speed=FAST * 0.7)
        self.check_grasp(name)

    def _reachable(self, pos) -> bool:
        return 0.28 <= math.hypot(pos[0], pos[1]) <= 0.74 and pos[2] > 0

    def check_grasp(self, name: str) -> None:
        cube, _ = self.sim.cube_pose(name)
        if np.linalg.norm(cube - self.sim.tcp()) > 0.03 or self.sim.finger_contacts(name) < 2:
            self.sim.held = None
            self.sim.command_gripper(OPEN)
            raise ExecutionError(f"The gripper lost or missed {name}")

    def place(self, name: str, target: tuple[float, float, float]) -> None:
        sim = self.sim
        x, y, z = target
        yaw = self._grip_yaw((x, y), name)
        hover = self.hover_for(z)
        if self.pos[2] < hover - 0.01:
            self.move([self.pos[0], self.pos[1], hover])
        self.move([x, y, hover], yaw)
        self.check_grasp(name)
        # The cube may have settled a little off-centre in the grip; correct for it.
        offset = sim.cube_pose(name)[0] - sim.tcp()
        goal = np.array([x, y, z + 0.0015]) - offset
        self.move(goal, speed=SLOW * 1.4)
        self.wait(0.05)
        sim.command_gripper(RELEASE)
        self.wait(0.22)
        sim.held = None
        self.move([goal[0], goal[1], hover], speed=FAST * 0.7)
        self.wait(0.1)
        error = float(np.linalg.norm(sim.cube_pose(name)[0] - np.array(target)))
        if error > 0.02:
            raise ExecutionError(f"{name} ended up {error * 100:.1f} cm from its target")

    def move_to(self, x: float, y: float, z: float) -> None:
        self.lift()
        self.move([x, y, max(z, HOVER)])
        self.move([x, y, z], speed=SLOW)

    def go_home(self) -> None:
        self.lift()
        self.move([0.40, 0.0, 0.34], 0.0)
        if self.sim.held is None:
            self.sim.command_gripper(OPEN)

    def recover(self) -> None:
        """After a stop: put down whatever is still in the gripper."""
        self.sync()
        if name := self.sim.held:
            scene = self.sim.scene()
            x, y = nearest_free(scene, (float(self.pos[0]), float(self.pos[1])), {name})
            self.place(name, (x, y, ws.HALF))

    def reset(self) -> None:
        self.sim.reset()
        self.yaw = 0.0
        self.sync()

    def close(self) -> None:
        self.k.disconnect()
