"""PyBullet world: Franka Panda, table and four cubes. No planning logic here."""
from __future__ import annotations

import io
import math
import time
from typing import Callable, Optional

import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils.bullet_client import BulletClient

from ..common import workspace as ws
from ..common.schemas import Scene, SceneObject

DT = 1 / 240
ARM = list(range(7))
FINGERS = [9, 10]
TCP = 11                         # "grasp target" frame between the fingertips
HOME_Q = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
FORCES = [87, 87, 87, 87, 12, 12, 12]   # real Panda joint torque limits (Nm)
RGBA = {"red_cube": (0.90, 0.20, 0.22, 1), "blue_cube": (0.18, 0.43, 0.95, 1),
        "green_cube": (0.16, 0.72, 0.42, 1), "yellow_cube": (0.97, 0.76, 0.15, 1)}


class Simulation:
    def __init__(self, realtime: bool = False) -> None:
        self.realtime = realtime
        self.on_step: Optional[Callable[[], None]] = None
        self.held: Optional[str] = None      # maintained by the arm controller
        self.steps = 0
        self.rtf = 0.0                       # measured simulated s per wall-clock s
        self._clock = self._rtf_clock = time.perf_counter()
        self._rtf_steps = 0

        self.c = BulletClient(p.DIRECT)      # headless: no OpenGL window needed
        self.c.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.c.setGravity(0, 0, -9.81)
        self.c.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=150)

        shape = self.c.createCollisionShape(p.GEOM_BOX, halfExtents=[0.55, 0.60, 0.02])
        look = self.c.createVisualShape(p.GEOM_BOX, halfExtents=[0.55, 0.60, 0.02],
                                        rgbaColor=[0.80, 0.82, 0.85, 1])
        self.table = self.c.createMultiBody(0, shape, look, [0.35, 0, -0.02])
        self.c.changeDynamics(self.table, -1, lateralFriction=0.9)

        self.robot = self.c.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        for f in FINGERS:
            self.c.changeDynamics(self.robot, f, lateralFriction=1.5, spinningFriction=0.02)
        # Real Panda fingers are mechanically coupled; a gear constraint mimics that
        # and keeps the grasped cube centred.
        gear = self.c.createConstraint(self.robot, 9, self.robot, 10, p.JOINT_GEAR,
                                       [1, 0, 0], [0, 0, 0], [0, 0, 0])
        self.c.changeConstraint(gear, gearRatio=-1, erp=0.1, maxForce=50)

        self.cubes: dict[str, int] = {}
        for name in ws.HOMES:
            col = self.c.createCollisionShape(p.GEOM_BOX, halfExtents=[ws.HALF] * 3)
            vis = self.c.createVisualShape(p.GEOM_BOX, halfExtents=[ws.HALF] * 3,
                                           rgbaColor=RGBA[name])
            body = self.c.createMultiBody(0.08, col, vis)
            self.c.changeDynamics(body, -1, lateralFriction=1.0, spinningFriction=0.005,
                                  rollingFriction=0.0005)
            self.cubes[name] = body
        self.reset()

    # -- stepping -----------------------------------------------------------
    def step(self) -> None:
        self.c.stepSimulation()
        self.steps += 1
        self._rtf_steps += 1
        if self.on_step:
            self.on_step()
        now = time.perf_counter()
        if now - self._rtf_clock >= 1.0:
            self.rtf = self._rtf_steps * DT / (now - self._rtf_clock)
            self._rtf_clock, self._rtf_steps = now, 0
        if self.realtime:
            self._clock += DT
            if self._clock > now:
                time.sleep(self._clock - now)
            elif now - self._clock > 0.1:    # fell behind: do not sprint to catch up
                self._clock = now

    def reset(self) -> None:
        """Simulator reset. This teleports the cubes; robot actions never do."""
        self.held = None
        for j, q in zip(ARM, HOME_Q):
            self.c.resetJointState(self.robot, j, q)
        for f in FINGERS:
            self.c.resetJointState(self.robot, f, 0.04)
        self.command_arm(HOME_Q)
        self.command_gripper(0.04)
        for name, (x, y) in ws.HOMES.items():
            self.set_cube(name, (x, y, ws.HALF))
        for _ in range(30):
            self.c.stepSimulation()

    def set_cube(self, name: str, pos: tuple[float, float, float]) -> None:
        self.c.resetBasePositionAndOrientation(self.cubes[name], pos, [0, 0, 0, 1])
        self.c.resetBaseVelocity(self.cubes[name], [0, 0, 0], [0, 0, 0])

    # -- actuation ----------------------------------------------------------
    def command_arm(self, q: list[float]) -> None:
        self.c.setJointMotorControlArray(self.robot, ARM, p.POSITION_CONTROL,
                                         targetPositions=q, forces=FORCES,
                                         positionGains=[0.25] * 7)

    def command_gripper(self, opening: float, force: float = 30) -> None:
        """`opening` is per finger: 0 closed, 0.04 fully open."""
        for f in FINGERS:
            self.c.setJointMotorControl2(self.robot, f, p.POSITION_CONTROL,
                                         targetPosition=opening, force=force, maxVelocity=0.15)

    # -- observation --------------------------------------------------------
    def joints(self) -> list[float]:
        return [s[0] for s in self.c.getJointStates(self.robot, ARM)]

    def gripper_opening(self) -> float:
        return sum(s[0] for s in self.c.getJointStates(self.robot, FINGERS))

    def tcp(self) -> np.ndarray:
        return np.array(self.c.getLinkState(self.robot, TCP, computeForwardKinematics=1)[4])

    def cube_pose(self, name: str) -> tuple[np.ndarray, float]:
        """Position and yaw, with yaw folded to +-45 degrees (cubes are symmetric)."""
        pos, orn = self.c.getBasePositionAndOrientation(self.cubes[name])
        m = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        axis = max(range(3), key=lambda i: math.hypot(m[0, i], m[1, i]))
        yaw = math.atan2(m[1, axis], m[0, axis])
        return np.array(pos), (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4

    def finger_contacts(self, name: str) -> int:
        """How many fingers currently touch this cube (2 means a real grasp)."""
        return sum(bool(self.c.getContactPoints(self.robot, self.cubes[name], linkIndexA=f))
                   for f in FINGERS)

    def scene(self) -> Scene:
        pos = {n: self.c.getBasePositionAndOrientation(b)[0] for n, b in self.cubes.items()}
        objects = []
        for n, a in pos.items():
            below = next((m for m, b in pos.items() if m != n and n != self.held and m != self.held
                          and math.dist(a[:2], b[:2]) < ws.HALF * 1.3
                          and abs(a[2] - b[2] - ws.CUBE) < 0.012), None)
            objects.append(SceneObject(id=n, color=n.split("_")[0],
                                       position=tuple(round(v, 4) for v in a),
                                       home=ws.HOMES[n], on_top_of=below))
        return Scene(objects=objects, held=self.held)

    def frame(self) -> dict:
        """Everything the browser needs to draw this instant: link and cube poses."""
        def pack(pos, orn):
            return [round(v, 4) for v in (*pos, *orn)]
        links = {-1: pack(*self.c.getBasePositionAndOrientation(self.robot))}
        ids = [*range(7), 8, 9, 10]
        for i, s in zip(ids, self.c.getLinkStates(self.robot, ids, computeForwardKinematics=1)):
            links[i] = pack(s[4], s[5])
        return {
            "links": links,
            "cubes": {n: pack(*self.c.getBasePositionAndOrientation(b))
                      for n, b in self.cubes.items()},
            "joints": [round(q, 3) for q in self.joints()],
            "tcp": [round(float(v), 3) for v in self.tcp()],
            "gripper": round(self.gripper_opening(), 4),
            "held": self.held,
            "rtf": round(self.rtf, 2),
        }

    def camera_jpeg(self, width: int = 480, height: int = 300) -> bytes:
        """PyBullet's own software-rendered camera (about 10 ms, CPU only)."""
        from PIL import Image
        view = self.c.computeViewMatrix([1.72, 0.6, 0.98], [0.3, 0.02, 0.27], [0, 0, 1])
        proj = self.c.computeProjectionMatrixFOV(40, width / height, 0.05, 5)
        _, _, rgb, _, _ = self.c.getCameraImage(width, height, view, proj, shadow=1,
                                                lightDirection=[1.0, -0.8, 2.0],
                                                renderer=p.ER_TINY_RENDERER)
        img = Image.fromarray(np.reshape(rgb, (height, width, 4)).astype(np.uint8)[:, :, :3])
        out = io.BytesIO()
        img.save(out, "JPEG", quality=85)
        return out.getvalue()

    def close(self) -> None:
        self.c.disconnect()
