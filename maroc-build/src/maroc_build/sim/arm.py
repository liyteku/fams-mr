"""Index bookkeeping and low-level access for one fixed-base SO101 arm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from maroc_build.sim.scene import ArmMount

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"

# Gripper joint angles (rad): 0.6 gives ~63 mm between jaw tips;
# -0.17 is the force-limited squeeze target.
GRIPPER_OPEN = 0.6
GRIPPER_WIDE = 0.9
GRIPPER_CLOSED = -0.17

# Default ready posture (gripper pointing down) and compact upright tucked posture
# (all links within ~9 cm of the base so facing arms clear each other).
HOME_Q = np.array([0.0, -0.63, 0.60, 1.60, -1.56])
TUCKED_HOME = np.array([0.0, -0.56, -0.85, 0.0, -1.56])


class Arm:
    def __init__(self, model: mujoco.MjModel, mount: ArmMount):
        self.name = mount.name
        self.mount = mount
        prefix = f"{mount.name}/"
        self.prefix = prefix
        jids = [model.joint(prefix + j).id for j in ARM_JOINTS]
        self.joint_ids = np.array(jids)
        self.qadr = model.jnt_qposadr[jids].copy()
        self.dadr = model.jnt_dofadr[jids].copy()
        self.act = np.array([model.actuator(prefix + j).id for j in ARM_JOINTS])
        self.lo, self.hi = model.jnt_range[jids].T.copy()

        gj = model.joint(prefix + GRIPPER_JOINT).id
        self.grip_qadr = int(model.jnt_qposadr[gj])
        self.grip_act = model.actuator(prefix + GRIPPER_JOINT).id
        self.grip_open = GRIPPER_OPEN
        self.grip_closed = GRIPPER_CLOSED

        self.tcp_site = model.site(prefix + "tcp").id
        self.base_body = model.body(prefix + "base").id
        self.gripper_body = model.body(prefix + "gripper").id
        self.moving_jaw_body = model.body(prefix + "moving_jaw_so101_v1").id

        self.body_ids = frozenset(
            b for b in range(model.nbody) if model.body(b).name.startswith(prefix)
        )
        collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.geom_ids = frozenset(
            int(g) for g in np.flatnonzero(collides) if model.geom_bodyid[g] in self.body_ids
        )
        # Geoms that actually pinch an object (camera-mount boxes excluded).
        self.fixed_jaw_geoms = frozenset(
            g
            for g in self.geom_ids
            if model.geom_bodyid[g] == self.gripper_body
            and "camera" not in (model.geom(g).name or "")
        )
        self.moving_jaw_geoms = frozenset(
            g for g in self.geom_ids if model.geom_bodyid[g] == self.moving_jaw_body
        )
        home = HOME_Q if mount.home is None else np.asarray(mount.home, dtype=float)
        self.home_q = np.clip(home, self.lo, self.hi)

    def q(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qadr].copy()

    def gripper_q(self, data: mujoco.MjData) -> float:
        return float(data.qpos[self.grip_qadr])

    def set_targets(
        self,
        data: mujoco.MjData,
        q: np.ndarray | None = None,
        grip: float | None = None,
    ) -> None:
        if q is not None:
            data.ctrl[self.act] = np.clip(q, self.lo, self.hi)
        if grip is not None:
            data.ctrl[self.grip_act] = grip

    def targets(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        return data.ctrl[self.act].copy(), float(data.ctrl[self.grip_act])

    def tcp(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return (
            data.site_xpos[self.tcp_site].copy(),
            data.site_xmat[self.tcp_site].reshape(3, 3).copy(),
        )

    def base_xy(self) -> np.ndarray:
        return np.array([self.mount.pos[0], self.mount.pos[1]], dtype=float)
