"""Index bookkeeping and low-level access for one SO101 arm in a compiled model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from maroc.sim.scene import ArmMount

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"

# Gripper joint angles (rad). 0.6 gives ~63 mm between the jaw tips;
# -0.17 is the fully closed limit, used as a force-limited squeeze target.
GRIPPER_OPEN = 0.6
GRIPPER_WIDE = 0.9
GRIPPER_CLOSED = -0.17

# Ready posture: gripper pointing straight down, TCP about 16 cm in front of
# the base and 8 cm above the table. The SO101 wrist-flex limit (±95°) means
# top-down grasps are only reachable up to roughly 10 cm above the table.
HOME_Q = np.array([0.0, -0.63, 0.60, 1.60, -1.56])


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
        # Geoms that actually touch a grasped object. The camera-mount boxes on
        # the gripper body are excluded.
        self.fixed_jaw_geoms = frozenset(
            g for g in self.geom_ids
            if model.geom_bodyid[g] == self.gripper_body
            and "camera" not in (model.geom(g).name or "")
        )
        self.moving_jaw_geoms = frozenset(
            g for g in self.geom_ids if model.geom_bodyid[g] == self.moving_jaw_body
        )
        home = HOME_Q if mount.home is None else np.asarray(mount.home, dtype=float)
        self.home_q = np.clip(home, self.lo, self.hi)

        # A base on a rail: the slide joint's value is how far
        # the base has moved along x from mount.pos; None for a fixed base.
        self.rail = getattr(mount, "rail", None)
        self.rail_qadr = self.rail_dadr = self.rail_act = None
        self.slide_lo = self.slide_hi = 0.0
        if self.rail is not None:
            rj = model.joint(prefix + "rail").id
            self.rail_qadr = int(model.jnt_qposadr[rj])
            self.rail_dadr = int(model.jnt_dofadr[rj])
            self.rail_act = model.actuator(prefix + "rail").id
            self.slide_lo, self.slide_hi = (float(v) for v in model.jnt_range[rj])

    # --- state access -----------------------------------------------------
    def q(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qadr].copy()

    def gripper_q(self, data: mujoco.MjData) -> float:
        return float(data.qpos[self.grip_qadr])

    def set_targets(self, data: mujoco.MjData, q: np.ndarray | None = None,
                    grip: float | None = None) -> None:
        if q is not None:
            data.ctrl[self.act] = np.clip(q, self.lo, self.hi)
        if grip is not None:
            data.ctrl[self.grip_act] = grip

    def targets(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        return data.ctrl[self.act].copy(), float(data.ctrl[self.grip_act])

    def tcp(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return (data.site_xpos[self.tcp_site].copy(),
                data.site_xmat[self.tcp_site].reshape(3, 3).copy())

    def base_xy(self, data: mujoco.MjData | None = None) -> np.ndarray:
        """Where the base origin stands (on a rail: where its carriage is in
        `data`; without data, where it starts)."""
        return np.array([self.mount.pos[0] + (self.slide(data) if data is not None else 0.0),
                         self.mount.pos[1]])

    # --- the rail --------------------------------------------
    def slide(self, data: mujoco.MjData) -> float:
        """How far the base has moved along its rail from mount.pos (0 for a
        fixed base)."""
        return 0.0 if self.rail_qadr is None else float(data.qpos[self.rail_qadr])

    def set_slide(self, data: mujoco.MjData, s: float) -> None:
        if self.rail_act is not None:
            data.ctrl[self.rail_act] = float(np.clip(s, self.slide_lo, self.slide_hi))

    def slide_target(self, data: mujoco.MjData) -> float:
        return 0.0 if self.rail_act is None else float(data.ctrl[self.rail_act])
