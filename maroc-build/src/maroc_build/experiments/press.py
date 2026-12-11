"""Paired single-arm recovery trials starting from a loose brick on the plate."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from maroc_build.cell.layout import build_empty_cell
from maroc_build.config import CellConfig, ExecConfig
from maroc_build.coord.bus import MotionBus
from maroc_build.sim import bricks
from maroc_build.sim.ik import top_down_frame
from maroc_build.sim.scene import build_scene
from maroc_build.skills.base import Outcome, Result
from maroc_build.skills.brick_place import place_on_studs
from maroc_build.skills.motion import hold, move_to_pose, set_gripper
from maroc_build.skills.pick_place import pick, place_staging, vertical_move

ACTIONS = ("press", "realign", "replace")
STATES = ("seated", "wrong_slot", "held", "touching", "unseated", "timeout")
SLOT = (2, 3, 0, 0)
SPARE_XY = (-0.212, -0.010)
RETURN_XY = (-0.140, 0.032)


@dataclass(frozen=True)
class Condition:
    length_studs: int
    dx_mm: float
    dy_mm: float
    yaw_deg: float

    def __post_init__(self):
        if self.length_studs not in (2, 4):
            raise ValueError("Supported brick footprints are 2x2 and 4x2")
        if not all(math.isfinite(v) for v in (self.dx_mm, self.dy_mm, self.yaw_deg)):
            raise ValueError("Offsets and yaw must be finite")


def sample_condition(rng: np.random.Generator, length_studs: int) -> Condition:
    radius = rng.uniform(0, 12)
    angle = rng.uniform(-math.pi, math.pi)
    return Condition(
        length_studs, radius * math.cos(angle), radius * math.sin(angle), rng.uniform(-15, 15)
    )


def _start(condition):
    cfg = build_empty_cell(CellConfig())
    shape = (condition.length_studs, 2)
    primary = bricks.brick("primary", shape, RETURN_XY)
    spare = bricks.brick("spare", shape, SPARE_XY)
    arm = next(arm for arm in cfg.arms if arm.name == "C")
    scene = build_scene(replace(cfg, arms=(arm,), objects=(primary, spare), belt=None))
    position, _ = bricks.lattice_pose(scene, "plate", "primary", SLOT)
    position[:2] += np.array([condition.dx_mm, condition.dy_mm]) / 1000
    address = int(scene.model.jnt_qposadr[scene.model.joint("primary/free").id])
    scene.data.qpos[address : address + 3] = position
    half_angle = math.radians(condition.yaw_deg) / 2
    scene.data.qpos[address + 3 : address + 7] = [math.cos(half_angle), 0, 0, math.sin(half_angle)]
    mujoco.mj_forward(scene.model, scene.data)
    bus = MotionBus(scene, cfg=ExecConfig(concurrent=False))
    for _ in range(10):
        bus.tick()
    if bricks.connected(scene, "primary", "plate"):
        raise RuntimeError("Loose-brick initialization unexpectedly latched before intervention")
    return bus


def _press(ctx):
    """Press the brick from above with closed jaws, then withdraw."""
    point, _ = bricks.frame(ctx.scene, "primary")
    point[2] += bricks.BRICK_HEIGHT / 2 + 0.006
    above = point + np.array([0, 0, 0.045])
    orientation = top_down_frame(np.array([0.0, 1.0, 0.0]))
    pre = ctx.ik.solve(above, orientation, ctx.arm.q(ctx.data), extra_seeds=(ctx.arm.home_q,))
    if not pre.ok:
        return Outcome(Result.FAIL_IK, "press approach unreachable")
    yield from set_gripper(ctx, ctx.arm.grip_closed, 0.4)
    if out := (yield from move_to_pose(ctx, above, orientation, pre.q)):
        return out
    ignore = {ctx.geom("primary")}
    if out := (yield from vertical_move(ctx, orientation, -0.045, ignore, 0.4)):
        return out
    yield from hold(ctx, 0.2)
    if out := (yield from vertical_move(ctx, orientation, 0.045, ignore, 0.6)):
        return out
    return Outcome(Result.SUCCESS)


def _recover(ctx, action):
    if action == "press":
        return (yield from _press(ctx))
    out = yield from pick(ctx, "primary")
    if not out.ok:
        return out
    obj = "primary"
    if action == "replace":
        out = yield from place_staging(ctx, obj, "buf_L", RETURN_XY)
        if not out.ok:
            return out
        obj = "spare"
        out = yield from pick(ctx, obj)
        if not out.ok:
            return out
    return (yield from place_on_studs(ctx, obj, "plate", SLOT))


def run_trial(condition, action):
    if action not in ACTIONS:
        raise ValueError(f"Unknown intervention: {action}")
    bus = _start(condition)
    scene = bus.scene
    # Hash the integration state to detect changes in starts across paired arms of the experiment.
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(scene.model, spec))
    mujoco.mj_getState(scene.model, scene.data, state, spec)
    start_digest = hashlib.sha256(state.tobytes()).hexdigest()
    goal, goal_yaw = bricks.lattice_pose(scene, "plate", "primary", SLOT)
    position, rotation = bricks.frame(scene, "primary")
    observed = Condition(
        condition.length_studs,
        float(1000 * (position[0] - goal[0])),
        float(1000 * (position[1] - goal[1])),
        math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]) - goal_yaw),
    )
    start_time = bus.t
    result = bus.run_single("C", _recover(bus.make_context("C"), action), max_s=45)
    if result.result != Result.TIMEOUT:
        for _ in range(10):
            bus.tick()
    objects = scene.object_names()
    held, touched = zip(*(bricks.jaws_on(scene, obj) for obj in objects), strict=True)
    seated = [obj for obj in objects if bricks.seated(scene, obj, "plate", SLOT)]
    latched = [obj for obj in objects if bricks.connected(scene, obj, "plate")]
    if result.result == Result.TIMEOUT:
        end_state = "timeout"
    elif any(held):
        end_state = "held"
    elif any(touched):
        end_state = "touching"
    elif seated:
        end_state = "seated"
    elif latched:
        end_state = "wrong_slot"
    else:
        end_state = "unseated"
    return {
        "initial": asdict(condition),
        "observed": asdict(observed),
        "action": action,
        "start_digest": start_digest,
        "state": end_state,
        "duration_s": round(bus.t - start_time, 6),
        "seated_objects": seated,
        "latched_objects": latched,
        "skill_result": result.result.value,
        "detail": result.detail,
    }
