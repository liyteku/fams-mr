"""Duplo stud-snapping placement skill (closed-loop <0.8 mm alignment + press-to-snap)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maroc_build.sim import bricks
from maroc_build.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc_build.skills.motion import cartesian_path, hold, move_path, move_to_pose
from maroc_build.skills.pick_place import (
    GAP_CLEAR,
    back_off,
    fixture_geoms,
    lift_clear,
    object_frame,
    open_grip,
    place_poses,
    rot_z,
)

STUD_HOVER = 0.004        # m hover above seat before pressing
STUD_TOL = 0.0008         # m lateral alignment tolerance before pressing
STUD_NUDGES = 3           # max closed-loop XY nudge iterations
STUD_PRESS = 0.002        # m overdrive below seat to generate >= 1 N snap press
STUD_PRESS_TIME = 0.6     # s max press window waiting for SnapHook latch
STEADY_WAIT = 0.12        # s settling pause before reading brick pose
FINGER_ROOM = 0.012       # m side clearance needed by the jaws beside neighbours


@dataclass(frozen=True)
class _Beside:
    name: str
    top: float
    local: np.ndarray
    half: np.ndarray


def stud_supports(scene, obj: str, target: str, at: tuple[int, int, int, int]) -> list[str]:
    """Bricks and baseplate directly beneath `obj` when placed at `at` on `target`."""
    things = bricks.studded(scene.cfg)
    goal, yaw = bricks.lattice_pose(scene, target, obj, at)
    up = things[obj]
    out: list[str] = []
    for name, s in things.items():
        if name == obj:
            continue
        p, R = bricks.frame(scene, name)
        local = R.T @ (goal - p)
        if abs(local[2] - (s.top + up.half_z)) > 0.003:
            continue
        turns = round((yaw - math.atan2(float(R[1, 0]), float(R[0, 0]))) / (math.pi / 2))
        hx, hy = (bricks.turned(up.studs, turns)[k] * bricks.STUD_PITCH / 2 for k in (0, 1))
        sx, sy = (s.studs[k] * bricks.STUD_PITCH / 2 for k in (0, 1))
        if abs(local[0]) < sx + hx - 1e-4 and abs(local[1]) < sy + hy - 1e-4:
            out.append(name)
    return out


def _bricks_beside(
    scene, obj: str, goal: np.ndarray, yaw: float, support_names: set[str]
) -> list[_Beside]:
    things = bricks.studded(scene.cfg)
    half = np.array(bricks.brick_half(things[obj].studs))
    Rg = rot_z(yaw)
    out: list[_Beside] = []
    for name, s in things.items():
        if name == obj or name in support_names or s.plate:
            continue
        p, R = bricks.frame(scene, name)
        if p[2] + s.half_z < goal[2] - half[2] + 1e-3 or p[2] - s.half_z > goal[2] + half[2]:
            continue
        local = (Rg.T @ (p - goal))[:2]
        turns = round((math.atan2(float(R[1, 0]), float(R[0, 0])) - yaw) / (math.pi / 2))
        other = np.array(bricks.brick_half(bricks.turned(s.studs, turns))[:2])
        if (np.abs(local) - half[:2] - other < bricks.STUD_PITCH).all():
            out.append(_Beside(name, float(p[2] + s.half_z), local, other))
    return out


def _jaws_towards(closing: np.ndarray, yaw: float, half: np.ndarray, beside: list[_Beside]) -> int:
    axis = int(np.argmax(np.abs((rot_z(yaw).T @ closing)[:2])))
    other = 1 - axis
    return sum(
        1
        for b in beside
        if abs(b.local[axis]) - half[axis] - b.half[axis] < FINGER_ROOM
        and abs(b.local[other]) < half[other] + b.half[other]
    )


def _line_up(
    ctx: SkillContext, obj: str, point: np.ndarray, R: np.ndarray, ignore: set[int], speed: float
):
    for _ in range(STUD_NUDGES):
        yield from hold(ctx, STEADY_WAIT)
        miss = point - object_frame(ctx, obj)[0]
        miss[2] = 0.0
        if float(np.linalg.norm(miss)) < STUD_TOL:
            return None
        here = ctx.arm.tcp(ctx.data)[0]
        nudge = cartesian_path(ctx, here, here + miss, R, ctx.arm.q(ctx.data), n=3)
        if nudge is None:
            return None
        if out := (yield from move_path(ctx, nudge[1:], speed=0.25 * speed, ignore=ignore)):
            return out
    return None


def place_on_studs(
    ctx: SkillContext,
    obj: str,
    target: str,
    at: tuple[int, int, int, int],
    speed: float = 1.0,
) -> SkillGen:
    """Align a held Duplo brick over `at=(i, j, k, r)` on `target`, press until snapped,
    release cleanly without dragging it off studs, and verify seating."""
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"not holding {obj}")

    scene = ctx.scene
    things = bricks.studded(scene.cfg)
    if obj not in things or target not in things:
        return Outcome(Result.FAIL_PLACE, f"{obj} cannot snap onto {target}")

    goal, goal_yaw = bricks.lattice_pose(scene, target, obj, at)
    under = stud_supports(scene, obj, target, at)
    if not under:
        return Outcome(Result.FAIL_PLACE, f"no support beneath {obj} at {list(at)} on {target}")

    og = {ctx.geom(obj)}
    ignore = set(og)
    if things[target].plate:
        ignore |= fixture_geoms(scene, target)
    for name in under:
        ignore |= fixture_geoms(scene, name) if things[name].plate else {ctx.geom(name)}

    beside = _bricks_beside(scene, obj, goal, goal_yaw, set(under))
    p_obj, R_obj = object_frame(ctx, obj)
    turn = goal_yaw - math.atan2(float(R_obj[1, 0]), float(R_obj[0, 0]))
    hover = goal + np.array([0.0, 0.0, STUD_HOVER])
    lift = max((b.top for b in beside), default=-np.inf) - (goal[2] - things[obj].half_z)
    align = hover + np.array([0.0, 0.0, max(0.0, lift)])

    options = list(
        place_poses(ctx, p_obj, align, align=turn, period=bricks.period(things[obj].studs), free=False)
    )
    half = np.array(bricks.brick_half(things[obj].studs))
    options.sort(key=lambda o: _jaws_towards(o[0][:, 0], goal_yaw, half, beside))

    choice = None
    for option in options:
        R, goal_tcp, above, ik_above = option
        down = cartesian_path(ctx, above, goal_tcp, R, ik_above.q)
        if down is None:
            continue
        choice = choice or option
        if ctx.motion.path_clear(ctx.arm.name, down, set(ignore)):
            choice = option
            break
    if choice is None:
        return Outcome(Result.FAIL_IK, f"cannot reach above {target} at {list(at)}")

    R, goal_tcp, above, ik_above = choice
    if out := (yield from move_to_pose(ctx, above, R, ik_above.q, speed=speed, ignore=og)):
        return out
    ctx.motion.progress(ctx.arm.name, "at_work")
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"lost {obj} in transit to {target}")

    # Re-aim from where the brick actually hangs now (bricks can settle 2-4 mm in the jaws).
    here = ctx.arm.tcp(ctx.data)[0]
    down = cartesian_path(
        ctx, here, here + (align - object_frame(ctx, obj)[0]), R, ctx.arm.q(ctx.data)
    )
    if down is None:
        return Outcome(Result.FAIL_IK, "stud placing descent unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.5 * speed, ignore=ignore)):
        return out
    if out := (yield from _line_up(ctx, obj, align, R, ignore, speed)):
        return out

    ignore_close = ignore | {ctx.geom(b.name) for b in beside}
    if align[2] > hover[2] + 1e-4:
        here = ctx.arm.tcp(ctx.data)[0]
        down = cartesian_path(
            ctx, here, here - np.array([0.0, 0.0, align[2] - hover[2]]), R, ctx.arm.q(ctx.data), n=4
        )
        if down is None:
            return Outcome(Result.FAIL_IK, "final descent between neighbours unreachable")
        if out := (yield from move_path(ctx, down[1:], speed=0.35 * speed, ignore=ignore_close)):
            return out
        if out := (yield from _line_up(ctx, obj, hover, R, ignore_close, speed)):
            return out

    # Progressive ramp press: step smoothly from hover through -4 mm past seat,
    # breaking the instant all under-supports latch. Guarantees we pass cleanly
    # through [press_force >= SNAP_PRESS, |err_z| <= SNAP_Z] on any layer k=0..3.
    here = ctx.arm.tcp(ctx.data)[0]
    p_now = object_frame(ctx, obj)[0]
    dz_to_seat = max(0.0, float(p_now[2] - goal[2]))
    ramp = cartesian_path(
        ctx,
        here,
        here - np.array([0.0, 0.0, dz_to_seat + 0.004]),
        R,
        ctx.arm.q(ctx.data),
        n=10,
    )
    if ramp is None:
        ramp = cartesian_path(
            ctx,
            here,
            here - np.array([0.0, 0.0, dz_to_seat + STUD_PRESS]),
            R,
            ctx.arm.q(ctx.data),
            n=6,
        )
    if ramp is None:
        return Outcome(Result.FAIL_IK, "press motion out of reach")
    snapped = False
    ticks_per_step = max(2, round(0.06 / ctx.motion.dt))
    for q_step in ramp[1:]:
        ctx.arm.set_targets(ctx.data, q=q_step)
        for _ in range(ticks_per_step):
            yield
            if all(bricks.connected(scene, obj, s) for s in under):
                snapped = True
                break
        if snapped:
            break
    if not snapped:
        for _ in range(round(0.25 / ctx.motion.dt)):
            yield
            if all(bricks.connected(scene, obj, s) for s in under):
                break
    ctx.motion.progress(ctx.arm.name, "pressed")

    # Open jaws while still pressing, then step fixed jaw off the side before lifting.
    yield from open_grip(ctx)
    ctx.motion.progress(ctx.arm.name, "released")
    here = ctx.arm.tcp(ctx.data)[0]
    off = cartesian_path(ctx, here, here - GAP_CLEAR * R[:, 0], R, ctx.arm.q(ctx.data), n=3)
    if off is not None:
        if out := (yield from move_path(ctx, off[1:], speed=0.35 * speed, ignore=ignore_close)):
            return out
    if out := (yield from lift_clear(ctx, R, ignore_close, speed)):
        return out
    ctx.motion.progress(ctx.arm.name, "lifted")
    yield from hold(ctx, 0.2)
    if ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_PLACE, f"{obj} remained stuck in gripper")
    if not bricks.seated(scene, obj, target, at):
        p = object_frame(ctx, obj)[0]
        return Outcome(
            Result.FAIL_PLACE,
            f"{obj} failed to snap at {list(at)} on {target}; ended at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})",
        )
    if ctx.motion.cfg.concurrent:
        yield from back_off(ctx, R, ignore_close, speed)
    return Outcome(Result.SUCCESS)
