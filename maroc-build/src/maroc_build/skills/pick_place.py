"""Core top-down SO101 pick, staging-place, home, and shared geometry helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maroc_build.sim import bricks
from maroc_build.sim.arm import GRIPPER_OPEN
from maroc_build.sim.ik import top_down_frame
from maroc_build.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc_build.skills.motion import (
    cartesian_path,
    hold,
    move_path,
    move_to_pose,
    move_to_q,
    set_gripper,
    wait_stable,
)

PRE_HEIGHTS = (0.05, 0.04, 0.03)
CARRY_H = 0.075
# Grip the upper portion of 19.2 mm Duplo bricks (+6.5 mm above center) so the
# arcing moving-jaw tip stays clear of the baseplate while pressing onto studs.
GRASP_Z_OFFSET = 0.0065
GRASP_CONFIRM = 0.18
RELEASE_CONFIRM = 0.08
CLOSE_TIME = 0.45
OPEN_TIME = 0.35
GAP_CLEAR = 0.005
FIT_HALF_WIDTH = 0.012
PLACE_CLEARANCES = (0.035, 0.025, 0.018)
RELEASE_LIFTS = (0.05, 0.04, 0.03, 0.02)
BACK_OFFS = (0.07, 0.05, 0.03)


@dataclass(frozen=True)
class GraspSpec:
    """How to grasp a Duplo brick from above."""

    offset: float = 0.0
    flip: bool = False
    quarter_turn: bool = False   # for 2x2 square bricks: close along brick x instead of y


def rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def horizontal(v: np.ndarray) -> np.ndarray:
    h = np.array([float(v[0]), float(v[1]), 0.0])
    n = float(np.linalg.norm(h))
    return h / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def object_frame(ctx: SkillContext, obj: str) -> tuple[np.ndarray, np.ndarray]:
    g = ctx.geom(obj)
    return ctx.data.geom_xpos[g].copy(), ctx.data.geom_xmat[g].reshape(3, 3).copy()


def pan_xy(ctx: SkillContext, arm_name: str) -> np.ndarray:
    arm = ctx.scene.arms[arm_name]
    return np.array(ctx.data.xanchor[arm.joint_ids[0]][:2], dtype=float)


def grip_shift(half_width: float) -> float:
    """Shift TCP towards fixed jaw for bricks wider than FIT_HALF_WIDTH (e.g. 31 mm Duplo)."""
    return max(0.0, half_width - FIT_HALF_WIDTH)


def grip_half_width(scene, obj: str, quarter_turn: bool = False) -> float:
    o = next(o for o in scene.cfg.objects if o.name == obj)
    return float(o.half_size[0] if quarter_turn else o.half_size[1])


def grip_half_height(scene, obj: str) -> float:
    return float(next(o.half_size[2] for o in scene.cfg.objects if o.name == obj))


def fixture_geoms(scene, name: str) -> set[int]:
    m = scene.model
    return {
        g
        for g in range(m.ngeom)
        if (n := m.geom(g).name) == name or n.startswith(f"{name}/")
    }


def object_geoms(scene, obj: str) -> set[int]:
    m = scene.model
    return {
        g
        for g in range(m.ngeom)
        if (n := m.geom(g).name) == obj or n.startswith(f"{obj}/")
    }


def supports(scene, obj: str) -> set[int]:
    m, d = scene.model, scene.data
    g = m.geom(obj).id
    parts = {f.name: fixture_geoms(scene, f.name) for f in scene.cfg.fixtures}
    out: set[int] = set()
    for g1, g2 in zip(d.contact.geom1[: d.ncon].tolist(), d.contact.geom2[: d.ncon].tolist(), strict=False):
        other = g2 if g1 == g else g1 if g2 == g else None
        if other is None:
            continue
        for geoms in parts.values():
            if other in geoms:
                out |= geoms
    return out


def grasp_target(
    p_obj: np.ndarray,
    R_obj: np.ndarray,
    grasp: GraspSpec,
    half_width: float = FIT_HALF_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-down TCP target pose for grasping a brick at (p_obj, R_obj)."""
    if grasp.quarter_turn:
        axis = horizontal(R_obj[:, 1])
        closing = horizontal(R_obj[:, 0]) * (-1.0 if grasp.flip else 1.0)
    else:
        axis = horizontal(R_obj[:, 0])
        closing = horizontal(R_obj[:, 1]) * (-1.0 if grasp.flip else 1.0)
    point = p_obj + grasp.offset * axis - grip_shift(half_width) * closing
    point[2] = p_obj[2] + GRASP_Z_OFFSET
    return point, top_down_frame(closing)


def plan_pregrasp(ik, point: np.ndarray, R: np.ndarray, q0: np.ndarray, home_q: np.ndarray):
    # Seed both halves of SO101's 320-deg wrist_roll range ([-2.74, +2.84]) in downward pose
    # so IK never gets trapped against one wrist-roll limit when starting from another pose.
    seeds = (
        home_q,
        np.array([0.0, -0.5, 0.5, 1.5, 1.56]),
        np.array([0.0, -0.5, 0.5, 1.5, -1.56]),
    )
    for h in PRE_HEIGHTS:
        res = ik.solve(point + np.array([0.0, 0.0, h]), R, q0, extra_seeds=seeds)
        if res.ok:
            return h, res
    return None


def approach_point(
    ctx: SkillContext, point: np.ndarray, R: np.ndarray, pre_h: float, pre_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Offset pregrasp away from the fixed jaw by GAP_CLEAR so it doesn't tip the brick."""
    side = point - GAP_CLEAR * R[:, 0]
    res = ctx.ik.solve(side + np.array([0.0, 0.0, pre_h]), R, pre_q, max_iters=100)
    return (side, res.q) if res.ok else (point, pre_q)


def descend_to_grasp(
    ctx: SkillContext,
    point: np.ndarray,
    R: np.ndarray,
    pre_h: float,
    pre_q: np.ndarray,
    ignore: set[int],
    speed: float,
):
    start, q_start = approach_point(ctx, point, R, pre_h, pre_q)
    down = cartesian_path(ctx, start + np.array([0.0, 0.0, pre_h]), start, R, q_start)
    if down is None:
        return Outcome(Result.FAIL_IK, "grasp descent unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.55 * speed, ignore=ignore)):
        return out
    if start is not point:
        seat = cartesian_path(ctx, start, point, R, ctx.arm.q(ctx.data), n=3)
        if seat is not None:
            if out := (yield from move_path(ctx, seat[1:], speed=0.35 * speed, ignore=ignore)):
                return out
    return None


def runs_into_itself(ctx: SkillContext, path: np.ndarray, ignore=()) -> bool:
    own = ctx.arm.name + "/"
    pairs = ctx.motion.path_pairs(ctx.arm.name, path, set(ignore)) or ()
    return any(a.startswith(own) and b.startswith(own) for a, b in pairs)


def can_lift_clear(
    ctx: SkillContext,
    p: np.ndarray,
    R: np.ndarray,
    q: np.ndarray,
    lifts: tuple[float, ...] = RELEASE_LIFTS,
) -> bool:
    return cartesian_path(ctx, p, p + np.array([0.0, 0.0, min(lifts)]), R, q) is not None


def lift_free_of_itself(
    ctx: SkillContext,
    p: np.ndarray,
    R: np.ndarray,
    q: np.ndarray,
    lifts: tuple[float, ...] = RELEASE_LIFTS,
) -> bool:
    path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, min(lifts)]), R, q)
    return path is not None and not runs_into_itself(ctx, path)


def vertical_move(ctx: SkillContext, R: np.ndarray, dz: float, ignore: set[int], speed: float):
    p = ctx.arm.tcp(ctx.data)[0]
    path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, dz]), R, ctx.arm.q(ctx.data))
    if path is None:
        return Outcome(Result.FAIL_IK, f"vertical move {dz:+.3f} m unreachable")
    return (yield from move_path(ctx, path[1:], speed=speed, ignore=ignore))


def lift_clear(
    ctx: SkillContext,
    R: np.ndarray,
    ignore: set[int],
    speed: float,
    lifts: tuple[float, ...] = RELEASE_LIFTS,
):
    p = ctx.arm.tcp(ctx.data)[0]
    walled = None
    for dz in lifts:
        path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, dz]), R, ctx.arm.q(ctx.data))
        if path is None:
            continue
        if runs_into_itself(ctx, path, ignore):
            walled = path if walled is None else walled
            continue
        return (yield from move_path(ctx, path[1:], speed=speed, ignore=ignore))
    if walled is not None:
        return (yield from move_path(ctx, walled[1:], speed=speed, ignore=ignore))
    return Outcome(Result.FAIL_IK, "cannot lift clear after release")


def back_off(ctx: SkillContext, R: np.ndarray, ignore: set[int], speed: float):
    """Draw the TCP slightly back towards the arm's own pan axis after placing."""
    p = ctx.arm.tcp(ctx.data)[0]
    u = horizontal(np.append(pan_xy(ctx, ctx.arm.name) - p[:2], 0.0))
    for dist in BACK_OFFS:
        path = cartesian_path(ctx, p, p + dist * u, R, ctx.arm.q(ctx.data), n=4)
        if path is not None and ctx.motion.path_clear(ctx.arm.name, path, set(ignore)):
            yield from move_path(ctx, path[1:], speed=speed, ignore=ignore, wait_timeout=1.0)
            return


def close_grip(ctx: SkillContext, held) -> SkillGen:
    if not ctx.motion.cfg.touch_grip:
        yield from set_gripper(ctx, ctx.arm.grip_closed, CLOSE_TIME)
        return False
    ctx.arm.set_targets(ctx.data, grip=ctx.arm.grip_closed)
    return (yield from wait_stable(ctx, held, GRASP_CONFIRM, CLOSE_TIME))


def open_grip(ctx: SkillContext, width: float = GRIPPER_OPEN) -> SkillGen:
    if not ctx.motion.cfg.touch_release:
        yield from set_gripper(ctx, width, OPEN_TIME)
        return
    ctx.arm.set_targets(ctx.data, grip=width)
    yield from wait_stable(
        ctx, lambda: ctx.preds.gripper_empty(ctx.arm.name), RELEASE_CONFIRM, OPEN_TIME
    )


def place_poses(
    ctx: SkillContext,
    p_obj: np.ndarray,
    goal_obj: np.ndarray,
    align: float | None = None,
    period: float = math.pi / 2,
    free: bool = True,
):
    """Yield valid top-down placement poses (R, goal_tcp, above, ik_above), least joint motion first."""
    q0 = ctx.arm.q(ctx.data)
    p_tcp, R_tcp = ctx.arm.tcp(ctx.data)
    R0 = top_down_frame(R_tcp[:, 0])
    delta = p_obj - p_tcp
    phis = (
        [(1, phi) for phi in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        if free or align is None
        else []
    )
    if align is not None:
        n = max(1, round(2 * math.pi / period))
        phis = [(0, math.remainder(align + k * period, 2 * math.pi)) for k in range(n)] + phis
    for clearance in PLACE_CLEARANCES:
        options = []
        for rank, phi in phis:
            Rz = rot_z(phi)
            R = Rz @ R0
            goal_tcp = goal_obj - Rz @ delta
            above = goal_tcp.copy()
            above[2] = max(CARRY_H, float(goal_tcp[2]) + clearance)
            res = ctx.ik.solve(above, R, q0, extra_seeds=(ctx.arm.home_q,), max_iters=100)
            if res.ok:
                options.append((rank, float(np.abs(res.q - q0).max()), R, goal_tcp, above, res))
        for _, _, R, goal_tcp, above, res in sorted(options, key=lambda o: (o[0], o[1])):
            down = cartesian_path(ctx, above, goal_tcp, R, res.q)
            if down is None:
                continue
            if not can_lift_clear(ctx, goal_tcp, R, down[-1]):
                continue
            if runs_into_itself(ctx, down) or not lift_free_of_itself(ctx, goal_tcp, R, down[-1]):
                continue
            yield R, goal_tcp, above, res


def pick(
    ctx: SkillContext,
    obj: str,
    grasp: GraspSpec | None = None,
    speed: float = 1.0,
) -> SkillGen:
    """Grasp a static Duplo brick on the table/buffer and lift it to CARRY_H."""
    o_cfg = next(o for o in ctx.scene.cfg.objects if o.name == obj)
    is_square = o_cfg.studs[0] == o_cfg.studs[1]
    if grasp is not None:
        candidates = [grasp]
    elif is_square:
        candidates = [
            GraspSpec(0.0, False, False),
            GraspSpec(0.0, True, False),
            GraspSpec(0.0, False, True),
            GraspSpec(0.0, True, True),
        ]
    else:
        candidates = [GraspSpec(0.0, False, False), GraspSpec(0.0, True, False)]

    p_obj, R_obj = object_frame(ctx, obj)
    og = object_geoms(ctx.scene, obj) | supports(ctx.scene, obj)

    # Open jaws to GRIPPER_OPEN (63 mm gap, >2x Duplo width) BEFORE probing candidates
    # so CollisionChecker inspects the true open jaw geometry and avoids sweeping neighbours.
    yield from set_gripper(ctx, GRIPPER_OPEN, 0.12)

    chosen = None
    best_score = (99, float("inf"))
    q0 = ctx.arm.q(ctx.data)
    away_xy = p_obj[:2] - pan_xy(ctx, ctx.arm.name)
    other_arm_geoms = {
        g for n, a in ctx.scene.arms.items() if n != ctx.arm.name for g in a.geom_ids
    }
    og_static = og | other_arm_geoms
    for cand in candidates:
        hw = grip_half_width(ctx.scene, obj, cand.quarter_turn)
        point, R = grasp_target(p_obj, R_obj, cand, hw)
        planned = plan_pregrasp(ctx.ik, point, R, q0, ctx.arm.home_q)
        if planned is None:
            continue
        pre_h, pre = planned
        start, q_start = approach_point(ctx, point, R, pre_h, pre.q)
        down = cartesian_path(ctx, start + np.array([0.0, 0.0, pre_h]), start, R, q_start)
        if down is None:
            continue
        seat = cartesian_path(ctx, start, point, R, down[-1], n=3) if start is not point else None
        full_down = down if seat is None else np.vstack([down, seat[1:]])
        if runs_into_itself(ctx, q_start[None], og) or runs_into_itself(ctx, full_down, og):
            continue
        # Rank grasps: 0 = clear of everything, 1 = clear of static scene/belt/bricks
        # (only transient partner arm in the way), 2 = hits static obstacle.
        static_clear = (
            ctx.motion.pose_clear(ctx.arm.name, q_start, og_static)
            and ctx.motion.path_clear(ctx.arm.name, full_down, og_static)
        )
        all_clear = (
            static_clear
            and ctx.motion.pose_clear(ctx.arm.name, q_start, og)
            and ctx.motion.path_clear(ctx.arm.name, full_down, og)
        )
        clear_rank = 0 if all_clear else (1 if static_clear else 2)
        # Small bonus for keeping wrist camera (+y_tcp) facing away from the shoulder.
        cam_away = float(R[0, 1] * away_xy[0] + R[1, 1] * away_xy[1])
        cost = float(np.abs(q_start - q0).max()) - (0.3 if cam_away > 0 else 0.0)
        score = (clear_rank, cost)
        if score < best_score:
            best_score = score
            chosen = (point, R, pre_h, pre.q, start, q_start)

    if chosen is None:
        return Outcome(Result.FAIL_IK, f"no reachable top-down grasp for {obj}")

    point, R, pre_h, pre_q, start, q_start = chosen
    if out := (
        yield from move_to_pose(ctx, start + np.array([0.0, 0.0, pre_h]), R, q_start, speed=speed)
    ):
        return out
    ctx.motion.progress(ctx.arm.name, "at_work")
    if out := (yield from descend_to_grasp(ctx, point, R, pre_h, pre_q, og, speed)):
        return out
    yield from close_grip(ctx, lambda: ctx.preds.holding(ctx.arm.name, obj))
    if not ctx.preds.holding(ctx.arm.name, obj):
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
        yield from vertical_move(ctx, R, pre_h, og, speed)
        return Outcome(Result.FAIL_GRASP_MISSED, f"jaws closed on {obj} without two-sided contact")
    ctx.motion.progress(ctx.arm.name, "grasped")
    lift_dz = max(0.04, CARRY_H - float(point[2]))
    if out := (yield from vertical_move(ctx, R, lift_dz, og, 0.6 * speed)):
        return out
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"lost {obj} while lifting")
    ctx.motion.progress(ctx.arm.name, "lifted")
    return Outcome(Result.SUCCESS)


def place_staging(
    ctx: SkillContext,
    obj: str,
    zone_name: str,
    spot_xy: tuple[float, float],
    target_yaw: float = 0.0,
    speed: float = 1.0,
) -> SkillGen:
    """Place a held Duplo brick cleanly onto a staging buffer spot aligned to `target_yaw`."""
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"not holding {obj}")

    o_cfg = next(o for o in ctx.scene.cfg.objects if o.name == obj)
    og = {ctx.geom(obj)}
    p_obj, R_obj = object_frame(ctx, obj)
    goal_obj = np.array([float(spot_xy[0]), float(spot_xy[1]), o_cfg.half_size[2] + 0.003])
    turn = target_yaw - math.atan2(float(R_obj[1, 0]), float(R_obj[0, 0]))
    per = bricks.period(o_cfg.studs)
    choice = next(place_poses(ctx, p_obj, goal_obj, align=turn, period=per, free=False), None)
    if choice is None:
        choice = next(place_poses(ctx, p_obj, goal_obj, align=turn, period=per, free=True), None)
    if choice is None:
        return Outcome(Result.FAIL_IK, f"cannot reach staging spot {spot_xy} in {zone_name}")

    R, goal_tcp, above, ik_above = choice
    if out := (yield from move_to_pose(ctx, above, R, ik_above.q, speed=speed, ignore=og)):
        return out
    ctx.motion.progress(ctx.arm.name, "at_work")
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"lost {obj} moving to {zone_name}")

    # Re-aim from where the brick actually hangs now to keep buffer spots crisp.
    here = ctx.arm.tcp(ctx.data)[0]
    p_now = object_frame(ctx, obj)[0]
    target_tcp = here + (goal_obj - p_now)
    down = cartesian_path(ctx, here, target_tcp, R, ctx.arm.q(ctx.data))
    if down is None:
        down = cartesian_path(ctx, above, goal_tcp, R, ik_above.q)
    if down is None:
        return Outcome(Result.FAIL_IK, f"staging descent to {zone_name} unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.55 * speed, ignore=og)):
        return out
    yield from open_grip(ctx, GRIPPER_OPEN)
    ctx.motion.progress(ctx.arm.name, "released")
    # Step fixed jaw slightly clear before lifting so we don't nudge the brick.
    here = ctx.arm.tcp(ctx.data)[0]
    off = cartesian_path(ctx, here, here - GAP_CLEAR * R[:, 0], R, ctx.arm.q(ctx.data), n=3)
    if off is not None:
        yield from move_path(ctx, off[1:], speed=0.35 * speed, ignore=og, wait_timeout=1.0)
    if out := (yield from lift_clear(ctx, R, og, speed)):
        return out
    ctx.motion.progress(ctx.arm.name, "lifted")
    yield from hold(ctx, 0.2)
    if ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_PLACE, f"{obj} still stuck in gripper")
    if not ctx.preds.in_zone(obj, zone_name):
        return Outcome(Result.FAIL_PLACE, f"{obj} did not land inside {zone_name}")
    return Outcome(Result.SUCCESS)


def home(ctx: SkillContext, speed: float = 1.0) -> SkillGen:
    held = {ctx.geom(o) for o in ctx.scene.object_names() if ctx.preds.holding(ctx.arm.name, o)}
    if not held:
        ctx.arm.set_targets(ctx.data, grip=GRIPPER_OPEN)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=held)):
        return out
    return Outcome(Result.SUCCESS)
