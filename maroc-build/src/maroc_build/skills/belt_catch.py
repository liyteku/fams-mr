"""Yaw-aware moving Duplo brick catching from the conveyor belt.

Supports both 2x2 and 2x4 Duplo bricks at arbitrary yaw on the belt, driven either by:
- a `BeltBrick` perception measurement + `BeltSensor` (zero ground-truth peeking: plans
  pose, yaw, and intercept timing purely from sensor detections + constant-velocity
  dead-reckoning during arm occlusion), OR
- a legacy MuJoCo object name for unit tests.
"""

from __future__ import annotations

import numpy as np

from maroc_build.perception.belt_sensor import BeltBrick, BeltSensor
from maroc_build.sim.arm import GRIPPER_OPEN, GRIPPER_WIDE
from maroc_build.sim.bricks import brick_half
from maroc_build.sim.ik import top_down_frame
from maroc_build.sim.reach import ReachMap
from maroc_build.sim.scene import Scene
from maroc_build.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc_build.skills.motion import (
    MIN_DURATION,
    V_MAX,
    cartesian_path,
    move_path,
    move_to_pose,
    set_gripper,
)
from maroc_build.skills.pick_place import (
    CARRY_H,
    CLOSE_TIME,
    GRASP_Z_OFFSET,
    OPEN_TIME,
    fixture_geoms,
    grip_shift,
    horizontal,
    lift_clear,
    object_frame,
    pan_xy,
    plan_pregrasp,
    rot_z,
    runs_into_itself,
    vertical_move,
)

CATCH_READY = 2.6         # s to move into ready position over belt
CATCH_LEAD = 0.8          # s extra buffer before brick arrival
CATCH_CLOSE_AT = 0.004    # m short of TCP x when jaws start closing (tunnel mode)
CATCH_LIFT = 0.095        # m TCP height after lifting off belt
CATCH_BACK = (0.07, 0.05, 0.03)
TUNNEL_SIN_MAX_2X2 = 0.36 # |sin(yaw)| <= 0.36 (~21 deg) for 2x2 -> tunnel wait
TUNNEL_SIN_MAX_2X4 = 0.14 # |sin(yaw)| <= 0.14 (~8 deg) for 2x4 -> else hover-and-dive
DIVE_HOVER = 0.036        # m hover height for hover-and-dive intercept
DIVE_CLOSE_LEAD_S = 0.14  # s lead for jaw closing contact during hover-and-dive
BELT_MARGIN_MIN = 0.015   # m reach margin required along catch stretch
JAW_TUNNEL_EXTRA = 0.003  # m extra shift away from fixed jaw so moving brick never clips it
SENSOR_POLL_DT = 0.10     # s interval between live sensor refreshes during wait


def belt_window(scene: Scene, reach: ReachMap, margin: float = BELT_MARGIN_MIN) -> tuple[float, float] | None:
    """Reachable x stretch [x_lo, x_hi] along the conveyor belt for one arm."""
    belt = scene.cfg.belt
    if belt is None:
        return None
    z_low = belt.top + 0.014
    z_high = belt.top + 0.055
    xs = np.linspace(belt.x_start + 0.03, belt.x_end - 0.03, 120)
    ok = [
        float(x)
        for x in xs
        if min(reach.margin((float(x), belt.y), z_low), reach.margin((float(x), belt.y), z_high))
        >= margin
    ]
    if not ok:
        return None
    return ok[0], ok[-1]


def _closing_candidates(
    R_obj: np.ndarray, is_square: bool, away_xy: np.ndarray
) -> list[np.ndarray]:
    """Candidate closing directions across the brick's narrow side (or either side for 2x2).

    Ordered so directions closest to +/-y (tunnel along belt +x) come first, and among
    equal alignments the sign that points the wrist camera (+y_tcp = up x closing) AWAY
    from the arm's own shoulder comes first.
    """
    y_axis = horizontal(R_obj[:, 1])
    dirs = [y_axis, -y_axis]
    if is_square:
        x_axis = horizontal(R_obj[:, 0])
        dirs += [x_axis, -x_axis]
    sin_lim = TUNNEL_SIN_MAX_2X2 if is_square else TUNNEL_SIN_MAX_2X4

    def score(d: np.ndarray) -> tuple[int, float]:
        tunnel_rank = 0 if abs(float(d[0])) <= sin_lim else 1
        cam_away = float(-d[1] * away_xy[0] + d[0] * away_xy[1])
        return (tunnel_rank, -cam_away)

    dirs.sort(key=score)
    return dirs


def _belt_brick_geoms(ctx: SkillContext) -> set[int]:
    """Geoms of unheld bricks currently riding on the belt surface (ignored during jaw descent)."""
    belt = ctx.scene.cfg.belt
    if belt is None:
        return set()
    out: set[int] = set()
    for o in ctx.scene.cfg.objects:
        if o.studs == (0, 0):
            continue
        p = ctx.preds.obj_pos(o.name)
        if abs(float(p[1]) - belt.y) < 0.08 and float(p[2]) >= belt.top - 0.02:
            out.add(ctx.geom(o.name))
    return out


def catch_from_belt(
    ctx: SkillContext,
    obj: str,
    x_intercept: float,
    speed: float = 1.0,
    *,
    target: BeltBrick | None = None,
    sensor: BeltSensor | None = None,
) -> SkillGen:
    """Catch a moving Duplo brick on the belt around `x_intercept`.

    When `target` (`BeltBrick`) is provided, all planning and timing rely exclusively on
    the sensor track (plus dead-reckoning under arm occlusion), and `Outcome.detail`
    returns the physically grasped brick ID confirmed by jaw contact.
    """
    belt = ctx.scene.cfg.belt
    if belt is None:
        return Outcome(Result.FAIL_IK, "no conveyor belt in scene")

    if target is not None:
        studs = target.studs
        half_sz = brick_half(studs)
        is_square = studs[0] == studs[1]
        hw = float(half_sz[1])
        half_x = float(half_sz[0])
        half_z = float(half_sz[2])
        y_track = float(target.y)
        R_obj = rot_z(float(target.yaw))
        ignore = fixture_geoms(ctx.scene, belt.name) | _belt_brick_geoms(ctx)
        track_state = [target, ctx.now()]

        def estimate_x() -> tuple[float, bool]:
            t_now = ctx.now()
            last_b, last_poll = track_state
            if sensor is not None and t_now - last_poll >= SENSOR_POLL_DT:
                track_state[1] = t_now
                # Refresh from sensor while brick is still upstream of the arm's shadow.
                x_pred = last_b.x + last_b.vx * (t_now - last_b.timestamp)
                if x_pred < x_intercept - 0.06:
                    best_match: BeltBrick | None = None
                    best_dist = 0.045
                    for cand in sensor.detect(t_now):
                        if cand.obj_id == last_b.obj_id:
                            best_match = cand
                            break
                        if cand.studs == last_b.studs:
                            dist = abs(cand.x - x_pred) + abs(cand.y - last_b.y)
                            if dist < best_dist:
                                best_dist = dist
                                best_match = cand
                    if best_match is not None:
                        track_state[0] = best_match
                        last_b = best_match
            x_est = last_b.x + last_b.vx * (t_now - last_b.timestamp)
            alive = x_est <= belt.x_end + 0.04
            return float(x_est), alive
    else:
        o_cfg = next(o for o in ctx.scene.cfg.objects if o.name == obj)
        is_square = o_cfg.studs[0] == o_cfg.studs[1]
        hw = float(o_cfg.half_size[1])
        half_x = float(o_cfg.half_size[0])
        half_z = float(o_cfg.half_size[2])
        p0, R_obj = object_frame(ctx, obj)
        y_track = float(p0[1])
        ignore = {ctx.geom(obj)} | fixture_geoms(ctx.scene, belt.name)

        def estimate_x() -> tuple[float, bool]:
            p = object_frame(ctx, obj)[0]
            alive = not (p[2] < belt.top - 0.02 or abs(p[1] - y_track) > 0.03)
            return float(p[0]), alive

    z_grasp = belt.top + half_z + GRASP_Z_OFFSET
    away_xy = np.array([x_intercept, y_track]) - pan_xy(ctx, ctx.arm.name)

    # Pick the best feasible, self-collision-free closing orientation for this brick's yaw.
    chosen = None
    q0 = ctx.arm.q(ctx.data)
    sin_lim = TUNNEL_SIN_MAX_2X2 if is_square else TUNNEL_SIN_MAX_2X4
    for closing in _closing_candidates(R_obj, is_square, away_xy):
        R = top_down_frame(closing)
        tunnel_ok = abs(float(closing[0])) <= sin_lim
        shift = (grip_shift(hw) + JAW_TUNNEL_EXTRA) if tunnel_ok else 0.018
        point = np.array([x_intercept, y_track, z_grasp]) - shift * closing
        if tunnel_ok:
            planned = plan_pregrasp(ctx.ik, point, R, q0, ctx.arm.home_q)
            if planned is None:
                continue
            pre_h, pre = planned
        else:
            pre_h = DIVE_HOVER
            res = ctx.ik.solve(
                point + np.array([0.0, 0.0, pre_h]), R, q0, extra_seeds=(ctx.arm.home_q,)
            )
            if not res.ok:
                continue
            pre = res
        down = cartesian_path(ctx, point + np.array([0.0, 0.0, pre_h]), point, R, pre.q, n=5)
        if down is None:
            continue
        if runs_into_itself(ctx, pre.q[None], ignore) or runs_into_itself(ctx, down, ignore):
            continue
        chosen = (tunnel_ok, closing, point, R, pre_h, pre, down)
        break

    if chosen is None:
        return Outcome(Result.FAIL_IK, f"cannot catch {obj} at x={x_intercept:.2f}")

    tunnel_ok, closing, point, R, pre_h, pre, down = chosen
    yield from set_gripper(ctx, GRIPPER_WIDE, 0.1)

    if out := (
        yield from move_to_pose(
            ctx, point + np.array([0.0, 0.0, pre_h]), R, pre.q, speed=speed, ignore=ignore
        )
    ):
        return out

    if target is not None:
        ignore = fixture_geoms(ctx.scene, belt.name) | _belt_brick_geoms(ctx)

    if tunnel_ok:
        x_now, alive = estimate_x()
        if not alive:
            return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} left the belt before descent")
        min_lead = half_x + 0.018
        if x_now > x_intercept - min_lead:
            if x_now > x_intercept - 0.005:
                return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} arrived before descent")
            tunnel_ok = False

    v_est = target.vx if target is not None and target.vx > 0.005 else belt.speed
    x_init_est, _ = estimate_x()
    wait_deadline = ctx.now() + max(4.5, (x_intercept - x_init_est) / max(v_est, 0.01) + 3.0)

    if tunnel_ok:
        if out := (yield from move_path(ctx, down[1:], speed=0.65 * speed, ignore=ignore)):
            return out
        ctx.motion.progress(ctx.arm.name, "at_work")
        while True:
            x_now, alive = estimate_x()
            if x_now >= x_intercept - CATCH_CLOSE_AT:
                break
            if not alive or ctx.now() > wait_deadline:
                yield from vertical_move(ctx, R, pre_h, ignore, speed)
                return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} left belt or timed out before arrival")
            yield
    else:
        ctx.motion.progress(ctx.arm.name, "at_work")
        length = float(np.abs(np.diff(down, axis=0)).max(axis=1).sum())
        t_descend = max(MIN_DURATION, length / (V_MAX * max(0.8 * speed, 0.05)))
        trigger_x = x_intercept - v_est * (t_descend + DIVE_CLOSE_LEAD_S)
        while True:
            x_now, alive = estimate_x()
            if x_now >= trigger_x:
                break
            if not alive or ctx.now() > wait_deadline:
                return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} left belt or timed out before dive")
            yield
        x_now, _ = estimate_x()
        if x_now > x_intercept + 0.018:
            return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} passed x={x_intercept:.2f} before dive")
        if out := (
            yield from move_path(
                ctx, down[1:], speed=0.8 * speed, ignore=ignore, wait_timeout=1.0, settle=True
            )
        ):
            return out

    # Close for the full CLOSE_TIME on moving catches so the brick centers firmly.
    yield from set_gripper(ctx, ctx.arm.grip_closed, CLOSE_TIME)
    held = ctx.preds.held_object(ctx.arm.name)
    if held is None or (target is None and held != obj):
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
        yield from vertical_move(ctx, R, pre_h, ignore, speed)
        return Outcome(Result.FAIL_GRASP_MISSED, f"jaws missed moving {obj}")
    ctx.motion.progress(ctx.arm.name, "grasped")

    ignore_held = ignore | {ctx.geom(held)}
    if out := (
        yield from lift_clear(
            ctx, R, ignore_held, 0.50 * speed, (CATCH_LIFT - float(point[2]), CARRY_H - float(point[2]))
        )
    ):
        return out
    # Pull smoothly back towards this arm's own base so the belt stays clear for following bricks.
    p = ctx.arm.tcp(ctx.data)[0]
    u = horizontal(np.append(pan_xy(ctx, ctx.arm.name) - p[:2], 0.0))
    for dist in CATCH_BACK:
        path = cartesian_path(ctx, p, p + dist * u, R, ctx.arm.q(ctx.data), n=4)
        if path is not None and not runs_into_itself(ctx, path, ignore_held):
            if out := (yield from move_path(ctx, path[1:], speed=0.55 * speed, ignore=ignore_held)):
                return out
            break
    if not ctx.preds.holding(ctx.arm.name, held):
        return Outcome(Result.FAIL_DROPPED, f"dropped {held} after lifting off belt")
    ctx.motion.progress(ctx.arm.name, "lifted")
    return Outcome(Result.SUCCESS, detail=held)
