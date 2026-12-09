"""Travelling along a rail.

An arm whose base rides a rail works the way a fixed arm does, from one
place on the rail at a time: before a step it chooses where on its rail to
do the step from (a station: the slide value of its carriage), moves its
carriage there with the arm folded up (or holding what it holds up and
close in), and only then starts the step. Every other skill therefore
works unchanged; IK, collision checks and the reach maps follow the
carriage (IKSolver.live, CollisionChecker._put, ReachMap.slide).

A travel is reserved like any motion (Coordinator.reserve with `slide`):
checked in space and time against the other arms, and, along its rail,
against the other carriages there, which keep their order and Rail.gap.
"""

from __future__ import annotations

import math

import numpy as np

from maroc.skills.base import Outcome, Result, SkillContext
from maroc.skills.motion import RETRY_PERIOD, hold, min_jerk, move_to_pose, move_to_q

V_RAIL = 0.20            # m/s, a carriage's average speed at speed=1
RAIL_MIN_DURATION = 0.6  # s, the shortest travel
ARRIVE_TOL = 0.004       # m
ARRIVE_TIMEOUT = 1.5     # s for the carriage to settle at the end
SLIDE_SAMPLE = 0.01      # m between a travel's reserved samples
# A station keeps everything the step works on this far inside the reach
# ring where it can (m), so the grasps and the ways in and out have room; a
# station that already does is where the arm stays.
COMFORT = 0.035
# ... and further out than this beyond the ring's inner edge: there IK still
# reaches, but the gripper folds back under the shoulder and hits it (a bar
# 9 cm in front of the pan axis, at the table).
INNER = 0.06
STAY = 0.015             # m: a station nearer than this to where the arm is
# Holding something, the arm travels with it raised and drawn in: the TCP
# this far out from the pan axis, at the highest of these heights it can.
TRAVEL_OUT = 0.13
TRAVEL_HEIGHTS = (0.15, 0.13, 0.11, 0.09)
TRAVEL_TIMEOUT = 12.0    # s a travel waits for its way along the rail


def slide_room(ctx_or_coord, arm: str) -> tuple[float, float]:
    """Where this arm's carriage may go now (slide values): its range, less
    what the other carriages on its rail need, where they are and where
    their reserved travels take them (Rail.gap from each)."""
    coord = getattr(ctx_or_coord, "motion", ctx_or_coord)
    scene = coord.scene
    me = scene.arms[arm]
    lo, hi = me.slide_lo, me.slide_hi
    if me.rail is None:
        return 0.0, 0.0
    gap = scene.cfg.rail(me.rail).gap
    for o in coord.rail_neighbours(arm):
        other = scene.arms[o]
        st = coord.bb.arms[o]
        xs = [other.mount.pos[0] + other.slide(scene.data)]
        if st.slides:
            xs += [other.mount.pos[0] + v for v in (st.slides[0], st.slides[-1])]
        if other.mount.pos[0] > me.mount.pos[0]:
            hi = min(hi, min(xs) - gap - me.mount.pos[0])
        else:
            lo = max(lo, max(xs) + gap - me.mount.pos[0])
    return lo, hi


def choose_station(reach_map, points, current: float, room: tuple[float, float],
                   want: list | None = None) -> tuple[float | None, float]:
    """The slide value to work on `points` ((x, y, z) each) from, within
    `room`, and the least margin it leaves them (m): where the arm stands if
    that keeps them all COMFORT inside its reach, else the nearest position
    that does, else the one with the most margin. `want`: further points
    to keep in reach too if a station can (the step after). None if no
    position in `room` reaches them all."""
    lo, hi = room
    if hi < lo - 1e-9:
        return None, -1.0
    ss = reach_map.slides()
    ss = np.unique(np.concatenate([ss[(ss >= lo) & (ss <= hi)], [np.clip(current, lo, hi)]]))

    def least(pts, inner: float = 0.0) -> np.ndarray:
        m = np.full(len(ss), np.inf)
        for p in pts:
            m = np.minimum(m, reach_map.margins(p, p[2], ss, inner=inner))
        return m

    m = least(points)
    if not (m >= 0.0).any():
        return None, float(m.max())
    for pts in ([*points, *want], points) if want else (points,):
        mm = least(pts, INNER)
        good = mm >= COMFORT
        if good.any():
            here = np.abs(ss - current) <= STAY
            if (good & here).any():
                return current, float(mm[good & here].max())
            i = int(np.argmin(np.where(good, np.abs(ss - current), np.inf)))
            return float(ss[i]), float(mm[i])
    m = np.where(m >= 0.0, least(points, INNER), -np.inf)
    i = int(np.argmax(m))
    cur = int(np.argmin(np.abs(ss - current)))
    if abs(ss[cur] - current) <= STAY and m[cur] >= 0.0 and m[cur] >= m[i] - 0.005:
        return current, float(m[cur])
    return float(ss[i]), float(m[i])


def _travel_pose(ctx: SkillContext, held: set[int]):
    """Fold up for a travel: home with an empty gripper; holding something,
    raised and drawn in over the arm's own side, the gripper as it is."""
    if not held:
        if float(np.abs(ctx.arm.q(ctx.data) - ctx.arm.home_q).max()) < 0.05:
            return None
        return (yield from move_to_q(ctx, ctx.arm.home_q, ignore=held))
    p, R = ctx.arm.tcp(ctx.data)
    pan = np.array(ctx.data.xanchor[ctx.arm.joint_ids[0]])
    out = np.array([math.cos(ctx.arm.mount.yaw), math.sin(ctx.arm.mount.yaw)])
    q0 = ctx.arm.q(ctx.data)
    for z in TRAVEL_HEIGHTS:
        if z < p[2] - 1e-3:
            continue
        goal = np.array([pan[0] + TRAVEL_OUT * out[0], pan[1] + TRAVEL_OUT * out[1], z])
        res = ctx.ik.solve(goal, R, q0, extra_seeds=(ctx.arm.home_q,), max_iters=120)
        if res.ok:
            return (yield from move_to_pose(ctx, goal, R, res.q, ignore=held))
    return None


def travel(ctx: SkillContext, s_goal: float, speed: float = 1.0,
           wait_timeout: float = TRAVEL_TIMEOUT):
    """Move the carriage to slide value `s_goal`, the arm folded up first
    (_travel_pose) and held as it is meanwhile. Returns None on success or a
    failure Outcome."""
    arm, motion = ctx.arm, ctx.motion
    s_goal = float(np.clip(s_goal, arm.slide_lo, arm.slide_hi))
    if abs(s_goal - arm.slide(ctx.data)) < ARRIVE_TOL:
        return None
    held = {ctx.geom(o) for o in ctx.scene.object_names() if ctx.preds.holding(arm.name, o)}
    if out := (yield from _travel_pose(ctx, held)):
        return out
    t0 = ctx.now()
    while True:
        s0 = arm.slide(ctx.data)
        dist = abs(s_goal - s0)
        n = max(2, int(math.ceil(dist / SLIDE_SAMPLE)) + 1)
        xs = np.linspace(s0, s_goal, n)
        q = arm.q(ctx.data)
        path = np.repeat(q[None], n, axis=0)
        duration = max(RAIL_MIN_DURATION, dist / (V_RAIL * max(speed, 0.05)))
        report = motion.reserve(arm.name, path, held, duration=duration, slide=xs)
        if report.ok:
            break
        if ctx.now() - t0 > wait_timeout:
            return Outcome(Result.FAIL_COLLISION_PRED, f"travel along the rail: {report.summary()}")
        yield from hold(ctx, RETRY_PERIOD)
    motion.progress(arm.name, "travelling")
    steps = max(1, math.ceil(duration / motion.dt))
    for k in range(1, steps + 1):
        arm.set_slide(ctx.data, s0 + (s_goal - s0) * min_jerk(k / steps))
        yield
    for _ in range(math.ceil(ARRIVE_TIMEOUT / motion.dt)):
        if abs(arm.slide(ctx.data) - s_goal) < ARRIVE_TOL:
            break
        yield
    motion.release(arm.name)
    return None


def work_point(ctx: SkillContext, thing: str, held: str | None = None,
               height: float | None = None) -> np.ndarray | None:
    """Where on `thing` (an object, fixture or zone) the TCP works: an
    object's centre to pick it up, the top of a fixture or object (plus half
    the height of `held`) to put something there, a zone's centre at
    `height` (default: the table, plus `held`)."""
    scene = ctx.scene
    objects = {o.name: o for o in scene.cfg.objects}
    fixtures = {f.name: f for f in scene.cfg.fixtures}
    half = objects[held].half_size[2] if held in objects else 0.0
    if thing in objects and thing != held:
        p = ctx.preds.obj_pos(thing)
        if held is None:
            return np.array([p[0], p[1], max(0.012, float(p[2]))])
        return np.array([p[0], p[1], float(p[2]) + objects[thing].half_size[2] + half])
    if thing in fixtures:
        fx = fixtures[thing]
        top = fx.pos[2] + (fx.size[1] if fx.kind == "cylinder" else fx.size[2])
        return np.array([fx.pos[0], fx.pos[1], top + half])
    try:
        zone = scene.zone(thing)
    except KeyError:
        return None
    z = height if height is not None else max(0.012, half)
    return np.array([zone.center[0], zone.center[1], z])
