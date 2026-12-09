"""Motion primitives shared by all skills.

Every arm motion goes through `move_path`: the joint path is first submitted
to the coordinator for a collision / zone-lease precheck and reserved, then
streamed to the position servos with a minimum-jerk time law. If the
precheck fails the arm holds still and retries until `wait_timeout`.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from maroc.skills.base import Outcome, Result, SkillContext

V_MAX = 1.2           # rad/s, fastest joint at speed=1
MIN_DURATION = 0.4    # s per segment
SETTLE_TOL = 0.02     # rad
SETTLE_TIMEOUT = 0.6  # s
RETRY_PERIOD = 0.2    # s between reservation attempts
REPLAN_AFTER = 1.0    # s a way may stay held back before concurrent execution chooses again
HOME_AFTER = 3.0      # s concurrent execution waits for other arms to settle before going home


def min_jerk(s: float) -> float:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def joint_path(q0: np.ndarray, q1: np.ndarray, n: int = 12) -> np.ndarray:
    return np.linspace(q0, q1, n)


def cartesian_path(ctx: SkillContext, p0: np.ndarray, p1: np.ndarray, R: np.ndarray,
                   q_seed: np.ndarray, n: int = 6) -> np.ndarray | None:
    """Straight TCP line from p0 to p1 at fixed orientation R, as joint samples."""
    qs = [q_seed]
    q = q_seed
    for s in np.linspace(0.0, 1.0, n)[1:]:
        res = ctx.ik.solve(p0 + (p1 - p0) * s, R, q)
        if not res.ok:
            return None
        q = res.q
        qs.append(q)
    return np.array(qs)


def _sample(path: np.ndarray, s: float) -> np.ndarray:
    x = s * (len(path) - 1)
    i = min(int(math.floor(x)), len(path) - 2)
    a = x - i
    return path[i] * (1 - a) + path[i + 1] * a


def hold(ctx: SkillContext, seconds: float):
    for _ in range(max(1, round(seconds / ctx.motion.dt))):
        yield


def set_gripper(ctx: SkillContext, target: float, seconds: float = 0.4):
    ctx.arm.set_targets(ctx.data, grip=target)
    yield from hold(ctx, seconds)


def move_path(ctx: SkillContext, path: np.ndarray, *, speed: float = 1.0,
              ignore: set[int] = frozenset(), wait_timeout: float = 6.0,
              on_reserved=None):
    """Reserve and execute a joint path. Returns None on success or a failure
    `Outcome`. `on_reserved`, if given, is called once the motion is
    reserved, before it starts."""
    arm, motion = ctx.arm, ctx.motion
    path = np.vstack([arm.q(ctx.data)[None], np.asarray(path)])
    length = float(np.abs(np.diff(path, axis=0)).max(axis=1).sum())
    duration = max(MIN_DURATION, length / (V_MAX * max(speed, 0.05)))
    t0 = ctx.now()
    while True:
        # The duration lets concurrent execution check the motion in space
        # and time (Coordinator.reserve).
        report = motion.reserve(arm.name, path, set(ignore), duration=duration)
        if report.ok:
            break
        if ctx.now() - t0 > wait_timeout:
            return Outcome(Result.FAIL_COLLISION_PRED, report.summary())
        arm.set_targets(ctx.data, q=arm.targets(ctx.data)[0])
        yield from hold(ctx, RETRY_PERIOD)
    if on_reserved is not None:
        on_reserved()

    n = max(1, math.ceil(duration / motion.dt))
    for k in range(1, n + 1):
        arm.set_targets(ctx.data, q=_sample(path, min_jerk(k / n)))
        yield
    goal = path[-1]
    for _ in range(math.ceil(SETTLE_TIMEOUT / motion.dt)):
        if float(np.abs(arm.q(ctx.data) - goal).max()) < SETTLE_TOL:
            break
        yield
    motion.release(arm.name)
    return None


def _lift_then(ctx: SkillContext, q_goal: np.ndarray, height: float = 0.04) -> np.ndarray | None:
    """Raise the TCP straight up first, then joint-interpolate to q_goal."""
    p0, R0 = ctx.arm.tcp(ctx.data)
    up = cartesian_path(ctx, p0, p0 + [0.0, 0.0, height], R0, ctx.arm.q(ctx.data), n=3)
    if up is None:
        return None
    return np.vstack([up, joint_path(up[-1], q_goal)[1:]])


def _staged(q0: np.ndarray, q1: np.ndarray, roll_first: bool) -> np.ndarray:
    """Turn the wrist roll (last joint) on its own, before or after the rest:
    unwinding it while the arm is extended keeps the wrist camera away from
    the shoulder."""
    mid = q0.copy()
    if roll_first:
        mid[-1] = q1[-1]
    else:
        mid[:-1] = q1[:-1]
    return np.vstack([joint_path(q0, mid, 8), joint_path(mid, q1, 8)[1:]])


def joint_ways(q0: np.ndarray, q1: np.ndarray) -> list[np.ndarray]:
    """Ways from q0 to q1 that need no IK, best first: straight in joint
    space, then turning the wrist roll or the pan on its own first or last."""
    return [joint_path(q0, q1), _staged(q0, q1, roll_first=True),
            _staged(q0, q1, roll_first=False), _swing(q0, q1, pan_first=True),
            _swing(q0, q1, pan_first=False)]


def _swing(q0: np.ndarray, q1: np.ndarray, pan_first: bool) -> np.ndarray:
    """Turn the base (the pan, first joint) on its own, before or after the
    rest. From a tucked pose the gripper then swings round close to the base,
    instead of sweeping across the area in front of it on the way out to the
    side (or back in)."""
    mid = q0.copy()
    if pan_first:
        mid[0] = q1[0]
    else:
        mid[1:] = q1[1:]
    return np.vstack([joint_path(q0, mid, 8), joint_path(mid, q1, 8)[1:]])


# How far from the pan axis _tucked_swing pulls the TCP in, and how far it
# first turns the wrist roll, tried in order: within the top-down reach at
# carrying height (9 cm at 7 cm up) and short of a zone 14 cm in front of the
# base (swap3's S, seen from B). Pulled in, the wrist camera hits the arm's
# own shoulder at some rolls (at 10 cm at every roll); turning the roll moves
# it round, and the TCP, on the roll axis, stays put.
TUCKS = [(r, roll) for r in (0.13, 0.11) for roll in (0.0, math.pi / 2, -math.pi / 2, math.pi)]


def _tucked_swing(ctx: SkillContext, q_goal: np.ndarray, radius: float,
                  roll: float = 0.0) -> np.ndarray | None:
    """Turn the wrist roll by `roll`, pull the TCP in towards the base in a
    straight line, keeping its orientation (a held block stays level), turn
    the base there, then go out to q_goal. A swing from one side to the other
    that keeps clear of the area in front of the base: the other swings sweep
    the gripper across it at full reach, through a zone the step may not
    hold."""
    q_start = ctx.arm.q(ctx.data)
    q0 = q_start.copy()
    q0[4] = float(np.clip(q0[4] + roll, ctx.arm.lo[4], ctx.arm.hi[4]))
    p0, R0 = ctx.ik.fk(q0)
    ctx.ik.fk(ctx.arm.home_q)
    bx, by = ctx.ik.data.xanchor[ctx.arm.joint_ids[0]][:2]
    out = np.array([p0[0] - bx, p0[1] - by])
    r = float(np.linalg.norm(out))
    if r <= radius + 0.01:
        return None   # already in close: _swing does this
    z = min(max(float(p0[2]), 0.04), 0.07)
    p_in = np.array([bx + out[0] / r * radius, by + out[1] / r * radius, z])
    pull = cartesian_path(ctx, p0, p_in, R0, q0, n=5)
    if pull is None:
        return None
    turned = pull[-1].copy()
    turned[0] = q_goal[0]
    return np.vstack([joint_path(q_start, q0, 4), pull[1:], joint_path(pull[-1], turned, 8)[1:],
                      joint_path(turned, q_goal, 8)[1:]])


def _route(ctx: SkillContext, options, ignore, q_goal: np.ndarray, detours=()) -> np.ndarray:
    """The first candidate path (built lazily) that the precheck accepts right
    now. The alternatives matter near the base, where a long pan sweep can
    swing the wrist camera through the arm's own shoulder on one route but not
    another, and where it can cut across a zone the step does not hold (the
    lease check would then hold the arm until some other step leased the zone
    and let it go). Collision-free routes that keep out of such zones come
    first; then collision-free ones that would wait for a lease. If none is
    clear and what is in the way stays put (the arm itself, the static scene
    or an idle arm), search the joint space for a way round (RRT-Connect); if
    a busy arm is in the way, take the first route, and move_path waits for it
    to clear."""
    first = free = None
    q_now = ctx.arm.q(ctx.data)[None]
    for make in options:
        path = make()
        if path is None:
            continue
        if first is None:
            first = path
        # Probe exactly what move_path will submit (it starts from where the
        # arm is now), so that both checks see the samples the reservation
        # will.
        submitted = np.vstack([q_now, path])
        if ctx.motion.path_clear(ctx.arm.name, submitted, set(ignore)):
            if ctx.motion.zones_clear(ctx.arm.name, submitted):
                return path
            if free is None:
                free = path
    def detour() -> np.ndarray | None:
        for make in detours:
            path = make()
            if path is None:
                continue
            submitted = np.vstack([q_now, path])
            if (ctx.motion.path_clear(ctx.arm.name, submitted, set(ignore))
                    and ctx.motion.zones_clear(ctx.arm.name, submitted)):
                return path
        return None

    # The detours are tried only where every other way would stop the arm at
    # a zone the step does not hold: a collision-free route through it, or no
    # way at all but RRT-Connect's, through it or failing, round what stays
    # put. Where a busy arm is in the way, waiting for it stays the rule.
    if free is not None:
        way = detour()
        return way if way is not None else free
    planned = ctx.motion.plan_around(ctx.arm.name, q_goal, set(ignore))
    if planned is not None and ctx.motion.zones_clear(ctx.arm.name, np.vstack([q_now, planned])):
        return planned
    if detours and (planned is not None or ctx.motion.fixed_in_the_way(ctx.arm.name, q_goal,
                                                                       set(ignore))):
        way = detour()
        if way is not None:
            return way
    return planned if planned is not None else first


def _home_first(ctx: SkillContext, path: np.ndarray, ignore) -> bool:
    """Concurrent execution starts a step wherever the last one ended, not at
    home. Go home first when the way chosen from here is blocked and only by
    the arm itself or the scene (another arm can move, or be asked to): every
    step used to start from home."""
    if not getattr(ctx.motion, "chain", False):
        return False
    q0 = ctx.arm.q(ctx.data)
    if float(np.abs(q0 - ctx.arm.home_q).max()) < 0.05:
        return False
    hits = ctx.motion.path_hits(ctx.arm.name, np.vstack([q0[None], path]), set(ignore))
    return hits is not None and not (hits & set(ctx.scene.arms) - {ctx.arm.name})


def _options_to_q(ctx: SkillContext, q: np.ndarray):
    q0 = ctx.arm.q(ctx.data)
    return (lambda: joint_path(q0, q),
            lambda: pose_path(ctx, *ctx.ik.fk(q), q),
            lambda: _lift_then(ctx, q),
            lambda: _staged(q0, q, roll_first=True),
            lambda: _staged(q0, q, roll_first=False),
            lambda: _swing(q0, q, pan_first=True),
            lambda: _swing(q0, q, pan_first=False))


def _route_to_q(ctx: SkillContext, q: np.ndarray, ignore) -> np.ndarray:
    return _route(ctx, _options_to_q(ctx, q), ignore, q,
                  detours=[lambda t=t: _tucked_swing(ctx, q, *t) for t in TUCKS])


def move_to_q(ctx: SkillContext, q: np.ndarray, **kw):
    if getattr(ctx.motion, "chain", False):
        ignore = kw.get("ignore", ())
        return (yield from _move_chained(ctx, lambda: _route_to_q(ctx, q, ignore),
                                         lambda: _options_to_q(ctx, q), kw))
    path = _route_to_q(ctx, q, kw.get("ignore", ()))
    return (yield from move_path(ctx, path, **kw))


def _move_chained(ctx: SkillContext, route, options, kw):
    """Concurrent execution: the other arms keep moving, so a way chosen a
    moment ago may stay blocked (by an arm that has since stopped in it)
    while another has opened. Go by the way chosen now; if it is still held
    back after REPLAN_AFTER s, choose again, until wait_timeout in all. When
    every way runs into the arm itself or the scene, go home first
    (_home_first)."""
    ignore = kw.get("ignore", ())
    total = kw.get("wait_timeout", 6.0)
    rest = {k: v for k, v in kw.items() if k != "wait_timeout"}
    t0 = ctx.now()
    while True:
        path = route()
        if _home_first(ctx, path, ignore):
            if ctx.now() - t0 < HOME_AFTER and _moving_in_the_way(ctx, options(), ignore):
                # Another arm is still moving about: once it settles, a way
                # round it may be found (plan_around); wait and choose again.
                yield from hold(ctx, 2 * RETRY_PERIOD)
                continue
            if out := (yield from move_path(ctx, _route_to_q(ctx, ctx.arm.home_q, ignore), **kw)):
                return out
            path = route()
        left = total - (ctx.now() - t0)
        out = yield from move_path(ctx, path, wait_timeout=max(0.0, min(REPLAN_AFTER, left)),
                                   **rest)
        if out is None or out.result != Result.FAIL_COLLISION_PRED or ctx.now() - t0 >= total:
            return out


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(q0, np.ascontiguousarray(R0).ravel())
    mujoco.mju_mat2Quat(q1, np.ascontiguousarray(R1).ravel())
    if q0 @ q1 < 0:
        q1 = -q1
    theta = math.acos(min(1.0, float(q0 @ q1)))
    if theta < 1e-6:
        q = q0
    else:
        q = (math.sin((1 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
    return R.reshape(3, 3)


def pose_path(ctx: SkillContext, p1: np.ndarray, R1: np.ndarray, q_goal: np.ndarray,
              n: int = 10) -> np.ndarray:
    """Joint samples moving the TCP along a straight line to (p1, R1), with
    the orientation slerped. Unlike plain joint interpolation it cannot dip
    below both endpoints. Falls back to joint interpolation towards `q_goal`
    if some intermediate pose has no IK solution."""
    p0, R0 = ctx.arm.tcp(ctx.data)
    q = ctx.arm.q(ctx.data)
    qs = [q]
    for s in np.linspace(0.0, 1.0, n)[1:]:
        res = ctx.ik.solve(p0 + (p1 - p0) * s, _slerp(R0, R1, s), q, max_iters=100)
        if not res.ok:
            return joint_path(ctx.arm.q(ctx.data), q_goal)
        q = res.q
        qs.append(q)
    qs[-1] = q_goal
    return np.array(qs)


def _options_to_pose(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray):
    q0 = ctx.arm.q(ctx.data)
    return (lambda: pose_path(ctx, p, R, q_goal),
            lambda: joint_path(q0, q_goal),
            lambda: _lift_then(ctx, q_goal),
            lambda: _staged(q0, q_goal, roll_first=True),
            lambda: _staged(q0, q_goal, roll_first=False),
            lambda: _swing(q0, q_goal, pan_first=True),
            lambda: _swing(q0, q_goal, pan_first=False))


def _route_to_pose(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray,
                   ignore) -> np.ndarray:
    return _route(ctx, _options_to_pose(ctx, p, R, q_goal), ignore, q_goal,
                  detours=[lambda t=t: _tucked_swing(ctx, q_goal, *t) for t in TUCKS])


def _clear_now(ctx: SkillContext, path: np.ndarray, ignore) -> bool:
    q0 = ctx.arm.q(ctx.data)
    return ctx.motion.path_clear(ctx.arm.name, np.vstack([q0[None], path]), set(ignore))


def _moving_in_the_way(ctx: SkillContext, options, ignore) -> bool:
    """Is one of the ways (`options`) in the way of another arm that is
    moving on? Once it has, a way round it may open."""
    q0 = ctx.arm.q(ctx.data)[None]
    others = set(ctx.scene.arms) - {ctx.arm.name}
    for make in options:
        path = make()
        if path is None:
            continue
        hits = ctx.motion.path_hits(ctx.arm.name, np.vstack([q0, path]), set(ignore)) or set()
        if any(ctx.motion.moving_on(a) for a in hits & others):
            return True
    return False


def settle_stuck(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray,
                 ignore=()):
    """Concurrent execution: stuck_here, after waiting up to HOME_AFTER s for
    the other arms to settle while it is (a way round them may then be
    found). Generator; returns whether still stuck."""
    t0 = ctx.now()
    while stuck_here(ctx, p, R, q_goal, ignore):
        if ctx.now() - t0 >= HOME_AFTER or \
                not _moving_in_the_way(ctx, _options_to_pose(ctx, p, R, q_goal), ignore):
            return True
        yield from hold(ctx, 2 * RETRY_PERIOD)
    return False


def stuck_here(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray,
               ignore=()) -> bool:
    """Concurrent execution: is there no way from here to (p, R) that is
    clear, or that waiting for another arm would open (see _home_first)? A
    step that chose its target from here should then go home and choose
    again from there."""
    return _home_first(ctx, _route_to_pose(ctx, p, R, q_goal, ignore), ignore)


def move_to_pose(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray, **kw):
    """Prefer the straight TCP line; if it is blocked right now, fall back to
    joint interpolation, rising first, or turning the wrist roll separately
    (see _route)."""
    if getattr(ctx.motion, "chain", False):
        ignore = kw.get("ignore", ())
        return (yield from _move_chained(ctx, lambda: _route_to_pose(ctx, p, R, q_goal, ignore),
                                         lambda: _options_to_pose(ctx, p, R, q_goal), kw))
    path = _route_to_pose(ctx, p, R, q_goal, kw.get("ignore", ()))
    return (yield from move_path(ctx, path, **kw))


def wait_stable(ctx: SkillContext, cond, hold_time: float, timeout: float):
    """Wait until cond() has been true continuously for hold_time. Returns
    True on success, False if that did not happen within timeout."""
    t0 = ctx.now()
    since = None
    while ctx.now() - t0 <= timeout:
        if cond():
            since = ctx.now() if since is None else since
            if ctx.now() - since >= hold_time:
                return True
        else:
            since = None
        yield
    return False


def wait_until(ctx: SkillContext, cond, timeout: float):
    """Hold position until cond() is true. Returns True if it became true."""
    t0 = ctx.now()
    while not cond():
        if ctx.now() - t0 > timeout:
            return False
        yield
    return True
