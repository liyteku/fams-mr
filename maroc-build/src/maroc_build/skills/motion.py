"""Motion primitives shared by all fixed-base SO101 skills.

Every arm motion goes through `move_path`: the joint path is submitted to the
MotionBus for space-time collision precheck (`check_timed`) and reservation,
then streamed to the position servos with a minimum-jerk time law.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from maroc_build.skills.base import Outcome, Result, SkillContext

V_MAX = 1.4             # rad/s, fastest joint at speed=1
MIN_DURATION = 0.35     # s per segment
SETTLE_TOL = 0.02       # rad
SETTLE_TIMEOUT = 0.5    # s
RETRY_PERIOD = 0.16     # s between reservation attempts
REPLAN_AFTER = 0.8      # s before choosing an alternative route
HOME_AFTER = 2.5        # s to wait for moving neighbours before homing first


def min_jerk(s: float) -> float:
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def joint_path(q0: np.ndarray, q1: np.ndarray, n: int = 12) -> np.ndarray:
    return np.linspace(q0, q1, n)


def cartesian_path(
    ctx: SkillContext,
    p0: np.ndarray,
    p1: np.ndarray,
    R: np.ndarray,
    q_seed: np.ndarray,
    n: int = 6,
) -> np.ndarray | None:
    """Straight TCP line from p0 to p1 at fixed orientation R, as joint samples."""
    qs = [np.asarray(q_seed, dtype=float)]
    q = qs[0]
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
    return path[i] * (1.0 - a) + path[i + 1] * a


def hold(ctx: SkillContext, seconds: float):
    for _ in range(max(1, round(seconds / ctx.motion.dt))):
        yield


def set_gripper(ctx: SkillContext, target: float, seconds: float = 0.4):
    ctx.arm.set_targets(ctx.data, grip=target)
    yield from hold(ctx, seconds)


def move_path(
    ctx: SkillContext,
    path: np.ndarray,
    *,
    speed: float = 1.0,
    ignore: set[int] = frozenset(),
    wait_timeout: float = 6.0,
    on_reserved=None,
    settle: bool = True,
):
    """Reserve and execute a joint path. Returns None on success or an Outcome."""
    arm, motion = ctx.arm, ctx.motion
    path = np.vstack([arm.q(ctx.data)[None], np.asarray(path, dtype=float)])
    length = float(np.abs(np.diff(path, axis=0)).max(axis=1).sum())
    duration = max(MIN_DURATION, length / (V_MAX * max(speed, 0.05)))
    t0 = ctx.now()
    while True:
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
    if settle:
        goal = path[-1]
        for _ in range(math.ceil(SETTLE_TIMEOUT / motion.dt)):
            if float(np.abs(arm.q(ctx.data) - goal).max()) < SETTLE_TOL:
                break
            yield
    motion.release(arm.name)
    return None


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(q0, np.ascontiguousarray(R0).ravel())
    mujoco.mju_mat2Quat(q1, np.ascontiguousarray(R1).ravel())
    if float(q0 @ q1) < 0.0:
        q1 = -q1
    theta = math.acos(min(1.0, float(q0 @ q1)))
    if theta < 1e-6:
        q = q0
    else:
        q = (math.sin((1.0 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
    return R.reshape(3, 3)


def pose_path(
    ctx: SkillContext, p1: np.ndarray, R1: np.ndarray, q_goal: np.ndarray, n: int = 10
) -> np.ndarray:
    """Straight TCP line to (p1, R1) with orientation slerp; falls back to joint lerp."""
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


def _lift_then(ctx: SkillContext, q_goal: np.ndarray, height: float = 0.04) -> np.ndarray | None:
    p0, R0 = ctx.arm.tcp(ctx.data)
    up = cartesian_path(ctx, p0, p0 + np.array([0.0, 0.0, height]), R0, ctx.arm.q(ctx.data), n=3)
    if up is None:
        return None
    return np.vstack([up, joint_path(up[-1], q_goal)[1:]])


def _staged(q0: np.ndarray, q1: np.ndarray, roll_first: bool) -> np.ndarray:
    mid = q0.copy()
    if roll_first:
        mid[-1] = q1[-1]
    else:
        mid[:-1] = q1[:-1]
    return np.vstack([joint_path(q0, mid, 8), joint_path(mid, q1, 8)[1:]])


def _swing(q0: np.ndarray, q1: np.ndarray, pan_first: bool) -> np.ndarray:
    mid = q0.copy()
    if pan_first:
        mid[0] = q1[0]
    else:
        mid[1:] = q1[1:]
    return np.vstack([joint_path(q0, mid, 8), joint_path(mid, q1, 8)[1:]])


def joint_ways(q0: np.ndarray, q1: np.ndarray) -> list[np.ndarray]:
    return [
        joint_path(q0, q1),
        _staged(q0, q1, roll_first=True),
        _staged(q0, q1, roll_first=False),
        _swing(q0, q1, pan_first=True),
        _swing(q0, q1, pan_first=False),
    ]


def _route(ctx: SkillContext, options, ignore, q_goal: np.ndarray) -> np.ndarray:
    first = None
    q_now = ctx.arm.q(ctx.data)[None]
    for make in options:
        path = make()
        if path is None:
            continue
        if first is None:
            first = path
        submitted = np.vstack([q_now, path])
        if ctx.motion.path_clear(ctx.arm.name, submitted, set(ignore)):
            return path
    planned = ctx.motion.plan_around(ctx.arm.name, q_goal, set(ignore))
    return planned if planned is not None else first


def _home_first(ctx: SkillContext, path: np.ndarray, ignore) -> bool:
    if not ctx.motion.cfg.concurrent:
        return False
    # Never flip up to TUCKED_HOME while carrying a brick (gripper points skywards and drops it).
    if ctx.preds.held_object(ctx.arm.name) is not None:
        return False
    q0 = ctx.arm.q(ctx.data)
    if float(np.abs(q0 - ctx.arm.home_q).max()) < 0.05:
        return False
    hits = ctx.motion.path_hits(ctx.arm.name, np.vstack([q0[None], path]), set(ignore))
    return hits is not None and not (hits & set(ctx.scene.arms) - {ctx.arm.name})


def _moving_in_the_way(ctx: SkillContext, options, ignore) -> bool:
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


def _options_to_q(ctx: SkillContext, q: np.ndarray):
    q0 = ctx.arm.q(ctx.data)
    return (
        lambda: joint_path(q0, q),
        lambda: pose_path(ctx, *ctx.ik.fk(q), q),
        lambda: _lift_then(ctx, q),
        lambda: _staged(q0, q, roll_first=True),
        lambda: _staged(q0, q, roll_first=False),
        lambda: _swing(q0, q, pan_first=True),
        lambda: _swing(q0, q, pan_first=False),
    )


def _options_to_pose(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray):
    q0 = ctx.arm.q(ctx.data)
    return (
        lambda: pose_path(ctx, p, R, q_goal),
        lambda: joint_path(q0, q_goal),
        lambda: _lift_then(ctx, q_goal),
        lambda: _staged(q0, q_goal, roll_first=True),
        lambda: _staged(q0, q_goal, roll_first=False),
        lambda: _swing(q0, q_goal, pan_first=True),
        lambda: _swing(q0, q_goal, pan_first=False),
    )


def _move_chained(ctx: SkillContext, route, options, kw):
    ignore = kw.get("ignore", ())
    total = kw.get("wait_timeout", 6.0)
    rest = {k: v for k, v in kw.items() if k != "wait_timeout"}
    t0 = ctx.now()
    while True:
        path = route()
        if _home_first(ctx, path, ignore):
            if ctx.now() - t0 < HOME_AFTER and _moving_in_the_way(ctx, options(), ignore):
                yield from hold(ctx, 2 * RETRY_PERIOD)
                continue
            home_route = _route(ctx, _options_to_q(ctx, ctx.arm.home_q), ignore, ctx.arm.home_q)
            if out := (yield from move_path(ctx, home_route, **kw)):
                return out
            path = route()
        left = total - (ctx.now() - t0)
        out = yield from move_path(
            ctx, path, wait_timeout=max(0.0, min(REPLAN_AFTER, left)), **rest
        )
        if out is None or out.result != Result.FAIL_COLLISION_PRED or ctx.now() - t0 >= total:
            return out


def move_to_q(ctx: SkillContext, q: np.ndarray, **kw):
    ignore = kw.get("ignore", ())
    if ctx.motion.cfg.concurrent:
        return (
            yield from _move_chained(
                ctx,
                lambda: _route(ctx, _options_to_q(ctx, q), ignore, q),
                lambda: _options_to_q(ctx, q),
                kw,
            )
        )
    path = _route(ctx, _options_to_q(ctx, q), ignore, q)
    return (yield from move_path(ctx, path, **kw))


def move_to_pose(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q_goal: np.ndarray, **kw):
    ignore = kw.get("ignore", ())
    if ctx.motion.cfg.concurrent:
        return (
            yield from _move_chained(
                ctx,
                lambda: _route(ctx, _options_to_pose(ctx, p, R, q_goal), ignore, q_goal),
                lambda: _options_to_pose(ctx, p, R, q_goal),
                kw,
            )
        )
    path = _route(ctx, _options_to_pose(ctx, p, R, q_goal), ignore, q_goal)
    return (yield from move_path(ctx, path, **kw))


def wait_stable(ctx: SkillContext, cond, hold_time: float, timeout: float):
    """Wait until cond() holds continuously for hold_time (or timeout)."""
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
    """Hold position until cond() becomes true (or timeout)."""
    t0 = ctx.now()
    while not cond():
        if ctx.now() - t0 > timeout:
            return False
        yield
    return True
