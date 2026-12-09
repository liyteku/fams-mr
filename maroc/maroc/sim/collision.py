"""Kinematic collision prechecks on the margin-inflated checker model.

A path for one arm is checked against the configurations other arms have
reserved (their in-flight paths, or their current pose when idle). The check
is time-agnostic: every sample of the new path is tested against every
reserved sample of the other arms, which conservatively approximates the
swept volumes. Static scene geoms (fixtures, free objects at their current
pose) are checked too, except those passed in `ignore_geoms`.

Objects listed in `held` move rigidly with the gripper of the arm holding
them, and count as part of that arm: a held bar can collide with another
arm, but not with its own holder. The moving arm's links are also checked
against each other (self-collision).
"""

from __future__ import annotations

import math

from dataclasses import dataclass

import mujoco
import numpy as np

from maroc.sim.arm import Arm
from maroc.sim.rrt import densify

ESCAPE_TOL = 1e-3  # m an existing near-contact may shrink by (numerical slack)
# Paths are checked at samples at most this far apart (largest joint change,
# rad). 0.05 rad moves a point 20 cm from the pan axis by 1 cm, about the
# checker's margin, so a link cannot pass through another between two
# samples; a dozen samples of a long sweep left 0.6 rad gaps that did. Other
# arms' reservations are sampled half as finely, and both are capped.
SAMPLE_STEP = 0.05
MAX_SAMPLES = 60
OTHER_STEP = 0.1
MAX_OTHER_SAMPLES = 24
# An arm's own links are modelled exactly and move together, so they only need
# a small clearance, not the full inter-arm margin.
SELF_CLEARANCE = 0.0  # m
# Concurrent execution: space-time checks (check_timed).
TIME_MARGIN = 0.35   # s either way an arm may be early or late on its motion
# A long path checked at MAX_SAMPLES points leaves gaps a link can pass
# through; the space-time check keeps every SAMPLE_STEP point up to this.
TIMED_MAX_SAMPLES = 200
TAIL_STEP = 0.15     # s between checks of where an arm stops against later motions
# Rails: a configuration of an arm on a rail may carry a sixth
# value, its carriage position (m) times SLIDE_SCALE. Moving the carriage 1 cm
# moves every link 1 cm, as SAMPLE_STEP (0.05 rad) moves a point 20 cm from
# the pan axis, so a carriage's travel is sampled as finely as a swing. Five
# values leave the carriage where the world state has it.
SLIDE_SCALE = 5.0
_MINJERK_X = np.linspace(0.0, 1.0, 401)                                # share of the time
_MINJERK_S = 10 * _MINJERK_X**3 - 15 * _MINJERK_X**4 + 6 * _MINJERK_X**5   # share of the path


@dataclass
class CollisionReport:
    ok: bool
    pairs: list[tuple[str, str]]

    def summary(self) -> str:
        return "clear" if self.ok else ", ".join(f"{a}<->{b}" for a, b in self.pairs[:3])


@dataclass
class _Held:
    qadr: int                 # qpos address of the object's free joint
    geom: int
    p_rel: np.ndarray         # object pose in the holder's gripper frame
    R_rel: np.ndarray


class CollisionChecker:
    def __init__(self, checker_model: mujoco.MjModel, arms: dict[str, Arm],
                 always_ignore: tuple[str, ...] = ("table", "floor")):
        self.model = checker_model
        self.data = mujoco.MjData(checker_model)
        self.arms = arms
        self._always_ignore = {
            checker_model.geom(n).id for n in always_ignore
            if mujoco.mj_name2id(checker_model, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0
        }

    def _put(self, arm_name: str, q: np.ndarray) -> None:
        """Pose an arm in the checker's data: its five joints, and its
        carriage if `q` carries one (SLIDE_SCALE)."""
        arm = self.arms[arm_name]
        self.data.qpos[arm.qadr] = q[:5]
        if len(q) > 5 and arm.rail_qadr is not None:
            self.data.qpos[arm.rail_qadr] = q[5] / SLIDE_SCALE

    def _geom_name(self, g: int) -> str:
        return self.model.geom(g).name or f"{self.model.body(self.model.geom_bodyid[g]).name}#{g}"

    def _grasps(self, held: dict[str, list[str]]) -> dict[str, list[_Held]]:
        """Freeze each held object's pose relative to its holder's gripper,
        using the world state currently loaded in self.data."""
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        out: dict[str, list[_Held]] = {}
        for arm_name, objs in held.items():
            g = self.arms[arm_name].gripper_body
            Rg, pg = d.xmat[g].reshape(3, 3), d.xpos[g]
            for obj in objs:
                b = m.body(obj).id
                out.setdefault(arm_name, []).append(_Held(
                    qadr=int(m.jnt_qposadr[m.joint(f"{obj}/free").id]),
                    geom=m.geom(obj).id,
                    p_rel=Rg.T @ (d.xpos[b] - pg),
                    R_rel=Rg.T @ d.xmat[b].reshape(3, 3)))
        return out

    def _carry(self, arm_name: str, grasps: dict[str, list[_Held]]) -> None:
        """After kinematics, move this arm's held objects with its gripper."""
        if arm_name not in grasps:
            return
        d = self.data
        g = self.arms[arm_name].gripper_body
        Rg, pg = d.xmat[g].reshape(3, 3), d.xpos[g]
        quat = np.empty(4)
        for h in grasps[arm_name]:
            d.qpos[h.qadr:h.qadr + 3] = pg + Rg @ h.p_rel
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(Rg @ h.R_rel).ravel())
            d.qpos[h.qadr + 3:h.qadr + 7] = quat

    def check_path(self, arm_name: str, path: np.ndarray, world_qpos: np.ndarray,
                   reserved: dict[str, list[np.ndarray]],
                   ignore_geoms: set[int] = frozenset(),
                   held: dict[str, list[str]] | None = None,
                   dense: bool = True) -> CollisionReport:
        """`path`: [N, 5] joint samples for `arm_name`. `world_qpos`: current
        physics qpos (places objects and the gripper fingers). `reserved`: other
        arms' reserved joint samples. `held`: arm -> objects it is holding.
        `dense`: also check between the path's samples (see sample_path); without
        it only the samples themselves are checked, the first one serving as
        the reference for near-contacts that already exist (as RRT-Connect
        checks a single configuration, testing its edges itself)."""
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        d.qpos[:] = world_qpos
        grasps = self._grasps(held or {})
        mine = set(arm.geom_ids) | {h.geom for h in grasps.get(arm_name, [])}
        ignore = set(ignore_geoms) | self._always_ignore
        path = np.asarray(path)
        if path.ndim == 1:
            path = path[None]
        others = {k: sample_path(v, OTHER_STEP, MAX_OTHER_SAMPLES)
                  for k, v in reserved.items() if k != arm_name and len(v)}

        def place_others(j: int) -> None:
            for name, samples in others.items():
                self._put(name, samples[min(j, len(samples) - 1)])
            if any(name in grasps for name in others):
                mujoco.mj_kinematics(m, d)
                for name in others:
                    self._carry(name, grasps)

        links = set(arm.geom_ids)

        def near_pairs(q: np.ndarray) -> dict[tuple[int, int], float]:
            """(my geom, other geom) -> distance for pairs inside the margin,
            including the arm's own links (MuJoCo already skips parent-child
            pairs; e.g. the wrist camera can hit the shoulder)."""
            self._put(arm_name, q)
            mujoco.mj_kinematics(m, d)
            if arm_name in grasps:
                self._carry(arm_name, grasps)
                mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            out: dict[tuple[int, int], float] = {}
            for g1, g2, dist in zip(d.contact.geom1[: d.ncon], d.contact.geom2[: d.ncon],
                                    d.contact.dist[: d.ncon]):
                g1, g2 = int(g1), int(g2)
                if g1 in mine and g2 in mine:
                    if g1 not in links or g2 not in links:
                        continue  # a held object against its holder
                    if dist >= SELF_CLEARANCE:
                        continue
                    key = (min(g1, g2), max(g1, g2))
                elif g1 in mine or g2 in mine:
                    key = (g1, g2) if g1 in mine else (g2, g1)
                    if key[1] in ignore:
                        continue
                else:
                    continue  # not involving this arm
                out[key] = min(out.get(key, np.inf), float(dist))
            return out

        # Near-contacts that already exist where the arm stands may persist
        # but must not get closer; otherwise an arm could never move away
        # from one (e.g. a just-received object sagging towards a fixture).
        start: dict[tuple[int, int], float] = {}
        if len(path) > 1:
            place_others(0)
            start = near_pairs(path[0])
            path = sample_path(path)[1:] if dense else path[1:]
        n_other = max((len(v) for v in others.values()), default=1)
        hits: list[tuple[str, str]] = []
        for j in range(n_other):
            place_others(j)
            for q in path:
                for key, dist in near_pairs(q).items():
                    if key in start and dist >= start[key] - ESCAPE_TOL:
                        continue
                    pair = (self._geom_name(key[0]), self._geom_name(key[1]))
                    if pair not in hits:
                        hits.append(pair)
                if hits:
                    return CollisionReport(False, hits)
        return CollisionReport(True, [])

    def check_timed(self, arm_name: str, path: np.ndarray, duration: float, now: float,
                    world_qpos: np.ndarray,
                    others: dict[str, tuple[list[np.ndarray], float, float]],
                    ignore_geoms: set[int] = frozenset(),
                    held: dict[str, list[str]] | None = None,
                    margin: float = TIME_MARGIN) -> CollisionReport:
        """Space-time version of check_path (concurrent execution): `path`
        is to start now and take `duration` s on the minimum-jerk time law
        of skills.motion.move_path; `others`: each other arm's reserved
        samples with the time its motion started and its duration (0: it
        stays where it is). Each of the path's samples is checked against the
        other arms where they will be at that moment, give or take `margin`
        s; then the path's end, where this arm will stay, against the other
        arms' reserved motions for as long as they last."""
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        d.qpos[:] = world_qpos
        grasps = self._grasps(held or {})
        mine = set(arm.geom_ids) | {h.geom for h in grasps.get(arm_name, [])}
        ignore = set(ignore_geoms) | self._always_ignore
        path = np.asarray(path)
        if path.ndim == 1:
            path = path[None]
        links = set(arm.geom_ids)

        def place_at(t: float) -> None:
            for name, (samples, t0, span) in others.items():
                self._put(name, config_at(samples, t0, span, t))
            if any(name in grasps for name in others):
                mujoco.mj_kinematics(m, d)
                for name in others:
                    self._carry(name, grasps)

        def near_pairs(q: np.ndarray) -> dict[tuple[int, int], float]:
            self._put(arm_name, q)
            mujoco.mj_kinematics(m, d)
            if arm_name in grasps:
                self._carry(arm_name, grasps)
                mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            out: dict[tuple[int, int], float] = {}
            for g1, g2, dist in zip(d.contact.geom1[: d.ncon], d.contact.geom2[: d.ncon],
                                    d.contact.dist[: d.ncon]):
                g1, g2 = int(g1), int(g2)
                if g1 in mine and g2 in mine:
                    if g1 not in links or g2 not in links:
                        continue
                    if dist >= SELF_CLEARANCE:
                        continue
                    key = (min(g1, g2), max(g1, g2))
                elif g1 in mine or g2 in mine:
                    key = (g1, g2) if g1 in mine else (g2, g1)
                    if key[1] in ignore:
                        continue
                else:
                    continue
                out[key] = min(out.get(key, np.inf), float(dist))
            return out

        place_at(now)
        start = near_pairs(path[0])
        qs, params = densify_params(path, SAMPLE_STEP, TIMED_MAX_SAMPLES)
        taus = duration * np.interp(params, _MINJERK_S, _MINJERK_X)
        hits: list[tuple[str, str]] = []

        def check(q: np.ndarray) -> bool:
            for key, dist in near_pairs(q).items():
                if key in start and dist >= start[key] - ESCAPE_TOL:
                    continue
                pair = (self._geom_name(key[0]), self._geom_name(key[1]))
                if pair not in hits:
                    hits.append(pair)
            return not hits

        for q, tau in zip(qs[1:] if len(qs) > 1 else qs, taus[1:] if len(qs) > 1 else taus):
            for dt in (-margin, 0.0, margin):
                place_at(now + tau + dt)
                if not check(q):
                    return CollisionReport(False, hits)
        end = now + duration
        last = max((t0 + span for _, t0, span in others.values()), default=end)
        t = end
        while t <= last + margin:
            place_at(t)
            if not check(qs[-1]):
                return CollisionReport(False, hits)
            t += TAIL_STEP
        return CollisionReport(True, [])

    def tcp_tilt_cos(self, arm_name: str, q: np.ndarray) -> float:
        """Cosine of the angle between the gripper's axis and vertical at q
        (1 when it points straight down)."""
        arm = self.arms[arm_name]
        self._put(arm_name, np.asarray(q))
        mujoco.mj_kinematics(self.model, self.data)
        return float(self.data.site_xmat[arm.tcp_site][8])

    def tcp_samples(self, arm_name: str, path: np.ndarray,
                    world_qpos: np.ndarray | None = None) -> np.ndarray:
        """World TCP positions along a joint path (used for zone-lease
        checks). `world_qpos` places the arm's carriage where the world has
        it (else it stands where the last check left it)."""
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        if world_qpos is not None and arm.rail_qadr is not None:
            d.qpos[arm.rail_qadr] = world_qpos[arm.rail_qadr]
        out = []
        for q in sample_path(path):
            self._put(arm_name, q)
            mujoco.mj_kinematics(m, d)
            out.append(d.site_xpos[arm.tcp_site].copy())
        return np.array(out)


def with_slide(path: np.ndarray, slide) -> np.ndarray:
    """Joint samples [N, 5] with the carriage positions (m; one each, or one
    for all) as a sixth value (SLIDE_SCALE); `slide` None leaves them as
    they are."""
    path = np.atleast_2d(np.asarray(path, dtype=float))
    if slide is None:
        return path
    s = np.broadcast_to(np.asarray(slide, dtype=float).reshape(-1), (len(path),))
    return np.hstack([path[:, :5], SLIDE_SCALE * s[:, None]])


def config_at(samples: list[np.ndarray], t0: float, span: float, t: float) -> np.ndarray:
    """Where an arm whose motion through `samples` started at t0 and takes
    `span` s (minimum-jerk in the path parameter, as move_path drives it) is
    at time t; before and after, at the ends."""
    if span <= 0 or len(samples) == 1 or t >= t0 + span:
        return np.asarray(samples[-1])
    if t <= t0:
        return np.asarray(samples[0])
    s = (t - t0) / span
    x = (10 * s**3 - 15 * s**4 + 6 * s**5) * (len(samples) - 1)
    i = min(int(x), len(samples) - 2)
    a = x - i
    return np.asarray(samples[i]) * (1 - a) + np.asarray(samples[i + 1]) * a


def densify_params(path: np.ndarray, step: float, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """sample_path, with each sample's share of the way along the path (the
    parameter move_path interpolates the samples by)."""
    path = np.asarray(path, dtype=float)
    if path.ndim == 1 or len(path) == 1:
        return np.atleast_2d(path), np.zeros(1)
    qs, ps = [path[0]], [0.0]
    n_seg = len(path) - 1
    for i in range(n_seg):
        a, b = path[i], path[i + 1]
        n = max(1, int(math.ceil(float(np.abs(b - a).max()) / step)))
        for k in range(1, n + 1):
            qs.append(a + (b - a) * k / n)
            ps.append((i + k / n) / n_seg)
    qs, ps = np.array(qs), np.array(ps)
    if len(qs) > cap:
        idx = np.unique(np.linspace(0, len(qs) - 1, cap).round().astype(int))
        qs, ps = qs[idx], ps[idx]
    return qs, ps


def sample_path(path: np.ndarray, step: float = SAMPLE_STEP, cap: int = MAX_SAMPLES) -> np.ndarray:
    """The path's own samples plus enough linearly interpolated ones that no
    two neighbours differ by more than `step` in any joint; evenly thinned to
    `cap` samples if that takes more."""
    path = np.asarray(path, dtype=float)
    if path.ndim == 1:
        path = path[None]
    return _subsample(densify(list(path), step), cap)


def _subsample(path: np.ndarray, n: int) -> np.ndarray:
    if path.ndim == 1:
        path = path[None]
    if len(path) <= n:
        return path
    idx = np.unique(np.linspace(0, len(path) - 1, n).round().astype(int))
    return path[idx]
