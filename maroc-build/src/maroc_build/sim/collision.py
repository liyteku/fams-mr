"""Kinematic collision prechecks (static and space-time) on the margin-inflated model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from maroc_build.sim.arm import Arm
from maroc_build.sim.rrt import densify

ESCAPE_TOL = 1e-3
SAMPLE_STEP = 0.05
MAX_SAMPLES = 60
OTHER_STEP = 0.1
MAX_OTHER_SAMPLES = 24
SELF_CLEARANCE = 0.0
TIME_MARGIN = 0.35
TIMED_MAX_SAMPLES = 200
TAIL_STEP = 0.15

_MINJERK_X = np.linspace(0.0, 1.0, 401)
_MINJERK_S = 10 * _MINJERK_X**3 - 15 * _MINJERK_X**4 + 6 * _MINJERK_X**5


@dataclass
class CollisionReport:
    ok: bool
    pairs: list[tuple[str, str]]

    def summary(self) -> str:
        return "clear" if self.ok else ", ".join(f"{a}<->{b}" for a, b in self.pairs[:3])


@dataclass
class _Held:
    qadr: int
    geom: int
    p_rel: np.ndarray
    R_rel: np.ndarray


class CollisionChecker:
    def __init__(
        self,
        checker_model: mujoco.MjModel,
        arms: dict[str, Arm],
        always_ignore: tuple[str, ...] = ("table", "floor"),
    ):
        self.model = checker_model
        self.data = mujoco.MjData(checker_model)
        self.arms = arms
        self._always_ignore = {
            checker_model.geom(n).id
            for n in always_ignore
            if mujoco.mj_name2id(checker_model, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0
        }

    def _put(self, arm_name: str, q: np.ndarray) -> None:
        arm = self.arms[arm_name]
        self.data.qpos[arm.qadr] = q[:5]

    def _geom_name(self, g: int) -> str:
        return self.model.geom(g).name or f"{self.model.body(self.model.geom_bodyid[g]).name}#{g}"

    def _grasps(self, held: dict[str, list[str]]) -> dict[str, list[_Held]]:
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        out: dict[str, list[_Held]] = {}
        for arm_name, objs in held.items():
            g = self.arms[arm_name].gripper_body
            Rg, pg = d.xmat[g].reshape(3, 3), d.xpos[g]
            for obj in objs:
                b = m.body(obj).id
                out.setdefault(arm_name, []).append(
                    _Held(
                        qadr=int(m.jnt_qposadr[m.joint(f"{obj}/free").id]),
                        geom=m.geom(obj).id,
                        p_rel=Rg.T @ (d.xpos[b] - pg),
                        R_rel=Rg.T @ d.xmat[b].reshape(3, 3),
                    )
                )
        return out

    def _carry(self, arm_name: str, grasps: dict[str, list[_Held]]) -> None:
        if arm_name not in grasps:
            return
        d = self.data
        g = self.arms[arm_name].gripper_body
        Rg, pg = d.xmat[g].reshape(3, 3), d.xpos[g]
        quat = np.empty(4)
        for h in grasps[arm_name]:
            d.qpos[h.qadr : h.qadr + 3] = pg + Rg @ h.p_rel
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(Rg @ h.R_rel).ravel())
            d.qpos[h.qadr + 3 : h.qadr + 7] = quat

    def _near_pairs(
        self,
        arm_name: str,
        q: np.ndarray,
        mine: set[int],
        links: set[int],
        ignore: set[int],
        grasps: dict[str, list[_Held]],
    ) -> dict[tuple[int, int], float]:
        m, d = self.model, self.data
        self._put(arm_name, q)
        mujoco.mj_kinematics(m, d)
        if arm_name in grasps:
            self._carry(arm_name, grasps)
            mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        out: dict[tuple[int, int], float] = {}
        for g1, g2, dist in zip(
            d.contact.geom1[: d.ncon], d.contact.geom2[: d.ncon], d.contact.dist[: d.ncon],
            strict=False,
        ):
            g1, g2 = int(g1), int(g2)
            if g1 in mine and g2 in mine:
                if g1 not in links or g2 not in links or dist >= SELF_CLEARANCE:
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

    def check_path(
        self,
        arm_name: str,
        path: np.ndarray,
        world_qpos: np.ndarray,
        reserved: dict[str, list[np.ndarray]],
        ignore_geoms: set[int] = frozenset(),
        held: dict[str, list[str]] | None = None,
        dense: bool = True,
    ) -> CollisionReport:
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        d.qpos[:] = world_qpos
        grasps = self._grasps(held or {})
        mine = set(arm.geom_ids) | {h.geom for h in grasps.get(arm_name, [])}
        links = set(arm.geom_ids)
        ignore = set(ignore_geoms) | self._always_ignore
        path = np.asarray(path)
        if path.ndim == 1:
            path = path[None]
        others = {
            k: sample_path(v, OTHER_STEP, MAX_OTHER_SAMPLES)
            for k, v in reserved.items()
            if k != arm_name and len(v)
        }

        def place_others(j: int) -> None:
            for name, samples in others.items():
                self._put(name, samples[min(j, len(samples) - 1)])
            if any(name in grasps for name in others):
                mujoco.mj_kinematics(m, d)
                for name in others:
                    self._carry(name, grasps)

        start: dict[tuple[int, int], float] = {}
        if len(path) > 1:
            place_others(0)
            start = self._near_pairs(arm_name, path[0], mine, links, ignore, grasps)
            path = sample_path(path)[1:] if dense else path[1:]
        n_other = max((len(v) for v in others.values()), default=1)
        hits: list[tuple[str, str]] = []
        for j in range(n_other):
            place_others(j)
            for q in path:
                for key, dist in self._near_pairs(arm_name, q, mine, links, ignore, grasps).items():
                    if key in start and dist >= start[key] - ESCAPE_TOL:
                        continue
                    pair = (self._geom_name(key[0]), self._geom_name(key[1]))
                    if pair not in hits:
                        hits.append(pair)
                if hits:
                    return CollisionReport(False, hits)
        return CollisionReport(True, [])

    def check_timed(
        self,
        arm_name: str,
        path: np.ndarray,
        duration: float,
        now: float,
        world_qpos: np.ndarray,
        others: dict[str, tuple[list[np.ndarray], float, float]],
        ignore_geoms: set[int] = frozenset(),
        held: dict[str, list[str]] | None = None,
        margin: float = TIME_MARGIN,
    ) -> CollisionReport:
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        d.qpos[:] = world_qpos
        grasps = self._grasps(held or {})
        mine = set(arm.geom_ids) | {h.geom for h in grasps.get(arm_name, [])}
        links = set(arm.geom_ids)
        ignore = set(ignore_geoms) | self._always_ignore
        path = np.asarray(path)
        if path.ndim == 1:
            path = path[None]

        def place_at(t: float) -> None:
            for name, (samples, t0, span) in others.items():
                self._put(name, config_at(samples, t0, span, t))
            if any(name in grasps for name in others):
                mujoco.mj_kinematics(m, d)
                for name in others:
                    self._carry(name, grasps)

        place_at(now)
        start = self._near_pairs(arm_name, path[0], mine, links, ignore, grasps)
        qs, params = densify_params(path, SAMPLE_STEP, TIMED_MAX_SAMPLES)
        taus = duration * np.interp(params, _MINJERK_S, _MINJERK_X)
        hits: list[tuple[str, str]] = []

        def check(q: np.ndarray) -> bool:
            for key, dist in self._near_pairs(arm_name, q, mine, links, ignore, grasps).items():
                if key in start and dist >= start[key] - ESCAPE_TOL:
                    continue
                pair = (self._geom_name(key[0]), self._geom_name(key[1]))
                if pair not in hits:
                    hits.append(pair)
            return not hits

        for q, tau in zip(
            qs[1:] if len(qs) > 1 else qs, taus[1:] if len(taus) > 1 else taus, strict=False
        ):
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
        arm = self.arms[arm_name]
        self._put(arm_name, np.asarray(q))
        mujoco.mj_kinematics(self.model, self.data)
        return float(self.data.site_xmat[arm.tcp_site][8])

    def tcp_samples(self, arm_name: str, path: np.ndarray) -> np.ndarray:
        m, d = self.model, self.data
        arm = self.arms[arm_name]
        out = []
        for q in sample_path(path):
            self._put(arm_name, q)
            mujoco.mj_kinematics(m, d)
            out.append(d.site_xpos[arm.tcp_site].copy())
        return np.array(out)


def config_at(samples: list[np.ndarray], t0: float, span: float, t: float) -> np.ndarray:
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
    qs_arr, ps_arr = np.array(qs), np.array(ps)
    if len(qs_arr) > cap:
        idx = np.unique(np.linspace(0, len(qs_arr) - 1, cap).round().astype(int))
        qs_arr, ps_arr = qs_arr[idx], ps_arr[idx]
    return qs_arr, ps_arr


def sample_path(path: np.ndarray, step: float = SAMPLE_STEP, cap: int = MAX_SAMPLES) -> np.ndarray:
    path = np.asarray(path, dtype=float)
    if path.ndim == 1:
        path = path[None]
    arr = densify(list(path), step)
    if len(arr) <= cap:
        return arr
    idx = np.unique(np.linspace(0, len(arr) - 1, cap).round().astype(int))
    return arr[idx]
