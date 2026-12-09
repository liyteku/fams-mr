"""Reachability maps ("capability cards") for top-down grasps.

The SO101 is planar apart from its pan joint, so top-down reachability only
depends on the radial distance from the base axis and the height, plus the
pan limits. We sample IK along one radial line per height and store the
reachable radius intervals; queries at other azimuths reuse them.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from maroc.sim.arm import HOME_Q, Arm
from maroc.sim.ik import IKSolver
from maroc.sim.scene import TCP_LOCAL, Scene

DEFAULT_HEIGHTS = (0.012, 0.03, 0.05, 0.07, 0.09)
# A cell whose arms ride rails stands them higher, and things
# are stacked and handed over higher there too.
RAIL_HEIGHTS = (0.012, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15)
# Bump when IK or the sampling changes, so stale disk caches are not reused.
# 3: the key also holds the height the bases stand at.
CACHE_VERSION = 3
SLIDE_STEP = 0.01   # m between the carriage positions tried along a rail
# An arm on a rail reaches a point (for planners: ReachMap.reachable) if from
# somewhere along its rail the point lies this far inside its reach ring,
# with the inner edge moved out by RAIL_INNER (ReachMap.margins): a point
# 1 mm inside the ring passed, and no grasp of it worked.
RAIL_MARGIN = 0.015
RAIL_INNER = 0.03
# ... and lies more than this short of the far end of the rail on a side
# where another arm rides the same rail: that arm, gone to the end, still
# stands there (a puck 8 cm past the other arm's base at the rail's end was
# out of every grasp).
RAIL_CLEAR = 0.12
PAN_MARGIN = 0.15  # rad kept clear of the pan joint limits


@dataclass
class ReachMap:
    arm: str
    base_xy: tuple[float, float]
    base_yaw: float
    heights: tuple[float, ...]
    radii: np.ndarray            # sampled radial distances (m)
    table: np.ndarray            # bool [len(heights), len(radii)]
    pan_limits: tuple[float, float]
    # On a rail: how far the base may move along x from where
    # it starts (base_xy), (low, high); the arm reaches whatever it can reach
    # from somewhere in that range. None for a fixed base.
    slide: tuple[float, float] | None = None
    # For planners: the stretch of x the arm works in at all (RAIL_CLEAR off
    # an end of its rail beyond another arm on it); None: no such limit.
    x_band: tuple[float, float] | None = None
    _seen: dict = field(default_factory=dict, repr=False, compare=False)

    def slides(self) -> np.ndarray:
        """The carriage positions tried for a rail arm ([0] for a fixed base)."""
        if self.slide is None:
            return np.zeros(1)
        lo, hi = self.slide
        n = max(2, int(math.ceil((hi - lo) / SLIDE_STEP)) + 1)
        return np.linspace(lo, hi, n)

    def margins(self, point, z: float | None = None, slides=None,
                inner: float = 0.0) -> np.ndarray:
        """How far inside the arm's top-down reach `point` lies (m), with the
        base moved along x by each of `slides` (default: none, or for a rail
        arm every SLIDE_STEP along its range): to the nearer edge of the
        reach ring at that height, negative outside it, or outside the usable
        pan range by as much as the arc to it (eval.placement.margin, for
        many base positions at once). -1 where the height is not sampled or
        the table has a gap at that radius. `inner` moves the ring's inner
        edge out: close in, the gripper folds back under the shoulder (IK
        reaches, the links collide)."""
        z = point[2] if z is None and len(point) > 2 else (0.012 if z is None else z)
        s = self.slides() if slides is None else np.atleast_1d(np.asarray(slides, dtype=float))
        i = self._height_index(z)
        if i is None or not self.table[i].any():
            return np.full(len(s), -1.0)
        dx = point[0] - (self.base_xy[0] + s)
        dy = np.full(len(s), point[1] - self.base_xy[1])
        r = np.hypot(dx, dy)
        az = (np.arctan2(dy, dx) - self.base_yaw + math.pi) % (2 * math.pi) - math.pi
        reach = self.radii[self.table[i]]
        lo_r, hi_r = float(reach.min()), float(reach.max())
        radial = np.minimum(r - lo_r - inner, hi_r - r)
        lo, hi = self.pan_limits
        arc = np.minimum(az - (lo + PAN_MARGIN), hi - PAN_MARGIN - az) * r
        out = np.where(arc >= 0, radial, np.minimum(radial, arc))
        j = np.clip(np.searchsorted(self.radii, r), 0, len(self.radii) - 1)
        gap = (r >= lo_r) & (r <= hi_r) & ~self.table[i, j]
        return np.where(gap, -1.0, out)

    def reachable_at(self, point, z: float | None = None, slide: float = 0.0) -> bool:
        """Can the arm reach `point` top-down with its base moved `slide`
        along x from where it starts?"""
        return bool(self.margins(point, z, [slide])[0] >= 0.0)

    def _height_index(self, z: float) -> int | None:
        h = np.asarray(self.heights)
        i = int(np.argmin(np.abs(h - z)))
        return i if abs(h[i] - z) <= 0.015 else None

    def polar(self, point) -> tuple[float, float]:
        dx, dy = point[0] - self.base_xy[0], point[1] - self.base_xy[1]
        r = math.hypot(dx, dy)
        az = math.atan2(dy, dx) - self.base_yaw
        az = (az + math.pi) % (2 * math.pi) - math.pi
        return r, az

    def reachable(self, point, z: float | None = None) -> bool:
        """Can the arm put its TCP at `point` with a top-down grasp? (On a
        rail: from somewhere along it.)"""
        if self.slide is not None:
            if self.x_band is not None and not self.x_band[0] <= point[0] <= self.x_band[1]:
                return False
            z = point[2] if z is None and len(point) > 2 else (0.012 if z is None else z)
            key = (round(float(point[0]), 3), round(float(point[1]), 3), round(float(z), 3))
            if key not in self._seen:
                if len(self._seen) > 4096:
                    self._seen.clear()
                self._seen[key] = bool((self.margins(point, z, inner=RAIL_INNER)
                                        >= RAIL_MARGIN).any())
            return self._seen[key]
        z = point[2] if z is None and len(point) > 2 else (0.012 if z is None else z)
        i = self._height_index(z)
        if i is None:
            return False
        r, az = self.polar(point)
        lo, hi = self.pan_limits
        if not lo + PAN_MARGIN <= az <= hi - PAN_MARGIN:
            return False
        if r < self.radii[0] or r > self.radii[-1]:
            return False
        j = int(np.argmin(np.abs(self.radii - r)))
        return bool(self.table[i, j])

    def ring(self, z: float) -> tuple[float, float] | None:
        """Smallest and largest reachable radius at height z."""
        i = self._height_index(z)
        if i is None or not self.table[i].any():
            return None
        r = self.radii[self.table[i]]
        return float(r.min()), float(r.max())

    def card(self) -> dict:
        """Capability card: a compact, text-friendly summary for planners."""
        rings = {f"{h:.3f}": self.ring(h) for h in self.heights}
        return {
            "arm": self.arm,
            "base_xy": [round(v, 3) for v in self.base_xy],
            "facing_deg": round(math.degrees(self.base_yaw), 1),
            "pan_range_deg": [round(math.degrees(v), 1) for v in self.pan_limits],
            "top_down_reach_m": {
                h: (None if v is None else [round(v[0], 3), round(v[1], 3)])
                for h, v in rings.items()
            },
        }


def compute_reach_table(ik: IKSolver, arm: Arm, heights=DEFAULT_HEIGHTS,
                        r_min: float = 0.05, r_max: float = 0.36,
                        step: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Reachable radii per height, measured from the arm's pan axis. Identical
    for every SO101, so it is computed once and shared."""
    radii = np.arange(r_min, r_max + 1e-9, step)
    yaw = arm.mount.yaw
    bx, by = pan_axis_xy(ik, arm)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tangential = np.array([-forward[1], forward[0], 0.0])
    table = np.zeros((len(heights), len(radii)), dtype=bool)
    for i, h in enumerate(heights):
        q_seed = sweep_seed(arm)
        for j, r in enumerate(radii):
            pt = np.array([bx, by, 0.0]) + forward * r
            pt[2] = h
            res = ik.solve_top_down(pt, tangential, q_seed, max_iters=80)
            table[i, j] = res.ok
            if res.ok:
                q_seed = res.q
    return radii, table


def sweep_seed(arm: Arm) -> np.ndarray:
    """Where the radial IK sweeps start: the default SO101 home pose, whatever
    home the arm uses (a tucked home is a poor start for reaching out), so
    every SO101 gets the same table."""
    return np.clip(HOME_Q, arm.lo, arm.hi)


def pan_axis_xy(ik: IKSolver, arm: Arm) -> tuple[float, float]:
    # The pan axis sits ~4 cm in front of the SO101 base origin.
    ik.fk(arm.home_q)
    x, y = ik.data.xanchor[arm.joint_ids[0]][:2]
    return float(x), float(y)


_CACHE_DIR = Path(os.environ.get("MAROC_CACHE", Path.home() / ".cache" / "maroc"))


def x_bands(scene: Scene) -> dict[str, tuple[float, float]]:
    """The stretch of x each arm on a rail works in (ReachMap.x_band): all of
    it, but RAIL_CLEAR short of each end of the rail that another arm on the
    same rail can stand at."""
    out: dict[str, tuple[float, float]] = {}
    for rail in scene.cfg.rails:
        on = sorted((a for a in scene.arms.values() if a.rail == rail.name),
                    key=lambda a: a.mount.pos[0])
        for k, arm in enumerate(on):
            lo = rail.x_min + RAIL_CLEAR if k > 0 else -math.inf
            hi = rail.x_max - RAIL_CLEAR if k < len(on) - 1 else math.inf
            out[arm.name] = (lo, hi)
    return out


def slide_ranges(scene: Scene) -> dict[str, tuple[float, float]]:
    """How far each arm on a rail may move along x from where it starts:
    the rail's range, less `gap` for each arm on the same rail on either
    side of it (the arms keep their order along a rail)."""
    out: dict[str, tuple[float, float]] = {}
    for rail in scene.cfg.rails:
        on = sorted((a for a in scene.arms.values() if a.rail == rail.name),
                    key=lambda a: a.mount.pos[0])
        for k, arm in enumerate(on):
            x0 = arm.mount.pos[0]
            lo = rail.x_min + k * rail.gap
            hi = rail.x_max - (len(on) - 1 - k) * rail.gap
            out[arm.name] = (lo - x0, hi - x0)
    return out


def reach_maps_for_scene(scene: Scene, heights=None) -> dict[str, ReachMap]:
    """Reach maps for every arm in the scene, using a disk-cached table. All
    arms share one table: they are the same arm, standing at the same
    height (rail cells and fixed cells each)."""
    if heights is None:
        heights = RAIL_HEIGHTS if scene.cfg.rails else DEFAULT_HEIGHTS
    first = next(iter(scene.arms.values()))
    key = hashlib.sha1(repr((CACHE_VERSION, TCP_LOCAL, tuple(heights), sweep_seed(first).round(4).tolist(),
                             first.lo.round(4).tolist(), first.hi.round(4).tolist(),
                             round(first.mount.pos[2], 4))).encode()
                       ).hexdigest()[:12]
    cache = _CACHE_DIR / f"reach_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        radii, table = z["radii"], z["table"]
    else:
        radii, table = compute_reach_table(IKSolver(scene.model, first), first, heights)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, radii=radii, table=table)
    maps = {}
    slides = slide_ranges(scene)
    bands = x_bands(scene)
    for name, arm in scene.arms.items():
        ik = IKSolver(scene.model, arm)
        maps[name] = ReachMap(arm=name, base_xy=pan_axis_xy(ik, arm), base_yaw=arm.mount.yaw,
                              heights=tuple(heights), radii=radii, table=table,
                              pan_limits=(float(arm.lo[0]), float(arm.hi[0])),
                              slide=slides.get(name), x_band=bands.get(name))
    return maps
