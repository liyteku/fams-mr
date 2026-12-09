"""Top-down reachability maps ("capability cards") for fixed-base SO101 arms."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from maroc_build.sim.arm import HOME_Q, Arm
from maroc_build.sim.ik import IKSolver
from maroc_build.sim.scene import TCP_LOCAL, Scene

# Covers table height through 4+ stacked Duplo layers when bases are elevated (+8 cm).
DEFAULT_HEIGHTS = (0.012, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15)
CACHE_VERSION = 1
PAN_MARGIN = 0.15  # rad clearance kept from pan joint limits


@dataclass(frozen=True)
class ReachMap:
    arm: str
    base_xy: tuple[float, float]
    base_yaw: float
    heights: tuple[float, ...]
    radii: np.ndarray
    table: np.ndarray            # bool [len(heights), len(radii)]
    pan_limits: tuple[float, float]

    def _height_index(self, z: float) -> int | None:
        h = np.asarray(self.heights)
        i = int(np.argmin(np.abs(h - z)))
        return i if abs(h[i] - z) <= 0.015 else None

    def polar(self, point) -> tuple[float, float]:
        dx, dy = float(point[0]) - self.base_xy[0], float(point[1]) - self.base_xy[1]
        r = math.hypot(dx, dy)
        az = math.atan2(dy, dx) - self.base_yaw
        az = (az + math.pi) % (2 * math.pi) - math.pi
        return r, az

    def margin(self, point, z: float | None = None, inner: float = 0.0) -> float:
        """Signed distance (m) inside the top-down reach ring and pan limits."""
        z = float(point[2]) if z is None and len(point) > 2 else (0.012 if z is None else z)
        i = self._height_index(z)
        if i is None or not self.table[i].any():
            return -1.0
        r, az = self.polar(point)
        reach = self.radii[self.table[i]]
        lo_r, hi_r = float(reach.min()), float(reach.max())
        radial = min(r - lo_r - inner, hi_r - r)
        lo, hi = self.pan_limits
        arc = min(az - (lo + PAN_MARGIN), hi - PAN_MARGIN - az) * r
        out = radial if arc >= 0 else min(radial, arc)
        j = int(np.clip(np.searchsorted(self.radii, r), 0, len(self.radii) - 1))
        if lo_r <= r <= hi_r and not self.table[i, j]:
            return -1.0
        return float(out)

    def reachable(self, point, z: float | None = None, inner: float = 0.0) -> bool:
        return self.margin(point, z=z, inner=inner) >= 0.0

    def ring(self, z: float) -> tuple[float, float] | None:
        i = self._height_index(z)
        if i is None or not self.table[i].any():
            return None
        r = self.radii[self.table[i]]
        return float(r.min()), float(r.max())

    def card(self) -> dict:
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


def sweep_seed(arm: Arm) -> np.ndarray:
    return np.clip(HOME_Q, arm.lo, arm.hi)


def pan_axis_xy(ik: IKSolver, arm: Arm) -> tuple[float, float]:
    ik.fk(arm.home_q)
    x, y = ik.data.xanchor[arm.joint_ids[0]][:2]
    return float(x), float(y)


def compute_reach_table(
    ik: IKSolver,
    arm: Arm,
    heights: tuple[float, ...] = DEFAULT_HEIGHTS,
    r_min: float = 0.05,
    r_max: float = 0.36,
    step: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    radii = np.arange(r_min, r_max + 1e-9, step)
    yaw = arm.mount.yaw
    bx, by = pan_axis_xy(ik, arm)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tangential = np.array([-forward[1], forward[0], 0.0])
    table = np.zeros((len(heights), len(radii)), dtype=bool)
    for i, h in enumerate(heights):
        q_seed = sweep_seed(arm)
        for j, r in enumerate(radii):
            pt = np.array([bx, by, h]) + forward * r
            res = ik.solve_top_down(pt, tangential, q_seed, max_iters=80)
            table[i, j] = res.ok
            if res.ok:
                q_seed = res.q
    return radii, table


_CACHE_DIR = Path(os.environ.get("MAROC_CACHE", Path.home() / ".cache" / "maroc-build"))


def reach_maps_for_scene(
    scene: Scene, heights: tuple[float, ...] = DEFAULT_HEIGHTS
) -> dict[str, ReachMap]:
    """Disk-cached reachability maps for every arm (grouped by mount z height)."""
    tables: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    maps: dict[str, ReachMap] = {}
    for name, arm in scene.arms.items():
        z_key = round(arm.mount.pos[2], 4)
        ik = IKSolver(scene.model, arm)
        if z_key not in tables:
            hkey = hashlib.sha1(
                repr(
                    (
                        CACHE_VERSION,
                        TCP_LOCAL,
                        tuple(heights),
                        sweep_seed(arm).round(4).tolist(),
                        arm.lo.round(4).tolist(),
                        arm.hi.round(4).tolist(),
                        z_key,
                    )
                ).encode()
            ).hexdigest()[:12]
            cache = _CACHE_DIR / f"reach_{hkey}.npz"
            if cache.exists():
                z = np.load(cache)
                tables[z_key] = (z["radii"], z["table"])
            else:
                radii, table = compute_reach_table(ik, arm, heights)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, radii=radii, table=table)
                tables[z_key] = (radii, table)
        radii, table = tables[z_key]
        maps[name] = ReachMap(
            arm=name,
            base_xy=pan_axis_xy(ik, arm),
            base_yaw=arm.mount.yaw,
            heights=tuple(heights),
            radii=radii,
            table=table,
            pan_limits=(float(arm.lo[0]), float(arm.hi[0])),
        )
    return maps
