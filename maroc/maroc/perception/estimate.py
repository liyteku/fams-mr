"""What an arm sees of an object: a noisy pose estimate, not the simulator's
ground truth. The physics still judges whether a grasp worked.

A task can give an object a view quality (`View`). The first look reports
its position with Gaussian error (`sigma_xy` per axis, metres) and its
rotation about z with error `sigma_yaw` (radians). Each further look is a
closer one (the wrist camera moves in) and halves both errors; it replaces
the earlier estimate. Without a view the estimate is the true pose, exactly,
so tasks that do not ask for noise behave as before.

The draws are reproducible and shared across deciders (common random
numbers): the k-th estimate arm X starts of object O uses the same random
stream in every run of an episode seed, and its n-th look the same draw.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class View:
    sigma_xy: float = 0.0    # m, per axis, at the first look
    sigma_yaw: float = 0.0   # rad, at the first look
    why: str = ""            # the viewing conditions in plain words, e.g. "under strong glare"


@dataclass(frozen=True)
class Mark:
    """One end of an object looks different, e.g. wrapped in tape. `end` is
    +1 or -1 along the object's own x axis (its length for a bar)."""

    end: int
    name: str = "taped"            # what the marked end is called
    other: str = "bare"            # what the other end is called
    looks: str = "wrapped in black tape"


class Perception:
    def __init__(self, views: dict[str, View] | None = None, seed: int = 0,
                 marks: dict[str, Mark] | None = None):
        self.views = dict(views or {})
        self.seed = seed
        self.marks = dict(marks or {})
        self._started: Counter = Counter()   # (arm, obj) -> estimates started

    def end_name(self, obj: str, offset: float) -> str | None:
        """Which end a grasp `offset` along the object's x axis is toward, by
        the name the marks give it; None for unmarked objects or the centre."""
        mark = self.marks.get(obj)
        if mark is None or offset == 0:
            return None
        return mark.name if (offset > 0) == (mark.end > 0) else mark.other

    def view(self, obj: str) -> View:
        return self.views.get(obj, View())

    def noisy(self, obj: str) -> bool:
        v = self.view(obj)
        return v.sigma_xy > 0 or v.sigma_yaw > 0

    def uncertainty(self, obj: str, looks: int) -> tuple[float, float]:
        """(position, rotation) 1-sigma error at look number `looks`."""
        v, f = self.view(obj), 0.5 ** (max(1, looks) - 1)
        return v.sigma_xy * f, v.sigma_yaw * f

    def begin(self, arm: str, obj: str) -> int:
        """Start a fresh estimate (a new attempt at the object); its index."""
        k = self._started[(arm, obj)]
        self._started[(arm, obj)] += 1
        return k

    def estimate(self, data, geom: int, arm: str, obj: str, attempt: int,
                 looks: int) -> tuple[np.ndarray, np.ndarray]:
        """Position and rotation matrix of `obj` as `arm` sees it after `looks`
        looks in estimate number `attempt` (from `begin`)."""
        p = data.geom_xpos[geom].copy()
        R = data.geom_xmat[geom].reshape(3, 3).copy()
        if not self.noisy(obj):
            return p, R
        sxy, syaw = self.uncertainty(obj, looks)
        rng = np.random.default_rng([self.seed, _key(arm), _key(obj), attempt])
        e = rng.standard_normal((max(1, looks), 3))[-1]
        p[:2] += e[:2] * sxy
        c, s = math.cos(e[2] * syaw), math.sin(e[2] * syaw)
        return p, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R

    def describe(self) -> dict:
        out = {o: {"sigma_xy_mm": round(v.sigma_xy * 1000, 1),
                   "sigma_yaw_deg": round(math.degrees(v.sigma_yaw), 1), "why": v.why}
               for o, v in self.views.items()}
        for o, m in self.marks.items():
            out.setdefault(o, {})["mark"] = {"end": m.end, "name": m.name, "looks": m.looks}
        return out


def _key(name: str) -> int:
    return zlib.crc32(name.encode())
