"""RRT-Connect in an arm's joint space, with shortcut smoothing.

Used when every fixed route between two configurations is blocked by the
arm itself or the static scene (for instance a long pan sweep that swings
the wrist camera through the arm's own shoulder): searching the joint space
finds a way round that the fixed routes miss. Collision checking is the
caller's `valid(q)`, so the planner sees exactly what the motion precheck
will check; edges are checked every `resolution` radians.

Deterministic for a given start, goal and seed.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

Valid = Callable[[np.ndarray], bool]


def edge_valid(qa: np.ndarray, qb: np.ndarray, valid: Valid, resolution: float = 0.04) -> bool:
    n = max(1, int(np.ceil(np.abs(qb - qa).max() / resolution)))
    return all(valid(qa + (qb - qa) * (k / n)) for k in range(1, n + 1))


def densify(path: list[np.ndarray], resolution: float = 0.05) -> np.ndarray:
    """Waypoints at most `resolution` apart, passing exactly through the
    given ones (the last is the goal, bit for bit)."""
    out = [path[0]]
    for qa, qb in pairwise(path):
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / resolution)))
        out += [qa + (qb - qa) * (k / n) for k in range(1, n)] + [qb]
    return np.array(out)


class _Tree:
    def __init__(self, root: np.ndarray):
        self.q = [root]
        self.parent = [-1]

    def nearest(self, q: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(np.asarray(self.q) - q, axis=1)))

    def add(self, q: np.ndarray, parent: int) -> int:
        self.q.append(q)
        self.parent.append(parent)
        return len(self.q) - 1

    def branch(self, i: int) -> list[np.ndarray]:
        out = []
        while i >= 0:
            out.append(self.q[i])
            i = self.parent[i]
        return out[::-1]


def _extend(tree: _Tree, q: np.ndarray, valid: Valid, step: float,
            resolution: float) -> tuple[str, int]:
    i = tree.nearest(q)
    qn = tree.q[i]
    d = np.linalg.norm(q - qn)
    reached = d <= step
    q_new = q if reached else qn + (q - qn) * (step / d)
    if not edge_valid(qn, q_new, valid, resolution):
        return "trapped", i
    return ("reached" if reached else "advanced"), tree.add(q_new, i)


def _connect(tree: _Tree, q: np.ndarray, valid: Valid, step: float,
             resolution: float) -> tuple[str, int]:
    while True:
        status, i = _extend(tree, q, valid, step, resolution)
        if status != "advanced":
            return status, i


def rrt_connect(q_start: np.ndarray, q_goal: np.ndarray, valid: Valid, lo: np.ndarray,
                hi: np.ndarray, *, step: float = 0.25, resolution: float = 0.04,
                max_iters: int = 1500, smooth_iters: int = 80,
                seed: int = 0) -> np.ndarray | None:
    """A collision-free joint path from q_start to q_goal (densified to
    `resolution`), or None. q_start is assumed valid; q_goal is checked."""
    q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
    if not valid(q_goal):
        return None
    if edge_valid(q_start, q_goal, valid, resolution):
        return densify([q_start, q_goal], resolution)
    rng = np.random.default_rng(seed)
    a, b = _Tree(q_start), _Tree(q_goal)
    a_from_start = True   # the trees swap roles every iteration
    for _ in range(max_iters):
        q_rand = rng.uniform(lo, hi)
        status, i = _extend(a, q_rand, valid, step, resolution)
        if status != "trapped":
            status_b, j = _connect(b, a.q[i], valid, step, resolution)
            if status_b == "reached":
                # a's branch ends where b's does; join them start to goal.
                pa, pb = a.branch(i), b.branch(j)
                path = pa + pb[::-1][1:] if a_from_start else pb + pa[::-1][1:]
                return densify(shortcut(path, valid, rng, smooth_iters, resolution), resolution)
        a, b = b, a
        a_from_start = not a_from_start
    return None


def shortcut(path: list[np.ndarray], valid: Valid, rng: np.random.Generator, iters: int,
             resolution: float) -> list[np.ndarray]:
    """Replace random sub-paths by straight segments where those are clear."""
    path = list(path)
    for _ in range(iters):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False))
        if j - i < 2:
            continue
        if edge_valid(path[i], path[j], valid, resolution):
            path = path[:i + 1] + path[j:]
    return path
