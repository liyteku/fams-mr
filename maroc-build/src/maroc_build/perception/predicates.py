"""Grounded physical predicates for the conveyor-to-LEGO cell."""

from __future__ import annotations

import numpy as np

from maroc_build.sim.bricks import connected as bricks_connected
from maroc_build.sim.bricks import seated as bricks_seated
from maroc_build.sim.reach import ReachMap
from maroc_build.sim.scene import Scene

STABLE_LIN_VEL = 0.015
STABLE_ANG_VEL = 0.2
STABLE_TIME = 0.25


class PredicateEngine:
    def __init__(self, scene: Scene, reach: dict[str, ReachMap]):
        self.scene = scene
        self.reach = reach
        m = scene.model
        self._obj_geom = {o.name: m.geom(o.name).id for o in scene.cfg.objects}
        self._obj_dof = {
            o.name: int(m.jnt_dofadr[m.joint(f"{o.name}/free").id]) for o in scene.cfg.objects
        }
        self._obj_half = {o.name: np.asarray(o.half_size) for o in scene.cfg.objects}
        self._fixtures = {f.name: f for f in scene.cfg.fixtures}
        self._fix_geom = {f.name: m.geom(f.name).id for f in scene.cfg.fixtures}
        self._still_since: dict[str, float | None] = {o.name: None for o in scene.cfg.objects}
        self._adj: dict[int, set[int]] = {}
        self.t = 0.0
        self.update(0.0)

    def update(self, t: float) -> None:
        d = self.scene.data
        self.t = t
        n = d.ncon
        adj: dict[int, set[int]] = {}
        for a, b in zip(d.contact.geom1[:n].tolist(), d.contact.geom2[:n].tolist(), strict=False):
            sa = adj.get(a)
            if sa is None:
                adj[a] = {b}
            else:
                sa.add(b)
            sb = adj.get(b)
            if sb is None:
                adj[b] = {a}
            else:
                sb.add(a)
        self._adj = adj
        lin2 = STABLE_LIN_VEL * STABLE_LIN_VEL
        ang2 = STABLE_ANG_VEL * STABLE_ANG_VEL
        qvel = d.qvel
        for obj, dof in self._obj_dof.items():
            vx, vy, vz, wx, wy, wz = qvel[dof : dof + 6]
            still = (vx * vx + vy * vy + vz * vz) < lin2 and (wx * wx + wy * wy + wz * wz) < ang2
            if not still:
                self._still_since[obj] = None
            elif self._still_since[obj] is None:
                self._still_since[obj] = t

    def _touching(self, g: int, others) -> bool:
        nbrs = self._adj.get(g)
        return bool(nbrs) and not nbrs.isdisjoint(others)

    def obj_pos(self, obj: str) -> np.ndarray:
        return self.scene.data.geom_xpos[self._obj_geom[obj]].copy()

    def obj_rot(self, obj: str) -> np.ndarray:
        return self.scene.data.geom_xmat[self._obj_geom[obj]].reshape(3, 3).copy()

    def holding(self, arm: str, obj: str) -> bool:
        a = self.scene.arms[arm]
        g = self._obj_geom[obj]
        return self._touching(g, a.fixed_jaw_geoms) and self._touching(g, a.moving_jaw_geoms)

    def held_object(self, arm: str) -> str | None:
        for obj in self._obj_geom:
            if self.holding(arm, obj):
                return obj
        return None

    def gripper_empty(self, arm: str) -> bool:
        a = self.scene.arms[arm]
        jaws = a.fixed_jaw_geoms | a.moving_jaw_geoms
        return not any(self._touching(g, jaws) for g in self._obj_geom.values())

    def in_zone(self, obj: str, zone: str) -> bool:
        return self.scene.zone(zone).contains(self.obj_pos(obj)[:2])

    def stable(self, obj: str) -> bool:
        since = self._still_since[obj]
        return since is not None and self.t - since >= STABLE_TIME

    def at_pose(self, arm: str, q_target: np.ndarray, tol: float = 0.08) -> bool:
        return float(np.abs(self.scene.arms[arm].q(self.scene.data) - q_target).max()) < tol

    def connected(self, a: str, b: str) -> bool:
        return bricks_connected(self.scene, a, b)

    def at_studs(self, obj: str, plate: str, at: tuple[int, int, int, int]) -> bool:
        return bricks_seated(self.scene, obj, plate, at)
