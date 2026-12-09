"""Predicate library: the shared vocabulary of every layer.

L3 writes task-graph pre/post conditions with these predicates, the
coordinator gates dependencies and handshakes on them, the arm deciders read
their text form, and success is judged by them. In M0 they are computed from
privileged MuJoCo state (contacts, poses, velocities).

Expressions are strings such as ``holding(A,red_bar)`` or
``not gripper_empty(B)``.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from maroc.sim.reach import ReachMap
from maroc.sim.scene import Scene, find_hole, hole_pose

SIGNATURES: dict[str, tuple[str, ...]] = {
    "holding": ("arm", "obj"),
    "gripper_empty": ("arm",),
    "in_zone": ("obj", "zone"),
    "on": ("obj", "target"),
    "stable": ("obj",),
    "reachable": ("arm", "x"),
    "at_pose": ("arm", "pose"),
    "zone_free": ("zone",),
    "in_slot": ("obj", "hole"),
    "apart": ("obj", "obj"),
    "upright": ("obj",),
    "connected": ("obj", "target"),
    "at_studs": ("obj", "target", "spot"),
}
POSES = ("home",)

_EXPR = re.compile(r"^\s*(not\s+)?([a-z_]+)\(([^()]*)\)\s*$")

STABLE_LIN_VEL = 0.01   # m/s
STABLE_ANG_VEL = 0.2    # rad/s
STABLE_TIME = 0.3       # s
AT_POSE_TOL = 0.05      # rad, max joint error
UPRIGHT_COS = 0.966     # within 15 degrees of vertical
APART_DIST = 0.02       # m a cap must be from its seat to count as off


def parse(expr: str) -> tuple[bool, str, tuple[str, ...]]:
    m = _EXPR.match(expr)
    if not m:
        raise ValueError(f"malformed predicate: {expr!r}")
    negated, name, args = bool(m.group(1)), m.group(2), m.group(3)
    if name not in SIGNATURES:
        raise ValueError(f"unknown predicate: {name}")
    arg_t = tuple(a.strip() for a in args.split(",") if a.strip())
    if len(arg_t) != len(SIGNATURES[name]):
        raise ValueError(f"{name} takes {len(SIGNATURES[name])} args, got {expr!r}")
    return negated, name, arg_t


class PredicateEngine:
    def __init__(self, scene: Scene, reach_maps: dict[str, ReachMap],
                 lease_holder: Callable[[str], str | None] | None = None):
        self.scene = scene
        self.reach = reach_maps
        self.lease_holder = lease_holder or (lambda zone: None)
        m = scene.model
        self._obj_geom = {o: m.geom(o).id for o in scene.object_names()}
        # What an arm may hold an object by: its own geom, and its handles
        # (a tray's, carry2).
        self._obj_geoms = {o.name: {m.geom(o.name).id}
                           | {m.geom(f"{o.name}/{q.name}").id for q in o.parts if q.handle}
                           for o in scene.cfg.objects}
        self._obj_dof = {o: int(m.jnt_dofadr[m.joint(f"{o}/free").id]) for o in scene.object_names()}
        self._fix_geom = {f.name: m.geom(f.name).id for f in scene.cfg.fixtures}
        # All of a fixture: a sorter's floor carries its name, its walls and
        # lid pieces are '<name>/...'.
        self._fix_parts = {f.name: {g for g in range(m.ngeom)
                                    if (n := m.geom(g).name) == f.name or n.startswith(f"{f.name}/")}
                           for f in scene.cfg.fixtures}
        self._fixtures = {f.name: f for f in scene.cfg.fixtures}
        self._obj_half = {o.name: np.asarray(o.half_size) for o in scene.cfg.objects}
        self._has_bricks = any(o.studs != (0, 0) for o in scene.cfg.objects)
        self._still_since: dict[str, float | None] = {o: None for o in scene.object_names()}
        self._contacts: set[tuple[int, int]] = set()
        self.t = 0.0
        self.update(0.0)

    # --- per-tick update ---------------------------------------------------
    def update(self, t: float) -> None:
        d = self.scene.data
        self.t = t
        n = d.ncon
        self._contacts = {
            (min(a, b), max(a, b))
            for a, b in zip(d.contact.geom1[:n].tolist(), d.contact.geom2[:n].tolist())
        }
        for obj, dof in self._obj_dof.items():
            v = d.qvel[dof:dof + 6]
            still = np.linalg.norm(v[:3]) < STABLE_LIN_VEL and np.linalg.norm(v[3:]) < STABLE_ANG_VEL
            if not still:
                self._still_since[obj] = None
            elif self._still_since[obj] is None:
                self._still_since[obj] = t

    def _touching(self, g: int, others) -> bool:
        return any((min(g, o), max(g, o)) in self._contacts for o in others)

    def obj_pos(self, obj: str) -> np.ndarray:
        return self.scene.data.geom_xpos[self._obj_geom[obj]].copy()

    # --- predicates ----------------------------------------------------------
    def holding(self, arm: str, obj: str) -> bool:
        """Both jaws on the object, on one of its geoms (its own or a part)."""
        a = self.scene.arms[arm]
        return any(self._touching(g, a.fixed_jaw_geoms) and self._touching(g, a.moving_jaw_geoms)
                   for g in self._obj_geoms[obj])

    def gripper_empty(self, arm: str) -> bool:
        a = self.scene.arms[arm]
        jaws = a.fixed_jaw_geoms | a.moving_jaw_geoms
        return not any(self._touching(g, jaws) for gs in self._obj_geoms.values() for g in gs)

    def in_zone(self, obj: str, zone: str) -> bool:
        return self.scene.zone(zone).contains(self.obj_pos(obj))

    def on(self, obj: str, target: str) -> bool:
        """`obj` rests on `target`, a fixture or another object (stacking):
        they touch, nobody holds `obj`, and its centre is above `target`'s
        top face."""
        if target in self._obj_geom:
            return self._on_object(obj, target)
        g = self._obj_geom[obj]
        if not self._touching(g, self._fix_parts[target]):
            return False
        if any(self.holding(a, obj) for a in self.scene.arms):
            return False
        fx = self._fixtures[target]
        p = self.obj_pos(obj)
        dx, dy = p[0] - fx.pos[0], p[1] - fx.pos[1]
        if p[2] <= fx.pos[2] + (fx.size[2] if fx.kind == "sorter" else 0.0):
            return False
        if fx.kind == "cylinder":
            return float(np.hypot(dx, dy)) <= fx.size[0]
        return abs(dx) <= fx.size[0] and abs(dy) <= fx.size[1]

    def _on_object(self, obj: str, target: str) -> bool:
        if obj == target:
            return False
        g, tg = self._obj_geom[obj], self._obj_geom[target]
        if (min(g, tg), max(g, tg)) not in self._contacts:
            return False
        if any(self.holding(a, obj) for a in self.scene.arms):
            return False
        p, q = self.obj_pos(obj), self.obj_pos(target)
        if p[2] <= q[2]:
            return False
        # Over the target's top face, whichever of its faces is on top.
        R = self.scene.data.geom_xmat[tg].reshape(3, 3)
        local = R.T @ (p - q)
        up = int(np.argmax(np.abs(R[2, :])))
        half = self._obj_half[target]
        return all(abs(local[i]) <= half[i] for i in range(3) if i != up)

    def stable(self, obj: str) -> bool:
        since = self._still_since[obj]
        return since is not None and self.t - since >= STABLE_TIME

    def reachable(self, arm: str, x: str) -> bool:
        rm = self.reach[arm]
        if x in self._obj_geom:
            return rm.reachable(self.obj_pos(x)[:2], z=0.012)
        belt = self.scene.cfg.belt
        if belt is not None and x == belt.name:
            # A belt: the stretch in front of the arm, where it catches things.
            from maroc.skills.library import belt_stretch
            return belt_stretch(belt, rm.base_xy) is not None
        if x in self._fixtures:
            return rm.reachable(self._fixtures[x].pos[:2], z=0.012)
        return rm.reachable(self.scene.zone(x).center, z=0.012)

    def at_pose(self, arm: str, pose: str) -> bool:
        a = self.scene.arms[arm]
        if pose not in POSES:
            raise ValueError(f"unknown pose {pose!r}")
        return float(np.abs(a.q(self.scene.data) - a.home_q).max()) < AT_POSE_TOL

    def zone_free(self, zone: str) -> bool:
        return self.lease_holder(zone) is None

    def in_slot(self, obj: str, hole: str) -> bool:
        """`obj` went through `hole` of a sorter: its centre is over the hole
        and below the lid's top face, and nobody holds it."""
        found = find_hole(self.scene.cfg, hole)
        if found is None:
            raise ValueError(f"unknown hole {hole!r}")
        fx, h = found
        p = self.obj_pos(obj)
        if p[2] >= fx.pos[2] + fx.size[2]:
            return False
        if any(self.holding(a, obj) for a in self.scene.arms):
            return False
        return h.contains((p[0] - fx.pos[0], p[1] - fx.pos[1]))

    def apart(self, cap: str, bottle: str) -> bool:
        """The cap has been screwed off the bottle (its thread let go) and is
        at least APART_DIST from where it sat."""
        th = next((t for t in self.scene.cfg.threads if t.cap == cap and t.bottle == bottle), None)
        if th is None:
            return False
        m, d = self.scene.model, self.scene.data
        if d.eq_active[m.equality(th.joint).id]:
            return False
        seat = d.xpos[m.body(th.joint).id]
        return float(np.linalg.norm(d.xpos[m.body(cap).id] - seat)) >= APART_DIST

    def upright(self, obj: str) -> bool:
        R = self.scene.data.geom_xmat[self._obj_geom[obj]].reshape(3, 3)
        return float(R[2, 2]) >= UPRIGHT_COS

    def connected(self, obj: str, target: str) -> bool:
        """Two bricks, or a brick and a baseplate, snapped together (sim/bricks.py)."""
        from maroc.sim.bricks import connected
        return connected(self.scene, obj, target)

    def at_studs(self, obj: str, target: str, spot: str) -> bool:
        """`obj` sits snapped on at spot 'i_j_k_r' of `target`'s studs
        (sim/bricks.py: corner stud over target's stud (i, j), k bricks up,
        r quarter turns)."""
        from maroc.sim.bricks import parse_spot, seated
        return seated(self.scene, obj, target, parse_spot(spot))

    def holes(self) -> list[str]:
        return [h.name for f in self.scene.cfg.fixtures for h in f.holes]

    # --- evaluation ----------------------------------------------------------
    def holds(self, expr: str) -> bool:
        negated, name, args = parse(expr)
        value = bool(getattr(self, name)(*args))
        return value != negated

    def holds_all(self, exprs) -> bool:
        return all(self.holds(e) for e in exprs)

    def snapshot(self) -> frozenset[str]:
        """Every ground predicate that is currently true."""
        arms = list(self.scene.arms)
        objs = list(self._obj_geom)
        fixtures = list(self._fixtures)
        zones = [z.name for z in self.scene.cfg.zones]
        true: set[str] = set()
        for a in arms:
            if self.gripper_empty(a):
                true.add(f"gripper_empty({a})")
            if self.at_pose(a, "home"):
                true.add(f"at_pose({a},home)")
            for o in objs:
                if self.holding(a, o):
                    true.add(f"holding({a},{o})")
            for x in objs + fixtures + zones:
                if self.reachable(a, x):
                    true.add(f"reachable({a},{x})")
        for o in objs:
            if self.stable(o):
                true.add(f"stable({o})")
            for z in zones:
                if self.in_zone(o, z):
                    true.add(f"in_zone({o},{z})")
            for f in fixtures + [x for x in objs if x != o]:
                if self.on(o, f):
                    true.add(f"on({o},{f})")
        for z in zones:
            if self.zone_free(z):
                true.add(f"zone_free({z})")
        for o in objs:
            for h in self.holes():
                if self.in_slot(o, h):
                    true.add(f"in_slot({o},{h})")
        for th in self.scene.cfg.threads:
            if self.apart(th.cap, th.bottle):
                true.add(f"apart({th.cap},{th.bottle})")
            if self.upright(th.bottle):
                true.add(f"upright({th.bottle})")
        if self._has_bricks:
            from maroc.sim.bricks import latched_pairs
            for a, b, _ in latched_pairs(self.scene):
                true.add(f"connected({a},{b})")
        return frozenset(true)
