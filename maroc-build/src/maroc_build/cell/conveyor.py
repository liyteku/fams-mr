"""Conveyor belt physics hooks: fixed-stream spawner and endless recyclable random feeder."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from maroc_build.perception.predicates import PredicateEngine
from maroc_build.sim import bricks
from maroc_build.sim.scene import Scene
from maroc_build.trace import Trace

DEFAULT_FACTORY_PALETTE: tuple[str, ...] = ("red", "blue", "yellow", "green")
DEFAULT_FACTORY_STUDS: tuple[tuple[int, int], ...] = ((2, 2), (4, 2))


def _drive_belt_contacts(scene: Scene, preds: PredicateEngine, active_names: list[str]) -> None:
    """Maintain constant +x belt velocity on unheld bricks currently touching the belt surface."""
    belt = scene.cfg.belt
    if belt is None or not active_names:
        return
    m, d = scene.model, scene.data
    belt_gid = m.geom(belt.name).id
    for name in active_names:
        if any(preds.holding(a, name) for a in scene.arms):
            continue
        g = m.geom(name).id
        touching = any(
            (c.geom1 == g and c.geom2 == belt_gid) or (c.geom2 == g and c.geom1 == belt_gid)
            for c in d.contact[: d.ncon]
        )
        if touching:
            va = int(m.jnt_dofadr[m.joint(f"{name}/free").id])
            d.qvel[va] = belt.speed
            d.qvel[va + 1] *= 0.5
            d.qvel[va + 5] *= 0.5


class ConveyorHook:
    """Places each brick on the conveyor at its scheduled spawn time (until then it rests
    under the table) and maintains belt velocity along +x for unheld bricks on the belt."""

    def __init__(self) -> None:
        self.spawned: dict[str, float] = {}
        self.fell: dict[str, float] = {}

    def __call__(
        self,
        scene: Scene,
        preds: PredicateEngine,
        t: float,
        trace: Trace | None = None,
    ) -> None:
        belt = scene.cfg.belt
        if belt is None:
            return
        m, d = scene.model, scene.data
        obj_map = {o.name: o for o in scene.cfg.objects}
        for sp in belt.spawns:
            if sp.obj in self.spawned or t < sp.t:
                continue
            obj = obj_map[sp.obj]
            jnt = m.joint(f"{sp.obj}/free")
            qa, va = int(m.jnt_qposadr[jnt.id]), int(m.jnt_dofadr[jnt.id])
            d.qpos[qa : qa + 3] = [belt.x_start, belt.y + sp.dy, belt.top + obj.half_size[2] + 0.001]
            d.qpos[qa + 3 : qa + 7] = [math.cos(sp.yaw / 2), 0.0, 0.0, math.sin(sp.yaw / 2)]
            d.qvel[va : va + 6] = [belt.speed, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.spawned[sp.obj] = t
            if trace is not None:
                trace.event(
                    t,
                    "spawned",
                    obj=sp.obj,
                    color=scene.brick_color(sp.obj),
                    studs=list(obj.studs),
                    yaw_deg=round(math.degrees(sp.yaw), 1),
                )

        on_belt: list[str] = []
        for name, since in list(self.spawned.items()):
            if name in self.fell or t - since < 0.08:
                continue
            g = m.geom(name).id
            p = d.geom_xpos[g]
            if p[2] < belt.top - 0.05:
                self.fell[name] = t
                if trace is not None:
                    trace.event(t, "fell_off", obj=name, color=scene.brick_color(name))
                continue
            on_belt.append(name)

        _drive_belt_contacts(scene, preds, on_belt)


@dataclass(frozen=True)
class EndlessConveyorConfig:
    """Configuration for an instruction-agnostic continuous random conveyor feeder."""

    palette: tuple[str, ...] = DEFAULT_FACTORY_PALETTE
    studs_choices: tuple[tuple[int, int], ...] = DEFAULT_FACTORY_STUDS
    spawn_interval: float = 4.2        # s between consecutive brick spawns
    first_spawn_t: float = 0.2
    max_yaw_deg: float = 15.0          # random yaw in [-max_yaw_deg, +max_yaw_deg]
    max_dy: float = 0.008              # m lateral offset across belt
    stream_mode: str = "bag"           # "bag" (shuffled catalog bag) | "iid" (uniform i.i.d.)
    seed: int = 0
    min_start_clearance: float = 0.11  # m gap required at belt.x_start before spawning


class EndlessConveyorHook:
    """Continuously feeds random LEGO bricks onto the conveyor using a recyclable pool.

    Completely decoupled from user instructions or blueprints:
    - Picks random (color, size, yaw, dy) from the factory catalog (`palette x studs_choices`).
    - Dynamically repaints each recycled pool brick's MuJoCo geoms (`scene.repaint_brick`).
    - Automatically recycles ungrabbed bricks that exit the belt end or fall off the table
      back into the under-table pool for infinite operation.
    """

    def __init__(self, cfg: EndlessConveyorConfig | None = None) -> None:
        self.cfg = cfg or EndlessConveyorConfig()
        self._rng = random.Random(self.cfg.seed)
        self._initialized = False
        self._obj_map: dict[str, object] = {}
        self._park_pos: dict[str, tuple[float, float, float]] = {}
        self._free_pool: dict[tuple[int, int], list[str]] = {}
        self._on_belt: dict[str, float] = {}
        self._stray_since: dict[str, float] = {}
        self._bag: list[tuple[str, tuple[int, int]]] = []
        self._next_spawn_t: float = self.cfg.first_spawn_t
        self.total_spawned: int = 0
        self.total_recycled: int = 0

    def _init_pool(self, scene: Scene) -> None:
        self._initialized = True
        self._obj_map = {o.name: o for o in scene.cfg.objects if o.studs != (0, 0)}
        for studs in self.cfg.studs_choices:
            self._free_pool.setdefault(studs, [])
        for o in scene.cfg.objects:
            if o.studs == (0, 0):
                continue
            self._park_pos[o.name] = o.pos
            if o.pos[2] < -0.1:
                self._free_pool.setdefault(tuple(o.studs), []).append(o.name)

    def _park_brick(self, scene: Scene, name: str) -> None:
        m, d = scene.model, scene.data
        jnt = m.joint(f"{name}/free")
        qa, va = int(m.jnt_qposadr[jnt.id]), int(m.jnt_dofadr[jnt.id])
        px, py, pz = self._park_pos[name]
        d.qpos[qa : qa + 3] = [px, py, pz]
        d.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[va : va + 6] = 0.0

    def recycle_objects(
        self, scene: Scene, names: set[str], t: float = 0.0, trace: Trace | None = None
    ) -> int:
        """Manually recycle specific bricks (e.g. when clearing the baseplate) back to pool."""
        if not self._initialized:
            self._init_pool(scene)
        bricks.unlatch_all(scene, names)
        count = 0
        for name in sorted(names):
            if name not in self._obj_map:
                continue
            self._on_belt.pop(name, None)
            self._park_brick(scene, name)
            studs = tuple(self._obj_map[name].studs)
            pool = self._free_pool.setdefault(studs, [])
            if name not in pool:
                pool.append(name)
                count += 1
                self.total_recycled += 1
                if trace is not None:
                    trace.event(t, "recycled", obj=name, reason="manual")
        return count

    def _next_catalog_choice(self) -> tuple[str, tuple[int, int]] | None:
        available_sizes = [s for s in self.cfg.studs_choices if self._free_pool.get(s)]
        if not available_sizes:
            return None
        if self.cfg.stream_mode == "iid":
            return self._rng.choice(self.cfg.palette), self._rng.choice(available_sizes)
        # Shuffled catalog bag: guarantees every (color, size) appears fairly with zero
        # knowledge of any blueprint, while keeping arrival order genuinely random.
        if not self._bag:
            self._bag = [(c, s) for c in self.cfg.palette for s in self.cfg.studs_choices]
            self._rng.shuffle(self._bag)
        for idx, (col, studs) in enumerate(self._bag):
            if studs in available_sizes:
                self._bag.pop(idx)
                return col, studs
        return self._rng.choice(self.cfg.palette), self._rng.choice(available_sizes)

    def _start_clear(self, scene: Scene) -> bool:
        belt = scene.cfg.belt
        if belt is None:
            return False
        m, d = scene.model, scene.data
        for name in self._on_belt:
            p = d.geom_xpos[m.geom(name).id]
            if (
                abs(float(p[1]) - belt.y) < 0.08
                and float(p[2]) >= belt.top - 0.02
                and float(p[0]) < belt.x_start + self.cfg.min_start_clearance
            ):
                return False
        return True

    def __call__(
        self,
        scene: Scene,
        preds: PredicateEngine,
        t: float,
        trace: Trace | None = None,
    ) -> None:
        belt = scene.cfg.belt
        if belt is None:
            return
        if not self._initialized:
            self._init_pool(scene)

        m, d = scene.model, scene.data
        latched = {n for a, b, _ in bricks.latched_pairs(scene) for n in (a, b)}

        # 1. Recycle unheld, unlatched bricks that reached the belt end or fell off the table.
        active_on_belt: list[str] = []
        for name, since in list(self._on_belt.items()):
            if t - since < 0.12:
                active_on_belt.append(name)
                continue
            if any(preds.holding(a, name) for a in scene.arms):
                # Claimed and lifted off the belt by an arm; no longer owned by conveyor.
                self._on_belt.pop(name, None)
                continue
            if name in latched:
                self._on_belt.pop(name, None)
                continue
            p = d.geom_xpos[m.geom(name).id]
            in_buf = any(z.contains(p[:2]) for z in scene.cfg.zones)
            if in_buf and p[2] > -0.02:
                self._on_belt.pop(name, None)
                continue
            past_end = float(p[0]) >= belt.x_end - 0.015 and abs(float(p[1]) - belt.y) < 0.09
            fell = float(p[2]) < belt.top - 0.05
            if past_end or fell:
                self._on_belt.pop(name, None)
                self._park_brick(scene, name)
                studs = tuple(self._obj_map[name].studs)
                if name not in self._free_pool.setdefault(studs, []):
                    self._free_pool[studs].append(name)
                self.total_recycled += 1
                if trace is not None:
                    trace.event(
                        t,
                        "recycled",
                        obj=name,
                        reason="belt_end" if past_end else "fell_off",
                    )
                continue
            active_on_belt.append(name)

        # Also recycle any unlatched, unheld brick that dropped off the table or sat stray
        # outside the belt, buffers, and baseplate for > 3.0s.
        belt_gid = m.geom(belt.name).id
        plate_fx = next((f for f in scene.cfg.fixtures if f.studs != (0, 0)), None)
        for name, obj in self._obj_map.items():
            if name in self._on_belt or name in latched:
                self._stray_since.pop(name, None)
                continue
            studs = tuple(obj.studs)
            if name in self._free_pool.get(studs, ()):
                self._stray_since.pop(name, None)
                continue
            if any(preds.holding(a, name) for a in scene.arms):
                self._stray_since.pop(name, None)
                continue
            p = d.geom_xpos[m.geom(name).id]
            in_buf = any(z.contains(p[:2]) for z in scene.cfg.zones)
            on_plate = (
                plate_fx is not None
                and abs(float(p[0]) - plate_fx.pos[0]) <= plate_fx.size[0] + 0.02
                and abs(float(p[1]) - plate_fx.pos[1]) <= plate_fx.size[1] + 0.02
            )
            on_belt_surf = preds._touching(m.geom(name).id, {belt_gid})
            if float(p[2]) < -0.08:
                self._stray_since.pop(name, None)
                self._park_brick(scene, name)
                self._free_pool.setdefault(studs, []).append(name)
                self.total_recycled += 1
                if trace is not None:
                    trace.event(t, "recycled", obj=name, reason="dropped")
            elif not in_buf and not on_plate and not on_belt_surf:
                since = self._stray_since.setdefault(name, t)
                if t - since >= 3.0:
                    self._stray_since.pop(name, None)
                    self._park_brick(scene, name)
                    self._free_pool.setdefault(studs, []).append(name)
                    self.total_recycled += 1
                    if trace is not None:
                        trace.event(t, "recycled", obj=name, reason="stray")
            else:
                self._stray_since.pop(name, None)

        # 2. Spawn next random brick from the free pool whenever interval elapsed & start is clear.
        if t >= self._next_spawn_t and self._start_clear(scene):
            choice = self._next_catalog_choice()
            if choice is not None:
                color, studs = choice
                name = self._free_pool[studs].pop(0)
                obj = self._obj_map[name]
                scene.repaint_brick(name, color)
                yaw = math.radians(self._rng.uniform(-self.cfg.max_yaw_deg, self.cfg.max_yaw_deg))
                dy = self._rng.uniform(-self.cfg.max_dy, self.cfg.max_dy)
                jnt = m.joint(f"{name}/free")
                qa, va = int(m.jnt_qposadr[jnt.id]), int(m.jnt_dofadr[jnt.id])
                d.qpos[qa : qa + 3] = [belt.x_start, belt.y + dy, belt.top + obj.half_size[2] + 0.001]
                d.qpos[qa + 3 : qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
                d.qvel[va : va + 6] = [belt.speed, 0.0, 0.0, 0.0, 0.0, 0.0]
                self._on_belt[name] = t
                active_on_belt.append(name)
                self.total_spawned += 1
                self._next_spawn_t = t + self.cfg.spawn_interval
                if trace is not None:
                    trace.event(
                        t,
                        "spawned",
                        obj=name,
                        color=color,
                        studs=list(studs),
                        yaw_deg=round(math.degrees(yaw), 1),
                    )
            else:
                self._next_spawn_t = t + 0.5

        # 3. Hold all idle free-pool bricks suspended under the table (zero floor contacts!).
        for pool in self._free_pool.values():
            for name in pool:
                self._park_brick(scene, name)

        # 4. Maintain belt velocity on active belt bricks.
        _drive_belt_contacts(scene, preds, active_on_belt)
