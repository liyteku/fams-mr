"""Plan checker: everything a plan must pass before any arm moves.

Stages (cheap to expensive), stopping at the first that fails:

1. structure   - schema, skill whitelist, grounded names, parseable predicates, acyclic
2. symbolic    - step through the plan tracking who holds what and where objects
                 are; flags unreachable picks/places, wrong holders, busy grippers;
                 adds zone leases for picks from / places into zones
3. ordering    - steps that share an arm must be ordered by dependencies
4. goal        - the symbolic end state satisfies the goal predicates it can judge
5. dry run     - execute the plan in a copy of the current MuJoCo state with the
                 rule policy; catches reach, collision and timing problems

Error strings are written to be shown back to the planning LLM.
"""

from __future__ import annotations

from collections import defaultdict

from dataclasses import dataclass, field

import mujoco
import numpy as np

from maroc.coord.taskgraph import Node, TaskGraph, validate
from maroc.perception.predicates import parse
from maroc.sim.bricks import (
    cells,
    lattice_offset,
    latched_pairs,
    over,
    parse_spot,
    plate_spot,
    spot_on,
    stacked_spot,
    studded,
    turned,
    within,
)
from maroc.skills.library import SKILLS, TAKE_OFFSET, can_insert
from maroc.trace import Trace


@dataclass
class World:
    """What a planner may look at: the live scene and its derived state."""

    scene: object                      # maroc.sim.scene.Scene
    preds: object                      # PredicateEngine
    reach: dict                        # arm -> ReachMap
    # How plans will be carried out (Coordinator(concurrent=...)): dry runs
    # execute them the same way, so their times compare what will happen.
    concurrent: bool = False
    # The hooks that are part of the world (a belt, a thread;
    # TaskSpec.world_hooks): dry runs need them as the run does, or the belt
    # brings nothing. Not fault injections.
    hooks: object = None               # () -> list of hooks, fresh each call


@dataclass
class CheckReport:
    ok: bool
    stage: str = ""
    errors: list[str] = field(default_factory=list)
    dry_run: dict | None = None


def _ancestors(graph: TaskGraph) -> dict[str, set[str]]:
    parents = {n.id: set(graph.predecessors(n.id)) for n in graph.nodes}
    out: dict[str, set[str]] = {}
    for nid in graph.topo_order():
        acc = set(parents[nid])
        for p in parents[nid]:
            acc |= out[p]
        out[nid] = acc
    return out


def _fmt_xy(xy) -> str:
    return f"({xy[0]:.2f}, {xy[1]:.2f})"


@dataclass
class SymbolicState:
    holder: dict[str, str | None]                    # object -> arm holding it
    loc: dict[str, tuple[np.ndarray, str | None]]    # object -> (xy, zone it is in)
    on: dict[str, str | None]                        # object -> fixture or object it rests on


# An air handover holds the object at both ends at once: the giver this far
# from its centre on one side and the taker TAKE_OFFSET on the other, each
# jaw about 1.5 cm wide. Shorter objects (blocks) cannot be passed this way.
HANDOVER_MIN_HALF = TAKE_OFFSET + 0.015


class SymbolicSim:
    """The symbolic check one step at a time: who holds what and where each
    object is, and what goes wrong at each step. symbolic_check runs it over
    the plan's own order; the scheduler (schedule.py) tries other orders."""

    def __init__(self, world: World):
        scene, preds = world.scene, world.preds
        self.arms = list(scene.arms)
        self.reach = world.reach
        self.fixtures = {f.name: f for f in scene.cfg.fixtures}
        self.zones = {z.name: z for z in scene.cfg.zones}
        self.objs = scene.object_names()
        self.long_half = {o.name: max(o.half_size[:2]) for o in scene.cfg.objects}
        # Where each arm's base stands along x now (an arm on a
        # rail moves; a fixed one stays at its mount).
        self.base_x = {a: float(arm.mount.pos[0] + arm.slide(scene.data))
                       for a, arm in scene.arms.items()}
        self.on_rail = {a for a, arm in scene.arms.items() if arm.rail is not None}
        self.st = SymbolicState(
            holder={o: next((a for a in scene.arms if preds.holding(a, o)), None)
                    for o in self.objs},
            loc={o: (np.asarray(preds.obj_pos(o)[:2]), self.zone_of(preds.obj_pos(o)[:2]))
                 for o in self.objs},
            on={o: next((f for f in [*self.fixtures, *self.objs] if f != o and preds.on(o, f)),
                        None) for o in self.objs},
        )
        self.moved_by: dict[str, str] = {}  # object -> the last step that picked, placed or passed it
        # Duplo bricks and baseplates: a baseplate takes several
        # bricks, each pressed on at its own place on the studs.
        self.studded = studded(scene.cfg)
        # plate -> {brick: its studs there} for each brick snapped onto it now.
        self.on_plate: dict[str, dict[str, set]] = defaultdict(dict)
        for a, b, _ in latched_pairs(scene):
            plate, brick = (a, b) if self.studded[a].plate else (b, a) if self.studded[b].plate \
                else (None, None)
            if plate is not None:
                self.on_plate[plate][brick] = cells(self.studded[brick].studs,
                                                    spot_on(scene, brick, plate, self.studded))
        # The bricks on a baseplate's studs as the plan goes (L3 on bricks):
        # brick -> (plate, (i, j, k, r)) on that plate's own
        # studs, for those snapped into what stands on a plate now and those
        # the plan presses on; and the pairs snapped together (connected).
        self.spots: dict[str, tuple[str, tuple[int, int, int, int]]] = {}
        self.snaps: set[frozenset[str]] = {frozenset((a, b)) for a, b, _ in latched_pairs(scene)}
        for p, s in self.studded.items():
            if s.plate:
                for b, sb in self.studded.items():
                    spot = None if sb.plate else plate_spot(scene, b, p, self.studded)
                    if spot is not None:
                        self.spots[b] = (p, spot)
        # Hard tasks: holes in a sorter's lid, caps screwed onto
        # bottles, the colour of each object (its label's first word), and
        # the arms whose carry steps for (object, target) came so far.
        self.holes = {h.name: (f, h) for f in scene.cfg.fixtures for h in f.holes}
        self.threads = {t.cap: t for t in scene.cfg.threads}
        self.colour = {o.name: (o.label.split() or [""])[0] for o in scene.cfg.objects}
        self.carrying: dict[tuple[str, str], list[str]] = {}
        # Handles (carry2): each one's offset from its object's centre on the
        # table, which a carry keeps; an arm carries by the one nearest it.
        self.handles: dict[str, list[np.ndarray]] = {}
        for o in scene.cfg.objects:
            c, s = np.cos(o.yaw), np.sin(o.yaw)
            offs = [np.array([c * q.pos[0] - s * q.pos[1], s * q.pos[0] + c * q.pos[1]])
                    for q in o.parts if q.handle]
            if offs:
                self.handles[o.name] = offs

    def copy(self) -> SymbolicSim:
        new = object.__new__(SymbolicSim)
        new.__dict__.update(self.__dict__)
        new.st = SymbolicState(dict(self.st.holder), dict(self.st.loc), dict(self.st.on))
        new.moved_by = dict(self.moved_by)
        new.carrying = {k: list(v) for k, v in self.carrying.items()}
        new.spots = dict(self.spots)
        new.snaps = set(self.snaps)
        return new

    def grip_xy(self, arm: str, o: str, at=None) -> np.ndarray:
        """Where `arm` takes hold of `o` when o's centre is at `at` (where it
        is now by default): the handle nearest the arm, as the arm itself
        chooses it (ArmAgent._near_handle), or the centre of an object
        without handles. A carrying arm reaches its handle,
        not the tray's middle, at the start and on the target."""
        here = self.st.loc[o][0]
        at = here if at is None else np.asarray(at)
        offs = self.handles.get(o)
        if not offs:
            return np.asarray(at)
        base = self.reach[arm].base_xy
        near = min(offs, key=lambda v: float(np.linalg.norm(here + v - base)))
        return np.asarray(at) + near

    def hole_xy(self, hole: str) -> np.ndarray:
        f, h = self.holes[hole]
        return np.asarray(f.pos[:2]) + np.asarray(h.center)

    def key(self) -> tuple:
        """The state, for telling apart orders that end up in different ones."""
        return (tuple(sorted((o, h) for o, h in self.st.holder.items() if h)),
                tuple(sorted((o, f) for o, f in self.st.on.items() if f)),
                tuple(sorted((o, z) for o, (_, z) in self.st.loc.items() if z)),
                tuple(sorted((o, *np.round(xy, 4)) for o, (xy, _) in self.st.loc.items())))

    def zone_of(self, xy) -> str | None:
        return next((z.name for z in self.zones.values() if z.contains(xy)), None)

    def reachable(self, arm: str, xy) -> bool:
        return self.reach[arm].reachable(xy, z=0.012)

    def held_by(self, arm: str) -> str | None:
        return next((o for o, h in self.st.holder.items() if h == arm), None)

    def who_can(self, xy) -> str:
        """Which arms can reach a place: told with every 'cannot reach'."""
        can = [a for a in self.arms if self.reachable(a, xy)]
        return (f"; only {can[0]} can reach it" if len(can) == 1
                else f"; {' and '.join(can)} can reach it" if can else "; no arm can reach it")

    def where(self, o: str) -> str:
        xy, z = self.st.loc[o]
        return f"in zone {z}" if z else f"at {_fmt_xy(xy)}"

    def now(self, o: str) -> str:
        at = f"held by {self.st.holder[o]}" if self.st.holder.get(o) else self.where(o)
        return f"{at} (after step {self.moved_by[o]})" if o in self.moved_by else at

    def on_top(self, x: str) -> list[str]:
        """Objects resting on x (an object or a fixture), nobody holding them;
        for a brick on a plate's studs, also the bricks of the layer above
        that cover any of its studs."""
        out = [o for o in self.objs if self.st.on.get(o) == x and not self.st.holder.get(o)]
        if x in self.spots:
            p, at = self.spots[x]
            mine = self.cells_of(x)
            out += [b for b, c in self.layer(p, at[2] + 1).items() if c & mine and b not in out]
        return out

    # --- bricks on a baseplate's studs ----------------------

    def cells_of(self, b: str) -> set[tuple[int, int]]:
        return cells(self.studded[b].studs, self.spots[b][1])

    def layer(self, plate: str, k: int) -> dict[str, set[tuple[int, int]]]:
        """The bricks in layer k on the plate's studs, and the studs each covers."""
        return {b: self.cells_of(b) for b, (p, at) in self.spots.items()
                if p == plate and at[2] == k}

    def spot_text(self, b: str) -> str:
        p, at = self.spots[b]
        under = sorted(self.snapped_under(b))
        return (f"{b} is then at {list(at)} on {p}'s studs (layer {at[2]}), snapped onto "
                f"{' and '.join(under) if under else 'nothing'}")

    def snapped_under(self, b: str) -> set[str]:
        """What a brick on a plate's studs is snapped onto: the plate (layer
        0), or the bricks of the layer below under it."""
        p, at = self.spots[b]
        if at[2] == 0:
            return {p}
        mine = self.cells_of(b)
        return {c for c, cc in self.layer(p, at[2] - 1).items() if cc & mine}

    def supports(self, b: str) -> set[str]:
        """What on(b, x) holds for, for a brick on a plate's studs: the plate
        (layer 0), or a brick under it that its centre is over (as the
        predicate asks, perception/predicates.py: the bridge's top brick,
        resting on two piers, is on neither)."""
        p, at = self.spots[b]
        if at[2] == 0:
            return {p}
        studs = self.studded[b].studs
        return {c for c in self.snapped_under(b)
                if over(studs, at, self.studded[c].studs, self.spots[c][1])}

    def judge(self, expr: str) -> bool | None:
        """A predicate as it stands at this point of the plan; None for those
        only the dry run judges."""
        negated, name, args = parse(expr)
        st = self.st
        if name == "on":
            o, x = args
            if o in self.spots and not st.holder.get(o):
                value = x in self.supports(o)
            else:
                value = st.on.get(o) == x and st.holder.get(o) is None
        elif name == "holding":
            value = st.holder.get(args[1]) == args[0]
        elif name == "gripper_empty":
            value = all(h != args[0] for h in st.holder.values())
        elif name == "in_zone":
            value = st.loc.get(args[0], (None, None))[1] == args[1]
        elif name == "connected":
            value = frozenset(args) in self.snaps
        elif name == "at_studs":
            o, p, spot = args
            if p not in self.studded or not self.studded[p].plate or o not in self.studded:
                return None
            try:
                at = parse_spot(spot)
            except ValueError:
                return None
            # The same studs in the same layer (a turn that leaves the brick
            # looking the same is the same place).
            here = self.spots.get(o)
            studs = self.studded[o].studs
            value = (here is not None and here[0] == p and not st.holder.get(o)
                     and here[1][2] == at[2] and cells(studs, here[1]) == cells(studs, at))
        else:
            return None
        return value != negated

    def why(self, expr: str, post: bool = False) -> str:
        """Where the bricks a predicate names are then, and how to say it
        instead, for a rejection (`post`: of a step's post, the step itself
        being right)."""
        try:
            _, name, args = parse(expr)
        except ValueError:
            return ""
        said = [self.spot_text(a) for a in args if a in self.spots and not self.st.holder.get(a)]
        if not said:
            return ""
        where = "in its post" if post else "in the goal"
        fine = "the step itself is right; " if post else ""
        if name == "connected" and len(args) == 2 and all(a in self.spots for a in args) \
                and self.spots[args[0]][1][2] == self.spots[args[1]][1][2]:
            said.append(f"two bricks side by side in one layer are not snapped together; {fine}"
                        f"leave {expr} out {where}")
        elif name == "at_studs" and args[0] in self.spots and not self.st.holder.get(args[0]):
            at = self.spots[args[0]][1]
            said.append(f"the plan's steps put {args[0]} at {list(at)}: make {where[3:]} and "
                        "the steps' \"at\" agree")
        elif name in ("on", "connected") and args[0] in self.spots \
                and not self.st.holder.get(args[0]):
            # on() asks for the brick's middle over the other's top, which a
            # brick on studs need not be: where it is, at_studs says.
            p, at = self.spots[args[0]]
            said.append(f"{fine}write at_studs({args[0]},{p},{'_'.join(str(v) for v in at)}) "
                        f"{where} instead")
        return f" ({'; '.join(said)})"

    def press(self, n: Node, o: str, tgt: str, at, arm: str) -> tuple[list[str], np.ndarray | None]:
        """A brick pressed onto studs at `at`: onto a baseplate's (`at` on the
        plate's own studs, any layer) or onto a brick's that stands on a
        plate. Its errors, and where on the table it goes (None: not on a
        plate's studs). Records its place and what it snaps onto."""
        nid, studs = n.id, self.studded[o].studs
        if self.studded[tgt].plate:
            plate, spot = tgt, tuple(int(v) for v in at)
        elif tgt in self.spots:
            plate = self.spots[tgt][0]
            spot = stacked_spot(self.spots[tgt][1], self.studded[tgt].studs, studs, at)
        else:
            return [], None
        errors = []
        i, j, k, r = spot
        n_, m_ = turned(studs, r)
        mine = cells(studs, spot)
        here = f"{o} at {list(spot)} on {plate}" if plate == tgt else \
            f"{o} on {tgt} (at {list(spot)} on {plate}'s studs)"
        ns, ms = self.studded[plate].studs
        if k == 0 and not within((ns, ms), studs, spot):
            errors.append(f"step {nid}: {here} would stick out past the plate's edge: on the "
                          f"plate itself (layer 0) a brick must stand on its {ns} x {ms} studs; "
                          f"a {n_} x {m_} brick (along x, along y) there takes i from 0 to "
                          f"{ns - n_} and j from 0 to {ms - m_}")
        for b, c in self.layer(plate, k).items():
            if b != o and c & mine:
                errors.append(f"step {nid}: {here} would cover studs that {b} covers in layer "
                              f"{k} ({b} is at {list(self.spots[b][1])}): two bricks of one "
                              "layer cannot share a stud")
        for b, c in self.layer(plate, k + 1).items():
            if b != o and c & mine:
                errors.append(f"step {nid}: {here} would go under {b}, which is already above "
                              f"those studs in layer {k + 1}")
        under = set()
        if k > 0:
            under = {b for b, c in self.layer(plate, k - 1).items() if b != o and c & mine}
            if not under:
                errors.append(f"step {nid}: {here} would rest on nothing: in layer {k - 1} no "
                              f"brick covers any of the studs it covers (i {i}-{i + n_ - 1}, j "
                              f"{j}-{j + m_ - 1}) by then; the bricks under it must be pressed "
                              "on first, with their steps in its 'after'")
        self.spots[o] = (plate, spot)
        self.snaps |= {frozenset((o, x)) for x in (under if k > 0 else {plate})}
        off = lattice_offset(self.studded[plate], studs, spot)
        return errors, np.asarray(self.fixtures[plate].pos[:2]) + off[:2]

    def post_errors(self, n: Node, o: str) -> list[str]:
        """The posts of a step that put brick o down that would not hold
        right after it, of those judged here (holding, gripper_empty, on,
        at_studs, connected, ...): the executor judges every post when the
        step ends, so a wrong one fails the step. Said here, the planner
        hears it before the dry run, and not behind an ordering error."""
        out = []
        for expr in n.post:
            try:
                parse(expr)
            except ValueError:
                continue
            if self.judge(expr) is False:
                out.append(f"step {n.id}: its post {expr!r} would not hold after it"
                           f"{self.why(expr, post=True)}")
        return out

    def step(self, n: Node, annotate: bool = True) -> list[str]:
        """Apply one step; its errors. With `annotate`, adds a zone resource
        to a step that picks from or places into a zone."""
        st, fixtures, zones, nid = self.st, self.fixtures, self.zones, n.id
        reachable, held_by, who_can = self.reachable, self.held_by, self.who_can
        where, now, on_top, zone_of = self.where, self.now, self.on_top, self.zone_of

        self.used = [n.zone] if n.type == "handover" and n.zone else []  # zones the step uses

        def add_zone(zone: str) -> None:
            if zones[zone].area:
                return   # a region of the open table: nobody holds it
            if zone not in self.used:
                self.used.append(zone)
            if annotate and f"zone:{zone}" not in n.resources:
                n.resources = sorted({*n.resources, f"zone:{zone}"})

        errors: list[str] = []
        if n.type == "handover":
            o, g, t = n.obj, n.giver, n.taker
            if o in self.long_half and self.long_half[o] < HANDOVER_MIN_HALF:
                errors.append(f"step {nid}: {o} is too small to hand over in the air: both "
                              f"grippers must hold it at once, one at each end, which takes "
                              f"about {2 * HANDOVER_MIN_HALF * 100:.0f} cm and {o} is "
                              f"{2 * self.long_half[o] * 100:.1f} cm long; let one arm carry it to "
                              "where it goes, or set it down where the other arm can reach it")
            if st.holder.get(o) != g:
                errors.append(f"step {nid}: handover needs {g} to hold {o}, but then it is {now(o)}")
            if held_by(t):
                errors.append(f"step {nid}: taker {t} is still holding {held_by(t)}")
            for arm in (g, t):
                if not reachable(arm, zones[n.zone].center):
                    errors.append(f"step {nid}: {arm} cannot reach zone {n.zone}")
            st.holder[o], st.on[o], self.moved_by[o] = t, None, nid
            return errors
        arm = n.arm
        if n.skill == "pick":
            o = n.args.get("obj")
            if st.holder.get(o):
                errors.append(f"step {nid}: {arm} cannot pick {o}: it is held by {st.holder[o]}")
            elif on_top(o):
                errors.append(f"step {nid}: {arm} cannot pick {o}: {', '.join(on_top(o))} is on "
                              "top of it")
            elif held_by(arm):
                errors.append(f"step {nid}: {arm} cannot pick {o}: its gripper still holds {held_by(arm)}")
            elif not reachable(arm, st.loc[o][0]):
                errors.append(f"step {nid}: {arm} cannot reach {o} ({where(o)})"
                              f"{who_can(st.loc[o][0])}")
            if st.loc[o][1]:
                add_zone(st.loc[o][1])
            st.holder[o], st.on[o], self.moved_by[o] = arm, None, nid
            if o in self.studded:
                self.spots.pop(o, None)
                self.snaps = {s for s in self.snaps if o not in s}
        elif n.skill == "place":
            o, tgt = n.args.get("obj"), n.args.get("target")
            if st.holder.get(o) != arm:
                errors.append(f"step {nid}: {arm} cannot place {o}: it is not holding it; "
                              f"{o} is {now(o)}")
            if tgt in fixtures:
                xy = np.asarray(fixtures[tgt].pos[:2])
                at = n.args.get("at")
                on_studs = at is not None and o in self.studded and tgt in self.studded
                if on_studs:
                    pressed, xy = self.press(n, o, tgt, at, arm)
                    errors += pressed
                    if not reachable(arm, xy):
                        errors.append(f"step {nid}: {arm} cannot reach {tgt}'s studs at "
                                      f"{list(at)} ({_fmt_xy(xy)}){who_can(xy)}")
                elif not reachable(arm, xy):
                    errors.append(f"step {nid}: {arm} cannot reach {tgt}{who_can(xy)}")
                if [x for x in on_top(tgt) if x != o] and not on_studs:
                    errors.append(f"step {nid}: {tgt} already has {', '.join(on_top(tgt))} on it; "
                                  "it takes one object")
                if zone_of(xy):
                    add_zone(zone_of(xy))
                st.loc[o], st.on[o] = (xy, zone_of(xy)), tgt
            elif tgt in st.loc:
                # Stacking on another object. A brick pressed onto the studs of
                # a brick that stands on a plate's studs goes by the plate's
                # studs (press), not one thing on top of another.
                at = n.args.get("at")
                bricks = at is not None and o in self.studded and tgt in self.studded
                lattice = bricks and tgt in self.spots and tgt != o and not st.holder.get(tgt)
                if tgt == o:
                    errors.append(f"step {nid}: {o} cannot be placed on itself")
                elif st.holder.get(tgt):
                    errors.append(f"step {nid}: {arm} cannot place {o} on {tgt}: {tgt} is held "
                                  f"by {st.holder[tgt]}")
                elif [x for x in on_top(tgt) if x != o] and not lattice:
                    errors.append(f"step {nid}: {arm} cannot place {o} on {tgt}: "
                                  f"{', '.join(on_top(tgt))} is already on it")
                elif not reachable(arm, st.loc[tgt][0]):
                    errors.append(f"step {nid}: {arm} cannot reach {tgt} ({where(tgt)})"
                                  f"{who_can(st.loc[tgt][0])}")
                if lattice:
                    errors += self.press(n, o, tgt, at, arm)[0]
                elif bricks and tgt != o:
                    self.snaps.add(frozenset((o, tgt)))     # a tower off the plates
                if st.loc[tgt][1]:
                    add_zone(st.loc[tgt][1])
                st.loc[o], st.on[o] = st.loc[tgt], tgt
            elif tgt in zones:
                if not reachable(arm, zones[tgt].center):
                    errors.append(f"step {nid}: {arm} cannot reach zone {tgt}")
                # A bin or a region of the open table (Zone.many) takes several
                # things, each where there is room; any other zone's table one.
                many = zones[tgt].many
                blocked = [f for f, fx in fixtures.items() if zones[tgt].contains(fx.pos[:2])]
                if blocked and not many:
                    errors.append(f"step {nid}: zone {tgt} is occupied by {', '.join(blocked)}; "
                                  "nothing can be set down there")
                lying = [x for x in self.objs if x != o and st.loc[x][1] == tgt
                         and not st.holder.get(x) and st.on.get(x) is None]
                if lying and not many:
                    errors.append(f"step {nid}: zone {tgt} still has {lying[0]} on its table "
                                  f"({now(lying[0])}); it takes one object at a time, so take "
                                  f"{lying[0]} out first")
                add_zone(tgt)
                st.loc[o], st.on[o] = (np.asarray(zones[tgt].center), tgt), None
            elif tgt in self.holes:
                # Through a hole of a sorter's lid: into the box.
                xy = self.hole_xy(tgt)
                if not can_insert(self.reach[arm], xy):
                    can = [a for a in self.arms if can_insert(self.reach[a], xy)]
                    errors.append(f"step {nid}: {arm} cannot put a block through {tgt} (it must be "
                                  f"within 20 cm of the arm's base); "
                                  f"{' and '.join(can) + ' can' if can else 'no arm can'}")
                st.loc[o], st.on[o] = (xy, None), None
            else:
                errors.append(f"step {nid}: place target {tgt!r} is not a fixture, an object, "
                              "a zone or a hole")
            st.holder[o], self.moved_by[o] = None, nid
            if o in self.studded and not errors:
                errors += self.post_errors(n, o)
        elif n.skill == "hold":
            o = n.args.get("obj")
            if st.holder.get(o):
                errors.append(f"step {nid}: {arm} cannot hold {o}: it is held by {st.holder[o]}")
            elif held_by(arm):
                errors.append(f"step {nid}: {arm} cannot hold {o}: its gripper still holds "
                              f"{held_by(arm)}")
            elif not reachable(arm, st.loc[o][0]):
                errors.append(f"step {nid}: {arm} cannot reach {o} ({where(o)}){who_can(st.loc[o][0])}")
            st.holder[o], self.moved_by[o] = arm, nid   # where it stands
        elif n.skill == "twist":
            o = n.args.get("obj")
            th = self.threads.get(o)
            if th is None:
                errors.append(f"step {nid}: {o} is not screwed onto anything; twist unscrews a cap")
            else:
                holder = st.holder.get(th.bottle)
                if holder in (None, arm):
                    errors.append(f"step {nid}: to unscrew {o}, another arm must be holding "
                                  f"{th.bottle} still (a hold step before this one, not yet "
                                  f"released); {th.bottle} is {now(th.bottle)}")
                if held_by(arm):
                    errors.append(f"step {nid}: {arm} cannot twist {o}: its gripper still holds "
                                  f"{held_by(arm)}")
                if not reachable(arm, st.loc[o][0]):
                    errors.append(f"step {nid}: {arm} cannot reach {o}{who_can(st.loc[o][0])}")
            st.holder[o], st.on[o], self.moved_by[o] = arm, None, nid
        elif n.skill == "release":
            o = n.args.get("obj")
            if st.holder.get(o) != arm:
                errors.append(f"step {nid}: {arm} cannot release {o}: it is not holding it; "
                              f"{o} is {now(o)}")
            st.holder[o], self.moved_by[o] = None, nid
        elif n.skill == "sort":
            bins = [b.strip() for b in str(n.args.get("target") or "").split(",") if b.strip()]
            if not bins:
                errors.append(f"step {nid}: a sort step names the bins it fills in 'target'")
            for b in bins:
                if b not in zones:
                    errors.append(f"step {nid}: {b!r} is not a bin (a zone)")
                elif not reachable(arm, zones[b].center):
                    errors.append(f"step {nid}: {arm} cannot reach bin {b}{who_can(zones[b].center)}")
                else:
                    for o in self.objs:
                        if self.colour[o] == b.removesuffix("_bin"):
                            st.loc[o], st.on[o] = (np.asarray(zones[b].center), b), None
        elif n.skill == "carry":
            o, tgt = n.args.get("obj"), n.args.get("target")
            if held_by(arm):
                errors.append(f"step {nid}: {arm} cannot carry {o}: its gripper still holds "
                              f"{held_by(arm)}")
            if not reachable(arm, self.grip_xy(arm, o)):
                errors.append(f"step {nid}: {arm} cannot reach {o} ({where(o)}){who_can(st.loc[o][0])}")
            if tgt not in fixtures:
                errors.append(f"step {nid}: carry puts {o} down on a fixture; {tgt!r} is not one")
            elif not reachable(arm, self.grip_xy(arm, o, fixtures[tgt].pos[:2])):
                errors.append(f"step {nid}: {arm} cannot reach {tgt}{who_can(fixtures[tgt].pos[:2])}")
            arms = self.carrying.setdefault((o, tgt), [])
            if arm in arms:
                errors.append(f"step {nid}: {arm} carries {o} twice")
            arms.append(arm)
            if len(arms) == 2 and tgt in fixtures:
                # Both hands on it: it goes, with what rests on it.
                xy = np.asarray(fixtures[tgt].pos[:2])
                riders = [x for x in self.objs if st.on.get(x) == o]
                st.loc[o], st.on[o], self.moved_by[o] = (xy, zone_of(xy)), tgt, nid
                for x in riders:
                    st.loc[x] = (xy, zone_of(xy))
        return errors


def symbolic_run(graph: TaskGraph, world: World) -> tuple[list[str], SymbolicSim]:
    """Step through the plan tracking holders and object locations. Adds zone
    resources to nodes that pick from or place into a zone. Returns the
    errors and the simulation at the plan's end."""
    sim = SymbolicSim(world)
    errors: list[str] = []
    for nid in graph.topo_order():
        errors += sim.step(graph.node(nid))
    for (o, tgt), arms in sim.carrying.items():
        if len(arms) == 1:
            errors.append(f"{arms[0]} carries {o} alone: carry takes two arms, each with its own "
                          f"carry step for {o} onto {tgt}, the two at the same time")
    return errors, sim


def symbolic_check(graph: TaskGraph, world: World) -> tuple[list[str], SymbolicState]:
    errors, sim = symbolic_run(graph, world)
    return errors, sim.st


def _does(n: Node) -> str:
    if n.type == "handover":
        return f"{n.giver} hands {n.obj} to {n.taker}"
    obj, tgt = n.args.get("obj"), n.args.get("target")
    return f"{n.arm} {n.skill}s {obj or ''}{f' on {tgt}' if tgt else ''}".strip()


def ordering_check(graph: TaskGraph, plates: frozenset[str] = frozenset()) -> list[str]:
    """Steps that use the same arm, or the same object (moving it, or setting
    something on it), must be ordered: otherwise which comes first depends
    on timing, and the arms run every unordered step at once. A baseplate
    (`plates`) takes bricks one arm at a time: an arm pressing
    a brick on works right over it, so the steps that put bricks on one plate
    are ordered too, which also keeps a brick on top after those under it."""
    anc = _ancestors(graph)
    errors = []
    by_arm: dict[str, list[Node]] = {}
    by_obj: dict[str, list[Node]] = {}
    for n in graph.nodes:
        for a in n.arms:
            by_arm.setdefault(a, []).append(n)
        touched = {n.obj} if n.type == "handover" else {n.args.get("obj"), n.args.get("target")}
        for o in touched - {None}:
            by_obj.setdefault(o, []).append(n)
    for arm, nodes in by_arm.items():
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                if a.id not in anc[b.id] and b.id not in anc[a.id]:
                    errors.append(f"steps {a.id} and {b.id} both use arm {arm} but neither comes "
                                  f"after the other; add one to the other's 'after' list")
    for obj, nodes in by_obj.items():
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                if _together(a, b):
                    if a.id in anc[b.id] or b.id in anc[a.id]:
                        errors.append(f"steps {a.id} and {b.id} carry {obj} together and must run "
                                      "at the same time: neither may list the other in 'after'")
                    continue
                if a.skill == b.skill == "sort":
                    continue   # standing steps of different arms, side by side
                if not set(a.arms) & set(b.arms) and a.id not in anc[b.id] \
                        and b.id not in anc[a.id]:
                    if obj in plates:
                        errors.append(f"steps {a.id} ({_does(a)}) and {b.id} ({_does(b)}) both "
                                      f"press a brick onto {obj}, but neither comes after the "
                                      "other: one arm at a time works over a baseplate, so add "
                                      "one to the other's 'after' list (a brick that goes on top "
                                      "of another after that one)")
                        continue
                    errors.append(f"steps {a.id} ({_does(a)}) and {b.id} ({_does(b)}) both "
                                  f"involve {obj} but neither comes after the other, so which "
                                  "happens first would depend on timing; add one to the other's "
                                  "'after' list")
    return errors


def _together(a: Node, b: Node) -> bool:
    """Two carry steps of different arms for the same object (carry2)."""
    return (a.type == b.type == "skill" and a.skill == b.skill == "carry"
            and a.args.get("obj") == b.args.get("obj") and a.arm != b.arm)


def thread_check(graph: TaskGraph, threads) -> list[str]:
    """Unscrewing a cap needs its bottle held still the whole time: the twist
    after the hold, the release of the bottle after the twist."""
    anc = _ancestors(graph)
    errors = []
    for th in threads:
        twists = [n for n in graph.nodes if n.skill == "twist" and n.args.get("obj") == th.cap]
        holds = [n for n in graph.nodes if n.skill == "hold" and n.args.get("obj") == th.bottle]
        lets = [n for n in graph.nodes if n.skill == "release" and n.args.get("obj") == th.bottle]
        for t in twists:
            if holds and not any(h.id in anc[t.id] for h in holds):
                errors.append(f"step {t.id} twists {th.cap} without waiting for {holds[0].id}, which "
                              f"holds {th.bottle}: add {holds[0].id} to its 'after' list")
            for r in lets:
                if t.id not in anc[r.id]:
                    errors.append(f"step {r.id} lets go of {th.bottle} without waiting for {t.id}, "
                                  f"which unscrews {th.cap}: add {t.id} to its 'after' list")
    return errors


def role_check(graph: TaskGraph, world: World) -> list[str]:
    """Steps that give an arm work only another arm can do, as worked out by
    code (abilities.py): so far, who can hold a bottle still
    by its handle for the other arm to unscrew its cap. Judged with the
    plan's structure, before its steps are played through: a plan with the
    roles the wrong way round tends to have a made-up handover zone too, and
    should hear about the roles first. The executor's own symbolic pass does
    not run it."""
    if not world.scene.cfg.threads:
        return []
    from maroc.orchestrator.abilities import holders
    can_hold = holders(world)
    errors = []
    for n in graph.nodes:
        o = n.args.get("obj") if n.type == "skill" and n.skill == "hold" else None
        if o in can_hold and n.arm not in can_hold[o]:
            can = can_hold[o]
            errors.append(f"step {n.id}: {n.arm} cannot hold {o} still by its handle for the other "
                          f"arm to unscrew its cap; "
                          f"{' and '.join(can) + ' can' if can else 'no arm can'}")
    return errors


def _moves(n: Node) -> str | None:
    """The object a step picks, places or passes on."""
    return n.obj if n.type == "handover" else n.args.get("obj")


def zone_check(graph: TaskGraph, zones: set[str]) -> list[str]:
    """A zone's table takes one object at a time. Two objects set down in
    the same zone are ordered already (ordering_check); the step that takes
    the first one out must also come before the second is set down, or it
    lands on top of the first when the timing goes that way."""
    anc = _ancestors(graph)
    order = graph.topo_order()
    puts = [(nid, _moves(graph.node(nid)), graph.node(nid).args.get("target")) for nid in order
            if graph.node(nid).type != "handover" and graph.node(nid).skill == "place"
            and graph.node(nid).args.get("target") in zones]
    errors = []
    for a, x, zone in puts:
        out = next((nid for nid in order if a in anc[nid] and _moves(graph.node(nid)) == x), None)
        for b, y, other_zone in puts:
            if other_zone != zone or y == x or a not in anc[b]:
                continue
            if out is None or out not in anc[b]:
                gone = (f"after step {out} takes it out" if out else "and nothing takes it out")
                errors.append(f"step {b} sets {y} down in zone {zone} while {x} may still be "
                              f"there (set down in step {a}, {gone}); a zone's table takes one "
                              f"object at a time, so {b} must come after the step that takes "
                              f"{x} out of zone {zone}")
    return errors


def _touched(n: Node) -> set[str]:
    """The objects, fixtures and zones a step moves or uses as its target."""
    names = {n.obj} if n.type == "handover" else {n.args.get("obj"), n.args.get("target")}
    return names - {None}


def essential_after(graph: TaskGraph) -> dict[str, list[str]]:
    """The 'after' lists a plan needs at the least: each step waits for the
    step before it on each of its arms and on each thing it touches (in the
    plan's own order), and nothing else. Same arm and same object are
    exactly what ordering_check asks to be ordered, so the plan keeps every
    check passing with these lists and its arms wait for nothing else."""
    last: dict[str, str] = {}
    out: dict[str, list[str]] = {}
    for nid in graph.topo_order():
        n = graph.node(nid)
        keys = [f"arm:{a}" for a in n.arms] + [f"thing:{x}" for x in sorted(_touched(n))]
        out[nid] = sorted({last[k] for k in keys if k in last})
        for k in keys:
            last[k] = nid
    return out


def plan_slack(graph: TaskGraph, world: World) -> list[str]:
    """Where a plan that passes every check keeps arms waiting for nothing,
    in words for the planner: a step that waits, through 'after', for a step
    it has no need to wait for (another arm, other objects); and an arm that
    moves several objects one after another while an arm that can reach one
    of them moves none."""
    need = essential_after(graph)
    anc_need: dict[str, set[str]] = {}
    for nid in graph.topo_order():
        anc_need[nid] = set(need[nid]).union(*(anc_need[p] for p in need[nid]))
    hints = []
    for nid in graph.topo_order():
        extra = [p for p in graph.predecessors(nid) if p not in anc_need[nid]]
        if extra:
            n = graph.node(nid)
            waits = ", ".join(f"{p} ({_does(graph.node(p))})" for p in extra)
            keep = (f"; it only has to wait for {', '.join(need[nid])}" if need[nid]
                    else "; it can start at once")
            hints.append(f"step {nid} ({_does(n)}) waits for {waits}, which uses another arm "
                         f"and other objects{keep}")
    picks: dict[str, list[str]] = {}
    for n in graph.nodes:
        if n.type == "skill" and n.skill == "pick":
            picks.setdefault(n.arm, []).append(n.args.get("obj"))
    idle = [a for a in world.scene.arms if a not in picks]
    for arm, objs in picks.items():
        if len(objs) < 2:
            continue
        for o in objs:
            free = [b for b in idle if world.preds.reachable(b, o)]
            if free:
                hints.append(f"{arm} moves {', '.join(objs)} one after another while "
                             f"{' and '.join(free)}, which can reach {o}, moves nothing: "
                             f"another arm taking {o} would let them work at the same time")
    return hints


def compact(graph: TaskGraph) -> TaskGraph:
    """The plan with its 'after' lists cut down to essential_after."""
    d = graph.to_dict()
    d["edges"] = [[p, nid] for nid, ps in essential_after(graph).items() for p in ps]
    return TaskGraph.from_dict(d)


def goal_check(graph: TaskGraph, st: SymbolicState, sim: SymbolicSim | None = None) -> list[str]:
    """With `sim` (the symbolic run at the plan's end), also judges bricks:
    on() by what a brick on a plate's studs rests on, at_studs, connected."""
    if not graph.goal:
        return ["the plan has no goal predicates"]
    errors = []
    for expr in graph.goal:
        if sim is not None:
            holds = sim.judge(expr)
            if holds is False:
                errors.append(f"after the last step, goal {expr!r} would not hold{sim.why(expr)}")
            continue
        negated, name, args = parse(expr)
        if name == "on":
            value = st.on.get(args[0]) == args[1] and st.holder.get(args[0]) is None
        elif name == "holding":
            value = st.holder.get(args[1]) == args[0]
        elif name == "gripper_empty":
            value = all(h != args[0] for h in st.holder.values())
        elif name == "in_zone":
            value = st.loc.get(args[0], (None, None))[1] == args[1]
        else:
            continue  # judged by the dry run
        if value == negated:
            errors.append(f"after the last step, goal {expr!r} would not hold")
    return errors


def clone_world_state(scene) -> object:
    """A fresh scene with the same layout and the current physics state."""
    from maroc.sim.scene import build_scene

    copy = build_scene(scene.cfg)
    copy.data.qpos[:] = scene.data.qpos
    copy.data.qvel[:] = scene.data.qvel
    copy.data.ctrl[:] = scene.data.ctrl
    # Which welds are on, and where they hold (bricks snapped together,
    # sim/bricks.py; a thread let go).
    copy.data.eq_active[:] = scene.data.eq_active
    copy.model.eq_data[:] = scene.model.eq_data
    mujoco.mj_forward(copy.model, copy.data)
    return copy


def dry_run(graph: TaskGraph, world: World, max_time: float = 90.0) -> tuple[bool, dict, list[str]]:
    from maroc.agents.rule import RulePolicy
    from maroc.coord.executor import Coordinator

    scene = clone_world_state(world.scene)
    hooks = world.hooks() if getattr(world, "hooks", None) else []
    coord = Coordinator(scene, graph, RulePolicy(), Trace(), max_time=max_time,
                        concurrent=getattr(world, "concurrent", False), hooks=hooks)
    result = coord.run()
    errors = []
    if not result.success:
        # Skill failures, then escalations: a step can also fail with every
        # skill succeeding, when one of its post predicates does not hold.
        failed = [*result.failures, *coord.trace.of_type("escalation")]
        for f in failed:
            errors.append(f"dry run: step {f['node']} ({f['arm']}) failed with {f['result']}: {f['detail']}")
            errors += _waiting_for_each_other(coord, f)
            errors += _fixed_parts_in_the_way(coord, f, world)
        if result.status == "timeout":
            stuck = [k for k, v in result.node_state.items() if v != "DONE"]
            errors.append(f"dry run: timed out with steps {stuck} not done; final state: "
                          f"{sorted(p for p in coord.bb.predicates if not p.startswith('reachable'))}")
            errors += _never_started(coord)
        elif not errors:
            errors.append(f"dry run ended with status {result.status}")
    # An arm's own retries repeat the same failure; once is enough for the planner.
    return result.success, result.to_dict(), list(dict.fromkeys(errors))


def _fixed_parts_in_the_way(coord, failure: dict, world: World) -> list[str]:
    """A step that runs into another arm's base or shoulder: those never move
    out of the way (the shoulder only turns in place), so waiting or
    reordering cannot help; another arm has to do that step."""
    if failure.get("result") != "FAIL_COLLISION_PRED":
        return []
    arm = failure["arm"]
    node = coord.graph.node(failure["node"])
    obj = node.args.get("obj") if node.type == "skill" else node.obj
    others = [a for a in world.scene.arms if a != arm and obj and world.preds.reachable(a, obj)]
    who = (f" (where {obj} is at the start, {' and '.join(others)} can reach it too)"
           if others else "")
    hit = []
    for part in failure.get("detail", "").replace("<->", ", ").split(", "):
        other, _, body = part.partition("/")
        body = body.split("#")[0]
        if other in coord.scene.arms and other != arm and body in ("base", "shoulder") \
                and other not in hit:
            hit.append(other)
    return [f"dry run: in step {failure['node']}, {arm} runs into the base of arm {o}, which "
            f"never moves out of the way: {arm} cannot do that step, so leave it to an arm "
            f"that does not have to reach past {o}{who}" for o in hit]


def _waiting_for_each_other(coord, failure: dict) -> list[str]:
    """For a step that gave up waiting for another arm to move: whether that
    arm's next step itself waits, through 'after', for the step it blocks."""
    from maroc.coord.executor import DONE

    anc = _ancestors(coord.graph)
    out = []
    for arm in failure.get("blockers", []):
        nxt = next((nid for nid in coord.graph.topo_order()
                    if arm in coord.graph.node(nid).arms and coord.bb.node_state[nid] != DONE), None)
        if nxt is None:
            out.append(f"dry run: {arm} has no step left in the plan, so it stays where it is, "
                       f"in the way of step {failure['node']}")
        elif failure["node"] in anc[nxt]:
            out.append(f"dry run: {arm} never moved out of the way of step {failure['node']}, "
                       f"because {arm}'s next step {nxt} comes after {failure['node']} (through "
                       f"'after'): each waited for the other")
    return out


def _achieves(n: Node) -> set[str]:
    """Predicates a step makes true (its post, plus what its skill does)."""
    out = set(n.post)
    if n.type == "handover":
        out |= {f"holding({n.taker},{n.obj})", f"gripper_empty({n.giver})"}
    elif n.skill == "home":
        out.add(f"at_pose({n.arm},home)")
    elif n.skill == "pick":
        out.add(f"holding({n.arm},{n.args.get('obj')})")
    elif n.skill == "place":
        o, tgt = n.args.get("obj"), n.args.get("target")
        out |= {f"on({o},{tgt})", f"in_zone({o},{tgt})", f"gripper_empty({n.arm})"}
    return {e.replace(" ", "") for e in out}


def _never_started(coord) -> list[str]:
    """For steps whose 'after' steps all finished but which never started:
    the preconditions that never held (a timeout alone does not say why)."""
    from maroc.coord.executor import DONE, PENDING

    out = []
    for n in coord.graph.nodes:
        if coord.bb.node_state[n.id] != PENDING or any(
                coord.bb.node_state[p] != DONE for p in coord.graph.predecessors(n.id)):
            continue
        false = [e.strip() for e in n.pre if not coord.preds.holds(e)]
        if false:
            own = [e for e in false if e.replace(" ", "") in _achieves(n)]
            out.append(f"dry run: step {n.id} never started because its pre "
                       f"{', '.join(repr(e) for e in false)} never held; 'pre' lists what must "
                       "already be true before a step starts, not what the step achieves"
                       + (f" ({', '.join(repr(e) for e in own)} is what step {n.id} itself "
                          "makes true)" if own else ""))
    return out


def unchecked(graph: TaskGraph, world: World) -> CheckReport:
    """For the ablation without checks (--no-checks): only what a plan needs
    to run at all (known arms, skills and names) and the zone leases the
    code derives from it; what the symbolic check objects to is not heard,
    and there is no dry run."""
    errors = validate(graph, world.scene, set(SKILLS) - {"give", "take"})
    if errors:
        return CheckReport(False, "structure", errors)
    symbolic_check(graph, world)        # adds the zone resources, even to faulty steps
    return CheckReport(True, "unchecked")


def check_plan(graph: TaskGraph, world: World, run_dry: bool = True) -> CheckReport:
    errors = role_check(graph, world) + validate(graph, world.scene, set(SKILLS) - {"give", "take"})
    if errors:
        return CheckReport(False, "structure", errors)
    errors, sim = symbolic_run(graph, world)
    if errors:
        return CheckReport(False, "symbolic", errors)
    errors = (ordering_check(graph, frozenset(n for n, t in studded(world.scene.cfg).items()
                                              if t.plate))
              or thread_check(graph, world.scene.cfg.threads)
              or zone_check(graph, {z.name for z in world.scene.cfg.zones if not z.many}))
    if errors:
        return CheckReport(False, "ordering", errors)
    errors = goal_check(graph, sim.st, sim)
    if errors:
        return CheckReport(False, "goal", errors)
    if run_dry:
        ok, summary, errors = dry_run(graph, world)
        if not ok:
            return CheckReport(False, "dry_run", errors, summary)
        return CheckReport(True, "dry_run", [], summary)
    return CheckReport(True, "goal")
