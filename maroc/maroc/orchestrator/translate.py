"""B4 baseline: the LLM only translates the instruction, code plans.

The reviewer's model (review.py) writes down what the instruction asks for:
where each object must end up, stacks in their order, the arms named for an
object and how an object is passed on; code keeps what the quoted words
support. This planner takes those requirements as its goal and searches for
the plan itself:

1. where each object must end up: on the object below it in a stack, or
   where the instruction puts it;
2. each object's routes there: the arms that carry it in turn and, between
   two of them, a zone both reach, where it is handed over in the air (long
   objects only) or set down on the table;
3. each choice of one route per object as a set of steps, ordered by the
   scheduler's search (schedule.py): every step passes the symbolic check,
   and each waits only for what it needs;
4. the choices ranked by an estimate of their time; the best few checked in
   full, dry run included, and the fastest taken.

A plan must also meet every requirement as the reviewer's code checks them,
so it does what the written-down instruction asks. This is the "LLM
translates, a planner plans" way (as in LLM+P, Liu et al. 2023), set against
the LLM writing the plan: same model, skills, checks and executor.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from maroc.coord.taskgraph import TaskGraph
from maroc.llm import LLMClient, LLMError
from maroc.orchestrator.checks import HANDOVER_MIN_HALF, SymbolicSim, World, check_plan
from maroc.orchestrator.planner import PlanningFailed
from maroc.orchestrator.review import (AIR, FORMS, REVIEW_VERSION, TABLE, Cell, Reviewer,
                                      coverage_gaps, gapped, objections)
from maroc.orchestrator.schedule import orders, schedule, with_links
from maroc.sim.bricks import (Upper, cells, lattice_offset, plate_spots, stack_spot,
                              stacked_spot, strain, upper_spots)
from maroc.skills.library import can_insert
from maroc.trace import Trace

# b4-v3: the hard tasks' ways of moving things. A block
# goes into its hole by an arm close enough to put it through, by way of a
# sorter's lid if another arm picks it up; a screwed cap is unscrewed by one
# arm while another holds its bottle still (abilities.holders); an object
# with two handles is carried by two arms together, after what is to ride on
# it has been put on it where it stands.
# b4-v4: on the open table, several things to end up on
# one thing, which on which not said, are stacked there larger ones lower;
# a reply that writes nothing down is asked once more (ASK_AGAIN).
# b4-v5: Duplo bricks: several bricks sent onto a baseplate go
# side by side, each pressed on at studs code chooses (brick_spots); a brick
# sent onto a brick is pressed on lined up with it.
# b4-v6: each reply less the things it sends somewhere that the
# instruction's words do not name, where they name some by kind (PRUNE).
# b4-v7: bricks go in the part of a baseplate, or beside
# the brick, their goals ask for; routes are judged on the brick's own
# studs rather than the plate's middle.
# b4-v8: bridges and walls. Asked with each brick's layer
# (review-v13), a brick above a baseplate's own top (on a brick, or in a
# layer above 0) is placed layer by layer (bricks.upper_spots): over the
# bricks below it, in the part of the plate it is asked for, laid across
# two of them where the words say so, and pressed on with the plate as its
# place's target (brick_places). Bricks on one brick, one of them laid
# across it, go side by side.
# b4-v9: in the three-arm brick cell a reply that leaves out
# what the words say (review.coverage_gaps: a brick named but missing, a
# side of the plate missing from a brick's "where") is asked once more with
# those gaps named (GAPS). Only the goal entries of the bricks named in the
# gaps are taken from the second reply, and only if that leaves fewer gaps:
# a whole new reply could undo what the first got right.
# b4-v10: the open table too (GAPS_OPEN), after the vote: the
# reply chosen is asked once more with its gaps, the way it was asked.
TRANSLATE_VERSION = "b4-v10"
GAPS = True
GAPS_OPEN = True
PRUNE = True
# On the open table every instruction asks for something to be moved: if no
# reply has a goal or a stack, the request is asked once more, saying so
# (review.AGAIN).
ASK_AGAIN = True
# On the open table the instruction is asked in review.FORMS ways, each at
# temperature 0, and what most replies write down is taken, else the first
# that writes something down (self-consistency, Wang et al. 2023, over ways
# of asking rather than samples): qwen3.5:4b misread a different few
# instructions in each way of asking. Replies whose
# things and areas the instruction's words name (Cell.supports) come first:
# "红色马克杯" written down as the red cube, or "桌子中间" as the front row's
# middle, is not what the words say. The third way is asked only if the
# first two such replies disagree.
VOTE = True

LID = "on the lid"   # a hop: set down on a sorter's lid for the next arm (shapes3)

# Rough step times (s), to rank choices before any dry run: a handover
# (both arms meet, close, open) takes about two picks.
STEP_S = {"pick": 4.5, "place": 5.5, "handover": 10.0, "home": 0.5,
          "hold": 4.0, "twist": 30.0, "release": 3.0, "carry": 15.0}
ROUTES_PER_OBJECT = 6     # the shortest routes of each object
MAX_CHOICES = 64          # choices of routes ordered symbolically
DRY_RUNS = 4              # of those, the best checked in full in their first order
# The fastest choice's other orders replace its first only when this much
# faster in the dry run (as for the LLM planner's revisions).
FASTER_S = 0.5


@dataclass(frozen=True)
class Route:
    """An object's way to where it goes: the arms that carry it in turn, and
    how it passes from each to the next (AIR or TABLE, the zone; LID, the
    sorter). `holder`: a screwed cap, unscrewed by the first arm while this
    one holds its bottle still. `carry`: an object with two handles, which
    the two arms carry together."""
    arms: tuple[str, ...]
    hops: tuple[tuple[str, str], ...]
    holder: str | None = None
    carry: bool = False

    @property
    def steps(self) -> int:
        if self.carry:
            return 2
        return (2 + sum(1 if how == AIR else 2 for how, _ in self.hops)
                + (2 if self.holder else 0))


def carried(cfg) -> set[str]:
    """Objects with two handles, which two arms carry together (carry2)."""
    return {o.name for o in cfg.objects if sum(bool(p.handle) for p in o.parts) >= 2}


def targets(requirements: list[dict], cell: Cell) -> dict[str, str]:
    """object -> what it must rest on at the end (a fixture, an object or a
    zone). Raises PlanningFailed when two objects must rest right on one
    thing: which goes on which is not said."""
    out: dict[str, str] = {}
    for r in requirements:
        if r["kind"] == "tower":
            below = r["on"]
            for o in r["objects"]:
                out[o] = below
                below = o
    for r in requirements:
        if r["kind"] == "goal" and r["object"] not in out:
            out[r["object"]] = r["on"]
    on_one: dict[str, list[str]] = defaultdict(list)
    for o, t in out.items():
        if t not in cell.zones and t not in cell.plates:
            on_one[t].append(o)
    # b4-v8: bricks on one brick's studs, one of them laid across it and
    # another (a wall's upper course), go side by side (brick_places).
    across = {r["object"] for r in requirements if r["kind"] == "goal" and r.get("across")}
    for t, objs in on_one.items():
        if (len(objs) > 1 and t in cell.bricks and set(objs) <= cell.bricks
                and set(objs) & across):
            continue
        if len(objs) > 1 and cell.sizes:
            # The open table (review-v10): several things to end up on one
            # thing, which on which not said: stack them there, larger ones
            # lower ("put the cubes on the yellow one").
            below = t
            for o in sorted(objs, key=lambda o: (-cell.sizes.get(o, (0.0, 0.0))[0],
                                                 -cell.sizes.get(o, (0.0, 0.0))[1], o)):
                out[o] = below
                below = o
        elif len(objs) > 1:
            raise PlanningFailed(f"translate: {' and '.join(sorted(objs))} must all end up on "
                                 f"{t}, and which goes on which is not said")
    # Each on the next round in a circle (a "swap" written down as "the red
    # cube on the green one, the green one on the red one"): no
    # plan does it, and following the chain never ends.
    for o in out:
        seen, x = [o], out[o]
        while x in out and x not in seen:
            seen.append(x)
            x = out[x]
        if x in seen:
            ring = seen[seen.index(x):]
            raise PlanningFailed(f"translate: {' on '.join(ring + [x])}: each would end up on "
                                 "the next, round in a circle")
    return out


def _end_xy(x: str, tgt: dict[str, str], sim: SymbolicSim,
            spots: dict[str, tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """Where x is at the end: an object rests where what it is put on ends
    up; a brick on a baseplate, at its studs there (`spots`)."""
    seen = set()
    while x in tgt and x not in seen:
        t = tgt[x]
        if spots and x in spots and t in sim.fixtures and t in sim.studded:
            return (np.asarray(sim.fixtures[t].pos[:2])
                    + lattice_offset(sim.studded[t], sim.studded[x].studs, spots[x])[:2])
        seen.add(x)
        x = t
    if x in sim.holes:
        return np.asarray(sim.hole_xy(x))
    if x in sim.fixtures:
        return np.asarray(sim.fixtures[x].pos[:2])
    if x in sim.zones:
        return np.asarray(sim.zones[x].center)
    return sim.st.loc[x][0]


def _moves(rv) -> bool:
    """Whether a reply wrote down somewhere for something to end up."""
    return not rv.error and any(r["kind"] in ("goal", "tower") for r in rv.requirements)


def _key(rv) -> frozenset:
    """A reply's requirements, as compared between ways of asking (the
    quoted words left out)."""
    return frozenset(json.dumps({k: v for k, v in r.items() if k != "words"}, sort_keys=True)
                     for r in rv.requirements)


def _in_place(o: str, t: str, sim: SymbolicSim) -> bool:
    if sim.st.holder.get(o):
        return False
    if t in sim.zones and sim.zones[t].area:
        # A region of the open table, which may lie inside a larger one (a
        # row): in place wherever in it the thing lies.
        return sim.st.on.get(o) is None and sim.zones[t].contains(sim.st.loc[o][0])
    if t in sim.zones:
        return sim.st.loc[o][1] == t and sim.st.on.get(o) is None
    return sim.st.on.get(o) == t


def routes(o: str, end_xy: np.ndarray, sim: SymbolicSim, rules: list[dict],
           target: str | None = None, can_hold: dict[str, list[str]] | None = None,
           two_handled: set[str] = frozenset()) -> list[Route]:
    """The ways o can go to end_xy that the instruction's arm and transfer
    requirements allow, shortest first. `target`: where it goes, when a hole
    (the last arm must be close enough to put it through); `can_hold`: who
    can hold a bottle still (abilities.holders); `two_handled`: objects two
    arms carry together."""
    here = sim.st.loc[o][0]
    if o in two_handled:
        pairs = [Route((a, b), (), carry=True) for i, a in enumerate(sim.arms)
                 for b in list(sim.arms)[i + 1:]
                 if all(sim.reachable(x, sim.grip_xy(x, o))
                        and sim.reachable(x, sim.grip_xy(x, o, end_xy)) for x in (a, b))]
        return [r for r in pairs if _allowed(o, r, rules)][:ROUTES_PER_OBJECT]
    in_hand = sim.st.holder.get(o)
    thread = sim.threads.get(o)
    if in_hand:
        start = [(in_hand, None)]
    elif thread is not None:
        # A screwed cap: one arm unscrews it while another holds its bottle.
        hold_ok = (can_hold or {}).get(thread.bottle, list(sim.arms))
        start = [(t, h) for t in sim.arms if sim.reachable(t, here) for h in hold_ok if h != t]
    else:
        start = [(a, None) for a in sim.arms if sim.reachable(a, here)]
    if target in sim.holes:
        end = {a for a in sim.arms if can_insert(sim.reach[a], end_xy)}
    else:
        end = {a for a in sim.arms if sim.reachable(a, end_xy)}
    long = sim.long_half.get(o, 0.0) >= HANDOVER_MIN_HALF
    # A zone made of others (a whole row of the open table) is no place to
    # hand over in: the arm setting a thing down there puts it at its own end,
    # which the next arm may not reach.
    wide = {n for n, z in sim.zones.items()
            if any(m != n and _inside(y, z) for m, y in sim.zones.items())}

    def ways(a: str, b: str) -> list[tuple[str, str]]:
        out = []
        for name, zone in sorted(sim.zones.items()):
            if name in wide or not (sim.reachable(a, zone.center)
                                    and sim.reachable(b, zone.center)):
                continue
            if long:
                out.append((AIR, name))
            if not any(zone.contains(f.pos[:2]) for f in sim.fixtures.values()):
                out.append((TABLE, name))
        # A sorter's lid holds a block for another arm to pick up (shapes3).
        for name, f in sorted(sim.fixtures.items()):
            if f.holes and sim.reachable(a, f.pos[:2]) and sim.reachable(b, f.pos[:2]):
                out.append((LID, name))
        return out

    found: list[Route] = []

    def extend(path: list[str], hops: list[tuple[str, str]], holder: str | None) -> None:
        if path[-1] in end:
            found.append(Route(tuple(path), tuple(hops), holder=holder))
        if len(path) == len(sim.arms):
            return
        for b in sim.arms:
            if b not in path:
                for w in ways(path[-1], b):
                    extend(path + [b], hops + [w], holder)

    for a, holder in start:
        extend([a], [], holder)
    allowed = [r for r in found if _allowed(o, r, rules)]

    def travel(r: Route) -> float:
        """How far the arms on rails must move their bases along x to do their
        legs of the route: of two routes
        with as many steps, the arm nearer the work takes it, and the arms
        on one rail keep to their own stretches of it."""
        if not any(a in sim.on_rail for a in r.arms):
            return 0.0

        def x_of(place: str) -> float:   # a zone, or a sorter's lid (LID)
            if place in sim.zones:
                return float(sim.zones[place].center[0])
            return float(sim.fixtures[place].pos[0])

        stops = [float(here[0])] + [x_of(z) for _, z in r.hops] + [float(end_xy[0])]
        out = 0.0
        for k, a in enumerate(r.arms):
            if a in sim.on_rail:
                out += abs(stops[k] - sim.base_x[a]) + abs(stops[k + 1] - stops[k])
        return round(out, 1)

    return sorted(allowed, key=lambda r: (r.steps, travel(r), len(r.arms), r.arms, r.hops,
                                          r.holder or ""))[:ROUTES_PER_OBJECT]


def _inside(inner, outer) -> bool:
    """Whether zone `inner` lies within zone `outer`."""
    return all(abs(inner.center[i] - outer.center[i]) + inner.half_size[i]
               <= outer.half_size[i] + 1e-6 for i in (0, 1))


def _allowed(o: str, route: Route, rules: list[dict]) -> bool:
    for r in rules:
        if r.get("object") != o:
            continue
        if r["kind"] == "arm" and r["arm"] not in route.arms:
            return False
        if r["kind"] == "transfer" and not any(
                how == r["how"] and (not r["zone"] or zone == r["zone"]) for how, zone in route.hops):
            return False
    hows = {r["how"] for r in rules if r["kind"] == "transfer" and r.get("object") == o}
    return len(hows) != 1 or all(how in hows for how, _ in route.hops)


def _short(o: str) -> str:
    return o.split("_")[0]


def brick_spots(tgt: dict[str, str], sim: SymbolicSim,
                wants: dict[str, dict] | None = None) -> dict[str, tuple[int, int, int, int]]:
    """Where each brick going onto studs is pressed on (brick_places)."""
    return brick_places(tgt, sim, wants)[0]


def _plate_under(o: str, tgt: dict[str, str], sim: SymbolicSim) -> str | None:
    """The baseplate whose studs a brick ends up on, through the bricks it
    goes onto (those staying where they stand on a plate included)."""
    studs, seen, x = sim.studded, set(), tgt.get(o)
    while x is not None and x not in seen:
        if x in studs and studs[x].plate:
            return x
        seen.add(x)
        if x not in tgt:
            return sim.spots[x][0] if x in sim.spots else None
        x = tgt[x]
    return None


def brick_places(tgt: dict[str, str], sim: SymbolicSim, wants: dict[str, dict] | None = None
                 ) -> tuple[dict[str, tuple[int, int, int, int]], dict[str, str],
                            dict[str, list[str]]]:
    """Where each brick going onto studs is pressed on: side
    by side on a baseplate, clear of the bricks on it that stay, a stud
    apart where they fit, in the part of the plate or beside the brick the
    requirements ask for (`wants`: brick -> {"where", "beside", "layer",
    "across"}); on another brick, lined up with it and centred.

    b4-v8: bricks above a plate's own top (on a brick that
    ends up on a plate, or asked for a layer above it) are placed layer by
    layer (bricks.upper_spots), as far into the part of the plate they are
    asked for, or laid across two bricks; the plate's own top goes flush
    where that lets them rest on more of it (bricks.strain). One centred
    on the one brick it is on goes as before, onto that brick; any other is
    pressed on with the plate as its place's target, at its layer, as the
    oracle's bridge and wall are. Returns the places, those bricks' target
    (the plate), and the bricks right under each of them."""
    studs = sim.studded
    wants = wants or {}
    bricks = {o for o in tgt if o in studs and not studs[o].plate}

    def layer(o: str) -> int:
        return int(wants.get(o, {}).get("layer") or 0)

    above = defaultdict(list)
    for o in sorted(bricks):
        t, plate = tgt[o], _plate_under(o, tgt, sim)
        w = wants.get(o, {})
        if plate is None or (t == plate and not layer(o)):
            continue
        above[plate].append(Upper(o, studs[o].studs, on=None if t == plate else t,
                                  layer=layer(o) or None, where=w.get("where") or None,
                                  across=bool(w.get("across"))))
    out: dict[str, tuple[int, int, int, int]] = {}
    retarget: dict[str, str] = {}
    under: dict[str, list[str]] = {}
    for plate in sorted({t for t in tgt.values() if t in studs and studs[t].plate} | set(above)):
        going = [(o, studs[o].studs) for o in sorted(bricks) if tgt[o] == plate and not layer(o)]
        ups = above.get(plate, [])
        staying = {b: c for b, c in sim.on_plate.get(plate, {}).items() if b not in tgt}
        taken = set().union(set(), *staying.values())
        asked = {o: wants[o] for o, _ in going if o in wants}
        below = {b: (studs[b].studs, sp) for b, (p, sp) in sim.spots.items()
                 if p == plate and b not in tgt}
        # The plate's own top a stud apart where it fits (the jaws close
        # into the gap); b4-v8: flush instead where that lets the bricks
        # above rest on more of it (a wall's bottom course).
        best, room = None, False
        for gaps in ((1, 0), (0,)) if ups and going else ((1, 0),):
            spots = (plate_spots(studs[plate].studs, going, taken, wants=asked, fixed=staying,
                                 gaps=gaps) if going else {})
            if spots is None:
                continue
            room = True
            placed = below | {o: (studs[o].studs, sp) for o, sp in spots.items()}
            got = upper_spots(studs[plate].studs, placed, ups) if ups else {}
            if got is None:
                continue
            cost = strain(placed, ups, got)
            if best is None or cost < best[0]:
                best = (cost, spots, placed, got)
        if not room:
            raise PlanningFailed(f"translate: no room on {plate}'s studs for "
                                 f"{', '.join(o for o, _ in going)}")
        if best is None:
            raise PlanningFailed(f"translate: no place above {plate}'s studs for "
                                 f"{', '.join(u.name for u in ups)} as asked")
        _, spots, placed, got = best
        out |= spots
        placed = placed | {u.name: (u.studs, got[u.name]) for u in ups}
        for u in ups:
            spot = got[u.name]
            lower = sorted(b for b, (s, sp) in placed.items()
                           if sp[2] == spot[2] - 1 and cells(s, sp) & cells(u.studs, spot))
            if u.on is not None and lower == [u.on]:
                centred = stack_spot(studs[u.on].studs, u.studs)
                if stacked_spot(placed[u.on][1], studs[u.on].studs, u.studs, centred) == spot:
                    out[u.name] = centred
                    continue
            out[u.name] = spot
            retarget[u.name] = plate
            under[u.name] = lower
    for o in bricks:
        t = tgt[o]
        if o not in out and t in studs and not studs[t].plate:
            out[o] = stack_spot(studs[t].studs, studs[o].studs)
    return out, retarget, under


def build(choice: dict[str, Route], tgt: dict[str, str], sim: SymbolicSim,
          away: set[str] = frozenset(), prefix: str = "",
          spots: dict[str, tuple[int, int, int, int]] | None = None,
          under: dict[str, list[str]] | None = None) -> TaskGraph:
    """The steps of a choice of routes, each object's in its order, an object
    put on another after that one is in place; but an object carried by two
    arms is carried after what rides on it has been put on it. An arm in
    `away` (not at home) that the routes do not use goes home. `under`: a
    brick pressed on above a plate's own top with the plate as its target
    (brick_places) -> the bricks right under it, put in place first."""
    nodes: list[dict] = []
    edges: list[list[str]] = []
    last_put: dict[str, str] = {}
    count: dict[str, int] = defaultdict(int)

    def add(base: str, node: dict, after: str | None) -> str:
        count[base] += 1
        node["id"] = f"{prefix}{base}{count[base]}"
        nodes.append(node)
        if after:
            edges.append([after, node["id"]])
        return node["id"]

    under = under or {}
    levels: dict[str, int] = {}

    def depth(o: str, seen: tuple = ()) -> int:
        """How many of the chosen objects o goes onto, one on another (the
        bricks under a brick pressed on above a plate's top included)."""
        if o not in levels:
            below = [x for x in [tgt[o], *under.get(o, ())] if x in choice and x not in seen]
            levels[o] = max((depth(x, (*seen, o)) + 1 for x in below), default=0)
        return levels[o]

    used: set[str] = set()
    spots = brick_spots(tgt, sim) if spots is None else spots
    for obj in sorted(choice, key=lambda o: (choice[o].carry, depth(o), o)):
        route, b = choice[obj], _short(obj)
        if route.carry:
            ids = [add(b, {"arm": a, "skill": "carry", "args": {"obj": obj, "target": tgt[obj]}},
                       None) for a in route.arms]
            for rider, put in last_put.items():
                if tgt.get(rider) == obj:
                    edges.extend([put, c] for c in ids)
            used |= set(route.arms)
            continue
        prev = None
        if route.holder:
            bottle = sim.threads[obj].bottle
            hold = add(_short(bottle), {"arm": route.holder, "skill": "hold",
                                        "args": {"obj": bottle}}, None)
            prev = add(b, {"arm": route.arms[0], "skill": "twist", "args": {"obj": obj}}, hold)
            add(_short(bottle), {"arm": route.holder, "skill": "release", "args": {"obj": bottle}},
                prev)
            used.add(route.holder)
        elif not sim.st.holder.get(obj):
            prev = add(b, {"arm": route.arms[0], "skill": "pick", "args": {"obj": obj}}, None)
        for i, (how, zone) in enumerate(route.hops):
            giver, taker = route.arms[i], route.arms[i + 1]
            if how == AIR:
                prev = add(b, {"type": "handover", "giver": giver, "taker": taker, "obj": obj,
                               "zone": zone}, prev)
                add(b, {"arm": giver, "skill": "home"}, prev)
            else:
                prev = add(b, {"arm": giver, "skill": "place",
                               "args": {"obj": obj, "target": zone}}, prev)
                prev = add(b, {"arm": taker, "skill": "pick", "args": {"obj": obj}}, prev)
        args = {"obj": obj, "target": tgt[obj]}
        if obj in spots:
            args["at"] = list(spots[obj])
        put = add(b, {"arm": route.arms[-1], "skill": "place", "args": args}, prev)
        for x in [tgt[obj], *under.get(obj, ())]:
            if x in last_put:
                edges.append([last_put[x], put])
        last_put[obj] = put
        used |= set(route.arms)
    for a in sim.arms:
        if a in away and a not in used:
            add("home", {"arm": a, "skill": "home"}, None)
    goal = [g for o, t in tgt.items() for g in (
        [f"connected({o},{x})" for x in under[o]] if o in under else
        [f"in_zone({o},{t})" if t in sim.zones else f"in_slot({o},{t})" if t in sim.holes
         else f"connected({o},{t})" if o in spots else f"on({o},{t})"])]
    goal += [f"gripper_empty({a})" for a in sim.arms] + [f"at_pose({a},home)" for a in sim.arms]
    return TaskGraph.from_dict({"goal": goal, "nodes": nodes, "edges": edges})


def estimate(graph: TaskGraph) -> float:
    """Length of the plan's longest chain of waits, in rough step times."""
    finish: dict[str, float] = {}
    for nid in graph.topo_order():
        n = graph.node(nid)
        d = STEP_S["handover"] if n.type == "handover" else STEP_S.get(n.skill, 1.0)
        finish[nid] = d + max((finish[p] for p in graph.predecessors(nid)), default=0.0)
    return max(finish.values(), default=0.0)


class TranslatePlanner:
    name = "translate"

    def __init__(self, client: LLMClient, reviewer: Reviewer | None = None, dry_run: bool = True,
                 trace: Trace | None = None, search_s: float | None = None):
        """`search_s`: how long the search may take in all, from the
        translation to the plan (None: no limit). Past it, no further choice
        of routes is ordered, no further one dry-run, no other order tried,
        and the best plan that passed is taken (none: planning fails). Each
        choice that no order fits uses up the scheduler's whole budget, and
        each dry run takes seconds: on the open table one swap ran for over
        40 minutes; a person waits."""
        self.reviewer = reviewer or Reviewer(client)
        self.dry_run = dry_run
        self.trace = trace or Trace()
        self.calls = 0
        self._replans = 0
        self.search_s = search_s

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return self._plan(instruction, world, "plan", "")

    def replan(self, instruction: str, world: World, done: list[str],
               failure: dict) -> TaskGraph | None:
        self._replans += 1
        try:
            return self._plan(instruction, world, "replan", f"r{self._replans}_")
        except PlanningFailed:
            return None

    def _asked(self, instruction: str, world: World, purpose: str) -> list[dict]:
        t = world.preds.t
        cell = Cell.from_world(world)
        if not cell.notes:
            rv = self._ask(instruction, cell, t, purpose)
            if rv.error:
                raise PlanningFailed(f"translate: the reply could not be read: {rv.error}")
            if GAPS:
                rv = self._filled(rv, instruction, cell, t, purpose)
            self.trace.event(t, "translated", purpose=purpose, requirements=rv.requirements,
                             dropped=rv.dropped, cached=rv.cached)
            return rv.requirements
        replies = []
        asked = {}   # id of a reply -> (form, again) it was asked in
        for form in (FORMS if VOTE else FORMS[:1]):
            replies.append(self._kept(self._ask(instruction, cell, t, purpose, form=form),
                                      cell, instruction))
            asked[id(replies[-1])] = (form, False)
            good = [r for r in replies if _moves(r) and cell.supports(r.requirements, instruction)]
            if len(good) == 2 and _key(good[0]) == _key(good[1]):
                break
        said = [r for r in replies if _moves(r)]
        good = [r for r in said if cell.supports(r.requirements, instruction)]
        votes = defaultdict(list)
        for r in good or said:
            votes[_key(r)].append(r)
        most = max(votes.values(), key=len, default=[])
        rv = most[0] if len(most) >= 2 else next(iter(good or said), None)
        if rv is None and ASK_AGAIN:
            rv = self._ask(instruction, cell, t, purpose, again=True)
            asked[id(rv)] = (0, True)
            if not rv.error:
                said = [rv]
        if rv is None or rv.error:
            errors = [r.error for r in replies if r.error]
            if errors and len(errors) == len(replies):
                raise PlanningFailed(f"translate: the reply could not be read: {errors[0]}")
            rv = next(r for r in replies if not r.error)
        if GAPS_OPEN:
            form, again = asked.get(id(rv), (0, False))
            rv = self._filled(rv, instruction, cell, t, purpose, form=form, again=again)
        self.trace.event(t, "translated", purpose=purpose, requirements=rv.requirements,
                         dropped=rv.dropped, cached=rv.cached, asked=len(replies),
                         agreed=len(most) if said else 0, supported=len(good))
        return rv.requirements

    def _filled(self, rv, instruction: str, cell: Cell, t: float, purpose: str,
                form: int = 0, again: bool = False):
        """The reply with the goal entries of the bricks its gaps name taken
        from a second reply, asked with the gaps (b4-v9), if that leaves
        fewer gaps; else the reply as it was. On the open table (b4-v10) the
        second is asked the way the first was (form, again) and pruned as
        the first was."""
        gaps = coverage_gaps(rv.requirements, instruction, cell)
        if not gaps:
            return rv
        second = self._ask(instruction, cell, t, purpose, again=again, form=form,
                           previous=rv.text, gaps=gaps)
        if second.error:
            self.trace.event(t, "gaps", gaps=gaps, left=gaps, taken=False, error=second.error)
            return rv
        if cell.notes:
            second = self._kept(second, cell, instruction)
        named = gapped(gaps)
        new = [r for r in second.requirements if r["kind"] == "goal" and r["object"] in named]
        redone = {r["object"] for r in new}
        filled = [r for r in rv.requirements
                  if not (r["kind"] == "goal" and r["object"] in redone)] + new
        left = coverage_gaps(filled, instruction, cell)
        taken = len(left) < len(gaps)
        self.trace.event(t, "gaps", gaps=gaps, left=left, taken=taken, entries=new)
        return replace(rv, requirements=filled) if taken else rv

    @staticmethod
    def _kept(rv, cell: Cell, instruction: str):
        """The reply less what it sends somewhere that the words do not name
        (PRUNE, Cell.pruned), as one more dropped requirement."""
        if not PRUNE or rv.error:
            return rv
        kept = cell.pruned(rv.requirements, instruction)
        if kept is None:
            return rv
        gone = [r for r in rv.requirements if r not in kept]
        return replace(rv, requirements=kept, dropped=[*rv.dropped, *gone])

    def _ask(self, instruction: str, cell: Cell, t: float, purpose: str, again: bool = False,
             form: int = 0, previous: str | None = None, gaps: list[str] | None = None):
        call = {"purpose": "translate", "for": purpose, "review_version": REVIEW_VERSION,
                "translate_version": TRANSLATE_VERSION, **({"again": True} if again else {}),
                **({"form": form} if form else {}), **({"gaps": gaps} if gaps else {})}
        try:
            rv = self.reviewer.asked(instruction, cell, again=again, form=form, layers=True,
                                     previous=previous, gaps=gaps)
        except LLMError as e:
            self.trace.event(t, "llm_call", **call, ok=False, error=str(e))
            raise PlanningFailed(f"translate: the call failed: {e}") from e
        if not rv.cached:
            self.calls += 1
            self.trace.event(t, "llm_call", **call, ok=not rv.error,
                             provider=self.reviewer.client.provider,
                             model=self.reviewer.client.model, input_tokens=rv.input_tokens,
                             output_tokens=rv.output_tokens, latency_s=round(rv.latency_s, 2),
                             reply=rv.text, **({"cache_hit": True} if rv.cache_hit else {}))
        return rv

    def _plan(self, instruction: str, world: World, purpose: str, prefix: str) -> TaskGraph:
        requirements = self._asked(instruction, world, purpose)
        cell = Cell.from_world(world)
        sim = SymbolicSim(world)
        away = {a for a in sim.arms if not world.preds.at_pose(a, "home")}
        tgt = targets(requirements, cell)
        todo = {o: t for o, t in tgt.items() if not _in_place(o, t, sim)
                and not (t in sim.holes and world.preds.in_slot(o, t))}
        if not todo:
            raise PlanningFailed("translate: the instruction asks for nothing to be moved")
        wants = {r["object"]: {k: r[k] for k in ("where", "beside", "layer", "across") if r.get(k)}
                 for r in requirements if r["kind"] == "goal"}
        spots, retarget, under = brick_places(todo, sim, wants)
        todo |= retarget
        tgt |= retarget
        two_handled = carried(world.scene.cfg)
        can_hold = {}
        if sim.threads:
            from maroc.orchestrator.abilities import holders
            can_hold = holders(world)
        options = {}
        for o in todo:
            # What rides on a carried object is put on it where it stands.
            end = (np.asarray(sim.st.loc[todo[o]][0]) if todo[o] in two_handled
                   else _end_xy(o, tgt, sim, spots))
            options[o] = routes(o, end, sim, requirements, target=todo[o], can_hold=can_hold,
                                two_handled=two_handled)
            if not options[o]:
                raise PlanningFailed(f"translate: no way to get {o} to {tgt[o]} as asked")
        objs = sorted(options)
        combos = sorted(itertools.product(*(options[o] for o in objs)),
                        key=lambda c: sum(r.steps for r in c))[:MAX_CHOICES]
        ranked = []
        t_search = time.perf_counter()
        deadline = None if self.search_s is None else t_search + self.search_s

        def late() -> bool:
            return deadline is not None and time.perf_counter() > deadline

        for combo in combos:
            if late():
                break
            graph = build(dict(zip(objs, combo)), todo, sim, away, prefix, spots, under)
            found = orders(graph, world, max_orders=1, deadline=deadline)
            if not found:
                continue
            order, links = found[0]
            cand = with_links(graph, links, order)
            if objections(requirements, cand, cell):
                continue
            ranked.append((estimate(cand), len(ranked), graph, cand))
        ranked.sort(key=lambda x: x[:2])
        best = None          # (choice's steps, its plan, dry-run s)
        checked = []
        for est, _, graph, cand in ranked[:DRY_RUNS]:
            if late() and (best is not None or checked):
                break
            rep = check_plan(cand, world, run_dry=self.dry_run)
            searched = False
            if not rep.ok:
                # This order fails, in the dry run as a rule (the search keeps
                # only orders that pass the symbolic check); another order of
                # the same steps may pass. swap3 dev seed 4: the oracle's own
                # steps fail in their first order and pass in another.
                alt = (schedule(graph, world, run_dry=self.dry_run, deadline=deadline)
                       if not late() else None)
                searched = True
                if alt is not None and alt.ok:
                    cand, rep = alt.graph, alt.report
            s = (rep.dry_run or {}).get("sim_time") if rep.ok else None
            checked.append({"estimate_s": round(est, 1), "dry_run_s": s,
                            "stage": None if rep.ok else rep.stage, "searched": searched})
            if rep.ok and (best is None or (s is not None and best[2] is not None
                                            and s < best[2])):
                best = (graph, cand, s, searched)
        if best is None:
            if late():
                self.trace.event(world.preds.t, "translate_search", purpose=purpose,
                                 targets=todo, choices=len(combos), ordered=len(ranked),
                                 checked=checked, late=True)
                raise PlanningFailed(f"translate: no plan passed the checks within "
                                     f"{self.search_s:.0f} s ({len(ranked)} choices ordered, "
                                     f"{len(checked)} dry-run)")
            self.trace.event(world.preds.t, "translate_search", purpose=purpose, targets=todo,
                             routes={o: len(v) for o, v in options.items()},
                             choices=len(combos), ordered=len(ranked), checked=checked)
            raise PlanningFailed(f"translate: none of {len(ranked)} ordered choices passed the "
                                 "checks")
        graph, plan, s, searched = best
        if self.dry_run and not searched and not late():   # a faster order of its steps?
            alt = schedule(graph, world, run_dry=True)
            alt_s = (alt.report.dry_run or {}).get("sim_time") if alt.ok else None
            if alt_s is not None and s is not None and alt_s < s - FASTER_S:
                plan, s = alt.graph, alt_s
        self.trace.event(world.preds.t, "translate_search", purpose=purpose, targets=todo,
                         routes={o: len(v) for o, v in options.items()}, choices=len(combos),
                         ordered=len(ranked), checked=checked, dry_run_s=s)
        self.trace.event(world.preds.t, "plan_accepted", purpose=purpose, attempt=0,
                         graph=plan.to_dict(), dry_run_s=s)
        return plan
