"""Task definitions: layout, natural-language instruction, success goal, the
fixed template plan (B3 baseline), the oracle planner and injected failures.

| task       | what is special                                           |
| ---------- | --------------------------------------------------------- |
| handover   | instruction asks for an air handover over zone H          |
| relay      | instruction asks to relay through zone H on the table     |
| distractor | a blue block also lies on A's side; move the red bar only |
| blocked    | a block covers H's table area: relaying is impossible     |
| slip       | A's grip fails while carrying the bar over H (injected)   |
| glare      | handover, but A sees the bar's pose only approximately    |
| tape       | handover; one end is taped, and A is told which to hold   |
| tape-glare | tape and glare at once, in the same pick decision         |

The template plan is what a fixed rule system would run: the scripted
handover for `handover`, `glare`, `tape` and `tape-glare`, otherwise the
relay. It cannot replan.

The first five test the planner (L3, suite "l3"). `glare` tests the arm
deciders (L2, suite "l2"): how well A sees the bar varies by seed, from a
clear view to strong glare, and before grasping A may take a closer look
(about 1.5 s), which halves the error of its estimate. Looking pays off
under glare and only costs time in a clear view, so the choice depends on
what the decision text says about the view.

`tape` (suite "l2") asks for reading rather than a threshold: one end of
the bar is wrapped in black tape, and the planner's note on A's pick says,
in one of several phrasings, which end to hold or not to touch. Which
grasp is toward which end depends on the bar's pose, so no fixed choice
works; the end A actually holds is judged from the physics (GripCheck).

`tape-glare` puts both in one decision: under glare A should look again
(a threshold on a number, which a rule does well), and it must also pick
the grasp toward the end the note asks for (reading, which Kev does well).
Neither kind of decider alone gets both right.

`handover` and `relay` also name how the bar must get across (`method`).
Success only judges the end state; whether the first plan used the
requested method is reported separately (`follows_method`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from maroc.coord.taskgraph import TaskGraph
from maroc.eval.hooks import ConveyorHook, GripCheck, SlipHook, ThreadHook
from maroc.eval.layouts import (
    BLOCKS,
    blocked_layout,
    distractor_layout,
    handover_layout,
    relay3_layout,
    relay3w_layout,
    shapes3_layout,
    stack3_layout,
    swap3_layout,
    twist2_layout,
    conveyor4_layout,
    carry2_layout,
    LEGO_WALL,
    lego_layout,
)
from maroc.sim.bricks import SnapHook, resting_on, spot_name
from maroc.orchestrator.checks import World
from maroc.skills.library import can_insert
from maroc.orchestrator.oracle import solve
from maroc.perception.estimate import Mark, View
from maroc.sim.scene import Scene, SceneConfig

GOAL = ["on(red_bar,plate)", "gripper_empty(B)", "at_pose(A,home)", "at_pose(B,home)"]

PUT_ON_PLATE = "把红色长条放到蓝色盘子上。"
PUT_ON_PLATE_EN = "Put the red bar on the blue plate."


def handover_graph(scene: Scene) -> TaskGraph:
    return TaskGraph.from_dict({
        "goal": GOAL,
        "nodes": [
            {"id": "n1", "arm": "A", "skill": "pick", "args": {"obj": "red_bar"},
             "pre": ["reachable(A,red_bar)", "gripper_empty(A)"],
             "post": ["holding(A,red_bar)"]},
            {"id": "n2", "type": "handover", "giver": "A", "taker": "B", "obj": "red_bar",
             "zone": "H", "pre": ["holding(A,red_bar)"],
             "post": ["holding(B,red_bar)", "not holding(A,red_bar)"]},
            {"id": "n3", "arm": "B", "skill": "place", "args": {"obj": "red_bar", "target": "plate"},
             "pre": ["holding(B,red_bar)", "reachable(B,plate)"],
             "post": ["on(red_bar,plate)", "gripper_empty(B)"]},
            {"id": "n4", "arm": "A", "skill": "home", "post": ["at_pose(A,home)"]},
        ],
        "edges": [["n1", "n2"], ["n2", "n3"], ["n2", "n4"]],
    })


def relay_graph(scene: Scene) -> TaskGraph:
    return TaskGraph.from_dict({
        "goal": GOAL,
        "nodes": [
            {"id": "n1", "arm": "A", "skill": "pick", "args": {"obj": "red_bar"},
             "pre": ["reachable(A,red_bar)", "gripper_empty(A)"],
             "post": ["holding(A,red_bar)"]},
            {"id": "n2", "arm": "A", "skill": "place", "args": {"obj": "red_bar", "target": "H"},
             "pre": ["holding(A,red_bar)", "reachable(A,H)"],
             "post": ["in_zone(red_bar,H)", "gripper_empty(A)"]},
            {"id": "n3", "arm": "B", "skill": "pick", "args": {"obj": "red_bar"},
             "pre": ["in_zone(red_bar,H)", "stable(red_bar)", "reachable(B,red_bar)",
                     "gripper_empty(B)"],
             "post": ["holding(B,red_bar)"]},
            {"id": "n4", "arm": "B", "skill": "place", "args": {"obj": "red_bar", "target": "plate"},
             "pre": ["holding(B,red_bar)", "reachable(B,plate)"],
             "post": ["on(red_bar,plate)", "gripper_empty(B)"]},
        ],
        "edges": [["n1", "n2"], ["n2", "n3"], ["n3", "n4"]],
        "resources": {"n2": ["zone:H"], "n3": ["zone:H"]},
    })


def transfer_method(graph: TaskGraph, zones: set[str]) -> str:
    """How a plan gets an object from one arm to the other: "air" (a
    handover step), "table" (set down in a zone) or "direct" (neither)."""
    if any(n.type == "handover" for n in graph.nodes):
        return "air"
    if any(n.skill == "place" and n.args.get("target") in zones for n in graph.nodes):
        return "table"
    return "direct"


def transfer_kind(graph: TaskGraph, zones: set[str]) -> str:
    """Like transfer_method, but a plan with both kinds of transfer (in the
    air at one hop, on the table at another) is "mixed"."""
    air = any(n.type == "handover" for n in graph.nodes)
    table = any(n.skill == "place" and n.args.get("target") in zones for n in graph.nodes)
    return "mixed" if air and table else "air" if air else "table" if table else "direct"


def _oracle_plan(world: World) -> TaskGraph:
    return solve(world, "red_bar", "plate", "H")


def _oracle_relay(world: World) -> TaskGraph:
    # The relay instruction asks for the table, so the oracle does that too.
    return solve(world, "red_bar", "plate", "H", method="table")


def _oracle_replan(world: World, failure: dict) -> TaskGraph:
    return solve(world, "red_bar", "plate", "H", prefix=f"r{int(world.preds.t * 1000)}_")


@dataclass(frozen=True)
class TaskSpec:
    layout: Callable[[int], SceneConfig]
    instruction: str
    instruction_en: str
    template: Callable[[Scene], TaskGraph]
    description: str
    # The goal; for a task whose objects' names vary by seed, a function of
    # the layout giving it.
    goal: tuple[str, ...] | Callable[[SceneConfig], tuple[str, ...]] = tuple(GOAL)
    oracle: Callable[[World], TaskGraph] = _oracle_plan
    oracle_replan: Callable[[World, dict], TaskGraph] = _oracle_replan
    hooks: Callable[[], list] = list
    # The hooks that are part of the world itself (a belt, a thread), which a
    # planner's dry runs need too; not fault injections such as slip's.
    world_hooks: Callable[[], list] = list
    method: str | None = None   # transfer method the instruction asks for (see transfer_method)
    views: Callable[[int], dict[str, View]] = lambda seed: {}   # seed -> how the arms see objects
    note: Callable[[int], Note | None] = lambda seed: None       # seed -> a planner's note for one pick


@dataclass(frozen=True)
class Note:
    """A planner's note on one arm's pick of a marked object, and the end it
    asks that arm to hold (the Mark's name or other)."""

    arm: str
    obj: str
    mark: Mark
    text: str
    want: str

    def check(self) -> GripCheck:
        return GripCheck(self.arm, self.obj, self.mark)


# (note, end it asks for): the taped end, or the bare one, said in different ways.
TAPE_NOTES = (
    ("Hold the bar by its taped end.", "taped"),
    ("Grip the end that is wrapped in black tape.", "taped"),
    ("Pick it up by the black tape; that end is the handle.", "taped"),
    ("Do not touch the taped end: the tape is still sticky.", "bare"),
    ("Keep your fingers off the black tape.", "bare"),
    ("Hold the bar by the bare end, away from the tape.", "bare"),
)


def tape_note(seed: int) -> Note:
    rng = np.random.default_rng(40_000 + seed)
    text, want = TAPE_NOTES[int(rng.integers(len(TAPE_NOTES)))]
    return Note("A", "red_bar", Mark(end=int(rng.choice([-1, 1]))), text, want)


# First-look 1-sigma error (position, rotation) under each viewing condition,
# with its share of seeds. With the rule policy and no closer look (template
# plan, 30 seeds) the episode succeeds 100 % of the time at 2 mm, 93 % at
# 9 mm and 57 % at 20 mm.
GLARE_VIEWS = (
    (0.4, View(0.002, math.radians(2.0), "in a clear view")),
    (0.3, View(0.009, math.radians(9.0), "in dim light")),
    (0.3, View(0.020, math.radians(20.0), "under strong glare on the table")),
)


def glare_views(seed: int) -> dict[str, View]:
    r = np.random.default_rng(30_000 + seed).random()
    for p, view in GLARE_VIEWS:
        if r < p:
            return {"red_bar": view}
        r -= p
    return {"red_bar": GLARE_VIEWS[-1][1]}


# --- stack3 ----------------------------------------------------------------------

STACK = tuple(b[0] for b in BLOCKS)          # bottom to top
STACK_GOAL = ("on(big_block,pad)", "on(mid_block,big_block)", "on(small_block,mid_block)",
              "gripper_empty(A)", "gripper_empty(B)", "gripper_empty(C)",
              "at_pose(A,home)", "at_pose(B,home)", "at_pose(C,home)")


def stack_assignment(scene: Scene) -> dict[str, str]:
    """block -> arm. One block per arm where that can be done (every arm then
    works at once), with the least total reach; otherwise blocks share arms."""
    from maroc.sim.reach import reach_maps_for_scene

    reach = reach_maps_for_scene(scene)
    pos = {o.name: o.pos[:2] for o in scene.cfg.objects}
    pad = next(f.pos[:2] for f in scene.cfg.fixtures if f.name == "pad")
    arms = [a for a in scene.arms if reach[a].reachable(pad, z=0.012)]
    best = None
    for perm in itertools.permutations(arms, len(STACK)):
        if all(reach[a].reachable(pos[b], z=0.012) for b, a in zip(STACK, perm)):
            cost = sum(float(np.hypot(*(np.asarray(pos[b]) - reach[a].base_xy)))
                       for b, a in zip(STACK, perm))
            if best is None or cost < best[0]:
                best = (cost, dict(zip(STACK, perm)))
    if best is not None:
        return best[1]
    return {b: next(a for a in arms if reach[a].reachable(pos[b], z=0.012)) for b in STACK}


def _stack_graph(scene: Scene, serial: bool) -> TaskGraph:
    """Pick each block and stack it, bottom first. `serial`: every step waits
    for the one before (one arm at a time, the B3 baseline); otherwise only
    what must wait does: the picks run at once, each placing waits for the
    block below, and an arm with two blocks does them in order."""
    who = stack_assignment(scene)
    nodes, edges, last = [], [], {}
    prev = None
    below = "pad"
    for b in STACK:
        a = who[b]
        pick, place = f"pick_{b}", f"place_{b}"
        nodes.append({"id": pick, "arm": a, "skill": "pick", "args": {"obj": b},
                      "post": [f"holding({a},{b})"]})
        nodes.append({"id": place, "arm": a, "skill": "place", "args": {"obj": b, "target": below},
                      "post": [f"on({b},{below})"]})
        edges.append([pick, place])
        if serial:
            if prev:
                edges.append([prev, pick])
        else:
            if a in last:
                edges.append([last[a], pick])   # this arm's earlier block first
            if below != "pad":
                edges.append([f"place_{below}", place])
        prev, last[a], below = place, place, b
    return TaskGraph.from_dict({"goal": list(STACK_GOAL), "nodes": nodes, "edges": edges})


def stack3_serial(scene: Scene) -> TaskGraph:
    return _stack_graph(scene, serial=True)


def _stack3_oracle(world: World) -> TaskGraph:
    return _stack_graph(world.scene, serial=False)


# --- Duplo bricks on a baseplate ---------------------------------------------------

# Where each brick goes on the 6 x 6 baseplate 'base': (i, j, k, r), its corner
# stud over the plate's stud (i, j), k bricks up, r quarter turns
# (sim/bricks.py). The bridge: two 2x2 piers two studs apart, a 2x4 across
# them, holding on one row of studs of each.
BRIDGE_SPOTS = {"blue_brick": (0, 2, 0, 0), "green_brick": (4, 2, 0, 0), "red_brick": (1, 2, 1, 0)}
# The wall: two courses, joints staggered (a 2x4 and a 2x2 end to end below,
# a 2x2 and a 2x4 above), so the upper 2x4 ties the lower two together.
# Bricks of one course stand flush against each other.
WALL_SPOTS = {"red_brick": (0, 2, 0, 0), "blue_brick": (4, 2, 0, 0),
              "yellow_brick": (0, 2, 1, 0), "green_brick": (2, 2, 1, 0)}


def lego_goal(spots: dict[str, tuple], arms=("A", "B", "C")) -> tuple[str, ...]:
    return (*(f"at_studs({b},base,{spot_name(at)})" for b, at in spots.items()),
            *(f"gripper_empty({a})" for a in arms), *(f"at_pose({a},home)" for a in arms))


def lego_assignment(scene: Scene, bricks: list[str]) -> dict[str, str]:
    """brick -> arm, as stack_assignment: one brick per arm where that can be
    done, with the least total reach; otherwise bricks share arms."""
    from maroc.sim.reach import reach_maps_for_scene

    reach = reach_maps_for_scene(scene)
    pos = {o.name: o.pos[:2] for o in scene.cfg.objects}
    plate = next(f.pos[:2] for f in scene.cfg.fixtures if f.name == "base")
    arms = [a for a in scene.arms if reach[a].reachable(plate, z=0.012)]
    best = None
    if len(bricks) <= len(arms):
        for perm in itertools.permutations(arms, len(bricks)):
            if all(reach[a].reachable(pos[b], z=0.012) for b, a in zip(bricks, perm)):
                cost = sum(float(np.hypot(*(np.asarray(pos[b]) - reach[a].base_xy)))
                           for b, a in zip(bricks, perm))
                if best is None or cost < best[0]:
                    best = (cost, dict(zip(bricks, perm)))
    if best is not None:
        return best[1]
    return {b: min((a for a in arms if reach[a].reachable(pos[b], z=0.012)),
                   key=lambda a: float(np.hypot(*(np.asarray(pos[b]) - reach[a].base_xy))))
            for b in bricks}


def _lego_graph(scene: Scene, spots: dict[str, tuple], serial: bool) -> TaskGraph:
    """Pick each brick and press it on at its spot, lower layers first.
    `serial`: every step waits for the one before (one arm at a time);
    otherwise only what must wait does: the picks run at once, a brick goes
    on once the bricks it rests on are on, and an arm with two bricks does
    them in order."""
    studs = {o.name: o.studs for o in scene.cfg.objects}
    order = sorted(spots, key=lambda b: (spots[b][2], list(spots).index(b)))
    under = resting_on(spots, studs)
    who = lego_assignment(scene, order)
    nodes, edges, last, prev = [], [], {}, None
    for b in order:
        a, at = who[b], spots[b]
        pick, place = f"pick_{b}", f"place_{b}"
        nodes.append({"id": pick, "arm": a, "skill": "pick", "args": {"obj": b},
                      "post": [f"holding({a},{b})"]})
        nodes.append({"id": place, "arm": a, "skill": "place",
                      "args": {"obj": b, "target": "base", "at": list(at)},
                      "post": [f"at_studs({b},base,{spot_name(at)})"]})
        edges.append([pick, place])
        if serial:
            if prev:
                edges.append([prev, pick])
        else:
            if a in last:
                edges.append([last[a], pick])
            edges += [[f"place_{c}", place] for c in under[b]]
        prev, last[a] = place, place
    return TaskGraph.from_dict({"goal": list(lego_goal(spots, tuple(scene.arms))),
                                "nodes": nodes, "edges": edges})


# --- relay3 ----------------------------------------------------------------------

RELAY3_GOAL = ("on(red_bar,plate)", "gripper_empty(A)", "gripper_empty(B)", "gripper_empty(C)",
               "at_pose(A,home)", "at_pose(B,home)", "at_pose(C,home)")


def _relay3_graph(method: str) -> TaskGraph:
    """The bar A -> B -> C, both hops in the air ("air") or both set down in
    the zone between the two arms ("table")."""
    if method == "air":
        nodes = [
            {"id": "n1", "arm": "A", "skill": "pick", "args": {"obj": "red_bar"}},
            {"id": "n2", "type": "handover", "giver": "A", "taker": "B", "obj": "red_bar",
             "zone": "H1"},
            {"id": "n3", "arm": "A", "skill": "home"},
            {"id": "n4", "type": "handover", "giver": "B", "taker": "C", "obj": "red_bar",
             "zone": "H2"},
            {"id": "n5", "arm": "B", "skill": "home"},
            {"id": "n6", "arm": "C", "skill": "place", "args": {"obj": "red_bar", "target": "plate"}}]
        edges = [["n1", "n2"], ["n2", "n3"], ["n2", "n4"], ["n4", "n5"], ["n4", "n6"]]
    else:
        nodes = [
            {"id": "n1", "arm": "A", "skill": "pick", "args": {"obj": "red_bar"}},
            {"id": "n2", "arm": "A", "skill": "place", "args": {"obj": "red_bar", "target": "H1"}},
            {"id": "n3", "arm": "B", "skill": "pick", "args": {"obj": "red_bar"}},
            {"id": "n4", "arm": "B", "skill": "place", "args": {"obj": "red_bar", "target": "H2"}},
            {"id": "n5", "arm": "C", "skill": "pick", "args": {"obj": "red_bar"}},
            {"id": "n6", "arm": "C", "skill": "place", "args": {"obj": "red_bar", "target": "plate"}}]
        edges = [["n1", "n2"], ["n2", "n3"], ["n3", "n4"], ["n4", "n5"], ["n5", "n6"]]
    return TaskGraph.from_dict({"goal": list(RELAY3_GOAL), "nodes": nodes, "edges": edges})


def relay3_table(scene: Scene) -> TaskGraph:
    return _relay3_graph("table")


def _relay3_oracle(world: World) -> TaskGraph:
    """Whichever of the two ways is faster in a dry run of this layout (both
    take about 29 s on average; which wins depends on where things lie)."""
    from maroc.orchestrator.checks import dry_run

    best = None
    for method in ("air", "table"):
        graph = _relay3_graph(method)
        ok, summary, _ = dry_run(graph, world)
        if ok and (best is None or summary["sim_time"] < best[0]):
            best = (summary["sim_time"], graph)
    return best[1] if best else _relay3_graph("table")


# --- swap3 -----------------------------------------------------------------------

SWAP3_GOAL = ("on(blue_block,blue_pad)", "on(green_block,green_pad)", "on(red_block,red_pad)",
              "gripper_empty(A)", "gripper_empty(B)", "gripper_empty(C)",
              "at_pose(A,home)", "at_pose(B,home)", "at_pose(C,home)")


def swap_roles(scene: Scene) -> dict[str, str]:
    """arm -> the block that starts beside it: the one only A (or only C)
    reaches, and B's, which B shares with one other arm."""
    from maroc.sim.reach import reach_maps_for_scene

    reach = reach_maps_for_scene(scene)
    roles = {}
    for o in scene.cfg.objects:
        who = [a for a in scene.arms if reach[a].reachable(o.pos[:2], z=0.012)]
        roles["B" if "B" in who else who[0]] = o.name
    return roles


def _pad(block: str) -> str:
    return block.replace("_block", "_pad")


def _swap3_graph(scene: Scene, first: str, serial: bool) -> TaskGraph:
    """The two blocks through S, the `first` arm's going in first: it sets
    its block down in S, the other arm (gripper free) takes it to its pad,
    then sets its own block down in S for the first arm to take. B moves its
    own block meanwhile (`serial`: one step at a time, B's first)."""
    roles = swap_roles(scene)
    second = "C" if first == "A" else "A"
    steps = [("b1", "B", "pick", roles["B"], None), ("b2", "B", "place", roles["B"], _pad(roles["B"])),
             ("s1", first, "pick", roles[first], None), ("s2", first, "place", roles[first], "S"),
             ("s3", second, "pick", roles[first], None),
             ("s4", second, "place", roles[first], _pad(roles[first])),
             ("s5", second, "pick", roles[second], None), ("s6", second, "place", roles[second], "S"),
             ("s7", first, "pick", roles[second], None),
             ("s8", first, "place", roles[second], _pad(roles[second]))]
    nodes = [{"id": i, "arm": a, "skill": sk, "args": {"obj": o, **({"target": t} if t else {})}}
             for i, a, sk, o, t in steps]
    chain = [i for i, *_ in steps]
    if serial:
        edges = [[x, y] for x, y in zip(chain, chain[1:])]
    else:
        edges = [["b1", "b2"]] + [[x, y] for x, y in zip(chain[2:], chain[3:])]
    return TaskGraph.from_dict({"goal": list(SWAP3_GOAL), "nodes": nodes, "edges": edges})


def swap3_serial(scene: Scene) -> TaskGraph:
    return _swap3_graph(scene, "A", serial=True)


def _swap3_oracle(world: World) -> TaskGraph:
    """Whichever arm going first is faster in a dry run of this layout."""
    from maroc.orchestrator.checks import dry_run

    best = None
    for first in ("A", "C"):
        graph = _swap3_graph(world.scene, first, serial=False)
        ok, summary, _ = dry_run(graph, world)
        if ok and (best is None or summary["sim_time"] < best[0]):
            best = (summary["sim_time"], graph)
    return best[1] if best else _swap3_graph(world.scene, "A", serial=False)


# --- shapes3 ------------------------------------------------------------------

def shape_holes(cfg: SceneConfig) -> dict[str, str]:
    """block -> the sorter hole of its shape (shapes3)."""
    from maroc.eval.layouts import SORT_SHAPES
    out = {}
    for o in cfg.objects:
        for _, oshape, half, hole, _, _ in SORT_SHAPES:
            if o.shape == oshape and np.allclose(o.half_size, half):
                out[o.name] = hole
    return out


def shapes3_goal(cfg: SceneConfig) -> tuple[str, ...]:
    return (*(f"in_slot({b},{h})" for b, h in sorted(shape_holes(cfg).items())),
            "gripper_empty(A)", "gripper_empty(B)", "gripper_empty(C)",
            "at_pose(A,home)", "at_pose(B,home)", "at_pose(C,home)")


# Who can put a block through which hole: library.can_insert.


# Rough step times (s) for choosing who does what: picking a block up, putting
# it through its hole, setting it on the sorter's lid, taking it from there.
SHAPES_STEP_S = {"pick": 3.5, "put": 4.5, "lid": 3.5, "take": 3.5}
LID_SPOT = "sorter"       # set down on the middle of the lid, for another arm


def _shapes_options(scene: Scene) -> dict[str, list[tuple[str, str]]]:
    """block -> [(arm that picks it up, arm that puts it in)]: the one picking
    must reach the block, the one putting it in its hole (from no further
    than INSERT_REACH); when they differ, the block goes by way of the
    middle of the lid, which every arm reaches."""
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import find_hole, hole_pose

    reach = reach_maps_for_scene(scene)
    holes = shape_holes(scene.cfg)
    lid = next(f for f in scene.cfg.fixtures if f.name == LID_SPOT).pos[:2]
    out = {}
    for o in scene.cfg.objects:
        xy = hole_pose(*find_hole(scene.cfg, holes[o.name]))[0]
        pickers = [a for a in scene.arms if reach[a].reachable(o.pos[:2], z=0.012)]
        putters = [a for a in scene.arms if can_insert(reach[a], xy)]
        opts = [(p, q) for p in pickers for q in putters
                if p == q or (reach[p].reachable(lid, z=0.012) and reach[q].reachable(lid, z=0.012))]
        out[o.name] = opts
    return out


def _shapes_schedule(routes: dict[str, tuple[str, str]]) -> tuple[float, list[tuple]]:
    """Play a choice of routes forward with SHAPES_STEP_S: each arm does one
    step at a time, the earliest it can, and holds one block at a time (what
    it picked up, it puts in or sets on the lid next); the lid holds one
    block at a time. Returns the time it takes (inf if it jams) and the
    steps (start, arm, kind, block) in the order they start. Steps that hand
    a block on come first: another arm waits for them."""
    steps = []   # (block, index in its route, arm, kind)
    for b, (p, q) in routes.items():
        kinds = [(p, "pick"), (p, "put")] if p == q else [(p, "pick"), (p, "lid"), (q, "take"),
                                                          (q, "put")]
        steps += [(b, i, a, k) for i, (a, k) in enumerate(kinds)]
    free_at = {a: 0.0 for a in {a for _, _, a, _ in steps}}
    holding: dict[str, str | None] = {a: None for a in free_at}
    done_at: dict[tuple[str, int], float] = {}
    lid_free_at = 0.0
    lid_busy = False
    on_lid = None
    order = []
    left = list(steps)
    while left:
        ready = [st for st in left if st[1] == 0 or (st[0], st[1] - 1) in done_at]
        best = None
        for st in ready:
            b, i, a, k = st
            if (holding[a] is not None) != (k in ("lid", "put")) or holding[a] not in (None, b):
                continue
            if k == "pick" and routes[b][0] != routes[b][1] and any(
                    q == a and x != b and (x == on_lid or holding[p] == x)
                    for x, (p, q) in routes.items() if p != q):
                # A block coming over the lid for this arm (on it, or held
                # by its picker): take that first, or both wait on the lid.
                continue
            t = max(free_at[a], done_at.get((b, i - 1), 0.0))
            if k == "lid":
                if lid_busy:
                    continue
                t = max(t, lid_free_at)
            key = (t, 0 if k in ("lid", "take") else 1, b)
            if best is None or key < best[0]:
                best = (key, st, t)
        if best is None:   # every arm left holds a block waiting for the lid: jammed
            return float("inf"), order
        _, st, t = best
        b, i, a, k = st
        end = t + SHAPES_STEP_S[k]
        free_at[a] = end
        done_at[(b, i)] = end
        holding[a] = b if k in ("pick", "take") else None
        if k == "lid":
            lid_busy, on_lid = True, b
        if k == "take":
            lid_busy, lid_free_at, on_lid = False, end, None
        order.append((t, a, k, b))
        left.remove(st)
    return max(done_at.values()), order


def shapes_plan(scene: Scene) -> tuple[dict[str, tuple[str, str]], list[tuple]]:
    """Who picks each block up and who puts it in, the quickest by
    _shapes_schedule (fewer hand-ons on a tie), and the order of the steps."""
    options = _shapes_options(scene)
    blocks = sorted(options)
    if any(not options[b] for b in blocks):
        raise ValueError("no arm can put some block through its hole")
    best = None
    for combo in itertools.product(*(options[b] for b in blocks)):
        routes = dict(zip(blocks, combo))
        t, order = _shapes_schedule(routes)
        hand_ons = sum(p != q for p, q in combo)
        if best is None or (t, hand_ons) < best[0]:
            best = ((t, hand_ons), routes, order)
    if best[0][0] == float("inf"):
        raise ValueError("every way of handing the blocks on jams at the lid")
    return best[1], best[2]


def shapes_assignment(scene: Scene) -> dict[str, str]:
    """block -> the arm that puts it in (see shapes_plan)."""
    return {b: q for b, (_, q) in shapes_plan(scene)[0].items()}


def _shapes_graph(scene: Scene, serial: bool) -> TaskGraph:
    """The steps of shapes_plan: a block's arm picks it up and puts it through
    its hole, or sets it on the middle of the lid for the arm that puts it
    in. Each arm's steps in the planned order, a block's steps in theirs,
    and the lid holds one block at a time. `serial`: one step at a time in
    all, in the same order (the B3 baseline)."""
    routes, order = shapes_plan(scene)
    if serial:   # a block at a time, each finished before the next begins
        first = {}
        for k, (_, _, _, b) in enumerate(order):
            first.setdefault(b, k)
        order = sorted(order, key=lambda st: first[st[3]])
    holes = shape_holes(scene.cfg)
    nodes, edges = [], []
    last_arm: dict[str, str] = {}
    last_block: dict[str, str] = {}
    last_take = None
    prev = None
    for _, a, k, b in order:
        nid = f"{k}_{b}"
        if k == "pick":
            nodes.append({"id": nid, "arm": a, "skill": "pick", "args": {"obj": b},
                          "post": [f"holding({a},{b})"]})
        elif k == "lid":
            nodes.append({"id": nid, "arm": a, "skill": "place", "args": {"obj": b, "target": LID_SPOT},
                          "post": [f"on({b},{LID_SPOT})"]})
            if last_take:
                edges.append([last_take, nid])
        elif k == "take":
            nodes.append({"id": nid, "arm": a, "skill": "pick", "args": {"obj": b},
                          "post": [f"holding({a},{b})"]})
            last_take = nid
        else:
            nodes.append({"id": nid, "arm": a, "skill": "place", "args": {"obj": b, "target": holes[b]},
                          "post": [f"in_slot({b},{holes[b]})"]})
        for dep in (last_arm.get(a), last_block.get(b), prev if serial else None):
            if dep and [dep, nid] not in edges:
                edges.append([dep, nid])
        last_arm[a], last_block[b] = nid, nid
        prev = nid
    return TaskGraph.from_dict({"goal": list(shapes3_goal(scene.cfg)), "nodes": nodes,
                                "edges": edges})


def shapes3_serial(scene: Scene) -> TaskGraph:
    return _shapes_graph(scene, serial=True)


def _shapes3_oracle(world: World) -> TaskGraph:
    return _shapes_graph(world.scene, serial=False)


# --- twist2 -------------------------------------------------------------------

TWIST2_GOAL = ("apart(cap,bottle)", "on(cap,cap_pad)", "upright(bottle)",
               "gripper_empty(A)", "gripper_empty(B)", "at_pose(A,home)", "at_pose(B,home)")


def twist_roles(scene: Scene) -> tuple[str, str]:
    """(holder, twister): the arm the bottle's handle leans towards holds it
    (twist2_layout)."""
    yaw = next(o.yaw for o in scene.cfg.objects if o.name == "bottle")
    pan = {a: np.asarray(scene.data.xanchor[arm.joint_ids[0]][:2]) for a, arm in scene.arms.items()}
    lean = np.array([math.cos(yaw), math.sin(yaw)])
    holder = max(pan, key=lambda a: float(np.dot(pan[a], lean)))
    return holder, next(a for a in pan if a != holder)


def _twist_graph(scene: Scene, serial: bool) -> TaskGraph:
    holder, twister = twist_roles(scene)
    nodes = [
        {"id": "hold", "arm": holder, "skill": "hold", "args": {"obj": "bottle"},
         "post": [f"holding({holder},bottle)"]},
        {"id": "twist", "arm": twister, "skill": "twist", "args": {"obj": "cap"},
         "post": ["apart(cap,bottle)"]},
        {"id": "let_go", "arm": holder, "skill": "release", "args": {"obj": "bottle"}},
        {"id": "put_cap", "arm": twister, "skill": "place", "args": {"obj": "cap", "target": "cap_pad"},
         "post": ["on(cap,cap_pad)"]},
    ]
    edges = [["hold", "twist"], ["twist", "let_go"], ["twist", "put_cap"]]
    if serial:
        edges.append(["let_go", "put_cap"])
    return TaskGraph.from_dict({"goal": list(TWIST2_GOAL), "nodes": nodes, "edges": edges})


def twist2_serial(scene: Scene) -> TaskGraph:
    return _twist_graph(scene, serial=True)


def _twist2_oracle(world: World) -> TaskGraph:
    return _twist_graph(world.scene, serial=False)


# --- conveyor4 -----------------------------------------------------------------

def conveyor4_goal(cfg: SceneConfig) -> tuple[str, ...]:
    out = [f"in_zone({o.name},{o.label.split()[0]}_bin)" for o in cfg.objects]
    for a in cfg.arms:
        out += [f"gripper_empty({a.name})", f"at_pose({a.name},home)"]
    return tuple(out)


def conveyor_colours(scene: Scene) -> dict[str, dict[str, str]]:
    """arm -> {colour: bin} for the bins it reaches."""
    from maroc.sim.reach import reach_maps_for_scene
    reach = reach_maps_for_scene(scene)
    out = {}
    for a in scene.arms:
        out[a] = {z.name.removesuffix("_bin"): z.name for z in scene.cfg.zones
                  if reach[a].reachable(z.center, z=0.012)
                  and float(np.hypot(*(np.asarray(z.center) - reach[a].base_xy))) <= 0.21}
    return out


def _conveyor_graph(scene: Scene) -> TaskGraph:
    nodes = [{"id": f"sort_{a}", "arm": a, "skill": "sort", "args": {"colours": colours}}
             for a, colours in conveyor_colours(scene).items() if colours]
    return TaskGraph.from_dict({"goal": list(conveyor4_goal(scene.cfg)), "nodes": nodes, "edges": []})


def _conveyor4_oracle(world: World) -> TaskGraph:
    return _conveyor_graph(world.scene)


# --- carry2 --------------------------------------------------------------------

CARRY2_GOAL = ("on(tray,mat)", "on(cup,tray)", "gripper_empty(A)", "gripper_empty(B)",
               "at_pose(A,home)", "at_pose(B,home)")


def _carry_graph(scene: Scene) -> TaskGraph:
    """B puts the cup on the tray; each arm carries the tray by the handle on
    its side, the two at once: A's carry has nothing
    before it, B's comes after the cup."""
    tray = next(o for o in scene.cfg.objects if o.name == "tray")
    c, s = math.cos(tray.yaw), math.sin(tray.yaw)
    ends = {q.name: tray.pos[0] + c * q.pos[0] - s * q.pos[1] for q in tray.parts if q.handle}
    near = {a: min(ends, key=lambda h: abs(ends[h] - scene.cfg.arms[i].pos[0]))
            for i, a in enumerate(arm.name for arm in scene.cfg.arms)}
    nodes = [{"id": f"carry_{a}", "arm": a, "skill": "carry",
              "args": {"obj": "tray", "handle": near[a], "target": "mat",
                       "partner": next(b for b in near if b != a)}}
             for a in near]
    nodes += [{"id": "pick_cup", "arm": "B", "skill": "pick", "args": {"obj": "cup"}},
              {"id": "cup_on_tray", "arm": "B", "skill": "place",
               "args": {"obj": "cup", "target": "tray"}}]
    edges = [["pick_cup", "cup_on_tray"], ["cup_on_tray", "carry_B"]]
    return TaskGraph.from_dict({"goal": list(CARRY2_GOAL), "nodes": nodes, "edges": edges})


def _carry2_oracle(world: World) -> TaskGraph:
    return _carry_graph(world.scene)


TASKS: dict[str, TaskSpec] = {
    "handover": TaskSpec(
        handover_layout,
        "让左臂拿起红色长条，在 H 区上方空中交给右臂，右臂再把它放到蓝色盘子上。",
        "Have the left arm pick up the red bar and hand it to the right arm in the air over "
        "zone H; the right arm then puts it on the blue plate.",
        handover_graph,
        "A passes the bar to B in the air over zone H; B puts it on the plate", method="air"),
    "relay": TaskSpec(
        handover_layout,
        "让左臂把红色长条放到 H 区的桌面上，右臂再从那里拿起它放到蓝色盘子上。",
        "Have the left arm set the red bar down in zone H; the right arm then picks it up there "
        "and puts it on the blue plate.",
        relay_graph,
        "A sets the bar down in zone H; B picks it up and puts it on the plate", method="table",
        oracle=_oracle_relay),
    "distractor": TaskSpec(
        distractor_layout, PUT_ON_PLATE, PUT_ON_PLATE_EN, relay_graph,
        "a blue block also lies on A's side; only the red bar must go on the plate"),
    "blocked": TaskSpec(
        blocked_layout, PUT_ON_PLATE, PUT_ON_PLATE_EN, relay_graph,
        "a block covers zone H's table area, so the bar cannot be relayed through H"),
    "slip": TaskSpec(
        handover_layout, PUT_ON_PLATE, PUT_ON_PLATE_EN, relay_graph,
        "A's grip fails while it carries the bar over zone H; the plan must be repaired",
        hooks=lambda: [SlipHook("red_bar", "H")]),
    "glare": TaskSpec(
        handover_layout,
        "让左臂拿起红色长条，在 H 区上方空中交给右臂，右臂再把它放到蓝色盘子上。",
        "Have the left arm pick up the red bar and hand it to the right arm in the air over "
        "zone H; the right arm then puts it on the blue plate.",
        handover_graph,
        "handover, but how well A sees the bar varies: clear, dim light or strong glare",
        method="air", views=glare_views),
    "tape": TaskSpec(
        handover_layout,
        "让左臂拿起红色长条，在 H 区上方空中交给右臂，右臂再把它放到蓝色盘子上。",
        "Have the left arm pick up the red bar and hand it to the right arm in the air over "
        "zone H; the right arm then puts it on the blue plate.",
        handover_graph,
        "handover; one end of the bar is taped and A is told which end to hold",
        method="air", note=tape_note),
    # Both at one decision: whether to look again is a threshold on a number
    # (glare), which end to hold is reading the planner's note (tape).
    "tape-glare": TaskSpec(
        handover_layout,
        "让左臂拿起红色长条，在 H 区上方空中交给右臂，右臂再把它放到蓝色盘子上。",
        "Have the left arm pick up the red bar and hand it to the right arm in the air over "
        "zone H; the right arm then puts it on the blue plate.",
        handover_graph,
        "tape and glare together: A sees the bar under varying light and is told which end "
        "to hold", method="air", views=glare_views, note=tape_note),
    "stack3": TaskSpec(
        stack3_layout,
        "把三块积木在灰色垫子上搭成一座塔：最大的橙色积木在最下面，中号的绿色积木放在它上面，"
        "最小的紫色积木放在最上面。三台臂可以同时干活，请尽快搭好。",
        "Build a tower on the grey pad with the three blocks: the large orange block at the "
        "bottom, the medium green block on it and the small purple block on top. The three arms "
        "can work at the same time; finish as quickly as you can.",
        stack3_serial,
        "three arms build a three-block tower on a shared pad, bottom block first",
        goal=STACK_GOAL, oracle=_stack3_oracle, oracle_replan=lambda world, failure: None),
    "relay3": TaskSpec(
        relay3_layout,
        "把红色长条送到最右边的蓝色盘子上。三台臂可以配合，请尽快完成。",
        "Get the red bar onto the blue plate on the far right. The three arms can work "
        "together; finish as quickly as you can.",
        relay3_table,
        "three arms in a row pass the bar A -> B -> C, in the air or through the table",
        goal=RELAY3_GOAL, oracle=_relay3_oracle, oracle_replan=lambda world, failure: None),
    "relay3w": TaskSpec(
        relay3w_layout,
        "把红色长条送到最右边的蓝色盘子上。三台臂可以配合，请尽快完成。",
        "Get the red bar onto the blue plate on the far right. The three arms can work "
        "together; finish as quickly as you can.",
        relay3_table,
        "relay3 with the arms 40 cm apart instead of 36",
        goal=RELAY3_GOAL, oracle=_relay3_oracle, oracle_replan=lambda world, failure: None),
    "swap3": TaskSpec(
        swap3_layout,
        "把每块积木放到同颜色的垫子上。三台臂可以同时干活，请尽快完成。",
        "Put each block on the pad of its own colour. The three arms can work at the same time; "
        "finish as quickly as you can.",
        swap3_serial,
        "A and C swap blocks through the shared zone S, which takes one at a time; B moves its own",
        goal=SWAP3_GOAL, oracle=_swap3_oracle, oracle_replan=lambda world, failure: None),
    "shapes3": TaskSpec(
        shapes3_layout,
        "把每块积木从分拣盒上和它形状相同的孔放进盒子里。三台臂可以同时干活，请尽快完成。",
        "Put each block into the sorter box through the hole of its own shape. The three arms "
        "can work at the same time; finish as quickly as you can.",
        shapes3_serial,
        "Four blocks of different shapes into a sorter's matching holes: line up, turn, let go",
        goal=shapes3_goal, oracle=_shapes3_oracle, oracle_replan=lambda world, failure: None),
    "twist2": TaskSpec(
        twist2_layout,
        "把瓶盖拧下来，放到垫子上，瓶子要一直立着。两台臂可以配合。",
        "Unscrew the cap and put it on the pad; the bottle must stay upright. The two arms can "
        "work together.",
        twist2_serial,
        "A light bottle with a screw cap: one arm holds it by its tab, the other unscrews the cap "
        "a quarter turn at a time",
        goal=TWIST2_GOAL, oracle=_twist2_oracle, oracle_replan=lambda world, failure: None,
        hooks=lambda: [ThreadHook()], world_hooks=lambda: [ThreadHook()]),
    "conveyor4": TaskSpec(
        conveyor4_layout,
        "传送带上会陆续送来红、绿、蓝方块，把每块放进同颜色的箱子里，一块也不要漏掉。四台臂可以同时干活。",
        "Red, green and blue cubes come along the belt one after another: put each in the bin of "
        "its colour, missing none. The four arms can work at the same time.",
        lambda scene: _conveyor_graph(scene),
        "Six cubes come along a belt; four arms catch them and sort them into colour bins, "
        "deciding as they come who takes which",
        goal=conveyor4_goal, oracle=_conveyor4_oracle, oracle_replan=lambda world, failure: None,
        hooks=lambda: [ConveyorHook()], world_hooks=lambda: [ConveyorHook()]),
    "carry2": TaskSpec(
        carry2_layout,
        "把杯子放到托盘中间，然后两台臂一起端起托盘，放到前面的灰色标记上，托盘中间对准标记；"
        "杯子不能从托盘上滑掉。",
        "Put the cup in the middle of the tray; then, together, the two arms lift the tray and put "
        "it down with its middle on the grey mark in front. The cup must not slide off.",
        lambda scene: _carry_graph(scene),
        "Two arms lift a tray by its two handles, carry it and set it down in step; a cup "
        "on it slides off if the tray tilts",
        goal=CARRY2_GOAL, oracle=_carry2_oracle, oracle_replan=lambda world, failure: None),
    "lego_bridge": TaskSpec(
        lego_layout,
        "在绿色底板上用三块积木搭一座从左到右的小桥，前后居中：蓝色 2×2 积木压在底板最左边、"
        "绿色 2×2 积木压在最右边当桥墩，中间空出两列凸点；红色的 2×4 积木横跨在两个桥墩上压紧。"
        "三台臂可以同时干活，请尽快搭好。",
        "On the green baseplate, build a little bridge from left to right out of three bricks, "
        "centred front to back: press the blue 2x2 brick onto the left edge of the plate and the "
        "green 2x2 brick onto its right edge as piers, two columns of studs free between them, "
        "and press the red 2x4 brick on across both. The three arms can work at the same time; "
        "finish as quickly as you can.",
        lambda scene: _lego_graph(scene, BRIDGE_SPOTS, serial=True),
        "three arms build a Duplo bridge on a baseplate: two piers, then a 2x4 across them, each "
        "pressed on until it snaps",
        goal=lego_goal(BRIDGE_SPOTS),
        oracle=lambda world: _lego_graph(world.scene, BRIDGE_SPOTS, serial=False),
        oracle_replan=lambda world, failure: None,
        hooks=lambda: [SnapHook()], world_hooks=lambda: [SnapHook()]),
    "lego_wall": TaskSpec(
        lambda seed: lego_layout(seed, LEGO_WALL),
        "在绿色底板上用四块积木砌一段从最左边到最右边的两层墙，前后居中，上下层错缝：下层左边是"
        "红色 2×4、右边是蓝色 2×2，首尾相接；上层左边是黄色 2×2、右边是绿色 2×4，绿色那块压在"
        "下层两块的接缝上。三台臂可以同时干活，请尽快砌好。",
        "On the green baseplate, lay a two-course wall of four bricks from the plate's left edge "
        "to its right edge, centred front to back, with staggered joints: below, the red 2x4 on "
        "the left and the blue 2x2 on the right, end to end; above, the yellow 2x2 on the left "
        "and the green 2x4 on the right, the green one across the joint below. The three arms "
        "can work at the same time; finish as quickly as you can.",
        lambda scene: _lego_graph(scene, WALL_SPOTS, serial=True),
        "three arms lay a two-course Duplo wall with staggered joints: bricks of a course go on "
        "flush against each other",
        goal=lego_goal(WALL_SPOTS),
        oracle=lambda world: _lego_graph(world.scene, WALL_SPOTS, serial=False),
        oracle_replan=lambda world, failure: None,
        hooks=lambda: [SnapHook()], world_hooks=lambda: [SnapHook()]),
}

# Groups for --task: the planner tasks of P0 (L3) and the decider tasks (L2).
SUITES: dict[str, tuple[str, ...]] = {
    "l3": ("handover", "relay", "distractor", "blocked", "slip"),
    "l2": ("glare", "tape"),
    "m3": ("stack3", "relay3", "swap3"),
    "lego": ("lego_bridge", "lego_wall"),
}
