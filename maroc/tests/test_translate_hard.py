"""B4 on the hard tasks: from what the instruction asks
for, code plans the hard tasks' ways of moving things. A screwed cap is
unscrewed while the arm that can hold its bottle holds it; a tray is
loaded where it stands, then carried by two arms at once; a block goes
into its hole by an arm close enough, by way of the sorter's lid when
another arm picks it up. Cells without these things are asked and
planned as before."""

from maroc.eval.tasks import TASKS, shape_holes
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.review import (REVIEW_SYSTEM, Cell, plan_facts, review_request,
                                       review_schema, review_system)
from maroc.orchestrator.schedule import orders
from maroc.orchestrator.translate import TranslatePlanner
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene
from maroc.skills.library import can_insert


def _world(task, seed):
    spec = TASKS[task]
    scene = build_scene(spec.layout(seed))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach, concurrent=True,
                 hooks=spec.world_hooks)


def _asked(*goal):
    return {"goal": [{"object": o, "on": t} for o, t in goal], "arms": [], "transfers": [],
            "towers": []}


def _plan(task, seed, reply):
    world = _world(task, seed)
    graph = TranslatePlanner(ScriptedClient([reply]), dry_run=False).plan(
        TASKS[task].instruction, world)
    return world, graph


def _after(graph, a, b) -> bool:
    """b waits, directly or not, for a."""
    seen, todo = set(), [b]
    while todo:
        x = todo.pop()
        for p in graph.predecessors(x):
            if p == a:
                return True
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return False


def _step(graph, arm, skill, obj):
    return next(n.id for n in graph.nodes
                if n.type == "skill" and n.arm == arm and n.skill == skill
                and n.args.get("obj") == obj)


def test_a_cap_is_unscrewed_while_the_arm_that_can_hold_the_bottle_holds_it():
    world, graph = _plan("twist2", 1, _asked(("cap", "cap_pad")))
    hold, twist = _step(graph, "B", "hold", "bottle"), _step(graph, "A", "twist", "cap")
    let_go, put = _step(graph, "B", "release", "bottle"), _step(graph, "A", "place", "cap")
    assert _after(graph, hold, twist) and _after(graph, twist, let_go) and _after(graph, twist, put)
    assert check_plan(graph, world, run_dry=False).ok
    facts = plan_facts(graph, set())
    assert facts.end["cap"][:2] == ("on", "cap_pad") and "B" in facts.holders["bottle"]


def test_a_tray_is_loaded_where_it_stands_then_carried_by_two_arms_at_once():
    world, graph = _plan("carry2", 1, _asked(("cup", "tray"), ("tray", "mat")))
    carries = [n for n in graph.nodes if n.type == "skill" and n.skill == "carry"]
    assert sorted(n.arm for n in carries) == ["A", "B"]
    put_cup = next(n.id for n in graph.nodes if n.skill == "place" and n.args["obj"] == "cup")
    assert all(_after(graph, put_cup, c.id) for c in carries)
    a, b = carries
    assert not _after(graph, a.id, b.id) and not _after(graph, b.id, a.id)
    assert check_plan(graph, world, run_dry=False).ok
    assert plan_facts(graph, set()).end["tray"][:2] == ("on", "mat")


def test_the_order_search_never_has_one_carrier_wait_for_the_other():
    world, graph = _plan("carry2", 1, _asked(("cup", "tray"), ("tray", "mat")))
    ids = {n.id for n in graph.nodes if n.skill == "carry"}
    for _, links in orders(graph, world, max_orders=4):
        assert not any(a in ids and b in ids for a, b in links)


def test_blocks_go_through_their_holes_by_way_of_the_lid():
    holes = shape_holes(TASKS["shapes3"].layout(0))
    world, graph = _plan("shapes3", 0, _asked(*sorted(holes.items())))
    sorter = next(f for f in world.scene.cfg.fixtures if f.holes)
    puts = {n.args["obj"]: n for n in graph.nodes if n.skill == "place"
            and n.args["target"] in holes.values()}
    assert {o: n.args["target"] for o, n in puts.items()} == holes
    for o, n in puts.items():
        h = next(x for x in sorter.holes if x.name == holes[o])
        assert can_insert(world.reach[n.arm], (sorter.pos[0] + h.center[0],
                                               sorter.pos[1] + h.center[1]))
    assert any(n.skill == "place" and n.args["target"] == sorter.name for n in graph.nodes)
    assert check_plan(graph, world, run_dry=False).ok
    assert {f"in_slot({o},{h})" for o, h in holes.items()} <= set(graph.goal)


def test_the_holes_are_named_to_the_reviewer_only_where_there_are_holes():
    cell = Cell.from_world(_world("shapes3", 0))
    assert "square_hole is the square hole" in review_request("…", cell)
    on = review_schema(cell)["properties"]["goal"]["items"]["properties"]["on"]["enum"]
    assert "square hole (square_hole)" in on
    assert "ends up in that hole" in review_system(cell)
    for task in ("handover", "stack3", "twist2", "carry2"):
        cell = Cell.from_world(_world(task, 0))
        assert review_system(cell) == REVIEW_SYSTEM and not cell.holes
        assert "hole" not in review_request(TASKS[task].instruction, cell)
