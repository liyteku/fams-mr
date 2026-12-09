"""The scheduler: an order of the planner's own steps that passes every check."""

import json

import pytest

from maroc.eval.episode import plan_speed
from maroc.eval.tasks import SWAP3_GOAL, TASKS, swap_roles
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.plan import plan_to_graph
from maroc.orchestrator.planner import LLMPlanner, PlanningFailed
from maroc.orchestrator.schedule import kept_edges, schedule
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene
from maroc.trace import Trace


def step(sid, **kw):
    s = {"id": sid, "type": "skill", "arm": None, "skill": None, "obj": None, "target": None,
         "giver": None, "taker": None, "zone": None, "after": [], "pre": [], "post": []}
    s.update(kw)
    return s


@pytest.fixture(scope="module")
def world():
    scene = build_scene(TASKS["swap3"].layout(0))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach)


def _pad(block):
    return block.replace("_block", "_pad")


def _both_first(world, a_target="S"):
    """The order small models write: A and C each put their
    own block into S, then take the other's out. S takes one at a time."""
    r = swap_roles(world.scene)
    a, c, b = r["A"], r["C"], r["B"]
    steps = [step("s1", arm="A", skill="pick", obj=a),
             step("s2", arm="A", skill="place", obj=a, target=a_target, after=["s1"]),
             step("s3", arm="C", skill="pick", obj=c),
             step("s4", arm="C", skill="place", obj=c, target="S", after=["s3"]),
             step("s5", arm="C", skill="pick", obj=a, after=["s2", "s4"]),
             step("s6", arm="C", skill="place", obj=a, target=_pad(a), after=["s5"]),
             step("s7", arm="A", skill="pick", obj=c, after=["s2", "s4"]),
             step("s8", arm="A", skill="place", obj=c, target=_pad(c), after=["s7"]),
             step("s9", arm="B", skill="pick", obj=b),
             step("s10", arm="B", skill="place", obj=b, target=_pad(b), after=["s9"]),
             step("s11", arm="A", skill="home", after=["s8"]),
             step("s12", arm="B", skill="home", after=["s10"]),
             step("s13", arm="C", skill="home", after=["s6"])]
    return {"reasoning": "t", "goal": list(SWAP3_GOAL), "steps": steps}


def _same_steps(a, b):
    return [n.to_dict() for n in a.nodes] == [n.to_dict() for n in b.nodes]


def test_an_order_of_the_same_steps_that_passes_is_found(world):
    draft = plan_to_graph(_both_first(world))
    report = check_plan(draft, world, run_dry=False)
    assert not report.ok and report.stage == "symbolic"
    assert any("zone S still has" in e for e in report.errors), report.errors
    found = schedule(draft, world, run_dry=False)
    assert found.ok and found.report.ok
    assert _same_steps(found.graph, draft)
    # Either arm can go first; B's steps clash with neither, so they make no third.
    assert found.orders == 2
    # The arm that goes second takes the first block out before it puts its own in.
    g = found.graph
    first = "A" if ("s2", "s5") in g.edges else "C"
    if first == "A":
        assert ("s6", "s3") in g.edges or ("s5", "s4") in g.edges
    assert check_plan(g, world, run_dry=False).ok


def test_home_steps_keep_their_place_and_nothing_is_kept_otherwise(world):
    draft = plan_to_graph(_both_first(world))
    keep = kept_edges(draft)
    # A's home stays after every step of A's; links between picks and places are not kept.
    assert {("s1", "s11"), ("s2", "s11"), ("s7", "s11"), ("s8", "s11")} <= keep
    assert ("s1", "s2") not in keep and ("s4", "s5") not in keep
    found = schedule(draft, world, run_dry=False)
    for arm, home in (("A", "s11"), ("B", "s12"), ("C", "s13")):
        mine = [n.id for n in found.graph.nodes if n.arm == arm and n.id != home]
        assert all((m, home) in found.graph.edges or (m, home) in keep for m in mine)


def test_steps_no_order_can_save_are_left_to_the_planner(world):
    r = swap_roles(world.scene)
    # A cannot reach the pad on C's side, whatever the order.
    draft = plan_to_graph(_both_first(world, a_target=_pad(r["A"])))
    assert not check_plan(draft, world, run_dry=False).ok
    found = schedule(draft, world, run_dry=False)
    assert not found.ok and found.orders == 0
    assert found.beyond_order() is None


def _loose(world):
    """The swap3 steps with only the links each needs for itself (an arm's
    own pick before its place, a pick from S after the place into it): the
    order of the two arms through S is left open, so the ordering check
    turns the draft down and the code puts it right keeping every link."""
    r = swap_roles(world.scene)
    a, c, b = r["A"], r["C"], r["B"]
    steps = [step("s1", arm="A", skill="pick", obj=a),
             step("s2", arm="A", skill="place", obj=a, target="S", after=["s1"]),
             step("s3", arm="C", skill="pick", obj=c),
             step("s4", arm="C", skill="place", obj=c, target="S", after=["s3"]),
             step("s5", arm="C", skill="pick", obj=a, after=["s2"]),
             step("s6", arm="C", skill="place", obj=a, target=_pad(a), after=["s5"]),
             step("s7", arm="A", skill="pick", obj=c, after=["s4"]),
             step("s8", arm="A", skill="place", obj=c, target=_pad(c), after=["s7"]),
             step("s9", arm="B", skill="pick", obj=b),
             step("s10", arm="B", skill="place", obj=b, target=_pad(b), after=["s9"]),
             step("s11", arm="A", skill="home", after=["s8"]),
             step("s12", arm="B", skill="home", after=["s10"]),
             step("s13", arm="C", skill="home", after=["s6"])]
    return {"reasoning": "t", "goal": list(SWAP3_GOAL), "steps": steps}


def _wrong_goal(plan, world):
    """The plan, its goal asking for what no order does."""
    plan = json.loads(json.dumps(plan))
    a = swap_roles(world.scene)["A"]
    plan["goal"] = plan["goal"] + [f"holding(A,{a})"]
    return plan


def test_orders_that_fail_later_say_what_fails(world):
    draft = plan_to_graph(_wrong_goal(_loose(world), world))
    assert check_plan(draft, world, run_dry=False).stage in ("symbolic", "ordering")
    found = schedule(draft, world, run_dry=False)
    assert not found.ok and found.orders >= 1 and set(found.stages) == {"goal"}
    assert all(found.kept)
    graph, report = found.beyond_order()
    assert report.stage == "goal" and any("holding(A," in e for e in report.errors)
    assert _same_steps(graph, draft)


def test_an_order_that_turns_the_plan_s_own_links_round_is_not_told(world):
    """_both_first's own links put both blocks into S before either is taken
    out: every order that passes turns one of them round, so it is another
    plan and its errors are not the draft's (relay3 seed 107)."""
    draft = plan_to_graph(_wrong_goal(_both_first(world), world))
    found = schedule(draft, world, run_dry=False)
    assert not found.ok and found.orders == 2 and found.stages == ["goal", "goal"]
    assert found.kept == [False, False] and found.beyond_order() is None


def test_the_planner_says_the_later_errors_not_the_order(world):
    """the model heard only its order was wrong, which the
    code puts right itself, and not what no order puts right."""
    client = ScriptedClient([json.dumps(_wrong_goal(_loose(world), world)),
                             json.dumps(_loose(world))])
    trace = Trace()
    graph = LLMPlanner(client, trace=trace, dry_run=False, max_repairs=1).plan("swap", world)
    assert check_plan(graph, world, run_dry=False).ok
    told = client.calls[1]["messages"][-1]["content"]
    assert told.startswith("The plan was rejected at the goal check, with its steps in an order "
                           "the code found for them")
    assert "holding(A," in told and "zone S" not in told
    rejected = trace.of_type("plan_rejected")[0]
    assert rejected["stage"] == "goal" and rejected["reordered"] is True
    assert set(trace.of_type("scheduled")[0]["stages"]) == {"goal"}
    # The order alone (the second draft) is still put right without a word.
    assert trace.of_type("plan_accepted")[0]["reordered"] is True


def test_the_planner_says_the_draft_s_own_errors_when_the_order_found_is_another_plan(world):
    client = ScriptedClient([json.dumps(_wrong_goal(_both_first(world), world)),
                             json.dumps(_both_first(world))])
    trace = Trace()
    LLMPlanner(client, trace=trace, dry_run=False, max_repairs=1).plan("swap", world)
    told = client.calls[1]["messages"][-1]["content"]
    assert told.startswith("The plan was rejected at the symbolic check:")
    assert "zone S still has" in told and "holding(A," not in told
    assert "reordered" not in trace.of_type("plan_rejected")[0]


def test_the_planner_takes_a_reordered_draft_without_asking_again(world):
    trace = Trace()
    planner = LLMPlanner(ScriptedClient([json.dumps(_both_first(world))]), trace=trace,
                         dry_run=False, max_repairs=0)
    graph = planner.plan("swap the blocks", world)
    assert planner.calls == 1
    assert check_plan(graph, world, run_dry=False).ok
    sched = trace.of_type("scheduled")
    assert len(sched) == 1 and sched[0]["found"] and sched[0]["orders"] == 2
    assert trace.of_type("plan_accepted")[0]["reordered"] is True
    assert plan_speed(trace) == {} or plan_speed(trace).get("drafts_reordered") == 1
    # Off, the draft is turned down as before.
    planner = LLMPlanner(ScriptedClient([json.dumps(_both_first(world))]), trace=Trace(),
                         dry_run=False, max_repairs=0, schedule=False)
    with pytest.raises(PlanningFailed):
        planner.plan("swap the blocks", world)


def test_two_arm_cells_are_not_reordered_by_default():
    scene = build_scene(TASKS["handover"].layout(0))
    reach = reach_maps_for_scene(scene)
    world = World(scene, PredicateEngine(scene, reach), reach)
    planner = LLMPlanner(ScriptedClient(["{}"]), trace=Trace())
    assert planner._scheduling(world) is False
    assert LLMPlanner(ScriptedClient(["{}"]), schedule=True)._scheduling(world) is True


def test_the_dry_run_picks_the_faster_arm_to_go_first(world):
    draft = plan_to_graph(_both_first(world))
    found = schedule(draft, world, run_dry=True)
    assert found.ok and len(found.times) == 2 and all(t is not None for t in found.times)
    assert found.report.dry_run["sim_time"] == min(found.times)
