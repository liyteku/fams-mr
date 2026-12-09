"""B4: the LLM writes down what the instruction asks for, code plans
(maroc/orchestrator/translate.py)."""

import pytest

from maroc.eval.episode import run_episode
from maroc.eval.tasks import STACK_GOAL, TASKS
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.planner import PlanningFailed
from maroc.orchestrator.review import Cell
from maroc.orchestrator.translate import TranslatePlanner, targets
from maroc.perception.predicates import parse
from maroc.trace import Trace
from tests.test_orchestrator import STACK_WORDS, world_for

STACK = ["big_block", "mid_block", "small_block"]


def asked(goal=(), arms=(), transfers=(), towers=()):
    return {"goal": list(goal), "arms": list(arms), "transfers": list(transfers),
            "towers": list(towers)}


TOWER = asked(goal=[{"object": "small_block", "on": "pad"}],
              towers=[{"words": STACK_WORDS, "on": "pad", "bottom_to_top": STACK}])


def ends(graph):
    """object -> what its last place step puts it on."""
    out = {}
    for nid in graph.topo_order():
        n = graph.node(nid)
        if n.type == "skill" and n.skill == "place":
            out[n.args["obj"]] = n.args["target"]
    return out


def test_where_each_object_ends_up_and_when_that_is_not_said():
    cell = Cell.from_world(world_for("stack3"))
    reqs = [{"kind": "goal", "object": "small_block", "on": "pad"},
            {"kind": "tower", "words": STACK_WORDS, "on": "pad", "objects": STACK}]
    assert targets(reqs, cell) == {"big_block": "pad", "mid_block": "big_block",
                                   "small_block": "mid_block"}
    # As review-v6 wrote stack3 down: two blocks on the pad, the order unsaid.
    v6 = [{"kind": "goal", "object": o, "on": on}
          for o, on in (("big_block", "pad"), ("mid_block", "big_block"), ("small_block", "pad"))]
    with pytest.raises(PlanningFailed, match="big_block and small_block must all end up on pad"):
        targets(v6, cell)


def test_a_tower_is_planned_from_what_is_written_down():
    world = world_for("stack3")
    trace = Trace()
    client = ScriptedClient([TOWER])
    graph = TranslatePlanner(client, trace=trace, dry_run=False).plan(
        TASKS["stack3"].instruction, world)
    assert ends(graph) == {"big_block": "pad", "mid_block": "big_block",
                           "small_block": "mid_block"}
    goal = {parse(g)[1:] for g in graph.goal}
    assert {parse(g)[1:] for g in STACK_GOAL} <= goal
    calls = trace.of_type("llm_call")
    assert [c["purpose"] for c in calls] == ["translate"] and len(client.calls) == 1
    assert '"towers"' in client.calls[0]["messages"][0]["content"]   # the reviewer's request
    search = trace.of_type("translate_search")[0]
    assert search["ordered"] >= 1 and search["checked"][0]["stage"] is None


def test_how_the_instruction_says_to_pass_an_object_on_is_kept():
    world = world_for("handover")
    bar = {"object": "red_bar", "on": "plate"}
    air = {"words": "在 H 区上方空中交给右臂", "object": "red_bar", "how": "in the air", "zone": "H"}
    table = {"words": "放到 H 区的桌面上", "object": "red_bar", "how": "on the table", "zone": "H"}
    for transfer, kind in ((air, "handover"), (table, "place")):
        text = TASKS["handover" if kind == "handover" else "relay"].instruction
        graph = TranslatePlanner(ScriptedClient([asked([bar], transfers=[transfer])]),
                                 dry_run=False).plan(text, world)
        if kind == "handover":
            assert any(n.type == "handover" and n.zone == "H" for n in graph.nodes)
        else:
            assert any(n.type == "skill" and n.skill == "place" and n.args["target"] == "H"
                       for n in graph.nodes)
            assert not any(n.type == "handover" for n in graph.nodes)


def test_routes_go_through_the_arms_the_instruction_names():
    from maroc.orchestrator.checks import SymbolicSim
    from maroc.orchestrator.translate import _end_xy, routes

    world = world_for("stack3")
    sim = SymbolicSim(world)
    end = _end_xy("big_block", {"big_block": "pad"}, sim)
    free = routes("big_block", end, sim, [])
    assert free and free[0].hops == () and len(free[0].arms) == 1   # one arm carries it
    for arm in "ABC":
        rule = {"kind": "arm", "words": "x", "arm": arm, "object": "big_block"}
        named = routes("big_block", end, sim, [rule])
        assert all(arm in r.arms for r in named)
    # The blocks are too short to hand over in the air, and the pad lies in S,
    # so nothing can be set down there: every route is one arm.
    assert all(not r.hops for r in free)


def test_a_b4_episode_runs_and_replans_after_a_slip():
    bar = asked([{"object": "red_bar", "on": "plate"}])
    r = run_episode("slip", 0, planner="translate", llm=ScriptedClient([bar]))
    assert r["success"] and r["replans"] == 1 and r["planner"] == "translate"
    assert r["llm_calls"] == 1     # the replan reuses what was written down


def test_nothing_written_down_that_moves_anything_is_a_planning_failure():
    r = run_episode("stack3", 0, planner="translate", llm=ScriptedClient([asked()]))
    assert r["status"] == "planning_failed"


def test_requirements_round_in_a_circle_fail_planning_at_once():
    # a swap written down as "the red cube on the green
    # one, the green one on the red one" sent build() round the chain for
    # ever; it is turned down when the targets are read.
    import pytest

    from maroc.orchestrator.planner import PlanningFailed
    from maroc.orchestrator.review import Cell
    from maroc.orchestrator.translate import targets

    cell = Cell(arms=["A", "B"], zones={"M"}, labels={"r": "red", "g": "green"},
                objects=["r", "g"])
    with pytest.raises(PlanningFailed, match="round in a circle"):
        targets([{"kind": "goal", "object": "r", "on": "g"},
                 {"kind": "goal", "object": "g", "on": "r"}], cell)
