"""B2: the arms agree on a plan by talking (maroc/orchestrator/dialogue.py)."""

import pytest

from maroc.eval.episode import run_episode
from maroc.eval.tasks import TASKS
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.dialogue import DialoguePlanner, describe_for
from maroc.orchestrator.plan import graph_to_plan
from maroc.orchestrator.planner import PlanningFailed
from maroc.trace import Trace
from tests.test_orchestrator import world_for


def turn(ready: bool, say: str = "I take my block to the pad.") -> dict:
    return {"message": say, "ready": ready}


def test_an_arm_sees_where_everything_is_but_only_its_own_reach():
    text = describe_for(world_for("relay3"), "B")
    assert "- B (you): base at" in text and "you can reach" in text
    assert "reachable by" not in text and "it can reach" not in text
    assert "you can reach it." in text and "you cannot reach it." in text
    others = [line for line in text.splitlines() if line.startswith(("- A:", "- C:"))]
    assert len(others) == 2 and not any("reach" in line for line in others)


def test_the_arms_talk_then_one_writes_and_a_rejection_goes_back_to_all():
    world = world_for("stack3")
    good = graph_to_plan(TASKS["stack3"].oracle(world))
    client = ScriptedClient([turn(True)] * 3 + ["not a plan"] + [turn(True)] * 3 + [good])
    trace = Trace()
    graph = DialoguePlanner(client, trace=trace, dry_run=False).plan("stack them", world)
    assert len(graph.nodes) == len(good["steps"]) and len(client.calls) == 8
    said = [(e["arm"], e["attempt"]) for e in trace.of_type("dialogue")]
    assert said == [("A", 0), ("B", 0), ("C", 0), ("A", 1), ("B", 1), ("C", 1)]
    # Everyone hears the checker; the writer writes from the whole discussion.
    assert "checker: the plan arm A wrote was rejected at the format check" in \
        client.calls[4]["messages"][0]["content"]
    assert client.calls[7]["schema"]["required"] == ["reasoning", "goal", "steps"]
    assert "B: I take my block to the pad." in client.calls[7]["messages"][0]["content"]
    assert [e["stage"] for e in trace.of_type("plan_rejected")] == ["format"]


def test_a_second_round_when_not_everyone_agrees_and_giving_up():
    world = world_for("stack3")
    client = ScriptedClient([turn(False), turn(True), turn(True)] + [turn(True)] * 3
                            + ["no"] + [turn(True)] * 3 + ["no"])
    with pytest.raises(PlanningFailed, match="2 written plans"):
        DialoguePlanner(client, max_repairs=1, dry_run=False).plan("stack them", world)
    assert len(client.calls) == 3 + 3 + 1 + 3 + 1


def test_a_dialogue_episode_runs_like_any_other():
    world = world_for("stack3")
    good = graph_to_plan(TASKS["stack3"].oracle(world))
    r = run_episode("stack3", 0, planner="dialogue",
                    llm=ScriptedClient([turn(True)] * 3 + [good]))
    assert r["success"] and r["llm_calls"] == 4 and r["planner"] == "dialogue"
