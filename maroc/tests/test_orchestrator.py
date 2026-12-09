import pytest

from maroc.eval.episode import run_episode
from maroc.eval.run import summarise
from maroc.eval.tasks import GOAL, TASKS
from maroc.llm import LLMTruncated
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.oracle import solve
from maroc.orchestrator.plan import (
    PLAN_SCHEMA,
    PlanFormatError,
    graph_to_plan,
    plan_to_graph,
)
from maroc.orchestrator.planner import LLMPlanner, PlanningFailed
from maroc.orchestrator.prompt import (
    describe_world,
    plan_request,
    replan_request,
)
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene
from maroc.trace import Trace


def world_for(task: str, seed: int = 0) -> World:
    scene = build_scene(TASKS[task].layout(seed))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach)


def step(sid: str, **kw) -> dict:
    s = {"id": sid, "type": "skill", "arm": None, "skill": None, "obj": None, "target": None,
         "giver": None, "taker": None, "zone": None, "after": [], "pre": [], "post": []}
    s.update(kw)
    return s


def plan(*steps, goal=GOAL) -> dict:
    return {"reasoning": "test", "goal": list(goal), "steps": list(steps)}


RELAY = plan(step("s1", arm="A", skill="pick", obj="red_bar"),
             step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"]),
             step("s3", arm="B", skill="pick", obj="red_bar", after=["s2"]),
             step("s4", arm="B", skill="place", obj="red_bar", target="plate", after=["s3"]))

HANDOVER = plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                step("s2", type="handover", giver="A", taker="B", obj="red_bar", zone="H",
                     after=["s1"]),
                step("s3", arm="B", skill="place", obj="red_bar", target="plate", after=["s2"]),
                step("s4", arm="A", skill="home", after=["s2"]))


def test_plan_schema_matches_the_flat_format():
    fields = set(PLAN_SCHEMA["properties"]["steps"]["items"]["required"])
    assert fields == set(RELAY["steps"][0])


def test_oracle_plan_round_trips_through_the_llm_format():
    graph = solve(world_for("handover"), "red_bar", "plate", "H")
    again = plan_to_graph(graph_to_plan(graph))
    assert again.to_dict() == graph.to_dict()


def test_plan_format_errors_are_explained():
    with pytest.raises(PlanFormatError, match="repeated: s1"):
        plan_to_graph(plan(step("s1", arm="A", skill="home"), step("s1", arm="B", skill="home")))
    with pytest.raises(PlanFormatError, match="'s9', which is not a step"):
        plan_to_graph(plan(step("s1", arm="A", skill="home", after=["s9"])))
    with pytest.raises(PlanFormatError, match="type must be"):
        plan_to_graph(plan(step("s1", type="teleport")))
    with pytest.raises(PlanFormatError, match="no steps"):
        plan_to_graph(plan())
    # A replan may depend on steps that already finished; those edges are dropped.
    g = plan_to_graph(plan(step("s1", arm="A", skill="home", after=["n2"])), "r1_",
                      completed=frozenset({"n2"}))
    assert [n.id for n in g.nodes] == ["r1_s1"] and g.predecessors("r1_s1") == []


@pytest.mark.parametrize("task,draft,stage,needle", [
    ("handover", RELAY, None, None),
    ("handover", HANDOVER, None, None),
    ("handover", plan(step("s1", arm="A", skill="teleport", obj="red_bar")), "structure", "teleport"),
    # Predicate arguments must name things of the right kind (qwen3.5:4b wrote
    # reachable(A,home) for a home step, which used to crash the dry run).
    ("handover", plan(step("s1", arm="A", skill="home", pre=["reachable(A, home)"])),
     "structure", "'home' is not an object, fixture or zone"),
    ("handover", plan(step("s1", arm="A", skill="home", post=["at_pose(A,plate)"])),
     "structure", "'plate' is not a pose (the only pose is home)"),
    ("handover", plan(step("s1", arm="A", skill="home"), goal=["on(red_bar,H)"]),
     "structure", ("'H' is not a fixture or an object ('H' is a zone; predicates that take one: "
                   "in_zone(obj,zone), zone_free(zone))")),
    ("handover", plan(step("s1", arm="B", skill="pick", obj="red_bar"),
                      step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"])),
     "symbolic", "B cannot reach red_bar"),
    ("handover", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                      step("s2", arm="A", skill="place", obj="red_bar", target="plate", after=["s1"])),
     "symbolic", "A cannot reach plate"),
    ("blocked", RELAY, "symbolic", "occupied by block"),
    # Copying the relay example into a handover: say which step set it down.
    ("handover", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                      step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"]),
                      step("s3", type="handover", obj="red_bar", giver="A", taker="B", zone="H",
                           after=["s2"])),
     "symbolic", "handover needs A to hold red_bar, but then it is in zone H (after step s2)"),
    ("handover", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                      step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"])),
     "symbolic", "B cannot place red_bar: it is not holding it; red_bar is held by A (after step s1)"),
    ("handover", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                      step("s2", arm="A", skill="home")), "ordering", "both use arm A"),
    ("handover", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                      step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"])),
     "goal", "on(red_bar,plate)"),
    # A zone's table takes one object at a time: the bar must be taken out of
    # H before the block is set down there.
    ("distractor", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                        step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"]),
                        step("s3", arm="A", skill="pick", obj="blue_block", after=["s2"]),
                        step("s4", arm="A", skill="place", obj="blue_block", target="H",
                             after=["s3"])),
     "symbolic", "step s4: zone H still has red_bar on its table (in zone H (after step s2)); "
                 "it takes one object at a time, so take red_bar out first"),
    ("distractor", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                        step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"]),
                        step("s3", arm="B", skill="pick", obj="red_bar", after=["s2"]),
                        step("s4", arm="A", skill="pick", obj="blue_block", after=["s2"]),
                        step("s5", arm="A", skill="place", obj="blue_block", target="H",
                             after=["s4"]),
                        step("s6", arm="B", skill="place", obj="red_bar", target="plate",
                             after=["s3"])),
     "ordering", "s5 must come after the step that takes red_bar out of zone H"),
    ("distractor", plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                        step("s2", arm="A", skill="place", obj="red_bar", target="H", after=["s1"]),
                        step("s3", arm="B", skill="pick", obj="red_bar", after=["s2"]),
                        step("s4", arm="A", skill="pick", obj="blue_block", after=["s2"]),
                        step("s5", arm="A", skill="place", obj="blue_block", target="H",
                             after=["s3", "s4"]),
                        step("s6", arm="B", skill="place", obj="red_bar", target="plate",
                             after=["s3"])),
     None, None),
])
def test_checker_stages(task, draft, stage, needle):
    report = check_plan(plan_to_graph(draft), world_for(task), run_dry=False)
    if stage is None:
        assert report.ok, report.errors
    else:
        assert not report.ok and report.stage == stage
        assert any(needle in e for e in report.errors), report.errors


def test_prompt_describes_reach_and_blocked_zone():
    text = describe_world(world_for("blocked"))
    assert "red_bar: red bar" in text and "reachable by A." in text
    assert "plate: blue plate, 12 cm across" in text and "reachable by B." in text
    assert "table area occupied by block" in text
    req = plan_request("把红色长条放到蓝色盘子上。", world_for("blocked"))
    assert "Instruction: 把红色长条放到蓝色盘子上。" in req and '"type": "handover"' in req


def test_llm_planner_repairs_rejected_drafts():
    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
               step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"]))
    client = ScriptedClient(["I think B should do it.", bad, HANDOVER])
    trace = Trace()
    graph = LLMPlanner(client, dry_run=False, trace=trace).plan("put it on the plate",
                                                                  world_for("handover"))
    assert [n.id for n in graph.nodes] == ["s1", "s2", "s3", "s4"]
    assert [e["stage"] for e in trace.of_type("plan_rejected")] == ["format", "symbolic"]
    assert all(c["schema"] is PLAN_SCHEMA for c in client.calls)
    # Each repair round sees the earlier drafts and why they were rejected.
    last = client.calls[-1]["messages"]
    assert len(last) == 5 and "rejected at the symbolic check" in last[-1]["content"]
    assert "B cannot reach red_bar" in last[-1]["content"]


def test_a_draft_sent_again_is_called_a_repeat():
    """qwen3.5:4b at temperature 0 resent a rejected plan word for word on
    blocked seeds 12 and 19 (l3-v4) and ran out of attempts."""
    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
               step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"]))
    client = ScriptedClient([bad, bad, HANDOVER])
    trace = Trace()
    LLMPlanner(client, dry_run=False, trace=trace).plan("put it on the plate", world_for("handover"))
    assert [e["repeated"] for e in trace.of_type("plan_rejected")] == [False, True]
    first, second = (c["messages"][-1]["content"] for c in client.calls[1:])
    assert "same plan as one you already sent" not in first
    assert second.startswith("This is the same plan as one you already sent")
    assert "B cannot reach red_bar" in second


def test_a_truncated_draft_is_rejected_and_the_model_asked_again():
    client = ScriptedClient([LLMTruncated("reply truncated at max_tokens", 12000, 95.0), HANDOVER])
    trace = Trace()
    graph = LLMPlanner(client, dry_run=False, trace=trace, max_tokens=12000).plan(
        "put it on the plate", world_for("handover"))
    assert [n.id for n in graph.nodes] == ["s1", "s2", "s3", "s4"]
    assert [c["max_tokens"] for c in client.calls] == [12000, 12000]
    cut = trace.of_type("llm_call")[0]
    assert cut["ok"] is False and cut["truncated"] and cut["output_tokens"] == 12000
    assert [e["stage"] for e in trace.of_type("plan_rejected")] == ["truncated"]
    # The retry sees the original request and a note to think more briefly.
    last = client.calls[-1]["messages"]
    assert [m["role"] for m in last] == ["user", "user"]
    assert "cut off at the output limit (12000 tokens" in last[-1]["content"]


def test_llm_planner_gives_up_and_the_episode_reports_it():
    with pytest.raises(PlanningFailed, match="2 attempts"):
        LLMPlanner(ScriptedClient(["no", "still no"]), max_repairs=1, dry_run=False).plan(
            "x", world_for("handover"))
    r = run_episode("handover", 0, planner="llm", llm=ScriptedClient(["no"] * 4), max_repairs=3)
    assert r["status"] == "planning_failed" and r["llm_calls"] == 4 and r["plans_rejected"] == 4
    assert summarise([r])["statuses"] == {"planning_failed": 1}


def test_a_crashing_episode_still_saves_its_trace(tmp_path, monkeypatch):
    import maroc.orchestrator.planner as planner_mod
    from maroc.trace import load

    def boom(*args, **kwargs):
        raise RuntimeError("checker bug")

    monkeypatch.setattr(planner_mod, "check_plan", boom)
    with pytest.raises(RuntimeError, match="checker bug"):
        run_episode("handover", 0, planner="llm", llm=ScriptedClient([HANDOVER]),
                    out_dir=tmp_path)
    _, events, _, result = load(tmp_path)
    assert result["status"] == "error" and result["llm_calls"] == 1
    assert [e["type"] for e in events] == ["llm_call", "episode_error"]
    assert '"handover"' in events[0]["reply"] and "checker bug" in events[1]["traceback"]


def test_replan_request_reports_the_failure_and_progress():
    text = replan_request("put it on the plate", world_for("handover"),
                          ["n1: A pick(red_bar)"],
                          {"node": "n2", "arm": "A", "result": "FAIL_DROPPED", "detail": "slipped"})
    assert "- n1: A pick(red_bar)" in text and "step n2 (arm A) ended with FAIL_DROPPED" in text


def test_llm_planner_replans_after_a_slip():
    """End to end with a scripted LLM: the relay plan passes the checker
    (including the dry run), the injected slip drops the bar over H, and the
    replan, which lists a finished step under "after", completes the task."""
    replan = plan(step("a", arm="A", skill="home", after=["s1"]),
                  step("b", arm="B", skill="pick", obj="red_bar"),
                  step("c", arm="B", skill="place", obj="red_bar", target="plate", after=["b"]))
    client = ScriptedClient([RELAY, replan])
    r = run_episode("slip", 0, planner="llm", llm=client)
    assert r["success"], r
    assert r["replans"] == 1 and r["llm_calls"] == 2 and r["plans_rejected"] == 0
    request = client.calls[1]["messages"][0]["content"]
    assert "- s1: A pick(red_bar)" in request
    assert "step s2 (arm A) ended with FAIL_DROPPED" in request
    assert "inside zone H; reachable by A, B" in request
    assert {"r1_a", "r1_b", "r1_c"} <= set(r["node_state"])


def test_replan_feedback_says_who_is_in_the_way_and_which_pre_never_held():
    """Two replans qwen3.5:4b wrote after the slip in an air handover: B
    picks while A, left hovering over H, only goes home afterwards (B waits
    for A forever); then A's home step requires at_pose(A,home) (it never
    starts). The world description and the dry-run errors must say enough
    to fix both."""
    waits_for_a = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
                       step("s2", arm="B", skill="place", obj="red_bar", target="plate",
                            after=["s1"]),
                       step("s3", arm="A", skill="home", after=["s2"]))
    own_pre = plan(step("s1", arm="A", skill="home", pre=["at_pose(A,home)"]),
                   step("s2", arm="B", skill="pick", obj="red_bar", after=["s1"]),
                   step("s3", arm="B", skill="place", obj="red_bar", target="plate", after=["s2"]))
    fixed = plan(step("s1", arm="A", skill="home"),
                 step("s2", arm="B", skill="pick", obj="red_bar", after=["s1"]),
                 step("s3", arm="B", skill="place", obj="red_bar", target="plate", after=["s2"]))
    client = ScriptedClient([HANDOVER, waits_for_a, own_pre, fixed])
    r = run_episode("slip", 2, planner="llm", llm=client)
    assert r["success"] and r["replans"] == 1 and r["plans_rejected"] == 2, r
    request = client.calls[1]["messages"][0]["content"]
    assert "A: base at" in request and "not at home: its gripper is at" in request
    assert "above the table, over zone H." in request
    blocked, stuck = (c["messages"][-1]["content"] for c in client.calls[2:])
    assert blocked.count("for A to get out of the way of every grasp") == 1
    assert ("A never moved out of the way of step r1_s1, because A's next step r1_s3 comes "
            "after r1_s1 (through 'after'): each waited for the other") in blocked
    assert "step r1_s1 never started because its pre 'at_pose(A,home)' never held" in stuck
    assert "('at_pose(A,home)' is what step r1_s1 itself makes true)" in stuck


def test_replan_feedback_says_when_the_arm_in_the_way_has_no_step_left():
    """qwen3.5:4b (l3-v5) replanned the slip with B alone and no step for A,
    which stays hovering over H in B's way."""
    no_step_for_a = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
                         step("s2", arm="B", skill="place", obj="red_bar", target="plate",
                              after=["s1"]))
    fixed = plan(step("s1", arm="A", skill="home"),
                 step("s2", arm="B", skill="pick", obj="red_bar", after=["s1"]),
                 step("s3", arm="B", skill="place", obj="red_bar", target="plate", after=["s2"]))
    client = ScriptedClient([HANDOVER, no_step_for_a, fixed])
    r = run_episode("slip", 2, planner="llm", llm=client)
    assert r["success"] and r["plans_rejected"] == 1, r
    feedback = client.calls[2]["messages"][-1]["content"]
    assert ("A has no step left in the plan, so it stays where it is, in the way of step r1_s1"
            in feedback)


def test_dry_run_reports_a_post_that_does_not_hold():
    """qwen3.5:4b (no thinking) gave the handover the post at_pose(A,home),
    but the giver is still over the zone when the handover ends. Every skill
    succeeds, so the error must come from the escalation, not a skill."""
    draft = plan(*[dict(s, post=["holding(B,red_bar)", "at_pose(A,home)"]) if s["id"] == "s2" else s
                   for s in HANDOVER["steps"]])
    report = check_plan(plan_to_graph(draft), world_for("blocked", 3))
    assert not report.ok and report.stage == "dry_run"
    expected = ("dry run: step s2 (B) failed with FAIL_PLACE: every skill succeeded, but "
                "afterwards its post 'at_pose(A,home)' did not hold")
    assert report.errors == [expected]


def test_a_replan_that_picks_the_dropped_bar_again_and_hands_it_over():
    """qwen3.5:4b's replan after the slip: A picks the bar up from H and
    hands it over again. The new grip leaves the bar hanging lower, so the
    giver's fixed 4 cm lift after letting go was out of reach (FAIL_IK in
    the dry run although every grasp was marked feasible), and the bar
    turned in A's jaws on the way to the hold pose, pointing B's pull-out
    into B's own shoulder."""
    again = plan(step("s1", arm="A", skill="pick", obj="red_bar"),
                 step("s2", type="handover", obj="red_bar", giver="A", taker="B", zone="H",
                      after=["s1"]),
                 step("s3", arm="B", skill="place", obj="red_bar", target="plate", after=["s2"]),
                 step("s4", arm="A", skill="home", after=["s2"]),
                 step("s5", arm="B", skill="home", after=["s3"]))
    r = run_episode("slip", 2, planner="llm", llm=ScriptedClient([HANDOVER, again]),
                    max_repairs=0, max_replans=1)
    assert r["success"] and r["replans"] == 1 and r["plans_rejected"] == 0, r


def test_a_handover_no_grasp_can_finish_is_explained(monkeypatch):
    """If the giver could not lift clear after letting go at the hold pose,
    no grasp may be offered for the pick before it, and the planner is told
    why instead of seeing an IK failure halfway through the handover."""
    monkeypatch.setattr("maroc.skills.library.GIVE_LIFTS", (0.3,))
    report = check_plan(plan_to_graph(HANDOVER), world_for("handover"))
    assert not report.ok and report.stage == "dry_run"
    expected = ("dry run: step s1 (A) failed with ABORTED: A cannot pick up red_bar to hand it "
                "to B over H in any way (grasp_n, grasp_p_flip: A could hold it out over H for B, "
                "but that hold pose is at the top of A's reach and after letting go A could not "
                "lift clear of it)")
    assert report.errors == [expected]


def test_repairs_can_be_sampled_at_a_temperature_with_a_fixed_seed():
    """The first draft keeps the client's settings; repairs get the repair
    temperature and a seed fixed by the request, so a run repeats."""
    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
               step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"]))
    runs = []
    for _ in range(2):
        client = ScriptedClient([bad, HANDOVER])
        LLMPlanner(client, dry_run=False, repair_temperature=0.7).plan("put it on the plate",
                                                                        world_for("handover"))
        runs.append([(c["temperature"], c["seed"]) for c in client.calls])
    assert runs[0][0] == (None, None) and runs[0][1][0] == 0.7 and runs[0][1][1] is not None
    assert runs[0] == runs[1]


def test_fresh_drafts_come_only_after_the_repairs_run_out():
    """Fresh drafts see the request alone, at the sample temperature with a
    seed per sample; a plan the repairs accept is never resampled."""
    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
               step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"]))
    world = world_for("handover")
    trace = Trace()
    client = ScriptedClient([bad, bad, bad, HANDOVER])
    graph = LLMPlanner(client, max_repairs=1, dry_run=False, trace=trace,
                       samples=3, sample_temperature=0.9).plan("put it on the plate", world)
    assert {n.id for n in graph.nodes} == {"s1", "s2", "s3", "s4"}
    first, repair, s1, s2 = client.calls
    assert len(first["messages"]) == 1 and len(repair["messages"]) == 3
    assert [len(c["messages"]) for c in (s1, s2)] == [1, 1]
    assert s1["messages"] == first["messages"]
    assert (s1["temperature"], s2["temperature"]) == (0.9, 0.9)
    assert None not in (s1["seed"], s2["seed"]) and s1["seed"] != s2["seed"]
    accepted = trace.of_type("plan_accepted")
    assert [(e["attempt"], e["sample"]) for e in accepted] == [(3, 2)]
    assert [e.get("sample") for e in trace.of_type("plan_rejected")] == [None, None, 1]
    assert trace.of_type("plan_rejected")[2]["repeated"]   # sample 1 resent a rejected draft

    client = ScriptedClient([bad, HANDOVER])
    LLMPlanner(client, dry_run=False, samples=3).plan("put it on the plate", world)
    assert len(client.calls) == 2 and client.calls[1]["temperature"] is None


def test_planning_fails_once_repairs_and_fresh_drafts_are_spent():
    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"))
    client = ScriptedClient([bad] * 5)
    with pytest.raises(PlanningFailed, match="after 4 attempts"):
        LLMPlanner(client, max_repairs=1, dry_run=False, samples=2).plan(
            "put it on the plate", world_for("handover"))
    assert len(client.calls) == 4
    seeds = [c["seed"] for c in client.calls[2:]]
    again = ScriptedClient([bad] * 5)
    with pytest.raises(PlanningFailed):
        LLMPlanner(again, max_repairs=1, dry_run=False, samples=2).plan(
            "put it on the plate", world_for("handover"))
    assert [c["seed"] for c in again.calls[2:]] == seeds


def test_plans_are_described_to_the_reviewer_step_by_step():
    from maroc.orchestrator.review import describe_plan

    assert describe_plan(plan_to_graph(HANDOVER), {"H"}).splitlines() == [
        "- s1: A picks up red_bar.",
        "- s2 (after s1): A hands red_bar to B in the air over zone H.",
        "- s3 (after s2): B puts red_bar on plate.",
        "- s4 (after s2): A returns to its home pose."]
    assert "A puts red_bar down on the table inside zone H" in describe_plan(
        plan_to_graph(RELAY), {"H"})


# What the relay instruction asks for, as the model writes it down (review-v6).
RELAY_EN = TASKS["relay"].instruction_en
RELAY_ASKED = {
    "goal": [{"object": "red bar (red_bar)", "on": "blue plate (plate)"}],
    "arms": [{"words": "the left arm", "arm": "A", "object": "red bar (red_bar)"}],
    "transfers": [{"words": "set the red bar down in zone H", "object": "red bar (red_bar)",
                   "how": "on the table", "zone": "H"}]}


def test_the_model_writes_down_the_instruction_and_code_checks_each_plan():
    from maroc.orchestrator.review import Cell, Reviewer

    cell = Cell.from_world(world_for("relay"))
    reviewer = Reviewer(ScriptedClient([RELAY_ASKED]))
    no = reviewer.review(RELAY_EN, plan_to_graph(HANDOVER), cell)
    assert no.follows is False and not no.cached
    assert no.problems() == [
        "the instruction asks for red_bar to be set down on the table in zone H and picked up "
        'there by another arm ("set the red bar down in zone H"); in this plan instead A hands '
        "it to B in the air over zone H (step s2)"]
    assert [r["kind"] for r in no.requirements] == ["goal", "arm", "transfer"]
    yes = reviewer.review(RELAY_EN, plan_to_graph(RELAY), cell)
    assert yes.follows is True and yes.problems() == []
    assert yes.cached and len(reviewer.client.calls) == 1   # one call per instruction
    call = reviewer.client.calls[0]
    request = call["messages"][0]["content"]
    assert request.startswith(f"Instruction: {RELAY_EN}") and "s1" not in request   # no plan
    assert "from left to right: A, B." in request and "plate is the blue plate" in request
    on = call["schema"]["properties"]["goal"]["items"]["properties"]["on"]["enum"]
    assert on == ["red bar (red_bar)", "blue plate (plate)", "zone H (H)"]


def test_the_goal_is_held_to_where_objects_are_after_the_last_step():
    from maroc.orchestrator.review import Cell, Reviewer

    cell = Cell.from_world(world_for("relay"))
    assert cell.start == {"red_bar": None}      # on the bare table
    asked = {"goal": [{"object": "red_bar", "on": "plate"}], "arms": [], "transfers": []}
    reviewer = Reviewer(ScriptedClient([asked, asked]))   # two cells: two requests
    pick = step("s1", arm="A", skill="pick", obj="red_bar")
    plans = {
        "short": plan(pick, step("s2", arm="A", skill="place", obj="red_bar", target="H",
                                 after=["s1"])),
        "held": plan(pick),
        "still": plan(step("s1", arm="A", skill="home")),
    }
    problems = {k: reviewer.review("put it on the plate", plan_to_graph(v), cell).problems()
                for k, v in plans.items()}
    start = "the instruction asks for red_bar to end up on plate; at the end of this plan "
    assert problems == {"short": [start + "it is left in zone H (step s2)"],
                        "held": [start + "A still holds it (step s1)"],
                        "still": [start + "no step moves it, so it stays on the table"]}
    # Where an object starts is not known (a recorded layout): a plan that
    # does not move it is not judged on it.
    blind = Cell.from_layout({"arms": [{"name": "A", "pos": [-0.2, 0, 0]}],
                              "zones": [{"name": "H"}], "objects": [{"name": "red_bar"}],
                              "fixtures": [{"name": "plate", "pos": [0.2, 0, 0]}]})
    assert reviewer.review("put it on the plate", plan_to_graph(plans["still"]), blind).follows


def test_a_stack_that_stands_on_the_pad_counts_as_on_the_pad():
    from maroc.orchestrator.review import Cell, Reviewer

    cell = Cell.from_world(world_for("stack3"))
    assert cell.in_zone == {"pad": "S"}

    def tower(*order):
        steps, below = [], "pad"
        for i, (arm, obj) in enumerate(order):
            steps += [step(f"p{i}", arm=arm, skill="pick", obj=obj),
                      step(f"q{i}", arm=arm, skill="place", obj=obj, target=below,
                           after=[f"p{i}"] + ([f"q{i - 1}"] if i else []))]
            below = obj
        return plan_to_graph(plan(*steps))

    right = tower(("C", "big_block"), ("A", "mid_block"), ("B", "small_block"))
    swapped = tower(("C", "big_block"), ("B", "small_block"), ("A", "mid_block"))
    loose = {"goal": [{"object": "small_block", "on": "pad"}, {"object": "big_block", "on": "S"},
                      {"object": "mid_block", "on": "big_block"}], "arms": [], "transfers": []}
    exact = {"goal": [{"object": "small_block", "on": "mid_block"}], "arms": [], "transfers": []}
    for reply, verdicts in ((loose, (True, True)), (exact, (True, False))):
        reviewer = Reviewer(ScriptedClient([reply]))
        got = tuple(reviewer.review("build a tower", g, cell).follows for g in (right, swapped))
        assert got == verdicts
    assert reviewer.review("build a tower", swapped, cell).problems() == [
        "the instruction asks for small_block to end up on mid_block; at the end of this plan "
        "it is left on big_block (step q1)"]


def _tower(*order, on="pad"):
    """A plan that stacks (arm, block) pairs from the bottom up on `on`."""
    steps, below = [], on
    for i, (arm, obj) in enumerate(order):
        steps += [step(f"p{i}", arm=arm, skill="pick", obj=obj),
                  step(f"q{i}", arm=arm, skill="place", obj=obj, target=below,
                       after=[f"p{i}"] + ([f"q{i - 1}"] if i else []))]
        below = obj
    return plan_to_graph(plan(*steps))


STACK_WORDS = "最大的橙色积木在最下面，中号的绿色积木放在它上面，最小的紫色积木放在最上面"


def test_a_stack_asked_in_order_is_held_to_that_order():
    """review-v7: the order of a tower is written down as its own requirement
    and checked block by block; "the small block on the pad" alone lets a
    tower with the top two swapped through."""
    from maroc.orchestrator.review import Cell, Reviewer

    cell = Cell.from_world(world_for("stack3"))
    zh = TASKS["stack3"].instruction
    plans = {"right": _tower(("C", "big_block"), ("A", "mid_block"), ("B", "small_block")),
             "swapped": _tower(("C", "big_block"), ("B", "small_block"), ("A", "mid_block")),
             "upside down": _tower(("B", "small_block"), ("A", "mid_block"), ("C", "big_block")),
             "short": _tower(("C", "big_block"), ("A", "mid_block")),
             "in the zone": _tower(("C", "big_block"), ("A", "mid_block"), ("B", "small_block"),
                                   on="S")}
    blocks = ["large orange block (big_block)", "medium green block (mid_block)",
              "small purple block (small_block)"]
    pad = "grey square pad (pad)"
    # As the model may write stack3 down: the small block "on the pad", and
    # the tower in its own entry.
    asked = {"goal": [{"object": blocks[2], "on": pad}], "arms": [], "transfers": [],
             "towers": [{"words": STACK_WORDS, "on": pad, "bottom_to_top": blocks}]}
    reviewer = Reviewer(ScriptedClient([asked]))
    got = {k: reviewer.review(zh, g, cell) for k, g in plans.items()}
    assert {k: v.follows for k, v in got.items()} == {
        "right": True, "swapped": False, "upside down": False, "short": False,
        "in the zone": False}
    assert [r["kind"] for r in got["right"].requirements] == ["goal", "tower"]
    assert got["swapped"].problems() == [
        f"the instruction asks for a stack on pad of, from the bottom up, big_block, mid_block, "
        f'small_block ("{STACK_WORDS}"); at the end of this plan mid_block is left on '
        f"small_block (step q2); small_block is left on big_block (step q1)"]
    assert got["short"].problems()[-1].endswith(
        "at the end of this plan no step moves small_block, so small_block stays on the table")
    request = reviewer.client.calls[0]
    # A stack in a zone stands there on the table or on a fixture in it.
    in_zone = {**asked, "goal": [], "towers": [{**asked["towers"][0], "on": "zone S (S)"}]}
    reviewer = Reviewer(ScriptedClient([in_zone]))
    assert {k: reviewer.review(zh, g, cell).follows for k, g in plans.items()} == {
        "right": True, "swapped": False, "upside down": False, "short": False,
        "in the zone": True}
    assert '"towers"' in request["messages"][0]["content"]
    assert request["schema"]["properties"]["towers"]["items"]["properties"]["bottom_to_top"][
        "items"]["enum"] == blocks


def test_a_stack_the_words_do_not_support_is_dropped():
    from maroc.orchestrator.review import Cell, ground, read_reply

    cell = Cell.from_world(world_for("stack3"))
    zh = TASKS["stack3"].instruction
    order = ["big_block", "mid_block", "small_block"]

    def towers(*entries):
        return {"goal": [], "arms": [], "transfers": [],
                "towers": [{"words": w, "on": on, "bottom_to_top": objs} for w, on, objs in entries]}

    kept, dropped = ground(towers((STACK_WORDS, "pad", order),
                                  ("把三块积木在灰色垫子上搭成一座塔", "pad", order[:1]),
                                  ("最大的积木在最下面", "pad", ["big_block", "big_block"]),
                                  ("放在最上面", "small_block", ["mid_block", "small_block"]),
                                  ("堆在一起", "pad", order),
                                  ("三台臂可以同时干活", "pad", order)), zh, cell)
    assert kept == [{"kind": "tower", "words": STACK_WORDS, "on": "pad", "objects": order}]
    assert [d["why"] for d in dropped] == [
        "not two or more objects of the cell on a place"] * 3 + [
        "the words are not in the instruction", "the words do not say how they stack"]
    # 垫子上 only says where the blocks go, not how they stack.
    swap = "把每块积木放到同颜色的垫子上。"
    kept, dropped = ground(towers(("放到同颜色的垫子上", "pad", order)), swap, cell)
    assert kept == [] and dropped[0]["why"] == "the words do not say how they stack"
    # An object in two stacks: neither is kept.
    kept, dropped = ground(towers((STACK_WORDS, "pad", order[:2]),
                                  ("最小的紫色积木放在最上面", "pad", order[1:])), zh, cell)
    assert kept == [] and {d["why"] for d in dropped} == {"an object in more than one stack"}
    # A review-v6 reply has no "towers": it is read as asking for none.
    kept, _ = read_reply('{"goal": [], "arms": [], "transfers": []}', zh, cell)
    assert kept == []


def test_what_the_quoted_words_do_not_support_is_dropped():
    from maroc.orchestrator.review import Cell, arms_named, ground

    cell = Cell.from_world(world_for("relay"))
    zh = TASKS["relay"].instruction
    reply = {"goal": [{"object": "red_bar", "on": "plate"}, {"object": "red_bar", "on": "red_bar"}],
             "arms": [{"words": "让左臂把红色长条", "arm": "A", "object": "red_bar"},
                      {"words": "放到蓝色盘子上", "arm": "B", "object": "red_bar"},
                      {"words": "让右臂拿起", "arm": "B", "object": "red_bar"},
                      {"words": "", "arm": "", "object": "red_bar"}],
             "transfers": [{"words": "放到 H 区的桌面上", "object": "red_bar", "how": "on the table",
                            "zone": "H"},
                           {"words": "从那里拿起它", "object": "red_bar", "how": "on the table",
                            "zone": ""},
                           {"words": "放到 H 区的桌面上", "object": "red_bar", "how": "in the air",
                            "zone": "H"},
                           {"words": "", "object": "red_bar", "how": "not said", "zone": ""}]}
    kept, dropped = ground(reply, zh, cell)
    assert kept == [{"kind": "goal", "object": "red_bar", "on": "plate"},
                    {"kind": "arm", "words": "让左臂把红色长条", "arm": "A", "object": "red_bar"},
                    {"kind": "transfer", "words": "放到 H 区的桌面上", "object": "red_bar",
                     "how": "on the table", "zone": "H"}]
    assert [d["why"] for d in dropped] == [
        "not an object and a place in the cell", "the words do not name B",
        "the words are not in the instruction", "the words do not say on the table",
        "the words do not say in the air"]
    two = {"goal": [{"object": "red_bar", "on": "H"}, {"object": "red_bar", "on": "plate"}],
           "arms": [], "transfers": []}
    kept, dropped = ground(two, zh, cell)
    assert kept == [] and dropped[0]["why"] == "more than one place to end up"
    # A zone the quoted words do not name is not required.
    kept, _ = ground({"goal": [], "arms": [], "transfers": [
        {"words": "在空中交给右臂", "object": "red_bar", "how": "in the air", "zone": "H"}]},
        "左臂拿起红色长条，在空中交给右臂。", cell)
    assert kept[0]["zone"] == ""
    three = ["A", "B", "C"]
    assert arms_named("让左臂拿起", three) == {"A"} and arms_named("arm B", ["A", "B"]) == {"B"}
    assert arms_named("the middle arm", three) == {"B"} and arms_named("中间的臂", three) == {"B"}
    assert arms_named("在 H 区上方空中交给右臂", three) == {"C"}   # 空中 is not 中间
    assert arms_named("最右边的蓝色盘子", three) == set()           # names no arm


def test_the_reviewer_gives_no_verdict_on_a_reply_it_cannot_read():
    from maroc.orchestrator.review import Cell, Reviewer

    empty = {"goal": [], "arms": [], "transfers": []}
    replies = ["not json", {"goal": []}, {**empty, "goal": "plate"},
               {**empty, "goal": [{"object": "red_bar"}]},
               LLMTruncated("cut off", output_tokens=1000), empty]
    reviewer = Reviewer(ScriptedClient(replies))
    cell = Cell.from_world(world_for("handover"))
    graph = plan_to_graph(HANDOVER)
    verdicts = [reviewer.review("put it on the plate", graph, cell) for _ in replies]
    assert [v.follows for v in verdicts] == [None, None, None, None, None, True]
    assert all(v.error for v in verdicts[:5]) and len(reviewer.client.calls) == 6
    again = reviewer.review("put it on the plate", graph, cell)
    assert again.follows and again.cached and len(reviewer.client.calls) == 6


def test_a_plan_the_reviewer_turns_down_is_repaired_and_replans_are_not_reviewed():
    from maroc.orchestrator.review import Reviewer

    client = ScriptedClient([HANDOVER, RELAY_ASKED, RELAY])
    trace = Trace()
    planner = LLMPlanner(client, dry_run=False, trace=trace, reviewer=Reviewer(client))
    graph = planner.plan(RELAY_EN, world_for("relay"))
    assert any(n.skill == "place" and n.args["target"] == "H" for n in graph.nodes)
    repair = client.calls[2]["messages"][-1]["content"]
    assert "rejected at the instruction check" in repair
    assert "in this plan instead A hands it to B in the air over zone H (step s2)" in repair
    reviews = trace.of_type("plan_review")
    assert [(e["follows"], e["cached"]) for e in reviews] == [(False, False), (True, True)]
    assert reviews[0]["problems"] and reviews[1]["problems"] == []
    assert [e["purpose"] for e in trace.of_type("llm_call")] == ["plan", "review", "plan"]
    assert planner.calls == 3

    client.replies = [HANDOVER]
    planner.replan(RELAY_EN, world_for("relay"), [], {"node": "s2", "arm": "A",
                                                      "result": "x", "detail": "y"})
    assert len(trace.of_type("plan_review")) == 2


def test_a_run_asks_the_reviewer_once_per_instruction():
    """Every plan for one instruction is checked against the same written-down
    requirements: one call for the run, not counted again in later episodes."""
    from maroc.orchestrator.review import Reviewer

    reviewer = Reviewer(ScriptedClient([{"goal": [{"object": "red_bar", "on": "plate"}],
                                         "arms": [], "transfers": []}]))
    planner_client_ = ScriptedClient([HANDOVER, RELAY])
    trace = Trace()
    for _ in range(2):   # two episodes of one run share the reviewer
        planner = LLMPlanner(planner_client_, dry_run=False, trace=trace, reviewer=reviewer)
        planner.plan("put it on the plate", world_for("handover"))
    assert [e["cached"] for e in trace.of_type("plan_review")] == [False, True]
    assert [e["purpose"] for e in trace.of_type("llm_call")] == ["plan", "review", "plan"]
    assert len(reviewer.client.calls) == 1


def test_without_checks_a_plan_runs_as_written():
    """The ablation --no-checks: a draft the checks turn down is run as it
    is, with the zone leases the code adds; only a draft the executor
    cannot run at all is turned down."""
    out_of_reach = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
                        step("s2", arm="B", skill="place", obj="red_bar", target="plate",
                             after=["s1"]))
    world = world_for("handover")
    assert not check_plan(plan_to_graph(out_of_reach), world, run_dry=False).ok
    trace = Trace()
    graph = LLMPlanner(ScriptedClient([out_of_reach]), trace=trace, checks=False,
                       max_repairs=0).plan("put it on the plate", world)
    assert [n.id for n in graph.nodes] == ["s1", "s2"] and trace.of_type("plan_accepted")
    relay = LLMPlanner(ScriptedClient([RELAY]), checks=False, max_repairs=0).plan(
        "put it on the plate", world_for("relay"))
    assert "zone:H" in relay.node("s2").resources
    unknown_arm = plan(step("s1", arm="Z", skill="pick", obj="red_bar"))
    with pytest.raises(PlanningFailed, match="1 attempts"):
        LLMPlanner(ScriptedClient([unknown_arm]), checks=False, max_repairs=0).plan(
            "put it on the plate", world)
    r = run_episode("handover", 0, planner="llm", llm=ScriptedClient([out_of_reach]),
                    max_repairs=0, max_replans=0, planner_opts={"checks": False})
    assert not r["success"] and r["status"] != "error" and r["llm_calls"] == 1


def test_a_review_that_writes_nothing_down_is_asked_once_more():
    """review-v12: one reply per instruction serves the whole
    run, so one that sends nothing anywhere (swap3: "goal": [], the blocks
    put under "arms" with no arm) is asked again, saying that every
    instruction asks for objects to be moved; its reply is taken if it
    writes something down."""
    from maroc.orchestrator.review import AGAIN, REVIEW_VERSION, Reviewer

    assert int(REVIEW_VERSION.split("-v")[1]) >= 12          # asked again since review-v12
    nothing = {"goal": [], "arms": [{"words": "put it", "arm": "", "object": "red_bar"}],
               "transfers": []}
    goal = {"goal": [{"object": "red_bar", "on": "plate"}], "arms": [], "transfers": []}
    stay = plan(step("s1", arm="A", skill="home"), goal=["gripper_empty(A)"])   # bar stays
    reviewer = Reviewer(ScriptedClient([nothing, goal]))
    client = ScriptedClient([stay, HANDOVER])
    trace = Trace()
    LLMPlanner(client, dry_run=False, trace=trace, reviewer=reviewer).plan(
        "put it on the plate", world_for("handover"))
    asked = [c["messages"][0]["content"] for c in reviewer.client.calls]
    assert len(asked) == 2 and AGAIN not in asked[0] and AGAIN in asked[1]
    first = trace.of_type("plan_review")[0]
    assert first["follows"] is False and first["asked_again"] is True
    assert [r["kind"] for r in first["requirements"]] == ["goal"]
    calls = [e for e in trace.of_type("llm_call") if e["purpose"] == "review"]
    assert [e.get("again", False) for e in calls] == [False, True]
    # The next draft is reviewed against the same two replies, asked no more.
    second = trace.of_type("plan_review")[1]
    assert second["follows"] is True and second["cached"] and len(reviewer.client.calls) == 2


def test_a_review_that_writes_something_down_is_not_asked_again():
    from maroc.orchestrator.review import Reviewer

    reviewer = Reviewer(ScriptedClient([RELAY_ASKED]))
    trace = Trace()
    LLMPlanner(ScriptedClient([RELAY]), dry_run=False, trace=trace, reviewer=reviewer).plan(
        RELAY_EN, world_for("relay"))
    assert len(reviewer.client.calls) == 1
    assert "asked_again" not in trace.of_type("plan_review")[0]


def test_a_repair_that_goes_back_is_set_aside_and_the_furthest_draft_revised(monkeypatch):
    """l3-v26 (off by default): draft 1 goes
    back from the goal check (draft 0) to the structure check; draft 2 is
    asked from draft 0's conversation, with draft 1 said to have been set
    aside."""
    import maroc.orchestrator.planner as P
    from maroc.orchestrator.prompt import set_aside_message

    assert P.BACK_TO_FURTHEST is False
    monkeypatch.setattr(P, "BACK_TO_FURTHEST", True)

    wrong_goal = plan(*HANDOVER["steps"], goal=["holding(B,red_bar)"])
    unknown_arm = plan(step("s1", arm="Z", skill="pick", obj="red_bar"))
    client = ScriptedClient([wrong_goal, unknown_arm, HANDOVER])
    trace = Trace()
    graph = LLMPlanner(client, dry_run=False, trace=trace).plan("put it on the plate",
                                                                world_for("handover"))
    assert graph is not None and len(client.calls) == 3
    first, third = client.calls[0]["messages"], client.calls[2]["messages"]
    assert len(third) == 3 and third[0] == first[0]
    assert third[1] == client.calls[1]["messages"][1]          # draft 0's reply
    told = third[2]["content"]
    assert told.startswith("The plan was rejected at the goal check:")
    assert told.endswith(set_aside_message("structure", [
        e for e in trace.of_type("plan_rejected")[1]["errors"]]))
    assert "unknown arm 'Z'" in told
    aside = trace.of_type("set_aside")
    assert len(aside) == 1 and aside[0]["attempt"] == 1 and aside[0]["back_to"] == 0
    # A repair that gets as far or further carries on as before.
    client = ScriptedClient([unknown_arm, wrong_goal, HANDOVER])
    trace = Trace()
    LLMPlanner(client, dry_run=False, trace=trace).plan("put it on the plate",
                                                        world_for("handover"))
    assert len(client.calls[2]["messages"]) == 5 and not trace.of_type("set_aside")
