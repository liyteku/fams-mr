"""Three arms stacking blocks (stack3): layout, stacking predicates and skill,
the checker's blocks-world rules, and the parallel oracle against the serial
template."""

import json
import math

import mujoco
import numpy as np
import pytest

from maroc.eval.episode import run_episode
from maroc.eval.layouts import BLOCKS, stack3_layout
from maroc.eval.tasks import STACK_GOAL, TASKS, stack_assignment
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.plan import plan_to_graph
from maroc.perception.predicates import PredicateEngine
from maroc.sim.collision import SAMPLE_STEP, sample_path
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene, config_from_dict, config_to_dict
from maroc.skills.library import FIT_HALF_WIDTH, GraspSpec, grasp_target

BIG, MID, SMALL = (b[0] for b in BLOCKS)


@pytest.fixture(scope="module")
def world():
    scene = build_scene(stack3_layout(0))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach)


def test_stack3_layouts_give_every_arm_its_own_block():
    for seed in range(20):
        cfg = stack3_layout(seed)
        scene = build_scene(cfg)
        assert all(m.home is not None for m in cfg.arms)
        who = stack_assignment(scene)
        assert sorted(who.values()) == ["A", "B", "C"], (seed, who)
    cfg = stack3_layout(0)
    assert config_from_dict(config_to_dict(cfg)) == cfg
    # Traces written before arms had a home pose still load.
    d = config_to_dict(cfg)
    for a in d["arms"]:
        del a["home"]
    assert all(m.home is None for m in config_from_dict(d).arms)


def _set_pose(scene, obj, xyz, yaw=0.0):
    m, d = scene.model, scene.data
    adr = m.jnt_qposadr[m.joint(f"{obj}/free").id]
    d.qpos[adr:adr + 3] = xyz
    d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _settle(scene, seconds=0.2):
    for _ in range(round(seconds / scene.model.opt.timestep)):
        mujoco.mj_step(scene.model, scene.data)


def test_on_tells_a_block_resting_on_another_from_one_beside_it():
    scene = build_scene(stack3_layout(0))
    half = {o.name: o.half_size for o in scene.cfg.objects}
    pad = next(f for f in scene.cfg.fixtures if f.name == "pad")
    x, y = pad.pos[:2]
    z = 2 * pad.size[2] + half[BIG][2]
    _set_pose(scene, BIG, (x, y, z), 0.3)
    z += half[BIG][2] + half[MID][2]
    _set_pose(scene, MID, (x + 0.004, y, z), -0.2)
    _settle(scene)
    preds = PredicateEngine(scene, reach_maps_for_scene(scene))
    preds.update(0.0)
    assert preds.holds(f"on({BIG},pad)") and preds.holds(f"on({MID},{BIG})")
    assert not preds.holds(f"on({MID},pad)") and not preds.holds(f"on({BIG},{MID})")
    _set_pose(scene, MID, (x + 0.12, y, half[MID][2]))
    _settle(scene)
    preds.update(0.5)
    assert not preds.holds(f"on({MID},{BIG})")


def step(sid, **kw):
    s = {"id": sid, "type": "skill", "arm": None, "skill": None, "obj": None, "target": None,
         "giver": None, "taker": None, "zone": None, "after": [], "pre": [], "post": []}
    s.update(kw)
    return s


def tower(world, extra=(), drop=(), after=None):
    """The parallel plan in the LLM format; `after` overrides some steps'
    'after' lists, `drop` leaves steps out, `extra` adds some."""
    who = stack_assignment(world.scene)
    below = {BIG: "pad", MID: BIG, SMALL: MID}
    steps = []
    for b in (BIG, MID, SMALL):
        a = who[b]
        steps.append(step(f"pick_{b}", arm=a, skill="pick", obj=b))
        deps = [f"pick_{b}"] + ([f"place_{below[b]}"] if below[b] != "pad" else [])
        steps.append(step(f"place_{b}", arm=a, skill="place", obj=b, target=below[b], after=deps))
    for s in steps:
        if after and s["id"] in after:
            s["after"] = after[s["id"]]
    steps = [s for s in steps if s["id"] not in drop] + list(extra)
    return {"reasoning": "test", "goal": list(STACK_GOAL), "steps": steps}


def _report(world, draft):
    return check_plan(plan_to_graph(draft), world, run_dry=False)


def test_the_parallel_tower_plan_passes_the_checker(world):
    report = _report(world, tower(world))
    assert report.ok, report.errors


def test_blocks_world_rules(world):
    who = stack_assignment(world.scene)
    a, b = who[BIG], who[MID]
    # The pad takes one object.
    two = {"reasoning": "test", "goal": list(STACK_GOAL), "steps": [
        step("s1", arm=a, skill="pick", obj=BIG),
        step("s2", arm=a, skill="place", obj=BIG, target="pad", after=["s1"]),
        step("s3", arm=b, skill="pick", obj=MID),
        step("s4", arm=b, skill="place", obj=MID, target="pad", after=["s3", "s2"])]}
    report = _report(world, two)
    assert report.stage == "symbolic"
    assert any(f"pad already has {BIG} on it; it takes one object" in e for e in report.errors)

    # A block with another on top of it cannot be picked.
    late = tower(world, extra=[step("again", arm=a, skill="pick", obj=BIG,
                                    after=["place_small_block"])])
    report = _report(world, late)
    assert any(f"cannot pick {BIG}: {MID} is on top of it" in e for e in report.errors)

    # Nothing can be set on a block someone is still holding.
    held = {"reasoning": "test", "goal": list(STACK_GOAL), "steps": [
        step("s1", arm=a, skill="pick", obj=BIG),
        step("s2", arm=b, skill="pick", obj=MID),
        step("s3", arm=b, skill="place", obj=MID, target=BIG, after=["s1", "s2"])]}
    report = _report(world, held)
    assert any(f"{BIG} is held by {a}" in e for e in report.errors), report.errors


def test_steps_that_race_for_the_same_block_must_be_ordered(world):
    # The medium block waits for its own pick only, not for the large block
    # to be put down: whether it lands on the large block would depend on
    # timing (the symbolic pass happens to put the large block down first).
    report = _report(world, tower(world, after={"place_mid_block": ["pick_mid_block"]}))
    assert report.stage == "ordering"
    assert any(f"both involve {BIG} but neither comes after the other" in e
               for e in report.errors), report.errors


def test_the_parallel_oracle_beats_the_serial_template():
    par = run_episode("stack3", 0, planner="oracle")
    ser = run_episode("stack3", 0, planner="template")
    assert par["success"] and ser["success"]
    assert par["sim_time"] < 0.85 * ser["sim_time"]
    assert TASKS["stack3"].goal == STACK_GOAL


def test_paths_are_checked_between_their_samples():
    path = np.array([[0.0] * 5, [1.0, 0.0, 0.0, 0.0, -0.3]])
    dense = sample_path(path)
    assert np.array_equal(dense[0], path[0]) and np.array_equal(dense[-1], path[-1])
    assert np.abs(np.diff(dense, axis=0)).max() <= SAMPLE_STEP + 1e-9
    assert len(sample_path(np.array([[0.0] * 5, [9.0] * 5]))) == 60   # capped
    assert len(sample_path(np.zeros(5))) == 1


def test_wide_objects_are_aimed_off_centre_towards_the_fixed_jaw():
    p, R = np.array([0.1, 0.2, 0.012]), np.eye(3)
    centred, Rg = grasp_target(p, R, GraspSpec())
    assert np.allclose(centred[:2], p[:2])
    wide, _ = grasp_target(p, R, GraspSpec(), half_width=FIT_HALF_WIDTH + 0.006)
    # The jaws close along the TCP x axis; the fixed jaw is on its -x side.
    assert np.allclose(wide - centred, -0.006 * Rg[:, 0])


def test_blocks_cannot_be_handed_over_in_the_air(world):
    who = stack_assignment(world.scene)
    a, c = who[SMALL], next(x for x in "ABC" if x != who[SMALL])
    draft = {"reasoning": "test", "goal": list(STACK_GOAL), "steps": [
        step("s1", arm=a, skill="pick", obj=SMALL),
        step("s2", type="handover", giver=a, taker=c, obj=SMALL, zone="S", after=["s1"])]}
    report = _report(world, draft)
    assert report.stage == "symbolic"
    assert any(f"{SMALL} is too small to hand over in the air" in e for e in report.errors)


def test_reaching_past_another_arms_base_is_explained(world):
    """A takes the block beside B and carries it to the pad: its wrist runs
    into B's shoulder, which waiting cannot move."""
    beside_b = next(o for o, a in stack_assignment(world.scene).items() if a == "B")
    if not world.preds.reachable("A", beside_b):
        pytest.skip("layout 0 has the block beside B out of A's reach")
    steps = [step("s1", arm="A", skill="pick", obj=beside_b),
             step("s2", arm="A", skill="place", obj=beside_b, target="pad", after=["s1"])]
    goal = [f"on({beside_b},pad)", "at_pose(A,home)"]
    report = check_plan(plan_to_graph({"reasoning": "t", "goal": goal, "steps": steps}), world)
    assert report.stage == "dry_run" and not report.ok
    assert any("runs into the base of arm B, which never moves out of the way" in e
               and "B can reach it too" in e for e in report.errors), report.errors


def test_the_planner_is_told_where_each_arm_faces_and_what_it_reaches(world):
    from maroc.eval.layouts import handover_layout
    from maroc.orchestrator.prompt import describe_world

    text = describe_world(world)
    assert "y towards the back of the table" in text
    for arm, facing in (("A", "+x"), ("B", "-y"), ("C", "-x")):
        assert f"- {arm}: base at" in text and f"facing {facing}" in text
    assert text.count("it can reach") == 3
    # The two-arm cell keeps the wording earlier prompts were tuned on.
    scene = build_scene(handover_layout(0))
    reach = reach_maps_for_scene(scene)
    old = describe_world(World(scene, PredicateEngine(scene, reach), reach))
    assert "y away from the arm bases" in old and "facing +y" in old
    assert "it can reach" not in old


def test_parallelism_counts_the_time_arms_spend_in_skills():
    from maroc.eval.episode import timing_stats
    from maroc.trace import Trace

    trace = Trace()
    for t, kind, arm in ((0.0, "skill_start", "A"), (0.0, "skill_start", "B"),
                         (4.0, "skill_end", "A"), (6.0, "skill_end", "B"),
                         (6.0, "skill_start", "A")):
        trace.event(t, kind, arm=arm)
    stats = timing_stats(trace, 10.0, ["A", "B", "C"])
    assert stats["arm_busy_s"] == {"A": 8.0, "B": 6.0, "C": 0.0}
    assert stats["parallelism"] == round(14.0 / 30.0, 3)


def _tower_json(who, serial):
    s = [step("s1", arm=who[BIG], skill="pick", obj=BIG),
         step("s2", arm=who[BIG], skill="place", obj=BIG, target="pad", after=["s1"]),
         step("s3", arm=who[MID], skill="pick", obj=MID, after=["s2"] if serial else []),
         step("s4", arm=who[MID], skill="place", obj=MID, target=BIG, after=["s3", "s2"]),
         step("s5", arm=who[SMALL], skill="pick", obj=SMALL, after=["s4"] if serial else []),
         step("s6", arm=who[SMALL], skill="place", obj=SMALL, target=MID, after=["s5", "s4"])]
    return json.dumps({"reasoning": "t", "goal": list(STACK_GOAL), "steps": s})


def test_waits_a_plan_does_not_need_are_found_and_cut(world):
    from maroc.orchestrator.checks import compact, essential_after, plan_slack

    who = stack_assignment(world.scene)
    serial = plan_to_graph(json.loads(_tower_json(who, serial=True)))
    hints = plan_slack(serial, world)
    assert len(hints) == 2 and all("it can start at once" in h for h in hints)
    assert essential_after(serial)["s3"] == [] and essential_after(serial)["s4"] == ["s2", "s3"]
    assert plan_slack(compact(serial), world) == []
    assert _report(world, json.loads(_tower_json(who, serial=False))).ok


def test_a_faster_revision_replaces_the_accepted_plan(world):
    from maroc.eval.episode import plan_speed
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.planner import LLMPlanner
    from maroc.trace import Trace

    who = stack_assignment(world.scene)
    trace = Trace()
    planner = LLMPlanner(ScriptedClient([_tower_json(who, True), _tower_json(who, False)]),
                         trace=trace, speedup_rounds=2)
    graph = planner.plan("build the tower", world)
    assert ("s2", "s4") in graph.edges and ("s2", "s3") not in graph.edges
    speed = plan_speed(trace)
    assert speed["speedups_taken"] == 1
    assert speed["final_plan_dry_s"] < 0.85 * speed["first_plan_dry_s"]


def test_relay3_needs_all_three_arms_and_either_way_works():
    from maroc.eval.tasks import _relay3_graph

    scene = build_scene(TASKS["relay3"].layout(0))
    reach = reach_maps_for_scene(scene)
    preds = PredicateEngine(scene, reach)
    who = {x: [a for a in "ABC" if preds.reachable(a, x)] for x in ("red_bar", "plate", "H1", "H2")}
    assert who == {"red_bar": ["A"], "plate": ["C"], "H1": ["A", "B"], "H2": ["B", "C"]}
    world = World(scene, preds, reach)
    for method in ("air", "table"):
        report = check_plan(_relay3_graph(method), world)
        assert report.ok, (method, report.errors)


def test_early_release_lets_the_next_arm_start_while_the_last_goes_home():
    plain = run_episode("stack3", 0, planner="template")
    early = run_episode("stack3", 0, planner="template", early_release=True)
    assert plain["success"] and early["success"]
    assert early["sim_time"] < plain["sim_time"] - 2.0


def test_three_arm_plans_are_compacted_by_default(world):
    from maroc.eval.episode import plan_speed
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.planner import LLMPlanner
    from maroc.trace import Trace

    who = stack_assignment(world.scene)
    trace = Trace()
    graph = LLMPlanner(ScriptedClient([_tower_json(who, True)]), trace=trace).plan("tower", world)
    assert ("s2", "s3") not in graph.edges and ("s2", "s4") in graph.edges
    assert plan_speed(trace)["compacted"] is True
    # Without compaction, the scheduler finds the same faster order of the steps.
    trace = Trace()
    graph = LLMPlanner(ScriptedClient([_tower_json(who, True)]), trace=trace,
                       compact=False).plan("tower", world)
    assert ("s2", "s3") not in graph.edges and ("s2", "s4") in graph.edges
    assert "compacted" not in plan_speed(trace) and plan_speed(trace)["rescheduled"] is True
    # Asked to do neither, it keeps the plan as written.
    trace = Trace()
    graph = LLMPlanner(ScriptedClient([_tower_json(who, True)]), trace=trace,
                       compact=False, schedule=False).plan("tower", world)
    assert ("s2", "s3") in graph.edges and "compacted" not in plan_speed(trace)
    assert "rescheduled" not in plan_speed(trace)


def _jam_scene():
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "data" / "stack3_jam_119.json").read_text())
    return build_scene(config_from_dict(data["layout"]))


def test_an_idle_arm_in_the_way_is_asked_to_make_way():
    """Test seed 119 at ad4420a: A has picked its block and waits holding it
    right where C carries the large block in; C's placing waits for A, A's
    for C. Asked through the blackboard, A holds back and C gets through."""
    from maroc.agents.rule import RulePolicy
    from maroc.coord.executor import Coordinator
    from maroc.eval.replay import narrate
    from maroc.eval.tasks import _stack_graph
    from maroc.trace import Trace

    results = {}
    for make_way in (False, True):
        scene = _jam_scene()
        trace = Trace()
        res = Coordinator(scene, _stack_graph(scene, serial=False), RulePolicy(), trace,
                          max_time=40.0, success_goal=list(STACK_GOAL), make_way=make_way).run()
        results[make_way] = (res, trace)
    assert not results[False][0].success
    res, trace = results[True]
    assert res.success
    msg = trace.of_type("message")[0]
    assert (msg["sender"], msg["to"], msg["message"]) == ("C", "A", "ask_partner_adjust")
    way = trace.of_type("make_way")[0]
    assert way["arm"] == "A" and way["moves"]
    decision = next(e for e in trace.of_type("decision") if e["question"] == "make_way")
    assert decision["arm"] == "A" and decision["choice"].startswith("make_way_")
    assert any(c["id"] == "stay" for c in decision["candidates"])
    assert any("C 请 A 让一下；A 往自己那边让开" == c for _, c in narrate(trace.events, "success"))


# --- swap3 ------------------------------------------------------------------------


def _swap_world(seed: int):
    scene = build_scene(TASKS["swap3"].layout(seed))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach)


def test_swap3_blocks_beside_a_and_c_go_through_s():
    """Only A reaches what lies beside A, only C what lies beside C; B's two
    things are each shared with one of them; all three reach S."""
    from maroc.eval.tasks import swap_roles

    for seed in (0, 7, 123):
        world = _swap_world(seed)
        cfg = world.scene.cfg
        names = [o.name for o in cfg.objects] + [f.name for f in cfg.fixtures]
        who = {n: "".join(a for a in "ABC" if world.preds.reachable(a, n)) for n in names}
        assert sorted(who.values()) == ["A", "A", "AB", "BC", "C", "C"], (seed, who)
        assert all(world.preds.reachable(a, "S") for a in "ABC")
        roles = swap_roles(world.scene)
        pad = {r: roles[r].replace("_block", "_pad") for r in roles}
        assert who[roles["A"]] == "A" and who[pad["A"]] == "C"     # A's block goes to C
        assert who[roles["C"]] == "C" and who[pad["C"]] == "A"
        assert "B" in who[roles["B"]] and "B" in who[pad["B"]]


def test_swap3_needs_the_receiving_arm_empty_handed():
    from maroc.eval.tasks import _swap3_graph, swap_roles

    world = _swap_world(0)
    for first in ("A", "C"):
        assert check_plan(_swap3_graph(world.scene, first, serial=False), world,
                          run_dry=False).ok
    roles = swap_roles(world.scene)
    a, c = roles["A"], roles["C"]
    pad_a, pad_c = c.replace("_block", "_pad"), a.replace("_block", "_pad")
    # Both pick their own block first: C cannot then take A's out of S.
    both = [step("s1", arm="A", skill="pick", obj=a), step("s2", arm="C", skill="pick", obj=c),
            step("s3", arm="A", skill="place", obj=a, target="S", after=["s1"]),
            step("s4", arm="C", skill="pick", obj=a, after=["s2", "s3"])]
    report = _report(world, {"reasoning": "t", "goal": [f"on({a},{pad_c})"], "steps": both})
    assert report.stage == "symbolic"
    assert any(f"C cannot pick {a}: its gripper still holds {c}" in e for e in report.errors)
    # Both set their blocks down in S: it takes one at a time.
    into_s = both[:3] + [step("s4", arm="C", skill="place", obj=c, target="S", after=["s2", "s3"])]
    report = _report(world, {"reasoning": "t", "goal": [f"on({c},{pad_a})"], "steps": into_s})
    assert any(f"zone S still has {a} on its table" in e for e in report.errors), report.errors


def test_swap3_template_runs_and_arms_leave_s_gripper_down():
    """The serial plan: B swings its block round S (pulled in, so as not to
    enter it), and A and C take blocks out of S and carry them away level
    (their tucked home would turn the gripper over)."""
    r = run_episode("swap3", 0, planner="template")
    assert r["success"], r
    assert r["reserve_denials"] == 0
