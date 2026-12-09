"""Planning the hard tasks: the cells that have a thread, a
belt, a two-handled object or a sorter get their skills and notes in the
planner's prompt, and the checks judge plans that use them; every other
cell gets the prompt and schema it had."""

import pytest

from maroc.eval.tasks import TASKS, conveyor_colours
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.plan import (ARM_SKILLS, PLAN_SCHEMA, cell_skills, plan_schema,
                                     plan_to_graph)
from maroc.orchestrator.prompt import SYSTEM_PROMPT, describe_world, system_prompt
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene

HARD = {"shapes3", "twist2", "conveyor4", "carry2"}
# Cells with a Duplo baseplate get the bricks' rules (tests/test_l3_bricks.py).
BRICKS = {"lego_bridge", "lego_wall"}


def _world(task, seed=1):
    spec = TASKS[task]
    scene = build_scene(spec.layout(seed))
    reach = reach_maps_for_scene(scene)
    return spec, scene, World(scene, PredicateEngine(scene, reach), reach, concurrent=True,
                              hooks=spec.world_hooks)


def _step(i, arm, skill, obj=None, target=None, after=()):
    return {"id": i, "type": "skill", "arm": arm, "skill": skill, "obj": obj, "target": target,
            "giver": None, "taker": None, "zone": None, "after": list(after), "pre": [], "post": []}


def _check(task, steps, seed=1, run_dry=False):
    spec, scene, world = _world(task, seed)
    goal = list(spec.goal(scene.cfg) if callable(spec.goal) else spec.goal)
    graph = plan_to_graph({"reasoning": "", "goal": goal, "steps": steps})
    return check_plan(graph, world, run_dry=run_dry)


@pytest.mark.parametrize("task", sorted(set(TASKS) - HARD - BRICKS))
def test_other_cells_keep_their_prompt_and_schema(task):
    _, scene, world = _world(task, 0)
    assert system_prompt(world) == SYSTEM_PROMPT
    assert plan_schema(scene) is PLAN_SCHEMA
    assert cell_skills(scene) == ARM_SKILLS


def test_the_hard_cells_get_their_skills():
    assert cell_skills(_world("twist2")[1]) == (*ARM_SKILLS, "hold", "twist", "release")
    assert cell_skills(_world("conveyor4")[1]) == (*ARM_SKILLS, "sort")
    assert cell_skills(_world("carry2")[1]) == (*ARM_SKILLS, "carry")
    _, scene, world = _world("shapes3")
    assert cell_skills(scene) == ARM_SKILLS and "in_slot(obj,hole)" in system_prompt(world)
    assert "hole square_hole" in describe_world(world)


def test_twist_waits_for_the_hold_and_the_release_for_the_twist():
    ok = [_step("s1", "B", "hold", "bottle"), _step("s2", "A", "twist", "cap", after=["s1"]),
          _step("s3", "A", "place", "cap", "cap_pad", after=["s2"]),
          _step("s4", "B", "release", "bottle", after=["s2"])]
    assert _check("twist2", ok).ok
    early = [dict(s, after=[]) if s["id"] == "s2" else
             dict(s, after=["s1", "s2"]) if s["id"] == "s4" else s for s in ok]
    rep = _check("twist2", early)
    assert not rep.ok and any("without waiting for s1" in e for e in rep.errors)
    lets_go = [dict(s, after=["s1"]) if s["id"] == "s4" else s for s in ok]
    rep = _check("twist2", lets_go)
    assert not rep.ok and any("lets go of bottle" in e for e in rep.errors)


def test_carrying_takes_two_arms_at_once():
    ok = [_step("s1", "B", "pick", "cup"), _step("s2", "B", "place", "cup", "tray", after=["s1"]),
          _step("s3", "B", "carry", "tray", "mat", after=["s2"]),
          _step("s4", "A", "carry", "tray", "mat", after=["s2"])]
    assert _check("carry2", ok).ok
    rep = _check("carry2", ok[:3])
    assert not rep.ok and any("alone" in e for e in rep.errors)
    rep = _check("carry2", ok[:3] + [_step("s4", "A", "carry", "tray", "mat", after=["s3"])])
    assert not rep.ok and any("at the same time" in e for e in rep.errors)


def test_sort_steps_name_bins_their_arms_reach():
    _, scene, _ = _world("conveyor4")
    colours = conveyor_colours(scene)
    ok = [_step(f"s{i}", a, "sort", target=",".join(colours[a].values()))
          for i, a in enumerate("ABCD")]
    assert _check("conveyor4", ok).ok
    far = next(b for b in colours["B"].values() if b not in colours["A"].values())
    rep = _check("conveyor4", [_step("s0", "A", "sort", target=far)] + ok[1:])
    assert not rep.ok and any(f"A cannot reach bin {far}" in e for e in rep.errors)


def test_a_hole_needs_an_arm_close_enough_to_put_a_block_through():
    from maroc.eval.tasks import shape_holes
    from maroc.skills.library import can_insert
    _, scene, world = _world("shapes3", 0)
    holes = shape_holes(scene.cfg)
    reach = world.reach
    sorter = next(f for f in scene.cfg.fixtures if f.holes)
    for block, hole in holes.items():
        h = next(x for x in sorter.holes if x.name == hole)
        xy = (sorter.pos[0] + h.center[0], sorter.pos[1] + h.center[1])
        pickers = [a for a in scene.arms if world.preds.reachable(a, block)]
        far = [a for a in pickers if not can_insert(reach[a], xy)]
        if far:
            rep = _check("shapes3", [_step("s1", far[0], "pick", block),
                                     _step("s2", far[0], "place", block, hole, after=["s1"])], seed=0)
            assert not rep.ok and any(f"{far[0]} cannot put a block through {hole}" in e
                                      for e in rep.errors)
            return
    pytest.skip("on this seed every arm that reaches a block reaches its hole")


def test_the_dry_run_has_the_task_hooks():
    ok = [_step("s1", "B", "pick", "cup"), _step("s2", "B", "place", "cup", "tray", after=["s1"]),
          _step("s3", "B", "carry", "tray", "mat", after=["s2"]),
          _step("s4", "A", "carry", "tray", "mat", after=["s2"])]
    assert _check("carry2", ok, run_dry=True).ok
    _, scene, world = _world("twist2")
    assert world.hooks is not None and world.hooks()


def test_every_arm_by_the_belt_reaches_it():
    """The world description gives each arm the stretch of the belt in front
    of it; reachable(arm, belt) must agree (a plan's pre lists it)."""
    _, scene, world = _world("conveyor4")
    assert all(world.preds.reachable(a, "belt") for a in "ABCD")
    assert "it can reach belt" in describe_world(world).split("\n")[3]   # arm A's line


def test_a_home_post_on_a_step_is_judged_at_the_end_under_concurrent_execution():
    """An LLM's twist2 plan (dev seed 2) gives B's release
    the post at_pose(B,home). Concurrent execution ends a step where its work
    ends, so that post is left to the end (the goal); the step must not be
    tried again, and a release tried again with nothing in the gripper is
    done at once."""
    steps = [_step("s1", "B", "hold", "bottle"), _step("s2", "A", "twist", "cap", after=["s1"]),
             _step("s3", "A", "place", "cap", "cap_pad", after=["s2"]),
             dict(_step("s4", "B", "release", "bottle", after=["s3"]), post=["at_pose(B,home)"]),
             _step("s5", "A", "home", after=["s3"])]
    rep = _check("twist2", steps, seed=2, run_dry=True)
    assert rep.ok, rep.errors


def test_who_can_hold_the_bottle_is_worked_out_and_checked():
    """from A's side the bottle's handle is out of grip (the
    gripper's camera); the description says who can hold it still, and a
    plan that has another arm hold it is turned down with that, first, even
    when it also hands the cap over through a zone the cell does not have
    (l3-v13's usual twist2 draft)."""
    _, scene, world = _world("twist2")
    text = describe_world(world)
    assert "bottle can be held still (by its handle) while the other arm unscrews cap by: B." in text
    wrong = [_step("s1", "A", "hold", "bottle"), _step("s2", "B", "twist", "cap", after=["s1"])]
    rep = _check("twist2", wrong)
    assert not rep.ok and rep.stage == "structure"
    assert "A cannot hold bottle still" in rep.errors[0] and "B can" in rep.errors[0]
    handover = {"id": "s3", "type": "handover", "arm": None, "skill": None, "obj": "cap",
                "target": None, "giver": "B", "taker": "A", "zone": "shared_zone",
                "after": ["s2"], "pre": [], "post": []}
    rep = _check("twist2", wrong + [handover, _step("s4", "A", "place", "cap", "cap_pad",
                                                    after=["s3"])])
    assert not rep.ok and "A cannot hold bottle still" in rep.errors[0]
    assert any("unknown zone 'shared_zone'" in e for e in rep.errors[1:])



def test_a_carrying_arm_needs_to_reach_its_own_handle_not_the_trays_middle():
    """on carry2 seed 15 A reaches the mat's middle only
    from B's side; it carries by the handle on its own side, which ends up
    11 cm from the middle, within its reach. The oracle's plan (both carries
    after the cup) was turned down for "A cannot reach mat" and runs."""
    spec, scene, world = _world("carry2", 15)
    from maroc.coord.taskgraph import TaskGraph
    plan = spec.oracle(world).to_dict()
    plan["edges"].append(["cup_on_tray", "carry_A"])
    rep = check_plan(TaskGraph.from_dict(plan), world, run_dry=False)
    assert rep.ok, rep.errors
