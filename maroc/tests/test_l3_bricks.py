"""L3 plans with Duplo bricks: a cell with a baseplate gets
the bricks' rules and an "at" in every step; the checks judge where each
brick goes on the plate's studs, what it rests on and which steps must wait
for which; the review sees what a brick on studs rests on."""

import copy
import math

import mujoco
import pytest

from maroc.eval.tasks import BRIDGE_SPOTS, TASKS, WALL_SPOTS
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.plan import (PlanFormatError, place_bricks, plan_schema,
                                    plan_to_graph, stack_bricks)
from maroc.orchestrator.prompt import (BRICK_TEXT, PROMPT_VERSION, describe_world,
                                       format_guide, system_prompt)
from maroc.orchestrator.review import Cell, objections
from maroc.perception.predicates import PredicateEngine
from maroc.sim import bricks as B
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene


def _world(task="lego_bridge", seed=100):
    spec = TASKS[task]
    scene = build_scene(spec.layout(seed))
    reach = reach_maps_for_scene(scene)
    return spec, World(scene, PredicateEngine(scene, reach), reach, hooks=spec.world_hooks)


def _step(i, arm, skill, obj=None, target=None, after=(), at=None, post=()):
    return {"id": i, "type": "skill", "arm": arm, "skill": skill, "obj": obj, "target": target,
            "giver": None, "taker": None, "zone": None, "after": list(after), "pre": [],
            "post": list(post), "at": at}


def _bridge_steps(piers_wait=False, one_by_one=True):
    """The bridge as an L3 plan: each arm its own brick, the green pier after
    the blue one (`one_by_one`), the top one after both; with `piers_wait`,
    it waits for neither."""
    top_after = ["b1", "g1", "r0"] if not piers_wait else ["r0"]
    return [
        _step("b0", "B", "pick", "blue_brick"),
        _step("b1", "B", "place", "blue_brick", "base", ["b0"], list(BRIDGE_SPOTS["blue_brick"])),
        _step("b2", "B", "home", after=["b1"]),
        _step("g0", "C", "pick", "green_brick"),
        _step("g1", "C", "place", "green_brick", "base", ["g0", "b1"] if one_by_one else ["g0"],
              list(BRIDGE_SPOTS["green_brick"])),
        _step("g2", "C", "home", after=["g1"]),
        _step("r0", "A", "pick", "red_brick"),
        _step("r1", "A", "place", "red_brick", "base", top_after, list(BRIDGE_SPOTS["red_brick"])),
        _step("r2", "A", "home", after=["r1"]),
    ]


def _who(world):
    """Which arm reaches which brick in the seed's layout: the steps above
    use B for blue, C for green, A for red."""
    return {b: [a for a in world.scene.arms if world.preds.reachable(a, b)]
            for b in BRIDGE_SPOTS}


def _plan(steps, goal):
    return plan_to_graph({"reasoning": "", "goal": goal, "steps": steps})


def _check(world, steps, goal=None, task="lego_bridge"):
    goal = goal or list(TASKS[task].goal)
    return check_plan(_plan(steps, goal), world, run_dry=False)


def _seed_for_bridge_steps():
    for seed in range(100, 130):
        _, world = _world("lego_bridge", seed)
        who = _who(world)
        if "B" in who["blue_brick"] and "C" in who["green_brick"] and "A" in who["red_brick"]:
            return seed
    raise AssertionError("no seed where A, B and C reach red, blue and green")


def test_a_cell_with_a_baseplate_gets_the_bricks_rules_and_at():
    _, world = _world()
    assert PROMPT_VERSION == "l3-v22"
    text = system_prompt(world)
    assert BRICK_TEXT in text and "at_studs(brick,baseplate,i_j_k_r)" in text
    step = plan_schema(world.scene)["properties"]["steps"]["items"]
    assert "at" in step["properties"] and "at" in step["required"]
    assert '"at": null' in format_guide(world)
    words = describe_world(world)
    assert "its studs: 6 x 6" in words and "Bricks on its studs now: none" in words
    assert "red 2x4 Duplo brick (4 studs long, 2 wide)" in words


def test_the_bridge_passes():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    rep = _check(world, _bridge_steps())
    assert rep.ok, rep.errors


def test_one_arm_at_a_time_presses_bricks_onto_a_plate():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    rep = _check(world, _bridge_steps(one_by_one=False))
    assert not rep.ok and rep.stage == "ordering"
    assert any("both press a brick onto base" in e for e in rep.errors)
    rep = _check(world, _bridge_steps(piers_wait=True))
    assert not rep.ok and rep.stage in ("symbolic", "ordering")


def test_where_bricks_go_on_the_studs_is_checked():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)

    def with_at(name, at):
        steps = copy.deepcopy(_bridge_steps())
        for s in steps:
            if s["id"] == name:
                s["at"] = at
        return steps

    rep = _check(world, with_at("g1", [1, 2, 0, 0]))
    assert not rep.ok and any("share a stud" in e for e in rep.errors)
    rep = _check(world, with_at("g1", [5, 2, 0, 0]))
    assert not rep.ok and any("past the plate's edge" in e for e in rep.errors)
    rep = _check(world, with_at("r1", [1, 2, 2, 0]))
    assert not rep.ok and any("rest on nothing" in e for e in rep.errors)
    rep = _check(world, with_at("g1", None))
    assert not rep.ok and rep.stage == "structure" and any("give 'at'" in e for e in rep.errors)


def test_posts_and_goals_about_bricks_are_judged_by_the_studs():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    steps = _bridge_steps()
    steps[7]["post"] = ["on(red_brick,base)"]
    rep = _check(world, steps)
    assert not rep.ok and rep.stage == "symbolic"
    assert any("'on(red_brick,base)' would not hold" in e and "at_studs(red_brick,base,1_2_1_0)"
               in e for e in rep.errors)
    goal = list(TASKS["lego_bridge"].goal)
    assert _check(world, _bridge_steps(), goal + ["connected(red_brick,blue_brick)",
                                                  "connected(blue_brick,base)"]).ok
    rep = _check(world, _bridge_steps(), goal + ["connected(red_brick,base)"])
    assert not rep.ok and rep.stage == "goal"
    rep = _check(world, _bridge_steps(), ["at_studs(red_brick,base,1_3_1_0)"] + goal)
    assert not rep.ok and rep.stage == "goal"


def test_the_top_brick_first_is_turned_down_where_it_would_rest_on_nothing():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    steps = _bridge_steps()
    steps[1]["after"] = ["b0", "r1"]          # the blue pier after the top brick
    steps[7]["after"] = ["r0"]
    rep = _check(world, steps)
    assert not rep.ok and rep.stage == "symbolic"
    assert any("rest on nothing" in e for e in rep.errors)
    assert any("would go under red_brick" in e for e in rep.errors)


def test_a_brick_put_on_a_brick_without_at_is_centred_on_it():
    _, world = _world()
    graph = _plan([_step("s0", "A", "pick", "red_brick"),
                   _step("s1", "A", "place", "red_brick", "blue_brick", ["s0"])], [])
    stack_bricks(graph, world.scene)
    assert graph.node("s1").args["at"] == [-1, 0, 0, 0]
    # "at" goes with the plate as the target, not with a brick.
    graph = _plan([_step("s0", "A", "pick", "red_brick"),
                   _step("s1", "A", "place", "red_brick", "blue_brick", ["s0"], [1, 2, 1, 0])], [])
    with pytest.raises(PlanFormatError, match="its target is the plate"):
        stack_bricks(graph, world.scene)


def test_the_wall_as_an_l3_plan_passes():
    world, steps = _wall()
    rep = _check(world, steps, task="lego_wall")
    assert rep.ok, rep.errors


def test_a_brick_over_a_joint_is_on_neither_brick():
    """The wall's green 2x4 has its middle right over the joint of the red and
    the blue below: in the dry run on() held for neither, so the checks say
    so before it (lego_wall seed 134)."""
    world, steps = _wall()
    for under in ("red_brick", "blue_brick"):
        steps[-2]["post"] = [f"on(green_brick,{under})"]
        rep = _check(world, steps, task="lego_wall")
        assert not rep.ok and rep.stage == "symbolic"
        assert any(f"'on(green_brick,{under})' would not hold" in e
                   and "at_studs(green_brick,base,2_2_1_0)" in e for e in rep.errors), rep.errors
    steps[-2]["post"] = []
    steps[-4]["post"] = ["on(yellow_brick,red_brick)"]       # its middle is well over the red
    assert _check(world, steps, task="lego_wall").ok
    assert B.over((2, 2), (0, 2, 1, 0), (4, 2), (0, 2, 0, 0))
    assert not B.over((4, 2), (2, 2, 1, 0), (4, 2), (0, 2, 0, 0))
    assert not B.over((4, 2), (2, 2, 1, 0), (2, 2), (4, 2, 0, 0))


def _wall():
    """A wall plan as L3 would write it, in a seed where its arms reach."""
    for seed in range(100, 130):
        _, world = _world("lego_wall", seed)
        reach = {b: [a for a in world.scene.arms if world.preds.reachable(a, b)]
                 for b in WALL_SPOTS}
        if "B" in reach["red_brick"] and "C" in reach["blue_brick"] \
                and "A" in reach["yellow_brick"] and "A" in reach["green_brick"]:
            break
    else:
        raise AssertionError("no seed with the arms the steps below use")
    steps = [
        _step("r0", "B", "pick", "red_brick"),
        _step("r1", "B", "place", "red_brick", "base", ["r0"], list(WALL_SPOTS["red_brick"])),
        _step("r2", "B", "home", after=["r1"]),
        _step("u0", "C", "pick", "blue_brick"),
        _step("u1", "C", "place", "blue_brick", "base", ["u0", "r1"],
              list(WALL_SPOTS["blue_brick"])),
        _step("u2", "C", "home", after=["u1"]),
        _step("y0", "A", "pick", "yellow_brick"),
        _step("y1", "A", "place", "yellow_brick", "base", ["y0", "r1", "u1"],
              list(WALL_SPOTS["yellow_brick"])),
        _step("g0", "A", "pick", "green_brick", after=["y1"]),
        _step("g1", "A", "place", "green_brick", "base", ["g0", "r1", "u1"],
              list(WALL_SPOTS["green_brick"])),
        _step("g2", "A", "home", after=["g1"]),
    ]
    return world, steps


def test_the_review_sees_what_a_brick_on_the_studs_rests_on():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    graph = _plan(_bridge_steps(), list(TASKS["lego_bridge"].goal))
    cell = Cell.from_world(world)
    asked = [{"kind": "goal", "object": "red_brick", "on": "blue_brick"},
             {"kind": "goal", "object": "red_brick", "on": "base"},
             {"kind": "goal", "object": "blue_brick", "on": "base"}]
    assert objections(asked, graph, cell) == []
    wrong = [{"kind": "goal", "object": "blue_brick", "on": "green_brick"}]
    assert objections(wrong, graph, cell)


def _snap(scene, name, support, at):
    """Put a brick at `at` on `support` and switch its weld on, no physics."""
    p, yaw = B.lattice_pose(scene, support, name, at)
    m, d = scene.model, scene.data
    j = m.joint(f"{name}/free")
    qa = m.jnt_qposadr[j.id]
    d.qpos[qa:qa + 3] = p
    d.qpos[qa + 3:qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    B.latch(scene, B.fit(scene, name, support))
    mujoco.mj_forward(m, d)


def test_bricks_already_on_the_plate_are_described_and_tracked():
    seed = _seed_for_bridge_steps()
    spec, world = _world(seed=seed)
    scene = world.scene
    _snap(scene, "blue_brick", "base", BRIDGE_SPOTS["blue_brick"])
    _snap(scene, "green_brick", "base", BRIDGE_SPOTS["green_brick"])
    _snap(scene, "red_brick", "base", BRIDGE_SPOTS["red_brick"])
    assert B.plate_spot(scene, "red_brick", "base") == (1, 2, 1, 0)
    reach = reach_maps_for_scene(scene)
    world = World(scene, PredicateEngine(scene, reach), reach, hooks=spec.world_hooks)
    words = describe_world(world)
    assert "snapped onto base's studs at [1, 2, 1, 0]" in words
    assert "red_brick at [1, 2, 1, 0] (layer 1: i 1-4, j 2-3)" in words
    # Taking a pier from under the top brick is turned down.
    rep = _check(world, [_step("s0", "B", "pick", "blue_brick")], ["holding(B,blue_brick)"])
    assert not rep.ok and any("red_brick is on top of it" in e for e in rep.errors)


def test_a_wrong_target_or_name_is_told_the_right_one():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    steps = _bridge_steps()
    steps[1]["target"] = None
    rep = _check(world, steps)
    assert not rep.ok and any("its target is the baseplate (base), not None" in e
                              for e in rep.errors)
    steps = _bridge_steps()
    steps[1]["target"] = "baseplate"
    rep = _check(world, steps, ["at_studs(blue,plate,0_2_0_0)"] + list(TASKS["lego_bridge"].goal))
    assert any("unknown target 'baseplate' (the baseplate here is base)" in e for e in rep.errors)
    assert any("'blue' is not a movable object (did you mean blue_brick?)" in e for e in rep.errors)
    assert any("'plate' is not a fixture or an object (the baseplate here is base)" in e
               for e in rep.errors)


def test_a_brick_step_s_wrong_post_is_said_at_once():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    steps = _bridge_steps()
    steps[1]["post"] = ["holding(B,blue_brick)", "at_studs(blue_brick,base,0_2_0_0)"]
    rep = _check(world, steps)
    assert not rep.ok and rep.stage == "symbolic"
    assert any("its post 'holding(B,blue_brick)' would not hold" in e for e in rep.errors)


def test_i_and_j_may_be_words_worked_out_for_the_brick():
    """l3-v23: "left", "middle", "right" for i and "front",
    "middle", "back" for j put a brick flush with that edge or in the middle,
    worked out for its size and turn; the 4B model's own arithmetic put
    "centred front to back" a stud off."""
    plate = (6, 6)
    assert B.word_spot(plate, (2, 2), ["left", "middle", 0, 0]) == (0, 2, 0, 0)
    assert B.word_spot(plate, (2, 2), ["right", "middle", 0, 0]) == (4, 2, 0, 0)
    assert B.word_spot(plate, (4, 2), ["middle", "middle", 1, 0]) == (1, 2, 1, 0)
    assert B.word_spot(plate, (4, 2), ["right", "middle", 1, 0]) == (2, 2, 1, 0)
    assert B.word_spot(plate, (4, 2), ["middle", "back", 0, 1]) == (2, 2, 0, 1)   # 2 x 4 along y
    assert B.word_spot(plate, (2, 2), [3, "front", 0, 0]) == (3, 0, 0, 0)           # numbers stay
    assert B.word_spot((5, 6), (2, 2), ["middle", "middle", 0, 0]) == (1, 2, 0, 0)  # rounds down
    # r as a word: which way the long side lies.
    assert B.word_spot(plate, (4, 2), ["left", "middle", 0, "left-right"]) == (0, 2, 0, 0)
    assert B.word_spot(plate, (4, 2), ["left", "middle", 0, "front-back"]) == (0, 1, 0, 1)
    for bad in (["front", "middle", 0, 0], ["left", "right", 0, 0], ["left", "middle", "up", 0],
                ["left", "middle", 0], ["left", "middle", 0, "up-down"], ["left", "middle", 0, 5]):
        with pytest.raises(ValueError):
            B.word_spot(plate, (2, 2), bad)


def _worded_bridge():
    """The bridge with words where the instruction has them."""
    steps = _bridge_steps()
    steps[1]["at"], steps[4]["at"], steps[7]["at"] = (["left", "middle", 0, 0],
                                                      ["right", "middle", 0, 0],
                                                      ["middle", "middle", 1, 0])
    steps[1]["post"] = ["at_studs(blue_brick,base,left_middle_0_0)"]
    steps[7]["post"] = ["at_studs(red_brick,base,middle_middle_1_0)", "connected(red_brick,blue_brick)"]
    return steps


def test_a_bridge_written_in_words_is_the_bridge():
    seed = _seed_for_bridge_steps()
    _, world = _world(seed=seed)
    goal = ["at_studs(blue_brick,base,left_middle_0_0)", "at_studs(green_brick,base,right_middle_0_0)",
            "not at_studs(red_brick,base,left_front_1_0)", *TASKS["lego_bridge"].goal[3:]]
    graph = place_bricks(_plan(_worded_bridge(), goal), world.scene)
    assert {n.args["obj"]: tuple(n.args["at"]) for n in graph.nodes if n.skill == "place"} == \
        BRIDGE_SPOTS
    assert graph.node("b1").post == ["at_studs(blue_brick,base,0_2_0_0)"]
    assert graph.node("r1").post[0] == "at_studs(red_brick,base,1_2_1_0)"
    assert graph.goal[:3] == ["at_studs(blue_brick,base,0_2_0_0)",
                              "at_studs(green_brick,base,4_2_0_0)",
                              "not at_studs(red_brick,base,0_0_1_0)"]
    assert check_plan(graph, world, run_dry=False).ok
    assert stack_bricks is place_bricks


def test_words_where_they_mean_nothing_are_said_at_once():
    _, world = _world()
    steps = _bridge_steps()
    steps[1]["at"] = ["front", "middle", 0, 0]               # j's word for i
    with pytest.raises(PlanFormatError, match="i is 'left', 'middle', 'right'"):
        place_bricks(_plan(steps, []), world.scene)
    steps = _bridge_steps()
    steps[1]["target"], steps[1]["at"] = "A", ["left", "middle", 0, 0]
    with pytest.raises(PlanFormatError, match="its target is the baseplate"):
        place_bricks(_plan(steps, []), world.scene)
    # In a pre, a post or the goal alike.
    steps = _bridge_steps()
    steps[4]["pre"] = ["at_studs(blue_brick,base,left_up_0_0)"]
    with pytest.raises(PlanFormatError, match="j is 'front', 'middle', 'back'"):
        place_bricks(_plan(steps, []), world.scene)


def test_the_prompt_asks_for_numbers():
    """"at" is four integers and the rules are l3-v22's; place_bricks
    still works out words where a plan has them."""
    _, world = _world()
    at = plan_schema(world.scene)["properties"]["steps"]["items"]["properties"]["at"]
    array = next(a for a in at["anyOf"] if a.get("type") == "array")
    assert array["items"] == {"type": "integer"}
    text = system_prompt(world)
    assert "[2, 3, 1, 0]" in text and '"middle"' not in text
    assert "with the same four numbers as its \"at\"" in text
    assert "its middle studs are i = 2-3" in describe_world(world)
