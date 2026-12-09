"""The open table: four arms on two rails, things put down and
taken away, tasks no one wrote beforehand."""

import math

import mujoco
import numpy as np

from maroc.agents.rule import RandomPolicy, RulePolicy
from maroc.coord.executor import Coordinator
from maroc.coord.taskgraph import TaskGraph
from maroc.opentable.cell import regions, scene_config
from maroc.opentable.layout import CellParams, cell_config
from maroc.sim.collision import CollisionChecker, with_slide
from maroc.sim.ik import IKSolver
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import BoxObject, Fixture, Zone, build_scene
from maroc.trace import Trace

P = CellParams()


def cube(name, x, y, h=0.015):
    return BoxObject(name, (h, h, h), (x, y, h))


def plate(name, x, y):
    return Fixture(name, "cylinder", (0.05, 0.005), (x, y, 0.005))


def run(cfg, nodes, edges, goal, policy=None, max_time=60.0):
    scene = build_scene(cfg)
    arms = sorted({n.get("arm") or n.get("giver") for n in nodes})
    g = TaskGraph.from_dict({"goal": goal + [f"at_pose({a},home)" for a in arms],
                             "nodes": nodes, "edges": edges})
    trace = Trace()
    r = Coordinator(scene, g, policy or RulePolicy(), trace, max_time=max_time,
                    concurrent=True).run()
    return r, trace, scene


def test_a_carriage_carries_its_arm_and_everything_follows_it():
    scene = build_scene(cell_config(P))
    a = scene.arms["A"]
    assert a.rail == "front" and a.slide_lo < 0 < a.slide_hi
    q = a.q(scene.data)
    for k in range(400):
        a.set_slide(scene.data, 0.25 * min(1.0, k / 200))
        mujoco.mj_step(scene.model, scene.data)
    assert abs(a.slide(scene.data) - 0.25) < 0.003
    assert np.abs(a.q(scene.data) - q).max() < 0.01          # the arm held its pose
    # IK follows the carriage in the live data; at_slide asks from elsewhere.
    ik = IKSolver(scene.model, a, scene.data)
    p_live = ik.fk(a.home_q)[0]
    with ik.at_slide(0.0):
        p_home = ik.fk(a.home_q)[0]
    assert abs((p_live - p_home)[0] - a.slide(scene.data)) < 1e-6
    # The checker poses a carriage given as a sixth value.
    checker = CollisionChecker(scene.checker_model, scene.arms)
    tcp = checker.tcp_samples("A", with_slide(np.array([a.home_q]), [-0.1]))
    assert abs(tcp[0][0] - (p_home[0] - 0.1)) < 1e-6


def test_an_arm_on_a_rail_reaches_what_it_can_reach_from_somewhere_along_it():
    scene = build_scene(cell_config(P))
    maps = reach_maps_for_scene(scene)
    far_right_front = (0.45, -0.05, 0.012)
    assert maps["B"].reachable(far_right_front)
    assert not maps["C"].reachable(far_right_front)              # the other side of the table
    # The left arm of a rail leaves the rail's right end to the right arm,
    # which stands there in the way of its grasps (ReachMap.x_band).
    assert not maps["A"].reachable((0.47, -0.10, 0.012))
    assert maps["A"].reachable((-0.47, -0.10, 0.012))


def test_an_arm_travels_to_its_work_and_back():
    cfg = cell_config(P, objects=(cube("red", 0.2, -0.05),), fixtures=(plate("plate", -0.35, 0.0),))
    nodes = [{"id": "s1", "arm": "A", "skill": "pick", "args": {"obj": "red"}},
             {"id": "s2", "arm": "A", "skill": "place", "args": {"obj": "red", "target": "plate"}},
             {"id": "s3", "arm": "A", "skill": "home", "args": {}}]
    r, trace, _ = run(cfg, nodes, [["s1", "s2"], ["s2", "s3"]], ["on(red,plate)"])
    assert r.success and r.retries == 0
    xs = [e["x"] for e in trace.of_type("travel")]
    assert len(xs) == 2 and xs[0] > -0.05 and xs[1] < -0.15     # out to the cube, back to the plate


def test_an_idle_arm_moves_along_the_rail_out_of_the_way():
    # A's work is beside where B stands: B slides off along the rail.
    cfg = cell_config(P, objects=(cube("red", 0.35, -0.08),), fixtures=(plate("plate", 0.15, 0.05),))
    nodes = [{"id": "s1", "arm": "A", "skill": "pick", "args": {"obj": "red"}},
             {"id": "s2", "arm": "A", "skill": "place", "args": {"obj": "red", "target": "plate"}},
             {"id": "s3", "arm": "A", "skill": "home", "args": {}}]
    r, trace, scene = run(cfg, nodes, [["s1", "s2"], ["s2", "s3"]], ["on(red,plate)"])
    assert r.success
    assert any(e["arm"] == "B" and e.get("rail") and e["moves"] for e in trace.of_type("make_way"))
    a, b = scene.arms["A"], scene.arms["B"]
    gap = scene.cfg.rail("front").gap
    assert (b.mount.pos[0] + b.slide(scene.data)) - (a.mount.pos[0] + a.slide(scene.data)) >= gap - 1e-3


def test_four_arms_work_at_once():
    objs = (cube("c1", -0.42, -0.06), cube("c2", 0.42, -0.06), cube("c3", -0.42, 0.06),
            cube("c4", 0.42, 0.06))
    fx = (plate("p1", -0.05, -0.08), plate("p2", 0.12, -0.08), plate("p3", -0.12, 0.08),
          plate("p4", 0.05, 0.08))
    nodes, edges = [], []
    for arm, c, p in (("A", "c1", "p1"), ("B", "c2", "p2"), ("C", "c3", "p3"), ("D", "c4", "p4")):
        nodes += [{"id": f"{arm}1", "arm": arm, "skill": "pick", "args": {"obj": c}},
                  {"id": f"{arm}2", "arm": arm, "skill": "place", "args": {"obj": c, "target": p}}]
        edges.append([f"{arm}1", f"{arm}2"])
    goal = [f"on({c},{p})" for c, p in (("c1", "p1"), ("c2", "p2"), ("c3", "p3"), ("c4", "p4"))]
    r, _, _ = run(cell_config(P, objects=objs, fixtures=fx), nodes, edges, goal)
    assert r.success and r.sim_time < 14.0          # 9.4 s: all four at once
    r, _, _ = run(cell_config(P, objects=objs, fixtures=fx), nodes, edges, goal,
                  policy=RandomPolicy(1))
    assert r.success


def test_regions_are_places_nobody_holds():
    zs = regions(P)
    assert len(zs) == 9 and all(z.area and z.many for z in zs)
    cfg = scene_config(P, (cube("red", 0.0, -0.09),))
    assert not cfg.work_zones()                       # no leases, no leaving them after work
    scene = build_scene(cfg)
    coord = Coordinator(scene, TaskGraph(goal=[], nodes=[], edges=[]), RulePolicy(), Trace(),
                        concurrent=True)
    assert coord.preds.in_zone("red", "front_middle") and coord.preds.zone_free("front_middle")


def test_a_random_open_task_is_planned_in_code_and_done():
    from maroc.opentable.episode import run_open
    from maroc.opentable.tasks import random_task
    task = random_task(2, P)
    assert [r["kind"] for r in task.requirements] == ["goal", "goal"]
    r = run_open(task, P)
    assert r["success"] and r["status"] == "success"


def test_things_put_down_and_taken_away_keep_the_rest_as_it_was():
    from maroc.opentable.session import OpenTable
    table = OpenTable(P)
    name = table.add("cube", "red", 0.1, -0.05)
    assert name == "red_cube"
    second = table.add("cube", "red", -0.1, 0.05)
    assert second == "red_cube_2"
    # Move B's carriage, then rebuild: its place on the rail carries over.
    b = table.scene.arms["B"]
    b.set_slide(table.scene.data, 0.1)
    table._settle(1.5)
    x = b.slide(table.scene.data)
    assert abs(x - 0.1) < 0.005
    table.add("plate", "blue", -0.3, 0.0)
    assert abs(table.scene.arms["B"].slide(table.scene.data) - x) < 0.003
    table.remove(name)
    assert {t.name for t in table.things} == {"red_cube_2", "blue_plate"}
    assert table.free_at("cube", -0.3, 0.0) is not None        # on the plate: no room
    table.move("red_cube_2", 0.2, 0.0)
    p = table.scene.data.xpos[table.scene.model.body("red_cube_2").id]
    assert abs(p[0] - 0.2) < 0.005 and abs(p[1]) < 0.005


def test_the_planner_hears_of_rails_and_regions_only_where_there_are_some():
    from maroc.eval.layouts import handover_layout
    from maroc.orchestrator.checks import World
    from maroc.orchestrator.prompt import SYSTEM_PROMPT, describe_world, system_prompt
    from maroc.perception.predicates import PredicateEngine

    def world(cfg):
        scene = build_scene(cfg)
        reach = reach_maps_for_scene(scene)
        return World(scene, PredicateEngine(scene, reach), reach, concurrent=True)

    w = world(scene_config(P, (cube("red_cube", 0.1, -0.09),)))
    text, rules = describe_world(w), system_prompt(w)
    assert "on the front rail" in text and "Regions of the table" in text
    assert "in region front_middle" in text
    assert "ride on rails" in rules and "Regions are areas" in rules
    fixed = world(handover_layout(0))
    assert system_prompt(fixed) == SYSTEM_PROMPT
    assert "rail" not in describe_world(fixed) and "Shared zones:" in describe_world(fixed)


def test_a_thing_set_down_in_a_region_keeps_its_size_from_the_others():
    # A cube set down in a region beside a 6 cm block keeps clear of it
    # (library._free_spot: room by size where Zone.area).
    block = BoxObject("blue_block", (0.03, 0.015, 0.015), (-0.05, -0.09, 0.015))
    cfg = scene_config(P, (cube("red", 0.25, -0.09), block))
    nodes = [{"id": "s1", "arm": "B", "skill": "pick", "args": {"obj": "red"}},
             {"id": "s2", "arm": "B", "skill": "place", "args": {"obj": "red", "target": "front_middle"}},
             {"id": "s3", "arm": "B", "skill": "home", "args": {}}]
    r, _, scene = run(cfg, nodes, [["s1", "s2"], ["s2", "s3"]], ["in_zone(red,front_middle)"])
    assert r.success
    d, m = scene.data, scene.model
    gap = np.linalg.norm(d.xpos[m.body("red").id][:2] - d.xpos[m.body("blue_block").id][:2])
    assert gap >= math.hypot(0.015, 0.015) + math.hypot(0.03, 0.015)


def test_the_demo_server_takes_things_and_says_what_is_on_the_table():
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from maroc.opentable.server import Hub, make_handler
    from maroc.opentable.session import OpenTable

    class NoView:          # the API without OpenGL
        seq, camera, free = 0, "free", {}

        def wait_frame(self, seq, timeout=0.0):
            return 0, b""

        def set_camera(self, **kw):
            pass

    table = OpenTable(P)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(table, NoView(), Hub(table)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())

    try:
        assert post("/add", {"kind": "cube", "colour": "red", "x": 0.1, "y": -0.09})["name"] \
            == "red_cube"
        bad = post("/add", {"kind": "cube", "colour": "red", "x": 0.11, "y": -0.09})
        assert not bad["ok"] and "red_cube" in bad["error"]        # too close: says to what
        with urllib.request.urlopen(base + "/state") as r:
            state = json.loads(r.read())
        cube = next(t for t in state["things"] if t["name"] == "red_cube")
        assert cube["region"] == "front_middle" and len(state["regions"]) == 9
        assert post("/move", {"name": "red_cube", "x": -0.3, "y": 0.0})["ok"]
        assert post("/remove", {"name": "red_cube"})["ok"]
        assert not table.things
        assert not post("/instruct", {"text": " "})["ok"]
    finally:
        server.shutdown()


def test_anything_people_bring_goes_down_as_what_they_call_it():
    from maroc.opentable.session import OpenTable
    table = OpenTable(P)
    mug = table.add_custom("红色马克杯", "cylinder", (4.0, 7.0), "red", 0.1, -0.05)
    book = table.add_custom("一本书", "box", (15.0, 10.0, 2.0), "blue", -0.3, 0.0)
    things = {t.name: t for t in table.things}
    assert isinstance(things[mug], BoxObject) and things[mug].label == "红色马克杯"
    assert isinstance(things[book], Fixture)            # 10 cm wide: the jaws cannot close on it
    state = {t["name"]: t for t in table.describe()["things"]}
    assert state[mug]["shape"] == "cylinder" and abs(state[mug]["half"][0] - 0.02) < 1e-9
    assert table.free_at("cube", -0.3, 0.0) is not None


def test_a_tall_thing_is_gripped_high_and_moved():
    # A 7 cm mug someone brought (objects.custom): gripped TALL_GRIP below
    # its top (library.grip_height); gripped at its middle, the pregrasp put
    # the jaw tips at its rim and every grasp was turned down.
    from maroc.opentable import objects as O
    from maroc.skills import library as lib
    assert lib.grip_height(0.035) == 0.035 - lib.TALL_GRIP
    assert lib.grip_height(0.015) == lib.GRASP_Z_OFFSET           # cubes as before
    mug = O.custom("thing_1", "红色马克杯", "cylinder", (4.0, 7.0), "red", 0.3, -0.09)
    cfg = scene_config(P, (mug, plate("blue_plate", 0.05, -0.09)))
    nodes = [{"id": "s1", "arm": "B", "skill": "pick", "args": {"obj": "thing_1"}},
             {"id": "s2", "arm": "B", "skill": "place", "args": {"obj": "thing_1",
                                                                "target": "blue_plate"}},
             {"id": "s3", "arm": "B", "skill": "home", "args": {}}]
    r, _, _ = run(cfg, nodes, [["s1", "s2"], ["s2", "s3"]], ["on(thing_1,blue_plate)"])
    assert r.success and r.retries == 0


def _open_world(things):
    from maroc.orchestrator.checks import World
    from maroc.perception.predicates import PredicateEngine
    scene = build_scene(scene_config(P, things))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach, concurrent=True)


def _demo_things():
    from maroc.opentable import objects as O
    return (O.make("big_cube", "yellow", -0.25, 0.08, "yellow_big_cube"),
            O.make("cube", "red", 0.10, -0.09, "red_cube"),
            O.make("cube", "green", 0.30, 0.09, "green_cube"),
            O.make("plate", "blue", -0.30, -0.08, "blue_plate"),
            O.make("pad", "white", 0.05, 0.08, "white_pad"))


def test_the_translator_hears_of_the_tables_areas_in_chinese_and_english():
    # review-v10: each thing with its Chinese name and
    # size, the areas in one sentence front row first, rows and columns
    # too; the options in three ways of asking.
    from maroc.orchestrator.review import Cell, review_request, review_schema
    cell = Cell.from_world(_open_world(_demo_things()))
    text = review_request("把所有方块放到前排", cell)
    assert "red_cube is the red cube (红色方块, 3 cm)" in text
    assert "yellow_big_cube is the yellow large cube (黄色大方块, 4 cm)" in text
    assert "front row first: front_left (前排左边), front_middle (前排中间)" in text
    assert "center (中间), center_right (中排右边)" in text and "front_row (前排)" in text
    assert "is a shared zone" not in text

    def options(form):
        props = review_schema(cell, form)["properties"]["goal"]["items"]["properties"]
        return props["on"]["enum"]
    assert {"前排 / zone front_row (front_row)", "red cube / 红色方块 (red_cube)"} <= set(options(0))
    assert {"前排 / zone front_row (front_row)", "红色方块 / red cube (red_cube)"} <= set(options(1))
    assert {"zone front_row (front_row)", "red cube (red_cube)"} <= set(options(2))
    assert all(cell.name_of(o) in cell.places() for f in (0, 1, 2) for o in options(f))


def test_several_things_sent_onto_one_are_stacked_there_larger_ones_lower():
    from maroc.orchestrator.translate import targets
    from maroc.orchestrator.review import Cell
    cell = Cell.from_world(_open_world(_demo_things()))
    reqs = [{"kind": "goal", "object": o, "on": "white_pad"}
            for o in ("red_cube", "yellow_big_cube", "green_cube")]
    assert targets(reqs, cell) == {"yellow_big_cube": "white_pad",
                                   "green_cube": "yellow_big_cube", "red_cube": "green_cube"}


def test_a_stack_goes_where_it_is_said_to_or_else_where_it_stands():
    from maroc.orchestrator.review import HERE, Cell, ground
    cell = Cell.from_world(_open_world(_demo_things()))

    def reply(goal, on, objs, words):
        return {"goal": goal, "arms": [], "transfers": [],
                "towers": [{"words": words, "on": on, "bottom_to_top": objs}]}
    said = "把红色方块放到蓝色盘子上，再把绿色方块叠在红色方块上"
    kept, dropped = ground(reply([{"object": "red_cube", "on": "blue_plate"}], HERE,
                                 ["red_cube", "green_cube"], "再把绿色方块叠在红色方块上"),
                           said, cell)
    assert kept == [{"kind": "tower", "words": "再把绿色方块叠在红色方块上", "on": "blue_plate",
                     "objects": ["red_cube", "green_cube"]}]
    assert [d["why"] for d in dropped] == ["the object is in a stack"]
    # No place and no order said: larger ones lower, where the bottom one is.
    kept, _ = ground(reply([], HERE, ["red_cube", "yellow_big_cube", "green_cube"], "叠起来"),
                     "把所有方块叠起来", cell)
    assert kept[0]["objects"] == ["yellow_big_cube", "green_cube", "red_cube"]
    assert kept[0]["on"] == cell.start["yellow_big_cube"] == "back_left"


def test_b4_asks_the_open_table_in_several_ways_and_takes_what_most_say():
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.translate import TranslatePlanner
    world = _open_world(_demo_things())

    def asked(goal):
        return {"goal": goal, "arms": [], "transfers": [], "towers": []}
    plate, pad = (asked([{"object": "red_cube", "on": t}]) for t in ("blue_plate", "white_pad"))
    on_plate = [{"kind": "goal", "object": "red_cube", "on": "blue_plate"}]
    text = "把红色方块放到盘子上"
    client = ScriptedClient([pad, plate, plate])
    assert TranslatePlanner(client)._asked(text, world, "plan") == on_plate
    assert len(client.calls) == 3
    client = ScriptedClient([plate, plate])               # the first two agree
    assert TranslatePlanner(client)._asked(text, world, "plan") == on_plate
    assert len(client.calls) == 2
    client = ScriptedClient([asked([])] * 3 + [plate])    # nothing written down: asked again
    assert TranslatePlanner(client)._asked(text, world, "plan") == on_plate
    assert "Every instruction here asks" in client.calls[-1]["messages"][0]["content"]
    # The words say "plate", not "pad": the reply they support is taken.
    client = ScriptedClient([pad, plate, asked([])])
    assert TranslatePlanner(client)._asked(text, world, "plan") == on_plate
    # Words that name neither: no two agree, so the first.
    client = ScriptedClient([pad, plate, asked([])])
    assert TranslatePlanner(client)._asked("把红色方块放过去", world, "plan")[0]["on"] == "white_pad"


def test_the_words_name_the_things_and_areas_a_reply_sends_somewhere():
    from maroc.opentable import objects as O
    from maroc.orchestrator.review import Cell
    mug = O.custom("thing_1", "红色马克杯", "cylinder", (4.0, 7.0), "red", 0.3, -0.09)
    cell = Cell.from_world(_open_world((*_demo_things(), mug)))

    def goal(o, on):
        return [{"kind": "goal", "object": o, "on": on}]
    said = "把红色马克杯放到蓝色盘子上"
    assert cell.supports(goal("thing_1", "blue_plate"), said)
    assert not cell.supports(goal("red_cube", "blue_plate"), said)
    assert cell.supports(goal("yellow_big_cube", "white_pad"), "把最大的方块放到垫子上")
    assert cell.supports(goal("red_cube", "center"), "把红色方块放到桌子中间")
    assert not cell.supports(goal("red_cube", "front_middle"), "把红色方块放到桌子中间")
    assert cell.supports(goal("red_cube", "front_middle"), "把红色方块放到前排中间")
    assert cell.supports(goal("red_cube", "right_side"), "Put the red cube on the right")
    tower = [{"kind": "tower", "on": cell.start["yellow_big_cube"], "words": "叠起来",
              "objects": ["yellow_big_cube", "green_cube", "red_cube"]}]
    assert cell.supports(tower, "把所有方块叠起来")      # where it stands: no words needed
    assert not cell.supports([{**tower[0], "objects": ["yellow_big_cube", "thing_1"]}],
                             "把所有方块叠起来")


def test_a_thing_put_in_one_area_of_a_row_is_in_the_row():
    from maroc.coord.taskgraph import TaskGraph
    from maroc.orchestrator.review import Cell, objections
    cell = Cell.from_world(_open_world(_demo_things()))
    assert cell.parts["front_row"] == {"front_left", "front_middle", "front_right"}
    assert cell.parts["middle_column"] == {"front_middle", "center", "back_middle"}
    g = TaskGraph.from_dict({"goal": [], "edges": [["s1", "s2"]], "nodes": [
        {"id": "s1", "arm": "B", "skill": "pick", "args": {"obj": "red_cube"}},
        {"id": "s2", "arm": "B", "skill": "place", "args": {"obj": "red_cube",
                                                            "target": "front_left"}}]})
    asked = [{"kind": "goal", "object": "red_cube", "on": "front_row"}]
    assert objections(asked, g, cell) == []
    assert objections([{**asked[0], "on": "back_row"}], g, cell)


def test_rows_and_columns_are_offered_only_when_the_instruction_names_one():
    # Offered always, the middle row and column drew "the middle of the
    # table" to themselves.
    from maroc.orchestrator.review import Cell
    cell = Cell.from_world(_open_world(_demo_things()))
    said = cell.said("把长条放到桌子中间")
    assert said.lines == [] and "center" in said.zones and "center_row" not in said.zones
    assert "center_row" not in said.places() and "center_row" not in said.names()
    assert cell.said("把所有的东西都放到中间那一排").lines == ["center_row"]
    assert cell.said("把桌上所有东西都移到左边").lines == ["left_side"]
    assert cell.said("把方块都放到前排左边").lines == ["front_row", "left_side"]
    assert cell.said("Put everything in the back row.").lines == ["back_row"]
    assert len(cell.lines) == 6        # the cell itself keeps them all


# --- Duplo bricks on the open table ------------------------------

def _brick_things():
    from maroc.opentable import objects as O
    return (O.make("baseplate", "green", 0.0, 0.0, "green_baseplate"),
            O.make("brick", "red", 0.25, -0.08, "red_brick"),
            O.make("long_brick", "blue", -0.25, 0.08, "blue_long_brick"),
            O.make("brick", "yellow", 0.25, 0.08, "yellow_brick"))


def test_bricks_and_a_baseplate_are_things_people_can_put_down():
    from maroc.opentable import objects as O
    from maroc.sim import bricks as B
    things = _brick_things()
    assert things[0].studs == (6, 6) and things[1].studs == (2, 2) and things[2].studs == (4, 2)
    assert O.zh_name("blue_long_brick") == "蓝色长乐高" and O.zh_name("green_baseplate") == "绿色底板"
    assert O.words(things[0]) == (r"底板|\bbaseplates?\b",)
    scene = build_scene(scene_config(P, things))
    assert B.latch_name("red_brick", "green_baseplate") in {
        scene.model.equality(i).name for i in range(scene.model.neq)}


def test_bricks_sent_onto_a_baseplate_go_side_by_side_on_their_own_studs():
    from maroc.orchestrator.checks import SymbolicSim
    from maroc.orchestrator.review import Cell
    from maroc.orchestrator.translate import brick_spots, targets
    from maroc.sim import bricks as B
    world = _open_world(_brick_things())
    reqs = [{"kind": "goal", "object": o, "on": "green_baseplate"}
            for o in ("red_brick", "blue_long_brick")]
    reqs.append({"kind": "goal", "object": "yellow_brick", "on": "blue_long_brick"})
    tgt = targets(reqs, Cell.from_world(world))
    assert tgt == {"red_brick": "green_baseplate", "blue_long_brick": "green_baseplate",
                   "yellow_brick": "blue_long_brick"}          # side by side, not stacked
    spots = brick_spots(tgt, SymbolicSim(world))
    red = B.cells((2, 2), spots["red_brick"])
    blue = B.cells((4, 2), spots["blue_long_brick"])
    assert not red & blue and all(0 <= i < 6 and 0 <= j < 6 for i, j in red | blue)
    assert spots["yellow_brick"] == (1, 0, 0, 0)                # centred on the 2x4


def test_a_random_brick_task_is_planned_in_code_and_done():
    from maroc.opentable.episode import run_open
    from maroc.opentable.tasks import lego_task
    task = lego_task(27, P)
    assert task.meta["ask"] == "onto" and task.goal(scene_config(P, task.things))[0].startswith(
        "connected(")
    r = run_open(task, P)
    assert r["success"] and r["status"] == "success"


def test_the_demo_keeps_snapped_bricks_snapped_when_the_table_changes():
    from maroc.opentable.session import OpenTable
    from maroc.sim import bricks as B
    table = OpenTable(P)
    table.add("baseplate", "green", 0.0, 0.0)
    table.add("brick", "red", 0.25, -0.08)
    scene = table.scene
    p, yaw = B.lattice_pose(scene, "green_baseplate", "red_brick", (2, 2, 0, 0))
    j = scene.model.joint("red_brick/free")
    qa = scene.model.jnt_qposadr[j.id]
    scene.data.qpos[qa:qa + 3] = p
    scene.data.qpos[qa + 3:qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    mujoco.mj_forward(scene.model, scene.data)
    B.latch(scene, B.fit(scene, "red_brick", "green_baseplate"))
    table.add("cube", "blue", -0.25, 0.08)                      # rebuilt: still snapped
    assert B.connected(table.scene, "red_brick", "green_baseplate")
    table.move("red_brick", 0.25, -0.08)                        # moved by hand: comes off
    assert not B.connected(table.scene, "red_brick", "green_baseplate")


def test_b4_keeps_only_the_things_the_words_name_when_they_name_some_by_kind():
    # b4-v6: "all the bricks" written down with the purple cube.
    from maroc.opentable import objects as O
    from maroc.orchestrator.review import Cell
    from maroc.opentable.zeroshot import things_of
    assert O.words(O.make("long_brick", "red", 0, 0, "red_long_brick")) == (r"乐高|\bbricks?\b",)
    cell = Cell.from_world(_open_world(things_of("lego")))
    every = [{"kind": "goal", "object": o, "on": "green_baseplate"}
             for o in ("red_brick", "yellow_brick", "blue_long_brick", "orange_long_brick",
                       "purple_cube")]
    kept = cell.pruned(every, "把所有的乐高都放到底板上")
    assert [r["object"] for r in kept] == ["red_brick", "yellow_brick", "blue_long_brick",
                                           "orange_long_brick"]
    assert cell.pruned(every, "把桌上所有东西都放到底板上") is None     # no thing named by kind
    assert cell.pruned(every[:2], "把红色和黄色的乐高都放到底板上") is None  # nothing left out
    tower = [{"kind": "tower", "on": "green_baseplate", "bottom_to_top": ["red_brick", "purple_cube",
             "yellow_brick"], "objects": ["red_brick", "purple_cube", "yellow_brick"]}]
    assert cell.pruned(tower, "把乐高叠成一座塔") == [
        {"kind": "tower", "on": "green_baseplate", "objects": ["red_brick", "yellow_brick"],
         "bottom_to_top": ["red_brick", "yellow_brick"]}]


def test_bricks_go_in_the_part_of_the_plate_or_beside_the_brick_asked_for():
    from maroc.sim import bricks as B
    plate = (6, 6)
    for part in B.PARTS:
        spot = B.plate_spots(plate, [("a", (2, 2))], wants={"a": {"where": part}})["a"]
        assert B.in_part(plate, (2, 2), spot, part), part
    assert B.plate_spots(plate, [("a", (2, 2))], wants={"a": {"where": "back right"}}) == {
        "a": (4, 4, 0, 0)}                                       # as far into the corner as it goes
    s = B.plate_spots(plate, [("a", (2, 2)), ("b", (2, 2))], wants={"b": {"beside": "a"}})
    assert B.touching(B.cells((2, 2), s["a"]), B.cells((2, 2), s["b"]))
    s = B.plate_spots(plate, [("b", (2, 2))], taken={(0, 0), (1, 0), (0, 1), (1, 1)},
                      wants={"b": {"beside": "a"}}, fixed={"a": {(0, 0), (1, 0), (0, 1), (1, 1)}})
    assert B.touching({(0, 0), (1, 0), (0, 1), (1, 1)}, B.cells((2, 2), s["b"]))
    # Nothing asked: as before review-v11.
    assert B.plate_spots(plate, [("a", (2, 2)), ("b", (2, 2))]) == {"a": (0, 2, 0, 0),
                                                                    "b": (3, 2, 0, 0)}


def test_a_plate_part_and_a_brick_beside_are_kept_only_where_the_words_say_so():
    from maroc.orchestrator.review import Cell, ground
    from maroc.opentable.zeroshot import things_of
    cell = Cell.from_world(_open_world(things_of("lego")))

    def goals(text, **kw):
        reply = {"goal": [{"object": "red_brick", "on": "green_baseplate", "where": "", "beside": "",
                           **kw}], "arms": [], "transfers": [], "towers": []}
        return ground(reply, text, cell)[0]
    assert goals("把红色乐高压在底板的左后角", where="back left")[0]["where"] == "back left"
    assert "where" not in goals("把红色乐高放到底板上", where="back")[0]      # a bare 上 is "on"
    assert goals("把红色乐高挨着黄色乐高放", beside="yellow_brick")[0]["beside"] == "yellow_brick"
    assert "beside" not in goals("把红色乐高放到底板上", beside="yellow_brick")[0]


def test_a_stack_of_all_of_a_kind_written_down_empty_holds_them_all():
    # review-v11: "把所有乐高叠起来" came back as a tower listing no brick.
    from maroc.orchestrator.review import HERE, Cell, ground
    from maroc.opentable.zeroshot import things_of
    cell = Cell.from_world(_open_world(things_of("lego3")))
    reply = {"goal": [], "arms": [], "transfers": [],
             "towers": [{"words": "把所有乐高叠起来", "on": HERE, "bottom_to_top": []}]}
    kept, _ = ground(reply, "把所有乐高叠起来", cell)
    assert [r["kind"] for r in kept] == ["tower"]
    assert set(kept[0]["objects"]) == {"blue_brick", "green_brick", "yellow_long_brick"}
    assert kept[0]["objects"][0] == "yellow_long_brick"                      # larger lower
    reply["towers"][0]["words"] = "把所有乐高放到底板上"                      # no stacking said
    assert ground(reply, "把所有乐高放到底板上", cell)[0] == []


def test_a_table_without_a_baseplate_is_asked_as_before():
    from maroc.orchestrator.review import Cell, review_schema, review_system
    cell = Cell.from_world(_open_world(_demo_things()))
    assert not cell.plates and "Duplo" not in review_system(cell)
    assert set(review_schema(cell)["properties"]["goal"]["items"]["properties"]) == {"object", "on"}
    plates = Cell.from_world(_open_world(_brick_things()))
    assert "Duplo baseplate" in review_system(plates)
    assert {"where", "beside"} <= set(
        review_schema(plates)["properties"]["goal"]["items"]["properties"])
