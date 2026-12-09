"""B4 builds bridges and walls. Asked with each brick's layer
(review-v13), the requirements say which bricks go above a baseplate's own
top and which the words lay across others; code places them layer by layer
(bricks.upper_spots), the plate's own top flush where that lets the bricks
above rest on more of it, and presses each on with the plate as its
place's target (b4-v8)."""

import json
from dataclasses import replace

from maroc.eval.tasks import BRIDGE_SPOTS, TASKS, WALL_SPOTS
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.checks import World
from maroc.orchestrator.review import LAYER_LINE, Cell, Reviewer, ground
from maroc.orchestrator.translate import TranslatePlanner
from maroc.perception.predicates import PredicateEngine
from maroc.sim import bricks as B
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene

PLATE = (6, 6)
BRIDGE = TASKS["lego_bridge"].instruction
WALL = TASKS["lego_wall"].instruction


def _cell(task: str) -> Cell:
    return Cell.from_config(build_scene(TASKS[task].layout(100)).cfg)


def _world(task: str, seed: int = 100) -> World:
    spec = TASKS[task]
    scene = build_scene(spec.layout(seed))
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach, concurrent=True,
                 hooks=spec.world_hooks)


def _reply(*goals, towers=()) -> dict:
    """goals: (object, on, where, layer); towers: (words, on, bottom to top)."""
    return {"goal": [{"object": o, "on": on, "where": where, "beside": "", "layer": layer}
                     for o, on, where, layer in goals],
            "arms": [], "transfers": [],
            "towers": [{"words": w, "on": on, "bottom_to_top": list(objs)}
                       for w, on, objs in towers]}


def _wall_reply(green_on: str = "base") -> dict:
    return _reply(("red_brick", "base", "left", 0), ("blue_brick", "base", "right", 0),
                  ("yellow_brick", "base", "left", 1), ("green_brick", green_on, "right", 1))


def _bridge_reply(red_on: str = "blue_brick") -> dict:
    return _reply(("blue_brick", "base", "left", 0), ("green_brick", "base", "right", 0),
                  ("red_brick", red_on, "", 1))


# --- Places above the plate's own top ----------------------------------------------


def test_a_deck_is_laid_across_its_piers():
    piers = {b: ((2, 2), BRIDGE_SPOTS[b]) for b in ("blue_brick", "green_brick")}
    for deck in (B.Upper("red_brick", (4, 2), on="blue_brick", across=True),
                 B.Upper("red_brick", (4, 2), on="green_brick", across=True),
                 B.Upper("red_brick", (4, 2), layer=1, across=True),
                 B.Upper("red_brick", (4, 2), layer=1)):
        assert B.upper_spots(PLATE, piers, [deck]) == {"red_brick": BRIDGE_SPOTS["red_brick"]}, deck


def test_a_wall_s_upper_course_lies_over_the_joint_below():
    below = {"red_brick": ((4, 2), WALL_SPOTS["red_brick"]),
             "blue_brick": ((2, 2), WALL_SPOTS["blue_brick"])}
    want = {o: WALL_SPOTS[o] for o in ("yellow_brick", "green_brick")}
    for yellow, green in (
            (B.Upper("yellow_brick", (2, 2), layer=1, where="left", across=True),
             B.Upper("green_brick", (4, 2), layer=1, where="right", across=True)),
            (B.Upper("yellow_brick", (2, 2), on="red_brick", across=True),
             B.Upper("green_brick", (4, 2), on="blue_brick", across=True)),
            (B.Upper("yellow_brick", (2, 2), layer=1, where="left"),
             B.Upper("green_brick", (4, 2), layer=1, across=True))):
        assert B.upper_spots(PLATE, below, [yellow, green]) == want, (yellow, green)


def test_a_brick_on_one_brick_is_centred_on_it_as_before():
    below = {"blue_brick": ((2, 2), (2, 2, 0, 0))}
    got = B.upper_spots(PLATE, below, [B.Upper("red_brick", (2, 2), on="blue_brick")])
    assert got == {"red_brick": B.stacked_spot((2, 2, 0, 0), (2, 2), (2, 2),
                                               B.stack_spot((2, 2), (2, 2)))}
    # With nothing under where it must go, there is no place.
    assert B.upper_spots(PLATE, {}, [B.Upper("red_brick", (2, 2), layer=1)]) is None


def test_a_2x4_asked_for_a_side_lies_unturned():
    # By its middle, the 2x4 was turned to bring its middle a stud further left.
    assert B.part_score(PLATE, (4, 2), (0, 2, 0, 0), "left") == \
        B.part_score(PLATE, (4, 2), (0, 1, 0, 1), "left")
    assert B.plate_spots(PLATE, [("red", (4, 2))], wants={"red": {"where": "left"}}) == {
        "red": (0, 2, 0, 0)}
    # 2x2s go as before (test_opentable: as far into the corner as it goes).
    assert B.plate_spots(PLATE, [("a", (2, 2))], wants={"a": {"where": "back right"}}) == {
        "a": (4, 4, 0, 0)}


def test_a_course_goes_flush_where_the_bricks_above_rest_on_more_of_it():
    bricks = [("red_brick", (4, 2)), ("blue_brick", (2, 2))]
    wants = {"red_brick": {"where": "left"}, "blue_brick": {"where": "right"}}
    apart = B.plate_spots(PLATE, bricks, wants=wants)
    flush = B.plate_spots(PLATE, bricks, wants=wants, gaps=(0,))
    assert apart == {"red_brick": (0, 1, 0, 1), "blue_brick": (4, 2, 0, 0)}   # a stud apart
    assert flush == {"red_brick": (0, 2, 0, 0), "blue_brick": (4, 2, 0, 0)}
    above = [B.Upper("yellow_brick", (2, 2), layer=1, where="left", across=True),
             B.Upper("green_brick", (4, 2), layer=1, where="right", across=True)]

    def strain(spots):
        placed = {o: (dict(bricks)[o], s) for o, s in spots.items()}
        return B.strain(placed, above, B.upper_spots(PLATE, placed, above))
    assert strain(flush) < strain(apart)


# --- What the reviewer keeps (review-v13) ------------------------------------------


def test_a_brick_s_layer_and_across_are_kept_and_a_layer_beside_is_on_the_plate():
    kept, dropped = ground(_wall_reply("yellow_brick"), WALL, _cell("lego_wall"), layers=True)
    goals = {r["object"]: r for r in kept}
    assert goals["yellow_brick"] == {"kind": "goal", "object": "yellow_brick", "on": "base",
                                     "where": "left", "layer": 1, "across": True}
    # "green on yellow, layer 1": in yellow's layer, it cannot rest on yellow.
    assert goals["green_brick"] == {"kind": "goal", "object": "green_brick", "on": "base",
                                    "where": "right", "layer": 1, "across": True}
    assert [d["kind"] for d in dropped if d["object"] == "green_brick"] == ["on"]
    assert goals["red_brick"] == {"kind": "goal", "object": "red_brick", "on": "base",
                                  "where": "left"}
    # Asked without layers: as in v12.
    plain = ground(_wall_reply(), WALL, _cell("lego_wall"))[0]
    assert all("layer" not in r and "across" not in r for r in plain)


def test_a_layer_more_than_one_up_is_one_up_and_none_is_one_up():
    for layer in (2, 0):
        reply = _bridge_reply()
        reply["goal"][2]["layer"] = layer
        kept, _ = ground(reply, BRIDGE, _cell("lego_bridge"), layers=True)
        red = next(r for r in kept if r["object"] == "red_brick")
        assert red["on"] == "blue_brick" and red.get("layer", 1) == 1 and red["across"], layer


def test_a_brick_is_laid_across_only_where_the_words_say_so():
    text = "蓝色积木压在底板左边，绿色积木压在右边，再在蓝色积木上面放红色积木，搭成两层"
    kept, _ = ground(_bridge_reply(), text, _cell("lego_bridge"), layers=True)
    red = next(r for r in kept if r["object"] == "red_brick")
    assert red["layer"] == 1 and "across" not in red


def test_a_wall_written_as_one_stack_is_no_stack():
    reply = _wall_reply()
    reply["towers"] = [{"words": WALL, "on": "base", "bottom_to_top": objs} for objs in (
        ["red_brick", "blue_brick", "yellow_brick", "green_brick"], ["red_brick", "blue_brick"])]
    kept, dropped = ground(reply, WALL, _cell("lego_wall"), layers=True)
    assert not [r for r in kept if r["kind"] == "tower"]
    assert len([d for d in dropped if d["kind"] == "tower"]) == 2
    # A stack whose layers go up one by one stays.
    text = "在底板上叠一座三层塔：红色在最下层，黄色在中间，绿色在最上层"
    reply = _reply(("red_brick", "base", "", 0), ("yellow_brick", "red_brick", "", 1),
                   ("green_brick", "yellow_brick", "", 2),
                   towers=[("叠一座三层塔", "base", ["red_brick", "yellow_brick", "green_brick"])])
    kept, _ = ground(reply, text, _cell("lego_wall"), layers=True)
    assert [r["objects"] for r in kept if r["kind"] == "tower"] == [
        ["red_brick", "yellow_brick", "green_brick"]]


def test_a_stack_with_a_brick_laid_across_goes_and_its_bricks_keep_their_places():
    text = "搭一座桥：蓝色积木压在底板左边，绿色积木压在右边，红色积木横跨在它们上面"
    reply = _reply(("green_brick", "base", "right", 0), ("red_brick", "blue_brick", "", 1),
                   towers=[("红色积木横跨在它们上面", "base", ["blue_brick", "red_brick"])])
    kept, dropped = ground(reply, text, _cell("lego_bridge"), layers=True)
    assert not [r for r in kept if r["kind"] == "tower"]
    goals = {r["object"]: r["on"] for r in kept}
    assert goals == {"green_brick": "base", "red_brick": "blue_brick", "blue_brick": "base"}


def test_layers_are_asked_only_by_b4_always_in_the_brick_cell_else_by_the_words():
    # review-v14: in the three-arm brick cell always; on the open table
    # (a cell with notes) only where the words speak of layers or of a
    # brick across others.
    station = _cell("lego_wall")
    table = replace(station, notes={"base": "底板"})
    reply = json.dumps(_wall_reply())
    for cell, text, layers, asked in (
            (station, WALL, True, True), (station, WALL, False, False),
            (station, "把红色积木放到底板左边", True, True),
            (table, "把红色积木放到底板左边", True, False),
            (table, "红色积木一头搭在蓝色上，一头搭在绿色上", True, True),
            (table, WALL, True, True)):
        client = ScriptedClient([reply])
        Reviewer(client).asked(text, cell, layers=layers)
        goal = client.calls[0]["schema"]["properties"]["goal"]["items"]["properties"]
        assert ("layer" in goal) is asked and (LAYER_LINE in client.calls[0]["system"]) is asked
    # Asked both ways, a reviewer keeps the two replies apart.
    client = ScriptedClient([reply, reply])
    rv = Reviewer(client)
    rv.asked(WALL, station)
    rv.asked(WALL, station, layers=True)
    assert len(client.calls) == 2


# --- B4's plans ---------------------------------------------------------------------


def _places(task: str, reply: dict, instruction: str):
    world = _world(task)
    graph = TranslatePlanner(ScriptedClient([json.dumps(reply)]), dry_run=False).plan(
        instruction, world)
    return {n.args["obj"]: (n.args["target"], tuple(n.args["at"]))
            for n in graph.nodes if n.type == "skill" and n.skill == "place"}


def test_b4_builds_the_bridge_from_a_deck_on_one_pier():
    text = ("用两块 2×2 积木当桥墩：蓝色的压在底板最左边，绿色的压在最右边，前后都居中；"
            "再把红色 2×4 积木架在两个桥墩上，搭成一座桥。")
    for pier in ("blue_brick", "green_brick"):
        assert _places("lego_bridge", _bridge_reply(pier), text) == {
            o: ("base", at) for o, at in BRIDGE_SPOTS.items()}, pier


def test_b4_lays_the_wall_with_its_bottom_course_flush():
    assert _places("lego_wall", _wall_reply("yellow_brick"), WALL) == {
        o: ("base", at) for o, at in WALL_SPOTS.items()}
