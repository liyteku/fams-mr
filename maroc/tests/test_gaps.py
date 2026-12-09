"""B4 checks a reply against the instruction's own words:
every brick the words name by colour must be in the reply, and a brick the
words put at the left or right of the baseplate, on the plate itself, must
have that side in its "where" (review.coverage_gaps). In the three-arm brick
cell a reply with gaps is asked once more with them named, and the goal
entries of the bricks named are taken from the second reply if that leaves
fewer gaps (b4-v9)."""

import json

from maroc.eval.tasks import BRIDGE_SPOTS, TASKS
from maroc.llm.scripted import ScriptedClient
from maroc.orchestrator.review import coverage_gaps, ground, named_bricks, plate_sides
from maroc.orchestrator.translate import TranslatePlanner
from tests.test_layers import _bridge_reply, _cell, _reply, _wall_reply, _world

BRIDGE = TASKS["lego_bridge"].instruction
WALL = TASKS["lego_wall"].instruction


def _sides(text: str, task: str = "lego_wall") -> dict[str, set[str]]:
    return {b: set(s) for b, s in plate_sides(text, _cell(task)).items()}


def _gaps(reply: dict, text: str, task: str) -> list[str]:
    cell = _cell(task)
    kept, _ = ground(reply, text, cell, layers=True)
    return coverage_gaps(kept, text, cell)


def test_a_brick_is_named_by_its_colour_and_a_plate_of_that_colour_is_not():
    cell = _cell("lego_bridge")
    for text, named in (("在绿色底板上把绿色积木压在右边", ["green_brick"]),
                        ("Put the green 2x2 on the green baseplate, the blue one left",
                         ["green_brick", "blue_brick"]),
                        ("绿的在右，蓝的在左", ["green_brick", "blue_brick"])):
        assert [b for _, _, b in named_bricks(text, cell)] == named, text


def test_the_sides_the_words_give_each_brick():
    assert _sides(BRIDGE, "lego_bridge") == {"blue_brick": {"left"}, "green_brick": {"right"}}
    assert _sides(WALL) == {"red_brick": {"left"}, "blue_brick": {"right"},
                            "yellow_brick": {"left"}, "green_brick": {"right"}}
    assert _sides("bottom layer is the long red brick on the left butted up against the small "
                  "blue one on the right") == {"red_brick": {"left"}, "blue_brick": {"right"}}
    assert _sides("下层左边红色长条、右边蓝色小方块") == {"red_brick": {"left"},
                                                          "blue_brick": {"right"}}


def test_spans_pairs_ends_and_another_bricks_side_are_no_side_of_the_plate():
    for text in ("从左到右依次是红色和蓝色积木", "红色和蓝色积木一左一右", "红色积木沿左右方向放",
                 "黄色积木叠在红色积木的左端", "黄色小积木压在红色的左头上",
                 "把黄色积木放在红色积木左边", "从最左边砌到最右边：红色、蓝色",
                 "the red and blue bricks run from left to right",
                 "put the yellow brick to the left of the red one",
                 "the yellow one sits over the left end of the red one"):
        assert _sides(text) == {}, text


def test_a_reply_that_leaves_out_a_side_or_a_brick_has_gaps():
    # The bridge's own words, replied without the piers' places, and
    # with them.
    bare = _reply(("blue_brick", "base", "", 0), ("green_brick", "base", "", 0),
                  ("red_brick", "blue_brick", "", 1))
    gaps = _gaps(bare, BRIDGE, "lego_bridge")
    assert [g.split(":")[0] for g in gaps] == ["blue_brick", "green_brick"]
    assert '"where": ""' in gaps[0] and "最左边" in gaps[0]
    assert _gaps(_bridge_reply(), BRIDGE, "lego_bridge") == []
    # "middle" for a brick the words put at the left (d05).
    text = "下层：红色长积木靠左边，蓝色小积木靠右边，挨在一起。上层：黄色小积木在左，绿色长积木在右"
    middle = _reply(("red_brick", "base", "middle", 0), ("blue_brick", "base", "middle", 0),
                    ("yellow_brick", "red_brick", "", 1), ("green_brick", "blue_brick", "", 1))
    assert {g.split(":")[0] for g in _gaps(middle, text, "lego_wall")} == {"red_brick",
                                                                         "blue_brick"}
    # A brick never mentioned (d07), and one only rested on (h13).
    two = _reply(("red_brick", "base", "left", 0), ("blue_brick", "base", "right", 0))
    assert {g.split(":")[0] for g in _gaps(two, WALL, "lego_wall")} == {"yellow_brick",
                                                                      "green_brick"}
    deck = _reply(("red_brick", "blue_brick", "", 1), ("green_brick", "base", "right", 0))
    gaps = _gaps(deck, BRIDGE, "lego_bridge")
    assert len(gaps) == 1 and gaps[0].startswith("blue_brick") and "no goal entry" in gaps[0]
    # Bricks above the plate's own top are not held to a side.
    assert _gaps(_wall_reply(), WALL, "lego_wall") == []


def test_b4_asks_again_with_the_gaps_and_takes_the_bricks_it_fixed():
    bare = _reply(("blue_brick", "base", "", 0), ("green_brick", "base", "", 0),
                  ("red_brick", "blue_brick", "", 1))
    # The second reply fixes the piers but drops the deck's layer: only the
    # piers' entries are taken from it.
    second = _reply(("blue_brick", "base", "left", 0), ("green_brick", "base", "right", 0),
                    ("red_brick", "blue_brick", "", 0))
    client = ScriptedClient([json.dumps(bare), json.dumps(second)])
    graph = TranslatePlanner(client, dry_run=False).plan(BRIDGE, _world("lego_bridge"))
    places = {n.args["obj"]: (n.args["target"], tuple(n.args["at"]))
              for n in graph.nodes if n.type == "skill" and n.skill == "place"}
    assert places == {o: ("base", at) for o, at in BRIDGE_SPOTS.items()}
    asked = client.calls[1]["messages"]
    assert [m["role"] for m in asked] == ["user", "assistant", "user"]
    assert "blue_brick" in asked[2]["content"] and "green_brick" in asked[2]["content"]


def test_b4_keeps_the_first_reply_when_the_second_fixes_nothing():
    bare = _reply(("blue_brick", "base", "", 0), ("green_brick", "base", "", 0),
                  ("red_brick", "blue_brick", "", 1))
    client = ScriptedClient([json.dumps(bare), json.dumps(bare)])
    graph = TranslatePlanner(client, dry_run=False).plan(BRIDGE, _world("lego_bridge"))
    assert len(client.calls) == 2
    places = {n.args["obj"]: tuple(n.args["at"])
              for n in graph.nodes if n.type == "skill" and n.skill == "place"}
    assert places["blue_brick"] != BRIDGE_SPOTS["blue_brick"]


def _open(scene: str):
    from maroc.opentable.zeroshot import things_of
    from tests.test_opentable import _open_world
    return _open_world(things_of(scene))


def test_front_back_and_corners_are_sides_too_but_not_when_or_which_arm():
    # review-v15: the near and far side of the plate as well.
    assert _sides("先把红色积木压到底板上，然后把蓝色积木放在底板右边") == {"blue_brick": {"right"}}
    assert _sides("红色积木靠左放，前后居中") == {"red_brick": {"left"}}
    assert _sides("把蓝色积木放在底板后面，红色积木放在底板前面") == {"blue_brick": {"back"},
                                                                    "red_brick": {"front"}}
    assert _sides("把蓝色积木放在红色积木前面") == {}
    assert _sides("把黄色积木放到底板的上半部分") == {"yellow_brick": {"back"}}
    assert _sides("把黄色积木放到底板的右后角") == {"yellow_brick": {"right", "back"}}
    assert _sides("把黄色积木放在底板左上角") == {"yellow_brick": {"left", "back"}}
    assert _sides("让前面的机械臂把红色积木放到底板上") == {}
    assert _sides("Put the red brick at the back of the plate") == {"red_brick": {"back"}}
    assert _sides("Put the red brick back on the plate") == {}
    assert _sides("Put the yellow brick in front of the red one") == {}
    assert _sides("Centre the red brick front to back on the plate") == {}
    # The table's side is not the plate's.
    assert _sides("把红色积木移到桌子左边") == {}


def test_front_and_back_said_together_are_no_part_of_the_plate():
    text = "蓝色积木压在底板最左边，前后居中"
    reply = _reply(("blue_brick", "base", "front left", 0))
    kept, dropped = ground(reply, text, _cell("lego_bridge"), layers=True)
    assert "where" not in kept[0] and dropped[0]["where"] == "front left"
    kept, _ = ground(reply, "蓝色积木压在底板左前角", _cell("lego_bridge"), layers=True)
    assert kept[0]["where"] == "front left"
    gaps = coverage_gaps(ground(reply, text, _cell("lego_bridge"), layers=True)[0], text,
                         _cell("lego_bridge"))
    assert len(gaps) == 1 and gaps[0].startswith("blue_brick") and '"where": ""' in gaps[0]


def test_on_the_open_table_a_brick_named_as_a_place_or_to_leave_be_need_not_move():
    from maroc.orchestrator.review import Cell
    cell = Cell.from_world(_open("lego"))
    yellow = [{"kind": "goal", "object": "yellow_brick", "on": "green_baseplate"}]
    assert coverage_gaps(yellow, "把黄色乐高压到底板上，放在红色乐高旁边", cell) == []
    assert coverage_gaps(yellow, "Put the yellow brick on the plate next to the red brick",
                         cell) == []
    assert coverage_gaps(yellow, "除了红色乐高，把黄色乐高也放到底板上", cell) == []
    gaps = coverage_gaps(yellow, "把黄色乐高压到底板上，红色乐高挨着它", cell)
    assert [g.split(":")[0] for g in gaps] == ["red_brick"]


def test_b4_asks_the_open_table_again_with_the_gaps_after_the_vote():
    world = _open("lego4")
    text = "把绿色乐高压到底板中间，红色乐高挨着它"

    def asked(*goals):
        return json.dumps({"goal": [dict(g) for g in goals], "arms": [], "transfers": [],
                           "towers": []})
    green = {"object": "green_brick", "on": "blue_baseplate", "where": "middle", "beside": ""}
    red = {"object": "red_brick", "on": "blue_baseplate", "where": "", "beside": "green_brick"}
    client = ScriptedClient([asked(green), asked(green), asked(green, red)])
    got = TranslatePlanner(client)._asked(text, world, "plan")
    assert {r["object"] for r in got if r["kind"] == "goal"} == {"green_brick", "red_brick"}
    assert len(client.calls) == 3
    third = client.calls[2]["messages"]
    assert [m["role"] for m in third] == ["user", "assistant", "user"]
    assert third[1]["content"] == asked(green) and "red_brick" in third[2]["content"]
    # The reply asked again is asked in the way the one voted for was.
    assert third[0]["content"] == client.calls[0]["messages"][0]["content"]
