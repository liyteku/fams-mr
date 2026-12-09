"""Zero-shot instructions on the open table: a few scenes,
instructions in plain Chinese that no task was written for, and what must
be true afterwards (the answer key, written down here and never shown to
a planner). The planner is L3 (the LLM writes the plan) or B4 (the LLM
writes down what is asked, code plans); each instruction is planned and
carried out from the scene as set up, and judged on the answer key.

    .venv/bin/python -m maroc.opentable.zeroshot --planner llm translate \\
        --llm-model qwen3.5:4b --llm-think off --out runs/zeroshot.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from maroc.agents.rule import RulePolicy
from maroc.coord.executor import Coordinator
from maroc.opentable import objects as O
from maroc.opentable.cell import regions, scene_config
from maroc.opentable.layout import CellParams
from maroc.orchestrator.checks import World
from maroc.orchestrator.planner import PlanningFailed
from maroc.perception.predicates import PredicateEngine
from maroc.sim.bricks import studded
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene
from maroc.trace import Trace

SCENES = {
    # The demo's table (server.demo_scene).
    "demo": (("plate", "blue", -0.30, 0.0), ("cube", "red", 0.25, -0.08),
             ("cube", "green", -0.05, 0.08), ("big_cube", "yellow", 0.40, 0.07),
             ("can", "orange", -0.45, -0.07), ("bar", "purple", 0.05, -0.06),
             ("pad", "white", 0.30, 0.01)),
    # Three cubes, three plates of their colours, apart and mixed up.
    "colours": (("cube", "red", 0.38, 0.08), ("cube", "green", -0.40, -0.08),
                ("cube", "blue", 0.05, 0.09), ("plate", "red", -0.33, 0.06),
                ("plate", "green", 0.30, -0.05), ("plate", "blue", -0.02, -0.08)),
    # Something people brought (objects.custom), beside a thing of its colour.
    "mug": (("custom", "红色马克杯", "cylinder", (4.0, 7.0), "red", 0.30, -0.08),
            ("cube", "red", 0.05, -0.09), ("plate", "blue", -0.30, 0.0),
            ("pad", "white", 0.10, 0.08)),
    # A table no instruction was written for while the planners were worked
    # on: the held-out set's.
    "market": (("big_cube", "blue", -0.35, 0.08), ("cube", "red", 0.10, -0.10),
               ("cube", "green", 0.35, 0.10), ("can", "yellow", -0.10, 0.10),
               ("plate", "white", 0.15, 0.03), ("pad", "black", -0.38, -0.08),
               ("puck", "orange", 0.42, -0.08), ("block", "pink", -0.15, -0.10)),
    # Things for a tower, spread over the table.
    "tower": (("big_cube", "yellow", -0.40, 0.08), ("cube", "green", 0.40, -0.08),
              ("cube", "red", 0.10, 0.09), ("pad", "white", -0.05, -0.07),
              ("puck", "black", 0.30, 0.07)),
    # Duplo bricks: a baseplate in the middle, three bricks and
    # a long one about it, and a cube that is not a brick.
    "lego": (("baseplate", "green", 0.0, 0.0), ("brick", "red", 0.30, -0.08),
             ("brick", "yellow", -0.30, 0.08), ("long_brick", "blue", -0.32, -0.07),
             ("long_brick", "orange", 0.33, 0.08), ("cube", "purple", 0.10, 0.09)),
    # The held-out bricks' table: the baseplate to the right, a plate too.
    "lego2": (("baseplate", "white", 0.25, 0.0), ("brick", "green", -0.30, -0.08),
              ("brick", "pink", 0.02, 0.09), ("long_brick", "red", -0.10, -0.09),
              ("plate", "blue", -0.35, 0.07), ("cube", "yellow", 0.42, -0.09)),
    # Three bricks for "all of them", the plate to the left.
    "lego3": (("baseplate", "white", -0.20, 0.0), ("brick", "blue", 0.25, -0.08),
              ("brick", "green", 0.40, 0.08), ("long_brick", "yellow", -0.42, 0.07),
              ("cube", "red", 0.05, 0.09), ("plate", "black", 0.08, -0.08)),
    # The held-out table for parts and "all of them".
    "lego4": (("baseplate", "blue", 0.20, 0.0), ("brick", "green", -0.35, -0.08),
              ("brick", "red", -0.05, 0.09), ("long_brick", "orange", -0.15, -0.09),
              ("cube", "purple", 0.42, -0.08), ("pad", "white", 0.42, 0.08)),
}

LEFT = ("front_left", "center_left", "back_left")
BACK = ("back_left", "back_middle", "back_right")
RIGHT = ("front_right", "center_right", "back_right")


@dataclass(frozen=True)
class Case:
    id: str
    scene: str
    text: str
    expect: tuple[str, ...]          # predicates that must hold at the end
    any_of: tuple[tuple[str, tuple[str, ...]], ...] = ()   # (object, regions): in one of them
    forbid: tuple[str, ...] = ()     # predicates that must not hold at the end
    # One stack of exactly these objects at the end (judge_stack): on
    # `stack_on` if given; `stack_order` "any", "big_bottom" (each no larger
    # than the one under it), "monotonic" (sizes one way or the other all
    # up), or the object list's own order bottom to top ("given").
    stack: tuple[str, ...] = ()
    stack_on: str | None = None
    stack_order: str = "any"
    # Bricks: (brick, baseplate, part): snapped onto the
    # plate in that part of it (bricks.in_part); (brick, brick): side by
    # side on one plate (bricks.touching).
    parts: tuple[tuple[str, str, str], ...] = ()
    beside: tuple[tuple[str, str], ...] = ()


CASES = (
    Case("plate", "demo", "把红色方块放到蓝色盘子上", ("on(red_cube,blue_plate)",)),
    Case("pad", "demo", "把绿色方块放到白色垫子上", ("on(green_cube,white_pad)",)),
    Case("region", "demo", "把橙色罐子移到桌子的右前方", ("in_zone(orange_can,front_right)",)),
    Case("across", "demo", "把紫色长条交给后面的机械臂，让它放到后排左边",
         ("in_zone(purple_bar,back_left)",)),
    Case("stack2", "demo", "把红色方块叠到黄色大方块上面", ("on(red_cube,yellow_big_cube)",)),
    Case("two", "demo", "把绿色方块和红色方块都放到桌子中间的区域",
         ("in_zone(green_cube,center)", "in_zone(red_cube,center)")),
    Case("match", "colours", "把每个方块放到和它颜色相同的盘子上",
         ("on(red_cube,red_plate)", "on(green_cube,green_plate)", "on(blue_cube,blue_plate)")),
    Case("tower3", "tower", "在白色垫子上搭一座塔：最下面是黄色大方块，中间是绿色方块，最上面是红色方块",
         ("on(yellow_big_cube,white_pad)", "on(green_cube,yellow_big_cube)",
          "on(red_cube,green_cube)")),
    Case("left", "tower", "把桌上所有的方块都移到桌子左边", (),
         (("yellow_big_cube", LEFT), ("green_cube", LEFT), ("red_cube", LEFT))),
    Case("puck", "tower", "把黑色圆饼放到白色垫子上，再把红色方块放到黑色圆饼上",
         ("on(black_puck,white_pad)", "on(red_cube,black_puck)")),
    Case("mug", "mug", "把红色马克杯放到蓝色盘子上", ("on(thing_1,blue_plate)",)),
)

FRONT = ("front_left", "front_middle", "front_right")
CENTER = ("center_left", "center", "center_right")
BACK = ("back_left", "back_middle", "back_right")
RIGHT = ("front_right", "center_right", "back_right")

# Harder ones: leaving one out, changing one's mind, a
# swap, everything in a row, English, a nickname.
CASES_HARD = (
    Case("except", "colours", "除了红色方块，把其他方块都放到桌子中间",
         ("in_zone(green_cube,center)", "in_zone(blue_cube,center)"),
         forbid=("in_zone(red_cube,center)",)),
    Case("then", "colours", "先把绿色方块放到蓝色盘子上，然后再把它挪到红色盘子上",
         ("on(green_cube,red_plate)",)),
    Case("swap", "colours", "把红色方块和绿色方块交换一下位置",
         (), (("red_cube", ("front_left",)), ("green_cube", ("back_right",)))),
    Case("row", "demo", "把后排的东西都移到前排去",
         (), (("green_cube", FRONT), ("yellow_big_cube", FRONT))),
    Case("english", "colours", "Put the blue cube on the green plate, please.",
         ("on(blue_cube,green_plate)",)),
    Case("nickname", "tower", "那个黄色大块头放到白垫子上去",
         ("on(yellow_big_cube,white_pad)",)),
    Case("two_step", "colours", "把红色方块放到红色盘子上，再把蓝色方块叠在红色方块上",
         ("on(red_cube,red_plate)", "on(blue_cube,red_cube)")),
    Case("right", "tower", "把桌子右边的东西都挪到中间区域",
         (), (("green_cube", ("center",)), ("black_puck", ("center",)))),
)

DEMO_CUBES = ("red_cube", "green_cube", "yellow_big_cube")
TOWER_CUBES = ("yellow_big_cube", "green_cube", "red_cube")
MARKET_CUBES = ("blue_big_cube", "red_cube", "green_cube")

# What people said at the demo, and things like it: the
# development set, on the demo's own table and two others.
CASES_USER = (
    Case("u_tower_pad", "demo", "把所有方块叠成一座塔，放在白色垫子上", (),
         stack=DEMO_CUBES, stack_on="white_pad"),
    Case("u_small_big", "demo", "把所有方块按照从小到大的顺序叠放起来", (),
         stack=DEMO_CUBES, stack_order="monotonic"),
    Case("u_stack_all", "demo", "把所有方块叠起来", (), stack=DEMO_CUBES),
    Case("u_can_pad", "demo", "把罐子放到垫子上", ("on(orange_can,white_pad)",)),
    Case("u_all_left", "demo", "把桌上所有东西都移到左边", (),
         tuple((o, LEFT) for o in ("red_cube", "green_cube", "yellow_big_cube", "orange_can",
                                   "purple_bar"))),
    Case("u_bar_center", "demo", "把长条放到桌子中间", ("in_zone(purple_bar,center)",)),
    Case("u_two_step", "demo", "把黄色大方块放到蓝色盘子上，再把红色方块放到黄色大方块上",
         ("on(yellow_big_cube,blue_plate)", "on(red_cube,yellow_big_cube)")),
    Case("u_green_right", "demo", "把绿色方块拿到右边去", (), (("green_cube", RIGHT),)),
    Case("u_back", "demo", "把橙色的罐子和紫色的长条都放到后排", (),
         (("orange_can", BACK), ("purple_bar", BACK))),
    Case("u_red_thing", "demo", "把红色的东西放到盘子上", ("on(red_cube,blue_plate)",)),
    Case("u_biggest", "demo", "把最大的方块放到垫子上", ("on(yellow_big_cube,white_pad)",)),
    Case("u_front", "demo", "把所有方块放到前排", (), tuple((o, FRONT) for o in DEMO_CUBES)),
    Case("u_match", "colours", "把方块放到对应颜色的盘子上",
         ("on(red_cube,red_plate)", "on(green_cube,green_plate)", "on(blue_cube,blue_plate)")),
    Case("u_red_bottom", "colours", "把三个方块叠成一座塔放在蓝色盘子上，红的在最下面",
         ("on(red_cube,blue_plate)",), stack=("red_cube", "green_cube", "blue_cube"),
         stack_on="blue_plate"),
    Case("u_pile", "colours", "把所有方块都叠在一起", (),
         stack=("red_cube", "green_cube", "blue_cube")),
    Case("u_big_bottom", "tower", "用所有的方块搭一个塔，大的在下面", (),
         stack=TOWER_CUBES, stack_order="big_bottom"),
    Case("u_puck_big", "tower", "把圆饼放到最大的方块上", ("on(black_puck,yellow_big_cube)",)),
    Case("u_cubes_pad", "tower", "把方块都叠到白色垫子上", (), stack=TOWER_CUBES,
         stack_on="white_pad"),
)

# Held out: written with the development set, on a table of
# its own, and run only once the changes made on the development set were done.
CASES_HELD = (
    Case("h_tower", "market", "把所有方块叠成一座塔", (), stack=MARKET_CUBES),
    Case("h_plate_big", "market", "把所有方块叠到白色盘子上，大的放下面", (),
         stack=MARKET_CUBES, stack_on="white_plate", stack_order="big_bottom"),
    Case("h_block_pad", "market", "把粉色积木放到黑色垫子上", ("on(pink_block,black_pad)",)),
    Case("h_front_left", "market", "把圆饼和罐子都移到前排左边",
         ("in_zone(orange_puck,front_left)", "in_zone(yellow_can,front_left)")),
    Case("h_red_blue", "market", "把红色方块叠到蓝色大方块上", ("on(red_cube,blue_big_cube)",)),
    Case("h_right_back", "market", "把桌子右边的东西都放到后排", (),
         (("orange_puck", BACK), ("green_cube", BACK))),
    Case("h_english", "market", "Stack the red cube on the green cube.",
         ("on(red_cube,green_cube)",)),
    Case("h_big_small", "market", "把方块按从大到小的顺序摞起来，放在黑色垫子上", (),
         stack=MARKET_CUBES, stack_on="black_pad", stack_order="big_bottom"),
    Case("h_center_row", "market", "把所有的东西都放到中间那一排", (),
         tuple((o, CENTER) for o in ("blue_big_cube", "red_cube", "green_cube", "yellow_can",
                                     "orange_puck", "pink_block"))),
    Case("h_two", "market", "把罐子放到白色盘子上，然后把粉色积木放到桌子中间",
         ("on(yellow_can,white_plate)", "in_zone(pink_block,center)")),
)


# Duplo bricks, as people would ask at the demo: the
# development set. A brick put on studs must have snapped on (connected).
LEGO_BRICKS = ("red_brick", "yellow_brick", "blue_long_brick", "orange_long_brick")
CASES_LEGO = (
    Case("l_one", "lego", "把红色乐高压到底板上", ("connected(red_brick,green_baseplate)",)),
    Case("l_two", "lego", "把红色和黄色的乐高都放到底板上",
         ("connected(red_brick,green_baseplate)", "connected(yellow_brick,green_baseplate)")),
    Case("l_onto", "lego", "把黄色乐高插到蓝色长乐高上面",
         ("connected(yellow_brick,blue_long_brick)",)),
    Case("l_long", "lego", "把橙色长乐高叠到蓝色长乐高上", ("connected(orange_long_brick,blue_long_brick)",)),
    Case("l_then", "lego", "先把红色乐高压到底板上，再把黄色乐高压到红色乐高上面",
         ("connected(red_brick,green_baseplate)", "connected(yellow_brick,red_brick)")),
    Case("l_tower2", "lego", "用红色和黄色两块乐高在底板上搭一座塔，红色的在下面",
         ("connected(red_brick,green_baseplate)", "connected(yellow_brick,red_brick)")),
    Case("l_tower3", "lego", "把红色、黄色和蓝色的乐高叠成一座塔，放在底板上", (),
         stack=("red_brick", "yellow_brick", "blue_long_brick"), stack_on="green_baseplate"),
    Case("l_all", "lego", "把所有的乐高都放到底板上", tuple(
        f"connected({b},green_baseplate)" for b in LEGO_BRICKS)),
    Case("l_cube", "lego", "把紫色方块放到底板上", ("on(purple_cube,green_baseplate)",)),
    # Was "把蓝色长乐高移到桌子左边": the blue long brick already lies there
    # (front_left), and B4 rightly said nothing is to be moved (e5c1fe1).
    Case("l_left", "lego", "把红色乐高移到桌子左边", (), (("red_brick", LEFT),)),
)

# The held-out set: written with the development set, on a
# table of its own, and run once when the changes the development set led
# to were done.
CASES_LEGO_HELD = (
    Case("h_one", "lego2", "把粉色乐高放到白色底板上", ("connected(pink_brick,white_baseplate)",)),
    Case("h_onto", "lego2", "把绿色乐高插在红色长乐高上", ("connected(green_brick,red_long_brick)",)),
    Case("h_tower", "lego2", "在底板上用绿色和粉色的乐高搭个两层的塔，粉色的在上面",
         ("connected(green_brick,white_baseplate)", "connected(pink_brick,green_brick)")),
    Case("h_all", "lego2", "把桌上的乐高全部插到底板上", tuple(
        f"connected({b},white_baseplate)" for b in ("green_brick", "pink_brick", "red_long_brick"))),
    Case("h_plate", "lego2", "把红色长乐高放到蓝色盘子上", ("on(red_long_brick,blue_plate)",)),
    Case("h_stack", "lego2", "把所有乐高叠起来", (),
         stack=("green_brick", "pink_brick", "red_long_brick")),
    Case("h_then", "lego2", "把绿色乐高插到底板上，然后把红色长乐高插到绿色乐高上",
         ("connected(green_brick,white_baseplate)", "connected(red_long_brick,green_brick)")),
    Case("h_cube", "lego2", "把黄色方块挪到后排", (), (("yellow_cube", BACK),)),
)


# Parts of the plate, a brick beside another, and "all of them": the development
# set.
CASES_LEGO_POS = (
    Case("p_left", "lego", "把红色乐高压在底板的左边", (),
         parts=(("red_brick", "green_baseplate", "left"),)),
    Case("p_back_right", "lego", "把黄色乐高放到底板的右后角", (),
         parts=(("yellow_brick", "green_baseplate", "back right"),)),
    Case("p_middle", "lego", "把蓝色长乐高压在底板正中间", (),
         parts=(("blue_long_brick", "green_baseplate", "middle"),)),
    Case("p_sides", "lego", "红色乐高放在底板左边，黄色乐高放在底板右边", (),
         parts=(("red_brick", "green_baseplate", "left"),
                ("yellow_brick", "green_baseplate", "right"))),
    Case("p_beside", "lego", "先把红色乐高压到底板上，再把黄色乐高挨着它压上去",
         ("connected(red_brick,green_baseplate)", "connected(yellow_brick,green_baseplate)"),
         beside=(("yellow_brick", "red_brick"),)),
    Case("p_front", "lego", "把橙色长乐高插在底板前面", (),
         parts=(("orange_long_brick", "green_baseplate", "front"),)),
    Case("p_up_left", "lego", "把黄色乐高放在底板左上角", (),
         parts=(("yellow_brick", "green_baseplate", "back left"),)),
    Case("a_pile", "lego3", "把这些乐高全部摞在一起", (),
         stack=("blue_brick", "green_brick", "yellow_long_brick")),
    Case("a_plate", "lego3", "用所有乐高在白色底板上搭一座塔", (),
         stack=("blue_brick", "green_brick", "yellow_long_brick"), stack_on="white_baseplate"),
)

# The held-out set for those, written with it, run once when it is done.
CASES_LEGO_POS_HELD = (
    Case("hp_right", "lego4", "把绿色乐高压在底板右边", (),
         parts=(("green_brick", "blue_baseplate", "right"),)),
    Case("hp_corner", "lego4", "把红色乐高放到底板左前角", (),
         parts=(("red_brick", "blue_baseplate", "front left"),)),
    Case("hp_beside", "lego4", "把绿色乐高压到底板中间，红色乐高挨着它", (),
         parts=(("green_brick", "blue_baseplate", "middle"),),
         beside=(("red_brick", "green_brick"),)),
    Case("hp_two", "lego4", "橙色长乐高放在底板后面，红色乐高放在底板前面", (),
         parts=(("orange_long_brick", "blue_baseplate", "back"),
                ("red_brick", "blue_baseplate", "front"))),
    Case("hp_all", "lego4", "把桌上所有的乐高都叠起来", (),
         stack=("green_brick", "red_brick", "orange_long_brick")),
    Case("hp_up", "lego4", "把绿色乐高放到底板的上半部分", (),
         parts=(("green_brick", "blue_baseplate", "back"),)),
)


def _cases_from(name: str) -> tuple:
    return tuple(
        Case(c["id"], c["scene"], c["text"], tuple(c["expect"]),
             parts=tuple(tuple(x) for x in c["parts"]), beside=tuple(tuple(x) for x in c["beside"]),
             stack=tuple(c["stack"]), stack_on=c["stack_on"], stack_order=c["stack_order"])
        for c in json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8")))


# Parts of the plate, bricks beside others and two things in one
# instruction: cases written by separate agents from a description of the
# four brick tables and of Case, without the code (lego_unseen.json,
# lego_fresh.json).
CASES_LEGO_UNSEEN = _cases_from("lego_unseen.json")
CASES_LEGO_FRESH = _cases_from("lego_fresh.json")


def things_of(scene: str) -> tuple:
    taken: set[str] = set()
    out = []
    n_custom = 0
    for entry in SCENES[scene]:
        if entry[0] == "custom":
            _, label, shape, dims, colour, x, y = entry
            n_custom += 1
            out.append(O.custom(f"thing_{n_custom}", label, shape, dims, colour, x, y))
            continue
        kind, colour, x, y = entry
        name = O.new_name(kind, colour, taken)
        taken.add(name)
        out.append(O.make(kind, colour, x, y, name))
    return tuple(out)


def judge(case: Case, preds: PredicateEngine) -> tuple[bool, list[str]]:
    missing = [p for p in case.expect if not preds.holds_all([p])]
    missing += [f"not {p}" for p in case.forbid if preds.holds_all([p])]
    for obj, zones in case.any_of:
        if not any(preds.in_zone(obj, z) for z in zones):
            missing.append(f"{obj} in one of {', '.join(zones)}")
    if case.stack:
        missing += judge_stack(case, preds)
    missing += judge_bricks(case, preds)
    return not missing, missing


def judge_bricks(case: Case, preds: PredicateEngine) -> list[str]:
    """What is wrong with where on their plates the case's bricks are."""
    from maroc.sim import bricks as B
    scene = preds.scene
    things = B.studded(scene.cfg)
    out = []
    for o, plate, part in case.parts:
        if not preds.connected(o, plate):
            out.append(f"{o} snapped onto {plate}")
        elif not B.in_part(things[plate].studs, things[o].studs,
                           B.spot_on(scene, o, plate, things), part):
            out.append(f"{o} in the {part} of {plate}")
    for a, b in case.beside:
        plate = next((p for p in things if things[p].plate and preds.connected(a, p)
                      and preds.connected(b, p)), None)
        if plate is None:
            out.append(f"{a} and {b} snapped onto one plate")
            continue
        cells = {x: B.cells(things[x].studs, B.spot_on(scene, x, plate, things)) for x in (a, b)}
        if not B.touching(cells[a], cells[b]):
            out.append(f"{a} beside {b}")
    return out


def _size(preds: PredicateEngine, obj: str) -> float:
    o = next(o for o in preds.scene.cfg.objects if o.name == obj)
    return max(o.half_size[:2])


def judge_stack(case: Case, preds: PredicateEngine) -> list[str]:
    """What is wrong with the stack the case asks for ([] if nothing)."""
    objs = list(case.stack)
    under = {o: next((u for u in objs if u != o and preds.on(o, u)), None) for o in objs}
    bottoms = [o for o in objs if under[o] is None]
    if len(bottoms) != 1:
        return [f"one stack of {', '.join(objs)} (bottoms: {', '.join(bottoms) or 'none'})"]
    order = [bottoms[0]]
    while len(order) < len(objs):
        nxt = next((o for o in objs if under[o] == order[-1]), None)
        if nxt is None:
            return [f"one stack of {', '.join(objs)} (it splits above {order[-1]})"]
        order.append(nxt)
    out = []
    bricks = studded(preds.scene.cfg)
    for lower, upper in zip(order, order[1:]):
        if lower in bricks and upper in bricks and not preds.connected(upper, lower):
            out.append(f"{upper} snapped onto {lower}")
    if case.stack_on is not None:
        pred = ("in_zone" if case.stack_on in {z.name for z in preds.scene.cfg.zones}
                else "connected" if order[0] in bricks and case.stack_on in bricks else "on")
        if not preds.holds_all([f"{pred}({order[0]},{case.stack_on})"]):
            out.append(f"the stack on {case.stack_on}")
    sizes = [_size(preds, o) for o in order]
    up = all(a <= b + 1e-9 for a, b in zip(sizes, sizes[1:]))
    down = all(a >= b - 1e-9 for a, b in zip(sizes, sizes[1:]))
    if case.stack_order == "big_bottom" and not down:
        out.append(f"larger ones lower (bottom to top: {', '.join(order)})")
    elif case.stack_order == "monotonic" and not (up or down):
        out.append(f"sizes in order (bottom to top: {', '.join(order)})")
    elif case.stack_order == "given" and order != objs:
        out.append(f"bottom to top {', '.join(objs)} (it is {', '.join(order)})")
    return out


def make_planner(kind: str, llm, trace: Trace, samples: int, review: bool,
                 search_s: float | None = None):
    if kind == "translate":
        from maroc.orchestrator.translate import TranslatePlanner
        return TranslatePlanner(llm, dry_run=True, trace=trace, search_s=search_s)
    from maroc.orchestrator.planner import LLMPlanner
    reviewer = None
    if review:
        from maroc.orchestrator.review import Reviewer
        reviewer = Reviewer(llm)
    return LLMPlanner(llm, dry_run=True, trace=trace, samples=samples, reviewer=reviewer)


def run_case(case: Case, kind: str, llm, p: CellParams = CellParams(), samples: int = 4,
             review: bool = True, max_time: float = 150.0, out_dir: Path | None = None,
             search_s: float | None = None) -> dict:
    scene = build_scene(scene_config(p, things_of(case.scene)))
    reach = reach_maps_for_scene(scene)
    preds = PredicateEngine(scene, reach)
    world = World(scene, preds, reach, concurrent=True)
    trace = Trace(out_dir, meta={"task": "opentable-zeroshot", "case": case.id, "seed": 0,
                                 "planner": kind, "policy": "rule", "instruction": case.text,
                                 "layout": scene.cfg.__class__.__name__})
    row = {"case": case.id, "scene": case.scene, "planner": kind, "text": case.text}
    t0 = time.time()
    try:
        graph = make_planner(kind, llm, trace, samples, review, search_s).plan(case.text, world)
    except PlanningFailed as e:
        row.update(status="planning_failed", success=False, detail=str(e)[:300],
                   planning_s=round(time.time() - t0, 1))
        return _finish(row, trace)
    row["planning_s"] = round(time.time() - t0, 1)
    row["steps"] = [f"{n.id}:{n.arm or n.giver}:{n.skill or 'handover'}:"
                    f"{','.join(str(v) for v in n.args.values()) or n.obj}" for n in graph.nodes]
    coord = Coordinator(scene, graph, RulePolicy(), trace, max_time=max_time, concurrent=True)
    result = coord.run()
    ok, missing = judge(case, coord.preds)
    row.update(status=result.status, ran=result.success, success=ok and result.success,
               asked=ok, missing=missing, sim_time=result.sim_time,
               llm_calls=len(trace.of_type("llm_call")),
               rejected=len(trace.of_type("plan_rejected")))
    return _finish(row, trace)


def _finish(row: dict, trace: Trace) -> dict:
    calls = trace.of_type("llm_call")
    row["llm_calls"] = len(calls)
    row["llm_s"] = round(sum(e.get("latency_s") or 0 for e in calls), 1)
    # B4: what it wrote down, and the gaps it asked again for.
    if said := trace.of_type("translated"):
        row["requirements"] = said[-1]["requirements"]
    if gaps := trace.of_type("gaps"):
        row["gaps"] = [{k: e.get(k) for k in ("gaps", "left", "taken")} for e in gaps]
    return row


def main(argv=None) -> int:
    from maroc.eval.cli_common import add_llm_args, planner_client
    ap = argparse.ArgumentParser(prog="maroc.opentable.zeroshot")
    ap.add_argument("--planner", nargs="+", default=["llm", "translate"],
                    choices=("llm", "translate"))
    ap.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    ap.add_argument("--set", choices=("main", "hard", "user", "held", "lego", "lego_held",
                                      "lego_pos", "lego_pos_held", "lego_unseen", "lego_fresh"),
                    default="main")
    ap.add_argument("--search-s", type=float, default=None,
                    help="B4: stop ordering further choices after this long once one fits")
    ap.add_argument("--no-review", action="store_true")
    ap.add_argument("--depth", type=float, default=CellParams().depth)
    ap.add_argument("--height", type=float, default=CellParams().height)
    ap.add_argument("--labels", choices=("zh", "en"), default="zh" if O.LABEL_ZH else "en",
                    help="things' labels in English only (default) or English and Chinese")
    ap.add_argument("--out", default=None)
    add_llm_args(ap)
    a = ap.parse_args(argv)
    llm = planner_client(a)
    O.LABEL_ZH = a.labels == "zh"
    pool = {"main": CASES, "hard": CASES_HARD, "user": CASES_USER, "held": CASES_HELD,
            "lego": CASES_LEGO, "lego_held": CASES_LEGO_HELD, "lego_pos": CASES_LEGO_POS,
            "lego_pos_held": CASES_LEGO_POS_HELD, "lego_unseen": CASES_LEGO_UNSEEN,
            "lego_fresh": CASES_LEGO_FRESH}[a.set]
    cases = [c for c in pool if not a.cases or c.id in a.cases.split(",")]
    p = CellParams(depth=a.depth, height=a.height)
    rows = []
    for kind in a.planner:
        for case in cases:
            row = run_case(case, kind, llm, p, samples=a.llm_samples or 4,
                           review=not a.no_review, search_s=a.search_s)
            rows.append(row)
            print(f"{kind:9s} {case.id:7s} {row['status']:16s} asked={row.get('asked')} "
                  f"plan {row.get('planning_s')} s, {row.get('llm_calls')} calls; "
                  f"{row.get('missing') or row.get('detail', '')}", flush=True)
    summary = {k: f"{sum(r['success'] for r in rows if r['planner'] == k)}/"
                  f"{sum(1 for r in rows if r['planner'] == k)}" for k in a.planner}
    print(summary)
    if a.out:
        from maroc.opentable.placement import _version
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows,
                                           "llm": f"{llm.provider}:{llm.model}",
                                           "labels": a.labels, "cell": p.__dict__,
                                           "search_s": a.search_s, "set": a.set,
                                           "code_version": _version()},
                                          indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
