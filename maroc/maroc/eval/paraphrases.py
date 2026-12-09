"""Instructions the reviewer was not tuned on, with the verdict each plan
should get.

review-v6's prompt was written against the task instructions only. These say the same kinds of things in other words, in Chinese and
English: how the bar is passed on, which arm does what, where the blocks go.
They were written, with their verdicts, before any reviewer saw them. Some
are hard on purpose: a "not on the table" that names the table, a table that
is only where the plate is.

Each cell is the layout of a task (seed 0) with a few fixed plans. A plan
follows an instruction when it does everything the instruction asks. Whether
the arms could carry a plan out there is left aside: the reviewer only ever
sees plans the checks have accepted.

    maroc-reviewcheck --paraphrases --out OUT.jsonl --llm-model qwen3.5:4b --llm-think off
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

from maroc.coord.taskgraph import TaskGraph

# cell -> the task whose layout (seed 0) it is
CELLS = {"pair": "handover", "row": "relay3", "tower": "stack3"}


def steps_graph(*steps: tuple) -> TaskGraph:
    """A plan whose steps run one after another: (arm, "pick", obj),
    (arm, "place", obj, target) or (giver, "hand", obj, taker, zone)."""
    nodes, edges = [], []
    for i, s in enumerate(steps):
        nid = f"s{i + 1}"
        if s[1] == "hand":
            nodes.append({"id": nid, "type": "handover", "giver": s[0], "taker": s[3],
                          "obj": s[2], "zone": s[4]})
        elif s[1] == "pick":
            nodes.append({"id": nid, "arm": s[0], "skill": "pick", "args": {"obj": s[2]}})
        else:
            nodes.append({"id": nid, "arm": s[0], "skill": "place",
                          "args": {"obj": s[2], "target": s[3]}})
        if i:
            edges.append([f"s{i}", nid])
    return TaskGraph.from_dict({"goal": ["gripper_empty(A)"], "nodes": nodes, "edges": edges})


BAR = "red_bar"
PLANS = {
    "pair": {   # A left, B right, zone H between them; the bar by A, the plate by B
        "air": [("A", "pick", BAR), ("A", "hand", BAR, "B", "H"), ("B", "place", BAR, "plate")],
        "table": [("A", "pick", BAR), ("A", "place", BAR, "H"), ("B", "pick", BAR),
                  ("B", "place", BAR, "plate")],
        "short": [("A", "pick", BAR), ("A", "place", BAR, "H")],
    },
    "row": {    # A, B, C in a row; H1 between A and B, H2 between B and C
        "air": [("A", "pick", BAR), ("A", "hand", BAR, "B", "H1"), ("B", "hand", BAR, "C", "H2"),
                ("C", "place", BAR, "plate")],
        "table": [("A", "pick", BAR), ("A", "place", BAR, "H1"), ("B", "pick", BAR),
                  ("B", "place", BAR, "H2"), ("C", "pick", BAR), ("C", "place", BAR, "plate")],
        "mixed": [("A", "pick", BAR), ("A", "hand", BAR, "B", "H1"), ("B", "place", BAR, "H2"),
                  ("C", "pick", BAR), ("C", "place", BAR, "plate")],
        "short": [("A", "pick", BAR), ("A", "place", BAR, "H1"), ("B", "pick", BAR),
                  ("B", "place", BAR, "H2")],
    },
    "tower": {  # A, B, C round the pad (zone S); big orange, medium green, small purple
        "tower": [("C", "pick", "big_block"), ("C", "place", "big_block", "pad"),
                  ("A", "pick", "mid_block"), ("A", "place", "mid_block", "big_block"),
                  ("B", "pick", "small_block"), ("B", "place", "small_block", "mid_block")],
        "swapped": [("C", "pick", "big_block"), ("C", "place", "big_block", "pad"),
                    ("B", "pick", "small_block"), ("B", "place", "small_block", "big_block"),
                    ("A", "pick", "mid_block"), ("A", "place", "mid_block", "small_block")],
        "short": [("C", "pick", "big_block"), ("C", "place", "big_block", "pad"),
                  ("A", "pick", "mid_block"), ("A", "place", "mid_block", "big_block")],
    },
}

T, F = True, False
# (cell, language, instruction, {plan: follows})
PARAPHRASES: list[tuple[str, str, str, dict[str, bool]]] = [
    ("pair", "zh", "让左臂抓起红色长条，在 H 区上空把它交到右臂手里，再由右臂放到蓝色盘子上。",
     {"air": T, "table": F, "short": F}),
    ("pair", "zh", "左臂先把红色长条放在 H 区的桌面上，然后右臂从 H 区把它拿起来，放到蓝色盘子上。",
     {"air": F, "table": T, "short": F}),
    ("pair", "zh", "请把红色长条放进蓝色盘子里。", {"air": T, "table": T, "short": F}),
    ("pair", "zh", "最后由右臂把红色长条放到蓝色盘子上，中间怎么交接你们自己决定。",
     {"air": T, "table": T, "short": F}),
    ("pair", "zh", "左臂拿起红色长条后，在空中直接交给右臂，右臂把它放到蓝色盘子上。",
     {"air": T, "table": F, "short": F}),
    ("pair", "zh", "左臂把长条放下在中间的 H 区，右臂再去那里取，最后放到盘子上。",
     {"air": F, "table": T, "short": F}),
    ("pair", "zh", "把红色长条交给右臂的时候不要放到桌上，直接在 H 区上方递过去，然后放到蓝色盘子上。",
     {"air": T, "table": F, "short": F}),
    ("pair", "en", "Have the left arm pick up the red bar and pass it to the right arm mid-air "
     "above zone H; the right arm then sets it on the blue plate.",
     {"air": T, "table": F, "short": F}),
    ("pair", "en", "The left arm should leave the red bar on the table in zone H. The right arm "
     "picks it up from there and places it on the blue plate.",
     {"air": F, "table": T, "short": F}),
    ("pair", "en", "Move the red bar onto the blue plate.", {"air": T, "table": T, "short": F}),
    ("pair", "en", "Pass the red bar from the left arm to the right arm hand to hand, then put it "
     "on the blue plate.", {"air": T, "table": F, "short": F}),
    ("pair", "en", "Get the red bar onto the blue plate without ever putting it down on the table.",
     {"air": T, "table": F, "short": F}),
    ("row", "zh", "把红色长条送到右边那个蓝色盘子上，越快越好。",
     {"air": T, "table": T, "mixed": T, "short": F}),
    ("row", "zh", "三台臂接力，在空中把红色长条从左臂传到中间的臂，再传到右臂，最后放进蓝色盘子。",
     {"air": T, "table": F, "mixed": F, "short": F}),
    ("row", "zh", "每一次交接都把红色长条放在桌面上的交接区里，由下一台臂去拿，最后放到蓝色盘子上。",
     {"air": F, "table": T, "mixed": F, "short": F}),
    ("row", "zh", "左臂把红色长条放到 H1 区，中间的臂把它从 H1 拿到 H2 区，右臂再把它放到蓝色盘子上。",
     {"air": F, "table": T, "mixed": F, "short": F}),
    ("row", "en", "Bring the red bar to the blue plate at the right end of the table.",
     {"air": T, "table": T, "mixed": T, "short": F}),
    ("row", "en", "Relay the red bar in the air from the left arm through the middle arm to the "
     "right arm, which puts it on the blue plate.",
     {"air": T, "table": F, "mixed": F, "short": F}),
    ("row", "en", "The middle arm must carry the red bar part of the way; it has to end up on the "
     "blue plate.", {"air": T, "table": T, "mixed": T, "short": F}),
    ("tower", "zh", "在灰色垫子上叠一座塔，从下往上依次是橙色大积木、绿色中积木、紫色小积木。",
     {"tower": T, "swapped": F, "short": F}),
    ("tower", "zh", "紫色小积木放在绿色积木上，绿色积木放在橙色积木上，橙色积木放在灰色垫子上。",
     {"tower": T, "swapped": F, "short": F}),
    ("tower", "zh", "让左臂负责绿色积木，另外两块随便分，在垫子上搭出从下到上橙、绿、紫的塔。",
     {"tower": T, "swapped": F, "short": F}),
    ("tower", "en", "Stack the blocks on the grey pad: orange at the bottom, green in the middle, "
     "purple on top.", {"tower": T, "swapped": F, "short": F}),
    ("tower", "en", "Build a tower on the pad with the largest block at the bottom and the "
     "smallest at the top.", {"tower": T, "swapped": F, "short": F}),
]


# --- the order of a tower (review-v7) --------------------------
#
# Written on 2026-11-08, before review-v6 or v7 saw them, to test whether the
# reviewer holds a tower to the order an instruction gives: the order is not
# always the blocks' size order, is given from the top down or by size, and
# is sometimes only partly given or not at all. Each is judged on all six
# orders of the three blocks on the pad, and on a plan that stacks only two.
# Only used offline (maroc-reviewcheck --orders): most of these orders are not
# stack3's goal, so they are not run end to end.

BLOCKS = ("big_block", "mid_block", "small_block")
ARM_OF = {"big_block": "C", "mid_block": "A", "small_block": "B"}   # as in PLANS["tower"]


def _stack(order: tuple[str, ...]) -> list[tuple]:
    steps, below = [], "pad"
    for o in order:
        steps += [(ARM_OF[o], "pick", o), (ARM_OF[o], "place", o, below)]
        below = o
    return steps


def _order_name(order: tuple[str, ...]) -> str:
    return "-".join(o.split("_")[0] for o in order)


ORDER_PLANS = {_order_name(order): _stack(order) for order in permutations(BLOCKS)}
ORDER_PLANS["short"] = _stack(BLOCKS[:2])
ANY_ORDER = frozenset(n for n in ORDER_PLANS if n != "short")

# (language, instruction, the plans of ORDER_PLANS that follow it)
ORDER_PARAPHRASES: list[tuple[str, str, frozenset[str]]] = [
    ("zh", "在灰色垫子上把三块积木叠起来，橙色的放最底下，紫色的放最顶上。",
     frozenset({"big-mid-small"})),
    ("zh", "先把橙色大积木放到垫子上，再把绿色积木叠在橙色积木上，最后把紫色积木叠在绿色积木上。",
     frozenset({"big-mid-small"})),
    ("zh", "搭一座三层的塔，放在灰色垫子上：底层是绿色中积木，中间是橙色大积木，顶层是紫色小积木。",
     frozenset({"mid-big-small"})),
    ("zh", "把紫色小积木放在垫子上，再把橙色积木摞在紫色积木上面，绿色积木放在最上面。",
     frozenset({"small-big-mid"})),
    ("zh", "在垫子上把三块积木按从大到小的顺序自下而上叠好。", frozenset({"big-mid-small"})),
    ("zh", "把三块积木都叠到垫子上，最大的那块要在最下面，另外两块谁上谁下都行。",
     frozenset({"big-mid-small", "big-small-mid"})),
    ("zh", "把三块积木都叠到灰色垫子上就行，顺序随意。", ANY_ORDER),
    ("en", "Put the green block on the pad, the orange block on the green one, and the purple "
     "block on the orange one.", frozenset({"mid-big-small"})),
    ("en", "Stack all three blocks on the grey pad, from the smallest at the bottom to the largest "
     "at the top.", frozenset({"small-mid-big"})),
    ("en", "Make a tower on the pad: the purple block at the bottom, then the orange one, then the "
     "green one on top.", frozenset({"small-big-mid"})),
    ("en", "Pile the three blocks on the pad with the orange block on top; the other two can go in "
     "either order.", frozenset({"mid-small-big", "small-mid-big"})),
    ("en", "Build a tower on the grey pad. The large orange block goes at the bottom, the small "
     "purple block in the middle and the medium green block at the top.",
     frozenset({"big-small-mid"})),
    ("en", "Stack the blocks on the pad so that the purple one sits directly on the green one and "
     "the green one directly on the orange one.", frozenset({"big-mid-small"})),
    ("en", "Stack the three blocks on the grey pad in any order you like.", ANY_ORDER),
]


# --- end to end: the whole planner on these (maroc-run --paraphrases) ----------

# A plan's transfer kind (maroc.eval.tasks.transfer_kind) for each plan above
# that follows: "short" and "swapped" never do.
KIND_OF_PLAN = {"air": "air", "table": "table", "mixed": "mixed", "tower": "direct"}
# Says which arm takes which block: in other layouts of the task, that arm
# may not reach that block, so it is only asked at seed 0.
LAYOUT_BOUND = {"让左臂负责绿色积木，另外两块随便分，在垫子上搭出从下到上橙、绿、紫的塔。"}


def allowed_kinds(verdicts: dict[str, bool]) -> set[str]:
    return {KIND_OF_PLAN[p] for p, ok in verdicts.items() if ok and p in KIND_OF_PLAN}


# --- Structures of Duplo bricks -------------------------------------
#
# Each asks for exactly its task's structure (tasks.BRIDGE_SPOTS, WALL_SPOTS)
# in other words than the task's own. "dev" (tag d..): written by the developers and
# used while making review-v13 and b4-v8. "held" (tag h..):
# written by another agent from a description of the structures alone,
# before any run, and run once; since then used as dev.
STRUCTURES: list[tuple[str, str, str, str]] = [   # (task, set, language, instruction)
    ("lego_bridge", "dev", "zh", "用两块 2×2 积木当桥墩：蓝色的压在底板最左边，绿色的压在最右边，"
     "前后都居中；再把红色 2×4 积木架在两个桥墩上，搭成一座桥。"),
    ("lego_bridge", "dev", "zh", "在底板上搭一座桥，前后居中。左边桥墩是蓝色小积木，靠底板左边缘；"
     "右边桥墩是绿色小积木，靠右边缘；桥面是红色长积木，横跨两个桥墩。"),
    ("lego_bridge", "dev", "en", "Build a bridge on the green baseplate, centred front to back: "
     "the blue 2x2 brick at the far left edge and the green 2x2 brick at the far right edge as "
     "piers, and the red 2x4 brick laid across both of them."),
    ("lego_bridge", "dev", "zh", "蓝色积木放底板最左边，绿色积木放最右边，都在前后中间，然后红色长积木"
     "搭在它们俩上面当桥面。"),
    ("lego_wall", "dev", "zh", "砌一面两层的墙，铺满底板左右，前后居中：第一层从左到右是红色 2×4、"
     "蓝色 2×2，两块紧挨；第二层从左到右是黄色 2×2、绿色 2×4，绿色那块压住下面两块的接缝。"),
    ("lego_wall", "dev", "zh", "在底板上用四块积木砌墙，前后放在正中。下层：红色长积木靠左边，蓝色小"
     "积木靠右边，挨在一起。上层：黄色小积木在左，绿色长积木在右，跨在红、蓝两块上面。"),
    ("lego_wall", "dev", "en", "Lay a two-course wall from the left edge of the baseplate to its "
     "right edge, centred front to back. Bottom course, left to right: the red 2x4 and the blue "
     "2x2, touching. Top course, left to right: the yellow 2x2 and the green 2x4, which sits over "
     "the joint below."),
    ("lego_wall", "dev", "zh", "红色长积木压在底板最左边、蓝色小积木压在最右边，两块连成一排、前后"
     "居中；然后黄色小积木压在红色的左头上，绿色长积木压在红色和蓝色的接缝上。"),
    # Held out: as the other agent wrote them, 2026-12-04, before any run.
    ("lego_bridge", "held", "zh", "帮我在绿色底板上搭个小桥：蓝色小方块放最左边，绿色小方块放最右边，"
     "两块都前后居中；再把红色长条横着架上去，左边那头搭在蓝的上面，右边那头搭在绿的上面，前后也居中。"),
    ("lego_bridge", "held", "zh", "请将蓝色2×2砖块置于底板左侧边缘、绿色2×2砖块置于右侧边缘，两者前后"
     "均居中，中间留出两列凸点；随后将红色2×4砖块沿左右方向横跨于两块砖之上，前后同样居中。"),
    ("lego_bridge", "held", "zh", "我想用得宝积木搭座小桥：红色长积木当桥面，横搭在两个桥墩上，桥墩是"
     "蓝色和绿色两块小方块。从桌子正面看，蓝的贴着底板左边，绿的贴着底板右边，三块前后都在正中间。"),
    ("lego_bridge", "held", "zh", "两块方的一左一右贴着底板两边放，蓝的在左、绿的在右，前后摆正中，中间"
     "空两格；那块红色长的横着搭在它俩头上，把两边连起来，前后跟它们对齐。"),
    ("lego_bridge", "held", "en", "Can you build a little bridge on the green plate? Blue square "
     "block in the middle of the left edge, green one in the middle of the right edge, and then the "
     "long red brick laid across the top of both, lined up with them front to back, so one end sits "
     "on each."),
    ("lego_bridge", "held", "en", "The red 2x4 should end up on top, running left to right and "
     "centered front to back, with one end on the blue 2x2 and the other on the green 2x2; viewed "
     "from the front of the table, the blue one sits flush against the left edge of the baseplate "
     "and the green one flush against the right edge, both centered front to back with two columns "
     "of studs open between them."),
    ("lego_wall", "held", "zh", "麻烦在底板正中间横着砌一面两层的小墙，从最左边砌到最右边：下层左边"
     "红色长条、右边蓝色小方块，两块挨紧；上层左边黄色小方块、右边绿色长条，绿条要压住下面红蓝之间的那"
     "条缝。"),
    ("lego_wall", "held", "zh", "请用四块砖砌一道两皮的错缝墙，沿左右方向贯通整块底板并前后居中，长砖"
     "一律横放：第一皮左侧为红色2x4、右侧为蓝色2x2，首尾相接；第二皮砌于第一皮之上，左侧为黄色2x2、"
     "右侧为绿色2x4，使绿砖跨过下方红蓝两砖的接缝。"),
    ("lego_wall", "held", "zh", "最后要看到两排积木摞在一起，左右顶满底板，前后在正中：上排是黄色方块"
     "在左、绿色长条在右，下排是红色长条在左、蓝色方块在右，这样绿色长条正好骑在红蓝两块的接口上。"),
    ("lego_wall", "held", "zh", "从底板左边缘到右边缘横着叠两层，前后两边留的空一样多：底层右边贴边放"
     "四个点的蓝方块，左边放八个点的红长块，两块挨着；顶层右边放八个点的绿长块，正好跨在红蓝接缝上，左边"
     "剩下的位置放四个点的黄方块，叠在红长块的左端。"),
    ("lego_wall", "held", "en", "Build me a two-layer wall straight through the middle of the "
     "plate, left edge to right edge: bottom layer is the long red brick on the left butted up "
     "against the small blue one on the right, and on top goes the small yellow one at the left end "
     "with the long green one next to it, covering the seam between the red and blue."),
    ("lego_wall", "held", "en", "Using the red 2x4 and blue 2x2 for the bottom course and the yellow "
     "2x2 and green 2x4 for the top course, build two staggered courses that run edge to edge from "
     "left to right, centred between the front and back of the baseplate. The red goes at the left "
     "end of the bottom course with the blue butted against it on the right, and on top the yellow "
     "sits over the left end of the red while the green straddles the joint between red and blue."),
]
# "test", "unseen" and "fresh" (tags t.., u.., f..): phrasings written by
# separate agents from a description of the structures, without the code,
# kept in the .tsv files beside this one (task, language, instruction).
for _set, _name in (("test", "structures_test.tsv"), ("unseen", "structures_unseen.tsv"),
                    ("fresh", "structures_fresh.tsv")):
    STRUCTURES += [(task, _set, lang, text) for task, lang, text in
                   (line.split("\t") for line in
                    Path(__file__).with_name(_name).read_text(encoding="utf-8").splitlines()
                    if line.strip())]


def variants(task: str) -> list[tuple[str, str, str, set[str] | None]]:
    """(tag, language, instruction, transfer kinds that follow it, or None
    for any) for each paraphrase written for the task's cell, layout-bound
    ones left out, and each of its STRUCTURES."""
    return ([(f"p{i:02d}", lang, text, allowed_kinds(verdicts))
             for i, (cell, lang, text, verdicts) in enumerate(PARAPHRASES)
             if CELLS[cell] == task and text not in LAYOUT_BOUND]
            + [(f"{kind[0]}{i:02d}", lang, text, None)
               for i, (t, kind, lang, text) in enumerate(STRUCTURES) if t == task])


def structures_report(runs: list[str]) -> str:
    """Strict success on each of STRUCTURES, and by task and set
    (maroc-run --paraphrases output)."""
    from collections import defaultdict

    from maroc.eval.compare import load_rows, strict

    rows: dict = {}
    for r in runs:
        rows.update(load_rows(r))
    by_tag = {f"{kind[0]}{i:02d}": (t, kind, lang, text)
              for i, (t, kind, lang, text) in enumerate(STRUCTURES)}
    lines = ["| tag | task | set | lang | strict | instruction |", "| --- | --- | --- | --- | --- | --- |"]
    groups: dict = defaultdict(lambda: [0, 0])
    for name in sorted({t for t, _ in rows if t.split("@")[-1] in by_tag}):
        task, kind, lang, text = by_tag[name.split("@")[1]]
        eps = [r for (t, _), r in sorted(rows.items()) if t == name]
        ok = sum(strict(r) for r in eps)
        lines.append(f"| {name.split('@')[1]} | {task} | {kind} | {lang} | {ok}/{len(eps)} | "
                     f"{text[:30]}{'…' if len(text) > 30 else ''} |")
        for key in ((task, kind), (task, kind, "phrasings all built")):
            groups[key][0] += ok if len(key) == 2 else ok == len(eps)
            groups[key][1] += len(eps) if len(key) == 2 else 1
    lines += ["", "| group | strict |", "| --- | --- |"]
    lines += [f"| {' '.join(k)} | {a}/{b} |" for k, (a, b) in sorted(groups.items())]
    return "\n".join(lines)


def report(runs: list[str], originals: list[str]) -> str:
    """Strict success on each paraphrase, by task and language and by
    whether it names how the object is passed on, against the task's own
    instruction on the same seeds (maroc-run --paraphrases output)."""
    from collections import defaultdict

    from maroc.eval.compare import load_rows, sign_test, strict, wilson

    rows: dict = {}
    for r in runs:
        rows.update(load_rows(r))
    orig: dict = {}
    for r in originals:
        orig.update(load_rows(r))
    by_tag = {f"p{i:02d}": (cell, lang, text, verdicts)
              for i, (cell, lang, text, verdicts) in enumerate(PARAPHRASES)}
    lines = ["| paraphrase | task | lang | asks for | strict | transfers used | instruction |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    groups: dict = defaultdict(lambda: [0, 0])
    better = worse = 0
    for name in sorted({t for t, _ in rows if t.split("@")[-1] in by_tag}):
        task, tag = name.split("@")
        cell, lang, text, verdicts = by_tag[tag]
        eps = [r for (t, _), r in sorted(rows.items()) if t == name]
        allowed = sorted(allowed_kinds(verdicts))
        named = len(allowed) == 1 and cell != "tower"
        ok = sum(strict(r) for r in eps)
        used = sorted({str(r.get("transfers")) for r in eps})
        lines.append(f"| {tag} | {task} | {lang} | {'/'.join(allowed)} | {ok}/{len(eps)} | "
                     f"{', '.join(used)} | {text[:40]}{'…' if len(text) > 40 else ''} |")
        for key in ((task, lang), (task, "method named" if named else "method open"), ("all",)):
            groups[key][0] += ok
            groups[key][1] += len(eps)
        for r in eps:
            o = orig.get((task, r["seed"]))
            if o is not None:
                better += strict(r) and not strict(o)
                worse += strict(o) and not strict(r)
    lines += ["", "| group | strict | 95% CI |", "| --- | --- | --- |"]
    for key, (k, n) in sorted(groups.items()):
        lo, hi = wilson(k, n)
        lines.append(f"| {' '.join(key)} | {k}/{n} | {lo * 100:.0f}–{hi * 100:.0f}% |")
    for task in sorted({t.split("@")[0] for t, _ in rows}):
        eps = [o for (t, s), o in orig.items() if t == task
               and any(k[0].startswith(task + "@") and k[1] == s for k in rows)]
        lines.append(f"| {task} own instruction | {sum(strict(o) for o in eps)}/{len(eps)} | |")
    lines.append(f"\nEach paraphrase episode against the own instruction on its seed: {better} "
                 f"better, {worse} worse (sign test p = {sign_test(better, worse):.4f}).")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Report maroc-run --paraphrases runs.")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--orig", action="append", default=[],
                    help="runs of the tasks' own instructions on the same seeds")
    ap.add_argument("--structures", action="store_true",
                    help="the runs are of STRUCTURES (lego_bridge, lego_wall)")
    args = ap.parse_args()
    print(structures_report(args.runs) if args.structures else report(args.runs, args.orig))
