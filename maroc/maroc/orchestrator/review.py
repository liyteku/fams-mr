"""Instruction review: holds a plan the checks have accepted to what the
user's instruction explicitly asks for.

The checks prove that a plan can run and reaches the plan's own goal; they
cannot see whether it does what the instruction asks: where objects must end
up, which arm does what, and how an object is passed on. A small planner
model often copies the transfer method of the prompt's example instead of the
one asked for, or writes a goal that stops short of the
instruction's, and such a plan passes every check.

The review has two halves. The model reads the instruction and the names in
the cell, never a plan, and writes down what the instruction asks for as
fields with fixed choices, quoting the instruction's words for each. Code
then keeps only what the quoted words support and compares that with the
plan. The model no longer judges whether a plan does what is asked: that
judgement was where a 4B model kept going wrong. As the request holds no plan, a run asks once per instruction.

The review can only turn a plan down, never let one through that the
checks rejected.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace

from maroc.coord.taskgraph import Node, TaskGraph
from maroc.llm import LLMClient, LLMTruncated, extract_json

REVIEW_VERSION = "review-v15"
# Say which region each thing is in now, in a cell whose table is in regions
# (off by default).
REVIEW_WHERE = False

# The model sees the instruction and no plan, and writes down what the
# instruction asks for: goals, the arms it names, how an object passes from
# one arm to another, and stacks in a given order, each with the words it
# rests on. Whether a plan does it is decided by code. Depending on the cell
# the request also gives: a sorter's holes among the names and places; on a
# table in regions (the open table), each thing's Chinese name and size, the
# areas by row and column (Cell.said), options in one of three ways of
# asking (Cell.option, FORMS), and stacks that may leave out their order or
# place; on a table with a Duplo baseplate, where on the plate an object goes
# ("where") and what brick it stands beside ("beside"), a stack of all the
# bricks of a kind, and, where the words speak of layers, a wall, a bridge or
# a brick across others (_SAYS_LAYERS; always in the three-arm brick cell),
# a "layer" in each goal entry (LAYER_LINE). A brick above layer 0 keeps its
# layer (_layered), and one laid across others is marked "across". A reply
# that writes nothing down is asked once more (AGAIN, ASK_AGAIN).
# coverage_gaps checks a B4 reply against the instruction's own words: every
# brick it names by colour must be in the reply, and a brick the words put at
# a side or the front or back of the plate must have that in its "where"
# ("前后居中" and "centred front to back" name neither front nor back,
# _FRONT_BACK); translate.py then asks once more with the gaps named (GAPS,
# GAPS_OPEN on the open table).
REVIEW_SYSTEM = """You read a user's instruction to a cell of robot arms and write down what \
it explicitly asks for. You see no plan: code compares what you write down with each plan. So \
write down only what the instruction itself says, never what you would add or what you think \
a good plan does.

- "goal": where objects must be when the work is done. One entry for each object whose final \
place the instruction gives: the object and what it must rest on at the end (not a place it \
passes through on the way).
- "arms": one entry for each part of the instruction that says which arm does something with \
an object: "words" (that part of the instruction, copied exactly), "arm" (the arm those words \
name) and "object". If the instruction names no arm, this list is empty.
- "transfers": one entry for each part of the instruction that says how an object gets from \
one arm to another: "words" (copied exactly), "object", "how" ("in the air": one arm hands it \
straight to the other; "on the table": one arm sets it down and another picks it up from \
there) and "zone" (the zone those words name for it; "" if none). If the instruction does not \
say how, this list is empty.
- "towers": one entry for each stack of objects the instruction asks for in a given order: \
"words" (the part of the instruction that gives the order, copied exactly), "on" (what the \
bottom object of the stack stands on) and "bottom_to_top" (the objects of the stack, the one \
at the bottom first and the one at the top last). If the instruction asks for no stack, or \
does not say the order, this list is empty.

Reply with a single JSON object and nothing else."""

_GOAL_END = "(not a place it passes through on the way)."
REVIEW_SYSTEM_HOLES = REVIEW_SYSTEM.replace(
    _GOAL_END, _GOAL_END + " A block put into a box through a hole in its lid ends up in that "
    "hole: give the hole as what it rests on.")
assert REVIEW_SYSTEM_HOLES != REVIEW_SYSTEM
# review-v11: what a goal entry also says when its object goes on a Duplo
# baseplate (bricks.PARTS, seen from the front of the table).
PLATES_LINE = (' When the object goes on a Duplo baseplate, the entry also gives "where": the part '
               'of the plate the instruction names for it ("middle", "left", "right", "front", '
               '"back", or a corner such as "back left"; seen from the front of the table, where '
               'the near side is the front: 上 and 后 are the back, 下 and 前 the front), or "" if '
               'it names none; and "beside": the brick the instruction says it must stand right '
               'next to, or "" if none. For anything else both are "".')
# review-v13: what a goal entry also says when B4 asks an instruction whose
# words speak of layers (_SAYS_LAYERS) on a table with a baseplate.
LAYER_LINE = (' For a brick, "layer": 0 when it is pressed onto the plate itself, 1 when it goes '
              'on top of bricks of layer 0, 2 on top of bricks of layer 1, and so on; 0 for '
              'anything else.')
_SAYS_LAYERS = re.compile(r"层|墙|桥|横跨|跨在|跨过|架在|接缝|错缝|\blayers?\b|\bcourses?\b|"
                          r"\bwalls?\b|\bbridges?\b|\bacross\b|\bspan", re.I)
# Words that lay a brick across others: a bridge's deck on its piers, a
# wall's brick over the joint below.
_SAYS_ACROSS = re.compile(r"横跨|跨在|跨过|跨着|骑在|架在|搭在|接缝|错缝|缝|两头|两端|一头|"
                          r"\bacross\b|\bspan|\bstraddl|\bbridg|\bjoint\b|\bseams?\b|"
                          r"\b(?:one|each|other|both|either) ends?\b", re.I)


# review-v10: the open table's options carry the Chinese names (Cell.option),
# and an open-table request is asked in FORMS ways (TranslatePlanner votes).
OPTIONS_ZH = True
# How the options are written in each way of asking (Cell.option), and the
# ways an open-table request is asked in (TranslatePlanner votes over them).
STYLES = ("en+zh", "zh+en", "en", "zh")
FORMS = (2, 3, 0)
# review-v10: the open table's areas named in one sentence, front row first,
# rather than one clause each in alphabetical order (21 clauses that left
# qwen3.5:4b writing nothing down for "put the cubes on the plates of their
# colour").
COMPACT_ZONES = True
# On the open table a goal entry may name every object sent to one place
# ("put all the cubes in the front row"). Off by default: with the areas
# named together (COMPACT_ZONES) one entry per object does as well, and with
# groups "put the cubes on the plates of their colour" can come back empty.
GOAL_GROUPS = False
_GOAL_V8 = (
    '- "goal": where objects must be when the work is done. One entry for each object whose '
    'final place the instruction gives: the object and what it must rest on at the end (not a '
    'place it passes through on the way).')
_GOAL_GROUPS = (
    '- "goal": where objects must be when the work is done. One entry for each place the '
    'instruction sends objects to: "objects" (every object it sends there; "all the cubes" are '
    'the things that are cubes, see what each thing is) and "on" (what they must rest on at the '
    'end, not a place they pass through on the way).')
# review-v14: said with the gaps coverage_gaps finds, after the first reply.
GAPS_ASK = ("Your reply does not yet match the instruction:\n{gaps}\nReply again in full: fix "
            "these, and keep the rest as it was where it was right.")
# Said when a request is asked again because its first reply wrote nothing
# down (TranslatePlanner, review-v10; a plan's review, review-v12).
AGAIN = ("Every instruction here asks for objects to be moved: write down where each object it "
         "names must end up.")
# review-v12: a plan's review whose reply writes nothing down is asked once
# more with AGAIN, and that reply taken if it writes something down.
ASK_AGAIN = True


def writes_down(requirements: list[dict]) -> bool:
    """Whether requirements send anything somewhere (a goal or a stack):
    every instruction of these tasks asks for objects to be moved."""
    return any(r["kind"] in ("goal", "tower") for r in requirements)

# review-v10: in a cell whose table is in regions, a stack is written down
# whenever one is asked for, in the order said or else larger ones lower, on
# the place said or else where its bottom one stands now (HERE).
HERE = "where its bottom one is now"
_TOWERS_V8 = (
    '- "towers": one entry for each stack of objects the instruction asks for in a given order: '
    '"words" (the part of the instruction that gives the order, copied exactly), "on" (what the '
    'bottom object of the stack stands on) and "bottom_to_top" (the objects of the stack, the one '
    'at the bottom first and the one at the top last). If the instruction asks for no stack, or '
    'does not say the order, this list is empty.')
_TOWERS_REGIONS = (
    '- "towers": one entry for each stack of objects the instruction asks for (a tower, things '
    'put on one another): "words" (the part of the instruction that asks for the stack, copied '
    'exactly), "on" (what the bottom object of the stack stands on; "' + HERE + '" if the '
    'instruction does not say) and "bottom_to_top" (the objects of the stack, the one at the '
    'bottom first and the one at the top last: in the order the instruction gives, or, if it '
    'gives none, larger ones lower). Put in a stack exactly the things the instruction names '
    'for it: "the cubes" are the things that are cubes (see what each thing is), not every '
    'thing. If the instruction asks for no stack, this list is empty.')


def review_system(cell: Cell, layers: bool = False) -> str:
    """REVIEW_SYSTEM, with the line on holes in a cell that has them, the
    stacks of review-v10 in a cell whose table is in regions, and the
    baseplates' parts of review-v11 in a cell that has one (and with
    `layers`, review-v13's layers)."""
    text = REVIEW_SYSTEM_HOLES if cell.holes else REVIEW_SYSTEM
    if cell.plates:
        assert _GOAL_END in text, "REVIEW_SYSTEM's goal line changed"
        text = text.replace(_GOAL_END, _GOAL_END + PLATES_LINE + (LAYER_LINE if layers else ""))
    if cell.notes:
        assert _TOWERS_V8 in text, "REVIEW_SYSTEM's towers line changed"
        text = text.replace(_TOWERS_V8, _TOWERS_REGIONS)
        if GOAL_GROUPS:
            assert _GOAL_V8 in text, "REVIEW_SYSTEM's goal line changed"
            text = text.replace(_GOAL_V8, _GOAL_GROUPS)
    return text


def groups(cell: Cell) -> bool:
    """Whether a goal entry names several objects (review-v10)."""
    return bool(cell.notes) and GOAL_GROUPS


AIR, TABLE, NOT_SAID = "in the air", "on the table", "not said"
NAMED = ("object", "on", "beside")    # reply fields that hold one of the cell's names


@dataclass
class Cell:
    """What the review knows about the cell besides the plan."""
    arms: list[str]                       # left to right: instructions say "the left arm"
    zones: set[str]
    labels: dict[str, str] = field(default_factory=dict)   # name -> what it is
    objects: list[str] = field(default_factory=list)       # the names that can be moved
    in_zone: dict[str, str] = field(default_factory=dict)  # fixture -> zone it lies in
    # Object -> what it rests on (a fixture or object), the zone it lies in,
    # or None for the bare table, before the plan starts. An object missing
    # here is somewhere unknown: a plan that leaves it there is not judged.
    start: dict[str, str | None] = field(default_factory=dict)
    # Holes in a sorter's lid (shapes3): a block put through one ends up in
    # it. They are among the labels too: names and places.
    holes: set[str] = field(default_factory=set)
    # The open table (review-v9): thing -> the region it is in now.
    regions: dict[str, str] = field(default_factory=dict)
    # The open table (review-v10): thing -> what it is in Chinese and its
    # size; movable thing -> (footprint, height) in m, to order a stack by.
    notes: dict[str, str] = field(default_factory=dict)
    sizes: dict[str, tuple[float, float]] = field(default_factory=dict)
    # The open table's areas, front row first, and its whole rows and
    # columns (zones too), named together in the request (COMPACT_ZONES).
    areas: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    # A row or column -> the areas that make it up: a thing in one of them
    # is in the row (objections).
    parts: dict[str, set[str]] = field(default_factory=dict)
    # A row or column -> the words that name it: offered only when said.
    line_words: dict[str, str] = field(default_factory=dict)
    # Thing or area -> the patterns an instruction names it by (supports).
    words: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Duplo baseplates: several bricks go on one side by side,
    # each pressed on at its own place, not stacked; and the bricks.
    plates: set[str] = field(default_factory=set)
    bricks: set[str] = field(default_factory=set)
    # Their studs (n along x, m along y): what a brick pressed on at a place
    # on a plate's studs rests on (plan_facts).
    studs: dict[str, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg) -> Cell:
        """From a maroc.sim.scene.SceneConfig."""
        labels = {o.name: o.label or "a box" for o in cfg.objects}
        labels |= {f.name: f.label or f.kind for f in cfg.fixtures}
        holes = {h.name: f"{h.label or h.shape}, in the lid of {f.name}"
                 for f in cfg.fixtures for h in f.holes}
        labels |= holes
        in_zone = {f.name: z.name for f in cfg.fixtures for z in cfg.zones
                   if z.contains(f.pos[:2])}
        return cls([a.name for a in sorted(cfg.arms, key=lambda a: a.pos[0])],
                   {z.name for z in cfg.zones}, labels, [o.name for o in cfg.objects], in_zone,
                   holes=set(holes),
                   plates={f.name for f in cfg.fixtures if getattr(f, "studs", (0, 0)) != (0, 0)},
                   bricks={o.name for o in cfg.objects if getattr(o, "studs", (0, 0)) != (0, 0)},
                   studs={t.name: tuple(t.studs) for t in [*cfg.objects, *cfg.fixtures]
                          if getattr(t, "studs", (0, 0)) != (0, 0)})

    @classmethod
    def from_world(cls, world) -> Cell:
        """From a maroc.orchestrator.checks.World: also where each object is now."""
        cfg, preds = world.scene.cfg, world.preds
        cell = cls.from_config(cfg)
        things = [f.name for f in cfg.fixtures] + cell.objects
        for o in cell.objects:
            on = next((x for x in things if x != o and preds.on(o, x)), None)
            if on is None:
                xy = preds.obj_pos(o)[:2]
                on = next((z.name for z in cfg.zones if z.contains(xy)), None)
            cell.start[o] = on
        areas = [z for z in cfg.zones if z.area]
        if areas:
            for x in things:
                xy = (preds.obj_pos(x)[:2] if x in cell.objects
                      else next(f.pos[:2] for f in cfg.fixtures if f.name == x))
                where = next((z.name for z in areas if z.contains(xy)), None)
                if where is not None:
                    cell.regions[x] = where
            from maroc.opentable import objects as O
            from maroc.opentable.cell import AREA_ZH, LINE_WORDS, LINES, area_words
            for t in [*cfg.objects, *cfg.fixtures]:
                cell.notes[t.name] = O.brief(t)
                cell.words[t.name] = O.words(t)
            for z in areas:
                if area_words(z.name) is not None:
                    cell.words[z.name] = area_words(z.name)
            for z in areas:
                if z.name in AREA_ZH:
                    cell.notes[z.name] = AREA_ZH[z.name]
                    cell.areas.append(z.name)
                elif z.name in LINES:
                    cell.notes[z.name] = LINES[z.name]
                    cell.lines.append(z.name)
                    cell.line_words[z.name] = LINE_WORDS[z.name]
                    cell.parts[z.name] = {
                        r.name for r in areas if r.name in AREA_ZH and all(
                            abs(r.center[i] - z.center[i]) + r.half_size[i]
                            <= z.half_size[i] + 1e-6 for i in (0, 1))}
            for o in cfg.objects:
                foot = o.half_size[0] if o.shape == "cylinder" else max(o.half_size[:2])
                cell.sizes[o.name] = (float(foot), float(o.half_size[2]))
        return cell

    @classmethod
    def from_layout(cls, layout: dict) -> Cell:
        """From a layout as recorded in an episode's meta.json."""
        objects = [o["name"] for o in layout.get("objects", [])]
        labels = {o["name"]: o.get("label") or "a box" for o in layout.get("objects", [])}
        labels |= {f["name"]: f.get("label") or f.get("kind", "a fixture")
                   for f in layout.get("fixtures", [])}
        holes = {h["name"]: f"{h.get('label') or h.get('shape')}, in the lid of {f['name']}"
                 for f in layout.get("fixtures", []) for h in f.get("holes", ())}
        labels |= holes
        in_zone = {}
        for f in layout.get("fixtures", []):
            for z in layout["zones"]:
                if "center" in z and all(abs(f["pos"][i] - z["center"][i]) <= z["half_size"][i]
                                         for i in (0, 1)):
                    in_zone[f["name"]] = z["name"]
        return cls([a["name"] for a in sorted(layout["arms"], key=lambda a: a["pos"][0])],
                   {z["name"] for z in layout["zones"]}, labels, objects, in_zone,
                   holes=set(holes))

    def said(self, instruction: str) -> Cell:
        """The cell as offered for this instruction: a whole row or column
        only if the instruction names one (LINE_WORDS)."""
        gone = {z for z, words in self.line_words.items()
                if not re.search(words, instruction, re.I)}
        if not gone:
            return self
        return replace(self, zones=self.zones - gone, lines=[z for z in self.lines if z not in gone],
                       notes={k: v for k, v in self.notes.items() if k not in gone},
                       parts={k: v for k, v in self.parts.items() if k not in gone},
                       line_words={k: v for k, v in self.line_words.items() if k not in gone})

    def supports(self, requirements: list[dict], instruction: str) -> bool:
        """Whether the instruction's words name every thing and area these
        requirements send somewhere (review-v10): a thing by its kind, an
        area by its row and column. A stack's place where its bottom one
        already is needs no words. B4 prefers replies the words support."""
        def named(n: str) -> bool:
            return all(re.search(w, instruction, re.I) for w in self.words.get(n, ()))
        for r in requirements:
            if r["kind"] == "goal" and not (named(r["object"]) and named(r["on"])):
                return False
            if r["kind"] == "tower":
                bottom = r["objects"][0]
                here = r["on"] in (self.start.get(bottom), self.regions.get(bottom))
                if not (all(named(o) for o in r["objects"]) and (here or named(r["on"]))):
                    return False
        return True

    def pruned(self, requirements: list[dict], instruction: str) -> list[dict] | None:
        """These requirements less the things they send somewhere that the
        instruction's words do not name (b4-v6): asked to put
        "all the bricks" on the baseplate, qwen3.5:4b put the purple cube there
        too, in every way of asking. Only when the words name some of the
        things moved by their kind and leave others out; None when nothing
        is left out, or nothing would be left ("move everything to the left"
        names no thing by its kind)."""
        def named(n: str) -> bool:
            return bool(self.words.get(n)) and all(re.search(w, instruction, re.I)
                                                    for w in self.words[n])
        out, left_out = [], False
        for r in requirements:
            if r["kind"] == "goal" and r["object"] in self.words and not named(r["object"]):
                left_out = True
                continue
            if r["kind"] == "tower":
                keep = [o for o in r["objects"] if o not in self.words or named(o)]
                if len(keep) < len(r["objects"]):
                    left_out = True
                    if len(keep) < 2:
                        continue
                    r = {**r, "objects": keep}
                    if "bottom_to_top" in r:
                        r["bottom_to_top"] = keep
            out.append(r)
        moved = [r for r in out if r["kind"] in ("goal", "tower")]
        return out if left_out and moved else None

    def names(self) -> str:
        parts = [f"{n} is the {label}" + (f" ({self.notes[n]})" if self.notes.get(n) else "")
                 for n, label in self.labels.items()]
        together = set(self.areas) | set(self.lines) if COMPACT_ZONES else set()
        parts += [f"{z} is a shared zone, an area of the table"
                  + (f" ({self.notes[z]})" if self.notes.get(z) else "")
                  for z in sorted(self.zones) if z not in together]
        if together:
            def named(zs):
                return ", ".join(f"{z} ({self.notes[z]})" if self.notes.get(z) else z for z in zs)
            if self.areas:
                parts.append(f"the table's areas, zones, front row first: {named(self.areas)}")
            if self.lines:
                parts.append("whole rows and columns of areas, zones too: "
                             f"{named(self.lines)}")
        return "; ".join(parts)

    def places(self) -> list[str]:
        """What an object can be put on or in (the open table's areas front
        row first, then its rows and columns)."""
        ordered = [*self.areas, *self.lines]
        return [*self.labels, *sorted(self.zones - set(ordered)), *ordered]

    def option(self, name: str, form: int = 0) -> str:
        """How a name is offered in the reply's form: what it is first, then
        the name, so that "the blue plate" is chosen by "plate" and not by
        "blue" (v6 at first put the bar on blue_block, the blue block).

        review-v10: the open table's things and areas are offered with their
        Chinese names too, written in one of STYLES (form): "en+zh", an
        area's Chinese name first ("前排 / zone front_row") and a thing's
        after its English one ("red cube / 红色方块"); "zh+en", both Chinese
        first; "en", no Chinese (as elsewhere); "zh", Chinese only. An
        option's first words decide which names the model can still reach:
        "zone center" let it go on to center_row for "the middle of the
        table", and "red" to the red cube for "红色马克杯"."""
        style = STYLES[form] if OPTIONS_ZH else "en"
        zh = self.notes.get(name, "").split(",")[0].strip() if style != "en" else ""
        if name in self.zones:
            if not zh:
                return f"zone {name} ({name})"
            return f"{zh} ({name})" if style == "zh" else f"{zh} / zone {name} ({name})"
        label = self.labels.get(name, "").split(",")[0].strip()
        if zh and zh != label:
            label = (zh if style == "zh" or not label else
                     f"{zh} / {label}" if style == "zh+en" else f"{label} / {zh}")
        return f"{label} ({name})" if label else name

    def name_of(self, option: str) -> str:
        """The name an option of the reply's form stands for."""
        m = re.fullmatch(r".*\(([^()]+)\)", option.strip())
        return m.group(1) if m else option.strip()


def review_request(instruction: str, cell: Cell, again: bool = False) -> str:
    where = ""
    if REVIEW_WHERE and cell.regions:
        where = ("Where things are now: " + "; ".join(f"{x} is in region {z}"
                                                       for x, z in cell.regions.items()) + ".\n")
    return (f"Instruction: {instruction}\n\n"
            f"The arms, from left to right: {', '.join(cell.arms)}.\n"
            f"Objects that can be moved: {', '.join(cell.objects)}.\n"
            f"Names: {cell.names()}.\n{where}\n"
            + (f"{AGAIN}\n" if again else "")
            + 'Reply with "goal", "arms", "transfers" and "towers" for this instruction.')


def review_schema(cell: Cell, form: int = 0, layers: bool = False) -> dict:
    """The reply's form; names can only be the cell's own (with `layers`, a
    goal entry's layer too, review-v13)."""
    def one_of(options) -> dict:
        return {"type": "string", "enum": list(dict.fromkeys(options))}

    def entries(props: dict) -> dict:
        return {"type": "array",
                "items": {"type": "object", "properties": props, "required": list(props)}}

    objects = [cell.option(o, form) for o in cell.objects or cell.labels]
    places = [cell.option(p, form) for p in cell.places()]
    goal = ({"objects": {"type": "array", "items": one_of(objects)}, "on": one_of(places)}
            if groups(cell) else {"object": one_of(objects), "on": one_of(places)})
    if cell.plates and not groups(cell):
        from maroc.sim.bricks import PARTS
        goal["where"] = one_of(["", *PARTS])
        goal["beside"] = one_of(["", *(cell.option(b, form) for b in cell.objects
                                        if b in cell.bricks)])
        if layers:
            goal["layer"] = {"type": "integer", "enum": [0, 1, 2, 3]}
    return {
        "type": "object",
        "properties": {
            "goal": entries(goal),
            "arms": entries({"words": {"type": "string"}, "arm": one_of([*cell.arms, ""]),
                             "object": one_of(objects)}),
            "transfers": entries({"words": {"type": "string"}, "object": one_of(objects),
                                  "how": one_of([AIR, TABLE, NOT_SAID]),
                                  "zone": one_of([*sorted(cell.zones), ""])}),
            "towers": entries({"words": {"type": "string"},
                               "on": one_of(places + ([HERE] if cell.notes else [])),
                               "bottom_to_top": {"type": "array", "items": one_of(objects)}}),
        },
        "required": ["goal", "arms", "transfers", "towers"],
    }


# --- What the quoted words support -------------------------------------------
#
# The model quotes the instruction for each arm and transfer it writes down.
# Code keeps an entry only if the quote is in the instruction and itself says
# what the entry claims: it names that arm, it says "in the air" or "on the
# table". These word lists can only drop what the model wrote, never add a
# requirement: a way of saying it they miss lets a plan through unchecked.

_NOT_TEXT = re.compile(r"[\W_]+")
_ARM_WORD = re.compile(r"臂|\barms?\b", re.I)
_LEFT = re.compile(r"左|\bleft", re.I)
_RIGHT = re.compile(r"右|\bright", re.I)
_MIDDLE = re.compile(r"中间|中央|\bmiddle\b|\bcent(?:re|er)\b", re.I)
_SAYS_AIR = re.compile(r"空中|半空|手递手|\bin the air\b|\bmid-?air\b|\bhand[- ]to[- ]hand\b", re.I)
_SAYS_TABLE = re.compile(r"桌|\btables?\b|放下|\b(?:set|put|lay|leave)s?\b.*\bdown\b", re.I)
_SAYS_PUT = re.compile(r"放|\b(?:place|put|set|leave|drop)s?\b", re.I)
# Words that give an order of stacked objects. "垫子上" (on the pad) is only
# where something goes, so a bare 上 does not count.
_SAYS_STACK = re.compile(r"塔|叠|堆|摞|垒|最上|最下|最底|最顶|上面|下面|上边|下边|上层|下层|底下|底层|"
                         r"顶上|顶层|中间|从下|从上|自下|\bstack|\btower|\bpile|\btop\b|"
                         r"\bbottom\b|\babove\b|\bbelow\b|\bbeneath\b|\bunder\b|\bmiddle\b", re.I)


def _norm(text: str) -> str:
    return _NOT_TEXT.sub("", text.lower())


def _quotes(words: str, instruction: str) -> bool:
    w = _norm(words)
    return len(w) >= 2 and w in _norm(instruction)


def _token(name: str, words: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", words) is not None


def arms_named(words: str, arms: list[str]) -> set[str]:
    """The arms a part of an instruction names: by name ("arm B") or by where
    it stands ("the left arm", "右臂", "the middle arm")."""
    named = {a for a in arms if _token(a, words)}
    if _ARM_WORD.search(words):
        if _LEFT.search(words):
            named.add(arms[0])
        if _RIGHT.search(words):
            named.add(arms[-1])
        if len(arms) >= 3 and len(arms) % 2 and _MIDDLE.search(words):
            named.add(arms[len(arms) // 2])
    return named


def _says(how: str, words: str, zones: set[str]) -> bool:
    if how == AIR:
        return _SAYS_AIR.search(words) is not None
    return (_SAYS_TABLE.search(words) is not None
            or (_SAYS_PUT.search(words) is not None and any(_token(z, words) for z in zones)))


def ground(reply: dict, instruction: str, cell: Cell,
           layers: bool = False) -> tuple[list[dict], list[dict]]:
    """The requirements the instruction's words support, and the entries
    dropped (each with why). `layers`: the goal entries give each brick's
    layer (review-v13)."""
    kept: list[dict] = []
    dropped: list[dict] = []
    things = set(cell.places())
    ends: dict[str, list[str]] = defaultdict(list)
    extras: dict[str, dict] = {}
    upper: dict[str, dict] = {}
    goals = []
    for g in reply["goal"]:
        if g["object"] not in cell.objects or g["on"] not in things or g["on"] == g["object"]:
            dropped.append({"kind": "goal", **g, "why": "not an object and a place in the cell"})
        else:
            goals.append(g)
    levels: dict[str, int] = {}
    if layers:
        goals, levels = _layered(goals, cell, dropped)
    for g in goals:
        if g["on"] not in ends[g["object"]]:
            ends[g["object"]].append(g["on"])
        if g["on"] in cell.plates and g["object"] not in extras:
            extras[g["object"]] = _on_plate(g, instruction, cell, dropped)
        if layers and g["object"] not in upper:
            upper[g["object"]] = _upper(g, instruction, cell)
    for o, ons in ends.items():
        if len(ons) > 1:   # it cannot end up in two places: which one is meant is unclear
            dropped.append({"kind": "goal", "object": o, "on": ons,
                            "why": "more than one place to end up"})
        else:
            kept.append({"kind": "goal", "object": o, "on": ons[0],
                         **(extras.get(o, {}) if ons[0] in cell.plates else {}),
                         **upper.get(o, {})})
    across = {r["object"] for r in kept if r.get("across")}
    for a in reply["arms"]:
        if not a["arm"]:
            continue
        if not _quotes(a["words"], instruction):
            dropped.append({"kind": "arm", **a, "why": "the words are not in the instruction"})
        elif a["arm"] not in arms_named(a["words"], cell.arms):
            dropped.append({"kind": "arm", **a, "why": f"the words do not name {a['arm']}"})
        elif a["object"] in cell.objects:
            kept.append({"kind": "arm", "words": a["words"], "arm": a["arm"],
                         "object": a["object"]})
    for t in reply["transfers"]:
        if t["how"] not in (AIR, TABLE) or t["object"] not in cell.objects:
            continue
        if not _quotes(t["words"], instruction):
            dropped.append({"kind": "transfer", **t, "why": "the words are not in the instruction"})
        elif not _says(t["how"], t["words"], cell.zones):
            dropped.append({"kind": "transfer", **t, "why": f"the words do not say {t['how']}"})
        else:
            zone = t["zone"] if t["zone"] in cell.zones and _token(t["zone"], t["words"]) else ""
            kept.append({"kind": "transfer", "words": t["words"], "object": t["object"],
                         "how": t["how"], "zone": zone})
    towers = []
    for t in reply.get("towers", []):
        objs = t["bottom_to_top"]
        if cell.notes and len(objs) < 2:
            every = _all_of_kind(t["words"], cell)
            if len(every) >= 2:
                objs = every
                t = {**t, "bottom_to_top": objs}
        if cell.notes and objs and set(objs) <= set(cell.objects):
            t = _stack_on_table(t, list(objs), instruction, cell, ends)
            objs = t["bottom_to_top"]
        if (len(objs) < 2 or len(set(objs)) < len(objs) or not set(objs) <= set(cell.objects)
                or t["on"] not in things or t["on"] in objs):
            dropped.append({"kind": "tower", **t, "why": "not two or more objects of the cell "
                                                         "on a place"})
        elif not _quotes(t["words"], instruction):
            dropped.append({"kind": "tower", **t, "why": "the words are not in the instruction"})
        elif not _SAYS_STACK.search(t["words"]):
            dropped.append({"kind": "tower", **t, "why": "the words do not say how they stack"})
        elif layers and not _stacked(t["on"], objs, levels, across, cell):
            # review-v13: a wall's courses written down as one stack. Its
            # bricks with no goal of their own go where it puts them.
            dropped.append({"kind": "tower", **t, "why": "the layers put its bricks side by side "
                                                         "or lay one across others"})
            for below, o in zip([t["on"], *objs], objs):
                if o not in ends:
                    ends[o].append(below)
                    g = {"object": o, "on": below}
                    kept.append({"kind": "goal", **g, **_upper(g, instruction, cell)})
        else:
            towers.append({"kind": "tower", "words": t["words"], "on": t["on"],
                           "objects": list(objs)})
    for t in towers:   # an object cannot be in two stacks: which one is meant is unclear
        if any(u is not t and set(u["objects"]) & set(t["objects"]) for u in towers):
            dropped.append({**t, "why": "an object in more than one stack"})
        else:
            kept.append(t)
    if cell.notes:
        # review-v10: a stack says where each thing in it ends up; goals the
        # model also wrote for them (often the stack the other way up) go.
        stacked = {o for r in kept if r["kind"] == "tower" for o in r["objects"]}
        for r in [r for r in kept if r["kind"] == "goal" and r["object"] in stacked]:
            kept.remove(r)
            dropped.append({**r, "why": "the object is in a stack"})
    unique = {repr(sorted(r.items())): r for r in kept}
    return list(unique.values()), dropped


# review-v11: words that say a part of a baseplate, and a brick beside
# another, for the entries that say so to be kept. A bare 上 is "on" (放到底
# 板上), so only 上 in 左上角, 上半 and the like is the back.
_SAYS_PART = {
    "left": _LEFT, "right": _RIGHT,
    "front": re.compile(r"前|近|[左右]下角|下半|下边的|靠下|\bfront\b|\bnear\b", re.I),
    "back": re.compile(r"后|远|[左右]上角|上半|上边的|靠上|\bback\b|\bfar\b|\brear\b", re.I),
    "middle": re.compile(r"中间|中央|正中|中心|\bmiddle\b|\bcent(?:re|er)\b", re.I)}
_SAYS_BESIDE = re.compile(r"挨|旁边|边上|紧靠|靠着|贴着|并排|\bnext to\b|\bbeside\b", re.I)
# review-v15: front and back said together name a direction, not a part:
# "前后居中", "前后正中间" and "centred front to back" say neither the front
# nor the back (qwen3.5:4b wrote "front" and "back" for them).
_FRONT_BACK = re.compile(r"前后|前後|\bfront(?:[- ]to[- ]|[- ]and[- ]|-)(?:the\s+)?back\b|"
                         r"\bback(?:[- ]to[- ]|[- ]and[- ])(?:the\s+)?front\b", re.I)
# Words that ask for all of a kind of thing ("把所有乐高叠起来").
_SAYS_ALL = re.compile(r"所有|全部|全都|统统|这些|\ball\b|\bevery\b|\beach\b", re.I)


def _on_plate(g: dict, instruction: str, cell: Cell, dropped: list[dict]) -> dict:
    """The part of a baseplate and the brick beside that a goal entry gives,
    kept if the instruction's words say a part that way and a brick
    beside; else dropped (review-v11)."""
    from maroc.sim.bricks import PARTS
    out = {}
    where = g.get("where") or ""
    if where:
        sx, sy = PARTS.get(where, (0, 0))
        ways = (["middle"] if where == "middle" else
                [w for w, s in (("left", -sx), ("right", sx), ("front", -sy), ("back", sy)) if s > 0])
        said = _FRONT_BACK.sub(" ", instruction)
        if where in PARTS and all(_SAYS_PART[w].search(said) for w in ways):
            out["where"] = where
        else:
            dropped.append({"kind": "where", "object": g["object"], "where": where,
                            "why": "the words do not say that part of the plate"})
    beside = g.get("beside") or ""
    if beside:
        if beside in cell.bricks and beside != g["object"] and _SAYS_BESIDE.search(instruction):
            out["beside"] = beside
        else:
            dropped.append({"kind": "beside", "object": g["object"], "beside": beside,
                            "why": "the words do not say it stands beside a brick"})
    return out


def _layer(g: dict) -> int:
    return max(0, int(g.get("layer") or 0))


def _layered(goals: list[dict], cell: Cell, dropped: list[dict]
             ) -> tuple[list[dict], dict[str, int]]:
    """review-v13: goal entries with each brick's layer and what it is "on"
    made to agree, and the layer each brick ends up in where that is known.
    A brick given a layer no higher than that of the brick it is "on"
    cannot rest on it: the layer stands, and it goes on the plate that brick
    is over (qwen3.5:4b wrote a wall's upper course as "green on yellow,
    layer 1"). One given a layer more than one above it rests on it, one
    layer up. Layer 0 for a brick on a brick says nothing: 0 is also what
    the model gives for "anything else"."""
    first: dict[str, dict] = {}
    for g in goals:
        first.setdefault(g["object"], g)

    def on(o: str) -> str | None:
        return first[o]["on"] if o in first else cell.start.get(o)

    def level(o: str, seen: tuple = ()) -> int | None:
        if o not in cell.bricks or o in seen:
            return None
        b, n = on(o), _layer(first[o]) if o in first else 0
        if b in cell.plates:
            return n
        below = level(b, (*seen, o))
        if below is None:
            return n or None
        return n if 1 <= n <= below else below + 1

    def plate(o: str) -> str | None:
        seen = set()
        while o is not None and o not in cell.plates and o not in seen:
            seen.add(o)
            o = on(o) if o in cell.bricks else None
        return o if o in cell.plates else None

    out = []
    for g in goals:
        o, b, n = g["object"], g["on"], _layer(g)
        below = level(b) if o in cell.bricks and b in cell.bricks and n else None
        if below is not None and n <= below and plate(b) is not None:
            dropped.append({"kind": "on", "object": o, "on": b, "layer": n,
                            "why": f"layer {n} is not above {b}, in layer {below}"})
            g = {**g, "on": plate(b)}
        elif below is not None and n > below + 1:
            dropped.append({"kind": "layer", "object": o, "on": b, "layer": n,
                            "why": f"{b} is in layer {below}"})
            g = {**g, "layer": below + 1}
        out.append(g)
    return out, {o: lv for o in first if (lv := level(o)) is not None}


def _upper(g: dict, instruction: str, cell: Cell) -> dict:
    """review-v13: a brick's layer above the plate's own top, and whether
    the words lay it across others (_SAYS_ACROSS: a bridge's deck, a wall's
    brick over a joint), for one that goes on a brick or above layer 0."""
    if g["object"] not in cell.bricks:
        return {}
    n = _layer(g)
    out = {"layer": n} if n else {}
    if (n or g["on"] in cell.bricks) and _SAYS_ACROSS.search(instruction):
        out["across"] = True
    return out


def _stacked(on: str, objs: list[str], levels: dict[str, int], across: set[str],
             cell: Cell) -> bool:
    """review-v13: whether a stack's bricks rest one right on the next as
    their layers have them: none laid across others, and each in the layer
    above the one under it (where both are known; on a plate, layer 0)."""
    below = -1 if on in cell.plates else levels.get(on)
    for o in objs:
        lv = levels.get(o)
        if o in across or (lv is not None and below is not None and lv != below + 1):
            return False
        below = lv
    return True


# review-v14: a brick named by its colour (when no other brick has it), and
# not a baseplate of that colour ("绿色底板", "the green plate"). review-v15:
# nor any other thing of the cell but a baseplate (the open table's cubes,
# dishes and pads).
_COLOURS = {"red": "红", "blue": "蓝", "green": "绿", "yellow": "黄", "white": "白",
            "black": "黑", "orange": "橙", "purple": "紫", "pink": "粉"}
_PLATE_NEXT = re.compile(r"\s*(?:色的|色|的)?\s*(?:乐高|得宝|duplo|6x6)?\s*(?:底板|板|base\s*plate|plate)",
                         re.I)
_CLAUSE = re.compile(r"[，,。；;：:、!！?？\n()（）]|\.(?!\d)")
# The sides of a plate (review-v14: left and right; review-v15: the front
# and back too, the near and far side of the table, as PLATES_LINE has
# them: 上半 and a corner's 上 are the back). English front and back only
# after "the" or before a part's word: "put it back", "in front of".
_SIDE = re.compile(r"左|右|前|后|上半|下半|上角|下角|靠上|靠下|\bleft\b|\bright\b|"
                   r"(?<=\bthe )(?:front|back|rear)\b|"
                   r"\b(?:front|back|rear)(?=[- ](?:left|right|edge|half|side|corner|part|row|end)\b)",
                   re.I)
_SIDE_OF = {"左": "left", "右": "right", "前": "front", "后": "back", "上半": "back",
            "下半": "front", "上角": "back", "下角": "front", "靠上": "back", "靠下": "front",
            "left": "left", "right": "right", "front": "front", "back": "back", "rear": "back"}
# Sides that say no side of the plate: a span from one side to the other, a
# pair, a brick's own end; review-v15: front and back said together
# (_FRONT_BACK), and 前 and 后 that say when or which arm.
_NOT_A_SIDE = re.compile(
    r"左[^，,。；;：:、]{0,12}?到[^，,。；;：:、]{0,8}?右|右[^，,。；;：:、]{0,12}?到[^，,。；;：:、]{0,8}?左|"
    r"前[^，,。；;：:、]{0,12}?到[^，,。；;：:、]{0,8}?后|后[^，,。；;：:、]{0,12}?到[^，,。；;：:、]{0,8}?前|"
    r"一左一右|左右|一前一后|[左右](?:边|侧)?的?那?[头端]|"
    r"然后|之后|以后|最后|随后|后来|稍后|而后|先后|之前|以前|先前|提前|目前|当前|"
    r"[前后](?:面|边)?的?(?:机械)?臂|"
    r"\bleft\b[^,.;:]{0,40}?\bto\b[^,.;:]{0,20}?\bright\b|\bleft[- ]to[- ]right\b|"
    r"\b(?:left|right) and (?:left|right)\b|\b(?:left|right)(?:-hand)? ends?\b|"
    + _FRONT_BACK.pattern, re.I)
_TABLE_SIDE = re.compile(r"桌|\btables?\b", re.I)
_PLATE_WORD = re.compile(r"板|\bplates?\b|\bbaseplates?\b", re.I)
# Between a brick and a side, a word that puts the brick there ("红色靠左边",
# "蓝的在左"); without one, the side is the brick's own ("红色积木左边").
_PUTS = re.compile(r"在|放|压|靠|贴|于|到|摆|搁|按|摁|插|\bat\b|\bon\b|\bto\b|\bagainst\b|\bin\b",
                   re.I)
# After a side, words that make it another brick's ("to the left of the red").
_OF_BRICK = re.compile(r"\s*(?:-hand\s+)?(?:side\s+)?of\s+(?:the\s+)?(?!(?:\w+\s+){0,2}(?:base\s*)?plate)",
                       re.I)


def named_bricks(instruction: str, cell: Cell) -> list[tuple[int, int, str]]:
    """(start, end, brick) for each time the instruction names a brick by
    its colour, where nothing else of the cell but a baseplate has that
    colour (review-v14, v15)."""
    def colour(n: str) -> str:
        return cell.labels.get(n, "").split(" ")[0].lower()
    others = [colour(n) for n in cell.labels if n not in cell.plates]
    found = []
    for b in cell.bricks:
        c = colour(b)
        if c not in _COLOURS or others.count(c) > 1:
            continue
        for m in re.finditer(rf"{_COLOURS[c]}|\b{c}\b", instruction, re.I):
            if not _PLATE_NEXT.match(instruction, m.end()):
                found.append((m.start(), m.end(), b))
    return sorted(found)


def plate_sides(instruction: str, cell: Cell) -> dict[str, dict[str, str]]:
    """Brick -> {side of the plate ("left", "right", "front", "back") -> the
    clause that says it} (review-v14, v15). A side goes with the brick named
    last before it in its clause, or else the first one after it; a span, a
    pair, a brick's end and another brick's side are not sides. Sides the
    words give one brick both ways (left and right) say none."""
    masked = _NOT_A_SIDE.sub(lambda m: " " * len(m.group()), instruction)
    named = named_bricks(instruction, cell)
    out: dict[str, dict[str, str]] = defaultdict(dict)
    cuts = [0, *[m.end() for m in _CLAUSE.finditer(instruction)], len(instruction)]
    for lo, hi in zip(cuts, cuts[1:]):
        here = [x for x in named if lo <= x[0] < hi]
        if _TABLE_SIDE.search(instruction, lo, hi) and not _PLATE_WORD.search(instruction, lo, hi):
            continue   # the table's side ("移到桌子左边"), review-v15
        for m in _SIDE.finditer(masked, lo, hi):
            word = m.group()
            zh = not word.isascii()
            before = [x for x in here if x[1] <= m.start()]
            after = [x for x in here if x[0] >= m.end()]
            if before:
                b = before[-1][2]
                if zh and not _PUTS.search(instruction[before[-1][1]:m.start()]):
                    continue
            elif after:
                b = after[0][2]
            else:
                continue
            if not zh and _OF_BRICK.match(instruction, m.end()):
                continue
            out[b].setdefault(_SIDE_OF[word.lower()], instruction[lo:hi].strip())
    for sides in out.values():
        for a, z in (("left", "right"), ("front", "back")):
            if a in sides and z in sides:
                del sides[a], sides[z]
    return {b: sides for b, sides in out.items() if sides}


# review-v15, the open table: a brick named only as where another goes
# ("放到红色乐高旁边", "next to the red brick") or as one to leave be ("除了
# 红色乐高", "leave the red one") need not end up anywhere.
_REF_AFTER = re.compile(r"\s*(?:色的|色|的)?\s*(?:长)?(?:乐高|积木|得宝|方块|小方块|长条)?\s*的?\s*"
                        r"(?:旁边|左边|右边|左侧|右侧|上面|上边|上方|顶上|前面|后面|边上|附近|一侧|隔壁)")
_REF_BEFORE = re.compile(r"\b(?:next to|beside|on top of|onto|on|of|behind|against|by)\s+(?:the\s+)?$",
                         re.I)
_KEEPS = re.compile(r"除了|除去|不要|别动|别碰|不用|不必|保持|留在|留着|原地|不动|"
                    r"\bexcept\b|\bdon'?t\b|\bdo not\b|\bleave\b|\bkeep\b|\bwithout\b", re.I)


def _to_place(start: int, end: int, instruction: str) -> bool:
    """Whether a brick named at start:end is one the words send somewhere:
    not one named as where another goes, nor in a clause that leaves it be."""
    cuts = [0, *[m.end() for m in _CLAUSE.finditer(instruction)], len(instruction)]
    lo = max(c for c in cuts if c <= start)
    hi = min(c for c in cuts if c > start)
    return not (_REF_AFTER.match(instruction, end) or _REF_BEFORE.search(instruction[lo:start])
                or _KEEPS.search(instruction[lo:hi]))


def coverage_gaps(requirements: list[dict], instruction: str, cell: Cell) -> list[str]:
    """What a reply leaves out of the instruction's own words on a table
    with a baseplate (review-v14, v15), one line for each: a brick the words
    name that the reply never mentions, and a brick on the plate itself
    whose "where" lacks a side of the plate the words give it."""
    if not cell.plates:
        return []
    goals: dict[str, dict] = {}
    seen: set[str] = set()
    for r in requirements:
        if r["kind"] == "goal":
            goals.setdefault(r["object"], r)
            seen |= {r["object"], r["on"], r.get("beside") or ""}
        elif r["kind"] == "tower":
            seen |= {r["on"], *r["objects"]}
    named = [(i, j, b) for i, j, b in named_bricks(instruction, cell)
             if not cell.notes or _to_place(i, j, instruction)]
    gaps = [f"{b}: the instruction names it, but your reply does not say where it must end up."
            for b in dict.fromkeys(b for _, _, b in named) if b not in seen]
    for b, sides in plate_sides(instruction, cell).items():
        g = goals.get(b)
        if b not in seen:
            continue
        clauses = "; ".join(f'"{w}"' for w in dict.fromkeys(sides.values()))
        part = " ".join(x for x in ("front", "back", "left", "right") if x in sides)
        said = f"the instruction puts it at the {part} of the plate ({clauses})"
        if g is None and not any(r["kind"] == "tower" and b in r["objects"] for r in requirements):
            gaps.append(f"{b}: {said}, but your reply gives no goal entry for it.")
        elif g is not None and g["on"] in cell.plates and not _layer(g):
            where = g.get("where") or ""
            if any(side not in where.split() for side in sides):
                gaps.append(f'{b}: {said}, but your reply gives it "where": "{where}".')
    return gaps


def gapped(gaps: list[str]) -> set[str]:
    """The bricks coverage_gaps lines are about."""
    return {g.split(":", 1)[0] for g in gaps}


def _all_of_kind(words: str, cell: Cell) -> list[str]:
    """Every movable thing of the kind words that ask for all of a kind name
    ("把所有乐高叠起来": all the bricks), larger first; [] when they do not."""
    if not _SAYS_ALL.search(words or ""):
        return []
    named = [o for o in cell.objects
             if cell.words.get(o) and all(re.search(w, words, re.I) for w in cell.words[o])]
    return sorted(named, key=lambda o: (-cell.sizes.get(o, (0.0, 0.0))[0],
                                        -cell.sizes.get(o, (0.0, 0.0))[1], o))


# Words that give the order of a stack (review-v10): without them, larger
# ones go lower whatever order the model listed.
_SAYS_ORDER = re.compile(r"小到大|大到小|由小|由大|从小|从大|大的|小的|最下|最上|最底|最顶|底下|顶上|"
                         r"下面|上面|下边|上边|下层|上层|在最|放在.*上面|叠在.*上|放到.*上面|"
                         r"\bbottom\b|\btop\b|\blargest\b|\bsmallest\b|\bbiggest\b|"
                         r"\border\b|\bon top of\b|\bunder\b|\bbelow\b|\babove\b", re.I)


def _stack_on_table(t: dict, objs: list[str], instruction: str, cell: Cell,
                    ends: dict[str, list[str]]) -> dict:
    """A stack on the open table (review-v10). With no order in the
    instruction, larger ones go lower. "on" HERE, or the stack's own bottom
    object (the model's way of saying "where it is"), is where the goals
    written for its objects send them, if they all name one place outside the
    stack ("put the red cube on the red plate, then the blue cube on the red
    cube"), or else where its bottom one stands now."""
    t = dict(t)
    if not _SAYS_ORDER.search(instruction):
        objs = sorted(objs, key=lambda o: (-cell.sizes.get(o, (0.0, 0.0))[0],
                                           -cell.sizes.get(o, (0.0, 0.0))[1], o))
    if t["on"] == HERE or t["on"] in objs:
        said = {p for o in objs for p in ends.get(o, ()) if p not in objs}
        if len(said) == 1:
            here = said.pop()
        else:
            here = cell.start.get(objs[0])
            if here is None or here in objs:
                here = cell.regions.get(objs[0])
        t["on"] = here
    t["bottom_to_top"] = objs
    return t


# --- What the plan does ------------------------------------------------------


def describe_step(n: Node, zones: set[str]) -> str:
    if n.type == "handover":
        return f"{n.giver} hands {n.obj} to {n.taker} in the air over zone {n.zone}"
    if n.skill == "pick":
        return f"{n.arm} picks up {n.args.get('obj')}"
    if n.skill == "place":
        target = n.args.get("target")
        where = f"down on the table inside zone {target}" if target in zones else f"on {target}"
        return f"{n.arm} puts {n.args.get('obj')} {where}"
    if n.skill == "home":
        return f"{n.arm} returns to its home pose"
    if n.skill == "wait":
        return f"{n.arm} waits"
    return f"{n.arm} does {n.skill} {n.args}"


def describe_plan(graph: TaskGraph, zones: set[str]) -> str:
    """One plain sentence per step, in the plan's order."""
    lines = []
    for n in graph.nodes:
        after = graph.predecessors(n.id)
        when = f" (after {', '.join(after)})" if after else ""
        lines.append(f"- {n.id}{when}: {describe_step(n, zones)}.")
    return "\n".join(lines)


@dataclass(frozen=True)
class Pass:
    """An object going from one arm to another."""
    obj: str
    giver: str
    taker: str
    how: str          # AIR or TABLE
    where: str        # the zone of a handover; what it was set down on or in
    step: str         # the handover, or the step that set it down


@dataclass
class PlanFacts:
    holders: dict[str, set[str]]                # object -> arms that hold it at some step
    puts: list[tuple[str, str, str, str]]       # (arm, object, target, step)
    passes: list[Pass]
    end: dict[str, tuple[str, str, str]]        # object -> ("on"|"in"|"held", what, step)
    # A brick pressed onto a plate's studs above layer 0 ->
    # the bricks of the plan right under it: its place's target is the plate.
    rests: dict[str, list[str]] = field(default_factory=dict)


def plan_facts(graph: TaskGraph, zones: set[str],
               studs: dict[str, tuple[int, int]] | None = None,
               plates: set[str] = frozenset()) -> PlanFacts:
    """Who holds, puts down and passes on what, and where objects end up.
    `studs` and `plates` (Cell.studs, Cell.plates): what bricks pressed onto
    a plate's studs rest on."""
    from maroc.sim.bricks import cells, stacked_spot

    f = PlanFacts(defaultdict(set), [], [], {})
    set_down: dict[str, tuple[str, str, str]] = {}   # object -> (arm, target, step)
    spots: dict[str, tuple[str, tuple]] = {}         # brick -> (plate, at), as the plan goes
    for nid in graph.topo_order():
        n = graph.node(nid)
        if n.type == "handover":
            f.passes.append(Pass(n.obj, n.giver, n.taker, AIR, n.zone, nid))
            f.holders[n.obj] |= {n.giver, n.taker}
            f.end[n.obj] = ("held", n.taker, nid)
            set_down.pop(n.obj, None)
        elif n.skill == "pick":
            o = n.args.get("obj")
            if o in set_down and set_down[o][0] != n.arm:
                arm, target, sid = set_down[o]
                f.passes.append(Pass(o, arm, n.arm, TABLE, target, sid))
            set_down.pop(o, None)
            f.holders[o].add(n.arm)
            f.end[o] = ("held", n.arm, nid)
        elif n.skill == "place":
            o, target = n.args.get("obj"), n.args.get("target")
            f.puts.append((n.arm, o, target, nid))
            set_down[o] = (n.arm, target, nid)
            f.end[o] = ("in" if target in zones else "on", target, nid)
            at = n.args.get("at")
            spots.pop(o, None)
            f.rests.pop(o, None)
            if studs and at is not None and o in studs and target in studs:
                if target in plates:
                    spot = tuple(int(v) for v in at)
                elif target in spots:
                    spot = stacked_spot(spots[target][1], studs[target], studs[o], at)
                else:
                    continue
                plate = target if target in plates else spots[target][0]
                spots[o] = (plate, spot)
                mine, k = cells(studs[o], spot), spot[2]
                if k > 0 and target in plates:
                    f.rests[o] = [b for b, (q, a) in spots.items() if b != o and q == plate
                                  and a[2] == k - 1 and cells(studs[b], a) & mine]
        elif n.skill in ("twist", "hold"):
            # The hard tasks: twist takes the cap off and
            # holds it; hold keeps a bottle where it stands.
            o = n.args.get("obj")
            f.holders[o].add(n.arm)
            if n.skill == "twist":
                set_down.pop(o, None)
                f.end[o] = ("held", n.arm, nid)
        elif n.skill == "carry":
            o, target = n.args.get("obj"), n.args.get("target")
            f.holders[o].add(n.arm)
            f.end[o] = ("on", target, nid)
    return f


def _at(thing: str | None, zones: set[str]) -> str:
    if thing is None:
        return "on the table"
    return f"in zone {thing}" if thing in zones else f"on {thing}"


def _pass_text(p: Pass, zones: set[str]) -> str:
    if p.how == AIR:
        return f"{p.giver} hands it to {p.taker} in the air over zone {p.where} (step {p.step})"
    return f"{p.giver} sets it down {_at(p.where, zones)} for {p.taker} (step {p.step})"


def _under(o: str, f: PlanFacts, cell: Cell) -> tuple[list[str], bool]:
    """What o rests on after the plan, then what that rests on, down to a
    fixture, a zone or the table (with the zone a fixture lies in), and
    whether the chain is known to the bottom (it is not when an object that
    no step moves starts somewhere not known)."""
    chain, x = [], o
    while len(chain) <= 2 * len(cell.labels):
        # A brick pressed onto a plate's studs above layer 0 (its place's
        # target is the plate): first the bricks under it, and theirs.
        todo = list(f.rests.get(x, []))
        while todo:
            b = todo.pop(0)
            if b not in chain:
                chain.append(b)
                todo += f.rests.get(b, [])
        if x in f.end:
            state, what, _ = f.end[x]
            if state == "held":
                return chain, True
        elif x in cell.start:
            what = cell.start[x]
            if what is None:
                return chain, True
        else:
            return chain, False
        chain.append(what)
        if what in cell.in_zone:
            chain.append(cell.in_zone[what])
        if what not in cell.objects:
            return chain, True
        x = what
    return chain, True


def _now(o: str, f: PlanFacts, cell: Cell, it: str = "it") -> str:
    """Where o is after the plan, as said in a rejection."""
    if o in f.end:
        state, what, step = f.end[o]
        return (f"{what} still holds {it} (step {step})" if state == "held"
                else f"{it} is left {_at(what, cell.zones)} (step {step})")
    return f"no step moves {it}, so {it} stays {_at(cell.start[o], cell.zones)}"


def _out_of_order(stack: dict, f: PlanFacts, cell: Cell) -> list[str] | None:
    """The objects of a required stack that do not rest right on the one
    below them (the bottom one: on what the stack stands on, or on a fixture
    in that zone) after the plan; None when where one ends up is not known."""
    wrong, below = [], stack["on"]
    for i, o in enumerate(stack["objects"]):
        under, known = _under(o, f, cell)
        if not known:
            return None
        right = under[:1] == [below] or (i == 0 and below in cell.zones and bool(under)
                                         and under[0] not in cell.objects
                                         and under[1:2] == [below])
        if not right:
            wrong.append(o)
        below = o
    return wrong


def objections(requirements: list[dict], graph: TaskGraph, cell: Cell) -> list[str]:
    """Where the plan does not do what the requirements ask, as rejection
    errors for the planner."""
    zones = cell.zones
    f = plan_facts(graph, zones, cell.studs, cell.plates)
    out = []
    for r in requirements:
        quote = f' ("{r["words"].strip()}")' if r.get("words") else ""
        if r["kind"] == "tower":
            wrong = _out_of_order(r, f, cell)
            if wrong:
                out.append(f"the instruction asks for a stack {_at(r['on'], zones)} of, from the "
                           f"bottom up, {', '.join(r['objects'])}{quote}; at the end of this plan "
                           + "; ".join(_now(o, f, cell, it=o) for o in wrong))
            continue
        o = r["object"]
        if r["kind"] == "goal":
            # On a stack that stands on X counts as on X: "the small block on
            # the pad" is met by a tower on the pad.
            want, (under, known) = r["on"], _under(o, f, cell)
            if want in under or not known or cell.parts.get(want, set()) & set(under):
                continue
            out.append(f"the instruction asks for {o} to end up {_at(want, zones)}; at the end "
                       f"of this plan {_now(o, f, cell)}")
        elif r["kind"] == "arm":
            if r["arm"] not in f.holders[o]:
                out.append(f"the instruction asks {r['arm']} to handle {o}{quote}; in this plan "
                           f"{r['arm']} never holds {o}")
        else:
            how, zone = r["how"], r["zone"]
            mine = [p for p in f.passes if p.obj == o]
            if any(p.how == how and (not zone or p.where == zone) for p in mine):
                agree = {q["how"] for q in requirements
                         if q["kind"] == "transfer" and q["object"] == o}
                other = [p for p in mine if p.how != how]
                if len(agree) > 1 or not other:
                    continue
                did = "also " + "; ".join(_pass_text(p, zones) for p in other)
            else:
                did = ("instead " + "; ".join(_pass_text(p, zones) for p in mine) if mine
                       else f"no arm passes {o} on to another")
            asked = (f"handed from one arm to another in the air{f' over zone {zone}' if zone else ''}"
                     if how == AIR else
                     f"set down on the table{f' in zone {zone}' if zone else ''} and picked up "
                     "there by another arm")
            out.append(f"the instruction asks for {o} to be {asked}{quote}; in this plan {did}")
    return out


# --- The review ----------------------------------------------------------------


@dataclass
class Review:
    follows: bool | None          # None: no verdict (cut off or unreadable); the plan stands
    requirements: list[dict] = field(default_factory=list)   # what the plan was held to
    dropped: list[dict] = field(default_factory=list)        # written down, not supported
    issues: list[str] = field(default_factory=list)
    text: str = ""
    error: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    cached: bool = False          # the same request was asked before: no new call
    cache_hit: bool = False       # the call was answered from the reply cache (maroc.llm.cache)

    def problems(self) -> list[str]:
        """Where the plan does not do what the instruction asks."""
        return list(self.issues)


def read_reply(text: str, instruction: str, cell: Cell,
               layers: bool = False) -> tuple[list[dict], list[dict]]:
    """Raises ValueError, KeyError or TypeError on a reply of the wrong form.
    `layers`: asked with a layer in each goal entry (review-v13)."""
    reply = extract_json(text)
    if not isinstance(reply, dict):
        raise TypeError("the reply is not a JSON object")
    form = {"goal": (("objects", "on") if groups(cell)
                     else ("object", "on", "where", "beside") + (("layer",) if layers else ())
                     if cell.plates else ("object", "on")),
            "arms": ("words", "arm", "object"),
            "transfers": ("words", "object", "how", "zone"),
            "towers": ("words", "on", "bottom_to_top")}
    clean = {}
    for key, fields in form.items():
        entries = reply.get(key, []) if key == "towers" else reply[key]   # review-v6 had none
        if not isinstance(entries, list):
            raise TypeError(f"{key!r} must be a list")
        clean[key] = [{k: _field(k, e[k], cell) for k in fields} for e in entries]
    if groups(cell):
        clean["goal"] = [{"object": o, "on": g["on"]} for g in clean["goal"] for o in g["objects"]]
    return ground(clean, instruction, cell, layers)


def _field(key: str, value, cell: Cell):
    if key == "layer":
        return int(value)
    if key in ("bottom_to_top", "objects"):
        if not isinstance(value, list):
            raise TypeError(f"{key!r} must be a list")
        return [cell.name_of(str(v)) for v in value]
    return cell.name_of(str(value)) if key in NAMED else str(value)


class Reviewer:
    def __init__(self, client: LLMClient, max_tokens: int = 1000, cache: bool = True):
        self.client = client
        self.max_tokens = max_tokens
        # The request holds the instruction and the cell's names, not the
        # plan, so at temperature 0 a run needs one call per instruction.
        # Only replies that could be read are kept: others are asked again.
        self._cache: dict[str, Review] | None = {} if cache else None

    def asked(self, instruction: str, cell: Cell, again: bool = False, form: int = 0,
              layers: bool = False, previous: str | None = None,
              gaps: list[str] | None = None) -> Review:
        """What the instruction asks for, with no verdict yet (again: asked a
        second time, the first reply having written nothing down; form: the
        way of asking, Cell.option; layers: with each brick's layer where
        the words speak of layers on a baseplate, review-v13, or always in
        the three-arm brick cell, review-v14; previous and gaps: a first
        reply and what coverage_gaps found in it, said back, review-v14).
        Raises LLMError when the service fails."""
        cell = cell.said(instruction)
        layers = (layers and bool(cell.plates) and not groups(cell)
                  and (not cell.notes or bool(_SAYS_LAYERS.search(instruction))
                       or bool(_SAYS_ACROSS.search(instruction))))
        text = review_request(instruction, cell, again)
        key = (text if form == 0 else f"{text}\n#form {form}") + ("\n#layers" if layers else "")
        messages = [{"role": "user", "content": text}]
        if previous is not None and gaps:
            ask = GAPS_ASK.format(gaps="\n".join(f"- {g}" for g in gaps))
            messages += [{"role": "assistant", "content": previous},
                         {"role": "user", "content": ask}]
            key += f"\n#previous {previous}\n#gaps {ask}"
        if self._cache is not None and key in self._cache:
            return replace(self._cache[key], cached=True, input_tokens=0, output_tokens=0,
                           latency_s=0.0, cache_hit=False)
        try:
            resp = self.client.complete(review_system(cell, layers), messages,
                                        schema=review_schema(cell, form, layers),
                                        max_tokens=self.max_tokens)
        except LLMTruncated as e:
            return Review(None, error=str(e), output_tokens=e.output_tokens,
                          latency_s=e.latency_s, cache_hit=e.cached)
        usage = {"text": resp.text, "input_tokens": resp.input_tokens,
                 "output_tokens": resp.output_tokens, "latency_s": resp.latency_s,
                 "cache_hit": resp.cached}
        try:
            requirements, dropped = read_reply(resp.text, instruction, cell, layers)
        except (ValueError, KeyError, TypeError) as e:
            return Review(None, error=str(e), **usage)
        rv = Review(None, requirements, dropped, **usage)
        if self._cache is not None:
            self._cache[key] = rv
        return rv

    def review(self, instruction: str, graph: TaskGraph, cell: Cell,
               again: bool = False) -> Review:
        """Raises LLMError when the service fails; a cut-off or unreadable
        reply gives no verdict. again: asked a second time (AGAIN)."""
        rv = self.asked(instruction, cell, again)
        if rv.error:
            return rv
        issues = objections(rv.requirements, graph, cell)
        return replace(rv, follows=not issues, issues=issues)
