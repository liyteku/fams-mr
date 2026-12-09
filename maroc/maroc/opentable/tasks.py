"""Open-table tasks drawn at random: things put down anywhere
in the task area, and an instruction no task was written for, given as the
requirements the B4 reviewer would write down for it (review.py): where
each thing must end up, stacks in their order.

They stand in for what people would ask while the cell's layout is chosen
(placement.py): only the requirements are drawn, and code plans them
(translate.py, as B4 does with the LLM's translation), so a layout is
judged on what it lets the arms do, not on what a model makes of words.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from maroc.opentable import objects as O
from maroc.opentable.cell import regions
from maroc.opentable.layout import CellParams

MOVABLE = ("cube", "cube", "cube", "big_cube", "block", "can", "puck", "bar")
STACKABLE = ("cube", "big_cube", "block", "puck")
TARGETS = ("plate", "pad")
SPACING = 0.03     # m between the footprints of two things put down
EDGE = 0.01        # m in from the task area's edge


@dataclass
class OpenTask:
    seed: int
    things: tuple                      # BoxObjects, Fixtures (and trays)
    requirements: list[dict]
    kind: str                          # move | region | stack | mixed
    text: str = ""                     # what a person might have said
    meta: dict = field(default_factory=dict)

    def goal(self, cfg) -> list[str]:
        """The predicates that must hold at the end: every requirement, and
        every arm at home. A brick put on a brick or a baseplate must have
        snapped on."""
        zones = {z.name for z in cfg.zones}
        studded = ({o.name for o in cfg.objects if o.studs != (0, 0)}
                   | {f.name for f in cfg.fixtures if f.studs != (0, 0)})

        def pred(o: str, on: str) -> str:
            name = ("in_zone" if on in zones else "connected" if o in studded and on in studded
                    else "on")
            return f"{name}({o},{on})"
        out = []
        for r in self.requirements:
            if r["kind"] == "goal":
                out.append(pred(r["object"], r["on"]))
            elif r["kind"] == "tower":
                below = r["on"]
                for o in r["objects"]:
                    out.append(pred(o, below))
                    below = o
        return out + [f"at_pose({a.name},home)" for a in cfg.arms]


def _scatter(rng: np.random.Generator, p: CellParams, kinds: list[str],
             tries: int = 400) -> list[tuple[str, float, float, float]] | None:
    """(kind, x, y, yaw) for each kind, in the task area, apart."""
    ax, ay = p.area
    placed: list[tuple[str, float, float, float]] = []
    for kind in kinds:
        r = O.footprint(kind)
        for _ in range(tries):
            x = float(rng.uniform(-ax + r + EDGE, ax - r - EDGE))
            y = float(rng.uniform(-ay + r + EDGE, ay - r - EDGE))
            if all(math.hypot(x - qx, y - qy) >= r + O.footprint(qk) + SPACING
                   for qk, qx, qy, _ in placed):
                yaw = float(rng.uniform(-math.pi / 2, math.pi / 2)) if O.KINDS[kind].shape == "box" \
                    else 0.0
                placed.append((kind, x, y, yaw))
                break
        else:
            return None
    return placed


def _things(rng: np.random.Generator, layout) -> tuple:
    taken: set[str] = set()
    colours = list(O.COLOURS)
    out = []
    for kind, x, y, yaw in layout:
        colour = str(rng.choice(colours))
        name = O.new_name(kind, colour, taken)
        taken.add(name)
        out.append(O.make(kind, colour, x, y, name, yaw))
    return tuple(out)


def random_task(seed: int, p: CellParams = CellParams(), kind: str | None = None) -> OpenTask:
    """A scene and requirements drawn from `seed`: `kind` move (things onto
    plates and pads), region (things into regions of the table), stack (a
    tower in a given order) or mixed (one of those at random); or lego
    (Duplo bricks and a baseplate: only when asked for, so the
    tasks drawn for the other kinds stay as they were)."""
    if kind == "lego":
        return lego_task(seed, p)
    rng = np.random.default_rng(seed)
    kind = kind or str(rng.choice(["move", "region", "stack", "mixed"]))
    if kind == "mixed":
        kind = str(rng.choice(["move", "region", "stack"]))
    for _ in range(50):
        n_obj = int(rng.integers(2, 5))
        if kind == "stack":
            movers = [str(rng.choice(STACKABLE)) for _ in range(int(rng.integers(2, 4)))]
            others = [str(rng.choice(MOVABLE)) for _ in range(max(0, n_obj - len(movers)))]
        else:
            movers = [str(rng.choice(MOVABLE)) for _ in range(n_obj)]
            others = []
        n_fx = int(rng.integers(1, 3)) if kind != "region" else int(rng.integers(0, 2))
        fixtures = [str(rng.choice(TARGETS)) for _ in range(max(n_fx, 1 if kind == "move" else 0))]
        layout = _scatter(rng, p, fixtures + movers + others)
        if layout is not None:
            break
    else:
        raise RuntimeError(f"seed {seed}: no room for the things drawn")
    things = _things(rng, layout)
    fx = [t.name for t in things[:len(fixtures)]]
    movs = [t.name for t in things[len(fixtures):len(fixtures) + len(movers)]]
    reqs: list[dict] = []
    words: list[str] = []
    if kind == "move":
        free = list(fx)
        rng.shuffle(free)
        for o in movs[:len(free)]:
            t = free.pop()
            reqs.append({"kind": "goal", "object": o, "on": t})
            words.append(f"put {o} on {t}")
    elif kind == "region":
        names = [z.name for z in regions(p)]
        for o in movs[:int(rng.integers(1, min(3, len(movs)) + 1))]:
            here = _region_at(p, things, o)
            z = str(rng.choice([n for n in names if n != here]))
            reqs.append({"kind": "goal", "object": o, "on": z})
            words.append(f"move {o} to the {z.replace('_', ' ')} region")
    else:
        base = fx[0] if fx and rng.random() < 0.6 else \
            str(rng.choice([z.name for z in regions(p)]))
        order = list(movs)
        rng.shuffle(order)
        reqs.append({"kind": "tower", "on": base, "objects": order,
                     "words": "stack", "bottom_to_top": order})
        words.append(f"stack {', '.join(order)} on {base}, bottom to top")
    return OpenTask(seed, things, reqs, kind, "; ".join(words))


def _region_at(p: CellParams, things, name: str) -> str | None:
    t = next(t for t in things if getattr(t, "name", None) == name)
    for z in regions(p):
        if z.contains(t.pos[:2]):
            return z.name
    return None


# Duplo bricks on the open table: a baseplate, two to four
# bricks and maybe a thing or two besides; what is asked: the bricks pressed
# onto the plate side by side, a tower of them on the plate, or a brick
# pressed onto another one where that one lies (both on the plate or not).
BRICKS = ("brick", "brick", "long_brick")
LEGO_ASKS = ("plate", "tower", "onto")


def lego_task(seed: int, p: CellParams = CellParams(), ask: str | None = None) -> OpenTask:
    rng = np.random.default_rng(130_000 + seed)
    ask = ask or str(rng.choice(LEGO_ASKS))
    for _ in range(50):
        n = int(rng.integers(2, 4)) if ask != "onto" else 2
        bricks = [str(rng.choice(BRICKS)) for _ in range(n)]
        others = [str(rng.choice(MOVABLE)) for _ in range(int(rng.integers(0, 3)))]
        layout = _scatter(rng, p, ["baseplate"] + bricks + others)
        if layout is not None:
            break
    else:
        raise RuntimeError(f"lego seed {seed}: no room for the things drawn")
    things = _things(rng, layout)
    plate = things[0].name
    names = [t.name for t in things[1:1 + len(bricks)]]
    order = list(names)
    rng.shuffle(order)
    if ask == "plate":
        reqs = [{"kind": "goal", "object": b, "on": plate} for b in order]
        words = [f"press {', '.join(order)} onto {plate}, side by side"]
    elif ask == "tower":
        reqs = [{"kind": "tower", "on": plate, "objects": order, "words": "stack",
                 "bottom_to_top": order}]
        words = [f"stack {', '.join(order)} on {plate}, bottom to top"]
    else:
        reqs = [{"kind": "goal", "object": order[0], "on": order[1]}]
        words = [f"press {order[0]} onto {order[1]}"]
        if rng.random() < 0.5:
            reqs.append({"kind": "goal", "object": order[1], "on": plate})
            words.append(f"and {order[1]} onto {plate}")
    return OpenTask(seed, things, reqs, "lego", "; ".join(words), meta={"ask": ask})
