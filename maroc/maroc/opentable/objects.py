"""What people can put on the open table: a catalogue of
everyday-sized things the arms can grasp from above, each a kind with a
default size, and a colour. A thing is built from the kind, its colour and
where it is put; its name ("red_cube", "blue_plate_2") is what the planner
and the people talking to it call it.

Movable things are BoxObjects (a box or an upright cylinder; the SO101's
jaws open to about 6 cm, so anything picked up is at most 5 cm across where
it is held). Things that stay put are Fixtures (plates and pads to put
things on). A tray is a region of the table that takes several things
(a Zone with many=True), drawn in its colour.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from maroc.sim.bricks import PLATE_HALF_THICK, brick_half
from maroc.sim.scene import BoxObject, Fixture, Zone

COLOURS: dict[str, tuple[float, float, float, float]] = {
    "red": (0.86, 0.16, 0.14, 1.0),
    "orange": (0.95, 0.52, 0.10, 1.0),
    "yellow": (0.95, 0.83, 0.12, 1.0),
    "green": (0.20, 0.68, 0.25, 1.0),
    "blue": (0.17, 0.36, 0.86, 1.0),
    "purple": (0.55, 0.25, 0.75, 1.0),
    "pink": (0.95, 0.50, 0.70, 1.0),
    "white": (0.92, 0.92, 0.90, 1.0),
    "black": (0.12, 0.12, 0.13, 1.0),
    "brown": (0.50, 0.32, 0.18, 1.0),
}
COLOUR_ZH = {"red": "红", "orange": "橙", "yellow": "黄", "green": "绿", "blue": "蓝",
             "purple": "紫", "pink": "粉", "white": "白", "black": "黑", "brown": "棕"}


@dataclass(frozen=True)
class Kind:
    """A kind of thing: `shape` box or cylinder (half sizes; a cylinder's
    are radius, radius, half height), movable or a fixture ("plate": a flat
    cylinder, "pad": a flat box), or a "tray" region. `studs`: a Duplo brick
    or baseplate (sim/bricks.py)."""
    name: str
    zh: str
    shape: str
    half: tuple[float, float, float]
    mass: float = 0.03
    role: str = "object"     # object | fixture | tray
    label: str = ""
    studs: tuple[int, int] = (0, 0)

    def describe(self) -> str:
        if self.role == "tray":
            return f"{self.label}, {2 * self.half[0] * 100:.0f} x {2 * self.half[1] * 100:.0f} cm"
        dims = ([2 * self.half[0] * 100, 2 * self.half[2] * 100] if self.shape == "cylinder"
                else [2 * h * 100 for h in self.half])
        return f"{self.label}, {' x '.join(f'{d:.1f}' for d in dims)} cm"


KINDS: dict[str, Kind] = {k.name: k for k in (
    Kind("cube", "方块", "box", (0.015, 0.015, 0.015), label="cube"),
    Kind("big_cube", "大方块", "box", (0.02, 0.02, 0.02), mass=0.05, label="large cube"),
    Kind("block", "积木", "box", (0.03, 0.015, 0.015), mass=0.04, label="rectangular block"),
    Kind("bar", "长条", "box", (0.075, 0.012, 0.012), mass=0.04, label="long bar"),
    Kind("can", "罐子", "cylinder", (0.018, 0.018, 0.03), mass=0.05, label="can (upright cylinder)"),
    Kind("puck", "圆饼", "cylinder", (0.02, 0.02, 0.01), mass=0.03, label="flat round puck"),
    Kind("plate", "盘子", "cylinder", (0.05, 0.05, 0.005), role="fixture", label="plate"),
    Kind("pad", "垫子", "box", (0.045, 0.045, 0.004), role="fixture", label="square pad"),
    Kind("tray", "托盘", "box", (0.08, 0.05, 0.0), role="tray",
         label="tray: a marked area that takes several things"),
    # Duplo bricks and a baseplate: pressed onto each other
    # they snap together on their studs.
    Kind("brick", "乐高", "box", brick_half((2, 2)), mass=0.02, label="2x2 Duplo brick",
         studs=(2, 2)),
    Kind("long_brick", "长乐高", "box", brick_half((4, 2)), mass=0.04, label="2x4 Duplo brick",
         studs=(4, 2)),
    Kind("baseplate", "底板", "box", (0.048, 0.048, PLATE_HALF_THICK), role="fixture",
         label="Duplo baseplate (6x6 studs)", studs=(6, 6)),
)}


def kind_of(name: str) -> str | None:
    """The kind a thing's name says ('red_big_cube_2' -> 'big_cube')."""
    base = re.sub(r"_\d+$", "", name)
    for k in sorted(KINDS, key=len, reverse=True):
        if base.endswith("_" + k) or base == k:
            return k
    return None


# Labels in English and Chinese ("red cube / 红色方块"), off by default: with
# English labels alone B4 does as well (zeroshot --labels zh to compare).
LABEL_ZH = False


def label_of(kind: str, colour: str) -> str:
    k = KINDS[kind]
    en = f"{colour} {k.label}"
    return f"{en} / {COLOUR_ZH[colour]}色{k.zh}" if LABEL_ZH else en


def make(kind: str, colour: str, x: float, y: float, name: str, yaw: float = 0.0):
    """The thing: a BoxObject, a Fixture or a Zone (a tray)."""
    k = KINDS[kind]
    rgba = COLOURS[colour]
    label = label_of(kind, colour)
    if k.role == "object":
        return BoxObject(name, k.half, (x, y, k.half[2]), yaw=yaw, mass=k.mass, rgba=rgba,
                         label=label, shape=k.shape, studs=k.studs)
    if k.role == "fixture":
        size = (k.half[0], k.half[2]) if k.shape == "cylinder" else k.half
        # A baseplate lies square to the table (its studs' lattice is the
        # table's), as every fixture does.
        return Fixture(name, k.shape, size, (x, y, k.half[2]), rgba=rgba, label=label,
                       studs=k.studs)
    return Zone(name, (x, y), (k.half[0], k.half[1]), shared=True, many=True, area=True,
                rgba=(rgba[0], rgba[1], rgba[2], 0.45))


def footprint(kind: str, yaw: float = 0.0) -> float:
    """Radius (m) of the circle a thing of this kind covers on the table."""
    k = KINDS[kind]
    if k.shape == "cylinder":
        return k.half[0]
    return math.hypot(k.half[0], k.half[1])


# Anything else people bring: what they call it, a box or
# an upright cylinder of the size they give, and a colour. The arms pick up
# what their jaws can close on; anything else stays put, as a fixture.
GRIP_MAX = 0.05          # m: at most this wide where the jaws close (they open to ~6 cm)
GRIP_MIN_HEIGHT = 0.012  # m: at least this tall to be gripped from above
CUSTOM_MAX = 0.20        # m: no side longer than this (the task area is 26 cm deep)


def custom(name: str, label: str, shape: str, dims_cm, colour: str, x: float, y: float,
           movable: bool | None = None):
    """A thing of no kind in the catalogue: `dims_cm` (length, width,
    height) of a box, or (diameter, height) of an upright cylinder. Movable
    if the jaws can close on it (unless `movable` says otherwise); else a
    fixture (something to put things on, or an obstacle)."""
    if shape not in ("box", "cylinder"):
        raise ValueError(f"形状只能是盒子或圆柱，不能是 {shape}")
    dims = [float(v) / 100 for v in dims_cm]
    if shape == "cylinder":
        if len(dims) != 2:
            raise ValueError("圆柱要给直径和高")
        half = (dims[0] / 2, dims[0] / 2, dims[1] / 2)
    else:
        if len(dims) != 3:
            raise ValueError("盒子要给长、宽、高")
        half = (dims[0] / 2, dims[1] / 2, dims[2] / 2)
    if min(half) <= 0.002 or 2 * max(half[:2]) > CUSTOM_MAX or 2 * half[2] > CUSTOM_MAX:
        raise ValueError(f"尺寸要在 0.4–{CUSTOM_MAX * 100:.0f} cm 之间")
    graspable = 2 * min(half[:2]) <= GRIP_MAX and 2 * half[2] >= GRIP_MIN_HEIGHT
    movable = graspable if movable is None else (movable and graspable)
    rgba = COLOURS[colour]
    if movable:
        mass = float(min(0.08, max(0.01, 600.0 * 8 * half[0] * half[1] * half[2])))
        return BoxObject(name, half, (x, y, half[2]), mass=mass, rgba=rgba, label=label,
                         shape=shape)
    size = (half[0], half[2]) if shape == "cylinder" else half
    return Fixture(name, shape, size, (x, y, half[2]), rgba=rgba,
                   label=f"{label} (it stays put)")


def zh_name(name: str) -> str | None:
    """What a catalogue thing is called in Chinese ("red_big_cube_2" ->
    "红色大方块"); None for anything else (things people brought carry
    their own words as their label)."""
    kind = kind_of(name)
    if kind is None:
        return None
    colour = name.split("_", 1)[0]
    return f"{COLOUR_ZH[colour]}色{KINDS[kind].zh}" if colour in COLOUR_ZH else KINDS[kind].zh


def words(thing) -> tuple[str, ...]:
    """The patterns an instruction names a thing by (all of them): what kind
    of thing it is ("方块", "cube": the large cube is a 方块 too), or for a
    thing someone brought, what they called it less its colour ("马克杯")."""
    kind = kind_of(thing.name)
    if kind is not None:
        k = KINDS[kind]
        # The large cube is a 方块 too, and the long brick a 乐高.
        zh = {"big_cube": KINDS["cube"].zh, "long_brick": KINDS["brick"].zh}.get(kind, k.zh)
        en = (k.label or k.name).split("(")[0].split()[-1]
        return (rf"{zh}|\b{en}s?\b",)
    label = (thing.label or "").split("(")[0].strip()
    if re.fullmatch(r"[A-Za-z][\w\s-]*", label):            # "coffee mug": "mug"
        return (rf"\b{re.escape(label.split()[-1])}s?\b",)
    noun = re.sub(r"^(?:一[个本只支块张瓶杯把])?(?:(?:%s)色?的?)?" % "|".join(COLOUR_ZH.values()),
                  "", label) or label
    return (re.escape(noun),) if noun else ()


def brief(thing) -> str:
    """What it is in Chinese and how big (its longest side), for a planner:
    "红色方块, 3 cm". Longer notes (each side, a shape) made qwen3.5:4b
    write down nothing at all for "put the cubes on the plates of their
    colour"."""
    if isinstance(thing, BoxObject):
        h = thing.half_size
        size = max(2 * h[0], 2 * h[2]) if thing.shape == "cylinder" else 2 * max(h)
    elif isinstance(thing, Fixture):
        size = 2 * thing.size[0] if thing.kind == "cylinder" else 2 * max(thing.size[:2])
    else:
        return ""
    return f"{zh_name(thing.name) or thing.label}, {size * 100:.0f} cm"


def footprint_of(thing) -> float:
    """Radius (m) of the circle a thing covers on the table."""
    if isinstance(thing, BoxObject):
        h = thing.half_size
        return h[0] if thing.shape == "cylinder" else math.hypot(h[0], h[1])
    if isinstance(thing, Fixture):
        s = thing.size
        return s[0] if thing.kind == "cylinder" else math.hypot(s[0], s[1])
    return math.hypot(*thing.half_size)


def new_name(kind: str, colour: str, taken: set[str]) -> str:
    base = f"{colour}_{kind}"
    if base not in taken:
        return base
    i = 2
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"
