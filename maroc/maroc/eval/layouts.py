"""Scene layouts for the evaluation tasks.

Two SO101 arms are mounted side by side at the table edge, 36 cm apart,
both reaching along +y. Each arm's top-down workspace is a ring 10–30 cm
from its base, so:

* the red bar spawns where only arm A can reach it,
* the plate sits where only arm B can reach it,
* the shared zone H in the middle is reachable by both.

The only way to finish is for A to pass the bar to B.
"""

from __future__ import annotations

import math

import numpy as np

from maroc.sim.scene import ArmMount, BoxObject, Fixture, Part, SceneConfig, Zone

ARM_A = ArmMount("A", (-0.18, 0.0, 0.0), math.pi / 2)
ARM_B = ArmMount("B", (0.18, 0.0, 0.0), math.pi / 2)

BAR_HALF = (0.07, 0.012, 0.012)
PLATE_RADIUS = 0.06
PLATE_HALF_HEIGHT = 0.004
ZONE_H = Zone("H", center=(0.0, 0.15), half_size=(0.07, 0.06), shared=True)
RED = (0.85, 0.15, 0.15, 1.0)
BLUE = (0.15, 0.35, 0.9, 1.0)

# Pan-axis positions (the SO101 pan axis sits ~3.9 cm in front of the base
# origin). Objects are sampled in polar coordinates around them: close enough
# to grasp either end of the bar, far enough that the base and shoulder stay
# clear of the plate.
_PAN_A = (ARM_A.pos[0], ARM_A.pos[1] + 0.0388)
_PAN_B = (ARM_B.pos[0], ARM_B.pos[1] + 0.0388)


def _polar(rng: np.random.Generator, centre, r_range, az_range_deg) -> tuple[float, float]:
    r = rng.uniform(*r_range)
    az = math.radians(rng.uniform(*az_range_deg))
    return centre[0] + r * math.cos(az), centre[1] + r * math.sin(az)


def _bar(name: str, xy, yaw: float, rgba, label: str) -> BoxObject:
    return BoxObject(name, BAR_HALF, (xy[0], xy[1], BAR_HALF[2] + 1e-4), yaw, rgba=rgba, label=label)


def _plate(xy) -> Fixture:
    return Fixture("plate", "cylinder", (PLATE_RADIUS, PLATE_HALF_HEIGHT),
                   (xy[0], xy[1], PLATE_HALF_HEIGHT), rgba=(0.2, 0.4, 0.85, 1.0),
                   label="blue plate, 12 cm across")


def handover_layout(seed: int) -> SceneConfig:
    """Randomised layout: bar pose on A's outer side, plate on B's outer side."""
    rng = np.random.default_rng(seed)
    bar_xy = _polar(rng, _PAN_A, (0.14, 0.19), (100.0, 150.0))
    bar_yaw = rng.uniform(-math.pi / 2, math.pi / 2)
    plate_xy = _polar(rng, _PAN_B, (0.14, 0.19), (30.0, 80.0))
    bar = _bar("red_bar", bar_xy, bar_yaw, RED, "red bar")
    return SceneConfig(arms=(ARM_A, ARM_B), objects=(bar,), fixtures=(_plate(plate_xy),),
                       zones=(ZONE_H,))


BLOCK_HALF = (0.03, 0.012, 0.012)


def distractor_layout(seed: int) -> SceneConfig:
    """Handover layout plus a blue block (6 cm) on A's side as a distractor;
    the instruction names the red bar, so the planner must ground by colour."""
    base = handover_layout(seed)
    red = base.objects[0]
    rng = np.random.default_rng(10_000 + seed)
    for _ in range(1000):
        xy = _polar(rng, _PAN_A, (0.11, 0.22), (80.0, 170.0))
        if math.dist(xy, red.pos[:2]) > BAR_HALF[0] + BLOCK_HALF[0] + 0.02:
            break
    else:
        raise RuntimeError(f"distractor_layout({seed}): no room for the blue block")
    blue = BoxObject("blue_block", BLOCK_HALF, (xy[0], xy[1], BLOCK_HALF[2] + 1e-4),
                     rng.uniform(-math.pi / 2, math.pi / 2), rgba=BLUE, label="blue block")
    return SceneConfig(arms=base.arms, objects=(red, blue), fixtures=base.fixtures, zones=base.zones)


def blocked_layout(seed: int) -> SceneConfig:
    """Handover layout with a low block covering zone H's table area: nothing
    can be set down in H, but a handover in the air above it still fits."""
    base = handover_layout(seed)
    block = Fixture("block", "box", (0.04, 0.035, 0.01), (ZONE_H.center[0], ZONE_H.center[1], 0.01),
                    rgba=(0.45, 0.45, 0.45, 1.0), label="obstacle block, 2 cm tall")
    return SceneConfig(arms=base.arms, objects=base.objects, fixtures=(*base.fixtures, block),
                       zones=base.zones)


# --- three arms: stacking ------------------------------------------------------
#
# Three arms on three sides of a square work area, all facing its centre: A on
# the left (facing +x), B at the back (facing -y), C on the right (facing -x).
# The front stays open for the camera. In the centre lies a grey pad, inside
# the shared zone S, 18 cm from every pan axis: inside the top-down reach even
# at the height of the third block, and far enough out that an arm working
# over it clears its neighbours (at 16 cm its wrist camera grazed their
# shoulders). A large, a medium and a small block start one beside each arm
# (which block by which arm is random). The arms' table-level reach (to 27 cm)
# overlaps, so a block beside B is in reach of A or C too: who takes which
# block is the planner's choice.

STACK_CENTER = (0.0, 0.20)
ARM_RING = 0.22                      # base distance from the centre
PAN_OFFSET = 0.0388                  # pan axis in front of the base origin
# A tucked home pose: the default one holds the gripper 16 cm out, right over
# the pad, and the three grippers would meet there. Here the arm stands
# straight up, every moving link within 6 cm of the pan axis whichever way it
# is turned (folded poses leave the elbow or the gripper sticking out, and a
# neighbour carrying a block past it runs into that). The pan (set per
# layout, see _tucked_home) turns it towards the arm's own block, to shorten
# the swing there.
TUCKED_HOME = (0.0, -0.56, -0.85, 0.0, -1.56)
ARMS3 = (
    ArmMount("A", (STACK_CENTER[0] - ARM_RING, STACK_CENTER[1], 0.0), 0.0, TUCKED_HOME),
    ArmMount("B", (STACK_CENTER[0], STACK_CENTER[1] + ARM_RING, 0.0), -math.pi / 2, TUCKED_HOME),
    ArmMount("C", (STACK_CENTER[0] + ARM_RING, STACK_CENTER[1], 0.0), math.pi, TUCKED_HOME),
)


def u_arms(radius: float = ARM_RING, side: float = 90.0) -> tuple[ArmMount, ...]:
    """The U's arms, `radius` from the centre and facing it: B straight
    behind, A and C `side` degrees round from B to the left and to the right
    (90: A straight left and C straight right, as ARMS3; 120: the three
    evenly round). The placement search (maroc.eval.placement) varies them."""
    if radius == ARM_RING and side == 90.0:
        return ARMS3
    cx, cy = STACK_CENTER
    arms = []
    for name, az in (("A", 90.0 + side), ("B", 90.0), ("C", 90.0 - side)):
        a = math.radians(az)
        arms.append(ArmMount(name, (cx + radius * math.cos(a), cy + radius * math.sin(a), 0.0),
                             math.remainder(a + math.pi, 2 * math.pi), TUCKED_HOME))
    return tuple(arms)


ZONE_S = Zone("S", center=STACK_CENTER, half_size=(0.06, 0.06), shared=True)
PAD = Fixture("pad", "box", (0.035, 0.035, 0.002), (STACK_CENTER[0], STACK_CENTER[1], 0.002),
              rgba=(0.62, 0.62, 0.66, 1.0), label="grey square pad, 7 cm across")
# (name, half width, half height, colour, label), from the bottom of the
# tower to the top. Squat rather than cubes: the SO101 cannot hold its gripper
# pointing straight down with the TCP much above 9 cm, so the tower has to
# stay low enough to put the top block on and lift clear (7 cm here). Not much
# lower either: the jaws only reach the top edge of a block under 2 cm tall,
# and it slips out on the way. The widths stay under the 4 cm the open jaws
# take, with room to spare; a 2.4 cm wide, 2 cm tall block slowly turns in the
# jaws while held (2.6 cm does not).
BLOCKS = (
    ("big_block", 0.018, 0.012, (0.95, 0.55, 0.10, 1.0), "large orange block"),
    ("mid_block", 0.015, 0.011, (0.20, 0.70, 0.30, 1.0), "medium green block"),
    ("small_block", 0.013, 0.010, (0.55, 0.30, 0.80, 1.0), "small purple block"),
)
BLOCK_DENSITY = 600.0                # kg/m^3, like light wood
# Where beside its arm a block may start: angle off the arm's facing, in
# degrees (front side for A and C, either side for B, which has no front),
# 14-18 cm from its pan axis (nearer, the wrist camera meets the shoulder;
# further out, the arm reaches out nearly straight, and a small block it
# holds for long creeps up in the jaws and tilts). A block beside B is in
# reach of A or C too, but reaching it their wrist runs into B's shoulder.
# A's and C's blocks keep off the front middle: an arm that has picked its
# block waits there holding it, right in the way of the other one carrying
# its block to the pad (from 55 degrees off, test seed 119 jammed).
_BESIDE = {"A": ((-97.0, -68.0),), "B": ((-97.0, -75.0), (75.0, 97.0)), "C": ((68.0, 97.0),)}
_BESIDE_R = (0.14, 0.18)


def pan_xy(mount: ArmMount) -> tuple[float, float]:
    """Where the arm's pan axis stands: PAN_OFFSET in front of its base."""
    return (mount.pos[0] + PAN_OFFSET * math.cos(mount.yaw),
            mount.pos[1] + PAN_OFFSET * math.sin(mount.yaw))


def _tucked_home(side_deg: float) -> tuple[float, ...]:
    """TUCKED_HOME turned to face `side_deg` off the arm's facing (the SO101
    pan joint turns the arm clockwise seen from above)."""
    return (-math.radians(side_deg), *TUCKED_HOME[1:])


def stack3_layout(seed: int, arms: tuple[ArmMount, ...] | None = None) -> SceneConfig:
    """`arms`: the U's arms (u_arms); the usual ones by default."""
    u = arms or ARMS3
    rng = np.random.default_rng(50_000 + seed)
    order = rng.permutation(len(u))              # block k starts beside u[order[k]]
    placed: list[tuple[float, float]] = []
    blocks = []
    homes = {}
    for k, (name, half, half_h, rgba, label) in enumerate(BLOCKS):
        mount = u[order[k]]
        sides = _BESIDE[mount.name]
        lo, hi = sides[int(rng.integers(len(sides)))]
        homes[mount.name] = _tucked_home((lo + hi) / 2)
        for _ in range(2000):
            az = mount.yaw + math.radians(rng.uniform(lo, hi))
            r = rng.uniform(*_BESIDE_R)
            pan = pan_xy(mount)
            xy = (pan[0] + r * math.cos(az), pan[1] + r * math.sin(az))
            clear_of_s = (abs(xy[0] - STACK_CENTER[0]) > ZONE_S.half_size[0] + half + 0.015
                          or abs(xy[1] - STACK_CENTER[1]) > ZONE_S.half_size[1] + half + 0.015)
            apart = all(math.dist(xy, q) > 0.09 for q in placed)
            # Far from the other arms' bases too: reaching in next to a
            # neighbour, the wrist camera clips its shoulder.
            clear_of_bases = all(math.dist(xy, pan_xy(m)) > (0.10 if m is mount else 0.17)
                                 for m in u)
            if clear_of_s and apart and clear_of_bases:
                break
        else:
            raise RuntimeError(f"stack3_layout({seed}): no room for {name}")
        placed.append(xy)
        mass = BLOCK_DENSITY * (2 * half) ** 2 * (2 * half_h)
        blocks.append(BoxObject(name, (half, half, half_h), (xy[0], xy[1], half_h + 1e-4),
                                float(rng.uniform(-math.pi / 4, math.pi / 4)), mass=mass,
                                rgba=rgba, label=label))
    mounts = tuple(ArmMount(m.name, m.pos, m.yaw, homes[m.name]) for m in u)
    return SceneConfig(arms=mounts, objects=tuple(blocks), fixtures=(PAD,), zones=(ZONE_S,),
                       table_center=STACK_CENTER, table_half_size=(0.45, 0.35))


# --- bricks in the U --------------------------------------------
#
# The U of stack3 with a 6 x 6 Duplo baseplate where the pad was, inside S,
# and Duplo bricks starting beside the arms as stack3's blocks do (one per
# arm, which by which is random; a fourth and later go beside a second arm).

LEGO_PLATE_STUDS = (6, 6)
# (name, studs, colour, label)
LEGO_BRIDGE = (
    ("blue_brick", (2, 2), (0.15, 0.35, 0.85, 1.0), "blue 2x2 Duplo brick"),
    ("green_brick", (2, 2), (0.2, 0.65, 0.3, 1.0), "green 2x2 Duplo brick"),
    ("red_brick", (4, 2), (0.85, 0.15, 0.15, 1.0), "red 2x4 Duplo brick"),
)
LEGO_WALL = (
    ("red_brick", (4, 2), (0.85, 0.15, 0.15, 1.0), "red 2x4 Duplo brick"),
    ("blue_brick", (2, 2), (0.15, 0.35, 0.85, 1.0), "blue 2x2 Duplo brick"),
    ("yellow_brick", (2, 2), (0.95, 0.8, 0.1, 1.0), "yellow 2x2 Duplo brick"),
    ("green_brick", (4, 2), (0.2, 0.65, 0.3, 1.0), "green 2x4 Duplo brick"),
)


def lego_layout(seed: int, bricks=LEGO_BRIDGE, arms: tuple[ArmMount, ...] | None = None) -> SceneConfig:
    from maroc.sim.bricks import baseplate, brick, brick_half

    u = arms or ARMS3
    rng = np.random.default_rng(130_000 + seed)
    order = list(rng.permutation(len(u)))
    placed: list[tuple[float, float]] = []
    out, homes, used = [], {}, set()
    plate = baseplate("base", LEGO_PLATE_STUDS, STACK_CENTER, label="green 6x6 Duplo baseplate")
    for k, (name, studs, rgba, label) in enumerate(bricks):
        if k < len(u):
            mount = u[order[k]]
            sides = _BESIDE[mount.name]
            side = sides[int(rng.integers(len(sides)))]
        else:
            # A fourth brick and later: on a side of an arm no brick is on
            # yet (B has two); the narrow side of one arm has no room for two.
            free = [(m, s) for m in u for s in _BESIDE[m.name] if (m.name, s) not in used]
            if not free:
                raise RuntimeError(f"lego_layout({seed}): no side left for {name}")
            mount, side = free[int(rng.integers(len(free)))]
        used.add((mount.name, side))
        lo, hi = side
        homes.setdefault(mount.name, _tucked_home((lo + hi) / 2))
        half = max(brick_half(studs)[:2])
        for _ in range(2000):
            az = mount.yaw + math.radians(rng.uniform(lo, hi))
            r = rng.uniform(*_BESIDE_R)
            pan = pan_xy(mount)
            xy = (pan[0] + r * math.cos(az), pan[1] + r * math.sin(az))
            clear_of_s = (abs(xy[0] - STACK_CENTER[0]) > ZONE_S.half_size[0] + half + 0.015
                          or abs(xy[1] - STACK_CENTER[1]) > ZONE_S.half_size[1] + half + 0.015)
            apart = all(math.dist(xy, q) > 0.09 for q in placed)
            clear_of_bases = all(math.dist(xy, pan_xy(m)) > (0.10 if m is mount else 0.17)
                                 for m in u)
            if clear_of_s and apart and clear_of_bases:
                break
        else:
            raise RuntimeError(f"lego_layout({seed}): no room for {name}")
        placed.append(xy)
        out.append(brick(name, studs, xy, float(rng.uniform(-math.pi / 4, math.pi / 4)), rgba, label))
    mounts = tuple(ArmMount(m.name, m.pos, m.yaw, homes.get(m.name, _tucked_home(0.0))) for m in u)
    return SceneConfig(arms=mounts, objects=tuple(out), fixtures=(plate,), zones=(ZONE_S,),
                       table_center=STACK_CENTER, table_half_size=(0.45, 0.35))


# --- three arms in a row: relay ------------------------------------------------
#
# Three arms side by side at the near edge, 36 cm apart (like A and B of the
# two-arm cell), all reaching along +y. Shared zone H1 lies between A and B,
# H2 between B and C. The red bar spawns on A's outer side and the plate on
# C's: only B reaches both zones, so the bar has to go A -> B -> C, by air or
# set down in a zone, hop by hop.

ROW_SPACING = 0.36


def _row(spacing: float):
    """Three arms `spacing` apart at the near edge, H1 and H2 midway between
    neighbours."""
    arms = (ArmMount("A", (-spacing, 0.0, 0.0), math.pi / 2),
            ArmMount("B", (0.0, 0.0, 0.0), math.pi / 2),
            ArmMount("C", (spacing, 0.0, 0.0), math.pi / 2))
    return (arms, Zone("H1", center=(-spacing / 2, 0.15), half_size=(0.07, 0.06), shared=True),
            Zone("H2", center=(spacing / 2, 0.15), half_size=(0.07, 0.06), shared=True))


ARMS_ROW, ZONE_H1, ZONE_H2 = _row(ROW_SPACING)


def relay3_at(seed: int, spacing: float) -> SceneConfig:
    arms, h1, h2 = _row(spacing)
    rng = np.random.default_rng(70_000 + seed)
    pan = {m.name: pan_xy(m) for m in arms}
    bar_xy = _polar(rng, pan["A"], (0.14, 0.19), (100.0, 150.0))
    bar = _bar("red_bar", bar_xy, rng.uniform(-math.pi / 2, math.pi / 2), RED, "red bar")
    plate_xy = _polar(rng, pan["C"], (0.14, 0.19), (30.0, 80.0))
    return SceneConfig(arms=arms, objects=(bar,), fixtures=(_plate(plate_xy),),
                       zones=(h1, h2), table_center=(0.0, 0.15),
                       table_half_size=(0.7, 0.35))


def relay3_layout(seed: int) -> SceneConfig:
    return relay3_at(seed, ROW_SPACING)


# The same task with the arms 40 cm apart. At 36 cm
# the two arms of an air handover crowd the handover point (with plans
# executed concurrently, one in five dev seeds could not hand over in the
# air); at 40-42 cm every one could, and the handover point is still within
# both arms' reach at 5 cm (it is out of reach from 44 cm). Bar and plate lie
# where they lie in relay3, relative to A and C.
ROW_SPACING_WIDE = 0.40


def relay3w_layout(seed: int) -> SceneConfig:
    return relay3_at(seed, ROW_SPACING_WIDE)


# --- three arms round an empty shared zone: swap ---------------------------------
#
# The U of stack3 (arms 22 cm from the centre), but S is empty: a stretch of
# table the three arms share. Only A and C have table of their own: in front
# of each (towards the camera) lies a stretch no other arm reaches. B's sides
# are within A's and C's reach (the reach scan). Beside A
# lie a pad and the block that belongs on C's pad; beside C, a pad and the
# block for A's pad. Neither arm reaches the other's side, and a block is
# too small to hand over in the air, so each goes through S: set down there,
# picked up by the other arm. S takes one block at a time, and the arm that
# takes a block out of it must have its gripper free. B's block and pad lie
# on its two sides. Which colour is where varies by seed.

SWAP_PAD_HALF = 0.025                # 5 cm pads
# S takes one block at a time, so 8 cm across is room enough. Smaller than
# stack3's, so that B can swing its block from one side to the other with
# the gripper 13 cm from its pan axis without entering it.
ZONE_SWAP = Zone("S", center=STACK_CENTER, half_size=(0.04, 0.04), shared=True)
SWAP_BLOCK = (0.015, 0.011)          # half width, half height: the medium stack3 block
SWAP_COLOURS = (("red", (0.85, 0.15, 0.15, 1.0)), ("blue", (0.15, 0.35, 0.85, 1.0)),
                ("green", (0.20, 0.70, 0.30, 1.0)))
# Degrees off each arm's facing: A's and C's own front side (what no other
# arm reaches, 14-18 cm out), B's two sides.
_SWAP_SIDE = {"A": (-100.0, -47.0), "C": (47.0, 100.0)}
_SWAP_B = ((-97.0, -75.0), (75.0, 97.0))
_SWAP_R = (0.14, 0.18)
# A pad and a block beside one arm, centre to centre: 3.5 cm from the block's
# edge to the pad's, room for the open jaws. The sector is too narrow for
# stack3's 9 cm.
_SWAP_APART = 0.075


# Table-level top-down reach of an SO101 (maroc.sim.reach, 0.012 m) and the
# usable pan range, with a little to spare: no other arm may reach what lies
# on A's or C's side.
_REACH_OUT = 0.29
_PAN_USABLE = math.radians(110.0) - 0.15


def _could_reach(mount: ArmMount, xy) -> bool:
    pan = pan_xy(mount)
    az = (math.atan2(xy[1] - pan[1], xy[0] - pan[0]) - mount.yaw + math.pi) % (2 * math.pi)
    return math.dist(xy, pan) <= _REACH_OUT and abs(az - math.pi) <= _PAN_USABLE + 0.05


def _swap_spot(rng, mount: ArmMount, span: tuple[float, float], placed: list,
               half: float, arms: tuple[ArmMount, ...]) -> tuple[float, float] | None:
    pan = pan_xy(mount)
    az = mount.yaw + math.radians(rng.uniform(*span))
    r = rng.uniform(*_SWAP_R)
    xy = (pan[0] + r * math.cos(az), pan[1] + r * math.sin(az))
    clear_of_s = (abs(xy[0] - STACK_CENTER[0]) > ZONE_S.half_size[0] + half + 0.015
                  or abs(xy[1] - STACK_CENTER[1]) > ZONE_S.half_size[1] + half + 0.015)
    apart = all(math.dist(xy, q) > _SWAP_APART for q in placed)  # (kept off stack3's wider S)
    clear_of_bases = all(math.dist(xy, pan_xy(m)) > (0.10 if m is mount else 0.17) for m in arms)
    alone = mount.name == "B" or not any(_could_reach(m, xy) for m in arms if m is not mount)
    return xy if clear_of_s and apart and clear_of_bases and alone else None


def _swap_pair(rng, mount: ArmMount, spans, placed: list,
               arms: tuple[ArmMount, ...]) -> tuple[tuple, tuple]:
    """Two spots beside one arm (in one span, or one in each), drawn together."""
    for _ in range(5000):
        first = _swap_spot(rng, mount, spans[0], placed, SWAP_PAD_HALF, arms)
        second = first and _swap_spot(rng, mount, spans[-1], placed + [first], SWAP_PAD_HALF, arms)
        if second:
            placed += [first, second]
            return first, second
    raise RuntimeError(f"no room beside {mount.name}")


def swap3_layout(seed: int, arms: tuple[ArmMount, ...] | None = None) -> SceneConfig:
    """`arms`: the U's arms (u_arms); the usual ones by default."""
    u = arms or ARMS3
    rng = np.random.default_rng(90_000 + seed)
    by_name = {m.name: m for m in u}
    colours = [SWAP_COLOURS[i] for i in rng.permutation(3)]
    pad_of = dict(zip("ACB", colours))                  # whose pad has which colour
    block_by = {"A": pad_of["C"], "C": pad_of["A"], "B": pad_of["B"]}   # block beside each arm
    placed: list[tuple[float, float]] = []
    pads, blocks, homes = [], [], {}
    half, half_h = SWAP_BLOCK
    b_sides = [tuple(_SWAP_B[i]) for i in rng.permutation(2)]
    for name in "ACB":
        spans = (_SWAP_SIDE[name],) if name != "B" else b_sides
        pad_xy, block_xy = _swap_pair(rng, by_name[name], spans, placed, u)
        if name != "B" and rng.random() < 0.5:
            pad_xy, block_xy = block_xy, pad_xy
        colour, rgba = pad_of[name]
        pads.append(Fixture(f"{colour}_pad", "box", (SWAP_PAD_HALF, SWAP_PAD_HALF, 0.002),
                            (pad_xy[0], pad_xy[1], 0.002), rgba=rgba,
                            label=f"{colour} square pad, 5 cm across"))
        colour, rgba = block_by[name]
        blocks.append((colour, rgba, block_xy))
        homes[name] = _tucked_home(sum(spans[-1]) / 2)
    mass = BLOCK_DENSITY * (2 * half) ** 2 * (2 * half_h)
    objects = tuple(BoxObject(f"{c}_block", (half, half, half_h), (xy[0], xy[1], half_h + 1e-4),
                              float(rng.uniform(-math.pi / 4, math.pi / 4)), mass=mass, rgba=rgba,
                              label=f"{c} block")
                    for c, rgba, xy in sorted(blocks))
    mounts = tuple(ArmMount(m.name, m.pos, m.yaw, homes[m.name]) for m in u)
    return SceneConfig(arms=mounts, objects=objects, fixtures=tuple(sorted(pads, key=lambda f: f.name)),
                       zones=(ZONE_SWAP,), table_center=STACK_CENTER, table_half_size=(0.45, 0.35))


# --- three arms round a shape sorter: shapes3 ----------------------------------
#
# The stack3 U with a shape sorter where the pad was: a box 16 cm square, the
# top of its lid 3.2 cm high, with four holes in the lid's quadrants (which
# hole where varies by seed): a square one, a round one and two slots of
# different lengths. Four blocks, one of each shape, start beside the arms
# (one beside A, one beside C, one on each side of B), coloured at random,
# so only their shapes say which hole each goes through. The holes leave
# 2.5 mm a side: a block has to be lined up over its hole, turned to the
# hole's yaw (as far as its shape's symmetry asks) and let go just above the
# lid. The cylinder also fits the square hole and the short bar the long
# slot: shapes have to be told apart, not just matched by size.

SORTER_HALF = 0.08
SORTER_TOP = 0.032
SORT_CELLS = ((-0.04, 0.04), (0.04, 0.04), (-0.04, -0.04), (0.04, -0.04))
SORT_CLEARANCE = 0.0025
# (shape, object shape, half size, hole, hole shape, words for the block)
SORT_SHAPES = (
    ("cube", "box", (0.013, 0.013, 0.010), "square_hole", "square", "cube, 2.6 cm a side"),
    # Taller than the rest: closing jaws (the moving one swings about a
    # pivot) push a round object up against the palm, and a 2 cm cylinder
    # then ends above the jaw tips, which meet the lid before it does.
    ("cylinder", "cylinder", (0.013, 0.013, 0.018), "round_hole", "round",
     "cylinder, 2.6 cm across, 3.6 cm tall"),
    ("short bar", "box", (0.017, 0.010, 0.010), "short_slot", "rect",
     "short bar, 3.4 x 2.0 cm"),
    ("long bar", "box", (0.023, 0.010, 0.010), "long_slot", "rect", "long bar, 4.6 x 2.0 cm"),
)
SORT_COLOURS = (("red", (0.85, 0.15, 0.15, 1.0)), ("blue", (0.15, 0.35, 0.85, 1.0)),
                ("green", (0.20, 0.70, 0.30, 1.0)), ("yellow", (0.92, 0.80, 0.15, 1.0)))
_SORT_SIDES = (("A", (-97.0, -68.0)), ("C", (68.0, 97.0)), ("B", (-97.0, -75.0)), ("B", (75.0, 97.0)))


def sort_holes(seed: int):
    """The sorter's holes for a seed: which quadrant each takes, and whether
    each slot lies along x or y."""
    from maroc.sim.scene import Hole
    rng = np.random.default_rng(110_000 + seed)
    cells = rng.permutation(len(SORT_CELLS))
    holes = []
    for k, (_, oshape, half, hole, hshape, _) in enumerate(SORT_SHAPES):
        c = SORT_CELLS[cells[k]]
        hx = half[0] + SORT_CLEARANCE
        hy = half[1] + SORT_CLEARANCE
        yaw = float(rng.integers(2)) * math.pi / 2 if hshape == "rect" else 0.0
        words = {"square": f"square hole, {2 * hx * 100:.1f} cm a side",
                 "round": f"round hole, {2 * hx * 100:.1f} cm across",
                 "rect": f"slot, {2 * hx * 100:.1f} x {2 * hy * 100:.1f} cm"}[hshape]
        holes.append(Hole(hole, hshape, c, (hx, hy), yaw, label=words))
    return tuple(holes), rng


def shapes3_layout(seed: int) -> SceneConfig:
    holes, rng = sort_holes(seed)
    sorter = Fixture("sorter", "sorter", (SORTER_HALF, SORTER_HALF, SORTER_TOP),
                     (STACK_CENTER[0], STACK_CENTER[1], 0.0), rgba=(0.55, 0.40, 0.25, 1.0),
                     label="shape sorter box, 16 cm square, lid 3.2 cm high", holes=holes)
    arms = {m.name: m for m in ARMS3}
    colours = [SORT_COLOURS[i] for i in rng.permutation(len(SORT_COLOURS))]
    spots = [_SORT_SIDES[i] for i in rng.permutation(len(_SORT_SIDES))]
    placed: list[tuple[float, float]] = []
    objects, homes = [], {}
    for k, (shape, oshape, half, _, _, words) in enumerate(SORT_SHAPES):
        name, side = spots[k]
        mount = arms[name]
        lo, hi = side
        homes.setdefault(name, _tucked_home((lo + hi) / 2))
        reach = max(half[0], half[1])
        for _ in range(2000):
            az = mount.yaw + math.radians(rng.uniform(lo, hi))
            r = rng.uniform(*_BESIDE_R)
            pan = pan_xy(mount)
            xy = (pan[0] + r * math.cos(az), pan[1] + r * math.sin(az))
            clear_of_sorter = (abs(xy[0] - STACK_CENTER[0]) > SORTER_HALF + reach + 0.015
                               or abs(xy[1] - STACK_CENTER[1]) > SORTER_HALF + reach + 0.015)
            apart = all(math.dist(xy, q) > 0.08 for q in placed)
            clear_of_bases = all(math.dist(xy, pan_xy(m)) > (0.10 if m is mount else 0.17)
                                 for m in ARMS3)
            if clear_of_sorter and apart and clear_of_bases:
                break
        else:
            raise RuntimeError(f"shapes3_layout({seed}): no room for the {shape}")
        placed.append(xy)
        colour, rgba = colours[k]
        mass = BLOCK_DENSITY * (2 * half[0]) * (2 * half[1]) * (2 * half[2]) * (
            math.pi / 4 if oshape == "cylinder" else 1.0)
        objects.append(BoxObject(f"{colour}_block", half, (xy[0], xy[1], half[2] + 1e-4),
                                 float(rng.uniform(-math.pi / 4, math.pi / 4)), mass=mass,
                                 rgba=rgba, label=f"{colour} {words}", shape=oshape))
    mounts = tuple(ArmMount(m.name, m.pos, m.yaw, homes.get(m.name, TUCKED_HOME)) for m in ARMS3)
    return SceneConfig(arms=mounts, objects=tuple(sorted(objects, key=lambda o: o.name)),
                       fixtures=(sorter,), zones=(), table_center=STACK_CENTER,
                       table_half_size=(0.45, 0.35))


# --- two arms, one bottle: twist2 ------------------------------------------------
#
# The two-arm cell. Between the arms stands a light bottle (5 cm tall, 4 cm
# across, 60 g) with a cap screwed on (scene.Thread): 1.25 turns undo it,
# turning it takes about 0.02 N m, and on the smooth table an unheld bottle
# turns along with its cap. A handle at the bottle's foot points to the
# front, a little towards B: B can hold the bottle by it while A unscrews
# the cap, a quarter turn at a time, and sets it on the pad on its own side.

BOTTLE_R, BOTTLE_HALF_H = 0.02, 0.025   # 5 cm tall: the cap within a top-down reach (to ~10 cm)
TAB_HALF = (0.05, 0.008, 0.01)        # a long handle: gripped 7 cm from the axis, the two wrists apart
CAP_R, CAP_HALF_H = 0.015, 0.0075
CAP_PAD_HALF = 0.025
HANDLE_TILT = 10.0      # degrees
# MuJoCo's soft constraints scale with the bodies' inertia: a 10 g cap (1e-6
# kg m^2 about its axis) welded to the thread could not pass on the 0.02 N m
# the thread takes, and sprang back after every stroke. An invisible ring,
# touching nothing, gives it the inertia of a heavier lid.
CAP_BALLAST_R, CAP_BALLAST_MASS = 0.04, 0.03
# Turns the cap takes to come off: half a turn (an ordinary cap is not
# screwed on deeper; at about 32 degrees a stroke, 1.25 turns took 14
# strokes, some 55 s of a 63 s episode).
TWIST2_TURNS = 0.5
# The bottle stands in a holder (scene.Thread.socket): it turns about its
# axis but neither slides nor tips. Since 2026-11-14: turned to and fro by its handle for two
# hands to unscrew the cap together, a free bottle drifted 13-24 mm and
# tipped up to 17 degrees. A grip on the body instead is out of B's reach
# from the side, and from above it is where A works.
TWIST2_SOCKET = True


def twist2_layout(seed: int) -> SceneConfig:
    from maroc.sim.scene import Part, Thread
    rng = np.random.default_rng(130_000 + seed)
    # B holds and A unscrews: the handle faces B's way, and the SO101's
    # wrist camera, on one side of the gripper, lets only B grip it there
    # (from A, 1 seed in 10).
    holder, twister = "B", "A"
    pans = {"A": np.asarray(_PAN_A), "B": np.asarray(_PAN_B)}
    # Nearer A than B: A reaches over the cap (6 cm up) with a top-down grip,
    # which past about 20 cm out is at the edge of its reach; B grips the
    # handle at table height, where it reaches 27 cm.
    axis = np.array([rng.uniform(-0.07, -0.04), rng.uniform(0.11, 0.14)])
    # The handle points to the front (towards the camera), HANDLE_TILT
    # towards one arm or the other by seed: gripped 18 cm from either base.
    # Pointing at an arm, it was gripped 13 cm from that arm's base, its
    # wrist camera on its shoulder; pointing back, the camera met the cap.
    yaw = -math.pi / 2 + math.radians(HANDLE_TILT)
    towards = np.array([math.cos(yaw), math.sin(yaw)])
    out = BOTTLE_R + TAB_HALF[0]
    tab = axis + out * towards
    bottle = BoxObject(
        "bottle", TAB_HALF, (float(tab[0]), float(tab[1]), TAB_HALF[2] + 1e-4), yaw, mass=0.005,
        rgba=(0.55, 0.75, 0.90, 1.0),
        label=("light bottle, 5 cm tall, with a 10 cm handle at its foot"
               + (", standing in a holder: it turns but cannot slide or tip" if TWIST2_SOCKET
                  else "")),
        parts=(Part("body", "cylinder", (BOTTLE_R, BOTTLE_R, BOTTLE_HALF_H),
                    (-out, 0.0, BOTTLE_HALF_H - TAB_HALF[2]), mass=0.055),))
    seat = (-out, 0.0, 2 * BOTTLE_HALF_H - TAB_HALF[2] + CAP_HALF_H)
    cap = BoxObject("cap", (CAP_R, CAP_R, CAP_HALF_H),
                    (float(axis[0]), float(axis[1]), TAB_HALF[2] + 1e-4 + seat[2]),
                    float(rng.uniform(-math.pi, math.pi)), mass=0.01, rgba=(0.85, 0.15, 0.15, 1.0),
                    label="red screw cap, 3 cm across", shape="cylinder",
                    parts=(Part("ballast", "cylinder", (CAP_BALLAST_R, CAP_BALLAST_R, 0.001),
                                (0.0, 0.0, 0.0), mass=CAP_BALLAST_MASS, rgba=(0.0, 0.0, 0.0, 0.0),
                                solid=False),))
    side = 1.0 if twister == "B" else -1.0
    az = math.pi / 2 - side * math.radians(rng.uniform(25.0, 40.0))
    r = rng.uniform(0.14, 0.17)
    pad_xy = pans[twister] + r * np.array([math.cos(az), math.sin(az)])
    pad = Fixture("cap_pad", "box", (CAP_PAD_HALF, CAP_PAD_HALF, 0.002),
                  (float(pad_xy[0]), float(pad_xy[1]), 0.002), rgba=(0.30, 0.30, 0.35, 1.0),
                  label=f"grey pad, 5 cm square, on {twister}'s side")
    return SceneConfig(arms=(ARM_A, ARM_B), objects=(bottle, cap), fixtures=(pad,), zones=(),
                       threads=(Thread("bottle", "cap", seat, turns=TWIST2_TURNS,
                                       socket=TWIST2_SOCKET, foot=seat[2] + TAB_HALF[2]),))


# --- four arms along a belt: conveyor4 -------------------------------------------
#
# Four arms in a row, 36 cm apart, all facing the belt 16 cm in front of
# them, which carries things from A's end to D's at 2.5 cm/s. Six cubes, two
# of each of red, green and blue in random order, come on at its start 5 s
# apart (until then they lie under the table); one that reaches the end
# falls off. Between
# neighbouring arms lies a bin for one colour (which colour where varies by
# seed), so each colour can be sorted by two arms, and which arm takes which
# cube is decided while they come.

BELT_Y = 0.16
BELT_TOP = 0.01
BELT_HALF_LEN = 0.75
BELT_SPEED = 0.025
CUBE_HALF = 0.012
CONVEYOR_ARMS = tuple(ArmMount(n, (x, 0.0, 0.0), math.pi / 2)
                      for n, x in (("A", -0.54), ("B", -0.18), ("C", 0.18), ("D", 0.54)))
BIN_XS = (-0.36, 0.0, 0.36)
BIN_HALF = (0.065, 0.04)   # room for two cubes side by side (library.BIN_ROOM)
CONVEYOR_COLOURS = (("red", (0.85, 0.15, 0.15, 1.0)), ("green", (0.20, 0.70, 0.30, 1.0)),
                    ("blue", (0.15, 0.35, 0.85, 1.0)))
CONVEYOR_CUBES = 6
CONVEYOR_EVERY = 5.0
CONVEYOR_FIRST = 2.0


def conveyor4_layout(seed: int) -> SceneConfig:
    from maroc.sim.scene import Belt, Spawn
    rng = np.random.default_rng(150_000 + seed)
    order = rng.permutation(len(CONVEYOR_COLOURS))
    zones = tuple(Zone(f"{CONVEYOR_COLOURS[k][0]}_bin", (x, 0.03), BIN_HALF, shared=True, many=True)
                  for x, k in zip(BIN_XS, order))
    cubes, spawns = [], []
    kinds = rng.permutation(np.arange(CONVEYOR_CUBES) % len(CONVEYOR_COLOURS))
    for k in range(CONVEYOR_CUBES):
        colour, rgba = CONVEYOR_COLOURS[int(kinds[k])]
        name = f"cube{k + 1}"
        cubes.append(BoxObject(name, (CUBE_HALF, CUBE_HALF, CUBE_HALF),
                               (-0.30 + 0.12 * k, 0.15, -0.75 + CUBE_HALF + 1e-4), 0.0, mass=0.02,
                               rgba=rgba, label=f"{colour} cube, 2.4 cm"))
        spawns.append(Spawn(name, CONVEYOR_FIRST + CONVEYOR_EVERY * k,
                            float(rng.uniform(-0.012, 0.012)), float(rng.uniform(-0.6, 0.6))))
    belt = Fixture("belt", "box", (BELT_HALF_LEN, 0.04, BELT_TOP / 2), (0.0, BELT_Y, BELT_TOP / 2),
                   rgba=(0.25, 0.25, 0.28, 1.0), label="conveyor belt, moving towards D at 2.5 cm/s")
    return SceneConfig(arms=CONVEYOR_ARMS, objects=tuple(cubes), fixtures=(belt,), zones=zones,
                       table_center=(0.0, 0.15), table_half_size=(0.85, 0.35),
                       belt=Belt("belt", BELT_Y, BELT_TOP, -BELT_HALF_LEN + 0.03, BELT_HALF_LEN,
                                 BELT_SPEED, tuple(spawns)))



# --- two arms carry a tray together: carry2 -----------------------------------
#
# A tray with a handle at each end lies between A and B; a cup that slides
# off it once it tilts more than about 11 degrees (friction 0.2) stands on
# B's side of the table, out of A's reach. B puts the cup on the tray, and
# the two carry the tray onto a mark 6-8 cm further out, lifting, carrying
# and setting it down at once.

TRAY_HALF = (0.13, 0.04, 0.005)
TRAY_HANDLE_HALF = (0.008, 0.02, 0.015)   # thin across the tray's long axis: gripped across it
TRAY_HANDLE_X = 0.11                      # handle centres this far from the tray's centre
TRAY_MASS = 0.2
CUP_HALF = 0.012
CUP_FRICTION = 0.2
MARK_HALF = (0.03, 0.02, 0.001)


def carry2_layout(seed: int) -> SceneConfig:
    rng = np.random.default_rng(170_000 + seed)
    x0, y0 = float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.13, 0.15))
    yaw = float(rng.uniform(-0.08, 0.08))
    handle_z = TRAY_HALF[2] + TRAY_HANDLE_HALF[2]
    tray = BoxObject(
        "tray", TRAY_HALF, (x0, y0, TRAY_HALF[2] + 1e-4), yaw, mass=TRAY_MASS,
        rgba=(0.60, 0.45, 0.30, 1.0),
        label="wooden tray, 26 cm long, with a handle at each end",
        parts=(Part("handle_a", "box", TRAY_HANDLE_HALF, (-TRAY_HANDLE_X, 0.0, handle_z), mass=0.01,
                    handle=True),
               Part("handle_b", "box", TRAY_HANDLE_HALF, (TRAY_HANDLE_X, 0.0, handle_z), mass=0.01,
                    handle=True)))
    # 17 cm out from B's pan axis (at 11 cm its wrist met its shoulder).
    cx, cy = 0.26 + float(rng.uniform(-0.015, 0.015)), 0.16 + float(rng.uniform(-0.015, 0.015))
    cup = BoxObject("cup", (CUP_HALF, CUP_HALF, CUP_HALF), (cx, cy, CUP_HALF + 1e-4),
                    float(rng.uniform(-0.5, 0.5)), mass=0.03, rgba=(0.15, 0.35, 0.85, 1.0),
                    label="blue cup; on a tray it slides off if the tray tilts", friction=CUP_FRICTION)
    mx, my = x0 + float(rng.uniform(-0.03, 0.03)), y0 + float(rng.uniform(0.06, 0.08))
    mark = Fixture("mat", "box", MARK_HALF, (mx, my, MARK_HALF[2]), rgba=(0.30, 0.30, 0.35, 1.0),
                   label="grey mark: the tray's middle goes on it")
    return SceneConfig(arms=(ARM_A, ARM_B), objects=(tray, cup), fixtures=(mark,), zones=())
