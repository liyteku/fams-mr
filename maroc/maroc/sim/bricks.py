"""Snap-fit bricks, Duplo-sized.

A brick is a BoxObject with `studs` = (n, m): n studs along its x axis and
m along its y axis, STUD_PITCH apart. A baseplate is a box Fixture with
studs. Contacts use the box alone, as BrickSim does: the
studs are drawn, not collided. A brick pressed onto a brick or a baseplate,
lined up with its studs within the SNAP_* gates, snaps: SnapHook switches on
the weld declared for that pair (scene.py, latch_name) at the exact
stud-aligned pose. The weld lets go when it carries more than the studs in
common hold.

Positions on studs: `at` = (i, j, k, r) puts a brick's corner stud (its
smallest x and y in the support's frame) over the support's stud (i, j),
k bricks up from the support's top (0: on it), turned r quarter turns from
the support's axes. The stud lattice extends past the support's edges, so
an upper layer can overhang.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

STUD_PITCH = 0.016        # m (Duplo)
BRICK_PLAY = 0.0005       # m each side: a brick's footprint is n studs' pitch less twice this
BRICK_HEIGHT = 0.0192     # m, without its studs
STUD_RADIUS = 0.0047      # m, drawn only
STUD_HEIGHT = 0.0045      # m, drawn only
BRICK_MASS_PER_STUD = 0.005   # kg: 20 g a 2x2 (a real Duplo 2x2 is 6 g; our other things weigh 30-50 g)
PLATE_HALF_THICK = 0.004  # m

# A brick snaps onto a support when pressed onto it with at least
# SNAP_PRESS (BrickSim: "requires pressing to engage"), within these of a
# stud-aligned pose (our placement lands within 5 mm,
# within 1 degree; Duplo studs guide a brick in from a few millimetres off).
SNAP_XY = 0.004           # m
SNAP_YAW = math.radians(8.0)
SNAP_TILT = math.radians(5.0)
SNAP_Z = 0.002            # m from seated
SNAP_PRESS = 1.0          # N, normal force between the two
# A snapped pair holds HOLD_PER_STUD a stud in common pulled off (a Duplo
# 2x2 on a 2x2: 12 N) and, turned off about an edge, that over the studs'
# lever: half the narrower side of the patch of studs in common. The load
# must last BREAK_TICKS control ticks (the weld's own pull into the snapped
# pose spikes for a tick or two).
HOLD_PER_STUD = 3.0       # N
BREAK_TICKS = 5
# While an arm holds a brick of the structure, only a pull off counts, and
# for longer: our arms' position servos are far stiffer than a real arm, and
# with the jaws on a snapped brick they fight its welds sideways and in turn
# (the jaws opening dragged one with 18 N), where real jaws would slip.
BREAK_TICKS_HELD = 15
# Stiff, as the thread's weld (scene.THREAD_*): MuJoCo's softness is scaled
# by mass, and a 20 g brick held by its default weld sags millimetres.
LATCH_TIMECONST = 0.01
LATCH_SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)


def brick_half(studs: tuple[int, int]) -> tuple[float, float, float]:
    n, m = studs
    return (n * STUD_PITCH / 2 - BRICK_PLAY, m * STUD_PITCH / 2 - BRICK_PLAY, BRICK_HEIGHT / 2)


def stud_offsets(studs: tuple[int, int]) -> list[tuple[float, float]]:
    """The studs' (x, y) in the brick's or plate's own frame."""
    n, m = studs
    return [((i - (n - 1) / 2) * STUD_PITCH, (j - (m - 1) / 2) * STUD_PITCH)
            for i in range(n) for j in range(m)]


def latch_name(a: str, b: str) -> str:
    """The weld that holds two bricks together (either order), or a brick to
    a baseplate."""
    lo, hi = sorted((a, b))
    return f"latch:{lo}:{hi}"


def turned(studs: tuple[int, int], r: int) -> tuple[int, int]:
    return studs if r % 2 == 0 else (studs[1], studs[0])


def period(studs: tuple[int, int]) -> float:
    """The turn that leaves a brick looking the same."""
    return math.pi / 2 if studs[0] == studs[1] else math.pi


@dataclass(frozen=True)
class Studded:
    """A brick or a baseplate, as the snapping sees it."""

    name: str
    studs: tuple[int, int]
    plate: bool          # a baseplate (a fixture, part of the world)
    top: float           # its top face above its frame's origin (m)
    half_z: float        # a brick's half height (0 for a plate)


def studded(cfg) -> dict[str, Studded]:
    out = {}
    for o in cfg.objects:
        if getattr(o, "studs", (0, 0)) != (0, 0):
            out[o.name] = Studded(o.name, tuple(o.studs), False, o.half_size[2], o.half_size[2])
    for f in cfg.fixtures:
        if getattr(f, "studs", (0, 0)) != (0, 0):
            out[f.name] = Studded(f.name, tuple(f.studs), True, f.size[2], 0.0)
    return out


def frame(scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation of a brick's or plate's frame (a plate
    lies square to the world, at its fixture's position)."""
    m, d = scene.model, scene.data
    g = m.geom(name).id
    return d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()


def _rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lattice_offset(support: Studded, upper_studs: tuple[int, int], at) -> np.ndarray:
    """The upper brick's centre in the support's frame for `at` = (i, j, k, r)."""
    i, j, k, r = at
    nu, mu = turned(upper_studs, r)
    ns, ms = support.studs
    x = (i + (nu - 1) / 2 - (ns - 1) / 2) * STUD_PITCH
    y = (j + (mu - 1) / 2 - (ms - 1) / 2) * STUD_PITCH
    return np.array([x, y, support.top + k * BRICK_HEIGHT + BRICK_HEIGHT / 2])


def lattice_pose(scene, support: str, obj: str, at) -> tuple[np.ndarray, float]:
    """Where `obj` goes for `at` on `support`: its centre in the world and
    its yaw."""
    things = studded(scene.cfg)
    p, R = frame(scene, support)
    off = lattice_offset(things[support], things[obj].studs, at)
    yaw = math.atan2(R[1, 0], R[0, 0]) + at[3] * math.pi / 2
    return p + R @ off, yaw


def footprint_studs(support: Studded, upper_studs: tuple[int, int], r: int,
                    off_xy: np.ndarray) -> tuple[int, int]:
    """The patch of the support's studs under an upper brick turned r and
    centred at off_xy in the support's frame: (columns along x, rows along y)."""
    nu, mu = turned(upper_studs, r)
    xs, ys = set(), set()
    for sx, sy in stud_offsets(support.studs):
        if (abs(sx - off_xy[0]) < nu * STUD_PITCH / 2 - 1e-6
                and abs(sy - off_xy[1]) < mu * STUD_PITCH / 2 - 1e-6):
            xs.add(round(sx / STUD_PITCH * 2))
            ys.add(round(sy / STUD_PITCH * 2))
    return len(xs), len(ys)


@dataclass(frozen=True)
class Fit:
    """A stud-aligned pose of `upper` on `lower` near where it is now."""

    upper: str
    lower: str
    turns: int             # quarter turns from the lower's axes (any integer)
    offset: np.ndarray     # the upper's centre in the lower's frame, snapped
    patch: tuple[int, int]  # studs in common: columns along x, rows along y
    error_xy: float
    error_yaw: float
    error_z: float
    tilt: float

    @property
    def studs(self) -> int:
        return self.patch[0] * self.patch[1]

    def hold(self) -> tuple[float, float]:
        """(N, N m) the studs in common hold pulled off and turned off."""
        n = max(1, self.studs)
        return HOLD_PER_STUD * n, HOLD_PER_STUD * n * max(1, min(self.patch)) * STUD_PITCH / 2

    def ok(self) -> bool:
        return (self.studs >= 1 and self.error_xy <= SNAP_XY and abs(self.error_yaw) <= SNAP_YAW
                and abs(self.error_z) <= SNAP_Z and self.tilt <= SNAP_TILT)


def fit(scene, upper: str, lower: str, things: dict[str, Studded] | None = None) -> Fit:
    """The nearest stud-aligned pose of `upper` on top of `lower`, and how far
    off it the upper brick is now."""
    things = things or studded(scene.cfg)
    up, lo = things[upper], things[lower]
    pu, Ru = frame(scene, upper)
    pl, Rl = frame(scene, lower)
    Rrel = Rl.T @ Ru
    tilt = math.acos(max(-1.0, min(1.0, float(Rrel[2, 2]))))
    yaw = math.atan2(Rrel[1, 0], Rrel[0, 0])
    turns = round(yaw / (math.pi / 2))
    local = Rl.T @ (pu - pl)
    nu, mu = turned(up.studs, turns)
    ns, ms = lo.studs
    cx, cy = (nu - ns) / 2 * STUD_PITCH, (mu - ms) / 2 * STUD_PITCH
    ox = round((local[0] - cx) / STUD_PITCH) * STUD_PITCH + cx
    oy = round((local[1] - cy) / STUD_PITCH) * STUD_PITCH + cy
    seat = lo.top + up.half_z
    offset = np.array([ox, oy, seat])
    return Fit(upper, lower, turns, offset, footprint_studs(lo, up.studs, turns, offset[:2]),
               float(math.hypot(local[0] - ox, local[1] - oy)), yaw - turns * math.pi / 2,
               float(local[2] - seat), tilt)


def _mat_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q


def latch(scene, f: Fit) -> int:
    """Switch on the weld for `f` at its snapped pose; returns its id."""
    m, d = scene.model, scene.data
    eq = m.equality(latch_name(f.upper, f.lower)).id
    pl, Rl = frame(scene, f.lower)
    p_up = pl + Rl @ f.offset
    R_up = Rl @ _rot_z(f.turns * math.pi / 2)
    poses = {f.upper: (p_up, R_up), f.lower: (pl, Rl)}
    # body1 is the world for a plate (its fixture is part of the world
    # body), else the first of the two by name.
    b1, b2 = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
    name2 = m.body(b2).name
    p2, R2 = poses[name2]
    if b1 == 0:
        p1, R1 = np.zeros(3), np.eye(3)
    else:
        p1, R1 = poses[m.body(b1).name]
    data = np.zeros(m.eq_data.shape[1])
    data[3:6] = R1.T @ (p2 - p1)
    data[6:10] = _mat_quat(R1.T @ R2)
    data[10] = 1.0
    m.eq_data[eq] = data
    d.eq_active[eq] = 1
    return eq


def latched_pairs(scene) -> list[tuple[str, str, int]]:
    """(name, name, weld id) of every pair held together now."""
    m, d = scene.model, scene.data
    out = []
    for eq in range(m.neq):
        name = m.equality(eq).name
        if name.startswith("latch:") and d.eq_active[eq]:
            _, a, b = name.split(":")
            out.append((a, b, eq))
    return out


def connected(scene, a: str, b: str) -> bool:
    m = scene.model
    try:
        eq = m.equality(latch_name(a, b)).id
    except KeyError:
        return False
    return bool(scene.data.eq_active[eq])


FACE_FRICTION = 0.5   # of the faces pressed together, for what they carry themselves


@dataclass(frozen=True)
class Load:
    """What a snapped pair's weld carries now, split as the studs and the
    faces pressed together would share it."""

    pull: float        # N the studs carry: pulling off, and sideways beyond the faces' friction
    torque: float      # N m the studs carry: beyond what the pressed faces resist
    press: float       # N pressing the two together
    off: float         # N of `pull` that pulls straight off


def weld_load(scene, eq: int, upper: str, lower: str, things: dict[str, Studded]) -> Load:
    """The load on the studs of a snapped pair. The weld takes all of it,
    pressing too (MuJoCo shares a press between the stiff weld and the
    contact, mostly to the weld), but studs pressed on do not come apart,
    and the faces pressed together carry their share: friction sideways,
    and a turn up to the press times half the brick's narrower side (as a
    box on a table does not tip until then)."""
    m, d = scene.model, scene.data
    rows = np.flatnonzero((d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                          & (d.efc_id[: d.nefc] == eq))
    if len(rows) < 6:
        return Load(0.0, 0.0, 0.0, 0.0)
    f = d.efc_force[rows]
    # The weld's translational rows act on body2 as -f (world frame).
    on_upper = -f[:3] if m.body(int(m.eq_obj2id[eq])).name == upper else f[:3]
    up = frame(scene, lower)[1][:, 2]
    normal = float(on_upper @ up)
    press = max(0.0, normal)
    shear = max(0.0, float(np.linalg.norm(on_upper - normal * up)) - FACE_FRICTION * press)
    arm = min(things[upper].studs) * STUD_PITCH / 2
    torque = max(0.0, float(np.linalg.norm(f[3:6])) - press * arm)
    return Load(float(math.hypot(max(0.0, -normal), shear)), torque, press, max(0.0, -normal))


def press_force(scene, a: str, b: str) -> float:
    """Normal force between the boxes of `a` and `b` (N)."""
    m, d = scene.model, scene.data
    ga, gb = m.geom(a).id, m.geom(b).id
    total, f6 = 0.0, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if {c.geom1, c.geom2} == {ga, gb}:
            mujoco.mj_contactForce(m, d, i, f6)
            total += abs(float(f6[0]))
    return total


def structures(pairs, things: dict[str, Studded]) -> dict[str, frozenset[str]]:
    """brick -> the bricks snapped to it, directly or through other bricks
    (not through a baseplate)."""
    group = {n: {n} for n, s in things.items() if not s.plate}
    for a, b, _ in pairs:
        if things[a].plate or things[b].plate or group[a] is group[b]:
            continue
        merged = group[a] | group[b]
        for n in merged:
            group[n] = merged
    return {n: frozenset(g) for n, g in group.items()}


def jaws_on(scene, obj: str) -> tuple[bool, bool]:
    """(an arm holds `obj` with both jaws, any jaw touches it)."""
    m, d = scene.model, scene.data
    g = m.geom(obj).id
    others = {c.geom2 if c.geom1 == g else c.geom1
              for c in d.contact[: d.ncon] if g in (c.geom1, c.geom2)}
    held = touched = False
    for arm in scene.arms.values():
        fixed, moving = bool(others & arm.fixed_jaw_geoms), bool(others & arm.moving_jaw_geoms)
        held |= fixed and moving
        touched |= fixed or moving
    return held, touched


def upper_lower(scene, a: str, b: str, things: dict[str, Studded]) -> tuple[str, str]:
    """(upper, lower) of two bricks or a brick and a plate."""
    if things[a].plate or (not things[b].plate and frame(scene, a)[0][2] < frame(scene, b)[0][2]):
        return b, a
    return a, b


SEATED_XY = 0.0015            # m
SEATED_Z = 0.002              # m
SEATED_YAW = math.radians(3.0)


def seated(scene, obj: str, target: str, at) -> bool:
    """`obj` sits at `at` on `target` (see the module docstring), snapped
    onto whatever it rests on."""
    things = studded(scene.cfg)
    if obj not in things or target not in things:
        return False
    goal, yaw = lattice_pose(scene, target, obj, at)
    p, R = frame(scene, obj)
    if float(np.linalg.norm(p[:2] - goal[:2])) > SEATED_XY or abs(p[2] - goal[2]) > SEATED_Z:
        return False
    if abs(math.remainder(math.atan2(R[1, 0], R[0, 0]) - yaw, period(things[obj].studs))) > SEATED_YAW:
        return False
    for a, b, _ in latched_pairs(scene):
        if obj in (a, b):
            other = b if a == obj else a
            if things[other].plate or frame(scene, other)[0][2] < p[2]:
                return True
    return False


def cells(studs: tuple[int, int], at) -> set[tuple[int, int]]:
    """The support's studs (i, j) a brick put at `at` covers."""
    i, j, _, r = at
    n, m = turned(studs, r)
    return {(i + a, j + b) for a in range(n) for b in range(m)}


def resting_on(spots: dict[str, tuple], studs: dict[str, tuple[int, int]]) -> dict[str, list[str]]:
    """For bricks to be put at `spots` (all on one support): brick -> the
    bricks of the plan right under it (one layer down, covering some of the
    same studs). A brick on the support's own top rests on none."""
    out = {}
    for b, at in spots.items():
        out[b] = [c for c, other in spots.items()
                  if c != b and other[2] == at[2] - 1
                  and cells(studs[c], other) & cells(studs[b], at)]
    return out


def stack_spot(lower: tuple[int, int], upper: tuple[int, int]) -> tuple[int, int, int, int]:
    """A brick put on another (studs `upper` on `lower`), lined up with it
    and centred on it as nearly as the studs allow (a 2x4 on a 2x2 overhangs
    a stud each end)."""
    return ((lower[0] - upper[0]) // 2, (lower[1] - upper[1]) // 2, 0, 0)


# l3-v23: an L3 plan's "at" may give i and j as words, the
# brick flush with that edge of the plate or in its middle, worked out here
# for the brick's size and turn: the model's own arithmetic put "centred
# front to back" a stud off.
I_WORDS = ("left", "middle", "right")
J_WORDS = ("front", "middle", "back")
# r as a word: which way the brick's long side lies (the model wrote r = 1
# for "long side left to right" next to the words saying so).
R_WORDS = {"left-right": 0, "front-back": 1}


def word_spot(plate: tuple[int, int], studs: tuple[int, int], at) -> tuple[int, int, int, int]:
    """`at` with i given as "left", "middle" or "right" and j as "front",
    "middle" or "back" (or either as a number), and r as "left-right" or
    "front-back" (or 0-3), in stud numbers on a plate of `plate` studs: the
    brick flush with that edge, or in the middle, rounded towards the front
    left where it cannot be exactly. Any layer: "left" on layer 1 is flush
    with the plate's left edge too. Raises ValueError, with a message for
    the planner, for anything else."""
    if not isinstance(at, (list, tuple)) or len(at) != 4:
        raise ValueError(f"\"at\" is [i, j, k, r], not {at!r}")
    i, j, k, r = at
    if isinstance(r, str) and r in R_WORDS:
        r = R_WORDS[r]
    if isinstance(r, str):
        raise ValueError(f"in \"at\" {list(at)}, r is 'left-right', 'front-back' or a number "
                         f"0-3, not {r!r}")
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(f"in \"at\" {list(at)}, k is the layer, a number, not {k!r}")
    if not isinstance(r, int) or isinstance(r, bool):
        raise ValueError(f"in \"at\" {list(at)}, r is 'left-right', 'front-back' or a number "
                         f"0-3, not {r!r}")
    if r not in (0, 1, 2, 3) or k < 0:
        raise ValueError(f"in \"at\" {list(at)}, k must be 0 or more and r 0-3")
    n, m = turned(studs, r)

    def place(v, size: int, room: int, words: tuple[str, str, str], axis: str) -> int:
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        low, _, high = words
        if v == low:
            return 0
        if v == high:
            return room - size
        if v == "middle":
            return (room - size) // 2
        raise ValueError(f"in \"at\" {list(at)}, {axis} is {words[0]!r}, {words[1]!r}, "
                         f"{words[2]!r} or a stud number, not {v!r}")

    return place(i, n, plate[0], I_WORDS, "i"), place(j, m, plate[1], J_WORDS, "j"), k, r


def norm_spot(studs: tuple[int, int], at) -> tuple[int, int, int, int]:
    """`at` with r as the brick lies, 0 or 1: the turns that leave it
    looking the same dropped (a square brick: always 0)."""
    i, j, k, r = (int(v) for v in at)
    return i, j, k, 0 if studs[0] == studs[1] else r % 2


def within(plate: tuple[int, int], studs: tuple[int, int], at) -> bool:
    """A brick at `at` stands on the plate's studs, none of it past an edge
    (as a brick on the plate itself must)."""
    n, m = turned(studs, at[3])
    return 0 <= at[0] and 0 <= at[1] and at[0] + n <= plate[0] and at[1] + m <= plate[1]


def centre(studs: tuple[int, int], at) -> tuple[float, float]:
    """A brick's centre at `at`, in studs from the support's corner stud's
    corner (the brick at [0, 0] of n x m: (n / 2, m / 2))."""
    n, m = turned(studs, at[3])
    return at[0] + n / 2, at[1] + m / 2


def over(upper: tuple[int, int], at, lower: tuple[int, int], lower_at) -> bool:
    """The upper brick's centre is over the lower one's top face (what the
    on() predicate asks of a stack, perception/predicates.py). A centre right
    above the face's edge, as the wall's upper 2x4 over the joint below, is
    over neither brick: in the physics a fraction of a millimetre decides."""
    cx, cy = centre(upper, at)
    n, m = turned(lower, lower_at[3])
    return lower_at[0] < cx < lower_at[0] + n and lower_at[1] < cy < lower_at[1] + m


def stacked_spot(lower_spot, lower: tuple[int, int], upper: tuple[int, int],
                 at) -> tuple[int, int, int, int]:
    """Where on the plate's studs a brick put at `at` on the studs of a brick
    that is at `lower_spot` on the plate ends up, the lower brick's axes
    taken to be turned as its spot's r says."""
    i0, j0, k0, r0 = lower_spot
    cx, cy = centre(lower, lower_spot)
    ox, oy, _ = lattice_offset(Studded("", tuple(lower), False, 0.0, 0.0), upper, at)
    c, s = round(math.cos(r0 * math.pi / 2)), round(math.sin(r0 * math.pi / 2))
    dx, dy = (c * ox - s * oy) / STUD_PITCH, (s * ox + c * oy) / STUD_PITCH
    r = (r0 + int(at[3])) % 4
    n, m = turned(upper, r)
    return round(cx + dx - n / 2), round(cy + dy - m / 2), k0 + 1 + int(at[2]), r


def plate_spot(scene, obj: str, plate: str, things: dict[str, Studded] | None = None
               ) -> tuple[int, int, int, int] | None:
    """(i, j, k, r) on `plate`'s studs of a brick snapped into what stands
    on that plate (on it, or on bricks that are), from where it is: what
    `at` on the plate puts it there (r 0 or 1, as norm_spot). None when it
    is not snapped into that plate's structure."""
    things = things or studded(scene.cfg)
    pairs = [(a, b) for a, b, _ in latched_pairs(scene)]
    seen, todo = {plate}, [plate]
    while todo:
        x = todo.pop()
        for a, b in pairs:
            for p, q in ((a, b), (b, a)):
                if p == x and q not in seen and not things[q].plate:
                    seen.add(q)
                    todo.append(q)
    if obj not in seen or obj == plate:
        return None
    ps, Rs = frame(scene, plate)
    po, Ro = frame(scene, obj)
    local = Rs.T @ (po - ps)
    Rrel = Rs.T @ Ro
    turns = round(math.atan2(Rrel[1, 0], Rrel[0, 0]) / (math.pi / 2))
    studs = things[obj].studs
    n, m = turned(studs, turns)
    ns, ms = things[plate].studs
    i = round(local[0] / STUD_PITCH - (n - 1) / 2 + (ns - 1) / 2)
    j = round(local[1] / STUD_PITCH - (m - 1) / 2 + (ms - 1) / 2)
    k = round((local[2] - things[plate].top - BRICK_HEIGHT / 2) / BRICK_HEIGHT)
    return norm_spot(studs, (i, j, k, turns))


def _fits(plate: tuple[int, int], studs: tuple[int, int], used: set[tuple[int, int]],
          gap: int) -> tuple[int, int, int, int] | None:
    for r in ((0, 1) if studs[0] != studs[1] else (0,)):
        n, m = turned(studs, r)
        for j in range(plate[1] - m + 1):
            for i in range(plate[0] - n + 1):
                mine = cells(studs, (i, j, 0, r))
                near = {(x + dx, y + dy) for x, y in mine
                        for dx in range(-gap, gap + 1) for dy in range(-gap, gap + 1)}
                if not near & used:
                    return i, j, 0, r
    return None


# Parts of a baseplate an instruction can name, seen
# from the front of the table: x to the right, y away from the front rail.
# Each is the stud offset of a brick's centre from the plate's (dx, dy) it
# asks for: -1 to the left, 1 to the right, 0 either way, and the middle
# asks for both near 0.
PARTS = {"middle": (0, 0), "left": (-1, 0), "right": (1, 0), "front": (0, -1), "back": (0, 1),
         "front left": (-1, -1), "front right": (1, -1), "back left": (-1, 1),
         "back right": (1, 1)}


def centre_offset(plate: tuple[int, int], studs: tuple[int, int], spot) -> tuple[float, float]:
    """A brick's centre at `spot` from the plate's, in studs."""
    n, m = turned(studs, spot[3])
    return spot[0] + n / 2 - plate[0] / 2, spot[1] + m / 2 - plate[1] / 2


def in_part(plate: tuple[int, int], studs: tuple[int, int], spot, part: str) -> bool:
    """Whether a brick at `spot` is in that part of the plate: at least a
    stud off the middle each way the part names (the middle: within a stud
    of it both ways)."""
    dx, dy = centre_offset(plate, studs, spot)
    sx, sy = PARTS[part]
    if part == "middle":
        return abs(dx) <= 1 and abs(dy) <= 1
    return all(s == 0 or s * d >= 1 for s, d in ((sx, dx), (sy, dy)))


def box(studs: tuple[int, int], spot) -> tuple[int, int, int, int]:
    """The studs (x0, y0, x1, y1) a brick at `spot` spans, ends exclusive."""
    n, m = turned(studs, spot[3])
    return spot[0], spot[1], spot[0] + n, spot[1] + m


def part_score(plate: tuple[int, int], studs: tuple[int, int], spot, part: str) -> float:
    """How far a brick at `spot` is from as far into a part of the plate as
    it goes (lower is further): for a side or a corner, how far short of
    the plate's edge that way the brick's own edge stays, then a tenth of
    how far off the middle it is the other way; for the middle, how far off
    it. b4-v8: by its middle, a 2x4 asked for the left edge was turned to
    bring its middle a stud further left, across the row a wall's bottom
    course lies in; by its edge, it lies either way, unturned first."""
    dx, dy = centre_offset(plate, studs, spot)
    if part == "middle":
        return abs(dx) + abs(dy)
    sx, sy = PARTS[part]
    i0, j0, i1, j1 = box(studs, spot)
    short = ((i0 if sx < 0 else plate[0] - i1 if sx > 0 else 0)
             + (j0 if sy < 0 else plate[1] - j1 if sy > 0 else 0))
    return short + 0.1 * (abs(dx) * (sx == 0) + abs(dy) * (sy == 0))


def touching(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> bool:
    """Two bricks' studs side by side: they share an edge, not a stud."""
    return not a & b and any((x + dx, y + dy) in b for x, y in a
                             for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def _wanted(plate, studs, used, gap, part, near) -> tuple[int, int, int, int] | None:
    """The place for a brick that is asked to be in a part of the plate
    (as far that way as it goes) or beside the studs `near` (as near the
    middle as it goes), clear of `used` by `gap` studs except for `near`."""
    best = None
    for r in ((0, 1) if studs[0] != studs[1] else (0,)):
        n, m = turned(studs, r)
        for j in range(plate[1] - m + 1):
            for i in range(plate[0] - n + 1):
                spot = (i, j, 0, r)
                mine = cells(studs, spot)
                if mine & used:
                    continue
                if near is not None:
                    if not touching(mine, near):
                        continue
                    others = used - near
                else:
                    others = used
                around = {(x + dx, y + dy) for x, y in mine
                          for dx in range(-gap, gap + 1) for dy in range(-gap, gap + 1)}
                if around & others:
                    continue
                if part is not None and not in_part(plate, studs, spot, part):
                    continue
                score = part_score(plate, studs, spot, part or "middle")
                if best is None or score < best[0]:
                    best = (score, spot)
    return None if best is None else best[1]


def plate_spots(plate: tuple[int, int], bricks: list[tuple[str, tuple[int, int]]],
                taken: set[tuple[int, int]] = frozenset(),
                wants: dict[str, dict] | None = None,
                fixed: dict[str, set[tuple[int, int]]] | None = None,
                gaps: tuple[int, ...] = (1, 0)
                ) -> dict[str, tuple[int, int, int, int]] | None:
    """As _plate_spots, for bricks some of which are asked for a part of the
    plate ({"where": part}) or to stand beside a brick ({"beside": name}):
    those go first, each as far into its part as it goes, or beside the
    other (one already on the plate: `fixed`, its studs); the rest as
    _plate_spots places them, clear of them. None when they do not fit.
    `gaps`: the studs kept between bricks, tried in turn (b4-v8: (0,), a
    wall's bottom course flush)."""
    wants = {b: w for b, w in (wants or {}).items() if w.get("where") or w.get("beside")}
    if not wants:
        return _plate_spots(plate, bricks, taken, gaps=gaps)
    studs_of = dict(bricks)
    fixed = fixed or {}
    # What goes first: the bricks asked for a part, and those others are to
    # stand beside (as near the middle as they go); then each brick beside
    # one already placed, until none is left or none can go.
    first = {b for b in studs_of if b in wants} | {
        w["beside"] for w in wants.values() if w.get("beside") in studs_of}
    for gap in gaps:
        out, used, ok = {}, set(taken), True
        todo = sorted(first, key=lambda b: (bool(wants.get(b, {}).get("beside")), b))
        while todo and ok:
            for b in todo:
                w = wants.get(b, {})
                other = w.get("beside")
                near = None
                if other:
                    near = (cells(studs_of[other], out[other]) if other in out
                            else fixed.get(other))
                    if near is None:
                        continue       # placed once the other one is
                spot = _wanted(plate, studs_of[b], used, gap, w.get("where"), near)
                if spot is None:
                    ok = False
                    break
                out[b] = spot
                used |= cells(studs_of[b], spot)
                todo.remove(b)
                break
            else:
                ok = False             # each left is beside one that cannot go
        if not ok:
            continue
        rest = [(b, s) for b, s in bricks if b not in out]
        more = _plate_spots(plate, rest, used, centre=False, gaps=gaps) if rest else {}
        if more is None:
            continue
        return out | more
    return None


def _plate_spots(plate: tuple[int, int], bricks: list[tuple[str, tuple[int, int]]],
                 taken: set[tuple[int, int]] = frozenset(), centre: bool = True,
                 gaps: tuple[int, ...] = (1, 0)) -> dict[str, tuple[int, int, int, int]] | None:
    """Where on a baseplate's studs (`plate` studs) to press bricks on side by
    side: each (name, studs) a place (i, j, 0, r) clear of the studs `taken`
    and of each other, a stud apart where they all fit so (the jaws close
    into the gap), else flush; the group centred on an otherwise empty
    plate. Larger bricks are placed first. None when they do not fit."""
    order = sorted(bricks, key=lambda b: (-b[1][0] * b[1][1], b[0]))
    for gap in gaps:
        out, used = {}, set(taken)
        for name, studs in order:
            spot = _fits(plate, studs, used, gap)
            if spot is None:
                break
            out[name] = spot
            used |= cells(studs, spot)
        else:
            if centre and not taken and out:
                mine = set().union(*(cells(dict(bricks)[n], s) for n, s in out.items()))
                xs, ys = [c[0] for c in mine], [c[1] for c in mine]
                di = (plate[0] - (max(xs) - min(xs) + 1)) // 2 - min(xs)
                dj = (plate[1] - (max(ys) - min(ys) + 1)) // 2 - min(ys)
                out = {n: (s[0] + di, s[1] + dj, 0, s[3]) for n, s in out.items()}
            return out
    return None


# b4-v8: bricks above a plate's own top, for B4. Each goes onto
# bricks one layer down; which ones, and where, follows from what the
# requirements say of it, as plate_spots does for the plate's own top.
@dataclass(frozen=True)
class Upper:
    """A brick to go above a plate's own top. `on`: the brick it must press
    onto (its layer is then one above that brick's); else `layer` (1 or
    more). `where`: a part of the plate (PARTS) it goes as far into as it
    can. `across`: laid across two bricks of the layer below."""
    name: str
    studs: tuple[int, int]
    on: str | None = None
    layer: int | None = None
    where: str | None = None
    across: bool = False


def joint(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[float, float]:
    """Where a brick laid across bricks spanning `a` and `b` (box) centres:
    each way they stand apart, the middle of the gap or the joint between
    them (a bridge's piers, a wall's lower course); each way they overlap,
    the middle of the overlap."""
    out = []
    for lo, hi in ((0, 2), (1, 3)):
        if a[hi] <= b[lo]:
            out.append((a[hi] + b[lo]) / 2)
        elif b[hi] <= a[lo]:
            out.append((b[hi] + a[lo]) / 2)
        else:
            out.append((max(a[lo], b[lo]) + min(a[hi], b[hi])) / 2)
    return out[0], out[1]


def _upper_cost(plate, u: Upper, spot, under: list[str],
                placed: dict[str, tuple[tuple[int, int], tuple]]) -> float:
    """How badly a place suits `u`, by weight: laid across asked and not
    met (under two bricks; the words ask it of a whole instruction, and a
    wall's upper course has one brick across the joint and one not); studs
    sticking out past the bricks under it (the gap a bridge spans is
    between them); how far it is from as far into its part as it goes;
    laid across, how far from centred on the joint of two of the bricks
    under it (the one it is on among them); else from centred on the brick
    it is on, or on the bricks under it. Ties go to the front left, lined
    up (as stack_spot rounds)."""
    cx, cy = centre(u.studs, spot)
    if u.across and len(under) >= 2:
        pairs = [(a, b) for a in under for b in under if a < b
                 and (u.on is None or u.on in (a, b))]
        tx, ty = min((joint(box(*placed[a]), box(*placed[b])) for a, b in pairs),
                     key=lambda t: abs(cx - t[0]) + abs(cy - t[1]))
    else:
        boxes = [box(*placed[b]) for b in ([u.on] if u.on else under)]
        tx = (min(x[0] for x in boxes) + max(x[2] for x in boxes)) / 2
        ty = (min(x[1] for x in boxes) + max(x[3] for x in boxes)) / 2
    fit = abs(cx - tx) + abs(cy - ty)
    part = part_score(plate, u.studs, spot, u.where) if u.where else 0.0
    return (_strain(u, spot, under, placed) + 10.0 * part + fit
            + 0.001 * (100 * spot[3] + 10 * spot[1] + spot[0]) / max(plate))


def _strain(u: Upper, spot, under: list[str],
            placed: dict[str, tuple[tuple[int, int], tuple]]) -> float:
    """What a place for `u` costs the structure (_upper_cost's weights):
    laid across asked and not met; studs sticking out past the bricks under
    it."""
    boxes = [box(*placed[b]) for b in under]
    x0, y0 = min(x[0] for x in boxes), min(x[1] for x in boxes)
    x1, y1 = max(x[2] for x in boxes), max(x[3] for x in boxes)
    out = sum(not (x0 <= x < x1 and y0 <= y < y1) for x, y in cells(u.studs, spot))
    return 300.0 * (u.across and len(under) < 2) + 100.0 * out


def strain(placed: dict[str, tuple[tuple[int, int], tuple]], going: list[Upper],
           got: dict[str, tuple[int, int, int, int]]) -> tuple[float, int]:
    """What the places `got` (upper_spots) for bricks above a plate's top
    cost the structure in all (_strain), then how many of their studs stand
    over no brick (a bridge's deck over its gap; a wall's brick over a gap
    its course could close), over the bricks `placed` below."""
    placed = dict(placed) | {u.name: (u.studs, got[u.name]) for u in going}
    total, loose = 0.0, 0
    for u in going:
        spot = got[u.name]
        mine = cells(u.studs, spot)
        lower = {b: cells(s, sp) for b, (s, sp) in placed.items() if sp[2] == spot[2] - 1}
        total += _strain(u, spot, sorted(b for b, c in lower.items() if c & mine), placed)
        loose += len(mine - set().union(set(), *lower.values()))
    return total, loose


def _layer_spots(plate, placed: dict[str, tuple[tuple[int, int], tuple]], layer: list[Upper],
                 k: int) -> dict[str, tuple[int, int, int, int]] | None:
    """Places for the bricks of one layer `k` above `placed` (see
    upper_spots): of the places where they do not overlap, those whose
    costs (_upper_cost) add up least."""
    under_k = {b: cells(s, sp) for b, (s, sp) in placed.items() if sp[2] == k - 1}
    taken = set().union(set(), *(cells(s, sp) for s, sp in placed.values() if sp[2] == k))
    options: dict[str, list[tuple[float, tuple[int, int, int, int], frozenset]]] = {}
    for u in layer:
        scored = []
        for r in ((0, 1) if u.studs[0] != u.studs[1] else (0,)):
            n, m = turned(u.studs, r)
            for j in range(plate[1] - m + 1):
                for i in range(plate[0] - n + 1):
                    spot = (i, j, k, r)
                    mine = cells(u.studs, spot)
                    if mine & taken:
                        continue
                    under = sorted(b for b, c in under_k.items() if c & mine)
                    if not under or (u.on is not None and u.on not in under):
                        continue
                    if not u.across and u.on is not None and len(under) > 1:
                        continue   # pressed onto more than the one it is on
                    scored.append((_upper_cost(plate, u, spot, under, placed), spot,
                                   frozenset(mine)))
        if not scored:
            return None
        options[u.name] = sorted(scored)
    order = sorted(layer, key=lambda u: (len(options[u.name]), u.name))
    best: list = [math.inf, None]

    def search(i: int, used: frozenset, cost: float, got: dict) -> None:
        if cost >= best[0]:
            return
        if i == len(order):
            best[:] = [cost, dict(got)]
            return
        u = order[i]
        for c, spot, mine in options[u.name]:
            if cost + c >= best[0]:
                break
            if mine & used:
                continue
            got[u.name] = spot
            search(i + 1, used | mine, cost + c, got)
            del got[u.name]

    search(0, frozenset(), 0.0, {})
    return best[1]


def upper_spots(plate: tuple[int, int], placed: dict[str, tuple[tuple[int, int], tuple]],
                going: list[Upper]) -> dict[str, tuple[int, int, int, int]] | None:
    """Where on a plate's studs (`plate` studs) bricks above its own top go
    (b4-v8): `placed` holds the bricks already given a place
    on these studs (name -> (studs, spot), any layer). Layer by layer, from
    the lowest: each brick presses onto at least one brick of the layer
    below (onto just the one it is `on`, if named, unless laid across), clear
    of the others of its layer and not past the plate's edge; the bricks of
    a layer are placed together, at the places that suit them best in all
    (_layer_spots, _upper_cost). None when one has none."""
    placed = dict(placed)
    todo = list(going)
    while todo:
        ready = []
        for u in todo:
            if u.on is not None:
                if u.on in placed:
                    ready.append((placed[u.on][1][2] + 1, u))
            elif u.layer:
                ready.append((u.layer, u))
        if not ready:
            return None
        k = min(k for k, _ in ready)
        layer = [u for kk, u in ready if kk == k]
        got = _layer_spots(plate, placed, layer, k)
        if got is None:
            return None
        for u in layer:
            placed[u.name] = (u.studs, got[u.name])
            todo.remove(u)
    return {u.name: placed[u.name][1] for u in going}


def spot_on(scene, obj: str, support: str, things: dict[str, Studded] | None = None):
    """(i, j, 0, r) of a brick snapped onto `support` (from where its weld
    holds it), as `at` would put it there."""
    things = things or studded(scene.cfg)
    f = fit(scene, obj, support, things)
    r = f.turns % 2
    n, m = turned(things[obj].studs, r)
    ns, ms = things[support].studs
    i = round(f.offset[0] / STUD_PITCH - (n - 1) / 2 + (ns - 1) / 2)
    j = round(f.offset[1] / STUD_PITCH - (m - 1) / 2 + (ms - 1) / 2)
    return i, j, 0, r


def parse_spot(spot: str) -> tuple[int, int, int, int]:
    """'i_j_k_r' (at_studs' third argument) as (i, j, k, r)."""
    parts = spot.split("_")
    if len(parts) != 4:
        raise ValueError(f"a place on studs is i_j_k_r, not {spot!r}")
    i, j, k, r = (int(p) for p in parts)
    if k < 0 or r not in (0, 1, 2, 3):
        raise ValueError(f"layer k must be 0 or more and r 0-3, not {spot!r}")
    return i, j, k, r


def spot_name(at) -> str:
    return "_".join(str(int(v)) for v in at)


class SnapHook:
    """Snaps bricks together and lets them go (see the module docstring).
    Called once per control tick, in runs and in their dry runs alike. What
    is snapped lives in the model and data (the welds' eq_active and
    eq_data), which dry runs copy (checks.clone_world_state)."""

    def __init__(self):
        self._over: dict[int, int] = {}

    def __call__(self, coord) -> None:
        scene = coord.scene
        things = studded(scene.cfg)
        if not things:
            return
        m, d = scene.model, scene.data
        geom_of = {m.geom(n).id: n for n in things}
        pairs = latched_pairs(scene)
        groups = structures(pairs, things)
        jaws = {n: jaws_on(scene, n) for n in things if not things[n].plate}
        for a, b, eq in pairs:
            upper, lower = upper_lower(scene, a, b, things)
            load = weld_load(scene, eq, upper, lower, things)
            f = fit(scene, upper, lower, things)
            pull_cap, turn_cap = f.hold()
            # Jaws on any brick of the structure: our arms' position servos
            # are far stiffer than a real arm's, and what they press or
            # twist with goes through the whole structure into its welds
            # (pressing a 2x2 onto the end of a 2x4 turned the 2x4 off the
            # plate), where real faces pressed together would take it.
            held = any(jaws[n][0] for n in groups[upper])
            touched = any(jaws[n][1] for n in groups[upper])
            if touched and not held:
                # One jaw against it: the jaws are letting go, and opening,
                # the moving jaw drags it up along the fixed one with all
                # our stiff gripper's force; real jaws would not.
                self._over.pop(eq, None)
                continue
            over = (load.off > pull_cap if held
                    else load.pull > pull_cap or load.torque > turn_cap)
            if over:
                self._over[eq] = self._over.get(eq, 0) + 1
            else:
                self._over.pop(eq, None)
            if self._over.get(eq, 0) >= (BREAK_TICKS_HELD if held else BREAK_TICKS):
                d.eq_active[eq] = 0
                self._over.pop(eq, None)
                coord.trace.event(coord.t, "unsnapped", obj=upper, off=lower, pull=round(load.pull, 2),
                                  torque=round(load.torque, 4), press=round(load.press, 2),
                                  studs=f.studs)
        seen = set()
        for i in range(d.ncon):
            c = d.contact[i]
            x, y = geom_of.get(c.geom1), geom_of.get(c.geom2)
            if x is None or y is None or (x, y) in seen or (y, x) in seen:
                continue
            seen.add((x, y))
            upper, lower = upper_lower(scene, x, y, things)
            if things[upper].plate or connected(scene, upper, lower):
                continue
            f = fit(scene, upper, lower, things)
            if not f.ok() or press_force(scene, upper, lower) < SNAP_PRESS:
                continue
            latch(scene, f)
            coord.trace.event(coord.t, "snapped", obj=upper, onto=lower, studs=f.studs,
                              off_mm=[round(1e3 * v, 1) for v in f.offset[:2]], turns=f.turns,
                              error_mm=round(1e3 * f.error_xy, 2),
                              error_deg=round(math.degrees(f.error_yaw), 2))


def brick(name: str, studs: tuple[int, int], pos: tuple[float, float], yaw: float = 0.0,
          rgba=(0.85, 0.15, 0.15, 1.0), label: str = ""):
    """A brick lying on the table at (x, y). Its x axis runs along its
    longer side: the jaws close along an object's y axis."""
    from maroc.sim.scene import BoxObject

    if studs[0] < studs[1]:
        raise ValueError(f"{name}: studs {studs}: give the longer side first (along x)")
    half = brick_half(studs)
    return BoxObject(name, half, (pos[0], pos[1], half[2] + 1e-4), yaw,
                     mass=BRICK_MASS_PER_STUD * studs[0] * studs[1], rgba=tuple(rgba),
                     label=label, studs=tuple(studs))


def baseplate(name: str, studs: tuple[int, int], pos: tuple[float, float],
              rgba=(0.25, 0.6, 0.3, 1.0), label: str = ""):
    """A baseplate lying square to the world, centred at (x, y)."""
    from maroc.sim.scene import Fixture

    n, m = studs
    return Fixture(name, "box", (n * STUD_PITCH / 2, m * STUD_PITCH / 2, PLATE_HALF_THICK),
                   (pos[0], pos[1], PLATE_HALF_THICK), rgba=tuple(rgba), label=label,
                   studs=tuple(studs))
