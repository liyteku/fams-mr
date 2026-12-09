"""Duplo-sized snap-fit bricks: stud lattice geometry and weld-on-press physics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

STUD_PITCH = 0.016          # m (Duplo standard)
BRICK_PLAY = 0.0005         # m clearance per side (1 mm gap between flush bricks)
BRICK_HEIGHT = 0.0192       # m (without studs)
STUD_RADIUS = 0.0047        # m (drawn only)
STUD_HEIGHT = 0.0045        # m (drawn only)
BRICK_MASS_PER_STUD = 0.005 # kg (2x2 = 20 g, 4x2 = 40 g)
PLATE_HALF_THICK = 0.004    # m

SNAP_XY = 0.004             # m
SNAP_YAW = math.radians(8.0)
SNAP_TILT = math.radians(5.0)
SNAP_Z = 0.002              # m
SNAP_PRESS = 1.0            # N normal force required to engage

HOLD_PER_STUD = 3.0         # N pull capacity per shared stud
BREAK_TICKS = 5
BREAK_TICKS_HELD = 15
FACE_FRICTION = 0.5
LATCH_TIMECONST = 0.01
LATCH_SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)

SEATED_XY = 0.0015
SEATED_Z = 0.002
SEATED_YAW = math.radians(3.0)

PALETTE: dict[str, tuple[float, float, float, float]] = {
    "red": (0.85, 0.15, 0.15, 1.0),
    "blue": (0.15, 0.35, 0.85, 1.0),
    "green": (0.20, 0.65, 0.30, 1.0),
    "yellow": (0.95, 0.80, 0.10, 1.0),
    "white": (0.93, 0.93, 0.91, 1.0),
    "orange": (0.95, 0.48, 0.10, 1.0),
    "purple": (0.55, 0.25, 0.78, 1.0),
    "black": (0.15, 0.15, 0.17, 1.0),
}


def brick_half(studs: tuple[int, int]) -> tuple[float, float, float]:
    n, m = studs
    return (n * STUD_PITCH / 2 - BRICK_PLAY, m * STUD_PITCH / 2 - BRICK_PLAY, BRICK_HEIGHT / 2)


def stud_offsets(studs: tuple[int, int]) -> list[tuple[float, float]]:
    n, m = studs
    return [
        ((i - (n - 1) / 2) * STUD_PITCH, (j - (m - 1) / 2) * STUD_PITCH)
        for i in range(n)
        for j in range(m)
    ]


def latch_name(a: str, b: str) -> str:
    lo, hi = sorted((a, b))
    return f"latch:{lo}:{hi}"


def turned(studs: tuple[int, int], r: int) -> tuple[int, int]:
    return studs if r % 2 == 0 else (studs[1], studs[0])


def period(studs: tuple[int, int]) -> float:
    return math.pi / 2 if studs[0] == studs[1] else math.pi


def cells(studs: tuple[int, int], at: tuple[int, int, int, int]) -> set[tuple[int, int]]:
    """Grid cells (i, j) covered by a brick of `studs` placed at (i, j, k, r)."""
    i, j, _, r = at
    n, m = turned(studs, r)
    return {(i + a, j + b) for a in range(n) for b in range(m)}


@dataclass(frozen=True)
class Studded:
    name: str
    studs: tuple[int, int]
    plate: bool
    top: float
    half_z: float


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
    m, d = scene.model, scene.data
    g = m.geom(name).id
    return d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()


def _rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lattice_offset(support: Studded, upper_studs: tuple[int, int], at) -> np.ndarray:
    """Center of an upper brick in the support's frame for at=(i, j, k, r)."""
    i, j, k, r = at
    nu, mu = turned(upper_studs, r)
    ns, ms = support.studs
    x = (i + (nu - 1) / 2 - (ns - 1) / 2) * STUD_PITCH
    y = (j + (mu - 1) / 2 - (ms - 1) / 2) * STUD_PITCH
    return np.array([x, y, support.top + k * BRICK_HEIGHT + BRICK_HEIGHT / 2])


def lattice_pose(scene, support: str, obj: str, at) -> tuple[np.ndarray, float]:
    """World center and yaw of `obj` when placed at `at` on `support`."""
    things = studded(scene.cfg)
    p, R = frame(scene, support)
    off = lattice_offset(things[support], things[obj].studs, at)
    yaw = math.atan2(R[1, 0], R[0, 0]) + at[3] * math.pi / 2
    return p + R @ off, yaw


def slot_world_pose(
    plate_pos: tuple[float, float, float],
    plate_studs: tuple[int, int],
    brick_studs: tuple[int, int],
    at: tuple[int, int, int, int],
) -> tuple[np.ndarray, float]:
    """Pure-geometry world pose of a blueprint slot on an axis-aligned plate."""
    plate = Studded("plate", plate_studs, True, PLATE_HALF_THICK, 0.0)
    off = lattice_offset(plate, brick_studs, at)
    return np.asarray(plate_pos, dtype=float) + off, at[3] * math.pi / 2


def footprint_studs(
    support: Studded, upper_studs: tuple[int, int], r: int, off_xy: np.ndarray
) -> tuple[int, int]:
    nu, mu = turned(upper_studs, r)
    xs, ys = set(), set()
    for sx, sy in stud_offsets(support.studs):
        if (
            abs(sx - off_xy[0]) < nu * STUD_PITCH / 2 - 1e-6
            and abs(sy - off_xy[1]) < mu * STUD_PITCH / 2 - 1e-6
        ):
            xs.add(round(sx / STUD_PITCH * 2))
            ys.add(round(sy / STUD_PITCH * 2))
    return len(xs), len(ys)


@dataclass(frozen=True)
class Fit:
    upper: str
    lower: str
    turns: int
    offset: np.ndarray
    patch: tuple[int, int]
    error_xy: float
    error_yaw: float
    error_z: float
    tilt: float

    @property
    def studs(self) -> int:
        return self.patch[0] * self.patch[1]

    def hold(self) -> tuple[float, float]:
        n = max(1, self.studs)
        return HOLD_PER_STUD * n, HOLD_PER_STUD * n * max(1, min(self.patch)) * STUD_PITCH / 2

    def ok(self) -> bool:
        return (
            self.studs >= 1
            and self.error_xy <= SNAP_XY
            and abs(self.error_yaw) <= SNAP_YAW
            and abs(self.error_z) <= SNAP_Z
            and self.tilt <= SNAP_TILT
        )


def fit(scene, upper: str, lower: str, things: dict[str, Studded] | None = None) -> Fit:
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
    return Fit(
        upper,
        lower,
        turns,
        offset,
        footprint_studs(lo, up.studs, turns, offset[:2]),
        float(math.hypot(local[0] - ox, local[1] - oy)),
        yaw - turns * math.pi / 2,
        float(local[2] - seat),
        tilt,
    )


def _mat_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q


def latch(scene, f: Fit) -> int:
    m, d = scene.model, scene.data
    eq = m.equality(latch_name(f.upper, f.lower)).id
    pl, Rl = frame(scene, f.lower)
    p_up = pl + Rl @ f.offset
    R_up = Rl @ _rot_z(f.turns * math.pi / 2)
    poses = {f.upper: (p_up, R_up), f.lower: (pl, Rl)}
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
    m, d = scene.model, scene.data
    out = []
    for eq in np.flatnonzero(d.eq_active):
        eq_i = int(eq)
        name = m.equality(eq_i).name
        if name.startswith("latch:"):
            _, a, b = name.split(":")
            out.append((a, b, eq_i))
    return out


def unlatch_all(scene, obj_names: set[str] | None = None) -> int:
    """Disable all active stud weld latches (or only those touching `obj_names`)."""
    count = 0
    for a, b, eq in latched_pairs(scene):
        if obj_names is None or a in obj_names or b in obj_names:
            scene.data.eq_active[eq] = 0
            count += 1
    return count


def connected(scene, a: str, b: str) -> bool:
    m = scene.model
    try:
        eq = m.equality(latch_name(a, b)).id
    except KeyError:
        return False
    return bool(scene.data.eq_active[eq])


@dataclass(frozen=True)
class Load:
    pull: float
    torque: float
    press: float
    off: float


def weld_load(scene, eq: int, upper: str, lower: str, things: dict[str, Studded]) -> Load:
    m, d = scene.model, scene.data
    rows = np.flatnonzero(
        (d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        & (d.efc_id[: d.nefc] == eq)
    )
    if len(rows) < 6:
        return Load(0.0, 0.0, 0.0, 0.0)
    f = d.efc_force[rows]
    on_upper = -f[:3] if m.body(int(m.eq_obj2id[eq])).name == upper else f[:3]
    up = frame(scene, lower)[1][:, 2]
    normal = float(on_upper @ up)
    press = max(0.0, normal)
    shear = max(0.0, float(np.linalg.norm(on_upper - normal * up)) - FACE_FRICTION * press)
    arm = min(things[upper].studs) * STUD_PITCH / 2
    torque = max(0.0, float(np.linalg.norm(f[3:6])) - press * arm)
    return Load(float(math.hypot(max(0.0, -normal), shear)), torque, press, max(0.0, -normal))


def press_force(scene, a: str, b: str) -> float:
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
    group = {n: {n} for n, s in things.items() if not s.plate}
    for a, b, _ in pairs:
        if things[a].plate or things[b].plate or group[a] is group[b]:
            continue
        merged = group[a] | group[b]
        for n in merged:
            group[n] = merged
    return {n: frozenset(g) for n, g in group.items()}


def jaws_on(scene, obj: str) -> tuple[bool, bool]:
    m, d = scene.model, scene.data
    g = m.geom(obj).id
    others = {
        c.geom2 if c.geom1 == g else c.geom1
        for c in d.contact[: d.ncon]
        if g in (c.geom1, c.geom2)
    }
    held = touched = False
    for arm in scene.arms.values():
        fixed = bool(others & arm.fixed_jaw_geoms)
        moving = bool(others & arm.moving_jaw_geoms)
        held |= fixed and moving
        touched |= fixed or moving
    return held, touched


def upper_lower(scene, a: str, b: str, things: dict[str, Studded]) -> tuple[str, str]:
    if things[a].plate or (not things[b].plate and frame(scene, a)[0][2] < frame(scene, b)[0][2]):
        return b, a
    return a, b


def seated(scene, obj: str, target: str, at) -> bool:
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


class SnapHook:
    """Stateless-in-scene snap-fit manager: engages/releases welds on press/pull."""

    def __init__(self):
        self._over: dict[int, int] = {}
        self._cache_key: int | None = None
        self._things: dict[str, Studded] = {}
        self._geom_of: dict[int, str] = {}

    def __call__(self, scene, t: float = 0.0, trace=None) -> None:
        m, d = scene.model, scene.data
        key = id(m)
        if self._cache_key != key:
            self._cache_key = key
            self._things = studded(scene.cfg)
            self._geom_of = {m.geom(n).id: n for n in self._things}
        things = self._things
        if not things:
            return
        geom_of = self._geom_of
        pairs = latched_pairs(scene)
        if pairs:
            groups = structures(pairs, things)
            latched_names = {n for a, b, _ in pairs for n in (a, b) if not things[n].plate}
            jaws = {n: jaws_on(scene, n) for n in latched_names}
            for a, b, eq in pairs:
                upper, lower = upper_lower(scene, a, b, things)
                load = weld_load(scene, eq, upper, lower, things)
                f = fit(scene, upper, lower, things)
                pull_cap, turn_cap = f.hold()
                held = any(jaws[n][0] for n in groups[upper] if n in jaws)
                touched = any(jaws[n][1] for n in groups[upper] if n in jaws)
                if touched and not held:
                    self._over.pop(eq, None)
                    continue
                over = load.off > pull_cap if held else (load.pull > pull_cap or load.torque > turn_cap)
                if over:
                    self._over[eq] = self._over.get(eq, 0) + 1
                else:
                    self._over.pop(eq, None)
                if self._over.get(eq, 0) >= (BREAK_TICKS_HELD if held else BREAK_TICKS):
                    d.eq_active[eq] = 0
                    self._over.pop(eq, None)
                    if trace is not None:
                        trace.event(t, "unsnapped", obj=upper, off=lower, studs=f.studs)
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
            if trace is not None:
                trace.event(
                    t,
                    "snapped",
                    obj=upper,
                    onto=lower,
                    studs=f.studs,
                    error_mm=round(1e3 * f.error_xy, 2),
                )


def brick(
    name: str,
    studs: tuple[int, int],
    pos: tuple[float, float] | tuple[float, float, float],
    yaw: float = 0.0,
    color: str = "red",
    rgba: tuple[float, float, float, float] | None = None,
    label: str = "",
):
    """Construct a Duplo brick BoxObject (longer side along x)."""
    from maroc_build.sim.scene import BoxObject

    if studs[0] < studs[1]:
        raise ValueError(f"{name}: studs {studs}: give longer side first (along x)")
    half = brick_half(studs)
    p3 = (float(pos[0]), float(pos[1]), half[2] + 1e-4) if len(pos) == 2 else tuple(float(v) for v in pos)
    col = rgba or PALETTE.get(color, PALETTE["red"])
    lbl = label or f"{color} {studs[1]}x{studs[0]} Duplo brick"
    return BoxObject(
        name=name,
        half_size=half,
        pos=p3,
        yaw=yaw,
        mass=BRICK_MASS_PER_STUD * studs[0] * studs[1],
        rgba=col,
        label=lbl,
        color=color,
        studs=tuple(studs),
    )


def baseplate(
    name: str,
    studs: tuple[int, int],
    pos: tuple[float, float],
    rgba: tuple[float, float, float, float] = (0.25, 0.58, 0.30, 1.0),
    label: str = "",
):
    """Construct a Duplo baseplate Fixture centred at (x, y) resting on z=0."""
    from maroc_build.sim.scene import Fixture

    n, m = studs
    lbl = label or f"{n}x{m} Duplo baseplate"
    return Fixture(
        name=name,
        kind="box",
        size=(n * STUD_PITCH / 2, m * STUD_PITCH / 2, PLATE_HALF_THICK),
        pos=(pos[0], pos[1], PLATE_HALF_THICK),
        rgba=rgba,
        label=lbl,
        studs=tuple(studs),
    )
