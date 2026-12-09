"""Assemble multi-arm SO101 scenes with MjSpec.

A scene is described by a plain-data `SceneConfig` (arms, movable objects,
static fixtures, named zones). `build_scene` compiles two models from it:

* `model`: the physics model that is stepped.
* `checker_model`: identical layout, but collision geoms carry a margin so
  `mj_collision` reports every pair closer than `checker_margin` (1 cm by
  default). It is only used for kinematic collision prechecks, never stepped.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import mujoco
import numpy as np

from maroc.assets import so101_xml
from maroc.sim.arm import Arm

# Tool centre point in the SO101 gripper body frame: between the jaws,
# about 9 mm above the fixed-jaw tip (fingers point along -z of this frame).
TCP_LOCAL = (0.004, 0.0, -0.092)

# Physics options copied from the Menagerie SO101 model; set on the parent
# spec so attaching the arms raises no option conflicts.
_OPTIONS = dict(timestep=0.005, iterations=10, ls_iterations=20, impratio=10.0)

TABLE_THICKNESS = 0.04


@dataclass(frozen=True)
class ArmMount:
    name: str
    pos: tuple[float, float, float]
    yaw: float  # rotation about world z; 0 means the arm reaches along +x
    # Joint angles of the arm's home pose; None keeps the SO101 default, which
    # holds the gripper 16 cm out in front. Arms that face each other across a
    # small shared area need a tucked one, or their grippers meet at home.
    home: tuple[float, ...] | None = None
    # The rail (SceneConfig.rails) the arm's base rides on, None for a base
    # fixed to the table. On a rail, `pos` is where the base starts (on its
    # carriage, on the rail's line), and a slide joint '<name>/rail' moves it
    # along x by its value from there.
    rail: str | None = None


@dataclass(frozen=True)
class Rail:
    """A straight rail along x that arms ride on (the open table):
    each arm on it has a carriage, driven along it by a position servo.
    `y`: the rail's line, under the arms' base origins; `z`: the height the
    bases stand at (the carriages' top); a base's x stays in [x_min, x_max],
    and two bases on one rail keep `gap` apart."""

    name: str
    y: float
    z: float
    x_min: float
    x_max: float
    gap: float = 0.16


@dataclass(frozen=True)
class Part:
    """A geom fixed to an object besides its own (the one arms grasp it by),
    e.g. a bottle's body beside the tab it is held by. Named
    '<object>/<name>'; `pos` in the object's frame."""

    name: str
    shape: str                     # "box" or "cylinder"
    half_size: tuple[float, float, float]
    pos: tuple[float, float, float]
    mass: float = 0.03
    rgba: tuple[float, float, float, float] | None = None
    solid: bool = True             # False: touches nothing (mass and inertia only)
    handle: bool = False           # what arms hold the object by (a tray's handles)


@dataclass(frozen=True)
class BoxObject:
    """A free-floating object the arms manipulate: a box, or (shape) an
    upright cylinder whose half_size is (radius, radius, half height)."""

    name: str
    half_size: tuple[float, float, float]
    pos: tuple[float, float, float]
    yaw: float = 0.0
    mass: float = 0.03
    rgba: tuple[float, float, float, float] = (0.85, 0.15, 0.15, 1.0)
    label: str = ""  # human-readable description, shown to planners
    shape: str = "box"   # "box" or "cylinder"
    parts: tuple[Part, ...] = ()
    friction: float = 1.0   # sliding; below 1 it sets its contacts' (carry2's cup on a tray)
    # A brick (sim/bricks.py): studs along its x and y axes, drawn on its
    # top; it snaps onto bricks and baseplates. (0, 0): not a brick.
    studs: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Hole:
    """A hole in a sorter's lid. `center` is relative to the sorter's centre;
    `half`: half the sides of a "square" or "rect" hole, (radius, radius) of
    a "round" one (a 12-sided polygon round that circle); `yaw` turns it."""

    name: str
    shape: str
    center: tuple[float, float]
    half: tuple[float, float]
    yaw: float = 0.0
    label: str = ""

    def polygon(self) -> np.ndarray:
        """The hole's outline in the sorter's frame, counter-clockwise [n, 2]."""
        if self.shape == "round":
            r = self.half[0] / math.cos(math.pi / ROUND_SIDES)
            angles = [math.pi / ROUND_SIDES + 2 * math.pi * k / ROUND_SIDES
                      for k in range(ROUND_SIDES)]
            local = [(r * math.cos(a), r * math.sin(a)) for a in angles]
        else:
            hx, hy = self.half
            local = [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([(self.center[0] + c * x - s * y, self.center[1] + s * x + c * y)
                         for x, y in local])

    def contains(self, xy) -> bool:
        """Is the point (in the sorter's frame) inside the hole?"""
        poly = self.polygon()
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            if (b[0] - a[0]) * (xy[1] - a[1]) - (b[1] - a[1]) * (xy[0] - a[0]) < 0:
                return False
        return True


ROUND_SIDES = 12


@dataclass(frozen=True)
class Fixture:
    """A static object (plate, pad, obstacle). `size` follows MuJoCo geom
    size; a "sorter" is a box (size: half width, half depth, height of its
    lid's top face) whose lid has `holes`, things dropped through which land
    inside it."""

    name: str
    kind: str  # "cylinder", "box" or "sorter"
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.2, 0.4, 0.85, 1.0)
    label: str = ""  # human-readable description, shown to planners
    holes: tuple[Hole, ...] = ()
    # A baseplate (a "box", sim/bricks.py): studs along x and y on its top,
    # which bricks snap onto. (0, 0): none.
    studs: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Zone:
    """An axis-aligned rectangle on the table, used for leases and predicates."""

    name: str
    center: tuple[float, float]
    half_size: tuple[float, float]
    shared: bool = True
    many: bool = False    # a bin: holds several things, each set down where there is room
    # A region of the table named for where things go (the open table):
    # no step holds it, no arm leaves it after its work there,
    # and arms work in it as on the bare table. It is still a place: things
    # are put into it (in_zone) and passed on in it.
    area: bool = False
    rgba: tuple[float, float, float, float] | None = None   # drawn in this colour

    def contains(self, xy) -> bool:
        return (
            abs(xy[0] - self.center[0]) <= self.half_size[0]
            and abs(xy[1] - self.center[1]) <= self.half_size[1]
        )


@dataclass(frozen=True)
class Thread:
    """A cap screwed onto a bottle (twist2). Both are objects;
    the cap sits at `seat` in the bottle's frame. A body inside the bottle
    turns about the bottle's vertical axis there against `torque` N m of
    friction, and the cap is welded to it: turning the cap takes that much
    torque, which turns an unheld light bottle along. After `turns` turns
    (counter-clockwise seen from above) ThreadHook lets go of the weld and
    the cap comes off."""

    bottle: str
    cap: str
    seat: tuple[float, float, float]
    turns: float = 1.25
    torque: float = 0.02
    # The bottle stands in a holder on the table: it turns
    # about its own axis but neither slides nor tips. `foot`: how far below
    # the seat (m) the bottle's bottom is; the axis is tied there and at the
    # seat.
    socket: bool = False
    foot: float = 0.0

    @property
    def joint(self) -> str:
        return f"{self.bottle}/thread"


@dataclass(frozen=True)
class Spawn:
    """An object put on the belt's start at time `t` (s), `dy` off its middle
    line, turned `yaw`; until then it waits under the table."""

    obj: str
    t: float
    dy: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Belt:
    """A conveyor (conveyor4): the fixture `name` is its top,
    running along +x from `x_start` to `x_end` at `speed` m/s; what lies on
    it moves along (ConveyorHook), and falls off its end. Objects come on as
    `spawns` say."""

    name: str
    y: float
    top: float
    x_start: float
    x_end: float
    speed: float
    spawns: tuple[Spawn, ...] = ()


@dataclass(frozen=True)
class SceneConfig:
    arms: tuple[ArmMount, ...]
    objects: tuple[BoxObject, ...] = ()
    fixtures: tuple[Fixture, ...] = ()
    zones: tuple[Zone, ...] = ()
    table_center: tuple[float, float] = (0.0, 0.15)
    table_half_size: tuple[float, float] = (0.6, 0.35)
    threads: tuple[Thread, ...] = ()
    belt: Belt | None = None
    rails: tuple[Rail, ...] = ()

    def rail(self, name: str) -> Rail:
        return next(r for r in self.rails if r.name == name)

    def work_zones(self) -> tuple[Zone, ...]:
        """The zones a step holds while it works there, and leaves after
        (every zone but the open table's regions, Zone.area)."""
        return tuple(z for z in self.zones if not z.area)


@dataclass
class Scene:
    cfg: SceneConfig
    model: mujoco.MjModel
    data: mujoco.MjData
    checker_model: mujoco.MjModel
    arms: dict[str, Arm] = field(default_factory=dict)

    def zone(self, name: str) -> Zone:
        for z in self.cfg.zones:
            if z.name == name:
                return z
        raise KeyError(name)

    def object_names(self) -> list[str]:
        return [o.name for o in self.cfg.objects]

    def fixture_names(self) -> list[str]:
        return [f.name for f in self.cfg.fixtures]


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _add_arm(spec: mujoco.MjSpec, mount: ArmMount, rail: Rail | None = None) -> None:
    path = so101_xml()
    child = mujoco.MjSpec.from_file(str(path))
    child.meshdir = str(path.parent / "assets")
    child.body("gripper").add_site(name="tcp", pos=list(TCP_LOCAL), group=3)
    if rail is None:
        frame = spec.worldbody.add_frame(pos=list(mount.pos), quat=_yaw_quat(mount.yaw))
    else:
        frame = _add_carriage(spec, mount, rail).add_frame(quat=_yaw_quat(mount.yaw))
    spec.attach(child, prefix=f"{mount.name}/", frame=frame)


# Rails. The beam lies low on the table; a riser on each
# carriage stands the arm's base at Rail.z. The carriage and its riser are
# drawn but touch nothing: the arm's own links stand on them, and two
# carriages are kept apart along their rail by the coordinator (Rail.gap),
# not by contacts.
RAIL_HALF_WIDTH = 0.025     # m, the beam's half width
RAIL_TOP = 0.02             # m, the beam's height above the table
CARRIAGE_HALF = (0.065, 0.055, 0.008)   # m, half sizes of a carriage plate
RISER_HALF = (0.045, 0.045)  # m, half sizes (x, y) of the riser on it
RAIL_END = 0.08             # m the beam runs on past a base's travel at each end
RAIL_KP = 600.0             # N/m, the carriage's position servo
RAIL_KV = 80.0              # N s/m
RAIL_FORCE = 60.0           # N at most
RAIL_DAMPING = 20.0         # N s/m in the slide joint
RAIL_ARMATURE = 0.5         # kg, the drive's reflected inertia


def _add_rail(spec: mujoco.MjSpec, rail: Rail) -> None:
    """The beam a rail's carriages run on, low on the table."""
    top = min(RAIL_TOP, rail.z - 2 * CARRIAGE_HALF[2])
    if top <= 0.0:
        return
    xc = (rail.x_min + rail.x_max) / 2
    hx = (rail.x_max - rail.x_min) / 2 + RAIL_END
    spec.worldbody.add_geom(name=f"rail/{rail.name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[hx, RAIL_HALF_WIDTH, top / 2], pos=[xc, rail.y, top / 2],
                            rgba=[0.62, 0.64, 0.68, 1.0])


def _add_carriage(spec: mujoco.MjSpec, mount: ArmMount, rail: Rail):
    """A carriage at the arm's start on its rail, with the slide joint
    '<arm>/rail' (its value: how far the base has moved along x from there)
    and its position servo of the same name. Returns the carriage body,
    whose origin is where the arm's base stands."""
    x0 = mount.pos[0]
    body = spec.worldbody.add_body(name=f"{mount.name}/carriage", pos=[x0, rail.y, rail.z])
    joint = body.add_joint(name=f"{mount.name}/rail", type=mujoco.mjtJoint.mjJNT_SLIDE,
                           axis=[1.0, 0.0, 0.0], range=[rail.x_min - x0, rail.x_max - x0])
    joint.damping = [RAIL_DAMPING, 0.0, 0.0]
    joint.armature = RAIL_ARMATURE
    top = min(RAIL_TOP, rail.z - 2 * CARRIAGE_HALF[2])
    plate_z = top + CARRIAGE_HALF[2] - rail.z          # the plate rides on the beam
    body.add_geom(name=f"{mount.name}/carriage", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=list(CARRIAGE_HALF), pos=[0.0, 0.0, plate_z],
                  rgba=[0.25, 0.27, 0.30, 1.0], mass=0.4, contype=0, conaffinity=0)
    riser = (rail.z - (top + 2 * CARRIAGE_HALF[2])) / 2
    if riser > 1e-4:
        body.add_geom(name=f"{mount.name}/riser", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[RISER_HALF[0], RISER_HALF[1], riser], pos=[0.0, 0.0, -riser],
                      rgba=[0.32, 0.34, 0.38, 1.0], mass=0.3, contype=0, conaffinity=0)
    act = spec.add_actuator(name=f"{mount.name}/rail", target=f"{mount.name}/rail",
                            trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = RAIL_KP
    act.biasprm[:3] = [0.0, -RAIL_KP, -RAIL_KV]
    act.ctrllimited = True
    act.ctrlrange = [rail.x_min - x0, rail.x_max - x0]
    act.forcelimited = True
    act.forcerange = [-RAIL_FORCE, RAIL_FORCE]
    return body


def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "maroc"
    for key, value in _OPTIONS.items():
        setattr(spec.option, key, value)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[5, 5], texuniform=True)

    world = spec.worldbody
    world.add_light(pos=[0, 0, 2.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                   pos=[0, 0, -0.75], material="floor")
    cx, cy = cfg.table_center
    hx, hy = cfg.table_half_size
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[hx, hy, TABLE_THICKNESS / 2], pos=[cx, cy, -TABLE_THICKNESS / 2],
                   rgba=[0.55, 0.45, 0.35, 1.0])
    # Framed for the two-arm table (1.2 m wide, centred at y = 0.15); a wider
    # table is framed the same way from further back. Never nearer: the
    # upright idle arms of the three-arm cells are tall.
    s = max(1.0, cfg.table_half_size[0] / 0.6)
    if cfg.rails:
        # The open table: the arms stand on both long sides,
        # tall when folded up, so look down steeply from beyond the front
        # rail, over the arms there, onto the task area between the rails.
        down = math.radians(52.0)
        dist = 1.45 * s
        world.add_camera(name="overview", pos=[cx, cy - math.cos(down) * dist,
                                               math.sin(down) * dist],
                         xyaxes=[1, 0, 0, 0, math.sin(down), math.cos(down)])
        world.add_camera(name="top", pos=[cx, cy, 1.45 * s], xyaxes=[1, 0, 0, 0, 1, 0])
        world.add_camera(name="side", pos=[cx - 1.25 * s, cy, 0.85 * s],
                         xyaxes=[0, -1, 0, 0.55, 0, 0.835])
    else:
        world.add_camera(name="overview", pos=[cx, cy - 0.70 * s, 0.65 * s],
                         xyaxes=[1, 0, 0, 0, 0.62, 0.78])
        world.add_camera(name="top", pos=[cx, cy, 1.0], xyaxes=[1, 0, 0, 0, 1, 0])
    # From the far side of the table, looking back at the arms (A on the
    # right): what lies in front of a row of arms (a belt) is not behind them.
    world.add_camera(name="front", pos=[cx, cy + 0.70 * s, 0.65 * s],
                     xyaxes=[-1, 0, 0, 0, -0.62, 0.78])

    for zone in cfg.zones:
        rgba = (list(zone.rgba) if zone.rgba is not None
                else ZONE_TINTS.get(zone.name.split("_")[0], [0.2, 0.8, 0.3, 0.25]))
        world.add_geom(name=f"zone/{zone.name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[zone.half_size[0], zone.half_size[1], 0.0005],
                       pos=[zone.center[0], zone.center[1], 0.0005],
                       rgba=rgba, contype=0, conaffinity=0, group=1)

    for fx in cfg.fixtures:
        if fx.kind == "sorter":
            _add_sorter(world, fx)
            continue
        gtype = {"cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "box": mujoco.mjtGeom.mjGEOM_BOX}[fx.kind]
        # A belt's top is slippery: ConveyorHook sets what lies on it moving
        # every control step, and friction with a still surface would stop it
        # within a few milliseconds.
        friction = ([BELT_FRICTION, 0.0, 0.0] if cfg.belt is not None and fx.name == cfg.belt.name
                    else [1.0, 0.005, 0.0001])
        g = world.add_geom(name=fx.name, type=gtype, size=list(fx.size), pos=list(fx.pos),
                           rgba=list(fx.rgba), friction=friction)
        if cfg.belt is not None and fx.name == cfg.belt.name:
            g.priority = 1   # its friction, not the larger of the two, sets the contact's
        if fx.studs != (0, 0):
            _add_studs(world, fx.studs, fx.pos, fx.size[2], fx.rgba)

    for obj in cfg.objects:
        body = world.add_body(name=obj.name, pos=list(obj.pos), quat=_yaw_quat(obj.yaw))
        body.add_freejoint(name=f"{obj.name}/free")
        friction = [1.0, 0.005, 0.0001]
        if obj.shape == "cylinder":
            gtype, size = mujoco.mjtGeom.mjGEOM_CYLINDER, [obj.half_size[0], obj.half_size[2], 0.0]
            # Between flat jaws a cylinder touches along two lines and turns
            # about the line between them unless torsion holds it (padded
            # jaws do): with the box value it hung 64 degrees off upright
            # after 20 s in the jaws (shapes3).
            friction[1] = CYLINDER_TORSION
        else:
            gtype, size = mujoco.mjtGeom.mjGEOM_BOX, list(obj.half_size)
        friction[0] = obj.friction
        g = body.add_geom(name=obj.name, type=gtype, size=size, mass=obj.mass, rgba=list(obj.rgba),
                          friction=friction, condim=4)
        if obj.friction != 1.0:
            g.priority = 1   # MuJoCo takes the larger of two frictions otherwise
        for part in obj.parts:
            ptype, psize = ((mujoco.mjtGeom.mjGEOM_CYLINDER, [part.half_size[0], part.half_size[2], 0.0])
                            if part.shape == "cylinder" else (mujoco.mjtGeom.mjGEOM_BOX, list(part.half_size)))
            g = body.add_geom(name=f"{obj.name}/{part.name}", type=ptype, size=psize,
                              pos=list(part.pos), mass=part.mass, rgba=list(part.rgba or obj.rgba),
                              friction=[1.0, 0.005, 0.0001], condim=4)
            if not part.solid:
                g.contype, g.conaffinity, g.group = 0, 0, 3
        if obj.studs != (0, 0):
            _add_studs(body, obj.studs, (0.0, 0.0, 0.0), obj.half_size[2], obj.rgba)

    for th in cfg.threads:
        _add_thread(spec, th, {o.name: o.yaw for o in cfg.objects})
    _add_latches(spec, cfg)

    for rail in cfg.rails:
        _add_rail(spec, rail)
    for mount in cfg.arms:
        _add_arm(spec, mount, cfg.rail(mount.rail) if mount.rail else None)
    return spec


# A zone named after a colour (a bin, conveyor4) is drawn in it.
ZONE_TINTS = {"red": [0.9, 0.2, 0.2, 0.35], "green": [0.2, 0.8, 0.3, 0.35],
              "blue": [0.2, 0.4, 0.95, 0.35]}
CYLINDER_TORSION = 0.02   # m, torsional friction of a cylinder object
BELT_FRICTION = 0.001
SORTER_WALL = 0.006    # m, thickness of a sorter's walls
SORTER_FLOOR = 0.004   # m, thickness of its floor
SORTER_LID = 0.006     # m, thickness of its lid
LID_BAND = 0.02        # m, how far the pieces round a hole reach out from it


def sorter_lid_pieces(fx: Fixture) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """The lid of a sorter as boxes: (centre, half size, yaw) in the sorter's
    frame, horizontally. Round each (convex) hole, one box per edge reaching
    LID_BAND outwards, and past its ends just far enough to fill the corner
    between it and the next edge's box. The rest is filled with squares of a
    grid fine enough that a square left out for touching a hole lies within
    the band (rows of them merged into one box each). Pieces may overlap
    each other, never a hole
    (tests/test_sorter.py checks every arrangement of shapes3's holes)."""
    hx, hy = fx.size[0], fx.size[1]
    pieces = []
    polys = [hole.polygon() for hole in fx.holes]
    for poly in polys:
        ext = LID_BAND * math.tan(math.pi / len(poly))
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            edge = b - a
            length = float(np.linalg.norm(edge))
            out = np.array([edge[1], -edge[0]]) / length       # outward, for a ccw outline
            centre = (a + b) / 2 + out * LID_BAND / 2
            pieces.append(((float(centre[0]), float(centre[1])),
                           (length / 2 + ext, LID_BAND / 2),
                           math.atan2(edge[1], edge[0])))
    cell = LID_BAND / math.sqrt(2)
    n_x, n_y = math.ceil(2 * hx / cell), math.ceil(2 * hy / cell)
    for j in range(n_y):
        y0 = -hy + j * cell
        y1 = min(hy, y0 + cell)
        run = None
        for i in range(n_x + 1):
            x0 = -hx + i * cell
            x1 = min(hx, x0 + cell)
            free = i < n_x and not any(_square_meets(x0, x1, y0, y1, poly) for poly in polys)
            if free and run is None:
                run = x0
            if not free and run is not None:
                pieces.append((((run + x0) / 2, (y0 + y1) / 2), ((x0 - run) / 2, (y1 - y0) / 2), 0.0))
                run = None
    return pieces


def _square_meets(x0: float, x1: float, y0: float, y1: float, poly: np.ndarray,
                  margin: float = 0.0005) -> bool:
    """Does the axis-aligned rectangle come within `margin` of the convex
    polygon? (Separating axes: the rectangle's and the polygon's edge
    normals.)"""
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e = b - a
        axes.append(np.array([e[1], -e[0]]) / float(np.linalg.norm(e)))
    for ax in axes:
        p, q = corners @ ax, poly @ ax
        if p.max() + margin < q.min() or q.max() + margin < p.min():
            return False
    return True


def _add_sorter(world, fx: Fixture) -> None:
    """A box standing on the table with holes in its lid (Fixture "sorter").
    Its floor carries the fixture's name; walls and lid pieces are named
    '<name>/...'. The lid's pieces are checked to keep out of every hole."""
    hx, hy, top = fx.size
    cx, cy, cz = fx.pos
    friction = [1.0, 0.005, 0.0001]
    rgba = list(fx.rgba)
    world.add_geom(name=fx.name, type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[hx, hy, SORTER_FLOOR / 2], pos=[cx, cy, cz + SORTER_FLOOR / 2],
                   rgba=rgba, friction=friction)
    wall_h = (top - SORTER_LID) / 2
    for k, (dx, dy, sx, sy) in enumerate(((hx - SORTER_WALL / 2, 0.0, SORTER_WALL / 2, hy),
                                          (-hx + SORTER_WALL / 2, 0.0, SORTER_WALL / 2, hy),
                                          (0.0, hy - SORTER_WALL / 2, hx, SORTER_WALL / 2),
                                          (0.0, -hy + SORTER_WALL / 2, hx, SORTER_WALL / 2))):
        world.add_geom(name=f"{fx.name}/wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[sx, sy, wall_h], pos=[cx + dx, cy + dy, cz + wall_h],
                       rgba=rgba, friction=friction)
    lid_rgba = [min(1.0, c * 1.25) for c in rgba[:3]] + [rgba[3]]
    for k, ((px, py), (sx, sy), yaw) in enumerate(sorter_lid_pieces(fx)):
        world.add_geom(name=f"{fx.name}/lid{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[sx, sy, SORTER_LID / 2],
                       pos=[cx + px, cy + py, cz + top - SORTER_LID / 2],
                       quat=_yaw_quat(yaw), rgba=lid_rgba, friction=friction)
    for hole in fx.holes:   # the hole's outline, drawn on the lid, for the camera
        poly = hole.polygon()
        for i, (a, b) in enumerate(zip(poly, np.roll(poly, -1, axis=0))):
            mid, edge = (a + b) / 2, b - a
            world.add_geom(name=f"{fx.name}/{hole.name}/rim{i}",
                           type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[float(np.linalg.norm(edge)) / 2, 0.001, 0.0005],
                           pos=[cx + mid[0], cy + mid[1], cz + top + 0.0005],
                           quat=_yaw_quat(math.atan2(edge[1], edge[0])),
                           rgba=[0.1, 0.1, 0.1, 1.0], contype=0, conaffinity=0, group=1)


def _add_studs(body, studs: tuple[int, int], centre, top: float, rgba) -> None:
    """A brick's or a baseplate's studs, drawn on its top face (`top` above
    `centre`); they touch nothing and weigh nothing (sim/bricks.py)."""
    from maroc.sim.bricks import STUD_HEIGHT, STUD_RADIUS, stud_offsets

    for x, y in stud_offsets(studs):
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[STUD_RADIUS, STUD_HEIGHT / 2, 0.0],
                      pos=[centre[0] + x, centre[1] + y, centre[2] + top + STUD_HEIGHT / 2],
                      rgba=list(rgba), contype=0, conaffinity=0, density=0.0)


def _add_latches(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """A weld, off, for every pair of bricks and every brick with every
    baseplate, which SnapHook switches on when they snap together
    (sim/bricks.py)."""
    from maroc.sim.bricks import LATCH_SOLIMP, LATCH_TIMECONST, latch_name

    bricks = sorted(o.name for o in cfg.objects if o.studs != (0, 0))
    plates = sorted(f.name for f in cfg.fixtures if f.studs != (0, 0))
    pairs = [(a, b, a, b) for i, a in enumerate(bricks) for b in bricks[i + 1:]]
    pairs += [(p, b, "world", b) for p in plates for b in bricks]
    for a, b, body1, body2 in pairs:
        weld = spec.add_equality(name=latch_name(a, b))
        weld.type = mujoco.mjtEq.mjEQ_WELD
        weld.objtype = mujoco.mjtObj.mjOBJ_BODY
        weld.name1, weld.name2 = body1, body2
        weld.active = False
        weld.solref = [LATCH_TIMECONST, 1.0]
        weld.solimp = list(LATCH_SOLIMP)
        data = np.zeros(12)
        data[6] = 1.0
        data[10] = 1.0
        weld.data = data


SOCKET_TIMECONST = 0.01    # s: Thread.socket's pins (two timesteps, the stiffest MuJoCo takes)
SOCKET_DAMPING = 1e-3      # N m s/rad (and N s/m): the holder's friction on the bottle
# The cap's weld to its thread. With MuJoCo's default soft
# constraint the jaws pushed a cap 8-12 mm off its thread while turning it
# (and slipped on it): two hands turning against each other then gripped it
# off centre and lost it (twist2 fresh seeds 648, 652). Stiff, it stays within
# 0.5 mm. MuJoCo makes a time constant at least two timesteps (0.01 s at the
# 5 ms step): that is what this is.
THREAD_TIMECONST = 0.01
THREAD_SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)
THREAD_ARMATURE = 1e-3   # kg m^2 the thread's inner body turns with (see CAP_BALLAST_R)


def _add_thread(spec: mujoco.MjSpec, th: Thread, yaws: dict[str, float]) -> None:
    """The inner body turning in the bottle, and the cap welded to it (see
    Thread). The cap does not touch the bottle (they overlap at the seat).
    The inner body starts turned as the cap is: welded to it as it lies, the
    weld does not turn the cap at the start, nor, against the thread's
    friction, the bottle with it (it did, by up to 10 degrees)."""
    bottle = spec.body(th.bottle)
    inner = bottle.add_body(name=th.joint, pos=list(th.seat),
                            quat=_yaw_quat(yaws[th.cap] - yaws[th.bottle]))
    joint = inner.add_joint(name=th.joint, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0])
    joint.frictionloss = th.torque
    joint.armature = THREAD_ARMATURE
    inner.add_geom(name=th.joint, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.003, 0.0, 0.0],
                   mass=0.001, contype=0, conaffinity=0, rgba=[0.0, 0.0, 0.0, 0.0], group=3)
    if th.socket:
        # Two points on the bottle's axis, at its bottom and at the seat,
        # stay where they start: it can only turn about that axis. The pins
        # carry it, so the table no longer brakes its turning: the holder's
        # own friction does (let go of, it spun on by 20 degrees).
        spec.joint(f"{th.bottle}/free").damping = [SOCKET_DAMPING, 0.0, 0.0]
        for k, dz in enumerate((-th.foot, 0.0)):
            pin = spec.add_equality(name=f"{th.bottle}/socket{k}")
            pin.type = mujoco.mjtEq.mjEQ_CONNECT
            pin.objtype = mujoco.mjtObj.mjOBJ_BODY
            pin.name1, pin.name2 = th.bottle, "world"
            data = np.zeros(mujoco.mjNEQDATA)
            data[:3] = [th.seat[0], th.seat[1], th.seat[2] + dz]
            pin.data = data
            pin.solref = [SOCKET_TIMECONST, 1.0]
    weld = spec.add_equality(name=th.joint)
    weld.type = mujoco.mjtEq.mjEQ_WELD
    if THREAD_TIMECONST is not None:
        weld.solref = [THREAD_TIMECONST, 1.0]
    if THREAD_SOLIMP is not None:
        weld.solimp = list(THREAD_SOLIMP)
    weld.objtype = mujoco.mjtObj.mjOBJ_BODY
    weld.name1, weld.name2 = th.joint, th.cap
    data = np.zeros(12)
    data[6] = 1.0      # the cap where the inner body is, turned with it
    data[10] = 1.0     # torque scale
    weld.data = data
    spec.add_exclude(bodyname1=th.bottle, bodyname2=th.cap)


# Compiled models of the last few scenes built: four SO101s
# carry 72 meshes, 240 MB a model, and a compile peaks near 1 GB; a dry run
# builds its scene again from the same layout, so a planning search with
# its dry runs took 3-4.5 GB a process. A scene built again gets a copy of
# the physics model (skills set gains in it while they run, _stiffness) and
# shares the checker model, which nothing changes.
COMPILED_KEEP = 4
_compiled: OrderedDict = OrderedDict()
_compiled_lock = threading.Lock()


def _compile(cfg: SceneConfig, checker_margin: float) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    spec = build_spec(cfg)
    model = spec.compile()
    # MuJoCo sums the two geoms' margins for a pair, so each geom gets half:
    # every pair is then reported once closer than `checker_margin`. Bricks
    # get none: they go on a stud lattice whose cells do not
    # overlap, flush against the bricks beside them (0.2 mm apart), so a
    # brick carried there is checked against bricks for touching only; the
    # arm itself keeps its half towards them.
    bricks = {o.name for o in cfg.objects if o.studs != (0, 0)}
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.margin = 0.0 if geom.name in bricks else checker_margin / 2
    return model, spec.compile()


def compiled(cfg: SceneConfig, checker_margin: float = 0.01) -> tuple[mujoco.MjModel,
                                                                      mujoco.MjModel]:
    """(physics model of its own, checker model) for this layout."""
    try:
        key = (cfg, checker_margin)
        hash(key)
    except TypeError:            # a layout with a list in it: compile it each time
        return _compile(cfg, checker_margin)
    with _compiled_lock:
        hit = _compiled.get(key)
        if hit is None:
            hit = _compile(cfg, checker_margin)
            _compiled[key] = hit
            while len(_compiled) > COMPILED_KEEP:
                _compiled.popitem(last=False)
        else:
            _compiled.move_to_end(key)
        return copy.copy(hit[0]), hit[1]


def build_scene(cfg: SceneConfig, checker_margin: float = 0.01) -> Scene:
    model, checker_model = compiled(cfg, checker_margin)
    data = mujoco.MjData(model)
    arms = {m.name: Arm(model, m) for m in cfg.arms}
    for arm in arms.values():
        arm.set_targets(data, arm.home_q, arm.grip_open)
        data.qpos[arm.qadr] = arm.home_q
    mujoco.mj_forward(model, data)
    return Scene(cfg=cfg, model=model, data=data, checker_model=checker_model, arms=arms)


def config_to_dict(cfg: SceneConfig) -> dict:
    return dataclasses.asdict(cfg)


def config_from_dict(d: dict) -> SceneConfig:
    """Inverse of `config_to_dict` (used to rebuild scenes from traces)."""
    tup = lambda v: tuple(v)  # noqa: E731
    return SceneConfig(
        arms=tuple(ArmMount(a["name"], tup(a["pos"]), a["yaw"],
                            tup(a["home"]) if a.get("home") else None, a.get("rail"))
                   for a in d["arms"]),
        objects=tuple(BoxObject(o["name"], tup(o["half_size"]), tup(o["pos"]), o["yaw"],
                                o["mass"], tup(o["rgba"]), o.get("label", ""),
                                o.get("shape", "box"),
                                tuple(Part(q["name"], q["shape"], tup(q["half_size"]), tup(q["pos"]),
                                           q.get("mass", 0.03),
                                           tup(q["rgba"]) if q.get("rgba") else None,
                                           q.get("solid", True), q.get("handle", False))
                                      for q in o.get("parts", ())),
                                o.get("friction", 1.0), tup(o.get("studs", (0, 0))))
                      for o in d["objects"]),
        fixtures=tuple(Fixture(f["name"], f["kind"], tup(f["size"]), tup(f["pos"]), tup(f["rgba"]),
                               f.get("label", ""),
                               tuple(Hole(h["name"], h["shape"], tup(h["center"]), tup(h["half"]),
                                          h.get("yaw", 0.0), h.get("label", ""))
                                     for h in f.get("holes", ())),
                               tup(f.get("studs", (0, 0))))
                       for f in d["fixtures"]),
        zones=tuple(Zone(z["name"], tup(z["center"]), tup(z["half_size"]), z["shared"],
                         z.get("many", False), z.get("area", False),
                         tup(z["rgba"]) if z.get("rgba") else None)
                    for z in d["zones"]),
        threads=tuple(Thread(t["bottle"], t["cap"], tup(t["seat"]), t.get("turns", 1.25),
                             t.get("torque", 0.02), t.get("socket", False), t.get("foot", 0.0))
                      for t in d.get("threads", ())),
        belt=(Belt(d["belt"]["name"], d["belt"]["y"], d["belt"]["top"], d["belt"]["x_start"],
                   d["belt"]["x_end"], d["belt"]["speed"],
                   tuple(Spawn(sp["obj"], sp["t"], sp.get("dy", 0.0), sp.get("yaw", 0.0))
                         for sp in d["belt"].get("spawns", ())))
              if d.get("belt") else None),
        table_center=tup(d["table_center"]),
        table_half_size=tup(d["table_half_size"]),
        rails=tuple(Rail(r["name"], r["y"], r["z"], r["x_min"], r["x_max"], r.get("gap", 0.16))
                    for r in d.get("rails", ())),
    )


def find_hole(cfg: SceneConfig, name: str) -> tuple[Fixture, Hole] | None:
    """The sorter with a hole of this name, and the hole."""
    for fx in cfg.fixtures:
        for hole in fx.holes:
            if hole.name == name:
                return fx, hole
    return None


def hole_pose(fx: Fixture, hole: Hole) -> tuple[np.ndarray, float, float]:
    """A hole's centre in the world (x, y), its yaw, and the height of the
    lid's top face."""
    return (np.array([fx.pos[0] + hole.center[0], fx.pos[1] + hole.center[1]]), hole.yaw,
            fx.pos[2] + fx.size[2])


def object_pose(scene: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation matrix of a movable object or fixture."""
    d = scene.data
    gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    return d.geom_xpos[gid].copy(), d.geom_xmat[gid].reshape(3, 3).copy()
