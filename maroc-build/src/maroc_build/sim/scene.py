"""Assemble fixed-base multi-arm SO101 conveyor-and-LEGO scenes with MjSpec."""

from __future__ import annotations

import copy
import dataclasses
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import mujoco
import numpy as np

from maroc_build.assets import so101_xml
from maroc_build.sim.arm import Arm

# Tool centre point in the SO101 gripper body frame: between the jaws,
# ~9 mm above the fixed-jaw tip (fingers point along -z of this frame).
TCP_LOCAL = (0.004, 0.0, -0.092)

_OPTIONS = dict(timestep=0.005, iterations=10, ls_iterations=20, impratio=10.0)
TABLE_THICKNESS = 0.04
BELT_FRICTION = 0.001
PEDESTAL_HALF = (0.05, 0.05)


@dataclass(frozen=True)
class ArmMount:
    """Fixed-base arm pose. pos[2] > 0 automatically adds a visual pedestal."""

    name: str
    pos: tuple[float, float, float]
    yaw: float
    home: tuple[float, ...] | None = None


@dataclass(frozen=True)
class BoxObject:
    """A free-floating movable object (Duplo brick or box)."""

    name: str
    half_size: tuple[float, float, float]
    pos: tuple[float, float, float]
    yaw: float = 0.0
    mass: float = 0.02
    rgba: tuple[float, float, float, float] = (0.85, 0.15, 0.15, 1.0)
    label: str = ""
    color: str = ""
    friction: float = 1.0
    studs: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Fixture:
    """A static fixture (baseplate, conveyor belt, staging pad)."""

    name: str
    kind: str  # "box" or "cylinder"
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.2, 0.4, 0.85, 1.0)
    label: str = ""
    studs: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Zone:
    """Axis-aligned table region used for staging buffers and leases."""

    name: str
    center: tuple[float, float]
    half_size: tuple[float, float]
    shared: bool = True
    rgba: tuple[float, float, float, float] | None = None

    def contains(self, xy) -> bool:
        return (
            abs(float(xy[0]) - self.center[0]) <= self.half_size[0]
            and abs(float(xy[1]) - self.center[1]) <= self.half_size[1]
        )


@dataclass(frozen=True)
class Spawn:
    """An object placed on the conveyor belt at time `t` (s)."""

    obj: str
    t: float
    dy: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Belt:
    """Conveyor running along +x from x_start to x_end at `speed` m/s."""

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
    table_center: tuple[float, float] = (0.0, 0.0)
    table_half_size: tuple[float, float] = (0.75, 0.40)
    belt: Belt | None = None


@dataclass
class Scene:
    cfg: SceneConfig
    model: mujoco.MjModel
    data: mujoco.MjData
    checker_model: mujoco.MjModel
    arms: dict[str, Arm] = field(default_factory=dict)
    brick_colors: dict[str, str] = field(default_factory=dict)

    def zone(self, name: str) -> Zone:
        for z in self.cfg.zones:
            if z.name == name:
                return z
        raise KeyError(name)

    def object_names(self) -> list[str]:
        return [o.name for o in self.cfg.objects]

    def fixture_names(self) -> list[str]:
        return [f.name for f in self.cfg.fixtures]

    def brick_color(self, name: str) -> str:
        """Current logical color name of brick `name` (supports runtime repainting)."""
        if name in self.brick_colors:
            return self.brick_colors[name]
        for o in self.cfg.objects:
            if o.name == name:
                return o.color or (o.label.split()[0] if o.label else "unknown")
        return "unknown"

    def repaint_brick(self, name: str, color: str) -> None:
        """Repaint a pool brick's body and stud geoms in-place for endless conveyor reuse."""
        from maroc_build.sim.bricks import PALETTE

        rgba = PALETTE.get(color, PALETTE["red"])
        bid = self.model.body(name).id
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) == bid:
                self.model.geom_rgba[gid] = rgba
        self.brick_colors[name] = color


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _add_arm(spec: mujoco.MjSpec, mount: ArmMount) -> None:
    path = so101_xml()
    child = mujoco.MjSpec.from_file(str(path))
    child.meshdir = str(path.parent / "assets")
    child.body("gripper").add_site(name="tcp", pos=list(TCP_LOCAL), group=3)
    if mount.pos[2] > 1e-4:
        # Solid riser pedestal under an elevated arm base so collisions and visuals match reality.
        h = mount.pos[2] / 2
        spec.worldbody.add_geom(
            name=f"{mount.name}/pedestal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[PEDESTAL_HALF[0], PEDESTAL_HALF[1], h],
            pos=[mount.pos[0], mount.pos[1], h],
            rgba=[0.28, 0.30, 0.34, 1.0],
            contype=0,
            conaffinity=0,
        )
    frame = spec.worldbody.add_frame(pos=list(mount.pos), quat=_yaw_quat(mount.yaw))
    spec.attach(child, prefix=f"{mount.name}/", frame=frame)


def _add_studs(body, studs: tuple[int, int], centre, top: float, rgba) -> None:
    from maroc_build.sim.bricks import STUD_HEIGHT, STUD_RADIUS, stud_offsets

    for x, y in stud_offsets(studs):
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[STUD_RADIUS, STUD_HEIGHT / 2, 0.0],
            pos=[centre[0] + x, centre[1] + y, centre[2] + top + STUD_HEIGHT / 2],
            rgba=list(rgba),
            contype=0,
            conaffinity=0,
            density=0.0,
        )


def _add_latches(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """Pre-declare disabled weld constraints for brick-brick and brick-plate pairs."""
    from maroc_build.sim.bricks import LATCH_SOLIMP, LATCH_TIMECONST, latch_name

    bricks = sorted(o.name for o in cfg.objects if o.studs != (0, 0))
    plates = sorted(f.name for f in cfg.fixtures if f.studs != (0, 0))
    pairs = [(a, b, a, b) for i, a in enumerate(bricks) for b in bricks[i + 1 :]]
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


def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "maroc_build"
    for key, value in _OPTIONS.items():
        setattr(spec.option, key, value)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.32, 0.32, 0.32]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[5, 5], texuniform=True)

    world = spec.worldbody
    world.add_light(pos=[0, 0, 2.2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        pos=[0, 0, -0.75],
        material="floor",
    )
    cx, cy = cfg.table_center
    hx, hy = cfg.table_half_size
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, TABLE_THICKNESS / 2],
        pos=[cx, cy, -TABLE_THICKNESS / 2],
        rgba=[0.55, 0.48, 0.40, 1.0],
    )

    s = max(1.0, hx / 0.6)
    world.add_camera(
        name="overview",
        pos=[cx, cy - 0.85 * s, 0.78 * s],
        xyaxes=[1, 0, 0, 0, 0.65, 0.76],
    )
    world.add_camera(name="top", pos=[cx, cy, 1.25 * s], xyaxes=[1, 0, 0, 0, 1, 0])
    world.add_camera(
        name="workcell_top",
        pos=[cx, cy + 0.01, 0.74],
        xyaxes=[1, 0, 0, 0, 1, 0],
    )
    world.add_camera(
        name="front",
        pos=[cx, cy + 0.85 * s, 0.78 * s],
        xyaxes=[-1, 0, 0, 0, -0.65, 0.76],
    )
    if cfg.belt is not None:
        # Overhead belt camera matching the future Jetson real-robot vision sensor placement.
        world.add_camera(
            name="belt_cam",
            pos=[cx, cfg.belt.y, 0.55],
            xyaxes=[1, 0, 0, 0, 1, 0],
        )

    for zone in cfg.zones:
        rgba = list(zone.rgba) if zone.rgba is not None else [0.2, 0.8, 0.3, 0.22]
        world.add_geom(
            name=f"zone/{zone.name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[zone.half_size[0], zone.half_size[1], 0.0005],
            pos=[zone.center[0], zone.center[1], 0.0005],
            rgba=rgba,
            contype=0,
            conaffinity=0,
            group=1,
        )

    for fx in cfg.fixtures:
        gtype = {
            "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
            "box": mujoco.mjtGeom.mjGEOM_BOX,
        }[fx.kind]
        is_belt = cfg.belt is not None and fx.name == cfg.belt.name
        friction = [BELT_FRICTION, 0.0, 0.0] if is_belt else [1.0, 0.005, 0.0001]
        g = world.add_geom(
            name=fx.name,
            type=gtype,
            size=list(fx.size),
            pos=list(fx.pos),
            rgba=list(fx.rgba),
            friction=friction,
        )
        if is_belt:
            g.priority = 1
        if fx.studs != (0, 0):
            _add_studs(world, fx.studs, fx.pos, fx.size[2], fx.rgba)

    for obj in cfg.objects:
        body = world.add_body(name=obj.name, pos=list(obj.pos), quat=_yaw_quat(obj.yaw))
        body.add_freejoint(name=f"{obj.name}/free")
        g = body.add_geom(
            name=obj.name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(obj.half_size),
            mass=obj.mass,
            rgba=list(obj.rgba),
            friction=[obj.friction, 0.005, 0.0001],
            condim=4,
        )
        if obj.friction != 1.0:
            g.priority = 1
        if obj.studs != (0, 0):
            _add_studs(body, obj.studs, (0.0, 0.0, 0.0), obj.half_size[2], obj.rgba)

    _add_latches(spec, cfg)
    for mount in cfg.arms:
        _add_arm(spec, mount)
    return spec


COMPILED_KEEP = 4
_compiled: OrderedDict = OrderedDict()
_compiled_lock = threading.Lock()


def _compile(cfg: SceneConfig, checker_margin: float) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    spec = build_spec(cfg)
    model = spec.compile()
    bricks = {o.name for o in cfg.objects if o.studs != (0, 0)}
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.margin = 0.0 if geom.name in bricks else checker_margin / 2
    return model, spec.compile()


def compiled(cfg: SceneConfig, checker_margin: float = 0.01) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    """Return (physics_model_copy, shared_checker_model) with LRU compile caching."""
    try:
        key = (cfg, checker_margin)
        hash(key)
    except TypeError:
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
    brick_colors = {
        o.name: (o.color or (o.label.split()[0] if o.label else "unknown"))
        for o in cfg.objects
        if o.studs != (0, 0)
    }
    return Scene(
        cfg=cfg,
        model=model,
        data=data,
        checker_model=checker_model,
        arms=arms,
        brick_colors=brick_colors,
    )


def config_to_dict(cfg: SceneConfig) -> dict:
    return dataclasses.asdict(cfg)


def object_pose(scene: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation matrix of a movable object or fixture."""
    d = scene.data
    gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    return d.geom_xpos[gid].copy(), d.geom_xmat[gid].reshape(3, 3).copy()
