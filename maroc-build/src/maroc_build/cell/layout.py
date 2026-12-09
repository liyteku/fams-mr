"""Fixed four-arm conveyor-to-LEGO workstation layout builder."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from maroc_build.blueprint.schema import Blueprint
from maroc_build.config import CellConfig
from maroc_build.sim.arm import TUCKED_HOME
from maroc_build.sim.bricks import PALETTE, baseplate, brick
from maroc_build.sim.scene import ArmMount, Belt, BoxObject, Fixture, SceneConfig, Spawn, Zone

FRONT_ARMS = ("A", "B")
BACK_ARMS = ("C", "D")


@dataclass(frozen=True)
class BrickSpec:
    """Description of one brick to spawn on the conveyor belt."""

    color: str
    studs: tuple[int, int]
    yaw: float = 0.0
    dy: float = 0.0


def buffer_for_arm(arm: str) -> str:
    """Primary shared staging buffer paired with an arm (A<->C on buf_L, B<->D on buf_R)."""
    return "buf_L" if arm in ("A", "C") else "buf_R"


def buffer_spots(cfg: CellConfig, zone_name: str) -> list[tuple[float, float]]:
    """Pre-verified 2x4-safe staging spots (x, y) inside `buf_L` or `buf_R`."""
    if zone_name == "buf_R":
        return list(cfg.buf_spots_right)
    if zone_name == "buf_L":
        return [(-x, y) for x, y in cfg.buf_spots_right]
    raise KeyError(f"unknown buffer zone {zone_name!r}")


def _cell_skeleton(
    cfg: CellConfig,
    spawns: tuple[Spawn, ...] = (),
    objects: tuple[BoxObject, ...] = (),
) -> SceneConfig:
    z0 = cfg.base_height
    tucked = tuple(float(v) for v in TUCKED_HOME)
    arms = (
        ArmMount("A", (-cfg.front_arm_x, cfg.front_arm_y, z0), math.pi / 2, home=tucked),
        ArmMount("B", (cfg.front_arm_x, cfg.front_arm_y, z0), math.pi / 2, home=tucked),
        ArmMount("C", (-cfg.back_arm_x, cfg.back_arm_y, z0), -math.pi / 2, home=tucked),
        ArmMount("D", (cfg.back_arm_x, cfg.back_arm_y, z0), -math.pi / 2, home=tucked),
    )
    belt = Belt(
        name="belt",
        y=cfg.belt_y,
        top=cfg.belt_top,
        x_start=-(cfg.belt_half_len - 0.02),
        x_end=cfg.belt_half_len - 0.02,
        speed=cfg.belt_speed,
        spawns=spawns,
    )
    fixtures = (
        Fixture(
            name="belt",
            kind="box",
            size=(cfg.belt_half_len, cfg.belt_half_width, cfg.belt_top / 2),
            pos=(0.0, cfg.belt_y, cfg.belt_top / 2),
            rgba=(0.16, 0.17, 0.20, 1.0),
            label="conveyor belt",
        ),
        baseplate("plate", cfg.plate_studs, cfg.plate_xy),
    )
    zones = (
        Zone(
            "buf_L",
            (-cfg.buf_center_x, cfg.buf_center_y),
            cfg.buf_half_size,
            shared=True,
            rgba=(0.20, 0.55, 0.85, 0.18),
        ),
        Zone(
            "buf_R",
            (cfg.buf_center_x, cfg.buf_center_y),
            cfg.buf_half_size,
            shared=True,
            rgba=(0.20, 0.55, 0.85, 0.18),
        ),
    )
    return SceneConfig(
        arms=arms,
        objects=objects,
        fixtures=fixtures,
        zones=zones,
        table_center=(0.0, 0.0),
        table_half_size=(0.75, 0.42),
        belt=belt,
    )


def build_empty_cell(cfg: CellConfig | None = None) -> SceneConfig:
    """A cell with no bricks (for reachability checks and dry setup)."""
    return _cell_skeleton(cfg or CellConfig())


def build_stream_cell(
    specs: list[BrickSpec],
    *,
    cfg: CellConfig | None = None,
    spawn_interval: float = 5.5,
    first_spawn_t: float = 0.5,
    static_bricks: list[BoxObject] = (),
) -> SceneConfig:
    """Build a cell with an explicit conveyor brick stream + optional static bricks."""
    c = cfg or CellConfig()
    objs: list[BoxObject] = list(static_bricks)
    spawns: list[Spawn] = []
    for idx, spec in enumerate(specs):
        name = f"b{idx}_{spec.color}_{spec.studs[1]}x{spec.studs[0]}"
        # Park unspawned bricks cleanly spaced under the table so they never collide before spawn.
        park_x = -0.60 + (idx % 12) * 0.10
        park_y = -0.30 + (idx // 12) * 0.08
        objs.append(
            brick(
                name=name,
                studs=spec.studs,
                pos=(park_x, park_y, -0.35),
                yaw=spec.yaw,
                color=spec.color,
            )
        )
        spawns.append(
            Spawn(
                obj=name,
                t=first_spawn_t + idx * spawn_interval,
                dy=spec.dy,
                yaw=spec.yaw,
            )
        )
    return _cell_skeleton(c, spawns=tuple(spawns), objects=tuple(objs))


def build_blueprint_cell(
    bp: Blueprint,
    *,
    cfg: CellConfig | None = None,
    seed: int = 0,
    distractors: int = 2,
    backups_per_type: int = 1,
    spawn_interval: float = 6.5,
    max_yaw_deg: float = 12.0,
    shuffle: bool = True,
) -> SceneConfig:
    """Build a realistic conveyor-to-LEGO SceneConfig for assembling `bp`.

    Spawns:
    - every brick required by `bp.bom()`
    - `distractors` unneeded bricks (different colors/sizes) that arms must ignore
    - `backups_per_type` trailing backup bricks per needed BOM type for fault tolerance
    """
    rng = random.Random(seed)
    c = cfg or CellConfig()
    bom = bp.bom()

    primary: list[BrickSpec] = []
    for (color, size), count in sorted(bom.items()):
        studs = (2, 2) if size == "2x2" else (4, 2)
        for _ in range(count):
            yaw = math.radians(rng.uniform(-max_yaw_deg, max_yaw_deg))
            dy = rng.uniform(-0.008, 0.008)
            primary.append(BrickSpec(color=color, studs=studs, yaw=yaw, dy=dy))

    used_colors = {color for color, _ in bom}
    unused_colors = [col for col in PALETTE if col not in used_colors] or ["purple", "orange"]
    for _ in range(distractors):
        col = rng.choice(unused_colors)
        studs = rng.choice([(2, 2), (4, 2)])
        yaw = math.radians(rng.uniform(-max_yaw_deg, max_yaw_deg))
        dy = rng.uniform(-0.008, 0.008)
        primary.append(BrickSpec(color=col, studs=studs, yaw=yaw, dy=dy))

    if shuffle:
        rng.shuffle(primary)

    backups: list[BrickSpec] = []
    for (color, size) in sorted(bom):
        studs = (2, 2) if size == "2x2" else (4, 2)
        for _ in range(backups_per_type):
            yaw = math.radians(rng.uniform(-max_yaw_deg, max_yaw_deg))
            backups.append(BrickSpec(color=color, studs=studs, yaw=yaw, dy=0.0))

    return build_stream_cell(primary + backups, cfg=c, spawn_interval=spawn_interval)


def build_endless_cell(
    *,
    cfg: CellConfig | None = None,
    pool_2x2: int = 12,
    pool_2x4: int = 12,
    static_bricks: list[BoxObject] = (),
) -> SceneConfig:
    """Build a 4-arm cell with a recyclable pool of 2x2 and 2x4 bricks parked under
    the table, ready for `EndlessConveyorHook` to feed infinitely without blueprint pre-seeding."""
    c = cfg or CellConfig()
    objs: list[BoxObject] = list(static_bricks)
    idx = 0
    for count, studs, prefix in ((pool_2x2, (2, 2), "p2"), (pool_2x4, (4, 2), "p4")):
        for n in range(count):
            # Space parked pool bricks widely under the table so they never collide while idle.
            park_x = -0.62 + (idx % 10) * 0.13
            park_y = -0.32 + (idx // 10) * 0.10
            objs.append(
                brick(
                    name=f"{prefix}_{n:02d}",
                    studs=studs,
                    pos=(park_x, park_y, -0.38),
                    yaw=0.0,
                    color="red",
                )
            )
            idx += 1
    return _cell_skeleton(c, spawns=(), objects=tuple(objs))

