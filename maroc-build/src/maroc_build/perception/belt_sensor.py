"""Swappable conveyor belt perception protocol (sim truth now; Jetson camera later)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from maroc_build.perception.predicates import PredicateEngine
from maroc_build.sim.scene import Scene


@dataclass(frozen=True)
class BeltBrick:
    """Observed brick riding on the conveyor belt."""

    obj_id: str
    color: str
    studs: tuple[int, int]
    x: float
    y: float
    z: float
    yaw: float                  # rad, long-axis (+x) orientation in world frame
    vx: float                   # m/s along belt (+x)
    timestamp: float


class BeltSensor(Protocol):
    """Abstract sensor interface so real-robot TensorRT vision drops right in."""

    def detect(self, t: float) -> list[BeltBrick]: ...


class SimTruthBeltSensor:
    """Reads ground-truth brick poses on the belt from MuJoCo."""

    def __init__(self, scene: Scene, preds: PredicateEngine):
        self.scene = scene
        self.preds = preds
        self._meta = {o.name: o for o in scene.cfg.objects if o.studs != (0, 0)}

    def detect(self, t: float) -> list[BeltBrick]:
        belt = self.scene.cfg.belt
        if belt is None:
            return []
        out: list[BeltBrick] = []
        for name, obj in self._meta.items():
            p = self.preds.obj_pos(name)
            if not (
                abs(p[1] - belt.y) < 0.044
                and belt.x_start - 0.03 <= p[0] <= belt.x_end
                and abs(p[2] - (belt.top + obj.half_size[2])) < 0.005
            ):
                continue
            if any(self.preds.holding(a, name) for a in self.scene.arms):
                continue
            R = self.preds.obj_rot(name)
            yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            color = self.scene.brick_color(name)
            out.append(
                BeltBrick(
                    obj_id=name,
                    color=color,
                    studs=obj.studs,
                    x=float(p[0]),
                    y=float(p[1]),
                    z=float(p[2]),
                    yaw=yaw,
                    vx=belt.speed,
                    timestamp=t,
                )
            )
        return sorted(out, key=lambda b: -b.x)  # downstream-first
