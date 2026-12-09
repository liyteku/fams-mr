"""The open table's cell: two rails along x, two arms on each, facing each
other across the task area between the rails.

    back rail (y = +depth/2):   C ---- D      facing -y
                                 task area
    front rail (y = -depth/2):  A ---- B      facing +y

Only a few numbers decide it (CellParams); eval/placement-style studies
choose them (maroc.opentable.placement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from maroc.sim.scene import ArmMount, BoxObject, Fixture, Rail, SceneConfig, Zone

# Standing straight up, every moving link within 9 cm of the base: the
# arms travel this way, and two arms facing each other across the table
# keep clear of each other at home (eval.layouts.TUCKED_HOME).
TUCKED_HOME = (0.0, -0.56, -0.85, 0.0, -1.56)
PAN_OFFSET = 0.0388   # m, the pan axis in front of the base origin


@dataclass(frozen=True)
class CellParams:
    depth: float = 0.52      # m between the two rails' lines (base origins)
    height: float = 0.08     # m the bases stand above the table top
    half_run: float = 0.40   # m: a base's x stays within +-half_run
    gap: float = 0.16        # m two bases on one rail keep apart
    start: float = 0.20      # m: the arms start at x = +-start

    def label(self) -> str:
        return (f"depth {self.depth:.2f} m, height {self.height:.2f} m, run "
                f"+-{self.half_run:.2f} m")

    @property
    def area(self) -> tuple[float, float]:
        """Half sizes (x, y) of the task area: between the rails, clear of
        the carriages and the arms standing on them."""
        return (self.half_run + 0.15, self.depth / 2 - PAN_OFFSET - 0.07)


ARMS = (("A", "front", -1), ("B", "front", 1), ("C", "back", -1), ("D", "back", 1))


def cell_config(p: CellParams = CellParams(), objects: tuple[BoxObject, ...] = (),
                fixtures: tuple[Fixture, ...] = (), zones: tuple[Zone, ...] = ()) -> SceneConfig:
    rails = (Rail("front", -p.depth / 2, p.height, -p.half_run, p.half_run, p.gap),
             Rail("back", p.depth / 2, p.height, -p.half_run, p.half_run, p.gap))
    mounts = []
    for name, rail, side in ARMS:
        y = -p.depth / 2 if rail == "front" else p.depth / 2
        yaw = math.pi / 2 if rail == "front" else -math.pi / 2
        mounts.append(ArmMount(name, (side * p.start, y, p.height), yaw, TUCKED_HOME, rail))
    ax, ay = p.area
    return SceneConfig(arms=tuple(mounts), objects=objects, fixtures=fixtures, zones=zones,
                       table_center=(0.0, 0.0),
                       table_half_size=(max(ax + 0.05, p.half_run + 0.2), p.depth / 2 + 0.1),
                       rails=rails)
