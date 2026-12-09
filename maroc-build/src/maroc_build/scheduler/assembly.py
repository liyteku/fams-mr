"""BOM-driven assembly state, DAG readiness, side-aware demand, and buffer tracking."""

from __future__ import annotations

from dataclasses import dataclass, field

from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.blueprint.validator import ValidationReport, validate_blueprint
from maroc_build.cell.layout import buffer_for_arm, buffer_spots
from maroc_build.config import CellConfig
from maroc_build.sim import bricks
from maroc_build.sim.reach import ReachMap
from maroc_build.sim.scene import Scene

SLOT_REACH_MARGIN = 0.008  # m minimum margin for an arm to place a slot reliably


def brick_key(color: str, studs: tuple[int, int]) -> tuple[str, str]:
    """Canonical BOM key (color, '2x2' | '2x4')."""
    size = "2x2" if studs == (2, 2) else "2x4"
    return (color, size)


@dataclass
class StagedBrick:
    obj_id: str
    key: tuple[str, str]
    zone: str
    spot_idx: int
    assigned_to: str | None = None  # arm currently picking/placing it
    fail_count: int = 0


@dataclass
class InFlightCatch:
    obj_id: str
    key: tuple[str, str]
    arm: str
    side: str                       # "L" or "R"


@dataclass
class InFlightPlace:
    slot_id: str
    obj_id: str
    key: tuple[str, str]
    arm: str
    side: str
    from_zone: str | None = None
    from_spot: int | None = None


@dataclass
class AssemblyState:
    """Tracks live progress of assembling a Blueprint across 4 arms + 2 staging buffers."""

    bp: Blueprint
    cell_cfg: CellConfig
    build_order: list[str] = field(init=False)
    slot_map: dict[str, BrickSlot] = field(init=False)
    slot_key: dict[str, tuple[str, str]] = field(init=False)
    slot_deps: dict[str, set[str]] = field(init=False)
    slot_arms: dict[str, list[str]] = field(init=False)        # ordered by best margin
    slot_sides: dict[str, set[str]] = field(init=False)        # subset of {"L", "R"}
    slot_pref_side: dict[str, str] = field(init=False)         # "L" or "R" (highest-margin side)
    order_rank: dict[str, int] = field(init=False)

    completed: dict[str, str] = field(default_factory=dict)    # slot_id -> obj_id
    staged: dict[str, StagedBrick] = field(default_factory=dict)
    catches: dict[str, InFlightCatch] = field(default_factory=dict)
    places: dict[str, InFlightPlace] = field(default_factory=dict)  # slot_id -> InFlightPlace
    reserved_spots: dict[tuple[str, int], str] = field(default_factory=dict)  # (zone, idx) -> arm

    def __init__(
        self,
        bp: Blueprint,
        scene: Scene,
        reach: dict[str, ReachMap],
        cell_cfg: CellConfig,
        report: ValidationReport | None = None,
        precompleted: dict[str, str] | None = None,
        initial_staged: dict[str, StagedBrick] | None = None,
    ) -> None:
        self.bp = bp
        self.scene = scene
        self.cell_cfg = cell_cfg
        locked = frozenset((precompleted or {}).keys())
        rep = report or validate_blueprint(bp, locked_ids=locked)
        if not rep.ok:
            raise ValueError(f"cannot assemble invalid blueprint: {rep.errors}")
        self.build_order = list(rep.build_order)
        self.slot_map = {s.id: s for s in bp.slots}
        self.slot_key = {s.id: (s.color, s.size) for s in bp.slots}
        self.order_rank = {sid: idx for idx, sid in enumerate(self.build_order)}
        self.completed = dict(precompleted or {})
        self.staged = dict(initial_staged or {})
        self.catches = {}
        self.places = {}
        self.reserved_spots = {}

        # Compute full dependency DAG: support deps + inside-out same-layer jaw-clearance deps.
        self.slot_deps = {s.id: set(rep.deps.get(s.id, ())) for s in bp.slots}
        by_layer: dict[int, list[BrickSlot]] = {}
        for s in bp.slots:
            by_layer.setdefault(s.k, []).append(s)
        for layer_slots in by_layer.values():
            for a in layer_slots:
                ca = a.covered_cells()
                for b in layer_slots:
                    if a.id == b.id:
                        continue
                    if self.order_rank[a.id] >= self.order_rank[b.id]:
                        continue
                    # If b sits immediately beside a along a's jaw-closing axis, require a before b
                    # so b never boxes in a's jaws.
                    cb = b.covered_cells()
                    if a.orient == "x":
                        # jaws close along j (y)
                        jaw_touch = any((i, j + dj) in cb for i, j in ca for dj in (-1, 1))
                    else:
                        # jaws close along i (x)
                        jaw_touch = any((i + di, j) in cb for i, j in ca for di in (-1, 1))
                    if jaw_touch:
                        self.slot_deps[b.id].add(a.id)

        # Compute per-slot arm reachability using the scene's ReachMaps.
        plate_pos = (cell_cfg.plate_xy[0], cell_cfg.plate_xy[1], bricks.PLATE_HALF_THICK)
        self.slot_arms = {}
        self.slot_sides = {}
        self.slot_pref_side = {}
        for s in bp.slots:
            p, _ = bricks.slot_world_pose(plate_pos, cell_cfg.plate_studs, s.studs, s.at)
            z_lo, z_hi = float(p[2]) + 0.004, float(p[2]) + 0.036
            scored: list[tuple[float, str]] = []
            for arm_name, rm in reach.items():
                m = min(rm.margin(p[:2], z_lo), rm.margin(p[:2], z_hi))
                if m >= SLOT_REACH_MARGIN:
                    scored.append((m, arm_name))
            scored.sort(key=lambda item: (-round(item[0] / 0.002), item[1]))
            self.slot_arms[s.id] = [a for _, a in scored]
            sides: set[str] = set()
            for a in self.slot_arms[s.id]:
                sides.add("L" if a in ("A", "C") else "R")
            self.slot_sides[s.id] = sides
            best_arm = self.slot_arms[s.id][0] if self.slot_arms[s.id] else "C"
            self.slot_pref_side[s.id] = self.arm_side(best_arm)

    # --- Queries --------------------------------------------------------------

    def is_done(self) -> bool:
        return len(self.completed) == len(self.bp.slots)

    def arm_side(self, arm: str) -> str:
        return "L" if arm in ("A", "C") else "R"

    def ready_slots(self, arm: str | None = None) -> list[BrickSlot]:
        """Uncompleted, unassigned slots whose dependencies are all physically snapped."""
        out: list[BrickSlot] = []
        for sid in self.build_order:
            if sid in self.completed or sid in self.places:
                continue
            if not self.slot_deps[sid].issubset(self.completed.keys()):
                continue
            if arm is not None and arm not in self.slot_arms[sid]:
                continue
            out.append(self.slot_map[sid])
        # Prioritize slots on this arm's preferred side, lower layers first, then build order.
        if arm is not None:
            side = self.arm_side(arm)
            out.sort(key=lambda s: (0 if self.slot_pref_side[s.id] == side else 1, s.k, self.order_rank[s.id]))
        else:
            out.sort(key=lambda s: (s.k, self.order_rank[s.id]))
        return out

    def _physically_occupied_spots(self, zone: str) -> set[int]:
        """Indices of spots in `zone` that physically have a brick sitting on the table nearby."""
        m, d = self.scene.model, self.scene.data
        spots = buffer_spots(self.cell_cfg, zone)
        occ: set[int] = set()
        for o in self.scene.cfg.objects:
            if o.studs == (0, 0):
                continue
            p = d.geom_xpos[m.geom(o.name).id]
            if float(p[2]) < -0.02 or float(p[2]) > 0.06:
                continue
            for idx, (sx, sy) in enumerate(spots):
                if abs(float(p[0]) - sx) < 0.042 and abs(float(p[1]) - sy) < 0.028:
                    occ.add(idx)
        return occ

    def free_buffer_spots(self, zone: str) -> list[int]:
        """All unoccupied, unreserved staging spot indices in `zone`."""
        logical_occ = {sb.spot_idx for sb in self.staged.values() if sb.zone == zone}
        phys_occ = self._physically_occupied_spots(zone)
        n_spots = len(buffer_spots(self.cell_cfg, zone))
        return [
            idx
            for idx in range(n_spots)
            if idx not in logical_occ and idx not in phys_occ and (zone, idx) not in self.reserved_spots
        ]

    def free_buffer_spot(self, zone: str) -> int | None:
        """Index of an unoccupied, unreserved staging spot in `zone`, or None if full."""
        spots = self.free_buffer_spots(zone)
        return spots[0] if spots else None

    def available_staged(self, zone: str, key: tuple[str, str]) -> StagedBrick | None:
        for sb in self.staged.values():
            if sb.zone == zone and sb.key == key and sb.assigned_to is None:
                return sb
        return None

    def side_wants_key(self, arm: str, key: tuple[str, str]) -> bool:
        """Side-aware and load-balanced BOM demand for front arms A (L) and B (R).

        1. Never lets one side claim a brick that would starve the opposite side's
           exclusive slots (e.g. A lets far-right bricks roll to B).
        2. Balances shared slots across L and R by each slot's highest-margin side
           (`slot_pref_side`) so all 4 arms assemble concurrently without overloading buf_L.
           Downstream arm B can still act as fallback for any L-preferred brick that passed A!
        """
        side = self.arm_side(arm)
        unfilled = [
            s.id
            for s in self.bp.slots
            if self.slot_key[s.id] == key
            and s.id not in self.completed
            and s.id not in self.places
        ]
        if not unfilled:
            return False

        need_l_only = sum(1 for sid in unfilled if self.slot_sides[sid] == {"L"})
        need_r_only = sum(1 for sid in unfilled if self.slot_sides[sid] == {"R"})
        pref_l = sum(1 for sid in unfilled if self.slot_pref_side[sid] == "L")

        supply_l = sum(
            1 for sb in self.staged.values() if sb.key == key and sb.zone == "buf_L" and sb.assigned_to is None
        ) + sum(1 for c in self.catches.values() if c.key == key and c.side == "L")
        supply_r = sum(
            1 for sb in self.staged.values() if sb.key == key and sb.zone == "buf_R" and sb.assigned_to is None
        ) + sum(1 for c in self.catches.values() if c.key == key and c.side == "R")

        rem_total = len(unfilled) - supply_l - supply_r
        if rem_total <= 0:
            return False
        rem_l_only = max(0, need_l_only - supply_l)
        rem_r_only = max(0, need_r_only - supply_r)

        if side == "L":
            if rem_l_only > 0:
                return True
            if rem_total <= rem_r_only:
                return False
            # Let R-preferred bricks roll downstream to B/D unless buf_R is full.
            if supply_l >= pref_l and self.free_buffer_spot("buf_R") is not None:
                return False
            return True
        # Downstream B (R): takes R-only, R-preferred, OR any shared brick A skipped/missed!
        return rem_r_only > 0 or rem_total > rem_l_only

    def _is_urgent_for_side(self, side: str, key: tuple[str, str]) -> bool:
        """True if `key` is needed by a currently ready (or lowest uncompleted layer) slot on `side`."""
        back_arm = "C" if side == "L" else "D"
        front_arm = "A" if side == "L" else "B"
        ready_now = set(s.id for s in self.ready_slots(back_arm)) | set(
            s.id for s in self.ready_slots(front_arm)
        )
        if any(self.slot_key[sid] == key for sid in ready_now):
            return True
        pending_ks = [
            s.k
            for s in self.bp.slots
            if s.id not in self.completed and s.id not in self.places and side in self.slot_sides[s.id]
        ]
        if not pending_ks:
            return False
        min_k = min(pending_ks)
        return any(
            s.k == min_k
            and self.slot_key[s.id] == key
            and s.id not in self.completed
            and s.id not in self.places
            and side in self.slot_sides[s.id]
            for s in self.bp.slots
        )

    def can_accept_catch(self, arm: str, key: tuple[str, str]) -> bool:
        """True iff `arm` wants `key` AND has a direct ready slot or a deadlock-safe buffer spot.

        Always reserves the last free buffer spot on each side exclusively for urgent
        (ready or lowest-pending-layer) bricks so upper-layer prefetching can never
        deadlock a 6-12+ brick multi-layer assembly!
        """
        if not self.side_wants_key(arm, key):
            return False
        if any(self.slot_key[s.id] == key for s in self.ready_slots(arm)):
            return True
        zone = buffer_for_arm(arm)
        free_spots = self.free_buffer_spots(zone)
        if not free_spots:
            return False
        side = self.arm_side(arm)
        if len(free_spots) == 1 and not self._is_urgent_for_side(side, key):
            return False
        return True

    def best_ready_slot_for(self, arm: str, key: tuple[str, str]) -> BrickSlot | None:
        """Best ready slot of type `key` reachable by `arm` (preferring side-exclusive slots)."""
        cands = [s for s in self.ready_slots(arm) if self.slot_key[s.id] == key]
        if not cands:
            return None
        side = self.arm_side(arm)
        cands.sort(
            key=lambda s: (
                0 if self.slot_sides[s.id] == {side} else 1,
                s.k,
                self.order_rank[s.id],
            )
        )
        return cands[0]

    def summary(self) -> dict:
        return {
            "completed": len(self.completed),
            "total": len(self.bp.slots),
            "staged": len(self.staged),
            "in_flight_catches": len(self.catches),
            "in_flight_places": len(self.places),
        }
