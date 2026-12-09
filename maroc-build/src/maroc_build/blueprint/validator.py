"""Fast deterministic blueprint validator: geometry, support, stability, jaw clearance, reach."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from maroc_build.blueprint.schema import ORIENTS, SIZES, Blueprint, BrickSlot
from maroc_build.sim.bricks import PALETTE, slot_world_pose
from maroc_build.sim.reach import ReachMap


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bom: dict[tuple[str, str], int] = field(default_factory=dict)
    deps: dict[str, list[str]] = field(default_factory=dict)
    build_order: list[str] = field(default_factory=list)
    layers: int = 0


def _jaw_blocked_sides(
    slot: BrickSlot,
    placed_cells: set[tuple[int, int]],
    axis: str,
) -> int:
    """How many sides (0, 1, or 2) along jaw-closing `axis` ('x' or 'y') touch
    an already-placed brick on the same layer."""
    nx, ny = slot.footprint
    if axis == "y":
        front = {(slot.i + dx, slot.j - 1) for dx in range(nx)}
        back = {(slot.i + dx, slot.j + ny) for dx in range(nx)}
        return int(bool(front & placed_cells)) + int(bool(back & placed_cells))
    left = {(slot.i - 1, slot.j + dy) for dy in range(ny)}
    right = {(slot.i + nx, slot.j + dy) for dy in range(ny)}
    return int(bool(left & placed_cells)) + int(bool(right & placed_cells))


def _min_jaw_interference(slot: BrickSlot, placed_cells: set[tuple[int, int]]) -> int:
    """Minimum number of jaw-closing sides blocked across valid grasp axes."""
    if slot.size == "2x2":
        return min(
            _jaw_blocked_sides(slot, placed_cells, "x"),
            _jaw_blocked_sides(slot, placed_cells, "y"),
        )
    # 2x4 jaws must close across the narrow side (perpendicular to orient).
    jaw_axis = "y" if slot.orient == "x" else "x"
    return _jaw_blocked_sides(slot, placed_cells, jaw_axis)


def _order_layer(
    layer_slots: list[BrickSlot],
    locked_ids: frozenset[str] = frozenset(),
) -> tuple[list[BrickSlot], list[str], list[str]]:
    """Order bricks on one layer inside-out to minimize gripper jaw interference with
    already-placed neighbours. Bricks in `locked_ids` are treated as already physically
    seated before any new bricks on the same layer are placed."""
    all_cells = {s.id: s.covered_cells() for s in layer_slots}
    # Count how many jaw-closing sides each brick touches across the whole layer so
    # interior bricks are placed first before outer bricks can sandwich them.
    total_jaw_neighbors: dict[str, int] = {}
    for s in layer_slots:
        other_cells = set().union(*(c for sid, c in all_cells.items() if sid != s.id))
        total_jaw_neighbors[s.id] = _min_jaw_interference(s, other_cells)

    locked = [s for s in layer_slots if s.id in locked_ids]
    remaining = [s for s in layer_slots if s.id not in locked_ids]
    ordered: list[BrickSlot] = list(locked)
    placed_cells: set[tuple[int, int]] = set().union(*(all_cells[s.id] for s in locked)) if locked else set()
    errors: list[str] = []
    warnings: list[str] = []

    while remaining:
        best = min(
            remaining,
            key=lambda s: (
                _min_jaw_interference(s, placed_cells),
                -total_jaw_neighbors[s.id],
                -s.j,
                s.i,
                s.id,
            ),
        )
        blocked = _min_jaw_interference(best, placed_cells)
        if blocked >= 2:
            errors.append(
                f"{best.id} at ({best.i},{best.j},k={best.k},orient={best.orient}) is sandwiched "
                "on both jaw-closing sides by already-placed bricks on the same layer; SO101 "
                "jaws cannot descend between them."
            )
        elif blocked == 1:
            warnings.append(
                f"{best.id} at ({best.i},{best.j},k={best.k}) has a same-layer neighbour on "
                "one jaw-closing side (tight clearance)."
            )
        ordered.append(best)
        placed_cells |= all_cells[best.id]
        remaining.remove(best)
    return ordered, errors, warnings


def validate_blueprint(
    bp: Blueprint,
    *,
    max_layers: int = 4,
    allowed_colors: tuple[str, ...] | None = None,
    max_bricks: int = 24,
    reach_maps: dict[str, ReachMap] | None = None,
    plate_pos: tuple[float, float, float] | None = None,
    locked_ids: frozenset[str] = frozenset(),
) -> ValidationReport:
    """Validate structural, physical, and assembly feasibility in <1 ms."""
    errors: list[str] = []
    warnings: list[str] = []
    colors = set(allowed_colors or PALETTE.keys())

    if not bp.slots:
        return ValidationReport(False, ["blueprint has no bricks"])
    if len(bp.slots) > max_bricks:
        errors.append(f"blueprint has {len(bp.slots)} bricks; maximum allowed is {max_bricks}")

    px, py = bp.plate_studs
    seen_ids: set[str] = set()
    valid_slots: list[BrickSlot] = []

    for s in bp.slots:
        if not s.id:
            errors.append("brick has empty id")
            continue
        if s.id in seen_ids:
            errors.append(f"duplicate brick id {s.id!r}")
            continue
        seen_ids.add(s.id)
        if s.size not in SIZES:
            errors.append(f"{s.id}: invalid size {s.size!r}; use one of {sorted(SIZES)}")
            continue
        if s.color not in colors:
            errors.append(f"{s.id}: invalid color {s.color!r}; use one of {sorted(colors)}")
            continue
        if s.orient not in ORIENTS:
            errors.append(f"{s.id}: invalid orient {s.orient!r}; use 'x' or 'y'")
            continue
        if s.k < 0 or s.k >= max_layers:
            errors.append(f"{s.id}: layer k={s.k} out of range 0..{max_layers - 1}")
            continue
        nx, ny = s.footprint
        if s.i < 0 or s.j < 0 or s.i + nx > px or s.j + ny > py:
            errors.append(
                f"{s.id} ({s.size}, orient={s.orient}) at ({s.i},{s.j},k={s.k}) occupies "
                f"x=[{s.i}..{s.i + nx - 1}], y=[{s.j}..{s.j + ny - 1}], outside {px}x{py} plate"
            )
            continue
        valid_slots.append(s)

    if errors:
        return ValidationReport(False, errors, warnings)

    # Check overlaps per layer.
    layer_occ: dict[int, dict[tuple[int, int], str]] = defaultdict(dict)
    by_layer: dict[int, list[BrickSlot]] = defaultdict(list)
    for s in valid_slots:
        by_layer[s.k].append(s)
        for c in s.covered_cells():
            if c in layer_occ[s.k]:
                errors.append(
                    f"layer {s.k} overlap at stud {c}: {layer_occ[s.k][c]} and {s.id}"
                )
            else:
                layer_occ[s.k][c] = s.id

    if errors:
        return ValidationReport(False, errors, warnings)

    # Support & static cantilever stability checks (layer by layer from k=1 upward).
    for k in sorted(by_layer):
        if k == 0:
            continue
        lower_occ = layer_occ.get(k - 1, {})
        for s in by_layer[k]:
            mine = s.covered_cells()
            supported = mine & set(lower_occ.keys())
            if not supported:
                errors.append(
                    f"{s.id} at ({s.i},{s.j},k={k}) floats in air: no brick directly below it "
                    f"on layer {k - 1}"
                )
                continue
            if len(supported) < 2:
                errors.append(
                    f"{s.id} at ({s.i},{s.j},k={k}) rests on only {len(supported)} stud(s); "
                    "needs at least 2 supported studs for stability"
                )
                continue
            sx_min = min(c[0] for c in supported)
            sx_max = max(c[0] for c in supported)
            sy_min = min(c[1] for c in supported)
            sy_max = max(c[1] for c in supported)
            nx, ny = s.footprint
            over_x = max(sx_min - s.i, (s.i + nx - 1) - sx_max, 0)
            over_y = max(sy_min - s.j, (s.j + ny - 1) - sy_max, 0)
            if over_x > 1 or over_y > 1:
                errors.append(
                    f"{s.id} at ({s.i},{s.j},k={k}) overhangs its support by "
                    f"(dx={over_x}, dy={over_y}) studs (max 1 stud overhang allowed)"
                )

    # Layer-by-layer build order and SO101 jaw clearance.
    build_order: list[str] = []
    for k in sorted(by_layer):
        ordered, jaw_errs, jaw_warns = _order_layer(by_layer[k], locked_ids=locked_ids)
        errors.extend(jaw_errs)
        warnings.extend(jaw_warns)
        build_order.extend(s.id for s in ordered)

    # Optional 4-arm joint reachability check at hover height.
    if reach_maps is not None and plate_pos is not None:
        for s in valid_slots:
            pos, _ = slot_world_pose(plate_pos, bp.plate_studs, s.studs, s.at)
            hover_z = float(pos[2]) + 0.025
            if not any(rm.reachable(pos[:2], z=hover_z) for rm in reach_maps.values()):
                errors.append(
                    f"{s.id} at ({s.i},{s.j},k={s.k}) -> world "
                    f"({pos[0]:.3f},{pos[1]:.3f},{hover_z:.3f}) is unreachable by all arms"
                )

    return ValidationReport(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        bom=bp.bom(),
        deps=bp.support_graph(),
        build_order=build_order,
        layers=max(by_layer) + 1 if by_layer else 0,
    )


_COLOR_CHAR = {
    "red": "R",
    "blue": "B",
    "green": "G",
    "yellow": "Y",
    "white": "W",
    "orange": "O",
    "purple": "P",
    "black": "K",
}


def render_ascii(bp: Blueprint) -> str:
    """Render each layer of a blueprint as an ASCII stud grid (back/top = high j)."""
    px, py = bp.plate_studs
    max_k = max((s.k for s in bp.slots), default=0)
    blocks: list[str] = []
    for k in range(max_k + 1):
        grid = [["." for _ in range(px)] for _ in range(py)]
        for s in bp.slots:
            if s.k != k:
                continue
            ch = _COLOR_CHAR.get(s.color, "?")
            for x, y in s.covered_cells():
                if 0 <= x < px and 0 <= y < py:
                    grid[y][x] = ch
        lines = [f"Layer k={k} (j={py - 1} back .. j=0 front):"]
        for y in range(py - 1, -1, -1):
            lines.append(f"  {y} | " + " ".join(grid[y]))
        lines.append("    + " + " ".join(str(x) for x in range(px)))
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
