"""Progressive Chinese & English benchmark suite for Stage-1 LEGO blueprint generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from maroc_build.blueprint.generator import GenerationResult, generate_blueprint
from maroc_build.blueprint.schema import Blueprint
from maroc_build.blueprint.validator import ValidationReport
from maroc_build.llm.base import LLMClient


@dataclass(frozen=True)
class BlueprintTask:
    id: str
    difficulty: str
    instruction: str
    check: Callable[[Blueprint, ValidationReport], list[str]]


def _has_span(bp: Blueprint, layer: int) -> bool:
    """True if at least one brick on `layer` rests on >= 2 distinct bricks below."""
    deps = bp.support_graph()
    return any(s.k == layer and len(deps.get(s.id, [])) >= 2 for s in bp.slots)


def _has_gap_under_span(bp: Blueprint, span_layer: int) -> bool:
    """True if a brick on `span_layer` bridges >= 2 lower bricks with at least one
    empty stud column/row between its supporting cells."""
    deps = bp.support_graph()
    lower_cells = set().union(*(s.covered_cells() for s in bp.slots if s.k == span_layer - 1))
    for s in bp.slots:
        if s.k == span_layer and len(deps.get(s.id, [])) >= 2:
            if s.covered_cells() - lower_cells:
                return True
    return False


def _check_tower3(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers != 3:
        errs.append(f"expected 3 layers, got {rep.layers}")
    if len(bp.slots) != 3:
        errs.append(f"expected 3 bricks, got {len(bp.slots)}")
    by_k = {s.k: s.color for s in bp.slots}
    if by_k != {0: "red", 1: "yellow", 2: "blue"}:
        errs.append(f"expected red->yellow->blue bottom-to-top, got {by_k}")
    return errs


def _check_bridge(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers < 2:
        errs.append(f"expected >= 2 layers, got {rep.layers}")
    k0 = [s for s in bp.slots if s.k == 0]
    k1 = [s for s in bp.slots if s.k == 1]
    if len(k0) < 2:
        errs.append(f"expected >= 2 piers on k=0, got {len(k0)}")
    if not _has_gap_under_span(bp, 1):
        errs.append("no bridge span with an open gap underneath on layer 1")
    if not any(s.color == "red" for s in k1):
        errs.append("expected a red deck brick on layer 1")
    if not any(s.color == "blue" for s in k0):
        errs.append("expected blue pier(s) on layer 0")
    return errs


def _check_staggered_wall(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers != 2:
        errs.append(f"expected 2 layers, got {rep.layers}")
    if not _has_span(bp, 1):
        errs.append("upper course has no brick straddling a joint between two lower bricks")
    if len(bp.slots) < 4:
        errs.append(f"expected >= 4 bricks for a two-course wall, got {len(bp.slots)}")
    return errs


def _check_arch(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers < 3:
        errs.append(f"expected >= 3 layers for an archway/gate, got {rep.layers}")
    if not _has_gap_under_span(bp, 2):
        errs.append("expected layer-2 lintel spanning an open doorway gap across two pillars")
    return errs


def _check_stairs(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers != 3:
        errs.append(f"expected 3-step staircase (3 layers), got {rep.layers}")
    areas = [sum(len(s.covered_cells()) for s in bp.slots if s.k == k) for k in range(3)]
    if not (areas[0] > areas[1] > areas[2] >= 4):
        errs.append(f"expected strictly decreasing stud area per layer, got {areas}")
    return errs


def _check_l_wall(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers < 2:
        errs.append(f"expected >= 2 layers, got {rep.layers}")
    xs = {c[0] for s in bp.slots if s.k == 0 for c in s.covered_cells()}
    ys = {c[1] for s in bp.slots if s.k == 0 for c in s.covered_cells()}
    if len(xs) < 4 or len(ys) < 4:
        errs.append(f"L-shape footprint too small: x-span={len(xs)}, y-span={len(ys)}")
    # An L-shape leaves at least one corner quadrant of its bounding box empty.
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    k0_cells = set().union(*(s.covered_cells() for s in bp.slots if s.k == 0))
    bbox_area = (x1 - x0 + 1) * (y1 - y0 + 1)
    if len(k0_cells) >= bbox_area:
        errs.append("layer 0 fills a full rectangle instead of an L-shape")
    return errs


def _check_twin_towers_skybridge(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers < 3:
        errs.append(f"expected >= 3 layers, got {rep.layers}")
    if not _has_gap_under_span(bp, 2):
        errs.append("expected a layer-2 skybridge spanning an open gap between twin towers")
    colors = {s.color for s in bp.slots}
    if not {"white", "orange"} <= colors:
        errs.append(f"expected white and orange bricks, got {colors}")
    return errs


def _check_pyramid(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers != 3:
        errs.append(f"expected 3-layer pyramid, got {rep.layers}")
    areas = [
        len(set().union(*(s.covered_cells() for s in bp.slots if s.k == k))) for k in range(3)
    ]
    if not (areas[0] > areas[1] > areas[2] >= 4):
        errs.append(f"expected strictly shrinking layer areas for pyramid, got {areas}")
    return errs


def _check_en_bridge(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers < 2:
        errs.append(f"expected >= 2 layers, got {rep.layers}")
    if not _has_gap_under_span(bp, 1):
        errs.append("no bridge span with an open gap underneath")
    k0_colors = {s.color for s in bp.slots if s.k == 0}
    k1_colors = {s.color for s in bp.slots if s.k == 1}
    if "green" not in k0_colors or "yellow" not in k1_colors:
        errs.append(f"expected green piers and yellow deck, got k0={k0_colors}, k1={k1_colors}")
    return errs


def _check_two_color_wall(bp: Blueprint, rep: ValidationReport) -> list[str]:
    errs = []
    if rep.layers != 3:
        errs.append(f"expected 3-layer wall, got {rep.layers}")
    if not (_has_span(bp, 1) or _has_span(bp, 2)):
        errs.append("wall has no interlocking joints across courses")
    k_colors = [{s.color for s in bp.slots if s.k == k} for k in range(3)]
    if k_colors[0] == k_colors[1] or k_colors[1] == k_colors[2]:
        errs.append(f"expected alternating layer colors, got {k_colors}")
    return errs


BENCHMARK_TASKS: tuple[BlueprintTask, ...] = (
    BlueprintTask(
        "zh_tower3",
        "easy",
        "在底板中间用三块 2x2 积木搭一座三层高的塔：最下面红色，中间黄色，最上面蓝色。",
        _check_tower3,
    ),
    BlueprintTask(
        "zh_bridge",
        "medium",
        "用两块蓝色 2x2 积木当桥墩（中间留出空隙），上面横跨一块红色 2x4 积木搭一座小桥。",
        _check_bridge,
    ),
    BlueprintTask(
        "zh_staggered_wall",
        "medium",
        "用 2x4 和 2x2 积木沿左右方向砌一面两层错缝墙，上层至少有一块积木跨在下层两块积木的接缝上。",
        _check_staggered_wall,
    ),
    BlueprintTask(
        "zh_arch_gate",
        "hard",
        "搭一座三层高的小拱门（大门）：左右两侧各用两层高的柱子，第三层用一根 2x4 横梁跨过中间的门洞。",
        _check_arch,
    ),
    BlueprintTask(
        "zh_stairs3",
        "hard",
        "从左到右搭一个三级阶梯：最左边 1 层高，中间 2 层高，最右边 3 层高，每一级都稳固叠放。",
        _check_stairs,
    ),
    BlueprintTask(
        "zh_l_corner",
        "hard",
        "搭一面两层高的 L 形转角矮墙（两面互相垂直的墙在拐角连在一起）。",
        _check_l_wall,
    ),
    BlueprintTask(
        "zh_skybridge",
        "hard",
        "用白色积木在左右两边各搭一座两层高的塔楼，再用一块橙色 2x4 积木在第三层把两座塔楼连成天桥。",
        _check_twin_towers_skybridge,
    ),
    BlueprintTask(
        "zh_pyramid3",
        "hard",
        "在底板中央搭一座三层金字塔，底层最大、中层收窄、顶层最小，上下居中稳固。",
        _check_pyramid,
    ),
    BlueprintTask(
        "en_bridge",
        "medium",
        "Build a two-layer bridge with two green 2x2 piers separated by a gap and a yellow 2x4 deck spanning across both piers.",
        _check_en_bridge,
    ),
    BlueprintTask(
        "zh_alt_wall3",
        "hard",
        "砌一面三层高的红白相间错缝墙（第 0 层红色、第 1 层白色、第 2 层红色），上下层要错开接缝咬合。",
        _check_two_color_wall,
    ),
)


@dataclass
class TaskEval:
    task_id: str
    difficulty: str
    valid: bool
    semantic_ok: bool
    semantic_errors: list[str]
    gen: GenerationResult


def run_benchmark(
    client: LLMClient,
    tasks: tuple[BlueprintTask, ...] = BENCHMARK_TASKS,
    *,
    plate_studs: tuple[int, int] = (8, 8),
    max_layers: int = 4,
    max_repairs: int = 3,
) -> list[TaskEval]:
    out: list[TaskEval] = []
    for task in tasks:
        gen = generate_blueprint(
            client,
            task.instruction,
            plate_studs=plate_studs,
            max_layers=max_layers,
            max_repairs=max_repairs,
        )
        if gen.ok and gen.blueprint is not None and gen.report is not None:
            sem_errs = task.check(gen.blueprint, gen.report)
            out.append(TaskEval(task.id, task.difficulty, True, not sem_errs, sem_errs, gen))
        else:
            out.append(TaskEval(task.id, task.difficulty, False, False, list(gen.errors), gen))
    return out
