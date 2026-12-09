"""Fast unit tests for BOM-driven AssemblyState side-aware demand and jaw-clearance DAG."""

from __future__ import annotations

from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.blueprint.validator import validate_blueprint
from maroc_build.cell.layout import build_empty_cell
from maroc_build.config import CellConfig
from maroc_build.scheduler.assembly import AssemblyState, InFlightCatch
from maroc_build.sim.reach import reach_maps_for_scene
from maroc_build.sim.scene import build_scene


def test_side_aware_demand_routes_far_left_and_far_right():
    cfg = CellConfig()
    scene = build_scene(build_empty_cell(cfg))
    rm = reach_maps_for_scene(scene)

    # One far-left 2x2 at (0, 0) [only L], one far-right 2x2 at (6, 0) [only R], same color/size!
    bp = Blueprint(
        name="two_corners",
        plate_studs=(8, 8),
        slots=(
            BrickSlot(id="left_corner", size="2x2", color="red", i=0, j=0, k=0, orient="x"),
            BrickSlot(id="right_corner", size="2x2", color="red", i=6, j=0, k=0, orient="x"),
        ),
    )
    rep = validate_blueprint(bp)
    assert rep.ok, rep.errors

    st = AssemblyState(bp, scene, rm, cfg, report=rep)
    assert st.slot_sides["left_corner"] == {"L"}
    assert st.slot_sides["right_corner"] == {"R"}

    key = ("red", "2x2")
    # Initially both A (L) and B (R) need 1 red 2x2.
    assert st.side_wants_key("A", key) is True
    assert st.side_wants_key("B", key) is True

    # Once A catches 1 red 2x2, A MUST stop claiming so the 2nd red 2x2 passes down to B!
    st.catches["b0"] = InFlightCatch(obj_id="b0", key=key, arm="A", side="L")
    assert st.side_wants_key("A", key) is False
    assert st.side_wants_key("B", key) is True

    # Once B also catches 1 red 2x2, neither side wants more.
    st.catches["b1"] = InFlightCatch(obj_id="b1", key=key, arm="B", side="R")
    assert st.side_wants_key("A", key) is False
    assert st.side_wants_key("B", key) is False
    # Distractor colors are never wanted.
    assert st.side_wants_key("A", ("green", "2x2")) is False


def test_inside_out_jaw_clearance_dependencies():
    cfg = CellConfig()
    scene = build_scene(build_empty_cell(cfg))
    rm = reach_maps_for_scene(scene)

    # Three flush 2x4 bricks stacked front-to-back along y (orient="x", jaws close along y).
    # Validator puts the middle brick first so outer bricks never sandwich its jaws.
    bp = Blueprint(
        name="three_flush_rows",
        plate_studs=(8, 8),
        slots=(
            BrickSlot(id="front", size="2x4", color="red", i=2, j=1, k=0, orient="x"),
            BrickSlot(id="mid", size="2x4", color="blue", i=2, j=3, k=0, orient="x"),
            BrickSlot(id="back", size="2x4", color="green", i=2, j=5, k=0, orient="x"),
        ),
    )
    rep = validate_blueprint(bp)
    assert rep.ok, rep.errors
    assert rep.build_order[0] == "mid"

    st = AssemblyState(bp, scene, rm, cfg, report=rep)
    # Only "mid" should be ready first; "front" and "back" depend on "mid".
    ready_ids = {s.id for s in st.ready_slots()}
    assert ready_ids == {"mid"}
    st.completed["mid"] = "obj_mid"
    ready_after = {s.id for s in st.ready_slots()}
    assert ready_after == {"front", "back"}
