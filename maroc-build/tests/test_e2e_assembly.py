"""End-to-end 4-arm concurrent conveyor-to-LEGO assembly tests."""

from __future__ import annotations

import math

from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.blueprint.validator import validate_blueprint
from maroc_build.cell.layout import BrickSpec, build_blueprint_cell, build_stream_cell
from maroc_build.config import CellConfig, ExecConfig
from maroc_build.scheduler.runner import AssemblyRunner
from maroc_build.sim import bricks
from maroc_build.sim.scene import build_scene


def _validated_blueprint(name: str, slots: list[BrickSlot]) -> Blueprint:
    bp = Blueprint(name=name, plate_studs=(8, 8), slots=tuple(slots))
    rep = validate_blueprint(bp)
    assert rep.ok, rep.errors
    return bp


def test_e2e_4arm_bridge_out_of_order_with_distractors():
    """4 arms concurrently assemble a 2-layer red/blue bridge from a conveyor stream where:
    - the upper blue 2x4 deck arrives FIRST (must be caught & staged until piers are done!),
    - green & yellow distractor bricks arrive in the middle (must be ignored!),
    - left and right piers arrive out of order and are built in parallel across both sides!
    """
    bp = _validated_blueprint(
        "bridge",
        [
            BrickSlot(id="p_left", size="2x2", color="blue", i=1, j=3, k=0, orient="x"),
            BrickSlot(id="p_right", size="2x2", color="blue", i=4, j=3, k=0, orient="x"),
            BrickSlot(id="deck", size="2x4", color="red", i=2, j=3, k=1, orient="x"),
        ],
    )
    cfg = CellConfig()
    # Deliberately out-of-order stream: top deck first, distractor, two piers, distractor, backups.
    stream = [
        BrickSpec(color="red", studs=(4, 2), yaw=math.radians(8.0)),      # deck (early -> buffer!)
        BrickSpec(color="green", studs=(2, 2), yaw=0.0),                  # distractor (ignore)
        BrickSpec(color="blue", studs=(2, 2), yaw=math.radians(-6.0)),    # pier 1
        BrickSpec(color="blue", studs=(2, 2), yaw=math.radians(5.0)),     # pier 2
        BrickSpec(color="yellow", studs=(4, 2), yaw=0.0),                 # distractor (ignore)
        BrickSpec(color="blue", studs=(2, 2), yaw=0.0),                   # backup pier
        BrickSpec(color="red", studs=(4, 2), yaw=0.0),                    # backup deck
    ]
    scene = build_scene(build_stream_cell(stream, cfg=cfg, spawn_interval=6.0, first_spawn_t=0.4))
    runner = AssemblyRunner(scene, bp, cell_cfg=cfg, exec_cfg=ExecConfig(max_time=140.0))
    res = runner.run()

    assert res.success, f"assembly failed: {res}"
    assert res.completed_slots == 3
    # Verify all 3 slots are physically seated on the baseplate AND deck is welded to both piers.
    for slot in bp.slots:
        obj = res.slot_objects[slot.id]
        assert bricks.seated(scene, obj, "plate", slot.at), f"{slot.id} ({obj}) not seated"
    assert bricks.connected(scene, res.slot_objects["deck"], res.slot_objects["p_left"])
    assert bricks.connected(scene, res.slot_objects["deck"], res.slot_objects["p_right"])
    # Verify distractors were NOT placed on the baseplate.
    for obj in scene.cfg.objects:
        if obj.color in ("green", "yellow"):
            assert not bricks.connected(scene, obj.name, "plate")


def test_e2e_4arm_staggered_wall_far_sides():
    """4 arms concurrently assemble a 2-layer staggered wall spanning both far-left and far-right
    sides of the 8x8 baseplate (exercises side-aware belt claiming: A lets far-right bricks pass to B)."""
    bp = _validated_blueprint(
        "staggered_wall",
        [
            BrickSlot(id="b1", size="2x4", color="red", i=0, j=3, k=0, orient="x"),
            BrickSlot(id="b2", size="2x4", color="blue", i=4, j=3, k=0, orient="x"),
            BrickSlot(id="b3", size="2x4", color="yellow", i=2, j=3, k=1, orient="x"),
        ],
    )
    cfg = CellConfig()
    scene = build_scene(
        build_blueprint_cell(
            bp,
            cfg=cfg,
            seed=7,
            distractors=2,
            backups_per_type=1,
            spawn_interval=6.5,
            max_yaw_deg=10.0,
        )
    )
    runner = AssemblyRunner(scene, bp, cell_cfg=cfg, exec_cfg=ExecConfig(max_time=160.0))
    res = runner.run()

    assert res.success, f"staggered wall failed: {res}"
    assert res.completed_slots == 3
    for slot in bp.slots:
        obj = res.slot_objects[slot.id]
        assert bricks.seated(scene, obj, "plate", slot.at)
    assert bricks.connected(scene, res.slot_objects["b3"], res.slot_objects["b1"])
    assert bricks.connected(scene, res.slot_objects["b3"], res.slot_objects["b2"])
