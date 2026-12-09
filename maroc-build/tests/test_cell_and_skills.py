"""Physics tests: cell reachability, yaw-aware belt catch, staging, stud snap."""

from __future__ import annotations

import math

import pytest

from maroc_build.cell.layout import BrickSpec, buffer_spots, build_empty_cell, build_stream_cell
from maroc_build.config import CellConfig
from maroc_build.coord.bus import MotionBus
from maroc_build.sim import bricks
from maroc_build.sim.reach import reach_maps_for_scene
from maroc_build.sim.scene import build_scene
from maroc_build.skills.belt_catch import belt_window, catch_from_belt
from maroc_build.skills.brick_place import place_on_studs
from maroc_build.skills.pick_place import pick, place_staging


def test_cell_reachability_and_home_clear():
    cfg = CellConfig()
    scene = build_scene(build_empty_cell(cfg))
    bus = MotionBus(scene)

    # All 4 arm homes must be collision-free.
    for arm_name, arm in scene.arms.items():
        assert bus.pose_clear(arm_name, arm.home_q), f"{arm_name} home collides"

    rm = reach_maps_for_scene(scene)
    # Every 2x2 slot across the 8x8 plate and 4 layers must be reachable by C or D with margin.
    plate_pos = (cfg.plate_xy[0], cfg.plate_xy[1], bricks.PLATE_HALF_THICK)
    for k in range(cfg.max_layers):
        for i in range(cfg.plate_studs[0] - 1):
            for j in range(cfg.plate_studs[1] - 1):
                p, _ = bricks.slot_world_pose(plate_pos, cfg.plate_studs, (2, 2), (i, j, k, 0))
                z_lo, z_hi = float(p[2]) + 0.004, float(p[2]) + 0.036
                best_cd = max(min(rm[a].margin(p[:2], z_lo), rm[a].margin(p[:2], z_hi)) for a in ("C", "D"))
                assert best_cd > 0.015, f"slot {(i, j, k)} low C/D margin {best_cd:.4f}"

    # All 4 staging spots on buf_L reachable by both A & C; on buf_R reachable by both B & D.
    for zname, pair in (("buf_L", ("A", "C")), ("buf_R", ("B", "D"))):
        for spot in buffer_spots(cfg, zname):
            for arm_name in pair:
                m = min(rm[arm_name].margin(spot, 0.014), rm[arm_name].margin(spot, 0.065))
                assert m > 0.008, f"{arm_name} cannot comfortably reach {zname} spot {spot}: {m:.4f}"

    # Front arms A & B have overlapping belt catch stretches.
    w_a = belt_window(scene, rm["A"])
    w_b = belt_window(scene, rm["B"])
    assert w_a is not None and w_b is not None
    assert w_a[1] > w_b[0], f"belt windows should overlap: A={w_a}, B={w_b}"


@pytest.mark.parametrize(
    "studs,yaw_deg",
    [
        ((2, 2), 0.0),
        ((4, 2), 0.0),
        ((4, 2), 15.0),
        ((4, 2), 90.0),
    ],
)
def test_yaw_aware_moving_belt_catch(studs, yaw_deg):
    """Front arm A catches moving 2x2 and 2x4 Duplo bricks (aligned and rotated 90 deg)."""
    cfg = CellConfig()
    spec = BrickSpec(color="red", studs=studs, yaw=math.radians(yaw_deg), dy=0.0)
    scene = build_scene(build_stream_cell([spec], cfg=cfg, first_spawn_t=0.2))
    bus = MotionBus(scene)

    # Let the brick spawn and approach A's catch zone.
    obj_name = scene.cfg.objects[0].name
    for _ in range(round(6.0 / bus.dt)):
        bus.tick()
        if bus.preds.obj_pos(obj_name)[0] >= -0.45:
            break

    ctx = bus.make_context("A", task_id=f"catch:{obj_name}")
    out = bus.run_single("A", catch_from_belt(ctx, obj_name, x_intercept=-0.20), max_s=22.0)
    assert out.ok, f"catch failed for studs={studs} yaw={yaw_deg}: {out}"
    assert bus.preds.holding("A", obj_name)


def test_belt_to_buffer_to_plate_bridge():
    """End-to-end physics chain: catch from belt -> stage on buf_L -> C picks & snaps 2-layer bridge."""
    cfg = CellConfig()
    # Two static pillars already staged on buf_L/buf_R, plus one 2x4 bridge beam arriving on the belt.
    spot_l0 = buffer_spots(cfg, "buf_L")[0]
    spot_l1 = buffer_spots(cfg, "buf_L")[1]
    spot_r0 = buffer_spots(cfg, "buf_R")[0]
    static_objs = [
        bricks.brick("p_left", (2, 2), spot_l0, yaw=0.0, color="red"),
        bricks.brick("p_right", (2, 2), spot_r0, yaw=0.0, color="red"),
    ]
    beam_spec = BrickSpec(color="blue", studs=(4, 2), yaw=0.0, dy=0.0)
    scene = build_scene(
        build_stream_cell([beam_spec], cfg=cfg, first_spawn_t=0.2, static_bricks=static_objs)
    )
    bus = MotionBus(scene)
    beam_name = next(o.name for o in scene.cfg.objects if o.name.startswith("b0_"))

    # 1. C snaps p_left 2x2 at (1, 3, 0, 0) [i=1..2] and D snaps p_right 2x2 at (4, 3, 0, 0) [i=4..5],
    # leaving a 1-stud gap at i=3 for the 2x4 beam at (2, 3, 1, 0) [i=2..5] to bridge both pillars.
    out = bus.run_single("C", pick(bus.make_context("C"), "p_left"), max_s=15.0)
    assert out.ok, out
    out = bus.run_single("C", place_on_studs(bus.make_context("C"), "p_left", "plate", (1, 3, 0, 0)), max_s=20.0)
    assert out.ok, out

    out = bus.run_single("D", pick(bus.make_context("D"), "p_right"), max_s=15.0)
    assert out.ok, out
    out = bus.run_single("D", place_on_studs(bus.make_context("D"), "p_right", "plate", (4, 3, 0, 0)), max_s=20.0)
    assert out.ok, out

    # 2. Front arm A catches the moving 2x4 beam from the belt and places it onto buf_L spot 1.
    # Let's check where the beam is right now and intercept slightly downstream of its current x.
    p_beam = bus.preds.obj_pos(beam_name)
    x_hit = max(-0.22, min(0.02, float(p_beam[0]) + cfg.belt_speed * 4.0))
    out = bus.run_single("A", catch_from_belt(bus.make_context("A"), beam_name, x_hit), max_s=25.0)
    assert out.ok, f"A failed to catch beam (p={p_beam}, x_hit={x_hit}): {out}"
    out = bus.run_single("A", place_staging(bus.make_context("A"), beam_name, "buf_L", spot_l1, target_yaw=0.0), max_s=20.0)
    assert out.ok, f"A failed to stage beam: {out}"

    # 3. Back arm C picks the staged 2x4 beam from buf_L and snaps it across both pillars at k=1!
    out = bus.run_single("C", pick(bus.make_context("C"), beam_name), max_s=15.0)
    assert out.ok, f"C failed to pick beam from buf_L: {out}"
    out = bus.run_single("C", place_on_studs(bus.make_context("C"), beam_name, "plate", (2, 3, 1, 0)), max_s=20.0)
    assert out.ok, f"C failed to snap bridge beam: {out}"

    assert bricks.seated(scene, "p_left", "plate", (1, 3, 0, 0))
    assert bricks.seated(scene, "p_right", "plate", (4, 3, 0, 0))
    assert bricks.seated(scene, beam_name, "plate", (2, 3, 1, 0))
    assert bricks.connected(scene, beam_name, "p_left")
    assert bricks.connected(scene, beam_name, "p_right")
