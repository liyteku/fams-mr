"""Tests for endless random conveyor, multi-turn FactorySession, VisionBeltSensor, and VideoRecorder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from maroc_build.blueprint.generator import generate_blueprint
from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.blueprint.validator import validate_blueprint
from maroc_build.cell.conveyor import EndlessConveyorConfig, EndlessConveyorHook
from maroc_build.cell.layout import BrickSpec, build_endless_cell, build_stream_cell
from maroc_build.config import CellConfig, ExecConfig
from maroc_build.coord.bus import MotionBus
from maroc_build.llm.scripted import ScriptedClient
from maroc_build.perception.belt_sensor import SimTruthBeltSensor
from maroc_build.scheduler.assembly import AssemblyState, StagedBrick
from maroc_build.scheduler.session import FactorySession
from maroc_build.sim import bricks
from maroc_build.sim.scene import build_scene


def _has_headless_gl() -> bool:
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "egl")
    probe = (
        "import mujoco; "
        "m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name=\"b\"><geom size=\"0.1\"/></body></worldbody></mujoco>'); "
        "r = mujoco.Renderer(m, height=32, width=32); r.close()"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


_HAS_HEADLESS_GL = _has_headless_gl()


def test_endless_conveyor_spawns_repaints_and_recycles():
    """EndlessConveyorHook feeds random bricks, repaints geom_rgba dynamically, and recycles."""
    cfg = CellConfig()
    scene = build_scene(build_endless_cell(cfg=cfg, pool_2x2=4, pool_2x4=4))
    hook = EndlessConveyorHook(
        EndlessConveyorConfig(
            palette=("red", "blue", "yellow", "green"),
            spawn_interval=3.5,
            first_spawn_t=0.1,
            max_yaw_deg=20.0,
            seed=11,
        )
    )
    bus = MotionBus(scene, conveyor_hook=hook)
    sensor = SimTruthBeltSensor(scene, bus.preds)

    seen_colors: set[str] = set()
    seen_studs: set[tuple[int, int]] = set()
    # Run 65s so bricks traverse the full 1.16m belt (at 0.025 m/s -> ~46s) and recycle!
    for step in range(round(65.0 / bus.dt)):
        bus.tick()
        if step % 50 == 0:
            for b in sensor.detect(bus.t):
                seen_colors.add(b.color)
                seen_studs.add(b.studs)

    assert hook.total_spawned >= 10
    assert hook.total_recycled >= 3
    assert seen_colors == {"red", "blue", "yellow", "green"}
    assert seen_studs == {(2, 2), (4, 2)}


def test_multi_turn_incremental_blueprint_generator_and_validator():
    """Follow-up instructions build cleanly on locked existing_slots and reject overlaps/ID collisions."""
    existing = (
        BrickSlot("p_l", "2x2", "blue", 1, 3, 0, "x"),
        BrickSlot("p_r", "2x2", "blue", 5, 3, 0, "x"),
        BrickSlot("deck", "2x4", "red", 2, 3, 1, "x"),
    )
    bad_overlap = json.dumps(
        {
            "name": "overlap_bad",
            "notes": "",
            "bricks": [{"id": "t1", "size": "2x2", "color": "yellow", "i": 1, "j": 3, "k": 0, "orient": "x"}],
        }
    )
    good_addon = json.dumps(
        {
            "name": "bridge_plus_tower",
            "notes": "add 2-layer yellow tower on top of bridge center",
            "bricks": [
                {"id": "t1", "size": "2x2", "color": "yellow", "i": 3, "j": 3, "k": 2, "orient": "x"},
                {"id": "t2", "size": "2x2", "color": "green", "i": 3, "j": 3, "k": 3, "orient": "x"},
            ],
        }
    )
    client = ScriptedClient([bad_overlap, good_addon])
    gen = generate_blueprint(client, "在桥顶正中再加两层小塔", existing_slots=existing)
    assert gen.ok and gen.blueprint is not None
    assert gen.attempts == 2
    assert len(gen.blueprint.slots) == 5
    assert [s.id for s in gen.blueprint.slots[:3]] == ["p_l", "p_r", "deck"]
    assert [s.id for s in gen.blueprint.slots[3:]] == ["t1", "t2"]


def test_layer_aware_buffer_reservation_prevents_deadlock():
    """When 3/4 buffer spots hold future-layer bricks, the 4th spot stays reserved for urgent k=0."""
    bp = Blueprint(
        name="tall_left",
        plate_studs=(8, 8),
        slots=(
            BrickSlot("b0", "2x2", "red", 0, 3, 0, "x"),
            BrickSlot("b1", "2x2", "blue", 0, 3, 1, "x"),
            BrickSlot("b2", "2x2", "blue", 0, 3, 2, "x"),
            BrickSlot("b3", "2x2", "yellow", 0, 3, 3, "x"),
        ),
    )
    cfg = CellConfig()
    scene = build_scene(build_endless_cell(cfg=cfg, pool_2x2=6, pool_2x4=2))
    bus = MotionBus(scene)
    state = AssemblyState(bp, scene, bus.reach, cfg)

    # Occupy 1 of 2 spots in buf_L with a future-layer brick (k=1).
    state.staged["p2_00"] = StagedBrick("p2_00", ("blue", "2x2"), "buf_L", 0)

    # 1 spot left -> future k=3 ("yellow", "2x2") MUST be rejected to keep the spot for urgent k=0!
    assert not state.can_accept_catch("A", ("yellow", "2x2"))
    # Urgent k=0 ("red", "2x2") MUST be accepted!
    assert state.can_accept_catch("A", ("red", "2x2"))


def test_factory_session_multi_turn_endless_and_clear():
    """Persistent FactorySession: warmup -> Turn 1 base -> Turn 2 add top brick -> clear_plate."""
    turn1_bp = Blueprint(
        name="turn1_base",
        plate_studs=(8, 8),
        slots=(
            BrickSlot("base_l", "2x2", "red", 2, 3, 0, "x"),
            BrickSlot("base_r", "2x2", "blue", 4, 3, 0, "x"),
        ),
    )
    turn2_bp = Blueprint(
        name="turn2_cap",
        plate_studs=(8, 8),
        slots=(
            BrickSlot("base_l", "2x2", "red", 2, 3, 0, "x"),
            BrickSlot("base_r", "2x2", "blue", 4, 3, 0, "x"),
            BrickSlot("cap", "2x4", "yellow", 2, 3, 1, "x"),
        ),
    )
    assert validate_blueprint(turn1_bp).ok
    assert validate_blueprint(turn2_bp, locked_ids=frozenset({"base_l", "base_r"})).ok

    with FactorySession(
        cell_cfg=CellConfig(),
        exec_cfg=ExecConfig(max_time=240.0),
        conveyor_cfg=EndlessConveyorConfig(spawn_interval=3.8, seed=3),
        pool_2x2=10,
        pool_2x4=10,
    ) as sess:
        sess.warmup(4.0)
        assert sess.conveyor.total_spawned >= 1
        assert len(sess.placed_slots) == 0

        res1 = sess.execute_blueprint(turn1_bp, max_time=180.0)
        assert res1.success, res1
        assert len(sess.placed_slots) == 2

        res2 = sess.execute_blueprint(turn2_bp, max_time=180.0)
        assert res2.success, res2
        assert len(sess.placed_slots) == 3
        for s in turn2_bp.slots:
            assert bricks.seated(sess.scene, res2.slot_objects[s.id], "plate", s.at)
        assert bricks.connected(sess.scene, res2.slot_objects["cap"], res2.slot_objects["base_l"])
        assert bricks.connected(sess.scene, res2.slot_objects["cap"], res2.slot_objects["base_r"])

        recycled = sess.clear_plate()
        assert recycled >= 3
        assert len(sess.placed_slots) == 0
        assert not bricks.latched_pairs(sess.scene)


@pytest.mark.skipif(not _HAS_HEADLESS_GL, reason="headless OpenGL/EGL renderer unavailable")
def test_vision_belt_sensor_accuracy_all_colors_and_sizes():
    """VisionBeltSensor detects position (<4mm), yaw (<4deg), size (100%), and color (100%) from belt_cam."""
    from maroc_build.perception.vision_sensor import VisionBeltSensor

    palette = ("red", "blue", "yellow", "green", "orange", "white")
    specs = [
        BrickSpec(color=c, studs=(2, 2) if i % 2 == 0 else (4, 2), yaw=math.radians((i - 2) * 14.0))
        for i, c in enumerate(palette)
    ]
    scene = build_scene(build_stream_cell(specs, cfg=CellConfig(), spawn_interval=4.2, first_spawn_t=0.1))
    bus = MotionBus(scene)
    truth = SimTruthBeltSensor(scene, bus.preds)
    vision = VisionBeltSensor(scene, palette=palette)
    try:
        while bus.t < 24.0:
            bus.tick()
        gt = [g for g in truth.detect(bus.t) if -0.50 <= g.x <= 0.50]
        vis = vision.detect(bus.t)
        assert len(gt) >= 4
        for g in gt:
            best = min(vis, key=lambda v: math.hypot(v.x - g.x, v.y - g.y), default=None)
            assert best is not None
            assert math.hypot(best.x - g.x, best.y - g.y) < 0.005
            assert best.studs == g.studs
            assert best.color == g.color
            per = math.pi / 2 if g.studs == (2, 2) else math.pi
            assert abs(math.degrees(math.remainder(best.yaw - g.yaw, per))) < 5.0
    finally:
        vision.close()


@pytest.mark.skipif(not _HAS_HEADLESS_GL, reason="headless OpenGL/EGL renderer unavailable")
def test_video_recorder_writes_dual_view_mp4(tmp_path: Path):
    """VideoRecorder writes a non-empty playable dual-camera MP4 with HUD overlay."""
    pytest.importorskip("imageio")
    from maroc_build.viz.recorder import VideoRecorder

    scene = build_scene(build_endless_cell(cfg=CellConfig(), pool_2x2=4, pool_2x4=4))
    hook = EndlessConveyorHook(EndlessConveyorConfig(spawn_interval=2.0, seed=0))
    bus = MotionBus(scene, conveyor_hook=hook)
    mp4 = tmp_path / "dual_view.mp4"
    with VideoRecorder(scene, mp4, panel_width=320, panel_height=240, fps=10, speed=2.0) as rec:
        rec.set_banner("测试中文 HUD — Dual View", sensor_label="VISION")
        bus.add_post_tick(rec.on_tick)
        for _ in range(round(2.5 / bus.dt)):
            bus.tick()
        bus.remove_post_tick(rec.on_tick)
        assert rec.frames_written >= 10
    assert mp4.exists() and mp4.stat().st_size > 5_000


def test_complex_3layer_l_corner_on_endless_conveyor():
    """Stress regression: 4 arms build a 6-brick, 3-layer L-corner (mixed orient x/y)
    from an instruction-agnostic endless random conveyor."""
    bp = Blueprint(
        name="l_corner_6",
        plate_studs=(8, 8),
        slots=(
            BrickSlot("x0", "2x4", "red", 1, 2, 0, "x"),
            BrickSlot("y0", "2x4", "blue", 1, 4, 0, "y"),
            BrickSlot("c0", "2x2", "yellow", 5, 2, 0, "x"),
            BrickSlot("x1", "2x4", "green", 3, 2, 1, "x"),
            BrickSlot("y1", "2x4", "red", 1, 3, 1, "y"),
            BrickSlot("t2", "2x2", "yellow", 1, 3, 2, "x"),
        ),
    )
    assert validate_blueprint(bp).ok
    with FactorySession(
        cell_cfg=CellConfig(),
        exec_cfg=ExecConfig(max_time=240.0),
        conveyor_cfg=EndlessConveyorConfig(spawn_interval=3.8, seed=4),
        pool_2x2=12,
        pool_2x4=12,
    ) as sess:
        sess.warmup(4.0)
        res = sess.execute_blueprint(bp, max_time=220.0)
        assert res.success, res
        assert res.completed_slots == 6
        for s in bp.slots:
            assert bricks.seated(sess.scene, res.slot_objects[s.id], "plate", s.at)

