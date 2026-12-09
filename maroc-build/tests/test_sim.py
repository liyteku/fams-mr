"""Unit and physics tests for the refactored L0 simulation & perception foundation."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from maroc_build.perception.belt_sensor import SimTruthBeltSensor
from maroc_build.perception.predicates import PredicateEngine
from maroc_build.sim.arm import TUCKED_HOME
from maroc_build.sim.bricks import SnapHook, baseplate, brick, connected, lattice_pose
from maroc_build.sim.collision import CollisionChecker
from maroc_build.sim.ik import IKSolver
from maroc_build.sim.reach import reach_maps_for_scene
from maroc_build.sim.rrt import rrt_connect
from maroc_build.sim.scene import ArmMount, Belt, Fixture, SceneConfig, Spawn, build_scene


def test_elevated_arm_reaches_four_duplo_layers():
    plate = baseplate("base", (8, 8), (0.0, 0.0))
    arm = ArmMount("A", (0.0, -0.24, 0.08), math.pi / 2, tuple(TUCKED_HOME))
    scene = build_scene(SceneConfig(arms=(arm,), fixtures=(plate,)))
    maps = reach_maps_for_scene(scene)
    rm = maps["A"]
    # With base elevated 8 cm, SO101 top-down reach must cover table height up to layer 3 hover (~12 cm).
    assert rm.reachable((0.0, 0.0), z=0.03)
    assert rm.reachable((0.0, 0.0), z=0.09)
    assert rm.reachable((0.0, 0.0), z=0.13)
    ik = IKSolver(scene.model, scene.arms["A"])
    res = ik.solve_top_down(np.array([0.0, 0.0, 0.11]), np.array([0.0, 1.0, 0.0]), scene.arms["A"].home_q)
    assert res.ok and res.pos_err < 1e-3


def test_collision_checker_and_rrt_work_without_rails():
    arms = (
        ArmMount("A", (-0.22, -0.22, 0.08), math.pi / 2, tuple(TUCKED_HOME)),
        ArmMount("B", (0.22, -0.22, 0.08), math.pi / 2, tuple(TUCKED_HOME)),
    )
    scene = build_scene(SceneConfig(arms=arms))
    checker = CollisionChecker(scene.checker_model, scene.arms)
    qa = scene.arms["A"].home_q
    qb = scene.arms["B"].home_q
    rep = checker.check_timed("A", np.vstack([qa, qa]), 0.5, 0.0, scene.data.qpos, {"B": ([qb], 0.0, 0.0)})
    assert rep.ok

    q_goal = qa.copy()
    q_goal[0] += 0.4
    path = rrt_connect(qa, q_goal, lambda q: True, scene.arms["A"].lo, scene.arms["A"].hi)
    assert path is not None and np.allclose(path[-1], q_goal)


def test_duplo_brick_snaps_onto_baseplate():
    plate = baseplate("base", (6, 6), (0.0, 0.0))
    b1 = brick("b1", (2, 2), (0.0, 0.0), color="blue")
    arm = ArmMount("A", (0.0, -0.30, 0.08), math.pi / 2, tuple(TUCKED_HOME))
    scene = build_scene(SceneConfig(arms=(arm,), objects=(b1,), fixtures=(plate,)))
    goal, yaw = lattice_pose(scene, "base", "b1", (2, 2, 0, 0))
    jnt = scene.model.joint("b1/free")
    qa = scene.model.jnt_qposadr[jnt.id]
    # Drop from 1 mm above seated pose so contact force engages SnapHook.
    scene.data.qpos[qa : qa + 3] = goal + np.array([0.0, 0.0, 0.001])
    scene.data.qpos[qa + 3 : qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    mujoco.mj_forward(scene.model, scene.data)
    # Apply gentle downward press force on b1 body until SnapHook latches.
    snap = SnapHook()
    bid = scene.model.body("b1").id
    for step in range(40):
        scene.data.xfrc_applied[bid, 2] = -2.5
        mujoco.mj_step(scene.model, scene.data)
        snap(scene, t=step * scene.model.opt.timestep)
        if connected(scene, "b1", "base"):
            break
    assert connected(scene, "b1", "base")


def test_belt_sensor_detects_bricks_on_conveyor():
    belt_fx = Fixture("belt", "box", (0.5, 0.05, 0.006), (0.0, -0.18, 0.006))
    b1 = brick("b1", (4, 2), (-0.2, -0.18, 0.012 + 0.0096 + 0.0005), yaw=0.25, color="red")
    b2 = brick("b2", (2, 2), (0.0, 0.20, 0.0096 + 0.0005), yaw=0.0, color="blue")
    arm = ArmMount("A", (0.0, -0.36, 0.08), math.pi / 2, tuple(TUCKED_HOME))
    belt = Belt("belt", -0.18, 0.012, -0.45, 0.45, 0.025, (Spawn("b1", 0.0),))
    scene = build_scene(SceneConfig(arms=(arm,), objects=(b1, b2), fixtures=(belt_fx,), belt=belt))
    preds = PredicateEngine(scene, {})
    sensor = SimTruthBeltSensor(scene, preds)
    seen = sensor.detect(0.0)
    assert len(seen) == 1
    assert seen[0].obj_id == "b1"
    assert seen[0].color == "red"
    assert seen[0].studs == (4, 2)
    assert abs(seen[0].yaw - 0.25) < 1e-3
