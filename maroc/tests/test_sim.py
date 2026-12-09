import math

import mujoco
import numpy as np
import pytest

from maroc.eval.layouts import handover_layout
from maroc.perception.predicates import PredicateEngine
from maroc.sim.collision import CollisionChecker
from maroc.sim.ik import IKSolver, _rot_error, top_down_frame
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene, config_from_dict, config_to_dict


def test_scene_has_two_arms_and_no_initial_contacts(scene):
    assert set(scene.arms) == {"A", "B"}
    assert scene.model.nu == 12
    arm_geoms = scene.arms["A"].geom_ids | scene.arms["B"].geom_ids
    for g1, g2 in zip(scene.data.contact.geom1[: scene.data.ncon], scene.data.contact.geom2):
        assert not (g1 in arm_geoms and g2 in arm_geoms)


def test_config_roundtrip():
    cfg = handover_layout(3)
    assert config_from_dict(config_to_dict(cfg)) == cfg


def test_top_down_ik_reaches_target(scene):
    arm = scene.arms["A"]
    ik = IKSolver(scene.model, arm)
    target = np.array([-0.30, 0.15, 0.03])
    res = ik.solve_top_down(target, np.array([1.0, 0.0, 0.0]), arm.home_q)
    assert res.ok
    p, R = ik.fk(res.q)
    assert np.linalg.norm(p - target) < 2e-3
    assert R[2, 2] > 0.999  # gripper z axis vertical: fingers point down


def test_rotation_error_sees_180_degree_flips():
    # Regression: the cross-product error is zero for a 180° yaw flip, which
    # once let IK return a gripper turned the wrong way round.
    R = top_down_frame(np.array([1.0, 0.0, 0.0]))
    flipped = top_down_frame(np.array([-1.0, 0.0, 0.0]))
    assert np.linalg.norm(_rot_error(R, flipped)) > 1.5
    assert np.linalg.norm(_rot_error(R, R)) < 1e-9


def test_ik_respects_requested_jaw_direction(scene):
    arm = scene.arms["B"]
    ik = IKSolver(scene.model, arm)
    for closing in ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]):
        R_des = top_down_frame(np.array(closing))
        res = ik.solve(np.array([0.05, 0.15, 0.08]), R_des, arm.home_q)
        assert res.ok
        _, R = ik.fk(res.q)
        assert R[:, 0] @ R_des[:, 0] > 0.99


def test_checker_margin_is_one_centimetre(scene):
    # Regression: MuJoCo sums both geoms' margins, so each geom carries half.
    cm = scene.checker_model
    cd = mujoco.MjData(cm)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        for arm in scene.arms.values():
            cd.qpos[arm.qadr] = rng.uniform(arm.lo, arm.hi)
        mujoco.mj_kinematics(cm, cd)
        mujoco.mj_collision(cm, cd)
        if cd.ncon:
            worst = max(worst, float(cd.contact.dist[: cd.ncon].max()))
    assert worst <= 0.0100001


def test_collision_checker_flags_arm_overlap(scene):
    checker = CollisionChecker(scene.checker_model, scene.arms)
    a, b = scene.arms["A"], scene.arms["B"]
    # Both arms reaching for the same point in the middle of the table.
    ik_a, ik_b = IKSolver(scene.model, a), IKSolver(scene.model, b)
    pt = np.array([0.0, 0.15, 0.05])
    qa = ik_a.solve_top_down(pt, np.array([0.0, 1.0, 0.0]), a.home_q).q
    qb = ik_b.solve_top_down(pt, np.array([0.0, 1.0, 0.0]), b.home_q).q
    clash = checker.check_path("A", qa[None], scene.data.qpos, {"B": [qb]})
    assert not clash.ok
    clear = checker.check_path("A", a.home_q[None], scene.data.qpos, {"B": [b.home_q]})
    assert clear.ok


def test_held_object_moves_with_its_arm_in_prechecks(scene):
    # A holds the bar; B's path that is clear of A's arm but crosses where the
    # bar will be once A moves must be flagged as a bar collision.
    m, d = scene.model, scene.data
    a, b = scene.arms["A"], scene.arms["B"]
    checker = CollisionChecker(scene.checker_model, scene.arms)
    ik_a, ik_b = IKSolver(m, a), IKSolver(m, b)
    # Put A at a pose and the bar in its jaws (kinematically).
    qa = ik_a.solve_top_down(np.array([-0.10, 0.15, 0.06]), np.array([0.0, 1.0, 0.0]), a.home_q).q
    d.qpos[a.qadr] = qa
    mujoco.mj_forward(m, d)
    tcp, _ = a.tcp(d)
    bar_adr = m.jnt_qposadr[m.joint("red_bar/free").id]
    d.qpos[bar_adr:bar_adr + 3] = tcp + np.array([0.045, 0.0, 0.0])  # bar sticks out towards B
    d.qpos[bar_adr + 3:bar_adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    # A's reserved motion: move 6 cm towards +x, carrying the bar with it.
    qa2 = ik_a.solve_top_down(tcp + np.array([0.06, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), qa).q
    # B waits where the bar's free end will arrive, but not where it is now.
    end_later = tcp + np.array([0.06 + 0.045 + 0.07, 0.0, 0.0])
    # Jaws closing along -y put B's camera mount on the far side from A.
    qb = ik_b.solve(end_later + [0, 0, 0.01], top_down_frame(np.array([0.0, -1.0, 0.0])), b.home_q).q
    reserved = {"A": [qa, qa2]}
    blind = checker.check_path("B", qb[None], d.qpos, reserved)
    aware = checker.check_path("B", qb[None], d.qpos, reserved, held={"A": ["red_bar"]})
    assert blind.ok
    assert not aware.ok and any("red_bar" in p for pair in aware.pairs for p in pair)


def test_reach_map_ring_matches_so101_workspace(scene):
    maps = reach_maps_for_scene(scene)
    lo, hi = maps["A"].ring(0.012)
    assert 0.04 < lo < 0.10 and 0.25 < hi < 0.32
    assert maps["A"].ring(0.09)[1] < hi  # wrist-flex limit shrinks reach higher up
    assert maps["A"].card()["arm"] == "A"


@pytest.mark.parametrize("seed", range(30))
def test_layout_forces_collaboration(seed):
    scene = build_scene(handover_layout(seed))
    preds = PredicateEngine(scene, reach_maps_for_scene(scene))
    for expr in ("reachable(A,red_bar)", "not reachable(B,red_bar)", "reachable(B,plate)",
                 "not reachable(A,plate)", "reachable(A,H)", "reachable(B,H)"):
        assert preds.holds(expr), (seed, expr)


def test_layout_is_deterministic():
    assert handover_layout(7) == handover_layout(7)
    assert handover_layout(7) != handover_layout(8)
    assert math.isclose(handover_layout(7).objects[0].pos[2], 0.0121)
