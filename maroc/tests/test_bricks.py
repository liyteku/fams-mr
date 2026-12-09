"""Duplo bricks and their snapping (sim/bricks.py)."""

import math

import mujoco
import numpy as np
import pytest

from maroc.coord.taskgraph import TaskGraph, validate
from maroc.sim import bricks as B
from maroc.sim.scene import (ArmMount, SceneConfig, build_scene, config_from_dict,
                             config_to_dict)
from maroc.skills.library import SKILLS
from maroc.trace import Trace


class _Coord:
    """What SnapHook reads of a coordinator."""

    def __init__(self, scene):
        self.scene, self.t, self.trace = scene, 0.0, Trace()


def _scene():
    cfg = SceneConfig(arms=(ArmMount("A", (0.0, -0.3, 0.0), math.pi / 2),),
                      objects=(B.brick("long", (4, 2), (0.15, 0.0)),
                               B.brick("square", (2, 2), (0.15, 0.1))),
                      fixtures=(B.baseplate("base", (6, 6), (0.0, 0.0)),))
    return build_scene(cfg)


def _put(scene, name, p, yaw):
    m, d = scene.model, scene.data
    j = m.joint(f"{name}/free")
    qa, va = m.jnt_qposadr[j.id], m.jnt_dofadr[j.id]
    d.qpos[qa:qa + 3] = p
    d.qpos[qa + 3:qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)


def _run(scene, coord, hook, seconds, push=None, on=None):
    m, d = scene.model, scene.data
    for _ in range(round(seconds / 0.02)):
        if push is not None:
            d.xfrc_applied[m.body(on).id, :3] = push
        hook(coord)
        for _ in range(4):
            mujoco.mj_step(m, d)
        coord.t += 0.02
    d.xfrc_applied[:] = 0.0


def _snapped(scene, coord, hook, name, support, at, off=(0.0, 0.0), turn=0.0):
    p, yaw = B.lattice_pose(scene, support, name, at)
    _put(scene, name, p + [off[0], off[1], 0.0005], yaw + turn)
    _run(scene, coord, hook, 0.3)
    _run(scene, coord, hook, 0.2, push=[0.0, 0.0, -3.0], on=name)
    _run(scene, coord, hook, 0.3)


def test_bricks_are_built_with_their_studs_and_latches():
    with pytest.raises(ValueError):
        B.brick("wrong", (2, 4), (0.0, 0.0))
    scene = _scene()
    m = scene.model
    names = sorted(m.equality(i).name for i in range(m.neq))
    assert names == ["latch:base:long", "latch:base:square", "latch:long:square"]
    assert not scene.data.eq_active.any()
    assert np.allclose(m.geom("long").size, [0.0315, 0.0155, 0.0096])
    assert m.body("square").mass[0] == pytest.approx(0.02)
    cfg = config_from_dict(config_to_dict(scene.cfg))
    assert cfg == scene.cfg and cfg.objects[0].studs == (4, 2) and cfg.fixtures[0].studs == (6, 6)


def test_a_brick_snaps_only_pressed_on_and_lined_up():
    scene = _scene()
    coord, hook = _Coord(scene), B.SnapHook()
    p, yaw = B.lattice_pose(scene, "base", "long", (1, 1, 0, 0))
    _put(scene, "long", p + [0.0025, -0.001, 0.0005], yaw + math.radians(3))
    _run(scene, coord, hook, 0.5)
    assert not B.connected(scene, "long", "base")          # resting on it is not enough
    _run(scene, coord, hook, 0.2, push=[0.0, 0.0, -3.0], on="long")
    assert B.connected(scene, "long", "base")
    _run(scene, coord, hook, 0.5)
    f = B.fit(scene, "long", "base")
    assert f.error_xy < 1e-4 and abs(f.error_yaw) < 1e-3 and f.studs == 8
    assert B.seated(scene, "long", "base", (1, 1, 0, 0))
    snap = next(e for e in coord.trace.events if e["type"] == "snapped")
    assert snap["obj"] == "long" and snap["onto"] == "base" and snap["studs"] == 8
    # 6 mm off the studs, pressed: no.
    q, _ = B.lattice_pose(scene, "long", "square", (0, 0, 0, 0))
    _put(scene, "square", q + [0.006, 0.0, 0.0005], 0.0)
    _run(scene, coord, hook, 0.3)
    _run(scene, coord, hook, 0.3, push=[0.0, 0.0, -3.0], on="square")
    assert not B.connected(scene, "square", "long")


def test_studs_hold_until_pulled_harder_than_they_hold():
    scene = _scene()
    coord, hook = _Coord(scene), B.SnapHook()
    _snapped(scene, coord, hook, "long", "base", (1, 1, 0, 0))
    _snapped(scene, coord, hook, "square", "long", (1, 0, 0, 1), off=(-0.002, 0.002),
             turn=math.radians(-4))
    f = B.fit(scene, "square", "long")
    assert B.connected(scene, "square", "long") and f.studs == 4 and f.turns % 2 == 1
    assert f.hold()[0] == pytest.approx(4 * B.HOLD_PER_STUD)
    _run(scene, coord, hook, 0.5, push=[0.0, 0.0, 0.8 * f.hold()[0]], on="square")
    assert B.connected(scene, "square", "long")
    _run(scene, coord, hook, 0.3, push=[0.0, 0.0, 1.3 * f.hold()[0]], on="square")
    assert not B.connected(scene, "square", "long") and B.connected(scene, "long", "base")
    assert any(e["type"] == "unsnapped" and e["obj"] == "square" for e in coord.trace.events)


def test_a_dry_run_copies_what_is_snapped():
    from maroc.orchestrator.checks import clone_world_state

    scene = _scene()
    coord, hook = _Coord(scene), B.SnapHook()
    _snapped(scene, coord, hook, "long", "base", (2, 3, 0, 1))
    copy = clone_world_state(scene)
    assert B.connected(copy, "long", "base") and B.seated(copy, "long", "base", (2, 3, 0, 1))


def test_spots_on_the_lattice():
    scene = _scene()
    things = B.studded(scene.cfg)
    # A 4x2 turned a quarter on the plate's studs (1, 1): it covers 2 along x, 4 along y.
    off = B.lattice_offset(things["base"], (4, 2), (1, 1, 0, 1))
    assert np.allclose(off[:2], [(1 + 0.5 - 2.5) * B.STUD_PITCH, (1 + 1.5 - 2.5) * B.STUD_PITCH])
    assert off[2] == pytest.approx(things["base"].top + B.BRICK_HEIGHT / 2)
    assert B.cells((4, 2), (1, 1, 0, 1)) == {(1, 1), (2, 1), (1, 2), (2, 2), (1, 3), (2, 3),
                                             (1, 4), (2, 4)}
    spots = {"blue": (0, 2, 0, 0), "green": (4, 2, 0, 0), "red": (1, 2, 1, 0)}
    studs = {"blue": (2, 2), "green": (2, 2), "red": (4, 2)}
    assert B.resting_on(spots, studs) == {"blue": [], "green": [], "red": ["blue", "green"]}
    assert B.parse_spot("1_2_1_0") == (1, 2, 1, 0) and B.spot_name((1, 2, 1, 0)) == "1_2_1_0"
    with pytest.raises(ValueError):
        B.parse_spot("1_2_1")


def test_plans_putting_bricks_on_studs_are_checked():
    scene = _scene()

    def errors(at, obj="square", target="base", goal="at_studs(square,base,0_0_0_0)"):
        g = TaskGraph.from_dict({"goal": [goal], "nodes": [
            {"id": "p", "arm": "A", "skill": "pick", "args": {"obj": obj}},
            {"id": "q", "arm": "A", "skill": "place", "args": {"obj": obj, "target": target,
                                                               "at": at}}],
            "edges": [["p", "q"]]})
        return " | ".join(validate(g, scene, set(SKILLS)))

    assert errors([0, 0, 0, 0]) == ""
    assert "four integers" in errors([0, 0, 0])
    assert "r 0-3" in errors([0, 0, 0, 5])
    assert "its target is the baseplate (base)" in errors([0, 0, 0, 0], target="A")
    assert "i_j_k_r" in errors([0, 0, 0, 0], goal="at_studs(square,base,top)")


def test_other_cells_hints_do_not_name_the_brick_predicates():
    from maroc.eval.tasks import TASKS

    scene = build_scene(TASKS["handover"].layout(0))
    g = TaskGraph.from_dict({"goal": ["in_zone(red_bar,red_bar)"], "nodes": [], "edges": []})
    msg = " | ".join(validate(g, scene, set(SKILLS)))
    assert "predicates that take one" in msg and "connected" not in msg and "at_studs" not in msg
