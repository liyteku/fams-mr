"""twist2: a cap screwed onto a light bottle comes free after
its turns (half a turn since 2026-11-13), and the oracle's plan
(one arm holds, the other unscrews) does the task. The bottle stands in a
holder since 2026-11-14: it turns but stays put, and two
hands can unscrew the cap together (COUNTER_TWIST)."""

import math

import mujoco

from maroc.eval.episode import run_episode
from maroc.eval.hooks import ThreadHook
from maroc.eval.layouts import twist2_layout
from maroc.sim.scene import build_scene


class _Coord:
    """Just enough of a Coordinator for ThreadHook."""

    def __init__(self, scene):
        self.scene, self.t = scene, 0.0
        self.trace = type("T", (), {"event": staticmethod(lambda *a, **k: None)})()


def test_the_cap_comes_free_after_its_turns_and_then_counts_as_apart():
    from maroc.perception.predicates import PredicateEngine
    from maroc.sim.reach import reach_maps_for_scene
    scene = build_scene(twist2_layout(1))
    m, d = scene.model, scene.data
    preds = PredicateEngine(scene, reach_maps_for_scene(scene))
    weld = m.equality("bottle/thread").id
    qa = m.jnt_qposadr[m.joint("bottle/thread").id]
    hook = ThreadHook()
    turns = scene.cfg.threads[0].turns
    assert turns == 0.5                                     # an ordinary cap's thread
    d.qpos[qa] = 2 * math.pi * 0.96 * turns
    hook(_Coord(scene))
    assert d.eq_active[weld] and not hook.released          # not quite yet
    d.qpos[qa] = 2 * math.pi * 1.04 * turns
    hook(_Coord(scene))
    assert not d.eq_active[weld] and "cap" in hook.released
    assert not preds.apart("cap", "bottle")                 # free, but still on the bottle
    cap = m.jnt_qposadr[m.joint("cap/free").id]
    d.qpos[cap + 2] += 0.05                                  # lifted off
    mujoco.mj_forward(m, d)
    assert preds.apart("cap", "bottle") and preds.upright("bottle")


def test_twist2_oracle_seed_1():
    r = run_episode("twist2", 1, planner="oracle", concurrent=True)
    assert r["success"], r["failures"]


def test_the_holder_leaves_the_twister_room(monkeypatch):
    """on seed 6, gripping the handle in its middle leaves
    A little room to turn the cap. With the bottle free on the table and the
    cap's weld soft (as it once was) A found no grip at all. Now the
    cap comes off either way, but B rehearsing A's strokes for each grip it
    could take, and gripping further out, takes half the time (50.9 s ->
    20.1 s, two hands)."""
    import maroc.agents.arm_agent as aa
    monkeypatch.setattr(aa, "HOLD_FOR_PARTNER", False)
    middle = run_episode("twist2", 6, planner="oracle", concurrent=True)
    monkeypatch.setattr(aa, "HOLD_FOR_PARTNER", True)
    room = run_episode("twist2", 6, planner="oracle", concurrent=True)
    assert middle["success"] and room["success"]
    assert room["sim_time"] < middle["sim_time"] - 10.0


def _bottle_axis(out_dir, seed):
    """How far the bottle's axis moved (m) and how far it tipped (degrees),
    over an episode recorded in out_dir."""
    import numpy as np

    scene = build_scene(twist2_layout(seed))
    m, d = scene.model, scene.data
    th = scene.cfg.threads[0]
    qpos = np.load(out_dir / "frames.npz")["qpos"]
    b = m.body("bottle").id
    pts, tips = [], []
    for q in qpos[::5]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[b].reshape(3, 3)
        pts.append(d.xpos[b] + R @ np.array([th.seat[0], th.seat[1], 0.0]))
        tips.append(math.degrees(math.acos(min(1.0, float(R[2, 2])))))
    pts = np.array(pts)
    return float(np.max(np.linalg.norm(pts[:, :2] - pts[0, :2], axis=1))), max(tips)


def test_the_bottle_in_its_holder_turns_but_stays_put(tmp_path):
    # Free on the table it moved 4-5 mm and tipped 3.5 degrees while held
    # by its handle (24 mm and 17 degrees when turned to and fro).
    r = run_episode("twist2", 0, planner="oracle", concurrent=True, out_dir=tmp_path)
    assert r["success"], r["failures"]
    moved, tipped = _bottle_axis(tmp_path, 0)
    assert moved < 0.002 and tipped < 3.0


def test_two_hands_unscrew_the_cap_in_fewer_strokes(monkeypatch, tmp_path):
    # COUNTER_TWIST: on each stroke the holder turns the
    # bottle the other way by its handle, and back once the twister's jaws
    # are off the cap; the twister closes again once it is back. Seed 0:
    # 5 strokes, 22.3 s -> 3 strokes, 18.8 s (with the stiff weld).
    import json

    import maroc.skills.library as L

    def strokes(out_dir):
        ev = [json.loads(line) for line in (out_dir / "events.jsonl").open()]
        return (sum(1 for e in ev if e["type"] == "progress" and e["arm"] == "A"
                    and e["phase"] == "grasped"),
                [e["degrees"] for e in ev if e["type"] == "counter_arc"])

    monkeypatch.setattr(L, "COUNTER_TWIST", False)
    one = run_episode("twist2", 0, planner="oracle", concurrent=True, out_dir=tmp_path / "one")
    monkeypatch.setattr(L, "COUNTER_TWIST", True)
    two = run_episode("twist2", 0, planner="oracle", concurrent=True, out_dir=tmp_path / "two")
    assert one["success"] and two["success"], two["failures"]
    assert two["sim_time"] < one["sim_time"] - 2.0
    (n1, arcs1), (n2, arcs2) = strokes(tmp_path / "one"), strokes(tmp_path / "two")
    assert not arcs1 and n2 < n1 and sum(arcs2) >= 45.0
