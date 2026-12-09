"""conveyor4: the belt brings cubes on at their times and
carries them along at its speed; every colour has two arms that can sort
it; and the oracle's plan (a standing sort step per arm) does the task."""

import mujoco
import numpy as np

from maroc.eval.episode import run_episode
from maroc.eval.hooks import ConveyorHook
from maroc.eval.layouts import conveyor4_layout
from maroc.eval.tasks import conveyor_colours
from maroc.sim.scene import build_scene


class _Coord:
    """Just enough of a Coordinator for ConveyorHook."""

    def __init__(self, scene):
        from maroc.perception.predicates import PredicateEngine
        from maroc.sim.reach import reach_maps_for_scene
        self.scene, self.t = scene, 0.0
        self.preds = PredicateEngine(scene, reach_maps_for_scene(scene))
        self.trace = type("T", (), {"event": staticmethod(lambda *a, **k: None)})()


def test_the_belt_brings_cubes_on_at_their_time_and_carries_them_along():
    scene = build_scene(conveyor4_layout(0))
    m, d = scene.model, scene.data
    belt = scene.cfg.belt
    first = belt.spawns[0]
    coord, hook = _Coord(scene), ConveyorHook()
    substeps = round(0.02 / m.opt.timestep)
    seen = {}
    while coord.t < first.t + 4.0:
        hook(coord)
        mujoco.mj_step(m, d, substeps)
        coord.t += 0.02
        p = d.geom_xpos[m.geom(first.obj).id].copy()
        for t in (first.t + 1.0, first.t + 3.0):
            if abs(coord.t - t) < 0.011:
                seen[t] = p
    assert set(hook.spawned) == {first.obj}                 # the next one comes 5 s later
    a, b = seen[first.t + 1.0], seen[first.t + 3.0]
    assert abs((b[0] - a[0]) / 2.0 - belt.speed) < 0.002    # at the belt's speed
    assert abs(a[2] - (belt.top + 0.012)) < 0.003           # lying on it
    assert abs(b[1] - a[1]) < 0.002                         # straight along it


def test_every_colour_can_be_sorted_by_two_neighbouring_arms():
    for seed in range(3):
        colours = conveyor_colours(build_scene(conveyor4_layout(seed)))
        assert [len(colours[a]) for a in "ABCD"] == [1, 2, 2, 1]
        for colour in ("red", "green", "blue"):
            arms = [a for a in "ABCD" if colour in colours[a]]
            assert len(arms) == 2 and "ABCD".index(arms[1]) - "ABCD".index(arms[0]) == 1


def test_six_cubes_two_of_each_colour():
    for seed in range(3):
        labels = sorted(o.label.split()[0] for o in conveyor4_layout(seed).objects)
        assert labels == ["blue"] * 2 + ["green"] * 2 + ["red"] * 2


def test_conveyor4_oracle_seed_1():
    r = run_episode("conveyor4", 1, planner="oracle", concurrent=True)
    assert r["success"], r["failures"]
    assert np.isfinite(r["sim_time"])
