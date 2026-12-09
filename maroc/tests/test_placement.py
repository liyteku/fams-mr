"""The placement search (maroc.eval.placement): layout
families that reproduce the tasks' own layouts, reach screening, and runs."""

import math

import pytest

from maroc.eval import layouts as L
from maroc.eval import placement as P
from maroc.eval.episode import run_episode
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene


def test_the_families_give_the_tasks_own_layouts_by_default():
    assert L.u_arms() is L.ARMS3
    for task, layout in (("relay3", L.relay3_layout), ("stack3", L.stack3_layout),
                         ("swap3", L.swap3_layout)):
        fam = P.FAMILIES[task]
        own = fam.make(**dict(fam.params))
        for seed in (0, 7):
            assert own(seed) == layout(seed)


def test_u_arms_stand_round_the_centre_facing_it():
    arms = {m.name: m for m in L.u_arms(0.24, 120.0)}
    cx, cy = L.STACK_CENTER
    for m in arms.values():
        assert math.dist(m.pos[:2], (cx, cy)) == pytest.approx(0.24)
        # facing the centre
        to_centre = math.atan2(cy - m.pos[1], cx - m.pos[0])
        assert math.remainder(m.yaw - to_centre, 2 * math.pi) == pytest.approx(0.0, abs=1e-9)
    assert arms["B"].pos[1] > cy                       # B behind
    assert arms["A"].pos[0] < cx < arms["C"].pos[0]    # A left, C right
    assert arms["A"].pos[1] < cy and arms["C"].pos[1] < cy   # 120: both in front of the centre
    same = {m.name: m for m in L.u_arms(0.22, 90.0 + 1e-12)}
    for m in L.ARMS3:                                   # the formula gives ARMS3 at 22 cm, 90
        assert same[m.name].pos == pytest.approx(m.pos, abs=1e-12)
        assert math.remainder(same[m.name].yaw - m.yaw, 2 * math.pi) == pytest.approx(0.0, abs=1e-9)


def test_reach_maps_without_a_scene_match_the_scenes():
    cfg = L.stack3_layout(0, L.u_arms(0.23, 110.0))
    built = reach_maps_for_scene(build_scene(cfg))
    for m in cfg.arms:
        quick = P.reach_map(m)
        assert quick.base_xy == pytest.approx(built[m.name].base_xy, abs=1e-4)
        assert quick.base_yaw == pytest.approx(built[m.name].base_yaw)


def test_screening_passes_the_own_layout_and_rejects_ones_that_cannot_work():
    seeds = range(10)
    own = P.screen("relay3", (("spacing", 0.36),), seeds)
    assert own.room == 10 and own.ways == {"air": 10, "table": 10}
    assert own.margin["air"] > 0.0
    wide = P.screen("relay3", (("spacing", 0.46),), seeds)      # the zones too far up in the air
    assert wide.ways == {"air": 0, "table": 10}
    assert wide.share() == 1.0                                  # setting it down still works
    strict = P.screen("relay3", (("spacing", 0.46),), seeds, min_margin=0.03)
    assert strict.share() == 0.0                                # not with 3 cm to spare
    far = P.screen("relay3", (("spacing", 0.56),), seeds)       # the zones out of reach
    assert far.ways == {"air": 0, "table": 0} and far.share() == 0.0
    tall = P.screen("stack3", (("radius", 0.25), ("side", 90.0)), seeds)   # pad out of reach up high
    assert tall.share() == 0.0
    assert any("pad @9.0cm" in k for k in tall.failed)
    narrow = P.screen("stack3", (("radius", 0.22), ("side", 70.0)), seeds)  # no room for the blocks
    assert narrow.room == 0 and narrow.failed["room"] == 10
    for task in ("stack3", "swap3"):
        assert P.screen(task, (("radius", 0.22), ("side", 90.0)), seeds).share() == 1.0


def test_a_simulated_candidate_is_the_task_itself_at_its_own_parameters():
    rows = P.simulate("relay3", [(("spacing", 0.36),)], [0], workers=1)[(("spacing", 0.36),)]
    direct = run_episode("relay3", 0, planner="oracle", concurrent=True)
    assert rows[0]["success"] and rows[0]["sim_time"] == direct["sim_time"]
