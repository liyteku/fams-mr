"""carry2: the tray's path, and the oracle's plan (B puts
the cup on the tray, then both carry the tray in step) with and without
the agreed start."""

import numpy as np

import maroc.skills.library as lib
from maroc.eval.episode import run_episode


def test_the_carry_path_goes_up_across_and_down():
    start, goal = np.array([0.0, 0.14, 0.005]), np.array([0.02, 0.21, 0.009])
    path = lib.carry_path(start, goal, 0.02)
    top = max(p[2] for p in path)
    assert abs(top - (start[2] + lib.CARRY_LIFT)) < 1e-9
    assert np.allclose(path[-1], goal)
    steps = np.linalg.norm(np.diff(np.array([start, *path]), axis=0), axis=1)
    assert steps.max() < lib.CARRY_SPEED * 0.02 * 2.0     # min-jerk: at most 1.875x the mean speed


def test_carry2_oracle_seed_0_and_why_the_start_is_agreed(monkeypatch):
    r = run_episode("carry2", 0, planner="oracle", concurrent=True)
    assert r["success"], r["failures"]
    # Without the agreed start A, holding first, lifts its end alone while
    # B is still putting the cup on the tray.
    monkeypatch.setattr(lib, "CARRY_SYNC", False)
    r = run_episode("carry2", 0, planner="oracle", concurrent=True)
    assert not r["success"]
