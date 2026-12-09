import numpy as np
import pytest

from maroc.agents.base import Decision
from maroc.eval.episode import run_episode
from maroc.sim.rrt import edge_valid, rrt_connect


def _maze(q):
    # A wall at x in [0.4, 0.6], open only for y in [0.8, 0.9].
    x, y = q
    return not (0.4 <= x <= 0.6 and not 0.8 <= y <= 0.9)


def test_rrt_connect_finds_a_way_through_the_gap_and_every_step_is_clear():
    start, goal = np.array([0.1, 0.1]), np.array([0.9, 0.1])
    assert not edge_valid(start, goal, _maze, 0.01)
    path = rrt_connect(start, goal, _maze, np.zeros(2), np.ones(2), step=0.1, resolution=0.01,
                       seed=3)
    assert path is not None
    assert np.array_equal(path[0], start) and np.array_equal(path[-1], goal)
    assert all(_maze(q) for q in path) and np.abs(np.diff(path, axis=0)).max() <= 0.0101
    again = rrt_connect(start, goal, _maze, np.zeros(2), np.ones(2), step=0.1, resolution=0.01,
                        seed=3)
    assert np.array_equal(path, again)   # deterministic for a given seed


def test_rrt_connect_gives_up_when_the_goal_is_blocked():
    assert rrt_connect(np.array([0.1, 0.1]), np.array([0.5, 0.5]), _maze, np.zeros(2),
                       np.ones(2)) is None


class Prefer:
    def __init__(self, cid):
        self.cid, self.name = cid, f"prefer:{cid}"

    def decide(self, dp):
        feasible = [c.id for c in dp.options() if c.id != "escalate"]
        for cid in (self.cid, *feasible):
            if cid in feasible:
                return Decision(cid, source=self.name)
        return Decision("escalate", escalate=True, source=self.name)


@pytest.mark.parametrize("seed", [3, 25, 32])
def test_routes_blocked_by_the_arm_itself_are_planned_around(seed):
    """handover with grasp_p_flip forced: every fixed route ran the wrist
    camera into the arm's own shoulder or upper arm, and the step failed
    after waiting. RRT-Connect finds a way round."""
    r = run_episode("handover", seed, policy=Prefer("grasp_p_flip"))
    assert r["success"] and not [f for f in r["failures"] if f["result"] == "FAIL_COLLISION_PRED"]
