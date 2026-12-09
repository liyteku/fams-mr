"""Concurrent execution (Coordinator(concurrent=True)):
steps end where their work ends, a handover's taker moves ahead to its
standby pose and says so, arms with nothing left go home on their own, paths
may pass over zones other steps hold, and motions are reserved in space and
time."""

import numpy as np

from maroc.eval.episode import run_episode
from maroc.sim.collision import config_at, densify_params
from maroc.trace import load


def test_where_a_reserved_motion_is_at_a_given_time():
    samples = [np.zeros(5), np.ones(5), 2 * np.ones(5)]
    assert np.allclose(config_at(samples, 10.0, 2.0, 9.0), 0.0)     # before it starts
    assert np.allclose(config_at(samples, 10.0, 2.0, 11.0), 1.0)    # half the time: half the way
    assert np.allclose(config_at(samples, 10.0, 2.0, 13.0), 2.0)    # done: at the end
    assert np.allclose(config_at(samples, 10.0, 0.0, 10.5), 2.0)    # no motion: where it stays
    early = config_at(samples, 10.0, 2.0, 10.2)
    assert 0.0 < early[0] < 0.2                                     # minimum jerk starts slowly
    qs, ps = densify_params(np.array(samples), 0.25, 60)
    assert ps[0] == 0.0 and ps[-1] == 1.0 and np.all(np.diff(ps) > 0)
    assert np.allclose(qs[-1], 2.0) and len(qs) == 9


def run(task, seed, concurrent, out_dir=None):
    return run_episode(task, seed, planner="oracle", concurrent=concurrent, out_dir=out_dir)


def test_relay3_takers_wait_at_the_handover_and_the_bar_goes_straight_on():
    old = run("relay3", 145, False)
    new = run("relay3", 145, True)
    assert old["success"] and new["success"] and new.get("concurrent")
    # 29.4 s -> 20.0 s: the takers wait at the handovers, close in once the
    # giver arrives (held back briefly while it settles) and pull the bar
    # out as it is let go, and the bar goes straight on to the next one.
    assert new["sim_time"] < old["sim_time"] - 7.0
    assert new["retries"] == 0


def test_relay3_messages_say_who_hands_over_where(tmp_path):
    run("relay3", 145, True, out_dir=tmp_path)
    _, events, _, _ = load(tmp_path)
    said = [(e["sender"], e["to"], e["message"], e.get("zone")) for e in events
            if e["type"] == "message"]
    assert ("A", "B", "meet", "H1") in said and ("B", "A", "meet_ok", "H1") in said
    assert ("B", "C", "meet", "H2") in said and ("C", "B", "meet_ok", "H2") in said
    staged = {e["arm"]: e["t"] for e in events if e["type"] == "idle_move" and e["what"] == "stage"}
    assert staged == {"B": 0.0, "C": 0.0}   # both takers set off at once


def test_swap3_b_passes_over_s_while_a_and_c_use_it():
    old = run("swap3", 104, False)
    new = run("swap3", 104, True)
    assert old["success"] and new["success"]
    assert new["sim_time"] < old["sim_time"] - 3.0    # 38.0 s -> 32.4 s


def test_stack3_three_arms_and_no_way_home_between_steps():
    old = run("stack3", 138, False)
    new = run("stack3", 138, True)
    assert old["success"] and new["success"]
    assert new["sim_time"] < old["sim_time"] - 2.0    # 21.9 s -> 18.1 s


def test_stack3_the_next_block_sets_off_as_the_last_one_is_let_go(monkeypatch, tmp_path):
    # lib.PIPELINE: an arm that has set its block down with
    # nothing left to do rises and goes home in one motion; its step counts
    # as done once that motion is reserved, and the next arm sets off at
    # once, timing its way in by it (16.0 s -> 15.2 s).
    import maroc.skills.library as L

    monkeypatch.setattr(L, "PIPELINE", None)
    old = run("stack3", 138, True)
    monkeypatch.setattr(L, "PIPELINE", "next")
    new = run("stack3", 138, True, out_dir=tmp_path)
    assert old["success"] and new["success"] and new["retries"] == 0
    assert new["sim_time"] < old["sim_time"] - 0.5
    _, events, _, _ = load(tmp_path)
    leaving = {e["node"]: e["t"] for e in events
               if e["type"] == "progress" and e["phase"] == "leaving"}
    started = {e["node"]: e["t"] for e in events if e["type"] == "skill_start"}
    ended = {e["node"]: e["t"] for e in events if e["type"] == "skill_end"}
    # The middle block sets off as the big one is let go, long before that
    # arm is home.
    assert started["place_mid_block"] - leaving["place_big_block"] < 0.1
    assert started["place_mid_block"] < ended["place_big_block"] - 1.0


def test_swap3_an_arm_with_steps_left_leaves_home_where_another_takes_over(monkeypatch, tmp_path):
    # PIPELINE "any+alone": C puts its block into S for A
    # to take, and has steps left that wait on A anyway: it leaves home in
    # one motion as it lets go, and A sets off at once (27.3 s -> 26.8 s).
    import maroc.skills.library as L

    monkeypatch.setattr(L, "PIPELINE", "next+alone")
    old = run("swap3", 0, True)
    monkeypatch.setattr(L, "PIPELINE", "any+alone")
    new = run("swap3", 0, True, out_dir=tmp_path)
    assert old["success"] and new["success"]
    assert new["sim_time"] < old["sim_time"] - 0.3
    _, events, _, _ = load(tmp_path)
    leaving = {e["node"]: e["t"] for e in events
               if e["type"] == "progress" and e["phase"] == "leaving"}
    started = {e["node"]: e["t"] for e in events if e["type"] == "skill_start"}
    assert "s2" in leaving and started["s3"] - leaving["s2"] < 0.1


def test_relay_grasps_that_end_with_the_wrist_near_home(monkeypatch, tmp_path):
    # END_COMFORT: with nothing left but setting the bar
    # down and going home, each arm takes it the way (jaws one way or turned
    # round) that leaves its wrist turn nearest home, and the last arm sets
    # it down the way that takes least to get there and home together. On
    # seed 0 the first grasp left the last wrist 4 rad from home (15.4 s ->
    # 10.8 s).
    import json

    import numpy as np

    import maroc.skills.library as L
    from maroc.eval.tasks import TASKS
    from maroc.sim.scene import build_scene

    def last_wrist_from_home(out_dir):
        ev = [json.loads(line) for line in (out_dir / "events.jsonl").open()]
        last = [e for e in ev if e["type"] == "progress" and e["phase"] == "released"][-1]
        f = np.load(out_dir / "frames.npz")
        scene = build_scene(TASKS["relay"].layout(0))
        arm = scene.arms[last["arm"]]
        q = f["qpos"][int(np.searchsorted(f["t"], last["t"]))]
        return abs(float(q[arm.qadr][4] - arm.home_q[4]))

    monkeypatch.setattr(L, "END_COMFORT", False)
    old = run_episode("relay", 0, planner="oracle", concurrent=True, out_dir=tmp_path / "old")
    monkeypatch.setattr(L, "END_COMFORT", "next+last")
    new = run_episode("relay", 0, planner="oracle", concurrent=True, out_dir=tmp_path / "new")
    assert old["success"] and new["success"]
    assert new["sim_time"] < old["sim_time"] - 2.0
    assert last_wrist_from_home(tmp_path / "new") < last_wrist_from_home(tmp_path / "old") - 1.0


def test_handover_jaws_go_on_at_the_touch_not_by_the_clock(monkeypatch):
    # TOUCH_GRIP, TOUCH_RELEASE: closing ends once both jaws
    # have held the object for GRASP_CONFIRM, opening once they have touched
    # nothing for RELEASE_CONFIRM; only in concurrent execution, so the
    # step-by-step episode is the same to the tick.
    import maroc.skills.library as L

    def both(on):
        monkeypatch.setattr(L, "TOUCH_GRIP", on)
        monkeypatch.setattr(L, "TOUCH_RELEASE", on)

    both(False)
    old, old_step = run("handover", 0, True), run("handover", 0, False)
    both(True)
    new, new_step = run("handover", 0, True), run("handover", 0, False)
    assert old["success"] and new["success"]
    assert new["sim_time"] < old["sim_time"] - 0.3     # 14.8 s -> 14.1 s
    assert new_step["success"] and new_step["sim_time"] == old_step["sim_time"]


def test_relay3_air_taker_puts_the_bar_down_without_hitting_itself(monkeypatch):
    # Seed 404: taking the bar over in the air, C came
    # in over the plate at the yaw needing least motion from the handover,
    # and lifting off brought its wrist camera onto its own shoulder, which
    # no waiting clears. It now takes a yaw whose descent and lift keep off
    # itself.
    import dataclasses

    import maroc.eval.tasks as T
    monkeypatch.setitem(T.TASKS, "relay3", dataclasses.replace(
        T.TASKS["relay3"], oracle=lambda world: T._relay3_graph("air")))
    r = run("relay3", 404, True)
    assert r["success"] and r["retries"] == 0
    assert r["sim_time"] < 21.0          # 18.5 s; by table it takes 21.6 s


def test_swap3_the_arm_with_the_longer_chain_left_goes_first(monkeypatch):
    # Dev seed 0 with the random decider (the one failure of an earlier
    # version): two arms at work blocked each other next to S until a step
    # timed out. When a held-back arm claims its way, a motion that would
    # sweep through it waits if the claimant has the longer chain of steps
    # left (Coordinator.reserve, YIELD_RULE "critical").
    # The arm that set its block down drew back across the table then
    # (EXIT_UP None, PIPELINE None); leaving upwards, or going
    # home in one motion as it lets go, no longer runs into the other arm
    # here, with or without the yield rule.
    import maroc.coord.executor as X
    import maroc.skills.library as L
    from maroc.agents.rule import RandomPolicy

    pipeline = L.PIPELINE
    monkeypatch.setattr(L, "EXIT_UP", None)
    monkeypatch.setattr(L, "PIPELINE", None)
    r = run_episode("swap3", 0, planner="oracle", policy=RandomPolicy(0), concurrent=True)
    assert r["success"]
    monkeypatch.setattr(X, "YIELD_RULE", None)
    r = run_episode("swap3", 0, planner="oracle", policy=RandomPolicy(0), concurrent=True)
    assert not r["success"]
    monkeypatch.setattr(L, "EXIT_UP", "all")
    r = run_episode("swap3", 0, planner="oracle", policy=RandomPolicy(0), concurrent=True)
    assert r["success"]
    monkeypatch.setattr(L, "PIPELINE", pipeline)
    r = run_episode("swap3", 0, planner="oracle", policy=RandomPolicy(0), concurrent=True)
    assert r["success"]
