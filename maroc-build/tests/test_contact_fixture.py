"""Mechanical controls for the reduced-order contact fixture."""

from dataclasses import replace

import numpy as np
import pytest

from maroc_build.experiments.active_contact import active_probe, paired_case
from maroc_build.experiments.contact_dataset import observed_trial, plate_load_n
from maroc_build.experiments.contact_fixture import (
    Mechanics,
    build_model,
    clearance_mm,
    initialize,
    retention,
    stalled,
)
from maroc_build.experiments.contact_recovery import prepare, proof_state, recover, simulate


@pytest.mark.parametrize("deg", [-34, 34])
def test_approach_clears_walls_with_largest_spacing_error(deg):
    model = build_model(Mechanics(socket_pitch_error_mm=3.2, interference_mm=-0.28))
    data = initialize(model, 0.0028, np.deg2rad(deg))
    assert data.ncon == 0 and clearance_mm(model, data) >= 1.0


def test_proof_measures_stability_independently_of_face_count():
    row = {
        "left_mm": 4.25,
        "right_mm": 4.24,
        "x_mm": 0.0,
        "tilt_deg": 0.2,
        "z_mm": 0.25,
        "left_faces": 1,
        "right_faces": 1,
    }
    assert proof_state([row] * 16) == "full"
    for change in ({"x_mm": 0.9}, {"tilt_deg": 3}, {"z_mm": 0.01}, {"left_mm": 3.8}):
        assert proof_state([{**row, **change}] + [row] * 15) != "full"


def test_active_trials_replay_the_perturbed_state_and_exclude_already_seated():
    p = Mechanics()
    seated = paired_case(p, 0, 0)
    assert seated["initial_pull_outcome"] == "full"
    assert "passive" not in seated and "active" not in seated
    row = paired_case(p, 0, 15, require_half=True)
    assert row["half"] and row["probe_s"] == 0.2
    assert row["start_digest"] != row["post_probe_digest"]
    model, original, _, _ = prepare(p, 0, 15)
    copy = original.copy()
    after, signals, _ = active_probe(model, original)
    assert np.array_equal(original, copy)
    assert signals == row["probe_signals"] and len(signals) == 28
    assert recover(p, model, after)[0] == row["active"]
    assert recover(p, model, original)[0] == row["passive"]
    assert row["active"] != row["passive"]


@pytest.mark.parametrize("dt", [0.00025, 0.000125])
@pytest.mark.parametrize("sign", [1, -1])
def test_tilt_stalls_under_load_and_retains_one_side_on_pull(dt, sign):
    report, traces = simulate(Mechanics(dt=dt), 0, sign * 15)
    press = [r for r in traces["initial"] if r["phase"] == "initial_press"]
    assert stalled(press) and not stalled(press[:10])
    assert report["unloaded_outcome"] == report["initial_pull_outcome"] == "one_sided"
    deep_side = "right" if sign > 0 else "left"
    for r in (press[-1], traces["initial"][-1], traces["probe"][-1]):
        assert (r["right_mm"] - r["left_mm"]) * sign > 1.0
        assert r[f"{deep_side}_faces"] == 2
    assert traces["initial"][-1]["down_n"] == 0
    assert traces["probe"][-1]["down_n"] == -0.25
    assert report["trials"]["press"]["outcome"] == "full"
    assert traces["realign"] == traces["replace"]
    assert traces["press"][0]["time_s"] == pytest.approx(traces["probe"][0]["time_s"])


def test_seating_and_rim_contact_are_distinct_after_the_pull():
    aligned, traces = simulate(Mechanics(), 0.0, 0.0)
    assert not aligned["initial_loaded_stall"]
    assert all(retention(r) == "full" for r in traces["probe"][-6:])
    rim, traces = simulate(Mechanics(), 2.5, 15.0)
    assert rim["initial_loaded_stall"] and rim["initial_pull_outcome"] == "clear"
    assert max(traces["probe"][-1][k] for k in ("left_mm", "right_mm")) < 0.0
    assert rim["trials"]["press"]["outcome"] == "clear"
    assert rim["trials"]["realign"]["outcome"] == "full"
    # Both withdrawals clear the stud tips before the return stroke.
    for action in ("realign", "replace"):
        last = [r for r in traces[action] if r["phase"] == "extract"][-1]
        assert max(last[k] for k in ("left_mm", "right_mm")) < -1.0


def test_exchange_removes_only_a_fault_carried_by_the_moving_part():
    for fault, expected in (("socket_pitch_error_mm", "full"), ("peg_pitch_error_mm", "clear")):
        report, _ = simulate(replace(Mechanics(), **{fault: 3.0}), 0.0, 0.0)
        assert report["trials"]["realign"]["outcome"] == "clear"
        assert report["trials"]["replace"]["outcome"] == expected


def test_clearance_fit_does_not_hold_a_centered_brick():
    report, traces = simulate(Mechanics(interference_mm=-0.2), 0.0, 0.0)
    assert report["initial_pull_outcome"] == "clear"
    assert traces["probe"][-1]["z_mm"] > traces["initial"][-1]["z_mm"]
    assert np.isfinite(traces["probe"][-1]["z_mm"])


def test_force_plate_reads_weight_plus_applied_load_at_rest_and_zero_before_contact():
    loads = []

    def record(model, data):
        loads.append((plate_load_n(model, data), model.body_mass.sum() * 9.81))

    plain, _ = simulate(Mechanics(), 0, 0)
    observed, traces = simulate(Mechanics(), 0, 0, press_observer=record)
    assert plain == observed
    assert len(loads) == 80 and loads[0][0] == 0
    measured, weight = loads[-1]
    assert measured == pytest.approx(traces["initial"][79]["down_n"] + weight, abs=0.001)
    example = observed_trial(Mechanics(), 0, 0)
    signals = np.array(example["signals"])
    assert signals.shape == (80, 2)
    assert np.allclose(signals[0], 0)
    assert np.allclose(signals / 0.05, np.rint(signals / 0.05))
    assert example["start_digest"] == observed["start_digest"]
