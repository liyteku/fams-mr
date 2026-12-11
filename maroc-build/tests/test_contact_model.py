"""Checks for the optional offline training environment."""

import copy
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from maroc_build.experiments.active_model import (  # noqa: E402
    gate,
    infer,
    matrices,
    probe_features,
    realized,
    select_gate,
)
from maroc_build.experiments.contact_model import (  # noqa: E402
    ACTIONS,
    COLUMNS,
    STATES,
    arrays,
    decode,
    features,
    paired_interval,
    read_splits,
)


def test_outcome_marginals_and_cheapest_success_use_joint_outcomes():
    joint = ["full|full|full", "clear|full|full", "clear|clear|full", "clear|clear|clear"]
    p, pref = decode(np.array([[0.45, 0.2, 0.25, 0.1]]), joint)
    assert p.shape == (1, 3, len(STATES))
    assert np.allclose(p[0, :, 0], [0.45, 0.65, 0.9])
    assert np.allclose(pref[0], [0.45, 0.2, 0.25, 0.1])
    assert pref[0, :3].argmax() == 0


def test_features_accept_only_prepress_protocol_and_ignore_simulator_metadata():
    obs = np.zeros((80, 2)).tolist()
    row = {"signals": obs, "outcomes": ["full"] * 3}
    altered = {
        **row,
        "variant": "hidden",
        "simulation": {"dx_mm": 13},
        "outcomes": ["clear"] * 3,
        "start_digest": "private-state",
    }
    assert np.array_equal(arrays([row])[0], arrays([altered])[0])
    with pytest.raises(ValueError):
        features(np.zeros((156, 2)))
    with pytest.raises(ValueError, match="finite"):
        features(np.full((80, 2), np.nan))


def test_grouped_interval_uses_paired_recoverable_denominator():
    data = paired_interval(
        np.array([1, -1, 1, 0]), np.array([True, False, True, False]), ["a", "a", "b", "b"]
    )
    assert data["difference"] == 1
    assert data["family_bootstrap_95pct"] == [1, 1]
    assert data["rule_only_correct"] == 0


def test_rejects_relabelled_family_across_splits(tmp_path):
    splits = ("train", "val", "test")
    protocol = {
        "action_order": ACTIONS,
        "columns": COLUMNS,
        "interval_s": 0.005,
        "resolution": [0.05, 0.05],
        "groups": dict.fromkeys(splits, 1),
    }
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    rows = [
        {
            "group": split,
            "variant": str(v),
            "split": split,
            "start_digest": f"{split}-{v}",
            "simulation": {"dx_mm": i, "tilt_deg": 0, "friction": 0.5, "wall_stiffness": 3000},
            "outcomes": ["full"] * 3,
        }
        for i, split in enumerate(splits)
        for v in range(4)
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert len(read_splits(tmp_path)["train"]) == 4
    rows[-1]["simulation"] = copy.copy(rows[0]["simulation"])
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="overlapping"):
        read_splits(tmp_path)


def test_active_observations_and_outcomes_follow_the_same_physical_branch():
    def outcomes(state):
        return {a: {"fixture_s": 0.78 if a == "press" else 1.33, "outcome": state} for a in ACTIONS}

    row = {
        "signals": np.zeros((80, 2)),
        "probe_signals": np.ones((28, 2)),
        "passive": outcomes("clear"),
        "active": outcomes("full"),
    }
    before, after, blind = [matrices([row], k) for k in ("passive", "active", "blind")]
    assert np.array_equal(before[0], blind[0])
    assert np.array_equal(after[1], blind[1])
    assert np.array_equal(after[0][0, -56:], probe_features(row["probe_signals"]))
    assert realized(before, np.array([0]), False)["cost"][0] == pytest.approx(5.78)
    assert realized(after, np.array([2]), True)["cost"][0] == pytest.approx(2.53)
    with pytest.raises(ValueError):
        probe_features(np.zeros((80, 2)))


def test_gate_can_skip_every_probe_when_only_elapsed_time_changes():
    margin = np.arange(8)
    cut = select_gate(margin, np.ones(8), np.full(8, 1.2))
    assert not gate(margin, cut).any()


def test_two_step_inference_has_no_post_probe_input_before_request():
    from sklearn.dummy import DummyClassifier, DummyRegressor

    signals = np.zeros((80, 2))
    probe = np.zeros((28, 2))
    bundle = {"models": {}, "gates": {}}
    for path, state in (("passive", "clear|full|full"), ("active", "full|full|full")):
        bundle["models"][f"{path}_outcome"] = DummyClassifier().fit([[0]], [state])
    bundle["gates"]["outcome"] = DummyRegressor().fit([[0]], [1.0])
    assert infer(bundle, signals) == {"next": "probe"}
    assert infer(bundle, signals, probe)["next"] == "press"
    assert infer(bundle, signals, mode="never")["next"] == "realign"
    with pytest.raises(ValueError, match="does not request"):
        infer(bundle, signals, probe, mode="never")
