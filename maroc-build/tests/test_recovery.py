"""Regression tests for paired recovery trials and held-out model evaluation."""

import json
from dataclasses import asdict

import pytest

from maroc_build.experiments.press import ACTIONS, Condition, run_trial
from maroc_build.experiments.recovery import RecoveryModel, run_experiment


def test_paired_recovery_uses_physical_seating():
    condition = Condition(4, 6, 5, 12)
    press = run_trial(condition, "press")
    realign = run_trial(condition, "realign")
    assert press["start_digest"] == realign["start_digest"]
    assert press["observed"] == realign["observed"]
    assert press["skill_result"] == "SUCCESS"  # The arm finished the press and withdrew.
    assert press["state"] != "seated"
    assert realign["state"] == "seated"
    assert realign["seated_objects"] == ["primary"]


def test_saved_model_uses_only_training_conditions(tmp_path):
    directory = tmp_path / "run"
    report = run_experiment(directory, train_count=4, test_count=2, seed=14)
    rows = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 18
    train = {row["start_digest"] for row in rows if row["split"] == "train"}
    test = {row["start_digest"] for row in rows if row["split"] == "test"}
    assert (len(train), len(test)) == (4, 2)
    assert train.isdisjoint(test)
    model = RecoveryModel.load(directory / "model.json")
    assert len(model.cases) == 4 and all(c["id"].startswith("train-") for c in model.cases)
    decisions = [json.loads(s) for s in (directory / "decisions.jsonl").read_text().splitlines()]
    for decision in decisions:
        initial = next(r["observed"] for r in rows if r["case_id"] == decision["case_id"])
        prediction = model.predict(initial)
        assert prediction == decision["predictions"]
        assert set(prediction) == set(ACTIONS)
        for effect in prediction.values():
            assert sum(effect["p_state"].values()) == pytest.approx(1)
    oracle = report["policies"]["oracle"]["mean_cost_s"]
    assert all(p["mean_cost_s"] >= oracle for p in report["policies"].values())
    with pytest.raises(FileExistsError):
        run_experiment(directory, 4, 2, 14)


def test_reject_unsupported_observations():
    with pytest.raises(ValueError, match="footprints"):
        Condition(3, 0, 0, 0)
    with pytest.raises(ValueError, match="finite"):
        Condition(2, 0, float("nan"), 0)
    only_square = [
        {
            "observed": asdict(Condition(2, 0, 0, 0)),
            "effects": {a: ["unseated", 1] for a in ACTIONS},
        }
    ]
    with pytest.raises(ValueError, match="No training examples"):
        RecoveryModel(only_square).predict(asdict(Condition(4, 0, 0, 0)))
