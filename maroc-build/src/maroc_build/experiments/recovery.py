"""Fit and evaluate an offline skill-effect model on paired MuJoCo trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from maroc_build.assets import so101_xml
from maroc_build.experiments.press import ACTIONS, STATES, Condition, run_trial, sample_condition
from maroc_build.sim import bricks
from maroc_build.trace import git_version

FORMAT = "maroc-build/loose-brick-recovery-v1"
NEIGHBORS = 7
FAILURE_COST_S = 45.0


def observation_features(obs):
    # Scale by the simulator's horizontal/yaw latch tolerances. Preserve weak
    # signed components for directional asymmetries of the physical gripper.
    dx, dy = obs["dx_mm"] / (1000 * bricks.SNAP_XY), obs["dy_mm"] / (1000 * bricks.SNAP_XY)
    yaw = math.radians(obs["yaw_deg"]) / bricks.SNAP_YAW
    return np.array([math.hypot(dx, dy), abs(yaw), 0.25 * dx, 0.25 * dy, 0.25 * yaw])


def summarize_samples(samples):
    times = np.array([time for _, time in samples])
    counts = Counter(state for state, _ in samples)
    return {
        "p_state": {s: counts[s] / len(samples) for s in STATES},
        "mean_duration_s": float(times.mean()),
        "expected_cost_s": float(
            times.mean() + FAILURE_COST_S * (1 - counts["seated"] / len(samples))
        ),
    }


class RecoveryModel:
    """Empirical joint distribution of terminal state and duration per action."""

    def __init__(self, cases):
        if not cases:
            raise ValueError("Training set is empty")
        self.cases = cases
        self.features = np.stack([observation_features(c["observed"]) for c in cases])
        self.lengths = np.array([c["observed"]["length_studs"] for c in cases])

    def predict(self, obs):
        indices = np.flatnonzero(self.lengths == obs["length_studs"])
        if not len(indices):
            raise ValueError("No training examples of this brick size")
        distance = np.linalg.norm(self.features[indices] - observation_features(obs), axis=1)
        nearest = indices[np.argsort(distance, kind="stable")[:NEIGHBORS]]
        return {
            a: summarize_samples([self.cases[i]["effects"][a] for i in nearest]) for a in ACTIONS
        }

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload["format"] != FORMAT:
            raise ValueError("Unsupported recovery model format")
        return cls(payload["cases"])


def collect(split, count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    cases = []
    for index in range(count):
        condition = sample_condition(rng, (2, 4)[index % 2])
        case_id = f"{split}-{index:05d}"
        trials = [run_trial(condition, a) for a in ACTIONS]
        if len({t["start_digest"] for t in trials}) != 1:
            raise RuntimeError(f"Unpaired simulation starts in {case_id}")
        cases.append(
            {
                "id": case_id,
                "observed": trials[0]["observed"],
                "effects": {t["action"]: [t["state"], t["duration_s"]] for t in trials},
            }
        )
        rows.extend({"case_id": case_id, "split": split, **t} for t in trials)
    return cases, rows


def best_action(predictions):
    return min(ACTIONS, key=lambda a: predictions[a]["expected_cost_s"])


def realized_cost(effect):
    state, duration = effect
    return duration + FAILURE_COST_S * (state != "seated")


def threshold_action(obs):
    aligned = math.hypot(obs["dx_mm"], obs["dy_mm"]) <= bricks.SNAP_XY * 1000
    within_yaw = abs(math.radians(obs["yaw_deg"])) <= bricks.SNAP_YAW
    return "press" if aligned and within_yaw else "realign"


def evaluate(model, test_cases):
    # Action-only empirical predictor, fitted on exactly the same training set.
    marginal = {a: summarize_samples([c["effects"][a] for c in model.cases]) for a in ACTIONS}
    decisions = []
    errors = {k: [] for k in ("knn", "action_only")}
    for case in test_cases:
        pred = model.predict(case["observed"])
        effects = case["effects"]
        for name, estimates in (("knn", pred), ("action_only", marginal)):
            for action in ACTIONS:
                state, duration = effects[action]
                estimate = estimates[action]
                brier = sum((estimate["p_state"][s] - (s == state)) ** 2 for s in STATES)
                errors[name].append([brier, abs(duration - estimate["mean_duration_s"])])
        choices = {
            **{f"always_{a}": a for a in ACTIONS},
            "knn": best_action(pred),
            "geometry_rule": threshold_action(case["observed"]),
            "oracle": min(ACTIONS, key=lambda a: realized_cost(effects[a])),
        }
        decisions.append({"case_id": case["id"], "predictions": pred, "choices": choices})
    policies = {}
    costs = {}
    for policy in decisions[0]["choices"]:
        actions = [row["choices"][policy] for row in decisions]
        outcomes = [case["effects"][a] for case, a in zip(test_cases, actions, strict=True)]
        costs[policy] = np.array([realized_cost(e) for e in outcomes])
        policies[policy] = {
            "choices": dict(Counter(actions)),
            "seated": sum(s == "seated" for s, _ in outcomes),
            "mean_duration_s": float(np.mean([t for _, t in outcomes])),
            "mean_cost_s": float(costs[policy].mean()),
        }
    delta = costs["knn"] - costs["geometry_rule"]
    draws = np.random.default_rng(7919).choice(delta, size=(2000, len(delta)))
    summary = {
        "test_cases": len(test_cases),
        "failure_penalty_s": FAILURE_COST_S,
        "prediction_errors": {
            k: dict(zip(("multiclass_brier", "duration_mae_s"), np.mean(v, axis=0), strict=True))
            for k, v in errors.items()
        },
        "policies": policies,
        "knn_minus_geometry_mean_cost_s": float(delta.mean()),
        "paired_bootstrap_95pct_s": np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
    }
    return summary, decisions


def run_experiment(out: Path, train_count: int, test_count: int, seed: int):
    if train_count < 2 or test_count < 2 or seed < 0:
        raise ValueError("Use at least two cases per split and a nonnegative seed")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    train_seed, test_seed = np.random.SeedSequence(seed).spawn(2)
    train, train_rows = collect("train", train_count, train_seed)
    model = RecoveryModel(train)
    test, test_rows = collect("test", test_count, test_seed)
    if {r["start_digest"] for r in train_rows} & {r["start_digest"] for r in test_rows}:
        raise RuntimeError("Identical simulation starts in train and test")
    report, decisions = evaluate(model, test)
    report["run"] = {
        "format": FORMAT,
        "seed": seed,
        "train_cases": train_count,
        "simulator": "MuJoCo",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "code_version": git_version(),
        "so101_xml_sha256": hashlib.sha256(so101_xml().read_bytes()).hexdigest(),
        "source_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), Path(__file__).with_name("press.py")]
        },
    }
    # Publish a complete run together; existing experiments are never overwritten.
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        for name, payload in (("model", {"format": FORMAT, "cases": train}), ("report", report)):
            (stage / f"{name}.json").write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n"
            )
        for name, rows in (("trials", train_rows + test_rows), ("decisions", decisions)):
            with (stage / f"{name}.jsonl").open("w") as fp:
                for row in rows:
                    fp.write(json.dumps(row, allow_nan=False) + "\n")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Collect, fit and evaluate on disjoint simulated starts")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--train-cases", type=int, default=128)
    run.add_argument("--test-cases", type=int, default=64)
    run.add_argument("--seed", type=int, default=20261211)
    predict = commands.add_parser(
        "predict", help="Evaluate one initialized loose-brick observation"
    )
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--length-studs", type=int, choices=(2, 4), required=True)
    for name in ("dx-mm", "dy-mm", "yaw-deg"):
        predict.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    if args.command == "run":
        payload = run_experiment(args.out, args.train_cases, args.test_cases, args.seed)
    else:
        from dataclasses import asdict

        obs = Condition(args.length_studs, args.dx_mm, args.dy_mm, args.yaw_deg)
        pred = RecoveryModel.load(args.model).predict(asdict(obs))
        payload = {"actions": pred, "choice": best_action(pred)}
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
