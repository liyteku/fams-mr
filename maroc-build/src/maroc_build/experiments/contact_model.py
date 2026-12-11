"""Fit action-outcome distributions and evaluate recovery decisions on held-out families."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

ACTIONS = ("press", "realign", "replace")  # Ascending handling effort.
STATES = (
    "full",
    "one_sided",
    "intermediate",
    "transient",
    "clear",
    "extraction_failed",
    "clearance_lost",
)
LEAVES = (2, 6, 12)
SEED = 9841
FORMAT = "contact-outcomes-v1"
COLUMNS = ("plate_down_n", "gripper_travel_mm")
TIMES = (0, 1, 2, 3, 4, 5, 7, 9, 14, 19, 29, 49, 79)


def features(signals):
    """Only the axial load and relative gripper travel during the first press."""
    arr = np.asarray(signals, dtype=float)
    if arr.shape != (80, 2) or not np.isfinite(arr).all():
        raise ValueError("Expected 80 finite [plate_down_n, gripper_travel_mm] samples at 200 Hz")
    arr = np.round(np.rint(arr / 0.05) * 0.05, 2) + 0.0
    return np.concatenate(
        (
            arr[list(TIMES)].ravel(),
            arr.min(axis=0),
            arr.max(axis=0),
            arr.mean(axis=0),
            arr[-10:].mean(axis=0),
        )
    )


def feature_names():
    return [f"{c}_{(i + 1) * 5}ms" for i in TIMES for c in COLUMNS] + [
        f"{c}_{stat}" for stat in ("min", "max", "mean", "last50ms_mean") for c in COLUMNS
    ]


def ideal(outcomes):
    """Least-effort successful action; -1 if none of the three seated the brick."""
    return next((i for i, state in enumerate(outcomes) if state == "full"), -1)


def decode(prob, classes):
    """Marginalize learned joint outcomes while retaining correlations for decisions."""
    joints = [label.split("|") for label in classes]
    indicators = np.array([[[s == state for s in STATES] for state in joint] for joint in joints])
    state_probs = (prob @ indicators.reshape(len(joints), -1)).reshape(-1, 3, len(STATES))
    preferred = np.array([ideal(j) for j in joints])
    # Column 3 represents cases in which all actions fail.
    pref_probs = prob @ (preferred[:, None] == np.array([0, 1, 2, -1]))
    return state_probs, pref_probs


def read_splits(dataset, expected=("train", "val", "test")):
    protocol = json.loads((dataset / "protocol.json").read_text())
    if (
        protocol["action_order"] != list(ACTIONS)
        or protocol["columns"] != list(COLUMNS)
        or protocol["interval_s"] != 0.005
        or protocol["resolution"] != [0.05, 0.05]
        or set(protocol["groups"]) != set(expected)
    ):
        raise ValueError("Incompatible action or sensor protocol")
    splits = {s: [] for s in expected}
    with (dataset / "cases.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            splits[row["split"]].append(row)
    seen_groups, seen_starts, seen_conditions = set(), set(), set()
    for split, rows in splits.items():
        groups = Counter(r["group"] for r in rows)
        ids = {(r["group"], r["variant"]) for r in rows}
        starts = {r["start_digest"] for r in rows}
        conditions = {
            tuple(r["simulation"][k] for k in ("dx_mm", "tilt_deg", "friction", "wall_stiffness"))
            for r in rows
        }
        if (
            len(groups) != protocol["groups"][split]
            or set(groups.values()) != {4}
            or len(ids) != len(rows)
            or groups.keys() & seen_groups
            or starts & seen_starts
            or conditions & seen_conditions
        ):
            raise ValueError(f"Incomplete or overlapping simulation families in {split}")
        seen_groups.update(groups)
        seen_starts.update(starts)
        seen_conditions.update(conditions)
        for r in rows:
            if len(r["outcomes"]) != 3 or any(s not in STATES for s in r["outcomes"]):
                raise ValueError("Invalid outcome labels")
    return splits


def arrays(rows):
    x = np.stack([features(r["signals"]) for r in rows])
    states = np.array([r["outcomes"] for r in rows])
    return x, states, np.array([ideal(s) for s in states])


def brier(probabilities, states):
    truth = states[:, :, None] == np.array(STATES)
    return np.square(probabilities - truth).sum(axis=2)


def fit(train, val):
    x, y, best = arrays(train)
    vx, vy, vbest = arrays(val)
    recoverable = best >= 0
    mask = vbest >= 0
    if not recoverable.any() or not mask.any():
        raise ValueError("Need recoverable training and validation starts")
    labels = ["|".join(s) for s in y]
    models, rules, tuning = [], [], []
    for leaf in LEAVES:
        forest = ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=leaf,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        ).fit(x, labels)
        state_probs, pref = decode(forest.predict_proba(vx), forest.classes_)
        hits = int((pref[mask, :3].argmax(axis=1) == vbest[mask]).sum())
        score = float(brier(state_probs, vy).mean())
        models.append(((hits, -score), forest))
        rule = DecisionTreeClassifier(max_depth=2, min_samples_leaf=leaf, random_state=SEED).fit(
            x[recoverable], best[recoverable]
        )
        rule_hits = int((rule.predict(vx[mask]) == vbest[mask]).sum())
        rules.append((rule_hits, rule))
        tuning.append(
            {
                "min_leaf": leaf,
                "forest_correct": hits,
                "rule_correct": rule_hits,
                "forest_brier": score,
                "recoverable": int(mask.sum()),
            }
        )
    return max(models, key=lambda v: v[0])[1], max(rules, key=lambda v: v[0])[1], tuning


def policy_stats(actions, states, best):
    success = states[np.arange(len(best)), actions] == "full"
    correct = actions == best
    mask = best >= 0
    return {
        "seated": int(success.sum()),
        "oracle_matches": int(correct.sum()),
        "accuracy_on_recoverable": float(correct.sum() / mask.sum()) if mask.any() else None,
        "actions": dict(Counter(ACTIONS[i] for i in actions)),
        "unnecessary_swaps_on_recoverable": int(((actions == 2) & mask & (best < 2)).sum()),
    }


def paired_interval(delta, eligible, groups):
    """Ratio of sums, bootstrapped by independent family to keep its variants together."""
    _, idx = np.unique(groups, return_inverse=True)
    num = np.bincount(idx, weights=delta * eligible)
    den = np.bincount(idx, weights=eligible)
    if den.sum() == 0:
        return None
    draws = np.random.default_rng(SEED).integers(len(num), size=(5000, len(num)))
    n = den[draws].sum(axis=1)
    bootstrap = num[draws].sum(axis=1)[n > 0] / n[n > 0]
    return {
        "difference": float(num.sum() / den.sum()),
        "family_bootstrap_95pct": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "model_only_correct": int((eligible & (delta == 1)).sum()),
        "rule_only_correct": int((eligible & (delta == -1)).sum()),
    }


def prediction_row(state_prob, pref):
    return {
        "actions": {
            a: dict(zip(STATES, p.tolist(), strict=True))
            for a, p in zip(ACTIONS, state_prob, strict=True)
        },
        "preferred_prob": dict(zip((*ACTIONS, "none_seat"), pref.tolist(), strict=True)),
        "choice": ACTIONS[pref[:3].argmax()],
    }


def evaluate(model, rule, train, test):
    x, states, best = arrays(test)
    p, pref = decode(model.predict_proba(x), model.classes_)
    learned, simple = pref[:, :3].argmax(axis=1), rule.predict(x)
    idx = np.arange(len(test))
    groups = [r["group"] for r in test]
    policies = {
        "model": learned,
        "rule": simple,
        **{a: np.full(len(test), i) for i, a in enumerate(ACTIONS)},
    }
    ytrain = np.array([r["outcomes"] for r in train])
    prior = np.broadcast_to((ytrain[:, :, None] == np.array(STATES)).mean(axis=0), p.shape)
    rows = [
        {
            "group": r["group"],
            "variant": r["variant"],
            "truth": r["outcomes"],
            **prediction_row(p[i], pref[i]),
            "rule": ACTIONS[simple[i]],
            "oracle": ACTIONS[best[i]] if best[i] >= 0 else None,
        }
        for i, r in enumerate(test)
    ]
    by_outcome = {}
    for i, name in enumerate((*ACTIONS, "none_seat")):
        subset = best == (i if i < 3 else -1)
        by_outcome[name] = {
            "starts": int(subset.sum()),
            "model_choices": dict(Counter(ACTIONS[a] for a in learned[subset])),
            "rule_choices": dict(Counter(ACTIONS[a] for a in simple[subset])),
        }
    seen = {features(r["signals"]).tobytes() for r in train}
    return {
        "test_starts": len(test),
        "recoverable": int((best >= 0).sum()),
        "test_families": len(set(groups)),
        "test_features_identical_to_training": sum(v.tobytes() in seen for v in x),
        "policies": {k: policy_stats(a, states, best) for k, a in policies.items()},
        "by_best_feasible_action": by_outcome,
        "forecast": {
            label: {
                a: {
                    "multiclass_brier": float(brier(probs, states)[:, i].mean()),
                    "top1_correct": int(
                        (np.array(STATES)[probs[:, i].argmax(axis=1)] == states[:, i]).sum()
                    ),
                    "full_brier": float(np.mean((probs[:, i, 0] - (states[:, i] == "full")) ** 2)),
                }
                for i, a in enumerate(ACTIONS)
            }
            for label, probs in (("model", p), ("action_prior", prior))
        },
        "model_minus_rule": {
            "preferred_action_accuracy": paired_interval(
                (learned == best).astype(int) - (simple == best), best >= 0, groups
            ),
            "success_rate": paired_interval(
                (states[idx, learned] == "full").astype(int) - (states[idx, simple] == "full"),
                np.ones(len(test), dtype=bool),
                groups,
            ),
        },
    }, rows


def novel_signals_report(model, rule, splits):
    seen = {features(r["signals"]).tobytes() for s in ("train", "val") for r in splits[s]}
    novel = [r for r in splits["test"] if features(r["signals"]).tobytes() not in seen]
    if not novel:
        return {"test_starts": 0}
    report, _ = evaluate(model, rule, splits["train"], novel)
    return report


def run(dataset, out, high_tilt=None):
    if out.exists():
        raise FileExistsError(out)
    splits = read_splits(dataset)
    model, rule, tuning = fit(splits["train"], splits["val"])
    report, rows = evaluate(model, rule, splits["train"], splits["test"])
    if high_tilt is not None:
        outside = read_splits(high_tilt, ("high_tilt",))["high_tilt"]
        nominal = [r for cases in splits.values() for r in cases]
        if (
            any(abs(r["simulation"]["tilt_deg"]) > 27 for r in nominal)
            or any(not 28 <= abs(r["simulation"]["tilt_deg"]) <= 34 for r in outside)
            or {r["start_digest"] for r in outside} & {r["start_digest"] for r in nominal}
        ):
            raise ValueError("Expected disjoint, out-of-range high-tilt starts")
        report["high_tilt"], outside_rows = evaluate(model, rule, splits["train"], outside)
        report["high_tilt"]["dataset_sha256"] = hashlib.sha256(
            (high_tilt / "cases.jsonl").read_bytes()
        ).hexdigest()
        rows.extend(outside_rows)
    report.update(
        {
            "training_starts": len(splits["train"]),
            "validation_starts": len(splits["val"]),
            "validation": tuning,
            "model_min_leaf": model.min_samples_leaf,
            "rule_min_leaf": rule.min_samples_leaf,
            "rule_classes": rule.classes_.tolist(),
            "rule": export_text(rule, feature_names=feature_names(), decimals=3),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "seed": SEED,
            "dataset_sha256": hashlib.sha256((dataset / "cases.jsonl").read_bytes()).hexdigest(),
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        joblib.dump(
            {"format": FORMAT, "forest": model, "rule": rule}, stage / "model.joblib", compress=3
        )
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "example-signals.json").write_text(json.dumps(splits["test"][0]["signals"]) + "\n")
        (stage / "novel-signals.json").write_text(
            json.dumps(novel_signals_report(model, rule, splits), indent=2, allow_nan=False) + "\n"
        )
        with (stage / "decisions.jsonl").open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--high-tilt", type=Path, help="Independent high-tilt evaluation dataset")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument(
        "--signals", type=Path, required=True, help="JSON array of 80 load/travel pairs"
    )
    args = parser.parse_args()
    if args.command == "train":
        result = run(args.dataset, args.out, args.high_tilt)
        print(json.dumps(result["model_minus_rule"], indent=2))
    else:
        saved = joblib.load(args.model)
        if saved["format"] != FORMAT:
            raise ValueError("Unsupported model file")
        forest = saved["forest"]
        x = features(json.loads(args.signals.read_text()))
        p, pref = decode(forest.predict_proba(x[None]), forest.classes_)
        print(json.dumps(prediction_row(p[0], pref[0]), indent=2))


if __name__ == "__main__":
    main()
