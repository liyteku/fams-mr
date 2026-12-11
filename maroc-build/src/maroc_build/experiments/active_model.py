"""Offline training and paired evaluation for the active contact fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from maroc_build.experiments.contact_model import (
    ACTIONS,
    COLUMNS,
    LEAVES,
    SEED,
    STATES,
    brier,
    decode,
    features,
    ideal,
)

METHODS = ("outcome", "direct", "rule", "cost_direct")
FAILURE_S = 5.0
SWAP_S = 1.0
PROBE_S = 0.20
FORMAT = "active-contact-v2"
SPLITS = ("train", "val", "test", "high_tilt", "half_train", "half_val", "half_test")
EVALUATION = ("test", "high_tilt", "half_test")


def load_cases(dataset, *, holdout=False, reference=None):
    protocol = json.loads((dataset / "protocol.json").read_text())
    if (
        protocol["format"] != FORMAT
        or tuple(protocol["columns"]) != COLUMNS
        or protocol["interval_s"] != 0.005
        or protocol["resolution"] != [0.05, 0.05]
        or tuple(protocol["action_order"]) != ACTIONS
        or set(protocol["groups"]) != set(EVALUATION if holdout else SPLITS)
    ):
        raise ValueError("Unexpected active fixture protocol")
    groups = defaultdict(list)
    with (dataset / "cases.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            groups[row["group"]].append(row)
    splits = {s: [] for s in protocol["groups"]}
    counts = Counter()
    starts, conditions, families = set(), set(), set()
    if reference is not None:
        with (reference / "cases.jsonl").open() as fh:
            for line in fh:
                r = json.loads(line)
                starts.add(r["start_digest"])
                if "post_probe_digest" in r:
                    starts.add(r["post_probe_digest"])
                families.add((r["dx_mm"], r["tilt_deg"]))
    for rows in groups.values():
        split = rows[0]["split"]
        counts[split] += 1
        targeted = split.startswith("half_")
        variants = {r["variant"] for r in rows}
        pose = (rows[0]["dx_mm"], rows[0]["tilt_deg"])
        if (
            len(rows) != (1 if targeted else 4)
            or len(variants) != len(rows)
            or pose in families
            or any(r["split"] != split or (r["dx_mm"], r["tilt_deg"]) != pose for r in rows)
        ):
            raise ValueError("Incomplete family or split leakage")
        families.add(pose)
        for row in rows:
            angle = abs(row["tilt_deg"])
            if not (28 <= angle <= 34 if split == "high_tilt" else angle <= 27):
                raise ValueError("Unexpected tilt range")
            condition = (row["dx_mm"], row["tilt_deg"], tuple(sorted(row["parameters"].items())))
            if condition in conditions or row["start_digest"] in starts:
                raise ValueError("Duplicate start or physical condition")
            conditions.add(condition)
            starts.add(row["start_digest"])
            half = row["initial_pull_outcome"] == row["unloaded_outcome"] == "one_sided"
            if row["half"] != half or (targeted and not half) or not row["initial_gap_mm"] >= 1:
                raise ValueError("Invalid clearance or engagement stratum")
            if row["initial_pull_outcome"] == "full":
                continue
            if row["probe_s"] != PROBE_S or row["post_probe_digest"] in starts:
                raise ValueError("Invalid post-probe start")
            starts.add(row["post_probe_digest"])
            for path in ("passive", "active"):
                if any(row[path][a]["outcome"] not in STATES for a in ACTIONS):
                    raise ValueError("Unknown recovery outcome")
            splits[split].append(row)
    if counts != protocol["groups"] or not all(splits.values()):
        raise ValueError("Incomplete split")
    return splits


def probe_features(samples):
    arr = np.asarray(samples, dtype=float)
    if arr.shape != (28, 2) or not np.isfinite(arr).all():
        raise ValueError("Expected 28 finite probe load/travel pairs")
    return (np.round(np.rint(arr / 0.05) * 0.05, 2) + 0.0).ravel()


def matrices(rows, path):
    observed = np.stack([features(r["signals"]) for r in rows])
    if path == "active":
        observed = np.column_stack(
            (observed, np.stack([probe_features(r["probe_signals"]) for r in rows]))
        )
    branch = "passive" if path == "passive" else "active"
    trials = [[r[branch][a] for a in ACTIONS] for r in rows]
    states = np.array([[t["outcome"] for t in ts] for ts in trials])
    durations = np.array([[t["fixture_s"] for t in ts] for ts in trials])
    return observed, states, durations


def cost(duration, failed, swap, failure_s=FAILURE_S, swap_s=SWAP_S):
    return duration + failure_s * failed + swap_s * swap


def fit_one(method, leaf, train):
    x, y, durations = train
    kwargs = dict(n_estimators=160, min_samples_leaf=leaf, max_features="sqrt", random_state=SEED)
    if method == "outcome":
        return ExtraTreesClassifier(**kwargs).fit(x, ["|".join(states) for states in y])
    if method == "cost_direct":
        target = cost(durations, y != "full", np.arange(3) == 2)
        return ExtraTreesRegressor(**kwargs).fit(x, target)
    labels = np.array([ideal(states) for states in y])
    keep = labels >= 0
    if method == "rule":
        estimator = DecisionTreeClassifier(max_depth=2, min_samples_leaf=leaf, random_state=SEED)
    else:
        estimator = ExtraTreesClassifier(**kwargs)
    return estimator.fit(x[keep], labels[keep])


def predict(model, method, x):
    """The runner's confidence margin uses only data available at this decision."""
    state_probs = None
    if method == "outcome":
        state_probs, _ = decode(model.predict_proba(x), model.classes_)
        # Each outcome fixes the step at which the recovery terminates.
        times = np.tile(np.array([0.78, 1.33, 1.33])[:, None], (1, len(STATES)))
        times[:, STATES.index("extraction_failed")] = 0.30
        times[:, STATES.index("clearance_lost")] = 0.55
        duration = (state_probs * times).sum(axis=2)
        score = -cost(duration, 1 - state_probs[:, :, 0], np.arange(3) == 2)
    elif method == "cost_direct":
        score = -model.predict(x)
    else:
        score = np.zeros((len(x), len(ACTIONS)))
        score[:, model.classes_] = model.predict_proba(x)
    sorted_scores = np.sort(score, axis=1)
    return score.argmax(axis=1), sorted_scores[:, -1] - sorted_scores[:, -2], state_probs


def realized(data, choices, probed):
    _, states, durations = data
    idx = np.arange(len(states))
    elapsed = durations[idx, choices] + PROBE_S * probed
    success = states[idx, choices] == "full"
    return {
        "action": choices,
        "probed": np.broadcast_to(probed, choices.shape),
        "success": success,
        "elapsed": elapsed,
        "cost": cost(elapsed, ~success, choices == 2),
    }


def select_gate(margin, passive_cost, active_cost):
    """Validation-only margin cut, including both never and always probe."""
    cuts = [-1.0, *np.quantile(margin, [0.25, 0.5, 0.75]).tolist(), None]

    def objective(cut):
        use = gate(margin, cut)
        return (np.where(use, active_cost, passive_cost).mean(), use.sum())

    return min(cuts, key=objective)


def gate(margin, cut):
    return np.ones(len(margin), dtype=bool) if cut is None else margin <= cut


def fit(train, val):
    models, tuning = {}, {}
    for path in ("passive", "active", "blind"):
        tr, va = matrices(train, path), matrices(val, path)
        for method in METHODS if path != "blind" else ("outcome",):
            key = f"{path}_{method}"
            candidates = []
            for leaf in LEAVES:
                estimator = fit_one(method, leaf, tr)
                action, _, _ = predict(estimator, method, va[0])
                loss = realized(va, action, path != "passive")["cost"].mean()
                candidates.append((float(loss), estimator))
            loss, models[key] = min(candidates, key=lambda pair: pair[0])
            tuning[key] = {"validation_cost": loss, "min_leaf": models[key].min_samples_leaf}
    cuts = {}
    before, after = matrices(val, "passive"), matrices(val, "active")
    for method in METHODS:
        a, margin, _ = predict(models[f"passive_{method}"], method, before[0])
        b, _, _ = predict(models[f"active_{method}"], method, after[0])
        cuts[method] = select_gate(
            margin, realized(before, a, False)["cost"], realized(after, b, True)["cost"]
        )
    return models, cuts, tuning


def learn_probe_value(train, models):
    """Estimate the net saving from probing from family-held-out training decisions."""
    before = matrices(train, "passive")
    after = matrices(train, "active")
    groups = [r["group"] for r in train]
    savings = {method: np.empty(len(train)) for method in METHODS}
    for fit_idx, predict_idx in GroupKFold(5).split(before[0], groups=groups):
        for path, data in (("passive", before), ("active", after)):
            tr = tuple(column[fit_idx] for column in data)
            held = tuple(column[predict_idx] for column in data)
            for method in METHODS:
                leaf = models[f"{path}_{method}"].min_samples_leaf
                estimator = fit_one(method, leaf, tr)
                choices, _, _ = predict(estimator, method, held[0])
                losses = realized(held, choices, path == "active")["cost"]
                if path == "passive":
                    savings[method][predict_idx] = losses
                else:
                    savings[method][predict_idx] -= losses
    gates = {}
    for method, target in savings.items():
        if method == "rule":
            regressor = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=SEED)
        else:
            regressor = ExtraTreesRegressor(
                n_estimators=160, min_samples_leaf=20, random_state=SEED
            )
        gates[method] = regressor.fit(before[0], target)
    return gates


def infer(bundle, signals, probe=None, mode="selective"):
    """Two-step outcome policy. Request a probe before accepting its measurements."""
    x = features(signals)[None]
    action, margin, probs = predict(bundle["models"]["passive_outcome"], "outcome", x)
    if mode == "selective":
        request = bool(bundle["gates"]["outcome"].predict(x)[0] > 0)
    elif mode == "adaptive":
        request = bool(gate(margin, bundle["cuts"]["outcome"])[0])
    elif mode in ("always", "never"):
        request = mode == "always"
    else:
        raise ValueError("Unknown probing mode")
    if request and probe is None:
        return {"next": "probe"}
    if not request and probe is not None:
        raise ValueError("This decision does not request a probe")
    if request:
        x = np.column_stack((x, probe_features(probe)[None]))
        action, _, probs = predict(bundle["models"]["active_outcome"], "outcome", x)
    return {
        "next": ACTIONS[action[0]],
        "probed": request,
        "predictions": {
            a: dict(zip(STATES, p.tolist(), strict=True))
            for a, p in zip(ACTIONS, probs[0], strict=True)
        },
    }


def summarize(result, passive_best, active_best):
    chosen = result["action"]
    best = np.where(result["probed"], active_best, passive_best)
    return {
        "seated": int(result["success"].sum()),
        "probes": int(result["probed"].sum()),
        "swaps": int((chosen == 2).sum()),
        "preferred_matches": int((best == chosen).sum()),
        "recoverable_on_path": int((best >= 0).sum()),
        "mean_elapsed_s": float(result["elapsed"].mean()),
        "mean_cost_s": float(result["cost"].mean()),
        "sensitivity_s": {
            f"failure_{f}_swap_{s}": float(
                cost(result["elapsed"], ~result["success"], chosen == 2, f, s).mean()
            )
            for f, s in ((2, 1), (10, 1), (5, 0), (5, 2))
        },
    }


def contrasts(results, groups):
    """Resample whole families, keeping the denominator in units of starts."""
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    draws = np.random.default_rng(SEED).integers(len(counts), size=(5000, len(counts)))
    n = counts[draws].sum(axis=1)

    def interval(delta):
        totals = np.bincount(idx, weights=delta)
        bootstrap = totals[draws].sum(axis=1) / n
        return {
            "mean": float(delta.mean()),
            "family_95pct": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }

    pairs = [
        ("active_outcome", "passive_outcome"),
        ("active_outcome", "blind_outcome"),
        ("adaptive_outcome", "passive_outcome"),
        ("adaptive_outcome", "fixed_replace"),
        ("adaptive_outcome", "fixed_realign"),
        ("selective_outcome", "passive_outcome"),
        ("selective_outcome", "active_outcome"),
        ("selective_outcome", "fixed_realign"),
        ("selective_outcome", "fixed_replace"),
    ]
    for method in ("direct", "rule", "cost_direct"):
        for path in ("passive", "active", "adaptive", "selective"):
            pairs.append((f"{path}_outcome", f"{path}_{method}"))
        pairs.append(("adaptive_outcome", f"passive_{method}"))
        pairs.append(("selective_outcome", f"passive_{method}"))
    return {
        f"{left}_minus_{right}": {
            "cost_s": interval(results[left]["cost"] - results[right]["cost"]),
            "success": interval(results[left]["success"].astype(int) - results[right]["success"]),
        }
        for left, right in pairs
    }


def evaluate(bundle, rows):
    before, after = matrices(rows, "passive"), matrices(rows, "active")
    results, forecasts, scores = {}, {}, {}
    for i, action in enumerate(ACTIONS):
        results[f"fixed_{action}"] = realized(before, np.full(len(rows), i), False)
    for method in METHODS:
        for path, data in (("passive", before), ("active", after), ("blind", after)):
            key = f"{path}_{method}"
            if key not in bundle["models"]:
                continue
            x = before[0] if path == "blind" else data[0]
            choices, margin, probs = predict(bundle["models"][key], method, x)
            results[key] = realized(data, choices, path != "passive")
            if path == "passive":
                use = gate(margin, bundle["cuts"][method])
            if probs is not None:
                forecasts[path] = probs
                scores[path] = dict(
                    zip(ACTIONS, brier(probs, data[1]).mean(axis=0).tolist(), strict=True)
                )
        passive, active = results[f"passive_{method}"], results[f"active_{method}"]
        results[f"adaptive_{method}"] = {k: np.where(use, active[k], passive[k]) for k in passive}
        probe = bundle["gates"][method].predict(before[0]) > 0
        results[f"selective_{method}"] = {
            k: np.where(probe, active[k], passive[k]) for k in passive
        }

    best = [np.array([ideal(s) for s in data[1]]) for data in (before, after)]
    groups = [r["group"] for r in rows]
    report = {
        "starts": len(rows),
        "families": len(set(groups)),
        "stable_one_sided": sum(r["half"] for r in rows),
        "initial_pull": dict(Counter(r["initial_pull_outcome"] for r in rows)),
        "outcome_brier": scores,
        "policies": {k: summarize(v, *best) for k, v in results.items()},
        "paired": contrasts(results, groups),
    }
    decisions = []
    for i, row in enumerate(rows):
        decisions.append(
            {
                "group": row["group"],
                "variant": row["variant"],
                "outcome_probabilities": {k: v[i].tolist() for k, v in forecasts.items()},
                "policies": {
                    key: {
                        "probe": bool(v["probed"][i]),
                        "action": ACTIONS[v["action"][i]],
                        "seated": bool(v["success"][i]),
                        "cost_s": float(v["cost"][i]),
                    }
                    for key, v in results.items()
                },
            }
        )
    return report, decisions


def run(dataset, out, holdout=None):
    if out.exists():
        raise FileExistsError(out)
    splits = load_cases(dataset)
    train = splits["train"] + splits["half_train"]
    val = splits["val"] + splits["half_val"]
    models, cuts, tuning = fit(train, val)
    bundle = {
        "format": FORMAT,
        "models": models,
        "cuts": cuts,
        "gates": learn_probe_value(train, models),
    }
    report = {
        "format": FORMAT,
        "states": STATES,
        "actions": ACTIONS,
        "seed": SEED,
        "cost_s": {"failure": FAILURE_S, "swap": SWAP_S, "probe": PROBE_S},
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "dataset_sha256": hashlib.sha256((dataset / "cases.jsonl").read_bytes()).hexdigest(),
        "split_counts_after_screening": {k: len(v) for k, v in splits.items()},
        "tuning": tuning,
        "probe_below_margin": cuts,
    }
    seen = {features(r["signals"]).tobytes() for r in train + val}
    decisions = []
    for name in EVALUATION:
        report[name], rows = evaluate(bundle, splits[name])
        decisions.extend(rows)
    if holdout is not None:
        confirmation = load_cases(holdout, holdout=True, reference=dataset)
        report["confirmation"] = {
            "dataset_sha256": hashlib.sha256((holdout / "cases.jsonl").read_bytes()).hexdigest()
        }
        for name in EVALUATION:
            report["confirmation"][name], rows = evaluate(bundle, confirmation[name])
            decisions.extend(rows)
    for name, subset in {
        "stall": [r for r in splits["test"] if r["initial_loaded_stall"]],
        "offset": [r for r in splits["test"] if abs(r["dx_mm"]) >= 1.8],
        "novel": [r for r in splits["test"] if features(r["signals"]).tobytes() not in seen],
    }.items():
        if subset:
            report[name], _ = evaluate(bundle, subset)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        joblib.dump(bundle, stage / "model.joblib", compress=3)
        example = next(
            (
                r
                for r, decision in zip(splits["test"], decisions, strict=False)
                if decision["policies"]["selective_outcome"]["probe"]
            ),
            splits["test"][0],
        )
        for key in ("signals", "probe_signals"):
            (stage / f"example-{key}.json").write_text(json.dumps(example[key]) + "\n")
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        with (stage / "decisions.jsonl").open("w") as fh:
            for row in decisions:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--holdout", type=Path)
    predict_cmd = commands.add_parser("predict")
    predict_cmd.add_argument("--model", type=Path, required=True)
    predict_cmd.add_argument("--signals", type=Path, required=True)
    predict_cmd.add_argument("--probe", type=Path)
    predict_cmd.add_argument(
        "--mode", choices=("selective", "adaptive", "always", "never"), default="selective"
    )
    args = parser.parse_args()
    if args.command == "train":
        report = run(args.dataset, args.out, args.holdout)
        for name in EVALUATION:
            print(name, report.get("confirmation", report)[name]["policies"]["selective_outcome"])
    else:
        bundle = joblib.load(args.model)
        if bundle["format"] != FORMAT:
            raise ValueError("Incompatible model format")
        probe = json.loads(args.probe.read_text()) if args.probe else None
        print(
            json.dumps(
                infer(bundle, json.loads(args.signals.read_text()), probe, args.mode), indent=2
            )
        )


if __name__ == "__main__":
    main()
