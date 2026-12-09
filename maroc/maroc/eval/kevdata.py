"""Kev training data from counterfactual labels (maroc-label).

Every labelled decision point becomes the request SystemOnePolicy would
send there, built by the same code (DecisionPoint.to_request without the
escalate option, or the yes/no question when one action is left), plus the
label Kev's trainer expects:

- choice: the option that ends in success soonest (simulated time), so
  the target prefers a closer look only where it pays off. With
  `tolerance`, the first-listed option that succeeds within that many
  seconds of the soonest: one outcome per option is a noisy estimate, and
  a variant that is a little faster in one episode but riskier on average
  (grasp_p_flip) should not become the target;
- noul (one action left): whether that action, then the base decider,
  ends in success.

Decision points with no feasible action, or where no option succeeds, are
skipped. See Kev's README, "Fine-Tune on Your Own Data", for the format.

    maroc-kevdata build runs/labels/train/*.jsonl --out runs/kev/train.jsonl

`temperature` fits the one temperature that makes a served checkpoint's
probabilities match labelled records it did not train on (minimum
negative log-likelihood over a grid), from the raw probabilities the
server gives at temperature 1 (start it with KEV_TEMPERATURE=1); serve the
checkpoint with KEV_TEMPERATURE set to the result.

    maroc-kevdata temperature runs/kev/calib.jsonl --s1-url http://localhost:8009

`threshold` picks a gate threshold with a guarantee instead of by eye
(Learn then Test, fixed-sequence testing): on held-out labelled records,
step the threshold down from the most confident and keep going while the
95 % Clopper-Pearson upper bound on the error rate of the decisions at or
above it stays within the budget `alpha`. Below the returned threshold a
decision goes to the fallback (cascade) or is escalated. An error is a
choice other than the label, or for a yes/no question proceeding when the
label says it fails.

    maroc-kevdata threshold runs/kev/calib.jsonl --s1-url http://localhost:8009 --alpha 0.05
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from maroc.eval.score import decision_point


def training_record(rec: dict[str, Any], tolerance: float = 0.0) -> dict[str, Any] | None:
    dp = decision_point(rec)
    actions = [c for c in dp.options() if c.id != "escalate"]
    outcome = {o["id"]: o for o in rec["options"]}
    if not actions:
        return None
    if len(actions) == 1:
        req = dp.to_yes_no_request(actions[0])
        label: Any = bool(outcome[actions[0].id]["success"])
    else:
        req = dp.to_request(with_escalate=False)
        good = [c.id for c in actions if outcome[c.id]["success"]]
        if not good:
            return None
        soonest = min(outcome[cid]["sim_time"] for cid in good)
        label = next(cid for cid in good if outcome[cid]["sim_time"] <= soonest + tolerance)
    req["questions"][dp.question]["label"] = label
    return req


def _nll(rows: list[tuple[str, Any, Any]], t: float) -> float:
    """Mean negative log-likelihood of the labels at temperature t, from
    probabilities given at temperature 1."""
    total = 0.0
    for kind, p, y in rows:
        if kind == "choice":
            z = {k: math.log(max(v, 1e-12)) / t for k, v in p.items()}
            m = max(z.values())
            total -= z[y] - m - math.log(sum(math.exp(v - m) for v in z.values()))
        else:
            q = min(max(p, 1e-12), 1 - 1e-12)
            q = 1 / (1 + math.exp(-math.log(q / (1 - q)) / t))
            total -= math.log(q if y else 1 - q)
    return total / len(rows)


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def upper_bound(errors: int, n: int, delta: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound on an error rate."""
    if errors >= n:
        return 1.0
    lo, hi = errors / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_cdf(errors, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


# Thresholds tested, most conservative first; fixed in advance, as fixed-
# sequence testing requires (the observed probabilities would not do).
GRID = tuple(round(0.99 - 0.01 * i, 2) for i in range(50))


def choose_threshold(scored: list[tuple[float, bool]], alpha: float,
                     delta: float = 0.05) -> dict[str, Any]:
    """scored: (probability of the decider's choice, whether it was right)."""
    chosen = None
    for t in GRID:
        kept = [ok for p, ok in scored if p >= t]
        # Automating nothing is within any budget; otherwise test the bound.
        if kept and upper_bound(sum(not ok for ok in kept), len(kept), delta) > alpha:
            break
        chosen = t
    if chosen is None:
        return {"threshold": None, "automated": 0, "of": len(scored), "alpha": alpha}
    kept = [ok for p, ok in scored if p >= chosen]
    err = sum(not ok for ok in kept)
    if not kept:
        return {"threshold": None, "automated": 0, "of": len(scored), "alpha": alpha}
    return {"threshold": round(chosen, 4), "automated": len(kept), "of": len(scored),
            "errors": err, "error_upper_bound": round(upper_bound(err, len(kept), delta), 4),
            "alpha": alpha}


def score_records(records: list[dict[str, Any]], client) -> list[tuple[float, bool]]:
    """(probability of the decider's choice, right?) per labelled record."""
    out = []
    for r in records:
        (qid, q), = r["questions"].items()
        ask = {"state": r["state"], "questions": {qid: {k: v for k, v in q.items() if k != "label"}}}
        ans = client.ask(ask)[0]["answers"][qid]
        if q["type"] == "noul":
            out.append((float(ans["noul"]), bool(q["label"])))
        else:
            probs = {k: float(ans["probabilities"].get(k, 0.0)) for k in q["criteria"]}
            choice = max(probs, key=probs.get)
            out.append((probs[choice] / (sum(probs.values()) or 1.0), choice == q["label"]))
    return out


def fit_temperature(records: list[dict[str, Any]], client) -> dict[str, Any]:
    rows = []
    for r in records:
        (qid, q), = r["questions"].items()
        ask = {"state": r["state"], "questions": {qid: {k: v for k, v in q.items() if k != "label"}}}
        ans = client.ask(ask)[0]["answers"][qid]
        if q["type"] == "noul":
            rows.append(("noul", float(ans["noul"]), bool(q["label"])))
        else:
            probs = {k: float(ans["probabilities"].get(k, 0.0)) for k in q["criteria"]}
            rows.append(("choice", probs, q["label"]))
    grid = [math.exp(math.log(0.2) + i * (math.log(10.0) - math.log(0.2)) / 300) for i in range(301)]
    best = min(grid, key=lambda t: _nll(rows, t))
    hits = sum((max(p, key=p.get) == y) if k == "choice" else ((p >= 0.5) == y) for k, p, y in rows)
    return {"records": len(rows), "temperature": round(best, 3), "nll_at_1": round(_nll(rows, 1.0), 4),
            "nll_fitted": round(_nll(rows, best), 4), "accuracy": round(hits / len(rows), 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="labels -> Kev training records")
    b.add_argument("labels", nargs="+", help="maroc-label output files (JSONL)")
    b.add_argument("--out", required=True)
    b.add_argument("--tolerance", type=float, default=0.0,
                   help="choice label: the first-listed option that succeeds within this many "
                        "seconds of the soonest (default 0: the soonest)")
    th = sub.add_parser("threshold", help="pick a gate threshold with an error budget")
    th.add_argument("records", help="maroc-kevdata build output the checkpoint did not train on")
    th.add_argument("--alpha", type=float, default=0.05, help="error budget for automated decisions")
    th.add_argument("--delta", type=float, default=0.05, help="1 - confidence of the bound")
    th.add_argument("--s1-url", default="http://localhost:8009")
    th.add_argument("--s1-model", default="kev-latest")
    t = sub.add_parser("temperature", help="fit a temperature on held-out training records")
    t.add_argument("records", help="maroc-kevdata build output the checkpoint did not train on")
    t.add_argument("--s1-url", default="http://localhost:8009")
    t.add_argument("--s1-model", default="kev-latest")
    args = ap.parse_args(argv)
    if args.cmd == "threshold":
        from maroc.agents.systemone import SystemOneClient

        records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()]
        scored = score_records(records, SystemOneClient(args.s1_url, args.s1_model, timeout_s=600))
        print(json.dumps(choose_threshold(scored, args.alpha, args.delta)))
        return 0
    if args.cmd == "temperature":
        from maroc.agents.systemone import SystemOneClient

        records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()]
        print(json.dumps(fit_temperature(records, SystemOneClient(args.s1_url, args.s1_model,
                                                                  timeout_s=600))))
        return 0
    out, skipped, kinds = [], 0, {}
    for path in args.labels:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["kind"] != "decision":
                continue
            if "candidates" not in rec:
                ap.error(f"{path}: labels predate maroc-score/kevdata; regenerate them with maroc-label")
            r = training_record(rec, args.tolerance)
            if r is None:
                skipped += 1
                continue
            q = next(iter(r["questions"].values()))
            kinds[q["type"]] = kinds.get(q["type"], 0) + 1
            out.append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                              encoding="utf-8")
    print(f"{len(out)} records ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}); "
          f"skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
