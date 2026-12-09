"""Score a decider offline against counterfactual labels (maroc-label).

Each labelled decision point is rebuilt as it was and handed to the decider
with its real `decide`, so a System One server (Kev, Jev) gets exactly the
request it would get in an episode, gate included. No simulation runs: the
labels already say how each option ends (choose it here, then carry on as
the base decider would).

Per decision point the output (JSONL) holds the decider's choice, its
probability and whether the labels say the choice succeeds; the summary
gives success of the choices by decision type and, for deciders with
probabilities, how many decisions a confidence gate would leave to the
decider at each threshold and how many of those fail.

    maroc-score runs/labels/glare-rule-look5.jsonl --decider systemone --s1-url http://localhost:8009 --out runs/labels/kev-0.8b-scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from maroc.agents.base import Candidate, DecisionPoint
from maroc.eval.cli_common import add_llm_args, make_policy

GATES = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def decision_point(rec: dict[str, Any]) -> DecisionPoint:
    """The decision point a label record was made at, as the agent built it
    (with the escalate candidate the agent always adds)."""
    cands = [Candidate(c["id"], c["description"], c["feasible"], dict(c.get("params", {})))
             for c in rec["candidates"]]
    return DecisionPoint(rec["arm"], rec["node"], rec["question"], rec["instructions"],
                         rec["state_text"], cands)


def kind(rec: dict[str, Any]) -> str:
    """A label for grouping: A's pick decision by view and look, else arm and question."""
    if (rec["arm"], rec["question"]) == ("A", "act") and "Pick up" in rec["instructions"]:
        ins = rec["instructions"]
        view = next((v for v in ("clear", "dim", "glare") if v in ins), "-")
        m = re.search(r"after (\d+) closer", ins)
        look = 1 + int(m.group(1)) if m else 1
        return f"A pick {view} look{look}"
    return f"{rec['arm']} {rec['question']}"


def score(records: list[dict[str, Any]], policy) -> list[dict[str, Any]]:
    rows = []
    for rec in records:
        if rec["kind"] != "decision" or "candidates" not in rec:
            continue
        d = policy.decide(decision_point(rec))
        by = {o["id"]: o for o in rec["options"]}
        chosen = d.info.get("gated_choice", d.choice)   # what it would do, gate aside
        ok = by[chosen]["success"] if chosen in by else None
        fastest = min((o for o in rec["options"] if o["success"]), key=lambda o: o["sim_time"],
                      default=None)
        rows.append({"seed": rec["seed"], "index": rec["index"], "kind": kind(rec),
                     "choice": chosen, "p": d.info.get("p_choice"), "ok": ok,
                     "base": rec["base_choice"], "base_ok": by[rec["base_choice"]]["success"],
                     "fastest": fastest["id"] if fastest else None,
                     "latency_s": d.info.get("latency_s")})
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, list] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    out = {"decisions": len(rows),
           "choice_succeeds": sum(r["ok"] is True for r in rows),
           "base_choice_succeeds": sum(r["base_ok"] is True for r in rows),
           "by_kind": {k: {"n": len(v), "choice_succeeds": sum(r["ok"] is True for r in v),
                           "base_succeeds": sum(r["base_ok"] is True for r in v),
                           "fastest": sum(r["choice"] == r["fastest"] for r in v),
                           "choices": dict(sorted({c: sum(r["choice"] == c for r in v)
                                                   for c in {r["choice"] for r in v}}.items()))}
                       for k, v in sorted(by_kind.items())}}
    # Points with no feasible action escalate without asking, so they have no p.
    asked = [r for r in rows if r["p"] is not None]
    if asked:
        out["gate"] = {f"{t:g}": {"asked": len(asked),
                                  "left_to_decider": sum(r["p"] >= t for r in asked),
                                  "of_those_fail": sum(r["p"] >= t and r["ok"] is False for r in asked)}
                       for t in GATES}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", help="maroc-label output (JSONL)")
    ap.add_argument("--out", help="JSONL file for the per-decision scores")
    add_llm_args(ap)
    args = ap.parse_args(argv)
    records = [json.loads(line) for line in Path(args.labels).read_text(encoding="utf-8").splitlines()]
    if not any("candidates" in r for r in records if r["kind"] == "decision"):
        ap.error("these labels predate maroc-score; regenerate them with maroc-label")
    policy = make_policy(args)
    rows = score(records, policy)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"decider": policy.name, **summary(rows)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
