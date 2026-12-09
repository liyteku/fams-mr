"""Counterfactual labels for the arm decisions (P3): what would have happened
had an arm chosen differently at one decision point.

The simulation is deterministic and pose-estimate noise comes from streams
shared across deciders, so replaying an episode with the same choices
reproduces it exactly. For every decision point of a base run, the episode
is replayed with the base choices up to that point, another option at it,
and a fresh copy of the base decider afterwards; the outcome labels that
option. A label therefore means "choose this here, then carry on as the
base decider would".

Each output line (JSONL) is one decision point: the decision text and every
option with its outcome. A summary line per seed follows its decisions.

    maroc-label --task glare --planner template --rule-look-mm 5 --seeds 0-49 --out runs/labels/glare.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from maroc.agents.base import Decision, DecisionPoint, Policy
from maroc.eval.cli_common import add_llm_args, make_policy
from maroc.eval.episode import run_episode
from maroc.eval.run import parse_seeds
from maroc.eval.tasks import SUITES, TASKS
from maroc.trace import git_version


class Diverged(RuntimeError):
    """A replay met a decision point the base run did not have."""


class Replay:
    """Make the given choices at the first decision points, then defer to
    `then`; record every decision point seen."""

    def __init__(self, choices: list[str], then: Policy,
                 expect: list[tuple[str, str, str]] | None = None):
        self.choices, self.then, self.expect = list(choices), then, expect or []
        self.name = then.name
        self.seen: list[tuple[DecisionPoint, Decision]] = []

    def decide(self, dp: DecisionPoint) -> Decision:
        i = len(self.seen)
        if i < len(self.expect) and (dp.arm, dp.node, dp.question) != self.expect[i]:
            raise Diverged(f"decision {i}: expected {self.expect[i]}, got "
                           f"{(dp.arm, dp.node, dp.question)}")
        if i < len(self.choices):
            c = self.choices[i]
            if c not in {o.id for o in dp.options()}:
                raise Diverged(f"decision {i}: {c!r} is not an option here")
            d = Decision(c, source=f"replay+{self.then.name}", escalate=c == "escalate")
        else:
            d = self.then.decide(dp)
        self.seen.append((dp, d))
        return d


def _outcome(r: dict[str, Any]) -> dict[str, Any]:
    """A label: success, and for a task with a planner's note, also holding
    the end the note asks for (otherwise every grasp of tape succeeds)."""
    out = {"success": r["success"] and r.get("follows_note", True), "status": r["status"],
           "sim_time": r["sim_time"]}
    if "follows_note" in r:
        out["task_success"], out["follows_note"] = r["success"], r["follows_note"]
    return out


def label_seed(task: str, seed: int, planner: str, make: Callable[[], Policy],
               max_time: float = 120.0) -> list[dict[str, Any]]:
    """Records for one seed: one per decision point of the base run, then a
    summary of the seed."""
    base = Replay([], make())
    r0 = run_episode(task, seed, planner=planner, policy=base, max_time=max_time)
    choices = [d.choice for _, d in base.seen]
    keys = [(dp.arm, dp.node, dp.question) for dp, _ in base.seen]
    records = []
    for i, (dp, d) in enumerate(base.seen):
        options = []
        for c in dp.options():
            if c.id == d.choice:
                out = {**_outcome(r0), "base": True}
            else:
                branch = Replay([*choices[:i], c.id], make(), expect=keys[:i])
                try:
                    out = _outcome(run_episode(task, seed, planner=planner, policy=branch,
                                               max_time=max_time))
                except Diverged as e:
                    out = {"success": None, "status": "diverged", "detail": str(e)}
            options.append({"id": c.id, "description": c.description, **out})
        records.append({"kind": "decision", "task": task, "seed": seed, "planner": planner,
                        "decider": base.name, "index": i, "arm": dp.arm, "node": dp.node,
                        "question": dp.question, "instructions": dp.instructions,
                        "state_text": dp.state_text, "base_choice": d.choice,
                        "ruled_out": [c.id for c in dp.candidates if not c.feasible],
                        # Every candidate, so the decision point can be rebuilt
                        # and any decider scored offline (maroc-score).
                        "candidates": [{"id": c.id, "description": c.description,
                                        "feasible": c.feasible,
                                        "params": {k: v for k, v in c.params.items()
                                                   if isinstance(v, (bool, int, float, str))}}
                                       for c in dp.candidates],
                        "request": dp.to_request(), "options": options})
    # Solved in hindsight: the base run, or one changed decision, succeeds.
    hindsight = r0["success"] or any(o["success"] for rec in records for o in rec["options"])
    records.append({"kind": "seed", "task": task, "seed": seed, "planner": planner,
                    "decider": base.name, "decisions": len(records),
                    "base": _outcome(r0), "one_change_solves": hindsight})
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=[*sorted(TASKS), *SUITES], default="glare")
    ap.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 0,3,5")
    ap.add_argument("--planner", choices=("template", "oracle"), default="template",
                    help="labels are for the arm decisions, so the plan is fixed")
    ap.add_argument("--max-time", type=float, default=120.0)
    ap.add_argument("--out", required=True, help="JSONL file to write")
    add_llm_args(ap)
    args = ap.parse_args(argv)
    if args.decider == "random":
        ap.error("labels need a deterministic base decider (the continuation must be repeatable)")
    tasks = list(SUITES.get(args.task, [args.task]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    version = git_version()
    with out.open("w", encoding="utf-8") as f:
        for task in tasks:
            for seed in parse_seeds(args.seeds):
                recs = label_seed(task, seed, args.planner, lambda: make_policy(args), args.max_time)
                for rec in recs:
                    f.write(json.dumps({**rec, "code_version": version}, ensure_ascii=False) + "\n")
                s = recs[-1]
                flipped = sum(o["success"] != s["base"]["success"] and o["success"] is not None
                              for r in recs[:-1] for o in r["options"])
                print(f"{task} seed {seed:3d}  base {s['base']['status']:12s} decisions "
                      f"{s['decisions']:2d}  options that change the outcome {flipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
