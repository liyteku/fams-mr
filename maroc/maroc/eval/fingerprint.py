"""Regression fingerprints: what the hand-written planners do on fixed seeds.

The oracle and template plans are fixed and the simulation is
deterministic, so these results change only when the code that runs a plan
changes: skills, motion, coordination, layouts. A change meant to leave the
old tasks alone (most are) shows here at once, before any LLM run; one meant
to move them shows what moved. The random decider takes the candidates the
rule never picks (CLAUDE.md: rerun with --decider random after changing
skills or candidates).

tests/test_fingerprint.py compares a fresh run with the recorded one. After
a change meant to move these, record them again and say in the commit what
moved:

    python -m maroc.eval.fingerprint            # compare with the record
    python -m maroc.eval.fingerprint --write    # record the current results
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from maroc.agents.rule import RandomPolicy, RulePolicy
from maroc.assets import REPO_ROOT
from maroc.eval.episode import run_episode
from maroc.eval.tasks import TASKS

FILE = REPO_ROOT / "tests" / "data" / "fingerprint.json"
FIELDS = ("status", "sim_time", "retries", "replans", "reserve_denials", "decisions")


def cases() -> list[tuple[str, str, str, int]]:
    """(task, planner, decider, seed)."""
    out = []
    for task in sorted(TASKS):
        out += [(task, "oracle", "rule", 0), (task, "oracle", "rule", 1),
                (task, "template", "rule", 0), (task, "oracle", "random", 0)]
    return out


def run_case(task: str, planner: str, decider: str, seed: int) -> dict[str, Any]:
    policy = RulePolicy() if decider == "rule" else RandomPolicy(seed)
    r = run_episode(task, seed, planner=planner, policy=policy)
    out = {k: r[k] for k in FIELDS}
    out["failures"] = [f"{f['arm']}:{f['result']}" for f in r["failures"]]
    return out


def fingerprint() -> dict[str, dict[str, Any]]:
    return {" ".join(map(str, c)): run_case(*c) for c in cases()}


def differences(old: dict, new: dict) -> list[str]:
    return [f"{k}: {old.get(k)} -> {new.get(k)}" for k in sorted(set(old) | set(new))
            if old.get(k) != new.get(k)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="record the current results")
    args = ap.parse_args(argv)
    new = fingerprint()
    if args.write:
        FILE.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"recorded {len(new)} cases in {FILE.relative_to(REPO_ROOT)}")
        return 0
    diff = differences(json.loads(FILE.read_text(encoding="utf-8")), new)
    print("\n".join(diff) if diff else f"all {len(new)} cases as recorded")
    return 1 if diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
