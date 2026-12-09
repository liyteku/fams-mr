"""CLI: run tasks over a range of seeds and summarise.

    maroc-run --task handover --seeds 0-9 --out runs/m0
    maroc-run --task all --planner oracle --seeds 0-19
    maroc-run --task slip --planner llm --llm-provider ollama --llm-model qwen3:14b --seeds 0-4

An episode that raises (for example the LLM server goes away) is recorded
with status "error" and the run moves on to the next one.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import traceback
from pathlib import Path

from maroc.eval.cli_common import (
    add_llm_args,
    llm_settings,
    make_policy,
    planner_client,
)
from maroc.eval.episode import PLANNERS, run_episode
from maroc.eval.tasks import SUITES, TASKS
from maroc.orchestrator.prompt import PROMPT_VERSION
from maroc.orchestrator.review import REVIEW_VERSION, Reviewer
from maroc.trace import git_version


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 2) if values else None


def _pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    v = sorted(values)
    return round(v[max(0, math.ceil(q / 100 * len(v)) - 1)], 2)


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"]]
    ran = [r for r in rows if r["status"] != "error"]
    # Planning: wall clock with recorded latencies for cached replies (runs
    # before time_to_done have only the first plan's wall clock). Time to
    # done: planning plus execution, on the episodes that succeeded.
    plan = [r.get("planning_s", r.get("planning_wall_s", 0.0)) for r in ran]
    done = [r["total_s"] for r in ok if "total_s" in r]
    return {
        "episodes": len(rows),
        "successes": len(ok),
        "success_rate": round(len(ok) / len(rows), 3) if rows else 0.0,
        "mean_sim_time_success": _mean([r["sim_time"] for r in ok]),
        "mean_parallelism_success": _mean([r["parallelism"] for r in ok if "parallelism" in r]),
        "mean_wall_time": _mean([r.get("wall_time", 0.0) for r in ran]),
        "mean_planning_wall_s": _mean([r.get("planning_wall_s", 0.0) for r in ran]),
        "mean_planning_s": _mean(plan),
        "p50_planning_s": _pct(plan, 50),
        "p95_planning_s": _pct(plan, 95),
        "mean_total_s_success": _mean(done),
        "p50_total_s_success": _pct(done, 50),
        "p95_total_s_success": _pct(done, 95),
        "total_retries": sum(r.get("retries", 0) for r in rows),
        "total_replans": sum(r.get("replans", 0) for r in rows),
        "total_reserve_denials": sum(r.get("reserve_denials", 0) for r in rows),
        "llm_calls": sum(r.get("llm_calls", 0) for r in rows),
        "llm_cache_hits": sum(r.get("llm_cache_hits", 0) for r in rows),
        "plans_rejected": sum(r.get("plans_rejected", 0) for r in rows),
        "llm_input_tokens": sum(r.get("llm_input_tokens", 0) for r in rows),
        "llm_output_tokens": sum(r.get("llm_output_tokens", 0) for r in rows),
        "decider_escalations": sum(r.get("decider_escalations", 0) for r in rows),
        "decider_gated": sum(r.get("decider_gated", 0) for r in rows),
        "decider_fallbacks": sum(r.get("decider_fallbacks", 0) for r in rows),
        "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        **_methods(rows),
    }


def _methods(rows: list[dict]) -> dict:
    """Transfer methods of the first plans; for tasks whose instruction names
    one, how many episodes used it (success does not depend on it)."""
    used = [r["method"] for r in rows if r.get("method")]
    out = {"methods": {m: used.count(m) for m in sorted(set(used))}}
    noted = [r for r in rows if "follows_note" in r]
    if noted:
        out["follows_note"] = sum(r["follows_note"] for r in noted)
        out["successes_following_note"] = sum(r["success"] and r["follows_note"] for r in noted)
    judged = [r["follows_method"] for r in rows if r.get("follows_method") is not None]
    if judged:
        out["follows_method"] = sum(judged)
        # The P0 headline: a success counts only if the method was the one asked for.
        out["successes_as_instructed"] = sum(r["success"] and r.get("follows_method") is True
                                             for r in rows)
    return out


def _line(r: dict) -> str:
    if r["status"] == "error":
        return f"{r['task']} seed {r['seed']:3d}  error      {r['detail'].splitlines()[-1][:120]}"
    fails = ", ".join(f"{f['arm']}:{f['result']}" for f in r["failures"]) or "-"
    cached = f" ({r['llm_cache_hits']} cached)" if r.get("llm_cache_hits") else ""
    llm = (f"  llm {r['llm_calls']} calls{cached}/{r['plans_rejected']} rejected "
           f"{r['llm_latency_s']:.0f}s" if r.get("llm_calls") else "")
    par = f"  par {r['parallelism']:.2f}" if "parallelism" in r else ""
    return (f"{r['task']} seed {r['seed']:3d}  {r['status']:15s}  sim {r['sim_time']:6.2f}s{par}  "
            f"wall {r['wall_time']:6.2f}s  retries {r['retries']}  replans {r['replans']}  "
            f"denials {r['reserve_denials']:3d}{llm}  failures: {fails}")


def _translate_version() -> str:
    from maroc.orchestrator.translate import TRANSLATE_VERSION

    return TRANSLATE_VERSION


def _dialogue_version() -> str:
    from maroc.orchestrator.dialogue import DIALOGUE_VERSION

    return DIALOGUE_VERSION


def recorded_graph(root: str, task: str, seed: int) -> dict:
    """The plan a recorded episode of this task and seed ran: from
    <root>/<task>/seed_NNN/meta.json, or <root>/meta.json if root is that
    episode."""
    d = Path(root)
    for episode in (d / task / f"seed_{seed:03d}", d):
        f = episode / "meta.json"
        if f.exists():
            meta = json.loads(f.read_text())
            if meta.get("task") == task and meta.get("seed") == seed and meta.get("graph"):
                return meta["graph"]
    raise SystemExit(f"no recorded plan for {task} seed {seed} under {root}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=[*sorted(TASKS), "all", *SUITES], default="handover",
                    help="a task, a suite (l3: the planner tasks, l2: the decider tasks) or all")
    ap.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 0,3,5")
    ap.add_argument("--out", default=None, help="directory for traces (omit to keep in memory)")
    ap.add_argument("--max-time", type=float, default=120.0, help="sim seconds per episode")
    ap.add_argument("--planner", choices=PLANNERS, default="template",
                    help="template (B3 fixed plan), oracle (hand-written correct planner), llm, "
                         "dialogue (B2: the arms agree on a plan by talking, one LLM agent "
                         "per arm; same checks, repairs and dry run as llm), or translate (B4: "
                         "the LLM only writes down what the instruction asks for, as the "
                         "reviewer does, and code plans), or recorded (the plan a recorded "
                         "episode of the same task and seed ran; see --plan-from)")
    ap.add_argument("--plan-from", default=None,
                    help="recorded planner: a run directory (<task>/seed_NNN/meta.json in it "
                         "holds each plan) or one episode's directory")
    ap.add_argument("--lang", choices=("zh", "en"), default="zh", help="instruction language")
    ap.add_argument("--no-dry-run", action="store_true",
                    help="llm planner: skip the MuJoCo dry run in the plan checker")
    ap.add_argument("--max-repairs", type=int, default=3,
                    help="llm planner: rejected drafts fed back before giving up")
    ap.add_argument("--max-replans", type=int, default=2)
    ap.add_argument("--llm-speedup", type=int, default=0,
                    help="llm planner: rounds of telling the model where its accepted plan keeps "
                         "arms waiting for nothing; a revision is taken if its dry run is faster")
    ap.add_argument("--no-make-way", action="store_true",
                    help="an arm kept waiting by an idle arm does not ask it to make way")
    ap.add_argument("--early-release", action="store_true",
                    help="a step gives up its zone leases once its arm has let go and lifted "
                         "clear, not when it is back home")
    ap.add_argument("--concurrent", action="store_true",
                    help="execute plans the concurrent way: steps end where "
                         "their work ends instead of at home, an idle arm moves ahead to where "
                         "its next step happens and says so, an arm with nothing left goes "
                         "home, and a path may pass over a zone another step holds (the "
                         "collision precheck still decides)")
    ap.add_argument("--compact", action=argparse.BooleanOptionalAction, default=None,
                    help="llm planner: cut the accepted plan's 'after' lists down to what it "
                         "needs, if the dry run is then faster (default: with three or more "
                         "arms)")
    ap.add_argument("--schedule", action=argparse.BooleanOptionalAction, default=None,
                    help="llm planner: when the symbolic or ordering check turns a draft down, "
                         "search for an order of the same steps that passes every check, and "
                         "take a faster order of an accepted plan's steps (default: with three "
                         "or more arms)")
    ap.add_argument("--paraphrases", action="store_true",
                    help="run each paraphrase written for the task's cell "
                         "(maroc/eval/paraphrases.py) instead of the task's instruction, as task "
                         "<task>@pNN; strict success then needs the transfers it asks for")
    ap.add_argument("--tags", default="",
                    help="with --paraphrases: only the paraphrases whose tag starts with one of "
                         "these comma-separated prefixes (STRUCTURES: d dev, h held out, t, u and f test)")
    ap.add_argument("--no-checks", action="store_true",
                    help="llm planner, ablation: run the model's plans as written, turned down "
                         "only when the executor cannot run them (no symbolic, ordering, goal "
                         "or dry-run check, so no feedback on them)")
    add_llm_args(ap)
    args = ap.parse_args(argv)

    llm = planner_client(args) if args.planner in ("llm", "dialogue", "translate") else None
    planner_opts = {"max_tokens": args.llm_max_tokens,
                    "repair_temperature": args.llm_repair_temperature,
                    "samples": args.llm_samples,
                    "sample_temperature": args.llm_sample_temperature,
                    "reviewer": (Reviewer(llm) if llm and (args.llm_review or args.planner == "translate")
                                 else None),
                    "speedup_rounds": args.llm_speedup, "compact": args.compact,
                    "schedule": args.schedule, "checks": not args.no_checks}
    policy = make_policy(args)
    config = {"planner": args.planner,
              "policy": f"random:{args.decider_seed}" if args.decider == "random" else policy.name,
              "decider_info": policy.describe() if hasattr(policy, "describe") else None,
              "lang": args.lang,
              "llm": f"{llm.provider}:{llm.model}" if llm else None,
              "llm_settings": {**llm_settings(llm), "max_tokens": args.llm_max_tokens,
                               **({"repair_temperature": args.llm_repair_temperature}
                                  if args.llm_repair_temperature is not None else {}),
                               **({"samples": args.llm_samples,
                                   "sample_temperature": args.llm_sample_temperature}
                                  if args.llm_samples else {}),
                               **({"review": REVIEW_VERSION} if args.llm_review else {}),
                               **({"speedup_rounds": args.llm_speedup} if args.llm_speedup else {}),
                               **({"compact": args.compact} if args.compact is not None
                                  else {}),
                               **({"schedule": args.schedule} if args.schedule is not None
                                  else {}),
                               **({"checks": False} if args.no_checks else {})}
              if llm else None,
              "dry_run": not args.no_dry_run, "max_repairs": args.max_repairs,
              "max_replans": args.max_replans, "prompt_version": PROMPT_VERSION,
              **({"dialogue_version": _dialogue_version()} if args.planner == "dialogue"
                 else {}),
              **({"translate_version": _translate_version(), "review": REVIEW_VERSION}
                 if args.planner == "translate" else {}),
              **({"llm_cache": args.llm_cache, "llm_cache_only": args.llm_cache_only}
                 if llm and args.llm_cache else {}),
              **({"early_release": True} if args.early_release else {}),
              **({"make_way": False} if args.no_make_way else {}),
              **({"concurrent": True} if args.concurrent else {}),
              **({"plan_from": args.plan_from} if args.planner == "recorded" else {}),
              "code_version": git_version()}
    tasks = sorted(TASKS) if args.task == "all" else list(SUITES.get(args.task, [args.task]))
    all_ok = True
    runs = [(task, None) for task in tasks]
    if args.paraphrases:
        from maroc.eval.paraphrases import variants

        tags = tuple(t for t in args.tags.split(",") if t)
        runs = [(task, v) for task in tasks for v in variants(task)
                if not tags or v[0].startswith(tags)]
        if not runs:
            ap.error("no paraphrases are written for these tasks")
    for task, variant in runs:
        name = f"{task}@{variant[0]}" if variant else task
        rows = []
        for seed in parse_seeds(args.seeds):
            out_dir = Path(args.out) / name / f"seed_{seed:03d}" if args.out else None
            if args.decider == "random":
                policy = make_policy(args, seed)
            opts = planner_opts
            if args.planner == "recorded":
                if not args.plan_from:
                    ap.error("--planner recorded needs --plan-from")
                opts = {**planner_opts, "graph": recorded_graph(args.plan_from, task, seed)}
            try:
                r = run_episode(task, seed, planner=args.planner, policy=policy, llm=llm,
                                out_dir=out_dir, max_time=args.max_time, lang=args.lang,
                                dry_run=not args.no_dry_run, max_repairs=args.max_repairs,
                                max_replans=args.max_replans, planner_opts=opts,
                                early_release=args.early_release,
                                make_way=not args.no_make_way, concurrent=args.concurrent,
                                **({"instruction": variant[2], "name": name,
                                    "allowed": variant[3]} if variant else {}))
            except KeyboardInterrupt:
                raise
            except Exception:  # noqa: BLE001 - keep the batch going, record what broke
                r = {"task": name, "seed": seed, "success": False, "status": "error",
                     "detail": traceback.format_exc()}
            rows.append(r)
            print(_line(r), flush=True)
        summary = {"task": name, **config, **summarise(rows),
                   **({"instruction": variant[2], "instruction_lang": variant[1],
                       "allowed_transfers": (sorted(variant[3]) if variant[3] is not None
                                             else None)} if variant else {})}
        print(json.dumps(summary, indent=1, ensure_ascii=False))
        all_ok &= summary["successes"] == summary["episodes"]
        if args.out:
            out = Path(args.out) / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(
                json.dumps({"summary": summary, "episodes": rows}, indent=1, ensure_ascii=False),
                encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
