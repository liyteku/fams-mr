"""CLI: the planner's reply cache (maroc/llm/cache.py).

    maroc-cache stats runs/llm-cache.sqlite
    maroc-cache import runs/llm-cache.sqlite runs/m3/swap3-SR-test runs/m3/relay3-v6-SR-test

`import` reads the planner's requests and replies back out of finished
runs, so that a later run asking the same things (a rerun, or an ablation
that leaves a layer of the planner out: its calls are a prefix of the full
planner's) is answered from the file.

A trace holds each call's last message and its reply. The rest of the
request follows from the run: the conversation before a call from the calls
before it (a repair sees every draft and rejection before it, a fresh draft
only the request), and the system prompt, the plan schema and the
reviewer's request (which the trace does not keep) from the code at the
run's commit, run in a clean checkout of that commit; where that code words
the system prompt and the schema for the cell (l3-v13 on: a cell's own
skills, bricks, rails), for each episode's cell. A run made from uncommitted
code is not imported.

The model's digest and the server version in the key are today's: the
import takes the replies to be those today's server gives. A request two
runs both asked with different replies is reported as a conflict (and the
first reply kept); rerunning a run from the cache alone (`maroc-run
--llm-cache FILE --llm-cache-only`) checks the whole chain.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

from maroc.assets import REPO_ROOT
from maroc.llm import make_client
from maroc.llm.cache import ReplyCache, client_identity, request_key
from maroc.trace import _jsonable

# Run in a checkout of the run's commit: what that code put around the
# messages the trace keeps.
_PROBE = r"""
import inspect, json, sys
asked = json.loads(sys.stdin.read())
want, cells = asked["reviews"], asked["cells"]
from maroc.orchestrator.prompt import SYSTEM_PROMPT
from maroc.orchestrator.plan import PLAN_SCHEMA
out = {"system": SYSTEM_PROMPT, "schema": PLAN_SCHEMA, "reviews": [], "cells": []}
try:
    from maroc.orchestrator.prompt import system_prompt
    from maroc.orchestrator.plan import plan_schema
    from maroc.eval.tasks import TASKS
    from maroc.sim.scene import build_scene
    worded = "world" in inspect.signature(system_prompt).parameters
except ImportError:
    worded = False
if worded:
    from maroc.orchestrator.checks import World
    from maroc.perception.predicates import PredicateEngine
    from maroc.sim.reach import reach_maps_for_scene
    for task, seed in cells:
        scene = build_scene(TASKS[task].layout(seed))
        reach = reach_maps_for_scene(scene)
        world = World(scene, PredicateEngine(scene, reach), reach)
        out["cells"].append({"task": task, "seed": seed, "system": system_prompt(world),
                             "schema": plan_schema(scene)})
if want:
    try:
        from maroc.orchestrator.review import REVIEW_SYSTEM, Cell, Reviewer, review_request, review_schema
        from maroc.eval.tasks import TASKS
        from maroc.orchestrator.checks import World
        from maroc.perception.predicates import PredicateEngine
        from maroc.sim.reach import reach_maps_for_scene
        from maroc.sim.scene import build_scene, config_to_dict
        try:
            from maroc.orchestrator.review import review_system
        except ImportError:
            review_system = lambda cell: REVIEW_SYSTEM
        out["review_system"] = REVIEW_SYSTEM
        out["review_max_tokens"] = inspect.signature(Reviewer).parameters["max_tokens"].default
        for task, seed, instruction in want:
            scene = build_scene(TASKS[task].layout(seed))
            reach = reach_maps_for_scene(scene)
            cell = Cell.from_world(World(scene, PredicateEngine(scene, reach), reach))
            again = ("again" in inspect.signature(review_request).parameters
                     and review_request(instruction, cell, True))
            out["reviews"].append({"task": task, "seed": seed, "system": review_system(cell),
                                   "text": review_request(instruction, cell),
                                   "text_again": again,
                                   "schema": review_schema(cell),
                                   "layout": config_to_dict(scene.cfg)})
    except Exception as e:  # an older reviewer: its requests held the plan
        out["review_error"] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


def checkout(sha: str) -> Path:
    """A clean checkout of a commit, made once under runs/worktrees/."""
    wt = REPO_ROOT / "runs" / "worktrees" / sha
    if not wt.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(wt), sha], cwd=REPO_ROOT,
                       check=True, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=wt, capture_output=True,
                            text=True, check=True).stdout.strip()
    if status:
        raise SystemExit(f"{wt} has local changes; remove it (git worktree remove) and retry")
    return wt


def probe(sha: str, reviews: list[tuple[str, int, str]],
          cells: list[tuple[str, int]] = ()) -> dict[str, Any]:
    env = {**os.environ, "MAROC_MENAGERIE": os.environ.get(
        "MAROC_MENAGERIE", str(REPO_ROOT / "third_party" / "mujoco_menagerie"))}
    p = subprocess.run([sys.executable, "-c", _PROBE], cwd=checkout(sha), env=env,
                       input=json.dumps({"reviews": reviews, "cells": list(cells)}),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"reading the prompt at {sha} failed:\n{p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def reply_of(e: dict[str, Any]) -> dict[str, Any]:
    if e.get("truncated"):
        return {"truncated": e["error"], "output_tokens": e.get("output_tokens"),
                "latency_s": e.get("latency_s") or 0.0}
    return {"text": e["reply"], "model": e.get("model"), "input_tokens": e.get("input_tokens"),
            "output_tokens": e.get("output_tokens"), "latency_s": e.get("latency_s") or 0.0,
            "thinking": e.get("thinking") or ""}


def planner_calls(events: list[dict[str, Any]], sample_temperature: float = 0.7,
                  repair_temperature: float | None = None
                  ) -> list[tuple[list[dict], dict, dict]]:
    """(messages, sampling, event) of each plan and replan call that got a
    reply, rebuilt as LLMPlanner._loop sends them. The sampling follows from
    the run's settings and the request, as the planner sets it (traces
    before cache_hit kept none for cut-off calls); where the trace has it,
    it must agree."""
    out = []
    conv: list[dict] | None = None
    last: dict | None = None
    # l3-v26: a repair set aside (going back to an earlier check) makes the
    # next call carry on from the furthest draft's conversation instead.
    sent: dict[int, tuple[list[dict], dict]] = {}
    back_to: int | None = None
    for e in events:
        if e["type"] == "set_aside" and e.get("purpose") in ("plan", "replan"):
            back_to = e["back_to"]
            continue
        if e["type"] != "llm_call" or e.get("purpose") not in ("plan", "replan"):
            continue
        if not e.get("ok") and not e.get("truncated"):
            conv = last = None              # a failed call ends the loop
            continue
        if "sample" in e:                    # a fresh draft: the request alone
            if conv is None or e["request"] != conv[0]["content"]:
                raise ValueError(f"fresh draft {e['attempt']} does not repeat the request")
            sampling = {"temperature": sample_temperature,
                        "seed": zlib.crc32(f"sample{e['sample']}:{conv[0]['content']}".encode())}
            messages = [conv[0]]
        else:
            if e["attempt"] == 0:
                conv = [{"role": "user", "content": e["request"]}]
                sent = {}
            elif back_to is not None:
                if back_to not in sent:
                    raise ValueError(f"call {e['attempt']} goes back to call {back_to}, "
                                     "which is not in the trace")
                base, base_e = sent[back_to]
                conv = base + ([] if base_e.get("truncated")
                               else [{"role": "assistant", "content": base_e["reply"]}])
                conv = conv + [{"role": "user", "content": e["request"]}]
                back_to = None
            else:
                if conv is None or last is None or last["attempt"] != e["attempt"] - 1:
                    raise ValueError(f"call {e['attempt']} of a {e['purpose']} follows no call")
                if not last.get("truncated"):
                    conv = conv + [{"role": "assistant", "content": last["reply"]}]
                conv = conv + [{"role": "user", "content": e["request"]}]
            sampling = {}
            if e["attempt"] > 0 and repair_temperature is not None:
                sampling = {"temperature": repair_temperature,
                            "seed": zlib.crc32(f"{e['attempt']}:{conv[0]['content']}".encode())}
            messages = conv
            last = e
            sent[e["attempt"]] = (conv, e)
        recorded = {k: e[f"sampling_{k}"] for k in ("temperature", "seed")
                    if f"sampling_{k}" in e}
        if recorded and recorded != sampling:
            raise ValueError(f"call {e['attempt']} was sampled with {recorded}, not {sampling}")
        out.append((messages, sampling, e))
    return out


def episodes(run: Path) -> list[Path]:
    return sorted(p.parent for p in run.glob("*/seed_*/events.jsonl"))


def run_settings(run: Path, task: str, fallback: Path | None) -> dict[str, Any]:
    f = run / task / "summary.json"
    if not f.exists():
        f = fallback
    if f is None or not f.exists():
        raise SystemExit(f"{run / task} has no summary.json: give one with --settings-from")
    return json.loads(f.read_text())["summary"]


def import_runs(cache: ReplyCache, runs: list[Path], fallback: Path | None = None
                ) -> dict[str, Any]:
    stats: Counter = Counter()
    conflicts: list[str] = []
    # Group episodes by (commit, client): one checkout and one probe each.
    groups: dict[tuple, list[tuple[Path, dict, list]]] = {}
    for run in runs:
        for ep in episodes(run):
            task = ep.parent.name
            s = run_settings(run, task, fallback)
            sha = s["code_version"]
            if sha.endswith("-dirty") or sha == "unknown":
                stats["skipped (uncommitted code)"] += 1
                continue
            if s.get("planner") != "llm" or not s.get("llm"):
                continue
            events = [json.loads(x) for x in (ep / "events.jsonl").read_text().splitlines()]
            key = (sha, s["llm"], json.dumps(s["llm_settings"], sort_keys=True))
            groups.setdefault(key, []).append((ep, s, events))
    for (sha, llm, _), eps in groups.items():
        s = eps[0][1]
        provider, model = llm.split(":", 1)
        settings = {k: v for k, v in s["llm_settings"].items()
                    if k in ("think", "num_ctx", "temperature", "json_mode", "effort")}
        identity = client_identity(make_client(provider, model, **settings))
        max_tokens = s["llm_settings"].get("max_tokens", 16000)
        reviewed = [(ep.parent.name, json.loads((ep / "meta.json").read_text())["seed"],
                     json.loads((ep / "meta.json").read_text())["instruction"])
                    for ep, _, events in eps
                    if any(e["type"] == "llm_call" and e.get("purpose") == "review"
                           and e.get("ok") for e in events)]
        seeds = sorted({(ep.parent.name, json.loads((ep / "meta.json").read_text())["seed"])
                        for ep, _, _ in eps})
        code = probe(sha, reviewed, seeds)
        reviews = {(r["task"], r["seed"]): r for r in code["reviews"]}
        worded = {(c["task"], c["seed"]): c for c in code.get("cells", [])}

        def keep(where: str, kind: str, parts: tuple, reply: dict) -> None:
            k = request_key(identity, *parts)
            if cache.put(k, reply, identity, source=f"trace:{where.split('/seed_')[0]}"):
                stats[f"imported {kind}"] += 1
                return
            have = cache.get(k)
            if have.get("text") == reply.get("text") and \
                    have.get("truncated") == reply.get("truncated"):
                stats[f"already there {kind}"] += 1
            else:
                stats["conflicts"] += 1
                conflicts.append(where)

        for ep, _, events in eps:
            where = str(ep.relative_to(REPO_ROOT) if ep.is_relative_to(REPO_ROOT) else ep)
            try:
                calls = planner_calls(events, s["llm_settings"].get("sample_temperature", 0.7),
                                      s["llm_settings"].get("repair_temperature"))
            except ValueError as e:
                stats["skipped (trace does not add up)"] += 1
                conflicts.append(f"{where}: {e}")
                continue
            meta = json.loads((ep / "meta.json").read_text())
            cell = worded.get((ep.parent.name, meta["seed"]), code)
            for messages, sampling, e in calls:
                keep(f"{where} {e['purpose']} {e['attempt']}", e["purpose"],
                     (cell["system"], messages, cell["schema"], max_tokens,
                      sampling.get("temperature"), sampling.get("seed")), reply_of(e))
            for e in events:
                if not (e["type"] == "llm_call" and e.get("purpose") == "review" and e.get("ok")):
                    continue
                r = reviews.get((ep.parent.name, meta["seed"]))
                if r is None:
                    stats["reviews skipped (older reviewer)"] += 1
                    continue
                if _jsonable(r["layout"]) != meta["layout"]:
                    stats["reviews skipped (layout differs)"] += 1
                    continue
                text = r.get("text_again") if e.get("again") else r["text"]
                if not text:
                    stats["reviews skipped (asked again by older code)"] += 1
                    continue
                keep(f"{where} review", "review",
                     (r.get("system", code["review_system"]),
                      [{"role": "user", "content": text}],
                      r["schema"], code["review_max_tokens"], None, None),
                     {"text": e["reply"], "model": e.get("model"),
                      "input_tokens": e.get("input_tokens"),
                      "output_tokens": e.get("output_tokens"),
                      "latency_s": e.get("latency_s") or 0.0, "thinking": ""})
        if "review_error" in code and reviewed:
            stats["reviews skipped (older reviewer)"] += len(reviewed)
    return {**stats, "conflict_list": conflicts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stats", help="replies kept, by source")
    st.add_argument("cache")
    im = sub.add_parser("import", help="read the planner's calls back out of finished runs")
    im.add_argument("cache")
    im.add_argument("runs", nargs="+", help="maroc-run --out directories")
    im.add_argument("--settings-from", type=Path,
                    help="a summary.json whose run settings stand for runs that have none")
    args = ap.parse_args(argv)
    cache = ReplyCache(args.cache)
    if args.cmd == "stats":
        print(json.dumps({"replies": len(cache), "by_source": cache.counts()}, indent=1))
        return 0
    out = import_runs(cache, [Path(r) for r in args.runs], args.settings_from)
    listed = out.pop("conflict_list")
    print(json.dumps(out, indent=1))
    for c in listed[:50]:
        print("  conflict:", c)
    return 1 if out.get("conflicts") else 0


if __name__ == "__main__":
    raise SystemExit(main())
