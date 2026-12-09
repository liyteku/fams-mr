"""Offline check of the instruction reviewer.

    maroc-reviewcheck RUN [RUN ...] --out OUT.jsonl --llm-model qwen3.5:4b --llm-think off
    maroc-reviewcheck --paraphrases --out OUT.jsonl --llm-model qwen3.5:4b --llm-think off

Recorded plans: every plan of the runs (<task>/seed_NNN/) that the checks
accepted, the ones a reviewer then turned down included (read back from the
replies in events.jsonl), or the first accepted plan (meta.json) of a run
without a reviewer. Each plan is labelled by whether it does what the
instruction asks: the transfer method the instruction names (handover,
relay), and the task's goal (`on`, `in_zone`) after the plan's last step.

`--oracle-seeds` adds the oracle's plans on those seeds: both transfer
methods for handover, relay and relay3, and the tower for stack3, so that the
reviewer is also tried on a relay where a handover is asked for.

`--paraphrases` runs the instructions of maroc.eval.paraphrases, which the
reviewer was not tuned on, on their fixed plans instead; `--orders` the
instructions there that give a tower's order, on all six orders.

Prints a confusion table per task. A review-v6 request holds no plan, so
each instruction takes one call.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from maroc.coord.taskgraph import TaskGraph
from maroc.eval.cli_common import add_llm_args, planner_client
from maroc.eval.paraphrases import (CELLS, ORDER_PARAPHRASES, ORDER_PLANS, PARAPHRASES, PLANS,
                                    steps_graph)
from maroc.eval.run import parse_seeds
from maroc.eval.tasks import TASKS, _relay3_graph, transfer_method
from maroc.llm import extract_json
from maroc.orchestrator.checks import World
from maroc.orchestrator.oracle import solve
from maroc.orchestrator.plan import PlanFormatError, plan_to_graph
from maroc.orchestrator.review import REVIEW_VERSION, Cell, Reviewer, plan_facts
from maroc.perception.predicates import PredicateEngine, parse
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene, config_from_dict
from maroc.trace import git_version


def _cell_dict(cell: Cell) -> dict:
    return {"arms": cell.arms, "zones": sorted(cell.zones), "labels": cell.labels,
            "objects": cell.objects, "in_zone": cell.in_zone, "start": cell.start}


def _cell(d: dict) -> Cell:
    return Cell(d["arms"], set(d["zones"]), d["labels"], d.get("objects", []),
                d.get("in_zone", {}), d.get("start", {}))


def _world(cfg) -> World:
    scene = build_scene(cfg)
    reach = reach_maps_for_scene(scene)
    return World(scene, PredicateEngine(scene, reach), reach)


@lru_cache(maxsize=None)
def _layout_cell(layout_json: str) -> str:
    """The cell of a recorded layout, where each object starts included."""
    return json.dumps(_cell_dict(Cell.from_world(_world(config_from_dict(json.loads(layout_json))))))


def follows_instruction(task: str, graph: TaskGraph, cell: Cell) -> bool:
    """Does the plan use the transfer method the task's instruction names, and
    is the task's goal (on, in_zone) met after its last step?"""
    spec = TASKS[task]
    if spec.method is not None and transfer_method(graph, cell.zones) != spec.method:
        return False
    end = plan_facts(graph, cell.zones).end
    for expr in spec.goal:
        _, name, args = parse(expr)
        if name not in ("on", "in_zone"):
            continue
        state, what = end[args[0]][:2] if args[0] in end else ("start", cell.start.get(args[0]))
        if name == "on" and not (state in ("on", "start") and what == args[1]):
            return False
        if name == "in_zone" and not (what == args[1] or cell.in_zone.get(what) == args[1]):
            return False
    return True


def _reviewed(events: list[dict]) -> list[tuple[dict, bool | None]]:
    """The plans of an episode that passed the checks and went to a reviewer,
    with the reviewer's verdict then."""
    replies, out = {}, []
    for e in events:
        if e["type"] == "llm_call" and e.get("ok") and e.get("purpose") != "review":
            replies[(e["purpose"], e["attempt"])] = e.get("reply")
        elif e["type"] == "plan_review":
            try:
                graph = plan_to_graph(extract_json(replies[(e["purpose"], e["attempt"])]))
            except (KeyError, TypeError, ValueError, PlanFormatError):
                continue
            out.append((graph.to_dict(), e["follows"]))
    return out


def recorded_plans(runs: list[str]) -> list[dict]:
    """Distinct accepted plans of the runs, with their labels."""
    seen, out = set(), []
    for run in runs:
        for meta_path in sorted(Path(run).glob("*/seed_*/meta.json")):
            meta = json.loads(meta_path.read_text())
            events_path = meta_path.parent / "events.jsonl"
            events = ([json.loads(line) for line in events_path.read_text().splitlines()]
                      if events_path.exists() else [])
            plans = _reviewed(events) or ([(meta["graph"], None)] if meta.get("graph") else [])
            if not plans:
                continue
            cell = _cell(json.loads(_layout_cell(json.dumps(meta["layout"], sort_keys=True))))
            for graph_d, verdict in plans:
                key = (meta["task"], meta["seed"], json.dumps(graph_d, sort_keys=True))
                if key in seen:
                    continue
                seen.add(key)
                graph = TaskGraph.from_dict(graph_d)
                out.append({"task": meta["task"], "seed": meta["seed"], "run": run,
                            "instruction": meta["instruction"], "cell": _cell_dict(cell),
                            "graph": graph_d, "method": transfer_method(graph, cell.zones),
                            "label": follows_instruction(meta["task"], graph, cell),
                            "logged_verdict": verdict})
    return out


def oracle_plans(seeds: list[int]) -> list[dict]:
    """The oracle's plans of both transfer methods (handover, relay, relay3)
    and its tower (stack3)."""
    out = []
    for task in ("handover", "relay", "relay3", "stack3"):
        spec = TASKS[task]
        for seed in seeds:
            cfg = spec.layout(seed)
            world = _world(cfg)
            cell = Cell.from_world(world)
            if task == "stack3":
                graphs = [spec.oracle(world)]
            elif task == "relay3":
                graphs = [_relay3_graph(m) for m in ("air", "table")]
            else:
                graphs = [solve(world, "red_bar", "plate", "H", method=m) for m in ("air", "table")]
            for graph in graphs:
                out.append({"task": task, "seed": seed, "run": "oracle",
                            "instruction": spec.instruction, "cell": _cell_dict(cell),
                            "graph": graph.to_dict(), "method": transfer_method(graph, cell.zones),
                            "label": follows_instruction(task, graph, cell),
                            "logged_verdict": None})
    return out


def paraphrase_plans() -> list[dict]:
    out = []
    cells = {name: Cell.from_world(_world(TASKS[task].layout(0))) for name, task in CELLS.items()}
    for i, (cell_name, lang, instruction, verdicts) in enumerate(PARAPHRASES):
        for plan_name, label in verdicts.items():
            graph = steps_graph(*PLANS[cell_name][plan_name])
            out.append({"task": f"{cell_name}-{lang}", "seed": i, "run": "paraphrases",
                        "plan": plan_name, "instruction": instruction,
                        "cell": _cell_dict(cells[cell_name]), "graph": graph.to_dict(),
                        "method": transfer_method(graph, cells[cell_name].zones),
                        "label": label, "logged_verdict": None})
    return out


def order_plans() -> list[dict]:
    """The tower instructions on every order of the three blocks."""
    out = []
    cell = Cell.from_world(_world(TASKS[CELLS["tower"]].layout(0)))
    for i, (lang, instruction, follow) in enumerate(ORDER_PARAPHRASES):
        for plan_name, steps in ORDER_PLANS.items():
            graph = steps_graph(*steps)
            out.append({"task": f"orders-{lang}", "seed": i, "run": "orders", "plan": plan_name,
                        "instruction": instruction, "cell": _cell_dict(cell),
                        "graph": graph.to_dict(), "method": transfer_method(graph, cell.zones),
                        "label": plan_name in follow, "logged_verdict": None})
    return out


def table(rows: list[dict], verdict: str = "verdict") -> str:
    lines = ["| task | plans | follow / judged yes | break / judged no | no verdict |",
             "| --- | --- | --- | --- | --- |"]
    groups = sorted({(r["task"], r["run"] == "oracle") for r in rows})
    for task, oracle in groups + [("all", None)]:
        rs = [r for r in rows if task == "all" or (r["task"], r["run"] == "oracle") == (task, oracle)]
        c = Counter((r["label"], r[verdict]) for r in rs)
        follow = sum(r["label"] for r in rs)
        name = f"{task} (oracle)" if oracle else task
        lines.append(f"| {name} | {len(rs)} | {c[(True, True)]}/{follow} | "
                     f"{c[(False, False)]}/{len(rs) - follow} | "
                     f"{sum(r[verdict] is None for r in rs)} |")
    return "\n".join(lines)


def _key(p: dict) -> tuple:
    return (p["run"] in ("paraphrases", "orders"), p["task"], p["seed"], p["instruction"],
            json.dumps(p["graph"], sort_keys=True))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", help="maroc-run --out directories")
    ap.add_argument("--oracle-seeds", help="also the oracle's plans on these seeds, e.g. 0-19")
    ap.add_argument("--paraphrases", action="store_true",
                    help="the instructions of maroc.eval.paraphrases on their fixed plans")
    ap.add_argument("--orders", action="store_true",
                    help="the tower instructions of maroc.eval.paraphrases on all six orders")
    ap.add_argument("--out", required=True, help="JSONL of the reviews (appended; plans "
                    "already in it are skipped)")
    ap.add_argument("--tasks", help="comma-separated tasks (default: all)")
    add_llm_args(ap)
    args = ap.parse_args(argv)
    plans = recorded_plans(args.runs)
    if args.oracle_seeds:
        plans += oracle_plans(parse_seeds(args.oracle_seeds))
    if args.paraphrases:
        plans += paraphrase_plans()
    if args.orders:
        plans += order_plans()
    if args.tasks:
        plans = [p for p in plans if p["task"] in args.tasks.split(",")]
    out = Path(args.out)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done[_key(r)] = r
    reviewer = Reviewer(planner_client(args))
    code = git_version()
    rows = []
    with out.open("a") as f:
        for p in plans:
            if _key(p) in done:
                rows.append(done[_key(p)])
                continue
            rv = reviewer.review(p["instruction"], TaskGraph.from_dict(p["graph"]),
                                 _cell(p["cell"]))
            row = {**p, "verdict": rv.follows, "requirements": rv.requirements,
                   "dropped": rv.dropped, "problems": rv.problems(), "error": rv.error,
                   "latency_s": round(rv.latency_s, 2), "review_version": REVIEW_VERSION,
                   "model": reviewer.client.model, "code_version": code}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            print(f"{p['task']:10s} {p['seed']:3d} {p.get('plan', p['method']):7s} "
                  f"label {p['label']!s:5s} verdict {rv.follows!s:5s} "
                  f"{'' if rv.cached else f'{rv.latency_s:4.1f}s'}", flush=True)
    print(table(rows))
    if any(r.get("logged_verdict") is not None for r in rows):
        print("\nThe verdicts logged when the plans were made:")
        print(table([r for r in rows if r.get("logged_verdict") is not None], "logged_verdict"))


if __name__ == "__main__":
    main()
