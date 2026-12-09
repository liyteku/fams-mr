"""Run one open-table task: build the cell with the task's
things, plan, carry the plan out concurrently, judge it on the task's
requirements.

Planners: "given" plans the task's own requirements in code (B4's search,
translate.py, without the LLM's translation: the reference for a layout or
for the LLM); "translate" (B4: the LLM writes the requirements down, code
plans) and "llm" (L3: the LLM writes the plan) start from words.
"""

from __future__ import annotations

import gc
import time
import traceback
from pathlib import Path
from typing import Any

from maroc.agents.rule import RulePolicy
from maroc.coord.executor import Coordinator
from maroc.opentable.cell import scene_config
from maroc.opentable.layout import CellParams
from maroc.opentable.tasks import OpenTask
from maroc.orchestrator.checks import World
from maroc.orchestrator.planner import PlanningFailed
from maroc.orchestrator.translate import TranslatePlanner
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene, config_to_dict
from maroc.trace import Trace


class GivenPlanner(TranslatePlanner):
    """B4's planning search on requirements given in code (no LLM)."""

    name = "given"

    def __init__(self, requirements: list[dict], dry_run: bool = True, trace: Trace | None = None):
        self.requirements = requirements
        self.dry_run = dry_run
        self.trace = trace or Trace()
        self.calls = 0
        self._replans = 0
        self.search_s = None

    def _asked(self, instruction: str, world: World, purpose: str) -> list[dict]:
        return self.requirements


def make_planner(kind: str, task: OpenTask, trace: Trace, llm=None, dry_run: bool = True,
                 planner_opts: dict | None = None):
    if kind == "given":
        return GivenPlanner(task.requirements, dry_run=dry_run, trace=trace)
    if llm is None:
        raise ValueError(f"the {kind} planner needs an LLM client")
    if kind == "translate":
        return TranslatePlanner(llm, dry_run=dry_run, trace=trace)
    if kind == "llm":
        from maroc.orchestrator.planner import LLMPlanner
        return LLMPlanner(llm, dry_run=dry_run, trace=trace, **(planner_opts or {}))
    raise ValueError(f"unknown planner {kind!r}")


def run_open(task: OpenTask, p: CellParams = CellParams(), planner: str = "given", llm=None,
             policy=None, out_dir: str | Path | None = None, max_time: float = 150.0,
             instruction: str | None = None, dry_run: bool = True,
             max_replans: int = 1, planner_opts: dict | None = None) -> dict[str, Any]:
    policy = policy or RulePolicy()
    cfg = scene_config(p, task.things)
    scene = build_scene(cfg)
    instruction = instruction or task.text
    trace = Trace(out_dir, meta={"task": "opentable", "seed": task.seed, "planner": planner,
                                 "policy": policy.name, "instruction": instruction,
                                 "requirements": task.requirements, "kind": task.kind,
                                 "cell": p.__dict__, "layout": config_to_dict(cfg),
                                 "concurrent": True})
    head = {"task": "opentable", "kind": task.kind, "seed": task.seed, "planner": planner,
            "policy": policy.name, "cell": p.label()}
    try:
        reach = reach_maps_for_scene(scene)
        preds = PredicateEngine(scene, reach)
        world = World(scene, preds, reach, concurrent=True)
        planner_obj = make_planner(planner, task, trace, llm, dry_run, planner_opts)
        t0 = time.perf_counter()
        try:
            graph = planner_obj.plan(instruction, world)
        except PlanningFailed as e:
            summary = {**head, "success": False, "status": "planning_failed", "detail": str(e),
                       "sim_time": 0.0, "planning_wall_s": round(time.perf_counter() - t0, 2)}
            trace.save(summary)
            return summary
        planning = time.perf_counter() - t0
        trace.meta["graph"] = graph.to_dict()

        def replanner(failure: dict, done: list[str], live: World):
            return planner_obj.replan(instruction, live, done, failure)

        coord = Coordinator(scene, graph, policy, trace, max_time=max_time,
                            success_goal=task.goal(cfg), replanner=replanner,
                            max_replans=max_replans, concurrent=True)
        t1 = time.perf_counter()
        result = coord.run()
        summary = {**head, **result.to_dict(), "steps": len(graph.nodes),
                   "planning_wall_s": round(planning, 2),
                   "wall_time": round(time.perf_counter() - t1, 2),
                   "travels": len(trace.of_type("travel"))}
        summary.pop("node_state", None)
        trace.save(summary)
        return summary
    except Exception:
        trace.event(0.0, "episode_error", traceback=traceback.format_exc())
        summary = {**head, "success": False, "status": "error",
                   "detail": traceback.format_exc(limit=3)}
        trace.save(summary)
        return summary
    finally:
        del scene
        gc.collect()
