"""Run one episode: build the scene, plan, validate, execute, save the trace."""

from __future__ import annotations

import gc
import time
import traceback
from pathlib import Path
from typing import Any

from maroc.agents.base import Policy
from maroc.agents.rule import RulePolicy
from maroc.coord.executor import Coordinator
from maroc.coord.taskgraph import validate
from maroc.eval.tasks import TASKS, TaskSpec, transfer_kind, transfer_method
from maroc.llm import LLMClient
from maroc.orchestrator.checks import World
from maroc.orchestrator.planner import (
    LLMPlanner,
    OraclePlanner,
    Planner,
    PlanningFailed,
    RecordedPlanner,
    TemplatePlanner,
)
from maroc.perception.estimate import Perception
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import build_scene, config_to_dict
from maroc.skills.library import SKILLS
from maroc.trace import Trace

PLANNERS = ("template", "oracle", "llm", "dialogue", "translate", "recorded")


def make_planner(kind: str, spec: TaskSpec, trace: Trace, llm: LLMClient | None = None,
                 dry_run: bool = True, max_repairs: int = 3,
                 planner_opts: dict[str, Any] | None = None) -> Planner:
    """`planner_opts`: further LLMPlanner settings (max_tokens,
    repair_temperature, samples, sample_temperature)."""
    if kind == "template":
        return TemplatePlanner(spec.template)
    if kind == "oracle":
        return OraclePlanner(spec.oracle, spec.oracle_replan)
    if kind == "recorded":
        graph = (planner_opts or {}).get("graph")
        if graph is None:
            raise ValueError("the recorded planner needs the recorded plan (planner_opts['graph'])")
        return RecordedPlanner(graph)
    if kind == "llm":
        if llm is None:
            raise ValueError("the llm planner needs an LLM client")
        return LLMPlanner(llm, max_repairs=max_repairs, dry_run=dry_run, trace=trace,
                          **(planner_opts or {}))
    if kind == "dialogue":
        from maroc.orchestrator.dialogue import DialoguePlanner

        if llm is None:
            raise ValueError("the dialogue planner needs an LLM client")
        return DialoguePlanner(llm, max_repairs=max_repairs, dry_run=dry_run, trace=trace,
                               max_tokens=(planner_opts or {}).get("max_tokens", 16000))
    if kind == "translate":
        from maroc.orchestrator.translate import TranslatePlanner

        if llm is None:
            raise ValueError("the translate planner needs an LLM client")
        return TranslatePlanner(llm, reviewer=(planner_opts or {}).get("reviewer"),
                                dry_run=dry_run, trace=trace)
    raise ValueError(f"unknown planner {kind!r}; choose from {PLANNERS}")


def llm_usage(trace: Trace) -> dict[str, Any]:
    """Planner-side LLM cost of an episode."""
    calls = [e for e in trace.events if e["type"] == "llm_call"]
    return {"llm_calls": len(calls),
            "llm_cache_hits": sum(1 for e in calls if e.get("cache_hit")),
            "llm_input_tokens": sum(e.get("input_tokens") or 0 for e in calls),
            "llm_output_tokens": sum(e.get("output_tokens") or 0 for e in calls),
            "llm_latency_s": round(sum(e.get("latency_s") or 0 for e in calls), 2),
            "plans_rejected": len(trace.of_type("plan_rejected")),
            "rejected_stages": sorted({e["stage"] for e in trace.of_type("plan_rejected")}),
            **plan_speed(trace)}


def plan_speed(trace: Trace) -> dict[str, Any]:
    """Dry-run time of the first plan accepted and of the plan executed, when
    speed-up rounds or compaction may have replaced it."""
    first = next((e.get("dry_run_s") for e in trace.of_type("plan_accepted")
                  if e.get("purpose") == "plan"), None)
    taken = [e for e in trace.of_type("speedup") + trace.of_type("compacted")
             + trace.of_type("rescheduled") if e.get("taken")]
    out: dict[str, Any] = {}
    if first is not None:
        out["first_plan_dry_s"] = first
        out["final_plan_dry_s"] = taken[-1]["after_s"] if taken else first
    if trace.of_type("speedup"):
        out["speedups_taken"] = sum(1 for e in trace.of_type("speedup") if e.get("taken"))
    if trace.of_type("compacted"):
        out["compacted"] = any(e.get("taken") for e in trace.of_type("compacted"))
    if trace.of_type("scheduled"):
        out["drafts_reordered"] = sum(1 for e in trace.of_type("scheduled") if e.get("found"))
    if trace.of_type("rescheduled"):
        out["rescheduled"] = any(e.get("taken") for e in trace.of_type("rescheduled"))
    return out


def time_to_done(trace: Trace, planning_wall: float, replanning_wall: float,
                 sim_time: float) -> dict[str, Any]:
    """Seconds from the instruction to the end of the work. Planning: the
    first plan and the replans, on the wall clock (LLM calls, checks, dry
    runs), with the recorded latency of replies that came from the reply
    cache in place of the lookup. Execution: sim seconds, which are real
    seconds on a robot (the sim stands still while a replan is written; a
    robot would wait too)."""
    replayed = sum(e.get("latency_s") or 0 for e in trace.of_type("llm_call")
                   if e.get("cache_hit"))
    planning = planning_wall + replanning_wall + replayed
    return {"replanning_wall_s": round(replanning_wall, 2), "planning_s": round(planning, 2),
            "total_s": round(planning + sim_time, 2)}


def decision_stats(trace: Trace) -> dict[str, Any]:
    """Arm-side decider behaviour of an episode."""
    ds = trace.of_type("decision")
    return {"decider_escalations": sum(bool(e.get("escalated")) for e in ds),
            "decider_gated": sum(bool(e.get("gated")) for e in ds),
            "decider_fallbacks": sum("fallback" in e for e in ds),
            "decider_latency_s": round(sum(e.get("latency_s") or 0 for e in ds), 2)}


def timing_stats(trace: Trace, sim_time: float, arms: list[str]) -> dict[str, Any]:
    """How the arms shared the episode: seconds each spent running a skill
    (moving, or waiting inside one for a reservation), and parallelism, the
    sum of those over the arms' total time (1/n when one arm works at a time
    and the others idle, 1 when all n work throughout)."""
    busy = dict.fromkeys(arms, 0.0)
    since: dict[str, float] = {}
    for e in trace.events:
        if e["type"] == "skill_start":
            since[e["arm"]] = e["t"]
        elif e["type"] == "skill_end" and e["arm"] in since:
            busy[e["arm"]] += e["t"] - since.pop(e["arm"])
    for arm, t0 in since.items():          # still running when the episode ended
        busy[arm] += sim_time - t0
    total = sim_time * len(arms)
    return {"arm_busy_s": {a: round(b, 2) for a, b in busy.items()},
            "parallelism": round(sum(busy.values()) / total, 3) if total > 0 else 0.0}


def run_episode(task: str, seed: int, planner: str = "template", policy: Policy | None = None,
                llm: LLMClient | None = None, out_dir: str | Path | None = None,
                max_time: float = 120.0, lang: str = "zh", dry_run: bool = True,
                max_repairs: int = 3, max_replans: int = 2,
                planner_opts: dict[str, Any] | None = None,
                early_release: bool = False, make_way: bool = True,
                instruction: str | None = None, name: str | None = None,
                allowed: set[str] | None = None, concurrent: bool = False) -> dict[str, Any]:
    """`instruction` stands in for the task's own; `name` is then the task
    name recorded, and `allowed` the transfer kinds (transfer_kind) that
    follow it (None: the task's own method rule). `concurrent`: execute
    the plan the concurrent way (Coordinator)."""
    spec = TASKS[task]
    policy = policy or RulePolicy()
    cfg = spec.layout(seed)
    scene = build_scene(cfg)
    instruction = instruction or (spec.instruction if lang == "zh" else spec.instruction_en)
    note = spec.note(seed)
    perception = Perception(spec.views(seed), seed, {note.obj: note.mark} if note else None)
    trace = Trace(out_dir, meta={"task": task, "seed": seed, "planner": planner,
                                 "policy": policy.name, "instruction": instruction,
                                 "layout": config_to_dict(cfg), "views": perception.describe(),
                                 "note": {"arm": note.arm, "obj": note.obj, "text": note.text,
                                          "want": note.want} if note else None})
    planner_obj = make_planner(planner, spec, trace, llm, dry_run, max_repairs, planner_opts)
    head = {"task": name or task, "seed": seed, "planner": planner, "policy": policy.name}
    if concurrent:
        head["concurrent"] = True
        trace.meta["concurrent"] = True
    if llm is not None:
        head["llm"] = f"{llm.provider}:{llm.model}"
        trace.meta["llm"] = head["llm"]
    try:
        return _plan_and_execute(spec, scene, instruction, trace, planner_obj, head, policy,
                                 max_time, max_replans, perception, note, early_release,
                                 make_way, allowed, concurrent)
    except Exception:
        # Keep the trace up to the crash: the LLM replies are what explain it.
        trace.event(0.0, "episode_error", traceback=traceback.format_exc())
        trace.save({**head, "success": False, "status": "error", **llm_usage(trace)})
        raise
    finally:
        # An episode leaves reference cycles (skill generators and their
        # contexts) around MuJoCo models whose memory the garbage collector
        # does not see, so it rarely runs: a batch grew by ~100 MB an episode
        # and parallel maroc-label runs were killed for lack of memory.
        del scene
        gc.collect()


def _method(spec: TaskSpec, graph, scene, allowed: set[str] | None = None) -> dict[str, Any]:
    """The first plan's transfer method, and whether it is the one the
    instruction asks for (None when the instruction leaves it open); with
    `allowed`, whether its transfers are of a kind in it."""
    zones = {z.name for z in scene.cfg.zones}
    method = transfer_method(graph, zones) if graph else None
    kind = transfer_kind(graph, zones) if graph else None
    if allowed is not None:
        follows = kind in allowed if graph else None
    else:
        follows = None if spec.method is None else method == spec.method
    return {"method": method, "transfers": kind, "follows_method": follows}


def _plan_and_execute(spec: TaskSpec, scene, instruction: str, trace: Trace, planner_obj: Planner,
                      head: dict[str, Any], policy: Policy, max_time: float,
                      max_replans: int, perception: Perception, note=None,
                      early_release: bool = False, make_way: bool = True,
                      allowed: set[str] | None = None, concurrent: bool = False) -> dict[str, Any]:
    # The planner sees the scene before anything moves.
    reach = reach_maps_for_scene(scene)
    preds = PredicateEngine(scene, reach)
    world = World(scene, preds, reach, concurrent=concurrent, hooks=spec.world_hooks)
    t0 = time.perf_counter()
    try:
        graph = planner_obj.plan(instruction, world)
    except PlanningFailed as e:
        planning_wall = time.perf_counter() - t0
        summary = {**head, "success": False, "status": "planning_failed",
                   **_method(spec, None, scene, allowed), "sim_time": 0.0,
                   "node_state": {}, "failures": [], "decisions": 0, "retries": 0,
                   "reserve_denials": 0, "replans": 0, "detail": str(e), "wall_time": 0.0,
                   "planning_wall_s": round(planning_wall, 2),
                   **time_to_done(trace, planning_wall, 0.0, 0.0),
                   **llm_usage(trace), **decision_stats(trace),
                   **timing_stats(trace, 0.0, list(scene.arms))}
        trace.event(0.0, "episode_end", status="planning_failed")
        trace.save(summary)
        return summary
    planning_wall = time.perf_counter() - t0
    errors = validate(graph, scene, set(SKILLS))
    if errors:
        raise ValueError(f"planner {planner_obj.name} produced an invalid graph: {errors}")
    if note is not None:
        # The note goes on the noted arm's pick of the noted object, whoever planned.
        for n in graph.nodes:
            if n.skill == "pick" and n.arm == note.arm and n.args.get("obj") == note.obj:
                n.args["note"] = note.text
    trace.meta["graph"] = graph.to_dict()

    checks = [note.check()] if note is not None else []

    replanning = [0.0]

    def replanner(failure: dict, done: list[str], live: World):
        t = time.perf_counter()
        try:
            return planner_obj.replan(instruction, live, done, failure)
        finally:
            replanning[0] += time.perf_counter() - t

    coord = Coordinator(scene, graph, policy, trace, max_time=max_time,
                        success_goal=list(spec.goal(scene.cfg) if callable(spec.goal) else spec.goal),
                        replanner=replanner,
                        max_replans=max_replans, hooks=[*spec.hooks(), *checks],
                        world_hooks=spec.world_hooks,
                        perception=perception, early_release=early_release,
                        make_way=make_way, concurrent=concurrent)
    t1 = time.perf_counter()
    result = coord.run()
    held = checks[0].held_end if checks else None
    summary = {**head, **result.to_dict(), **_method(spec, graph, scene, allowed),
               **({"held_end": held, "follows_note": held == note.want} if note else {}),
               "wall_time": round(time.perf_counter() - t1, 2),
               "planning_wall_s": round(planning_wall, 2),
               **time_to_done(trace, planning_wall, replanning[0], result.sim_time),
               **llm_usage(trace),
               **decision_stats(trace), **timing_stats(trace, result.sim_time, list(scene.arms))}
    trace.save(summary)
    return summary
