"""Check a local setup before a long run: simulator and assets, the planner
LLM, and the arm decider.

    maroc-doctor
    maroc-doctor --llm-provider ollama --llm-model qwen3:14b
    maroc-doctor --llm-provider ollama --llm-model qwen3:14b --plan handover
    maroc-doctor --decider systemone --s1-url http://localhost:8009

--plan asks the model for one plan for that task (seed 0) and runs it
through the plan checker without the dry run, printing each draft's fate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from maroc.eval.cli_common import add_llm_args, make_policy, planner_client
from maroc.llm import LLMError, extract_json


def _ok(msg: str) -> None:
    print(f"[ok]   {msg}", flush=True)


def _fail(msg: str) -> None:
    print(f"[FAIL] {msg}", flush=True)


def check_sim() -> bool:
    import mujoco

    from maroc.assets import so101_xml
    from maroc.eval.layouts import handover_layout
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene

    _ok(f"mujoco {mujoco.__version__}")
    try:
        _ok(f"SO101 model at {so101_xml()}")
    except FileNotFoundError as e:
        _fail(f"{e} (run scripts/fetch_assets.sh)")
        return False
    t0 = time.perf_counter()
    scene = build_scene(handover_layout(0))
    reach_maps_for_scene(scene)
    _ok(f"scene and reach maps built in {time.perf_counter() - t0:.1f}s")
    return True


def check_llm(args: argparse.Namespace) -> bool:
    try:
        client = planner_client(args)
    except LLMError as e:
        _fail(f"planner LLM: {e}")
        return False
    schema = {"type": "object", "additionalProperties": False, "required": ["ok", "sum"],
              "properties": {"ok": {"type": "boolean"}, "sum": {"type": "integer"}}}
    try:
        resp = client.complete("Reply with one JSON object and nothing else.",
                               [{"role": "user", "content": 'What is 17 + 25? Reply as {"ok": true, '
                                 '"sum": <the number>}.'}], schema=schema, max_tokens=2000)
    except LLMError as e:
        _fail(f"planner LLM {client.provider}:{client.model}: {e}")
        return False
    try:
        reply = extract_json(resp.text)
    except ValueError:
        _fail(f"planner LLM replied without JSON: {resp.text[:200]!r}")
        return False
    good = isinstance(reply, dict) and reply.get("sum") == 42
    (_ok if good else _fail)(f"planner LLM {client.provider}:{resp.model} answered {json.dumps(reply)} "
                             f"in {resp.latency_s:.1f}s ({resp.input_tokens} in / "
                             f"{resp.output_tokens} out tokens)")
    return good


def check_plan(args: argparse.Namespace) -> bool:
    from maroc.eval.tasks import TASKS
    from maroc.orchestrator.checks import World
    from maroc.orchestrator.planner import LLMPlanner, PlanningFailed
    from maroc.perception.predicates import PredicateEngine
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene
    from maroc.trace import Trace

    spec = TASKS[args.plan]
    scene = build_scene(spec.layout(0))
    reach = reach_maps_for_scene(scene)
    trace = Trace()
    planner = LLMPlanner(planner_client(args), max_repairs=args.max_repairs, dry_run=False,
                         max_tokens=args.llm_max_tokens, trace=trace)
    instruction = spec.instruction if args.lang == "zh" else spec.instruction_en
    print(f"       instruction: {instruction}")
    t0 = time.perf_counter()
    try:
        graph = planner.plan(instruction, World(scene, PredicateEngine(scene, reach), reach))
    except PlanningFailed as e:
        graph, err = None, str(e)
    for e in trace.events:
        if e["type"] == "plan_rejected":
            print(f"       draft {e['attempt']}: rejected at {e['stage']}: {e['errors'][:3]}")
        elif e["type"] == "plan_accepted":
            steps = [n["id"] + ":" + (n.get("skill") or n.get("type")) for n in e["graph"]["nodes"]]
            print(f"       draft {e['attempt']}: accepted, steps {steps}")
    wall = time.perf_counter() - t0
    if graph is None:
        _fail(f"no acceptable plan for {args.plan} ({wall:.0f}s): {err}")
        return False
    _ok(f"plan for {args.plan} accepted after {planner.calls} call(s), {wall:.0f}s "
        "(checked without the dry run)")
    return True


def check_decider(args: argparse.Namespace) -> bool:
    from maroc.agents.base import Candidate, DecisionPoint

    try:
        policy = make_policy(args)
    except LLMError as e:
        _fail(f"decider: {e}")
        return False
    dp = DecisionPoint("A", "n1", "act", "Pick up red_bar. Which grasp?",
                       "self=A; holding=nothing; partners: B idle; facts: gripper_empty(A)",
                       [Candidate("grasp_c", "top grasp at centre; IK ok, collision-free now=yes"),
                        Candidate("grasp_c_flip", "top grasp at centre, jaws flipped; IK grasp=fail",
                                  feasible=False),
                        Candidate("escalate", "hand the problem to the orchestrator")])
    try:
        d = policy.decide(dp)
    except LLMError as e:
        _fail(f"decider {policy.name}: {e}")
        return False
    _ok(f"decider {policy.name} chose {d.choice} (probs {d.probs}, info {d.info})")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", metavar="TASK", help="ask the planner LLM for one plan for TASK")
    ap.add_argument("--lang", choices=("zh", "en"), default="zh")
    ap.add_argument("--max-repairs", type=int, default=3)
    add_llm_args(ap)
    args = ap.parse_args(argv)
    given = set(sys.argv[1:] if argv is None else argv)
    want_llm = args.plan or any(a.startswith("--llm") for a in given)

    ok = check_sim()
    if want_llm:
        llm_ok = check_llm(args)
        if args.plan and llm_ok:
            llm_ok = check_plan(args)
        ok = ok and llm_ok
    if args.decider != "rule":
        ok = check_decider(args) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
