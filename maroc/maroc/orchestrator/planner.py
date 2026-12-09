"""L3 planners: turn an instruction (and, on failure, the current situation)
into a checked task graph.

* TemplatePlanner - B3 baseline: a fixed hand-written plan, cannot replan.
* OraclePlanner   - hand-written correct plans and replans per task; an upper
                    bound that also proves each task is solvable.
* LLMPlanner      - an LLM writes the plan; every draft goes through the plan
                    checker, and rejections are fed back for repair.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Callable
from typing import Protocol

from maroc.coord.taskgraph import TaskGraph
from maroc.llm import LLMClient, LLMError, LLMTruncated, extract_json
from maroc.orchestrator.checks import (
    CheckReport,
    World,
    check_plan,
    compact,
    plan_slack,
    unchecked,
)
from maroc.orchestrator.plan import PlanFormatError, place_bricks, plan_schema, plan_to_graph
from maroc.orchestrator.prompt import (
    PROMPT_VERSION,
    plan_request,
    rejection_message,
    replan_request,
    set_aside_message,
    speedup_message,
    system_prompt,
    truncated_message,
)
from maroc.orchestrator.review import ASK_AGAIN, REVIEW_VERSION, Cell, Reviewer, writes_down
from maroc.orchestrator.schedule import schedule as reorder
from maroc.trace import Trace


# A revised plan replaces the accepted one only if its dry run is at least
# this much faster (sim seconds; runs of the same plan vary by a frame or two).
SPEEDUP_MIN_S = 0.5

# How far a draft got: the check that turned it down, in the order a draft
# meets them (the review comes after every check).
STAGE_RANK = {"truncated": 0, "format": 0, "structure": 1, "symbolic": 2, "ordering": 3,
              "goal": 4, "dry_run": 5, "instruction": 6}
# l3-v26 (off by default): a repair that goes back to an earlier check than
# the furthest draft so far is set aside, and the next one starts again from
# that draft. A draft the review turns down passes every check, so it counts
# as furthest, and repairs that put it right can be set aside in turn.
BACK_TO_FURTHEST = False


def _dry_seconds(report: CheckReport) -> float | None:
    return report.dry_run.get("sim_time") if report.dry_run else None


def _hit(reply) -> dict:
    """Marks a call answered from the reply cache (its latency is the
    recorded one): an LLMResponse or an LLMTruncated."""
    return {"cache_hit": True} if getattr(reply, "cached", False) else {}


class PlanningFailed(RuntimeError):
    pass


class Planner(Protocol):
    name: str

    def plan(self, instruction: str, world: World) -> TaskGraph: ...

    def replan(self, instruction: str, world: World, done: list[str],
               failure: dict) -> TaskGraph | None: ...


class TemplatePlanner:
    name = "template"

    def __init__(self, template: Callable[[object], TaskGraph]):
        self.template = template

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return self.template(world.scene)

    def replan(self, instruction, world, done, failure) -> TaskGraph | None:
        return None


class OraclePlanner:
    name = "oracle"

    def __init__(self, plan_fn: Callable[[World], TaskGraph],
                 replan_fn: Callable[[World, dict], TaskGraph | None] | None = None):
        self.plan_fn = plan_fn
        self.replan_fn = replan_fn

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return self.plan_fn(world)

    def replan(self, instruction, world, done, failure) -> TaskGraph | None:
        return self.replan_fn(world, failure) if self.replan_fn else None


class RecordedPlanner:
    """The plan a recorded episode ran (the "graph" in its meta.json, after
    compaction and reordering), to run the same plan again, e.g. under
    another way of executing it. The episode must be of the same task and
    seed. No replanning."""
    name = "recorded"

    def __init__(self, graph: dict):
        self.graph = graph

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return TaskGraph.from_dict(json.loads(json.dumps(self.graph)))

    def replan(self, instruction, world, done, failure) -> TaskGraph | None:
        return None


class LLMPlanner:
    name = "llm"

    def __init__(self, client: LLMClient, max_repairs: int = 3, dry_run: bool = True,
                 trace: Trace | None = None, max_tokens: int = 16000,
                 repair_temperature: float | None = None, samples: int = 0,
                 sample_temperature: float = 0.7, reviewer: Reviewer | None = None,
                 speedup_rounds: int = 0, compact: bool | None = None,
                 schedule: bool | None = None, checks: bool = True):
        self.client = client
        # False only for the ablation that runs the model's plans as written
        # (checks.unchecked): no draft is turned down for anything but a form
        # the executor cannot run, so no feedback, no review, no dry run.
        self.checks = checks
        self.max_repairs = max_repairs
        self.dry_run = dry_run
        # Repairs sampled at this temperature (with a seed fixed by the
        # request, so runs repeat); None keeps the client's. At temperature
        # 0 a small model resends a rejected draft or cycles between a few.
        self.repair_temperature = repair_temperature
        # Fresh drafts: when the repairs run out, sample up to this many new
        # drafts of the request alone (no rejected drafts, no feedback) at
        # `sample_temperature`, each seeded by the request, and take the first
        # that passes the same checks. They come after the repairs so that
        # every plan the repairs would accept is accepted unchanged.
        self.samples = samples
        self.sample_temperature = sample_temperature
        # Reads each first plan the checks accept against the instruction
        # and can turn it down (review.py). Replans are not reviewed: they
        # start from a failure, where the way first asked for may be gone.
        self.reviewer = reviewer
        # Once a first plan is accepted: tell the model where it keeps arms
        # waiting for nothing (plan_slack) and take its revision if that
        # passes every check and the dry run finishes sooner; up to this many
        # rounds, stopping at the first revision that is not taken.
        self.speedup_rounds = speedup_rounds
        # Then cut the plan's 'after' lists down to what it needs (compact),
        # taken on the same terms. Neither touches replans. None: on in cells
        # of three or more arms (on the stack3 test seeds it
        # made 13 plans faster and none slower), off with two.
        self.compact = compact
        # When the symbolic or ordering check turns a first-plan draft down,
        # look for an order of the same steps that passes every check
        # (schedule.py), and take the fastest; once a plan is accepted, take
        # a faster order of its steps on the same terms as compaction. None:
        # on in cells of three or more arms, like compaction.
        self.schedule = schedule
        self._accepted: tuple[str, CheckReport] | None = None
        self._accepted_reordered = False
        # Output budget per draft, reasoning included: small reasoning models
        # think for 4-8k tokens on these tasks.
        self.max_tokens = max_tokens
        self.trace = trace or Trace()
        self._replans = 0
        self.calls = 0

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return self._loop("plan", plan_request(instruction, world), world, "",
                          review=instruction)

    def replan(self, instruction: str, world: World, done: list[str],
               failure: dict) -> TaskGraph | None:
        self._replans += 1
        completed = frozenset(d.split(":", 1)[0].strip() for d in done)
        return self._loop("replan", replan_request(instruction, world, done, failure), world,
                          f"r{self._replans}_", completed)

    def _loop(self, purpose: str, request: str, world: World, id_prefix: str,
              completed: frozenset[str] = frozenset(), review: str | None = None) -> TaskGraph:
        messages = [{"role": "user", "content": request}]
        rejected: set[str] = set()   # drafts already turned down, as graphs
        draft = 0
        # The draft that got furthest through the checks so far: (how far,
        # its attempt, the conversation up to its rejection).
        furthest: tuple[int, int, list[dict]] | None = None
        for attempt in range(1 + self.max_repairs):
            sampling = {}
            if attempt > 0 and self.repair_temperature is not None:
                sampling = {"temperature": self.repair_temperature,
                            "seed": zlib.crc32(f"{attempt}:{request}".encode())}
            graph, errors, followup, stage = self._draft(purpose, draft, messages, sampling,
                                                         world, id_prefix, completed, rejected,
                                                         review)
            draft += 1
            if graph is not None:
                return self._improve(graph, world, messages[0], review) if purpose == "plan" \
                    else graph
            reached = STAGE_RANK.get(stage, 0)
            if BACK_TO_FURTHEST and furthest is not None and reached < furthest[0]:
                # l3-v26: this revision went back to an
                # earlier check than the furthest draft so far: carry on from
                # that one, saying this one was set aside (the same request
                # again would get the same reply).
                conv = furthest[2]
                messages = conv[:-1] + [{"role": "user", "content": conv[-1]["content"]
                                         + set_aside_message(stage, errors)}]
                self.trace.event(world.preds.t, "set_aside", purpose=purpose, attempt=attempt,
                                 stage=stage, back_to=furthest[1])
                continue
            messages = messages + followup
            furthest = (reached, attempt, messages)
        for k in range(1, self.samples + 1):
            sampling = {"temperature": self.sample_temperature,
                        "seed": zlib.crc32(f"sample{k}:{request}".encode())}
            graph, errors, _, _ = self._draft(purpose, draft, messages[:1], sampling, world,
                                              id_prefix, completed, rejected, review, sample=k)
            draft += 1
            if graph is not None:
                return self._improve(graph, world, messages[0], review) if purpose == "plan" \
                    else graph
        raise PlanningFailed(f"{purpose}: no acceptable plan after {draft} attempts; "
                             f"last errors: {errors}")

    def _draft(self, purpose: str, attempt: int, messages: list[dict], sampling: dict,
               world: World, id_prefix: str, completed: frozenset[str], rejected: set[str],
               review: str | None = None, sample: int | None = None
               ) -> tuple[TaskGraph | None, list[str], list[dict], str]:
        """One draft: ask, parse, check. Returns the graph if it passed, else
        None with the errors and the messages that carry on the conversation;
        and how far it got (the check that turned it down)."""
        t = world.preds.t
        tag = {"purpose": purpose, "attempt": attempt}
        if sample is not None:
            tag["sample"] = sample
        try:
            resp = self.client.complete(system_prompt(world), messages, schema=plan_schema(world.scene),
                                        max_tokens=self.max_tokens, **sampling)
        except LLMTruncated as e:
            # A draft that ran out of room, not a broken service: count it
            # as a rejected draft and ask again.
            self.calls += 1
            self.trace.event(t, "llm_call", **tag, ok=False, truncated=True, error=str(e),
                             **{f"sampling_{k}": v for k, v in sampling.items()},
                             provider=self.client.provider, model=self.client.model,
                             prompt_version=PROMPT_VERSION, output_tokens=e.output_tokens,
                             latency_s=round(e.latency_s, 2), request=messages[-1]["content"],
                             **_hit(e))
            errors = [str(e)]
            self.trace.event(t, "plan_rejected", **tag, stage="truncated", errors=errors)
            return None, errors, [{"role": "user", "content": truncated_message(self.max_tokens)}], \
                "truncated"
        except LLMError as e:
            self.trace.event(t, "llm_call", **tag, ok=False, error=str(e))
            raise PlanningFailed(f"{purpose}: LLM call failed: {e}") from e
        self.calls += 1
        self.trace.event(t, "llm_call", **tag, ok=True,
                         **{f"sampling_{k}": v for k, v in sampling.items()},
                         provider=self.client.provider, model=resp.model,
                         prompt_version=PROMPT_VERSION, input_tokens=resp.input_tokens,
                         output_tokens=resp.output_tokens, latency_s=round(resp.latency_s, 2),
                         request=messages[-1]["content"], reply=resp.text,
                         thinking=resp.thinking, **_hit(resp))
        repeated = False
        said: dict = {}         # the errors are of the steps in another order (schedule.py)
        try:
            plan = extract_json(resp.text)
            graph = place_bricks(plan_to_graph(plan, id_prefix, completed), world.scene)
        except (ValueError, PlanFormatError, KeyError, TypeError) as e:
            stage, errors = "format", [str(e)]
        else:
            # Small models at temperature 0 resend a rejected plan word for
            # word; the checks are deterministic, so say it is a repeat.
            key = json.dumps(graph.to_dict(), sort_keys=True)
            repeated = key in rejected
            rejected.add(key)
            report = (check_plan(graph, world, run_dry=self.dry_run) if self.checks
                      else unchecked(graph, world))
            reordered = False
            later = None        # an order of the steps that fails only a later check
            if not report.ok and report.stage in ("symbolic", "ordering") \
                    and purpose == "plan" and self._scheduling(world):
                found = reorder(graph, world, run_dry=self.dry_run)
                later = found.beyond_order()
                self.trace.event(t, "scheduled", **tag, stage=report.stage, errors=report.errors,
                                 found=found.ok, orders=found.orders, times=found.times,
                                 stages=found.stages, kept=found.kept,
                                 graph=found.graph.to_dict() if found.ok else None)
                if found.ok:
                    graph, report, reordered = found.graph, found.report, True
                elif later is not None:
                    # The code can put the order right, but that is not all
                    # that is wrong: say what is, not the
                    # order the model would otherwise go on fixing.
                    report = later[1]
            stage, errors = report.stage, report.errors
            if report.ok:
                problems = self._review(review, graph, world, tag) if review is not None else None
                if problems is None:
                    self.trace.event(t, "plan_accepted", **tag, graph=graph.to_dict(),
                                     reasoning=plan.get("reasoning", ""),
                                     dry_run_s=_dry_seconds(report),
                                     **({"reordered": True} if reordered else {}))
                    self._accepted = (resp.text, report)
                    self._accepted_reordered = reordered
                    return graph, [], [], "accepted"
                stage, errors = "instruction", problems
            if later is not None:
                said = {"reordered": True, "graph": later[0].to_dict()}
        self.trace.event(t, "plan_rejected", **tag, stage=stage, errors=errors, repeated=repeated,
                         **said)
        return None, errors, [{"role": "assistant", "content": resp.text},
                              {"role": "user", "content": rejection_message(
                                  stage, errors, repeated, reordered=bool(said))}], stage

    def _improve(self, graph: TaskGraph, world: World, request: dict,
                 review: str | None) -> TaskGraph:
        """The speed-up rounds, compaction and a faster order for an accepted
        first plan."""
        compact_on = self.compact if self.compact is not None else len(world.scene.arms) >= 3
        sched_on = self._scheduling(world)
        if self._accepted is None or (not self.speedup_rounds and not compact_on and not sched_on):
            return graph
        reply, report = self._accepted
        best, best_s = graph, _dry_seconds(report)
        if best_s is None:     # without a dry run there is nothing to compare
            return graph
        t = world.preds.t
        for rnd in range(1, self.speedup_rounds + 1):
            hints = plan_slack(best, world)
            if not hints:
                break
            tag = {"purpose": "speedup", "attempt": rnd}
            messages = [request, {"role": "assistant", "content": reply},
                        {"role": "user", "content": speedup_message(best_s, hints)}]
            try:
                resp = self.client.complete(system_prompt(world), messages, schema=plan_schema(world.scene),
                                            max_tokens=self.max_tokens)
            except LLMError as e:
                self.trace.event(t, "llm_call", **tag, ok=False, error=str(e))
                break
            self.calls += 1
            self.trace.event(t, "llm_call", **tag, ok=True, provider=self.client.provider,
                             model=resp.model, prompt_version=PROMPT_VERSION,
                             input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                             latency_s=round(resp.latency_s, 2), request=messages[-1]["content"],
                             reply=resp.text, thinking=resp.thinking, **_hit(resp))
            try:
                candidate = place_bricks(plan_to_graph(extract_json(resp.text)), world.scene)
            except (ValueError, PlanFormatError, KeyError, TypeError) as e:
                stage, errors, new_s = "format", [str(e)], None
            else:
                rep = check_plan(candidate, world, run_dry=True)
                stage, errors, new_s = rep.stage, rep.errors, _dry_seconds(rep)
                if rep.ok and new_s is not None and new_s < best_s - SPEEDUP_MIN_S:
                    problems = (self._review(review, candidate, world, tag)
                                if review is not None else None)
                    if problems is None:
                        self.trace.event(t, "speedup", **tag, hints=hints, before_s=best_s,
                                         after_s=new_s, taken=True, graph=candidate.to_dict())
                        best, best_s, reply = candidate, new_s, resp.text
                        continue
                    stage, errors = "instruction", problems
                elif rep.ok:
                    stage, errors = "slower", [f"dry run took {new_s} s"]
            self.trace.event(t, "speedup", **tag, hints=hints, before_s=best_s, after_s=new_s,
                             taken=False, stage=stage, errors=errors)
            break
        if compact_on:
            tight = compact(best)
            if sorted(map(tuple, tight.edges)) != sorted(map(tuple, best.edges)):
                rep = check_plan(tight, world, run_dry=True)
                new_s = _dry_seconds(rep)
                taken = rep.ok and new_s is not None and new_s < best_s - SPEEDUP_MIN_S
                self.trace.event(t, "compacted", before_s=best_s, after_s=new_s, taken=taken,
                                 stage=rep.stage, errors=rep.errors)
                if taken:
                    best, best_s = tight, new_s
        # A plan the search ordered is already the fastest of its orders.
        if sched_on and not self._accepted_reordered:
            alt = reorder(best, world, run_dry=True)
            new_s = _dry_seconds(alt.report) if alt.ok else None
            taken = new_s is not None and new_s < best_s - SPEEDUP_MIN_S
            self.trace.event(t, "rescheduled", before_s=best_s, after_s=new_s, taken=taken,
                             orders=alt.orders, times=alt.times,
                             graph=alt.graph.to_dict() if taken else None)
            if taken:
                best, best_s = alt.graph, new_s
        return best

    def _scheduling(self, world: World) -> bool:
        return self.schedule if self.schedule is not None else len(world.scene.arms) >= 3

    def _review(self, instruction: str, graph: TaskGraph, world: World,
                tag: dict) -> list[str] | None:
        """The reviewer's objections to a plan the checks accepted, or None."""
        if self.reviewer is None:
            return None
        t = world.preds.t
        cell = Cell.from_world(world)
        rv = self._ask_review(instruction, graph, cell, tag, t)
        asked_again = False
        if ASK_AGAIN and rv.follows is not None and not writes_down(rv.requirements):
            # review-v12: a reply that sends nothing anywhere is asked once
            # more (it is asked once for the whole run).
            asked_again = True
            again = self._ask_review(instruction, graph, cell, tag, t, again=True)
            if again.follows is not None and writes_down(again.requirements):
                rv = again
        self.trace.event(t, "plan_review", **tag, follows=rv.follows,
                         requirements=rv.requirements, dropped=rv.dropped,
                         problems=rv.problems(), error=rv.error, cached=rv.cached,
                         **({"asked_again": True} if asked_again else {}))
        return rv.problems() if rv.follows is False else None

    def _ask_review(self, instruction: str, graph: TaskGraph, cell: Cell, tag: dict, t: float,
                    again: bool = False):
        """One review of a plan, its call traced unless it was asked before."""
        call = {**tag, "purpose": "review", "review_version": REVIEW_VERSION,
                **({"again": True} if again else {})}
        try:
            rv = self.reviewer.review(instruction, graph, cell, again=again)
        except LLMError as e:
            self.trace.event(t, "llm_call", **call, ok=False, error=str(e))
            raise PlanningFailed(f"{tag['purpose']}: review call failed: {e}") from e
        if not rv.cached:
            self.calls += 1
            self.trace.event(t, "llm_call", **call, ok=rv.follows is not None,
                             provider=self.reviewer.client.provider,
                             model=self.reviewer.client.model, input_tokens=rv.input_tokens,
                             output_tokens=rv.output_tokens, latency_s=round(rv.latency_s, 2),
                             reply=rv.text, **({"cache_hit": True} if rv.cache_hit else {}))
        return rv
