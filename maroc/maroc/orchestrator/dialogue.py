"""B2 baseline: the arms agree on a plan by talking (after RoCo, Mandi et al. 2023).

Each arm is an agent with its own view of the cell: where everything is,
but only what it itself can reach; what the others can reach it learns from
what they say. The agents speak in turn (one LLM call each, a few sentences),
for up to two rounds or until all say they agree. Then one arm writes the
plan they agreed on, in the planner's format, and the same checks as the
central planner's judge it, dry run included. A rejection is told to all
arms, they talk for one more round, and the writer writes again: up to
three times, as many as the central planner's repairs.

Only the planning differs from the central planner (MAROC's L3 as in the
ablation's row L2: checks, repairs and the dry run, no fresh drafts, review,
compaction or scheduling): the same model, skills, checks, executor and
coordination bus.
"""

from __future__ import annotations

from typing import Any

from maroc.coord.taskgraph import TaskGraph
from maroc.llm import LLMClient, LLMError, LLMTruncated, extract_json
from maroc.orchestrator.checks import World, check_plan
from maroc.orchestrator.plan import PLAN_SCHEMA, PlanFormatError, plan_to_graph
from maroc.orchestrator.planner import PlanningFailed
from maroc.orchestrator.prompt import SYSTEM_PROMPT, _facing, _ring, _xy, format_guide
from maroc.trace import Trace

DIALOGUE_VERSION = "b2-v1"

TURN_SYSTEM = """You are arm {me} of a robot cell of small SO-101 arms (5 joints + a \
gripper, about 30 cm of reach); the arms are {arms}. The arms talk to each other to agree on \
a plan for the user's instruction; then arm {writer} writes the plan down for all arms, and \
code checks it. You know what you can reach. What another arm can reach, you only know from \
what it says.

What an arm can do: pick up an object it can reach (its gripper must be empty); place a \
held object on a fixture, on top of another object, or down on the table inside a shared \
zone (it must reach the target; a zone's table takes one object at a time); go home; wait. \
Two arms can also hand an object over in the air above a shared zone both of them reach. To \
get an object to a place you cannot reach, set it down in a shared zone another arm reaches, \
or hand it over. Arms work at the same time unless the plan makes one wait for another.

On your turn, say in at most three sentences what you can do for the instruction, what you \
need from the others, and who should do what in which order. Reply with one JSON object: \
{{"message": "<what you say>", "ready": <true if you think the arms agree on a complete \
plan>}}"""

TURN_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["message", "ready"],
    "properties": {"message": {"type": "string"}, "ready": {"type": "boolean"}}}


def describe_for(world: World, me: str) -> str:
    """The cell as arm `me` sees it: everything's place, but only its own reach."""
    scene, preds, reach = world.scene, world.preds, world.reach
    arms = list(scene.arms)
    zones = {z.name: z for z in scene.cfg.zones}

    def mine(thing: str) -> str:
        return "you can reach it" if preds.reachable(me, thing) else "you cannot reach it"

    lines = ["Coordinates are metres: x to the right, y towards the back of the table, the "
             "table top is z=0.", "", "Arms:"]
    for a in arms:
        held = [o for o in scene.object_names() if preds.holding(a, o)]
        state = f"holding {', '.join(held)}" if held else "gripper empty"
        where = "at home" if preds.at_pose(a, "home") else "not at home"
        base = (f"- {a}{' (you)' if a == me else ''}: base at {_xy(reach[a].base_xy)}, facing "
                f"{_facing(scene.arms[a].mount.yaw)}")
        if a == me:
            things = [x for x in [*scene.object_names(), *scene.fixture_names()]
                      if preds.reachable(a, x)]
            things += [f"zone {z}" for z in zones if preds.reachable(a, z)]
            base += (f"; reach from your base {_ring(reach[a], 0.012)} on the table; you can "
                     f"reach {', '.join(things) if things else 'nothing'}")
        lines.append(f"{base}; {state}; {where}.")
    lines += ["", "Movable objects:"]
    for o in scene.cfg.objects:
        p = preds.obj_pos(o.name)
        size = " x ".join(f"{2 * h * 100:.1f}" for h in o.half_size)
        status = [f"held by {a}" for a in arms if preds.holding(a, o.name)]
        zone = next((z for z in zones if zones[z].contains(p)), None)
        if zone:
            status.append(f"inside zone {zone}")
        rests = [x for x in [*scene.fixture_names(), *scene.object_names()]
                 if x != o.name and preds.on(o.name, x)]
        if rests:
            status.append(f"on {rests[0]}")
        lines.append(f"- {o.name}: {o.label or 'box'}, {size} cm, at {_xy(p)}"
                     f"{'; ' + '; '.join(status) if status else ''}; {mine(o.name)}.")
    lines += ["", "Fixtures (static):"]
    for f in scene.cfg.fixtures:
        zone = next((z for z in zones if zones[z].contains(f.pos[:2])), None)
        lines.append(f"- {f.name}: {f.label or f.kind}, at {_xy(f.pos)}"
                     f"{f', inside zone {zone}' if zone else ''}; {mine(f.name)}.")
    lines += ["", "Shared zones:"]
    for z in scene.cfg.zones:
        occupied = [f.name for f in scene.cfg.fixtures if z.contains(f.pos[:2])]
        occ = f"; table area occupied by {', '.join(occupied)}" if occupied else ""
        lines.append(f"- {z.name}: {2 * z.half_size[0] * 100:.0f} x "
                     f"{2 * z.half_size[1] * 100:.0f} cm centred at {_xy(z.center)}; "
                     f"{mine(z.name)}{occ}.")
    return "\n".join(lines)


def _said(history: list[tuple[str, str]]) -> str:
    return "\n".join(f"{who}: {text}" for who, text in history) or "(nothing yet)"


class DialoguePlanner:
    name = "dialogue"

    def __init__(self, client: LLMClient, max_repairs: int = 3, rounds: int = 2,
                 dry_run: bool = True, trace: Trace | None = None, max_tokens: int = 16000,
                 turn_tokens: int = 1000):
        self.client = client
        self.max_repairs = max_repairs
        self.rounds = rounds
        self.dry_run = dry_run
        self.trace = trace or Trace()
        self.max_tokens = max_tokens
        self.turn_tokens = turn_tokens
        self.calls = 0
        self._replans = 0

    def plan(self, instruction: str, world: World) -> TaskGraph:
        return self._session("plan", f"Instruction: {instruction}", world, "")

    def replan(self, instruction: str, world: World, done: list[str],
               failure: dict) -> TaskGraph | None:
        self._replans += 1
        done_txt = "\n".join(f"- {d}" for d in done) or "- nothing yet"
        context = (f"The plan for this instruction was being executed: {instruction}\n"
                   f"Steps completed:\n{done_txt}\n"
                   f"Then step {failure.get('node')} (arm {failure.get('arm')}) failed with "
                   f"{failure.get('result')}: {failure.get('detail')}. Agree on a new plan for "
                   "the remaining work, starting from the situation above; use fresh step ids.")
        completed = frozenset(d.split(":", 1)[0].strip() for d in done)
        return self._session("replan", context, world, f"r{self._replans}_", completed)

    # --- one planning session -------------------------------------------------
    def _call(self, system: str, content: str, schema: dict, max_tokens: int,
              tag: dict, t: float) -> str | None:
        """One LLM call; its reply text, or None if it was cut off."""
        try:
            resp = self.client.complete(system, [{"role": "user", "content": content}],
                                        schema=schema, max_tokens=max_tokens)
        except LLMTruncated as e:
            self.calls += 1
            self.trace.event(t, "llm_call", **tag, ok=False, truncated=True, error=str(e),
                             provider=self.client.provider, model=self.client.model,
                             output_tokens=e.output_tokens, latency_s=round(e.latency_s, 2),
                             request=content, **({"cache_hit": True} if e.cached else {}))
            return None
        except LLMError as e:
            self.trace.event(t, "llm_call", **tag, ok=False, error=str(e))
            raise PlanningFailed(f"{tag['purpose']}: LLM call failed: {e}") from e
        self.calls += 1
        self.trace.event(t, "llm_call", **tag, ok=True, provider=self.client.provider,
                         model=resp.model, dialogue_version=DIALOGUE_VERSION,
                         input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                         latency_s=round(resp.latency_s, 2), request=content, reply=resp.text,
                         **({"cache_hit": True} if resp.cached else {}))
        return resp.text

    def _talk(self, purpose: str, context: str, world: World, history: list, rounds: int,
              attempt: int) -> None:
        arms = list(world.scene.arms)
        t = world.preds.t
        for rnd in range(rounds):
            ready = []
            for me in arms:
                system = TURN_SYSTEM.format(me=me, arms=", ".join(arms), writer=arms[0])
                content = (f"{describe_for(world, me)}\n\n{context}\n\nThe discussion so far:\n"
                           f"{_said(history)}\n\nYour turn, arm {me}.")
                text = self._call(system, content, TURN_SCHEMA, self.turn_tokens,
                                  {"purpose": "dialogue", "for": purpose, "attempt": attempt,
                                   "round": rnd, "arm": me}, t)
                try:
                    reply = extract_json(text or "")
                    said, agrees = str(reply["message"]).strip(), reply.get("ready") is True
                except (ValueError, KeyError, TypeError):
                    said, agrees = "(no usable reply)", False
                history.append((me, said))
                ready.append(agrees)
                self.trace.event(t, "dialogue", arm=me, round=rnd, attempt=attempt,
                                 message=said, ready=agrees)
            if all(ready):
                break

    def _session(self, purpose: str, context: str, world: World, id_prefix: str,
                 completed: frozenset[str] = frozenset()) -> TaskGraph:
        arms = list(world.scene.arms)
        writer = arms[0]
        t = world.preds.t
        history: list[tuple[str, str]] = []
        errors: list[str] = []
        for attempt in range(1 + self.max_repairs):
            self._talk(purpose, context, world, history, self.rounds if attempt == 0 else 1,
                       attempt)
            request = (f"{describe_for(world, writer)}\n\n{context}\n\nYou are arm {writer}. "
                       "The description above shows what you can reach; what the other arms "
                       "can reach is what they said. The arms discussed the plan:\n"
                       f"{_said(history)}\n\nWrite the plan the arms agreed on, for all arms, "
                       f"as one JSON object.\n\n{format_guide()}")
            tag = {"purpose": purpose, "attempt": attempt}
            text = self._call(SYSTEM_PROMPT, request, PLAN_SCHEMA, self.max_tokens, tag, t)
            if text is None:
                stage, errors = "truncated", ["the written plan was cut off at the output limit"]
            else:
                try:
                    graph = plan_to_graph(extract_json(text), id_prefix, completed)
                except (ValueError, PlanFormatError, KeyError, TypeError) as e:
                    stage, errors = "format", [str(e)]
                else:
                    report = check_plan(graph, world, run_dry=self.dry_run)
                    if report.ok:
                        self.trace.event(t, "plan_accepted", **tag, graph=graph.to_dict(),
                                         dry_run_s=(report.dry_run or {}).get("sim_time"))
                        return graph
                    stage, errors = report.stage, report.errors
            self.trace.event(t, "plan_rejected", **tag, stage=stage, errors=errors)
            listed = "; ".join(errors[:8])
            history.append(("checker", f"the plan arm {writer} wrote was rejected at the "
                                       f"{stage} check: {listed}"))
        raise PlanningFailed(f"{purpose}: no acceptable plan after {1 + self.max_repairs} "
                             f"written plans; last errors: {errors}")
