"""The plan format the L3 LLM writes, and its conversion to a TaskGraph.

The LLM-facing format is deliberately flat: every step has the same fields
(unused ones are null) and dependencies are listed per step under "after".
That fits JSON-schema constrained decoding (no unions of object shapes, no
free-form maps) and is easy for small local models to fill in.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from maroc.coord.taskgraph import TaskGraph

ARM_SKILLS = ("pick", "place", "home", "wait")
# Skills a cell offers besides ARM_SKILLS, by what is in it:
# a cap screwed onto a bottle, a conveyor belt, an object with two handles.
THREAD_SKILLS = ("hold", "twist", "release")
BELT_SKILLS = ("sort",)
CARRY_SKILLS = ("carry",)


def cell_skills(scene) -> tuple[str, ...]:
    """The skills a plan for this cell may use: ARM_SKILLS, and the ones
    what is in it calls for. A cell with none of those things gets exactly
    ARM_SKILLS, and so the planner the same prompt and schema as before."""
    extra: list[str] = []
    if scene.cfg.threads:
        extra += THREAD_SKILLS
    if scene.cfg.belt is not None:
        extra += BELT_SKILLS
    if any(q.handle for o in scene.cfg.objects for q in o.parts):
        extra += CARRY_SKILLS
    return ARM_SKILLS + tuple(extra)


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reasoning", "goal", "steps"],
    "properties": {
        "reasoning": {"type": "string"},
        "goal": {"type": "array", "items": {"type": "string"}},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "type", "arm", "skill", "obj", "target", "giver", "taker",
                             "zone", "after", "pre", "post"],
                "properties": {
                    "id": {"type": "string"},
                    "type": {"type": "string", "enum": ["skill", "handover"]},
                    "arm": _nullable({"type": "string"}),
                    "skill": _nullable({"type": "string", "enum": list(ARM_SKILLS)}),
                    "obj": _nullable({"type": "string"}),
                    "target": _nullable({"type": "string"}),
                    "giver": _nullable({"type": "string"}),
                    "taker": _nullable({"type": "string"}),
                    "zone": _nullable({"type": "string"}),
                    "after": {"type": "array", "items": {"type": "string"}},
                    "pre": {"type": "array", "items": {"type": "string"}},
                    "post": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


def has_plates(scene) -> bool:
    """A cell with a Duplo baseplate: its plans say where on
    the plate's studs each brick goes ("at")."""
    return any(getattr(f, "studs", (0, 0)) != (0, 0) for f in scene.cfg.fixtures)


# Four integers (place_bricks also resolves i, j and r given as words, by
# bricks.word_spot, where a plan has them).
AT_SCHEMA = _nullable({"type": "array", "items": {"type": "integer"},
                       "minItems": 4, "maxItems": 4})


def plan_schema(scene) -> dict[str, Any]:
    """PLAN_SCHEMA with the cell's skills (cell_skills) in the skill enum,
    and in a cell with a baseplate each step's "at"."""
    skills = cell_skills(scene)
    plates = has_plates(scene)
    if skills == ARM_SKILLS and not plates:
        return PLAN_SCHEMA
    schema = copy.deepcopy(PLAN_SCHEMA)
    step = schema["properties"]["steps"]["items"]
    if skills != ARM_SKILLS:
        step["properties"]["skill"] = _nullable({"type": "string", "enum": list(skills)})
    if plates:
        step["properties"]["at"] = AT_SCHEMA
        step["required"].append("at")
    return schema


class PlanFormatError(ValueError):
    pass


def plan_to_graph(plan: dict[str, Any], id_prefix: str = "",
                  completed: frozenset[str] = frozenset()) -> TaskGraph:
    """Convert the flat LLM plan into a TaskGraph. Raises PlanFormatError
    with a message meant to be shown back to the model.

    `id_prefix` keeps a replan's ids apart from the old plan's; `completed`
    are ids of steps already done, which a replan may list under "after"
    (those dependencies are satisfied and dropped)."""
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        raise PlanFormatError("the reply must be a JSON object with a 'steps' list")
    if not plan["steps"]:
        raise PlanFormatError("the plan has no steps")
    ids = [str(raw.get("id") or f"s{i + 1}") if isinstance(raw, dict) else ""
           for i, raw in enumerate(plan["steps"])]
    dupes = sorted({s for s in ids if s and ids.count(s) > 1})
    if dupes:
        raise PlanFormatError(f"step ids must be unique; repeated: {', '.join(dupes)}")
    nodes, edges = [], []
    for i, raw in enumerate(plan["steps"]):
        if not isinstance(raw, dict):
            raise PlanFormatError(f"step {i} is not an object")
        sid = ids[i]
        nid = f"{id_prefix}{sid}"
        kind = raw.get("type") or "skill"
        node: dict[str, Any] = {"id": nid, "pre": list(raw.get("pre") or []),
                                "post": list(raw.get("post") or [])}
        if kind == "handover":
            node.update(type="handover", giver=raw.get("giver"), taker=raw.get("taker"),
                        obj=raw.get("obj"), zone=raw.get("zone"))
        elif kind == "skill":
            args = {k: raw[k] for k in ("obj", "target", "at") if raw.get(k) is not None}
            node.update(arm=raw.get("arm"), skill=raw.get("skill"), args=args)
        else:
            raise PlanFormatError(f"step {sid}: type must be 'skill' or 'handover', got {kind!r}")
        nodes.append(node)
        for dep in raw.get("after") or []:
            dep = str(dep)
            if dep in completed and dep not in ids:
                continue
            if dep not in ids:
                raise PlanFormatError(f"step {sid}: 'after' lists {dep!r}, which is not a step "
                                      "of this plan")
            edges.append([f"{id_prefix}{dep}", nid])
    return TaskGraph.from_dict({"goal": list(plan.get("goal") or []), "nodes": nodes,
                                "edges": edges})


_AT_STUDS = re.compile(r"(\s*(?:not\s+)?at_studs\s*\(\s*)([^,()]+?)(\s*,\s*)([^,()]+?)(\s*,\s*)"
                       r"([^,()]+?)(\s*\)\s*)$")


def place_bricks(graph: TaskGraph, scene) -> TaskGraph:
    """Where an L3 plan's bricks go on studs, in numbers:

    - an "at" onto a baseplate that gives i or j as a word ("left", "middle",
      "right"; "front", "middle", "back"; l3-v23) is worked out for the
      brick's size and turn (bricks.word_spot), and so is the place of an
      at_studs(...) in a pre, a post or the goal (at_studs(b,p,left_middle_0_0));
    - a brick put on another brick without saying where on its studs ("at"
      null) is lined up with it and centred on it (bricks.stack_spot), as B4
      puts it there: set down anywhere on it, it would not snap.

    The prompt asks for numbers; words are still worked out where a plan
    has them.

    The prompt has "at" only on a plate's studs, so an "at" with a brick as
    the target is turned down, as is a word where it means nothing
    (PlanFormatError)."""
    from maroc.sim.bricks import spot_name, stack_spot, studded, word_spot

    things = studded(scene.cfg)
    plates = [n for n, t in things.items() if t.plate]

    def numbers(where: str, obj, plate, at) -> list:
        try:
            return list(word_spot(things[plate].studs, things[obj].studs, at))
        except ValueError as e:
            raise PlanFormatError(f"{where}: {e}") from e

    def worded(at) -> bool:
        return isinstance(at, (list, tuple)) and any(isinstance(v, str) for v in at)

    def spots_in(where: str, expr: str) -> str:
        m = _AT_STUDS.match(expr)
        if not m:
            return expr
        obj, plate, spot = m.group(2).strip(), m.group(4).strip(), m.group(6).strip()
        parts = spot.split("_")
        if len(parts) != 4 or all(p.lstrip("-").isdigit() for p in parts):
            return expr
        if obj not in things or plate not in things or not things[plate].plate \
                or things[obj].plate:
            return expr        # validate says what is wrong with the names
        at = [int(p) if p.lstrip("-").isdigit() else p for p in parts]
        return (m.group(1) + m.group(2) + m.group(3) + m.group(4) + m.group(5)
                + spot_name(numbers(f"{where}: in {expr.strip()!r}", obj, plate, at))
                + m.group(7))

    for n in graph.nodes:
        o, t = n.args.get("obj"), n.args.get("target")
        at = n.args.get("at")
        if n.type == "skill" and n.skill == "place" and o in things and t in things \
                and not things[o].plate and not things[t].plate and o != t:
            if at is not None:
                plate = plates[0] if len(plates) == 1 else "the baseplate"
                raise PlanFormatError(
                    f"step {n.id}: \"at\" is a place on a baseplate's studs, so its target is "
                    f"the plate ({plate}), also for a brick that goes on top of other bricks (k "
                    f"is its layer); with {t} as the target, \"at\" is null and {o} is centred "
                    f"on {t}")
            n.args["at"] = list(stack_spot(things[t].studs, things[o].studs))
        elif worded(at):
            if not (n.type == "skill" and n.skill == "place" and o in things
                    and not things[o].plate):
                raise PlanFormatError(f"step {n.id}: only a place step of a brick takes \"at\"")
            if t not in things or not things[t].plate:
                raise PlanFormatError(
                    f"step {n.id}: a place with \"at\" presses {o} onto a baseplate's studs, so "
                    f"its target is the baseplate ({' or '.join(plates) or 'none here'}), not "
                    f"{t!r}")
            n.args["at"] = numbers(f"step {n.id}", o, t, at)
        n.pre = [spots_in(f"step {n.id}", e) for e in n.pre]
        n.post = [spots_in(f"step {n.id}", e) for e in n.post]
    graph.goal = [spots_in("goal", e) for e in graph.goal]
    return graph


# The name it had before words (l3-v22 and earlier).
stack_bricks = place_bricks


def graph_to_plan(graph: TaskGraph, reasoning: str = "") -> dict[str, Any]:
    """Inverse of plan_to_graph (used for prompt examples and logs)."""
    steps = []
    for n in graph.nodes:
        step = {
            "id": n.id, "type": n.type, "arm": n.arm, "skill": n.skill,
            "obj": n.args.get("obj", n.obj) if n.type == "skill" else n.obj,
            "target": n.args.get("target"), "giver": n.giver, "taker": n.taker, "zone": n.zone,
            "after": graph.predecessors(n.id), "pre": list(n.pre), "post": list(n.post),
        }
        if n.args.get("at") is not None:
            step["at"] = list(n.args["at"])
        steps.append(step)
    return {"reasoning": reasoning, "goal": list(graph.goal), "steps": steps}
