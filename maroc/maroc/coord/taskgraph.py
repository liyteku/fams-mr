"""Task graph: the typed plan L3 hands to the coordinator.

JSON shape::

    {"goal": ["on(red_bar,plate)"],
     "nodes": [{"id": "n1", "arm": "A", "skill": "pick", "args": {...},
                "pre": [...], "post": [...]},
               {"id": "n2", "type": "handover", "giver": "A", "taker": "B",
                "obj": "red_bar", "zone": "H", "pre": [...], "post": [...]}],
     "edges": [["n1", "n2"]],
     "resources": {"n2": ["zone:H"]}}

`validate` is the first stage of the plan checker: schema, whitelisted
skills, grounded symbols, parseable predicates and an acyclic graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from maroc.perception.predicates import POSES, SIGNATURES, parse
from maroc.sim.bricks import parse_spot, studded
from maroc.sim.scene import Scene

NODE_TYPES = ("skill", "handover")
# Named in the hints of a plan's errors only where there are bricks (other
# cells' rejection messages, which LLM planners read, stay as they were).
BRICK_PREDICATES = ("connected", "at_studs")

# How a predicate argument of each kind is described when it names nothing valid.
_ARG_KINDS = {"arm": "an arm", "obj": "a movable object", "target": "a fixture or an object",
              "zone": "a zone", "x": "an object, fixture or zone",
              "pose": "a pose (the only pose is " + ", ".join(POSES) + ")",
              "hole": "a hole in a sorter's lid",
              "spot": "a place on studs, i_j_k_r (four values joined by _, as in a step's \"at\")"}


@dataclass
class Node:
    id: str
    type: str = "skill"
    arm: str | None = None
    skill: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    giver: str | None = None
    taker: str | None = None
    obj: str | None = None
    zone: str | None = None
    pre: list[str] = field(default_factory=list)
    post: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)

    @property
    def arms(self) -> list[str]:
        if self.type == "handover":
            return [a for a in (self.giver, self.taker) if a]
        return [self.arm] if self.arm else []

    @property
    def zones(self) -> list[str]:
        return [r.split(":", 1)[1] for r in self.resources if r.startswith("zone:")]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id}
        if self.type == "handover":
            d.update(type="handover", giver=self.giver, taker=self.taker, obj=self.obj, zone=self.zone)
        else:
            d.update(arm=self.arm, skill=self.skill, args=dict(self.args))
        if self.pre:
            d["pre"] = list(self.pre)
        if self.post:
            d["post"] = list(self.post)
        return d


@dataclass
class TaskGraph:
    goal: list[str]
    nodes: list[Node]
    edges: list[tuple[str, str]] = field(default_factory=list)

    def node(self, node_id: str) -> Node:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def predecessors(self, node_id: str) -> list[str]:
        return [a for a, b in self.edges if b == node_id]

    def topo_order(self) -> list[str]:
        """Kahn's algorithm; raises ValueError on a cycle."""
        indeg = {n.id: 0 for n in self.nodes}
        for _, b in self.edges:
            indeg[b] += 1
        ready = [n.id for n in self.nodes if indeg[n.id] == 0]
        order = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for a, b in self.edges:
                if a == cur:
                    indeg[b] -= 1
                    if indeg[b] == 0:
                        ready.append(b)
        if len(order) != len(self.nodes):
            raise ValueError("task graph has a cycle")
        return order

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskGraph:
        resources = d.get("resources", {})
        nodes = []
        for raw in d["nodes"]:
            raw = dict(raw)
            raw.setdefault("type", "skill")
            res = list(raw.pop("resources", [])) + list(resources.get(raw["id"], []))
            if raw["type"] == "handover" and raw.get("zone"):
                res.append(f"zone:{raw['zone']}")
            nodes.append(Node(resources=sorted(set(res)), **raw))
        edges = [(a, b) for a, b in d.get("edges", [])]
        return cls(goal=list(d.get("goal", [])), nodes=nodes, edges=edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": list(self.goal),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [list(e) for e in self.edges],
            "resources": {n.id: list(n.resources) for n in self.nodes if n.resources},
        }


def _check_at(where: str, n: Node, things: dict) -> list[str]:
    """A place step's `at`: a brick put on studs of a brick or a baseplate
    (sim/bricks.py)."""
    at, obj, target = n.args["at"], n.args.get("obj"), n.args.get("target")
    if n.skill != "place":
        return [f"{where}: only a place step takes 'at'"]
    if (not isinstance(at, (list, tuple)) or len(at) != 4
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in at)):
        return [f"{where}: 'at' is [i, j, k, r], four integers, not {at!r}"]
    errors = []
    if obj not in things or things[obj].plate:
        errors.append(f"{where}: {obj!r} is not a brick; only bricks go on studs")
    if target not in things:
        plates = sorted(p for p, t in things.items() if t.plate)
        if plates:
            # "at" with no target, or with a name for the
            # plate that is not its name.
            errors.append(f"{where}: a place with 'at' presses {obj} onto a baseplate's studs, "
                          f"so its target is the baseplate ({' or '.join(plates)}), not "
                          f"{target!r}")
        else:
            errors.append(f"{where}: {target!r} has no studs to put {obj!r} on")
    if at[2] < 0 or at[3] not in (0, 1, 2, 3):
        errors.append(f"{where}: in 'at' {list(at)}, k must be 0 or more and r 0-3")
    return errors


def validate(graph: TaskGraph, scene: Scene, skills: set[str]) -> list[str]:
    """Return a list of human-readable errors (empty if the graph is valid)."""
    errors: list[str] = []
    ids = [n.id for n in graph.nodes]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node ids")
    known_ids = set(ids)
    arms = set(scene.arms)
    holes = {h.name for f in scene.cfg.fixtures for h in f.holes}
    things = set(scene.object_names()) | set(scene.fixture_names())
    zones = {z.name for z in scene.cfg.zones}
    names = {"arm": arms, "obj": set(scene.object_names()), "target": things,
             "zone": zones, "x": things | zones, "pose": set(POSES), "hole": holes}
    bricks = bool(studded(scene.cfg))
    plates = sorted(p for p, t in studded(scene.cfg).items() if t.plate)

    def meant(arg, known) -> str:
        """In a cell with a baseplate: the name a wrong one
        was likely meant as, said with its error ('plate' for the plate,
        'blue' for blue_brick); empty when unsure, and in any other cell."""
        if not plates or not isinstance(arg, str):
            return ""
        if "plate" in arg.lower() and len(plates) == 1 and plates[0] in known:
            return f" (the baseplate here is {plates[0]})"
        close = [k for k in known if k.startswith(f"{arg}_") or k.endswith(f"_{arg}")]
        return f" (did you mean {close[0]}?)" if len(close) == 1 else ""

    kind_of: dict[str, str] = {}
    for k in ("arm", "obj", "target", "zone", "pose", "hole"):   # an object is first of all an object
        for a in names[k]:
            kind_of.setdefault(a, k)

    def check_expr(where: str, expr: str) -> None:
        # Arguments are grounded here, not when the predicate is evaluated:
        # an unknown name would otherwise crash the dry run or the executor.
        try:
            _, name, args = parse(expr)
        except ValueError as e:
            errors.append(f"{where}: {e}")
            return
        for kind, arg in zip(SIGNATURES[name], args):
            if kind == "spot":
                try:
                    parse_spot(arg)
                except ValueError:
                    errors.append(f"{where}: in {expr.strip()!r}, {arg!r} is not {_ARG_KINDS[kind]}")
                continue
            if arg not in names[kind]:
                msg = f"{where}: in {expr.strip()!r}, {arg!r} is not {_ARG_KINDS[kind]}"
                if arg not in kind_of:
                    msg += meant(arg, names[kind])
                if arg in kind_of:
                    # Point at the predicates that do take it (on(red_bar,H)
                    # is meant as in_zone(red_bar,H)).
                    takes = [f"{p}({','.join(sig)})" for p, sig in SIGNATURES.items()
                             if kind_of[arg] in sig and (bricks or p not in BRICK_PREDICATES)]
                    msg += (f" ({arg!r} is {_ARG_KINDS[kind_of[arg]].split(' (')[0]}; "
                            f"predicates that take one: {', '.join(takes)})")
                errors.append(msg)

    for n in graph.nodes:
        where = f"node {n.id}"
        if n.type not in NODE_TYPES:
            errors.append(f"{where}: unknown type {n.type!r}")
            continue
        if n.type == "skill":
            if n.arm not in arms:
                errors.append(f"{where}: unknown arm {n.arm!r}")
            if n.skill not in skills:
                errors.append(f"{where}: skill {n.skill!r} is not in the skill catalog")
            for key in ("obj", "target"):
                if key not in n.args:
                    continue
                # A sort step's target lists the bins it fills, comma-separated.
                values = (str(n.args[key]).split(",") if n.skill == "sort" and key == "target"
                          else [n.args[key]])
                for v in values:
                    v = v.strip() if isinstance(v, str) else v
                    if v not in things | zones | holes:
                        errors.append(f"{where}: unknown {key} {v!r}"
                                      f"{meant(v, names['obj'] if key == 'obj' else things)}")
            if "at" in n.args:
                errors += _check_at(where, n, studded(scene.cfg))
            elif n.skill == "place":
                # A brick goes onto a baseplate at a place on its studs
                #: put down anywhere on it, it would not snap.
                studs = studded(scene.cfg)
                obj, target = n.args.get("obj"), n.args.get("target")
                if obj in studs and not studs[obj].plate and target in studs \
                        and studs[target].plate:
                    errors.append(f"{where}: {obj} goes onto {target}'s studs: give 'at' "
                                  "[i, j, k, r], where on them it is pressed on")
        else:
            if n.giver not in arms or n.taker not in arms:
                errors.append(f"{where}: giver/taker must be known arms")
            if n.giver == n.taker:
                errors.append(f"{where}: giver and taker must differ")
            if n.obj not in scene.object_names():
                errors.append(f"{where}: unknown object {n.obj!r}")
            if n.zone not in zones:
                errors.append(f"{where}: unknown zone {n.zone!r}")
        for r in n.resources:
            kind, _, name = r.partition(":")
            if kind != "zone" or name not in zones:
                errors.append(f"{where}: bad resource {r!r}")
        for expr in n.pre + n.post:
            check_expr(where, expr)
    for expr in graph.goal:
        check_expr("goal", expr)
    for a, b in graph.edges:
        if a not in known_ids or b not in known_ids:
            errors.append(f"edge {a}->{b}: unknown node")
    if not errors:
        try:
            graph.topo_order()
        except ValueError as e:
            errors.append(str(e))
    return errors
