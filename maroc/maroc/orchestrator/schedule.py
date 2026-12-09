"""Ordering a plan's steps: what each arm does is the planner's call, the order is the code's.

The LLM writes the steps (which arm picks, places or hands over what, and
where) and an order for them. A small model gets the order of a shared zone
wrong: in swap3 it puts both blocks into a zone that takes
one at a time, or has both arms pick up their own block first, so that
neither has a free gripper to take the other's. At this size the order can
be searched exactly:

1. try the orders of the same steps in which every step passes the symbolic
   check (who holds what, where each object is, one object per zone table);
2. turn each into the waits it needs: a step waits for the step before it
   on each of its arms, on each thing it moves or sets something on, and on
   each zone it uses;
3. check each distinct one in full, dry run included, and take the fastest.

Steps are never added, removed or changed, and the result goes through
every check like any draft. A home or wait step keeps its place among its
arm's steps: the plan's 'after' links to and from it are kept, and one the
plan leaves with nothing of its arm after it stays last.

When every order found fails a later check (the goal, the dry run), the
order was not all that is wrong with the steps: `nearest` keeps the order
that got furthest, so that the planner can say what that is, rather than the order the code can put right by itself. Only an order
that keeps every 'after' link the plan wrote counts: one that turns a link
round is another plan, whose errors are not the plan's (relay3 seed 107: C
picks up the bar it was handed, a step the code moved to after C puts it
down, and the goal then fails).
"""

from __future__ import annotations

import time

from dataclasses import dataclass, field

from maroc.coord.taskgraph import Node, TaskGraph
from maroc.orchestrator.checks import CheckReport, SymbolicSim, World, _together, check_plan

# Distinct orders checked in full (each with a dry run), and search steps
# before giving up: a swap3 plan has 2-3 distinct orders, found in a few
# hundred steps.
MAX_ORDERS = 4
MAX_EXPANSIONS = 20000

# check_plan's stages, in the order a plan goes through them.
STAGES = ("structure", "symbolic", "ordering", "goal", "dry_run")


@dataclass
class Scheduled:
    graph: TaskGraph | None                         # the fastest order that passes; None: none does
    report: CheckReport | None
    orders: int                                     # distinct orders found
    times: list = field(default_factory=list)       # dry-run s of each order checked; None: rejected
    stages: list = field(default_factory=list)      # stage each order checked failed; None: passed
    kept: list = field(default_factory=list)        # each order checked keeps the plan's own links
    # When none passes: of the orders that keep the plan's own links, the
    # first to get furthest through the checks, with its report.
    nearest: tuple[TaskGraph, CheckReport] | None = None

    @property
    def ok(self) -> bool:
        return self.graph is not None

    def beyond_order(self) -> tuple[TaskGraph, CheckReport] | None:
        """When no order passes but one that keeps the plan's own links gets
        past the ordering check (to the goal or the dry run): that order and
        its report; else None."""
        if self.ok or self.nearest is None:
            return None
        return self.nearest if STAGES.index(self.nearest[1].stage) > STAGES.index("ordering") \
            else None


def _fixed(n: Node) -> bool:
    """Steps whose place among its arm's steps the plan decides: home, wait."""
    return n.type == "skill" and n.skill not in ("pick", "place")


def _things(n: Node) -> set[str]:
    """The objects, fixtures and zones a step moves or uses as its target."""
    names = {n.obj} if n.type == "handover" else {n.args.get("obj"), n.args.get("target")}
    return names - {None}


def _descendants(graph: TaskGraph) -> dict[str, set[str]]:
    succ: dict[str, list[str]] = {n.id: [] for n in graph.nodes}
    for a, b in graph.edges:
        succ[a].append(b)
    out: dict[str, set[str]] = {}
    for nid in reversed(graph.topo_order()):
        acc: set[str] = set()
        for s in succ[nid]:
            acc |= {s} | out[s]
        out[nid] = acc
    return out


def kept_edges(graph: TaskGraph) -> set[tuple[str, str]]:
    """The plan's own links the search keeps: those to and from home and wait
    steps; and such a step with nothing of its arm after it stays after all
    of its arm's steps."""
    keep = {(a, b) for a, b in graph.edges if _fixed(graph.node(a)) or _fixed(graph.node(b))}
    desc = _descendants(graph)
    pos = {n.id: i for i, n in enumerate(graph.nodes)}
    last = {n.id for n in graph.nodes if _fixed(n)
            and not any(n.arm in graph.node(d).arms for d in desc[n.id])}
    for nid in last:
        n = graph.node(nid)
        for m in graph.nodes:
            if m.id == nid or n.arm not in m.arms:
                continue
            if m.id in last and pos[m.id] > pos[nid]:
                continue        # two last steps on one arm keep the plan's listing order
            keep.add((m.id, nid))
    return keep


def _zones_may(graph: TaskGraph, sim: SymbolicSim) -> dict[str, set[str]]:
    """The zones each step might use in some order: where its object starts or
    is ever set down, where it sets something down."""
    def zone_of_target(tgt) -> set[str]:
        if tgt in sim.zones:
            return {tgt}
        if tgt in sim.fixtures:
            z = sim.zone_of(sim.fixtures[tgt].pos[:2])
            return {z} if z else set()
        return set()

    obj_zones: dict[str, set[str]] = {o: ({sim.st.loc[o][1]} if sim.st.loc[o][1] else set())
                                      for o in sim.objs}
    for _ in range(2):        # objects stacked on objects: one more round
        for n in graph.nodes:
            if n.type == "skill" and n.skill == "place":
                o, tgt = n.args.get("obj"), n.args.get("target")
                if o in obj_zones:
                    obj_zones[o] |= zone_of_target(tgt) | obj_zones.get(tgt, set())
    out = {}
    for n in graph.nodes:
        if n.type == "handover":
            out[n.id] = {n.zone} if n.zone else set()
        elif n.skill == "pick":
            out[n.id] = set(obj_zones.get(n.args.get("obj"), set()))
        elif n.skill == "place":
            tgt = n.args.get("target")
            out[n.id] = zone_of_target(tgt) | obj_zones.get(tgt, set())
        else:
            out[n.id] = set()
    return out


def orders(graph: TaskGraph, world: World, max_orders: int = MAX_ORDERS,
           budget: int = MAX_EXPANSIONS,
           deadline: float | None = None) -> list[tuple[list[str], set[tuple[str, str]]]]:
    """Distinct orders of the plan's steps that pass the symbolic check, with
    the 'after' links each needs: each step waits for the step before it on
    each of its arms, on each thing it touches and on each zone it uses,
    plus the kept links. The plan's own order is tried first. `deadline`
    (time.perf_counter()): stop searching then, as when the budget is used
    up (on the open table one budget took minutes)."""
    nodes = {n.id: n for n in graph.nodes}
    ids = graph.topo_order()
    keep = kept_edges(graph)
    need = {nid: {a for a, b in keep if b == nid} for nid in ids}
    sim0 = SymbolicSim(world)
    may = _zones_may(graph, sim0)
    arms_of = {nid: set(nodes[nid].arms) for nid in ids}
    things = {nid: _things(nodes[nid]) for nid in ids}
    # What an object may rest on when it is picked up: a step setting
    # something there waits for it to be gone (or comes first).
    supports: dict[str, set[str]] = {o: {f} if (f := sim0.st.on.get(o)) else set()
                                     for o in sim0.objs}
    for n in graph.nodes:
        if n.type == "skill" and n.skill == "place" and n.args.get("obj") in supports \
                and n.args.get("target"):
            supports[n.args["obj"]].add(n.args["target"])
    touches = {nid: things[nid] | (supports.get(nodes[nid].args.get("obj"), set())
                                   if nodes[nid].type == "skill" and nodes[nid].skill == "pick"
                                   else set()) for nid in ids}
    found: list[tuple[list[str], set[tuple[str, str]]]] = []
    seen: set[frozenset] = set()
    visited: set[tuple] = set()
    expansions = 0

    def clash(u: str, v: str) -> bool:
        return bool(arms_of[u] & arms_of[v] or touches[u] & touches[v] or may[u] & may[v])

    def alone(rest: list[str]) -> str | None:
        """An arm none of whose remaining steps clash with another arm's: the
        order of its steps against theirs makes no difference, so its steps
        go first, as a block."""
        for arm in sorted({a for nid in rest for a in arms_of[nid]}):
            mine = [u for u in rest if arm in arms_of[u]]
            others = [v for v in rest if arm not in arms_of[v]]
            if others and not any(clash(u, v) for u in mine for v in others):
                return arm
        return None

    def search(sim: SymbolicSim, done: frozenset, order: list[str], last: dict,
               links: frozenset) -> None:
        """`last`: the latest step on each arm, thing and zone; `links`: the
        waits the order so far needs."""
        nonlocal expansions
        if len(found) >= max_orders or expansions >= budget:
            return
        if deadline is not None and time.perf_counter() > deadline:
            return
        if len(order) == len(ids):
            edges = set(links | keep)
            key = frozenset(edges)
            if key not in seen:
                seen.add(key)
                found.append((list(order), edges))
            return
        # Orders that differ only in steps that clash with nothing between
        # them come here with the same state and the same waits: one is enough.
        state = (done, sim.key(), links)
        if state in visited:
            return
        visited.add(state)
        rest = [nid for nid in ids if nid not in done]
        ready = [nid for nid in rest if need[nid] <= done]
        arm = alone(rest)
        if arm is not None:
            ready = [nid for nid in ready if arm in arms_of[nid]] or ready
        for nid in ready:
            n = nodes[nid]
            base = sim.st.on.get(n.args.get("obj")) if n.type == "skill" and n.skill == "pick" \
                else None
            nxt = sim.copy()
            expansions += 1
            if nxt.step(n, annotate=False):
                continue
            keys = ([f"arm:{a}" for a in n.arms]
                    + [f"thing:{x}" for x in sorted(things[nid] | ({base} if base else set()))]
                    + [f"zone:{z}" for z in nxt.used])
            # Two arms carrying one object do it at the same time: neither
            # waits for the other.
            new = frozenset((last[k], nid) for k in keys if k in last and last[k] != nid
                            and not _together(nodes[last[k]], n))
            search(nxt, done | {nid}, order + [nid], {**last, **dict.fromkeys(keys, nid)},
                   links | new)

    search(sim0, frozenset(), [], {}, frozenset())
    return found


def with_links(graph: TaskGraph, edges: set[tuple[str, str]], order: list[str]) -> TaskGraph:
    """The same steps with these 'after' links (zone resources are added
    again by the check)."""
    d = graph.to_dict()
    d.pop("resources", None)
    pos = {nid: i for i, nid in enumerate(order)}
    d["edges"] = [list(e) for e in sorted(edges, key=lambda e: (pos[e[1]], pos[e[0]]))]
    return TaskGraph.from_dict(d)


def schedule(graph: TaskGraph, world: World, run_dry: bool = True,
             max_orders: int = MAX_ORDERS, budget: int = MAX_EXPANSIONS,
             deadline: float | None = None) -> Scheduled:
    """The fastest order of the plan's steps that passes every check (the
    first, without dry runs); `ok` is false when none does."""
    found = orders(graph, world, max_orders, budget, deadline)
    best: tuple[TaskGraph, CheckReport, float | None] | None = None
    nearest: tuple[TaskGraph, CheckReport] | None = None
    times: list[float | None] = []
    stages: list[str | None] = []
    kept: list[bool] = []
    for order, edges in found:
        cand = with_links(graph, edges, order)
        rep = check_plan(cand, world, run_dry=run_dry)
        s = rep.dry_run.get("sim_time") if rep.ok and rep.dry_run else None
        times.append(s if rep.ok else None)
        stages.append(None if rep.ok else rep.stage)
        pos = {nid: i for i, nid in enumerate(order)}
        kept.append(all(pos[a] < pos[b] for a, b in graph.edges))
        if rep.ok and (best is None or (s is not None and best[2] is not None and s < best[2])):
            best = (cand, rep, s)
        if not rep.ok and kept[-1] and (nearest is None
                                        or STAGES.index(rep.stage) > STAGES.index(nearest[1].stage)):
            nearest = (cand, rep)
        if best is not None and not run_dry:
            break
    if best is None:
        return Scheduled(None, None, len(found), times, stages, kept, nearest)
    return Scheduled(best[0], best[1], len(found), times, stages, kept)
