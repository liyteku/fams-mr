"""Hand-written planner for "put object X on fixture Y" in a multi-arm cell.

It reads the current state (who holds X, who can reach X and Y) and builds
the shortest plan: place directly, pick-and-place, or pick and hand over to
an arm that can reach Y (in the air over the zone, or, with
method="table", by setting X down in the zone for the other arm). Used as
the oracle upper bound and to show every task variant (including
replanning after injected failures) is solvable.
"""

from __future__ import annotations

from maroc.coord.taskgraph import TaskGraph
from maroc.orchestrator.checks import World


def solve(world: World, obj: str, target: str, zone: str, prefix: str = "",
          method: str = "air") -> TaskGraph:
    scene, preds = world.scene, world.preds
    arms = list(scene.arms)
    placers = [a for a in arms if preds.reachable(a, target)]
    holder = next((a for a in arms if preds.holding(a, obj)), None)
    nodes: list[dict] = []
    edges: list[list[str]] = []
    resources: dict[str, list[str]] = {}

    def add(node: dict, after: list[str] = ()) -> str:
        node["id"] = f"{prefix}s{len(nodes) + 1}"
        nodes.append(node)
        edges.extend([a, node["id"]] for a in after)
        return node["id"]

    def pick(arm: str) -> str:
        return add({"arm": arm, "skill": "pick", "args": {"obj": obj},
                    "post": [f"holding({arm},{obj})"]})

    def place(arm: str, after: list[str]) -> str:
        return add({"arm": arm, "skill": "place", "args": {"obj": obj, "target": target},
                    "post": [f"on({obj},{target})", f"gripper_empty({arm})"]}, after)

    used: set[str] = set()
    if holder in placers:
        place(holder, [])
        used = {holder}
        final = holder
    else:
        direct = [a for a in placers if holder is None and preds.reachable(a, obj)]
        if direct:
            a = direct[0]
            place(a, [pick(a)])
            used, final = {a}, a
        else:
            giver = holder or next((a for a in arms if preds.reachable(a, obj)), None)
            taker = next((a for a in placers if a != giver), None)
            if giver is None or taker is None:
                raise ValueError(f"no arm can move {obj} to {target}")
            first = [] if holder else [pick(giver)]
            if method == "table":
                # Set it down in the zone (place returns the giver home), let
                # it settle, and the taker picks it up from there.
                down = add({"arm": giver, "skill": "place", "args": {"obj": obj, "target": zone},
                            "post": [f"in_zone({obj},{zone})", f"gripper_empty({giver})"]}, first)
                up = add({"arm": taker, "skill": "pick", "args": {"obj": obj},
                          "pre": [f"in_zone({obj},{zone})", f"stable({obj})"],
                          "post": [f"holding({taker},{obj})"]}, [down])
                resources.update({down: [f"zone:{zone}"], up: [f"zone:{zone}"]})
                place(taker, [up])
            else:
                hand = add({"type": "handover", "giver": giver, "taker": taker, "obj": obj,
                            "zone": zone, "post": [f"holding({taker},{obj})"]}, first)
                place(taker, [hand])
                add({"arm": giver, "skill": "home", "post": [f"at_pose({giver},home)"]}, [hand])
            used, final = {giver, taker}, taker
    for a in arms:
        if a not in used and not preds.at_pose(a, "home"):
            add({"arm": a, "skill": "home", "post": [f"at_pose({a},home)"]})
    goal = [f"on({obj},{target})", f"gripper_empty({final})"] + [f"at_pose({a},home)" for a in arms]
    return TaskGraph.from_dict({"goal": goal, "nodes": nodes, "edges": edges,
                                "resources": resources})
