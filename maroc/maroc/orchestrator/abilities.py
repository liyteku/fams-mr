"""What each arm can do in the cell, worked out by code for the planner: facts the world description cannot give by reach alone,
found the way the arms themselves would find them.

So far one: which arm can hold a bottle still by its handle while the other
unscrews its cap (twist2). That depends on where the gripper's camera
would go, not only on reach: from A's side the handle is usually out of
grip. The arm's own hold candidates (ArmAgent._pick_candidates, rehearsing
the partner's strokes) are asked on a copy of the scene, as a dry run is.
"""

from __future__ import annotations


def holders(world) -> dict[str, list[str]]:
    """bottle -> the arms that can hold it still for the other to unscrew its
    cap (a two-arm cell). Worked out once per World."""
    cached = getattr(world, "_holders", None)
    if cached is not None:
        return cached
    from maroc.agents.rule import RulePolicy
    from maroc.coord.executor import Coordinator
    from maroc.coord.taskgraph import Node, TaskGraph
    from maroc.orchestrator.checks import clone_world_state
    from maroc.skills.library import object_frame
    from maroc.trace import Trace

    out: dict[str, list[str]] = {}
    threads = world.scene.cfg.threads
    if threads and len(world.scene.arms) == 2:
        scene = clone_world_state(world.scene)
        coord = Coordinator(scene, TaskGraph(goal=[], nodes=[], edges=[]), RulePolicy(), Trace(),
                            concurrent=getattr(world, "concurrent", False))
        for th in threads:
            can = []
            for arm in scene.arms:
                other = next(a for a in scene.arms if a != arm)
                agent = coord.agents[arm]
                ctx = agent._ctx(Node(id="probe", arm=arm, skill="hold",
                                      args={"obj": th.bottle}), None)
                cands = agent._pick_candidates(ctx, th.bottle, None, None,
                                               object_frame(ctx, th.bottle),
                                               steady_for=other, work_on=th.cap)
                if any(c.feasible for c in cands):
                    can.append(arm)
            out[th.bottle] = can
    world._holders = out
    return out
