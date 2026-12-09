"""Coordination bus: runs a task graph on the scene.

One control tick (50 Hz by default):

1. update predicates and handover FSMs from the physics state
2. dispatch ready nodes (dependencies done, preconditions true, arms idle,
   zone leases granted)
3. advance every running skill generator by one step
4. handle finished skills: post-condition check, recovery decision, retries
5. step physics

Skills move only through `reserve()`, which enforces zone leases and runs
the full-arm collision precheck against the other arms' reservations.

Concurrent execution (`concurrent=True`) changes how the plan is carried out, not the safety rules:

- a step ends where its work ends: a place lets go, lifts and backs off, a
  take ends with the object pulled clear; neither goes home first, so the
  arm's next step starts from there (by way of home only when no way from
  there is clear and only the arm itself or the scene is in the way);
- the taker of an air handover moves ahead to its standby pose as soon as
  it is idle, and the two say so on the blackboard (meet, meet_ok); an arm
  with nothing left to do and nothing in its gripper goes home on its own,
  and an arm on its way home is waited for, not asked to make way;
- motions are reserved in space and time: a new motion is checked against
  where the other arms will be at each moment of it, and where it stops
  against their reserved motions after that; options are judged against
  where the other arms will be once their current motions end;
- a path may pass over a zone that another step holds, as long as it does
  not end in it: only the collision check decides.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from maroc.agents.arm_agent import ArmAgent
from maroc.agents.base import Policy
from maroc.coord.blackboard import ArmStatus, Blackboard
from maroc.coord.handover import HandoverFSM, Phase
from maroc.coord.locks import ZoneLeases
from maroc.coord.taskgraph import Node, TaskGraph
from maroc.orchestrator.checks import World
from maroc.perception.estimate import Perception
from maroc.perception.predicates import PredicateEngine
from maroc.sim.bricks import SnapHook, studded
from maroc.sim.collision import CollisionChecker, CollisionReport, config_at, with_slide
from maroc.sim.ik import top_down_frame
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.rrt import rrt_connect
from maroc.sim.scene import Scene, find_hole
from maroc.skills import library as lib
from maroc.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc.skills.motion import move_to_q
from maroc.trace import Trace

PENDING, RUNNING, DONE, FAILED, ABORTED = "PENDING", "RUNNING", "DONE", "FAILED", "ABORTED"
GOAL_HOLD_TIME = 0.5  # goal predicates must hold this long to count as success
DROP_CONFIRM = 0.2    # an object loose during a handover for this long counts as dropped
CARRY_TILT_COS = 0.87  # an RRT route keeps a held object's gripper within 30 deg of vertical
MAKE_WAY_COOLDOWN = 4.0  # s before an arm asks the same idle arm to make way again
# An idle arm in the way on the same rail moves this much further than Rail.gap
# from the arm that asked.
RAIL_YIELD = 0.14
# Concurrent execution: where an arm waits for its next step, beside the
# place that step works at: this far from it (m), nearest first ...
STAGE_DISTANCES = (0.10, 0.12, 0.14)
# ... in these directions, turned from the one towards the arm's base
# (degrees) ...
STAGE_TURNS = (0.0,)
# ... at least this far from the line along which any arm whose step comes
# first reaches in to that place (its base to the place; m) ...
STAGE_CORRIDOR = 0.09
# ... with the TCP this high (m; a top-down TCP above about 8 cm is beyond
# the SO101 there) ...
STAGE_HEIGHTS = (0.07, 0.06, 0.08)
# ... and the gripper turned by one of these about vertical from how it is now
# (the least joint motion wins: a big wrist turn is slow).
STAGE_YAWS = (0.0, 45.0, -45.0, 90.0, -90.0)
# Where an arm works when it puts something down or picks it up: the TCP
# this high over the spot (m), to keep a waiting arm clear of it and of the
# way there (joint samples from where the arm is headed now).
WORK_HEIGHTS = (0.04, 0.08)
WORK_PATH_SAMPLES = 6
# Which steps an idle arm moves ahead for. Taking an object in an air
# handover: its standby pose is made for waiting there. Putting something
# down or picking it up at a place other arms also work at: three SO101s
# round one 12 cm pad leave too little room to wait beside it (an arm 10 cm
# away stops the next one coming in), so the arm waits where
# its last step ended instead.
STAGE_FOR = ("take",)
# ... but not while an arm whose step comes first at the same place (within
# SAME_SPOT m) is still on its way there: like a leg that does not start its
# swing while its neighbour swings (Walknet rule 1),
# an arm moves ahead only once each such neighbour has got to the place and
# is working there (WORKING), and starts its own step once the neighbour has
# lifted clear (effect_done; rule 3).
SAME_SPOT = 0.12
WORKING = ("at_work", "released", "grasped", "lifted")
# A single-arm step counts as done once it has lifted clear (effect_done),
# while the arm backs off; the steps after it start then.
EARLY_DONE = False
IDLE_HOLD_AFTER_YIELD = 2.0   # s an arm that made way does not move ahead or home again
WAITING_AFTER = 0.4           # s held back after which an arm counts as staying put
# Who goes first when two arms want the same space (concurrent execution).
# A working arm whose motion is held back keeps a claim on the way it asked
# for; a motion another arm asks for that would sweep through that way,
# while that arm staying where it is would not, may have to wait (at most
# YIELD_MAX s). YIELD_RULE says when:
#   None          never (the motion asked for first that fits goes);
#   "first_come"  the claim is older than this arm's own wait;
#   "critical"    the claimant's steps left (the longest chain from its
#                 step to the end of the plan) outweigh this arm's, or tie
#                 and it came first.
# swap3's B, crossing over S, waited turn after turn while A and C used S;
# letting it through first freed it but slowed the plan, as A and C carry
# the long chain.
YIELD_RULE: str | None = "critical"
YIELD_MAX = 3.0
# A hand-on put down on a fixture for another arm waits until that arm can
# take it up right away. False: as soon as the plan allows.
HANDON_WHEN_READY = True
CLAIM_FRESH = 0.5             # s a held-back arm's claim lasts without being asked again
# Weights of steps in a chain (steps left): going home is short, a handover long.
STEP_WEIGHTS = {"home": 0.5, "handover": 1.5}
PARK_RETRY = 1.0              # s before an arm whose way home was blocked tries again

# Replanner: (failure packet, completed-step summaries, world) -> new graph or None.
Replanner = Callable[[dict, list[str], World], "TaskGraph | None"]


@dataclass
class _Run:
    node: Node
    gens: dict[str, SkillGen]
    outcomes: dict[str, Outcome | None]
    attempts: dict[str, int] = field(default_factory=dict)
    early: bool = False   # counted as done before its arm got home (effect_done)


@dataclass
class EpisodeResult:
    success: bool
    status: str               # success | escalated | timeout
    sim_time: float
    node_state: dict[str, str]
    failures: list[dict]
    decisions: int
    retries: int
    reserve_denials: int
    replans: int = 0
    detail: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Coordinator:
    def __init__(self, scene: Scene, graph: TaskGraph, policy: Policy,
                 trace: Trace | None = None, control_dt: float = 0.02, max_time: float = 120.0,
                 success_goal: list[str] | None = None, replanner: Replanner | None = None,
                 max_replans: int = 2, hooks: Sequence[Callable[[Coordinator], None]] = (),
                 world_hooks: Callable[[], list] | None = None,
                 perception: Perception | None = None, early_release: bool = False,
                 make_way: bool = True, concurrent: bool = False):
        self.scene = scene
        # Concurrent execution (see the module docstring). `chain` is what
        # the skills read: end a step without going home.
        self.concurrent = self.chain = concurrent
        self.idle_moves: dict[str, tuple[str, SkillGen]] = {}   # arm -> (stage | park, motion)
        self._idle_hold: dict[str, float] = {}   # arm -> no idle move before this time
        self._staged: dict[str, str] = {}        # arm -> the step it last tried to move ahead for
        self._countered: dict[str, str] = {}     # arm -> the partner's twist step it turned against
        self._ahead: dict[str, str] = {}         # arm -> the step it did move ahead for
        self._denied_since: dict[str, float] = {}   # arm -> since when its motion waits
        self.anchored: set[str] = set()              # arms holding something in place (hold)
        # arm -> (path, ignore, when last asked): the way a held-back working
        # arm keeps asking for (YIELD_RULE).
        self._claims: dict[str, tuple[np.ndarray, set[int], float]] = {}
        self._chain_cache: dict[tuple[int, str], float] = {}
        # arm -> (step, how far it has got, since when): "start" when the
        # step starts, then what its skill reports (progress).
        self.phases: dict[str, tuple[str | None, str, float]] = {}
        # An arm whose motion is refused because an idle arm is in the way
        # asks that arm, through the blackboard, to make way; the idle arm's
        # decider chooses where to hold back, or to stay (ArmAgent.make_way).
        self.make_way = make_way
        self.yielding: dict[str, tuple[str, SkillGen]] = {}   # arm -> (asked by, its motion)
        self._asked: dict[tuple[str, str], float] = {}
        # A single-arm step counts as done, and gives up its zones, once its
        # arm has done what the step is for and lifted clear (effect_done),
        # not when the arm is back home: the steps after it start that much
        # sooner. The arm stays busy until it is home.
        self.early_release = early_release
        self.trace = trace or Trace()
        # Success is judged on the task's goal, not on whatever goal a planner wrote.
        self.success_goal = list(success_goal) if success_goal is not None else list(graph.goal)
        self.replanner = replanner
        self.max_replans = max_replans
        self.hooks = list(hooks)
        if studded(scene.cfg) and not any(isinstance(h, SnapHook) for h in self.hooks):
            # Bricks snap together in every run and dry run (sim/bricks.py):
            # it is how they are, not part of a task.
            self.hooks.append(SnapHook())
        self.world_hooks = world_hooks   # fresh task hooks for a replan's dry runs
        self.max_time = max_time
        self.substeps = max(1, round(control_dt / scene.model.opt.timestep))
        self.dt = self.substeps * scene.model.opt.timestep
        self.t = 0.0

        self.reach = reach_maps_for_scene(scene)
        self.leases = ZoneLeases([z.name for z in scene.cfg.work_zones()],
                                 areas=[z.name for z in scene.cfg.zones if z.area])
        self.preds = PredicateEngine(scene, self.reach, lease_holder=self.leases.holder)
        self.checker = CollisionChecker(scene.checker_model, scene.arms)
        self.bb = Blackboard(leases=self.leases, arms={n: ArmStatus(n) for n in scene.arms})
        # One perception shared by the arms: estimates are drawn per arm and object.
        self.perception = perception or Perception()
        self.agents = {name: ArmAgent(scene, arm, self.preds, self.bb, self, policy, self.trace,
                                      self.perception)
                       for name, arm in scene.arms.items()}
        self.running: dict[str, _Run] = {}
        self.preds.update(0.0)
        self._install(graph)
        self._failure: dict | None = None
        self._replans = 0
        self._done_log: list[str] = []
        self._drop_since: dict[str, float] = {}
        self._goal_since: float | None = None
        self._last_preds: frozenset[str] = frozenset()
        self._denials = 0
        self._last_denial_log: dict[str, float] = {}
        self.preds.update(0.0)
        self.bb.predicates = self.preds.snapshot()

    # --- MotionService --------------------------------------------------------
    def now(self) -> float:
        return self.t

    def _zone_block(self, arm: str, path: np.ndarray, slide=None) -> str | None:
        """Why the TCP may not follow `path` yet as far as zone leases go:
        it would enter a zone this arm's step does not hold. None if it may."""
        node = self.bb.arms[arm].node
        tcp_now = self.scene.arms[arm].tcp(self.scene.data)[0]
        tcps = self.checker.tcp_samples(arm, with_slide(path, slide), self.scene.data.qpos)
        for z in self.scene.cfg.work_zones():
            if not any(z.contains(p) for p in tcps):
                continue
            holder = self.leases.holder(z.name)
            if holder == node:
                continue
            if self.concurrent and holder is None:
                continue   # nobody's zone: only the collision check decides
            if z.contains(tcp_now) and not z.contains(tcps[-1]):
                continue  # leaving the zone is always allowed (collisions still checked)
            if self.concurrent and not z.contains(tcps[-1]):
                continue  # passing over it: the collision precheck decides
            return f"zone {z.name} leased by {holder}"
        return None

    def take_zone(self, arm: str, zone: str) -> bool:
        """A standing step (sort) does not know beforehand which
        zones it will work in, so it takes one just while it works there.
        Step by step that is a lease for its node, and no other step enters
        meanwhile; concurrent, the collision checks alone decide, as in any
        zone nobody holds. False: not now, ask again."""
        if self.concurrent:
            return True
        node = self.bb.arms[arm].node
        if not self.leases.try_acquire([zone], node, self.t):
            return False
        self.trace.event(self.t, "lease", node=node, zones=[zone], action="acquire")
        return True

    def give_zone(self, arm: str, zone: str) -> None:
        if self.concurrent:
            return
        node = self.bb.arms[arm].node
        if self.leases.release(node, [zone]):
            self.trace.event(self.t, "lease", node=node, zones=[zone], action="release")

    def last_step(self, arm: str) -> bool:
        """Concurrent execution: is the arm's running step its last one
        before going home (nothing after it but home steps)?"""
        if not self.concurrent:
            return False
        running = self.bb.arms[arm].node
        return not any(arm in n.arms and n.id != running
                       and self.bb.node_state[n.id] in (PENDING, RUNNING)
                       and not (n.type == "skill" and n.skill == "home")
                       for n in self.graph.nodes)

    def puts_down_then_home(self, arm: str, node_id: str) -> bool:
        """Concurrent execution (lib.END_COMFORT): after step `node_id`,
        has the arm exactly one more step (setting down or handing on what it
        took there) and then nothing but going home?"""
        if not self.concurrent or node_id not in self._order:
            return False
        later = [self.graph.node(n) for n in self._order[self._order.index(node_id) + 1:]]
        later = [n for n in later if arm in n.arms and self.bb.node_state.get(n.id) == PENDING
                 and not (n.type == "skill" and n.skill == "home")]
        if len(later) != 1:
            return False
        nxt = later[0]
        if nxt.type == "handover":
            return True
        if nxt.skill not in ("place", "give"):
            return False
        # Not into a sorter's hole nor onto its lid: the block must line up
        # with the hole (shapes3 dev seeds 3 and 9).
        target = nxt.args.get("target")
        sorters = {f.name for f in self.scene.cfg.fixtures if f.holes}
        if target in sorters or find_hole(self.scene.cfg, target) is not None:
            return False
        rest = [n for n in self._order[self._order.index(nxt.id) + 1:]
                if not (self.graph.node(n).type == "skill" and self.graph.node(n).skill == "home")]
        if lib.END_COMFORT == "last":
            return not rest   # only the arm that finishes the plan
        if lib.END_COMFORT == "next+last":
            # Only where the arm's end matters: another arm works on after
            # it (its way out times the next one's way in), or it finishes
            # the plan (its way home ends the episode). Elsewhere the grasp
            # turned round can put the wrist camera in a busy arm's way
            # (swap3 fresh seeds 616, 619).
            others = [s for a, s in self.graph.edges if a == nxt.id
                      and set(self.graph.node(s).arms) - {arm}
                      and not (self.graph.node(s).type == "skill" and self.graph.node(s).skill == "home")]
            return bool(others) or not rest
        return True

    def others_done(self, arm: str) -> bool:
        """Concurrent execution: has every other arm nothing left to do but
        go home (no step of theirs pending or running)?"""
        return not any(set(n.arms) - {arm} and self.bb.node_state[n.id] in (PENDING, RUNNING)
                       and not (n.type == "skill" and n.skill == "home")
                       for n in self.graph.nodes)

    def next_waits(self, arm: str) -> bool:
        """Concurrent execution: does the arm's next step (after the one it
        runs) wait on a step of another arm that is not done?"""
        nxt = self._next_node(arm)
        return nxt is not None and bool(self._waits_on(nxt, arm))

    def handing_on(self, arm: str) -> bool:
        """lib.EXIT_UP: does a step of another arm wait on the
        one this arm is running and work on what it moved or where it put it
        (put something on it, take it away)?"""
        node = self.graph.node(self.bb.arms[arm].node) if self.bb.arms[arm].node else None
        if node is None or node.type != "skill":
            return False
        mine = {node.args.get("obj"), node.args.get("target")} - {None}
        for a, b in self.graph.edges:
            if a != node.id:
                continue
            nxt = self.graph.node(b)
            if arm in nxt.arms:
                continue
            theirs = ({nxt.obj} if nxt.type == "handover"
                      else {nxt.args.get("obj"), nxt.args.get("target")}) - {None}
            if mine & theirs:
                return True
        return False

    def anchor(self, arm: str, on: bool) -> None:
        """An arm holding something in place for another (hold) neither makes
        way nor goes home on its own until it lets go (release)."""
        if on:
            self.anchored.add(arm)
        else:
            self.anchored.discard(arm)

    def event(self, arm: str, kind: str, **fields) -> None:
        """A skill records something worth knowing afterwards (e.g. a block
        stuck on a sorter's lid, taken up again)."""
        self.trace.event(self.t, kind, arm=arm, node=self.bb.arms[arm].node, **fields)

    def progress(self, arm: str, phase: str) -> None:
        """A skill says where its step has got to (library._progress)."""
        self.phases[arm] = (self.bb.arms[arm].node, phase, self.t)
        if self.concurrent:
            self.trace.event(self.t, "progress", arm=arm, node=self.bb.arms[arm].node,
                             phase=phase)

    def effect_done(self, arm: str) -> None:
        """The arm's step has done what it is for (let go of what it brought,
        or lifted what it took) and the arm is clear; what is left is its way
        home. With early_release, and if the step's posts hold, it counts as
        done for the steps after it from now on and gives up its zones.
        Collisions on the way home are checked as for any motion."""
        if self.early_release or (self.concurrent and EARLY_DONE):
            self._count_done(arm)

    def hand_on(self, arm: str) -> None:
        """lib.PIPELINE: the arm has let go of what it
        brought and reserved its way home as one motion: if the step's posts
        hold, it counts as done for the steps after it from now on, and their
        arms time their ways in by that motion."""
        if self.concurrent:
            self._count_done(arm)

    def may_hand_on(self, arm: str) -> bool:
        """Would hand_on count the arm's running step as done now?"""
        return self.concurrent and self._early_run(arm) is not None

    def _early_run(self, arm: str) -> _Run | None:
        """The arm's running step, if it may count as done before it ends:
        a one-arm skill step whose posts hold."""
        run = self.running.get(self.bb.arms[arm].node or "")
        if run is None or run.node.type != "skill" or len(run.node.arms) != 1:
            return None
        if not all(self.preds.holds(p) for p in self._posts(run.node)):
            return None   # the step ends as usual and its posts are checked then
        return run

    def _count_done(self, arm: str) -> None:
        run = self._early_run(arm)
        if run is None:
            return
        released = self.leases.release(run.node.id)
        self.bb.node_state[run.node.id] = DONE
        run.early = True
        self.trace.event(self.t, "node_effect", node=run.node.id, zones=released)
        if self.concurrent:
            self._tell_waiting(run.node)

    def zones_clear(self, arm: str, path: np.ndarray) -> bool:
        """Would `path` keep out of every zone this arm's step does not hold?
        Used to choose between routes; reserves nothing."""
        return self._zone_block(arm, np.asarray(path)) is None

    def slide_at(self, arm: str, t: float) -> float:
        """Where an arm's carriage is at time t, as reserved."""
        s = self.bb.arms[arm]
        if s.slides:
            return float(config_at([np.atleast_1d(v) for v in s.slides], s.reserved_t0,
                                   s.reserved_span, t)[0])
        return self.scene.arms[arm].slide(self.scene.data)

    def rail_neighbours(self, arm: str) -> list[str]:
        """The other arms on this arm's rail."""
        rail = self.scene.arms[arm].rail
        return [] if rail is None else [o for o, a in self.scene.arms.items()
                                       if o != arm and a.rail == rail]

    def rail_conflict(self, arm: str, slide, duration: float | None) -> str | None:
        """An arm on the same rail that this carriage's travel through `slide`
        (positions, over `duration` s from now on the minimum-jerk time law)
        would come within Rail.gap of, or pass: the arms on a rail keep their
        order. None if there is none."""
        me = self.scene.arms[arm]
        rail = self.scene.cfg.rail(me.rail)
        xs = me.mount.pos[0] + np.asarray(slide, dtype=float).reshape(-1)
        span = max(float(duration or 0.0), 0.0)
        ts = self.t + np.linspace(0.0, span, max(2, len(xs))) if span > 0 else [self.t]
        for o in self.rail_neighbours(arm):
            other = self.scene.arms[o]
            left = other.mount.pos[0] < me.mount.pos[0]
            st = self.bb.arms[o]
            last = max(self.t + span, st.reserved_t0 + st.reserved_span if st.slides else 0.0)
            times = list(ts) + ([last] if last > ts[-1] else [])
            for t in times:
                x = float(config_at([np.atleast_1d(v) for v in xs], self.t, span, t)[0])
                xo = other.mount.pos[0] + self.slide_at(o, t)
                if (x - xo < rail.gap - 1e-6) if left else (xo - x < rail.gap - 1e-6):
                    return o
        return None

    def _reserved(self, arm: str, last: bool = False) -> list[np.ndarray]:
        """An arm's reserved configurations (only the last with `last`), with
        its carriage's positions if it is travelling (collision.with_slide);
        where it stands if it has none."""
        s = self.bb.arms[arm]
        if not s.reserved:
            return [self.scene.arms[arm].q(self.scene.data)]
        qs, slides = s.reserved, s.slides
        if last:
            qs, slides = qs[-1:], slides[-1:]
        if slides:
            return list(with_slide(np.asarray(qs), slides))
        return list(qs)

    def reserve(self, arm: str, path: np.ndarray, ignore_geoms: set[int],
                duration: float | None = None, slide=None) -> CollisionReport:
        """`duration`: how long the motion along `path` will take from now.
        Given, concurrent execution checks it in space and time: against
        where the other arms will be at each moment, not anywhere along
        their reserved motions. `slide`: the carriage's positions along the
        motion, one per sample of `path`, for an arm travelling along its
        rail; it keeps its order and Rail.gap from the other
        arms on the rail (rail_conflict)."""
        data = self.scene.data
        if (blocked := self._zone_block(arm, path, slide)) is not None:
            return self._deny(arm, CollisionReport(False, [(arm, blocked)]))
        if slide is not None and (other := self.rail_conflict(arm, slide, duration)) is not None:
            return self._deny(arm, CollisionReport(False, [(arm, f"{other} on the rail")]))
        held = {a: [o for o in self.scene.object_names() if self.preds.holding(a, o)]
                for a in self.scene.arms}
        held = {a: objs for a, objs in held.items() if objs}
        timed = self.concurrent and duration is not None
        mine = with_slide(path, slide) if slide is not None else path
        if timed:
            others = {o: (self._reserved(o), s.reserved_t0,
                          s.reserved_span if s.reserved else 0.0)
                      for o, s in self.bb.arms.items() if o != arm}
            report = self.checker.check_timed(arm, mine, duration, self.t, data.qpos, others,
                                              ignore_geoms, held=held)
        else:
            reserved = {o: self._reserved(o) for o in self.bb.arms if o != arm}
            report = self.checker.check_path(arm, mine, data.qpos, reserved, ignore_geoms,
                                             held=held)
        if not report.ok:
            if arm not in self.idle_moves:   # moving ahead or home never makes others move
                self._ask_to_make_way(arm, path, ignore_geoms, report)
            if self.concurrent and self._on_step(arm):
                self._claims[arm] = (np.asarray(path), set(ignore_geoms), self.t)
            return self._deny(arm, report)
        if self.concurrent and YIELD_RULE and (first := self._came_first(arm, mine, held)):
            return self._deny(arm, CollisionReport(False, [(arm, f"{first} first")]))
        status = self.bb.arms[arm]
        status.reserved = list(np.asarray(path))
        status.slides = ([float(v) for v in np.broadcast_to(np.asarray(slide, dtype=float)
                                                             .reshape(-1), (len(path),))]
                         if slide is not None else [])
        status.reserved_t0, status.reserved_span = self.t, (duration if timed else 0.0)
        self._denied_since.pop(arm, None)
        self._claims.pop(arm, None)
        return report

    def _came_first(self, arm: str, path: np.ndarray, held: dict[str, list[str]]) -> str | None:
        """A held-back working arm that goes before `arm` by YIELD_RULE, for
        a way that `path` would sweep through but that `arm` staying where
        it is leaves free: `arm` lets it through first (at most YIELD_MAX s
        in all)."""
        since = self._denied_since.get(arm, self.t)
        if self.t - since >= YIELD_MAX:
            return None
        mine = self._steps_left(arm)
        data = self.scene.data
        here = [self.scene.arms[arm].q(data)]
        partners = self._partners(arm)
        for other, (way, ignore, asked) in sorted(self._claims.items(),
                                                  key=lambda kv: self._denied_since.get(kv[0], 0.0)):
            if other == arm or other in partners or self.t - asked > CLAIM_FRESH:
                continue
            if not self._on_step(other):
                continue
            earlier = self._denied_since.get(other, self.t) < since
            if YIELD_RULE == "critical":
                theirs = self._steps_left(other)
                if theirs < mine - 1e-9 or (abs(theirs - mine) <= 1e-9 and not earlier):
                    continue
            elif not earlier:
                continue
            # Only `arm` and `other` count here: a third arm holding `other`
            # back moves on by itself.
            rest = set(ignore) | self._geoms_of(set(self.scene.arms) - {arm, other}, held)
            if not self.checker.check_path(other, way, data.qpos, {arm: here}, rest,
                                           held=held).ok:
                continue   # held back by `arm` where it is (it must move), or by what stays
            if not self.checker.check_path(other, way, data.qpos, {arm: list(path)}, rest,
                                           held=held).ok:
                return other
        return None

    def _geoms_of(self, arms: set[str], held: dict[str, list[str]]) -> set[int]:
        """The collision geoms of these arms and of what they hold."""
        out: set[int] = set()
        for a in arms:
            out |= set(self.scene.arms[a].geom_ids)
            for obj in held.get(a, ()):
                g = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_GEOM, obj)
                if g >= 0:
                    out.add(g)
        return out

    def _steps_left(self, arm: str) -> float:
        """How much of the plan hangs on this arm's step: the weighted
        longest chain of steps from it to the end (0 off a step)."""
        node = self.bb.arms[arm].node
        if not self._on_step(arm) or not node:
            return 0.0
        key = (id(self.graph), node)
        if key not in self._chain_cache:
            after: dict[str, list[str]] = {}
            for a, b in self.graph.edges:
                after.setdefault(a, []).append(b)
            longest: dict[str, float] = {}
            for nid in reversed(self.graph.topo_order()):
                n = self.graph.node(nid)
                w = STEP_WEIGHTS.get("handover" if n.type == "handover" else n.skill or "", 1.0)
                longest[nid] = w + max((longest[b] for b in after.get(nid, ())), default=0.0)
            for nid, v in longest.items():
                self._chain_cache[(id(self.graph), nid)] = v
        return self._chain_cache.get(key, 0.0)

    def _on_step(self, arm: str) -> bool:
        """Running a step (not moving ahead, going home or making way)."""
        return (self.bb.arms[arm].state == "busy" and arm not in self.idle_moves
                and arm not in self.yielding)

    def _partners(self, arm: str) -> set[str]:
        """The arms in a step with this one (a handover's giver and taker)."""
        node = self.bb.arms[arm].node
        return {a for a, st in self.bb.arms.items() if a != arm and node and st.node == node}

    def _probe(self, arm: str, path: np.ndarray, ignore_geoms: set[int],
               others: dict[str, np.ndarray] | None, dense: bool = True) -> CollisionReport:
        data = self.scene.data
        if self.concurrent:
            # Choosing between options, an arm looks at where the others will
            # be once their current motions end: the motion it then starts is
            # checked in space and time when it reserves it (reserve).
            reserved = {o: self._reserved(o, last=True) for o in self.bb.arms if o != arm}
        else:
            reserved = {o: self._reserved(o) for o in self.bb.arms if o != arm}
        for o, q in (others or {}).items():
            reserved[o] = [np.asarray(q)]
        held = {a: [o for o in self.scene.object_names() if self.preds.holding(a, o)]
                for a in self.scene.arms}
        return self.checker.check_path(arm, np.asarray(path), data.qpos, reserved, ignore_geoms,
                                       held={a: objs for a, objs in held.items() if objs},
                                       dense=dense)

    def path_clear(self, arm: str, path: np.ndarray, ignore_geoms: set[int] = frozenset(),
                   others: dict[str, np.ndarray] | None = None) -> bool:
        """Would `path` (a single configuration, or samples starting at the
        current one) be clear of the other arms' current reservations, the
        scene and the arm itself? `others` overrides where some arms are
        assumed to be (e.g. a giver's predicted hold pose). Used to choose
        between options; reserves nothing."""
        return self._probe(arm, path, ignore_geoms, others).ok

    def path_hits(self, arm: str, path: np.ndarray,
                  ignore_geoms: set[int] = frozenset()) -> set[str] | None:
        """None if `path` is clear; else what it runs into: arm names, or
        the first part of a scene geom's name."""
        pairs = self.path_pairs(arm, path, ignore_geoms)
        return None if pairs is None else {g.split("/", 1)[0] for pair in pairs for g in pair}

    def path_pairs(self, arm: str, path: np.ndarray,
                   ignore_geoms: set[int] = frozenset()) -> list[tuple[str, str]] | None:
        """None if `path` is clear; else the geom pairs (the arm's own or
        what it holds, what that runs into) at the first sample that hits
        something. Both are the arm's own links in a self-collision."""
        report = self._probe(arm, path, ignore_geoms, None)
        return None if report.ok else list(report.pairs)

    def pose_clear(self, arm: str, q: np.ndarray, ignore_geoms: set[int] = frozenset()) -> bool:
        return self.path_clear(arm, np.asarray(q)[None], ignore_geoms)

    def fixed_in_the_way(self, arm: str, q_goal: np.ndarray,
                         ignore_geoms: set[int] = frozenset()) -> bool:
        """Does only what stays where it is block the straight joint route to
        q_goal: the arm itself, the static scene, idle arms (no busy arm)?"""
        q0 = self.scene.arms[arm].q(self.scene.data)
        straight = self._probe(arm, np.linspace(q0, np.asarray(q_goal, float), 12),
                               ignore_geoms, None)
        hit = {g.split("/", 1)[0] for pair in straight.pairs for g in pair}
        if self.concurrent:
            # Arms that move on (busy, moving ahead or home) open the way by
            # themselves; one held back waiting stays put, like an idle one.
            return not any(a in self.scene.arms and a != arm and self.moving_on(a) for a in hit)
        return not any(a in self.scene.arms and a != arm and self.bb.arms[a].state != "idle"
                       for a in hit)

    def plan_around(self, arm: str, q_goal: np.ndarray,
                    ignore_geoms: set[int] = frozenset()) -> np.ndarray | None:
        """A joint path from the arm's current configuration to q_goal found
        by RRT-Connect, checked exactly as the precheck will check it, or
        None. Only tried when what blocks the direct route stays where it is:
        the arm itself, the static scene, or an idle arm (one with no step
        running, which does not move until its next step starts; it then
        waits for this path like for any other reservation). A busy arm may
        still move out of the way, and waiting for it is the existing
        behaviour."""
        q0 = self.scene.arms[arm].q(self.scene.data)
        q_goal = np.asarray(q_goal, float)
        if not self.fixed_in_the_way(arm, q_goal, ignore_geoms):
            return None
        a = self.scene.arms[arm]
        # Carrying something, keep the gripper pointing roughly down: a free
        # joint-space route can turn it over and drop what it holds.
        carrying = any(self.preds.holding(arm, o) for o in self.scene.object_names())

        def valid(q: np.ndarray) -> bool:
            if carrying and self.checker.tcp_tilt_cos(arm, q) < CARRY_TILT_COS:
                return False
            # Pairs already near at the start may persist but not close in.
            # Only q itself: rrt_connect checks the edges between nodes.
            return self._probe(arm, np.vstack([q0, q]), ignore_geoms, None, dense=False).ok

        seed = int(np.abs(np.round(np.concatenate([q0, q_goal]) * 1000)).sum()) % (2**31)
        return rrt_connect(q0, q_goal, valid, a.lo, a.hi, seed=seed)

    def blockers(self, arm: str, q: np.ndarray, ignore_geoms: set[int] = frozenset()) -> list[str]:
        """The other arms a pose would run into where they are now. Geoms of
        an arm are named '<arm>/...', so the arm is read off the hit pairs."""
        report = self._probe(arm, np.asarray(q)[None], ignore_geoms, None)
        hit = {other.split("/", 1)[0] for _, other in report.pairs}
        return sorted(a for a in hit if a in self.scene.arms and a != arm)

    def _ask_to_make_way(self, arm: str, path: np.ndarray, ignore_geoms: set[int],
                         report: CollisionReport) -> None:
        """Ask the idle arms in the way of `path` to make way (see make_way)."""
        if not self.make_way:
            return
        hit = {g.split("/", 1)[0] for pair in report.pairs for g in pair}
        for other in sorted(hit & set(self.scene.arms) - {arm}):
            status = self.bb.arms[other]
            if status.state != "idle" or other in self.yielding or other in self.anchored:
                continue
            if other in self.idle_moves and self.idle_moves[other][0] == "park":
                continue   # on its way home, out of the way: wait for it
            if self.t - self._asked.get((arm, other), -1e9) < MAKE_WAY_COOLDOWN:
                continue
            self._asked[(arm, other)] = self.t
            if other in self.idle_moves:
                self._stop_idle_move(other)
            self._idle_hold[other] = self.t + IDLE_HOLD_AFTER_YIELD
            self.bb.post(arm, "ask_partner_adjust", to=other,
                         reason="in the way of my next motion")
            self.trace.event(self.t, "message", sender=arm, to=other, message="ask_partner_adjust")
            gen = None
            if other in self.rail_neighbours(arm):
                # an idle neighbour on the same rail moves along
                # it, out of the way, rather than holding back where it is.
                me = self.scene.arms[arm]
                x_me = me.mount.pos[0] + me.slide(self.scene.data)
                gen = self.agents[other].slide_away(arm, x_me, extra=RAIL_YIELD)
            if gen is None:
                gen = self.agents[other].make_way(arm, np.asarray(path), set(ignore_geoms))
            self.trace.event(self.t, "make_way", arm=other, requester=arm, moves=gen is not None)
            if gen is None:
                continue
            status.state, status.node, status.skill = "busy", f"make_way:{arm}", "make_way"
            status.intent = f"make way for {arm}"
            self.yielding[other] = (arm, gen)

    def ask_slide(self, arm: str, s_needed: float) -> None:
        """An arm whose station (slide value `s_needed`) lies beyond another
        carriage on its rail asks that one, if it is idle, to travel out of
        its way (ArmAgent.slide_away)."""
        if not self.make_way:
            return
        me = self.scene.arms[arm]
        gap = self.scene.cfg.rail(me.rail).gap
        x_needed = me.mount.pos[0] + s_needed
        for other in self.rail_neighbours(arm):
            status = self.bb.arms[other]
            if status.state != "idle" or other in self.yielding or other in self.anchored:
                continue
            o = self.scene.arms[other]
            x_o = o.mount.pos[0] + o.slide(self.scene.data)
            right = o.mount.pos[0] > me.mount.pos[0]
            if (x_o - x_needed if right else x_needed - x_o) >= gap - 1e-6:
                continue   # not in the way
            if self.t - self._asked.get((arm, other), -1e9) < MAKE_WAY_COOLDOWN:
                continue
            self._asked[(arm, other)] = self.t
            if other in self.idle_moves:
                self._stop_idle_move(other)
            self._idle_hold[other] = self.t + IDLE_HOLD_AFTER_YIELD
            gen = self.agents[other].slide_away(arm, x_needed)
            self.trace.event(self.t, "make_way", arm=other, requester=arm, moves=gen is not None,
                             rail=True)
            if gen is None:
                continue
            self.bb.post(arm, "ask_partner_adjust", to=other, reason="in my way along the rail")
            status.state, status.node, status.skill = "busy", f"make_way:{arm}", "make_way"
            status.intent = f"make way for {arm} along the rail"
            self.yielding[other] = (arm, gen)

    def _deny(self, arm: str, report: CollisionReport) -> CollisionReport:
        self._denials += 1
        self._denied_since.setdefault(arm, self.t)
        if self.t - self._last_denial_log.get(arm, -1.0) >= 1.0:
            self._last_denial_log[arm] = self.t
            self.trace.event(self.t, "reserve_denied", arm=arm, reason=report.summary())
        return report

    def moving_on(self, arm: str) -> bool:
        """Concurrent execution: will this arm get out of where it is by
        itself? Yes if it runs a step or moves ahead or home, unless its
        motion has been held back for a while (it then stays put, and others
        must find a way round it)."""
        waiting = self.t - self._denied_since.get(arm, self.t) >= WAITING_AFTER
        return (self.bb.arms[arm].state != "idle" or arm in self.idle_moves
                or arm in self.yielding) and not waiting

    def release(self, arm: str) -> None:
        self._denied_since.pop(arm, None)
        self._claims.pop(arm, None)
        status = self.bb.arms[arm]
        status.reserved = [self.scene.arms[arm].q(self.scene.data)]
        status.slides = []
        status.reserved_t0, status.reserved_span = self.t, 0.0

    def world(self) -> World:
        return World(self.scene, self.preds, self.reach, concurrent=self.concurrent,
                     hooks=self.world_hooks)

    # --- plan management ------------------------------------------------------
    def _install(self, graph: TaskGraph) -> None:
        clash = [n.id for n in graph.nodes if n.id in self.bb.node_state]
        if clash:
            raise ValueError(f"plan reuses step ids {clash}")
        self.graph = graph
        # Infer zone leases (picks from / places into zones) whatever the plan's
        # source; the LLM planner's checker already did this, templates have not.
        from maroc.orchestrator.checks import symbolic_check

        symbolic_check(graph, self.world())
        for n in graph.nodes:
            self.bb.node_state[n.id] = PENDING
            if n.type == "handover":
                self.bb.handovers[n.id] = HandoverFSM(n.id, n.giver, n.taker, n.obj, n.zone)
        self._order = graph.topo_order()

    def _replan(self) -> bool:
        """Abort what is still running and ask the replanner for a new plan
        from the current state. Returns False if no plan is available."""
        from maroc.orchestrator.planner import PlanningFailed

        failure = self._failure
        for run in list(self.running.values()):
            self.trace.event(self.t, "abort", node=run.node.id)
            self._finish_node(run, ABORTED)
        for arm, (asked_by, gen) in list(self.yielding.items()):
            gen.close()
            self._end_make_way(arm, asked_by, Outcome(Result.ABORTED, "replanning"))
        for fsm in self.bb.handovers.values():
            if fsm.phase not in (Phase.DONE, Phase.FAILED):
                fsm.fail("aborted for replanning", self.t)
        if self.replanner is None or self._replans >= self.max_replans:
            return False
        try:
            graph = self.replanner(failure, list(self._done_log), self.world())
        except PlanningFailed as e:
            self.trace.event(self.t, "replan_failed", reason=str(e))
            return False
        if graph is None:
            self.trace.event(self.t, "replan_failed", reason="planner has no replan")
            return False
        self._replans += 1
        self.trace.event(self.t, "replan", failure=failure, graph=graph.to_dict())
        self._install(graph)
        self._failure = None
        return True

    # --- scheduling -----------------------------------------------------------
    def _lookahead(self, node: Node) -> dict:
        """Tell a pick whether its object is headed into an air handover, and
        a hold whether it steadies something for another arm to work on (a
        bottle whose cap another arm will unscrew)."""
        if node.skill == "carry":
            # The other arm carrying the same object at the same time.
            other = next((n.arm for n in self.graph.nodes
                          if n.id != node.id and n.type == "skill" and n.skill == "carry"
                          and n.args.get("obj") == node.args.get("obj")), None)
            return {"partner": other} if other else {}
        if node.skill == "hold":
            caps = {t.cap for t in self.scene.cfg.threads if t.bottle == node.args.get("obj")}
            for nid in self._order[self._order.index(node.id) + 1:]:
                nxt = self.graph.node(nid)
                if nxt.type == "skill" and nxt.skill == "twist" and nxt.args.get("obj") in caps:
                    return {"steady_for": nxt.arm, "work_on": nxt.args["obj"]}
            return {}
        if node.skill != "pick":
            return {}
        obj = node.args.get("obj")
        for nid in self._order[self._order.index(node.id) + 1:]:
            nxt = self.graph.node(nid)
            if nxt.type == "handover" and nxt.obj == obj and nxt.giver == node.arm:
                return {"give_to": nxt.taker, "zone": nxt.zone}
            if node.arm in nxt.arms:
                return {}
        return {}

    def _ready(self, node: Node) -> bool:
        if self.bb.node_state[node.id] != PENDING:
            return False
        if any(self.bb.node_state[p] != DONE for p in self.graph.predecessors(node.id)):
            return False
        if any(self.bb.arms[a].state != "idle" for a in node.arms):
            return False
        if HANDON_WHEN_READY and self._hand_on_early(node):
            return False
        return self.preds.holds_all(node.pre)

    def _hand_on_early(self, node: Node) -> bool:
        """A step putting something down on a fixture (a sorter's lid) for
        another arm to pick up: not before that arm could
        pick it up right away, its own steps before that pick done. Lying
        there meanwhile, it would be in the way of the work around it."""
        if node.type != "skill" or node.skill != "place":
            return False
        obj, target = node.args.get("obj"), node.args.get("target")
        if target not in {f.name for f in self.scene.cfg.fixtures}:
            return False
        for nxt in self.graph.nodes:
            if (nxt.type != "skill" or nxt.skill != "pick" or nxt.args.get("obj") != obj
                    or set(nxt.arms) & set(node.arms)):
                continue
            before = self.graph.predecessors(nxt.id)
            if node.id in before and any(self.bb.node_state[p] != DONE
                                         for p in before if p != node.id):
                return True
        return False

    def _dispatch(self, node: Node) -> None:
        if node.zones and not self.leases.try_acquire(node.zones, node.id, self.t):
            return
        for arm in node.arms:
            if arm in self.idle_moves:
                self._stop_idle_move(arm)   # its step starts from where it is
        if node.zones:
            self.trace.event(self.t, "lease", node=node.id, zones=node.zones, action="acquire")
        run = _Run(node, {}, {a: None for a in node.arms}, {a: 0 for a in node.arms})
        self.running[node.id] = run
        self.bb.node_state[node.id] = RUNNING
        self.trace.event(self.t, "node_start", node=node.id, spec=node.to_dict())
        for arm in node.arms:
            if node.id not in self.running:
                break  # an earlier participant escalated before starting
            self._start_arm(run, arm)

    def _start_arm(self, run: _Run, arm: str) -> None:
        node = run.node
        fsm = self.bb.handovers.get(node.id)
        status = self.bb.arms[arm]
        status.state, status.node, status.generation = "busy", node.id, status.generation + 1
        status.skill = node.skill or ("give" if arm == node.giver else "take")
        status.intent = f"{status.skill} {node.args.get('obj', node.obj) or ''}".strip()
        self.phases[arm] = (node.id, "start", self.t)
        gen = self.agents[arm].start(node, fsm, self._lookahead(node))
        if isinstance(gen, Outcome):  # escalated before starting
            self._fail_node(run, arm, gen)
            return
        run.gens[arm] = gen
        run.outcomes[arm] = None
        self.trace.event(self.t, "skill_start", arm=arm, node=node.id, skill=status.skill,
                         generation=status.generation, attempt=run.attempts[arm])

    def _end_make_way(self, arm: str, asked_by: str, outcome: Outcome | None) -> None:
        self.yielding.pop(arm, None)
        self._set_idle(arm)
        self._staged.pop(arm, None)   # it may move ahead again (after IDLE_HOLD_AFTER_YIELD)
        self.trace.event(self.t, "make_way_done", arm=arm, requester=asked_by,
                         result=(outcome or Outcome(Result.SUCCESS)).result.value)

    def _set_idle(self, arm: str) -> None:
        s = self.bb.arms[arm]
        s.state, s.node, s.skill, s.intent = "idle", None, None, ""
        self.release(arm)

    def _finish_node(self, run: _Run, state: str) -> None:
        node = run.node
        self.bb.node_state[node.id] = state
        if state == DONE:
            self._done_log.append(_summary(node))
            if self.concurrent and not run.early:
                self._tell_waiting(node)
        released = self.leases.release(node.id)
        if released:
            self.trace.event(self.t, "lease", node=node.id, zones=released, action="release")
        for arm in node.arms:
            gen = run.gens.pop(arm, None)
            if gen is not None:
                gen.close()
            self._set_idle(arm)
        self.running.pop(node.id, None)
        self.trace.event(self.t, "node_end", node=node.id, state=state)

    def _fail_node(self, run: _Run, arm: str, outcome: Outcome) -> None:
        fsm = self.bb.handovers.get(run.node.id)
        if fsm is not None:
            fsm.fail(f"{arm}: {outcome.result.value}", self.t)
        self._failure = {"node": run.node.id, "step": _summary(run.node), "arm": arm,
                         "result": outcome.result.value, "detail": outcome.detail}
        self.trace.event(self.t, "escalation", arm=arm, node=run.node.id,
                         result=outcome.result.value, detail=outcome.detail)
        self._finish_node(run, FAILED)

    def _on_skill_end(self, run: _Run, arm: str, outcome: Outcome) -> None:
        node = run.node
        status = self.bb.arms[arm]
        status.last_result = outcome.result.value
        run.outcomes[arm] = outcome
        run.gens.pop(arm, None)
        self.release(arm)
        self.trace.event(self.t, "skill_end", arm=arm, node=node.id, result=outcome.result.value,
                         detail=outcome.detail,
                         **({"blockers": list(outcome.blockers)} if outcome.blockers else {}))
        if outcome.ok:
            if all(o is not None and o.ok for o in run.outcomes.values()):
                missing = [p for p in self._posts(node) if not self.preds.holds(p)]
                if missing:
                    listed = ", ".join(repr(p.strip()) for p in missing)
                    self._handle_failure(run, arm, Outcome(
                        Result.FAIL_PLACE, f"every skill succeeded, but afterwards its post "
                                           f"{listed} did not hold"))
                    return
                self._finish_node(run, DONE)
            else:
                status.state = "idle"  # waiting for the partner to finish
            return
        if run.early:
            # Its work is done and the steps after it may be running: what
            # failed is the way home, and the arm stays where it stopped.
            self.trace.event(self.t, "after_effect_failure", arm=arm, node=node.id,
                             result=outcome.result.value)
            self._finish_node(run, DONE)
            return
        if outcome.escalated:
            self._fail_node(run, arm, outcome)
            return
        self._handle_failure(run, arm, outcome)

    def _posts(self, node: Node) -> list[str]:
        """The posts a step is judged by when it ends. Concurrent execution
        ends a step where its work ends, and sends an arm home only once it
        has nothing more to do: a planner's at_pose(<its arm>,home) on a step
        other than home is about the end (the goal says so too), not the
        step's (an LLM's release step)."""
        if not self.concurrent or node.skill == "home":
            return list(node.post)
        homes = {f"at_pose({a},home)" for a in node.arms}
        return [p for p in node.post if p.replace(" ", "") not in homes]

    def _handle_failure(self, run: _Run, arm: str, outcome: Outcome) -> None:
        node = run.node
        if self.agents[arm].recover(node, outcome, run.attempts[arm]):
            run.attempts[arm] += 1
            self.trace.event(self.t, "retry", arm=arm, node=node.id, attempt=run.attempts[arm])
            self._start_arm(run, arm)
        else:
            self._fail_node(run, arm, outcome)

    # --- concurrent execution: moving ahead, going home ---------------------
    def _msg(self, sender: str, kind: str, to: str | None = None, **args) -> None:
        self.bb.post(sender, kind, to=to, **args)
        self.trace.event(self.t, "message", sender=sender, to=to, message=kind, **args)

    def _next_node(self, arm: str) -> Node | None:
        """The arm's next step that has not started, in plan order."""
        for nid in self._order:
            n = self.graph.node(nid)
            if arm in n.arms and self.bb.node_state[nid] == PENDING:
                return n
        return None

    def _remaining(self, arm: str) -> bool:
        return any(arm in n.arms and self.bb.node_state[n.id] in (PENDING, RUNNING)
                   for n in self.graph.nodes)

    def _held(self, arm: str) -> list[str]:
        return [o for o in self.scene.object_names() if self.preds.holding(arm, o)]

    def _pan(self, arm: str) -> np.ndarray:
        a = self.scene.arms[arm]
        return np.array(self.scene.data.xanchor[a.joint_ids[0]][:2])

    def _ancestors(self, nid: str) -> set[str]:
        seen, todo = set(), list(self.graph.predecessors(nid))
        while todo:
            p = todo.pop()
            if p not in seen:
                seen.add(p)
                todo.extend(self.graph.predecessors(p))
        return seen

    def _at_node(self, thing: str | None, node: Node, depth: int = 0) -> np.ndarray | None:
        """Where on the table a fixture, zone or object will be when `node`
        runs: an object that an earlier step puts down is where that step
        puts it (followed down a stack)."""
        fixtures = {f.name: f for f in self.scene.cfg.fixtures}
        if thing in fixtures:
            return np.array(fixtures[thing].pos[:2], float)
        if thing in {z.name for z in self.scene.cfg.zones}:
            return np.array(self.scene.zone(thing).center, float)
        if thing in self.scene.object_names():
            if depth < 4:
                before = self._ancestors(node.id)
                for nid in reversed(self._order):
                    n = self.graph.node(nid)
                    if nid in before and n.skill == "place" and n.args.get("obj") == thing:
                        return self._at_node(n.args.get("target"), node, depth + 1)
            return np.array(self.preds.obj_pos(thing)[:2], float)
        return None

    def _waits_on(self, node: Node, arm: str) -> list[str]:
        """The other arms whose unfinished steps `node` waits for."""
        arms = set()
        for p in self.graph.predecessors(node.id):
            if self.bb.node_state[p] != DONE:
                arms.update(self.graph.node(p).arms)
        return sorted(arms - {arm})

    def _working(self, node: Node) -> dict[str, list[np.ndarray]]:
        """Where the other arms will be while doing the unfinished steps
        `node` waits for (directly or not): for each such step that puts
        something down or picks something up, its arm's configurations with
        the TCP over that spot (WORK_HEIGHTS), gripper down and turned as it
        is now, and on the way there from where the arm is headed now."""
        out: dict[str, list[np.ndarray]] = {}
        for pid in sorted(self._ancestors(node.id)):
            p = self.graph.node(pid)
            if self.bb.node_state[pid] == DONE or p.type != "skill" or p.arm in node.arms:
                continue
            if p.skill == "place":
                spot = self._at_node(p.args.get("target"), p)
            elif p.skill == "pick":
                spot = self._at_node(p.args.get("obj"), p)
            else:
                continue
            if spot is None:
                continue
            a = self.scene.arms[p.arm]
            q0 = a.q(self.scene.data)
            x = lib.horizontal(a.tcp(self.scene.data)[1][:, 0])
            if float(np.linalg.norm(x)) < 0.5:
                x = np.array([1.0, 0.0, 0.0])
            reserved = self.bb.arms[p.arm].reserved
            start = np.asarray(reserved[-1]) if reserved else q0
            for h in WORK_HEIGHTS:
                res = self.agents[p.arm].ik.solve(np.array([*spot, h]), top_down_frame(x), q0,
                                                  extra_seeds=(a.home_q,), max_iters=100)
                if res.ok:
                    out.setdefault(p.arm, []).extend(
                        np.linspace(start, res.q, WORK_PATH_SAMPLES)[1:])
        return out

    def _beside(self, arm: str, work: np.ndarray, node: Node) -> np.ndarray | None:
        """A pose to wait in for `node`, beside `work` (where it will work):
        gripper down, out of any zone another step holds, clear of the other
        arms where they are now and where they will work on the steps `node`
        waits for. Nearest to `work` first, then least joint motion."""
        a = self.scene.arms[arm]
        agent = self.agents[arm]
        q0 = a.q(self.scene.data)
        u = self._pan(arm) - work
        if float(np.linalg.norm(u)) < 1e-6:
            return None
        base = math.atan2(u[1], u[0])
        x0 = lib.horizontal(a.tcp(self.scene.data)[1][:, 0])
        yaw0 = math.atan2(x0[1], x0[0]) if float(np.linalg.norm(x0)) > 0.5 else base
        ignore = {self.scene.model.geom(o).id for o in self._held(arm)}
        mine = self.bb.arms[arm].node
        working = self._working(node)
        # The lines along which those arms will reach in: from their base,
        # from where their gripper is now and from where it is headed now.
        corridors = []
        for o in working:
            corridors.append((self._pan(o), work))
            corridors.append((self.scene.arms[o].tcp(self.scene.data)[0][:2], work))
            reserved = self.bb.arms[o].reserved
            if reserved:
                corridors.append((self.agents[o].ik.fk(np.asarray(reserved[-1]))[0][:2], work))

        def off_corridors(xy: np.ndarray) -> bool:
            for a0, a1 in corridors:
                d = a1 - a0
                t = float(np.clip((xy - a0) @ d / max(float(d @ d), 1e-9), 0.0, 1.0))
                if float(np.linalg.norm(xy - (a0 + t * d))) < STAGE_CORRIDOR:
                    return False
            return True

        for dist in STAGE_DISTANCES:
            for h in STAGE_HEIGHTS:
                best = None
                for turn in STAGE_TURNS:
                    az = base + math.radians(turn)
                    p = np.array([work[0] + dist * math.cos(az), work[1] + dist * math.sin(az), h])
                    if any(z.contains(p) and self.leases.holder(z.name) not in (None, mine)
                           for z in self.scene.cfg.work_zones()):
                        continue
                    if not off_corridors(p[:2]):
                        continue
                    for dyaw in STAGE_YAWS:
                        yaw = yaw0 + math.radians(dyaw)
                        R = top_down_frame(np.array([math.cos(yaw), math.sin(yaw), 0.0]))
                        res = agent.ik.solve(p, R, q0, extra_seeds=(a.home_q,), max_iters=100)
                        if not res.ok:
                            continue
                        motion = float(np.abs(res.q - q0).max())
                        if best is not None and motion >= best[0]:
                            continue
                        if not self.pose_clear(arm, res.q, ignore):
                            continue
                        if not all(self.path_clear(arm, res.q[None], ignore, others={o: q})
                                   for o, qs in working.items() for q in qs):
                            continue
                        best = (motion, res.q)
                if best is not None:
                    return best[1]
        return None

    def ask_way(self, arm: str, q: np.ndarray, ignore_geoms: set[int] = frozenset()) -> None:
        """Concurrent execution: an arm whose next motion (to configuration q)
        is blocked by an idle arm asks it to make way, as a refused
        reservation would."""
        if not self.concurrent:
            return
        report = self._probe(arm, np.asarray(q)[None], set(ignore_geoms), None)
        if not report.ok:
            self._ask_to_make_way(arm, np.asarray(q)[None], set(ignore_geoms), report)

    def _stage_target(self, arm: str, node: Node) -> tuple[np.ndarray, list[tuple]] | None:
        """Where the arm waits for `node` and what it says about it:
        (configuration, [(sender, kind, to, args)]), or None to stay put."""
        if any(p.replace(" ", "") == f"at_pose({arm},home)" for p in node.pre):
            return None
        others = self._waits_on(node, arm)
        if not others:
            return None   # waiting on nothing another arm does
        a = self.scene.arms[arm]
        if node.type == "handover":
            if arm != node.taker or "take" not in STAGE_FOR:
                return None
            d = lib.horizontal(np.append(self._pan(arm) - self._pan(node.giver), 0.0))
            centre = np.array(self.scene.zone(node.zone).center)
            standby = np.array([*(centre + lib.STANDBY_OUT * d[:2]), lib.STANDBY_H])
            R = top_down_frame(lib.camera_side_closing(d))
            res = self.agents[arm].ik.solve(standby, R, a.q(self.scene.data),
                                            extra_seeds=(a.home_q,))
            if not res.ok or not self.pose_clear(arm, res.q):
                return None
            return res.q, [(node.giver, "meet", arm, {"obj": node.obj, "zone": node.zone}),
                           (arm, "meet_ok", node.giver, {"obj": node.obj, "zone": node.zone})]
        obj = node.args.get("obj")
        if node.skill not in STAGE_FOR:
            return None
        if node.skill == "place":
            if obj not in self._held(arm):
                return None
            work = self._at_node(node.args.get("target"), node)
            say = {"what": "place", "obj": obj, "target": node.args.get("target")}
        elif node.skill == "pick":
            if self._held(arm):
                return None
            work = self._at_node(obj, node)
            zone = next((z.name for z in self.scene.cfg.zones
                         if work is not None and z.contains(work)), None)
            say = {"what": "pick", "obj": obj, "zone": zone}
        else:
            return None
        if work is None:
            return None
        q = self._beside(arm, work, node)
        if q is None:
            return None
        return q, [(arm, "intent", ", ".join(others), say)]

    def _spot(self, node: Node) -> np.ndarray | None:
        """Where on the table a place or pick step works."""
        if node.type != "skill" or node.skill not in ("place", "pick"):
            return None
        thing = node.args.get("target") if node.skill == "place" else node.args.get("obj")
        return self._at_node(thing, node)

    def _neighbours_at_work(self, arm: str, node: Node) -> bool:
        """May `arm` move ahead for `node` yet? Not while a step of another
        arm that comes first at the same place has not got there."""
        if node.type == "handover":
            return True
        spot = self._spot(node)
        if spot is None:
            return True
        for pid in self._ancestors(node.id):
            p = self.graph.node(pid)
            if p.arm == arm or self.bb.node_state[pid] == DONE:
                continue
            there = self._spot(p)
            if there is None or float(np.linalg.norm(there - spot)) > SAME_SPOT:
                continue
            if self.bb.node_state[pid] != RUNNING:
                return False
            step, phase, _ = self.phases.get(p.arm, (None, "", 0.0))
            if step != pid or phase not in WORKING:
                return False
        return True

    def _plan_counter(self, arm: str) -> None:
        """lib.COUNTER_TWIST: an arm holding a bottle still,
        idle, turns it against the strokes of the partner unscrewing its cap,
        for as long as that step runs and the thread holds; once per step."""
        partner = None
        m, d = self.scene.model, self.scene.data
        for th in self.scene.cfg.threads:
            # Once the thread lets go the cap is the twister's to lift off:
            # turning the bottle on would knock it out of its jaws.
            if (not th.socket or not self.preds.holding(arm, th.bottle)
                    or not d.eq_active[m.equality(th.joint).id]):
                continue   # a bottle free on the table drifts as it is turned
            for other, st in self.bb.arms.items():
                n = self.graph.node(st.node) if other != arm and st.node else None
                if (n is not None and n.type == "skill" and n.skill == "twist"
                        and n.args.get("obj") == th.cap and self.bb.node_state.get(n.id) == RUNNING):
                    partner = (other, n.id, th)
        moving = self.idle_moves.get(arm)
        if partner is None:
            if moving is not None and moving[0] == "counter":
                self._stop_idle_move(arm)
            return
        other, nid, th = partner
        if moving is None and self._countered.get(arm) != nid:
            self._countered[arm] = nid
            self._start_idle_move(arm, "counter", None, for_node=nid,
                                  extra={"bottle": th.bottle, "cap": th.cap, "partner": other})

    def _plan_idle_moves(self) -> None:
        for arm, status in self.bb.arms.items():
            if lib.COUNTER_TWIST and arm in self.anchored and status.state == "idle":
                self._plan_counter(arm)
                continue
            if (status.state != "idle" or arm in self.yielding or arm in self.anchored
                    or self.t < self._idle_hold.get(arm, -1.0)):
                continue
            nxt = self._next_node(arm)
            if arm in self.idle_moves:
                # On its way home: turn round once it may move ahead.
                if (self.idle_moves[arm][0] == "park" and nxt is not None
                        and self._staged.get(arm) != nxt.id and not self._ready(nxt)
                        and nxt.type == "skill" and nxt.skill in STAGE_FOR
                        and self._waits_on(nxt, arm) and self._neighbours_at_work(arm, nxt)):
                    self._stop_idle_move(arm)
                else:
                    continue
            home = self.preds.at_pose(arm, "home")
            # Nothing left to do, or only to go home later, with nothing in
            # the gripper: go home now, out of the others' way.
            if nxt is None or (nxt.type == "skill" and nxt.skill == "home"):
                if not home and not self._held(arm) and not (nxt and self._ready(nxt)):
                    self._start_idle_move(arm, "park", None)
                continue
            if self._staged.get(arm) == nxt.id or self._ready(nxt):
                continue
            if not self._neighbours_at_work(arm, nxt):
                # One is still on its way to the same place: out of its way
                # (home, with nothing in the gripper), else wait here.
                if not home and not self._held(arm):
                    self._start_idle_move(arm, "park", None)
                continue
            self._staged[arm] = nxt.id   # one try per step
            target = self._stage_target(arm, nxt)
            if target is not None:
                self._start_idle_move(arm, "stage", target[0], target[1], nxt.id)
            elif not home and not self._held(arm):
                self._start_idle_move(arm, "park", None)   # nowhere to wait: home

    def _start_idle_move(self, arm: str, what: str, q: np.ndarray | None,
                         say: list[tuple] = (), for_node: str | None = None,
                         extra: dict | None = None) -> None:
        agent = self.agents[arm]
        ctx = SkillContext(scene=self.scene, arm=self.scene.arms[arm], ik=agent.ik,
                           preds=self.preds, bb=self.bb, motion=self,
                           node_id=f"{what}:{for_node or ''}")
        if what == "park":
            gen = lib.home(ctx)
        elif what == "counter":
            gen = lib.counter_twist(ctx, **(extra or {}))
        else:
            held = {self.scene.model.geom(o).id for o in self._held(arm)}
            gen = move_to_q(ctx, q, ignore=held)
        self.idle_moves[arm] = (what, gen)
        if what == "stage":
            self._ahead[arm] = for_node
        for sender, kind, to, args in say:
            self._msg(sender, kind, to=to, **args)
        self.bb.arms[arm].intent = ("go home" if what == "park" else
                                    "turn the bottle against the cap" if what == "counter"
                                    else f"wait for {for_node}")
        self.trace.event(self.t, "idle_move", arm=arm, what=what, node=for_node)

    def _stop_idle_move(self, arm: str) -> None:
        what, gen = self.idle_moves.pop(arm)
        gen.close()
        self.release(arm)
        self.bb.arms[arm].intent = ""
        self.trace.event(self.t, "idle_move_end", arm=arm, what=what, result="stopped")

    def _end_idle_move(self, arm: str, what: str, outcome: Outcome | None) -> None:
        self.idle_moves.pop(arm, None)
        self.release(arm)
        self.bb.arms[arm].intent = ""
        ok = outcome is None or outcome.ok
        if not ok and what == "park":
            self._idle_hold[arm] = self.t + PARK_RETRY
        self.trace.event(self.t, "idle_move_end", arm=arm, what=what,
                         result="SUCCESS" if ok else outcome.result.value)

    def _tell_waiting(self, node: Node) -> None:
        """Tell each arm that moved ahead for a step waiting on this one that
        it is done (the waiting step starts as soon as it is ready)."""
        if node.type != "skill" or node.skill not in ("place", "pick"):
            return
        for arm, nid in self._ahead.items():
            if arm in node.arms or self.bb.node_state.get(nid) != PENDING:
                continue
            if node.id in self.graph.predecessors(nid):
                self._msg(node.arm, "done", to=arm, obj=node.args.get("obj"),
                          skill=node.skill, target=node.args.get("target"))

    # --- main loop -------------------------------------------------------------
    def _watch_handovers(self) -> None:
        """Code-level drop detection: once the giver has presented the object,
        it must stay in someone's grasp until the giver is allowed to let go."""
        for run in list(self.running.values()):
            n = run.node
            if n.type != "handover":
                continue
            fsm = self.bb.handovers[n.id]
            loose = (fsm.giver_at_hold and fsm.phase < Phase.GIVER_RELEASED
                     and not self.preds.holding(n.giver, n.obj)
                     and not self.preds.holding(n.taker, n.obj))
            if not loose:
                self._drop_since.pop(n.id, None)
                continue
            since = self._drop_since.setdefault(n.id, self.t)
            if self.t - since >= DROP_CONFIRM:
                p = self.preds.obj_pos(n.obj)
                out = Outcome(Result.FAIL_DROPPED, f"{n.obj} was dropped during the handover and now "
                                                   f"lies at ({p[0]:.2f}, {p[1]:.2f})")
                self.trace.event(self.t, "skill_end", arm=n.giver, node=n.id,
                                 result=out.result.value, detail=out.detail)
                self._fail_node(run, n.giver, out)

    def step(self) -> None:
        for hook in self.hooks:
            hook(self)
        self._watch_handovers()
        for fsm in self.bb.handovers.values():
            if fsm.phase not in (Phase.DONE, Phase.FAILED) and fsm.step(self.preds, self.t):
                self.trace.event(self.t, "handover", node=fsm.node_id, phase=fsm.phase.name)

        for nid in self._order:
            node = self.graph.node(nid)
            if self._ready(node):
                self._dispatch(node)

        for run in list(self.running.values()):
            for arm, gen in list(run.gens.items()):
                try:
                    next(gen)
                except StopIteration as stop:
                    self._on_skill_end(run, arm, stop.value)
                if run.node.id not in self.running:
                    break
            if run.node.id in self.running:
                self.leases.renew(run.node.id, self.t)

        for arm, (asked_by, gen) in list(self.yielding.items()):
            try:
                next(gen)
            except StopIteration as stop:
                self._end_make_way(arm, asked_by, stop.value)

        if self.concurrent:
            self._plan_idle_moves()
            for arm in list(self.idle_moves):
                if arm not in self.idle_moves:
                    continue   # stopped by another arm's request this tick
                what, gen = self.idle_moves[arm]
                try:
                    next(gen)
                except StopIteration as stop:
                    self._end_idle_move(arm, what, stop.value)

        m, d = self.scene.model, self.scene.data
        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
        self.t += self.dt
        self.bb.t = self.t
        self.preds.update(self.t)
        snap = self.preds.snapshot()
        if snap != self._last_preds:
            added, removed = sorted(snap - self._last_preds), sorted(self._last_preds - snap)
            self.trace.event(self.t, "predicates", added=added, removed=removed)
            self._last_preds = snap
        self.bb.predicates = snap
        self.trace.frame(self.t, d.qpos)

    def run(self) -> EpisodeResult:
        status, detail = "timeout", ""
        while self.t < self.max_time:
            self.step()
            if self._failure is not None:
                if self._replan():
                    continue
                status, detail = "escalated", f"step {self._failure['node']} failed and no new plan was found"
                break
            states = {self.bb.node_state[n.id] for n in self.graph.nodes}
            if states == {DONE} and self.preds.holds_all(self.success_goal):
                self._goal_since = self._goal_since if self._goal_since is not None else self.t
                if self.t - self._goal_since >= GOAL_HOLD_TIME:
                    status = "success"
                    break
            else:
                self._goal_since = None
        result = EpisodeResult(
            success=status == "success", status=status, sim_time=round(self.t, 3),
            node_state=dict(self.bb.node_state),
            failures=[e for e in self.trace.events if e["type"] == "skill_end"
                      and e["result"] != Result.SUCCESS.value],
            decisions=len(self.trace.of_type("decision")),
            retries=len(self.trace.of_type("retry")),
            reserve_denials=self._denials, replans=self._replans, detail=detail)
        self.trace.event(self.t, "episode_end", status=status)
        return result


def _summary(node: Node) -> str:
    if node.type == "handover":
        return f"{node.id}: {node.giver} handed {node.obj} to {node.taker} over zone {node.zone}"
    args = ", ".join(f"{v}" for v in node.args.values())
    return f"{node.id}: {node.arm} {node.skill}({args})"
