"""L2 arm agent: turns task-graph nodes into skill calls.

For each node the agent generates candidates with code (IK feasibility,
camera-side rules), asks its policy to choose, logs the decision, and
returns the skill generator. After a skill fails it builds a recovery
decision point. The policy never sees coordinates directly; geometry is
summarised into feasibility flags and short descriptions.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from maroc.agents.base import Candidate, Decision, DecisionPoint, Policy
from maroc.coord.blackboard import Blackboard
from maroc.coord.handover import HandoverFSM
from maroc.coord.taskgraph import Node
from maroc.perception.estimate import Perception
from maroc.perception.predicates import PredicateEngine
from maroc.sim.arm import Arm
from maroc.sim.ik import IKSolver, top_down_frame
from maroc.sim.scene import Scene
from maroc.skills import library as lib
from maroc.skills import rail
from maroc.skills.base import MotionService, Outcome, Result, SkillContext, SkillGen
from maroc.skills.motion import hold, move_to_q
from maroc.trace import Trace

MAX_RETRIES = 2
HANDOVER_GRASP_OFFSET = 0.045
# A hold that steadies something for another arm: grips
# along the object's long axis, this far from its centre (m), at least
# HOLD_END in from either end.
HOLD_FOR_PARTNER = True   # False: grip the centre, as the first version did
HOLD_OFFSETS = (0.0, 0.015, 0.03, -0.015, -0.03)
HOLD_END = 0.015   # 1 cm in, a grip on the bottle's handle closed on nothing
WAIT_STEP = 0.5   # s between re-decisions when another arm is in the way
MAX_WAITS = 20
# An arm on a rail whose station lies beyond a busy neighbour there waits for
# it to finish (then asks it to make room) this many WAIT_STEPs at most.
MAX_RAIL_WAITS = 90
# END_COMFORT: how much quicker (rad, the largest joint
# change summed over the stretches left) a grasp must look before it is put
# ahead of the one that would have come first.
COMFORT_MARGIN = 1.0
LOOK_TIME = 1.5   # s for a closer look at an object whose pose estimate is uncertain
MAX_LOOKS = 3
TURN_TIMES = {1: 12, 2: 18}   # s a turn takes in one step or two (lib.turn), as measured
# Where an idle arm can hold back when another arm asks it to make way: over
# its own side, this far from its pan axis and with the TCP this high (m).
MAKE_WAY_RADII = (0.13, 0.16)
MAKE_WAY_HEIGHTS = (0.10, 0.07)
MAKE_WAY_OPTIONS = 4   # nearest poses offered to the decider


class ArmAgent:
    def __init__(self, scene: Scene, arm: Arm, preds: PredicateEngine, bb: Blackboard,
                 motion: MotionService, policy: Policy, trace: Trace,
                 perception: Perception | None = None):
        self.scene = scene
        self.arm = arm
        self.ik = IKSolver(scene.model, arm, scene.data)
        self.preds = preds
        self.bb = bb
        self.motion = motion
        self.policy = policy
        self.trace = trace
        self._blockers: list[str] = []   # arms in the way of the last pick's grasps
        self.perception = perception or Perception()
        self._attempt: dict[str, int] = {}   # object -> the pose estimate in use
        self._iks: dict[str, IKSolver] = {}   # other arms' IK, to rehearse their moves

    @property
    def name(self) -> str:
        return self.arm.name

    # --- context -----------------------------------------------------------
    def _ctx(self, node: Node, fsm: HandoverFSM | None) -> SkillContext:
        return SkillContext(scene=self.scene, arm=self.arm, ik=self.ik, preds=self.preds,
                            bb=self.bb, motion=self.motion, node_id=node.id, fsm=fsm)

    def state_text(self) -> str:
        me = self.name
        facts = sorted(p for p in self.bb.predicates if f"({me}" in p or f",{me})" in p)
        held = [o for o in self.scene.object_names() if self.preds.holding(me, o)]
        return (f"self={me}; holding={held or 'nothing'}; partners: {self.bb.partner_summary(me)}; "
                f"facts: {', '.join(facts)}")

    def _decide(self, dp: DecisionPoint) -> Decision:
        dp.candidates.append(Candidate("escalate", "hand the problem to the orchestrator"))
        decision = self.policy.decide(dp)
        self.trace.event(self.motion.now(), "decision", arm=self.name, node=dp.node,
                         question=dp.question, instructions=dp.instructions,
                         state_text=dp.state_text,
                         candidates=[{"id": c.id, "description": c.description,
                                      "feasible": c.feasible} for c in dp.candidates],
                         choice=decision.choice, probs=decision.probs, source=decision.source,
                         confidence=decision.confidence, escalated=decision.escalate,
                         **decision.info)
        return decision

    # --- candidates ---------------------------------------------------------
    def _pan_xy(self, arm_name: str) -> np.ndarray:
        arm = self.scene.arms[arm_name]
        return np.array(self.scene.data.xanchor[arm.joint_ids[0]][:2])

    def _pick_candidates(self, ctx: SkillContext, obj: str, giver_to: str | None,
                         zone_name: str | None, seen: tuple[np.ndarray, np.ndarray],
                         turns: bool = True, steady_for: str | None = None,
                         work_on: str | None = None) -> list[Candidate]:
        """giver_to / zone_name: the taker and zone when this pick feeds an
        air handover. seen: the object's pose as this arm estimates it.
        turns: also offer turning the object first (see _turn_candidates).
        steady_for / work_on: a hold that steadies the object for that arm
        to unscrew cap `work_on`: grips along the object, each judged by
        the room it leaves the other arm."""
        q0 = self.arm.q(self.scene.data)
        g = self.scene.model.geom(obj).id
        p, R_obj = seen
        u = lib.horizontal(R_obj[:, 0])
        partner = None
        if steady_for is not None and HOLD_FOR_PARTNER:
            # Rehearse the other arm's work with this arm gripping here: a
            # forward model of the partner's action (bimanual).
            arm = self.scene.arms[steady_for]
            partner = SkillContext(scene=self.scene, arm=arm, ik=self._ik_for(steady_for),
                                   preds=self.preds, bb=self.bb, motion=self.motion,
                                   node_id=self.bb.arms[self.name].node or "")
            reach = next(o.half_size[0] for o in self.scene.cfg.objects if o.name == obj) - HOLD_END
            specs = [lib.GraspSpec(off, flip) for off in HOLD_OFFSETS if abs(off) <= reach
                     for flip in (False, True)]
        elif giver_to is None:
            specs = [lib.GraspSpec(0.0, False), lib.GraspSpec(0.0, True)]
        else:
            # Camera mount must face away from the taker at the hold pose:
            # flip=False needs a negative offset, flip=True a positive one.
            specs = [lib.GraspSpec(-HANDOVER_GRASP_OFFSET, False),
                     lib.GraspSpec(HANDOVER_GRASP_OFFSET, True)]
        out = []
        half_w = lib.grip_half_width(self.scene, obj)
        half_h = lib.grip_half_height(self.scene, obj)
        for spec in specs:
            point, R = lib.grasp_target(p, R_obj, spec, half_w, half_h)
            closing = R[:, 0]
            planned = lib.plan_pregrasp(self.ik, point, R, q0, self.arm.home_q)
            pre_ok = planned is not None
            grasp = self.ik.solve(point, R, planned[1].q, max_iters=120) if pre_ok else None
            grasp_ok = bool(grasp and grasp.ok)
            # Also reject poses that would run into another arm where it is
            # now, or into the arm's own links.
            clear = grasp_ok and self.motion.pose_clear(self.name, planned[1].q) and \
                self.motion.pose_clear(self.name, grasp.q, lib.object_geoms(self.scene, obj) | lib.supports(self.scene, obj))
            hold_ok = lift_ok = True
            if giver_to is not None and grasp_ok:
                # The grip this grasp gives: centre `offset` along the axis,
                # GRASP_Z_OFFSET below the TCP and, for a wide object, off
                # towards the moving jaw.
                delta = (-spec.offset * u - np.array([0.0, 0.0, lib.grip_height(half_h)])
                         + lib.grip_shift(half_w) * closing)
                hold_tcp, R_hold = lib.hold_pose(ctx, giver_to, zone_name, delta, closing)
                hold = self.ik.solve(hold_tcp, R_hold, q0, extra_seeds=(self.arm.home_q,),
                                     max_iters=120)
                hold_ok = hold.ok
                # The hold pose is near the top of the giver's reach: after
                # letting go it must still be able to lift clear.
                lift_ok = hold_ok and lib.can_lift_clear(ctx, hold_tcp, R_hold, hold.q, lib.GIVE_LIFTS)
            room = None
            if partner is not None and grasp_ok and clear:
                room = lib.twist_room(partner, work_on, others={self.name: grasp.q})
            room_ok = partner is None or bool(room)
            feasible = pre_ok and grasp_ok and clear and hold_ok and lift_ok and room_ok
            where = "centre" if spec.offset == 0 else f"{abs(spec.offset) * 100:.0f} cm off centre"
            if partner is not None and spec.offset != 0:
                where += (", away from" if spec.offset > 0 else ", towards") + " the far end"
            # When the ends are told apart, say first which end the grasp
            # holds, then how: deciders match the end against the note.
            end = self.perception.end_name(obj, spec.offset)
            held = f"hold the {end} end: " if end is not None else ""
            desc = (f"{held}top grasp at {where}, jaws {'flipped' if spec.flip else 'normal'}; "
                    f"IK pregrasp={'ok' if pre_ok else 'fail'}, grasp={'ok' if grasp_ok else 'fail'}, "
                    f"collision-free now={'yes' if clear else 'no'}"
                    + (f", handover hold={'ok' if hold_ok else 'fail'}, lift after letting go="
                       f"{'ok' if lift_ok else 'fail'}" if giver_to else "")
                    + (f", room left for {steady_for} to turn {work_on}: {room} of "
                       f"{lib.TWIST_DIRECTIONS} grips" if room is not None else ""))
            cid = f"grasp_{'c' if spec.offset == 0 else ('p' if spec.offset > 0 else 'n')}" \
                  f"{round(abs(spec.offset) * 100) if partner is not None and spec.offset else ''}" \
                  f"{'_flip' if spec.flip else ''}"
            blocked = pre_ok and grasp_ok and hold_ok and lift_ok and not clear
            who = sorted({*self.motion.blockers(self.name, planned[1].q),
                          *self.motion.blockers(self.name, grasp.q,
                                                lib.object_geoms(self.scene, obj) | lib.supports(self.scene, obj))}) if blocked else []
            # Lasting reasons before the one that may pass (another arm in the way).
            me, there = self.name, f"over {zone_name} for {giver_to}"
            why = next((msg for ok, msg in (
                (pre_ok, "no pregrasp above the grasp point is reachable"),
                (grasp_ok, "the grasp point is out of reach"),
                (hold_ok, f"{me} could not hold it out {there}"),
                (lift_ok, (f"{me} could hold it out {there}, but that hold pose is at the top of "
                           f"{me}'s reach and after letting go {me} could not lift clear of it")),
                (clear, f"it would run into {' and '.join(who)}" if who else
                 "it would run into the scene or the arm itself"),
                (room_ok, f"{steady_for} would have no grip on {work_on} that turns it: "
                          f"{me}'s hand would be in the way"),
            ) if not ok), "")
            # Where the wrist turn ends (END_COMFORT): at the hold pose when
            # this pick feeds a handover, else about where the grasp leaves it
            # (setting down turns the wrist as little as it can).
            end_roll = (float(hold.q[4]) if giver_to is not None and grasp_ok and hold_ok
                        else float(grasp.q[4]) if grasp_ok else None)
            out.append(Candidate(cid, desc, feasible,
                                 {"grasp": spec, "blocked": blocked, "blockers": who, "room": room,
                                  "end_roll": end_roll,
                                  "grasp_q": grasp.q.copy() if grasp_ok else None,
                                  "end_q": hold.q.copy() if giver_to is not None and grasp_ok
                                  and hold_ok else None,
                                  **({"q_pre": planned[1].q} if blocked else {})}, why))
        if partner is not None:
            # Most room for the other arm first (the rule takes the first).
            out.sort(key=lambda c: (c.feasible, c.params["room"] or 0), reverse=True)
        if turns and giver_to is not None and self.perception.marks.get(obj) is not None:
            turns = self._turn_candidates(ctx, obj, seen, out)
            # A ruled-out direct grasp that a feasible turn replaces is not
            # listed: the turn holds the same end, and naming that end twice,
            # once ruled out, confuses deciders.
            replaced = {t.id.removeprefix("turn_then_") for t in turns if t.feasible}
            out = [c for c in out if c.id not in replaced] + turns
        return out

    def _turn_candidates(self, ctx: SkillContext, obj: str, seen: tuple[np.ndarray, np.ndarray],
                         direct: list[Candidate]) -> list[Candidate]:
        """When the ends of `obj` are told apart and the grasp toward one end
        is ruled out while the grasp toward the other is not: turning the
        object end for end first puts the ruled-out end where the other one
        is, and the grasp toward it then takes the pose the feasible grasp
        has now (lib.turn). Offered only then, as a way to the other end."""
        by_id = {c.id: c for c in direct}
        pairs = [(by_id[a], by_id[b]) for a, b in (("grasp_n", "grasp_p_flip"),
                                                    ("grasp_p_flip", "grasp_n"))
                 if a in by_id and b in by_id]
        wanted = [(x, y) for x, y in pairs if not x.feasible and y.feasible]
        if not wanted:
            return []
        g = self.scene.model.geom(obj).id
        plan = lib.plan_turn(self.ik, *seen, self.arm.q(self.scene.data), self.arm.home_q)
        clear = plan is not None and all(
            self.motion.pose_clear(self.name, q, lib.object_geoms(self.scene, obj) | lib.supports(self.scene, obj))
            for q in plan[1])
        turn_ok = plan is not None and clear
        why = ("" if turn_ok else "it cannot be turned where it lies: " +
               ("the wrist cannot reach the grasps it takes" if plan is None else
                "the grasps it takes would run into something"))
        steps = plan[0] if plan is not None else ()
        took = TURN_TIMES.get(len(steps), TURN_TIMES[1])
        out = []
        for x, _ in wanted:
            spec = x.params["grasp"]
            end = self.perception.end_name(obj, spec.offset)
            how = ("pick it up at the centre, spin it half a turn, put it back down"
                   if len(steps) <= 1 else
                   "pick it up at the centre and spin it a quarter turn, twice")
            desc = (f"hold the {end} end: turn {obj} around first ({how}; about {took:g} s), "
                    f"then top grasp at {abs(spec.offset) * 100:.0f} cm off centre, jaws "
                    f"{'flipped' if spec.flip else 'normal'}; turning="
                    f"{'ok' if turn_ok else 'fail'}, grasp after turning=ok")
            # The direct grasp this replaces may only be blocked by the other
            # arm for now: keep that, so waiting for it is still offered.
            out.append(Candidate(f"turn_then_{x.id}", desc, turn_ok,
                                 {"grasp": spec, "turn": steps, "blocked": x.params["blocked"],
                                  "blockers": x.params["blockers"]}, why))
        return out

    def _near_handle(self, obj: str) -> str:
        """The handle of `obj` nearest this arm's base (carry: each arm takes
        the one on its side)."""
        m, d = self.scene.model, self.scene.data
        base = np.array(d.xanchor[self.arm.joint_ids[0]][:2])
        handles = [q.name for o in self.scene.cfg.objects if o.name == obj for q in o.parts if q.handle]
        return min(handles, key=lambda h: float(np.linalg.norm(
            d.geom_xpos[m.geom(f"{obj}/{h}").id][:2] - base)))

    def _ik_for(self, arm: str) -> IKSolver:
        """An IK solver for another arm, to rehearse its moves."""
        if arm not in self._iks:
            self._iks[arm] = IKSolver(self.scene.model, self.scene.arms[arm], self.scene.data)
        return self._iks[arm]

    def _giver_hold_q(self, fsm: HandoverFSM, node: Node) -> np.ndarray | None:
        """The giver's predicted configuration while it presents the object."""
        giver = self.scene.arms[fsm.giver]
        ctx = SkillContext(scene=self.scene, arm=giver,
                           ik=IKSolver(self.scene.model, giver, self.scene.data),
                           preds=self.preds, bb=self.bb, motion=self.motion, node_id=node.id,
                           fsm=fsm)
        target = lib.hold_target(ctx, self.name, fsm.obj, fsm.zone)
        return target[2].q if target is not None and target[2].ok else None

    def _ends_after(self, node: Node) -> bool:
        """END_COMFORT: has this arm, after `node`, only one step to go (setting
        down or handing on what it takes there) and then nothing but home?"""
        then = getattr(self.motion, "puts_down_then_home", None)
        return lib.END_COMFORT and then is not None and then(self.name, node.id)

    def _comfort_first(self, cands: list[Candidate]) -> list[Candidate]:
        """END_COMFORT: put first the grasp that takes least time over what
        is left - to the grasp, on to where the object is let go (a giver's
        hold pose; elsewhere about where the grasp leaves the wrist turn),
        and home - each stretch as long as its largest joint change; the
        rule decider takes the first that can be done. Only if that saves
        COMFORT_MARGIN over the grasp that would have come first: the
        estimate leaves out the ways round and the waits. The end alone was
        not enough: a giver's grasp turned round to end near home turned
        its wrist half a turn on the way to the handover (handover fresh
        seeds 623, 638)."""
        home = np.asarray(self.arm.home_q)
        now = self.arm.q(self.scene.data)

        def total(c: Candidate) -> float:
            g, e = c.params["grasp_q"], c.params.get("end_q")
            t = float(np.abs(g - now).max())
            if e is not None:
                return t + float(np.abs(e - g).max()) + float(np.abs(home - e).max())
            # Set down somewhere: the rest of the way home is the same for
            # every grasp but the wrist turn it ends with.
            return t + abs(float(home[4]) - c.params["end_roll"])

        ok = [c for c in cands if c.feasible and c.params.get("grasp_q") is not None
              and c.params.get("end_roll") is not None]
        if not ok:
            return cands
        best = min(ok, key=total)
        if total(best) > total(ok[0]) - COMFORT_MARGIN:
            return cands
        return [best] + [c for c in cands if c is not best]

    def _take_candidates(self, fsm: HandoverFSM, node: Node) -> list[Candidate]:
        q0 = self.arm.q(self.scene.data)
        d = lib.horizontal(np.append(self._pan_xy(self.name) - self._pan_xy(fsm.giver), 0))
        centre = np.array(self.scene.zone(fsm.zone).center)
        expected = np.array([*(centre + lib.TAKE_OFFSET * d[:2]), lib.HANDOVER_HEIGHT])
        giver_q = self._giver_hold_q(fsm, node)
        bar = {self.scene.model.geom(fsm.obj).id}
        out = []
        for flip in (False, True):
            sign = -1.0 if flip else 1.0
            R = top_down_frame(sign * lib.camera_side_closing(d))
            pre = self.ik.solve(expected + [0, 0, 0.04], R, q0, extra_seeds=(self.arm.home_q,),
                                max_iters=120)
            grasp = self.ik.solve(expected, R, pre.q, max_iters=120) if pre.ok else None
            ok = bool(grasp and grasp.ok)
            # Check the grasp pose against where the giver will be holding the
            # object, not where it is now.
            clear = ok and (giver_q is None or self.motion.path_clear(
                self.name, grasp.q[None], bar, others={fsm.giver: giver_q}))
            desc = (f"grasp the free end, camera {'towards' if flip else 'away from'} the giver; "
                    f"IK={'ok' if ok else 'fail'}, clear of the giver={'yes' if clear else 'no'}")
            why = ("the free end would be out of reach" if not ok else
                   f"it would run into {fsm.giver} holding the object out" if not clear else "")
            out.append(Candidate("take_flip" if flip else "take", desc, ok and clear,
                                 {"flip": flip, "end_roll": float(grasp.q[4]) if ok else None,
                                  "grasp_q": grasp.q.copy() if ok else None},
                                 why))
        return out

    # --- entry points used by the coordinator -------------------------------
    def start(self, node: Node, fsm: HandoverFSM | None, lookahead: dict,
              waited: int = 0, looks: int = 1, travelled: bool = False) -> SkillGen | Outcome:
        """Return the skill generator for this arm's part of `node`, or, if
        the policy escalated, the outcome to fail the step with. An arm on a
        rail first travels to where it does the step from."""
        if self.arm.rail is not None and not travelled:
            way = self._station(node, fsm, lookahead)
            if way is not None:
                kind, s = way
                if kind == "go":
                    return self._travel_then(node, fsm, lookahead, s, waited, looks)
                if waited < MAX_RAIL_WAITS:
                    # The station is beyond another carriage on the rail: ask
                    # it to make room if it is idle, and wait (a busy one is
                    # asked again once its step is done).
                    ask = getattr(self.motion, "ask_slide", None)
                    if ask is not None:
                        ask(self.name, s)
                    return self._wait_then(node, fsm, lookahead, waited + 1, looks)
        ctx = self._ctx(node, fsm)
        state = self.state_text()
        if node.type == "handover":
            if self.name == node.giver:
                return lib.give(ctx, node.obj, node.zone)
            cands = self._take_candidates(fsm, node)
            if self._ends_after(node) and self.perception.marks.get(node.obj) is None:
                cands = self._comfort_first(cands)
            dp = DecisionPoint(self.name, node.id, "act",
                               f"You receive {node.obj} from {node.giver} in zone {node.zone}. "
                               "How do you take it?", state, cands)
            dec = self._decide(dp)
            if dec.escalate:
                return self._escalated(dp, f"take {node.obj} from {node.giver} over {node.zone}")
            params = {k: v for k, v in dp.candidate(dec.choice).params.items()
                      if k not in ("end_roll", "grasp_q")}
            return lib.take(ctx, node.obj, node.zone, **params)

        args = dict(node.args)
        if node.skill in ("pick", "hold"):
            obj = args["obj"]
            if (waited == 0 and looks == 1) or obj not in self._attempt:
                # A new attempt: a fresh estimate (also after waiting for room
                # along a rail, before the first decision).
                self._attempt[obj] = self.perception.begin(self.name, obj)
            seen = self.perception.estimate(self.scene.data, self.scene.model.geom(obj).id,
                                            self.name, obj, self._attempt[obj], looks)
            cands = self._pick_candidates(ctx, obj, lookahead.get("give_to"), lookahead.get("zone"),
                                          seen, steady_for=lookahead.get("steady_for"),
                                          work_on=lookahead.get("work_on"))
            if (node.skill == "pick" and self._ends_after(node)
                    and self.perception.marks.get(obj) is None and not node.args.get("note")):
                cands = self._comfort_first(cands)
            self._blockers = sorted({b for c in cands for b in c.params.get("blockers", [])})
            if waited < MAX_WAITS and any(c.params.get("blocked") for c in cands):
                cands.append(Candidate("wait", "another arm is in the way of these grasps right "
                                       "now; wait for it to move and decide again"))
            question = f"Pick up {obj}. Which grasp?"
            if lookahead.get("steady_for"):
                question = (f"Hold {obj} where it stands, steady, for {lookahead['steady_for']} "
                            f"to unscrew {lookahead['work_on']}. Which grasp?")
            mark = self.perception.marks.get(obj)
            if mark is not None:
                question += f" One end of {obj} is {mark.looks} (the {mark.name} end)."
            if node.args.get("note"):
                question += f" The planner adds: {node.args['note']}"
            if self.perception.noisy(obj):
                question += " " + self._view_text(obj, looks)
                if looks < MAX_LOOKS:
                    now, _ = self.perception.uncertainty(obj, looks)
                    then, _ = self.perception.uncertainty(obj, looks + 1)
                    cands.append(Candidate(
                        "look_again", f"move the camera closer and look at {obj} again before "
                        f"grasping (about {LOOK_TIME:g} s); the position would then be known to "
                        f"about ±{then * 1000:.0f} mm instead of ±{now * 1000:.0f} mm",
                        params={"sigma_xy": now}))
            dp = DecisionPoint(self.name, node.id, "act", question, state, cands)
            dec = self._decide(dp)
            if dec.escalate:
                what = f"pick up {obj}"
                if lookahead.get("give_to"):
                    what += f" to hand it to {lookahead['give_to']} over {lookahead['zone']}"
                return self._escalated(dp, what)
            if dec.choice == "wait":
                # Concurrent execution: an idle arm in the way (one waiting
                # for its next step, or on its way home) is asked to make way.
                ask = getattr(self.motion, "ask_way", None)
                if ask is not None:
                    for c in cands:
                        if c.params.get("blocked") and "q_pre" in c.params:
                            ask(self.name, c.params["q_pre"])
                            break
                return self._wait_then(node, fsm, lookahead, waited + 1, looks)
            if dec.choice == "look_again":
                return self._look_then(node, fsm, lookahead, waited, looks + 1)
            chosen = dp.candidate(dec.choice)
            if chosen.params.get("turn"):
                return self._turn_then_pick(ctx, obj, chosen.params["turn"],
                                            chosen.id.removeprefix("turn_then_"), lookahead,
                                            args.get("speed", 1.0), seen)
            grasp = chosen.params["grasp"]
            return lib.pick(ctx, obj, grasp=grasp, speed=args.get("speed", 1.0), seen=seen,
                            lift=node.skill == "pick")
        if node.skill == "place":
            return lib.place(ctx, args["obj"], args["target"], speed=args.get("speed", 1.0),
                             at=args.get("at"))
        if node.skill == "twist":
            return lib.twist(ctx, args["obj"], speed=args.get("speed", 1.0))
        if node.skill == "sort":
            # A planner names the bins (a bin is named after the colour it takes).
            colours = args.get("colours") or {b.strip().removesuffix("_bin"): b.strip()
                                              for b in str(args["target"]).split(",")}
            return lib.sort(ctx, colours, speed=args.get("speed", 1.0))
        if node.skill == "carry":
            partner = args.get("partner") or lookahead.get("partner")
            if partner is None:
                return Outcome(Result.ABORTED, f"no other arm carries {args['obj']} with {self.name}")
            return lib.carry(ctx, args["obj"], args.get("handle") or self._near_handle(args["obj"]),
                             args["target"], partner, speed=args.get("speed", 1.0))
        if node.skill == "release":
            return lib.release(ctx, args["obj"], speed=args.get("speed", 1.0))
        if node.skill == "home":
            return lib.home(ctx, speed=args.get("speed", 1.0))
        if node.skill == "wait":
            return lib.wait(ctx, seconds=args.get("seconds", 1.0))
        raise ValueError(f"agent cannot run skill {node.skill!r} on its own")

    # --- the rail ----------------------------------------------
    def _work_points(self, ctx: SkillContext, node: Node,
                     lookahead: dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The TCP points the step works at, and those of the arm's step
        after it (a pick's place, or the handover it feeds) to keep in reach
        too where one station can."""
        if node.type == "handover":
            z = self.scene.zone(node.zone)
            return [np.array([z.center[0], z.center[1], lib.HANDOVER_HEIGHT])], []
        args = node.args
        if node.skill in ("pick", "hold", "twist"):
            p = rail.work_point(ctx, args["obj"])
            want: list[np.ndarray] = []
            nxt_of = getattr(self.motion, "_next_node", None)
            nxt = nxt_of(self.name) if nxt_of is not None else None
            if lookahead.get("zone"):
                z = self.scene.zone(lookahead["zone"])
                want.append(np.array([z.center[0], z.center[1], lib.HANDOVER_HEIGHT]))
            elif (node.skill == "pick" and nxt is not None and nxt.type == "skill"
                  and nxt.skill == "place" and nxt.args.get("obj") == args["obj"]):
                q = rail.work_point(ctx, nxt.args["target"], held=args["obj"])
                if q is not None:
                    want.append(q)
            return ([p] if p is not None else []), want
        if node.skill == "place":
            p = rail.work_point(ctx, args["target"], held=args["obj"])
            return ([p] if p is not None else []), []
        return [], []

    def _station(self, node: Node, fsm: HandoverFSM | None,
                 lookahead: dict) -> tuple[str, float] | None:
        """Where on its rail to do the step from: ("go", slide) to travel
        there first, ("blocked", slide) when that is beyond another
        carriage, None to stay (or when no station reaches: the step then
        fails as it would for a fixed arm)."""
        ctx = self._ctx(node, fsm)
        pts, want = self._work_points(ctx, node, lookahead)
        if not pts:
            return None
        rm = self.preds.reach[self.name]
        here = self.arm.slide(self.scene.data)
        room = rail.slide_room(self.motion, self.name) if hasattr(self.motion, "bb") \
            else (self.arm.slide_lo, self.arm.slide_hi)
        s, m = rail.choose_station(rm, pts, here, room, want)
        whole, m_whole = rail.choose_station(rm, pts, here, (self.arm.slide_lo, self.arm.slide_hi),
                                             want)
        if s is None:
            return None if whole is None else ("blocked", whole)
        if m < rail.COMFORT <= m_whole and abs(whole - s) > rail.STAY:
            # Only edging in beside another carriage reaches it from here,
            # without room to spare (the other arm then stands in the way of
            # the grasps): ask that one to make room instead.
            return ("blocked", whole)
        if abs(s - here) <= rail.STAY:
            return None
        return ("go", s)

    def _travel_then(self, node: Node, fsm: HandoverFSM | None, lookahead: dict, s: float,
                     waited: int, looks: int) -> SkillGen:
        self.trace.event(self.motion.now(), "travel", arm=self.name, node=node.id,
                         slide=round(s, 3),
                         x=round(self.arm.mount.pos[0] + s, 3))
        out = yield from rail.travel(self._ctx(node, fsm), s)
        if out is not None:
            return out
        gen = self.start(node, fsm, lookahead, waited, looks, travelled=True)
        if isinstance(gen, Outcome):
            return gen
        return (yield from gen)

    def slide_away(self, requester: str, x_needed: float,
                   extra: float = 0.0) -> SkillGen | None:
        """Another arm on this rail needs its base at x_needed (world x):
        travel out of its way, keeping Rail.gap (and `extra`), if this arm's
        range allows. Returns the motion, or None."""
        me = self.arm
        gap = self.scene.cfg.rail(me.rail).gap
        away = gap + extra + 0.005
        right = me.mount.pos[0] > self.scene.arms[requester].mount.pos[0]
        x_now = me.mount.pos[0] + me.slide(self.scene.data)
        x_goal = max(x_now, x_needed + away) if right else min(x_now, x_needed - away)
        s = float(np.clip(x_goal - me.mount.pos[0], me.slide_lo, me.slide_hi))
        x_goal = me.mount.pos[0] + s
        if abs(x_goal - x_needed) < gap - 1e-6 or abs(x_goal - x_now) < 0.002:
            return None   # its rail ends before it is out of the way
        ctx = SkillContext(scene=self.scene, arm=me, ik=self.ik, preds=self.preds, bb=self.bb,
                           motion=self.motion, node_id=f"make_way:{requester}")

        def go():
            out = yield from rail.travel(ctx, s)
            return out or Outcome(Result.SUCCESS)
        return go()

    def _escalated(self, dp: DecisionPoint, what: str) -> Outcome:
        """Why the step did not start. When code ruled out every option, say
        what ruled each one out: the planner can only fix it by changing the
        plan (the escalation is not the decider's call)."""
        options = [c for c in dp.candidates if c.id != "escalate"]
        if options and not any(c.feasible for c in options):
            ids: dict[str, list[str]] = {}
            for c in options:
                ids.setdefault(c.why or c.description, []).append(c.id)
            reasons = "; ".join(f"{', '.join(i)}: {why}" for why, i in ids.items())
            return Outcome(Result.ABORTED, f"{self.name} cannot {what} in any way ({reasons})")
        return Outcome(Result.ABORTED, "policy escalated before starting")

    def _view_text(self, obj: str, looks: int) -> str:
        v = self.perception.view(obj)
        xy, yaw = self.perception.uncertainty(obj, looks)
        seen = "at first look" if looks == 1 else f"after {looks - 1} closer look{'s' * (looks > 2)}"
        return (f"You see {obj} {v.why}; {seen} its position is known to about "
                f"±{xy * 1000:.0f} mm and its rotation to about ±{math.degrees(yaw):.0f}°.")

    def _turn_then_pick(self, ctx: SkillContext, obj: str, steps: tuple, grasp_id: str,
                        lookahead: dict, speed: float,
                        seen: tuple[np.ndarray, np.ndarray]) -> SkillGen:
        """Turn the object end for end, then take the grasp chosen, checked
        again where the object has come to rest."""
        out = yield from lib.turn(ctx, obj, steps, speed=speed, seen=seen)
        if not out.ok:
            return out
        self._attempt[obj] = self.perception.begin(self.name, obj)
        seen = self.perception.estimate(self.scene.data, self.scene.model.geom(obj).id,
                                        self.name, obj, self._attempt[obj], 1)
        cands = {c.id: c for c in self._pick_candidates(ctx, obj, lookahead.get("give_to"),
                                                        lookahead.get("zone"), seen, turns=False)}
        grasp = cands[grasp_id]
        if not grasp.feasible:
            return Outcome(Result.FAIL_IK, f"after turning {obj}, {grasp_id} is ruled out: "
                                           f"{grasp.why}")
        return (yield from lib.pick(ctx, obj, grasp=grasp.params["grasp"], speed=speed,
                                    seen=seen))

    def _look_then(self, node: Node, fsm: HandoverFSM | None, lookahead: dict,
                   waited: int, looks: int) -> SkillGen:
        # Hold still while looking; then decide again with the better estimate.
        yield from hold(self._ctx(node, fsm), LOOK_TIME)
        gen = self.start(node, fsm, lookahead, waited, looks)
        if isinstance(gen, Outcome):
            # Escalating after a closer look is still the decider's call, as
            # at the first decision: no retry decision follows.
            return replace(gen, escalated=True)
        return (yield from gen)

    def _wait_then(self, node: Node, fsm: HandoverFSM | None, lookahead: dict,
                   waited: int, looks: int = 1) -> SkillGen:
        yield from hold(self._ctx(node, fsm), WAIT_STEP)
        gen = self.start(node, fsm, lookahead, waited, looks)
        if isinstance(gen, Outcome):
            # Name the arm in the way: the planner can only fix this by moving it.
            who = " and ".join(self._blockers) or "another arm"
            return Outcome(Result.ABORTED, f"gave up after waiting {waited * WAIT_STEP:.0f} s for "
                           f"{who} to get out of the way of every grasp",
                           blockers=tuple(self._blockers))
        return (yield from gen)

    def recover(self, node: Node, outcome: Outcome, attempts: int) -> bool:
        """Decide whether to retry this arm's part of `node` after a failure."""
        retry_ok = attempts < MAX_RETRIES and self._retry_preconditions(node)
        dp = DecisionPoint(
            self.name, node.id, "recovery",
            f"Your {node.skill or 'handover'} step failed with {outcome.result.value} "
            f"({outcome.detail}). What now?",
            self.state_text(),
            [Candidate("retry", f"try the same step again (attempt {attempts + 1})", retry_ok)])
        return not self._decide(dp).escalate

    def _retry_preconditions(self, node: Node) -> bool:
        me = self.name
        if node.type == "handover":
            return self.preds.holding(node.giver, node.obj)
        if node.skill in ("pick", "hold"):
            return self.preds.gripper_empty(me) and self.preds.reachable(me, node.args["obj"])
        if node.skill == "place":
            return self.preds.holding(me, node.args["obj"])
        return True

    # --- making way for another arm ------------------------------------------
    def make_way(self, requester: str, path: np.ndarray,
                 ignore: set[int] = frozenset()) -> SkillGen | None:
        """Another arm asks this idle arm to get out of the way of `path`, its
        next motion. Code lists the poses that would clear that path (home,
        or holding back over the arm's own side, gripper down so a held
        object stays as it is), nearest first; the decider picks one or
        stays. Returns the motion, or None to stay where it is."""
        me = self.name
        data = self.scene.data
        q0 = self.arm.q(data)
        held = [o for o in self.scene.object_names() if self.preds.holding(me, o)]
        targets: list[tuple[str, np.ndarray]] = []
        if not held and not self.preds.at_pose(me, "home"):
            targets.append(("go back to its home pose", self.arm.home_q))
        _, R0 = self.arm.tcp(data)
        R = top_down_frame(R0[:, 0])
        pan = np.array(data.xanchor[self.arm.joint_ids[0]][:2])
        # The way the home pose faces: the arm's own side of the table.
        own = self.arm.mount.yaw - float(self.arm.home_q[0])
        for turn in (0.0, -25.0, 25.0, -50.0, 50.0):
            az = own + math.radians(turn)
            for r in MAKE_WAY_RADII:
                for z in MAKE_WAY_HEIGHTS:
                    p = np.array([pan[0] + r * math.cos(az), pan[1] + r * math.sin(az), z])
                    res = self.ik.solve(p, R, q0, extra_seeds=(self.arm.home_q,), max_iters=100)
                    if res.ok:
                        where = "straight out" if turn == 0 else f"{abs(turn):.0f} degrees round"
                        targets.append((f"hold back over its own side ({where}, {r * 100:.0f} cm "
                                        f"out, gripper {z * 100:.0f} cm up)", res.q))
        cands = []
        for desc, q in sorted(targets, key=lambda t: float(np.abs(t[1] - q0).max())):
            if float(np.abs(q - q0).max()) < 0.05:
                continue   # that is where it is already
            if not self.motion.pose_clear(me, q):
                continue
            if not self.motion.path_clear(requester, path, ignore, others={me: q}):
                continue
            cands.append(Candidate(f"make_way_{len(cands)}", desc, params={"q": q}))
            if len(cands) == MAKE_WAY_OPTIONS:
                break
        cands.append(Candidate("stay", f"keep this pose; {requester} keeps waiting"))
        what = f"holding {', '.join(held)}" if held else "with an empty gripper"
        dp = DecisionPoint(me, f"make_way:{requester}", "make_way",
                           f"{requester} is waiting: you are idle, {what}, and in the way of its "
                           "next motion. Move out of its way?", self.state_text(), cands)
        dec = self._decide(dp)
        if dec.escalate or dec.choice in ("stay", "escalate"):
            return None
        ctx = SkillContext(scene=self.scene, arm=self.arm, ik=self.ik, preds=self.preds,
                           bb=self.bb, motion=self.motion, node_id=f"make_way:{requester}")
        return move_to_q(ctx, dp.candidate(dec.choice).params["q"])
