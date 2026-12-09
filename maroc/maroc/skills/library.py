"""L1 scripted skills for the SO101.

All grasps are top-down: the SO101 wrist-flex limit makes that the reliable
posture near the table. Each skill returns a structured `Outcome`; callers
(the arm agent) decide how to recover.

Skill catalog (the whitelist the plan checker validates against):

    pick(obj, grasp)            grasp an object on the table and lift it
    (turn(obj)                  turn an object on the table end for end; used by
                                the arm agent inside a pick, not by planners)
    place(obj, target)          put a held object on a fixture, on another object
                                (stacking) or in a zone
    give(obj, zone)             air-handover giver: present, wait, release
    take(obj, zone, flip)       air-handover taker: wait, grasp, confirm
    home()                      return to the ready posture
    wait(seconds)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maroc.coord.handover import Phase
from maroc.sim.arm import GRIPPER_OPEN, GRIPPER_WIDE
from maroc.sim.ik import top_down_frame
from maroc.sim.scene import find_hole, hole_pose
from maroc.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc.skills.motion import (
    cartesian_path,
    hold,
    joint_path,
    joint_ways,
    min_jerk,
    move_path,
    move_to_pose,
    move_to_q,
    set_gripper,
    settle_stuck,
    stuck_here,
    wait_stable,
    wait_until,
)

PRE_HEIGHTS = (0.05, 0.04)  # pregrasp clearance, highest reachable wins (m)
CARRY_H = 0.06          # TCP height while carrying (m)
STANDBY_H = 0.08        # taker standby height (m)
STANDBY_OUT = 0.11      # taker waits this far from the zone centre, beyond the bar end (m)
GRASP_CONFIRM = 0.2     # two-sided contact must last this long to count as a grasp (s)
PULL_OUT = 0.06         # taker pulls the object this far towards itself after the handover (m)
GIVER_BACKOFF = 0.04    # giver backs off this far towards its own side after letting go (m)
HANDOVER_HEIGHT = 0.05  # object centre height while presented in the air (m)
TAKE_OFFSET = 0.045     # taker grasps this far from the bar centre (m)
TAKE_RETARGET = 0.004   # concurrent: come in again if the object settled this far off (m)
# Grasp this far above the object centre: closing the moving jaw sweeps an
# arc, and with the fingertips too close to the table it clips the table and
# shoves the (force-limited) arm sideways instead of pinching the object.
GRASP_Z_OFFSET = 0.004
RELEASE_LIFTS = (0.05, 0.04, 0.03, 0.02)  # tried in order after letting go (m)
# Concurrent execution (the coordinator's `chain`): after putting something
# down and lifting clear, back off this far towards the arm's own side,
# tried in order, and end the step there instead of going home (m).
BACK_OFFS = (0.08, 0.05, 0.03)
# after setting something down, leave upwards (the arm's way home
# rises straight up) instead of drawing back across the table, the way the
# next arm comes in. None: draw back (as before); "next": only where another
# arm works next (on it, or taking it away: Coordinator.handing_on); "all"
# (the default). Never on a sorter's lid
# (see place()).
EXIT_UP: str | None = "all"
# with nothing left but going home after setting something
# down (concurrent execution), rise and go home in one motion, reserved in
# space and time as a whole, and let the step count as done for the steps
# after it as soon as that motion is reserved (Coordinator.hand_on). The next
# arm then sets off at once and times its way in by this one's way out,
# arriving as it leaves: the leaving hand announces its way out, the coming
# one predicts it (Vesper et al. 2010). None: lift, settle, and go home
# afterwards as before; "next": only where another arm works next
# (Coordinator.handing_on); "next+alone": there, and where no other arm has
# anything left to do but go home;
# "any+alone" (the default): as
# "next+alone", and also where the arm has steps left if its next one waits
# on another arm anyway (it goes home on the way); "all": always (a long way
# home, reserved first, can then hold up an arm about to work across it:
# swap3 dev seed 0). Never on a sorter's lid.
PIPELINE: str | None = "any+alone"
LEAVE_WAIT = 0.6   # s to wait for the way out to be reserved before lifting as before
# Concurrent execution, an arm's last step: how much longer (rad, largest
# joint) a way in may be than the shortest, to end nearer home.
COMFORT_SLACK = 0.6
# End-state comfort (Rosenbaum et al. 1990): people take hold
# of a thing in the way that leaves them comfortable when they set it down,
# even if the grasp itself is awkward. Concurrent execution:
# - when an arm has, after a grasp, only setting down or handing on what it
#   takes and then going home, the grasps (the jaws one way or turned round)
#   that leave its wrist turn nearest the home pose's come first
#   (arm_agent._comfort_first);
# - the last arm still at work sets its object down in the way that takes
#   least to get there and home together, without COMFORT_SLACK's bound: its
#   way home ends the episode, and nobody's work is in the way of a longer
#   way in.
# The wrist turn is the slowest joint to bring home: up to 4.2 rad (3.5 s) at
# the end of handover and relay3, where the first grasp happened to leave it
# at the far end. Modes: False: off; True: wherever the grasp is followed by
# setting down and home; "next+last": only where the arm's end matters,
# another arm working on after it (its way out times the next one's way in)
# or the arm finishing the plan (its way home ends the episode) - elsewhere
# the grasp turned round put the wrist camera in a busy arm's way (swap3
# seeds 616 and 619); "last": only the arm that finishes the plan.
END_COMFORT: bool | str = "next+last"


def _progress(ctx: SkillContext, phase: str) -> None:
    """Tell the coordinator where this step has got to (at_work: at the
    place it works at; released, lifted, grasped, standby). Concurrent
    execution lets other arms time their moves on it, as a leg's swing is
    timed on its neighbour's stance."""
    report = getattr(ctx.motion, "progress", None)
    if report is not None:
        report(ctx.arm.name, phase)
# How far above its release pose the held object comes in, tried in order: the
# lower one only where the higher is out of reach (the top of a stack, where a
# top-down TCP much above 9 cm is beyond the SO101).
PLACE_CLEARANCES = (0.03, 0.02)
# Putting a block through a sorter's hole (shapes3): lined up
# with the hole, it goes in this deep before it is let go, so that the hole's
# sides keep it from swinging off as the jaws open; the jaw tips, which
# reach FINGER_BELOW under the TCP, stay LID_CLEAR above the lid (less deep
# if the block sits high in the jaws). One stuck on the lid is taken up
# where it lies and tried again, this many times in all.
INSERT_DEPTH = 0.003
FINGER_BELOW = 0.009
LID_CLEAR = 0.0015
INSERT_TRIES = 3
# Where an arm can put a block through a hole: reachable at the heights of
# letting go over it and coming in from above, and no further than
# INSERT_REACH from the arm's pan axis (holes on the sorter's far side,
# 22.5 cm, are in reach, but getting there turns the camera onto the arm's
# own upper arm: shapes3 dev seed 0).
INSERT_HEIGHTS = (0.05, 0.07)
INSERT_REACH = 0.20


def can_insert(reach_map, xy) -> bool:
    """Can the arm of this reach map put a block through a hole at xy?"""
    return (float(np.hypot(*(np.asarray(xy[:2]) - np.asarray(reach_map.base_xy)))) <= INSERT_REACH
            and all(reach_map.reachable(xy, z=z) for z in INSERT_HEIGHTS))
INSERT_SETTLE = 0.4   # s for a dropped block to come to rest
# A block held between parallel jaws can swing about the line between them
# (a cylinder rolls on its two contact lines): over the hole the arm waits
# this long for it to come to rest, measures where it is, and aims the
# descent from there; at the bottom it corrects sideways once more if the
# block is off by more than INSERT_TOL (online correction).
INSERT_STEADY = 0.25
INSERT_TOL = 0.001
RELEASE_WAIT = 0.5    # s at most, after opening, for the block to fall free
GIVE_LIFTS = (0.04, 0.03, 0.02)           # the same for the giver of an air handover (m)
# The taker's grasp and pull-out assume the presented object's free end
# points at it; the giver turns it back if it is further off than this.
HOLD_YAW_TOL = math.radians(10.0)
# The open jaws are not centred on the TCP: the fixed jaw's inner face is
# 11 mm to its -x side and the bar is 12 mm half-wide, so an object centred on
# the TCP already grazes the fixed jaw and a few mm of error put the jaw on top
# of it (pressing a held bar down, or missing a table object). Descend with
# this much extra room on the fixed-jaw side, then slide over before closing.
GAP_CLEAR = 0.005
# The widest object (half-width across the jaws) for which that holds with the
# TCP over the object's centre. A wider one is aimed off-centre, towards the
# fixed jaw, by the difference: otherwise the fixed jaw comes down on its top
# edge and tips it over (a squat 3.6 cm block does).
FIT_HALF_WIDTH = 0.012
CLOSE_TIME = 0.5
OPEN_TIME = 0.4
# in concurrent execution, close the jaws only until both have
# held what they close on for GRASP_CONFIRM (about 0.35 s after the command
# on the dev seeds), at most CLOSE_TIME, instead of always for CLOSE_TIME:
# the grip follows the touch, not the clock (Johansson and Westling 1984).
# Not when catching from the belt (see catch).
TOUCH_GRIP = True
# ... and let go the same way: open the jaws only until they have touched
# nothing for RELEASE_CONFIRM (about 0.05 s after the command when setting
# something down), at most OPEN_TIME. Lift-off and release are touch events
# that end one phase of an action and start the next (Johansson and
# Flanagan 2009). Not on a sorter's lid nor into its holes (_insert opens wide
# and waits).
TOUCH_RELEASE = True
RELEASE_CONFIRM = 0.1   # s

SKILLS = ("pick", "place", "give", "take", "home", "wait", "hold", "twist", "release", "sort",
          "carry")


@dataclass(frozen=True)
class GraspSpec:
    """Where and how to grasp an elongated object from above.

    offset: distance from the object centre along its long axis.
    flip:   close along -y of the object frame instead of +y (rotates the
            gripper 180° about vertical, which moves the wrist camera mount
            to the other side).
    """

    offset: float = 0.0
    flip: bool = False


# --- geometry helpers --------------------------------------------------------

def object_frame(ctx: SkillContext, obj: str) -> tuple[np.ndarray, np.ndarray]:
    g = ctx.geom(obj)
    return ctx.data.geom_xpos[g].copy(), ctx.data.geom_xmat[g].reshape(3, 3).copy()


def horizontal(v: np.ndarray) -> np.ndarray:
    h = np.array([v[0], v[1], 0.0])
    return h / np.linalg.norm(h)


def camera_side_closing(away: np.ndarray) -> np.ndarray:
    """Closing direction that puts the wrist camera mount (gripper +y) on the
    `away` side: y = up × closing = away  ⇒  closing = (away_y, -away_x)."""
    return np.array([away[1], -away[0], 0.0])


# A tall thing (the open table: a mug someone brought) is
# gripped high, TALL_GRIP below its top: the jaws come down over its top and
# need not reach its middle. From a pregrasp PRE_HEIGHTS above the middle of
# a 7 cm mug the jaw tips stood at its rim, and every grasp was turned down.
# No task object before the open table was this tall.
TALL_HALF = 0.025   # m: half heights above this are tall
TALL_GRIP = 0.02    # m below the top


def grip_height(half_height: float) -> float:
    """Where the TCP grips an object, above its centre (m)."""
    return half_height - TALL_GRIP if half_height > TALL_HALF else GRASP_Z_OFFSET


def grip_half_height(scene, obj: str) -> float:
    return next(o.half_size[2] for o in scene.cfg.objects if o.name == obj)


def grasp_target(p_obj: np.ndarray, R_obj: np.ndarray, grasp: GraspSpec,
                 half_width: float = FIT_HALF_WIDTH,
                 half_height: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """TCP position and orientation for grasping an object at pose (p, R),
    `half_width` across the jaws and `half_height` tall (grip_height).
    Shared by the skill and the agent's candidate generator so feasibility
    checks test exactly what will be executed."""
    axis = horizontal(R_obj[:, 0])
    closing = horizontal(R_obj[:, 1]) * (-1.0 if grasp.flip else 1.0)
    point = p_obj + grasp.offset * axis - grip_shift(half_width) * closing
    point[2] = p_obj[2] + grip_height(half_height)
    return point, top_down_frame(closing)


def grip_shift(half_width: float) -> float:
    """How far off the object's centre, towards the fixed jaw, the TCP aims."""
    return max(0.0, half_width - FIT_HALF_WIDTH)


def grip_half_width(scene, obj: str) -> float:
    """Half the object's size across the jaws (they close along its y axis)."""
    return next(o.half_size[1] for o in scene.cfg.objects if o.name == obj)


def grasp_pose(ctx: SkillContext, obj: str, grasp: GraspSpec) -> tuple[np.ndarray, np.ndarray]:
    return grasp_target(*object_frame(ctx, obj), grasp, grip_half_width(ctx.scene, obj),
                        grip_half_height(ctx.scene, obj))


def _approach(ctx: SkillContext, point: np.ndarray, R: np.ndarray, pre_h: float,
              pre_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descent end point (GAP_CLEAR off the grasp point, away from the fixed
    jaw) and the joint configuration above it. Falls back to the grasp point
    itself where the offset pregrasp has no IK solution."""
    side = point - GAP_CLEAR * R[:, 0]
    res = ctx.ik.solve(side + [0.0, 0.0, pre_h], R, pre_q, max_iters=100)
    return (side, res.q) if res.ok else (point, pre_q)


def _descend(ctx: SkillContext, point: np.ndarray, R: np.ndarray, pre_h: float,
             pre_q: np.ndarray, ignore: set[int], speed: float):
    """From pre_h above the approach point: straight down, then sideways onto
    the grasp point so the fixed jaw meets the object's side, not its top."""
    start, q_start = _approach(ctx, point, R, pre_h, pre_q)
    down = cartesian_path(ctx, start + [0.0, 0.0, pre_h], start, R, q_start)
    if down is None:
        return Outcome(Result.FAIL_IK, "grasp descent unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.5 * speed, ignore=ignore)):
        return out
    if start is not point:
        seat = cartesian_path(ctx, start, point, R, ctx.arm.q(ctx.data), n=3)
        if seat is not None:
            if out := (yield from move_path(ctx, seat[1:], speed=0.3 * speed, ignore=ignore)):
                return out
    return None


def plan_pregrasp(ik, point: np.ndarray, R: np.ndarray, q0: np.ndarray, home_q: np.ndarray):
    """Highest reachable pregrasp above `point`: (clearance, IKResult) or None.
    Lower pregrasps reach further but leave less room for the joint-space
    approach, so they are only used when needed."""
    for h in PRE_HEIGHTS:
        res = ik.solve(point + np.array([0.0, 0.0, h]), R, q0, extra_seeds=(home_q,))
        if res.ok:
            return h, res
    return None


def pan_xy(ctx: SkillContext, arm_name: str) -> np.ndarray:
    arm = ctx.scene.arms[arm_name]
    return np.array(ctx.data.xanchor[arm.joint_ids[0]][:2])


def in_any_zone(ctx: SkillContext) -> bool:
    p = ctx.arm.tcp(ctx.data)[0]
    return any(z.contains(p) for z in ctx.scene.cfg.work_zones())


def _ik(ctx: SkillContext, pos: np.ndarray, R: np.ndarray):
    return ctx.ik.solve(pos, R, ctx.arm.q(ctx.data), extra_seeds=(ctx.arm.home_q,))


def _vertical(ctx: SkillContext, R: np.ndarray, dz: float, ignore: set[int], speed: float):
    """Straight vertical TCP move by dz from the current pose."""
    p = ctx.arm.tcp(ctx.data)[0]
    path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, dz]), R, ctx.arm.q(ctx.data))
    if path is None:
        return Outcome(Result.FAIL_IK, f"vertical move {dz:+.3f} m unreachable")
    return (yield from move_path(ctx, path[1:], speed=speed, ignore=ignore))


def _lift_clear(ctx: SkillContext, R: np.ndarray, ignore: set[int], speed: float,
                lifts: tuple[float, ...] = RELEASE_LIFTS):
    """Lift straight up after letting go, as high as reach allows and the arm
    itself lets it: close to the base, a lift can bring the wrist camera onto
    the shoulder or the upper arm, which no waiting clears, where a lower one
    does not."""
    p = ctx.arm.tcp(ctx.data)[0]
    walled = None
    for dz in lifts:
        path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, dz]), R, ctx.arm.q(ctx.data))
        if path is None:
            continue
        if _runs_into_itself(ctx, path, ignore):
            walled = path if walled is None else walled
            continue
        return (yield from move_path(ctx, path[1:], speed=speed, ignore=ignore))
    if walled is not None:
        return (yield from move_path(ctx, walled[1:], speed=speed, ignore=ignore))
    return Outcome(Result.FAIL_IK, f"cannot lift clear after letting go: even a "
                                   f"{min(lifts) * 100:.0f} cm lift is out of reach")


def can_lift_clear(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q: np.ndarray,
                   lifts: tuple[float, ...] = RELEASE_LIFTS) -> bool:
    """Whether _lift_clear(lifts) would find a lift from TCP pose (p, R) at
    joint configuration q: its lowest lift is reachable."""
    return cartesian_path(ctx, p, p + np.array([0.0, 0.0, min(lifts)]), R, q) is not None


def _runs_into_itself(ctx: SkillContext, path: np.ndarray, ignore=()) -> bool:
    """Would the arm hit its own links along `path` (joint samples, the first
    where it starts)?"""
    pairs = getattr(ctx.motion, "path_pairs", None)
    own = ctx.arm.name + "/"
    return pairs is not None and any(a.startswith(own) and b.startswith(own)
                                     for a, b in pairs(ctx.arm.name, path, set(ignore)) or ())


def _lift_free_of_itself(ctx: SkillContext, p: np.ndarray, R: np.ndarray, q: np.ndarray,
                         lifts: tuple[float, ...] = RELEASE_LIFTS) -> bool:
    """Whether the lowest lift from (p, R) at q keeps the arm off itself."""
    path = cartesian_path(ctx, p, p + np.array([0.0, 0.0, min(lifts)]), R, q)
    return path is not None and not _runs_into_itself(ctx, path)


# Leaving a zone with what was just picked, an arm goes home: that keeps the
# object level only if the home pose points the gripper down. The tucked home
# of the three-arm U stands the arm up with the gripper skywards, and a small
# block slides out of the jaws on the way down again (swap3, picking from S).
# Such an arm leaves the zone gripper down instead: it turns its base towards
# its own side (where its home pose faces) until the TCP is out, which
# changes nothing else about the pose; failing that, it pulls the TCP in
# towards the base (that can bring the wrist camera onto the shoulder).
# Within 30 degrees of pointing down counts as level, as for an RRT route
# that carries something (coord.executor.CARRY_TILT_COS).
LEVEL_COS = 0.87
EXIT_TURN_STEP = math.radians(2.0)
EXIT_TURN_MARGIN = math.radians(4.0)


def _turn_out_of_zones(ctx: SkillContext) -> np.ndarray | None:
    """Turn only the base, towards the home pose's pan, until the TCP is out
    of every zone, and a little further; None if it never gets out."""
    q0 = ctx.arm.q(ctx.data)
    total = float(ctx.arm.home_q[0] - q0[0])
    if abs(total) < EXIT_TURN_STEP:
        return None
    sign = math.copysign(1.0, total)
    for k in range(1, int(abs(total) / EXIT_TURN_STEP) + 1):
        q = q0.copy()
        q[0] = q0[0] + sign * k * EXIT_TURN_STEP
        if not any(zone.contains(ctx.ik.fk(q)[0]) for zone in ctx.scene.cfg.work_zones()):
            q[0] = float(np.clip(q[0] + sign * EXIT_TURN_MARGIN, ctx.arm.lo[0], ctx.arm.hi[0]))
            return joint_path(q0, q, 8)
    return None


def _pull_out_of_zones(ctx: SkillContext) -> np.ndarray | None:
    """A straight line in towards the pan axis, at most 7 cm up and with the
    gripper as it is, to 1 cm past the edge of every zone; None if there is
    no such point within the top-down reach (11 cm) or IK fails."""
    p0, R0 = ctx.arm.tcp(ctx.data)
    q0 = ctx.arm.q(ctx.data)
    ctx.ik.fk(ctx.arm.home_q)
    bx, by = ctx.ik.data.xanchor[ctx.arm.joint_ids[0]][:2]
    out = np.array([p0[0] - bx, p0[1] - by])
    r = float(np.linalg.norm(out))
    if r < 0.12:
        return None
    u, z = out / r, min(float(p0[2]), 0.07)
    for rr in np.arange(r - 0.01, 0.11, -0.01):
        p = np.array([bx + u[0] * rr, by + u[1] * rr, z])
        if not any(zone.contains(p) for zone in ctx.scene.cfg.work_zones()):
            p[:2] -= u * 0.01
            return cartesian_path(ctx, p0, p, R0, q0, n=5)
    return None


def _exit_zone(ctx: SkillContext, ignore: set[int], speed: float):
    if not in_any_zone(ctx):
        return None
    # Concurrent execution leaves the zone the short way (turning or pulling
    # in) and ends the step there: the next one starts from just outside
    # instead of from home.
    if getattr(ctx.motion, "chain", False) or ctx.ik.fk(ctx.arm.home_q)[1][2, 2] < LEVEL_COS:
        for way_out in (_turn_out_of_zones, _pull_out_of_zones):
            path = way_out(ctx)
            if path is not None and ctx.motion.path_clear(ctx.arm.name,
                                                          np.vstack([ctx.arm.q(ctx.data)[None], path]),
                                                          set(ignore)):
                return (yield from move_path(ctx, path, speed=speed, ignore=ignore))
    return (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=ignore))


# --- skills ------------------------------------------------------------------

def fixture_geoms(scene, name: str) -> set[int]:
    """Every geom of a fixture: itself, or a sorter's floor, walls and lid
    pieces ('<name>/...')."""
    m = scene.model
    return {g for g in range(m.ngeom)
            if (n := m.geom(g).name) == name or n.startswith(f"{name}/")}


def supports(scene, obj: str) -> set[int]:
    """Fixtures the object is touching (e.g. a plate it lies on or against;
    all of a sorter whose lid it lies on): the fingers must get close to
    them to reach the object."""
    m, d = scene.model, scene.data
    g = m.geom(obj).id
    parts = {f.name: fixture_geoms(scene, f.name) for f in scene.cfg.fixtures}
    out = set()
    for g1, g2 in zip(d.contact.geom1[: d.ncon].tolist(), d.contact.geom2[: d.ncon].tolist()):
        other = g2 if g1 == g else g1 if g2 == g else None
        if other is None:
            continue
        for geoms in parts.values():
            if other in geoms:
                out |= geoms
    return out


def _close(ctx: SkillContext, held) -> SkillGen:
    """Close the jaws to take hold. With TOUCH_GRIP, in concurrent
    execution: done as soon as `held()` has lasted GRASP_CONFIRM, at most
    CLOSE_TIME. Returns whether the hold was confirmed that way (False: the
    jaws closed for CLOSE_TIME, as without TOUCH_GRIP)."""
    if not (TOUCH_GRIP and getattr(ctx.motion, "chain", False)):
        yield from set_gripper(ctx, ctx.arm.grip_closed, CLOSE_TIME)
        return False
    ctx.arm.set_targets(ctx.data, grip=ctx.arm.grip_closed)
    return (yield from wait_stable(ctx, held, GRASP_CONFIRM, CLOSE_TIME))


def _open(ctx: SkillContext, width: float = GRIPPER_OPEN) -> SkillGen:
    """Open the jaws to let go. With TOUCH_RELEASE, in concurrent execution:
    done as soon as they have touched nothing for RELEASE_CONFIRM, at most
    OPEN_TIME."""
    if not (TOUCH_RELEASE and getattr(ctx.motion, "chain", False)):
        yield from set_gripper(ctx, width, OPEN_TIME)
        return
    ctx.arm.set_targets(ctx.data, grip=width)
    yield from wait_stable(ctx, lambda: ctx.preds.gripper_empty(ctx.arm.name), RELEASE_CONFIRM,
                           OPEN_TIME)


def pick(ctx: SkillContext, obj: str, grasp: GraspSpec = GraspSpec(), speed: float = 1.0,
         seen: tuple[np.ndarray, np.ndarray] | None = None, again: bool = False,
         lift: bool = True) -> SkillGen:
    """seen: the object's pose as the arm estimates it (the true pose when
    omitted); the grasp is aimed there, and the physics decides if it holds.
    again: taking it up again within another step (a block stuck on a
    sorter's lid): the step is not done when it is lifted. lift=False: grip
    it where it is and keep holding it there (hold: steadying a bottle for
    another arm), the arm anchored until it lets go."""
    og = object_geoms(ctx.scene, obj) | supports(ctx.scene, obj)
    point, R = (grasp_target(*seen, grasp, grip_half_width(ctx.scene, obj),
                             grip_half_height(ctx.scene, obj)) if seen is not None
                else grasp_pose(ctx, obj, grasp))
    planned = plan_pregrasp(ctx.ik, point, R, ctx.arm.q(ctx.data), ctx.arm.home_q)
    if planned is None:
        return Outcome(Result.FAIL_IK, "pregrasp unreachable")
    pre_h, pre = planned
    start, q_start = _approach(ctx, point, R, pre_h, pre.q)
    yield from set_gripper(ctx, GRIPPER_OPEN, 0.1)
    if out := (yield from move_to_pose(ctx, start + [0.0, 0.0, pre_h], R, q_start, speed=speed)):
        return out
    _progress(ctx, "at_work")
    if out := (yield from _descend(ctx, point, R, pre_h, q_start, og, speed)):
        return out
    yield from _close(ctx, lambda: ctx.preds.holding(ctx.arm.name, obj))
    if not ctx.preds.holding(ctx.arm.name, obj):
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
        yield from _vertical(ctx, R, pre_h, og, speed)
        return Outcome(Result.FAIL_GRASP_MISSED, "jaws closed without two-sided contact")
    _progress(ctx, "grasped")
    if not lift:
        anchor = getattr(ctx.motion, "anchor", None)
        if anchor is not None:
            anchor(ctx.arm.name, True)
        ctx.motion.effect_done(ctx.arm.name)
        return Outcome(Result.SUCCESS)
    if out := (yield from _vertical(ctx, R, CARRY_H - point[2], og, 0.5 * speed)):
        return out
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, "lost the object while lifting")
    _progress(ctx, "lifted")
    if again:
        return Outcome(Result.SUCCESS)
    ctx.motion.effect_done(ctx.arm.name)
    if out := (yield from _exit_zone(ctx, og, speed)):
        return out
    return Outcome(Result.SUCCESS)


def place(ctx: SkillContext, obj: str, target: str, speed: float = 1.0, at=None) -> SkillGen:
    """at: (i, j, k, r), a brick's place on the studs of `target`, a brick or
    a baseplate (sim/bricks.py): pressed on there until it snaps."""
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, f"not holding {obj}")
    if at is not None:
        return (yield from _place_on_studs(ctx, obj, target, tuple(int(v) for v in at), speed))
    if find_hole(ctx.scene.cfg, target) is not None:
        return (yield from _insert(ctx, obj, target, speed))
    scene = ctx.scene
    og = {ctx.geom(obj)}
    ignore = set(og)
    fixtures = {f.name: f for f in scene.cfg.fixtures}
    objects = {o.name: o for o in scene.cfg.objects}
    align = None
    if target in fixtures:
        fx = fixtures[target]
        top = fx.pos[2] + (fx.size[1] if fx.kind == "cylinder" else fx.size[2])
        txy = np.array(fx.pos[:2])
        ignore |= fixture_geoms(scene, target)   # a sorter: on the middle of its lid
    elif target in objects and target != obj:
        # Stacking: onto the middle of the object's top face, lined up with it.
        p_t, R_t = object_frame(ctx, target)
        top = p_t[2] + objects[target].half_size[2]
        txy = p_t[:2].copy()
        align = math.atan2(R_t[1, 0], R_t[0, 0])
        ignore.add(ctx.geom(target))
    else:
        top = 0.0
        zone = scene.zone(target)
        txy = _free_spot(ctx, zone, obj) if zone.many else np.array(zone.center)
    p_obj, R_obj = object_frame(ctx, obj)
    half_z = objects[obj].half_size[2]
    goal_obj = np.array([txy[0], txy[1], top + half_z + 0.004])
    # The turn that lines the held object up with the one below.
    turn = None if align is None else align - math.atan2(R_obj[1, 0], R_obj[0, 0])
    # END_COMFORT's way in and home together: not on a sorter's lid, where the
    # next arm takes the block up to put it through a hole.
    lid = target in fixtures and bool(fixtures[target].holes)
    choice = _place_pose(ctx, p_obj, goal_obj, turn, comfort=not lid)
    if choice is None:
        return Outcome(Result.FAIL_IK, f"cannot reach above {target}")
    if getattr(ctx.motion, "chain", False) and stuck_here(ctx, choice[2], choice[0],
                                                          choice[3].q, og):
        # Concurrent execution starts where the last step ended: the yaw that
        # needs least joint motion may have no way in from here (a wrist turn
        # brings the camera onto the shoulder) while another does. Only for
        # that: a way another arm is in opens when it moves on, and turning
        # away from it can lead into a third arm's way.
        choice = next((c for c in _place_poses(ctx, p_obj, goal_obj, turn, comfort=not lid)
                       if not stuck_here(ctx, c[2], c[0], c[3].q, og)), choice)
    R, goal_tcp, above, ik_above = choice
    if (yield from settle_stuck(ctx, above, R, ik_above.q, og)):
        # Concurrent execution, starting where the last step ended: no way
        # from here, so start from home as every step used to, and choose
        # how to come in from there.
        if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=og)):
            return out
        p_obj, R_obj = object_frame(ctx, obj)
        turn = None if align is None else align - math.atan2(R_obj[1, 0], R_obj[0, 0])
        choice = _place_pose(ctx, p_obj, goal_obj, turn, comfort=not lid)
        if choice is None:
            return Outcome(Result.FAIL_IK, f"cannot reach above {target}")
        R, goal_tcp, above, ik_above = choice
    if out := (yield from move_to_pose(ctx, above, R, ik_above.q, speed=speed, ignore=og)):
        return out
    _progress(ctx, "at_work")
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, "lost the object in transit")
    down = cartesian_path(ctx, above, goal_tcp, R, ik_above.q)
    if down is None:
        return Outcome(Result.FAIL_IK, "placing descent unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.5 * speed, ignore=ignore)):
        return out
    sorter = target in fixtures and bool(fixtures[target].holes)
    if sorter:
        # On a sorter's lid the next arm takes the block up to put it
        # through a hole: let go by the clock, the jaws fully open before
        # lifting (TOUCH_RELEASE moved a block there: shapes3 dev seed 8).
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
    else:
        yield from _open(ctx)
    _progress(ctx, "released")

    def placed() -> bool:
        return (ctx.preds.on(obj, target) if target in fixtures or target in objects
                else ctx.preds.in_zone(obj, target))
    if not sorter and _pipelined(ctx) and (yield from _leave_home(ctx, R, ignore, speed)):
        if ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_PLACE, "object still in the gripper")
        if not placed():
            return Outcome(Result.FAIL_PLACE, f"{obj} did not end up on {target}")
        return Outcome(Result.SUCCESS)
    if out := (yield from _lift_clear(ctx, R, ignore, speed)):
        return out
    _progress(ctx, "lifted")
    yield from hold(ctx, 0.3)
    if ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_PLACE, "object still in the gripper")
    if not placed():
        return Outcome(Result.FAIL_PLACE, f"{obj} did not end up on {target}")
    # Already lifted straight up and clear, so the released object no longer
    # constrains the way home.
    ctx.motion.effect_done(ctx.arm.name)
    if getattr(ctx.motion, "chain", False):
        handing_on = getattr(ctx.motion, "handing_on", None)
        up = EXIT_UP == "all" or (EXIT_UP == "next" and handing_on is not None
                                  and handing_on(ctx.arm.name))
        if up and target in fixtures and fixtures[target].holes:
            # A sorter's lid: the next arm's way over it passes the holes
            # others put blocks through; drawing back first keeps this arm's
            # later moves off them (shapes3 dev seeds 4 and 8).
            up = False
        if not up:
            yield from _back_off(ctx, R, ignore, speed)
        return Outcome(Result.SUCCESS)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=ignore)):
        return out
    return Outcome(Result.SUCCESS)


# Putting a brick on studs. It is lined up STUD_HOVER above
# its seat: where it hangs in the jaws is measured and the TCP nudged until
# it is within STUD_TOL (our placing lands 3-5 mm off without
# it), then pressed STUD_PRESS past the seat until it snaps (the snap needs
# bricks.SNAP_PRESS), at most STUD_PRESS_TIME; back up to the seat, the
# jaws let go of it.
STUD_HOVER = 0.004
STUD_TOL = 0.0008
STUD_NUDGES = 3
STUD_PRESS = 0.002
STUD_PRESS_TIME = 0.6


def stud_supports(scene, obj: str, target: str, at) -> list[str]:
    """The bricks and baseplate a brick put at `at` on `target` would rest on."""
    from maroc.sim import bricks

    things = bricks.studded(scene.cfg)
    goal, yaw = bricks.lattice_pose(scene, target, obj, at)
    up = things[obj]
    out = []
    for name, s in things.items():
        if name == obj:
            continue
        p, R = bricks.frame(scene, name)
        local = R.T @ (goal - p)
        if abs(local[2] - (s.top + up.half_z)) > 0.003:
            continue
        # The upper brick's sides along this one's axes (a square brick may
        # have snapped on turned any quarter turn).
        turns = round((yaw - math.atan2(R[1, 0], R[0, 0])) / (math.pi / 2))
        hx, hy = (bricks.turned(up.studs, turns)[k] * bricks.STUD_PITCH / 2 for k in (0, 1))
        sx, sy = (s.studs[k] * bricks.STUD_PITCH / 2 for k in (0, 1))
        if abs(local[0]) < sx + hx - 1e-4 and abs(local[1]) < sy + hy - 1e-4:
            out.append(name)
    return out


FINGER_ROOM = 0.012   # m beside a brick's face the jaws need


@dataclass(frozen=True)
class _Beside:
    """A brick near where another goes, in that one's frame."""

    name: str
    top: float               # height of its top face (m)
    local: np.ndarray        # its centre (x, y) in the frame of where the other goes
    half: np.ndarray         # its half sides along those axes


def _bricks_beside(scene, obj: str, goal: np.ndarray, yaw: float,
                   supports: set[str]) -> list[_Beside]:
    """The bricks near where `obj` goes (within a stud of its sides) that
    reach up beside it."""
    from maroc.sim import bricks

    things = bricks.studded(scene.cfg)
    half = np.array(bricks.brick_half(things[obj].studs))
    Rg = _rot_z(yaw)
    out = []
    for name, s in things.items():
        if name == obj or name in supports or s.plate:
            continue
        p, R = bricks.frame(scene, name)
        if p[2] + s.half_z < goal[2] - half[2] + 1e-3 or p[2] - s.half_z > goal[2] + half[2]:
            continue
        local = (Rg.T @ (p - goal))[:2]
        turns = round((math.atan2(R[1, 0], R[0, 0]) - yaw) / (math.pi / 2))
        other = np.array(bricks.brick_half(bricks.turned(s.studs, turns))[:2])
        if (np.abs(local) - half[:2] - other < bricks.STUD_PITCH).all():
            out.append(_Beside(name, float(p[2] + s.half_z), local, other))
    return out


def _jaws_towards(closing: np.ndarray, yaw: float, half: np.ndarray, beside) -> int:
    """How many of the bricks `beside` lie where jaws closing along
    `closing` on a brick going there (`half`: its half sides) would go."""
    axis = int(np.argmax(np.abs(_rot_z(yaw).T @ closing)[:2]))   # the brick's axis they close along
    other = 1 - axis
    return sum(1 for b in beside
               if abs(b.local[axis]) - half[axis] - b.half[axis] < FINGER_ROOM
               and abs(b.local[other]) < half[other] + b.half[other])


def _line_up(ctx: SkillContext, obj: str, point: np.ndarray, R: np.ndarray, ignore: set[int],
             speed: float) -> SkillGen:
    """Nudge the TCP until the held brick's centre is within STUD_TOL of
    `point` across (measured where it hangs: TCP tracking and how it sits in
    the jaws leave it millimetres off)."""
    for _ in range(STUD_NUDGES):
        yield from hold(ctx, INSERT_STEADY / 2)
        miss = point - object_frame(ctx, obj)[0]
        miss[2] = 0.0
        if float(np.linalg.norm(miss)) < STUD_TOL:
            return None
        here = ctx.arm.tcp(ctx.data)[0]
        nudge = cartesian_path(ctx, here, here + miss, R, ctx.arm.q(ctx.data), n=3)
        if nudge is None:
            return None
        if out := (yield from move_path(ctx, nudge[1:], speed=0.2 * speed, ignore=ignore)):
            return out
    return None


def _place_on_studs(ctx: SkillContext, obj: str, target: str, at, speed: float) -> SkillGen:
    from maroc.sim import bricks

    scene = ctx.scene
    things = bricks.studded(scene.cfg)
    if obj not in things or target not in things:
        return Outcome(Result.FAIL_PLACE, f"{obj} cannot be put on studs of {target}")
    goal, goal_yaw = bricks.lattice_pose(scene, target, obj, at)
    under = stud_supports(scene, obj, target, at)
    if not under:
        return Outcome(Result.FAIL_PLACE, f"nothing to hold {obj} at {list(at)} on {target}")
    og = {ctx.geom(obj)}
    ignore = set(og)
    for name in under:
        ignore |= fixture_geoms(scene, name) if things[name].plate else {ctx.geom(name)}
    beside = _bricks_beside(scene, obj, goal, goal_yaw, set(under))
    p_obj, R_obj = object_frame(ctx, obj)
    turn = goal_yaw - math.atan2(R_obj[1, 0], R_obj[0, 0])
    hover = goal + np.array([0.0, 0.0, STUD_HOVER])
    # Lined up where its bottom clears the bricks beside it, then straight
    # down between them: coming down a few millimetres off, it would land on
    # one's edge.
    lift = max((b.top for b in beside), default=-np.inf) - (goal[2] - things[obj].half_z)
    align = hover + np.array([0.0, 0.0, max(0.0, lift)])
    # Of the turns that fit the studs (a square brick: every quarter turn),
    # those whose jaws close along the bricks beside it, not towards one;
    # then the first whose way down is clear.
    options = list(_place_poses(ctx, p_obj, align, turn, period=bricks.period(things[obj].studs),
                                free=False))
    half = np.array(bricks.brick_half(things[obj].studs))
    options.sort(key=lambda o: _jaws_towards(o[0][:, 0], goal_yaw, half, beside))
    choice = None
    for option in options:
        R, goal_tcp, above, ik_above = option
        down = cartesian_path(ctx, above, goal_tcp, R, ik_above.q)
        if down is None:
            continue
        choice = choice or option
        if ctx.motion.path_clear(ctx.arm.name, down, set(ignore)):
            choice = option
            break
    if choice is None:
        return Outcome(Result.FAIL_IK, f"cannot reach above {target}")
    R, goal_tcp, above, ik_above = choice
    if out := (yield from move_to_pose(ctx, above, R, ik_above.q, speed=speed, ignore=og)):
        return out
    _progress(ctx, "at_work")
    if not ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_DROPPED, "lost the object in transit")
    # Aim from where the brick hangs now: carried, a 2x4 slid 3.6 mm down in
    # the jaws, and coming down to clear the bricks beside it by its
    # place's numbers its bottom met one's top (wall seed 102).
    here = ctx.arm.tcp(ctx.data)[0]
    down = cartesian_path(ctx, here, here + (align - object_frame(ctx, obj)[0]), R,
                          ctx.arm.q(ctx.data))
    if down is None:
        return Outcome(Result.FAIL_IK, "placing descent unreachable")
    if out := (yield from move_path(ctx, down[1:], speed=0.5 * speed, ignore=ignore)):
        return out
    if out := (yield from _line_up(ctx, obj, align, R, ignore, speed)):
        return out
    # From here on the moves are straight down between the bricks beside it
    # and back up: the stud lattice keeps the brick off them, and the jaws
    # close along them (_jaws_towards), but the gripper's body passes their
    # faces closer than the arm's precheck margin (wall seed 6).
    ignore_close = ignore | {ctx.geom(b.name) for b in beside}
    if align[2] > hover[2] + 1e-4:
        here = ctx.arm.tcp(ctx.data)[0]
        down = cartesian_path(ctx, here, here - [0.0, 0.0, align[2] - hover[2]], R,
                              ctx.arm.q(ctx.data), n=4)
        if down is None:
            return Outcome(Result.FAIL_IK, "placing descent unreachable")
        if out := (yield from move_path(ctx, down[1:], speed=0.3 * speed, ignore=ignore_close)):
            return out
        if out := (yield from _line_up(ctx, obj, hover, R, ignore_close, speed)):
            return out
    here = ctx.arm.tcp(ctx.data)[0]
    press = cartesian_path(ctx, here, here - np.array([0.0, 0.0, STUD_HOVER + STUD_PRESS]), R,
                           ctx.arm.q(ctx.data), n=3)
    if press is None:
        return Outcome(Result.FAIL_IK, "pressing the brick on is out of reach")
    ctx.arm.set_targets(ctx.data, q=press[-1])
    for _ in range(round(STUD_PRESS_TIME / ctx.motion.dt)):
        yield
        if any(bricks.connected(scene, obj, s) for s in under):
            break
    _progress(ctx, "pressed")
    # Let go at once, still pressing: held on, the stiff arm fights the
    # weld. The open jaws go down at most STUD_PRESS, and their tips stay
    # above the brick's bottom face.
    yield from _open(ctx)
    _progress(ctx, "released")
    # The fixed jaw still lies against the brick's side (the grasp brought
    # it there, _descend): step it off before lifting, or it drags the
    # brick up off its studs (up to 19 N).
    here = ctx.arm.tcp(ctx.data)[0]
    off = cartesian_path(ctx, here, here - GAP_CLEAR * R[:, 0], R, ctx.arm.q(ctx.data), n=3)
    if off is not None:
        if out := (yield from move_path(ctx, off[1:], speed=0.3 * speed, ignore=ignore_close)):
            return out
    if out := (yield from _lift_clear(ctx, R, ignore_close, speed)):
        return out
    _progress(ctx, "lifted")
    yield from hold(ctx, 0.2)
    if ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_PLACE, "object still in the gripper")
    if not bricks.seated(scene, obj, target, at):
        p = object_frame(ctx, obj)[0]
        return Outcome(Result.FAIL_PLACE,
                       f"{obj} did not snap on at {list(at)} on {target}; it lies at "
                       f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
    ctx.motion.effect_done(ctx.arm.name)
    if getattr(ctx.motion, "chain", False):
        yield from _back_off(ctx, R, ignore, speed)
        return Outcome(Result.SUCCESS)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=ignore)):
        return out
    return Outcome(Result.SUCCESS)


BIN_ROOM = 0.05    # m between the centres of things set down in a bin
BIN_EDGE = 0.02    # m from a bin's edge to the centre of a thing set down in it
BIN_SLACK = 0.005  # m a thing set down may lie off its spot


def _free_spot(ctx: SkillContext, zone, obj: str) -> np.ndarray:
    """Where in a bin (Zone.many) to set `obj` down. The spots lie on a grid
    BIN_ROOM apart, BIN_EDGE in from the edge; this takes the one nearest the
    arm that has nothing lying within BIN_ROOM (less BIN_SLACK) and that no
    other arm is on its way to (it notes its own choice on the board for
    them)."""
    def axis(c, h):
        n = int((2 * (h - BIN_EDGE)) // BIN_ROOM) + 1
        return [c + (k - (n - 1) / 2) * BIN_ROOM for k in range(n)]
    spots = [np.array([x, y]) for x in axis(zone.center[0], zone.half_size[0])
             for y in axis(zone.center[1], zone.half_size[1])]
    # A region of the open table (Zone.area) holds things of every size and
    # fixtures too: not on a fixture standing in it (a plate), and room by
    # size (a 6 cm block 4.5 cm from a cube's spot was hit setting it down).
    # From a fixture's edge (its own shape): room for the thing, or for the
    # open jaws that pick it up next (a puck set down 2.5 cm from a plate's
    # rim could not be picked up again, every grasp's jaw on the plate).
    sized = getattr(zone, "area", False)
    mine = math.hypot(*_half_xy(ctx.scene, obj))
    if sized:
        clear = max(mine + BIN_GAP, JAW_CLEAR)
        spots = [sp for sp in spots
                 if all(_off(f, sp) >= clear for f in ctx.scene.cfg.fixtures)] or spots
    others = [object_frame(ctx, o.name)[0][:2] for o in ctx.scene.cfg.objects if o.name != obj]
    room = [math.hypot(*_half_xy(ctx.scene, o.name)) + mine + BIN_GAP if sized
            else BIN_ROOM - BIN_SLACK for o in ctx.scene.cfg.objects if o.name != obj]
    me, claims = ctx.arm.name, ctx.bb.claims
    for key in [k for k, a in claims.items() if a == me and k.startswith(f"{zone.name}#")]:
        del claims[key]
    pan = pan_xy(ctx, me)
    for k in sorted(range(len(spots)), key=lambda k: float(np.linalg.norm(spots[k] - pan))):
        if claims.get(f"{zone.name}#{k}") not in (None, me):
            continue
        if all(float(np.linalg.norm(spots[k] - q)) >= need for q, need in zip(others, room)):
            claims[f"{zone.name}#{k}"] = me
            return spots[k]
    return np.array(zone.center)


BIN_GAP = 0.015    # m between the footprints of things set down in a region (Zone.area)
JAW_CLEAR = 0.042  # m from a thing's centre to a fixture's edge for the open jaws (63 mm apart)


def _off(f, xy) -> float:
    """How far a point on the table is from fixture f's footprint (0 on it)."""
    d = np.abs(np.asarray(xy, dtype=float) - np.asarray(f.pos[:2], dtype=float))
    if f.kind == "cylinder":
        return max(0.0, float(np.hypot(*d)) - f.size[0])
    return float(np.hypot(*np.maximum(d - np.asarray(f.size[:2], dtype=float), 0.0)))


def _half_xy(scene, name: str) -> tuple[float, float]:
    o = next(o for o in scene.cfg.objects if o.name == name)
    return (o.half_size[0], o.half_size[0]) if o.shape == "cylinder" else tuple(o.half_size[:2])


def _footprint(f) -> float:
    """Radius (m) of the circle a fixture covers on the table."""
    return f.size[0] if f.kind == "cylinder" else math.hypot(f.size[0], f.size[1])


def _pipelined(ctx: SkillContext) -> bool:
    """PIPELINE: does this place step leave for home in one motion?
    Normally only an arm's last step before going home (see PIPELINE)."""
    if PIPELINE is None or not getattr(ctx.motion, "chain", False):
        return False
    if ctx.bb.arms[ctx.arm.name].skill != "place":
        return False   # a place within a step that goes on (sort's next object)
    last = getattr(ctx.motion, "last_step", None)
    is_last = last is not None and last(ctx.arm.name)
    handing_on = getattr(ctx.motion, "handing_on", None)
    handing = handing_on is not None and handing_on(ctx.arm.name)
    if not is_last:
        # "any+alone": also a step before others of this arm, where another
        # arm works next and this one would wait anyway (its next step waits
        # on another arm), so going home on the way costs it nothing.
        waits = getattr(ctx.motion, "next_waits", None)
        if not (PIPELINE.startswith("any") and handing and waits is not None
                and waits(ctx.arm.name)):
            return False
    # Only if the step counts as done the moment its way out is reserved:
    # else the next arm would wait for this one to get all the way home.
    ready = getattr(ctx.motion, "may_hand_on", None)
    if ready is None or not ready(ctx.arm.name):
        return False
    if PIPELINE == "all":
        return True
    if handing:
        return True
    alone = getattr(ctx.motion, "others_done", None)
    return PIPELINE.endswith("+alone") and is_last and alone is not None and alone(ctx.arm.name)


def _leave_home(ctx: SkillContext, R: np.ndarray, ignore: set[int], speed: float):
    """PIPELINE, just after letting go: rise straight up (as _lift_clear)
    and go home, in one motion; once it is reserved, the step counts as done
    for the steps after it (Coordinator.hand_on), whose arms time their ways
    in by it. Returns whether the arm went (False: no way that keeps off
    itself and the scene, or not reserved within LEAVE_WAIT; it has not
    moved)."""
    hits_of = getattr(ctx.motion, "path_hits", None)
    hand_on = getattr(ctx.motion, "hand_on", None)
    if hits_of is None or hand_on is None:
        return False
    me = ctx.arm.name
    others = set(ctx.scene.arms) - {me}
    p, q = ctx.arm.tcp(ctx.data)[0], ctx.arm.q(ctx.data)
    for dz in RELEASE_LIFTS:
        up = cartesian_path(ctx, p, p + np.array([0.0, 0.0, dz]), R, q)
        if up is None:
            continue
        for way in joint_ways(up[-1], ctx.arm.home_q):
            path = np.vstack([up, way[1:]])
            hits = hits_of(me, path, set(ignore))
            if hits is not None and not hits <= others:
                continue   # into the arm itself or the scene
            out = yield from move_path(ctx, path[1:], speed=speed, ignore=ignore,
                                       wait_timeout=LEAVE_WAIT,
                                       on_reserved=lambda: (_progress(ctx, "leaving"),
                                                            hand_on(me)))
            return out is None
    return False


def _back_off(ctx: SkillContext, R: np.ndarray, ignore: set[int], speed: float):
    """Concurrent execution: move the TCP straight back towards the arm's own
    side, out of the way of the next arm working where this one just did.
    Best effort: the step's work is done whether or not this is possible."""
    p = ctx.arm.tcp(ctx.data)[0]
    u = horizontal(np.append(pan_xy(ctx, ctx.arm.name) - p[:2], 0.0))
    for dist in BACK_OFFS:
        path = cartesian_path(ctx, p, p + dist * u, R, ctx.arm.q(ctx.data), n=4)
        if path is not None and ctx.motion.path_clear(ctx.arm.name, path, set(ignore)):
            yield from move_path(ctx, path[1:], speed=speed, ignore=ignore, wait_timeout=1.0)
            return


# Unscrewing a cap (twist2): a stroke turns the gripper this far
# about the cap's axis, jaws closed on it, then opens and turns back. An
# eighth of a turn: with the other arm holding the bottle close by, a
# quarter turn swept the twister's jaws into its wrist. At most this many
# strokes before giving up.
TWIST_STROKE = math.pi / 4   # the holding arm's wrist leaves the twister a sector of about 50 degrees
TWIST_MAX_STROKES = 14
TWIST_STEPS = 4          # Cartesian samples per stroke
TWIST_LIFTS = (0.03, 0.02, 0.015)   # m the cap is lifted off once free, highest reachable
TWIST_PRE = (0.03, 0.025, 0.02, 0.015)   # m above the grip to come down from, highest reachable
# Jaws open this far round the cap; half open (0.45) they still dragged the
# cap back on the return stroke. The handle keeps the holding arm's fingers
# 7 cm out, beyond the open jaws' 32 mm.
TWIST_OPEN = GRIPPER_OPEN
TWIST_LET_GO = 0.6       # s at most, after opening, for the jaws to come off the cap

# Two hands opening a jar: while the twister turns the cap a
# stroke counter-clockwise, the arm holding the bottle turns the bottle the
# other way about the same axis; while the twister's jaws are off the cap and
# turning back, it turns the bottle back (the cap goes along, nothing is
# undone). A stroke then unscrews about twice as far. The two rhythms are
# coupled both ways, as two limbs' are: the holder turns on
# the twister's 'grasped' and turns back on its 'clear' (jaws stepped off the
# cap); the twister comes back in to the cap, and closes on it, only once the
# holder is back where it starts. Only for a bottle in a holder
# (scene.Thread.socket), and in concurrent execution only.
COUNTER_TWIST = True
COUNTER_ANGLES = (math.pi / 4, math.pi / 6, math.pi / 9)   # rad, the largest whose arc is reachable
COUNTER_STEPS = 6          # IK samples along the arc
COUNTER_SPEED = 0.4        # as the twister's stroke
COUNTER_KP = 300.0         # joint gain while turning against the twister's grip
COUNTER_WAIT = 3.0         # s the twister waits for the holder to be back
COUNTER_BUSY = ("counter_turning", "counter_returning")
TWIST_DRAW = (0.02, 0.01)   # m a lifted cap not yet apart is drawn back, highest reachable first
TWIST_FINISH = math.radians(20.0)   # with less than this left after a stroke, turn on holding it
TWIST_OVER = math.radians(5.0)      # ... this much past where it comes free


def release(ctx: SkillContext, obj: str, speed: float = 1.0) -> SkillGen:
    """Let go of what the arm holds where it is (a bottle it steadied), lift
    clear and draw back (concurrent execution) or go home."""
    anchor = getattr(ctx.motion, "anchor", None)
    if not ctx.preds.holding(ctx.arm.name, obj) and (anchor is None
                                                     or ctx.arm.name not in ctx.motion.anchored):
        # Let go already (the step is being tried again): nothing to do.
        return Outcome(Result.SUCCESS)
    _, R0 = ctx.arm.tcp(ctx.data)
    R = top_down_frame(R0[:, 0])
    ignore = {ctx.geom(obj)} | object_geoms(ctx.scene, obj)
    yield from _open(ctx)
    if anchor is not None:
        anchor(ctx.arm.name, False)
    _progress(ctx, "released")
    if out := (yield from _lift_clear(ctx, R, ignore, speed)):
        return out
    _progress(ctx, "lifted")
    if ctx.preds.holding(ctx.arm.name, obj):
        return Outcome(Result.FAIL_PLACE, f"{obj} still in the gripper")
    ctx.motion.effect_done(ctx.arm.name)
    # Clear of it now: from here on the arm keeps off what it held (going
    # home through a bottle knocked it over, twist2 dev seed 1).
    if getattr(ctx.motion, "chain", False):
        yield from _back_off(ctx, R, set(), speed)
        return Outcome(Result.SUCCESS)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed)):
        return out
    return Outcome(Result.SUCCESS)


def object_geoms(scene, obj: str) -> set[int]:
    """Every geom of an object: its own and its parts ('<obj>/...')."""
    m = scene.model
    return {g for g in range(m.ngeom)
            if (n := m.geom(g).name) == obj or n.startswith(f"{obj}/")}


def twist(ctx: SkillContext, obj: str, speed: float = 1.0) -> SkillGen:
    """Unscrew a cap (scene.Thread) another arm holds the bottle of: grip the
    cap from above, turn it a stroke counter-clockwise about its axis, let
    go, turn back, and again, until the thread lets go (ThreadHook); then
    lift the cap off, holding it. A rhythm repeated from the arm's own
    state, like a walking leg's."""
    th = next((t for t in ctx.scene.cfg.threads if t.cap == obj), None)
    if th is None:
        return Outcome(Result.FAIL_IK, f"{obj} is not screwed onto anything")
    m, d = ctx.scene.model, ctx.data
    weld = m.equality(th.joint).id
    ignore = object_geoms(ctx.scene, obj) | object_geoms(ctx.scene, th.bottle)
    cap_geoms = object_geoms(ctx.scene, obj)
    half = next(o.half_size[0] for o in ctx.scene.cfg.objects if o.name == obj)
    p_cap, _ = object_frame(ctx, obj)
    axis = p_cap + np.array([0.0, 0.0, GRASP_Z_OFFSET])   # the cap's axis, at grip height
    plan = _twist_plan(ctx, axis, half, ignore)
    if plan is None:
        return Outcome(Result.FAIL_IK, f"no grip on {obj} leaves the wrist room to turn it")
    stroke, back, grip, R = plan
    above = None
    for h in TWIST_PRE:
        pre = ctx.ik.solve(grip + np.array([0.0, 0.0, h]), R, stroke[0], extra_seeds=(ctx.arm.home_q,))
        if pre.ok:
            above = grip + np.array([0.0, 0.0, h])
            break
    if above is None:
        return Outcome(Result.FAIL_IK, "no pose above the cap")
    yield from set_gripper(ctx, TWIST_OPEN, 0.1)
    if out := (yield from move_to_pose(ctx, above, R, pre.q, speed=speed, ignore=cap_geoms)):
        return out
    _progress(ctx, "at_work")
    down = cartesian_path(ctx, above, grip, R, pre.q)
    if down is None:
        return Outcome(Result.FAIL_IK, "cannot reach down to the cap")
    if out := (yield from move_path(ctx, down[1:], speed=0.5 * speed, ignore=ignore)):
        return out
    # COUNTER_TWIST: the arm holding the bottle turns it against each stroke
    # (counter_twist); this arm closes on the cap only once it is back. Only
    # with the bottle in a holder: free on the table it drifted and tipped
    # as it was turned to and fro.
    counter = COUNTER_TWIST and getattr(ctx.motion, "chain", False) and th.socket
    thread_q = m.jnt_qposadr[m.joint(th.joint).id]
    for stroke_no in range(TWIST_MAX_STROKES):
        if counter:
            yield from _wait_for_holder(ctx, th.bottle)
        yield from _close(ctx, lambda: ctx.preds.holding(ctx.arm.name, obj))
        if not ctx.preds.holding(ctx.arm.name, obj):
            yield from set_gripper(ctx, TWIST_OPEN, OPEN_TIME)
            return Outcome(Result.FAIL_GRASP_MISSED, f"jaws closed on {obj} without two-sided contact")
        _progress(ctx, "grasped")
        if out := (yield from move_path(ctx, stroke[1:], speed=0.4 * speed, ignore=ignore)):
            return out
        if not d.eq_active[weld]:
            break   # came free during this stroke: keep hold of it
        if counter:
            # Nearly free: turn the rest of the way without letting go. Let go
            # of a few degrees short, the opening jaw turned the cap off, and
            # a free cap left on the bottle falls through it (dev seed 1).
            left = th.turns * 2 * math.pi - float(d.qpos[thread_q])
            if left < TWIST_FINISH:
                more = _arc_path(ctx, axis[:2], left + TWIST_OVER)
                if more is not None and ctx.motion.path_clear(ctx.arm.name, more, set(ignore)):
                    # Not let through at once (the holder's wrist is close on
                    # some grips): let go and go round as usual instead.
                    yield from move_path(ctx, more[1:], speed=0.4 * speed, ignore=ignore,
                                         wait_timeout=0.2)
                    if not d.eq_active[weld]:
                        break
        yield from _open(ctx, TWIST_OPEN)
        for _ in range(round(TWIST_LET_GO / ctx.motion.dt)):
            if not _touching_jaws(ctx, cap_geoms):
                break
            yield
        # Off the cap sideways (the fixed jaw rests against it), round, and
        # back in where the stroke began. With COUNTER_TWIST the holder turns
        # the bottle back on 'clear', and only with the jaws off the cap:
        # turned back under a jaw resting on it, the cap was screwed on again.
        # Only if it did turn the bottle this stroke (no arc in reach on some
        # grips): the extra step costs a stroke 0.2 s.
        waiting = counter and _holder_phase(ctx, th.bottle) == "counter_turning"
        if waiting and _touching_jaws(ctx, cap_geoms):
            if out := (yield from move_path(ctx, back[1:2], speed=speed, ignore=ignore)):
                return out
            back = back[1:]
        if counter:
            _progress(ctx, "clear")
        if out := (yield from move_path(ctx, back[1:], speed=speed, ignore=ignore)):
            return out
    if d.eq_active[weld]:
        return Outcome(Result.FAIL_PLACE, f"{obj} still on after {TWIST_MAX_STROKES} strokes")
    if not ctx.preds.holding(ctx.arm.name, obj):
        yield from _close(ctx, lambda: ctx.preds.holding(ctx.arm.name, obj))
        if not ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} came free but the jaws missed it")
    _, R_now = ctx.arm.tcp(d)
    # As high as the top-down reach allows (the cap is near its top).
    if out := (yield from _lift_clear(ctx, top_down_frame(R_now[:, 0]),
                                      object_geoms(ctx.scene, th.bottle), 0.5 * speed,
                                      TWIST_LIFTS)):
        return out
    if not ctx.preds.apart(obj, th.bottle):
        # Only the lowest lift was in reach (with the wrist turned on to
        # finish the thread, COUNTER_TWIST): 2 cm up is just short of apart
        # (dev seed 4). Draw the cap back towards this arm's side as well.
        p, R_now = ctx.arm.tcp(d)
        u = horizontal(np.append(pan_xy(ctx, ctx.arm.name) - p[:2], 0.0))
        for dist in TWIST_DRAW:
            path = cartesian_path(ctx, p, p + dist * u, R_now, ctx.arm.q(d), n=4)
            if path is not None and not _runs_into_itself(ctx, path, ignore):
                if out := (yield from move_path(ctx, path[1:], speed=0.5 * speed,
                                                ignore=object_geoms(ctx.scene, th.bottle))):
                    return out
                break
    _progress(ctx, "lifted")
    ctx.motion.effect_done(ctx.arm.name)
    return Outcome(Result.SUCCESS)


def _holder_phase(ctx: SkillContext, bottle: str) -> str:
    """COUNTER_TWIST: where the arm holding `bottle` has got to ('' if none)."""
    phases = getattr(ctx.motion, "phases", {})
    holder = next((a for a in ctx.scene.arms if a != ctx.arm.name
                   and ctx.preds.holding(a, bottle)), None)
    return "" if holder is None else phases.get(holder, (None, "", 0.0))[1]


def _wait_for_holder(ctx: SkillContext, bottle: str) -> SkillGen:
    """COUNTER_TWIST: before closing on the cap, wait (a while at most) for
    the arm holding the bottle to be back where its counter-turn starts."""
    phases = getattr(ctx.motion, "phases", {})
    holder = next((a for a in ctx.scene.arms if a != ctx.arm.name
                   and ctx.preds.holding(a, bottle)), None)
    if holder is None:
        return
    for _ in range(round(COUNTER_WAIT / ctx.motion.dt)):
        if phases.get(holder, (None, "", 0.0))[1] not in COUNTER_BUSY:
            return
        yield


def _arc_path(ctx: SkillContext, centre: np.ndarray, angle: float) -> np.ndarray | None:
    """Joint samples turning the TCP (position and heading) about the vertical
    axis through `centre` by `angle`, from where it is now."""
    p0, R0 = ctx.arm.tcp(ctx.data)
    q = ctx.arm.q(ctx.data)
    qs = [q]
    for s in np.linspace(0.0, 1.0, COUNTER_STEPS)[1:]:
        Rz = _rot_z(angle * s)
        p = p0.copy()
        p[:2] = centre + Rz[:2, :2] @ (p0[:2] - centre)
        res = ctx.ik.solve(p, Rz @ R0, q)
        if not res.ok:
            return None
        q = res.q
        qs.append(q)
    return np.array(qs)


def counter_twist(ctx: SkillContext, bottle: str, cap: str, partner: str) -> SkillGen:
    """The holding arm's half of unscrewing with two hands (COUNTER_TWIST):
    on each of the partner's strokes ('grasped'), turn the bottle about the
    cap's axis the other way; once the partner's jaws are off the cap
    ('clear'), turn it back. Runs until the coordinator stops it (the
    partner's twist step is over); holds still if no arc is in reach."""
    ignore = object_geoms(ctx.scene, bottle) | object_geoms(ctx.scene, cap)
    phases = ctx.motion.phases
    seen = phases.get(partner, (None, "", 0.0))[2]
    note = getattr(ctx.motion, "event", None)
    th = next(x for x in ctx.scene.cfg.threads if x.cap == cap)
    m = ctx.scene.model
    qadr = m.jnt_qposadr[m.joint(th.joint).id]
    try:
        _progress(ctx, "counter_ready")
        while True:
            _, phase, t = phases.get(partner, (None, "", 0.0))
            if phase != "grasped" or t <= seen:
                yield
                continue
            seen = t
            # Nearly off: the last stroke is the twister's alone. With the
            # bottle turning under it, the cap that had just come free was
            # rubbed out of the twister's jaws (dev seeds 2-4). How far it has
            # come round is what the two arms could count from their strokes.
            left = th.turns * 2 * math.pi - float(ctx.data.qpos[qadr])
            # About the cap's axis. The largest arc the arm can follow that
            # keeps clear of the other arms' reserved motions (the twister's
            # stroke): 45 degrees brought B's jaw onto A's shoulder (dev seed 5).
            centre = np.asarray(object_frame(ctx, cap)[0][:2])
            turned = None
            clear = getattr(ctx.motion, "path_clear", None)
            for ang in COUNTER_ANGLES if left > TWIST_STROKE + COUNTER_ANGLES[0] else ():
                out = _arc_path(ctx, centre, -ang)
                if out is not None and (clear is None or clear(ctx.arm.name, out, set(ignore))):
                    turned = ang
                    break
            if note is not None:
                note(ctx.arm.name, "counter_arc",
                     degrees=round(math.degrees(turned), 1) if turned else 0.0)
            if turned is None:
                continue   # out of reach this time: hold still for this stroke
            _progress(ctx, "counter_turning")
            # Soft while both hands are on it (a closed chain), stiff again to
            # bring the bottle back alone (soft, it was dragged off its spot).
            _stiffness(ctx, COUNTER_KP)
            fail = yield from move_path(ctx, out[1:], speed=COUNTER_SPEED, ignore=ignore,
                                        wait_timeout=1.0)
            ctx.arm.set_targets(ctx.data, q=ctx.arm.q(ctx.data))
            _stiffness(ctx, None)
            if fail:
                # Not let through in time: hold still for this stroke. The
                # twister waits for 'counter_ready' before closing again.
                _progress(ctx, "counter_ready")
                continue
            while True:   # turn back only with the partner's jaws off the cap
                _, phase, t = phases.get(partner, (None, "", 0.0))
                if phase == "clear" and t > seen:
                    break
                yield
            _progress(ctx, "counter_returning")
            back = _arc_path(ctx, np.asarray(object_frame(ctx, cap)[0][:2]), turned)
            if back is not None:
                # Not let through in time, the bottle stays turned: the next
                # arc starts from where it is.
                yield from move_path(ctx, back[1:], speed=1.0, ignore=ignore, wait_timeout=1.0)
            _progress(ctx, "counter_ready")
    finally:
        # Stiff again where the arm is, not where it was last sent: a soft arm
        # lags its target, and snapping to it jerked the bottle and knocked
        # the cap, just let go, out of the twister's jaws.
        ctx.arm.set_targets(ctx.data, q=ctx.arm.q(ctx.data))
        _stiffness(ctx, None)
        _progress(ctx, "counter_done")


def _touching_jaws(ctx: SkillContext, geoms: set[int]) -> bool:
    """Does any of `geoms` touch the arm's jaws?"""
    a, d = ctx.arm, ctx.data
    jaws = a.fixed_jaw_geoms | a.moving_jaw_geoms
    for g1, g2 in zip(d.contact.geom1[: d.ncon].tolist(), d.contact.geom2[: d.ncon].tolist()):
        if (g1 in geoms and g2 in jaws) or (g2 in geoms and g1 in jaws):
            return True
    return False


TWIST_AWAY = 0.004   # m the open jaws step off the cap before turning back
TWIST_DIRECTIONS = 12   # closing directions tried, over half a turn


def _twist_plan(ctx: SkillContext, axis: np.ndarray, half: float, ignore: set[int] = frozenset()):
    """The first of _twist_plans, or None."""
    return next(_twist_plans(ctx, axis, half, ignore), None)


def _twist_plans(ctx: SkillContext, axis: np.ndarray, half: float, ignore: set[int] = frozenset(),
                 others: dict[str, np.ndarray] | None = None):
    """Top-down grips on a cap of radius `half` whose axis passes through
    `axis` (grip height), aimed like any grasp (off centre towards the fixed
    jaw, grip_shift), and the strokes from each: turning the gripper about
    the cap's axis, and back with the jaws stepped off it. Each closing
    direction (every 30 degrees) the IK can follow within the wrist roll's
    range, clear of the other arms (the holding one's fingers are close;
    `others`: where some of them are assumed to be instead), in turn.
    Yields (stroke, back: joint samples; grip point; orientation)."""
    q0 = ctx.arm.q(ctx.data)
    probe = getattr(ctx.motion, "path_clear", None)
    clear = None if probe is None else (lambda arm, path, ign: probe(arm, path, ign, others))
    shift = grip_shift(half)
    for k in range(TWIST_DIRECTIONS):
        a = k * math.pi / TWIST_DIRECTIONS
        c = np.array([math.cos(a), math.sin(a), 0.0])
        R = top_down_frame(c)
        grip = axis - shift * c
        q_grip = ctx.ik.solve(grip, R, q0, extra_seeds=(ctx.arm.home_q,), max_iters=120)
        if not q_grip.ok or (clear is not None and not clear(ctx.arm.name, q_grip.q[None], set(ignore))):
            continue
        stroke, back = [q_grip.q], []
        q = q_grip.q
        for i in range(1, TWIST_STEPS + 1):
            Rz = _rot_z(TWIST_STROKE * i / TWIST_STEPS)
            res = ctx.ik.solve(axis + Rz @ (grip - axis), Rz @ R, q, max_iters=80)
            if not res.ok or abs(float(res.q[-1] - q[-1])) > TWIST_STROKE:
                break
            stroke.append(res.q)
            q = res.q
        else:
            for i in range(TWIST_STEPS, -1, -1):
                Rz = _rot_z(TWIST_STROKE * i / TWIST_STEPS)
                # The fixed jaw is on the gripper's -x side, against the cap:
                # step that way to take it off.
                p = axis + Rz @ (grip - axis) - TWIST_AWAY * (Rz @ c)
                res = ctx.ik.solve(p, Rz @ R, q, max_iters=80)
                if not res.ok:
                    break
                back.append(res.q)
                q = res.q
            else:
                back.append(q_grip.q)
                stroke, back = np.array(stroke), np.vstack([stroke[-1][None], np.array(back)])
                if clear is None or (clear(ctx.arm.name, stroke, set(ignore))
                                     and clear(ctx.arm.name, back, set(ignore))):
                    yield stroke, back, grip, R


def twist_room(ctx: SkillContext, obj: str, others: dict[str, np.ndarray] | None = None) -> int:
    """How many of the grips twist() tries on cap `obj` would let this arm
    turn it a stroke and come back, with the other arms where `others` says
    (a holding arm's predicted grip): the room a hold leaves the twisting
    arm."""
    th = next((t for t in ctx.scene.cfg.threads if t.cap == obj), None)
    if th is None:
        return 0
    ignore = object_geoms(ctx.scene, obj) | object_geoms(ctx.scene, th.bottle)
    half = next(o.half_size[0] for o in ctx.scene.cfg.objects if o.name == obj)
    axis = object_frame(ctx, obj)[0] + np.array([0.0, 0.0, GRASP_Z_OFFSET])
    return sum(1 for _ in _twist_plans(ctx, axis, half, ignore, others))


# Sorting off a belt (conveyor4). A thing coming along is caught
# by waiting for it: the open jaws stand across the belt CATCH_LEAD s ahead of
# it, and close as its centre reaches them. An arm takes things at points of
# the belt within CATCH_REACH of its pan axis; getting ready there takes
# about CATCH_READY s.
SORT_LOOK = 0.25        # s between looks at the belt when there is nothing to take
# Which arm takes a cube: "early", the first free arm
# that sees it, however far off it still is; "late", a free arm it is about
# to reach, so that it goes past the arms upstream first.
CLAIM_RULE = "late"
SORT_HOME_AFTER = 3.0   # s: waiting longer than this for the next thing, wait at home
CATCH_REACH = 0.19
CATCH_READY = 3.0
CATCH_LEAD = 1.0
CATCH_CLOSE_AT = 0.003  # m short of the TCP the thing's centre is when the jaws close
CATCH_LIFT = 0.10       # m: TCP height after a catch where reach allows (else CARRY_H)
CATCH_BACK = (0.08, 0.06, 0.04)   # m then straight back towards the arm's base


def _post(ctx: SkillContext, kind: str, to: str | None = None, **args) -> None:
    ctx.bb.post(ctx.arm.name, kind, to=to, **args)
    note = getattr(ctx.motion, "event", None)
    if note is not None:
        note(ctx.arm.name, "message", sender=ctx.arm.name, to=to, message=kind, **args)


def belt_stretch(belt, xy) -> tuple[float, float] | None:
    """The stretch of the belt (x from, to) an arm whose pan axis is at xy
    catches things on, within CATCH_REACH; None if it reaches none."""
    dy = belt.y - float(xy[1])
    if abs(dy) >= CATCH_REACH:
        return None
    half = math.sqrt(CATCH_REACH ** 2 - dy ** 2)
    lo, hi = max(belt.x_start, float(xy[0]) - half), min(belt.x_end, float(xy[0]) + half)
    return (lo, hi) if lo < hi else None


def belt_window(ctx: SkillContext) -> tuple[float, float]:
    """The stretch of the belt (x from, to) this arm catches things on."""
    belt = ctx.scene.cfg.belt
    pan = pan_xy(ctx, ctx.arm.name)
    half = math.sqrt(max(0.0, CATCH_REACH ** 2 - (belt.y - pan[1]) ** 2))
    return float(pan[0] - half), float(pan[0] + half)


def on_belt(ctx: SkillContext) -> dict[str, np.ndarray]:
    """What lies on the belt now, nobody holding it: object -> position."""
    belt = ctx.scene.cfg.belt
    out = {}
    for o in ctx.scene.cfg.objects:
        p = object_frame(ctx, o.name)[0]
        if (abs(p[1] - belt.y) < 0.05 and belt.x_start - 0.02 <= p[0] <= belt.x_end
                and abs(p[2] - (belt.top + o.half_size[2])) < 0.015
                and not any(ctx.preds.holding(a, o.name) for a in ctx.scene.arms)):
            out[o.name] = p
    return out


def colour_of(ctx: SkillContext, obj: str) -> str:
    label = next(o.label for o in ctx.scene.cfg.objects if o.name == obj)
    return label.split()[0]


def _next_catch(ctx: SkillContext, colours: dict[str, str]):
    """The thing of one of this arm's colours, unclaimed, that it can catch
    soonest: (object, x to catch it at, when). None if none. With
    CLAIM_RULE "late", only one it is time to go for now: until then it
    goes past the arms upstream, and one of them takes it if free."""
    belt = ctx.scene.cfg.belt
    lo, hi = belt_window(ctx)
    now = ctx.now()
    best = None
    for obj, p in on_belt(ctx).items():
        if colour_of(ctx, obj) not in colours or ctx.bb.claims.get(obj) not in (None, ctx.arm.name):
            continue
        x = max(lo, float(p[0]) + belt.speed * (CATCH_READY + CATCH_LEAD))
        if x > hi:
            continue
        when = now + (x - float(p[0])) / belt.speed
        if CLAIM_RULE == "late" and when - now > CATCH_READY + CATCH_LEAD + SORT_LOOK:
            continue
        if best is None or when < best[2]:
            best = (obj, x, when)
    return best


def _sort_over(ctx: SkillContext, colours: dict[str, str]) -> bool:
    """Everything has come on the belt, and nothing of this arm's colours
    on it can still reach its stretch."""
    belt = ctx.scene.cfg.belt
    if belt.spawns and ctx.now() < max(sp.t for sp in belt.spawns) + 0.5:
        return False
    _, hi = belt_window(ctx)
    return not any(colour_of(ctx, obj) in colours and p[0] < hi for obj, p in on_belt(ctx).items())


def sort(ctx: SkillContext, colours: dict[str, str], speed: float = 1.0) -> SkillGen:
    """A standing step: catch things of `colours` (colour -> the zone they go
    to) coming along the belt and put them in their zones, until nothing more
    of those colours can reach this arm. Which thing to take is the arm's own
    choice, made on the bus: it claims the one it can catch soonest that no
    other arm has claimed, and gives the claim up if it misses."""
    while True:
        held = next((o.name for o in ctx.scene.cfg.objects
                     if ctx.preds.holding(ctx.arm.name, o.name)), None)
        if held is not None:
            # Caught but not yet put away (the step was cut short and is
            # being tried again): put it away first.
            if colour_of(ctx, held) not in colours:
                return Outcome(Result.FAIL_PLACE, f"holding {held}, which is for no bin of mine")
            bin_ = colours[colour_of(ctx, held)]
            while not ctx.motion.take_zone(ctx.arm.name, bin_):
                # Step by step, another arm is at the bin: wait where the
                # catch left this one, off the belt (home is above it).
                yield from hold(ctx, SORT_LOOK)
            out = yield from place(ctx, held, bin_, speed)
            ctx.motion.give_zone(ctx.arm.name, bin_)
            ctx.bb.claims.pop(held, None)
            if out is not None and out.result != Result.SUCCESS:
                return out
            continue
        target = _next_catch(ctx, colours)
        if target is None:
            if _sort_over(ctx, colours):
                break
            if CLAIM_RULE == "late":
                # Nothing to go for yet: wait out of the way of the arms
                # going to the bins on either side.
                if out := (yield from _wait_at_home(ctx, speed)):
                    return out
            yield from hold(ctx, SORT_LOOK)
            continue
        obj, x, when = target
        ctx.bb.claims[obj] = ctx.arm.name
        _post(ctx, "claim", obj=obj, colour=colour_of(ctx, obj))
        # Not standing across the belt long before it comes: that is where
        # the neighbours pass on their way to the bins between the arms.
        if when - ctx.now() > CATCH_READY + CATCH_LEAD + SORT_HOME_AFTER:
            if out := (yield from _wait_at_home(ctx, speed)):
                return out
        while when - ctx.now() > CATCH_READY + CATCH_LEAD:
            yield from hold(ctx, min(SORT_LOOK, when - ctx.now() - CATCH_READY - CATCH_LEAD))
        out = yield from catch(ctx, obj, x, when, speed)
        if out is not None:
            if ctx.preds.holding(ctx.arm.name, obj):
                return out
            note = getattr(ctx.motion, "event", None)
            if note is not None:
                note(ctx.arm.name, "catch_missed", obj=obj, result=out.result.value,
                     detail=out.detail)
            ctx.bb.claims.pop(obj, None)
            _post(ctx, "drop_claim", obj=obj, colour=colour_of(ctx, obj))
    if not getattr(ctx.motion, "chain", False):
        if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed)):
            return out
    return Outcome(Result.SUCCESS)


def _wait_at_home(ctx: SkillContext, speed: float):
    """Go home if not there (where waiting is out of everyone's way)."""
    if float(np.max(np.abs(ctx.arm.q(ctx.data) - ctx.arm.home_q))) < 0.05:
        return None
    return (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed))


def catch(ctx: SkillContext, obj: str, x: float, when: float, speed: float = 1.0):
    """Catch `obj` coming along the belt at `x` (around time `when`): stand
    across the belt there with the jaws open before it arrives, close as its
    centre reaches them, lift. Returns None, or the failure."""
    belt = ctx.scene.cfg.belt
    half = next(o for o in ctx.scene.cfg.objects if o.name == obj).half_size
    p0 = object_frame(ctx, obj)[0]
    point = np.array([x, p0[1], belt.top + half[2] + GRASP_Z_OFFSET])
    ignore = {ctx.geom(obj)} | fixture_geoms(ctx.scene, belt.name)
    choice = None
    for closing in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])):
        R = top_down_frame(closing)
        planned = plan_pregrasp(ctx.ik, point, R, ctx.arm.q(ctx.data), ctx.arm.home_q)
        if planned is None:
            continue
        down = cartesian_path(ctx, point + [0.0, 0.0, planned[0]], point, R, planned[1].q)
        if down is not None:
            choice = (R, planned, down)
            break
    if choice is None:
        return Outcome(Result.FAIL_IK, f"cannot stand across the belt at x={x:.2f}")
    R, (pre_h, pre), down = choice
    yield from set_gripper(ctx, GRIPPER_OPEN, 0.1)
    if out := (yield from move_to_pose(ctx, point + [0.0, 0.0, pre_h], R, pre.q, speed=speed,
                                       ignore=ignore)):
        return out
    if object_frame(ctx, obj)[0][0] > x - 0.04:
        return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} came by before the jaws were down")
    if out := (yield from move_path(ctx, down[1:], speed=0.6 * speed, ignore=ignore)):
        return out
    _progress(ctx, "at_work")
    while True:
        p = object_frame(ctx, obj)[0]
        if p[0] >= x - CATCH_CLOSE_AT:
            break
        if p[2] < belt.top - 0.02 or abs(p[1] - point[1]) > 0.02:
            return Outcome(Result.FAIL_GRASP_MISSED, f"{obj} left the belt before it arrived")
        yield
    # By the clock even with TOUCH_GRIP: the object is still sliding into
    # the jaws along the belt, and lifting at the first firm touch held it
    # off-centre (conveyor4 dev seed 4: set down near the bin's edge, then
    # brushed out of it).
    yield from set_gripper(ctx, ctx.arm.grip_closed, CLOSE_TIME)
    if not ctx.preds.holding(ctx.arm.name, obj):
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
        yield from _vertical(ctx, R, pre_h, ignore, speed)
        return Outcome(Result.FAIL_GRASP_MISSED, f"jaws closed on {obj} too late or too early")
    _progress(ctx, "grasped")
    if out := (yield from _lift_clear(ctx, R, ignore, 0.5 * speed,
                                      (CATCH_LIFT - point[2], CARRY_H - point[2]))):
        return out
    # Off the belt before anything else, straight back towards the arm's
    # own base (out of the neighbours' way to the bins between the arms): on
    # the way to the bin the TCP dips below where it starts, and the next
    # thing along is coming on.
    p = ctx.arm.tcp(ctx.data)[0]
    u = horizontal(np.append(pan_xy(ctx, ctx.arm.name) - p[:2], 0.0))
    for dist in CATCH_BACK:
        path = cartesian_path(ctx, p, p + dist * u, R, ctx.arm.q(ctx.data), n=4)
        if path is not None and not _runs_into_itself(ctx, path, ignore):
            if out := (yield from move_path(ctx, path[1:], speed=speed, ignore=ignore)):
                return out
            break
    _progress(ctx, "lifted")
    return None


# Carrying an object with another arm (carry2). Each arm
# grips its own handle; once both hold, they agree on a start time on the
# board, and from then on each moves its hand along the same path of the
# object, one sample per control step, through its own IK: a shared beat,
# each arm driving its own hand (bimanual coordination).
CARRY_LIFT = 0.03       # m the object goes up before it moves across (6 cm: out of reach near the base)
CARRY_SPEED = 0.03      # m/s of the object along its path
CARRY_MIN_LEG = 1.0     # s at least for each leg (up, across, down)
CARRY_DROP = 0.002      # m above its rest height the object is let go
CARRY_DELAY = 0.2       # s from agreeing to moving off
CARRY_WAIT = 30.0       # s an arm waits, holding, for the other to grip
CARRY_SETTLE = 0.6      # s after setting down before both let go
CARRY_SYNC = True       # False: no agreed start, each moves off once it holds (the control run)
# Two hands on one rigid thing close a chain: with both arms as stiff as they
# are (position gain about 1000 N m/rad), what one hand lags behind the other
# becomes force between them and shakes the thing. While carrying together,
# arms relax to CARRY_KP: "both", the "follower" only (the arm named second),
# or "none".
CARRY_COMPLIANT = "both"
CARRY_KP = 100.0


def _stiffness(ctx: SkillContext, kp: float | None) -> None:
    """Set this arm's joint position gains to kp (None: back to the model's)."""
    m, arm = ctx.scene.model, ctx.arm
    if not hasattr(arm, "_kp0"):
        arm._kp0 = m.actuator_gainprm[arm.act, 0].copy()
    gains = arm._kp0 if kp is None else np.full(len(arm.act), kp)
    m.actuator_gainprm[arm.act, 0] = gains
    m.actuator_biasprm[arm.act, 1] = -gains


def _holds_geom(ctx: SkillContext, g: int) -> bool:
    """Both of the arm's jaws on geom g."""
    a, d = ctx.arm, ctx.data
    fixed = moving = False
    for g1, g2 in zip(d.contact.geom1[: d.ncon].tolist(), d.contact.geom2[: d.ncon].tolist()):
        other = g2 if g1 == g else g1 if g2 == g else None
        fixed |= other in a.fixed_jaw_geoms
        moving |= other in a.moving_jaw_geoms
    return fixed and moving


def carry_path(start: np.ndarray, goal: np.ndarray, dt: float) -> list[np.ndarray]:
    """The object's centre: up CARRY_LIFT, across to above `goal`, down onto
    it; min-jerk within each leg, a sample every dt."""
    up = start + np.array([0.0, 0.0, CARRY_LIFT])
    over = np.array([goal[0], goal[1], up[2]])
    out = []
    for a, b in ((start, up), (up, over), (over, goal)):
        n = max(1, math.ceil(max(CARRY_MIN_LEG, float(np.linalg.norm(b - a)) / CARRY_SPEED) / dt))
        out += [a + (b - a) * min_jerk(k / n) for k in range(1, n + 1)]
    return out


def carry(ctx: SkillContext, obj: str, handle: str, target: str, partner: str,
          speed: float = 1.0) -> SkillGen:
    """Carry `obj` with `partner` onto fixture `target`, this arm holding it
    by its part `handle`: grip it, agree on when to move off, follow the
    object's path in step with the partner, set it down, let go together."""
    scene, d, me = ctx.scene, ctx.data, ctx.arm.name
    hg = scene.model.geom(f"{obj}/{handle}").id
    part = next(q for o in scene.cfg.objects if o.name == obj for q in o.parts if q.name == handle)
    og = object_geoms(scene, obj)
    joint = ctx.bb.joint.setdefault(obj, {})
    if joint.get("t0") is not None and ctx.now() > joint["t0"]:
        joint.clear()   # what is left of an earlier try
    joint.setdefault("ready", {}).pop(me, None)
    R = None
    if not _holds_geom(ctx, hg):
        p_h, R_h = d.geom_xpos[hg].copy(), d.geom_xmat[hg].reshape(3, 3).copy()
        thin = 0 if part.half_size[0] <= part.half_size[1] else 1
        closing = horizontal(R_h[:, thin])   # across the handle's thin side
        R = top_down_frame(closing)
        point = p_h + np.array([0.0, 0.0, GRASP_Z_OFFSET]) - grip_shift(part.half_size[thin]) * closing
        planned = plan_pregrasp(ctx.ik, point, R, ctx.arm.q(d), ctx.arm.home_q)
        if planned is None:
            return Outcome(Result.FAIL_IK, f"cannot reach above {obj}'s {handle}")
        pre_h, pre = planned
        yield from set_gripper(ctx, GRIPPER_OPEN, 0.1)
        start, q_start = _approach(ctx, point, R, pre_h, pre.q)
        if out := (yield from move_to_pose(ctx, start + [0.0, 0.0, pre_h], R, q_start, speed=speed)):
            return out
        _progress(ctx, "at_work")
        if out := (yield from _descend(ctx, point, R, pre_h, q_start, og, speed)):
            return out
        yield from _close(ctx, lambda: _holds_geom(ctx, hg))
        if not _holds_geom(ctx, hg):
            yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
            yield from _vertical(ctx, R, pre_h, og, speed)
            return Outcome(Result.FAIL_GRASP_MISSED, f"jaws closed on {obj}'s {handle} "
                                                     "without two-sided contact")
        _progress(ctx, "grasped")
    # When to move off: the later of the two to get its grip sets it, and
    # the object's pose then, for both to plan from.
    joint["ready"][me] = ctx.now()
    _post(ctx, "carry_ready", obj=obj, to=partner)
    if CARRY_SYNC:
        since = ctx.now()
        while partner not in joint["ready"]:
            if joint.get("abort"):
                return (yield from _carry_give_up(ctx, joint, obj, joint["abort"]))
            if ctx.now() - since > CARRY_WAIT:
                return (yield from _carry_give_up(ctx, joint, obj, f"{partner} did not get its grip",
                                                  Result.TIMEOUT))
            yield
        if joint.get("t0") is None:
            joint["t0"] = ctx.now() + CARRY_DELAY
            joint["start"] = object_frame(ctx, obj)
            _post(ctx, "carry_go", obj=obj, to=partner)
        t0, (p0, R0) = joint["t0"], joint["start"]
    else:
        t0, (p0, R0) = ctx.now() + CARRY_DELAY, object_frame(ctx, obj)
    fx = next(f for f in scene.cfg.fixtures if f.name == target)
    half_z = next(o.half_size[2] for o in scene.cfg.objects if o.name == obj)
    goal = np.array([fx.pos[0], fx.pos[1], fx.pos[2] + fx.size[2] + half_z + CARRY_DROP])
    # This hand's path: where it holds the object, carried along the object's.
    p_tcp, R_tcp = ctx.arm.tcp(d)
    rel_p, rel_R = R0.T @ (p_tcp - p0), R0.T @ R_tcp
    q, path = ctx.arm.q(d), []
    for p in carry_path(p0, goal, ctx.motion.dt):
        res = ctx.ik.solve(p + R0 @ rel_p, R0 @ rel_R, q, max_iters=60)
        if not res.ok:
            res = ctx.ik.solve(p + R0 @ rel_p, R0 @ rel_R, q, extra_seeds=(ctx.arm.home_q,),
                               max_iters=200)
        if not res.ok:
            joint["abort"] = f"{me} cannot follow {obj}'s path"
            return (yield from _carry_give_up(ctx, joint, obj, joint["abort"], Result.FAIL_IK))
        q = res.q
        path.append(q)
    path = np.array(path)
    # What moves with the object in step with this arm is no obstacle to
    # it: what rests on the object, and the partner, holding the other end
    # (the two hands keep their distance by holding one rigid thing).
    riding = {ctx.geom(o.name) for o in scene.cfg.objects
              if o.name != obj and ctx.preds.on(o.name, obj)}
    together = (set(og) | riding | set(scene.arms[partner].geom_ids)
                | fixture_geoms(scene, target))   # set down onto it
    report = ctx.motion.reserve(me, np.vstack([ctx.arm.q(d)[None], path]), together,
                                duration=len(path) * ctx.motion.dt)
    if not report.ok:
        joint["abort"] = f"{me}'s way is not clear: {report.summary()}"
        return (yield from _carry_give_up(ctx, joint, obj, joint["abort"],
                                          Result.FAIL_COLLISION_PRED))
    while ctx.now() < t0 - 1e-9:
        if joint.get("abort"):
            ctx.motion.release(me)
            return (yield from _carry_give_up(ctx, joint, obj, joint["abort"]))
        yield
    _progress(ctx, "lifted")
    if CARRY_COMPLIANT == "both" or (CARRY_COMPLIANT == "follower" and me > partner):
        _stiffness(ctx, CARRY_KP)
    for q in path:
        ctx.arm.set_targets(d, q=q)
        yield
    t_end = t0 + len(path) * ctx.motion.dt + CARRY_SETTLE
    while ctx.now() < t_end - 1e-9:
        yield
    yield from _open(ctx)
    _stiffness(ctx, None)
    _progress(ctx, "released")
    ctx.motion.release(me)
    _, R_now = ctx.arm.tcp(d)
    if out := (yield from _lift_clear(ctx, top_down_frame(R_now[:, 0]), og, speed)):
        return out
    ctx.motion.effect_done(me)
    if getattr(ctx.motion, "chain", False):
        yield from _back_off(ctx, top_down_frame(R_now[:, 0]), og, speed)
        return Outcome(Result.SUCCESS)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=og)):
        return out
    return Outcome(Result.SUCCESS)


def _carry_give_up(ctx: SkillContext, joint: dict, obj: str, why: str,
                   result: Result = Result.ABORTED):
    """Let go of the handle, lift off it, and fail the step (both try again).
    `result`: the arm's own failure; ABORTED when the partner gave up."""
    joint.setdefault("abort", why)
    joint.get("ready", {}).pop(ctx.arm.name, None)
    yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
    _, R_now = ctx.arm.tcp(ctx.data)
    yield from _lift_clear(ctx, top_down_frame(R_now[:, 0]), object_geoms(ctx.scene, obj), 1.0)
    return Outcome(result, why)


def symmetry(scene, obj: str) -> float | None:
    """The turn about vertical that leaves the object's outline seen from
    above as it was: none for a cylinder (any turn does), a quarter turn for
    a square box, half a turn for any other box."""
    o = next(o for o in scene.cfg.objects if o.name == obj)
    if o.shape == "cylinder":
        return None
    return math.pi / 2 if abs(o.half_size[0] - o.half_size[1]) < 1e-4 else math.pi


def _yaw(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def _hole_offset(p: np.ndarray, R: np.ndarray, txy: np.ndarray, hole_yaw: float,
                 period: float | None) -> dict:
    """Where a held block is over its hole just before it is let go: mm off
    the hole's centre along the hole's axes, degrees off its yaw (by the
    block's symmetry), and how far it is tilted."""
    d = p[:2] - txy
    c, s = math.cos(hole_yaw), math.sin(hole_yaw)
    turn = 0.0 if period is None else math.remainder(_yaw(R) - hole_yaw, period)
    return {"dx_mm": round(1000 * (c * d[0] + s * d[1]), 1),
            "dy_mm": round(1000 * (-s * d[0] + c * d[1]), 1),
            "dyaw_deg": round(math.degrees(turn), 1),
            "tilt_deg": round(math.degrees(math.acos(min(1.0, abs(float(R[2, 2]))))), 1)}


def _insert(ctx: SkillContext, obj: str, hole: str, speed: float) -> SkillGen:
    """Put a held block through a sorter's hole: turned to the hole's yaw (as
    far as the block's symmetry asks), lined up over it and let go DROP_GAP
    above the lid. A block that stays on the lid, misaligned, is taken up
    again where it lies and tried again (INSERT_TRIES in all): a local
    correction, like the cerebellum's after a missed reach."""
    fx, h = find_hole(ctx.scene.cfg, hole)
    txy, hole_yaw, lid_top = hole_pose(fx, h)
    og = {ctx.geom(obj)}
    # Going down to the lid and lifting off, the sorter is meant to be close.
    ignore = og | fixture_geoms(ctx.scene, fx.name)
    half_z = next(o.half_size[2] for o in ctx.scene.cfg.objects if o.name == obj)
    period = symmetry(ctx.scene, obj)
    goal_obj = np.array([txy[0], txy[1], lid_top - INSERT_DEPTH + half_z])
    for attempt in range(INSERT_TRIES):
        if attempt:
            note = getattr(ctx.motion, "event", None)
            if note is not None:
                note(ctx.arm.name, "insert_again", obj=obj, hole=hole, attempt=attempt)
            # (pick reports success too: only a failure ends the step here)
            if not (out := (yield from pick(ctx, obj, speed=speed, again=True))).ok:
                return out
        p_obj, R_obj = object_frame(ctx, obj)
        turn = None if period is None else math.remainder(hole_yaw - _yaw(R_obj), period)
        options = lambda: _place_poses(ctx, p_obj, goal_obj, turn,  # noqa: E731
                                       period or math.pi / 2, free=period is None,
                                       comfort=False)
        choice = next(options(), None)
        if choice is None:
            return Outcome(Result.FAIL_IK, f"cannot reach above {hole} lined up with it")
        if getattr(ctx.motion, "chain", False) and stuck_here(ctx, choice[2], choice[0],
                                                              choice[3].q, og):
            choice = next((c for c in options() if not stuck_here(ctx, c[2], c[0], c[3].q, og)),
                          choice)
        R, goal_tcp, above, ik_above = choice
        if (yield from settle_stuck(ctx, above, R, ik_above.q, og)):
            if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=og)):
                return out
            p_obj, R_obj = object_frame(ctx, obj)
            turn = None if period is None else math.remainder(hole_yaw - _yaw(R_obj), period)
            choice = _place_pose(ctx, p_obj, goal_obj, turn, period or math.pi / 2,
                                 free=period is None, comfort=False)
            if choice is None:
                return Outcome(Result.FAIL_IK, f"cannot reach above {hole} lined up with it")
            R, goal_tcp, above, ik_above = choice
        if out := (yield from move_to_pose(ctx, above, R, ik_above.q, speed=speed, ignore=og)):
            return out
        _progress(ctx, "at_work")
        if not ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_DROPPED, "lost the object in transit")
        yield from hold(ctx, INSERT_STEADY)
        # Aim from where the block hangs now, not where it was when the
        # step began.
        here = ctx.arm.tcp(ctx.data)[0]
        goal_tcp = here + (goal_obj - object_frame(ctx, obj)[0])
        goal_tcp[2] = max(goal_tcp[2], lid_top + LID_CLEAR + FINGER_BELOW)
        down = cartesian_path(ctx, here, goal_tcp, R, ctx.arm.q(ctx.data))
        if down is None:
            return Outcome(Result.FAIL_IK, "descent over the hole unreachable")
        if out := (yield from move_path(ctx, down[1:], speed=0.4 * speed, ignore=ignore)):
            return out
        yield from hold(ctx, INSERT_STEADY / 2)
        miss = goal_obj[:2] - object_frame(ctx, obj)[0][:2]
        if 0.0 < float(np.linalg.norm(miss)) - INSERT_TOL:
            here = ctx.arm.tcp(ctx.data)[0]
            nudge = cartesian_path(ctx, here, here + np.append(miss, 0.0), R, ctx.arm.q(ctx.data), n=3)
            if nudge is not None:
                if out := (yield from move_path(ctx, nudge[1:], speed=0.2 * speed, ignore=ignore)):
                    return out
                yield from hold(ctx, INSERT_STEADY / 2)
        p_now, R_now = object_frame(ctx, obj)
        off = _hole_offset(p_now, R_now, txy, hole_yaw, period)
        # Wide open: opening, the moving jaw swings out about its pivot and
        # can drag a cylinder up along the fixed jaw, wedged (dev seed 0).
        yield from set_gripper(ctx, GRIPPER_WIDE, OPEN_TIME)
        for _ in range(round(RELEASE_WAIT / ctx.motion.dt)):
            if not ctx.preds.holding(ctx.arm.name, obj):
                break
            yield
        _progress(ctx, "released")
        if out := (yield from _lift_clear(ctx, R, ignore, speed)):
            return out
        _progress(ctx, "lifted")
        yield from hold(ctx, INSERT_SETTLE)
        note = getattr(ctx.motion, "event", None)
        if note is not None:
            note(ctx.arm.name, "insert_drop", obj=obj, hole=hole, attempt=attempt,
                 went_in=bool(ctx.preds.in_slot(obj, hole)), **off)
        if ctx.preds.in_slot(obj, hole):
            ctx.motion.effect_done(ctx.arm.name)
            if getattr(ctx.motion, "chain", False):
                yield from _back_off(ctx, R, ignore, speed)
                return Outcome(Result.SUCCESS)
            if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=ignore)):
                return out
            return Outcome(Result.SUCCESS)
        if ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_PLACE, f"{obj} still in the gripper over {hole}")
    return Outcome(Result.FAIL_PLACE, f"{obj} did not go through {hole} "
                                      f"after {INSERT_TRIES} tries")


def _rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _place_pose(ctx: SkillContext, p_obj: np.ndarray, goal_obj: np.ndarray,
                align: float | None = None, period: float = math.pi / 2, free: bool = True,
                comfort: bool = True):
    """The first of _place_poses, or None."""
    return next(_place_poses(ctx, p_obj, goal_obj, align, period, free, comfort), None)


def _place_poses(ctx: SkillContext, p_obj: np.ndarray, goal_obj: np.ndarray,
                 align: float | None = None, period: float = math.pi / 2, free: bool = True,
                 comfort: bool = True):
    """Ways to put the object down, best first (a generator). Choose the object's final yaw. The target only fixes where the object
    centre goes, so the grasp may be rotated about vertical. Among yaws whose
    above pose, descent and post-release lift are all executable, take the
    one needing the least joint motion from the current pose (big wrist spins
    in transit make an off-centre grasp slip). Keeping the current world yaw
    instead can push the wrist roll past its limit. With `align` (the turn
    that lines the held object up with the one it is stacked on, or with a
    sorter's hole), that turn and its variants by `period` come first; with
    free=False only those (a block must fit its hole)."""
    q0 = ctx.arm.q(ctx.data)
    p_tcp, R_tcp = ctx.arm.tcp(ctx.data)
    R0 = top_down_frame(R_tcp[:, 0])
    delta = p_obj - p_tcp
    phis = ([(1, phi) for phi in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
            if free or align is None else [])
    if align is not None:
        n = max(1, round(2 * math.pi / period))
        phis = [(0, math.remainder(align + k * period, 2 * math.pi)) for k in range(n)] + phis
    for clearance in PLACE_CLEARANCES:
        options = []
        for rank, phi in phis:
            Rz = _rot_z(phi)
            R = Rz @ R0
            goal_tcp = goal_obj - Rz @ delta
            above = goal_tcp.copy()
            above[2] = max(CARRY_H, goal_tcp[2] + clearance)
            res = ctx.ik.solve(above, R, q0, max_iters=100)
            if res.ok:
                options.append((rank, float(np.abs(res.q - q0).max()), R, goal_tcp, above, res))
        last = getattr(ctx.motion, "last_step", None)
        alone = getattr(ctx.motion, "others_done", None)
        if (options and END_COMFORT and comfort and last is not None and last(ctx.arm.name)
                and alone is not None and alone(ctx.arm.name)):
            # END_COMFORT, the last arm at work: least way in and home together.
            options = [(rank, motion + float(np.abs(res.q - ctx.arm.home_q).max()), R, g, a, res)
                       for rank, motion, R, g, a, res in options]
        elif options and last is not None and last(ctx.arm.name):
            # Concurrent execution, the arm's last step before going home:
            # among the ways in that cost little more than the cheapest,
            # count the way home too, or a quick way in can leave a long wrist
            # turn for the end (people choose grips by how comfortably they
            # end). A much longer way in sweeps more of the shared space.
            least = min(o[1] for o in options)
            options = [(rank, motion + float(np.abs(res.q - ctx.arm.home_q).max())
                        if motion <= least + COMFORT_SLACK else 1e3 + motion, R, g, a, res)
                       for rank, motion, R, g, a, res in options]
        for _, _, R, goal_tcp, above, res in sorted(options, key=lambda o: (o[0], o[1])):
            down = cartesian_path(ctx, above, goal_tcp, R, res.q)
            if down is None:
                continue
            if not can_lift_clear(ctx, goal_tcp, R, down[-1]):
                continue
            if _runs_into_itself(ctx, down) or not _lift_free_of_itself(ctx, goal_tcp, R, down[-1]):
                # Going down or lifting off would run the wrist camera into
                # the arm's own shoulder or upper arm (taking over in the
                # air, the yaw needing least motion from the handover can be
                # such a one).
                continue
            yield R, goal_tcp, above, res


def hold_pose(ctx: SkillContext, taker: str, zone: str, delta: np.ndarray,
              closing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TCP position and orientation at which the giver (ctx.arm), holding an
    object with its centre at `delta` from the TCP and its jaws closing along
    `closing`, presents it centred over the zone at HANDOVER_HEIGHT with its
    free end pointing at the taker. Shared by hold_target() and the giver's
    grasp candidates, which predict the grip a grasp will give."""
    d = horizontal(np.append(pan_xy(ctx, taker) - pan_xy(ctx, ctx.arm.name), 0.0))
    # Rotate about vertical so the free end of the object points at the taker.
    Rz = _rot_z(math.atan2(d[1], d[0]) - math.atan2(delta[1], delta[0]))
    centre = np.array([*ctx.scene.zone(zone).center, HANDOVER_HEIGHT])
    return centre - Rz @ delta, top_down_frame(Rz @ closing)


def hold_target(ctx: SkillContext, taker: str, obj: str, zone: str):
    """hold_pose() for the giver's current grip on obj. Returns (TCP
    position, orientation, IK result), or None if the giver holds obj at its
    centre (no free end). Shared by give() and the taker's candidates."""
    p_obj, _ = object_frame(ctx, obj)
    p_tcp, R_tcp = ctx.arm.tcp(ctx.data)
    delta = p_obj - p_tcp
    if float(np.hypot(delta[0], delta[1])) < 0.015:
        return None
    hold_tcp, R = hold_pose(ctx, taker, zone, delta, R_tcp[:, 0])
    return hold_tcp, R, _ik(ctx, hold_tcp, R)


TURN_LIFT = 0.03   # lift an object this far off the table to turn it (m)
TURN_DROP = 0.002  # and let go this far above where it was picked up (m)


@dataclass(frozen=True)
class TurnStep:
    """One grasp of a turn: the centre grasp's jaw orientation, relative to
    the object as it lies at that point, and how far it is spun (rad)."""
    flip: bool
    yaw: float


# Half a turn at once when the wrist roll allows it; otherwise two quarter
# turns, letting go in between and taking the object again with the other
# jaw orientation. The roll spans about 320 degrees, so half a turn is out of
# reach when the grasp needs a roll near zero, and a quarter turn either way
# is out of reach only near the ends of its range: one of these always fits.
TURN_PLANS = ((TurnStep(False, math.pi),),
              (TurnStep(False, math.pi / 2), TurnStep(True, math.pi / 2)),
              (TurnStep(False, -math.pi / 2), TurnStep(True, -math.pi / 2)))


def plan_turn(ik, p_obj: np.ndarray, R_obj: np.ndarray, q0: np.ndarray, home_q: np.ndarray
              ) -> tuple[tuple[TurnStep, ...], list[np.ndarray], list[np.ndarray]] | None:
    """How to turn an object lying at (p_obj, R_obj) end for end: the steps,
    and the joint configurations of its pregrasps and grasps (to check for
    collisions) and of its turned poses. None when no plan is reachable."""
    for steps in TURN_PLANS:
        R_now, q, empty, held = R_obj, q0, [], []
        for st in steps:
            point, Rg = grasp_target(p_obj, R_now, GraspSpec(0.0, st.flip))
            planned = plan_pregrasp(ik, point, Rg, q, home_q)
            if planned is None:
                break
            grasp = ik.solve(point, Rg, planned[1].q, max_iters=120)
            if not grasp.ok:
                break
            turned = ik.solve(point + np.array([0.0, 0.0, TURN_LIFT]), _rot_z(st.yaw) @ Rg,
                              grasp.q, extra_seeds=(home_q,), max_iters=120)
            if not turned.ok:
                break
            empty += [planned[1].q, grasp.q]
            held.append(turned.q)
            R_now, q = _rot_z(st.yaw) @ R_now, turned.q
        else:
            return steps, empty, held
    return None


def turn(ctx: SkillContext, obj: str, steps: tuple[TurnStep, ...], speed: float = 1.0,
         seen: tuple[np.ndarray, np.ndarray] | None = None) -> SkillGen:
    """Turn an object lying on the table end for end (see plan_turn): for each
    step, grasp it at its centre, lift it a little, spin it with the wrist
    roll and put it back down where it was; then go home. Which end is which
    changes; the space the object takes up does not (up to how it settles),
    so a grasp pose that reaches one end before the turn reaches the other
    end after. The arm agent uses it inside a pick, when the end it must hold
    cannot be grasped where the object lies."""
    og = object_geoms(ctx.scene, obj) | supports(ctx.scene, obj)
    for i, st in enumerate(steps):
        # Aim the first grasp where the arm sees the object; later ones where
        # it was just put down.
        pose = seen if i == 0 and seen is not None else object_frame(ctx, obj)
        point, R = grasp_target(*pose, GraspSpec(0.0, st.flip))
        planned = plan_pregrasp(ctx.ik, point, R, ctx.arm.q(ctx.data), ctx.arm.home_q)
        if planned is None:
            return Outcome(Result.FAIL_IK, "pregrasp unreachable")
        pre_h, pre = planned
        # Check the turned pose before touching the object.
        R_turn = _rot_z(st.yaw) @ R
        turned = ctx.ik.solve(point + np.array([0.0, 0.0, TURN_LIFT]), R_turn, pre.q,
                              extra_seeds=(ctx.arm.home_q,), max_iters=120)
        if not turned.ok:
            return Outcome(Result.FAIL_IK, "the wrist cannot roll far enough over the object")
        start, q_start = _approach(ctx, point, R, pre_h, pre.q)
        yield from set_gripper(ctx, GRIPPER_OPEN, 0.1)
        if out := (yield from move_to_pose(ctx, start + [0.0, 0.0, pre_h], R, q_start,
                                           speed=speed)):
            return out
        if out := (yield from _descend(ctx, point, R, pre_h, q_start, og, speed)):
            return out
        yield from _close(ctx, lambda: ctx.preds.holding(ctx.arm.name, obj))
        if not ctx.preds.holding(ctx.arm.name, obj):
            yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
            yield from _vertical(ctx, R, pre_h, og, speed)
            return Outcome(Result.FAIL_GRASP_MISSED, "jaws closed without two-sided contact")
        if out := (yield from _vertical(ctx, R, TURN_LIFT, og, 0.5 * speed)):
            return out
        if out := (yield from move_to_q(ctx, turned.q, speed=0.5 * speed, ignore=og)):
            return out
        if not ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_DROPPED, "lost the object while turning it")
        if out := (yield from _vertical(ctx, R_turn, TURN_DROP - TURN_LIFT, og, 0.5 * speed)):
            return out
        yield from _open(ctx)
        if out := (yield from _lift_clear(ctx, R_turn, og, speed)):
            return out
        yield from hold(ctx, 0.3)
        if ctx.preds.holding(ctx.arm.name, obj):
            return Outcome(Result.FAIL_PLACE, "object still in the gripper")
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=og)):
        return out
    return Outcome(Result.SUCCESS)


def give(ctx: SkillContext, obj: str, zone: str, speed: float = 1.0) -> SkillGen:
    fsm = ctx.fsm
    assert fsm is not None, "give() needs a handover FSM"
    me = ctx.arm.name
    og = {ctx.geom(obj)}
    if not ctx.preds.holding(me, obj):
        return Outcome(Result.FAIL_DROPPED, f"not holding {obj}")
    d = horizontal(np.append(pan_xy(ctx, fsm.taker) - pan_xy(ctx, me), 0.0))
    target = hold_target(ctx, fsm.taker, obj, zone)
    if target is None:
        return Outcome(Result.FAIL_IK, "held at the centre: no free end for the taker")
    hold_tcp, R, ik_hold = target
    if not ik_hold.ok:
        return Outcome(Result.FAIL_IK, "handover hold pose unreachable")
    if out := (yield from move_to_pose(ctx, hold_tcp, R, ik_hold.q, speed=speed, ignore=og)):
        return out
    fsm.giver_arrived = True   # concurrent execution: the taker may close in now
    # A big wrist turn on the way can make an off-centre grasp slip in the
    # jaws, leaving the free end pointing past the taker: turn it back, slowly.
    # Judge only once the object stops swinging (the taker waits for that
    # anyway), or the turn chases a swing that would have died out. A drop
    # is only watched for from giver_at_hold on, so do not wait after one.
    yield from wait_until(ctx, lambda: ctx.preds.stable(obj) or not ctx.preds.holding(me, obj),
                          timeout=2.0)
    end = horizontal(object_frame(ctx, obj)[0] - ctx.arm.tcp(ctx.data)[0])
    if ctx.preds.holding(me, obj) and float(end @ d) < math.cos(HOLD_YAW_TOL):
        target = hold_target(ctx, fsm.taker, obj, zone)
        if target is not None and target[2].ok:
            hold_tcp, R, ik_hold = target
            if out := (yield from move_to_pose(ctx, hold_tcp, R, ik_hold.q, speed=0.3 * speed,
                                               ignore=og)):
                return out
    fsm.giver_at_hold = True
    _progress(ctx, "at_work")
    if not (yield from wait_until(ctx, fsm.release_allowed, timeout=25.0)):
        return Outcome(Result.TIMEOUT, "taker never confirmed its grasp")
    # Releasing is only reachable through the FSM gate above.
    yield from _open(ctx)
    _progress(ctx, "released")
    if not (yield from wait_until(ctx, lambda: fsm.phase >= Phase.GIVER_RELEASED, timeout=2.0)):
        return Outcome(Result.TIMEOUT, "object still held by the giver after opening")
    # The hold pose is near the top of the giver's reach, and how far below
    # the TCP the object hangs varies from grasp to grasp; lift as high as
    # reach allows rather than by a fixed amount.
    if out := (yield from _lift_clear(ctx, R, og, 0.5 * speed, GIVE_LIFTS)):
        return out
    # Back off towards our own side so the taker can pull the object out
    # without passing under our fingers.
    p = ctx.arm.tcp(ctx.data)[0]
    back = cartesian_path(ctx, p, p - GIVER_BACKOFF * d, R, ctx.arm.q(ctx.data))
    if back is not None:
        if out := (yield from move_path(ctx, back[1:], speed=0.5 * speed, ignore=og)):
            return out
    # Done once clear of the handover point; going home is a separate plan
    # step so it can overlap with the taker's next step.
    fsm.giver_clear = True
    fsm.giver_done = True
    return Outcome(Result.SUCCESS)


def take(ctx: SkillContext, obj: str, zone: str, flip: bool = False, speed: float = 1.0) -> SkillGen:
    fsm = ctx.fsm
    assert fsm is not None, "take() needs a handover FSM"
    me = ctx.arm.name
    og = {ctx.geom(obj)}
    d = horizontal(np.append(pan_xy(ctx, me) - pan_xy(ctx, fsm.giver), 0.0))  # giver → taker
    sign = -1.0 if flip else 1.0
    centre = np.array(ctx.scene.zone(zone).center)
    standby = np.array([*(centre + STANDBY_OUT * d[:2]), STANDBY_H])
    R_standby = top_down_frame(sign * camera_side_closing(d))
    ik_sb = _ik(ctx, standby, R_standby)
    if not ik_sb.ok:
        return Outcome(Result.FAIL_IK, "standby pose unreachable")
    yield from set_gripper(ctx, GRIPPER_OPEN, 0.1)
    if out := (yield from move_to_pose(ctx, standby, R_standby, ik_sb.q, speed=speed)):
        return out
    _progress(ctx, "standby")
    chain = getattr(ctx.motion, "chain", False)
    # Concurrent execution closes in as soon as the giver has reached its
    # hold pose, while the object settles, and takes hold once it has (like
    # a hand reaching for an object already on its way to it).
    ready = ((lambda: fsm.giver_arrived or fsm.phase >= Phase.GIVER_STABLE) if chain
             else (lambda: fsm.phase >= Phase.GIVER_STABLE))
    if not (yield from wait_until(ctx, ready, timeout=25.0)):
        return Outcome(Result.TIMEOUT, "giver never became stable")

    def grasp_point():
        p_obj, R_obj = object_frame(ctx, obj)
        u3 = R_obj[:, 0] if float(R_obj[:, 0] @ d) >= 0 else -R_obj[:, 0]  # long axis towards me
        # Follow the full 3D axis: a bar held at one end sags a little, so its
        # free end sits lower than the centre.
        point = p_obj + TAKE_OFFSET * u3
        point[2] += GRASP_Z_OFFSET
        return point, top_down_frame(sign * camera_side_closing(horizontal(u3)))

    point, R = grasp_point()
    pre = _ik(ctx, point + [0.0, 0.0, 0.04], R)
    if not pre.ok:
        return Outcome(Result.FAIL_IK, "take pregrasp unreachable")
    start, q_start = _approach(ctx, point, R, 0.04, pre.q)
    if out := (yield from move_to_pose(ctx, start + [0.0, 0.0, 0.04], R, q_start, speed=speed,
                                       ignore=og)):
        return out
    if chain:
        if not (yield from wait_until(ctx, lambda: fsm.phase >= Phase.GIVER_STABLE, timeout=25.0)):
            return Outcome(Result.TIMEOUT, "giver never became stable")
        moved, R_now = grasp_point()
        if float(np.linalg.norm(moved - point)) > TAKE_RETARGET or \
                float(np.abs(R_now - R).max()) > 0.05:
            # It settled somewhere else: come in again above where it is now.
            point, R = moved, R_now
            pre = _ik(ctx, point + [0.0, 0.0, 0.04], R)
            if not pre.ok:
                return Outcome(Result.FAIL_IK, "take pregrasp unreachable")
            start, q_start = _approach(ctx, point, R, 0.04, pre.q)
            if out := (yield from move_to_pose(ctx, start + [0.0, 0.0, 0.04], R, q_start,
                                               speed=speed, ignore=og)):
                return out
    if out := (yield from _descend(ctx, point, R, 0.04, q_start, og, speed)):
        return out
    confirmed = yield from _close(ctx, lambda: ctx.preds.holding(me, obj))
    # A momentary two-sided touch is not a grasp: the giver lets go as soon
    # as this is confirmed, so require the contact to persist (_close has
    # already, with TOUCH_GRIP).
    if not confirmed and not (yield from wait_stable(ctx, lambda: ctx.preds.holding(me, obj),
                                                     GRASP_CONFIRM, 0.6)):
        fsm.taker_missed(ctx.now())
        yield from set_gripper(ctx, GRIPPER_OPEN, OPEN_TIME)
        yield from _vertical(ctx, R, 0.04, og, speed)
        return Outcome(Result.FAIL_GRASP_MISSED, "taker jaws closed without a stable two-sided grasp")
    fsm.taker_closed = True
    _progress(ctx, "grasped")
    if not (yield from wait_until(ctx, lambda: fsm.phase >= Phase.GIVER_RELEASED, timeout=5.0)):
        return Outcome(Result.TIMEOUT, "giver did not release")
    # Concurrent execution pulls the object out while the giver lifts
    # (their motions are checked against each other in time); otherwise wait
    # for the giver to be clear first.
    if not chain and not (yield from wait_until(ctx, lambda: fsm.giver_clear, timeout=4.0)):
        return Outcome(Result.TIMEOUT, "giver did not clear the handover point")
    # Get the object clear: rise to carry height and pull it out along its
    # axis, away from the giver. Rising first suits an obstacle below; pulling
    # first suits a giver still hovering above, so try both orders.
    def rise(wait: float):
        p = ctx.arm.tcp(ctx.data)[0]
        if p[2] >= CARRY_H:
            return None
        path = cartesian_path(ctx, p, np.array([p[0], p[1], CARRY_H]), R, ctx.arm.q(ctx.data))
        if path is None:
            return Outcome(Result.FAIL_IK, "rise to carry height unreachable")
        return (yield from move_path(ctx, path[1:], speed=0.5 * speed, ignore=og, wait_timeout=wait))

    def pull(wait: float):
        p = ctx.arm.tcp(ctx.data)[0]
        path = cartesian_path(ctx, p, p + PULL_OUT * d, R, ctx.arm.q(ctx.data))
        if path is None:
            return Outcome(Result.FAIL_IK, "pull-out move unreachable")
        return (yield from move_path(ctx, path[1:], speed=0.5 * speed, ignore=og, wait_timeout=wait))

    if chain:
        # Pull first, away from the giver lifting above, then rise.
        out = yield from pull(1.0)
        if out is None:
            out = yield from rise(6.0)
        elif out.result == Result.FAIL_COLLISION_PRED:
            out = (yield from rise(6.0)) or (yield from pull(6.0))
    else:
        out = yield from rise(1.0)
        if out is None:
            out = yield from pull(6.0)
        elif out.result == Result.FAIL_COLLISION_PRED:
            out = (yield from pull(6.0)) or (yield from rise(6.0))
    if out:
        return out
    if not ctx.preds.holding(me, obj):
        return Outcome(Result.FAIL_DROPPED, "lost the object after the handover")
    # Carry pose: placing from the ready posture keeps later moves short.
    # Concurrent execution ends here instead: the next step (pass it on, put
    # it down) starts from where the object was taken.
    if not getattr(ctx.motion, "chain", False):
        if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=og)):
            return out
    fsm.taker_done = True
    return Outcome(Result.SUCCESS)


def home(ctx: SkillContext, speed: float = 1.0) -> SkillGen:
    held = {ctx.geom(o) for o in ctx.scene.object_names() if ctx.preds.holding(ctx.arm.name, o)}
    if not held:
        # Ready state: jaws at the standard opening (a wide-open moving jaw
        # sticks out ~9 cm and gets in other arms' way).
        ctx.arm.set_targets(ctx.data, grip=GRIPPER_OPEN)
    if out := (yield from move_to_q(ctx, ctx.arm.home_q, speed=speed, ignore=held)):
        return out
    return Outcome(Result.SUCCESS)


def wait(ctx: SkillContext, seconds: float = 1.0) -> SkillGen:
    yield from hold(ctx, seconds)
    return Outcome(Result.SUCCESS)


REGISTRY = {"pick": pick, "place": place, "give": give, "take": take, "home": home, "wait": wait}
