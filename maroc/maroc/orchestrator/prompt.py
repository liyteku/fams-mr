"""Prompts for the L3 orchestrator: world description, skills, output format."""

from __future__ import annotations

import json
import math

from maroc.orchestrator.checks import World
from maroc.orchestrator.plan import ARM_SKILLS, cell_skills, has_plates
from maroc.skills.library import can_insert

# The prompt depends on the cell: the hard tasks' skills, predicates and
# scene notes appear only in cells that have what they are for, and who can
# hold a bottle still is worked out by code (abilities.py); a cell whose
# arms ride rails (the open table) is described with its rails and regions;
# a cell with a Duplo baseplate gets the rules of pressing bricks onto its
# studs ("at"), the bricks' predicates and the plate's studs, with the plate
# called by its name. In a cell where code orders a draft's steps (three or
# more arms), a draft that fails in every order the code finds is told the
# errors (the goal, the dry run) of an order that keeps every 'after' link
# the draft wrote. planner.BACK_TO_FURTHEST (off by default) sets aside a
# repair that goes back to an earlier check than the furthest draft so far.
PROMPT_VERSION = "l3-v22"

SYSTEM_PROMPT = """You are the task planner for a robot cell of small SO-101 arms (5 joints + \
a gripper, about 30 cm of reach). You turn a user's instruction into a plan that the arms \
then execute. You do not move the arms yourself: code turns each step of your plan into \
motions, checks every motion for collisions, and judges success from the physics.

The world description lists the arms, what each one can reach, the objects, the fixtures \
and the shared zones. Plan only with names that appear there.

What steps can do

Single-arm steps (type "skill", give "arm" and "skill"):
- pick (obj): grasp obj from above and lift it. Needs: the arm can reach obj, its gripper \
is empty, nobody else holds obj, nothing rests on obj.
- place (obj, target): put a held object on a fixture, on top of another object (stacking: \
it goes wherever that object is by then), or down on the table inside a zone (target is a \
fixture, object or zone name). The arm returns home afterwards. Needs: the arm holds obj \
and can reach target. A fixture or an object takes one object on top, and not one someone \
is holding. A zone whose table area is occupied by a fixture cannot take objects.
- home: return to the ready pose.
- wait: pause for a moment.

Two-arm step (type "handover", give "giver", "taker", "obj", "zone"):
- The giver presents obj in the air above the zone, the taker grasps its free end, and the \
giver lets go once the taker's grasp is confirmed. Needs: the giver holds obj, the taker's \
gripper is empty, both can reach the zone. Afterwards the taker holds obj and is at home; \
the giver is still above the zone, so give the giver a home step after the handover.

Rules
- An arm can only pick from and place at places it can reach. To get an object from one \
arm's area to another's, either hand it over in the air over a shared zone, or place it \
in a shared zone for the other arm to pick up. An arm that can reach both where an object \
is and where it must go carries it there itself: passing it on only costs time.
- Steps that use the same arm must be ordered: one of them lists the other in "after". \
Steps of different arms run at the same time unless "after" orders them; when they involve \
the same object (one moves it, the other moves it too or puts something on it), they must be \
ordered as well.
- Order only what has to wait: every "after" can keep an arm idle. Where several arms can \
work at once, let them; a plan is better the sooner everything is done.
- Zones are locked by whichever step uses them, so the code serialises access for you.
- The goal lists only what must hold once everything is done, not facts that are true only \
along the way (such as an arm holding the object before it puts it down), and must include \
at_pose(<arm>,home) for every arm.

Predicates (for goal, pre and post): holding(arm,obj), gripper_empty(arm), \
on(obj,fixture or object), in_zone(obj,zone), stable(obj), reachable(arm,thing), \
at_pose(arm,home), zone_free(zone).

Reply with a single JSON object and nothing else."""

FORMAT_GUIDE = """Output format: one JSON object with
- "reasoning": a few sentences on who can reach what and how the object gets where it must go
- "goal": list of predicates
- "steps": list of steps. Every step has all of these fields (null when not used):
  "id" (short unique string), "type" ("skill" or "handover"), "arm", "skill" (one of \
{skills}), "obj", "target", "giver", "taker", "zone", "after" (ids of steps that must finish \
first), "pre" (predicates that must already hold before the step starts, not what the step \
itself achieves; may be empty), "post" (predicates the step should achieve; may be empty).

Example for a different cell (arms L and R, a cup only L can reach, a tray only R can reach, \
shared zone M):
{example}"""

_EXAMPLE = {
    "reasoning": "Only L reaches the cup and only R reaches the tray; both reach zone M, so L "
                 "hands the cup to R over M, then R puts it on the tray. L goes home after "
                 "the handover.",
    "goal": ["on(cup,tray)", "gripper_empty(R)", "at_pose(L,home)", "at_pose(R,home)"],
    "steps": [
        {"id": "s1", "type": "skill", "arm": "L", "skill": "pick", "obj": "cup", "target": None,
         "giver": None, "taker": None, "zone": None, "after": [],
         "pre": ["reachable(L,cup)", "gripper_empty(L)"], "post": ["holding(L,cup)"]},
        {"id": "s2", "type": "handover", "arm": None, "skill": None, "obj": "cup", "target": None,
         "giver": "L", "taker": "R", "zone": "M", "after": ["s1"],
         "pre": ["holding(L,cup)"], "post": ["holding(R,cup)"]},
        {"id": "s3", "type": "skill", "arm": "R", "skill": "place", "obj": "cup",
         "target": "tray", "giver": None, "taker": None, "zone": None, "after": ["s2"],
         "pre": ["holding(R,cup)"], "post": ["on(cup,tray)"]},
        {"id": "s4", "type": "skill", "arm": "L", "skill": "home", "obj": None, "target": None,
         "giver": None, "taker": None, "zone": None, "after": ["s2"], "pre": [], "post": []},
    ],
}


# Hard tasks: what a cell with these things may also do.
HOLE_TEXT = ("- place may also put a block through a hole in a sorter's lid: target is the "
             "hole's name, and only a block of the hole's shape fits it. A block placed on the "
             "sorter itself stays on its lid, where another arm can pick it up.")
EXTRA_SKILL_TEXT = {
    "hold": "- hold (obj): grip obj where it stands and keep holding it there, steady, for another "
            "arm to work on; it is not lifted, and the arm stays until a release step. Needs: the "
            "arm can reach obj and its gripper is empty.",
    "twist": "- twist (obj): unscrew a cap (obj) from the bottle it is screwed onto, a stroke at a "
             "time, then lift it off, holding it. Needs: another arm holds the bottle (a hold step "
             "before this one, not yet released), this arm's gripper is empty and it can reach the "
             "cap. Put the cap down with a place step afterwards.",
    "release": "- release (obj): let go of an object this arm holds where it stands, and return "
               "home.",
    "sort": "- sort (target: the bins this arm fills, comma-separated, e.g. \"red_bin,blue_bin\"): "
            "stand by the conveyor belt and, as cubes come along it, catch each cube whose colour "
            "is that of one of these bins and put it in that bin (a bin is named after the colour "
            "it takes). It lasts until no more cubes of those colours can reach the arm. An arm "
            "runs at most one sort step; the sort steps of different arms run at the same time and "
            "share the cubes among themselves as they come.",
    "carry": "- carry (obj, target): carry an object that has two handles together with another arm "
             "onto a fixture: each of the two arms has its own carry step for the same object and "
             "target, and the two must run at the same time (neither lists the other in "
             "\"after\"). Each grips the handle on its side; they lift the object, carry it and set "
             "it down together, and whatever rests on it rides along. Needs: both grippers empty, "
             "and both arms can reach the object and the target.",
}


def _has_holes(scene) -> bool:
    return any(f.holes for f in scene.cfg.fixtures)


# Duplo bricks on a baseplate. The example's plate is 8 x 8
# studs, not the size of any plate in our cells.
BRICK_TEXT = (
    "- place may also press a Duplo brick onto the studs of a baseplate, where it snaps on and "
    "holds. Give such a step \"at\": [i, j, k, r] and the baseplate as its target, also for a "
    "brick that goes on top of other bricks on the plate. The plate's studs are numbered from "
    "its front-left stud, [0, 0]: i counts them along x (to the right), j along y (to the "
    "back), and [i, j] is the plate's stud under the brick's own front-left stud. k is the "
    "layer: 0 is on the plate itself, 1 on bricks of layer 0, and so on. r = 0 lays the "
    "brick's long side along x, r = 1 along y. So a brick n studs long and m wide at "
    "[i, j, k, 0] covers the studs i to i+n-1 and j to j+m-1 of its layer (at [i, j, k, 1]: "
    "i to i+m-1 and j to j+n-1). On a plate N studs across, a brick that takes n studs along "
    "x stands at the plate's left edge at i = 0, at its right edge at i = N-n, and in its "
    "middle at i = (N-n)/2; the same goes for j, from the front edge to the back. For example, "
    "on an 8 x 8 plate a 2x2 brick in the middle is at [3, 3, 0, 0]; a 2x4 brick centred on "
    "top of it is at [2, 3, 1, 0] with its long side along x, or at [3, 2, 1, 1] along y. In "
    "layer 0 a brick must stand within the plate's studs. Two bricks of one layer cannot share "
    "a stud, but they may stand side by side. A brick of layer 1 or higher rests on the bricks "
    "under it in the layer below (it may overhang them, or lie across two of them), so its "
    "place step must come after theirs. Each brick is pressed on by one place step, where it "
    "ends up: a brick across two others is a single place step onto the plate, one layer above "
    "them. A brick put on another brick (that brick as the target, \"at\" null) is lined up "
    "with it and centred on it. \"at\" is null for every other step.")
BRICK_PLATE_TEXT = (
    " Here the baseplate is {plates}. A brick's place step onto it has \"target\": \"{plate}\" "
    "(also for a brick on top of other bricks), its \"at\", and as its post "
    "at_studs(<the brick>,{plate},i_j_k_r) with the same four numbers as its \"at\".")
BRICK_PREDICATES = "at_studs(brick,baseplate,i_j_k_r), connected(thing,thing)"
BRICK_PREDICATE_TEXT = (
    " For bricks on studs: at_studs(b,p,i_j_k_r) holds when brick b is snapped on at "
    "[i, j, k, r] of the studs of baseplate p (the four numbers joined by _, e.g. "
    "at_studs(<brick>,{plate},2_3_1_0) for the 2x4 brick of the example above); connected(a,b) "
    "when a and b are snapped together (a brick on the plate itself and the plate, or a brick "
    "and a brick right under it). Write these for bricks rather than on(a,b), which holds only "
    "when a's middle is over b's top.")


def _plates(scene) -> list[str]:
    return sorted(f.name for f in scene.cfg.fixtures if getattr(f, "studs", (0, 0)) != (0, 0))


# The open table: arms on rails, regions of the table.
RAIL_TEXT = ("- The arms ride on rails along x: each moves along its rail by itself to where "
             "it can do its next step (you only choose which arm does what). Arms on the same "
             "rail never pass each other and keep at least {gap:.0f} cm apart, so two arms of one "
             "rail cannot work at the same spot at the same time: give each its own stretch of "
             "the table where you can.")
REGION_TEXT = ("- Regions are areas of the table, not fixtures: an object put in a region is set "
               "down wherever there is room in it, several objects fit in one, and no step locks "
               "it. To pass an object between an arm of one rail and an arm of the other, set it "
               "down in a region both reach (the center row) for the other to pick up; an air "
               "handover only works for objects at least {long:.0f} cm long.")


def system_prompt(world: World | None = None) -> str:
    """SYSTEM_PROMPT, with the skills and predicates of what is in the cell
    (cell_skills, holes); a cell with none of those gets SYSTEM_PROMPT."""
    if world is None:
        return SYSTEM_PROMPT
    scene = world.scene
    skills = cell_skills(scene)
    holes = _has_holes(scene)
    plates = has_plates(scene)
    if skills == ARM_SKILLS and not holes and not plates:
        return _with_rails(SYSTEM_PROMPT, scene)
    names = _plates(scene)
    bricks = (BRICK_TEXT + BRICK_PLATE_TEXT.format(plates=" or ".join(names), plate=names[0])
              if plates else "")
    extra = ([HOLE_TEXT] if holes else []) + ([bricks] if plates else []) + \
        [EXTRA_SKILL_TEXT[k] for k in skills if k in EXTRA_SKILL_TEXT]
    text = SYSTEM_PROMPT.replace("- wait: pause for a moment.\n",
                                 "- wait: pause for a moment.\n" + "\n".join(extra) + "\n")
    text = _with_rails(text, scene)
    preds = (["in_slot(obj,hole)"] if holes else []) + \
        (["apart(cap,bottle)", "upright(obj)"] if scene.cfg.threads else []) + \
        ([BRICK_PREDICATES] if plates else [])
    if preds:
        text = text.replace("at_pose(arm,home), zone_free(zone).",
                            "at_pose(arm,home), zone_free(zone), " + ", ".join(preds) + "."
                            + (BRICK_PREDICATE_TEXT.format(plate=names[0]) if plates else ""))
    return text


def _with_rails(text: str, scene) -> str:
    """The rules for arms on rails and the table's regions, in a cell that has
    them; any other cell's prompt as it was."""
    from maroc.orchestrator.checks import HANDOVER_MIN_HALF
    extra = []
    if scene.cfg.rails:
        extra.append(RAIL_TEXT.format(gap=100 * min(r.gap for r in scene.cfg.rails)))
    if any(z.area for z in scene.cfg.zones):
        extra.append(REGION_TEXT.format(long=200 * HANDOVER_MIN_HALF))
    if not extra:
        return text
    anchor = "- Zones are locked by whichever step uses them"
    return text.replace(anchor, "\n".join(extra) + "\n" + anchor)


def _compact(plan: dict) -> str:
    """One step per line: readable, and about half the tokens of indent=1."""
    head = {k: v for k, v in plan.items() if k != "steps"}
    body = ",\n  ".join(json.dumps(s, ensure_ascii=False) for s in plan["steps"])
    return json.dumps(head, ensure_ascii=False)[:-1] + ', "steps": [\n  ' + body + "\n]}"


REASONING_FIELD = ('"reasoning": a few sentences on who can reach what and how the object gets '
                   'where it must go')
REASONING_BRICKS = ('"reasoning": first, for each brick that goes onto a baseplate, the studs it '
                    'will cover (i from-to, j from-to) and its layer, worked out from the plate\'s '
                    'size and the brick\'s; then a few sentences on who can reach what and how '
                    'each object gets where it must go')
AT_FIELD = ('"post" (predicates the step should achieve; may be empty), "at" (a place of a '
            'brick onto a baseplate\'s studs: [i, j, k, r]; null for every other step).')


def format_guide(world: World | None = None) -> str:
    skills = cell_skills(world.scene) if world is not None else ARM_SKILLS
    if world is None or not has_plates(world.scene):
        return FORMAT_GUIDE.format(skills=", ".join(skills), example=_compact(_EXAMPLE))
    # A cell with a baseplate: every step also has "at" (null in the example),
    # and the reasoning first works out each brick's studs.
    example = {**_EXAMPLE, "steps": [{**st, "at": None} for st in _EXAMPLE["steps"]]}
    text = FORMAT_GUIDE.format(skills=", ".join(skills), example=_compact(example))
    text = text.replace('"post" (predicates the step should achieve; may be empty).', AT_FIELD)
    return text.replace(REASONING_FIELD, REASONING_BRICKS)


def _xy(v) -> str:
    """'(x, y)' in metres, without a '-0.00'."""
    return "(" + ", ".join(f"{round(float(c), 2) + 0.0:.2f}" for c in v[:2]) + ")"


def _ring(reach_map, z: float) -> str:
    r = reach_map.ring(z)
    return "none" if r is None else f"{r[0] * 100:.0f}-{r[1] * 100:.0f} cm"


_AXES = {0: "+x", 90: "+y", 180: "-x", -180: "-x", -90: "-y"}


def _facing(yaw: float) -> str:
    deg = round(math.degrees(yaw))
    deg = (deg + 180) % 360 - 180
    return _AXES.get(deg, f"{deg} degrees from +x")


def describe_world(world: World) -> str:
    """Text description of the current scene for the planner."""
    scene, preds, reach = world.scene, world.preds, world.reach
    arms = list(scene.arms)
    zones = {z.name: z for z in scene.cfg.zones}

    def who_reaches(thing: str) -> str:
        # Only who can. Every way tried of also saying who cannot ("A only,
        # not by B", "A, not by B"), and the other first-draft hints of
        # l3-v6, made qwen3.5:4b copy the example's air handover into relays
        #; l3-v9 keeps the l3-v4 first draft and relies on
        # the rejection messages instead.
        names = [a for a in arms if preds.reachable(a, thing)]
        return ", ".join(names) if names else "no arm"

    bricks = _Bricks.of(scene) if has_plates(scene) else None
    facing = {a: _facing(scene.arms[a].mount.yaw) for a in arms}
    # Arms in a row along the near edge (the original cell) keep the original
    # wording; otherwise there is no "away from the bases".
    away = ("y away from the arm bases" if set(facing.values()) == {"+y"}
            else "y towards the back of the table")
    lines = [f"Coordinates are metres: x to the right, {away}, the table top is z=0.", "",
             "Arms:"]
    for a in arms:
        rm = reach[a]
        held = [o for o in scene.object_names() if preds.holding(a, o)]
        state = f"holding {', '.join(held)}" if held else "gripper empty"
        if preds.at_pose(a, "home"):
            home = "at home"
        else:
            # An arm left hovering (e.g. after a failed handover) can block the
            # other arm; say where it is so the plan can move it first.
            tcp = scene.arms[a].tcp(scene.data)[0]
            zone = next((z for z in zones if zones[z].contains(tcp)), None)
            home = (f"not at home: its gripper is at {_xy(tcp)}, {tcp[2] * 100:.0f} cm above "
                    f"the table{f', over {_zone_word(zones[zone])} {zone}' if zone else ''}")
        # With three or more arms, also say from each arm's side what it can
        # reach: qwen3.5:4b read the per-object lists below as "A reaches
        # everything" and gave one arm the whole job. Two-arm cells keep the
        # wording the earlier prompts were tuned on.
        can = ""
        if len(arms) >= 3:
            things = [x for x in [*scene.object_names(), *scene.fixture_names()]
                      if preds.reachable(a, x) and not _waiting(scene, preds, x)]
            things += [f"{_zone_word(zones[z])} {z}" for z in zones if preds.reachable(a, z)]
            can = f"; it can reach {', '.join(things) if things else 'nothing'}"
            if scene.arms[a].rail is not None:
                can = can.replace("; it can reach", "; it can reach (from somewhere on its rail)")
        arm = scene.arms[a]
        if arm.rail is not None:
            # where the base is on its rail, and how far it goes.
            rail = scene.cfg.rail(arm.rail)
            x_now = arm.mount.pos[0] + arm.slide(scene.data)
            lo, hi = (arm.mount.pos[0] + v for v in (rm.slide or (0.0, 0.0)))
            where = (f"on the {rail.name} rail (y = {rail.y:.2f}), its base now at x = "
                     f"{x_now:.2f} and free to move along the rail from x = {lo:.2f} to "
                     f"{hi:.2f}")
        else:
            where = f"base at {_xy(rm.base_xy)}"
        lines.append(f"- {a}: {where}, facing {facing[a]}; reach "
                     f"from its base {_ring(rm, 0.012)} on the table{can}; {state}; {home}.")
    belt = scene.cfg.belt
    spawns = {sp.obj: sp for sp in belt.spawns} if belt is not None else {}
    lines += ["", "Movable objects:"]
    for o in scene.cfg.objects:
        p = preds.obj_pos(o.name)
        if o.name in spawns and p[2] < 0.0:
            # Still under the table: it comes along the belt later.
            lines.append(f"- {o.name}: {o.label or 'box'}; not on the table yet: it comes onto the "
                         f"belt at its start (x = {belt.x_start:.2f}) at t = {spawns[o.name].t:.0f} s "
                         f"and moves along it at {belt.speed * 100:.1f} cm/s.")
            continue
        size = " x ".join(f"{2 * h * 100:.1f}" for h in o.half_size)
        status = []
        holders = [a for a in arms if preds.holding(a, o.name)]
        if holders:
            status.append(f"held by {holders[0]}")
        zone = next((z for z in zones if zones[z].contains(p)), None)
        if zone:
            status.append(f"{_inside(zones[zone])} {zone}")
        rests = [x for x in [*scene.fixture_names(), *scene.object_names()]
                 if x != o.name and preds.on(o.name, x)]
        label = o.label or 'box'
        if bricks is not None and o.name in bricks.things:
            # how long and wide a brick is, in studs, and
            # where on a plate's studs it is snapped on.
            n, m = bricks.things[o.name].studs
            label += f" ({n} studs long, {m} wide)" if n != m else ""
            if o.name in bricks.spots:
                plate, at = bricks.spots[o.name]
                rests = []
                status.append(f"snapped onto {plate}'s studs at {list(at)}")
            elif bricks.snapped.get(o.name):
                rests = []
                status.append(f"snapped onto {', '.join(sorted(bricks.snapped[o.name]))}")
        if rests:
            status.append(f"on {rests[0]}")
        lines.append(f"- {o.name}: {label}, {size} cm, at {_xy(p)}"
                     f"{'; ' + '; '.join(status) if status else ''}; reachable by {who_reaches(o.name)}.")
    if scene.cfg.threads:
        from maroc.orchestrator.abilities import holders
        can_hold = holders(world)
    for th in scene.cfg.threads:
        lines.append(f"- {th.cap} is screwed onto {th.bottle} ({th.turns:g} turns to come off); "
                     f"{th.bottle} turns with the cap unless another arm holds it.")
        if th.bottle in can_hold:
            who = can_hold[th.bottle]
            lines.append(f"- {th.bottle} can be held still (by its handle) while the other arm "
                         f"unscrews {th.cap} by: {', '.join(who) if who else 'no arm'}.")
    lines += ["", "Fixtures (static):"]
    for f in scene.cfg.fixtures:
        zone = next((z for z in zones if zones[z].contains(f.pos[:2])), None)
        where = f", {_inside(zones[zone])} {zone}" if zone else ""
        if belt is not None and f.name == belt.name:
            # Each arm reaches the stretch in front of it (where sort catches).
            parts = []
            for a in arms:
                lo, hi = _stretch(world, a)
                if lo is not None:
                    parts.append(f"{a} from x = {lo:.2f} to {hi:.2f}")
            lines.append(f"- {f.name}: {f.label or f.kind}, from x = {belt.x_start:.2f} to "
                         f"{belt.x_end:.2f} at y = {belt.y:.2f}; each arm reaches the stretch in "
                         f"front of it: {'; '.join(parts)}.")
            continue
        lines.append(f"- {f.name}: {f.label or f.kind}, at {_xy(f.pos)}{where}; "
                     f"reachable by {who_reaches(f.name)}.")
        if bricks is not None and f.name in bricks.things:
            lines.append(_plate_line(world, f, bricks))
        for h in f.holes:
            xy = (f.pos[0] + h.center[0], f.pos[1] + h.center[1])
            can = [a for a in arms if can_insert(reach[a], xy)]
            lines.append(f"  - hole {h.name}: {h.label or h.shape}, at {_xy(xy)}; a block can be "
                         f"put through it by {', '.join(can) if can else 'no arm'}.")
    regions = [z for z in scene.cfg.zones if z.area]
    if regions:
        # The open table: its regions, and any other zones.
        lines += ["", "Regions of the table (areas, not fixtures; several objects fit in each):"]
        for z in regions:
            things = [x for x in [*scene.object_names(), *scene.fixture_names()]
                      if z.contains(preds.obj_pos(x)[:2] if x in scene.object_names()
                                    else next(f.pos[:2] for f in scene.cfg.fixtures
                                              if f.name == x))]
            lying = f"; in it now: {', '.join(things)}" if things else "; empty"
            lines.append(f"- {z.name}: {2 * z.half_size[0] * 100:.0f} x "
                         f"{2 * z.half_size[1] * 100:.0f} cm centred at {_xy(z.center)}; "
                         f"reachable by {who_reaches(z.name)}{lying}.")
        if len(regions) == len(scene.cfg.zones):
            return "\n".join(lines)
    lines += ["", "Shared zones:"]
    for z in scene.cfg.zones:
        if z.area:
            continue
        occupied = [f.name for f in scene.cfg.fixtures if z.contains(f.pos[:2])]
        occ = f"; table area occupied by {', '.join(occupied)}" if occupied else ""
        many = "; a bin: it takes several objects" if z.many else ""
        lines.append(f"- {z.name}: {2 * z.half_size[0] * 100:.0f} x {2 * z.half_size[1] * 100:.0f} cm "
                     f"centred at {_xy(z.center)}; reachable by "
                     f"{who_reaches(z.name)}{occ}{many}.")
    return "\n".join(lines)


class _Bricks:
    """A cell's bricks for its description: their studs,
    where on a plate's studs each snapped one is, what the others are
    snapped onto."""

    def __init__(self, things, spots, snapped):
        self.things, self.spots, self.snapped = things, spots, snapped

    @staticmethod
    def of(scene) -> _Bricks:
        from maroc.sim.bricks import latched_pairs, plate_spot, studded

        things = studded(scene.cfg)
        spots, snapped = {}, {}
        for p in sorted(n for n, t in things.items() if t.plate):
            for b, t in things.items():
                if not t.plate and b not in spots:
                    at = plate_spot(scene, b, p, things)
                    if at is not None:
                        spots[b] = (p, at)
        for a, b, _ in latched_pairs(scene):
            lo = None
            if things[a].plate or things[b].plate:
                continue
            # The lower of two bricks is the one it is snapped onto.
            za, zb = scene.data.geom_xpos[scene.model.geom(a).id][2], \
                scene.data.geom_xpos[scene.model.geom(b).id][2]
            up, lo = (a, b) if za > zb else (b, a)
            snapped.setdefault(up, set()).add(lo)
        return _Bricks(things, spots, snapped)


def _plate_line(world: World, f, bricks: _Bricks) -> str:
    """A baseplate's studs: how many, where stud [0, 0] and the last are, who
    reaches them all, and the bricks on them now."""
    from maroc.sim.bricks import STUD_PITCH, cells

    ns, ms = bricks.things[f.name].studs
    x0 = f.pos[0] - (ns - 1) / 2 * STUD_PITCH
    y0 = f.pos[1] - (ms - 1) / 2 * STUD_PITCH
    x1, y1 = x0 + (ns - 1) * STUD_PITCH, y0 + (ms - 1) * STUD_PITCH
    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    partly = [a for a in world.scene.arms if world.preds.reachable(a, f.name)
              and not all(world.reach[a].reachable(c, z=0.012) for c in corners)]
    reach = (f" ({', '.join(partly)} only part of them)" if partly else "")
    on = []
    for b, (p, at) in sorted(bricks.spots.items(), key=lambda kv: (kv[1][1][2], kv[0])):
        if p != f.name:
            continue
        cs = cells(bricks.things[b].studs, at)
        i0, i1 = min(c[0] for c in cs), max(c[0] for c in cs)
        j0, j1 = min(c[1] for c in cs), max(c[1] for c in cs)
        on.append(f"{b} at {list(at)} (layer {at[2]}: i {i0}-{i1}, j {j0}-{j1})")
    def middle(n: int) -> str:
        return f"{(n - 1) // 2}" if n % 2 else f"{n // 2 - 1}-{n // 2}"

    return (f"  - its studs: {ns} x {ms}, {STUD_PITCH * 100:.1f} cm apart; stud [0, 0] is its "
            f"front-left one, at {_xy((x0, y0))}, and stud [{ns - 1}, {ms - 1}] its back-right "
            f"one, at {_xy((x1, y1))}{reach}; its middle studs are i = {middle(ns)} (left to "
            f"right) and j = {middle(ms)} (front to back). Bricks on its studs now: "
            f"{'; '.join(on) if on else 'none'}.")


def _zone_word(z) -> str:
    return "region" if getattr(z, "area", False) else "zone"


def _inside(z) -> str:
    return "in region" if getattr(z, "area", False) else "inside zone"


def _waiting(scene, preds, name: str) -> bool:
    """An object that waits under the table to come along a belt."""
    belt = scene.cfg.belt
    return (belt is not None and any(sp.obj == name for sp in belt.spawns)
            and float(preds.obj_pos(name)[2]) < 0.0)


def _stretch(world: World, arm: str) -> tuple[float | None, float | None]:
    """The stretch of the belt (x from, to) an arm catches things on."""
    from maroc.skills.library import belt_stretch
    got = belt_stretch(world.scene.cfg.belt, world.reach[arm].base_xy)
    return got if got is not None else (None, None)


def plan_request(instruction: str, world: World) -> str:
    return (f"{describe_world(world)}\n\nInstruction: {instruction}\n\n{format_guide(world)}")


def replan_request(instruction: str, world: World, done: list[str], failure: dict) -> str:
    done_txt = "\n".join(f"- {d}" for d in done) or "- nothing yet"
    return (
        f"The plan for this instruction was being executed: {instruction}\n\n"
        f"Steps completed:\n{done_txt}\n\n"
        f"Then a step failed and could not recover by itself: step {failure.get('node')} "
        f"(arm {failure.get('arm')}) ended with {failure.get('result')}: {failure.get('detail')}\n\n"
        f"Current situation (positions are as they are now):\n{describe_world(world)}\n\n"
        "Write a new plan for the remaining work, starting from the current situation. Do not "
        "repeat completed steps. Use fresh step ids.\n\n" + format_guide(world)
    )


def speedup_message(seconds: float, hints: list[str]) -> str:
    listed = "\n".join(f"- {h}" for h in hints[:8])
    return (f"The plan passed every check, and in the dry run everything was done after "
            f"{seconds:.1f} s. It keeps arms waiting that need not wait:\n{listed}\n\n"
            "Steps of the same arm, and steps that move the same object or put something on "
            "it, must stay ordered; everything else may run at the same time. Reply with a "
            "faster plan as one complete JSON object, or with the same plan if it cannot be "
            "made faster.")


def rejection_message(stage: str, errors: list[str], repeated: bool = False,
                      reordered: bool = False) -> str:
    """`reordered`: the errors are of the plan's steps in an order the code
    found (schedule.py), the order they were written in failing an earlier
    check (l3-v21)."""
    listed = "\n".join(f"- {e}" for e in errors[:8])
    again = ("This is the same plan as one you already sent, and it was rejected for the same "
             "reasons; sending it again will not work, so take a different approach.\n\n"
             if repeated else "")
    how = (", with its steps in an order the code found for them (in the order you wrote, they "
           "failed an earlier check, which the code can put right by itself)" if reordered else "")
    return (f"{again}The plan was rejected at the {stage} check{how}:\n{listed}\n\n"
            "Fix these problems and reply with the complete corrected plan as one JSON object.")


def set_aside_message(stage: str, errors: list[str]) -> str:
    """Said after the rejection of the furthest draft so far, when a revision
    of it went back to an earlier check (l3-v26): the revision is set aside
    and the model revises this draft again."""
    first = f": {errors[0]}" if errors else ""
    return (f"\n\n(Your revision of this plan was set aside: it was rejected at an earlier "
            f"check, the {stage} check{first}. Revise this plan again, keeping what was "
            "right in it.)")


def truncated_message(max_tokens: int) -> str:
    return (f"Your reply was cut off at the output limit ({max_tokens} tokens, thinking included) "
            "before the plan was complete. Think more briefly: settle who can reach what, then "
            "write the plan. Reply with the complete plan as one JSON object.")
