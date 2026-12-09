"""Where to put the arms: write down what a task needs
of its layout, screen candidate layouts against that with the reach maps,
run the ones that pass, and search.

A layout family maps a few numbers to a task's layout, seed by seed: the
spacing of the row (relay3), the radius of the U and how far round its
side arms stand (stack3, swap3). For each candidate:

1. Screening, milliseconds: lay the task out for a set of seeds and check
   the needs written down for it: who must reach what, at what height, for
   each of the task's ways (an air handover needs both arms over the zone at
   handover height, a set-down both at table height), and who must not (the
   bar out of B's reach, or there is no relay). The margin is how far inside
   the reach ring the tightest need lies.
2. Simulation, seconds an episode: the oracle's plans, carried out the way
   the task will be (concurrently unless step_by_step), on a few seeds:
   success, time, how often an arm was held back.
3. Search: a grid; every candidate that passes screening runs on the first
   seeds, the better part of them on more (successive halving); then the
   best and the task's own layout on fresh seeds, which nothing was chosen
   on (what won on the seeds it was picked on did not hold on new ones).

Reach and overlap alone choose wrongly, so the
simulation decides; the screening keeps it from spending runs on layouts
that cannot work.

    .venv/bin/python -m maroc.eval.placement relay3 --grid spacing=0.30:0.46:0.02
    .venv/bin/python -m maroc.eval.placement stack3 --grid radius=0.20:0.25:0.01 --grid side=70:120:10
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import itertools
import json
import math
import multiprocessing
import os
import statistics as st
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from maroc.eval import layouts as L
from maroc.sim.reach import PAN_MARGIN, ReachMap
from maroc.sim.scene import ArmMount, SceneConfig

TABLE = 0.012      # TCP height picking from, or setting down on, the table (m)
ON_PLATE = 0.03    # setting the bar down on the plate
AIR = 0.05         # an air handover (skills.library.HANDOVER_HEIGHT)
STACK = (0.012, 0.03, 0.05, 0.07, 0.09)   # the tower's layers, and above its top
# How far inside the reach ring a need must lie to hold (m). None by
# default: screening only keeps the simulation off layouts that cannot work,
# and a layout 4 mm inside the ring at the top of the tower worked (stack3,
# 24 cm); a wrong rejection costs more than a run.
MIN_MARGIN = 0.0

Params = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Need:
    """`arms` must each reach `where` (an object, fixture or zone of the
    layout) with a top-down grasp at `height`; with `any_of`, one of them is
    enough; with reach=False, none of them may."""
    arms: tuple[str, ...]
    where: str
    height: float
    reach: bool = True
    any_of: bool = False
    why: str = ""

    def __str__(self) -> str:
        who = ("/" if self.any_of else "+").join(self.arms)
        return f"{who} {'reach' if self.reach else 'not'} {self.where} @{self.height * 100:.1f}cm"


@dataclass(frozen=True)
class Needs:
    """What holds in every way of doing the task, and the ways (at least one
    must be possible)."""
    always: tuple[Need, ...] = ()
    ways: tuple[tuple[str, tuple[Need, ...]], ...] = (("any", ()),)


@dataclass(frozen=True)
class Family:
    params: Params                                  # name -> the value the task uses now
    make: Callable[..., Callable[[int], SceneConfig]]   # make(**params) -> layout(seed)
    needs: Needs


def _row(spacing: float):
    return functools.partial(L.relay3_at, spacing=spacing)


def _u(builder):
    def make(radius: float, side: float):
        return functools.partial(builder, arms=L.u_arms(radius, side))
    return make


FAMILIES: dict[str, Family] = {
    "relay3": Family((("spacing", L.ROW_SPACING),), _row, Needs(
        always=(
            Need(("A",), "red_bar", TABLE, why="A picks the bar up"),
            Need(("C",), "plate", ON_PLATE, why="C sets it on the plate"),
            Need(("B", "C"), "red_bar", TABLE, reach=False, why="only A reaches the bar"),
            Need(("A", "B"), "plate", ON_PLATE, reach=False, why="only C reaches the plate"),
            Need(("A",), "H2", TABLE, reach=False, why="A cannot pass B by"),
            Need(("C",), "H1", TABLE, reach=False, why="nor can C")),
        ways=(("air", (Need(("A", "B"), "H1", AIR), Need(("B", "C"), "H2", AIR))),
              ("table", (Need(("A", "B"), "H1", TABLE), Need(("B", "C"), "H2", TABLE)))))),
    "stack3": Family((("radius", L.ARM_RING), ("side", 90.0)), _u(L.stack3_layout), Needs(
        always=(
            *(Need(("A", "B", "C"), b, TABLE, any_of=True, why="someone picks it up")
              for b in ("big_block", "mid_block", "small_block")),
            *(Need(("A", "B", "C"), "pad", h, why="every layer, whoever puts it on")
              for h in STACK)))),
    "swap3": Family((("radius", L.ARM_RING), ("side", 90.0)), _u(L.swap3_layout), Needs(
        always=(
            Need(("A", "C"), "S", TABLE, why="A and C swap through S"),
            Need(("A", "C"), "S", AIR, why="coming in from above"),
            *(Need(("A", "B", "C"), f"{c}_block", TABLE, any_of=True, why="someone picks it up")
              for c in ("red", "green", "blue")),
            *(Need(("A", "B", "C"), f"{c}_pad", TABLE, any_of=True, why="someone sets on it")
              for c in ("red", "green", "blue"))))),
}


# --- screening -------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _reach_table():
    """The top-down reach table every SO101 shares (maroc.sim.reach, disk-cached)."""
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene
    m = next(iter(reach_maps_for_scene(build_scene(L.handover_layout(0))).values()))
    return m.heights, m.radii, m.table, m.pan_limits


def reach_map(mount: ArmMount) -> ReachMap:
    """The arm's reach map without building its scene."""
    heights, radii, table, pan = _reach_table()
    return ReachMap(mount.name, L.pan_xy(mount), mount.yaw, heights, radii, table, pan)


def margin(m: ReachMap, xy, z: float) -> float:
    """How far inside the arm's top-down reach (xy, z) lies (m): to the nearer
    edge of the reach ring at that height; negative outside, by as much as it
    is outside the ring or, along the arc, the usable pan range. That range
    already keeps PAN_MARGIN off the joint limits, so inside it the arc
    counts for nothing more (things beside A in swap3 lie within 1 cm of
    its edge, and work)."""
    ring = m.ring(z)
    if ring is None:
        return -1.0
    r, az = m.polar((xy[0], xy[1], z))
    lo, hi = m.pan_limits
    radial = min(r - ring[0], ring[1] - r)
    arc = min(az - (lo + PAN_MARGIN), hi - PAN_MARGIN - az) * r
    return radial if arc >= 0 else min(radial, arc)


def _where(cfg: SceneConfig, name: str):
    for group in (cfg.objects, cfg.fixtures):
        for thing in group:
            if thing.name == name:
                return thing.pos[:2]
    for z in cfg.zones:
        if z.name == name:
            return z.center
    raise KeyError(name)


def need_margin(maps: dict[str, ReachMap], cfg: SceneConfig, need: Need) -> float:
    """Positive when the need holds: by how much (m)."""
    xy = _where(cfg, need.where)
    ms = [margin(maps[a], xy, need.height) for a in need.arms]
    if not need.reach:
        return -max(ms)
    return max(ms) if need.any_of else min(ms)


@dataclass
class Screening:
    seeds: int = 0
    room: int = 0                                   # seeds whose layout found room for everything
    possible: int = 0                               # seeds on which some way is possible
    ways: dict[str, int] = field(default_factory=dict)        # way -> seeds where it is possible
    margin: dict[str, float] = field(default_factory=dict)    # way -> tightest margin over those (m)
    failed: Counter = field(default_factory=Counter)          # need -> seeds it failed

    def share(self) -> float:
        """Share of the seeds on which at least one way is possible."""
        return self.possible / self.seeds if self.seeds else 0.0

    def summary(self) -> dict:
        return {"seeds": self.seeds, "room": self.room, "possible": self.possible, "ways": self.ways,
                "margin_cm": {w: round(m * 100, 1) for w, m in self.margin.items()},
                "failed": dict(self.failed.most_common(4))}


def screen(task: str, params: Params, seeds, min_margin: float = MIN_MARGIN) -> Screening:
    fam = FAMILIES[task]
    layout = fam.make(**dict(params))
    out = Screening(ways={w: 0 for w, _ in fam.needs.ways},
                    margin={w: math.inf for w, _ in fam.needs.ways})
    for seed in seeds:
        out.seeds += 1
        try:
            cfg = layout(seed)
        except RuntimeError:                    # no room for something
            out.failed["room"] += 1
            continue
        out.room += 1
        maps = {m.name: reach_map(m) for m in cfg.arms}
        base = [(n, need_margin(maps, cfg, n)) for n in fam.needs.always]
        possible = False
        for way, needs in fam.needs.ways:
            ms = base + [(n, need_margin(maps, cfg, n)) for n in needs]
            bad = [n for n, m in ms if m < min_margin]
            for n in bad:
                out.failed[f"{way}: {n}"] += 1
            if not bad:
                possible = True
                out.ways[way] += 1
                out.margin[way] = min(out.margin[way], min((m for _, m in ms), default=math.inf))
        out.possible += possible
    out.margin = {w: (m if math.isfinite(m) else float("nan")) for w, m in out.margin.items()}
    return out


# --- simulation ------------------------------------------------------------------

def label(params: Params) -> str:
    return ",".join(f"{k}={v:g}" for k, v in params)


def _episode(job) -> dict:
    task, params, seed, concurrent = job
    import maroc.eval.tasks as T
    from maroc.eval.episode import run_episode
    name = f"{task}@{label(params)}"
    T.TASKS[name] = dataclasses.replace(T.TASKS[task], layout=FAMILIES[task].make(**dict(params)))
    row = {"params": [list(p) for p in params], "seed": seed}
    try:
        r = run_episode(name, seed, planner="oracle", concurrent=concurrent)
    except Exception as e:  # noqa: BLE001 - a layout with no room for something, say
        return {**row, "success": False, "error": f"{type(e).__name__}: {e}"[:160]}
    # Why steps failed, even when a retry then succeeded: a failure can be a
    # skill's, not the layout's.
    why = [f"{f.get('arm')}:{f.get('result')}:{(f.get('detail') or '')[:60]}"
           for f in r.get("failures", []) if isinstance(f, dict)]
    return {**row, "success": r["success"], "status": r["status"], "sim_time": r["sim_time"],
            "denials": r["reserve_denials"], "retries": r["retries"], "method": r.get("method"),
            "failures": why[:4]}


# A worker grows by up to a few hundred MB an episode (MuJoCo models the
# garbage collector does not see, maroc.eval.episode), and 16 workers ran a
# 19 GB machine out of memory: fewer workers, each replaced after a few.
# (multiprocessing.Pool, forked: ProcessPoolExecutor's max_tasks_per_child
# hung on Python 3.12, its pool left without workers.)
WORKERS = 10
TASKS_PER_WORKER = 3


def simulate(task: str, cands: list[Params], seeds, concurrent: bool = True,
             workers: int | None = None) -> dict[Params, list[dict]]:
    jobs = [(task, c, s, concurrent) for c in cands for s in seeds]
    out: dict[Params, list[dict]] = {c: [] for c in cands}
    if not jobs:
        return out
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(workers or min(WORKERS, os.cpu_count() or 4),
                  maxtasksperchild=TASKS_PER_WORKER) as pool:
        for job, r in zip(jobs, pool.imap(_episode, jobs)):
            out[job[1]].append(r)
    return out


def score(rows: list[dict]) -> tuple[int, float]:
    """Fewer failures first, then less time on the successes."""
    ok = [r["sim_time"] for r in rows if r["success"]]
    return len(rows) - len(ok), (st.mean(ok) if ok else math.inf)


def describe(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"]]
    methods = Counter((r.get("method") or "?") for r in rows)
    return {"episodes": len(rows), "successes": len(ok),
            "mean_time": round(st.mean(r["sim_time"] for r in ok), 2) if ok else None,
            "worst_time": round(max(r["sim_time"] for r in ok), 2) if ok else None,
            "mean_denials": round(st.mean(r.get("denials", 0) for r in rows), 1) if rows else None,
            "retries": sum(r.get("retries", 0) for r in rows),
            "methods": dict(methods), "errors": sorted({r["error"] for r in rows if "error" in r}),
            "why": dict(Counter(w for r in rows for w in r.get("failures", [])).most_common(3))}


# --- search ----------------------------------------------------------------------

def grid_points(grid: dict[str, list[float]]) -> list[Params]:
    names = list(grid)
    return [tuple(zip(names, values)) for values in itertools.product(*grid.values())]


def search(task: str, grid: dict[str, list[float]], screen_seeds, seeds, more=(), confirm=(),
           keep: float = 0.5, need: float = 1.0, concurrent: bool = True,
           workers: int | None = None, min_margin: float = MIN_MARGIN, log=print) -> dict:
    """Screen every grid point, simulate those that pass on `seeds`, the best
    `keep` of them on `more` too, then the best and the task's own layout on
    `confirm`."""
    fam = FAMILIES[task]
    own = tuple((k, dict(fam.params)[k]) for k in grid) + tuple(
        p for p in fam.params if p[0] not in grid)
    cands = [tuple((k, round(v, 6)) for k, v in c) + tuple(p for p in fam.params if p[0] not in grid)
             for c in grid_points(grid)]
    screened = {c: screen(task, c, screen_seeds, min_margin) for c in cands}
    passing = [c for c in cands if screened[c].share() >= need]
    log(f"screening: {len(passing)}/{len(cands)} candidates pass "
        f"(at least one way possible on {need:.0%} of {len(list(screen_seeds))} seeds)")
    sims = simulate(task, passing, seeds, concurrent, workers)
    ranked = sorted(passing, key=lambda c: score(sims[c]))
    top = ranked[:max(2, math.ceil(keep * len(ranked)))] if more else []
    if top:
        for c, rows in simulate(task, top, more, concurrent, workers).items():
            sims[c] += rows
        ranked = sorted(top, key=lambda c: score(sims[c])) + [c for c in ranked if c not in top]
    result = {"task": task, "concurrent": concurrent, "grid": grid, "own": [list(p) for p in own],
              "min_margin": min_margin, "need": need, "keep": keep,
              "screen_seeds": list(screen_seeds), "seeds": list(seeds), "more": list(more),
              "candidates": [{"params": [list(p) for p in c], "screening": screened[c].summary(),
                              "passes": c in passing,
                              "simulation": describe(sims[c]) if c in sims else None,
                              "episodes": sims.get(c, [])}
                             for c in cands]}
    if ranked:
        result["best"] = [list(p) for p in ranked[0]]
    if confirm and ranked:
        pair = [ranked[0]] + ([own] if own != ranked[0] else [])
        conf = simulate(task, pair, confirm, concurrent, workers)
        result["confirm"] = {"seeds": list(confirm),
                             "runs": [{"params": [list(p) for p in c], "simulation": describe(rows),
                                       "episodes": rows} for c, rows in conf.items()]}
    return result


def table(result: dict) -> str:
    ways = list(next(iter(result["candidates"]))["screening"]["ways"]) if result["candidates"] else []
    lines = [f"{'candidate':24s} {'room':>5s} " + " ".join(f"{w:>7s}" for w in ways)
             + f" {'margin':>7s}   {'ok':>5s} {'mean':>6s} {'worst':>6s} {'held':>5s}  methods"]
    for c in result["candidates"]:
        s, sim = c["screening"], c["simulation"]
        m = [v for v in s["margin_cm"].values() if v == v]
        line = (f"{label(tuple(map(tuple, c['params']))):24s} {s['room']:>2d}/{s['seeds']:<2d} "
                + " ".join(f"{s['ways'][w]:>4d}/{s['seeds']:<2d}" for w in ways)
                + f" {max(m) if m else float('nan'):6.1f}cm")
        if sim:
            mean = f"{sim['mean_time']:6.2f}" if sim["mean_time"] is not None else "   -  "
            worst = f"{sim['worst_time']:6.1f}" if sim["worst_time"] is not None else "   -  "
            line += (f"   {sim['successes']:>2d}/{sim['episodes']:<2d} {mean} {worst} "
                     f"{sim['mean_denials']:5.1f}  {sim['methods']}")
        lines.append(line)
    if "best" in result:
        lines.append(f"best: {label(tuple(map(tuple, result['best'])))}"
                     f"   (the task's own: {label(tuple(map(tuple, result['own'])))})")
    for run in result.get("confirm", {}).get("runs", []):
        sim = run["simulation"]
        lines.append(f"confirm {label(tuple(map(tuple, run['params']))):24s} "
                     f"{sim['successes']}/{sim['episodes']} mean {sim['mean_time']} "
                     f"worst {sim['worst_time']} held {sim['mean_denials']} {sim['methods']}")
    return "\n".join(lines)


def _range(text: str) -> list[float]:
    if ":" in text:
        lo, hi, step = map(float, text.split(":"))
        n = int(round((hi - lo) / step))
        return [round(lo + k * step, 6) for k in range(n + 1)]
    return [float(v) for v in text.split(",")]


def main(argv=None) -> int:
    from maroc.eval.run import parse_seeds

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(FAMILIES))
    ap.add_argument("--grid", action="append", default=[], metavar="NAME=LO:HI:STEP",
                    help="a parameter's values (or a comma list); repeat for more parameters")
    ap.add_argument("--screen-seeds", default="0-49", help="seeds laid out for screening")
    ap.add_argument("--seeds", default="0-4", help="seeds every candidate that passes runs on")
    ap.add_argument("--more", default="5-9", help="seeds the better part also runs on ('' for none)")
    ap.add_argument("--confirm", default="", help="fresh seeds for the best and the task's own layout")
    ap.add_argument("--keep", type=float, default=0.5, help="share of candidates that run on --more")
    ap.add_argument("--need", type=float, default=1.0,
                    help="share of screening seeds on which some way must be possible")
    ap.add_argument("--min-margin", type=float, default=MIN_MARGIN,
                    help="how far inside the reach (m) a need must hold")
    ap.add_argument("--step-by-step", action="store_true", help="the old way of carrying out plans")
    ap.add_argument("--screen-only", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", help="write the full result as JSON here")
    args = ap.parse_args(argv)
    grid = {}
    for g in args.grid:
        name, values = g.split("=", 1)
        grid[name] = _range(values)
    fam = FAMILIES[args.task]
    if not grid:
        grid = {k: [v] for k, v in fam.params}
    unknown = set(grid) - {k for k, _ in fam.params}
    if unknown:
        ap.error(f"{args.task} has no parameter {', '.join(sorted(unknown))}")
    seeds = lambda text: parse_seeds(text) if text else []  # noqa: E731
    if args.screen_only:
        for c in grid_points(grid):
            c = c + tuple(p for p in fam.params if p[0] not in grid)
            print(label(c), json.dumps(screen(args.task, c, seeds(args.screen_seeds),
                                              args.min_margin).summary()))
        return 0
    result = search(args.task, grid, seeds(args.screen_seeds), seeds(args.seeds), seeds(args.more),
                    seeds(args.confirm), args.keep, args.need, not args.step_by_step, args.workers,
                    args.min_margin)
    from maroc.trace import git_version
    result["code_version"] = git_version()
    print(table(result))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
