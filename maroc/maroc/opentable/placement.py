"""Where to put the open table's rails and arms.

A layout is a few numbers (layout.CellParams): how far apart the two rails
are (depth), how high the arms stand on their carriages (height) and how
far along its rail an arm can go (half_run). Two stages, as for the fixed
cells (eval.placement):

1. Coverage, milliseconds a layout: the reach maps on a grid over the task
   area at the heights things are picked up, stacked and passed at: the
   share of it some arm reaches with room to spare (skills.rail.COMFORT),
   the share both a front and a back arm reach, and how wide the strip is
   that they both reach all along the rails (where things cross the
   table).
2. Tasks, seconds each: the same random open tasks (tasks.random_task:
   things put down anywhere in the task area, where each must end up),
   planned in code (B4's search) and carried out concurrently: success,
   time, steps.

A larger task area holds more things and asks for longer ways; the
simulation decides what it costs.

    .venv/bin/python -m maroc.opentable.placement coverage
    .venv/bin/python -m maroc.opentable.placement tasks --depth 0.44,0.48,0.52 \\
        --height 0.04,0.08,0.12 --seeds 0-39 --out runs/placement-tasks.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import statistics as st
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from maroc.opentable.layout import PAN_OFFSET, CellParams

HEIGHTS = (0.012, 0.05, 0.09, 0.13)   # table, a held thing in the air, a stack of 3, of 4
WORKERS = 4          # each peaks at 3-4.5 GB (scenes and their dry-run copies)


def coverage(p: CellParams, step: float = 0.02) -> dict:
    """Stage 1 for one layout."""
    from maroc.opentable.cell import scene_config
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene
    from maroc.skills.rail import COMFORT, INNER

    scene = build_scene(scene_config(p))
    maps = reach_maps_for_scene(scene)
    ax, ay = p.area
    xs = np.arange(-ax, ax + 1e-9, step)
    ys = np.arange(-ay, ay + 1e-9, step / 2)
    out = {"depth": p.depth, "height": p.height, "half_run": p.half_run,
           "area_m": [round(2 * ax, 3), round(2 * ay, 3)]}
    for z in HEIGHTS:
        front = np.zeros((len(xs), len(ys)), bool)
        back = np.zeros_like(front)
        for name, m in maps.items():
            side = front if scene.arms[name].rail == "front" else back
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    if not side[i, j]:
                        side[i, j] = bool((m.margins((x, y, z), z, None, inner=INNER)
                                           >= COMFORT).any())
        both = front & back
        # The strip both sides reach, along the stretch the rails run (past
        # their ends, only the arm at that end gets round to the middle).
        along = np.abs(xs) <= p.half_run + 1e-9
        rows = both[along].all(axis=0)
        out[f"z{z:g}"] = {"covered": round(float((front | back).mean()), 3),
                          "both": round(float(both.mean()), 3),
                          "cross_m": round(float(rows.sum() * step / 2), 3)}
    return out


def _task(job) -> dict:
    p_dict, seed, kind = job
    from maroc.opentable.episode import run_open
    from maroc.opentable.tasks import random_task
    p = CellParams(**p_dict)
    t = time.time()
    try:
        task = random_task(seed, p, kind)
    except RuntimeError as e:
        return {"seed": seed, "cell": p_dict, "success": False, "status": "no_room",
                "detail": str(e)}
    r = run_open(task, p)
    return {"seed": seed, "cell": p_dict, "kind": task.kind, "success": r["success"],
            "status": r["status"], "sim_time": r.get("sim_time"), "steps": r.get("steps"),
            "travels": r.get("travels"), "retries": r.get("retries"),
            "planning_wall_s": r.get("planning_wall_s"), "wall_s": round(time.time() - t, 1),
            "detail": (r.get("detail") or "")[-300:]}


def run_tasks(cells: list[CellParams], seeds: list[int], kind: str | None = None,
              workers: int = WORKERS) -> list[dict]:
    jobs = [(c.__dict__, s, kind) for c in cells for s in seeds]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(_task, jobs), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done", flush=True)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    by: dict[tuple, list[dict]] = {}
    for r in rows:
        c = r["cell"]
        by.setdefault((c["depth"], c["height"], c["half_run"]), []).append(r)
    out = []
    for (depth, height, run), rs in sorted(by.items()):
        ok = [r for r in rs if r["success"]]
        times = [r["sim_time"] for r in ok if r.get("sim_time")]
        p = CellParams(depth=depth, height=height, half_run=run)
        out.append({"depth": depth, "height": height, "half_run": run,
                    "area_m": [round(2 * a, 3) for a in p.area], "tasks": len(rs),
                    "success": len(ok), "rate": round(len(ok) / len(rs), 3),
                    "mean_sim_s": round(st.mean(times), 2) if times else None,
                    "statuses": dict(Counter(r["status"] for r in rs)),
                    "by_kind": {k: f"{sum(r['success'] for r in rs if r.get('kind') == k)}/"
                                   f"{sum(1 for r in rs if r.get('kind') == k)}"
                                for k in sorted({r.get('kind') for r in rs if r.get('kind')})},
                    "failed_seeds": sorted(r["seed"] for r in rs if not r["success"])})
    return out


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v]


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _version() -> str:
    try:
        v = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True,
                           text=True, check=True).stdout.strip()
        return v
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="maroc.opentable.placement")
    ap.add_argument("stage", choices=("coverage", "tasks"))
    ap.add_argument("--depth", default="0.40,0.44,0.48,0.52,0.56,0.60")
    ap.add_argument("--height", default="0.0,0.04,0.08,0.12")
    ap.add_argument("--half-run", default="0.40")
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--kind", default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cells = [CellParams(depth=d, height=h, half_run=r, start=r / 2)
             for d in _floats(a.depth) for h in _floats(a.height) for r in _floats(a.half_run)]
    t0 = time.time()
    if a.stage == "coverage":
        result = {"stage": "coverage", "rows": [coverage(c) for c in cells]}
        for r in result["rows"]:
            print(f"depth {r['depth']:.2f} height {r['height']:.2f} run {r['half_run']:.2f} "
                  f"area {r['area_m'][0]:.2f} x {r['area_m'][1]:.2f} m | " + " | ".join(
                      f"z {z:g}: {r[f'z{z:g}']['covered']:.2f}/{r[f'z{z:g}']['both']:.2f} cross "
                      f"{r[f'z{z:g}']['cross_m'] * 100:.0f} cm" for z in HEIGHTS))
    else:
        rows = run_tasks(cells, _seeds(a.seeds), a.kind, a.workers)
        result = {"stage": "tasks", "seeds": a.seeds, "kind": a.kind,
                  "summary": summarise(rows), "rows": sorted(rows, key=lambda r: (
                      r["cell"]["depth"], r["cell"]["height"], r["cell"]["half_run"], r["seed"]))}
        for s in result["summary"]:
            print(f"depth {s['depth']:.2f} height {s['height']:.2f} run {s['half_run']:.2f} "
                  f"area {s['area_m'][0]:.2f} x {s['area_m'][1]:.2f}: {s['success']}/{s['tasks']} "
                  f"({s['rate']:.0%}), {s['mean_sim_s']} s; {s['by_kind']} {s['statuses']}")
    result["code_version"] = _version()
    result["wall_s"] = round(time.time() - t0, 1)
    result["pan_offset"] = PAN_OFFSET
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
