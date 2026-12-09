"""Compare runs episode by episode.

    maroc-compare RUN [RUN ...]

A run is a directory of `maroc-run --out` output (<task>/seed_NNN/result.json),
a directory of summary files (<task>.json: maroc-run's summary.json), or a
single summary file. The first run is the reference. The table gives each
run's successes and strict successes per task; below it, for every other run,
the episodes whose strict result differs from the reference's, and an exact
two-sided sign test on those (McNemar) as a rough guide.

Strict success: the episode succeeded, used the transfer method the
instruction asks for where it names one, and held the end the note asks for
where there is a note.
"""

from __future__ import annotations

import argparse
import json
import math
from math import comb
from pathlib import Path


def strict(row: dict) -> bool:
    return (bool(row.get("success")) and row.get("follows_method") is not False
            and row.get("follows_note", True) is not False)


def load_rows(path: str | Path) -> dict[tuple[str, int], dict]:
    path = Path(path)
    if path.is_file():
        files = [path]
    elif any(path.glob("*/seed_*/result.json")):
        rows = [json.loads(f.read_text()) for f in sorted(path.glob("*/seed_*/result.json"))]
        return {(r["task"], r["seed"]): r for r in rows}
    else:
        files = sorted(path.glob("*.json"))
    rows = {}
    for f in files:
        data = json.loads(f.read_text())
        for r in data.get("episodes", []):
            rows[(r["task"], r["seed"])] = r
    if not rows:
        raise SystemExit(f"{path}: no episodes found")
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a success rate k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided p of the sign test (McNemar on discordant pairs)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _cell(rows: list[dict]) -> str:
    ok = sum(bool(r.get("success")) for r in rows)
    st = sum(strict(r) for r in rows)
    return f"{ok}/{len(rows)}" if ok == st else f"{ok} ({st})/{len(rows)}"


def planning_s(row: dict) -> float:
    """Seconds spent planning: `planning_s` where the run recorded it (first
    plan and replans, cached replies at their recorded latency), else the
    first plan's wall clock."""
    return row.get("planning_s", row.get("planning_wall_s", 0.0))


def time_to_done(row: dict) -> float:
    """Planning plus execution (sim seconds)."""
    return row.get("total_s", planning_s(row) + row.get("sim_time", 0.0))


def _median(values: list[float]) -> str:
    if not values:
        return "-"
    v = sorted(values)
    mid = len(v) // 2
    return f"{(v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2):.1f}"


def table(runs: dict[str, dict]) -> str:
    tasks = sorted({t for rows in runs.values() for t, _ in rows})
    head = ["run", *tasks, "success", "strict", "calls/ep", "plan s/ep", "done s (p50)"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for name, rows in runs.items():
        by_task = [[r for (t, _), r in rows.items() if t == task] for task in tasks]
        every = list(rows.values())
        calls = sum(r.get("llm_calls", 0) for r in every) / len(every)
        plan_s = sum(planning_s(r) for r in every) / len(every)
        done = [time_to_done(r) for r in every if strict(r)]
        lines.append("| " + " | ".join([
            name, *(_cell(rs) if rs else "-" for rs in by_task),
            f"{sum(bool(r.get('success')) for r in every)}/{len(every)}",
            f"**{sum(strict(r) for r in every)}/{len(every)}**",
            f"{calls:.2f}", f"{plan_s:.1f}", _median(done)]) + " |")
    lines.append("")
    lines.append("Cells: successes (strict successes, when fewer)/episodes. done s: planning "
                 "plus execution, median over the strict successes.")
    return "\n".join(lines)


def _what(r: dict) -> str:
    bits = [r.get("status", "?")]
    if r.get("method"):
        bits.append(f"method {r['method']}")
    if r.get("follows_note") is False:
        bits.append("wrong end")
    bits.append(f"{r.get('llm_calls', 0)} calls")
    return ", ".join(bits)


def differences(ref: dict, other: dict) -> tuple[list[str], int, int, int]:
    """Lines for the episodes both runs have whose strict result differs;
    wins and losses of `other`, and how many episodes they share."""
    shared = sorted(set(ref) & set(other))
    lines, wins, losses = [], 0, 0
    for key in shared:
        a, b = strict(ref[key]), strict(other[key])
        if a == b:
            continue
        wins, losses = wins + b, losses + a
        lines.append(f"- {key[0]} {key[1]}: {'+' if b else '-'}  "
                     f"{_what(ref[key])}  ->  {_what(other[key])}")
    return lines, wins, losses, len(shared)


def report(paths: list[str], names: list[str] | None = None) -> str:
    names = names or [Path(p).name or p for p in paths]
    runs = {n: load_rows(p) for n, p in zip(names, paths)}
    out = [table(runs)]
    ref_name, ref = next(iter(runs.items()))
    for name, rows in list(runs.items())[1:]:
        lines, wins, losses, shared = differences(ref, rows)
        out += ["", f"{name} against {ref_name}: {shared} shared episodes, {wins} better, "
                    f"{losses} worse (sign test p = {sign_test(wins, losses):.3f})", *lines]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run directories or summary files; the first is "
                    "the reference")
    ap.add_argument("--names", help="comma-separated labels for the runs")
    args = ap.parse_args(argv)
    names = args.names.split(",") if args.names else None
    if names and len(names) != len(args.runs):
        ap.error("--names needs one label per run")
    print(report(args.runs, names))


if __name__ == "__main__":
    main()
