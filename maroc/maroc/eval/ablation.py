"""Ablation tables: what each layer of the planner adds.

    python -m maroc.eval.ablation --oracle runs/ablation/m3-oracle \\
        L0=runs/ablation/stack3-L0 L1=runs/ablation/stack3-L1 ...

Each run is a maroc-run --out directory or a summary file, as maroc-compare
reads them. Rows are given in order, each adding one layer to the one
before. For each task and over all of them: strict successes, efficiency
(oracle time over execution time, 0 for a failure), planning time and time
to done on the strict successes (p50 and p95), LLM calls and output tokens
per episode. Below the table, each row is paired with the one before it
episode by episode (better, worse, sign test).

A run made from the reply cache alone (--llm-cache-only) fails a request it
has no reply for; such episodes are counted under "missed" and left out of
the pairing, since they did not finish as the row would have.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from maroc.eval.compare import load_rows, planning_s, sign_test, strict, time_to_done, wilson


MISS = "no reply in the cache"


def missed(row: dict) -> bool:
    """A request the reply cache had no answer for: seen in the trace, or,
    for a summary file of a cache-only run, a call that was not a hit."""
    if "_missed" in row:
        return row["_missed"]
    if "missed_cache" in row:                 # a row written by write()
        return bool(row["missed_cache"])
    return bool(row.get("_cache_only") and row.get("llm_calls", 0) > row.get("llm_cache_hits", 0))


def _pct(values: list[float], q: float) -> str:
    if not values:
        return "-"
    v = sorted(values)
    return f"{v[max(0, math.ceil(q / 100 * len(v)) - 1)]:.0f}"


def efficiency(row: dict, oracle: dict | None) -> float:
    if not strict(row) or not oracle or not oracle.get("success") or not row.get("sim_time"):
        return 0.0
    return oracle["sim_time"] / row["sim_time"]


def summary_line(name: str, rows: list[dict], oracle: dict) -> str:
    n = len(rows)
    ok = [r for r in rows if strict(r)]
    miss = sum(missed(r) for r in rows)
    eff = sum(efficiency(r, oracle.get((r["task"], r["seed"]))) for r in rows) / max(1, n)
    plan = [planning_s(r) for r in ok]
    done = [time_to_done(r) for r in ok]
    calls = sum(r.get("llm_calls", 0) for r in rows) / max(1, n)
    toks = sum(r.get("llm_output_tokens", 0) for r in rows) / max(1, n)
    lo, hi = wilson(len(ok), n)
    return (f"| {name} | {len(ok)}/{n} [{lo * 100:.0f}, {hi * 100:.0f}] | "
            f"{sum(ran_wrong(r) for r in rows)} | {eff:.2f} | "
            f"{_pct(plan, 50)} / {_pct(plan, 95)} | {_pct(done, 50)} / {_pct(done, 95)} | "
            f"{calls:.1f} | {toks:.0f} | {miss or ''} |")


def ran_wrong(row: dict) -> bool:
    """A plan reached the arms and the episode did not end the way the
    instruction asks: it failed on the way, or did something else."""
    return row.get("status") not in ("planning_failed", "error") and not strict(row) \
        and not missed(row)


HEAD = ("| row | strict [95% CI, %] | ran, not as asked | efficiency | planning s (p50 / p95) | "
        "done s (p50 / p95) | calls/ep | output tokens/ep | missed |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")


def tables(runs: dict[str, dict], oracle: dict) -> str:
    tasks = sorted({t for rows in runs.values() for t, _ in rows})
    out = []
    groups = [(t, [t]) for t in tasks] + ([("all", tasks)] if len(tasks) > 1 else [])
    for title, members in groups:
        out += [f"\n#### {title}\n", HEAD]
        for name, rows in runs.items():
            sel = [r for (t, _), r in sorted(rows.items()) if t in members]
            if sel:
                out.append(summary_line(name, sel, oracle))
    out.append("\nstrict: succeeded the way the instruction asks. ran, not as asked: a plan "
               "reached the arms and the episode did not end that way. Times on the strict "
               "successes; efficiency counts a failure as 0.")
    names = list(runs)
    out.append("\n#### each row against the one before (strict, paired; missed episodes left out)\n")
    for a, b in zip(names, names[1:]):
        shared = [k for k in sorted(set(runs[a]) & set(runs[b]))
                  if not missed(runs[a][k]) and not missed(runs[b][k])]
        better = [k for k in shared if strict(runs[b][k]) and not strict(runs[a][k])]
        worse = [k for k in shared if strict(runs[a][k]) and not strict(runs[b][k])]
        out.append(f"- {a} -> {b}: {len(shared)} episodes, {len(better)} better, {len(worse)} "
                   f"worse, sign test p = {sign_test(len(better), len(worse)):.4f}")
    return "\n".join(out)


def load(path: str) -> dict:
    """Rows of a run, with the episodes that missed the cache marked."""
    import json

    rows = load_rows(path)
    p = Path(path)
    if p.is_dir() and any(p.glob("*/seed_*/events.jsonl")):
        for (task, seed), r in rows.items():
            f = p / task / f"seed_{seed:03d}" / "events.jsonl"
            r["_missed"] = f.exists() and MISS in f.read_text(encoding="utf-8")
        return rows
    summaries = ([p] if p.is_file() else list(p.glob("*/summary.json")) or list(p.glob("*.json")))
    only = False
    for f in summaries:
        try:
            s = json.loads(f.read_text())["summary"]
        except (KeyError, ValueError):
            continue
        only |= bool(s.get("llm_cache_only"))
    for r in rows.values():
        r["_cache_only"] = only
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oracle", action="append", default=[],
                    help="oracle runs for the efficiency (repeatable)")
    ap.add_argument("--seeds", default=None,
                    help="only these seeds (e.g. 100-119), to compare runs of different sizes "
                         "on the episodes they share")
    ap.add_argument("--write", type=Path,
                    help="also write each row, with the episodes redone after cache misses in "
                         "place, as WRITE/<name>.json (summary and episodes)")
    ap.add_argument("rows", nargs="+",
                    help="NAME=RUN[+RUN...], in order; a later run's episodes replace the "
                         "earlier ones' (episodes redone with the server after a cache miss)")
    args = ap.parse_args(argv)
    oracle: dict = {}
    for o in args.oracle:
        oracle.update(load_rows(o))
    runs = {}
    for spec in args.rows:
        name, _, paths = spec.partition("=")
        runs[name] = {}
        for path in paths.split("+"):       # later runs stand in for the episodes they redo
            runs[name].update(load(path))
        if args.seeds:
            from maroc.eval.run import parse_seeds

            keep = set(parse_seeds(args.seeds))
            runs[name] = {k: r for k, r in runs[name].items() if k[1] in keep}
    print(tables(runs, oracle))
    if args.write:
        write(args.write, runs, dict(spec.partition("=")[::2] for spec in args.rows))


def write(out: Path, runs: dict[str, dict], sources: dict[str, str]) -> None:
    """Each row as a summary file maroc-compare and this module read back."""
    import json

    from maroc.eval.run import summarise

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in runs.items():
        episodes = []
        for _, r in sorted(rows.items()):
            r = {k: v for k, v in r.items() if k not in ("_missed", "_cache_only")}
            if rows[(r["task"], r["seed"])].get("_missed"):
                r["missed_cache"] = True
            episodes.append(r)
        summary = {"row": name, "sources": sources[name].split("+"), **summarise(episodes),
                   "missed_cache": sum(bool(e.get("missed_cache")) for e in episodes)}
        (out / f"{name}.json").write_text(
            json.dumps({"summary": summary, "episodes": episodes}, indent=1, ensure_ascii=False),
            encoding="utf-8")


if __name__ == "__main__":
    main()
