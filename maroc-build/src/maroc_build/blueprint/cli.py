"""CLI for Stage-1 blueprint generation and multi-model API benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maroc_build.blueprint.benchmark import BENCHMARK_TASKS, run_benchmark
from maroc_build.blueprint.generator import generate_blueprint
from maroc_build.blueprint.validator import render_ascii
from maroc_build.config import LLMConfig
from maroc_build.llm import make_client


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="maroc-blueprint")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("gen", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--provider", default="deepseek")
        p.add_argument("--model", default="deepseek-flash")
        p.add_argument("--base-url", default=None)
        p.add_argument("--json-mode", default="object")
        p.add_argument("--cache", default="runs/cache/blueprint.sqlite")
        p.add_argument("--max-repairs", type=int, default=3)
        p.add_argument("--max-tokens", type=int, default=4096)
        p.add_argument("--plate", default="8x8")
        p.add_argument("--max-layers", type=int, default=4)
        if name == "gen":
            p.add_argument("instruction")
            p.add_argument("--out", default=None)
        else:
            p.add_argument("--tasks", default=None, help="comma-separated task ids")
            p.add_argument("--out", default=None)

    args = ap.parse_args(argv)
    px, py = (int(v) for v in args.plate.lower().split("x"))
    cfg = LLMConfig(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        json_mode=args.json_mode,
        max_tokens=args.max_tokens,
        cache_path=args.cache or None,
    )
    client = make_client(cfg)

    if args.cmd == "gen":
        res = generate_blueprint(
            client,
            args.instruction,
            plate_studs=(px, py),
            max_layers=args.max_layers,
            max_repairs=args.max_repairs,
            max_tokens=args.max_tokens,
        )
        print(
            f"ok={res.ok} attempts={res.attempts} tokens={res.input_tokens}/{res.output_tokens} "
            f"latency={res.latency_s:.2f}s cost=${res.cost_usd:.5f}"
        )
        if res.blueprint is not None:
            print(render_ascii(res.blueprint))
            if res.report:
                print("BOM:", res.report.bom)
                if res.report.warnings:
                    print("Warnings:", res.report.warnings)
        if res.errors:
            print("Errors:", res.errors)
        if args.out and res.blueprint is not None:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(
                json.dumps(res.blueprint.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return 0 if res.ok else 1

    tasks = BENCHMARK_TASKS
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = tuple(t for t in tasks if t.id in wanted)
    results = run_benchmark(
        client,
        tasks,
        plate_studs=(px, py),
        max_layers=args.max_layers,
        max_repairs=args.max_repairs,
    )
    valid_n = sum(r.valid for r in results)
    sem_n = sum(r.semantic_ok for r in results)
    first_pass = sum(r.semantic_ok and r.gen.attempts == 1 for r in results)
    tot_in = sum(r.gen.input_tokens for r in results)
    tot_out = sum(r.gen.output_tokens for r in results)
    tot_lat = sum(r.gen.latency_s for r in results)
    tot_cost = sum(r.gen.cost_usd for r in results)

    print(
        f"\nModel: {args.provider}:{args.model} | "
        f"Valid: {valid_n}/{len(results)} | Semantic Pass: {sem_n}/{len(results)} | "
        f"1st-pass: {first_pass}/{len(results)}"
    )
    print(
        f"Tokens: {tot_in} in / {tot_out} out | Latency: {tot_lat:.1f}s "
        f"(avg {tot_lat / max(1, len(results)):.2f}s) | Reported Cost: ${tot_cost:.5f}\n"
    )
    for r in results:
        status = "PASS" if r.semantic_ok else ("VALID-WRONG" if r.valid else "INVALID")
        extra = f" | {'; '.join(r.semantic_errors)}" if r.semantic_errors else ""
        print(
            f"  {r.task_id:18s} [{r.difficulty:6s}] {status:11s} "
            f"att={r.gen.attempts} {r.gen.latency_s:5.2f}s{extra}"
        )
    if args.out:
        summary = {
            "provider": args.provider,
            "model": args.model,
            "valid": valid_n,
            "semantic_pass": sem_n,
            "first_pass": first_pass,
            "total": len(results),
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "latency_s": round(tot_lat, 2),
            "cost_usd": round(tot_cost, 6),
            "tasks": [
                {
                    "id": r.task_id,
                    "difficulty": r.difficulty,
                    "valid": r.valid,
                    "semantic_ok": r.semantic_ok,
                    "attempts": r.gen.attempts,
                    "latency_s": round(r.gen.latency_s, 2),
                    "input_tokens": r.gen.input_tokens,
                    "output_tokens": r.gen.output_tokens,
                    "errors": r.semantic_errors,
                    "blueprint": r.gen.blueprint.to_dict() if r.gen.blueprint else None,
                }
                for r in results
            ],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
