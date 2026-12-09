"""End-to-end CLI: natural-language instruction(s) -> 3D Blueprint -> 4-arm MuJoCo assembly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maroc_build.blueprint.generator import generate_blueprint
from maroc_build.blueprint.validator import render_ascii
from maroc_build.cell.conveyor import DEFAULT_FACTORY_PALETTE, EndlessConveyorConfig
from maroc_build.cell.layout import build_blueprint_cell
from maroc_build.config import CellConfig, ExecConfig, LLMConfig, load_dotenv
from maroc_build.llm import make_client
from maroc_build.scheduler.runner import AssemblyRunner
from maroc_build.scheduler.session import FactorySession
from maroc_build.sim.scene import build_scene
from maroc_build.trace import Trace
from maroc_build.viz.recorder import VideoRecorder


def _parse_palette(raw: str) -> tuple[str, ...]:
    cols = tuple(c.strip() for c in raw.split(",") if c.strip())
    return cols or DEFAULT_FACTORY_PALETTE


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provider", default="openrouter")
    p.add_argument("--model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--cache", default="runs/cache/bp.sqlite")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-time", type=float, default=240.0)
    p.add_argument("--sensor", choices=("truth", "vision"), default="truth")
    p.add_argument("--video", default=None, help="Optional dual-view MP4 video output path.")
    p.add_argument("--video-fps", type=int, default=20)
    p.add_argument("--video-speed", type=float, default=2.5)
    p.add_argument("--trace-dir", default=None, help="Optional trace directory output.")


def _run_single(args: argparse.Namespace) -> int:
    llm_cfg = LLMConfig(provider=args.provider, model=args.model, cache_path=args.cache)
    client = make_client(llm_cfg)
    cell_cfg = CellConfig()

    if args.endless:
        palette = _parse_palette(args.palette)
        conv_cfg = EndlessConveyorConfig(
            palette=palette,
            spawn_interval=args.spawn_interval,
            seed=args.seed,
            stream_mode=args.stream_mode,
        )
        trace = Trace(
            out_dir=Path(args.trace_dir) if args.trace_dir else None,
            meta={"mode": "endless", "sensor": args.sensor, "instruction": args.instruction},
        )
        with FactorySession(
            cell_cfg=cell_cfg,
            exec_cfg=ExecConfig(max_time=args.max_time),
            conveyor_cfg=conv_cfg,
            sensor_mode=args.sensor,
            trace=trace,
            video_path=args.video,
            video_fps=args.video_fps,
            video_speed=args.video_speed,
        ) as session:
            if args.warmup > 0:
                print(f"[Warmup] Running endless random conveyor for {args.warmup:.1f}s...")
                session.warmup(args.warmup)
            tr = session.execute_instruction(args.instruction, client, max_time=args.max_time)
            if tr.gen is not None and tr.gen.blueprint is not None:
                bp = tr.gen.blueprint
                print(
                    f"[Stage 1 OK] '{bp.name}' | {len(bp.slots)} bricks | {tr.gen.attempts} attempt(s) | "
                    f"{tr.gen.latency_s:.2f}s | cost=${tr.gen.cost_usd:.5f}"
                )
                print(render_ascii(bp))
                print("BOM:", {f"{c} {s}": n for (c, s), n in bp.bom().items()})
            if tr.run is None:
                print(f"[Stage 1 FAILED] {tr.error}")
                return 1
            if args.trace_dir:
                trace.save(tr.run.__dict__)
            print(f"[Stage 2/3 {'OK' if tr.run.success else 'FAIL'}] {json.dumps(tr.run.__dict__)}")
            if args.video:
                print(f"[Video] Saved {args.video} ({session.recorder.frames_written} frames)")
            return 0 if tr.run.success else 2

    gen = generate_blueprint(client, args.instruction)
    if not gen.ok or gen.blueprint is None:
        print(f"[Stage 1 FAILED] {gen.errors}")
        return 1
    bp = gen.blueprint
    print(
        f"[Stage 1 OK] '{bp.name}' | {len(bp.slots)} bricks | {gen.attempts} attempt(s) | "
        f"{gen.latency_s:.2f}s | cost=${gen.cost_usd:.5f}"
    )
    print(render_ascii(bp))
    print("BOM:", {f"{c} {s}": n for (c, s), n in bp.bom().items()})
    if args.dry_blueprint:
        return 0

    scene_cfg = build_blueprint_cell(
        bp, cfg=cell_cfg, seed=args.seed, distractors=args.distractors
    )
    scene = build_scene(scene_cfg)
    trace = Trace(
        out_dir=Path(args.trace_dir) if args.trace_dir else None,
        meta={"instruction": args.instruction, "blueprint": bp.to_dict(), "sensor": args.sensor},
    )
    sensor = None
    if args.sensor == "vision":
        from maroc_build.perception.vision_sensor import VisionBeltSensor

        sensor = VisionBeltSensor(scene)

    runner = AssemblyRunner(
        scene,
        bp,
        cell_cfg=cell_cfg,
        exec_cfg=ExecConfig(max_time=args.max_time),
        sensor=sensor,
        trace=trace,
    )
    recorder: VideoRecorder | None = None
    try:
        if args.video:
            recorder = VideoRecorder(
                scene,
                args.video,
                fps=args.video_fps,
                speed=args.video_speed,
                status_fn=lambda: {
                    "progress": f"Slots: {len(runner.state.completed)}/{len(bp.slots)}"
                },
            )
            recorder.set_banner(
                f"Build: {args.instruction}",
                sensor_label="VISION" if args.sensor == "vision" else "TRUTH",
            )
            runner.bus.add_post_tick(recorder.on_tick)
        res = runner.run()
        if recorder is not None:
            for _ in range(round(1.5 / runner.bus.dt)):
                runner.bus.tick()
    finally:
        if recorder is not None:
            runner.bus.remove_post_tick(recorder.on_tick)
            recorder.close()
        if sensor is not None:
            sensor.close()

    if args.trace_dir:
        trace.save(res.__dict__)
    print(f"[Stage 2/3 {'OK' if res.success else 'FAIL'}] {json.dumps(res.__dict__)}")
    if args.video and recorder is not None:
        print(f"[Video] Saved {args.video} ({recorder.frames_written} frames)")
    return 0 if res.success else 2


def _run_session(args: argparse.Namespace) -> int:
    llm_cfg = LLMConfig(provider=args.provider, model=args.model, cache_path=args.cache)
    client = make_client(llm_cfg)
    cell_cfg = CellConfig()
    conv_cfg = EndlessConveyorConfig(
        palette=_parse_palette(args.palette),
        spawn_interval=args.spawn_interval,
        seed=args.seed,
        stream_mode=args.stream_mode,
    )
    trace = Trace(
        out_dir=Path(args.trace_dir) if args.trace_dir else None,
        meta={"mode": "session", "sensor": args.sensor},
    )

    all_ok = True
    with FactorySession(
        cell_cfg=cell_cfg,
        exec_cfg=ExecConfig(max_time=args.max_time),
        conveyor_cfg=conv_cfg,
        pool_2x2=args.pool_size,
        pool_2x4=args.pool_size,
        sensor_mode=args.sensor,
        trace=trace,
        video_path=args.video,
        video_fps=args.video_fps,
        video_speed=args.video_speed,
    ) as session:
        if args.warmup > 0:
            print(f"[Session Warmup] Running endless conveyor for {args.warmup:.1f}s...")
            session.warmup(args.warmup)

        if args.instructions:
            turns = list(args.instructions)
            for idx, instr in enumerate(turns, 1):
                print(f"\n=== Turn {idx}/{len(turns)}: {instr} ===")
                tr = session.execute_instruction(instr, client, max_time=args.max_time)
                if tr.gen and tr.gen.blueprint:
                    print(render_ascii(tr.gen.blueprint))
                if tr.run:
                    print(f"[Turn {idx} {'OK' if tr.ok else 'FAIL'}] {json.dumps(tr.run.__dict__)}")
                elif tr.cleared:
                    print(f"[Turn {idx} OK] Plate cleared.")
                else:
                    print(f"[Turn {idx} FAIL] {tr.error}")
                all_ok &= tr.ok
        else:
            print("Persistent 4-arm factory ready (endless conveyor running).")
            print("Enter Chinese/English build instructions, '清空' to clear plate, or 'quit' to exit.")
            while True:
                try:
                    instr = input("\nmaroc-build> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not instr or instr.lower() in ("quit", "exit", "q"):
                    break
                tr = session.execute_instruction(instr, client, max_time=args.max_time)
                if tr.gen and tr.gen.blueprint:
                    print(render_ascii(tr.gen.blueprint))
                if tr.run:
                    print(f"[{'OK' if tr.ok else 'FAIL'}] {json.dumps(tr.run.__dict__)}")
                elif tr.cleared:
                    print("[OK] Plate cleared and bricks recycled to conveyor pool.")
                else:
                    print(f"[FAIL] {tr.error}")

        st = session.status()
        print(
            f"\n[Session Summary] turns={st.turns} sim_time={st.sim_time:.1f}s "
            f"placed={st.placed_slots} spawned={st.total_spawned} recycled={st.total_recycled}"
        )
        if args.video and session.recorder is not None:
            print(f"[Video] Saved {args.video} ({session.recorder.frames_written} frames)")
        if args.trace_dir:
            trace.save(
                {
                    "turns": st.turns,
                    "sim_time": st.sim_time,
                    "placed_slots": st.placed_slots,
                    "total_spawned": st.total_spawned,
                    "total_recycled": st.total_recycled,
                }
            )
    return 0 if all_ok else 2


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(
        prog="maroc-build",
        description="Four-arm conveyor-to-LEGO assembly from natural language instructions.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Generate a 3D blueprint with an LLM and build it in MuJoCo.")
    run_p.add_argument("instruction", help="Chinese or English LEGO build instruction")
    _add_common_args(run_p)
    run_p.add_argument("--distractors", type=int, default=2)
    run_p.add_argument("--endless", action="store_true", help="Use instruction-agnostic endless random conveyor.")
    run_p.add_argument("--warmup", type=float, default=4.0, help="Warmup seconds for --endless mode.")
    run_p.add_argument("--palette", default=",".join(DEFAULT_FACTORY_PALETTE))
    run_p.add_argument("--spawn-interval", type=float, default=4.2)
    run_p.add_argument("--stream-mode", choices=("bag", "iid"), default="bag")
    run_p.add_argument("--dry-blueprint", action="store_true", help="Stop after Stage 1 blueprint.")

    sess_p = sub.add_parser(
        "session",
        help="Persistent endless-conveyor workstation accepting sequential or interactive instructions.",
    )
    _add_common_args(sess_p)
    sess_p.add_argument("--instructions", nargs="*", help="Optional scripted sequence of instructions.")
    sess_p.add_argument("--warmup", type=float, default=6.0)
    sess_p.add_argument("--palette", default=",".join(DEFAULT_FACTORY_PALETTE))
    sess_p.add_argument("--spawn-interval", type=float, default=4.2)
    sess_p.add_argument("--stream-mode", choices=("bag", "iid"), default="bag")
    sess_p.add_argument("--pool-size", type=int, default=14, help="Pool bricks per size (2x2 and 2x4).")

    args = p.parse_args(argv)
    if args.cmd == "run":
        return _run_single(args)
    if args.cmd == "session":
        return _run_session(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
