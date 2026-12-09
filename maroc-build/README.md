# MAROC-Build

Four fixed-base SO-ARM101 arms build Duplo structures from bricks they pick off an endless, randomly fed conveyor. One LLM call turns an instruction (Chinese or English) into a 3D blueprint; everything after that is local, deterministic and runs at 50 Hz with no further model calls.

<p align="center"><img src="../docs/site/media/maroc-build.gif" width="560" alt="Four arms take bricks off a conveyor and snap a bridge together on a baseplate."></p>

A longer clip with both camera views: [`docs/media/demo_bridge.mp4`](docs/media/demo_bridge.mp4).

## Two loops

1. **Slow loop: instruction → blueprint** (`maroc_build.blueprint`). The model writes an abstract blueprint: each brick's size, colour, stud position `i, j`, layer `k` and orientation, independent of which physical brick or which arm will place it. A validator checks it in under a millisecond (baseplate bounds, no overlap, at least two studs of support, at most one stud of overhang, an assembly order that leaves room for the gripper's jaws, reach of the four arms) and sends errors back for up to three repairs. A follow-up instruction can extend a structure already on the plate without moving it.
2. **Fast loop: bill of materials → four arms** (`cell`, `perception`, `skills`, `coord`, `scheduler`). The blueprint becomes a bill of materials and a dependency graph of what must go on first. The two front arms watch the belt, claim the bricks still missing, and either snap them straight on or stage them on a buffer; the two back arms take staged bricks to the far side of the plate. A space-time collision precheck, priority yielding and an RRT fallback keep the arms apart, and missed or dropped bricks go back to the belt.

The belt is fed at random, independent of the instruction, so most bricks that pass are not needed. Perception is swappable: ground truth from the simulator (`--sensor truth`) or an overhead RGB-D camera (`--sensor vision`) that finds bricks by colour, size, position, yaw and speed from the rendered image alone. Details: [`docs/architecture.md`](docs/architecture.md).

<p align="center"><img src="docs/media/cell.png" width="440" alt="The cell: four arms on raised bases, a conveyor in front, an 8x8 baseplate and two staging buffers."></p>

## Results

- Blueprints: on 10 build tasks in Chinese and English (towers, bridges, staggered walls, an arch, stairs, an L corner, a skybridge, a pyramid), three cloud models each produced 10/10 valid blueprints that also passed the semantic checks ([`docs/blueprint-benchmark.md`](docs/blueprint-benchmark.md)).
- Assembly: the bridge demo seats all 3 bricks from the random belt in 104.2 s of simulated time; the tests also build a three-layer L corner from the endless belt and run a multi-turn session that extends a structure and clears the plate.

## Quick start

```bash
bash scripts/fetch_assets.sh
```

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev,video]"
```

```bash
.venv/bin/ruff check src tests && .venv/bin/python -m pytest -q
```

The blueprint step needs an LLM: an OpenAI-compatible API (`--provider deepseek`, `openrouter`, `dashscope` or `openai`, with `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `DASHSCOPE_API_KEY` or `OPENAI_API_KEY` in the environment or in a `.env` file) or a local model through Ollama (`--provider ollama`).

Build a bridge from the endless belt with camera perception, and record both views:

```bash
MUJOCO_GL=egl .venv/bin/maroc-build run "Use two blue 2x2 bricks as piers with a gap between them, and lay a red 2x4 brick across them to make a small bridge." --provider openrouter --model anthropic/claude-haiku-5.5 --endless --warmup 5 --sensor vision --video runs/bridge.mp4
```

A session that keeps the belt running across several instructions (leave out `--instructions` to type them one at a time; "clear plate" starts over):

```bash
MUJOCO_GL=egl .venv/bin/maroc-build session --provider openrouter --model anthropic/claude-haiku-5.5 --warmup 5 --sensor truth --video runs/session.mp4 --instructions "Use two blue 2x2 bricks as piers with a gap and lay a red 2x4 across them." "On top of the middle of that bridge, stack a yellow 2x2 and then a green 2x2."
```

Blueprints alone, and the 10-task benchmark (`--cache` keeps replies so a rerun costs nothing):

```bash
.venv/bin/maroc-blueprint gen "Build a three-layer tower: red at the bottom, then blue, then yellow." --provider openrouter --model qwen/qwen4-35b-a3b
```

```bash
.venv/bin/maroc-blueprint bench --provider openrouter --model anthropic/claude-haiku-5.5 --cache runs/cache/bp.sqlite
```

## Code layout

| Directory | Contents |
| --- | --- |
| `blueprint/` | Blueprint schema, validator, generator with repair loop, benchmark |
| `cell/` | The four-arm cell and the endless conveyor |
| `perception/` | Belt sensors (simulator truth, overhead RGB-D) and predicates |
| `skills/` | Belt catch, staging, picking and snapping bricks onto studs |
| `coord/` | Blackboard and the 50 Hz motion bus |
| `scheduler/` | Bill of materials, ready slots, buffers; the assembly runner and the multi-turn session |
| `sim/` | Scene, IK, collision precheck, brick physics |
| `llm/` | OpenAI-compatible and Ollama clients, SQLite reply cache |
| `viz/` | Two-camera MP4 recorder with a live overlay |
