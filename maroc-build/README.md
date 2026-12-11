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

## Single-arm recovery experiment

The offline experiment compares three interventions for a loose brick resting near a target slot. Arm C presses the brick with its closed jaws, re-grasps and aligns it, or moves it to a buffer and installs a matching staged spare. Each intervention starts from the same simulated state. The experiment uses the existing SO101 assets and requires no LLM.

```bash
.venv/bin/python -m maroc_build.experiments.recovery run --out runs/recovery --train-cases 128 --test-cases 64 --seed 20261211
.venv/bin/python -m maroc_build.experiments.recovery predict --model runs/recovery/model.json --length-studs 4 --dx-mm 3 --dy-mm 1 --yaw-deg 5
```

The run uses a fresh output directory and fits a seven-nearest-neighbors skill-effect model. Inputs are brick footprint, lateral offset and yaw measured from simulator poses after settling. Initial offsets have uniform radius from 0 to 12 mm and uniform direction, yaw ranges from −15° to 15°, and brick footprints alternate between 2×2 and 4×2. Train and test use independent random streams over this same distribution. Each group of three interventions stays within one split. The 45-second budget per action includes physical arm motion. Completed actions receive a further 0.2 seconds to settle.

- `trials.jsonl` records prescribed and observed offsets, initial-state hashes, controller return codes, physical terminal states and elapsed simulation time. A successful recovery requires a brick seated at the requested slot and both bricks clear of the jaws.
- `model.json` stores the training observations and the paired outcomes used at inference. State frequencies are empirical estimates from up to seven same-size neighbors. Small neighborhoods can give estimates of zero or one.
- `decisions.jsonl` records predictions and choices for each held-out start. `report.json` compares outcome probabilities and duration predictions against action averages, and compares action selection against fixed actions, a geometry rule, and the best action in hindsight. Selection minimizes expected duration plus a 45-second penalty for an unsuccessful recovery. The penalty expresses an experimental preference. The bootstrap interval resamples paired test conditions.

The scope is one fixed slot, a spare already in reach, ideal pose observations, and the simulator's threshold-based latch. Initialization represents a released, unlatched brick. A partly engaged physical joint, naturally occurring failure frequencies, sensor errors and hardware timings require real measurements. A hardware calibration study can repeat matched starting poses, randomize intervention order, and score final seating independently after release.

### Reference run

With seed 20261211, MuJoCo 3.17.0 and NumPy 2.5.5, the run used 128 training starts and 64 held-out starts, each with all three interventions. Times below are simulated recovery time averaged over every test start, including unsuccessful presses.

| Choice on each held-out start | Correctly seated | Mean time (s) |
| --- | ---: | ---: |
| Always press | 17/64 | 4.679 |
| Always re-grasp and align | 64/64 | 5.351 |
| Always replace | 64/64 | 9.801 |
| Learned nearest-neighbors model | 64/64 | 5.191 |
| Press inside the simulator's XY/yaw tolerances, otherwise re-align | 64/64 | 5.123 |

The geometry rule selected the lowest realized cost on all 64 test starts. The learned model selected five extra re-alignments and added 0.069 s on average (paired bootstrap 95% interval 0.017 to 0.138 s). Its multiclass Brier score was 0.022 versus 0.132 for the action-only predictor, and its duration mean absolute error was 0.147 s versus 0.245 s. All observed test endpoints were either seated or unseated. These results support the geometry rule for this simulated contact model. The recoverability of a partly engaged physical joint and the value of replacing a damaged part are open experimental questions.

### Active probing and recovery in a two-stud fixture

The fixture models a planar cross-section with x, z and pitch motion, tapered studs, four elastic socket walls and a force-limited virtual gripper. The upper part approaches from 15 mm, raised further if needed to clear both studs by at least 1 mm. The simulator checks the lowest corners of all moving boxes and rejects any initial contacts. The smallest initial gap across 3,472 retained starts in the two runs was 2.04 mm.

**Functional test.** After 400 ms of pressing and 300 ms of release, a separate copy receives 0.25 N upward for 80 ms. Full seating requires both vertical insertion depths ≥3.9 mm, absolute centre offset ≤0.6 mm, absolute pitch ≤2° at every 5 ms sample, and vertical travel ≤0.2 mm over the proof. The count of contacting faces is diagnostic. A one-sided hold has one loaded socket at depth ≥2.5 mm and a depth difference ≥1 mm through the final 25 ms. A separate stepped pull increases from 0.25 to 4 N in 0.25 N steps every 15 ms. `withdrawal_n` is the applied step at complete clearance, with null for censoring at the cap. These are simulated dynamic loads. The pose and retention tolerances need physical calibration.

**Paired trials.** Starts already passing the functional test are counted and excluded from recovery training and evaluation. The policy observes 80 pairs of plate force in N and relative gripper travel in mm from the first press, with 0.05 N and 0.05 mm resolution. At the same released state the passive branch proceeds immediately. The active branch applies a 0.30 N upward pulse for 20 ms, commands +0.35 mm, −0.35 mm and zero lateral offset for 40 ms each under a 0.20 mm downward preload, then releases for 60 ms. The 28 additional pairs cover the first 140 ms. Each branch replays press, realign and replace from its own saved integration state. The probe can change the ensuing motion. A blind control executes that same probe and trains on its outcomes using only initial observations. The functional-test copy and its withdrawal measurements never enter the policy inputs.

**Sampling and scoring.** The initial run used 1,120 training starts and 305 validation starts after screening. A family groups the matched, socket-spacing, base-spacing and clearance-fit variants at one pose. Independent targeted families require one-sided engagement both at release and on the diagnostic pull. These are enriched challenges, so the observed proportions do not estimate factory failure rates. Separate test strata cover offsets ≥1.8 mm, loaded stalls and unseen feature vectors. Extrapolation uses 28°–34° absolute initial pitch, beyond training at ≤27°.

The outcome model learns the joint distribution of the three endpoints. It minimizes expected recovery duration with assumed charges of 1 s per swap and 5 s per failure. The physical probe costs 0.20 s. Every score includes failures. The report also rescores fixed choices under alternative charges. The direct classifier and depth-two rule predict the first successful action in the order press, realign, replace on recoverable training cases. A direct cost regressor predicts the three realized costs. Forests use 160 trees and choose leaf size from 2, 6 and 12 on validation cost. The first confidence-margin gate chose to skip all probes. The subsequent selective gate regresses net savings from probing using five-fold out-of-family training decisions. Each comparator learns its own gate. All gate inputs precede the probe.

### Independent confirmation

After the first evaluation, the selective gate and existing models were assessed on fresh families with seed 821507. Of 976 starts, 42 already passed the proof. Each cell shows seated starts and mean cost in equivalent seconds.

| Policy | In range (471) | High tilt (319) | Stable one-sided (144) |
| --- | ---: | ---: | ---: |
| Always realign | 297 / 3.177 | 209 / 3.054 | 134 / 1.677 |
| Always replace | 320 / 3.933 | 224 / 3.819 | 137 / 2.573 |
| Selective depth-two rule | 295 / 3.130 | 209 / 3.054 | 132 / 1.601 |
| Selective direct action classifier | 294 / 3.144 | 209 / 3.054 | 130 / 1.642 |
| Selective direct cost regressor | 307 / 3.081 | 210 / 3.076 | 136 / 1.546 |
| Outcome model, no probe | 301 / 3.106 | 209 / 3.067 | 135 / 1.606 |
| Outcome model, always probe | 313 / 3.175 | 215 / 3.192 | 137 / 1.552 |
| Outcome model, blind probe | 307 / 3.288 | 209 / 3.304 | 136 / 1.736 |
| Outcome model, selective probe | 305 / 3.088 | 211 / 3.069 | 135 / 1.574 |

The selective outcome model probed 64, 52 and 43 starts respectively. In range, it reduced mean cost by 0.018 s relative to no probe (paired family bootstrap 95% interval for the difference −0.055 to +0.013 s). On one-sided starts, it saved 0.032 s (−0.057 to −0.006 s) at the same seating count. On those starts the direct classifier selected the least-effort success more often (90/137 versus 74/137). The direct cost regressor remained competitive across all three strata. Intervals resample 5,000 sets of families with trained models fixed.

Numerical sensitivity was checked by halving the integration step from 0.25 to 0.125 ms in 48 starts per confirmation stratum. Among 142 starts eligible for recovery at both steps, 17 of 852 paired action outcomes switched success status. Four of 48 targeted one-sided starts lost that classification. Reported probabilities and costs are specific to this fixture, proof definition and idealized exchange.

### Reproduction

Run from `maroc-build` with new output paths. Collection uses the MuJoCo environment. The training and prediction commands use Python with NumPy, scikit-learn and joblib (reference scikit-learn 1.9.0). The earlier v1 benchmarks used different initialization and contact labels.

```bash
PYTHONPATH=src .venv/bin/python -m maroc_build.experiments.contact_recovery --out runs/contact-fixture-v2
PYTHONPATH=src .venv/bin/python -m maroc_build.experiments.active_contact --workers 8 --out runs/active-contact-v2
PYTHONPATH=src .venv/bin/python -m maroc_build.experiments.active_contact --workers 8 --seed 821507 --holdout-only --out runs/active-confirm-v2
PYTHONPATH=src python -m maroc_build.experiments.active_model train --dataset runs/active-contact-v2 --holdout runs/active-confirm-v2 --out runs/active-selective-v2
PYTHONPATH=src python -m maroc_build.experiments.active_model predict --model runs/active-selective-v2/model.joblib --signals runs/active-selective-v2/example-signals.json
```

If the first call requests a probe, repeat it with `--probe runs/active-selective-v2/example-probe_signals.json`. Each input is a JSON array of force/travel pairs with travel zeroed at the first sample of that recording. For a new trial, supply the actual measured probe sequence. The default mode uses predicted savings. Modes `always`, `never` and `adaptive` provide the fixed controls and original margin gate. The `confirmation` section of `report.json` contains the fresh evaluation. In `decisions.jsonl`, confirmation group names begin with `confirm-`.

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
