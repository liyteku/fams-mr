# MAROC-Build Architecture

## Design Goals

1. **Ultimate task**: Four fixed-base SO-ARM101 arms listen to single-turn or multi-turn natural-language instructions (Chinese/English), selectively intercept required Duplo LEGO bricks from a continuously running random conveyor belt (ignoring distractors), and collaboratively snap the requested 3D structure onto an `8x8` baseplate.
2. **Edge deployment target**: Jetson Orin Nano 8GB unified memory.
   - **Slow loop** (once per instruction): an LLM (a cloud API such as `Claude Haiku 5.5`, `Qwen4-35B-A3B` or `DeepSeek Flash`, or a local model through Ollama), returning an entity- and arm-agnostic 3D blueprint JSON.
   - **Fast loop** (50 Hz real-time): 100% local deterministic kinematics, space-time collision precheck, and reactive BOM scheduling (< 50 MB RAM, zero LLM calls, zero static full-episode dry runs).

## Workstation Geometry

All four SO-ARM101 bases are mounted on `+8 cm` pedestals (`CellConfig.base_height = 0.08 m`) with upright `TUCKED_HOME` resting poses so facing arms never collide when idle and can top-down reach **4 stacked Duplo layers** (`k = 0..3`, hover height ~`11.5 cm`):

- **Front arms (`A`, `B`)** at `(±0.15, -0.27, 0.08)` facing `+y`:
  - Catch moving bricks along the conveyor belt (`y = -0.125 m`, `speed = 0.025 m/s`) on cleanly partitioned stretches (`A: [-0.39, +0.01]`, `B: [+0.01, +0.39]`) so `A` and `B` never interfere at the midline while `B` still serves as automatic downstream fallback for any brick `A` skips or misses.
  - Place directly onto reachable front-row baseplate slots when ready, or stage aligned (`yaw = 0`) onto paired shared buffers (`A -> buf_L`, `B -> buf_R`).
- **Back arms (`C`, `D`)** at `(±0.14, +0.23, 0.08)` facing `-y`:
  - Jointly cover **100%** of the `8x8` baseplate at `(0.0, +0.035)` across all 4 layers (`≥ 22 mm` reach margin on every stud).
  - Pick staged bricks from their paired buffer (`C <- buf_L`, `D <- buf_R`) and press-snap onto ready baseplate slots.
- **Staging buffers (`buf_L`, `buf_R`)**:
  - Two completely X- and Y-disjoint `2x4`-safe diagonal spots per side at `(±0.140, +0.032)` and `(±0.212, -0.010)` (~84 mm diagonal separation, ≥ 73 mm clear of the conveyor belt edge) so open jaws on one spot can never clip a neighbouring staged brick, paired with layer-aware spot reservation so prefetching never deadlocks.

## Two-Loop Pipeline & Persistent Factory Session

```text
Human Instruction(s) (ZH / EN, single-turn or multi-turn)
        │
        ▼  [Slow Loop: 1 LLM call + deterministic validator repair (<1 ms)]
  Blueprint JSON  ──► BOM {(color, size): count}  +  Support & Jaw-Clearance DAG
  (incremental mode locks already-seated bricks on the baseplate)
        │
        ▼  [Fast Loop: 50 Hz local MotionBus + Reactive AssemblyRunner]
  EndlessConveyorHook (recyclable brick pool, instruction-agnostic random feed)
        │
        ▼
  BeltSensor.detect(t)  [SimTruthBeltSensor OR overhead RGB-D VisionBeltSensor]
        │
        ├─ Front Arms (A, B)                    ├─ Back Arms (C, D)
        │  side-aware + layer-reserved claim    │  pick from buf_L / buf_R
        │  yaw-aware belt catch (sensor track)  │  <0.8 mm align + progressive ramp snap
        │  -> direct snap OR stage on buf_L/R   │
        ▼                                       ▼
  Space-Time Collision Precheck (check_timed) + Priority Yield + RRT Fallback
        │
        ▼  [Optional Post-Tick Hook]
  VideoRecorder (dual-camera overview + workcell_top MP4 with live HUD)
```

## Key Components

- **Instruction-agnostic endless conveyor (`cell/conveyor.py:EndlessConveyorHook`)**: Pre-allocates a recyclable pool of `2x2` and `2x4` Duplo bricks suspended under the table (zero idle floor contacts). Each spawn dynamically repaints MuJoCo geom colors (`Scene.repaint_brick`), assigns random yaw & lateral offset, and automatically recycles ungrabbed, dropped, or stray bricks back into the pool for infinite operation.
- **Persistent multi-turn factory session (`scheduler/session.py:FactorySession`)**: Keeps the conveyor continuously streaming across warmup, sequential human instructions (e.g., building a bridge then adding a tower on top without moving locked bricks), and explicit plate clearing (`clear_plate`).
- **Deadlock-free layer-aware buffer reservation (`scheduler/assembly.py`)**: Reserves the final free buffer spot on each side exclusively for urgent (currently ready or lowest uncompleted layer) bricks so upper-layer prefetching never starves lower layers on complex 6–12 brick, 3–4 layer builds; also checks actual physical spot occupancy before staging.
- **Overhead RGB-D vision perception (`perception/vision_sensor.py:VisionBeltSensor`)**: Renders `belt_cam` RGB + metric depth with zero access to MuJoCo object names or ground-truth poses, masks overhanging robot arms by 3D height, runs connected components + PCA oriented bounding boxes + shaded HSV color matching, and feeds a constant-velocity multi-object tracker. `skills/belt_catch.py` plans grasp pose, yaw, and intercept timing purely from sensor tracks with occlusion dead-reckoning and tactile jaw-contact confirmation.
- **Dual-camera MP4 video recording (`viz/recorder.py:VideoRecorder`)**: Attaches via `MotionBus.add_post_tick()` to record synchronized `overview` + `workcell_top` panels with a live CJK/ASCII HUD displaying the instruction, simulation clock, slot progress, sensor mode, and per-arm intents.
