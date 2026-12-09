"""Persistent multi-turn factory session: continuous random conveyor + on-demand instructions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from maroc_build.blueprint.generator import GenerationResult, generate_blueprint
from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.cell.conveyor import EndlessConveyorConfig, EndlessConveyorHook
from maroc_build.cell.layout import build_endless_cell
from maroc_build.config import CellConfig, ExecConfig
from maroc_build.coord.bus import MotionBus
from maroc_build.llm.base import LLMClient
from maroc_build.perception.belt_sensor import BeltSensor, SimTruthBeltSensor
from maroc_build.scheduler.assembly import StagedBrick
from maroc_build.scheduler.runner import AssemblyRunner, RunResult
from maroc_build.sim import bricks
from maroc_build.sim.scene import build_scene
from maroc_build.trace import Trace
from maroc_build.viz.recorder import VideoRecorder

_CLEAR_KEYWORDS = ("清空", "清盘", "重来", "重新开始", "clear plate", "reset plate", "start over")


@dataclass
class TurnResult:
    instruction: str
    cleared: bool = False
    gen: GenerationResult | None = None
    run: RunResult | None = None
    total_placed_slots: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        if self.error:
            return False
        if self.run is not None:
            return self.run.success
        return self.cleared


@dataclass
class SessionStatus:
    turns: int = 0
    sim_time: float = 0.0
    placed_slots: int = 0
    total_spawned: int = 0
    total_recycled: int = 0
    history: list[TurnResult] = field(default_factory=list)


class FactorySession:
    """Long-running 4-arm LEGO workstation with an instruction-agnostic endless conveyor.

    - The conveyor continuously feeds random bricks from a recyclable pool regardless of
      whether an instruction is active.
    - Humans can issue one or multiple sequential natural-language instructions; each new
      blueprint builds cleanly alongside or on top of already-seated bricks on the plate
      (or clears the plate on request).
    """

    def __init__(
        self,
        *,
        cell_cfg: CellConfig | None = None,
        exec_cfg: ExecConfig | None = None,
        conveyor_cfg: EndlessConveyorConfig | None = None,
        pool_2x2: int = 12,
        pool_2x4: int = 12,
        sensor: BeltSensor | None = None,
        sensor_mode: str = "truth",
        trace: Trace | None = None,
        video_path: str | Path | None = None,
        video_fps: int = 20,
        video_speed: float = 2.5,
    ) -> None:
        self.cell_cfg = cell_cfg or CellConfig()
        self.exec_cfg = exec_cfg or ExecConfig(max_time=240.0)
        self.conveyor_cfg = conveyor_cfg or EndlessConveyorConfig()
        self.trace = trace or Trace()

        scene_cfg = build_endless_cell(
            cfg=self.cell_cfg, pool_2x2=pool_2x2, pool_2x4=pool_2x4
        )
        self.scene = build_scene(scene_cfg)
        self.conveyor = EndlessConveyorHook(self.conveyor_cfg)
        self.bus = MotionBus(
            self.scene,
            cfg=self.exec_cfg,
            trace=self.trace,
            conveyor_hook=self.conveyor,
        )
        self.sensor_mode = sensor_mode
        if sensor is not None:
            self.sensor: BeltSensor = sensor
        elif sensor_mode == "vision":
            from maroc_build.perception.vision_sensor import VisionBeltSensor

            self.sensor = VisionBeltSensor(self.scene)
        else:
            self.sensor = SimTruthBeltSensor(self.scene, self.bus.preds)

        self.placed_slots: list[BrickSlot] = []
        self.slot_objects: dict[str, str] = {}
        self.staged: dict[str, StagedBrick] = {}
        self.history: list[TurnResult] = []
        self._active_runner: AssemblyRunner | None = None

        self.recorder: VideoRecorder | None = None
        if video_path is not None:
            self.recorder = VideoRecorder(
                self.scene,
                video_path,
                fps=video_fps,
                speed=video_speed,
                status_fn=self._hud_status,
            )
            self.recorder.set_banner(
                "MAROC-Build: Endless Conveyor Standby",
                sensor_label="VISION" if sensor_mode == "vision" else "TRUTH",
            )
            self.bus.add_post_tick(self.recorder.on_tick)

    def _hud_status(self) -> dict[str, str]:
        if self._active_runner is not None:
            done = len(self._active_runner.state.completed)
            total = len(self._active_runner.bp.slots)
            return {"progress": f"Slots: {done}/{total}"}
        return {"progress": f"Seated: {len(self.placed_slots)}"}

    def warmup(self, seconds: float = 6.0) -> None:
        """Run the endless random conveyor while all four arms remain tucked at home."""
        if self.recorder is not None:
            self.recorder.set_banner(
                "Endless Conveyor Running — Waiting for Instruction...",
                sensor_label="VISION" if self.sensor_mode == "vision" else "TRUTH",
            )
        t_end = self.bus.t + seconds
        while self.bus.t < t_end:
            self.bus.tick()

    def clear_plate(self) -> int:
        """Unlatch and recycle all placed plate bricks and staged buffer bricks back to pool."""
        to_recycle = set(self.slot_objects.values()) | set(self.staged.keys())
        count = self.conveyor.recycle_objects(self.scene, to_recycle, t=self.bus.t, trace=self.trace)
        self.placed_slots.clear()
        self.slot_objects.clear()
        self.staged.clear()
        self.trace.event(self.bus.t, "plate_cleared", recycled=count)
        return count

    def execute_blueprint(
        self,
        bp: Blueprint,
        *,
        max_time: float | None = None,
        instruction: str = "",
        settle_s: float = 1.6,
    ) -> RunResult:
        """Assemble `bp` on the live running endless-conveyor session."""
        if self.recorder is not None:
            title = instruction.strip() or bp.name
            self.recorder.set_banner(
                f"Build: {title}",
                sensor_label="VISION" if self.sensor_mode == "vision" else "TRUTH",
            )
        # Keep only physically intact staged bricks from previous turns.
        valid_staged = {
            obj_id: StagedBrick(
                obj_id=sb.obj_id,
                key=sb.key,
                zone=sb.zone,
                spot_idx=sb.spot_idx,
            )
            for obj_id, sb in self.staged.items()
            if self.bus.preds.in_zone(obj_id, sb.zone)
        }
        runner = AssemblyRunner(
            self.scene,
            bp,
            cell_cfg=self.cell_cfg,
            exec_cfg=self.exec_cfg,
            bus=self.bus,
            sensor=self.sensor,
            trace=self.trace,
            precompleted=self.slot_objects,
            initial_staged=valid_staged,
            endless=True,
        )
        self._active_runner = runner
        try:
            res = runner.run(max_time=max_time)
        finally:
            self._active_runner = None

        # Persist completed slots and surviving staged bricks for subsequent turns.
        self.placed_slots = [s for s in bp.slots if s.id in res.slot_objects]
        self.slot_objects = dict(res.slot_objects)
        self.staged = {
            obj_id: sb
            for obj_id, sb in runner.state.staged.items()
            if obj_id not in set(self.slot_objects.values())
        }

        # Let arms tuck smoothly back to home while the endless conveyor continues streaming.
        t_settle = self.bus.t + settle_s
        while self.bus.t < t_settle:
            self.bus.tick()
        return res

    def execute_instruction(
        self,
        instruction: str,
        client: LLMClient,
        *,
        max_time: float | None = None,
    ) -> TurnResult:
        """Process one natural-language human turn on the live running workstation."""
        text = instruction.strip()
        lower = text.lower()
        wants_clear = any(k in lower for k in _CLEAR_KEYWORDS)
        cleared = False
        if wants_clear:
            self.clear_plate()
            cleared = True
            # If the instruction is ONLY a clear command (very short, no build request), stop here.
            if len(text) <= 12 and not any(w in lower for w in ("搭", "建", "砌", "拼", "build", "make", "add")):
                tr = TurnResult(instruction=text, cleared=True, total_placed_slots=0)
                self.history.append(tr)
                return tr

        plate_pos = (
            self.cell_cfg.plate_xy[0],
            self.cell_cfg.plate_xy[1],
            bricks.PLATE_HALF_THICK,
        )
        gen = generate_blueprint(
            client,
            text,
            plate_studs=self.cell_cfg.plate_studs,
            max_layers=self.cell_cfg.max_layers,
            allowed_colors=self.conveyor_cfg.palette,
            reach_maps=self.bus.reach,
            plate_pos=plate_pos,
            existing_slots=tuple(self.placed_slots),
        )
        if not gen.ok or gen.blueprint is None:
            tr = TurnResult(
                instruction=text,
                cleared=cleared,
                gen=gen,
                total_placed_slots=len(self.placed_slots),
                error="; ".join(gen.errors) or "blueprint generation failed",
            )
            self.history.append(tr)
            return tr

        run = self.execute_blueprint(gen.blueprint, max_time=max_time, instruction=text)
        tr = TurnResult(
            instruction=text,
            cleared=cleared,
            gen=gen,
            run=run,
            total_placed_slots=len(self.placed_slots),
            error="" if run.success else (run.detail or run.status),
        )
        self.history.append(tr)
        return tr

    def status(self) -> SessionStatus:
        return SessionStatus(
            turns=len(self.history),
            sim_time=round(self.bus.t, 2),
            placed_slots=len(self.placed_slots),
            total_spawned=self.conveyor.total_spawned,
            total_recycled=self.conveyor.total_recycled,
            history=list(self.history),
        )

    def close(self) -> None:
        if self.recorder is not None:
            self.bus.remove_post_tick(self.recorder.on_tick)
            self.recorder.close()
        close_fn = getattr(self.sensor, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> FactorySession:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
