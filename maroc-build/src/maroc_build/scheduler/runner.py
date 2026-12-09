"""Event-driven reactive 4-arm conveyor-to-LEGO streaming scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field

from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.cell.conveyor import EndlessConveyorHook
from maroc_build.cell.layout import BACK_ARMS, FRONT_ARMS, buffer_for_arm, buffer_spots
from maroc_build.config import CellConfig, ExecConfig
from maroc_build.coord.bus import MotionBus
from maroc_build.perception.belt_sensor import BeltBrick, BeltSensor, SimTruthBeltSensor
from maroc_build.scheduler.assembly import (
    AssemblyState,
    InFlightCatch,
    InFlightPlace,
    StagedBrick,
    brick_key,
)
from maroc_build.sim import bricks
from maroc_build.sim.scene import Scene
from maroc_build.skills.base import Outcome, Result, SkillGen
from maroc_build.skills.belt_catch import CATCH_LEAD, CATCH_READY, belt_window, catch_from_belt
from maroc_build.skills.brick_place import place_on_studs
from maroc_build.skills.pick_place import pick, place_staging
from maroc_build.trace import Trace

CLAIM_LOOKAHEAD = 0.6     # s extra lookahead window for late-claiming
DISPATCH_PERIOD = 0.12    # s between scheduler dispatch sweeps


@dataclass
class RunResult:
    success: bool
    status: str           # "success" | "timeout" | "stalled"
    sim_time: float
    completed_slots: int
    total_slots: int
    catches_ok: int = 0
    catches_missed: int = 0
    places_ok: int = 0
    places_failed: int = 0
    denials: int = 0
    detail: str = ""
    slot_objects: dict[str, str] = field(default_factory=dict)


@dataclass
class _ArmJob:
    kind: str             # "catch_and_route" | "buffer_to_plate"
    track_id: str         # belt sensor track ID (or brick name in truth mode)
    obj_id: str           # physical MuJoCo brick name once grasped
    key: tuple[str, str]
    slot_id: str | None = None
    zone: str | None = None
    spot_idx: int | None = None


class AssemblyRunner:
    """Runs four fixed arms concurrently to catch needed bricks off the belt and build `bp`."""

    def __init__(
        self,
        scene: Scene,
        bp: Blueprint,
        *,
        cell_cfg: CellConfig | None = None,
        exec_cfg: ExecConfig | None = None,
        bus: MotionBus | None = None,
        sensor: BeltSensor | None = None,
        trace: Trace | None = None,
        precompleted: dict[str, str] | None = None,
        initial_staged: dict[str, StagedBrick] | None = None,
        endless: bool | None = None,
    ) -> None:
        self.scene = scene
        self.bp = bp
        self.cell_cfg = cell_cfg or CellConfig()
        self.exec_cfg = exec_cfg or ExecConfig()
        self.trace = trace or (bus.trace if bus is not None else Trace())
        self.bus = bus if bus is not None else MotionBus(scene, cfg=self.exec_cfg, trace=self.trace)
        self.sensor: BeltSensor = sensor or SimTruthBeltSensor(scene, self.bus.preds)
        self.endless = (
            endless if endless is not None else isinstance(self.bus.conveyor_hook, EndlessConveyorHook)
        )
        self.state = AssemblyState(
            bp,
            scene,
            self.bus.reach,
            self.cell_cfg,
            precompleted=precompleted,
            initial_staged=initial_staged,
        )
        self.windows: dict[str, tuple[float, float] | None] = {}
        for a in FRONT_ARMS:
            if a not in scene.arms:
                continue
            w = belt_window(scene, self.bus.reach[a])
            if w is None:
                self.windows[a] = None
            elif a == "A":
                self.windows[a] = (w[0], min(w[1], 0.01))
            else:
                self.windows[a] = (max(w[0], 0.01), w[1])
        self._jobs: dict[str, _ArmJob] = {}
        self._last_dispatch = self.bus.t - DISPATCH_PERIOD
        self._denials_start = self.bus.denials
        self.catches_ok = 0
        self.catches_missed = 0
        self.places_ok = 0
        self.places_failed = 0

    def _catch_and_route_gen(
        self,
        arm: str,
        target: BeltBrick,
        key: tuple[str, str],
        x_hit: float,
    ) -> SkillGen:
        """Front arm compound skill: catch moving brick -> place directly on plate if ready,
        else place cleanly onto paired staging buffer (`buf_L` / `buf_R`)."""
        ctx = self.bus.make_context(arm, task_id=f"catch:{target.obj_id}")
        out = yield from catch_from_belt(
            ctx, target.obj_id, x_hit, target=target, sensor=self.sensor
        )
        if not out.ok:
            return out
        self.catches_ok += 1

        # Resolve physical brick confirmed by jaw contact (works identically for truth & vision!).
        obj_id = out.detail or self.bus.preds.held_object(arm) or target.obj_id
        self._jobs[arm].obj_id = obj_id
        # Update key to actual held brick type in case of noisy perception.
        o_cfg = next((o for o in self.scene.cfg.objects if o.name == obj_id), None)
        if o_cfg is not None:
            actual_key = brick_key(self.scene.brick_color(obj_id), o_cfg.studs)
            key = actual_key
            self._jobs[arm].key = actual_key

        # Option 1: if a ready slot of this type is reachable right now by this front arm,
        # place directly onto the baseplate (skips buffer handoff latency!).
        direct = self.state.best_ready_slot_for(arm, key)
        if direct is not None:
            self.state.places[direct.id] = InFlightPlace(
                slot_id=direct.id,
                obj_id=obj_id,
                key=key,
                arm=arm,
                side=self.state.arm_side(arm),
            )
            self._jobs[arm].slot_id = direct.id
            self.bus.bb.arms[arm].priority = 2.0
            out_place = yield from place_on_studs(ctx, obj_id, "plate", direct.at)
            if out_place.ok:
                return out_place
            self.state.places.pop(direct.id, None)
            self._jobs[arm].slot_id = None
            self.places_failed += 1
            if not self.bus.preds.holding(arm, obj_id):
                return out_place

        # Option 2: stage onto paired buffer (buf_L for A, buf_R for B) for back arm C/D.
        zone = buffer_for_arm(arm)
        spot_idx = self.state.free_buffer_spot(zone)
        if spot_idx is None:
            return Outcome(Result.FAIL_PLACE, f"{zone} full after catching {obj_id}")
        self.state.reserved_spots[(zone, spot_idx)] = arm
        self._jobs[arm].zone = zone
        self._jobs[arm].spot_idx = spot_idx
        spot_xy = buffer_spots(self.cell_cfg, zone)[spot_idx]
        out_stage = yield from place_staging(ctx, obj_id, zone, spot_xy, target_yaw=0.0)
        return out_stage

    def _buffer_to_plate_gen(
        self,
        arm: str,
        obj_id: str,
        slot: BrickSlot,
    ) -> SkillGen:
        """Back arm compound skill: pick staged brick from paired buffer -> snap onto baseplate."""
        ctx = self.bus.make_context(arm, task_id=f"place:{slot.id}")
        if not self.bus.preds.holding(arm, obj_id):
            out_pick = yield from pick(ctx, obj_id)
            if not out_pick.ok:
                return out_pick
        return (yield from place_on_studs(ctx, obj_id, "plate", slot.at))

    def _select_belt_target(
        self, arm: str, visible: list[BeltBrick]
    ) -> tuple[BeltBrick, float] | None:
        belt = self.scene.cfg.belt
        win = self.windows.get(arm)
        if belt is None or win is None:
            return None
        lo, hi = win
        best: tuple[float, BeltBrick, float] | None = None
        for b in visible:
            if self.bus.bb.claims.get(b.obj_id) not in (None, arm):
                continue
            key = brick_key(b.color, b.studs)
            if not self.state.can_accept_catch(arm, key):
                continue
            v = b.vx if b.vx > 0.005 else belt.speed
            x_hit = max(lo + 0.02, b.x + v * (CATCH_READY + CATCH_LEAD))
            if x_hit > hi - 0.02:
                continue
            eta = (x_hit - b.x) / v
            if self.exec_cfg.claim_rule == "late" and eta > CATCH_READY + CATCH_LEAD + CLAIM_LOOKAHEAD:
                continue
            if best is None or eta < best[0]:
                best = (eta, b, x_hit)
        return None if best is None else (best[1], best[2])

    def _dispatch_back_arms(self) -> None:
        for arm in BACK_ARMS:
            if arm not in self.scene.arms or not self.bus.is_idle(arm) or arm in self._jobs:
                continue
            zone = buffer_for_arm(arm)
            for slot in self.state.ready_slots(arm):
                key = self.state.slot_key[slot.id]
                sb = self.state.available_staged(zone, key)
                if sb is None:
                    continue
                sb.assigned_to = arm
                self.state.places[slot.id] = InFlightPlace(
                    slot_id=slot.id,
                    obj_id=sb.obj_id,
                    key=key,
                    arm=arm,
                    side=self.state.arm_side(arm),
                    from_zone=sb.zone,
                    from_spot=sb.spot_idx,
                )
                self._jobs[arm] = _ArmJob(
                    kind="buffer_to_plate",
                    track_id=sb.obj_id,
                    obj_id=sb.obj_id,
                    key=key,
                    slot_id=slot.id,
                    zone=sb.zone,
                    spot_idx=sb.spot_idx,
                )
                self.bus.start(
                    arm,
                    f"place:{slot.id}",
                    "buffer_to_plate",
                    self._buffer_to_plate_gen(arm, sb.obj_id, slot),
                    priority=3.0 - 0.1 * slot.k,
                    intent=f"snap {sb.obj_id} -> {slot.id}",
                )
                break

    def _dispatch_front_arms(self) -> None:
        visible = self.sensor.detect(self.bus.t)
        # Upstream A evaluates before downstream B so A takes early/left-only bricks first.
        for arm in FRONT_ARMS:
            if arm not in self.scene.arms or not self.bus.is_idle(arm) or arm in self._jobs:
                continue
            pick_belt = self._select_belt_target(arm, visible)
            if pick_belt is None:
                continue
            b, x_hit = pick_belt
            key = brick_key(b.color, b.studs)
            if not self.bus.bb.claim(b.obj_id, arm):
                continue
            self.state.catches[b.obj_id] = InFlightCatch(
                obj_id=b.obj_id,
                key=key,
                arm=arm,
                side=self.state.arm_side(arm),
            )
            self._jobs[arm] = _ArmJob(
                kind="catch_and_route",
                track_id=b.obj_id,
                obj_id=b.obj_id,
                key=key,
            )
            self.bus.start(
                arm,
                f"catch:{b.obj_id}",
                "catch_and_route",
                self._catch_and_route_gen(arm, b, key, x_hit),
                priority=2.5,
                intent=f"catch {b.obj_id} ({key[0]} {key[1]})",
            )

    def _handle_finished(self, arm: str, out: Outcome) -> None:
        job = self._jobs.pop(arm, None)
        if job is None:
            return

        if job.kind == "catch_and_route":
            self.state.catches.pop(job.track_id, None)
            if job.zone is not None and job.spot_idx is not None:
                self.state.reserved_spots.pop((job.zone, job.spot_idx), None)
            if job.slot_id is not None:
                self.state.places.pop(job.slot_id, None)

            if out.ok and job.slot_id is not None:
                slot = self.state.slot_map[job.slot_id]
                if bricks.seated(self.scene, job.obj_id, "plate", slot.at):
                    self.state.completed[slot.id] = job.obj_id
                    self.places_ok += 1
                    self.bus.bb.release_claim(job.track_id, arm)
                    return
            if out.ok and job.zone is not None and job.spot_idx is not None:
                self.state.staged[job.obj_id] = StagedBrick(
                    obj_id=job.obj_id,
                    key=job.key,
                    zone=job.zone,
                    spot_idx=job.spot_idx,
                )
                self.bus.bb.release_claim(job.track_id, arm)
                return

            # Missed catch or failed staging: release claim so downstream arm / endless pool recover.
            self.catches_missed += 1
            self.bus.bb.release_claim(job.track_id, arm)
            return

        if job.kind == "buffer_to_plate":
            assert job.slot_id is not None
            self.state.places.pop(job.slot_id, None)
            slot = self.state.slot_map[job.slot_id]
            if out.ok and bricks.seated(self.scene, job.obj_id, "plate", slot.at):
                self.state.staged.pop(job.obj_id, None)
                self.state.completed[slot.id] = job.obj_id
                self.places_ok += 1
                return

            self.places_failed += 1
            sb = self.state.staged.get(job.obj_id)
            if sb is not None:
                sb.fail_count += 1
                still_held = self.bus.preds.holding(arm, job.obj_id)
                still_in_buf = job.zone is not None and self.bus.preds.in_zone(job.obj_id, job.zone)
                if sb.fail_count <= 2 and (still_held or still_in_buf):
                    sb.assigned_to = None
                else:
                    self.state.staged.pop(job.obj_id, None)

    def _stream_exhausted(self) -> bool:
        if self.endless:
            return False
        belt = self.scene.cfg.belt
        if belt is None:
            return True
        if belt.spawns and self.bus.t < max(sp.t for sp in belt.spawns) + 1.0:
            return False
        if self._jobs or self.state.staged:
            return False
        return not self.sensor.detect(self.bus.t)

    def run(self, max_time: float | None = None) -> RunResult:
        """Execute the streaming assembly until complete, stalled, or `max_time` budget elapses."""
        budget = max_time if max_time is not None else self.exec_cfg.max_time
        t_start = self.bus.t
        deadline = t_start + budget
        while self.bus.t < deadline:
            if self.state.is_done() and not self._jobs:
                return RunResult(
                    success=True,
                    status="success",
                    sim_time=round(self.bus.t - t_start, 2),
                    completed_slots=len(self.state.completed),
                    total_slots=len(self.bp.slots),
                    catches_ok=self.catches_ok,
                    catches_missed=self.catches_missed,
                    places_ok=self.places_ok,
                    places_failed=self.places_failed,
                    denials=self.bus.denials - self._denials_start,
                    slot_objects=dict(self.state.completed),
                )

            if self.bus.t - self._last_dispatch >= DISPATCH_PERIOD:
                self._last_dispatch = self.bus.t
                self._dispatch_back_arms()
                self._dispatch_front_arms()

            for arm, _, out in self.bus.tick():
                self._handle_finished(arm, out)

            if self._stream_exhausted():
                return RunResult(
                    success=self.state.is_done(),
                    status="success" if self.state.is_done() else "stalled",
                    sim_time=round(self.bus.t - t_start, 2),
                    completed_slots=len(self.state.completed),
                    total_slots=len(self.bp.slots),
                    catches_ok=self.catches_ok,
                    catches_missed=self.catches_missed,
                    places_ok=self.places_ok,
                    places_failed=self.places_failed,
                    denials=self.bus.denials - self._denials_start,
                    detail="conveyor stream exhausted before all slots completed",
                    slot_objects=dict(self.state.completed),
                )

        return RunResult(
            success=self.state.is_done(),
            status="success" if self.state.is_done() else "timeout",
            sim_time=round(self.bus.t - t_start, 2),
            completed_slots=len(self.state.completed),
            total_slots=len(self.bp.slots),
            catches_ok=self.catches_ok,
            catches_missed=self.catches_missed,
            places_ok=self.places_ok,
            places_failed=self.places_failed,
            denials=self.bus.denials - self._denials_start,
            detail=f"reached max_time={budget:.1f}s",
            slot_objects=dict(self.state.completed),
        )
