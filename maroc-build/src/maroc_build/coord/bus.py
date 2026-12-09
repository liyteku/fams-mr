"""Concurrent 4-arm MotionBus: space-time collision precheck, critical-path yield, RRT fallback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from maroc_build.cell.conveyor import ConveyorHook
from maroc_build.config import ExecConfig
from maroc_build.coord.blackboard import ArmStatus, Blackboard
from maroc_build.perception.predicates import PredicateEngine
from maroc_build.sim.bricks import SnapHook, studded
from maroc_build.sim.collision import CollisionChecker, CollisionReport
from maroc_build.sim.ik import IKSolver
from maroc_build.sim.reach import reach_maps_for_scene
from maroc_build.sim.rrt import rrt_connect
from maroc_build.sim.scene import Scene
from maroc_build.skills.base import Outcome, Result, SkillContext, SkillGen
from maroc_build.skills.pick_place import home
from maroc_build.trace import Trace

CARRY_TILT_COS = 0.87
WAITING_AFTER = 0.4
CLAIM_FRESH = 0.5
PARK_AFTER = 0.7
PARK_RETRY = 1.0


@dataclass
class _ActiveTask:
    task_id: str
    skill: str
    gen: SkillGen
    priority: float = 0.0
    is_park: bool = False


class MotionBus:
    """Real-time multi-arm coordination bus (no static task graph or dry runs)."""

    def __init__(
        self,
        scene: Scene,
        cfg: ExecConfig | None = None,
        trace: Trace | None = None,
        conveyor_hook: Callable | None = None,
    ) -> None:
        self.scene = scene
        self.cfg = cfg or ExecConfig()
        self.trace = trace or Trace()
        self.substeps = max(1, round(self.cfg.control_dt / scene.model.opt.timestep))
        self.dt = float(self.substeps * scene.model.opt.timestep)
        self.t = 0.0

        self.reach = reach_maps_for_scene(scene)
        self.preds = PredicateEngine(scene, self.reach)
        self.checker = CollisionChecker(scene.checker_model, scene.arms)
        self.bb = Blackboard(arms={n: ArmStatus(n) for n in scene.arms})
        self.iks = {n: IKSolver(scene.model, arm) for n, arm in scene.arms.items()}

        self.snap_hook = SnapHook() if studded(scene.cfg) else None
        if conveyor_hook is not None:
            self.conveyor_hook = conveyor_hook
        elif scene.cfg.belt is not None:
            self.conveyor_hook = ConveyorHook()
        else:
            self.conveyor_hook = None

        self._tasks: dict[str, _ActiveTask] = {}
        self._denied_since: dict[str, float] = {}
        self._claims: dict[str, tuple[np.ndarray, set[int], float]] = {}
        self._idle_since: dict[str, float] = {n: 0.0 for n in scene.arms}
        self._park_after: dict[str, float] = {}
        self._last_denial_log: dict[str, float] = {}
        self._post_tick: list[Callable[[MotionBus], None]] = []
        self.denials = 0
        self.preds.update(0.0)

    def add_post_tick(self, fn: Callable[[MotionBus], None]) -> None:
        if fn not in self._post_tick:
            self._post_tick.append(fn)

    def remove_post_tick(self, fn: Callable[[MotionBus], None]) -> None:
        if fn in self._post_tick:
            self._post_tick.remove(fn)

    # --- Task control ---------------------------------------------------------

    def make_context(self, arm: str, task_id: str = "") -> SkillContext:
        return SkillContext(
            scene=self.scene,
            arm=self.scene.arms[arm],
            ik=self.iks[arm],
            preds=self.preds,
            bb=self.bb,
            motion=self,
            task_id=task_id,
        )

    def is_idle(self, arm: str) -> bool:
        """True when `arm` has no foreground task (an idle park move can be preempted)."""
        t = self._tasks.get(arm)
        return t is None or t.is_park

    def start(
        self,
        arm: str,
        task_id: str,
        skill: str,
        gen: SkillGen,
        *,
        priority: float = 0.0,
        intent: str = "",
    ) -> None:
        """Launch a cooperative skill generator on `arm`, preempting any idle park move."""
        cur = self._tasks.get(arm)
        if cur is not None:
            if not cur.is_park:
                raise RuntimeError(f"arm {arm} is already running task {cur.task_id}")
            self._cancel_park(arm)
        st = self.bb.arms[arm]
        st.state = "busy"
        st.task_id = task_id
        st.skill = skill
        st.intent = intent or f"{skill}({task_id})"
        st.priority = priority
        self._tasks[arm] = _ActiveTask(task_id=task_id, skill=skill, gen=gen, priority=priority)
        self.trace.event(self.t, "task_start", arm=arm, task=task_id, skill=skill)

    def _cancel_park(self, arm: str) -> None:
        self._tasks.pop(arm, None)
        self.release(arm)
        st = self.bb.arms[arm]
        st.state, st.task_id, st.skill, st.intent, st.priority = "idle", None, None, "", 0.0

    def _start_park(self, arm: str, reason: str = "idle") -> None:
        if arm in self._tasks:
            return
        if self.preds.held_object(arm) is not None:
            return
        q_now = self.scene.arms[arm].q(self.scene.data)
        if float(np.abs(q_now - self.scene.arms[arm].home_q).max()) < 0.06:
            return
        ctx = self.make_context(arm, task_id=f"park:{arm}")
        st = self.bb.arms[arm]
        st.state, st.task_id, st.skill, st.intent, st.priority = (
            "idle",
            f"park:{arm}",
            "park",
            f"park ({reason})",
            -1.0,
        )
        self._tasks[arm] = _ActiveTask(
            task_id=f"park:{arm}",
            skill="park",
            gen=home(ctx, speed=1.0),
            priority=-1.0,
            is_park=True,
        )

    def tick(self) -> list[tuple[str, str, Outcome]]:
        """Advance hooks, predicates, all arm generators, and one control-dt of physics."""
        if self.conveyor_hook is not None:
            self.conveyor_hook(self.scene, self.preds, self.t, self.trace)
        if self.snap_hook is not None:
            self.snap_hook(self.scene, self.t, self.trace)
        self.preds.update(self.t)

        finished: list[tuple[str, str, Outcome]] = []
        for arm in list(self.scene.arms):
            task = self._tasks.get(arm)
            if task is None:
                # Auto-park idle empty arms away from shared workspace.
                if (
                    self.cfg.concurrent
                    and self.t - self._idle_since.get(arm, self.t) >= PARK_AFTER
                    and self.t >= self._park_after.get(arm, 0.0)
                ):
                    self._start_park(arm, "idle")
                continue
            try:
                next(task.gen)
            except StopIteration as stop:
                out = stop.value if isinstance(stop.value, Outcome) else Outcome(Result.SUCCESS)
                self._tasks.pop(arm, None)
                self.release(arm)
                st = self.bb.arms[arm]
                st.state, st.task_id, st.skill, st.intent, st.priority = "idle", None, None, "", 0.0
                self._idle_since[arm] = self.t
                if task.is_park:
                    if not out.ok:
                        self._park_after[arm] = self.t + PARK_RETRY
                else:
                    self.trace.event(
                        self.t,
                        "task_end",
                        arm=arm,
                        task=task.task_id,
                        skill=task.skill,
                        result=out.result.value,
                        detail=out.detail,
                    )
                    finished.append((arm, task.task_id, out))

        for _ in range(self.substeps):
            mujoco.mj_step(self.scene.model, self.scene.data)
        self.t += self.dt
        for fn in list(self._post_tick):
            fn(self)
        return finished

    def run_single(self, arm: str, gen: SkillGen, max_s: float = 25.0) -> Outcome:
        """Convenience helper for tests: run one skill generator to completion."""
        self.start(arm, "single", "single", gen)
        t_end = self.t + max_s
        while self.t < t_end:
            for a, _, out in self.tick():
                if a == arm:
                    return out
        return Outcome(Result.TIMEOUT, f"skill on {arm} exceeded {max_s:.1f}s")

    # --- MotionService --------------------------------------------------------

    def now(self) -> float:
        return self.t

    def progress(self, arm: str, phase: str) -> None:
        self.trace.event(self.t, "progress", arm=arm, task=self.bb.arms[arm].task_id, phase=phase)

    def event(self, arm: str, kind: str, **fields) -> None:
        self.trace.event(self.t, kind, arm=arm, task=self.bb.arms[arm].task_id, **fields)

    def _reserved(self, arm: str, last: bool = False) -> list[np.ndarray]:
        s = self.bb.arms[arm]
        if not s.reserved:
            return [self.scene.arms[arm].q(self.scene.data)]
        return list(s.reserved[-1:] if last else s.reserved)

    def _held_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for a in self.scene.arms:
            objs = [o for o in self.scene.object_names() if self.preds.holding(a, o)]
            if objs:
                out[a] = objs
        return out

    def _on_step(self, arm: str) -> bool:
        t = self._tasks.get(arm)
        return t is not None and not t.is_park

    def reserve(
        self,
        arm: str,
        path: np.ndarray,
        ignore_geoms: set[int],
        duration: float | None = None,
    ) -> CollisionReport:
        data = self.scene.data
        held = self._held_map()
        timed = self.cfg.concurrent and duration is not None
        if timed:
            others = {
                o: (self._reserved(o), s.reserved_t0, s.reserved_span if s.reserved else 0.0)
                for o, s in self.bb.arms.items()
                if o != arm
            }
            report = self.checker.check_timed(
                arm,
                path,
                duration,
                self.t,
                data.qpos,
                others,
                ignore_geoms,
                held=held,
                margin=self.cfg.time_margin,
            )
        else:
            reserved = {o: self._reserved(o) for o in self.bb.arms if o != arm}
            report = self.checker.check_path(
                arm, path, data.qpos, reserved, ignore_geoms, held=held
            )

        if not report.ok:
            if self._on_step(arm):
                self._ask_idle_to_park(arm, report)
                if self.cfg.concurrent:
                    self._claims[arm] = (np.asarray(path), set(ignore_geoms), self.t)
            return self._deny(arm, report)

        if (
            self.cfg.concurrent
            and self.cfg.yield_rule != "none"
            and (winner := self._should_yield(arm, path, held))
        ):
            return self._deny(arm, CollisionReport(False, [(arm, f"yield_to:{winner}")]))

        st = self.bb.arms[arm]
        st.reserved = list(np.asarray(path, dtype=float))
        st.reserved_t0 = self.t
        st.reserved_span = float(duration) if timed and duration is not None else 0.0
        self._denied_since.pop(arm, None)
        self._claims.pop(arm, None)
        return report

    def _ask_idle_to_park(self, arm: str, report: CollisionReport) -> None:
        hit = {g.split("/", 1)[0] for pair in report.pairs for g in pair}
        for other in sorted((hit & set(self.scene.arms)) - {arm}):
            if other not in self._tasks:
                self._start_park(other, f"make_way:{arm}")

    def _geoms_of(self, arms: set[str], held: dict[str, list[str]]) -> set[int]:
        out: set[int] = set()
        for a in arms:
            out |= set(self.scene.arms[a].geom_ids)
            for obj in held.get(a, ()):
                g = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_GEOM, obj)
                if g >= 0:
                    out.add(int(g))
        return out

    def _should_yield(self, arm: str, path: np.ndarray, held: dict[str, list[str]]) -> str | None:
        since = self._denied_since.get(arm, self.t)
        if self.t - since >= self.cfg.yield_max_s:
            return None
        mine_prio = self.bb.arms[arm].priority
        data = self.scene.data
        here = [self.scene.arms[arm].q(data)]
        for other, (way, ignore, asked) in sorted(
            self._claims.items(), key=lambda kv: self._denied_since.get(kv[0], 0.0)
        ):
            if other == arm or self.t - asked > CLAIM_FRESH or not self._on_step(other):
                continue
            earlier = self._denied_since.get(other, self.t) < since
            if self.cfg.yield_rule == "critical":
                theirs_prio = self.bb.arms[other].priority
                if theirs_prio < mine_prio - 1e-9 or (
                    abs(theirs_prio - mine_prio) <= 1e-9 and not earlier
                ):
                    continue
            elif not earlier:
                continue
            rest = set(ignore) | self._geoms_of(set(self.scene.arms) - {arm, other}, held)
            if not self.checker.check_path(other, way, data.qpos, {arm: here}, rest, held=held).ok:
                continue
            if not self.checker.check_path(
                other, way, data.qpos, {arm: list(path)}, rest, held=held
            ).ok:
                return other
        return None

    def _deny(self, arm: str, report: CollisionReport) -> CollisionReport:
        self.denials += 1
        self._denied_since.setdefault(arm, self.t)
        if self.t - self._last_denial_log.get(arm, -1.0) >= 1.0:
            self._last_denial_log[arm] = self.t
            self.trace.event(self.t, "reserve_denied", arm=arm, reason=report.summary())
        return report

    def release(self, arm: str) -> None:
        self._denied_since.pop(arm, None)
        self._claims.pop(arm, None)
        st = self.bb.arms[arm]
        st.reserved = [self.scene.arms[arm].q(self.scene.data)]
        st.reserved_t0 = self.t
        st.reserved_span = 0.0

    def _probe(
        self,
        arm: str,
        path: np.ndarray,
        ignore_geoms: set[int],
        others: dict[str, np.ndarray] | None = None,
        dense: bool = True,
    ) -> CollisionReport:
        if self.cfg.concurrent:
            reserved = {o: self._reserved(o, last=True) for o in self.bb.arms if o != arm}
        else:
            reserved = {o: self._reserved(o) for o in self.bb.arms if o != arm}
        for o, q in (others or {}).items():
            reserved[o] = [np.asarray(q)]
        return self.checker.check_path(
            arm,
            np.asarray(path),
            self.scene.data.qpos,
            reserved,
            ignore_geoms,
            held=self._held_map(),
            dense=dense,
        )

    def path_clear(
        self,
        arm: str,
        path: np.ndarray,
        ignore_geoms: set[int] = frozenset(),
        others: dict[str, np.ndarray] | None = None,
    ) -> bool:
        return self._probe(arm, path, set(ignore_geoms), others).ok

    def pose_clear(
        self, arm: str, q: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> bool:
        return self.path_clear(arm, np.asarray(q)[None], ignore_geoms)

    def path_pairs(
        self, arm: str, path: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> list[tuple[str, str]] | None:
        rep = self._probe(arm, path, set(ignore_geoms), None)
        return None if rep.ok else list(rep.pairs)

    def path_hits(
        self, arm: str, path: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> set[str] | None:
        pairs = self.path_pairs(arm, path, ignore_geoms)
        return None if pairs is None else {g.split("/", 1)[0] for pair in pairs for g in pair}

    def moving_on(self, arm: str) -> bool:
        waiting = self.t - self._denied_since.get(arm, self.t) >= WAITING_AFTER
        return (arm in self._tasks) and not waiting

    def fixed_in_the_way(
        self, arm: str, q_goal: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> bool:
        q0 = self.scene.arms[arm].q(self.scene.data)
        straight = self._probe(arm, np.linspace(q0, np.asarray(q_goal, float), 12), set(ignore_geoms))
        hit = {g.split("/", 1)[0] for pair in straight.pairs for g in pair}
        return not any(a in self.scene.arms and a != arm and self.moving_on(a) for a in hit)

    def plan_around(
        self, arm: str, q_goal: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> np.ndarray | None:
        q0 = self.scene.arms[arm].q(self.scene.data)
        q_goal = np.asarray(q_goal, float)
        if not self.fixed_in_the_way(arm, q_goal, ignore_geoms):
            return None
        a = self.scene.arms[arm]
        carrying = self.preds.held_object(arm) is not None

        def valid(q: np.ndarray) -> bool:
            if carrying and self.checker.tcp_tilt_cos(arm, q) < CARRY_TILT_COS:
                return False
            return self._probe(arm, np.vstack([q0, q]), set(ignore_geoms), dense=False).ok

        seed = int(np.abs(np.round(np.concatenate([q0, q_goal]) * 1000)).sum()) % (2**31)
        return rrt_connect(q0, q_goal, valid, a.lo, a.hi, seed=seed)
