"""A live open table: the cell, the things on it, and the
instructions given to it, one after another, as in a demo.

People put things down and take them away between instructions; the scene
is rebuilt each time (MjSpec), and everything that was there before keeps
its state: arms, carriages, grippers and the things not touched. An
instruction is planned (L3: the LLM writes the plan; B4: the LLM writes
down what is asked, code plans) and carried out concurrently, in a thread
of its own, at about real time, while the renderer draws what it does.
"""

from __future__ import annotations

import io
import math
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import mujoco
import numpy as np

from maroc.agents.rule import RulePolicy
from maroc.coord.executor import Coordinator
from maroc.opentable import objects as O
from maroc.opentable.cell import region_of, regions, scene_config
from maroc.opentable.layout import CellParams
from maroc.orchestrator.checks import World
from maroc.orchestrator.planner import PlanningFailed
from maroc.perception.predicates import PredicateEngine
from maroc.sim.reach import reach_maps_for_scene
from maroc.sim.scene import BoxObject, Fixture, Scene, Zone, build_scene
from maroc.trace import Trace

SETTLE_S = 0.6        # s of physics after the scene changes, for things to come to rest
SEARCH_S = 90.0       # s B4's search goes on ordering choices once one fits (TranslatePlanner)
MIN_APART = 0.012     # m between the footprints of two things put down
STEP_EVENTS = ("travel", "skill_start", "skill_end", "handover", "retry", "escalation",
               "make_way", "replan", "plan_accepted", "plan_rejected", "episode_end")


@dataclass
class Command:
    text: str
    planner: str
    status: str = "planning"           # planning | running | done | failed
    plan: list[str] = field(default_factory=list)
    understood: list[str] = field(default_factory=list)   # what B4 wrote down, in words
    detail: str = ""
    started: float = field(default_factory=time.time)
    sim_time: float = 0.0
    planning_s: float = 0.0
    log: list[dict] = field(default_factory=list)


class OpenTable:
    def __init__(self, params: CellParams = CellParams(), llm=None, speed: float = 1.0):
        self.params = params
        self.llm = llm
        self.speed = speed             # sim seconds per wall second while executing
        self.things: list = []         # BoxObjects, Fixtures and trays (Zones)
        self.lock = threading.RLock()  # guards the scene against rebuilds while drawing
        self.scene: Scene = build_scene(scene_config(params))
        self.t = 0.0                   # sim time of the table, across instructions
        self.busy = False
        self.command: Command | None = None
        self.history: list[Command] = []
        self.listeners: list[Callable[[dict], None]] = []
        self._stop = threading.Event()
        self._draw = mujoco.MjData(self.scene.model)
        self._look = self._look_model = None
        self._coord: Coordinator | None = None   # the run under way, if any
        self._snap = self.scene.data.qpos.copy()
        self._settle(SETTLE_S)

    # --- what is on the table ------------------------------------------------
    def names(self) -> set[str]:
        return {t.name for t in self.things}

    def describe(self) -> dict[str, Any]:
        """For the page: the cell, the regions, the things and where they are."""
        with self.lock:
            m = self.scene.model
            # Where things are as last published (the run steps the physics
            # in its own thread): the snapshot, through the kinematics.
            if self._look is None or self._look_model is not m:
                self._look, self._look_model = mujoco.MjData(m), m
            d = self._look
            d.qpos[:] = self._snap
            mujoco.mj_kinematics(m, d)
            preds = self._coord.preds if self._coord is not None else \
                PredicateEngine(self.scene, {})
            things = []
            for t in self.things:
                kind = O.kind_of(t.name)
                if isinstance(t, BoxObject):
                    p = d.xpos[m.body(t.name).id]
                    held = [a for a in self.scene.arms if _holding(preds, a, t.name)]
                    role = "object"
                elif isinstance(t, Fixture):
                    p, held, role = t.pos, [], "fixture"
                else:
                    p, held, role = (*t.center, 0.0), [], "tray"
                rgba = t.rgba or (0.5, 0.5, 0.5, 1.0)
                yaw = 0.0
                if isinstance(t, BoxObject):
                    R = d.xmat[m.body(t.name).id].reshape(3, 3)
                    yaw = math.atan2(R[1, 0], R[0, 0])
                things.append({"shape": _shape(t), "half": _half(t),
                               "rgb": [round(float(c), 3) for c in rgba[:3]],
                               "yaw": round(yaw, 3), "label": t.label if hasattr(t, "label") else "",
                               "name": t.name, "kind": kind, "role": role,
                               "x": round(float(p[0]), 3), "y": round(float(p[1]), 3),
                               "z": round(float(p[2]), 3), "held_by": held,
                               "region": region_of(self.params, p[:2])})
            arms = {a: {"x": round(arm.mount.pos[0] + arm.slide(d), 3), "rail": arm.rail}
                    for a, arm in self.scene.arms.items()}
        ax, ay = self.params.area
        cfg = self.scene.cfg
        return {"things": things, "arms": arms, "busy": self.busy, "t": round(self.t, 2),
                "area": [ax, ay], "regions": [{"name": z.name, "center": z.center,
                                               "half": z.half_size}
                                              for z in regions(self.params)],
                "cell": {"depth": self.params.depth, "height": self.params.height,
                         "half_run": self.params.half_run,
                         "table": list(cfg.table_half_size),
                         "rails": [{"name": r.name, "y": r.y, "x_min": r.x_min,
                                    "x_max": r.x_max} for r in cfg.rails]},
                "llm": f"{self.llm.provider}:{self.llm.model}" if self.llm else None,
                "speed": self.speed,
                "kinds": {k: {"zh": v.zh, "role": v.role, "label": v.label}
                          for k, v in O.KINDS.items()},
                "sizes": {k: {"shape": v.shape, "half": list(v.half)} for k, v in O.KINDS.items()},
                "colours": list(O.COLOURS), "colours_zh": O.COLOUR_ZH,
                "command": self._command_dict(self.command),
                "history": [self._command_dict(c) for c in self.history[-8:]]}


    def free_at(self, kind: str | None, x: float, y: float, ignore: str | None = None,
                thing=None) -> str | None:
        """Why a thing of `kind` (or this `thing`) cannot go down at (x, y),
        or None."""
        ax, ay = self.params.area
        if thing is None:
            thing = O.make(kind, "red", x, y, "probe")
        if isinstance(thing, Zone):
            hx, hy = thing.half_size
            if not (abs(x) <= ax - hx and abs(y) <= ay - hy):
                return "超出任务区"
            return None
        r = O.footprint_of(thing)
        if not (abs(x) <= ax - r and abs(y) <= ay - r):
            return "超出任务区"
        d, m = self.scene.data, self.scene.model
        for t in self.things:
            if t.name == ignore or isinstance(t, Zone):
                continue
            p = d.xpos[m.body(t.name).id] if isinstance(t, BoxObject) else t.pos
            if math.hypot(x - p[0], y - p[1]) < r + O.footprint_of(t) + MIN_APART:
                return f"离 {t.name} 太近"
        return None

    def add(self, kind: str, colour: str, x: float, y: float, yaw: float = 0.0,
            name: str | None = None) -> str:
        """Put a thing down; returns its name. Not while an instruction runs."""
        if kind not in O.KINDS:
            raise ValueError(f"不认识的物品种类 {kind}")
        if colour not in O.COLOURS:
            raise ValueError(f"不认识的颜色 {colour}")
        with self.lock:
            if self.busy:
                raise RuntimeError("机械臂正在工作，请等它们做完")
            if (why := self.free_at(kind, x, y)) is not None:
                raise ValueError(why)
            name = name or O.new_name(kind, colour, self.names())
            self.things.append(O.make(kind, colour, x, y, name, yaw))
            self._rebuild()
        self._emit({"type": "scene", "what": "added", "name": name})
        return name

    def add_custom(self, label: str, shape: str, dims_cm, colour: str, x: float, y: float,
                   movable: bool | None = None) -> str:
        """Put down something not in the catalogue (objects.custom): what
        people call it is its label; its name is thing_<n>. Returns the name."""
        label = " ".join(str(label).split())[:40]
        if not label:
            raise ValueError("请写一句它是什么")
        if colour not in O.COLOURS:
            raise ValueError(f"不认识的颜色 {colour}")
        with self.lock:
            if self.busy:
                raise RuntimeError("机械臂正在工作，请等它们做完")
            n = 1
            while f"thing_{n}" in self.names():
                n += 1
            thing = O.custom(f"thing_{n}", label, shape, dims_cm, colour, x, y, movable)
            if (why := self.free_at(None, x, y, thing=thing)) is not None:
                raise ValueError(why)
            self.things.append(thing)
            self._rebuild()
        self._emit({"type": "scene", "what": "added", "name": thing.name})
        return thing.name

    def remove(self, name: str) -> None:
        with self.lock:
            if self.busy:
                raise RuntimeError("机械臂正在工作，请等它们做完")
            t = next((t for t in self.things if t.name == name), None)
            if t is None:
                raise ValueError(f"桌上没有 {name}")
            preds = PredicateEngine(self.scene, {})
            if isinstance(t, BoxObject) and any(_holding(preds, a, name) for a in self.scene.arms):
                raise ValueError(f"{name} 正被机械臂拿着")
            self.things.remove(t)
            self._rebuild()
        self._emit({"type": "scene", "what": "removed", "name": name})

    def move(self, name: str, x: float, y: float) -> None:
        """Pick a thing up by hand and put it down elsewhere."""
        with self.lock:
            if self.busy:
                raise RuntimeError("机械臂正在工作，请等它们做完")
            i = next((i for i, t in enumerate(self.things) if t.name == name), None)
            if i is None:
                raise ValueError(f"桌上没有 {name}")
            t = self.things[i]
            if (why := self.free_at(None, x, y, ignore=name, thing=t)) is not None:
                raise ValueError(why)
            if isinstance(t, BoxObject):
                self.things[i] = replace(t, pos=(x, y, t.half_size[2]), yaw=0.0)
                self._rebuild(moved={name})
            elif isinstance(t, Fixture):
                self.things[i] = replace(t, pos=(x, y, t.pos[2]))
                self._rebuild()
            else:
                self.things[i] = replace(t, center=(x, y))
                self._rebuild()
        self._emit({"type": "scene", "what": "moved", "name": name})

    def clear(self) -> None:
        with self.lock:
            if self.busy:
                raise RuntimeError("机械臂正在工作，请等它们做完")
            self.things = []
            self._rebuild()
        self._emit({"type": "scene", "what": "cleared"})

    def _rebuild(self, moved: set[str] = frozenset()) -> None:
        """Build the scene again with self.things, carrying over the state of
        every joint and actuator that is still there (by name), except the
        things just moved by hand."""
        old = self.scene
        cfg = scene_config(self.params, tuple(self.things))
        new = build_scene(cfg)
        om, od, nm, nd = old.model, old.data, new.model, new.data
        for j in range(nm.njnt):
            name = nm.joint(j).name
            if not name or name.split("/")[0] in moved:
                continue
            oj = mujoco.mj_name2id(om, mujoco.mjtObj.mjOBJ_JOINT, name)
            if oj < 0:
                continue
            n = {0: 7, 1: 4, 2: 1, 3: 1}[int(nm.jnt_type[j])]
            nv = {0: 6, 1: 3, 2: 1, 3: 1}[int(nm.jnt_type[j])]
            a, b = nm.jnt_qposadr[j], om.jnt_qposadr[oj]
            nd.qpos[a:a + n] = od.qpos[b:b + n]
            a, b = nm.jnt_dofadr[j], om.jnt_dofadr[oj]
            nd.qvel[a:a + nv] = od.qvel[b:b + nv]
        for i in range(nm.nu):
            oi = mujoco.mj_name2id(om, mujoco.mjtObj.mjOBJ_ACTUATOR, nm.actuator(i).name)
            if oi >= 0:
                nd.ctrl[i] = od.ctrl[oi]
        # Bricks snapped together stay so (sim/bricks.py), unless one of the
        # two (a brick or a baseplate) was just moved by hand.
        for e in range(nm.neq):
            name = nm.equality(e).name
            if not name.startswith("latch:") or set(name.split(":")[1:]) & set(moved):
                continue
            oe = mujoco.mj_name2id(om, mujoco.mjtObj.mjOBJ_EQUALITY, name)
            if oe >= 0:
                nm.eq_data[e] = om.eq_data[oe]
                nd.eq_active[e] = od.eq_active[oe]
        mujoco.mj_forward(nm, nd)
        self.scene = new
        self._draw = mujoco.MjData(nm)
        self._snap = nd.qpos.copy()
        self._settle(SETTLE_S)

    def _settle(self, seconds: float) -> None:
        m, d = self.scene.model, self.scene.data
        for _ in range(int(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self._snap = d.qpos.copy()

    # --- instructions ----------------------------------------------------------
    def instruct(self, text: str, planner: str = "translate") -> Command:
        """Plan and carry out an instruction in a thread of its own."""
        with self.lock:
            if self.busy:
                raise RuntimeError("上一条指令还在执行")
            self.busy = True
            cmd = Command(text, planner)
            self.command = cmd
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()
        self._emit({"type": "command", "status": "planning", "text": text})
        return cmd

    def stop(self) -> None:
        self._stop.set()

    def _world(self, scene: Scene) -> World:
        reach = reach_maps_for_scene(scene)
        return World(scene, PredicateEngine(scene, reach), reach, concurrent=True)

    def _planner(self, kind: str, trace: Trace):
        if self.llm is None:
            raise PlanningFailed("没有连接语言模型")
        if kind == "translate":
            from maroc.orchestrator.translate import TranslatePlanner
            return TranslatePlanner(self.llm, dry_run=True, trace=trace, search_s=SEARCH_S)
        # L3 with all its layers: repairs, then fresh
        # drafts, and a reviewer that reads the first plan against the words.
        from maroc.orchestrator.planner import LLMPlanner
        from maroc.orchestrator.review import Reviewer
        return LLMPlanner(self.llm, dry_run=True, trace=trace, samples=4,
                          reviewer=Reviewer(self.llm))

    def _run(self, cmd: Command) -> None:
        trace = Trace()
        try:
            with self.lock:
                scene = self.scene
            world = self._world(scene)
            t0 = time.time()
            try:
                graph = self._planner(cmd.planner, trace).plan(cmd.text, world)
            finally:
                cmd.understood = understood(trace, scene)
            cmd.planning_s = round(time.time() - t0, 1)
            cmd.plan = [_step_text(n) for n in graph.nodes]
            cmd.status = "running"
            self._emit({"type": "command", "status": "running", "plan": cmd.plan,
                        "understood": cmd.understood, "planning_s": cmd.planning_s})
            self._stop.clear()
            seen = [0]

            def pace(coord: Coordinator) -> None:
                # About real time (self.speed), and the state for the renderer.
                lag = coord.t / max(self.speed, 1e-3) - (time.time() - t_run)
                if lag > 0:
                    time.sleep(min(lag, 0.05))
                with self.lock:
                    self._snap = coord.scene.data.qpos.copy()
                new = trace.events[seen[0]:]
                seen[0] = len(trace.events)
                for e in new:
                    if e["type"] in STEP_EVENTS:
                        item = {k: v for k, v in e.items()
                                if k not in ("state_text", "candidates", "graph")}
                        cmd.log.append(item)
                        self._emit({"type": "event", "event": item})
                if self._stop.is_set():
                    coord.max_time = coord.t

            def replanner(failure: dict, done: list[str], live: World):
                return self._planner(cmd.planner, trace).replan(cmd.text, live, done, failure)

            coord = Coordinator(scene, graph, RulePolicy(), trace, max_time=240.0,
                                replanner=replanner, max_replans=1, hooks=[pace],
                                concurrent=True)
            self._coord = coord
            t_run = time.time()
            result = coord.run()
            cmd.sim_time = result.sim_time
            cmd.status = "done" if result.success else "failed"
            cmd.detail = result.detail or result.status
            self.t += result.sim_time
        except PlanningFailed as e:
            cmd.status, cmd.detail = "failed", why_no_plan(str(e))
        except Exception as e:   # keep the demo alive; say what went wrong
            cmd.status, cmd.detail = "failed", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            with self.lock:
                self._coord = None
                self._snap = self.scene.data.qpos.copy()
                self.busy = False
                self.history.append(cmd)
            self._emit({"type": "command", "status": cmd.status, "detail": cmd.detail,
                        "understood": cmd.understood, "sim_time": cmd.sim_time})

    # --- drawing -------------------------------------------------------------
    def frame(self, renderer: mujoco.Renderer, camera) -> np.ndarray:
        """An image of the table as it is now (the last state the run
        published), drawn from its own copy of the data."""
        with self.lock:
            m = self.scene.model
            if self._draw.qpos.shape != self._snap.shape:
                self._draw = mujoco.MjData(m)
            self._draw.qpos[:] = self._snap
            mujoco.mj_kinematics(m, self._draw)
            mujoco.mj_comPos(m, self._draw)
            mujoco.mj_camlight(m, self._draw)   # where the fixed cameras are
            renderer.update_scene(self._draw, camera=camera)
        return renderer.render()

    # --- events --------------------------------------------------------------
    def _emit(self, msg: dict) -> None:
        for f in list(self.listeners):
            try:
                f(msg)
            except Exception:
                pass

    @staticmethod
    def _command_dict(c: Command | None) -> dict | None:
        if c is None:
            return None
        return {"text": c.text, "planner": c.planner, "status": c.status, "plan": c.plan,
                "understood": c.understood,
                "detail": c.detail, "sim_time": c.sim_time, "planning_s": c.planning_s,
                "log": c.log[-40:]}


def _shape(t) -> str:
    if isinstance(t, BoxObject):
        return t.shape
    if isinstance(t, Fixture):
        return "cylinder" if t.kind == "cylinder" else "box"
    return "box"


def _half(t) -> list[float]:
    """Half sizes (x, y, z) of a thing as drawn on the map."""
    if isinstance(t, BoxObject):
        return [float(v) for v in t.half_size]
    if isinstance(t, Fixture):
        s = t.size
        return [s[0], s[0], s[1]] if t.kind == "cylinder" else [float(v) for v in s[:3]]
    return [t.half_size[0], t.half_size[1], 0.0]


def _zh(name: str, scene) -> str:
    """What a person calls a thing: its Chinese name, a region's, or its label."""
    from maroc.opentable.cell import AREA_ZH, LINES
    zh = O.zh_name(name)
    if zh:
        return zh
    if name in AREA_ZH:
        return f"{AREA_ZH[name]}区域"
    if name in LINES:
        return LINES[name]
    thing = next((t for t in [*scene.cfg.objects, *scene.cfg.fixtures] if t.name == name), None)
    return getattr(thing, "label", "") or name


def understood(trace: Trace, scene) -> list[str]:
    """What B4 wrote down from the instruction, in plain Chinese, for the page."""
    ev = next((e for e in reversed(trace.events) if e["type"] == "translated"), None)
    if ev is None:
        return []
    zones = {z.name for z in scene.cfg.zones}
    out = []
    for r in ev.get("requirements", []):
        if r["kind"] == "goal":
            where = r["on"]
            out.append(f"把{_zh(r['object'], scene)}放到{_zh(where, scene)}"
                       + ("" if where in zones else "上"))
        elif r["kind"] == "tower":
            stack = " → ".join(_zh(o, scene) for o in r["objects"])
            out.append(f"叠一座塔（从下到上）：{stack}，放在{_zh(r['on'], scene)}"
                       + ("" if r["on"] in zones else "上"))
    return out


def why_no_plan(text: str) -> str:
    """A planner's reason for giving up, said so a person can act on it."""
    t = text.removeprefix("translate: ")
    if "must all end up on" in t:
        return "指令要把几样东西放到同一个地方，但没说谁在下谁在上。可以说清顺序，比如“大的在下面”。"
    if "round in a circle" in t:
        return "理解出的要求互相矛盾（几样东西要互相叠在对方上面）。换个说法试试。"
    if "nothing to be moved" in t:
        return "没理解出要移动什么。可以直接说把哪件东西放到哪里。"
    if "no way to get" in t:
        return "没有哪台臂能把东西送到那里（够不着，也找不到中转的地方）。"
    if "ordered choices passed the checks" in t or "within" in t:
        return ("找到了做法，但每一种在检查或试跑里都不行：可能塔太高够不着、东西放不稳，"
                "或者臂互相挡住。可以少叠几样，或者换个地方放。")
    if "no language model" in t or "没有连接语言模型" in t:
        return "没有连接语言模型。"
    if "call failed" in t:
        return "语言模型没有回应（可能没启动或者太忙）。"
    return f"没有找到可行的计划：{t}"


def _holding(preds: PredicateEngine, arm: str, obj: str) -> bool:
    try:
        return preds.holding(arm, obj)
    except Exception:   # a thing added since the engine was made
        return False


def _step_text(n) -> str:
    if n.type == "handover":
        return f"{n.id}: {n.giver} 把 {n.obj} 在 {n.zone} 上方交给 {n.taker}"
    args = n.args
    if n.skill == "pick":
        return f"{n.id}: {n.arm} 拿起 {args.get('obj')}"
    if n.skill == "place":
        return f"{n.id}: {n.arm} 把 {args.get('obj')} 放到 {args.get('target')}"
    if n.skill == "home":
        return f"{n.id}: {n.arm} 回到待命姿态"
    return f"{n.id}: {n.arm} {n.skill}({', '.join(str(v) for v in args.values())})"
