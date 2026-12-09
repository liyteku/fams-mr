"""Disturbances injected during an episode (failure injection)."""

from __future__ import annotations

import numpy as np

from maroc.sim.arm import GRIPPER_WIDE


class SlipHook:
    """The first time an arm carries `obj` to within `radius` of the centre
    of `zone`, its grip fails: the gripper opens and the object drops into the
    zone. Models an unexpected grip loss that the original plan cannot absorb."""

    def __init__(self, obj: str = "red_bar", zone: str = "H", radius: float = 0.03):
        self.obj, self.zone, self.radius = obj, zone, radius
        self.fired_at: float | None = None

    def __call__(self, coord) -> None:
        if self.fired_at is not None:
            return
        centre = np.array(coord.scene.zone(self.zone).center)
        p = coord.preds.obj_pos(self.obj)
        if np.linalg.norm(p[:2] - centre) > self.radius:
            return
        for name, arm in coord.scene.arms.items():
            if coord.preds.holding(name, self.obj):
                arm.set_targets(coord.scene.data, grip=GRIPPER_WIDE)
                self.fired_at = coord.t
                coord.trace.event(coord.t, "injected", what="slip", arm=name, obj=self.obj,
                                  zone=self.zone)
                return


END_GRIP = 0.02   # m from the centre along the long axis: closer is a centre grip


class GripCheck:
    """Which end of `obj` `arm` holds, judged from the physics the first time
    it holds it toward an end: the side of the object's centre its TCP is on,
    along the object's x axis, named by the object's Mark. A grip near the
    centre (such as picking the object up to turn it) holds neither end."""

    def __init__(self, arm: str, obj: str, mark):
        self.arm, self.obj, self.mark = arm, obj, mark
        self.held_end: str | None = None

    def __call__(self, coord) -> None:
        if self.held_end is not None or not coord.preds.holding(self.arm, self.obj):
            return
        data = coord.scene.data
        g = coord.scene.model.geom(self.obj).id
        axis = data.geom_xmat[g].reshape(3, 3)[:, 0]
        tcp = coord.scene.arms[self.arm].tcp(data)[0]
        side = float(np.dot(tcp - data.geom_xpos[g], axis))
        if abs(side) < END_GRIP:
            return
        self.held_end = self.mark.name if (side > 0) == (self.mark.end > 0) else self.mark.other
        coord.trace.event(coord.t, "grip_end", arm=self.arm, obj=self.obj, end=self.held_end,
                          offset_m=round(side, 4))


class ThreadHook:
    """A cap turned far enough off its bottle comes free (scene.Thread): once
    the thread has turned `turns` times, let go of the weld that holds the
    cap to it. Once per cap."""

    def __init__(self):
        self.released: dict[str, float] = {}

    def __call__(self, coord) -> None:
        m, d = coord.scene.model, coord.scene.data
        for th in coord.scene.cfg.threads:
            if th.cap in self.released:
                continue
            angle = float(d.qpos[m.jnt_qposadr[m.joint(th.joint).id]])
            if angle >= th.turns * 2 * np.pi:
                d.eq_active[m.equality(th.joint).id] = 0
                self.released[th.cap] = coord.t
                coord.trace.event(coord.t, "thread_released", cap=th.cap, bottle=th.bottle,
                                  turns=round(angle / (2 * np.pi), 2))


class ConveyorHook:
    """The belt (scene.Belt): puts each object on its start when its time
    comes (until then it lies under the table), and carries along at the
    belt's speed whatever lies on it and nobody holds. Records what came on
    and what fell off its end."""

    def __init__(self):
        self.spawned: dict[str, float] = {}
        self.fell: dict[str, float] = {}

    def __call__(self, coord) -> None:
        belt = coord.scene.cfg.belt
        if belt is None:
            return
        m, d = coord.scene.model, coord.scene.data
        for sp in belt.spawns:
            if sp.obj in self.spawned or coord.t < sp.t:
                continue
            jnt = m.joint(f"{sp.obj}/free")
            qa, va = m.jnt_qposadr[jnt.id], m.jnt_dofadr[jnt.id]
            half = next(o.half_size[2] for o in coord.scene.cfg.objects if o.name == sp.obj)
            d.qpos[qa:qa + 3] = [belt.x_start, belt.y + sp.dy, belt.top + half + 0.001]
            d.qpos[qa + 3:qa + 7] = [np.cos(sp.yaw / 2), 0.0, 0.0, np.sin(sp.yaw / 2)]
            d.qvel[va:va + 6] = [belt.speed, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.spawned[sp.obj] = coord.t
            coord.trace.event(coord.t, "spawned", obj=sp.obj, colour=_colour(coord.scene, sp.obj))
        top = {g for g in range(m.ngeom) if m.geom(g).name == belt.name}
        for obj, since in self.spawned.items():
            if obj in self.fell or coord.t - since < 0.1:
                continue   # (its pose updates with the next step)
            g = m.geom(obj).id
            p = d.geom_xpos[g]
            if p[2] < belt.top - 0.05:
                self.fell[obj] = coord.t
                coord.trace.event(coord.t, "fell_off", obj=obj, colour=_colour(coord.scene, obj))
                continue
            if any(coord.preds.holding(a, obj) for a in coord.scene.arms):
                continue
            touching = any((c.geom1 == g and c.geom2 in top) or (c.geom2 == g and c.geom1 in top)
                           for c in d.contact[: d.ncon])
            if touching:
                va = m.jnt_dofadr[m.joint(f"{obj}/free").id]
                d.qvel[va] = belt.speed
                d.qvel[va + 1] *= 0.5


def _colour(scene, obj: str) -> str:
    """The first word of the object's label (conveyor4: "red cube, 2.4 cm")."""
    return next(o.label for o in scene.cfg.objects if o.name == obj).split()[0]
