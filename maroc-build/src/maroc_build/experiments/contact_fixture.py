"""Planar two-stud contact fixture with a compliant, force-limited virtual gripper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np

from maroc_build.sim.bricks import STUD_HEIGHT, STUD_PITCH, STUD_RADIUS

CENTERS = (-STUD_PITCH / 2, STUD_PITCH / 2)
SAMPLE_S = 0.005
APPROACH_M = 0.015
POSITION_GAIN = np.array([2500.0, 2500.0, 0.6])  # N/m, N/m, Nm/rad
VELOCITY_GAIN = np.array([8.0, 8.0, 0.006])
FORCE_LIMIT = np.array([6.0, 4.0, 0.15])  # N, N, Nm


@dataclass(frozen=True)
class Mechanics:
    friction: float = 0.45
    wall_stiffness: float = 3500.0  # N/m
    interference_mm: float = 0.2  # per opposing face
    socket_pitch_error_mm: float = 0.0
    peg_pitch_error_mm: float = 0.0
    dt: float = 0.00025


def build_model(p: Mechanics) -> mujoco.MjModel:
    """Extrude a tapered stud cross-section and add two sliding walls per socket."""
    r = STUD_RADIUS
    section = [
        (-r, 0),
        (r, 0),
        (r, 0.0032),
        (r - 0.001, STUD_HEIGHT),
        (-r + 0.001, STUD_HEIGHT),
        (-r, 0.0032),
    ]
    vertices = " ".join(f"{x} {y} {z}" for (x, z), y in product(section, [-0.004, 0.004]))
    studs, walls = [], []
    for row, center in enumerate(CENTERS):
        side = 2 * row - 1
        peg_x = center + side * p.peg_pitch_error_mm / 2000
        studs.append(
            f'<geom name="peg{row}" type="mesh" mesh="peg" pos="{peg_x} 0 0" '
            'contype="1" conaffinity="2"/>'
        )
        socket_x = center + side * p.socket_pitch_error_mm / 2000
        walls.append(f'<site name="lip{row}" pos="{socket_x} 0 0" size=".0001"/>')
        for face, sign in enumerate((-1, 1)):
            x = socket_x + sign * (r - p.interference_mm / 1000 + 0.00065)
            walls.append(f"""
                <body pos="{x} 0 0">
                  <joint type="slide" axis="1 0 0" stiffness="{p.wall_stiffness}"
                         damping=".7" range="-.0012 .0012"/>
                  <geom name="wall{row}{face}" type="box" size=".00065 .005 .0025"
                        pos="0 0 .0025" mass=".0008"/>
                </body>""")
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <compiler angle="radian"/>
          <option timestep="{p.dt}" integrator="implicitfast" iterations="40"/>
          <default><geom friction="{p.friction} .00001 .00001" solref=".002 1"
                         solimp=".95 .99 .0001" contype="2" conaffinity="1"/></default>
          <asset><mesh name="peg" vertex="{vertices}"/></asset>
          <worldbody>
            <geom name="base" type="box" pos="0 0 -.001" size=".03 .014 .001"
                  contype="1" conaffinity="2"/>
            {"".join(studs)}
            <body name="part">
              <joint name="x" type="slide" axis="1 0 0"/>
              <joint name="z" type="slide" axis="0 0 1"/>
              <joint name="tilt" type="hinge" axis="0 1 0"/>
              <geom name="roof" type="box" pos="0 0 .008" size=".016 .012 .003" mass=".018"/>
              {"".join(walls)}
            </body>
          </worldbody>
        </mujoco>""")


def snapshot(model, data):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def restore(model, state):
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)
    return data


def clearance_mm(model, data):
    """Conservative vertical gap between every moving box and the stud tips."""
    moving = model.geom_bodyid != 0
    vertical = data.geom_xmat[moving, 6:9]
    half_height = (np.abs(vertical) * model.geom_size[moving]).sum(axis=1)
    return float(1000 * (np.min(data.geom_xpos[moving, 2] - half_height) - STUD_HEIGHT))


def initialize(model, x, tilt):
    """Use a common approach height to avoid encoding the hidden geometry in travel."""
    data = mujoco.MjData(model)
    data.qpos[:3] = (x, APPROACH_M, tilt)
    mujoco.mj_forward(model, data)
    gap = clearance_mm(model, data)
    if gap < 1:
        data.qpos[1] += (1.1 - gap) / 1000
        mujoco.mj_forward(model, data)
    if data.ncon or not clearance_mm(model, data) >= 1:
        raise ValueError("Insufficient initial fixture clearance")
    return data


def measure(model, data):
    # Synchronize poses and constraint forces with the integrated coordinates.
    mujoco.mj_forward(model, data)
    contacts = set()
    wrench = np.empty(6)
    for i, c in enumerate(data.contact):
        mujoco.mj_contactForce(model, data, i, wrench)
        if wrench[0] > 0.005:
            contacts.add(frozenset((int(c.geom1), int(c.geom2))))
    values = {
        "time_s": float(data.time),
        "x_mm": float(data.qpos[0] * 1000),
        "z_mm": float(data.qpos[1] * 1000),
        "tilt_deg": math.degrees(data.qpos[2]),
        "down_n": -float(data.qfrc_applied[1]),
        "torque_nm": float(data.qfrc_applied[2]),
    }
    for row, label in enumerate(("left", "right")):
        depth = (STUD_HEIGHT - data.site(f"lip{row}").xpos[2]) * 1000
        peg = model.geom(f"peg{row}").id
        faces = sum(frozenset((peg, model.geom(f"wall{row}{j}").id)) in contacts for j in (0, 1))
        values[f"{label}_mm"] = float(depth)
        values[f"{label}_faces"] = faces
    return values


def step_phase(model, data, phase, seconds, target=None, pull_n=0.0, observer=None):
    """A target holds a pose by bounded PD forces. Without one the gripper releases."""
    dt = model.opt.timestep
    stride = round(SAMPLE_S / dt)
    if stride < 1 or not math.isclose(stride * dt, SAMPLE_S):
        raise ValueError("Timestep must divide the 5 ms recording interval")
    steps = round(seconds / dt)
    if steps < stride or steps % stride or not math.isclose(steps * dt, seconds):
        raise ValueError("Phase length must contain whole recording intervals")
    if target is not None:
        target = np.asarray(target)
    rows = []
    for i in range(steps):
        if target is None:
            data.qfrc_applied[:3] = (0.0, pull_n, 0.0)
        else:
            wrench = POSITION_GAIN * (target - data.qpos[:3]) - VELOCITY_GAIN * data.qvel[:3]
            data.qfrc_applied[:3] = np.clip(wrench, -FORCE_LIMIT, FORCE_LIMIT)
        mujoco.mj_step(model, data)
        if (i + 1) % stride == 0:
            rows.append({"phase": phase, **measure(model, data)})
            if observer is not None:
                observer(model, data)
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError(f"Unstable MuJoCo solve during {phase}")
    return rows


def retention(row):
    depths = [row[f"{s}_mm"] for s in ("left", "right")]
    faces = [row[f"{s}_faces"] for s in ("left", "right")]
    if min(depths) >= 3.9 and abs(row["tilt_deg"]) <= 2 and abs(row["x_mm"]) <= 0.6:
        return "full"
    captured = [d >= 2.5 and n >= 1 for d, n in zip(depths, faces, strict=True)]
    if sum(captured) == 1 and abs(depths[0] - depths[1]) >= 1.0:
        return "one_sided"
    return "intermediate" if max(faces) > 0 else "clear"


def stalled(rows):
    """Loaded, incomplete insertion with contact and negligible travel for 100 ms."""
    tail = rows[-(round(0.1 / SAMPLE_S) + 1) :]
    return bool(
        tail
        and tail[-1]["time_s"] - tail[0]["time_s"] >= 0.1 - 1e-9
        and all(
            r["down_n"] >= 3.0 and r["left_faces"] + r["right_faces"] > 0 and retention(r) != "full"
            for r in tail
        )
        and all(np.ptp([r[k] for r in tail]) <= 0.05 for k in ("left_mm", "right_mm"))
    )
