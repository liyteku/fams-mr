"""Collect paired recovery outcomes and two pre-action sensor channels at 200 Hz."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from maroc_build.experiments.contact_fixture import Mechanics
from maroc_build.experiments.contact_recovery import ACTIONS, simulate


def plate_load_n(model, data):
    """Net downward force on the fixed fixture, including tangential contact forces."""
    load = 0.0
    wrench = np.empty(6)
    for i, contact in enumerate(data.contact):
        fixed1, fixed2 = model.geom_bodyid[[contact.geom1, contact.geom2]] == 0
        if fixed1 == fixed2:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        # MuJoCo reports the wrench on geom2 in a frame whose axes are rows.
        vertical = contact.frame.reshape(3, 3)[:, 2] @ wrench[:3]
        load += vertical if fixed1 else -vertical
    return float(load)


def sample_family(rng):
    common = Mechanics(
        friction=rng.uniform(0.25, 0.65),
        wall_stiffness=rng.uniform(2000, 4800),
        interference_mm=rng.uniform(0.10, 0.32),
    )
    spacing = rng.uniform(0.6, 3.2)
    variants = {
        "matched": common,
        "socket_spacing": replace(common, socket_pitch_error_mm=spacing),
        "base_spacing": replace(common, peg_pitch_error_mm=spacing),
        "clearance_fit": replace(common, interference_mm=-rng.uniform(0.08, 0.28)),
    }
    return rng.uniform(-2.8, 2.8), rng.uniform(-27, 27), variants


class Sensors:
    """Only the base load cell and the virtual gripper displacement encoder."""

    def __init__(self):
        self.samples = []

    def record(self, model, data):
        self.samples.append([plate_load_n(model, data), float(data.qpos[1] * 1000)])

    def read(self):
        signals = np.array(self.samples)
        signals[:, 1] = signals[0, 1] - signals[:, 1]
        return np.round(np.rint(signals / 0.05) * 0.05, 2).tolist()


def observed_trial(params, dx, tilt):
    sensors = Sensors()
    result, _ = simulate(params, dx, tilt, press_observer=sensors.record)
    return {
        "signals": sensors.read(),
        "start_digest": result["start_digest"],
        "outcomes": [result["trials"][a]["outcome"] for a in ACTIONS],
    }


def collect(out, counts, seed, *, high_tilt=False):
    if out.exists():
        raise FileExistsError(out)
    names = ("high_tilt",) if high_tilt else ("train", "val", "test")
    if len(counts) != len(names) or min(counts) < 2 or seed < 0:
        raise ValueError("Supply at least two families per split and a nonnegative seed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        with (stage / "cases.jsonl").open("w") as fh:
            for split, count, child in zip(
                names, counts, np.random.SeedSequence(seed).spawn(len(names)), strict=True
            ):
                rng = np.random.default_rng(child)
                for i in range(count):
                    dx, tilt, variants = sample_family(rng)
                    if high_tilt:
                        tilt = np.copysign(rng.uniform(28, 34), tilt)
                    for variant, params in variants.items():
                        row = {
                            "group": f"{split}-{i:04d}",
                            "variant": variant,
                            "split": split,
                            **observed_trial(params, dx, tilt),
                            "simulation": {"dx_mm": dx, "tilt_deg": tilt, **asdict(params)},
                        }
                        fh.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                print(
                    f"{split}: {count} independent families, {count * 4} paired starts", flush=True
                )
        meta = {
            "seed": seed,
            "groups": dict(zip(names, counts, strict=True)),
            "columns": ["plate_down_n", "gripper_travel_mm"],
            "interval_s": 0.005,
            "resolution": [0.05, 0.05],
            "action_order": list(ACTIONS),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        }
        (stage / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--groups", nargs=3, type=int, default=[160, 48, 80], metavar=("TRAIN", "VAL", "TEST")
    )
    mode.add_argument(
        "--high-tilt-groups", type=int, help="Separate 28–34 degree extrapolation set"
    )
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    if args.high_tilt_groups is None:
        collect(args.out, args.groups, args.seed)
    else:
        collect(args.out, [args.high_tilt_groups], args.seed, high_tilt=True)


if __name__ == "__main__":
    main()
