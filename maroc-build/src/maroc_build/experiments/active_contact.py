"""Paired passive and active recovery trials, with independent engagement challenges."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from maroc_build.experiments.contact_dataset import Sensors, sample_family
from maroc_build.experiments.contact_fixture import restore, snapshot, step_phase
from maroc_build.experiments.contact_recovery import ACTIONS, prepare, recover

SIZES = {
    "train": 240,
    "val": 64,
    "test": 128,
    "high_tilt": 80,
    "half_train": 240,
    "half_val": 64,
    "half_test": 144,
}


def active_probe(model, saved):
    """Brief upward pulse, then a reversible lateral command under light preload."""
    data = restore(model, saved)
    x, z, tilt = data.qpos[:3]
    sensor = Sensors()
    start = data.time
    step_phase(model, data, "lift", 0.02, pull_n=0.30, observer=sensor.record)
    for offset in (0.00035, -0.00035, 0.0):
        target = (x + offset, z - 0.0002, tilt)
        step_phase(model, data, "rock", 0.04, target, observer=sensor.record)
    step_phase(model, data, "settle", 0.06)
    return snapshot(model, data), sensor.read(), round(data.time - start, 6)


def paired_case(p, dx, tilt, require_half=False):
    sensors = Sensors()
    model, original, info, _ = prepare(p, dx, tilt, sensors.record)
    half = info["unloaded_outcome"] == info["initial_pull_outcome"] == "one_sided"
    if require_half and not half:
        return None
    row = {**info, "signals": sensors.read(), "half": half}
    if info["initial_pull_outcome"] == "full":
        return row  # Retain screened controls for the audit, outside the recovery cohort.
    passive, _ = recover(p, model, original)
    after, observations, elapsed = active_probe(model, original)
    active, _ = recover(p, model, after)
    row.update(
        {
            "probe_signals": observations,
            "probe_s": elapsed,
            "post_probe_digest": hashlib.sha256(after.tobytes()).hexdigest(),
            "passive": passive,
            "active": active,
        }
    )
    return row


def family(task):
    seed, split, index = task
    rng = np.random.default_rng([seed, list(SIZES).index(split), index])
    group = f"{split}-{index:05d}"
    if split.startswith("half_"):
        # Rejection uses only the pre-intervention diagnostic and the unloaded pose.
        for attempt in range(1, 201):
            _, angle, variants = sample_family(rng)
            name = str(rng.choice(["matched", "socket_spacing", "base_spacing"]))
            dx = rng.uniform(-1.2, 1.2)
            tilt = np.copysign(rng.uniform(12, 25), angle)
            row = paired_case(variants[name], dx, tilt, require_half=True)
            if row is not None:
                return [
                    {"group": group, "split": split, "variant": name, "screened": attempt, **row}
                ]
        raise RuntimeError(f"No stable partial engagement in 200 attempts for {group}")
    dx, tilt, variants = sample_family(rng)
    if split == "high_tilt":
        tilt = np.copysign(rng.uniform(28, 34), tilt)
    return [
        {"group": group, "split": split, "variant": name, "screened": 1, **paired_case(p, dx, tilt)}
        for name, p in variants.items()
    ]


def collect(out, seed, workers, sizes=SIZES, *, holdout=False):
    if out.exists():
        raise FileExistsError(out)
    if seed < 0 or workers < 1 or set(sizes) != set(SIZES) or min(sizes.values()) < 1:
        raise ValueError("Invalid seed, worker count or split sizes")
    if holdout:
        sizes = {s: sizes[s] for s in ("test", "high_tilt", "half_test")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        tasks = [(seed, split, i) for split, count in sizes.items() for i in range(count)]
        with (
            ProcessPoolExecutor(max_workers=workers) as pool,
            (stage / "cases.jsonl").open("w") as fh,
        ):
            for task, rows in zip(tasks, pool.map(family, tasks), strict=True):
                for row in rows:
                    if holdout:
                        row["group"] = f"confirm-{seed}-{row['group']}"
                    fh.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                _, split, index = task
                if index + 1 == sizes[split] or (index + 1) % 50 == 0:
                    print(f"{split}: {index + 1}/{sizes[split]} families", flush=True)
        protocol = {
            "format": "active-contact-v2",
            "groups": sizes,
            "seed": seed,
            "action_order": ACTIONS,
            "columns": ["plate_down_n", "gripper_travel_mm"],
            "interval_s": 0.005,
            "resolution": [0.05, 0.05],
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "source_sha256": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [
                    Path(__file__),
                    *(
                        Path(__file__).with_name(f"contact_{name}.py")
                        for name in ("fixture", "recovery", "dataset")
                    ),
                ]
            },
        }
        (stage / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=61327)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--holdout-only", action="store_true", help="Collect fresh evaluation families"
    )
    args = parser.parse_args()
    collect(args.out, args.seed, args.workers, holdout=args.holdout_only)
