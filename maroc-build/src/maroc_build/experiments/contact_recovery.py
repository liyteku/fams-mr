"""Compare recovery interventions from a shared, contact-generated fixture state."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from maroc_build.experiments.contact_fixture import (
    APPROACH_M,
    Mechanics,
    build_model,
    clearance_mm,
    initialize,
    restore,
    retention,
    snapshot,
    stalled,
    step_phase,
)

ACTIONS = ("press", "realign", "replace")
CONDITIONS = {
    "aligned": (0.0, 0.0),
    "tilted": (0.0, 15.0),
    "opposite_tilt": (0.0, -15.0),
    "rim": (2.5, 15.0),
    "tilt_22p5": (0.0, 22.5),
    "tilt_25": (0.0, 25.0),
}
PROFILES = {
    "nominal": Mechanics(),
    "low_friction": Mechanics(friction=0.25),
    "high_friction": Mechanics(friction=0.65),
    "soft_walls": Mechanics(wall_stiffness=2000),
    "tight_fit": Mechanics(interference_mm=0.30),
    "slip_fit": Mechanics(interference_mm=-0.20),
    "socket_fault": Mechanics(socket_pitch_error_mm=3),
    "base_fault": Mechanics(peg_pitch_error_mm=3),
    "half_timestep": Mechanics(dt=0.000125),
}


def proof_state(rows):
    """Require a seated pose throughout the pull and limit displacement under load."""
    states = {retention(r) for r in rows[-6:]}
    if states == {"full"}:
        held = all(retention(r) == "full" for r in rows)
        travel = np.ptp([r["z_mm"] for r in rows])
        return "full" if held and travel <= 0.2 else "transient"
    return states.pop() if len(states) == 1 else "transient"


def probe(model, data, tag):
    """Weak tensile proof test. Never expose this diagnostic fork to the policy."""
    rows = step_phase(model, data, tag, 0.08, pull_n=0.25)
    return rows, proof_state(rows)


def proof_metrics(rows):
    return {
        "min_left_mm": min(r["left_mm"] for r in rows),
        "min_right_mm": min(r["right_mm"] for r in rows),
        "max_abs_x_mm": max(abs(r["x_mm"]) for r in rows),
        "max_abs_tilt_deg": max(abs(r["tilt_deg"]) for r in rows),
        "travel_mm": float(np.ptp([r["z_mm"] for r in rows])),
        "upward_n": -rows[0]["down_n"],
        "seated_samples": sum(retention(r) == "full" for r in rows),
    }


def withdrawal_test(model, data):
    """On a diagnostic copy, record the applied load at complete withdrawal."""
    fork = restore(model, snapshot(model, data))
    for force in np.arange(0.25, 4.01, 0.25):
        step_phase(model, fork, "withdrawal_test", 0.015, pull_n=force)
        if not fork.ncon and clearance_mm(model, fork) > 0:
            return float(force)
    return None  # Still engaged or not clear at the 4 N cap.


def prepare(p, dx_mm, tilt_deg, press_observer=None):
    model = build_model(p)
    x, tilt = dx_mm / 1000, math.radians(tilt_deg)
    data = initialize(model, x, tilt)
    gap = clearance_mm(model, data)
    press = step_phase(
        model, data, "initial_press", 0.4, (x, -0.001, tilt), observer=press_observer
    )
    release = step_phase(model, data, "unloaded", 0.3)
    saved = snapshot(model, data)
    diagnostic = restore(model, saved)
    proof, initial = probe(model, diagnostic, "initial_pull")
    info = {
        "parameters": asdict(p),
        "dx_mm": dx_mm,
        "tilt_deg": tilt_deg,
        "initial_gap_mm": gap,
        "start_digest": hashlib.sha256(saved.tobytes()).hexdigest(),
        "initial_loaded_stall": stalled(press),
        "unloaded_outcome": retention(release[-1]),
        "initial_pull_outcome": initial,
        "proof": proof_metrics(proof),
        "withdrawal_n": withdrawal_test(model, diagnostic),
    }
    return model, saved, info, {"initial": press + release, "probe": proof}


def recover(p, model, saved):
    """Replay all three counterfactual actions from a single integration state."""
    trials, traces = {}, {}
    for action in ACTIONS:
        current = model
        branch = restore(current, saved)
        start = branch.time
        steps = []
        if action == "press":
            # Re-grip in the current pose and drive straight down.
            target = (branch.qpos[0], -0.001, branch.qpos[2])
        else:
            # Withdraw at the current orientation before correcting the pose.
            target = (branch.qpos[0], APPROACH_M, branch.qpos[2])
            steps.extend(step_phase(current, branch, "extract", 0.30, target))
            if clearance_mm(current, branch) < 1 or branch.ncon:
                trials[action] = {"outcome": "extraction_failed", "fixture_s": branch.time - start}
                traces[action] = steps
                continue
            steps.extend(step_phase(current, branch, "align_clear", 0.25, (0.0, APPROACH_M, 0.0)))
            if branch.ncon or clearance_mm(current, branch) < 1:
                trials[action] = {"outcome": "clearance_lost", "fixture_s": branch.time - start}
                traces[action] = steps
                continue
            if action == "replace" and p.socket_pitch_error_mm:
                # Ideal exchange in free space. The spare removes only a part-specific fault.
                state = snapshot(current, branch)
                current = build_model(replace(p, socket_pitch_error_mm=0.0))
                branch = restore(current, state)
            target = (0.0, -0.001, 0.0)
        attempt = step_phase(current, branch, "retry_press", 0.40, target)
        steps.extend(attempt)
        steps.extend(step_phase(current, branch, "retry_unloaded", 0.30))
        pull, outcome = probe(current, branch, "retry_pull")
        steps.extend(pull)
        trials[action] = {
            "outcome": outcome,
            "proof": proof_metrics(pull),
            "withdrawal_n": withdrawal_test(current, branch),
            "loaded_stall": stalled(attempt),
            "fixture_s": round(branch.time - start, 6),
        }
        traces[action] = steps
    return trials, traces


def simulate(p, dx_mm, tilt_deg, *, press_observer=None):
    model, saved, info, traces = prepare(p, dx_mm, tilt_deg, press_observer)
    trials, branches = recover(p, model, saved)
    return {**info, "trials": trials}, {**traces, **branches}


def run(out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        with (stage / "traces.csv").open("w", newline="") as fh:
            writer = None
            for profile, params in PROFILES.items():
                for name, (offset, tilt) in CONDITIONS.items():
                    result, traces = simulate(params, offset, tilt)
                    results.append({"profile": profile, "condition": name, **result})
                    for branch, rows in traces.items():
                        for row in rows:
                            item = {"profile": profile, "condition": name, "branch": branch, **row}
                            if writer is None:
                                writer = csv.DictWriter(fh, fieldnames=list(item))
                                writer.writeheader()
                            writer.writerow(item)
        payload = {
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "exchange_handling": "excluded; add measured exchange and spare-wait time",
            "cases": results,
        }
        (stage / "report.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    cases = run(parser.parse_args().out)
    for case in cases:
        if case["profile"] == "nominal":
            print(
                case["condition"],
                case["initial_pull_outcome"],
                {a: v["outcome"] for a, v in case["trials"].items()},
            )


if __name__ == "__main__":
    main()
