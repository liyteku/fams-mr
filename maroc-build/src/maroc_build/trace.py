"""Episode traces: structured events plus optional state stream for replay."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from maroc_build.assets import REPO_ROOT


def git_version() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return np.round(v, 5).tolist()
    if isinstance(v, (np.floating, float)):
        return round(float(v), 5)
    if isinstance(v, np.integer):
        return int(v)
    if hasattr(v, "value") and isinstance(v.value, str):
        return v.value
    return v


class Trace:
    def __init__(self, out_dir: str | Path | None = None, meta: dict[str, Any] | None = None):
        self.out_dir = Path(out_dir) if out_dir else None
        self.meta = dict(meta or {})
        self.meta.setdefault("code_version", git_version())
        self.events: list[dict[str, Any]] = []
        self._t: list[float] = []
        self._qpos: list[np.ndarray] = []

    def event(self, t: float, kind: str, **fields: Any) -> None:
        self.events.append(_jsonable({"t": round(t, 3), "type": kind, **fields}))

    def frame(self, t: float, qpos: np.ndarray) -> None:
        self._t.append(t)
        self._qpos.append(qpos.copy())

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == kind]

    def save(self, result: dict[str, Any]) -> None:
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "meta.json").write_text(
            json.dumps(_jsonable(self.meta), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with open(self.out_dir / "events.jsonl", "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        if self._t:
            np.savez_compressed(
                self.out_dir / "frames.npz",
                t=np.array(self._t),
                qpos=np.array(self._qpos, dtype=np.float32),
            )
        (self.out_dir / "result.json").write_text(
            json.dumps(_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8"
        )


def load(out_dir: str | Path) -> tuple[dict, list[dict], dict[str, np.ndarray], dict]:
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    frames_path = out / "frames.npz"
    frames = dict(np.load(frames_path)) if frames_path.exists() else {}
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    return meta, events, frames, result
