"""Unified immutable configuration objects (no module-level mutable switches)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from maroc_build.assets import REPO_ROOT


@dataclass(frozen=True)
class ExecConfig:
    """Execution and coordination policy parameters for the 4-arm bus."""

    control_dt: float = 0.02
    max_time: float = 180.0
    checker_margin: float = 0.01
    time_margin: float = 0.35
    yield_rule: str = "critical"        # "critical" | "first_come" | "none"
    yield_max_s: float = 3.0
    claim_rule: str = "late"            # "late" | "early"
    touch_grip: bool = True
    touch_release: bool = True
    exit_up: bool = True
    concurrent: bool = True


@dataclass(frozen=True)
class CellConfig:
    """Fixed four-arm elevated-base conveyor-to-LEGO workstation."""

    plate_studs: tuple[int, int] = (8, 8)
    max_layers: int = 4
    base_height: float = 0.08            # m: elevated pedestal so SO101 reaches 4 brick layers
    front_arm_x: float = 0.15            # m: A at (-x, fy), B at (+x, fy)
    front_arm_y: float = -0.27           # m
    back_arm_x: float = 0.14             # m: C at (-x, by), D at (+x, by)
    back_arm_y: float = 0.23             # m
    belt_y: float = -0.125               # m: conveyor runs along +x in front of the baseplate
    belt_top: float = 0.012              # m: belt surface height
    belt_half_width: float = 0.042       # m
    belt_half_len: float = 0.60          # m
    belt_speed: float = 0.025            # m/s
    plate_xy: tuple[float, float] = (0.0, 0.035)
    buf_center_x: float = 0.175          # m: buf_L at (-x, by), buf_R at (+x, by)
    buf_center_y: float = 0.006          # m
    buf_half_size: tuple[float, float] = (0.075, 0.055)
    # Two completely X- and Y-disjoint 2x4-safe diagonal staging spots per buffer (~84 mm apart,
    # >=73 mm clear of the conveyor belt edge) so open jaws on one spot can never clip a neighbour.
    buf_spots_right: tuple[tuple[float, float], ...] = (
        (0.140, 0.032),
        (0.212, -0.010),
    )


@dataclass(frozen=True)
class LLMConfig:
    """Provider-neutral LLM configuration (Jetson-friendly defaults)."""

    provider: str = "deepseek"
    model: str = "deepseek-flash"
    base_url: str | None = None
    api_key: str | None = None
    json_mode: str = "object"
    temperature: float = 0.0
    max_tokens: int = 4096
    num_ctx: int = 4096                 # edge-safe default for 8 GB Jetson Orin Nano
    timeout_s: float = 120.0
    think: bool | None = None
    cache_path: str | None = None


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from a local .env file without overriding existing
    environment variables. Returns the loaded keys."""
    target = path or (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not target.exists():
        return loaded
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)
            loaded[k] = os.environ[k]
    return loaded
