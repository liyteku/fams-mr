"""Locate third-party model assets (fetched by scripts/fetch_assets.sh)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MENAGERIE = REPO_ROOT / "third_party" / "mujoco_menagerie"


def so101_xml() -> Path:
    """Path to the Menagerie SO101 MJCF (robot only, no scene)."""
    root = Path(os.environ.get("MAROC_MENAGERIE", _DEFAULT_MENAGERIE))
    path = root / "robotstudio_so101" / "so101.xml"
    if not path.exists():
        raise FileNotFoundError(
            f"SO101 model not found at {path}. Run scripts/fetch_assets.sh "
            "or set MAROC_MENAGERIE to a mujoco_menagerie checkout."
        )
    return path
