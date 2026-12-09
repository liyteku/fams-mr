"""Abstract 3D LEGO blueprint representation, decoupled from brick instances and arms."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from maroc_build.sim.bricks import PALETTE, cells, turned

SIZES: dict[str, tuple[int, int]] = {
    "2x2": (2, 2),
    "2x4": (4, 2),
}

ORIENTS = ("x", "y")


@dataclass(frozen=True)
class BrickSlot:
    """One abstract brick requirement in a blueprint."""

    id: str
    size: str                       # "2x2" | "2x4"
    color: str                      # key in PALETTE
    i: int                          # corner stud along x (left -> right)
    j: int                          # corner stud along y (front -> back)
    k: int                          # layer (0 = on baseplate)
    orient: str = "x"               # "x" (long along x) | "y" (long along y)

    @property
    def studs(self) -> tuple[int, int]:
        return SIZES[self.size]

    @property
    def r(self) -> int:
        return 0 if self.orient == "x" else 1

    @property
    def at(self) -> tuple[int, int, int, int]:
        return (self.i, self.j, self.k, self.r)

    @property
    def footprint(self) -> tuple[int, int]:
        return turned(self.studs, self.r)

    def covered_cells(self) -> set[tuple[int, int]]:
        return cells(self.studs, self.at)

    @property
    def spec_key(self) -> tuple[str, str]:
        """Bill-of-materials key: (color, size)."""
        return (self.color, self.size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "size": self.size,
            "color": self.color,
            "i": self.i,
            "j": self.j,
            "k": self.k,
            "orient": self.orient,
        }


@dataclass(frozen=True)
class Blueprint:
    """Complete 3D brick structure to be assembled on a baseplate."""

    name: str
    plate_studs: tuple[int, int]
    slots: tuple[BrickSlot, ...]
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    def bom(self) -> dict[tuple[str, str], int]:
        """Required count of each (color, size) brick."""
        return dict(Counter(s.spec_key for s in self.slots))

    def slot(self, slot_id: str) -> BrickSlot:
        for s in self.slots:
            if s.id == slot_id:
                return s
        raise KeyError(slot_id)

    def support_graph(self) -> dict[str, list[str]]:
        """slot_id -> list of lower-layer slot_ids directly beneath it."""
        by_layer: dict[int, list[tuple[BrickSlot, set[tuple[int, int]]]]] = {}
        for s in self.slots:
            by_layer.setdefault(s.k, []).append((s, s.covered_cells()))
        deps: dict[str, list[str]] = {}
        for s in self.slots:
            if s.k == 0:
                deps[s.id] = []
                continue
            mine = s.covered_cells()
            under = [lo.id for lo, lo_cells in by_layer.get(s.k - 1, ()) if lo_cells & mine]
            deps[s.id] = sorted(under)
        return deps

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "plate_studs": list(self.plate_studs),
            "notes": self.notes,
            "bricks": [s.to_dict() for s in self.slots],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], plate_studs: tuple[int, int] = (8, 8)) -> Blueprint:
        if not isinstance(data, dict):
            raise ValueError("blueprint JSON must be an object")
        raw_bricks = data.get("bricks")
        if not isinstance(raw_bricks, list):
            raise ValueError("blueprint must contain a 'bricks' list")
        ps = data.get("plate_studs")
        if isinstance(ps, list) and len(ps) == 2 and all(isinstance(v, int) for v in ps):
            plate = (int(ps[0]), int(ps[1]))
        else:
            plate = tuple(plate_studs)
        slots: list[BrickSlot] = []
        for idx, b in enumerate(raw_bricks):
            if not isinstance(b, dict):
                raise ValueError(f"brick #{idx} must be an object")
            sid = str(b.get("id") or f"b{idx + 1}").strip()
            size = str(b.get("size", "")).strip().lower()
            if size == "4x2":
                size = "2x4"
            color = str(b.get("color", "")).strip().lower()
            orient = str(b.get("orient", "x")).strip().lower()
            try:
                i = b["i"]
                j = b["j"]
                k = b["k"]
            except KeyError as e:
                raise ValueError(f"brick {sid!r} missing coordinate {e}") from e
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (i, j, k)):
                raise ValueError(f"brick {sid!r} coordinates (i, j, k) must be integers")
            slots.append(BrickSlot(id=sid, size=size, color=color, i=i, j=j, k=k, orient=orient))
        name = str(data.get("name") or "structure").strip()
        notes = str(data.get("notes") or "").strip()
        return cls(name=name, plate_studs=plate, slots=tuple(slots), notes=notes)


def blueprint_json_schema(
    plate_studs: tuple[int, int] = (8, 8),
    max_layers: int = 4,
    allowed_colors: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Strict JSON schema for LLM structured output."""
    colors = list(allowed_colors or PALETTE.keys())
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "notes", "bricks"],
        "properties": {
            "name": {"type": "string"},
            "notes": {"type": "string"},
            "bricks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "size", "color", "i", "j", "k", "orient"],
                    "properties": {
                        "id": {"type": "string"},
                        "size": {"type": "string", "enum": list(SIZES.keys())},
                        "color": {"type": "string", "enum": colors},
                        "i": {"type": "integer", "minimum": 0, "maximum": plate_studs[0] - 1},
                        "j": {"type": "integer", "minimum": 0, "maximum": plate_studs[1] - 1},
                        "k": {"type": "integer", "minimum": 0, "maximum": max_layers - 1},
                        "orient": {"type": "string", "enum": list(ORIENTS)},
                    },
                },
            },
        },
    }
