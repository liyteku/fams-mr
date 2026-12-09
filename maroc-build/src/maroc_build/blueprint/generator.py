"""Slow-loop LLM blueprint generator with deterministic validator repair loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from maroc_build.blueprint.schema import Blueprint, BrickSlot, blueprint_json_schema
from maroc_build.blueprint.validator import ValidationReport, render_ascii, validate_blueprint
from maroc_build.llm.base import LLMClient, LLMError, LLMTruncated, extract_json
from maroc_build.sim.bricks import PALETTE
from maroc_build.sim.reach import ReachMap

PROMPT_VERSION = "bp-v1"

SYSTEM_PROMPT = """You are a 3D Duplo LEGO structural designer for a 4-arm robot workstation.
Given a user's natural-language building instruction (in Chinese or English), design a valid,
physically buildable 3D brick blueprint on a stud baseplate and reply with a single JSON object.

Coordinate system on an {px}x{py} baseplate:
- i: column index from left (0) to right ({px_max}).
- j: row index from front/near (0) to back/far ({py_max}).
- k: vertical layer from bottom (0 = directly on the baseplate) up to {k_max}.

Available Duplo bricks:
- "2x2": square brick covering 2x2 studs: x=[i..i+1], y=[j..j+1] (orient can be "x").
- "2x4": rectangular brick:
  - orient="x" (left-to-right): covers 4 columns x 2 rows -> x=[i..i+3], y=[j..j+1].
  - orient="y" (front-to-back): covers 2 columns x 4 rows -> x=[i..i+1], y=[j..j+3].
- Colors: {colors}.

Physical & robot buildability rules (strictly checked by code):
1. Stay inside the baseplate: 0 <= i, i+width <= {px}; 0 <= j, j+depth <= {py}; 0 <= k <= {k_max}.
2. No two bricks on the same layer k may share any stud cell.
3. Every brick on layer k > 0 MUST rest on at least 2 studs of bricks on layer k-1, and may
   overhang its support bounding box by at most 1 stud in x or y.
4. For bridges, arches, and staggered walls, span gaps or joints cleanly with a "2x4" brick:
   - Example bridge along x: piers at (i=1, j=3, k=0, size="2x2") covering x=[1..2] and
     (i=5, j=3, k=0, size="2x2") covering x=[5..6] leave a 2-stud open gap at x=[3..4]; a deck
     at (i=2, j=3, k=1, size="2x4", orient="x") covers x=[2..5], resting on x=2 (2 studs) of
     the left pier and x=5 (2 studs) of the right pier (4 supported studs total, 0 overhang).
5. Robot gripper clearance: a "2x4" brick is gripped across its narrow side, so avoid sandwiching
   a brick between two neighbours on BOTH narrow sides on the same layer.
6. Keep structures compact and clean (typically 3 to 18 bricks) and faithful to every detail
   (colors, layers, shape, symmetry, gaps/doorways) asked by the user.

Reply with ONLY a JSON object with keys "name", "notes", and "bricks", where each entry in
"bricks" has exact keys: "id", "size", "color", "i", "j", "k", "orient"."""


@dataclass
class GenerationResult:
    ok: bool
    instruction: str
    blueprint: Blueprint | None = None
    report: ValidationReport | None = None
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    cache_hits: int = 0
    errors: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)


def generate_blueprint(
    client: LLMClient,
    instruction: str,
    *,
    plate_studs: tuple[int, int] = (8, 8),
    max_layers: int = 4,
    allowed_colors: tuple[str, ...] | None = None,
    max_bricks: int = 24,
    max_repairs: int = 3,
    max_tokens: int = 4096,
    reach_maps: dict[str, ReachMap] | None = None,
    plate_pos: tuple[float, float, float] | None = None,
    existing_slots: tuple[BrickSlot, ...] = (),
) -> GenerationResult:
    """Generate a validated LEGO Blueprint from natural language with repair feedback.

    When `existing_slots` is non-empty (multi-turn building on an occupied baseplate),
    the LLM is shown the already-seated bricks and asked to output ONLY the new bricks to
    add; the validator merges `existing_slots + new_slots` with `locked_ids` so existing
    bricks cannot be moved, overlapped, or sandwiched.
    """
    colors = allowed_colors or tuple(PALETTE.keys())
    px, py = plate_studs
    system = SYSTEM_PROMPT.format(
        px=px,
        py=py,
        px_max=px - 1,
        py_max=py - 1,
        k_max=max_layers - 1,
        colors=", ".join(colors),
    )
    schema = blueprint_json_schema(plate_studs, max_layers, colors)
    locked_ids = frozenset(s.id for s in existing_slots)
    if existing_slots:
        existing_bp = Blueprint(name="current_plate", plate_studs=plate_studs, slots=existing_slots)
        existing_json = json.dumps(
            [s.to_dict() for s in existing_slots], ensure_ascii=False, indent=2
        )
        user_content = (
            "The baseplate ALREADY has these physically snapped bricks (LOCKED, cannot be moved):\n"
            f"{render_ascii(existing_bp)}\n\n"
            f"Existing locked bricks JSON:\n{existing_json}\n\n"
            "Output ONLY the NEW bricks to add to satisfy the user's follow-up instruction. "
            "Use unique brick IDs different from the existing IDs. Do NOT repeat existing bricks "
            "(if you build on top of or beside them, reference their coordinates cleanly).\n\n"
            f"User instruction:\n{instruction}"
        )
    else:
        user_content = f"User instruction:\n{instruction}"
    messages: list[dict[str, str]] = [{"role": "user", "content": user_content}]
    res = GenerationResult(ok=False, instruction=instruction)

    for attempt in range(1, max_repairs + 2):
        res.attempts = attempt
        try:
            resp = client.complete(system, messages, schema=schema, max_tokens=max_tokens)
        except LLMTruncated as e:
            res.latency_s += e.latency_s
            res.output_tokens += e.output_tokens or 0
            res.errors = [f"truncated: {e}"]
            messages.append(
                {
                    "role": "user",
                    "content": "Your reply was truncated. Output a concise, valid JSON blueprint only.",
                }
            )
            continue
        except LLMError as e:
            res.errors = [f"llm_error: {e}"]
            return res

        res.replies.append(resp.text)
        res.input_tokens += resp.input_tokens or 0
        res.output_tokens += resp.output_tokens or 0
        res.latency_s += resp.latency_s
        if resp.cost_usd is not None:
            res.cost_usd += resp.cost_usd
        if resp.cached:
            res.cache_hits += 1

        try:
            raw = extract_json(resp.text)
            draft_bp = Blueprint.from_dict(raw, plate_studs=plate_studs)
        except (ValueError, KeyError, TypeError) as e:
            errs = [f"JSON format error: {e}"]
            res.errors = errs
            messages.append({"role": "assistant", "content": resp.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your blueprint could not be parsed:\n"
                        f"- {errs[0]}\n"
                        "Please return ONLY a valid JSON object matching the schema."
                    ),
                }
            )
            continue

        if existing_slots:
            # If the LLM echoed identical locked slots despite instructions, drop duplicates cleanly.
            existing_by_id = {s.id: s for s in existing_slots}
            new_slots: list[BrickSlot] = []
            id_conflicts: list[str] = []
            for s in draft_bp.slots:
                if s.id in existing_by_id:
                    if existing_by_id[s.id] == s:
                        continue
                    id_conflicts.append(
                        f"brick id {s.id!r} collides with an existing locked brick; choose a new id"
                    )
                else:
                    new_slots.append(s)
            if id_conflicts or not new_slots:
                errs = id_conflicts or ["no new bricks were added for the follow-up instruction"]
                res.errors = errs
                messages.append({"role": "assistant", "content": resp.text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Fix these issues and output ONLY the new bricks JSON:\n"
                            + "\n".join(f"- {e}" for e in errs)
                        ),
                    }
                )
                continue
            bp = Blueprint(
                name=draft_bp.name,
                plate_studs=plate_studs,
                slots=tuple(existing_slots) + tuple(new_slots),
                notes=draft_bp.notes,
            )
        else:
            bp = draft_bp

        report = validate_blueprint(
            bp,
            max_layers=max_layers,
            allowed_colors=colors,
            max_bricks=max_bricks,
            reach_maps=reach_maps,
            plate_pos=plate_pos,
            locked_ids=locked_ids,
        )
        res.blueprint = bp
        res.report = report
        if report.ok:
            res.ok = True
            res.errors = []
            return res

        res.errors = list(report.errors)
        bullet_errs = "\n".join(f"- {e}" for e in report.errors)
        messages.append({"role": "assistant", "content": resp.text})
        messages.append(
            {
                "role": "user",
                "content": (
                    "The deterministic blueprint validator rejected your design with these errors:\n"
                    f"{bullet_errs}\n"
                    "Fix all errors and return the complete corrected JSON blueprint only."
                ),
            }
        )

    return res
