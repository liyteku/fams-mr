"""Stage-1 slow loop: natural language -> validated 3D LEGO Blueprint."""

from maroc_build.blueprint.generator import GenerationResult, generate_blueprint
from maroc_build.blueprint.schema import Blueprint, BrickSlot, blueprint_json_schema
from maroc_build.blueprint.validator import ValidationReport, render_ascii, validate_blueprint

__all__ = [
    "Blueprint",
    "BrickSlot",
    "GenerationResult",
    "ValidationReport",
    "blueprint_json_schema",
    "generate_blueprint",
    "render_ascii",
    "validate_blueprint",
]
