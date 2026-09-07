from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Mapping

from .models import DataEvolutionProgram


@dataclass(frozen=True, slots=True)
class ProgramLimits:
    max_target_weaknesses: int = 3
    max_free_text_tokens: int = 120
    max_variants_per_sample: int = 4
    max_new_requirements: int = 3


@dataclass(frozen=True, slots=True)
class ValidationReport:
    valid: bool
    violations: tuple[str, ...]
    complexity: float


_LEAF_PATHS = (
    "target.weaknesses",
    "target.logic",
    "select.pool",
    "select.membership_threshold",
    "select.difficulty",
    "strategy.mechanism",
    "strategy.intensity",
    "strategy.variants_per_sample",
    "constraint.preserve_answer",
    "constraint.preserve_domain",
    "constraint.max_new_requirements",
    "validate.semantic_validity",
    "validate.target_presence",
)


def validate_program(
    program: DataEvolutionProgram,
    weakness_ids: set[str] | frozenset[str],
    limits: ProgramLimits = ProgramLimits(),
) -> ValidationReport:
    violations: list[str] = []
    if not program.id.strip():
        violations.append("empty_program_id")
    targets = program.target.weaknesses
    if not targets:
        violations.append("empty_target")
    if len(targets) != len(set(targets)):
        violations.append("duplicate_target")
    unknown = sorted(set(targets) - set(weakness_ids))
    if unknown:
        violations.append("unknown_weakness:" + ",".join(unknown))
    if len(targets) > limits.max_target_weaknesses:
        violations.append("target_complexity_exceeded")
    if program.target.logic not in {"AND", "OR"}:
        violations.append("invalid_target_logic")
    if program.select.pool not in {"all", "hard_pool", "boundary_pool", "control_pool"}:
        violations.append("invalid_pool")
    if program.select.difficulty not in {"any", "low", "medium", "high"}:
        violations.append("invalid_difficulty")
    if not 0.0 <= program.select.membership_threshold <= 1.0:
        violations.append("membership_threshold_out_of_range")
    if not program.strategy.mechanism.strip():
        violations.append("empty_mechanism")
    token_count = len(program.strategy.mechanism.split())
    if token_count > limits.max_free_text_tokens:
        violations.append("semantic_slot_too_long")
    if not 0.0 <= program.strategy.intensity <= 1.0:
        violations.append("intensity_out_of_range")
    if not 1 <= program.strategy.variants_per_sample <= limits.max_variants_per_sample:
        violations.append("variants_per_sample_out_of_range")
    if not 0 <= program.constraint.max_new_requirements <= limits.max_new_requirements:
        violations.append("max_new_requirements_out_of_range")
    # Answer preservation is an immutable V1 safety invariant.
    if not program.constraint.preserve_answer:
        violations.append("answer_preservation_required")
    complexity = (
        len(targets) / max(1, limits.max_target_weaknesses)
        + token_count / max(1, limits.max_free_text_tokens)
        + program.strategy.variants_per_sample / max(1, limits.max_variants_per_sample)
        + program.constraint.max_new_requirements / max(1, limits.max_new_requirements)
    ) / 4.0
    return ValidationReport(not violations, tuple(violations), min(1.0, complexity))


def canonical_json(program: DataEvolutionProgram, *, include_identity: bool = False) -> str:
    row = program.to_dict()
    if not include_identity:
        for key in ("id", "generation", "parent_id", "origin"):
            row.pop(key, None)
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def program_fingerprint(program: DataEvolutionProgram) -> str:
    return hashlib.sha256(canonical_json(program).encode("utf-8")).hexdigest()


def ast_edit_paths(parent: DataEvolutionProgram, child: DataEvolutionProgram) -> tuple[str, ...]:
    before, after = parent.to_dict(), child.to_dict()
    changed: list[str] = []
    for path in _LEAF_PATHS:
        left: Any = before
        right: Any = after
        for part in path.split("."):
            left = left[part]
            right = right[part]
        if left != right:
            changed.append(path)
    return tuple(changed)


def ast_edit_distance(parent: DataEvolutionProgram, child: DataEvolutionProgram) -> int:
    return len(ast_edit_paths(parent, child))


def replace_path(program: DataEvolutionProgram, path: str, value: Any) -> DataEvolutionProgram:
    """Replace one known DSL leaf without exposing arbitrary object mutation."""

    section_name, field_name = path.split(".", 1)
    if path not in _LEAF_PATHS:
        raise ValueError(f"unknown or immutable DSL path: {path}")
    section = getattr(program, section_name)
    updated = replace(section, **{field_name: value})
    return replace(program, **{section_name: updated})


def parse_program(value: str | Mapping[str, Any]) -> DataEvolutionProgram:
    row = json.loads(value) if isinstance(value, str) else value
    if not isinstance(row, Mapping):
        raise ValueError("program must be a JSON object")
    return DataEvolutionProgram.from_dict(row)
