from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from .regenerate_genome import (
    parse_regenerate_genome,
    serialize_regenerate_genome,
)
from .regenerate_schema import GeneratorProgram, validate_program_mutation


class RegeneratePatch(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    block: str
    old_value: Any
    new_value: Any
    reason: str = ""


def parse_v1_typed_patch(
    text: str, parent_code: str | None = None
) -> Mapping[str, Any]:
    try:
        row = _extract_json(text)
    except ValueError:
        if parent_code is None:
            raise
        row = _derive_patch_from_program_response(text, parent_code)
    patch = RegeneratePatch.model_validate(row, strict=True)
    if patch.block not in {
        "anchor", "synthesis", "representation", "reasoning", "novelty", "answer_space"
    }:
        raise ValueError(f"unsupported mutable block: {patch.block}")
    return patch.model_dump(mode="json")


def materialize_v1_typed_candidate(
    parent_code: str, patch_text: str, system_child_id: str
) -> str:
    del system_child_id
    parent = parse_regenerate_genome(parent_code).program
    patch = RegeneratePatch.model_validate(
        parse_v1_typed_patch(patch_text, parent_code), strict=True
    )
    parent_row = parent.model_dump(mode="json")
    if _canonical(parent_row[patch.block]) != _canonical(patch.old_value):
        raise ValueError(
            f"old_value mismatch for {patch.block}; optimizer must copy the exact parent block"
        )
    child_row = dict(parent_row)
    child_row[patch.block] = patch.new_value
    child = GeneratorProgram.model_validate_json(
        json.dumps(child_row, ensure_ascii=False), strict=True
    )
    changed = validate_program_mutation(parent, child)
    if changed != patch.block:
        raise ValueError(f"declared block {patch.block} does not match actual change {changed}")
    return serialize_regenerate_genome(child, parent)


def v1_phenotype_fingerprint_from_code(code: str) -> str:
    return parse_regenerate_genome(code).program.fingerprint


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _extract_json(text: str) -> Mapping[str, Any]:
    value = text.strip()
    candidates = [
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", value, re.S | re.I)
    ]
    candidates.append(value)
    decoder = json.JSONDecoder()
    rows: list[Mapping[str, Any]] = []
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
            rows.extend(_nested_mappings(decoded))
        except json.JSONDecodeError:
            pass
        for index, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                decoded, _ = decoder.raw_decode(candidate[index:])
            except json.JSONDecodeError:
                continue
            rows.extend(_nested_mappings(decoded))
    required = {"block", "old_value", "new_value"}
    for row in reversed(rows):
        if required <= set(row):
            return row
    raise ValueError("typed patch contains no REGENERATE block mutation")


def _nested_mappings(value: Any) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        rows.append(value)
        for child in value.values():
            rows.extend(_nested_mappings(child))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for child in value:
            rows.extend(_nested_mappings(child))
    elif isinstance(value, str) and "{" in value:
        try:
            rows.extend(_nested_mappings(json.loads(value)))
        except json.JSONDecodeError:
            pass
    return rows


def _derive_patch_from_program_response(
    text: str, parent_code: str
) -> Mapping[str, Any]:
    """Safely recover a one-block patch when an optimizer returns a full child.

    Some OpenAI-compatible models ignore the small patch schema and emit the full
    GeneratorProgram. We accept that response only when strict validation proves
    it differs from the actual parent in exactly one mutable block.
    """

    parent = parse_regenerate_genome(parent_code).program
    decoder = json.JSONDecoder()
    candidates: list[Mapping[str, Any]] = []
    raw_candidates = [text.strip()]
    raw_candidates.extend(
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    )
    for raw in raw_candidates:
        for index, char in enumerate(raw):
            if char != "{":
                continue
            try:
                decoded, _ = decoder.raw_decode(raw[index:])
            except json.JSONDecodeError:
                continue
            candidates.extend(_nested_mappings(decoded))

    required_program = {
        "schema_version",
        "anchor",
        "synthesis",
        "representation",
        "reasoning",
        "novelty",
        "answer_space",
        "output",
    }
    for row in reversed(candidates):
        if required_program <= set(row):
            child = GeneratorProgram.model_validate_json(
                json.dumps(dict(row), ensure_ascii=False), strict=True
            )
            block = validate_program_mutation(parent, child)
            parent_row = parent.model_dump(mode="json")
            child_row = child.model_dump(mode="json")
            return {
                "block": block,
                "old_value": parent_row[block],
                "new_value": child_row[block],
                "reason": "derived from strict one-block full-program response",
            }

    allowed_blocks = {
        "anchor",
        "synthesis",
        "representation",
        "reasoning",
        "novelty",
        "answer_space",
    }
    for row in reversed(candidates):
        block = row.get("block", row.get("target_block"))
        if block in allowed_blocks and "new_value" in row:
            parent_row = parent.model_dump(mode="json")
            return {
                "block": str(block),
                # Never trust a model-provided old_value during recovery.
                "old_value": parent_row[str(block)],
                "new_value": row["new_value"],
                "reason": str(row.get("reason", "derived from partial typed patch")),
            }

    mutable = {
        key: value
        for row in candidates
        for key, value in row.items()
        if key in allowed_blocks
    }
    if len(mutable) == 1:
        block, new_value = next(iter(mutable.items()))
        parent_row = parent.model_dump(mode="json")
        return {
            "block": block,
            "old_value": parent_row[block],
            "new_value": new_value,
            "reason": "derived from strict single-block response",
        }
    raise ValueError("typed patch contains no REGENERATE block mutation")
