from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .v1_schema import WeaknessEditProgram, validate_v1_lineage


@dataclass(frozen=True, slots=True)
class V1Genome:
    program: WeaknessEditProgram
    parent_program: WeaknessEditProgram | None = None

    def validate_lineage(self) -> tuple[str, ...]:
        if self.parent_program is None:
            if self.program.version != 1 or self.program.parent_program_id is not None:
                raise ValueError("initial V1 genome must have version=1 and no parent_program_id")
            return ()
        return validate_v1_lineage(self.parent_program, self.program)


def serialize_v1_genome(
    program: WeaknessEditProgram,
    parent_program: WeaknessEditProgram | None = None,
) -> str:
    payload: dict[str, Any] = {"schema_version": 1, "program": program.to_dict()}
    if parent_program is not None:
        payload["parent_program"] = parent_program.to_dict()
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_v1_genome(text: str) -> V1Genome:
    row = _extract_json(text)
    program = row.get("program", row)
    parent = row.get("parent_program") if "program" in row else None
    if not isinstance(program, Mapping) or (parent is not None and not isinstance(parent, Mapping)):
        raise ValueError("V1 genome program/parent_program must be objects")
    return V1Genome(
        WeaknessEditProgram.from_dict(program),
        WeaknessEditProgram.from_dict(parent) if parent is not None else None,
    )


def validate_v1_actual_lineage(
    genome: V1Genome,
    actual_parent_code: str | None,
    *,
    require_actual_parent: bool = True,
) -> tuple[str, ...]:
    """Bind the self-declared V1 parent to OpenEvolve's selected parent code."""
    if genome.parent_program is None:
        return genome.validate_lineage()
    if not actual_parent_code:
        if require_actual_parent:
            raise ValueError("actual OpenEvolve parent context is missing")
        return genome.validate_lineage()
    actual_parent = parse_v1_genome(actual_parent_code).program
    if genome.parent_program != actual_parent:
        raise ValueError(
            "declared parent_program does not match the actual OpenEvolve parent program"
        )
    return validate_v1_lineage(actual_parent, genome.program)


def _extract_json(text: str) -> Mapping[str, Any]:
    value = text.strip()
    tagged = re.search(r"<WEAKNESS_EDIT_PROGRAM>(.*?)</WEAKNESS_EDIT_PROGRAM>", value, re.S)
    if tagged:
        value = tagged.group(1).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", value, re.S | re.I)
    if fenced:
        value = fenced.group(1).strip()
    try:
        row = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("candidate contains no JSON object") from None
        row = json.loads(value[start : end + 1])
    if not isinstance(row, Mapping):
        raise ValueError("candidate JSON must be an object")
    return row
