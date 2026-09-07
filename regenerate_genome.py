from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .regenerate_schema import GeneratorProgram, validate_program_mutation


@dataclass(frozen=True, slots=True)
class RegenerateGenome:
    program: GeneratorProgram
    parent_program: GeneratorProgram | None = None

    def validate_lineage(self) -> str | None:
        if self.parent_program is None:
            return None
        return validate_program_mutation(self.parent_program, self.program)


def serialize_regenerate_genome(
    program: GeneratorProgram, parent_program: GeneratorProgram | None = None
) -> str:
    row: dict[str, Any] = {
        "genome_schema": "REGENERATE_ONLY_V1",
        "program": program.model_dump(mode="json"),
    }
    if parent_program is not None:
        row["parent_program"] = parent_program.model_dump(mode="json")
    return json.dumps(row, ensure_ascii=False, indent=2)


def parse_regenerate_genome(text: str) -> RegenerateGenome:
    row = _extract_json(text)
    if row.get("genome_schema") != "REGENERATE_ONLY_V1":
        raise ValueError("candidate is not a REGENERATE_ONLY_V1 genome")
    program = GeneratorProgram.model_validate_json(
        json.dumps(row.get("program"), ensure_ascii=False), strict=True
    )
    parent_row = row.get("parent_program")
    parent = (
        GeneratorProgram.model_validate_json(
            json.dumps(parent_row, ensure_ascii=False), strict=True
        )
        if parent_row is not None
        else None
    )
    genome = RegenerateGenome(program, parent)
    genome.validate_lineage()
    return genome


def _extract_json(text: str) -> Mapping[str, Any]:
    value = text.strip()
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
