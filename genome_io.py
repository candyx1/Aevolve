from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .dsl import ast_edit_paths
from .models import DataEvolutionProgram


@dataclass(frozen=True, slots=True)
class DSLGenome:
    program: DataEvolutionProgram
    parent_program: DataEvolutionProgram | None

    @property
    def changed_paths(self) -> tuple[str, ...]:
        if self.parent_program is None:
            return ()
        return ast_edit_paths(self.parent_program, self.program)


def serialize_genome(
    program: DataEvolutionProgram,
    parent_program: DataEvolutionProgram | None = None,
) -> str:
    payload: dict[str, Any] = {"schema_version": 1, "program": program.to_dict()}
    if parent_program is not None:
        payload["parent_program"] = parent_program.to_dict()
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_genome(text: str) -> DSLGenome:
    payload = _extract_json(text)
    if "program" in payload:
        program_row = payload["program"]
        parent_row = payload.get("parent_program")
    else:
        program_row = payload
        parent_row = None
    if not isinstance(program_row, Mapping):
        raise ValueError("genome program must be a JSON object")
    if parent_row is not None and not isinstance(parent_row, Mapping):
        raise ValueError("parent_program must be a JSON object")
    return DSLGenome(
        DataEvolutionProgram.from_dict(program_row),
        DataEvolutionProgram.from_dict(parent_row) if parent_row is not None else None,
    )


def validate_lineage(genome: DSLGenome, max_ast_edits: int = 2) -> tuple[str, ...]:
    parent = genome.parent_program
    if parent is None:
        if genome.program.generation != 0:
            raise ValueError("initial genome without parent must have generation=0")
        return ()
    paths = genome.changed_paths
    if not 1 <= len(paths) <= max_ast_edits:
        raise ValueError(f"local mutation must change 1..{max_ast_edits} DSL leaves; got {len(paths)}")
    if genome.program.parent_id != parent.id:
        raise ValueError("child parent_id does not match embedded parent program")
    if genome.program.generation != parent.generation + 1:
        raise ValueError("child generation must equal parent generation + 1")
    return paths


def _extract_json(text: str) -> Mapping[str, Any]:
    value = text.strip()
    tagged = re.search(r"<DATA_EVOLUTION_PROGRAM>(.*?)</DATA_EVOLUTION_PROGRAM>", value, re.S)
    if tagged:
        value = tagged.group(1).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", value, re.S | re.I)
    if fenced:
        value = fenced.group(1).strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("candidate contains no JSON object") from None
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, Mapping):
        raise ValueError("candidate JSON must be an object")
    return parsed
