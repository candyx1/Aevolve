from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Iterable

from .dsl import ProgramLimits, ast_edit_paths, replace_path, validate_program
from .models import DataEvolutionProgram


@dataclass(frozen=True, slots=True)
class ProgramPatch:
    path: str
    value: Any


@dataclass(frozen=True, slots=True)
class MutationResult:
    child: DataEvolutionProgram
    changed_paths: tuple[str, ...]


class LocalMutationOperator:
    """Applies explicit AST patches and enforces a per-generation edit budget."""

    def __init__(
        self,
        weakness_ids: set[str] | frozenset[str],
        *,
        max_ast_edits: int = 2,
        limits: ProgramLimits = ProgramLimits(),
    ) -> None:
        if max_ast_edits < 1:
            raise ValueError("max_ast_edits must be positive")
        self.weakness_ids = frozenset(weakness_ids)
        self.max_ast_edits = max_ast_edits
        self.limits = limits

    def apply(self, parent: DataEvolutionProgram, patches: Iterable[ProgramPatch]) -> MutationResult:
        rows = list(patches)
        if not rows:
            raise ValueError("mutation requires at least one patch")
        if len({row.path for row in rows}) != len(rows):
            raise ValueError("mutation contains duplicate paths")
        child = parent
        for patch in rows:
            value = tuple(patch.value) if patch.path == "target.weaknesses" else patch.value
            child = replace_path(child, patch.path, value)
        paths = ast_edit_paths(parent, child)
        if not paths:
            raise ValueError("mutation is a no-op")
        if len(paths) > self.max_ast_edits:
            raise ValueError(f"mutation budget exceeded: {len(paths)} > {self.max_ast_edits}")
        report = validate_program(child, self.weakness_ids, self.limits)
        if not report.valid:
            raise ValueError("invalid child program: " + "; ".join(report.violations))
        digest = hashlib.sha256((parent.id + repr(rows) + str(parent.generation + 1)).encode()).hexdigest()[:10]
        child = replace(
            child,
            id=f"{parent.id}.g{parent.generation + 1}.{digest}",
            generation=parent.generation + 1,
            parent_id=parent.id,
            origin="local_mutation",
        )
        return MutationResult(child, paths)

    def neighborhood(self, parent: DataEvolutionProgram) -> list[list[ProgramPatch]]:
        """A deterministic built-in neighborhood; LLM proposers may supply other patches."""

        candidates: list[list[ProgramPatch]] = []
        for delta in (-0.15, 0.15):
            value = round(max(0.0, min(1.0, parent.strategy.intensity + delta)), 3)
            if value != parent.strategy.intensity:
                candidates.append([ProgramPatch("strategy.intensity", value)])
        alternate_pool = "boundary_pool" if parent.select.pool == "hard_pool" else "hard_pool"
        candidates.append([ProgramPatch("select.pool", alternate_pool)])
        candidates.append([ProgramPatch("target.logic", "OR" if parent.target.logic == "AND" else "AND")])
        current = set(parent.target.weaknesses)
        for weakness_id in sorted(self.weakness_ids - current):
            if len(current) < self.limits.max_target_weaknesses:
                candidates.append([ProgramPatch("target.weaknesses", (*parent.target.weaknesses, weakness_id))])
        return candidates
