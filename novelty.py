from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from .dsl import program_fingerprint
from .models import DataEvolutionProgram


@dataclass(frozen=True, slots=True)
class NoveltyDecision:
    novel: bool
    nearest_id: str | None
    similarity: float


class NoveltyFilter:
    def __init__(self, semantic_similarity_threshold: float = 0.94) -> None:
        self.threshold = semantic_similarity_threshold
        self._programs: dict[str, DataEvolutionProgram] = {}

    def check(self, program: DataEvolutionProgram) -> NoveltyDecision:
        fingerprint = program_fingerprint(program)
        if fingerprint in self._programs:
            return NoveltyDecision(False, self._programs[fingerprint].id, 1.0)
        nearest_id: str | None = None
        nearest = 0.0
        for existing in self._programs.values():
            if _structural_key(existing) != _structural_key(program):
                continue
            similarity = SequenceMatcher(
                None,
                _normalize(existing.strategy.mechanism),
                _normalize(program.strategy.mechanism),
            ).ratio()
            if similarity > nearest:
                nearest, nearest_id = similarity, existing.id
        return NoveltyDecision(nearest < self.threshold, nearest_id, nearest)

    def add(self, program: DataEvolutionProgram) -> NoveltyDecision:
        decision = self.check(program)
        if decision.novel:
            self._programs[program_fingerprint(program)] = program
        return decision

    def extend(self, programs: Iterable[DataEvolutionProgram]) -> None:
        for program in programs:
            self.add(program)


def _structural_key(program: DataEvolutionProgram) -> tuple[object, ...]:
    return (
        tuple(sorted(program.target.weaknesses)),
        program.target.logic,
        program.select.pool,
        program.select.difficulty,
        round(program.strategy.intensity, 1),
        program.constraint,
        program.validate,
    )


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))
