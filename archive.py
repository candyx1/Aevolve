from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import DataEvolutionProgram, EvaluationResult


@dataclass(frozen=True, slots=True)
class Elite:
    program: DataEvolutionProgram
    evaluation: EvaluationResult
    descriptor: tuple[int, int]


@dataclass(frozen=True, slots=True)
class ArchiveUpdate:
    accepted: bool
    replaced_program_id: str | None
    descriptor: tuple[int, int]


class MapElitesArchive:
    """Weakness scope x intervention strength MAP-Elites archive."""

    def __init__(self, scope_bins: int = 3, strength_bins: int = 3) -> None:
        if scope_bins < 1 or strength_bins < 1:
            raise ValueError("archive bin counts must be positive")
        self.scope_bins = scope_bins
        self.strength_bins = strength_bins
        self._cells: dict[tuple[int, int], Elite] = {}

    def descriptor(self, program: DataEvolutionProgram) -> tuple[int, int]:
        scope = min(self.scope_bins - 1, max(0, len(program.target.weaknesses) - 1))
        strength = min(self.strength_bins - 1, int(program.strategy.intensity * self.strength_bins))
        return scope, strength

    def add(self, program: DataEvolutionProgram, evaluation: EvaluationResult) -> ArchiveUpdate:
        descriptor = self.descriptor(program)
        if not evaluation.passed:
            return ArchiveUpdate(False, None, descriptor)
        incumbent = self._cells.get(descriptor)
        if incumbent is not None and _rank(incumbent.evaluation) >= _rank(evaluation):
            return ArchiveUpdate(False, None, descriptor)
        replaced = incumbent.program.id if incumbent else None
        self._cells[descriptor] = Elite(program, evaluation, descriptor)
        return ArchiveUpdate(True, replaced, descriptor)

    def elites(self) -> tuple[Elite, ...]:
        return tuple(self._cells[key] for key in sorted(self._cells))

    def best(self) -> Elite | None:
        return max(self._cells.values(), key=lambda elite: _rank(elite.evaluation), default=None)

    def merge(self, elites: Iterable[Elite]) -> None:
        for elite in elites:
            self.add(elite.program, elite.evaluation)

    @property
    def coverage(self) -> float:
        return len(self._cells) / (self.scope_bins * self.strength_bins)

    def __len__(self) -> int:
        return len(self._cells)


def _rank(result: EvaluationResult) -> tuple[float, float, float]:
    return (
        result.fitness,
        float(result.metrics.get("generality", 0.0)),
        float(result.metrics.get("validity", 0.0)),
    )
