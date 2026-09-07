from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .archive import Elite
from .engine import SearchResult
from .models import DataEvolutionProgram, GeneratedSample


@dataclass(frozen=True, slots=True)
class DownstreamEvaluation:
    program_id: str
    baseline_accuracy: float
    updated_accuracy: float
    improvement: float
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: Mapping[str, Any] = field(default_factory=dict)


DownstreamRunner = Callable[
    [DataEvolutionProgram, Sequence[GeneratedSample]],
    DownstreamEvaluation,
]


def evaluate_top_elites(
    search: SearchResult,
    runner: DownstreamRunner,
    *,
    top_k: int = 3,
) -> tuple[DownstreamEvaluation, ...]:
    """Run expensive training/held-out repair checks only for the best inner elites."""

    if top_k < 1:
        raise ValueError("top_k must be positive")
    ranked = sorted(search.elites, key=_inner_rank, reverse=True)[:top_k]
    results: list[DownstreamEvaluation] = []
    for elite in ranked:
        result = runner(elite.program, elite.evaluation.samples)
        if result.program_id != elite.program.id:
            raise ValueError("downstream result program_id does not match the evaluated elite")
        expected = float(result.updated_accuracy) - float(result.baseline_accuracy)
        if abs(expected - float(result.improvement)) > 1e-9:
            raise ValueError("downstream improvement must equal updated_accuracy - baseline_accuracy")
        results.append(result)
    return tuple(sorted(results, key=lambda row: row.improvement, reverse=True))


def _inner_rank(elite: Elite) -> tuple[float, float]:
    return elite.evaluation.fitness, float(elite.evaluation.metrics.get("generality", 0.0))
