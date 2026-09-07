from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Callable, Iterable, Protocol, Sequence

from .dsl import ProgramLimits, validate_program
from .models import DataEvolutionProgram, EvaluationResult, GeneratedSample


class SampleGenerator(Protocol):
    def __call__(self, program: DataEvolutionProgram, sample_count: int) -> Sequence[GeneratedSample]: ...


ValidityJudge = Callable[[GeneratedSample, DataEvolutionProgram], bool]
TargetJudge = Callable[[GeneratedSample, DataEvolutionProgram], float]
ModelErrorScorer = Callable[[Sequence[GeneratedSample]], Sequence[float]]
GeneralityScorer = Callable[[DataEvolutionProgram, Sequence[GeneratedSample]], float]


@dataclass(frozen=True, slots=True)
class FitnessWeights:
    targeting: float = 0.25
    target_effect: float = 0.30
    generality: float = 0.20
    discriminativeness: float = 0.25
    complexity: float = 0.10


@dataclass(frozen=True, slots=True)
class CascadeConfig:
    canary_samples: int = 8
    full_samples: int = 32
    min_validity: float = 0.80
    min_targeting: float = 0.60
    max_reference_error: float = 0.40
    weights: FitnessWeights = FitnessWeights()


class CascadeEvaluator:
    """E0-E3 hard gates followed by behavioral usefulness fitness."""

    def __init__(
        self,
        *,
        weakness_ids: set[str] | frozenset[str],
        generator: SampleGenerator,
        validity_judge: ValidityJudge,
        target_judge: TargetJudge,
        target_error_scorer: ModelErrorScorer,
        reference_error_scorer: ModelErrorScorer,
        generality_scorer: GeneralityScorer | None = None,
        limits: ProgramLimits = ProgramLimits(),
        config: CascadeConfig = CascadeConfig(),
    ) -> None:
        self.weakness_ids = frozenset(weakness_ids)
        self.generator = generator
        self.validity_judge = validity_judge
        self.target_judge = target_judge
        self.target_error_scorer = target_error_scorer
        self.reference_error_scorer = reference_error_scorer
        self.generality_scorer = generality_scorer or (lambda _program, _samples: 0.0)
        self.limits = limits
        self.config = config

    def evaluate(self, program: DataEvolutionProgram) -> EvaluationResult:
        # E0: schema, invariant, and complexity checks.
        report = validate_program(program, self.weakness_ids, self.limits)
        metrics: dict[str, float] = {
            "spec_valid": float(report.valid),
            "complexity": report.complexity,
        }
        if not report.valid:
            return EvaluationResult(program.id, False, "E0", float("-inf"), metrics, report.violations)

        # E1: cheap canary generation and hard semantic validity constraint.
        try:
            canary = tuple(self.generator(program, self.config.canary_samples))
        except Exception as exc:  # evaluator failures are evidence, not engine crashes
            return EvaluationResult(program.id, False, "E1", float("-inf"), metrics, (f"generation_error:{type(exc).__name__}",))
        if not canary:
            return EvaluationResult(program.id, False, "E1", float("-inf"), metrics, ("empty_generation",))
        validity = _rate(self.validity_judge(sample, program) for sample in canary)
        metrics["validity"] = validity
        metrics["canary_samples"] = float(len(canary))
        if validity < self.config.min_validity:
            return EvaluationResult(program.id, False, "E1", float("-inf"), metrics, ("validity_below_threshold",), canary)

        # E2: verify the produced data, not merely the declared target.
        targeting = mean(_unit(self.target_judge(sample, program)) for sample in canary)
        metrics["targeting"] = targeting
        if targeting < self.config.min_targeting:
            return EvaluationResult(program.id, False, "E2", float("-inf"), metrics, ("targeting_below_threshold",), canary)

        # E3: full behavioral panel with a stronger/reference model control.
        samples = canary
        if self.config.full_samples > len(canary):
            try:
                samples = tuple(self.generator(program, self.config.full_samples))
            except Exception as exc:
                return EvaluationResult(program.id, False, "E3", float("-inf"), metrics, (f"generation_error:{type(exc).__name__}",), canary)
        if not samples:
            return EvaluationResult(program.id, False, "E3", float("-inf"), metrics, ("empty_generation",))
        target_errors = _scores(self.target_error_scorer(samples), len(samples), "target")
        reference_errors = _scores(self.reference_error_scorer(samples), len(samples), "reference")
        target_effect = mean(target_errors)
        reference_error = mean(reference_errors)
        discrimination = mean(max(-1.0, min(1.0, t - r)) for t, r in zip(target_errors, reference_errors))
        generality = _unit(self.generality_scorer(program, samples))
        metrics.update(
            {
                "samples": float(len(samples)),
                "target_error": target_effect,
                "reference_error": reference_error,
                "discriminativeness": discrimination,
                "generality": generality,
            }
        )
        if reference_error > self.config.max_reference_error:
            return EvaluationResult(program.id, False, "E3", float("-inf"), metrics, ("reference_model_error_too_high",), samples)
        w = self.config.weights
        fitness = (
            w.targeting * targeting
            + w.target_effect * target_effect
            + w.generality * generality
            + w.discriminativeness * discrimination
            - w.complexity * report.complexity
        )
        metrics["fitness"] = fitness
        return EvaluationResult(program.id, True, "E3", fitness, metrics, (), samples)


def _scores(values: Iterable[float], expected: int, label: str) -> list[float]:
    rows = [_unit(value) for value in values]
    if len(rows) != expected:
        raise ValueError(f"{label} scorer returned {len(rows)} scores for {expected} samples")
    return rows


def _unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _rate(values: Iterable[bool]) -> float:
    rows = list(values)
    return sum(bool(value) for value in rows) / len(rows) if rows else 0.0
