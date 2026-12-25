from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .models import WeaknessCard
from .v1_schema import V1Operator, WeaknessEditProgram
from .v1_strength_compiler import compile_strength_instruction


@dataclass(frozen=True, slots=True)
class SelectedSample:
    index_id: str
    source_id: str
    problem: str
    answer: str
    solution: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class EditorRequest:
    request_id: str
    source: SelectedSample
    variant_index: int
    program: WeaknessEditProgram
    weakness_descriptions: tuple[str, ...]
    prompt: str


@dataclass(frozen=True, slots=True)
class FixedEvaluationPool:
    """Materialized, program-independent source rows used only for fitness evaluation."""

    sample_ids: tuple[str, ...]
    seed: int
    dataset_size: int
    hard_sample_count: int
    source_fingerprint: str
    fingerprint: str
    target_weakness_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "fixed_isolated_eval_pool",
            "sample_ids": list(self.sample_ids),
            "seed": self.seed,
            "dataset_size": self.dataset_size,
            "hard_sample_count": self.hard_sample_count,
            "source_fingerprint": self.source_fingerprint,
            "fingerprint": self.fingerprint,
            "target_weakness_ids": list(self.target_weakness_ids),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "FixedEvaluationPool":
        if row.get("kind") != "fixed_isolated_eval_pool":
            raise ValueError("invalid evaluation pool kind")
        sample_ids = tuple(str(value) for value in row.get("sample_ids", ()))
        expected = _pool_fingerprint(sample_ids)
        supplied = str(row.get("fingerprint", expected))
        if not sample_ids:
            raise ValueError("evaluation pool is empty")
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("evaluation pool contains duplicate sample ids")
        if supplied != expected:
            raise ValueError("evaluation pool fingerprint does not match sample ids")
        dataset_size = int(row.get("dataset_size", 0))
        source_fingerprint = str(row.get("source_fingerprint", ""))
        if dataset_size < len(sample_ids):
            raise ValueError("evaluation pool dataset size is invalid")
        if len(source_fingerprint) != 64:
            raise ValueError("evaluation pool source fingerprint is missing or invalid")
        return cls(
            sample_ids=sample_ids,
            seed=int(row.get("seed", 42)),
            dataset_size=dataset_size,
            hard_sample_count=int(row.get("hard_sample_count", 0)),
            source_fingerprint=source_fingerprint,
            fingerprint=expected,
            target_weakness_ids=tuple(map(str, row.get("target_weakness_ids", ()))),
        )


def build_fixed_evaluation_pool(
    dataset: Sequence[Mapping[str, Any]],
    correctness: Sequence[int],
    *,
    size: int,
    seed: int = 42,
    candidate_ids: Iterable[str] | None = None,
    target_weakness_ids: Iterable[str] = (),
) -> FixedEvaluationPool:
    """Materialize an immutable pool, optionally restricted to one target membership."""
    if len(dataset) != len(correctness):
        raise ValueError("dataset and correctness lengths differ")
    available = (
        list(map(str, range(len(dataset))))
        if candidate_ids is None
        else sorted(set(map(str, candidate_ids)), key=int)
    )
    if any(int(value) < 0 or int(value) >= len(dataset) for value in available):
        raise ValueError("candidate pool contains an out-of-range sample id")
    if not 1 <= size <= len(available):
        raise ValueError("evaluation pool size must be within the candidate membership")
    rng = random.Random(seed)
    sample_ids = tuple(rng.sample(available, size))
    return FixedEvaluationPool(
        sample_ids=sample_ids,
        seed=seed,
        dataset_size=len(dataset),
        hard_sample_count=sum(int(correctness[int(value)]) == 0 for value in sample_ids),
        source_fingerprint=_evaluation_source_fingerprint(dataset, correctness),
        fingerprint=_pool_fingerprint(sample_ids),
        target_weakness_ids=tuple(map(str, target_weakness_ids)),
    )


def load_fixed_evaluation_pool(path: str | Path) -> FixedEvaluationPool:
    return FixedEvaluationPool.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class SampleSelector:
    def __init__(
        self,
        cards: Iterable[WeaknessCard],
        dataset: Sequence[Mapping[str, Any]],
        correctness: Sequence[int],
        *,
        seed: int = 42,
    ) -> None:
        if len(dataset) != len(correctness):
            raise ValueError("dataset and correctness lengths differ")
        self.cards = {card.id: card for card in cards}
        self.dataset = dataset
        self.correctness = correctness
        self.seed = seed

    def select(self, program: WeaknessEditProgram, *, limit: int | None = None) -> tuple[SelectedSample, ...]:
        cards = [self.cards[identifier] for identifier in program.target.weakness_ids]
        sets = [set(card.positive_samples) for card in cards]
        if program.target.logic == "AND":
            members = set.intersection(*sets)
        else:
            members = sets[0]
        hard = {sample_id for sample_id in members if self.correctness[int(sample_id)] == 0}
        candidates = hard or members
        strategy = program.select.strategy
        if strategy == "high_membership":
            ordered = sorted(candidates, key=lambda value: (_stable_rank(program.program_id, value), int(value)))
        elif strategy == "boundary":
            if len(sets) == 2:
                boundary = (sets[0] ^ sets[1])
                boundary_hard = {value for value in boundary if self.correctness[int(value)] == 0}
                candidates = boundary_hard or boundary or candidates
            ordered = sorted(candidates, key=lambda value: (_stable_rank("boundary", value), int(value)))
        else:
            ordered = sorted(candidates, key=int)
            rng = random.Random(self.seed + int(_stable_rank(program.program_id, "selector")[:8], 16))
            rng.shuffle(ordered)
        count = min(program.select.sample_count, limit or program.select.sample_count, len(ordered))
        return tuple(self._sample(sample_id) for sample_id in ordered[:count])

    def select_fixed(
        self,
        pool: FixedEvaluationPool,
        *,
        limit: int,
    ) -> tuple[SelectedSample, ...]:
        """Read a fixed pool prefix; candidate fields never participate in selection."""
        if pool.dataset_size and pool.dataset_size != len(self.dataset):
            raise ValueError("evaluation pool dataset size does not match loaded dataset")
        if pool.source_fingerprint and pool.source_fingerprint != _evaluation_source_fingerprint(
            self.dataset, self.correctness
        ):
            raise ValueError("evaluation pool source fingerprint does not match loaded data")
        if limit < 1 or limit > len(pool.sample_ids):
            raise ValueError("evaluation sample limit exceeds fixed evaluation pool")
        for sample_id in pool.sample_ids:
            index = int(sample_id)
            if index < 0 or index >= len(self.dataset):
                raise ValueError(f"evaluation pool sample out of range: {sample_id}")
        return tuple(self._sample(sample_id) for sample_id in pool.sample_ids[:limit])

    def _sample(self, sample_id: str) -> SelectedSample:
        row = self.dataset[int(sample_id)]
        return SelectedSample(
            index_id=sample_id,
            source_id=str(row.get("id", sample_id)),
            problem=str(row.get("input", row.get("problem", row.get("question", "")))),
            answer=str(row.get("answer", "")),
            solution=str(row.get("solution", row.get("metadata", {}).get("reference_solution", ""))),
            metadata=dict(row.get("metadata", {})),
        )


class DSLInterpreter:
    """Immutable compiler from primitive programs to editor requests."""

    def __init__(self, cards: Iterable[WeaknessCard]) -> None:
        self.cards = {card.id: card for card in cards}

    def compile_requests(
        self,
        program: WeaknessEditProgram,
        samples: Sequence[SelectedSample],
        *,
        variants_per_sample: int | None = None,
    ) -> tuple[EditorRequest, ...]:
        descriptions = tuple(self.cards[value].description for value in program.target.weakness_ids)
        requests: list[EditorRequest] = []
        variants = program.generate.variants_per_sample if variants_per_sample is None else variants_per_sample
        if variants < 1:
            raise ValueError("variants_per_sample must be positive")
        for sample in samples:
            for variant in range(variants):
                request_id = f"{program.program_id}:{sample.index_id}:v{variant}"
                requests.append(
                    EditorRequest(
                        request_id,
                        sample,
                        variant,
                        program,
                        descriptions,
                        self._prompt(program, sample, descriptions, variant),
                    )
                )
        return tuple(requests)

    def _prompt(
        self,
        program: WeaknessEditProgram,
        sample: SelectedSample,
        descriptions: tuple[str, ...],
        variant: int,
    ) -> str:
        target = " AND ".join(descriptions)
        steps = "\n\n".join(
            f"Step {index}: {_operator_instruction(operator)}"
            for index, operator in enumerate(program.edit.operators, 1)
        )
        if program.is_regenerate:
            source_contract = (
                "Synthesize a new, self-contained problem. The source example is inspiration only. "
                "Derive a new reference answer and a rigorous solution; do not copy its wording or values."
            )
        else:
            source_contract = (
                "Transform the source problem. Preserve its exact reference answer, mathematical domain, "
                "core task, and validity. Do not introduce an alternative valid answer."
            )
        return f"""You are a fixed DSL editor, not an optimizer. Execute the supplied primitive sequence exactly.

Target weakness:
{target}

Variant index: {variant}

{steps}

Execution contract:
{source_contract}
At most {program.constraint.max_new_requirements} new requirements may be introduced.

Source problem:
{sample.problem}

Source reference answer:
{sample.answer}

Source reference solution:
{sample.solution}

Return exactly one JSON object with these fields:
{{
  "problem": "...",
  "answer": "...",
  "solution": "...",
  "target_weakness_present": true,
  "applied_operators": {json.dumps([operator.op for operator in program.edit.operators])}
}}
Do not return markdown or commentary."""


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _operator_instruction(operator: V1Operator) -> str:
    compiled = compile_strength_instruction(operator.op, operator.mode, operator.strength)
    novelty = (
        f" Independently enforce distributional novelty={operator.novelty}; novelty does not change strength."
        if operator.novelty
        else ""
    )
    return f"Apply {operator.op}/{operator.mode}/strength={operator.strength}: {compiled}{novelty}"


def _stable_rank(namespace: str, value: str) -> str:
    return hashlib.sha256(f"{namespace}:{value}".encode()).hexdigest()


def _pool_fingerprint(sample_ids: Sequence[str]) -> str:
    payload = json.dumps(list(sample_ids), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _evaluation_source_fingerprint(
    dataset: Sequence[Mapping[str, Any]], correctness: Sequence[int]
) -> str:
    payload = json.dumps(
        {"dataset": list(dataset), "correctness": [int(value) for value in correctness]},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()
