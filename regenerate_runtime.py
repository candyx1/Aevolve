from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from .regenerate_schema import GeneratorProgram, LineageContext
from .regenerate_schema import sha256_json
from .anchors.schema import AnchorBundle, AnchorRecord
from .anchors.core import read_jsonl as read_anchor_jsonl
from .v1_editor import (
    EditorRequest,
    EditorTrace,
    EditorVerifierPool,
    OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier,
    TargetPrediction,
)
from .v1_interpreter import SelectedSample, load_jsonl
from .v1_math_verifier import MathAnswerVerifier, MathVerificationInput
from .v1_schema import (
    V1Constraint,
    V1Edit,
    V1Generate,
    V1Operator,
    V1Select,
    V1Target,
    V1Validate,
    WeaknessEditProgram,
)
from .v1_surrogate import GradientClient, normalize_math_answer, semantic_entropy


@dataclass(frozen=True, slots=True)
class RegenerateRuntimeConfig:
    trace_dir: str | None = None
    kbu_samples: int = 8
    kbu_q_low: float = 0.25
    kbu_q_high: float = 0.75
    min_boundary_count: int = 4
    gradient_subset_size: int = 4
    bootstrap_samples: int = 200
    score_seed: int = 42
    target_workers: int = 4
    editor_max_tokens: int = 16384
    verifier_max_tokens: int = 16384


@dataclass(frozen=True, slots=True)
class CandidateBehavior:
    request_id: str
    answers: tuple[str, ...]
    correctness: tuple[bool, ...]
    protocol_failures: int
    kbu: float
    boundary_score: float
    category: str
    answer_classes: tuple[int, ...] = ()
    equivalence_methods: tuple[str, ...] = ()
    protocol_error_details: tuple[str, ...] = ()


class RegenerateRuntimeEvaluator:
    """Cost-bounded REGENERATE evaluator with a fixed attempted denominator."""

    def __init__(
        self,
        *,
        context: LineageContext,
        generation: EditorVerifierPool,
        independent_solver: OpenAICompatibleTargetModel,
        target: OpenAICompatibleTargetModel,
        verifier: OpenAICompatibleVerifier,
        gradient_client: GradientClient,
        config: RegenerateRuntimeConfig,
    ) -> None:
        self.context = context
        self.dataset = load_jsonl(context.dataset_path)
        self.generation = generation
        self.independent_solver = independent_solver
        self.target = target
        self.verifier = verifier
        self.gradient_client = gradient_client
        self.config = config
        self.math_verifier = MathAnswerVerifier(required=False)
        self.trace_dir = Path(config.trace_dir).resolve() if config.trace_dir else None
        self._rows = {str(index): row for index, row in enumerate(self.dataset)}
        self._anchor_records: dict[str, AnchorRecord] = {}
        self._bundles: tuple[AnchorBundle, ...] = ()
        if context.anchor_dataset_path:
            self._anchor_records = {
                row.problem_id: row
                for row in read_anchor_jsonl(context.anchor_dataset_path, AnchorRecord)
            }
        if context.anchor_bundle_manifest:
            available = {
                row.bundle_id: row
                for row in read_anchor_jsonl(
                    context.anchor_bundle_manifest, AnchorBundle
                )
            }
            missing = set(context.evaluation_bundle_ids) - set(available)
            if missing:
                raise ValueError(f"unknown frozen bundle ids: {sorted(missing)}")
            self._bundles = tuple(
                available[value] for value in context.evaluation_bundle_ids
            )
        for sample_id in context.anchor_sample_ids:
            if sample_id not in (self._anchor_records or self._rows):
                raise ValueError(
                    f"anchor_sample_ids contains unknown sample {sample_id}"
                )
        for sample_id in context.probe_sample_ids:
            if sample_id not in self._rows:
                raise ValueError(
                    f"probe_sample_ids contains unknown sample {sample_id}"
                )

    def evaluate(self, program: GeneratorProgram) -> dict[str, Any]:
        cache_path = self._cache_path(program)
        if cache_path is not None and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            metrics = dict(cached["metrics"])
            metrics["cache_hit"] = 1.0
            return metrics
        calls_before = {
            "editor_api_calls": self.generation.editor.request_count,
            "verifier_api_calls": self.verifier.request_count,
            "gold_solver_api_calls": self.independent_solver.request_count,
            "target_api_calls": self.target.request_count,
        }
        requests = self._compile_requests(program)
        # A generation attempt is the unit of the denominator.  There is no
        # replacement source and no retry-until-valid quota.
        traces = self._reject_anchor_duplicates(
            self.generation.execute_fixed_pool(requests)
        )
        verified, gold_diagnostics = self._independent_gold_gate(program, traces)
        behaviors = self._measure_target(verified)
        metrics = self._score(program, traces, verified, behaviors, gold_diagnostics)
        clients = {
            "editor_api_calls": self.generation.editor,
            "verifier_api_calls": self.verifier,
            "gold_solver_api_calls": self.independent_solver,
            "target_api_calls": self.target,
        }
        for name, before in calls_before.items():
            metrics[name] = float(clients[name].request_count - before)
        metrics["verification_stack_api_calls"] = (
            metrics["verifier_api_calls"] + metrics["gold_solver_api_calls"]
        )
        metrics["cache_hit"] = 0.0
        self._write_trace(program, traces, behaviors, gold_diagnostics, metrics)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "cache_schema": "REGENERATE_ONLY_V1_EVAL_v7",
                        "program_hash": program.fingerprint,
                        "metrics": metrics,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            temporary.replace(cache_path)
        return metrics

    def _cache_path(self, program: GeneratorProgram) -> Path | None:
        if self.trace_dir is None:
            return None
        key = sha256_json(
            {
                "cache_schema": "REGENERATE_ONLY_V1_EVAL_v7",
                "program": program.canonical_dict(),
                "target_hash": self.context.target_hash,
                "verifier_model": self.verifier.endpoint.model,
                "gold_solver_model": self.independent_solver.endpoint.model,
                "source_manifest_hash": self.context.source_manifest_hash,
                "evaluation_bundle_ids": self.context.evaluation_bundle_ids,
                "lineage_id": self.context.lineage_id,
                "config": {
                    "kbu_samples": self.config.kbu_samples,
                    "q_low": self.config.kbu_q_low,
                    "q_high": self.config.kbu_q_high,
                    "min_boundary_count": self.config.min_boundary_count,
                    "gradient_subset_size": self.config.gradient_subset_size,
                    "bootstrap_samples": self.config.bootstrap_samples,
                    "score_seed": self.config.score_seed,
                    "editor_max_tokens": self.config.editor_max_tokens,
                    "verifier_max_tokens": self.config.verifier_max_tokens,
                },
            }
        )
        return self.trace_dir.parent / "cache" / "evaluations" / f"{key}.json"

    def _compile_requests(self, program: GeneratorProgram) -> tuple[EditorRequest, ...]:
        anchors = [
            self._selected_anchor(sample_id)
            for sample_id in self.context.anchor_sample_ids
        ]
        legacy = _legacy_program(
            program,
            self.context,
            max_output_tokens=self.config.editor_max_tokens,
        )
        descriptions = (self.context.weakness_description,)
        requests = []
        for attempt in range(program.output.attempted_candidates):
            bundle = (
                self._bundles[attempt % len(self._bundles)] if self._bundles else None
            )
            bundle_anchors = (
                [
                    self._selected_anchor(sample_id)
                    for sample_id in bundle.all_anchor_ids
                ]
                if bundle
                else [anchors[attempt % len(anchors)]]
            )
            anchor = bundle_anchors[0]
            source = SelectedSample(
                index_id=f"{anchor.index_id}:attempt:{attempt}",
                source_id=anchor.source_id,
                problem=anchor.problem,
                answer=anchor.answer,
                solution=anchor.solution,
                metadata=dict(anchor.metadata)
                | {
                    "anchor_bundle_id": bundle.bundle_id
                    if bundle
                    else "legacy_single_anchor",
                    "all_anchor_ids": [item.index_id for item in bundle_anchors],
                },
            )
            request_id = f"{program.fingerprint[:16]}:{attempt:03d}"
            requests.append(
                EditorRequest(
                    request_id=request_id,
                    source=source,
                    variant_index=attempt,
                    program=legacy,
                    weakness_descriptions=descriptions,
                    prompt=_generator_prompt(
                        program,
                        self.context,
                        anchor,
                        attempt,
                        bundle=bundle,
                        bundle_anchors=bundle_anchors,
                    ),
                )
            )
        return tuple(requests)

    def _reject_anchor_duplicates(
        self, traces: Sequence[EditorTrace]
    ) -> tuple[EditorTrace, ...]:
        anchor_texts = [
            self._selected_anchor(value).problem
            for value in self.context.anchor_sample_ids
        ]
        output = []
        for trace in traces:
            if (
                trace.passed
                and trace.edited is not None
                and any(
                    SequenceMatcher(
                        None,
                        " ".join(trace.edited.problem.casefold().split()),
                        " ".join(text.casefold().split()),
                    ).ratio()
                    >= 0.90
                    for text in anchor_texts
                )
            ):
                output.append(
                    replace(
                        trace,
                        edited=None,
                        verification=None,
                        error="near_duplicate_of_anchor",
                    )
                )
            else:
                output.append(trace)
        return tuple(output)

    def _independent_gold_gate(
        self, program: GeneratorProgram, traces: Sequence[EditorTrace]
    ) -> tuple[tuple[EditorTrace, ...], dict[str, Mapping[str, Any]]]:
        allowed = {value.value for value in program.answer_space.allowed_types}
        passed = []
        diagnostics: dict[str, Mapping[str, Any]] = {}
        for trace in traces:
            if not trace.passed or trace.edited is None:
                continue
            if trace.edited.answer_type not in allowed:
                diagnostics[trace.request.request_id] = {
                    "status": "REJECTED",
                    "method": "answer_type_contract",
                    "declared_answer_type": trace.edited.answer_type,
                    "allowed_answer_types": sorted(allowed),
                }
                continue
            passed.append(trace)

        def check(trace: EditorTrace):
            assert trace.edited is not None
            try:
                candidate_check = self.math_verifier.check(
                    source_answer=trace.edited.answer,
                    edited_answer=trace.edited.answer,
                    edited_solution=trace.edited.solution,
                    regenerate=True,
                )
                if candidate_check.equivalent is False:
                    return (
                        trace,
                        False,
                        {
                            "status": "REJECTED",
                            "method": "candidate_solution_math_verify",
                            "candidate_math_verify": asdict(candidate_check),
                        },
                    )
                prediction = self.independent_solver.solve_final_answer(
                    trace.edited.problem
                )
                answer_check = self.math_verifier.check(
                    source_answer=trace.edited.answer,
                    edited_answer=prediction.answer,
                    edited_solution=f"FINAL_ANSWER: {prediction.answer}",
                    regenerate=False,
                )
                solver_check = self.math_verifier.check(
                    source_answer=prediction.answer,
                    edited_answer=prediction.answer,
                    edited_solution=prediction.solution,
                    regenerate=True,
                )
                adjudication = None
                if answer_check.hard_passed:
                    accepted, method = True, "math_verify_equivalent"
                elif normalize_math_answer(
                    trace.edited.answer
                ) == normalize_math_answer(prediction.answer):
                    accepted, method = True, "normalized_exact"
                else:
                    # One model solution is evidence, not ground truth. Resolve a
                    # disagreement against the candidate's complete solution rather
                    # than turning every deterministic mismatch into a rejection.
                    adjudication = self.verifier.adjudicate_gold_disagreement(
                        problem=trace.edited.problem,
                        candidate_answer=trace.edited.answer,
                        candidate_solution=trace.edited.solution,
                        independent_prediction=prediction,
                    )
                    accepted = adjudication.candidate_correct
                    method = "llm_disagreement_adjudication"
                return (
                    trace,
                    accepted,
                    {
                        "status": "VERIFIED" if accepted else "REJECTED",
                        "method": method,
                        "independent_answer": prediction.answer,
                        "candidate_math_verify": asdict(candidate_check),
                        "answer_math_verify": asdict(answer_check),
                        "independent_solution_math_verify": asdict(solver_check),
                        "adjudication": asdict(adjudication) if adjudication else None,
                    },
                )
            except Exception as exc:
                diagnostic = {
                    "status": "PROTOCOL_FAILED",
                    "method": "independent_solver",
                    "error": f"{type(exc).__name__}:{exc}"[:500],
                }
                raw_response = getattr(exc, "raw_response", "")
                if raw_response:
                    diagnostic["raw_response_excerpt"] = str(raw_response)[:2000]
                return trace, False, diagnostic

        rows = []
        if passed:
            with ThreadPoolExecutor(
                max_workers=min(self.config.target_workers, len(passed))
            ) as executor:
                rows = list(executor.map(check, passed))
        diagnostics.update({trace.request.request_id: row for trace, _, row in rows})
        verified = tuple(trace for trace, accepted, _ in rows if accepted)
        return verified, diagnostics

    def _measure_target(
        self, traces: Sequence[EditorTrace]
    ) -> tuple[CandidateBehavior, ...]:
        seeds = (11, 23, 37, 53, 71, 89, 107, 131)[: self.config.kbu_samples]

        def measure(trace: EditorTrace) -> CandidateBehavior:
            assert trace.edited is not None
            answers: list[str] = []
            predictions: list[TargetPrediction] = []
            protocol_failures = 0
            protocol_error_details: list[str] = []
            for seed in seeds:
                try:
                    prediction = self.target.solve_final_answer(
                        trace.edited.problem,
                        temperature=0.7,
                        top_p=0.9,
                        seed=seed,
                    )
                    answers.append(prediction.answer)
                    predictions.append(prediction)
                except Exception as exc:
                    protocol_failures += 1
                    detail = f"{type(exc).__name__}:{exc}"[:1000]
                    raw_response = getattr(exc, "raw_response", "")
                    if raw_response:
                        detail += f" | raw={str(raw_response)[:2000]}"
                    protocol_error_details.append(detail)
            correctness: list[bool] = []
            checks = self.math_verifier.check_many(
                tuple(
                    MathVerificationInput(
                        source_answer=trace.edited.answer,
                        edited_answer=prediction.answer,
                        edited_solution=prediction.solution,
                        regenerate=False,
                    )
                    for prediction in predictions
                )
            )
            for prediction, check in zip(predictions, checks):
                if check.equivalent is False:
                    correctness.append(False)
                elif check.hard_passed:
                    correctness.append(True)
                elif normalize_math_answer(
                    trace.edited.answer
                ) == normalize_math_answer(prediction.answer):
                    correctness.append(True)
                else:
                    # The generated reference answer passed the independent gold
                    # gate. LLM adjudication is reserved for unresolved parsing;
                    # it never overrides a deterministic mathematical mismatch.
                    verdict = self.verifier.judge_target_answer(
                        problem=trace.edited.problem,
                        reference_answer=trace.edited.answer,
                        reference_solution=trace.edited.solution,
                        prediction=prediction,
                    )
                    correctness.append(verdict.correct)
            answer_classes, equivalence_methods = self._answer_classes(
                trace.edited.problem, answers
            )
            uncertainty = (
                semantic_entropy(answers, classes=answer_classes)
                if len(answers) >= 2
                else 0.0
            )
            center = (self.config.kbu_q_low + self.config.kbu_q_high) / 2.0
            sigma = max((self.config.kbu_q_high - self.config.kbu_q_low) / 2.0, 1e-6)
            desirability = math.exp(
                -((uncertainty - center) ** 2) / (2 * sigma * sigma)
            )
            p_correct = mean(map(float, correctness)) if correctness else 0.0
            if len(answers) < 2:
                category = "protocol_failed"
                desirability = 0.0
            elif uncertainty < self.config.kbu_q_low:
                category = "stable_correct" if p_correct >= 0.5 else "stable_wrong"
            elif uncertainty <= self.config.kbu_q_high:
                category = "boundary"
            else:
                category = "chaotic"
            return CandidateBehavior(
                trace.request.request_id,
                tuple(answers),
                tuple(correctness),
                protocol_failures,
                uncertainty,
                desirability,
                category,
                answer_classes,
                equivalence_methods,
                tuple(protocol_error_details),
            )

        if not traces:
            return ()
        with ThreadPoolExecutor(
            max_workers=min(self.config.target_workers, len(traces))
        ) as executor:
            return tuple(executor.map(measure, traces))

    def _answer_classes(
        self, problem: str, answers: Sequence[str]
    ) -> tuple[tuple[int, ...], tuple[str, ...]]:
        """Cluster answers by mathematical equivalence, not surface wording."""

        representatives: list[str] = []
        classes: list[int] = []
        methods: list[str] = []
        for answer in answers:
            assigned = None
            method = "new_class"
            for class_id, representative in enumerate(representatives):
                if normalize_math_answer(answer) == normalize_math_answer(representative):
                    assigned, method = class_id, "normalized_exact"
                    break
                check = self.math_verifier.check(
                    source_answer=representative,
                    edited_answer=answer,
                    edited_solution=f"FINAL_ANSWER: {answer}",
                    regenerate=False,
                )
                if check.hard_passed:
                    assigned, method = class_id, "math_verify"
                    break
                if not check.parseable:
                    verdict = self.verifier.judge_answer_equivalence(
                        problem=problem,
                        left_answer=representative,
                        right_answer=answer,
                    )
                    if verdict.correct:
                        assigned, method = class_id, "llm_equivalence"
                        break
            if assigned is None:
                assigned = len(representatives)
                representatives.append(answer)
            classes.append(assigned)
            methods.append(method)
        return tuple(classes), tuple(methods)

    def _score(
        self,
        program: GeneratorProgram,
        traces: Sequence[EditorTrace],
        verified: Sequence[EditorTrace],
        behaviors: Sequence[CandidateBehavior],
        gold_diagnostics: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        attempted = len(traces)
        behavior_by_id = {row.request_id: row for row in behaviors}
        contributions = [
            behavior_by_id.get(trace.request.request_id).boundary_score
            if trace.request.request_id in behavior_by_id
            else 0.0
            for trace in traces
        ]
        boundary_yield = sum(contributions) / max(1, attempted)
        boundary_count = sum(row.category == "boundary" for row in behaviors)
        valid_count = sum(trace.passed for trace in traces)
        gold_verified_count = len(verified)
        generation_attempts = [
            attempt
            for trace in traces
            for attempt in getattr(trace, "attempts", ())
        ]
        editor_protocol_failures = sum(
            "edit response parse failed" in str(getattr(row, "error", "")).casefold()
            for row in generation_attempts
        )
        verifier_protocol_failures = sum(
            "verify response parse failed"
            in str(getattr(row, "error", "")).casefold()
            for row in generation_attempts
        )
        generation_protocol_failures = (
            editor_protocol_failures + verifier_protocol_failures
        )
        downstream_protocol_failures = sum(
            row.protocol_failures for row in behaviors
        ) + sum(
            row.get("status") == "PROTOCOL_FAILED" for row in gold_diagnostics.values()
        )
        protocol_failures = generation_protocol_failures + downstream_protocol_failures
        protocol_observations = (
            len(generation_attempts)
            + gold_verified_count * self.config.kbu_samples
            + valid_count
        )
        novelty_values = [
            _novelty(
                trace.edited.problem,
                [
                    self._selected_anchor(x).problem
                    for x in self.context.anchor_sample_ids
                ],
            )
            for trace in verified
            if trace.edited is not None
        ]
        semantic_novelty = mean(novelty_values) if novelty_values else 0.0
        mean_kbu = mean(row.kbu for row in behaviors) if behaviors else 0.0
        base = {
            "attempted_count": float(attempted),
            "scoring_denominator": float(attempted),
            "valid_count": float(valid_count),
            "gold_verified_count": float(gold_verified_count),
            "validity_rate": valid_count / max(1, attempted),
            "gold_verified_rate": gold_verified_count / max(1, attempted),
            "weakness_necessary_rate": valid_count / max(1, attempted),
            "boundary_yield": boundary_yield,
            "boundary_count": float(boundary_count),
            "boundary_coverage": boundary_count / max(1, attempted),
            "mean_kbu": mean_kbu,
            "semantic_novelty": semantic_novelty,
            "generation_attempt_count": float(len(generation_attempts)),
            "editor_protocol_failure_count": float(editor_protocol_failures),
            "verifier_protocol_failure_count": float(verifier_protocol_failures),
            "generation_protocol_failure_count": float(
                generation_protocol_failures
            ),
            "downstream_protocol_failure_count": float(
                downstream_protocol_failures
            ),
            "protocol_failure_count": float(protocol_failures),
            "protocol_failure_rate": protocol_failures
            / max(1, protocol_observations),
            "spec_valid": 1.0,
            "mutation_valid": 1.0,
        }
        if boundary_count < self.config.min_boundary_count or not verified:
            # A failed boundary gate must remain below every fully-scored
            # candidate, but it must not flatten all early programs to -1.
            # Gold correctness is the strongest prerequisite; validity and the
            # continuous boundary objective provide additional search signal.
            gate_progress = min(
                1.0,
                0.20 * base["validity_rate"]
                + 0.40 * base["gold_verified_rate"]
                + 0.40 * boundary_yield,
            )
            pre_gate_score = -1.0 + 0.99 * gate_progress
            base.update(
                {
                    "combined_score": pre_gate_score,
                    "score_raw": gate_progress,
                    "score_lcb": pre_gate_score,
                    "pre_gate_score": pre_gate_score,
                    "gate_progress": gate_progress,
                    "gradient_alignment": 0.0,
                    "boundary_gate_passed": 0.0,
                    "feedback": json.dumps(
                        {
                            "status": "boundary_gate_failed",
                            "boundary_count": boundary_count,
                            "required": self.config.min_boundary_count,
                            "gate_progress": gate_progress,
                            "validity_rate": base["validity_rate"],
                            "gold_verified_rate": base["gold_verified_rate"],
                            "boundary_yield": boundary_yield,
                        }
                    ),
                }
            )
            return base
        ranked = sorted(
            verified,
            key=lambda trace: -behavior_by_id[trace.request.request_id].boundary_score,
        )[: self.config.gradient_subset_size]
        samples = [
            {"input": trace.edited.problem, "output": trace.edited.solution}
            for trace in ranked
            if trace.edited is not None
        ]
        probe = []
        for sample_id in self.context.probe_sample_ids:
            row = self._selected(sample_id)
            probe.append(
                {
                    "input": row.problem,
                    "output": row.solution
                    or f"The final answer is \\boxed{{{row.answer}}}.",
                }
            )
        gradient = self.gradient_client.score(
            cache_key=(
                f"{self.context.target_hash}:{self.context.lineage_id}:"
                f"probe={','.join(self.context.probe_sample_ids)}"
            ),
            probe=probe,
            samples=samples,
        )
        positive = max(0.0, float(gradient["gradient_alignment"]))
        raw_score = positive**0.7 * boundary_yield**0.3
        boundary_lcb = _bootstrap_lcb(
            contributions,
            samples=self.config.bootstrap_samples,
            seed=self.config.score_seed,
        )
        score_lcb = positive**0.7 * boundary_lcb**0.3
        base.update(gradient)
        base.update(
            {
                "combined_score": score_lcb,
                "score_raw": raw_score,
                "score_lcb": score_lcb,
                "boundary_yield_lcb": boundary_lcb,
                "boundary_gate_passed": 1.0,
                "num_gradient_samples": float(len(samples)),
                "feedback": json.dumps(
                    {
                        "status": "scored",
                        "attempted": attempted,
                        "valid": valid_count,
                        "gold_verified": gold_verified_count,
                        "boundary": boundary_count,
                    }
                ),
            }
        )
        return base

    def _selected(self, sample_id: str) -> SelectedSample:
        row = self._rows[sample_id]
        return SelectedSample(
            index_id=sample_id,
            source_id=str(row.get("id", sample_id)),
            problem=str(row.get("input", row.get("problem", row.get("question", "")))),
            answer=str(row.get("answer", "")),
            solution=str(
                row.get(
                    "solution", row.get("metadata", {}).get("reference_solution", "")
                )
            ),
            metadata=dict(row.get("metadata", {})),
        )

    def _selected_anchor(self, sample_id: str) -> SelectedSample:
        if not self._anchor_records:
            return self._selected(sample_id)
        row = self._anchor_records[sample_id].source_problem
        return SelectedSample(
            index_id=sample_id,
            source_id=row.problem_id,
            problem=row.problem,
            answer=row.gold_answer,
            solution=row.solution,
            metadata={
                "source_dataset": row.source_dataset,
                "source_split": row.source_split,
                "math_type": row.math_type,
                "level": row.level,
            },
        )

    def _write_trace(
        self,
        program: GeneratorProgram,
        traces: Sequence[EditorTrace],
        behaviors: Sequence[CandidateBehavior],
        gold_diagnostics: Mapping[str, Mapping[str, Any]],
        metrics: Mapping[str, Any],
    ) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_class": self.context.run_class,
            "lineage_id": self.context.lineage_id,
            "program": program.model_dump(mode="json"),
            "metrics": dict(metrics),
            "gold_diagnostics": dict(gold_diagnostics),
            "behaviors": [asdict(row) for row in behaviors],
            "bundle_metrics": _bundle_metrics(traces, behaviors, gold_diagnostics),
            "attempts": [
                {
                    "request_id": trace.request.request_id,
                    "anchor_id": trace.request.source.source_id,
                    "accepted_by_necessity_gate": trace.passed,
                    "candidate": asdict(trace.edited) if trace.edited else None,
                    "verification": asdict(trace.verification)
                    if trace.verification
                    else None,
                    "error": trace.error,
                    "raw_error_response": trace.raw_error_response,
                    "generation_attempts": [
                        {
                            "attempt_index": attempt.attempt_index,
                            "request_id": attempt.request.request_id,
                            "candidate": asdict(attempt.edited)
                            if attempt.edited
                            else None,
                            "verification": asdict(attempt.verification)
                            if attempt.verification
                            else None,
                            "error": attempt.error,
                            "raw_error_response": attempt.raw_error_response,
                        }
                        for attempt in trace.attempts
                    ],
                }
                for trace in traces
            ],
        }
        path = (
            self.trace_dir
            / f"{program.fingerprint[:20]}.{os.getpid()}.{time.time_ns()}.json"
        )
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _legacy_program(
    program: GeneratorProgram,
    context: LineageContext,
    *,
    max_output_tokens: int = 16384,
) -> WeaknessEditProgram:
    first = program.synthesis.constructors[0]
    mode_map = {
        "BRIDGE": "bridge",
        "COMPOSE": "compose_serial" if "serial" in first.mode else "compose_joint",
        "INVERT": "invert",
        "REFRAME": "reframe",
    }
    strength = {"low": 1, "medium": 2, "high": 3}[program.reasoning.depth_band.value]
    return WeaknessEditProgram(
        program_id=program.fingerprint[:20],
        version=1,
        target=V1Target(context.weakness_ids, context.logic),  # type: ignore[arg-type]
        select=V1Select(sample_count=program.output.attempted_candidates),
        edit=V1Edit(
            1,
            (
                V1Operator(
                    "REGENERATE",
                    mode_map[first.type.value],
                    strength,
                    program.novelty.band.value,
                ),
            ),
        ),
        generate=V1Generate(1, 0.8, max_output_tokens),
        constraint=V1Constraint(False, True, True, 2),
        validate=V1Validate(True, False, True, True),
        origin="REGENERATE_ONLY_V1",
    )


def _generator_prompt(
    program: GeneratorProgram,
    context: LineageContext,
    anchor: SelectedSample,
    attempt: int,
    *,
    bundle: AnchorBundle | None = None,
    bundle_anchors: Sequence[SelectedSample] = (),
) -> str:
    constructors = [
        row.model_dump(mode="json") for row in program.synthesis.constructors
    ]
    if bundle is None:
        anchor_context = (
            f"Anchor for capability structure only:\nProblem: {anchor.problem}\n"
            f"Verified answer: {anchor.answer}\nVerified solution: {anchor.solution}"
        )
        bundle_id = "legacy_single_anchor"
    else:
        by_id = {row.index_id: row for row in bundle_anchors}
        chunks = [
            "ANCHOR ROLE\nThese are target-mastered atomic references. Do not copy or paraphrase their wording, constants, equations, story, or template.",
            "SKILL A ATOMIC ANCHORS",
        ]
        for index, sample_id in enumerate(bundle.skill_a_anchor_ids, 1):
            row = by_id[sample_id]
            chunks.append(
                f"[A{index}]\nProblem: {row.problem}\nVerified solution: {row.solution}\nVerified answer: {row.answer}"
            )
        chunks.append("SKILL B ATOMIC ANCHORS")
        for index, sample_id in enumerate(bundle.skill_b_anchor_ids, 1):
            row = by_id[sample_id]
            chunks.append(
                f"[B{index}]\nProblem: {row.problem}\nVerified solution: {row.solution}\nVerified answer: {row.answer}"
            )
        anchor_context = "\n\n".join(chunks)
        bundle_id = bundle.bundle_id
    return f"""You are a mathematical dataset synthesis engine.

Generate a NEW problem, never an edit, paraphrase, or number substitution of the anchor.
The target weakness must be necessary in the shortest valid solution path, not merely present in wording.
Do not optimize for maximal difficulty and do not mention any target model.

Immutable lineage weakness: {context.weakness_description}
Required component ids: {json.dumps(context.weakness_ids)} with logic={context.logic}
Frozen anchor bundle: {bundle_id}
Anchor policy: {program.anchor.policy.value}; diversity={program.anchor.diversity_policy}
Constructors in order: {json.dumps(constructors)}
Representation: {program.representation.mode.value}
Reasoning depth: {program.reasoning.depth_band.value}
Maximum new macro dependencies: {program.reasoning.max_new_macro_dependencies}
Novelty band: {program.novelty.band.value}; require new structure=true
Allowed answer types: {json.dumps([x.value for x in program.answer_space.allowed_types])}
Attempt index: {attempt}

{anchor_context}

Generate one completely new, self-contained problem that requires BOTH skills as necessary
parts of one solution path. Do not create two independent subquestions. For serial dependency,
skill A must produce an intermediate result required by skill B. For joint dependency, facts
from A and B must be merged for one final answer. Do not fake difficulty with huge numbers,
irrelevant prose, excessive arithmetic, or unrelated cases.

Return exactly one JSON object:
{{"problem":"...","answer":"...","solution":"complete derivation ending in the answer",
  "answer_type":"one allowed type","target_weakness_present":true,
  "applied_operators":["REGENERATE"]}}

The problem must ask for exactly ONE final result. The answer field must contain only that
machine-readable value (no prose, labels, equations defining multiple quantities, or multiple
subanswers). End the solution with a separate line `FINAL_ANSWER: <answer>` that repeats the
answer field exactly.
"""


def _bundle_metrics(
    traces: Sequence[EditorTrace],
    behaviors: Sequence[CandidateBehavior],
    gold_diagnostics: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    behavior_by_id = {row.request_id: row for row in behaviors}
    groups: dict[str, list[EditorTrace]] = {}
    for trace in traces:
        bundle_id = str(
            trace.request.source.metadata.get("anchor_bundle_id", "unknown")
        )
        groups.setdefault(bundle_id, []).append(trace)
    output = []
    for bundle_id, rows in sorted(groups.items()):
        ids = [row.request.request_id for row in rows]
        measured = [behavior_by_id[value] for value in ids if value in behavior_by_id]
        output.append(
            {
                "bundle_id": bundle_id,
                "attempted": len(rows),
                "necessity_valid": sum(row.passed for row in rows),
                "gold_verified": sum(
                    gold_diagnostics.get(value, {}).get("status") == "VERIFIED"
                    for value in ids
                ),
                "boundary_count": sum(row.category == "boundary" for row in measured),
                "boundary_yield": sum(row.boundary_score for row in measured)
                / max(1, len(rows)),
            }
        )
    return output


def _novelty(problem: str, anchors: Sequence[str]) -> float:
    normalized = " ".join(problem.casefold().split())
    similarities = [
        SequenceMatcher(None, normalized, " ".join(anchor.casefold().split())).ratio()
        for anchor in anchors
    ]
    return 1.0 - max(similarities, default=0.0)


def _bootstrap_lcb(values: Sequence[float], *, samples: int, seed: int) -> float:
    if not values:
        return 0.0
    rng = random.Random(seed)
    means = sorted(
        mean(rng.choice(values) for _ in values) for _ in range(max(1, samples))
    )
    return float(means[max(0, int(0.10 * len(means)) - 1)])
