from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from .models import WeaknessCard
from .v1_editor import (
    EditorTrace,
    EditorVerifierPool,
    TargetCaseResult,
    TargetModelEvaluator,
)
from .v1_interpreter import (
    DSLInterpreter,
    FixedEvaluationPool,
    SampleSelector,
    load_fixed_evaluation_pool,
    load_jsonl,
)
from .v1_schema import WeaknessEditProgram, v1_fingerprint, validate_v1_program
from .v1_strength_compiler import compile_strength_instruction, strength_compiler_fingerprint
from .v1_surrogate import GradientClient, summarize_boundary


@dataclass(frozen=True, slots=True)
class V1RuntimeConfig:
    stage2_sample_limit: int = 16
    stage3_sample_limit: int = 16
    selector_seed: int = 42
    eval_pool_path: str | None = None
    trace_dir: str | None = None
    kbu_q_low: float = 0.25
    kbu_q_high: float = 0.75
    min_boundary_coverage: float = 0.50
    gradient_subset_size: int = 6
    score_mode: str = "geometric"


class V1RuntimeEvaluator:
    """Execute DSL through editors before computing fixed-model surrogate metrics."""

    def __init__(
        self,
        *,
        cards: Sequence[WeaknessCard],
        dataset: Sequence[Mapping[str, Any]],
        correctness: Sequence[int],
        generation: EditorVerifierPool,
        target_evaluator: TargetModelEvaluator,
        gradient_client: GradientClient | None = None,
        config: V1RuntimeConfig = V1RuntimeConfig(),
    ) -> None:
        self.cards = tuple(cards)
        self.card_ids = frozenset(card.id for card in cards)
        self.selector = SampleSelector(cards, dataset, correctness, seed=config.selector_seed)
        if not config.eval_pool_path:
            raise ValueError("fixed isolated evaluation pool is required")
        self.eval_pool: FixedEvaluationPool = load_fixed_evaluation_pool(config.eval_pool_path)
        self.interpreter = DSLInterpreter(cards)
        self.generation = generation
        self.target_evaluator = target_evaluator
        self.gradient_client = gradient_client
        self.config = config
        self.trace_dir = Path(config.trace_dir).resolve() if config.trace_dir else None

    @classmethod
    def from_files(
        cls,
        *,
        cards_path: str | Path,
        dataset_path: str | Path,
        results_path: str | Path,
        generation: EditorVerifierPool,
        target_evaluator: TargetModelEvaluator,
        gradient_client: GradientClient | None = None,
        config: V1RuntimeConfig = V1RuntimeConfig(),
    ) -> "V1RuntimeEvaluator":
        payload = json.loads(Path(cards_path).read_text(encoding="utf-8"))
        rows = [*payload.get("atomic", []), *payload.get("joint", [])]
        cards = [WeaknessCard.from_dict(row) for row in rows]
        dataset = load_jsonl(dataset_path)
        correctness = [int(value) for value in json.loads(Path(results_path).read_text(encoding="utf-8"))]
        return cls(
            cards=cards,
            dataset=dataset,
            correctness=correctness,
            generation=generation,
            target_evaluator=target_evaluator,
            gradient_client=gradient_client,
            config=config,
        )

    def evaluate(self, program: WeaknessEditProgram, *, stage: int) -> dict[str, Any]:
        report = validate_v1_program(
            program, self.card_ids, regenerate_only=True, joint_only=True
        )
        if not report.valid:
            return _invalid(";".join(report.violations), program)
        if self.eval_pool.target_weakness_ids and (
            tuple(program.target.weakness_ids) != self.eval_pool.target_weakness_ids
        ):
            return _invalid(
                "evaluation_pool_target_mismatch:expected={} got={}".format(
                    "+".join(self.eval_pool.target_weakness_ids),
                    "+".join(program.target.weakness_ids),
                ),
                program,
            )
        samples = self.selector.select_fixed(
            self.eval_pool, limit=len(self.eval_pool.sample_ids)
        )
        if not samples:
            return _invalid("selector_produced_no_samples", program)
        # Every candidate is evaluated against the entire immutable lineage pool.
        # Invalid edits remain diagnostics; they do not trigger source replacement
        # and there is no minimum legal-sample quota.
        requests = self.interpreter.compile_requests(program, samples, variants_per_sample=1)
        traces = self.generation.execute_fixed_pool(requests)
        accepted = tuple(trace for trace in traces if trace.passed)
        validity_rate = len(accepted) / max(1, len(traces))
        scoreable = bool(accepted)
        target_results: tuple[TargetCaseResult, ...] = ()
        if scoreable:
            target_results = self.target_evaluator.evaluate(accepted)
        metrics = _actual_target_metrics(
            program, accepted, traces, target_results,
            required_legal_count=0,
        )
        metrics["validity_rate"] = validity_rate
        metrics["weakness_presence_rate"] = validity_rate
        metrics["validity_gate_passed"] = float(scoreable)
        metrics["has_valid_edits"] = float(scoreable)
        # Invalid/off-target/protocol-failed generations remain in the fitness
        # denominator.  Otherwise a program can win by producing one attractive
        # sample and failing the rest.
        metrics["scoring_denominator"] = float(len(traces))
        if scoreable:
            metrics.update(
                self._surrogate_metrics(
                    program,
                    accepted,
                    traces,
                    target_results,
                    attempted_count=len(traces),
                )
            )
        else:
            metrics["combined_score"] = -1.0
        metrics["spec_valid"] = 1.0
        metrics["locality_valid"] = 1.0
        metrics["eval_pool_size"] = float(len(self.eval_pool.sample_ids))
        metrics["evaluated_unique_samples"] = float(len(traces))
        metrics["candidate_samples_remaining"] = 0.0
        metrics["generation_complete"] = 1.0
        metrics[f"stage{stage}_passed"] = float(scoreable)
        metrics["feedback"] = _feedback(
            traces, "passed" if len(accepted) == len(traces) else
            ("partial_valid" if scoreable else "no_valid_edits"))
        try:
            self._write_traces(program, stage, traces, metrics, target_results)
            metrics["trace_write_ok"] = 1.0
        except Exception as exc:
            metrics["trace_write_ok"] = 0.0
            metrics["feedback"] = _append_feedback(
                str(metrics.get("feedback", "")),
                f"trace_write_error:{type(exc).__name__}:{exc}",
            )
        return metrics

    def _surrogate_metrics(
        self, program: WeaknessEditProgram, accepted: Sequence[EditorTrace],
        traces: Sequence[EditorTrace],
        target_results: Sequence[TargetCaseResult],
        *, attempted_count: int,
    ) -> dict[str, float]:
        summary = summarize_boundary(
            [(row.source_index_id, [p.answer for p in row.kbu_predictions],
              [v.correct for v in row.kbu_verdicts]) for row in target_results],
            q_low=self.config.kbu_q_low, q_high=self.config.kbu_q_high,
        )
        categories = [str(row["category"]) for row in summary.per_sample]
        attempted_scale = len(accepted) / max(1, attempted_count)
        boundary_yield = summary.boundary_score * attempted_scale
        boundary_coverage = summary.boundary_coverage * attempted_scale
        metrics = {
            "kbu_boundary_score": summary.boundary_score,
            "boundary_yield": boundary_yield,
            "kbu_boundary_coverage": boundary_coverage,
            "mean_kbu": summary.mean_kbu, "std_kbu": summary.std_kbu,
            **{f"{name}_rate": categories.count(name) / len(categories) for name in
               ("stable_correct", "boundary", "stable_wrong", "chaotic")},
        }
        if boundary_coverage < self.config.min_boundary_coverage:
            metrics.update({"combined_score": -1.0, "gradient_alignment": 0.0,
                            "gradient_inner_product": 0.0, "gradient_norm": 0.0,
                            "boundary_gate_passed": 0.0})
            return metrics
        if self.gradient_client is None:
            raise RuntimeError("Gradient worker is required for Gradient×KBU scoring")
        desirability = {str(row["source_index_id"]): float(row["boundary_score"])
                        for row in summary.per_sample}
        chosen = sorted(accepted, key=lambda trace: -desirability[trace.request.source.index_id])[
            : self.config.gradient_subset_size]
        candidate = [{"input": trace.edited.problem, "output": trace.edited.solution}
                     for trace in chosen if trace.edited is not None]
        # Keep the gradient probe disjoint from source rows actually consumed by
        # this evaluation.  The target-conditioned pool can contain the complete
        # A-intersection-B membership, so excluding the whole pool leaves no
        # possible probe even though most rows were never evaluated.
        excluded = _consumed_source_ids(traces)
        probe_program = replace(
            program, program_id="gradient_probe:" + "+".join(program.target.weakness_ids)
        )
        probe_rows = [row for row in self.selector.select(probe_program, limit=64)
                      if row.index_id not in excluded][:32]
        probe = [{"input": row.problem, "output": row.solution or
                  f"The final answer is \\boxed{{{row.answer}}}."} for row in probe_rows]
        if not probe:
            raise RuntimeError("joint weakness gradient probe is empty after split")
        gradient = self.gradient_client.score(
            cache_key="AND:" + "+".join(program.target.weakness_ids),
            probe=probe, samples=candidate,
        )
        positive = max(0.0, gradient["gradient_alignment"])
        score = positive
        if self.config.score_mode == "geometric":
            score = positive ** 0.7 * boundary_yield ** 0.3
        metrics.update(gradient)
        metrics.update({"combined_score": score, "boundary_gate_passed": 1.0,
                        "num_gradient_samples": float(len(candidate))})
        return metrics
    def _write_traces(
        self,
        program: WeaknessEditProgram,
        stage: int,
        traces: Sequence[EditorTrace],
        metrics: Mapping[str, Any],
        target_results: Sequence[TargetCaseResult] = (),
    ) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        target_by_source = {row.source_index_id: row for row in target_results}
        payload = {
            "program": program.to_dict(),
            "stage": stage,
            "rule_validation": {
                "valid": float(metrics.get("spec_valid", 1.0)) > 0.0,
                "failure_reason": None,
            },
            "strength_compiler": {
                "version": "operator_specific_v1",
                "fingerprint": strength_compiler_fingerprint(),
                "compiled_operations": [
                    {
                        "op": operator.op,
                        "mode": operator.mode,
                        "strength": operator.strength,
                        "instruction": compile_strength_instruction(
                            operator.op, operator.mode, operator.strength
                        ),
                    }
                    for operator in program.edit.operators
                ],
            },
            "eval_pool": {
                "fingerprint": self.eval_pool.fingerprint,
                "sample_ids": list(self.eval_pool.sample_ids),
                "evaluated_sample_ids": list(
                    dict.fromkeys(trace.request.source.index_id for trace in traces)
                ),
            },
            "metrics": dict(metrics),
            "descriptors": {
                key: metrics.get(key)
                for key in (
                    "weakness_scope",
                    "operator_depth",
                    "intervention_strength",
                )
            },
            "behavior": {
                "mode": "measured_target_model_accuracy",
                "samples": [
                    {
                        "source_id": trace.request.source.index_id,
                        "valid": trace.passed,
                        "control_correct": (
                            target_by_source[trace.request.source.index_id].baseline_verdict.correct
                            if trace.request.source.index_id in target_by_source else None
                        ),
                        "edited_correct": (
                            target_by_source[trace.request.source.index_id].edited_verdict.correct
                            if trace.request.source.index_id in target_by_source else None
                        ),
                        "target_hardening": bool(
                            trace.request.source.index_id in target_by_source
                            and target_by_source[trace.request.source.index_id].baseline_verdict.correct
                            and not target_by_source[trace.request.source.index_id].edited_verdict.correct
                        ),
                        "target_easing": bool(
                            trace.request.source.index_id in target_by_source
                            and not target_by_source[trace.request.source.index_id].baseline_verdict.correct
                            and target_by_source[trace.request.source.index_id].edited_verdict.correct
                        ),
                    }
                    for trace in traces
                ],
            },
            "target_evaluations": [asdict(row) for row in target_results],
            "traces": [
                {
                    "request_id": trace.request.request_id,
                    "source_index_id": trace.request.source.index_id,
                    "variant_index": trace.request.variant_index,
                    "edited": asdict(trace.edited) if trace.edited else None,
                    "verification": asdict(trace.verification) if trace.verification else None,
                    "attempts": [
                        {
                            "attempt_index": attempt.attempt_index,
                            "request_id": attempt.request.request_id,
                            "edited": asdict(attempt.edited) if attempt.edited else None,
                            "verification": (
                                asdict(attempt.verification) if attempt.verification else None
                            ),
                            "error": attempt.error,
                            "raw_error_response": attempt.raw_error_response,
                        }
                        for attempt in trace.attempts
                    ],
                    "error": trace.error,
                    "raw_error_response": trace.raw_error_response,
                }
                for trace in traces
            ],
        }
        # V2 provenance is stored independently from the child phenotype.  The
        # parent trace is referenced, never copied into the child program.
        from .v2_trace import TraceStore

        trace_store = TraceStore.from_environment()
        if trace_store is not None:
            trace_store.save_evaluation(program, payload, metrics, stage=stage)
        path = self.trace_dir / (
            f"{v1_fingerprint(program)[:16]}.{os.getpid()}.{time.time_ns()}.stage{stage}.json"
        )
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _consumed_source_ids(traces: Sequence[EditorTrace]) -> set[str]:
    """Return only source rows touched by one candidate evaluation."""
    return {trace.request.source.index_id for trace in traces}


def _actual_target_metrics(
    program: WeaknessEditProgram,
    accepted: Sequence[EditorTrace],
    traces: Sequence[EditorTrace],
    target_results: Sequence[TargetCaseResult],
    *,
    required_legal_count: int | None = None,
) -> dict[str, float]:
    total_sources = max(1, len(traces))
    attempts = [attempt for trace in traces for attempt in trace.attempts]
    rejected = [
        attempt
        for attempt in attempts
        if attempt.verification is not None and not attempt.verification.legal
    ]
    edit_diversity = mean(
        1.0
        - SequenceMatcher(
            None,
            trace.request.source.problem.casefold(),
            trace.edited.problem.casefold(),
        ).ratio()
        for trace in accepted
        if trace.edited is not None
    ) if accepted else 0.0
    complexity = (
        0.4 * (len(program.target.weakness_ids) / 2.0)
        + 0.4 * (program.edit.depth / 2.0)
        + 0.2 * (mean(operator.strength for operator in program.edit.operators) / 3.0)
    )
    baseline = [float(row.baseline_verdict.correct) for row in target_results]
    edited = [float(row.edited_verdict.correct) for row in target_results]
    baseline_accuracy = mean(baseline) if baseline else 0.0
    edited_accuracy = mean(edited) if edited else 0.0
    accuracy_gain = edited_accuracy - baseline_accuracy
    difficulty_gain = baseline_accuracy - edited_accuracy
    baseline_failures = sum(value == 0 for value in baseline)
    baseline_successes = sum(value == 1 for value in baseline)
    repairs = sum(before == 0 and after == 1 for before, after in zip(baseline, edited))
    regressions = sum(before == 1 and after == 0 for before, after in zip(baseline, edited))
    # Search happens before fine-tuning, so a useful edit makes the frozen target
    # model less accurate. Post-fine-tuning improvement is measured separately.
    combined = difficulty_gain
    return {
        "combined_score": combined,
        "target_baseline_accuracy": baseline_accuracy,
        "target_edited_accuracy": edited_accuracy,
        "target_accuracy_gain": accuracy_gain,
        "target_difficulty_gain": difficulty_gain,
        "target_difficulty_count": float(regressions),
        "target_easing_count": float(repairs),
        "target_repair_rate": repairs / baseline_failures if baseline_failures else 0.0,
        "target_regression_rate": regressions / baseline_successes if baseline_successes else 0.0,
        "target_repair_count": float(repairs),
        "target_regression_count": float(regressions),
        "target_evaluated_samples": float(len(target_results)),
        "legal_sample_count": float(len(accepted)),
        "required_legal_sample_count": float(
            required_legal_count if required_legal_count is not None else len(accepted)
        ),
        "editor_attempts": float(len(attempts)),
        "verifier_rejections": float(len(rejected)),
        "editor_retry_rate": max(0, len(attempts) - len(traces)) / total_sources,
        "edit_diversity": edit_diversity,
        "weakness_scope": float(len(program.target.weakness_ids)),
        "operator_depth": float(program.edit.depth),
        "intervention_strength": mean(operator.strength for operator in program.edit.operators) / 3.0,
        "program_complexity": complexity,
        "evaluated_requests": float(len(attempts)),
    }


def _feedback(traces: Sequence[EditorTrace], status: str) -> str:
    failures = [trace.error for trace in traces if trace.error]
    rejections = [
        attempt.verification.reason
        for trace in traces
        for attempt in trace.attempts
        if attempt.verification is not None
        and not attempt.verification.legal
        and attempt.verification.reason
    ]
    return json.dumps(
        {
            "status": status,
            "errors": failures[:3],
            "verifier_rejections": rejections[:3],
        },
        ensure_ascii=False,
    )


def _append_feedback(current: str, extra: str) -> str:
    return json.dumps(
        {"runtime_feedback": current, "diagnostic_error": extra[:500]},
        ensure_ascii=False,
    )


def _invalid(reason: str, program: WeaknessEditProgram | None = None) -> dict[str, Any]:
    operators = program.edit.operators if program else ()
    depth = len(operators)
    return {
        "combined_score": -1.0,
        "spec_valid": 0.0,
        "locality_valid": 0.0,
        "weakness_scope": float(len(program.target.weakness_ids)) if program else 0.0,
        "operator_depth": float(depth),
        "intervention_strength": (
            sum(operator.strength for operator in operators) / (3.0 * depth)
            if depth
            else 0.0
        ),
        "feedback": reason[:1000],
    }
