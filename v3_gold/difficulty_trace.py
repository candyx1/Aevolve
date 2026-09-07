"""Difficulty, completion and existing utility signals, with trace-only feedback."""
from collections import Counter
import json
import statistics
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .difficulty_calibration import classify_difficulty
from .utility import kbu_summary, parse_target


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class DifficultyTrace(StrictModel):
    raw_gold_mean_nll: float | None = Field(default=None, ge=0)
    supervised_token_count: int = Field(default=0, ge=0)
    percentile: float | None = Field(default=None, ge=0, le=1)
    region: Literal["VERY_EASY", "EASY", "BROAD_TARGET", "HARD", "EXTREME", "UNRESOLVED"] = "UNRESOLVED"
    calibration_fingerprint: str | None = None
    sequence_too_long: bool = False
    unresolved_reason: str | None = None


class CompletionTrace(StrictModel):
    total_trials: int
    completed_trials: int
    truncated_trials: int
    completion_rate: float = Field(ge=0, le=1)
    truncation_rate: float = Field(ge=0, le=1)
    think_closed_trials: int
    think_closed_rate: float = Field(ge=0, le=1)
    mean_completion_tokens: float | None = None


class CandidateUtilityTrace(StrictModel):
    candidate_id: str
    difficulty: DifficultyTrace
    completion: CompletionTrace
    kbu: float | None = None
    valid_answer_trials: int = 0
    gold_rate_given_complete: float | None = None
    gradient_alignment: float | None = None
    gold_valid: bool
    structure_valid: bool
    category: str


def diagnostic_category(trace):
    pct = trace.difficulty.percentile
    if pct is None:
        return "DIFFICULTY_UNRESOLVED"
    if trace.completion.completion_rate < .5:
        return "COMPLETION_PATHOLOGY_OR_AMBIGUITY" if pct < .9 else "HARD_AND_COMPLETION_UNSTABLE"
    if pct < .15:
        return "ALIGNED_BUT_TOO_EASY" if (trace.gradient_alignment or 0) > 0 and trace.kbu == 0 else "TOO_EASY"
    if pct > .9:
        return "HARD"
    if trace.kbu is not None and trace.kbu > 0:
        return "BROAD_DIFFICULTY_WITH_UNCERTAINTY"
    if trace.gold_rate_given_complete == 1:
        return "BROAD_DIFFICULTY_STABLE_CORRECT"
    return "OTHER"


def difficulty_trace(raw, calibrator):
    result = DifficultyTrace(**raw)
    if result.raw_gold_mean_nll is not None and not result.sequence_too_long and not result.unresolved_reason:
        if calibrator is None:
            result.unresolved_reason = "INSUFFICIENT_CALIBRATION"
        else:
            result.percentile = calibrator.percentile(result.raw_gold_mean_nll)
            result.region = classify_difficulty(result.percentile)
            result.calibration_fingerprint = calibrator.fingerprint
    return result


def completion_and_kbu(payloads, answer_type, gold, minimum=6):
    if len(payloads) != 8 or minimum != 6:
        raise ValueError("R5 pilot requires K=8, MIN_VALID=6")
    completed = sum(p["choices"][0]["finish_reason"] == "stop" for p in payloads)
    truncated = sum(p["choices"][0]["finish_reason"] == "length" for p in payloads)
    closed = sum("</think>" in (p["choices"][0]["message"].get("content") or "") for p in payloads)
    tokens = [p.get("usage", {}).get("completion_tokens") for p in payloads]
    trace = CompletionTrace(total_trials=8, completed_trials=completed, truncated_trials=truncated,
        completion_rate=completed/8, truncation_rate=truncated/8, think_closed_trials=closed,
        think_closed_rate=closed/8, mean_completion_tokens=statistics.mean(tokens) if all(isinstance(t, int) for t in tokens) else None)
    parsed = [parse_target(p, answer_type) for p in payloads]
    valid = [t for t in parsed if t["status"] == "PARSED"]
    # Unparseable completed outputs are not semantic answer classes either.
    behavior = {"kbu": None, "category": "COMPLETION_UNRESOLVED", "valid_answer_trials": len(valid),
                "gold_rate_given_complete": (sum(t["answer"] == gold for t in valid)/completed) if completed else None}
    if len(valid) >= minimum:
        summary = kbu_summary(valid, gold, .25, .75)  # Preserve existing entropy formula.
        category = summary["category"].upper()
        if len(valid) < 8:
            category += "_WITH_COMPLETION_RISK"
        behavior.update(kbu=summary["kbu"], category=category)
    return trace, behavior


def feedback(median, easy, broad, hard, completion):
    if median is None:
        return "DIFFICULTY_UNRESOLVED", "Calibration is insufficient. Do not change difficulty based on this signal alone."
    if completion < .60:
        return "COMPLETION_UNSTABLE", "Do not interpret long reasoning or truncation as desirable difficulty. Check completion and ambiguity."
    if easy >= .50 or median < .15:
        return "DISTRIBUTION_TOO_EASY", "Low teacher-label NLL percentile suggests an easy distribution; corroborate with target answers. Increase necessary mathematical interaction moderately."
    if hard >= .40 or median > .90:
        return "DISTRIBUTION_TOO_HARD", "Reduce unnecessary complexity or ambiguity while preserving the target weakness."
    if broad >= .50:
        return "DIFFICULTY_WELL_PLACED", "Do not push raw difficulty upward. Focus on KBU boundary behavior and gradient utility."
    return "DIFFICULTY_MIXED", "Preserve useful diversity rather than moving the whole distribution toward an extreme."


def aggregate_difficulty(traces):
    values = sorted(t.difficulty.percentile for t in traces if t.difficulty.percentile is not None)
    counts = Counter(t.difficulty.region for t in traces if t.difficulty.percentile is not None)
    n = len(values)
    def quantile(q):
        if not values:
            return None
        pos = (n - 1) * q
        i = int(pos)
        return values[i] + (values[min(i + 1, n - 1)] - values[i]) * (pos - i)
    rates = {name.lower()+"_rate": counts[name]/n if n else 0.0
             for name in ["VERY_EASY", "EASY", "BROAD_TARGET", "HARD", "EXTREME"]}
    completion = statistics.mean(t.completion.completion_rate for t in traces) if traces else 0.0
    median = quantile(.5)
    code, message = feedback(median if n >= len(traces)/2 else None,
        rates["very_easy_rate"]+rates["easy_rate"], rates["broad_target_rate"],
        rates["hard_rate"]+rates["extreme_rate"], completion)
    return {"resolved_count": n, "unresolved_count": len(traces)-n, "rate_denominator": "resolved_candidates",
            "median_percentile": median, "p25_percentile": quantile(.25), "p75_percentile": quantile(.75),
            **rates, "mean_completion_rate": completion,
            "mean_truncation_rate": statistics.mean(t.completion.truncation_rate for t in traces) if traces else 0.0,
            "feedback_code": code, "feedback_text": message + " Never maximize raw hardness through large constants, irrelevant text, repetitive arithmetic, or obscure wording."}


def attach_difficulty_artifact(metrics, trace):
    """Return the actual OpenEvolve result type, preserving all existing metrics."""
    from openevolve.evaluation_result import EvaluationResult
    # No numeric difficulty metric is injected: generic score fallbacks must not optimize it.
    return EvaluationResult(metrics=dict(metrics), artifacts={"difficulty_trace": json.dumps(trace, ensure_ascii=False)})
