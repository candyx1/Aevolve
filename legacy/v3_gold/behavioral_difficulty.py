"""R6: conditional behavioral difficulty. NLL is deliberately not an input."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path

from .equivalence import compare_answers
from .utility import atomic_json, kbu_summary, parse_target

VERSION = "R6_BEHAVIORAL_V1"
COMPLETION_VERSION = "STOP_PARSED_TERMINAL_ANSWER_V2"
BAND_VERSION = "BROAD_0125_0875_V1"


class ScorePhase(str, Enum):
    RELIABILITY = "RELIABILITY"
    DIFFICULTY_POSITIONING = "DIFFICULTY_POSITIONING"
    UTILITY = "UTILITY"


@dataclass(frozen=True)
class DifficultyConfig:
    trials: int = 8
    min_completed: int = 6
    broad_low: float = 0.125
    broad_high: float = 0.875
    preferred_low: float = 0.25
    preferred_high: float = 0.75
    promotion_yield: float = 0.25
    min_mean_completion: float = 0.60

    def __post_init__(self):
        if self.trials != 8 or self.min_completed != 6:
            raise ValueError("R6 pilot requires K=8 and min_completed=6")
        if not 0 < self.broad_low <= self.preferred_low <= self.preferred_high <= self.broad_high < 1:
            raise ValueError("invalid difficulty bands")
        if not 0 < self.promotion_yield <= 1 or not 0 < self.min_mean_completion <= 1:
            raise ValueError("invalid promotion thresholds")


def protocol_identity(sampling_config: dict, config=DifficultyConfig()) -> dict:
    directory = Path(__file__).parent
    return {"version": VERSION, "completion_version": COMPLETION_VERSION,
            "band_version": BAND_VERSION, "config": asdict(config),
            "sampling_config": sampling_config,
            "code_hashes": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                            for name in ("behavioral_difficulty.py", "utility.py", "equivalence.py", "parsing.py")}}


def classify_rollout(payload: dict, answer_type: str, gold: str) -> dict:
    choices = payload.get("choices")
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict) else {}
    finish = choice.get("finish_reason")
    base = {"finish_reason": finish, "extracted_answer": None}
    if finish == "length":
        return {**base, "outcome": "TRUNCATED", "reason": "finish_reason_length"}
    if finish != "stop":
        return {**base, "outcome": "PROTOCOL_FAILED", "reason": "missing_or_non_stop_finish"}
    if not isinstance(choice.get("message"), dict) or not isinstance(choice["message"].get("content", ""), (str, type(None))):
        return {**base, "outcome": "PROTOCOL_FAILED", "reason": "malformed_message"}
    parsed = parse_target(payload, answer_type, allow_terminal_answer=True)
    if parsed["status"] != "PARSED":
        return {**base, "outcome": "PROTOCOL_FAILED", "reason": parsed["reason"]}
    comparison = compare_answers(parsed["answer"], gold, answer_type)
    outcome = {"EQUIVALENT": "CORRECT", "NOT_EQUIVALENT": "INCORRECT", "UNRESOLVED": "UNRESOLVED"}[comparison.status]
    return {**base, "outcome": outcome, "extracted_answer": parsed["answer"], "reason": comparison.reason,
            "extraction_method":parsed.get("extraction_method","BOXED")}


def candidate_trace(records: list[dict], *, gold: str, gold_valid: bool,
                    structure_valid: bool, config=DifficultyConfig(), q_low=.25, q_high=.75) -> dict:
    if len(records) != config.trials:
        raise ValueError("incomplete rollout batch: resume all eight slots before scoring")
    allowed = {"CORRECT", "INCORRECT", "TRUNCATED", "PROTOCOL_FAILED", "UNRESOLVED"}
    if any(r["outcome"] not in allowed for r in records):
        raise ValueError("unknown outcome")
    completed = [r for r in records if r["outcome"] in {"CORRECT", "INCORRECT"}]
    if any(r.get("extracted_answer") is None for r in completed):
        raise ValueError("completed rollout lacks an answer")
    counts = Counter(r["outcome"] for r in records)
    n = len(completed)
    p = None
    if counts["UNRESOLVED"]:
        region = "JUDGMENT_UNRESOLVED"
    elif n < config.min_completed:
        region = "COMPLETION_UNRESOLVED"
    else:
        p = counts["CORRECT"] / n
        region = ("TOO_EASY" if p > config.broad_high else "NEAR_EASY" if p > config.preferred_high
                  else "PREFERRED" if p >= config.preferred_low else "NEAR_HARD" if p >= config.broad_low
                  else "TOO_HARD")
    eligible = bool(gold_valid and structure_valid and p is not None and config.broad_low <= p <= config.broad_high)
    # The entropy formula is the existing R4 formula, using completed answers only.
    debug = kbu_summary([{"status": "PARSED", "answer": r["extracted_answer"]} for r in completed], gold, q_low, q_high) if n >= 2 else None
    return {"attempted_trials": len(records), "completed_trials": n, "correct_trials": counts["CORRECT"],
            "completion_rate": n / len(records), "outcome_counts": dict(counts),
            "solve_rate_given_complete": p, "behavioral_difficulty": None if p is None else 1-p,
            "region": region, "gold_valid": gold_valid, "structure_valid": structure_valid,
            "eligible_for_formal_kbu": eligible,
            "boundary_eligible": bool(eligible and debug and debug["category"] == "boundary"),
            "kbu_debug": debug, "records": records}


def feedback(rates: dict, moderate: float, completion: float) -> tuple[str, str]:
    if completion < .60:
        return "COMPLETION_UNSTABLE", "Improve completion with clearer conditions and shorter necessary reasoning; preserve the target weakness. Do not increase raw difficulty."
    if rates.get("TOO_EASY", 0) + rates.get("NEAR_EASY", 0) >= .60:
        return "DISTRIBUTION_TOO_EASY", "Strengthen one necessary skill interaction or remove an obvious shortcut. Do not use large constants, irrelevant conditions, repetitive arithmetic, or obscure wording."
    if rates.get("TOO_HARD", 0) + rates.get("NEAR_HARD", 0) >= .60:
        return "DISTRIBUTION_TOO_HARD", "Make one implicit relation explicit or reduce an unnecessary dependency while preserving the target weakness."
    if moderate >= .40:
        return "DIFFICULTY_WELL_PLACED", "Preserve the difficulty distribution and focus on KBU boundary behavior and weakness-specific gradient utility."
    return "DIFFICULTY_MIXED", "Preserve useful diversity; inspect generation failures and avoid collapse to stable-correct or stable-wrong problems."


def aggregate(traces: list[dict], attempted_count: int, config=DifficultyConfig()) -> dict:
    if attempted_count < 1 or len(traces) > attempted_count:
        raise ValueError("invalid attempted denominator")
    counts = Counter(t["region"] for t in traces)
    names = ("TOO_EASY", "NEAR_EASY", "PREFERRED", "NEAR_HARD", "TOO_HARD", "COMPLETION_UNRESOLVED", "JUDGMENT_UNRESOLVED")
    rates = {name: counts[name] / attempted_count for name in names}
    moderate = sum(t["eligible_for_formal_kbu"] for t in traces) / attempted_count
    completion = sum(t["completion_rate"] for t in traces) / len(traces) if traces else 0.
    code, guidance = feedback(rates, moderate, completion)
    return {"attempted_count": attempted_count, "assessed_count": len(traces),
            "unassessed_count": attempted_count-len(traces), "resolved_count": sum(t["solve_rate_given_complete"] is not None for t in traces),
            "region_counts": dict(counts), "region_rates_attempted": rates,
            "moderate_difficulty_yield": moderate, "mean_completion_rate_assessed": completion,
            "completion_denominator_candidates": len(traces), "feedback_code": code, "feedback_text": guidance,
            "difficulty_promotion_ready": moderate >= config.promotion_yield and completion >= config.min_mean_completion}


def stage_result(phase: str, summary: dict, reliability_metrics: dict, *, utility_metrics=None) -> dict:
    phase = ScorePhase(phase)
    reliable = reliability_metrics.get("evaluation_status") == "COMPLETE" and reliability_metrics.get("structure_yield", 0) >= .25
    if phase == ScorePhase.RELIABILITY:
        metrics = dict(reliability_metrics)  # existing reliability score stays bit-identical
        promoted = reliable
    elif phase == ScorePhase.DIFFICULTY_POSITIONING:
        metrics = {"combined_score": summary["moderate_difficulty_yield"],
                   "moderate_difficulty_yield": summary["moderate_difficulty_yield"]}
        promoted = reliable and summary["difficulty_promotion_ready"]
    else:
        if not reliable or not summary["difficulty_promotion_ready"]:
            raise ValueError("UTILITY requires reliability and difficulty promotion")
        if utility_metrics is None:
            raise ValueError("UTILITY requires measured gated KBU/gradient metrics")
        metrics, promoted = dict(utility_metrics), False
    return {"score_phase": phase.value, "behavioral_difficulty_version": VERSION,
            "evaluation_status": "COMPLETE", "metrics": metrics, "difficulty": summary,
            "reliability_passed": reliable, "next_phase_allowed": promoted, "formal_claims_allowed": False}


def archive_result(root: Path, program_fingerprint: str, protocol_hash: str, result: dict) -> Path:
    phase = ScorePhase(result["score_phase"])
    folder = {ScorePhase.RELIABILITY: "reliability_archive", ScorePhase.DIFFICULTY_POSITIONING: "difficulty_archive", ScorePhase.UTILITY: "utility_archive"}[phase]
    # Config changes, including token budgets, cannot overwrite a different protocol.
    destination = root / folder / protocol_hash / f"{program_fingerprint}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(destination, {**result, "program_fingerprint": program_fingerprint, "protocol_hash": protocol_hash})
    return destination


def evaluation_result(result: dict):
    from openevolve.evaluation_result import EvaluationResult
    metrics = {k: v for k, v in result["metrics"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return EvaluationResult(metrics=metrics, artifacts={"behavioral_difficulty": json.dumps(
        {k: result[k] for k in ("score_phase", "behavioral_difficulty_version", "difficulty", "next_phase_allowed", "measurement_protocol_hash") if k in result}, ensure_ascii=False)})
