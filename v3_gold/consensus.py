from __future__ import annotations

from .contracts import AnswerType, PairResult, RawSolve
from .equivalence import compare_answers
from .parsing import parse_solve


def establish_consensus(
    a_raw: RawSolve,
    b_raw: RawSolve,
    answer_type: AnswerType,
) -> PairResult:
    a, b = parse_solve(a_raw), parse_solve(b_raw)
    base = {"problem_id": a_raw.problem_id, "a": a, "b": b}
    if a_raw.problem_id != b_raw.problem_id or (a_raw.role, b_raw.role) != (
        "A",
        "B",
    ):
        raise ValueError("mismatched problem or solver role")
    if (
        a_raw.request_key == b_raw.request_key
        or not a_raw.response_id
        or not b_raw.response_id
        or a_raw.response_id == b_raw.response_id
    ):
        return PairResult(
            **base,
            status="PAIR_NOT_DISTINCT",
            reason="two replies must correspond to distinct logical requests",
        )
    if (
        a_raw.requested_model != b_raw.requested_model
        or a_raw.returned_model != b_raw.returned_model
    ):
        return PairResult(
            **base,
            status="MODEL_DRIFT",
            reason="model metadata mismatch",
        )
    if (
        a_raw.system_fingerprint
        and b_raw.system_fingerprint
        and a_raw.system_fingerprint != b_raw.system_fingerprint
    ):
        return PairResult(
            **base,
            status="MODEL_DRIFT",
            reason="provider fingerprints differ within pair",
        )
    if a.status in {"PROTOCOL_FAILED", "TRUNCATED"} or b.status in {
        "PROTOCOL_FAILED",
        "TRUNCATED",
    }:
        return PairResult(
            **base,
            status="PROTOCOL_REJECT",
            reason="incomplete final outputs",
        )
    if a.status != "SOLVED" or b.status != "SOLVED":
        return PairResult(
            **base,
            status="SOLVER_STATUS_REJECT",
            reason=f"solver reports: {a.status}/{b.status}",
        )
    assert a.answer_text is not None and b.answer_text is not None
    comparison = compare_answers(a.answer_text, b.answer_text, answer_type)
    if comparison.status == "UNRESOLVED":
        return PairResult(
            **base,
            status="EQUIVALENCE_UNRESOLVED",
            reason=comparison.reason,
        )
    if comparison.status == "NOT_EQUIVALENT":
        return PairResult(
            **base,
            status="DISAGREEMENT",
            reason="exact final answers differ",
        )
    return PairResult(
        **base,
        status="CONSENSUS_PASS",
        evidence_level="TWO_BLIND_SAME_MODEL",
        normalized_answer=comparison.canonical_a,
        training_solution=a.solution,
        reason="answer agreement is evidence, not an independent proof",
    )


def apply_registered_exact_check(
    pair: PairResult,
    independently_computed_answer: str,
    answer_type: AnswerType,
) -> PairResult:
    if pair.status != "CONSENSUS_PASS":
        return pair
    assert pair.normalized_answer is not None
    result = compare_answers(
        pair.normalized_answer,
        independently_computed_answer,
        answer_type,
    )
    if result.status == "NOT_EQUIVALENT":
        return pair.model_copy(
            update={
                "status": "EXACT_CHECK_CONTRADICTION",
                "training_solution": None,
                "evidence_level": "CONTRADICTED_BY_REGISTERED_CHECKER",
                "reason": "both API replies can agree on a wrong answer",
            }
        )
    if result.status == "EQUIVALENT":
        return pair.model_copy(
            update={"evidence_level": "REGISTERED_EXACT_CHECK_PASSED"}
        )
    return pair

