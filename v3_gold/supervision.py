from __future__ import annotations

from .contracts import (
    PairResult,
    Proposal,
    StructuralReview,
    stable_hash,
    structural_decision,
    NECESSITY_EVIDENCE_LEVEL,
    TRAJECTORY_PROTOCOL_VERSION,
)


def training_text(pair: PairResult) -> str:
    """Produce the exact common label used by gradient and SFT export."""

    if (
        pair.status != "CONSENSUS_PASS"
        or not pair.training_solution
        or not pair.normalized_answer
    ):
        raise ValueError("no accepted supervision")
    return (
        pair.training_solution.strip()
        + "\n\nFINAL_ANSWER: \\boxed{"
        + pair.normalized_answer
        + "}"
    )


def export_sft_record(
    proposal: Proposal,
    pair: PairResult,
    review: StructuralReview,
    lineage_id: str,
    protocol_fingerprint: str,
) -> dict:
    if proposal.problem_id != pair.problem_id:
        raise ValueError("problem/gold mismatch")
    if structural_decision(review, proposal.certificate.dependency) != "STRUCTURE_PASS":
        raise ValueError("structural review has not passed")
    label = training_text(pair)
    return {
        "sample_id": stable_hash(
            {
                "problem_id": proposal.problem_id,
                "label": label,
                "protocol": protocol_fingerprint,
            }
        ),
        "messages": [
            {"role": "user", "content": proposal.problem},
            {"role": "assistant", "content": label},
        ],
        "metadata": {
            "lineage_id": lineage_id,
            "proposal_id": proposal.proposal_id,
            "problem_id": proposal.problem_id,
            "answer_type": proposal.answer_type,
            "gold_status": pair.status,
            "gold_evidence_level": pair.evidence_level,
            "necessity_evidence_level": NECESSITY_EVIDENCE_LEVEL,
            "structure_review_protocol": TRAJECTORY_PROTOCOL_VERSION,
            "solution_quality_status": (
                "TEACHER_EXPOSITION_NOT_FORMALLY_VERIFIED"
            ),
            "teacher_role": "A",
            "teacher_response_ids": [pair.a.response_id, pair.b.response_id],
            "protocol_fingerprint": protocol_fingerprint,
            "supervision_hash": stable_hash(label),
        },
    }
