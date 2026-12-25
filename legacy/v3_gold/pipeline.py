from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .client import DeepSeekClient
from .consensus import establish_consensus
from .contracts import (
    PairResult,
    Proposal,
    StructuralPrecheck,
    StructuralReview,
    structural_decision,
)


class VerifierAdapter(Protocol):
    async def precheck(
        self,
        proposal: Proposal,
        lineage_context: dict,
    ) -> StructuralPrecheck: ...

    async def review(
        self,
        proposal: Proposal,
        pair: PairResult,
        lineage_context: dict,
    ) -> StructuralReview: ...


@dataclass(frozen=True)
class CandidateResult:
    slot_id: str
    proposal_id: str
    terminal_status: str
    schema_pass: bool
    precheck_pass: bool
    gold_pass: bool
    structure_pass: bool
    pair: PairResult | None = None
    precheck: StructuralPrecheck | None = None
    review: StructuralReview | None = None


async def evaluate_candidate(
    slot_id: str,
    proposal: Proposal,
    lineage: dict,
    api: DeepSeekClient,
    verifier: VerifierAdapter,
) -> CandidateResult:
    precheck = await verifier.precheck(proposal, lineage)
    if precheck.status == "REJECT":
        return CandidateResult(
            slot_id,
            proposal.proposal_id,
            "PRECHECK_REJECT",
            True,
            False,
            False,
            False,
            precheck=precheck,
        )
    a_raw, b_raw = await api.solve_pair(proposal.problem, proposal.answer_type)
    pair = establish_consensus(a_raw, b_raw, proposal.answer_type)
    if pair.status != "CONSENSUS_PASS":
        return CandidateResult(
            slot_id,
            proposal.proposal_id,
            pair.status,
            True,
            True,
            False,
            False,
            pair=pair,
            precheck=precheck,
        )
    review = await verifier.review(proposal, pair, lineage)
    decision = structural_decision(review, proposal.certificate.dependency)
    return CandidateResult(
        slot_id,
        proposal.proposal_id,
        decision,
        True,
        True,
        True,
        decision == "STRUCTURE_PASS",
        pair,
        precheck,
        review,
    )


def reliability_score(
    results: list[CandidateResult],
    planned_slots: int,
) -> dict[str, float]:
    if planned_slots <= 0 or len(results) != planned_slots:
        raise ValueError("EVALUATION_INCOMPLETE: resume before assigning fitness")
    if len({result.slot_id for result in results}) != len(results):
        raise ValueError("duplicate slot records")
    denominator = float(planned_slots)
    metrics = {
        "schema_yield": sum(result.schema_pass for result in results) / denominator,
        "api_routed_yield": (
            sum(result.precheck_pass for result in results) / denominator
        ),
        "gold_consensus_yield": (
            sum(result.gold_pass for result in results) / denominator
        ),
        "structure_yield": (
            sum(result.structure_pass for result in results) / denominator
        ),
    }
    # Compatibility aliases make the phase explicit while keeping downstream
    # metric tooling readable.
    metrics["precheck_yield"] = metrics["api_routed_yield"]
    metrics["gold_yield"] = metrics["gold_consensus_yield"]
    metrics["trajectory_support_yield"] = metrics["structure_yield"]
    metrics["combined_score"] = (
        0.10 * metrics["schema_yield"]
        + 0.15 * metrics["api_routed_yield"]
        + 0.35 * metrics["gold_consensus_yield"]
        + 0.40 * metrics["structure_yield"]
    )
    return metrics
