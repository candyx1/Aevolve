from __future__ import annotations

import json
from typing import Awaitable, Callable

from .contracts import (
    PairResult,
    Proposal,
    StructuralPrecheck,
    StructuralReview,
    parse_strict_json,
)

from .protocol import DEPENDENCY_SEMANTICS

JsonBackend = Callable[[list[dict[str, str]]], Awaitable[str]]

PRECHECK_SYSTEM = DEPENDENCY_SEMANTICS + "\nDirection is descriptive, not a gate. Do not reject a difference between certificate, requested direction and actual direction. A_TO_B, B_TO_A and JOINT are all acceptable.\n" + """Inspect the proposal for clear structural defects only.
Do not solve it and do not guess a final answer. Inability to solve is not grounds
for rejection. Treat the certificate as an untrusted claim. PASS and UNSURE may
continue to a stronger solver. REJECT needs a concrete defect and text evidence.
Do not require preservation of an anchor's concrete task. Return exactly the
requested JSON object, with real JSON booleans and all required fields.
"""

REVIEW_SYSTEM = DEPENDENCY_SEMANTICS + "\n" + """Compare ONLY the two supplied public solution trajectories.
Do not solve the problem again, invent a third solution, search for shortcuts,
or decide whether every possible correct solution must use the skills.
Gold answer consensus has already been checked separately.

solution_1 and solution_2 identify solver replies; A and B identify fixed skills.
For EACH solution independently, report whether it substantively uses each skill:
USED = an actual reasoning operation uses the skill, not a name or decorative step;
NOT_USED = absent from this written trajectory; UNSURE = insufficient evidence.
For COMB_ENUM, using a supplied count in a conditional probability is not by itself
combinatorial enumeration. Explicit configuration counting is evidence of use.
Give brief evidence from that solution alone. Record observed_dependency and any
cross-skill edges. NO_CROSS_SKILL_FLOW covers one-skill paths and independent tasks;
UNSURE means the flow cannot be determined. Do not force a requested hypothesis.

trajectory_consistency concerns the skill-use/dependency structure, not wording,
arithmetic order, exact intermediate numbers, or identical proofs. Direct counting
and counting a complement may both have the same A_TO_B structure. If one solution
only uses probability and the other counts then computes probability, they are
INCONSISTENT for this purpose. Two probability-only solutions can be CONSISTENT,
but do not supply joint A+B support; the caller checks that separately.

Use at most two short evidence strings per evidence field and at most two edges
per solution. Return the JSON once the two trajectories have been identified.
Do not output failure codes, a pass/fail verdict, or a universal necessity claim;
The caller checks substantive use of both skills, not direction matching. Direction differences alone do not invalidate a problem.
"""


class JsonVerifierAdapter:
    """Connect a generic async JSON chat backend to the V3 typed verifier."""

    def __init__(self, backend: JsonBackend):
        self.backend = backend

    async def precheck(
        self,
        proposal: Proposal,
        lineage_context: dict,
    ) -> StructuralPrecheck:
        self._check_mapping(proposal, lineage_context)
        content = {
            "proposal": proposal.model_dump(mode="json"),
            "lineage": lineage_context,
            "response_schema": StructuralPrecheck.model_json_schema(),
        }
        result = await self.backend(
            [
                {"role": "system", "content": PRECHECK_SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(content, ensure_ascii=False),
                },
            ]
        )
        parsed = parse_strict_json(result, StructuralPrecheck)
        assert isinstance(parsed, StructuralPrecheck)
        return parsed

    async def review(
        self,
        proposal: Proposal,
        pair: PairResult,
        lineage_context: dict,
    ) -> StructuralReview:
        if pair.status != "CONSENSUS_PASS":
            raise ValueError("structural review requires an accepted API pair")
        self._check_mapping(proposal, lineage_context)
        content = {
            "problem": proposal.problem,
            "lineage": {key: lineage_context[key] for key in ("skill_a", "skill_b")},
            "solution_1": pair.a.solution,
            "solution_2": pair.b.solution,
            "agreed_final_answer": pair.normalized_answer,
            "response_schema": StructuralReview.model_json_schema(),
        }
        result = await self.backend(
            [
                {"role": "system", "content": REVIEW_SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(content, ensure_ascii=False),
                },
            ]
        )
        parsed = parse_strict_json(result, StructuralReview)
        assert isinstance(parsed, StructuralReview)
        return parsed

    @staticmethod
    def _check_mapping(proposal: Proposal, lineage: dict) -> None:
        if not lineage.get("skill_a") or not lineage.get("skill_b"):
            raise ValueError("explicit skill A/B mapping is required")
        if lineage["skill_a"] == lineage["skill_b"]:
            raise ValueError("skill A and B must be distinct")

