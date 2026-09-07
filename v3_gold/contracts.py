from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["A", "B"]
AnswerType = Literal["INTEGER", "RATIONAL"]
Dependency = Literal["A_TO_B", "B_TO_A", "JOINT"]
Finding = Literal["SUPPORTED", "CONTRADICTED", "UNSURE"]


class StrictRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


def stable_hash(value: object) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_problem(text: str) -> str:
    """Normalize transport newlines without changing mathematical semantics."""

    return unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()


class Certificate(StrictRecord):
    dependency: Dependency
    skill_a_role: str = Field(min_length=1)
    skill_b_role: str = Field(min_length=1)
    bridge_quantity: str | None = None
    merge_operation: str | None = None
    expected_failure_without_a: str = Field(min_length=1)
    expected_failure_without_b: str = Field(min_length=1)
    independent_subproblems: bool

    @model_validator(mode="after")
    def valid_structure(self) -> "Certificate":
        if self.independent_subproblems:
            raise ValueError("independent subproblems do not meet the joint contract")
        if self.dependency in {"A_TO_B", "B_TO_A"}:
            if not self.bridge_quantity or not self.bridge_quantity.strip():
                raise ValueError("serial dependency requires a bridge quantity")
        if self.dependency == "JOINT":
            if not self.merge_operation or not self.merge_operation.strip():
                raise ValueError("joint dependency requires a merge operation")
        return self


class Proposal(StrictRecord):
    problem: str = Field(min_length=8, max_length=12000)
    answer_type: AnswerType
    certificate: Certificate

    @property
    def problem_id(self) -> str:
        return stable_hash({"problem": canonical_problem(self.problem)})

    @property
    def proposal_id(self) -> str:
        return stable_hash(self.model_dump(mode="json"))


class SolverConfig(StrictRecord):
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    reasoning_effort: Literal["low", "high", "max"] = "high"
    max_tokens: int = Field(default=16384, ge=256)
    request_timeout_seconds: float = Field(default=600.0, gt=0)
    role_deadline_seconds: float = Field(default=1500.0, gt=0)
    pair_deadline_seconds: float = Field(default=1560.0, gt=0)
    transport_retries: int = Field(default=2, ge=0, le=3)
    concurrency: int = Field(default=4, ge=1)
    max_http_attempts_per_run: int = Field(default=288, ge=2)
    provider_epoch: str = "2026-09-05-flash0731-observed-not-pinned"


class RawSolve(StrictRecord):
    role: Role
    problem_id: str
    request_key: str
    response_id: str
    requested_model: str
    returned_model: str
    system_fingerprint: str | None = None
    finish_reason: str
    content: str
    reasoning_content: str
    usage: dict = Field(default_factory=dict)
    raw_response: dict


SolveStatus = Literal[
    "SOLVED",
    "ILL_POSED",
    "AMBIGUOUS",
    "NO_UNIQUE_ANSWER",
    "UNSOLVED",
    "UNSUPPORTED_ANSWER",
    "PROTOCOL_FAILED",
    "TRUNCATED",
]


class ParsedSolve(StrictRecord):
    role: Role
    problem_id: str
    response_id: str
    status: SolveStatus
    solution: str = ""
    answer_text: str | None = None
    parse_reason: str | None = None


class PairResult(StrictRecord):
    problem_id: str
    status: Literal[
        "CONSENSUS_PASS",
        "DISAGREEMENT",
        "EQUIVALENCE_UNRESOLVED",
        "SOLVER_STATUS_REJECT",
        "PROTOCOL_REJECT",
        "PAIR_NOT_DISTINCT",
        "MODEL_DRIFT",
        "EXACT_CHECK_CONTRADICTION",
    ]
    a: ParsedSolve
    b: ParsedSolve
    evidence_level: str = "NONE"
    normalized_answer: str | None = None
    training_solution: str | None = None
    reason: str


class StructuralPrecheck(StrictRecord):
    status: Literal["PASS", "REJECT", "UNSURE"]
    codes: list[str]
    evidence: list[str]
    diagnostic: str

    @model_validator(mode="after")
    def evidence_for_reject(self) -> "StructuralPrecheck":
        if self.status == "REJECT" and (not self.codes or not self.evidence):
            raise ValueError("precheck reject needs structured reason and evidence")
        return self


class DependencyEdge(StrictRecord):
    producer: Literal["A", "B"]
    consumer: Literal["A", "B"]
    quantity: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


TRAJECTORY_PROTOCOL_VERSION = "TWO_SOLUTION_TRAJECTORY_V3_R4"
NECESSITY_EVIDENCE_LEVEL = "TWO_SOLUTION_TRAJECTORY_SUPPORT"


class SolutionTrajectory(StrictRecord):
    readable: bool
    skill_a_use: Literal["USED", "NOT_USED", "UNSURE"]
    skill_b_use: Literal["USED", "NOT_USED", "UNSURE"]
    a_evidence: list[str]
    b_evidence: list[str]
    observed_dependency: Literal[
        "A_TO_B", "B_TO_A", "JOINT", "NO_CROSS_SKILL_FLOW", "UNSURE"
    ]
    dependency_edges: list[DependencyEdge]
    dependency_evidence: list[str]


class StructuralReview(StrictRecord):
    """One API compares two observed trajectories; no universal necessity claim."""

    solution_1: SolutionTrajectory
    solution_2: SolutionTrajectory
    trajectory_consistency: Literal["CONSISTENT", "INCONSISTENT", "UNSURE"]
    consistency_evidence: list[str]
    diagnostic: str


def derive_review_codes(value: StructuralReview, requested: Dependency, *, enforce_direction: bool = False) -> list[str]:
    if requested not in {"A_TO_B", "B_TO_A", "JOINT"}:
        raise ValueError("unknown requested dependency")
    codes: set[str] = set()
    for index, trace in enumerate((value.solution_1, value.solution_2), 1):
        prefix = f"SOLUTION_{index}_"
        if not trace.readable:
            codes.add(prefix + "NOT_READABLE")
        for skill in ("a", "b"):
            usage = getattr(trace, f"skill_{skill}_use")
            if usage != "USED":
                codes.add(prefix + f"SKILL_{skill.upper()}_{usage}")
            elif not any(item.strip() for item in getattr(trace, f"{skill}_evidence")):
                codes.add(prefix + f"SKILL_{skill.upper()}_EVIDENCE_MISSING")
        if enforce_direction:
            if trace.observed_dependency == "UNSURE":
                codes.add(prefix + "DEPENDENCY_UNSURE")
            elif trace.observed_dependency != requested:
                codes.add(prefix + "DEPENDENCY_MISMATCH")
            if not any(item.strip() for item in trace.dependency_evidence):
                codes.add(prefix + "DEPENDENCY_EVIDENCE_MISSING")
            if requested in {"A_TO_B", "B_TO_A"}:
                expected = ("A", "B") if requested == "A_TO_B" else ("B", "A")
                if not trace.dependency_edges:
                    codes.add(prefix + "FLOW_MISSING")
                elif any((e.producer, e.consumer) != expected for e in trace.dependency_edges):
                    codes.add(prefix + "FLOW_CONTRADICTED")
            if any(e.producer == e.consumer or not e.quantity.strip() or not e.evidence.strip()
                   for e in trace.dependency_edges):
                codes.add(prefix + "FLOW_INVALID")
    left, right = value.solution_1, value.solution_2
    signatures = [(t.skill_a_use, t.skill_b_use, t.observed_dependency if enforce_direction else None) for t in (left, right)]
    if signatures[0] != signatures[1] or (enforce_direction and value.trajectory_consistency == "INCONSISTENT"):
        codes.add("TRAJECTORY_INCONSISTENT")
    if enforce_direction and value.trajectory_consistency == "UNSURE":
        codes.add("TRAJECTORY_UNSURE")
    if not any(item.strip() for item in value.consistency_evidence):
        codes.add("CONSISTENCY_EVIDENCE_MISSING")
    return sorted(codes)


def structural_decision(value: StructuralReview, requested: Dependency, *, enforce_direction: bool = False) -> str:
    """Operational necessity proxy over two traces, not all possible solutions."""

    derived = derive_review_codes(value, requested, enforce_direction=enforce_direction)
    if not derived:
        return "STRUCTURE_PASS"
    if any(code.endswith(("_NOT_USED", "_MISMATCH", "_CONTRADICTED", "_INCONSISTENT"))
           for code in derived):
        return "STRUCTURE_REJECT"
    return "STRUCTURE_REVIEW"


def parse_strict_json(text: str, schema: type[StrictRecord]) -> StrictRecord:
    """Parse exactly one JSON object with duplicate keys and NaN rejected."""

    value = text.strip()
    if value.startswith("```json\n") and value.endswith("\n```"):
        value = value[len("```json\n") : -len("\n```")]

    def reject_duplicates(items: list[tuple[str, object]]) -> dict:
        output: dict = {}
        for key, item in items:
            if key in output:
                raise ValueError(f"duplicate JSON field: {key}")
            output[key] = item
        return output

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    payload = json.loads(
        value,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )
    if not isinstance(payload, dict):
        raise TypeError("expected exactly one top-level JSON object")
    return schema.model_validate(payload, strict=True)
