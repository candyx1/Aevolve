from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class AnswerType(StrEnum):
    INTEGER = "INTEGER"
    RATIONAL = "RATIONAL"
    EXACT_EXPRESSION = "EXACT_EXPRESSION"
    FINITE_SET = "FINITE_SET"
    ORDERED_TUPLE = "ORDERED_TUPLE"
    OTHER = "OTHER"


class TrialStatus(StrEnum):
    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"
    UNRESOLVED = "UNRESOLVED"
    PROTOCOL_FAILED = "PROTOCOL_FAILED"


class MasteryTier(StrEnum):
    PRIMARY = "PRIMARY"
    SECONDARY = "SECONDARY"
    LIGHT_BOUNDARY = "LIGHT_BOUNDARY"
    INELIGIBLE = "INELIGIBLE"


class SourceProblem(StrictModel):
    problem_id: str
    source_dataset: str
    source_split: str
    source_revision: str | None = None
    problem: str
    solution: str
    gold_answer: str
    answer_type: AnswerType
    math_type: str
    level: int = Field(ge=1, le=5)
    contains_asymptote: bool
    is_multi_part: bool
    normalized_problem_hash: str
    source_hash: str


class TargetTrial(StrictModel):
    problem_id: str
    protocol_fingerprint: str
    trial_index: int = Field(ge=0)
    seed: int | None
    raw_response: str
    extracted_answer: str | None
    extraction_method: str | None
    status: TrialStatus
    judge_method: str | None
    judge_reason: str | None
    latency_seconds: float = Field(ge=0.0)
    usage: dict[str, int] = Field(default_factory=dict)


class BehaviorSummary(StrictModel):
    problem_id: str
    protocol_fingerprint: str
    num_trials: int
    num_correct: int
    num_incorrect: int
    num_unresolved: int
    num_protocol_failed: int
    fixed_budget_correct_rate: float
    all_parse_success: bool
    all_resolved: bool
    mastery_tier: MasteryTier
    anchor_eligible: bool


class SkillEvidence(StrictModel):
    skill_id: str
    necessary: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_from_problem: str
    evidence_from_solution: str


class SkillAnnotation(StrictModel):
    problem_id: str
    taxonomy_version: str
    required_skills: tuple[SkillEvidence, ...]
    supporting_skills: tuple[SkillEvidence, ...]
    dependency_edges: tuple[tuple[str, str], ...]
    reasoning_depth_bin: Literal["LOW", "MEDIUM", "HIGH"]
    annotation_status: Literal["VERIFIED", "UNRESOLVED"]
    raw_tagger_output: str


class AnchorRecord(StrictModel):
    problem_id: str
    source_problem: SourceProblem
    behavior: BehaviorSummary
    skill_annotation: SkillAnnotation
    primary_skill: str
    excluded_skills: tuple[str, ...]
    atomic_purity: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=1.0)
    embedding_cluster: int | None


class AnchorBundle(StrictModel):
    bundle_id: str
    lineage_id: str
    lineage_kind: Literal["SINGLE", "JOINT"]
    skill_a: str
    skill_b: str | None
    skill_a_anchor_ids: tuple[str, ...]
    skill_b_anchor_ids: tuple[str, ...]
    all_anchor_ids: tuple[str, ...]
    selection_seed: int
    selector_version: str
    pool_fingerprint: str

    @model_validator(mode="after")
    def check_bundle(self) -> "AnchorBundle":
        if len(self.all_anchor_ids) != len(set(self.all_anchor_ids)):
            raise ValueError("duplicate anchor ID in bundle")
        if set(self.all_anchor_ids) != set(
            self.skill_a_anchor_ids + self.skill_b_anchor_ids
        ):
            raise ValueError("all_anchor_ids does not match A/B members")
        if self.lineage_kind == "JOINT" and (
            self.skill_b is None
            or not self.skill_a_anchor_ids
            or not self.skill_b_anchor_ids
        ):
            raise ValueError("joint bundle requires both A and B anchors")
        if self.lineage_kind == "SINGLE" and (
            self.skill_b is not None or self.skill_b_anchor_ids
        ):
            raise ValueError("single bundle cannot contain B anchors")
        return self
