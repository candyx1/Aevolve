from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class AnchorPolicy(StrEnum):
    FAILURE_DIVERSE = "failure_diverse"
    SUCCESS_FAILURE_PAIR = "success_failure_pair"
    BOUNDARY_CONTRAST = "boundary_contrast"
    CLUSTER_REPRESENTATIVE = "cluster_representative"


class ConstructorType(StrEnum):
    BRIDGE = "BRIDGE"
    COMPOSE = "COMPOSE"
    INVERT = "INVERT"
    REFRAME = "REFRAME"


class RepresentationMode(StrEnum):
    SYMBOLIC = "symbolic"
    VERBAL = "verbal"
    MIXED = "mixed"


class Band(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AnswerType(StrEnum):
    INTEGER = "INTEGER"
    RATIONAL = "RATIONAL"
    EXACT_REAL_EXPRESSION = "EXACT_REAL_EXPRESSION"
    FINITE_DECIMAL = "FINITE_DECIMAL"
    MULTIPLE_CHOICE = "MULTIPLE_CHOICE"
    ORDERED_TUPLE = "ORDERED_TUPLE"
    FINITE_SET = "FINITE_SET"


class Constructor(StrictModel):
    type: ConstructorType
    mode: str = Field(min_length=1, max_length=80)


class AnchorConfig(StrictModel):
    policy: AnchorPolicy
    correct_count: int = Field(ge=0, le=4)
    incorrect_count: int = Field(ge=0, le=4)
    diversity_policy: str = Field(min_length=1, max_length=80)


class SynthesisConfig(StrictModel):
    constructors: tuple[Constructor, ...] = Field(min_length=1, max_length=2)


class RepresentationConfig(StrictModel):
    mode: RepresentationMode


class ReasoningConfig(StrictModel):
    depth_band: Band
    max_new_macro_dependencies: int = Field(ge=0, le=2)


class NoveltyConfig(StrictModel):
    band: Band
    require_new_structure: bool


class AnswerSpaceConfig(StrictModel):
    allowed_types: tuple[AnswerType, ...] = Field(min_length=1, max_length=5)


class OutputConfig(StrictModel):
    attempted_candidates: int
    require_complete_solution: bool


class GeneratorProgram(StrictModel):
    """The only object OpenEvolve may modify in REGENERATE V1."""

    schema_version: int = 1
    anchor: AnchorConfig
    synthesis: SynthesisConfig
    representation: RepresentationConfig
    reasoning: ReasoningConfig
    novelty: NoveltyConfig
    answer_space: AnswerSpaceConfig
    output: OutputConfig

    @model_validator(mode="after")
    def validate_semantics(self) -> "GeneratorProgram":
        constructor_types = [row.type for row in self.synthesis.constructors]
        if len(constructor_types) != len(set(constructor_types)):
            raise ValueError("repeated constructor is disabled in V1")
        if self.output.attempted_candidates not in {8, 16, 32, 64}:
            raise ValueError("V1 permits exactly 8, 16, 32, or 64 attempted candidates")
        if not self.output.require_complete_solution:
            raise ValueError("complete solution is mandatory")
        if not self.novelty.require_new_structure:
            raise ValueError("REGENERATE V1 requires a new mathematical structure")
        if len(self.answer_space.allowed_types) != len(
            set(self.answer_space.allowed_types)
        ):
            raise ValueError("answer types must be unique")
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def fingerprint(self) -> str:
        return sha256_json(self.canonical_dict())


class LineageContext(StrictModel):
    """Immutable target and data split metadata stored outside the genome."""

    schema_version: int = 1
    run_class: str
    lineage_id: str = Field(min_length=1)
    weakness_ids: tuple[str, ...] = Field(min_length=1, max_length=2)
    logic: str
    dependency_hypothesis: str
    weakness_description: str
    dataset_path: str
    anchor_dataset_path: str | None = None
    anchor_bundle_manifest: str | None = None
    evaluation_bundle_ids: tuple[str, ...] = ()
    anchor_sample_ids: tuple[str, ...]
    probe_sample_ids: tuple[str, ...]
    calibration_sample_ids: tuple[str, ...]
    test_sample_ids: tuple[str, ...]
    control_sample_ids: tuple[str, ...]
    target_hash: str
    source_manifest_hash: str

    @model_validator(mode="after")
    def validate_splits(self) -> "LineageContext":
        expected = "AND" if len(self.weakness_ids) == 2 else "SINGLE"
        if self.logic != expected:
            raise ValueError(f"logic must be {expected}")
        named = {
            "anchor": set(self.anchor_sample_ids),
            "probe": set(self.probe_sample_ids),
            "calibration": set(self.calibration_sample_ids),
            "test": set(self.test_sample_ids),
        }
        names = tuple(named)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = named[left] & named[right]
                if overlap:
                    raise ValueError(
                        f"split leakage {left}/{right}: {sorted(overlap)[:5]}"
                    )
        if not self.anchor_sample_ids:
            raise ValueError("anchor split is empty")
        if self.anchor_bundle_manifest is not None:
            if self.anchor_dataset_path is None:
                raise ValueError("frozen bundles require anchor_dataset_path")
            if not self.evaluation_bundle_ids:
                raise ValueError("frozen bundles require evaluation_bundle_ids")
        if not self.probe_sample_ids:
            raise ValueError("probe split is empty")
        if self.run_class == "FORMAL_REGENERATE_V1" and len(self.weakness_ids) == 2:
            raise ValueError(
                "formal joint lineages require real interaction evidence, not this importer"
            )
        return self

    @classmethod
    def read(cls, path: str | Path) -> "LineageContext":
        return cls.model_validate_json(
            Path(path).read_text(encoding="utf-8"), strict=True
        )


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


MAJOR_BLOCKS = frozenset(
    {"anchor", "synthesis", "representation", "reasoning", "novelty", "answer_space"}
)


def changed_major_blocks(
    parent: GeneratorProgram, child: GeneratorProgram
) -> tuple[str, ...]:
    left = parent.canonical_dict()
    right = child.canonical_dict()
    return tuple(sorted(key for key in MAJOR_BLOCKS if left[key] != right[key]))


def validate_program_mutation(parent: GeneratorProgram, child: GeneratorProgram) -> str:
    if parent.schema_version != child.schema_version:
        raise ValueError("schema_version is immutable")
    if parent.output != child.output:
        raise ValueError("output budget is evaluator-owned and immutable")
    changed = changed_major_blocks(parent, child)
    if len(changed) != 1:
        raise ValueError(f"exactly one major block must change; got {changed}")
    block = changed[0]
    if block in {"reasoning", "novelty"}:
        before = (
            parent.reasoning.depth_band if block == "reasoning" else parent.novelty.band
        )
        after = (
            child.reasoning.depth_band if block == "reasoning" else child.novelty.band
        )
        order = (Band.LOW, Band.MEDIUM, Band.HIGH)
        if abs(order.index(before) - order.index(after)) > 1:
            raise ValueError(f"{block} band may move by only one ordinal step")
    return block
