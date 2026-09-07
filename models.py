from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

from .v1_contracts import require_json_bool


TargetLogic = Literal["AND", "OR"]
PoolName = Literal["all", "hard_pool", "boundary_pool", "control_pool"]
Difficulty = Literal["any", "low", "medium", "high"]


@dataclass(frozen=True, slots=True)
class BehaviorObservation:
    """A fact-level model behavior record; it contains no editing policy."""

    sample_id: str
    input: str
    reference_answer: str
    model_answer: str
    score: float
    split: str = "train"
    features: frozenset[str] = frozenset()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def error(self) -> float:
        return max(0.0, min(1.0, 1.0 - float(self.score)))


@dataclass(frozen=True, slots=True)
class WeaknessCard:
    id: str
    description: str
    positive_samples: tuple[str, ...]
    control_samples: tuple[str, ...] = ()
    support: int = 0
    error_rate: float = 0.0
    confidence: float = 0.0
    parent_context: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("weakness id must not be empty")
        if self.support == 0 and self.positive_samples:
            object.__setattr__(self, "support", len(self.positive_samples))
        for name in ("error_rate", "confidence"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "WeaknessCard":
        return cls(
            id=str(row.get("id", row.get("weakness_id", ""))),
            description=str(row.get("description", row.get("name", ""))),
            positive_samples=tuple(row.get("positive_samples", row.get("sample_ids", ()))),
            control_samples=tuple(row.get("control_samples", ())),
            support=int(row.get("support", len(row.get("positive_samples", row.get("sample_ids", ())))),),
            error_rate=float(row.get("error_rate", row.get("metrics", {}).get("error_rate", 0.0))),
            confidence=float(row.get("confidence", row.get("metrics", {}).get("confidence", 0.0))),
            parent_context=tuple(row.get("parent_context", row.get("parent_ids", ()))),
            evidence=dict(row.get("evidence", row.get("diagnostics", {}))),
        )


@dataclass(frozen=True, slots=True)
class JointWeaknessCard(WeaknessCard):
    components: tuple[str, ...] = ()
    joint_error: float = 0.0
    synergy: float = 0.0

    def __post_init__(self) -> None:
        super(JointWeaknessCard, self).__post_init__()
        if len(self.components) < 2:
            raise ValueError("joint weakness requires at least two components")
        if not 0.0 <= self.joint_error <= 1.0:
            raise ValueError("joint_error must be in [0, 1]")

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "JointWeaknessCard":
        base = WeaknessCard.from_dict(row)
        return cls(
            id=base.id,
            description=base.description,
            positive_samples=base.positive_samples,
            control_samples=base.control_samples,
            support=base.support,
            error_rate=base.error_rate,
            confidence=base.confidence,
            parent_context=base.parent_context,
            evidence=base.evidence,
            components=tuple(map(str, row.get("components", ()))),
            joint_error=float(row.get("joint_error", base.error_rate)),
            synergy=float(row.get("synergy", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class TargetSpec:
    weaknesses: tuple[str, ...]
    logic: TargetLogic = "AND"


@dataclass(frozen=True, slots=True)
class SelectSpec:
    pool: PoolName = "hard_pool"
    membership_threshold: float = 0.70
    difficulty: Difficulty = "high"


@dataclass(frozen=True, slots=True)
class StrategySpec:
    mechanism: str
    intensity: float = 0.50
    variants_per_sample: int = 1


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    preserve_answer: bool = True
    preserve_domain: bool = True
    max_new_requirements: int = 2


@dataclass(frozen=True, slots=True)
class ValidateSpec:
    semantic_validity: bool = True
    target_presence: bool = True


@dataclass(frozen=True, slots=True)
class DataEvolutionProgram:
    """The sole evolvable object. Runtime state and evaluator code stay outside it."""

    id: str
    target: TargetSpec
    select: SelectSpec
    strategy: StrategySpec
    constraint: ConstraintSpec = ConstraintSpec()
    validate: ValidateSpec = ValidateSpec()
    generation: int = 0
    parent_id: str | None = None
    origin: str = "seed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "DataEvolutionProgram":
        def section(name: str) -> Mapping[str, Any]:
            value = row.get(name, row.get(name.upper(), {}))
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be an object")
            return value

        target, select, strategy = section("target"), section("select"), section("strategy")
        constraint, validate = section("constraint"), section("validate")
        return cls(
            id=str(row.get("id", "")),
            target=TargetSpec(tuple(target.get("weaknesses", ())), str(target.get("logic", "AND")).upper()),  # type: ignore[arg-type]
            select=SelectSpec(
                str(select.get("pool", "hard_pool")),  # type: ignore[arg-type]
                float(select.get("membership_threshold", 0.70)),
                str(select.get("difficulty", "high")),  # type: ignore[arg-type]
            ),
            strategy=StrategySpec(
                str(strategy.get("mechanism", "")),
                float(strategy.get("intensity", 0.50)),
                int(strategy.get("variants_per_sample", 1)),
            ),
            constraint=ConstraintSpec(
                require_json_bool(constraint.get("preserve_answer"), "constraint.preserve_answer"),
                require_json_bool(constraint.get("preserve_domain"), "constraint.preserve_domain"),
                int(constraint.get("max_new_requirements", 2)),
            ),
            validate=ValidateSpec(
                require_json_bool(validate.get("semantic_validity"), "validate.semantic_validity"),
                require_json_bool(validate.get("target_presence"), "validate.target_presence"),
            ),
            generation=int(row.get("generation", 0)),
            parent_id=str(row["parent_id"]) if row.get("parent_id") is not None else None,
            origin=str(row.get("origin", "seed")),
        )


@dataclass(frozen=True, slots=True)
class GeneratedSample:
    sample_id: str
    input: str
    reference_answer: str
    source_sample_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    program_id: str
    passed: bool
    stage: str
    fitness: float
    metrics: Mapping[str, float]
    reasons: tuple[str, ...] = ()
    samples: tuple[GeneratedSample, ...] = ()


@dataclass(frozen=True, slots=True)
class EvolutionEvent:
    generation: int
    island_id: int
    program_id: str
    parent_id: str | None
    accepted: bool
    stage: str
    fitness: float
    descriptor: tuple[int, int]
    reasons: tuple[str, ...] = ()


def sample_ids(cards: Sequence[WeaknessCard]) -> frozenset[str]:
    return frozenset(sample for card in cards for sample in card.positive_samples)
