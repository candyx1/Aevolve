from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

from .v1_contracts import require_json_bool


PrimitiveName = Literal[
    "REPHRASE",
    "ADD_CONSTRAINT",
    "DEEPEN_REASONING",
    "COMPLICATE_INPUT",
    "BACKWARD_REASON",
    "REGENERATE",
]
ControlName = Literal["NO_EDIT", "FREEFORM_EVOLVE"]
TargetLogic = Literal["SINGLE", "AND"]
SelectorStrategy = Literal["high_membership", "boundary", "random_within_weakness"]


PRIMITIVE_MODES: dict[str, frozenset[str]] = {
    "REPHRASE": frozenset({"lexical", "symbolic", "structural"}),
    "ADD_CONSTRAINT": frozenset({"range", "relation", "boundary", "integrality", "auxiliary"}),
    "DEEPEN_REASONING": frozenset({"hide_intermediate", "add_dependency", "multi_step", "remove_shortcut"}),
    "COMPLICATE_INPUT": frozenset({"reorder", "distribute_information", "multi_entity", "contextualize", "add_relevant_context"}),
    "BACKWARD_REASON": frozenset({"inverse", "missing_condition", "recover_parameter", "verify_candidate"}),
    "REGENERATE": frozenset({
        "bridge", "compose_serial", "compose_joint", "invert", "reframe", "novel_instance",
        # Read compatibility for pre-Gradient×KBU traces. New seeds/prompts never emit these.
        "weakness_only", "weakness_plus_example", "weakness_plus_multiple_examples",
    }),
}
PRIMITIVE_OPERATORS = tuple(PRIMITIVE_MODES)
CONTROL_OPERATORS = frozenset({"NO_EDIT", "FREEFORM_EVOLVE"})
SELECTOR_STRATEGIES = frozenset({"high_membership", "boundary", "random_within_weakness"})


@dataclass(frozen=True, slots=True)
class V1Target:
    weakness_ids: tuple[str, ...]
    logic: TargetLogic


@dataclass(frozen=True, slots=True)
class V1Select:
    pool: str = "hard_pool"
    strategy: SelectorStrategy = "high_membership"
    membership_threshold: float = 0.70
    sample_count: int = 32


@dataclass(frozen=True, slots=True)
class V1Operator:
    op: str
    mode: str
    strength: int
    novelty: str | None = None


@dataclass(frozen=True, slots=True)
class V1Edit:
    depth: int
    operators: tuple[V1Operator, ...]


@dataclass(frozen=True, slots=True)
class V1Generate:
    variants_per_sample: int = 2
    temperature: float = 0.70
    max_output_tokens: int = 2048


@dataclass(frozen=True, slots=True)
class V1Constraint:
    preserve_answer: bool = True
    preserve_core_task: bool = True
    preserve_domain: bool = True
    max_new_requirements: int = 2


@dataclass(frozen=True, slots=True)
class V1Validate:
    semantic_validity: bool = True
    answer_consistency: bool = True
    target_presence: bool = True
    reference_model_check: bool = True


@dataclass(frozen=True, slots=True)
class WeaknessEditProgram:
    """V1 evolutionary object: weakness target mapped to ordered edit primitives."""

    program_id: str
    version: int
    target: V1Target
    select: V1Select
    edit: V1Edit
    generate: V1Generate
    constraint: V1Constraint
    validate: V1Validate
    parent_program_id: str | None = None
    origin: str = "seed"

    @property
    def is_regenerate(self) -> bool:
        return any(operator.op == "REGENERATE" for operator in self.edit.operators)

    @property
    def is_control(self) -> bool:
        return any(operator.op in CONTROL_OPERATORS for operator in self.edit.operators)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        return {
            "program_id": row["program_id"],
            "version": row["version"],
            "parent_program_id": row["parent_program_id"],
            "origin": row["origin"],
            "TARGET": row["target"],
            "SELECT": row["select"],
            "EDIT": row["edit"],
            "GENERATE": row["generate"],
            "CONSTRAINT": row["constraint"],
            "VALIDATE": row["validate"],
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "WeaknessEditProgram":
        target = _section(row, "TARGET")
        select = _section(row, "SELECT")
        edit = _section(row, "EDIT")
        generate = _section(row, "GENERATE")
        constraint = _section(row, "CONSTRAINT")
        validate = _section(row, "VALIDATE")
        operators = tuple(
            V1Operator(
                op=str(operator.get("op", "")),
                mode=str(operator.get("mode", "")),
                strength=int(operator.get("strength", 0)),
                novelty=(str(operator["novelty"]) if operator.get("novelty") is not None else None),
            )
            for operator in edit.get("operators", ())
        )
        return cls(
            program_id=str(row.get("program_id", "")),
            version=int(row.get("version", 1)),
            parent_program_id=(str(row["parent_program_id"]) if row.get("parent_program_id") else None),
            origin=str(row.get("origin", "seed")),
            target=V1Target(
                tuple(map(str, target.get("weakness_ids", ()))),
                str(target.get("logic", "SINGLE")).upper(),  # type: ignore[arg-type]
            ),
            select=V1Select(
                pool=str(select.get("pool", "hard_pool")),
                strategy=str(select.get("strategy", "high_membership")),  # type: ignore[arg-type]
                membership_threshold=float(select.get("membership_threshold", 0.70)),
                sample_count=int(select.get("sample_count", 32)),
            ),
            edit=V1Edit(int(edit.get("depth", len(operators))), operators),
            generate=V1Generate(
                int(generate.get("variants_per_sample", 2)),
                float(generate.get("temperature", 0.70)),
                int(generate.get("max_output_tokens", 2048)),
            ),
            constraint=V1Constraint(
                require_json_bool(constraint.get("preserve_answer"), "CONSTRAINT.preserve_answer"),
                require_json_bool(constraint.get("preserve_core_task"), "CONSTRAINT.preserve_core_task"),
                require_json_bool(constraint.get("preserve_domain"), "CONSTRAINT.preserve_domain"),
                int(constraint.get("max_new_requirements", 2)),
            ),
            validate=V1Validate(
                require_json_bool(validate.get("semantic_validity"), "VALIDATE.semantic_validity"),
                require_json_bool(validate.get("answer_consistency"), "VALIDATE.answer_consistency"),
                require_json_bool(validate.get("target_presence"), "VALIDATE.target_presence"),
                require_json_bool(validate.get("reference_model_check"), "VALIDATE.reference_model_check"),
            ),
        )


@dataclass(frozen=True, slots=True)
class V1Validation:
    valid: bool
    violations: tuple[str, ...]


def validate_v1_program(
    program: WeaknessEditProgram,
    weakness_ids: set[str] | frozenset[str],
    *,
    allow_controls: bool = False,
    regenerate_only: bool = False,
    joint_only: bool = False,
) -> V1Validation:
    errors: list[str] = []
    if not program.program_id.strip():
        errors.append("empty_program_id")
    if program.version < 1:
        errors.append("invalid_version")
    targets = program.target.weakness_ids
    if not 1 <= len(targets) <= 2:
        errors.append("weakness_count_must_be_1_or_2")
    if len(targets) != len(set(targets)):
        errors.append("duplicate_weakness")
    unknown = sorted(set(targets) - set(weakness_ids))
    if unknown:
        errors.append("unknown_weakness:" + ",".join(unknown))
    expected_logic = "SINGLE" if len(targets) == 1 else "AND"
    if program.target.logic != expected_logic:
        errors.append(f"target_logic_must_be_{expected_logic}")
    if joint_only and (program.target.logic != "AND" or len(targets) != 2):
        errors.append("joint_target_required_single_forbidden")
    if program.select.pool != "hard_pool":
        errors.append("select_pool_is_immutable_hard_pool")
    if program.select.strategy not in SELECTOR_STRATEGIES:
        errors.append("invalid_selector_strategy")
    if not 0.0 <= program.select.membership_threshold <= 1.0:
        errors.append("membership_threshold_out_of_range")
    if not 1 <= program.select.sample_count <= 128:
        errors.append("sample_count_out_of_range")
    if program.edit.depth != len(program.edit.operators):
        errors.append("edit_depth_mismatch")
    if not 1 <= program.edit.depth <= 2:
        errors.append("edit_depth_must_be_1_or_2")
    names = [operator.op for operator in program.edit.operators]
    if regenerate_only and names != ["REGENERATE"]:
        errors.append("regenerate_only_experiment")
    if len(names) == 2 and names[0] == names[1]:
        errors.append("repeated_operator_forbidden")
    if "REGENERATE" in names and len(names) != 1:
        errors.append("regenerate_requires_depth_1")
    controls = [name for name in names if name in CONTROL_OPERATORS]
    if controls and not allow_controls:
        errors.append("control_operator_forbidden_in_population")
    if controls and len(names) != 1:
        errors.append("control_operator_requires_depth_1")
    for operator in program.edit.operators:
        if operator.op in PRIMITIVE_MODES:
            if operator.mode not in PRIMITIVE_MODES[operator.op]:
                errors.append(f"invalid_mode:{operator.op}:{operator.mode}")
            if operator.op == "REGENERATE":
                if operator.novelty not in {"low", "medium", "high"}:
                    errors.append("regenerate_requires_valid_novelty")
            elif operator.novelty is not None:
                errors.append("novelty_only_allowed_for_regenerate")
        elif operator.op in CONTROL_OPERATORS:
            if operator.mode != "control" or operator.strength != 0:
                errors.append("invalid_control_parameters")
        else:
            errors.append(f"unknown_operator:{operator.op}")
        if operator.op not in CONTROL_OPERATORS and not 1 <= operator.strength <= 3:
            errors.append(f"strength_out_of_range:{operator.op}")
    if not 1 <= program.generate.variants_per_sample <= 4:
        errors.append("variants_per_sample_out_of_range")
    regenerate = "REGENERATE" in names
    expected_temperature = 0.80 if regenerate else 0.70
    if abs(program.generate.temperature - expected_temperature) > 1e-9:
        errors.append("generation_temperature_is_immutable_for_branch")
    if program.generate.max_output_tokens != 2048:
        errors.append("max_output_tokens_is_immutable")
    if not program.constraint.preserve_core_task or not program.constraint.preserve_domain:
        errors.append("core_task_and_domain_must_be_preserved")
    if program.constraint.max_new_requirements != 2:
        errors.append("max_new_requirements_is_immutable")
    if regenerate:
        if program.constraint.preserve_answer:
            errors.append("regenerate_must_not_preserve_original_answer")
        if program.validate.answer_consistency:
            errors.append("regenerate_uses_synthesis_answer_validation")
    else:
        if not program.constraint.preserve_answer:
            errors.append("transformation_must_preserve_answer")
        if not program.validate.answer_consistency:
            errors.append("transformation_requires_answer_consistency")
    if not all(
        (
            program.validate.semantic_validity,
            program.validate.target_presence,
            program.validate.reference_model_check,
        )
    ):
        errors.append("validation_pipeline_is_immutable")
    return V1Validation(not errors, tuple(errors))


def mutation_factors(
    parent: WeaknessEditProgram, child: WeaknessEditProgram
) -> tuple[str, ...]:
    factors: list[str] = []
    if parent.target != child.target:
        factors.append("target")
    if parent.select.strategy != child.select.strategy:
        factors.append("selector_strategy")
    if parent.select.membership_threshold != child.select.membership_threshold:
        factors.append("selector_threshold")
    if parent.generate.variants_per_sample != child.generate.variants_per_sample:
        factors.append("variants_per_sample")
    left, right = parent.edit.operators, child.edit.operators
    if len(left) != len(right):
        factors.append("operator_addition" if len(right) > len(left) else "operator_deletion")
    elif len(left) == 2 and right == tuple(reversed(left)):
        factors.append("operator_order_swap")
    else:
        changed_indices = [index for index, pair in enumerate(zip(left, right)) if pair[0] != pair[1]]
        if len(changed_indices) > 1:
            factors.extend(f"operator_{index}_change" for index in changed_indices)
        elif changed_indices:
            index = changed_indices[0]
            before, after = left[index], right[index]
            if before.op != after.op:
                factors.append(f"operator_{index}_replacement")
            else:
                if before.mode != after.mode:
                    factors.append(f"operator_{index}_mode")
                if before.strength != after.strength:
                    factors.append(f"operator_{index}_strength")
                if before.novelty != after.novelty:
                    factors.append(f"operator_{index}_novelty")
    return tuple(factors)


def validate_v1_lineage(
    parent: WeaknessEditProgram,
    child: WeaknessEditProgram,
) -> tuple[str, ...]:
    if child.parent_program_id != parent.program_id:
        raise ValueError("child parent_program_id does not match parent")
    if child.version != parent.version + 1:
        raise ValueError("child version must increment by one")
    if child.select != parent.select:
        raise ValueError("SELECT is immutable under the fixed evaluation pool")
    # Temperature/answer validation may change only as a derived consequence of
    # entering or leaving the special REGENERATE branch.
    if child.is_regenerate == parent.is_regenerate:
        if child.generate.temperature != parent.generate.temperature:
            raise ValueError("temperature is immutable")
        if child.constraint != parent.constraint or child.validate != parent.validate:
            raise ValueError("constraint and validation blocks are immutable")
    if child.generate.max_output_tokens != parent.generate.max_output_tokens:
        raise ValueError("max_output_tokens is immutable")
    factors = mutation_factors(parent, child)
    if len(factors) != 1:
        raise ValueError(f"exactly one mutation factor is required; got {factors}")
    return factors


def canonical_v1_json(program: WeaknessEditProgram) -> str:
    row = program.to_dict()
    for key in ("program_id", "version", "parent_program_id", "origin"):
        row.pop(key, None)
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def v1_fingerprint(program: WeaknessEditProgram) -> str:
    return hashlib.sha256(canonical_v1_json(program).encode("utf-8")).hexdigest()


def branch_defaults(regenerate: bool) -> tuple[V1Generate, V1Constraint, V1Validate]:
    if regenerate:
        return (
            V1Generate(variants_per_sample=3, temperature=0.80, max_output_tokens=2048),
            V1Constraint(False, True, True, 2),
            V1Validate(True, False, True, True),
        )
    return (
        V1Generate(variants_per_sample=2, temperature=0.70, max_output_tokens=2048),
        V1Constraint(True, True, True, 2),
        V1Validate(True, True, True, True),
    )


def _section(row: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = row.get(name, row.get(name.lower(), {}))
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value
