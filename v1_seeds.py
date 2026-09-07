from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import JointWeaknessCard, WeaknessCard
from .v1_schema import (
    V1Edit,
    V1Operator,
    V1Select,
    V1Target,
    WeaknessEditProgram,
    branch_defaults,
)


@dataclass(frozen=True, slots=True)
class V1SeedConfig:
    operators_per_weakness: tuple[str, ...] = ("REGENERATE",)
    max_atomic_cards: int | None = None
    max_joint_cards: int | None = None


class V1SeedCompiler:
    """Compile behavior-derived weaknesses into a sparse primitive seed population."""

    def __init__(self, config: V1SeedConfig = V1SeedConfig()) -> None:
        self.config = config

    def compile(
        self,
        atomic_cards: Iterable[WeaknessCard],
        joint_cards: Iterable[JointWeaknessCard] = (),
    ) -> list[WeaknessEditProgram]:
        atomic = sorted(
            atomic_cards,
            key=lambda card: (card.confidence, card.error_rate, card.support),
            reverse=True,
        )
        joint = sorted(
            joint_cards,
            key=lambda card: (card.confidence, card.synergy, card.support),
            reverse=True,
        )
        if self.config.max_atomic_cards is not None:
            atomic = atomic[: self.config.max_atomic_cards]
        if self.config.max_joint_cards is not None:
            joint = joint[: self.config.max_joint_cards]
        output: list[WeaknessEditProgram] = []
        for card in atomic:
            for operator in self.config.operators_per_weakness:
                output.append(self._seed((card.id,), "SINGLE", operator, "evaltree_atomic"))
        for card in joint:
            for operator in self.config.operators_per_weakness:
                output.append(self._seed(card.components, "AND", operator, "evaltree_crossover"))
        return output

    @staticmethod
    def controls(target_id: str) -> tuple[WeaknessEditProgram, WeaknessEditProgram]:
        programs = []
        for name in ("NO_EDIT", "FREEFORM_EVOLVE"):
            generate, constraint, validate = branch_defaults(False)
            programs.append(
                WeaknessEditProgram(
                    program_id=f"control_{target_id}_{name.lower()}",
                    version=1,
                    target=V1Target((target_id,), "SINGLE"),
                    select=V1Select(sample_count=32),
                    edit=V1Edit(1, (V1Operator(name, "control", 0),)),
                    generate=generate,
                    constraint=constraint,
                    validate=validate,
                    origin="baseline_control",
                )
            )
        return programs[0], programs[1]

    @staticmethod
    def _seed(
        target_ids: tuple[str, ...],
        logic: str,
        operator_name: str,
        origin: str,
    ) -> WeaknessEditProgram:
        operator = _default_operator(operator_name)
        regenerate = operator.op == "REGENERATE"
        generate, constraint, validate = branch_defaults(regenerate)
        target_slug = "_AND_".join(target_ids)
        return WeaknessEditProgram(
            program_id=f"seed_{target_slug}_{operator.op.lower()}",
            version=1,
            target=V1Target(target_ids, logic),  # type: ignore[arg-type]
            select=V1Select(sample_count=16 if regenerate else 32),
            edit=V1Edit(1, (operator,)),
            generate=generate,
            constraint=constraint,
            validate=validate,
            origin=origin,
        )


def _default_operator(name: str) -> V1Operator:
    defaults = {
        "REPHRASE": V1Operator("REPHRASE", "structural", 2),
        "ADD_CONSTRAINT": V1Operator("ADD_CONSTRAINT", "auxiliary", 1),
        "DEEPEN_REASONING": V1Operator("DEEPEN_REASONING", "add_dependency", 2),
        "COMPLICATE_INPUT": V1Operator("COMPLICATE_INPUT", "distribute_information", 2),
        "BACKWARD_REASON": V1Operator("BACKWARD_REASON", "recover_parameter", 2),
        "REGENERATE": V1Operator("REGENERATE", "bridge", 2, "medium"),
    }
    if name not in defaults:
        raise ValueError(f"unsupported V1 seed operator: {name}")
    return defaults[name]
