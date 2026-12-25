from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import (
    ConstraintSpec,
    DataEvolutionProgram,
    JointWeaknessCard,
    SelectSpec,
    StrategySpec,
    TargetSpec,
    ValidateSpec,
    WeaknessCard,
)


@dataclass(frozen=True, slots=True)
class SeedCompilerConfig:
    include_identity: bool = True
    include_generic_hardness: bool = True
    max_single_seeds: int | None = None
    max_joint_seeds: int | None = None


class SeedCompiler:
    def __init__(self, config: SeedCompilerConfig = SeedCompilerConfig()) -> None:
        self.config = config

    def compile(
        self,
        single_cards: Iterable[WeaknessCard],
        joint_cards: Iterable[JointWeaknessCard] = (),
    ) -> list[DataEvolutionProgram]:
        singles = sorted(single_cards, key=lambda card: (card.confidence, card.error_rate, card.support), reverse=True)
        joints = sorted(joint_cards, key=lambda card: (card.confidence, card.synergy, card.support), reverse=True)
        if self.config.max_single_seeds is not None:
            singles = singles[: self.config.max_single_seeds]
        if self.config.max_joint_seeds is not None:
            joints = joints[: self.config.max_joint_seeds]
        programs = [self._single(card) for card in singles]
        programs.extend(self._joint(card) for card in joints)
        known_ids = tuple(card.id for card in singles)
        if self.config.include_identity:
            programs.append(self._baseline("baseline_identity", known_ids[:1], "Preserve the sample without adding difficulty.", 0.0))
        if self.config.include_generic_hardness:
            programs.append(self._baseline("baseline_generic_hardness", known_ids[:1], "Increase reasoning depth while preserving the task and unique answer.", 0.45))
        return programs

    @staticmethod
    def _single(card: WeaknessCard) -> DataEvolutionProgram:
        return _program(
            f"seed_{card.id}",
            (card.id,),
            "AND",
            f"Preserve the original solution while making successful reasoning require: {card.description}",
            0.50,
            "evaltree_single",
        )

    @staticmethod
    def _joint(card: JointWeaknessCard) -> DataEvolutionProgram:
        return _program(
            f"seed_{card.id}",
            card.components,
            "AND",
            f"Preserve the original solution while requiring the target capabilities jointly: {card.description}",
            0.65,
            "interaction_joint",
        )

    @staticmethod
    def _baseline(program_id: str, weaknesses: tuple[str, ...], mechanism: str, intensity: float) -> DataEvolutionProgram:
        return _program(program_id, weaknesses, "OR", mechanism, intensity, "baseline")


def _program(
    program_id: str,
    weaknesses: tuple[str, ...],
    logic: str,
    mechanism: str,
    intensity: float,
    origin: str,
) -> DataEvolutionProgram:
    return DataEvolutionProgram(
        id=program_id,
        target=TargetSpec(weaknesses, logic),  # type: ignore[arg-type]
        select=SelectSpec(),
        strategy=StrategySpec(mechanism, intensity, 2),
        constraint=ConstraintSpec(),
        validate=ValidateSpec(),
        origin=origin,
    )
