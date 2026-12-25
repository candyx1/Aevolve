from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from .models import BehaviorObservation, JointWeaknessCard, WeaknessCard


@dataclass(frozen=True, slots=True)
class InteractionConfig:
    min_support: int = 8
    min_synergy: float = 0.10
    min_confidence: float = 0.50
    require_heldout: bool = True


class InteractionMiner:
    """Discovers pairwise weaknesses outside the EvalTree hierarchy."""

    def __init__(self, config: InteractionConfig = InteractionConfig()) -> None:
        self.config = config

    def mine(
        self,
        cards: Iterable[WeaknessCard],
        observations: Iterable[BehaviorObservation],
    ) -> list[JointWeaknessCard]:
        card_list = list(cards)
        obs = {row.sample_id: row for row in observations}
        output: list[JointWeaknessCard] = []
        for left, right in combinations(card_list, 2):
            if _related(left, right):
                continue
            joint_ids = sorted(set(left.positive_samples) & set(right.positive_samples))
            available = [sample_id for sample_id in joint_ids if sample_id in obs]
            if len(available) < self.config.min_support:
                continue
            joint_error = _mean(obs[sample_id].error for sample_id in available)
            synergy = joint_error - max(left.error_rate, right.error_rate)
            heldout = [sample_id for sample_id in available if obs[sample_id].split not in {"train", "training"}]
            heldout_synergy = None
            if heldout:
                heldout_synergy = _mean(obs[sample_id].error for sample_id in heldout) - max(
                    left.error_rate, right.error_rate
                )
            if synergy <= self.config.min_synergy:
                continue
            if self.config.require_heldout and (not heldout or float(heldout_synergy) <= 0.0):
                continue
            confidence = _interaction_confidence(len(available), synergy, heldout_synergy)
            if confidence < self.config.min_confidence:
                continue
            components = tuple(sorted((left.id, right.id)))
            output.append(
                JointWeaknessCard(
                    id="_AND_".join(components),
                    description=f"Interaction between {left.description} and {right.description}",
                    positive_samples=tuple(available),
                    control_samples=tuple(sorted(set(left.control_samples) | set(right.control_samples))),
                    support=len(available),
                    error_rate=joint_error,
                    confidence=confidence,
                    parent_context=components,
                    evidence={
                        "component_error_rates": {left.id: left.error_rate, right.id: right.error_rate},
                        "heldout_support": len(heldout),
                        "heldout_synergy": heldout_synergy,
                    },
                    components=components,
                    joint_error=joint_error,
                    synergy=synergy,
                )
            )
        return sorted(output, key=lambda row: (row.synergy, row.support), reverse=True)


def _related(left: WeaknessCard, right: WeaknessCard) -> bool:
    return left.id in right.parent_context or right.id in left.parent_context


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def _interaction_confidence(support: int, synergy: float, heldout_synergy: float | None) -> float:
    support_term = 1.0 - math.exp(-support / 12.0)
    effect_term = min(1.0, max(0.0, synergy) / 0.30)
    stability = 0.5 if heldout_synergy is None else min(1.0, max(0.0, heldout_synergy) / max(synergy, 1e-9))
    return max(0.0, min(1.0, 0.35 * support_term + 0.40 * effect_term + 0.25 * stability))
