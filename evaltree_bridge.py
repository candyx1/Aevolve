from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .models import JointWeaknessCard, WeaknessCard


@dataclass(frozen=True, slots=True)
class EvalTreeArtifacts:
    basis_path: Path
    membership_path: Path
    results_path: Path
    crossover_path: Path | None = None


@dataclass(frozen=True, slots=True)
class EvalTreeImportResult:
    atomic_cards: tuple[WeaknessCard, ...]
    joint_cards: tuple[JointWeaknessCard, ...]
    crossover_report: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "atomic_cards": [card.to_dict() for card in self.atomic_cards],
            "joint_cards": [card.to_dict() for card in self.joint_cards],
            "crossover_report": dict(self.crossover_report),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "EvalTreeImportResult":
        return cls(
            atomic_cards=tuple(
                WeaknessCard.from_dict(card) for card in row.get("atomic_cards", ())
            ),
            joint_cards=tuple(
                JointWeaknessCard.from_dict(card) for card in row.get("joint_cards", ())
            ),
            crossover_report=dict(row.get("crossover_report", {})),
        )


class EvalTreeBridge:
    """Boundary that calls the vendored EvalTree Stage 4.5 implementation."""

    def __init__(self, evaltree_root: str | Path) -> None:
        self.evaltree_root = _resolve_evaltree_root(evaltree_root)
        if not (self.evaltree_root / "EvalTree" / "Crossover" / "discover.py").exists():
            raise FileNotFoundError(f"EvalTree crossover source not found: {self.evaltree_root}")

    def load(
        self,
        artifacts: EvalTreeArtifacts,
        *,
        use_fixed_crossover: bool = True,
        min_support: int = 15,
        accuracy_threshold: float = 0.50,
        min_interaction_gain: float = 0.20,
        alpha: float = 0.05,
        atomic_only_weak: bool = False,
    ) -> EvalTreeImportResult:
        modules = self._modules()
        basis = _read(artifacts.basis_path)
        membership = _read(artifacts.membership_path)
        results = modules["common"].load_results(artifacts.results_path)
        if use_fixed_crossover:
            if artifacts.crossover_path is None:
                raise ValueError("fixed crossover mode requires crossover_path")
            crossover = _read(artifacts.crossover_path)
        else:
            crossover = modules["discover"].discover(
                basis,
                membership,
                results,
                min_support,
                accuracy_threshold,
                min_interaction_gain,
                alpha,
            )
        atomic = self._atomic_cards(
            basis,
            membership,
            results,
            modules["discover"].membership_sets,
            modules["common"].group_stats,
            accuracy_threshold,
            alpha,
            atomic_only_weak,
        )
        joint = self._joint_cards(crossover)
        return EvalTreeImportResult(tuple(atomic), tuple(joint), crossover)

    def write_crossover_report(self, path: str | Path, report: Mapping[str, Any]) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return output

    def _modules(self) -> dict[str, Any]:
        root = str(self.evaltree_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        return {
            "common": importlib.import_module("EvalTree.Crossover.common"),
            "discover": importlib.import_module("EvalTree.Crossover.discover"),
        }

    @staticmethod
    def _atomic_cards(
        basis: Mapping[str, Any],
        membership: Mapping[str, Any],
        results: Mapping[str, int],
        membership_sets: Any,
        group_stats: Any,
        threshold: float,
        alpha: float,
        only_weak: bool,
    ) -> list[WeaknessCard]:
        sets = membership_sets(membership)
        cards: list[WeaknessCard] = []
        for row in basis["capabilities"]:
            identifier = str(row["capability_id"])
            stats = group_stats(sets[identifier], results, alpha)
            error_rate = float(stats["failure_rate"] or 0.0)
            ci = stats.get("confidence_interval")
            is_weak = bool(ci and ci[1] < threshold)
            if only_weak and not is_weak:
                continue
            positives = tuple(map(str, stats["sample_ids"]))
            controls = tuple(sorted(set(results) - set(positives)))
            cards.append(
                WeaknessCard(
                    id=identifier,
                    description=str(row.get("description", identifier)),
                    positive_samples=positives,
                    control_samples=controls,
                    support=int(stats["n"]),
                    error_rate=error_rate,
                    confidence=_confidence(ci, error_rate),
                    parent_context=(str(row.get("tree_node_id", "")),),
                    evidence={
                        "source": "EvalTree.Stage4.5.semantic_membership",
                        "accuracy": stats["accuracy"],
                        "confidence_interval": ci,
                        "is_atomic_weakness": is_weak,
                    },
                )
            )
        return cards

    @staticmethod
    def _joint_cards(crossover: Mapping[str, Any]) -> list[JointWeaknessCard]:
        cards: list[JointWeaknessCard] = []
        for row in crossover.get("interaction_weaknesses", []):
            intersection = row.get("intersection", row)
            components = tuple(map(str, row["components"]))
            error_rate = float(intersection.get("failure_rate", 0.0) or 0.0)
            gain = float(row.get("interaction_gain", 0.0) or 0.0)
            ci = intersection.get("confidence_interval")
            cards.append(
                JointWeaknessCard(
                    id=str(row.get("pair_id", row.get("weakness_id", "+".join(components)))),
                    description=str(row.get("description", " + ".join(components))),
                    positive_samples=tuple(map(str, intersection.get("sample_ids", ()))),
                    support=int(intersection.get("n", intersection.get("support", 0))),
                    error_rate=error_rate,
                    confidence=_confidence(ci, error_rate, gain),
                    parent_context=components,
                    evidence={
                        "source": "EvalTree.Stage4.5.Crossover.discover",
                        "confidence_interval": ci,
                        "passes": row.get("passes", {}),
                        "baseline_failure_rate": row.get("baseline_failure_rate"),
                    },
                    components=components,
                    joint_error=error_rate,
                    synergy=gain,
                )
            )
        return cards


def synthetic400_artifacts(evaltree_root: str | Path) -> EvalTreeArtifacts:
    root = _resolve_evaltree_root(evaltree_root)
    dataset = root / "Datasets" / "SyntheticMath400"
    scenario = dataset / "eval_results" / "math400_synthetic_4pairs_strong" / "interaction"
    return EvalTreeArtifacts(
        # These are the exact sparse interaction artifacts used by the documented
        # Stage 4.5 discover command, not the broader 12-capability atomic basis.
        basis_path=dataset / "ground_truth" / "interaction_basis.json",
        membership_path=dataset / "ground_truth" / "membership_interaction.json",
        results_path=scenario / "results.json",
        crossover_path=scenario / "crossover.json",
    )


def _resolve_evaltree_root(path: str | Path) -> Path:
    """Accept the EvalTree root directly, with legacy AI4AI-root compatibility."""
    root = Path(path).expanduser().resolve()
    if (root / "EvalTree" / "Crossover" / "discover.py").is_file():
        return root
    legacy = root / "src_module" / "EvalTree"
    if (legacy / "EvalTree" / "Crossover" / "discover.py").is_file():
        return legacy
    return root


def _confidence(
    confidence_interval: list[float] | tuple[float, float] | None,
    error_rate: float,
    gain: float = 0.0,
) -> float:
    if not confidence_interval:
        return max(0.0, min(1.0, error_rate + gain))
    width = max(0.0, float(confidence_interval[1]) - float(confidence_interval[0]))
    return max(0.0, min(1.0, 0.5 * (1.0 - width) + 0.3 * error_rate + 0.2 * max(0.0, gain)))


def _read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
