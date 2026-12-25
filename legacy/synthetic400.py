from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

from .models import DataEvolutionProgram, SelectSpec, StrategySpec, TargetSpec


EXPECTED_SHA256 = {
    "results.json": "e864515b043636b1e005bbf214b03ea913f0b701f5d7f5292359b9ed423ba656",
    "crossover.json": "f493bb212e0f6e6647341d7bdb0a1391b960173dc68bc546e7fdee40b612eb27",
    "metrics.json": "4072f7bcb9ebae0075799fc912c88167272bc89d0f49212df046ba19ac6e7f33",
}


@dataclass(frozen=True, slots=True)
class FixedInteraction:
    pair_id: str
    components: tuple[str, str]
    left_only: frozenset[str]
    right_only: frozenset[str]
    intersection: frozenset[str]
    interaction_gain: float
    baseline_failure_rate: float
    description: str

    @property
    def left(self) -> frozenset[str]:
        return self.left_only | self.intersection

    @property
    def right(self) -> frozenset[str]:
        return self.right_only | self.intersection


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    atomic_repair: float = 0.35
    interaction_discount: float = 0.50
    joint_repair_base: float = 0.30
    joint_gain_weight: float = 0.55
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("atomic_repair", "interaction_discount", "joint_repair_base", "joint_gain_weight"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class FixedSynthetic400:
    source_dir: Path
    correctness: tuple[int, ...]
    interactions: tuple[FixedInteraction, ...]
    upstream_metrics: Mapping[str, Any]
    input_hashes: Mapping[str, str]

    @classmethod
    def load(cls, source_dir: str | Path, *, verify_hashes: bool = True) -> "FixedSynthetic400":
        root = Path(source_dir).resolve()
        hashes = {name: _sha256(root / name) for name in EXPECTED_SHA256}
        if verify_hashes:
            drift = {
                name: {"expected": EXPECTED_SHA256[name], "actual": actual}
                for name, actual in hashes.items()
                if actual != EXPECTED_SHA256[name]
            }
            if drift:
                raise ValueError("fixed SyntheticMath400 inputs changed: " + json.dumps(drift, sort_keys=True))
        correctness = tuple(int(value) for value in _read_json(root / "results.json"))
        if len(correctness) != 400 or any(value not in {0, 1} for value in correctness):
            raise ValueError("results.json must contain exactly 400 binary correctness values")
        crossover = _read_json(root / "crossover.json")
        rows = crossover.get("interaction_weaknesses", [])
        interactions = tuple(_interaction(row) for row in rows)
        if not interactions or len(interactions) != int(crossover.get("selected_count", -1)):
            raise ValueError("crossover.json selected interactions are incomplete")
        if any(not row.intersection for row in interactions):
            raise ValueError("every fixed crossover must have intersection samples")
        return cls(root, correctness, interactions, _read_json(root / "metrics.json"), hashes)


def run_experiment1(
    fixed: FixedSynthetic400,
    output_dir: str | Path,
    config: SimulationConfig = SimulationConfig(),
) -> dict[str, Any]:
    """Compare fixed Random/EvalTree/EvalTree+Joint seeds and A/B/A+B controls."""

    output = Path(output_dir).resolve()
    if output == fixed.source_dir or output.is_relative_to(fixed.source_dir):
        raise ValueError("experiment output must not modify the fixed SyntheticMath400 source directory")
    output.mkdir(parents=True, exist_ok=True)
    baseline = tuple(float(value) for value in fixed.correctness)
    interaction_union = frozenset().union(*(row.intersection for row in fixed.interactions))
    component_union = frozenset().union(*(row.left | row.right for row in fixed.interactions))
    failed_interactions = frozenset(
        sample_id for sample_id in interaction_union if baseline[int(sample_id)] == 0.0
    )
    random_target = _random_target(len(component_union), len(baseline), config.seed)

    conditions: dict[str, tuple[float, ...]] = {
        "baseline_fixed": baseline,
        "random_init": _apply_repair(baseline, {sample_id: config.atomic_repair for sample_id in random_target}),
        "evaltree_single_init": _apply_repair(
            baseline,
            _single_probabilities(fixed.interactions, config),
        ),
        "evaltree_plus_joint_init": _apply_repair(
            baseline,
            _joint_population_probabilities(fixed.interactions, config),
        ),
    }
    condition_metrics = {
        name: _metrics(scores, baseline, fixed.interactions, interaction_union, failed_interactions)
        for name, scores in conditions.items()
    }
    baseline_metrics = condition_metrics["baseline_fixed"]
    for name, metrics in condition_metrics.items():
        metrics["delta_overall_accuracy"] = metrics["overall_accuracy"] - baseline_metrics["overall_accuracy"]
        metrics["delta_interaction_macro_accuracy"] = (
            metrics["interaction_macro_accuracy"] - baseline_metrics["interaction_macro_accuracy"]
        )

    pair_ablation: dict[str, Any] = {}
    for pair in fixed.interactions:
        variants = {
            "baseline_fixed": baseline,
            "A_only": _apply_repair(baseline, _atomic_pair_probabilities(pair, "left", config)),
            "B_only": _apply_repair(baseline, _atomic_pair_probabilities(pair, "right", config)),
            "A_plus_B_independent": _apply_repair(baseline, _independent_pair_probabilities(pair, config)),
            "A_plus_B_crossover": _apply_repair(baseline, _crossover_pair_probabilities(pair, config)),
        }
        pair_ablation[pair.pair_id] = {
            "components": pair.components,
            "support": len(pair.intersection),
            "fixed_interaction_gain": pair.interaction_gain,
            "variants": {
                name: _pair_metrics(scores, baseline, pair)
                for name, scores in variants.items()
            },
        }

    programs = _programs(fixed.interactions, config)
    summary = {
        "schema_version": 1,
        "experiment": "experiment1_behavior_informed_initialization_simulation",
        "simulation_not_empirical_training": True,
        "fixed_inputs": {
            "source_dir": str(fixed.source_dir),
            "sha256": dict(fixed.input_hashes),
            "sample_count": len(fixed.correctness),
            "selected_crossover_count": len(fixed.interactions),
        },
        "simulation_config": asdict(config),
        "upstream_fixed_recovery": fixed.upstream_metrics.get("interaction_contrast", {}),
        "conditions": condition_metrics,
        "pair_ablation_path": "pair_ablation.json",
        "programs_path": "programs.json",
    }
    _write_json(output / "summary.json", summary)
    _write_json(output / "pair_ablation.json", pair_ablation)
    _write_json(output / "programs.json", [program.to_dict() for program in programs])
    _write_json(
        output / "input_manifest.json",
        {"source_dir": str(fixed.source_dir), "sha256": dict(fixed.input_hashes)},
    )
    _write_csv(output / "metrics.csv", condition_metrics)
    (output / "report.md").write_text(_report(summary, pair_ablation), encoding="utf-8")
    return summary


def evaluate_fixed_program(
    fixed: FixedSynthetic400,
    program: DataEvolutionProgram,
    config: SimulationConfig = SimulationConfig(),
) -> dict[str, float]:
    """Evaluate one evolved DSL program against fixed expected repair behavior."""

    baseline = tuple(float(value) for value in fixed.correctness)
    targets = tuple(program.target.weaknesses)
    target_set = set(targets)
    matching_pairs = [pair for pair in fixed.interactions if set(pair.components) == target_set]
    scale = min(1.5, max(0.25, 0.5 + program.strategy.intensity))
    pool_scale = {
        "hard_pool": 1.0,
        "boundary_pool": 0.90,
        "all": 0.80,
        "control_pool": 0.20,
    }[program.select.pool]
    probabilities: dict[str, float] = {}
    if len(targets) == 2 and matching_pairs and program.target.logic == "AND":
        for pair in matching_pairs:
            probabilities.update(_crossover_pair_probabilities(pair, config))
    elif len(targets) == 2 and matching_pairs:
        for pair in matching_pairs:
            probabilities.update(_independent_pair_probabilities(pair, config))
    else:
        for target in targets:
            for pair in fixed.interactions:
                if target == pair.components[0]:
                    candidate = _atomic_pair_probabilities(pair, "left", config)
                elif target == pair.components[1]:
                    candidate = _atomic_pair_probabilities(pair, "right", config)
                else:
                    continue
                for sample_id, value in candidate.items():
                    probabilities[sample_id] = max(probabilities.get(sample_id, 0.0), value)
    probabilities = {
        sample_id: min(1.0, value * scale * pool_scale)
        for sample_id, value in probabilities.items()
    }
    scores = _apply_repair(baseline, probabilities)
    interaction_union = frozenset().union(*(row.intersection for row in fixed.interactions))
    failed_interactions = frozenset(
        sample_id for sample_id in interaction_union if baseline[int(sample_id)] == 0.0
    )
    metrics = _metrics(scores, baseline, fixed.interactions, interaction_union, failed_interactions)
    baseline_metrics = _metrics(
        baseline, baseline, fixed.interactions, interaction_union, failed_interactions
    )
    overall_gain = float(metrics["overall_accuracy"] - baseline_metrics["overall_accuracy"])
    interaction_gain = float(
        metrics["interaction_macro_accuracy"] - baseline_metrics["interaction_macro_accuracy"]
    )
    repair_rate = float(metrics["interaction_failure_repair_rate"])
    target_support = len(probabilities)
    complexity = min(1.0, len(targets) / 3.0 + len(program.strategy.mechanism.split()) / 360.0)
    combined = (
        0.50 * repair_rate
        + 0.25 * interaction_gain
        + 0.20 * overall_gain
        + 0.05 * min(1.0, target_support / 100.0)
        - 0.05 * complexity
    )
    return {
        "combined_score": combined,
        "overall_accuracy": float(metrics["overall_accuracy"]),
        "overall_accuracy_gain": overall_gain,
        "interaction_macro_accuracy": float(metrics["interaction_macro_accuracy"]),
        "interaction_accuracy_gain": interaction_gain,
        "interaction_failure_repair_rate": repair_rate,
        "control_accuracy": float(metrics["control_accuracy"]),
        "weakness_gap": float(metrics["weakness_gap"]),
        "target_support": float(target_support),
        "weakness_scope": float(len(targets)),
        "intervention_strength": float(program.strategy.intensity),
        "program_complexity": complexity,
    }


def _interaction(row: Mapping[str, Any]) -> FixedInteraction:
    components = tuple(map(str, row["components"]))
    if len(components) != 2:
        raise ValueError("only pairwise fixed crossovers are supported")
    return FixedInteraction(
        pair_id=str(row["pair_id"]),
        components=(components[0], components[1]),
        left_only=frozenset(map(str, row["left_only"]["sample_ids"])),
        right_only=frozenset(map(str, row["right_only"]["sample_ids"])),
        intersection=frozenset(map(str, row["intersection"]["sample_ids"])),
        interaction_gain=float(row["interaction_gain"]),
        baseline_failure_rate=float(row["baseline_failure_rate"]),
        description=str(row.get("description", "")),
    )


def _single_probabilities(
    interactions: Iterable[FixedInteraction], config: SimulationConfig
) -> dict[str, float]:
    probabilities: dict[str, float] = {}
    for pair in interactions:
        for sample_id in pair.left_only | pair.right_only:
            probabilities[sample_id] = max(probabilities.get(sample_id, 0.0), config.atomic_repair)
        independent = 1.0 - (1.0 - config.atomic_repair * config.interaction_discount) ** 2
        for sample_id in pair.intersection:
            probabilities[sample_id] = max(probabilities.get(sample_id, 0.0), independent)
    return probabilities


def _joint_population_probabilities(
    interactions: Iterable[FixedInteraction], config: SimulationConfig
) -> dict[str, float]:
    pairs = tuple(interactions)
    probabilities = _single_probabilities(pairs, config)
    for pair in pairs:
        joint = min(1.0, config.joint_repair_base + config.joint_gain_weight * pair.interaction_gain)
        for sample_id in pair.intersection:
            probabilities[sample_id] = max(probabilities.get(sample_id, 0.0), joint)
    return probabilities


def _atomic_pair_probabilities(
    pair: FixedInteraction, side: str, config: SimulationConfig
) -> dict[str, float]:
    only = pair.left_only if side == "left" else pair.right_only
    return {
        **{sample_id: config.atomic_repair for sample_id in only},
        **{
            sample_id: config.atomic_repair * config.interaction_discount
            for sample_id in pair.intersection
        },
    }


def _independent_pair_probabilities(
    pair: FixedInteraction, config: SimulationConfig
) -> dict[str, float]:
    independent = 1.0 - (1.0 - config.atomic_repair * config.interaction_discount) ** 2
    return {
        **{sample_id: config.atomic_repair for sample_id in pair.left_only | pair.right_only},
        **{sample_id: independent for sample_id in pair.intersection},
    }


def _crossover_pair_probabilities(
    pair: FixedInteraction, config: SimulationConfig
) -> dict[str, float]:
    joint = min(1.0, config.joint_repair_base + config.joint_gain_weight * pair.interaction_gain)
    return {sample_id: joint for sample_id in pair.intersection}


def _apply_repair(baseline: tuple[float, ...], probabilities: Mapping[str, float]) -> tuple[float, ...]:
    output = list(baseline)
    for sample_id, probability in probabilities.items():
        index = int(sample_id)
        if not 0 <= index < len(output):
            raise ValueError(f"sample id outside fixed result range: {sample_id}")
        if output[index] == 0.0:
            output[index] = max(output[index], min(1.0, max(0.0, float(probability))))
    return tuple(output)


def _metrics(
    scores: tuple[float, ...],
    baseline: tuple[float, ...],
    interactions: tuple[FixedInteraction, ...],
    interaction_union: frozenset[str],
    failed_interactions: frozenset[str],
) -> dict[str, Any]:
    pair_accuracies = {pair.pair_id: _average(scores, pair.intersection) for pair in interactions}
    control = frozenset(str(index) for index in range(len(scores))) - interaction_union
    repaired = sum(scores[int(sample_id)] - baseline[int(sample_id)] for sample_id in failed_interactions)
    interaction_macro = mean(pair_accuracies.values())
    control_accuracy = _average(scores, control)
    return {
        "overall_accuracy": mean(scores),
        "interaction_macro_accuracy": interaction_macro,
        "interaction_micro_accuracy": _average(scores, interaction_union),
        "worst_pair_accuracy": min(pair_accuracies.values()),
        "control_accuracy": control_accuracy,
        "weakness_gap": control_accuracy - interaction_macro,
        "interaction_failure_repair_rate": repaired / len(failed_interactions) if failed_interactions else 0.0,
        "pair_accuracies": pair_accuracies,
    }


def _pair_metrics(
    scores: tuple[float, ...], baseline: tuple[float, ...], pair: FixedInteraction
) -> dict[str, float]:
    baseline_accuracy = _average(baseline, pair.intersection)
    accuracy = _average(scores, pair.intersection)
    failures = [sample_id for sample_id in pair.intersection if baseline[int(sample_id)] == 0.0]
    repaired = sum(scores[int(sample_id)] for sample_id in failures)
    return {
        "interaction_accuracy": accuracy,
        "delta_interaction_accuracy": accuracy - baseline_accuracy,
        "failed_sample_repair_rate": repaired / len(failures) if failures else 0.0,
        "overall_accuracy": mean(scores),
    }


def _programs(
    interactions: Iterable[FixedInteraction], config: SimulationConfig
) -> list[DataEvolutionProgram]:
    output: list[DataEvolutionProgram] = []
    for pair in interactions:
        left, right = pair.components
        output.extend(
            [
                DataEvolutionProgram(
                    id=f"fixed_{pair.pair_id}_A",
                    target=TargetSpec((left,), "AND"),
                    select=SelectSpec(),
                    strategy=StrategySpec(f"Repair the fixed atomic weakness {left}.", config.atomic_repair),
                    origin="fixed_evaltree_single",
                ),
                DataEvolutionProgram(
                    id=f"fixed_{pair.pair_id}_B",
                    target=TargetSpec((right,), "AND"),
                    select=SelectSpec(),
                    strategy=StrategySpec(f"Repair the fixed atomic weakness {right}.", config.atomic_repair),
                    origin="fixed_evaltree_single",
                ),
                DataEvolutionProgram(
                    id=f"fixed_{pair.pair_id}_A_AND_B",
                    target=TargetSpec(pair.components, "AND"),
                    select=SelectSpec(),
                    strategy=StrategySpec(
                        f"Jointly repair the fixed crossover weakness {pair.pair_id}.",
                        min(1.0, config.joint_repair_base + config.joint_gain_weight * pair.interaction_gain),
                    ),
                    origin="fixed_crossover_joint",
                ),
            ]
        )
    return output


def _random_target(size: int, population: int, seed: int) -> frozenset[str]:
    rng = random.Random(seed)
    return frozenset(map(str, rng.sample(range(population), min(size, population))))


def _average(scores: tuple[float, ...], sample_ids: Iterable[str]) -> float:
    rows = [scores[int(sample_id)] for sample_id in sample_ids]
    return mean(rows) if rows else 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Mapping[str, Mapping[str, Any]]) -> None:
    fields = [
        "condition", "overall_accuracy", "delta_overall_accuracy",
        "interaction_macro_accuracy", "delta_interaction_macro_accuracy",
        "interaction_micro_accuracy", "worst_pair_accuracy", "control_accuracy",
        "weakness_gap", "interaction_failure_repair_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for condition, metrics in rows.items():
            writer.writerow({"condition": condition, **{key: metrics[key] for key in fields[1:]}})


def _report(summary: Mapping[str, Any], pair_ablation: Mapping[str, Any]) -> str:
    lines = [
        "# Aevolve Experiment 1 — Fixed SyntheticMath400 Simulation",
        "",
        "> This is a deterministic expected-performance simulation, not empirical LoRA/SFT training.",
        "> EvalTree outputs, crossover selection, and the original 400 model outcomes are SHA-256 locked.",
        "",
        "## Initialization comparison",
        "",
        "| Condition | Overall acc. | Δ overall | Interaction macro acc. | Δ interaction | Repair rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in summary["conditions"].items():
        lines.append(
            f"| {name} | {metrics['overall_accuracy']:.4f} | {metrics['delta_overall_accuracy']:+.4f} "
            f"| {metrics['interaction_macro_accuracy']:.4f} | {metrics['delta_interaction_macro_accuracy']:+.4f} "
            f"| {metrics['interaction_failure_repair_rate']:.4f} |"
        )
    lines.extend(["", "## A/B/A+B crossover ablation", ""])
    for pair_id, row in pair_ablation.items():
        lines.extend(
            [
                f"### {pair_id}",
                "",
                "| Variant | Interaction acc. | Δ interaction | Failed-sample repair |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, metrics in row["variants"].items():
            lines.append(
                f"| {name} | {metrics['interaction_accuracy']:.4f} "
                f"| {metrics['delta_interaction_accuracy']:+.4f} "
                f"| {metrics['failed_sample_repair_rate']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
