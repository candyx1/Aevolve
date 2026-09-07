"""OpenEvolve subprocess evaluator for Aevolve JSON DSL genomes."""

from __future__ import annotations

import os
from pathlib import Path

from Aevolve.dsl import ProgramLimits, validate_program
from Aevolve.genome_io import parse_genome, validate_lineage
from Aevolve.synthetic400 import (
    FixedSynthetic400,
    SimulationConfig,
    evaluate_fixed_program,
)


def evaluate(program_path: str):
    return evaluate_stage3(program_path)


def evaluate_stage1(program_path: str):
    try:
        genome, fixed = _load(program_path)
        known = _known_weaknesses(fixed)
        report = validate_program(genome.program, known, ProgramLimits())
        if not report.valid:
            return _invalid(";".join(report.violations))
        paths = validate_lineage(genome, _max_ast_edits())
        return {
            "combined_score": 0.0,
            "spec_valid": 1.0,
            "locality_valid": 1.0,
            "ast_edit_count": float(len(paths)),
            "weakness_scope": float(len(genome.program.target.weaknesses)),
            "intervention_strength": float(genome.program.strategy.intensity),
            "program_complexity": report.complexity,
        }
    except Exception as exc:
        return _invalid(f"{type(exc).__name__}:{exc}")


def evaluate_stage2(program_path: str):
    return _behavior(program_path, stage=2)


def evaluate_stage3(program_path: str):
    return _behavior(program_path, stage=3)


def _behavior(program_path: str, stage: int):
    static = evaluate_stage1(program_path)
    if static.get("spec_valid", 0.0) <= 0.0:
        return static
    try:
        genome, fixed = _load(program_path)
        config = SimulationConfig(
            atomic_repair=float(os.environ.get("AEVOLVE_ATOMIC_REPAIR", "0.35")),
            interaction_discount=float(os.environ.get("AEVOLVE_INTERACTION_DISCOUNT", "0.50")),
            joint_repair_base=float(os.environ.get("AEVOLVE_JOINT_REPAIR_BASE", "0.30")),
            joint_gain_weight=float(os.environ.get("AEVOLVE_JOINT_GAIN_WEIGHT", "0.55")),
            seed=int(os.environ.get("AEVOLVE_SIMULATION_SEED", "42")),
        )
        metrics = evaluate_fixed_program(fixed, genome.program, config)
        behavior_score = float(metrics["combined_score"])
        metrics.update(static)
        metrics["combined_score"] = behavior_score
        metrics[f"stage{stage}_passed"] = 1.0
        return metrics
    except Exception as exc:
        return _invalid(f"{type(exc).__name__}:{exc}")


def _load(program_path: str):
    source = os.environ.get("AEVOLVE_SYNTHETIC400_SOURCE")
    if not source:
        raise RuntimeError("AEVOLVE_SYNTHETIC400_SOURCE is not set")
    text = Path(program_path).read_text(encoding="utf-8")
    return parse_genome(text), FixedSynthetic400.load(source)


def _known_weaknesses(fixed: FixedSynthetic400) -> frozenset[str]:
    return frozenset(
        identifier
        for pair in fixed.interactions
        for identifier in (*pair.components, pair.pair_id)
    )


def _max_ast_edits() -> int:
    return int(os.environ.get("AEVOLVE_MAX_AST_EDITS", "2"))


def _invalid(reason: str):
    return {
        "combined_score": -1.0,
        "spec_valid": 0.0,
        "locality_valid": 0.0,
        "ast_edit_count": 99.0,
        "error": reason[:1000],
    }
