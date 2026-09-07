"""Subprocess entry used by vendored OpenEvolve for V1 primitive DSL programs."""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

# Locally this file is AI4AI/src_module/Aevolve/*. After rsync it is
# ~/Aevolve/*. In both cases its parent directory's parent exposes the package
# as ``Aevolve`` to OpenEvolve's evaluator subprocess.
_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

from Aevolve.v1_editor import (  # noqa: E402
    EditorVerifierPool,
    EditorEndpoint,
    OpenAICompatibleEditor,
    OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier,
    TargetModelEvaluator,
)
from Aevolve.v1_genome import parse_v1_genome, validate_v1_actual_lineage  # noqa: E402
from Aevolve.v1_runtime import V1RuntimeConfig, V1RuntimeEvaluator  # noqa: E402
from Aevolve.v1_schema import validate_v1_program  # noqa: E402
from Aevolve.v1_surrogate import GradientClient  # noqa: E402


_RUNTIME: V1RuntimeEvaluator | None = None


def evaluate(program_path: str):
    return evaluate_stage3(program_path)


def evaluate_stage1(program_path: str):
    program = None
    try:
        genome = parse_v1_genome(Path(program_path).read_text(encoding="utf-8"))
        program = genome.program
        cards = _runtime().card_ids
        report = validate_v1_program(
            genome.program, cards, regenerate_only=True, joint_only=True
        )
        if not report.valid:
            return _invalid(";".join(report.violations), program)
        factors = validate_v1_actual_lineage(
            genome,
            _actual_parent_code(),
            require_actual_parent=os.environ.get("AEVOLVE_REQUIRE_ACTUAL_PARENT", "1")
            != "0",
        )
        return {
            "combined_score": 0.0,
            "spec_valid": 1.0,
            "locality_valid": 1.0,
            "mutation_factor_count": float(len(factors)),
            "weakness_scope": float(len(genome.program.target.weakness_ids)),
            "operator_depth": float(genome.program.edit.depth),
            "intervention_strength": sum(
                operator.strength for operator in genome.program.edit.operators
            ) / (3.0 * genome.program.edit.depth),
        }
    except Exception as exc:
        return _invalid(f"{type(exc).__name__}:{exc}", program)


def evaluate_stage2(program_path: str):
    return _evaluate_runtime(program_path, 2)


def evaluate_stage3(program_path: str):
    return _evaluate_runtime(program_path, 3)


def _evaluate_runtime(program_path: str, stage: int):
    static = evaluate_stage1(program_path)
    if static.get("spec_valid", 0.0) <= 0.0:
        return static
    program = None
    try:
        genome = parse_v1_genome(Path(program_path).read_text(encoding="utf-8"))
        program = genome.program
        metrics = _runtime().evaluate(program, stage=stage)
        behavior_score = float(metrics["combined_score"])
        metrics.update(static)
        metrics["combined_score"] = behavior_score
        metrics["runtime_ok"] = 1.0
        return metrics
    except Exception as exc:
        failed = dict(static)
        failed.update(
            {
                "combined_score": -1.0,
                "runtime_ok": 0.0,
                "feedback": f"runtime_error:{type(exc).__name__}:{exc}"[:1000],
            }
        )
        return failed


def _runtime() -> V1RuntimeEvaluator:
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    verifier = OpenAICompatibleVerifier(
        EditorEndpoint(
            os.environ.get("AEVOLVE_VERIFIER_API_BASE", "http://localhost:8003/v1"),
            os.environ.get("AEVOLVE_VERIFIER_MODEL", "auto"),
            os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy"),
            int(os.environ.get("AEVOLVE_EDITOR_TIMEOUT", "180")),
        )
    )
    generation = EditorVerifierPool(
        OpenAICompatibleEditor(
            EditorEndpoint(
                os.environ.get("AEVOLVE_EDITOR_API_BASE", "http://localhost:8002/v1"),
                os.environ.get("AEVOLVE_EDITOR_MODEL", "auto"),
                os.environ.get("AEVOLVE_EDITOR_API_KEY", "dummy"),
                int(os.environ.get("AEVOLVE_EDITOR_TIMEOUT", "180")),
            )
        ),
        verifier,
        max_workers=int(os.environ.get("AEVOLVE_EDITOR_WORKERS", "4")),
        max_attempts_per_source=int(os.environ.get("AEVOLVE_VERIFIER_MAX_ATTEMPTS", "4")),
    )
    target_evaluator = TargetModelEvaluator(
        OpenAICompatibleTargetModel(
            EditorEndpoint(
                os.environ.get("AEVOLVE_TARGET_API_BASE", "http://localhost:8004/v1"),
                os.environ.get("AEVOLVE_TARGET_MODEL", "auto"),
                os.environ.get("AEVOLVE_TARGET_API_KEY", "dummy"),
                int(os.environ.get("AEVOLVE_EDITOR_TIMEOUT", "180")),
            )
        ),
        verifier,
        max_workers=int(os.environ.get("AEVOLVE_EDITOR_WORKERS", "4")),
        kbu_samples=int(os.environ.get("AEVOLVE_KBU_SAMPLES", "4")),
    )
    _RUNTIME = V1RuntimeEvaluator.from_files(
        cards_path=_required("AEVOLVE_V1_CARDS", "AEVOLVE_WEAKNESS_CARDS"),
        dataset_path=_required("AEVOLVE_V1_DATASET", "AEVOLVE_DATASET_PATH"),
        results_path=_required("AEVOLVE_V1_RESULTS", "AEVOLVE_RESULTS_PATH"),
        generation=generation,
        target_evaluator=target_evaluator,
        gradient_client=GradientClient(
            _required("AEVOLVE_GRADIENT_API_BASE"),
            os.environ.get("AEVOLVE_GRADIENT_API_KEY", "dummy"),
            int(os.environ.get("AEVOLVE_GRADIENT_TIMEOUT", "1000")),
        ),
        config=V1RuntimeConfig(
            stage2_sample_limit=int(os.environ.get("AEVOLVE_STAGE2_SAMPLE_LIMIT", "16")),
            stage3_sample_limit=int(os.environ.get("AEVOLVE_STAGE3_SAMPLE_LIMIT", "16")),
            selector_seed=int(os.environ.get("AEVOLVE_SELECTOR_SEED", "42")),
            eval_pool_path=_required("AEVOLVE_EVAL_POOL_PATH"),
            trace_dir=os.environ.get("AEVOLVE_EDITOR_TRACE_DIR"),
            kbu_q_low=float(os.environ.get("AEVOLVE_KBU_Q_LOW", "0.25")),
            kbu_q_high=float(os.environ.get("AEVOLVE_KBU_Q_HIGH", "0.75")),
            min_boundary_coverage=float(os.environ.get("AEVOLVE_KBU_MIN_COVERAGE", "0.5")),
            gradient_subset_size=int(os.environ.get("AEVOLVE_GRADIENT_SUBSET", "6")),
            score_mode=os.environ.get("AEVOLVE_SCORE_MODE", "geometric"),
        ),
    )
    return _RUNTIME


def _required(*names: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    raise RuntimeError(f"none of {', '.join(names)} is set")


def _actual_parent_code() -> str | None:
    encoded = os.environ.get("WME_PARENT_PROGRAM_CODE_B64")
    if not encoded:
        return None
    try:
        return base64.b64decode(encoded, validate=True).decode("utf-8")
    except Exception as exc:
        raise ValueError("invalid actual OpenEvolve parent context") from exc


def _invalid(reason: str, program=None):
    operators = tuple(program.edit.operators) if program is not None else ()
    depth = len(operators)
    metrics = {
        "combined_score": -1.0,
        "spec_valid": 0.0,
        "locality_valid": 0.0,
        "mutation_factor_count": -1.0,
        "weakness_scope": float(len(program.target.weakness_ids)) if program else 0.0,
        "operator_depth": float(depth),
        "intervention_strength": (
            sum(operator.strength for operator in operators) / (3.0 * depth)
            if depth
            else 0.0
        ),
        "feedback": reason[:1000],
    }
    return metrics
