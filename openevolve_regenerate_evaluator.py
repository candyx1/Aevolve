"""OpenEvolve subprocess entry point for strict REGENERATE-only programs."""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

from Aevolve.regenerate_genome import parse_regenerate_genome  # noqa: E402
from Aevolve.regenerate_runtime import (  # noqa: E402
    RegenerateRuntimeConfig,
    RegenerateRuntimeEvaluator,
)
from Aevolve.regenerate_schema import LineageContext, validate_program_mutation  # noqa: E402
from Aevolve.v1_editor import (  # noqa: E402
    EditorEndpoint,
    EditorVerifierPool,
    OpenAICompatibleEditor,
    OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier,
)
from Aevolve.v1_surrogate import GradientClient  # noqa: E402


_RUNTIME: RegenerateRuntimeEvaluator | None = None


def evaluate(program_path: str):
    program = None
    try:
        genome = parse_regenerate_genome(Path(program_path).read_text(encoding="utf-8"))
        program = genome.program
        actual_parent = _actual_parent()
        if genome.parent_program is None:
            if actual_parent is not None:
                raise ValueError("child omitted parent_program")
            changed_block = "initial_seed"
        else:
            if actual_parent is None:
                raise ValueError("actual OpenEvolve parent context is missing")
            if genome.parent_program != actual_parent:
                raise ValueError("declared parent does not match selected OpenEvolve parent")
            changed_block = validate_program_mutation(actual_parent, program)
        if os.environ.get("AEVOLVE_R6_CONFIG"):
            import asyncio
            from Aevolve.v3_gold.r6_runtime import evaluate_live
            return asyncio.run(evaluate_live(program, Path(os.environ["AEVOLVE_R6_CONFIG"]),
                _required("AEVOLVE_R6_PHASE"), Path(_required("AEVOLVE_R6_OUTPUT"))))
        metrics = _runtime().evaluate(program)
        block_codes = {
            "initial_seed": 0.0,
            "anchor": 1.0,
            "synthesis": 2.0,
            "representation": 3.0,
            "reasoning": 4.0,
            "novelty": 5.0,
            "answer_space": 6.0,
        }
        metrics["changed_block_code"] = block_codes[changed_block]
        metrics["runtime_ok"] = 1.0
        if os.environ.get("AEVOLVE_R5_TRACE_DIR"):
            from Aevolve.v3_gold.difficulty_trace import attach_difficulty_artifact
            try:
                trace_path = Path(os.environ["AEVOLVE_R5_TRACE_DIR"]) / f"{program.fingerprint}.json"
                if trace_path.exists():
                    trace = json.loads(trace_path.read_text(encoding="utf-8"))
                    if trace["program_fingerprint"] != program.fingerprint:
                        raise ValueError("R5 trace program mismatch")
                    expected = os.environ.get("AEVOLVE_R5_MANIFEST_HASH")
                    if not expected or trace["r5_manifest_hash"] != expected:
                        raise ValueError("R5 trace manifest mismatch")
                else:
                    trace = {"feedback_code": "DIFFICULTY_UNRESOLVED",
                             "feedback_text": "No measured R5 trace for this program. Do not inherit the parent's difficulty as this program's measurement."}
            except (ValueError, KeyError, OSError) as exc:
                trace = {"feedback_code": "DIFFICULTY_UNRESOLVED", "feedback_text": f"R5 artifact unavailable: {exc}"}
            return attach_difficulty_artifact(metrics, trace)
        return metrics
    except Exception as exc:
        if os.environ.get("AEVOLVE_R6_CONFIG"):
            # An interrupted/API-failed evaluation is not a measured mathematical fitness.
            raise
        return {
            "combined_score": -1.0,
            "score_raw": 0.0,
            "score_lcb": 0.0,
            "spec_valid": 0.0,
            "mutation_valid": 0.0,
            "runtime_ok": 0.0,
            "mean_kbu": 0.0,
            "semantic_novelty": 0.0,
            "feedback": f"runtime_error:{type(exc).__name__}:{exc}"[:1000],
        }


def _runtime() -> RegenerateRuntimeEvaluator:
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    timeout = int(os.environ.get("AEVOLVE_EDITOR_TIMEOUT", "1000"))
    verifier_endpoint = EditorEndpoint(
        _required("AEVOLVE_VERIFIER_API_BASE"),
        os.environ.get("AEVOLVE_VERIFIER_MODEL", "auto"),
        os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy"),
        timeout,
    )
    verifier_max_tokens = int(
        os.environ.get("AEVOLVE_VERIFIER_MAX_TOKENS", "16384")
    )
    verifier = OpenAICompatibleVerifier(
        verifier_endpoint,
        max_output_tokens=verifier_max_tokens,
    )
    _RUNTIME = RegenerateRuntimeEvaluator(
        context=LineageContext.read(_required("AEVOLVE_LINEAGE_CONTEXT")),
        generation=EditorVerifierPool(
            OpenAICompatibleEditor(
                EditorEndpoint(
                    _required("AEVOLVE_EDITOR_API_BASE"),
                    os.environ.get("AEVOLVE_EDITOR_MODEL", "auto"),
                    os.environ.get("AEVOLVE_EDITOR_API_KEY", "dummy"),
                    timeout,
                )
            ),
            verifier,
            max_workers=int(os.environ.get("AEVOLVE_EDITOR_WORKERS", "4")),
            max_attempts_per_source=int(
                os.environ.get("AEVOLVE_EDITOR_ATTEMPTS_PER_SOURCE", "2")
            ),
        ),
        independent_solver=OpenAICompatibleTargetModel(
            verifier_endpoint,
            enable_thinking=False,
            max_output_tokens=2048,
        ),
        target=OpenAICompatibleTargetModel(
            EditorEndpoint(
                _required("AEVOLVE_TARGET_API_BASE"),
                os.environ.get("AEVOLVE_TARGET_MODEL", "auto"),
                os.environ.get("AEVOLVE_TARGET_API_KEY", "dummy"),
                timeout,
            ),
            enable_thinking=True,
            max_output_tokens=int(os.environ.get("AEVOLVE_TARGET_MAX_TOKENS", "6144")),
        ),
        verifier=verifier,
        gradient_client=GradientClient(
            _required("AEVOLVE_GRADIENT_API_BASE"),
            os.environ.get("AEVOLVE_GRADIENT_API_KEY", "dummy"),
            timeout,
        ),
        config=RegenerateRuntimeConfig(
            trace_dir=os.environ.get("AEVOLVE_EDITOR_TRACE_DIR"),
            kbu_samples=int(os.environ.get("AEVOLVE_KBU_SAMPLES", "8")),
            kbu_q_low=float(os.environ.get("AEVOLVE_KBU_Q_LOW", "0.25")),
            kbu_q_high=float(os.environ.get("AEVOLVE_KBU_Q_HIGH", "0.75")),
            min_boundary_count=int(os.environ.get("AEVOLVE_MIN_BOUNDARY_COUNT", "4")),
            gradient_subset_size=int(os.environ.get("AEVOLVE_GRADIENT_SUBSET", "4")),
            bootstrap_samples=int(os.environ.get("AEVOLVE_BOOTSTRAP_SAMPLES", "200")),
            score_seed=int(os.environ.get("AEVOLVE_SELECTOR_SEED", "42")),
            target_workers=int(os.environ.get("AEVOLVE_TARGET_WORKERS", "4")),
            editor_max_tokens=int(
                os.environ.get("AEVOLVE_EDITOR_MAX_TOKENS", "16384")
            ),
            verifier_max_tokens=verifier_max_tokens,
        ),
    )
    return _RUNTIME


def _actual_parent():
    encoded = os.environ.get("WME_PARENT_PROGRAM_CODE_B64")
    if not encoded:
        return None
    code = base64.b64decode(encoded, validate=True).decode("utf-8")
    return parse_regenerate_genome(code).program


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is required")
    return value
