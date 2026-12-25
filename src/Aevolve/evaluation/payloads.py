"""Build and verify evaluation requests without importing a study coordinator.

Payloads bind the question bytes, model metadata, and full package source.
This module performs CPU reads only; it never launches training or inference.
"""

from collections import Counter
from pathlib import Path

from Aevolve.core.identity import code_identity
from Aevolve.core.io import file_hash, read
from Aevolve.inference.identity import checkpoint_fingerprint

from .sampling import measurement_seeds

PROTOCOL = "COMMON_SHARED_FROZEN_POOL_V2"


def build_payload(
    point, model, questions, output, *, export_receipt=None, benchmark_counts=None, seed_indices=None
):
    identity = code_identity()
    result = dict(point)
    result.update(
        step=point.get("step", 0),
        model=str(model),
        model_identity=checkpoint_fingerprint(Path(model)),
        questions=str(questions),
        output=str(output),
        execution_protocol=PROTOCOL,
        source_sha256={str(questions): file_hash(questions)},
        code_identity=identity,
        generation_policy="frozen_existing",
    )
    if export_receipt is not None:
        result["export_receipt_sha256"] = file_hash(export_receipt)
    if benchmark_counts is not None:
        result["benchmark_counts"] = dict(benchmark_counts)
    if seed_indices is not None:
        result["seed_indices"] = list(seed_indices)
    measurement_seeds(result)
    return result


def verify_payload(payload):
    if payload.get("execution_protocol") != PROTOCOL:
        raise ValueError("New runner requires its own protocol and fresh output directory")
    if payload["kind"] not in {"benchmark", "difficulty", "probe"}:
        raise ValueError("Unsupported point kind")
    if payload["kind"] == "probe" and "seed_indices" not in payload:
        raise ValueError("Probe sampling requires an explicit seed grid")
    measurement_seeds(payload)
    if payload.get("code_identity") != code_identity():
        raise ValueError("Execution source identity differs from payload")
    questions = Path(payload["questions"])
    if str(questions) not in payload["source_sha256"]:
        raise ValueError("Question file must be bound in payload")
    for source, digest in payload["source_sha256"].items():
        if file_hash(source) != digest:
            raise ValueError("Payload source changed: " + source)
    if checkpoint_fingerprint(Path(payload["model"])) != payload["model_identity"]:
        raise ValueError("Model identity differs from payload")
    rows = read(questions)
    if not rows or len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate questions")
    counts = payload.get("benchmark_counts", {"math500": 500, "omni600": 600})
    if counts not in ({"math500": 500, "omni600": 600}, {"math500": 1500, "omni600": 1500}):
        raise ValueError("Benchmark scope must be MATH500 + OMNI600 or explicit MATH1500 + OMNI1500")
    if payload["kind"] == "benchmark" and Counter(r["cohort"] for r in rows) != counts:
        raise ValueError("Benchmark must match its explicit MATH500/OMNI600 family counts")
    return rows
