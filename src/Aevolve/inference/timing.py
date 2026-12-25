import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from Aevolve.core.io import atomic_json, read

from .r6_services import gpu_list
from .resources import model_phase, shared_service_timing


def effective_gpu_count(spec, target=False):
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    prefix = "TARGET" if target else "EDITOR"
    chosen = gpu_list(os.environ.get(prefix + "_GPUS", ",".join(map(str, allowed))), prefix + "_GPUS")
    if not set(chosen) <= set(allowed):
        raise ValueError("GPU allocation outside allowlist")
    tp = int(os.environ.get(prefix + "_TP", spec.get("tp", 1)))
    if tp < 1 or len(chosen) < tp:
        raise ValueError("Incomplete GPU allocation")
    return len(chosen) // tp * tp


@asynccontextmanager
async def measured_phase(spec, work, *, target=False):
    work = Path(work)
    start = time.monotonic()
    managed = bool(spec.get("managed", False))
    gpus = effective_gpu_count(spec, target) if managed else 0
    status = "FAILED"
    shared = shared_service_timing() and spec.get("managed", False)
    try:
        async with model_phase(spec, work, target=target) as effective:
            if managed and len(effective["api_bases"]) * effective.get("tp", 1) != gpus:
                raise ValueError("Measured allocation and effective endpoints disagree")
            yield effective
        status = "COMPLETE"
    finally:
        seconds = time.monotonic() - start
        atomic_json(
            work / "timing" / f"{uuid.uuid4().hex}.json",
            dict(
                wall_seconds=seconds,
                physical_gpu_count=gpus,
                gpu_hours=0 if shared else seconds * gpus / 3600,
                status=status,
                kind=(
                    "request_batch" if shared else "standalone_phase" if managed else "external_request_batch"
                ),
            ),
        )


def timing(directory):
    rows = [read(p) for p in Path(directory).rglob("timing/*.json")]
    charged = [r for r in rows if r.get("kind") != "request_batch"]
    return dict(
        wall_seconds=sum(r["wall_seconds"] for r in charged),
        gpu_hours=sum(r["gpu_hours"] for r in charged),
        attempts=len(rows),
        failed_attempts=sum(r["status"] != "COMPLETE" for r in rows),
        service_launches=sum(r.get("kind") == "service_lifetime" for r in rows),
    )
