"""Shared, side-effect-free planning and observation for multiple studies."""

import socket
from collections import Counter
from pathlib import Path

from Aevolve.core.io import read


def read_optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def benchmark_questions(spec):
    rows = read(spec.benchmark_questions)
    if not isinstance(rows, list) or Counter(q["cohort"] for q in rows) != {"math500": 500, "omni600": 600}:
        raise ValueError("Benchmark file must contain exactly MATH500 + OMNI600")
    ids = [q["question_id"] for q in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate benchmark question IDs")
    return rows


def validate_study(spec):
    questions = benchmark_questions(spec)
    scope = read(spec.run_root / "study_scope.json")
    if set(scope["arms"]) != set(spec.arms) or scope["evaluation_epochs"] != list(spec.epochs):
        raise ValueError("Configuration disagrees with frozen arms or epochs")
    if set(scope["benchmarks"]) != {"math500", "omni600"} or scope["benchmark_sampling"] != "K8":
        raise ValueError("Frozen scientific scope differs from the supported K8 protocol")
    audit = read_optional(spec.run_root / "initial_checkpoint_audit.json")
    if audit and audit.get("initial_epoch") != spec.initial_epoch:
        raise ValueError("Configuration disagrees with frozen initialization epoch")
    return dict(
        status="VALID_CONFIGURATION_AND_SCOPE",
        study=spec.name,
        benchmark_questions=len(questions),
        expected_points=spec.expected_points,
        generation_policy="frozen_existing",
        gpu_actions=0,
        note="Scope validation does not certify completed evaluations or generation provenance",
    )


def plan(spec):
    points = []
    for point in spec.points():
        folder = spec.storage_root / "evaluation" / point["label"]
        points.append(
            dict(
                **point,
                output=str(folder),
                phases=[
                    dict(
                        name="raw",
                        requires=[str(spec.storage_root / "dispatch" / (point["label"] + ".json"))],
                        min_gpus=1,
                        tensor_parallel=1,
                        requests_per_replica=64,
                    ),
                    dict(
                        name="grade",
                        requires=[str(folder / "raw_complete.json")],
                        min_gpus=2,
                        tensor_parallel=2,
                    ),
                ],
            )
        )
    return dict(
        study=spec.name,
        initial_epoch=spec.initial_epoch,
        baseline=dict(
            label=spec.baseline_label, mode=spec.baseline_mode, directory=str(spec.baseline_directory)
        ),
        expected_points=spec.expected_points,
        expected_phases=2 * len(points),
        benchmark_weights={"math500": 500, "omni600": 600},
        generation_policy="frozen_existing",
        executable=False,
        allocation_policy="Explicit AVAILABLE_GPUS required by execution adapters; role subsets cannot expand it",
        points=points,
    )


def local_process(record):
    """Never interpret a remote PID against this machine's /proc namespace."""
    host = record.get("host")
    if not host:
        return dict(alive=None, reason="HOST_NOT_RECORDED")
    if host.lower() not in {socket.gethostname().lower(), socket.gethostname().split(".")[0].lower()}:
        return dict(alive=None, reason="REMOTE_HOST_NOT_PROBED")
    if not all(k in record for k in ("pid", "uid", "start_ticks")):
        return dict(alive=None, reason="PROCESS_IDENTITY_INCOMPLETE")
    try:
        proc = Path("/proc") / str(record["pid"])
        # comm may contain spaces, so split the stat tail after its last ')'.
        tail = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        alive = (
            proc.stat().st_uid == record["uid"] and tail[19] == str(record["start_ticks"]) and tail[0] != "Z"
        )
    except FileNotFoundError:
        alive = False
    return dict(alive=alive, reason="LOCAL_IDENTITY_CHECK")


def staging_phases(root):
    rows = {}
    root = Path(root)
    labels = {p.parent.parent for phase in ("main", "repeat") for p in root.glob(f"*/{phase}/status.json")}
    for folder in sorted(labels):
        phases = {}
        for phase in ("main", "repeat"):
            value = read_optional(folder / phase / "status.json")
            if value is not None:
                marker = read_optional(folder / phase / "evaluations/stage" / folder.name / "complete.json")
                phases[phase] = dict(value, inference_complete=marker is not None)
        latest = max(phases, key=lambda phase: phases[phase].get("updated_at", 0))
        rows[folder.name] = dict(phases=phases, latest_phase=latest)
    return rows


def status(spec):
    training = {}
    for arm in spec.arms:
        manifest = read_optional(spec.manifest_path(arm))
        if manifest is None:
            training[arm] = dict(state="WAIT_MANIFEST")
        else:
            work = Path(manifest["enhanced_run"]["training_directory"])
            training[arm] = read_optional(work / "training_status.json") or dict(state="WAIT_TRAINING")
    points = []
    for point in spec.points():
        folder = spec.storage_root / "evaluation" / point["label"]
        complete = read_optional(folder / "complete.json")
        raw = read_optional(folder / "raw_complete.json")
        state = "PUBLISHED_UNVERIFIED" if complete else "AWAIT_GRADE" if raw else "AWAIT_RAW_OR_PUBLISH"
        points.append(dict(**point, state=state, output=str(folder)))
    launches = {}
    for p in sorted((spec.run_root / "resource_monitor").glob("*_launch.json")):
        record = read(p)
        launches[p.stem] = dict(
            host=record.get("host"),
            pid=record.get("pid"),
            physical_gpus=record.get("physical_gpus"),
            **local_process(record),
        )
    return dict(
        study=spec.name,
        initial_epoch=spec.initial_epoch,
        training=training,
        expected_points=spec.expected_points,
        published_marker_count=sum(p["state"] == "PUBLISHED_UNVERIFIED" for p in points),
        points=points,
        launches=launches,
        local_staging_host=socket.gethostname(),
        local_staging=staging_phases(spec.scratch_root / spec.run_root.name),
        cached_host_resources={
            p.stem: read(p) for p in sorted((spec.run_root / "resource_monitor").glob("*_latest.json"))
        },
        selection=read_optional(spec.run_root / "selection_receipt.json"),
        observation="Local filesystem and cached remote observations only; no remote probing or artifact writes",
    )
