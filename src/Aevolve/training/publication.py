"""Publish verified training exports to caller-selected inference storage."""

import shutil
from pathlib import Path

from Aevolve.core.io import file_hash, freeze, read
from Aevolve.inference.identity import checkpoint_fingerprint

from .exports import validate_inference


def publish_export(manifest_path, step, destination, receipt, *, epoch):
    """Copy a committed export and freeze a receipt after verifying its weights.

    The caller maps a study epoch to a training step and supplies output paths.
    Existing outputs and interrupted copies are never silently overwritten.
    """
    manifest_path, destination, receipt = map(Path, (manifest_path, destination, receipt))
    manifest = read(manifest_path)
    work = Path(manifest["enhanced_run"]["training_directory"])
    commit = read(work / "checkpoint_commits" / f"step_{step:08d}.json")
    if commit["run_id"] != manifest["enhanced_run"]["run_id"] or commit["step"] != step:
        raise ValueError("Committed export belongs to another run or step")
    source = Path(commit["inference_path"]).resolve()
    validate_inference(source, commit["run_id"], step)
    if receipt.exists():
        value = read(receipt)
        if value["model_identity"] != checkpoint_fingerprint(destination) or value[
            "manifest_sha256"
        ] != file_hash(manifest_path):
            raise ValueError("Published export changed")
        for weight in value["weights"]:
            if file_hash(destination / weight["name"]) != weight["sha256"]:
                raise ValueError("Published export weight changed")
        return value
    if destination.exists():
        raise ValueError("Unreceipted export requires inspection")
    staging = destination.with_name(destination.name + ".copying")
    if staging.exists():
        raise ValueError("Interrupted export copy requires inspection")
    staging.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, staging)
    validate_inference(staging, commit["run_id"], step)
    weights = [
        dict(name=p.name, bytes=p.stat().st_size, sha256=file_hash(p))
        for p in sorted(source.glob("model*.safetensors"))
    ]
    if not weights or any(file_hash(staging / w["name"]) != w["sha256"] for w in weights):
        raise ValueError("Export copy weight verification failed")
    staging.rename(destination)
    value = dict(
        status="VERIFIED_COMMITTED_EXPORT",
        source=str(source),
        model=str(destination),
        model_identity=checkpoint_fingerprint(destination),
        run_id=commit["run_id"],
        step=step,
        epoch=epoch,
        weights=weights,
        manifest_sha256=file_hash(manifest_path),
        commit=commit,
    )
    freeze(receipt, value)
    return value
