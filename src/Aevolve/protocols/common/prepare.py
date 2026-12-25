"""Prepare fresh manifests from reviewed frozen inputs, without launching GPUs."""

import shutil
from copy import deepcopy
from pathlib import Path

from Aevolve.core.io import file_hash, freeze, read, stable_hash
from Aevolve.evaluation.payloads import PROTOCOL
from Aevolve.orchestration.deployment import environment
from Aevolve.orchestration.inspection import validate_study

from .audit import audit_inputs


def prepare(spec, source, deployment, checkpoint_root):
    """Reuse reviewed data/calibration only when initialization and scope agree."""
    from Aevolve.training.allocation import allocation

    validate_study(source)
    audit_inputs(source)
    if (spec.arms, spec.epochs, spec.initial_epoch, spec.baseline_mode) != (
        source.arms,
        source.epochs,
        source.initial_epoch,
        source.baseline_mode,
    ):
        raise ValueError("Changed initialization/arms/epochs require a new reviewed protocol")
    if spec.run_root.exists():
        raise ValueError("Preparation requires a fresh run directory")
    if spec.storage_root.exists() and any(spec.storage_root.iterdir()):
        raise ValueError("Preparation requires fresh storage outputs")
    if (
        spec.baseline_mode == "published_point"
        and spec.baseline_directory != spec.storage_root / "evaluation" / spec.baseline_label
    ):
        raise ValueError("Published baseline must use the new study storage directory")
    if spec.benchmark_questions != spec.run_root / "benchmarks1100.json":
        raise ValueError("Prepared benchmark file must be run_root/benchmarks1100.json")
    with environment(deployment, "train"):
        allowed, gpus = allocation()
    inputs = [
        "candidate_pool.json",
        "selection_rule.json",
        "analysis_plan.json",
        "benchmarks1100.json",
        "old_medium_source_manifest.json",
        "old_hard_source_manifest.json",
        "calibration/scores.json",
        "calibration/complete.json",
    ]
    if source.baseline_mode == "historical_common368_e1":
        if spec.baseline_directory != source.baseline_directory:
            raise ValueError("Historical baseline reuse must explicitly retain the verified source directory")
        inputs += ["baseline_final_reuse_audit.json", "baseline_cross_allocation_token_receipt.json"]
    if (source.run_root / "initial_checkpoint_audit.json").exists():
        inputs.append("initial_checkpoint_audit.json")
    source_hashes = {name: file_hash(source.run_root / name) for name in inputs}
    spec.run_root.mkdir(parents=True)
    for name in inputs:
        target = spec.run_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.run_root / name, target)
    freeze(
        spec.run_root / "study_scope.json",
        dict(
            arms=list(spec.arms),
            evaluation_epochs=list(spec.epochs),
            benchmarks=["math500", "omni600"],
            benchmark_sampling="K8",
            initial_epoch=spec.initial_epoch,
            generation_policy="frozen_existing",
            source_scope_sha256=file_hash(source.run_root / "study_scope.json"),
        ),
    )
    for arm in spec.arms:
        manifest = deepcopy(read(source.manifest_path(arm)))
        manifest.update(version=PROTOCOL, available_gpus=allowed, physical_gpus=gpus)
        cfg = manifest["training"]
        per_device = cfg["per_device_train_batch_size"]
        if 4 % (len(gpus) * per_device):
            raise ValueError("Global batch four cannot use this training allocation")
        cfg.update(gpu_count=len(gpus), gradient_accumulation=4 // (len(gpus) * per_device))
        output = Path(checkpoint_root).expanduser().resolve() / spec.run_root.name / arm / "training"
        if output.exists():
            raise ValueError("Training output already exists: " + str(output))
        manifest["enhanced_run"] = dict(
            run_id=stable_hash(
                dict(
                    arm=arm,
                    model=manifest["model"],
                    training=cfg,
                    samples=manifest["samples"],
                    output=str(output),
                )
            ),
            training_directory=str(output),
            fresh_base_optimizer_scheduler=True,
        )
        manifest["shared_input_provenance"] = dict(
            source_manifest_sha256=file_hash(source.manifest_path(arm)),
            frozen_data_and_calibration_reused=True,
            training_state_reused=False,
        )
        freeze(spec.manifest_path(arm), manifest)
    audit_inputs(spec)
    receipt = dict(
        status="PREPARED_FROZEN_INPUTS_FRESH_TRAINING_OUTPUTS",
        source_inputs_sha256=source_hashes,
        source_study=source.name,
        study=spec.name,
        available_gpus=allowed,
        physical_training_gpus=gpus,
        no_gpu_actions=True,
        initialization_epoch=spec.initial_epoch,
    )
    freeze(spec.run_root / "preparation_receipt.json", receipt)
    return receipt
