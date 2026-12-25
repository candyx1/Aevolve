"""COMMON frozen-input pipeline, shared by E1/E4 configurations.

Execution requires explicit deployment AVAILABLE_GPUS; role subsets and
TRAIN_GPU are validated. Training workers exit before inference; raw and TP2
grade services run sequentially and release only their own resources.
"""

import math
import os
from pathlib import Path

from Aevolve.core.identity import code_identity
from Aevolve.core.io import freeze, locked, read
from Aevolve.evaluation.payloads import PROTOCOL, build_payload
from Aevolve.inference.identity import checkpoint_fingerprint
from Aevolve.orchestration.deployment import environment
from Aevolve.orchestration.inspection import validate_study
from Aevolve.training.publication import publish_export


def promote_export(spec, arm, epoch):
    manifest_path = spec.manifest_path(arm)
    step = math.ceil(len(read(manifest_path)["samples"]) / 4) * epoch
    return publish_export(
        manifest_path,
        step,
        spec.storage_root / "exports" / arm / f"E{epoch}",
        spec.run_root / "export_receipts" / arm / f"E{epoch}.json",
        epoch=epoch,
    )


def payload_for(spec, point, model, questions, *, export_receipt=None):
    return build_payload(
        point,
        model,
        questions,
        spec.storage_root / "evaluation" / point["label"],
        export_receipt=export_receipt,
    )


def train(spec, deployment):
    from .audit import audit_inputs

    audit_inputs(spec)
    from Aevolve.training.queue import run

    manifests = {arm: read(spec.manifest_path(arm)) for arm in spec.arms}
    for arm, manifest in manifests.items():
        with environment(
            deployment,
            "train",
            training_gpus=manifest["physical_gpus"],
            training_allowed=manifest["available_gpus"],
        ):
            # The manifest allocation is immutable; deployment cannot expand it.
            allowed = list(map(int, os.environ["AVAILABLE_GPUS"].split(",")))
            if manifest["available_gpus"] != allowed:
                raise ValueError("Training manifest AVAILABLE_GPUS differs from deployment")
            run(spec.run_root, [arm])


def run(spec, deployment):
    from Aevolve.evaluation.runner import run_phase
    from Aevolve.evaluation.summary import summary
    from Aevolve.orchestration.inspection import benchmark_questions

    from .baselines import baseline_records

    validate_study(spec)
    from .audit import audit_inputs

    audit_inputs(spec)
    for arm in spec.arms:
        read(spec.manifest_path(arm))  # Fail before launching any GPU phase.
    with locked(spec.run_root, "pipeline.lock"):
        freeze(
            spec.run_root / "shared_execution_protocol.json",
            dict(
                protocol=PROTOCOL,
                code_identity=code_identity(),
                initial_epoch=spec.initial_epoch,
                arms=list(spec.arms),
                epochs=list(spec.epochs),
                generation_policy="frozen_existing",
                deployment=deployment,
            ),
        )
        if spec.baseline_mode == "historical_common368_e1":
            baseline_records(spec, benchmark_questions(spec))
        elif not (spec.baseline_directory / "complete.json").exists():
            model = Path(deployment["initial_model"])
            initial = read(spec.run_root / "initial_checkpoint_audit.json")
            if checkpoint_fingerprint(model) != initial["model_identity"]:
                raise ValueError("Initial model differs from frozen audit")
            baseline = payload_for(
                spec,
                dict(label=spec.baseline_label, arm="initial", epoch=0, kind="benchmark"),
                model,
                spec.benchmark_questions,
            )
            if Path(baseline["output"]) != spec.baseline_directory:
                raise ValueError("New baseline must be inside this study storage directory")
            for phase in ("raw", "grade"):
                run_phase(baseline, phase, deployment)
        train(spec, deployment)
        for point in spec.points():
            value = promote_export(spec, point["arm"], point["epoch"])
            questions = spec.benchmark_questions
            if point["kind"] == "difficulty":
                manifest = read(spec.manifest_path(point["arm"]))
                rows = [
                    dict(question_id=q["problem_id"], cohort=point["arm"], **q) for q in manifest["samples"]
                ]
                questions = spec.storage_root / "inputs" / (point["arm"] + ".json")
                freeze(questions, rows)
            payload = payload_for(
                spec,
                point,
                Path(value["model"]),
                questions,
                export_receipt=spec.run_root / "export_receipts" / point["arm"] / f"E{point['epoch']}.json",
            )
            payload["step"] = value["step"]
            for phase in ("raw", "grade"):
                run_phase(payload, phase, deployment)
        result = summary(spec)
        freeze(
            spec.run_root / "shared_results_ready.json",
            dict(
                status="ALL_PUBLISHED_RESULTS_VERIFIED_FINAL_SCIENTIFIC_AUDIT_REQUIRED",
                verified_points=len(result["verified_points"]),
                code_identity=code_identity(),
            ),
        )
        return result
