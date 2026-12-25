"""Frozen verified-data training and fixed-grid evaluation through shared cores.

Execution requires explicit AVAILABLE_GPUS and four TRAIN_GPUS; TRAIN_GPU is
the first selected allowed member. TARGET_GPUS/EDITOR_GPUS remain subsets;
shared managed services use inference.r6_services.configure_resources. Phases
release their own resources. This adapter never starts or stops unrelated jobs.
"""

import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

from Aevolve.core.identity import code_identity
from Aevolve.core.io import file_hash, freeze, jsonl, locked, read, stable_hash
from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL
from Aevolve.evaluation.fixed_grid import component_scores, paired_contrast, read_export
from Aevolve.evaluation.payloads import build_payload
from Aevolve.inference.identity import checkpoint_fingerprint

from .skills import leaf_comparison, validate_labels
from .spec import PROTOCOL

PROOF_FLAGS = (
    "answer_consistent",
    "conditions_preserved",
    "logic_complete",
    "self_consistent",
    "no_unresolved_contradiction",
    "final_supported",
    "valid",
)


def audit_inputs(spec):
    rows, questions, tree = read(spec.verified), read(spec.questions), read(spec.tree)
    labels = list(jsonl(spec.labels))
    if len(rows) != spec.sample_count or len({r["problem_id"] for r in rows}) != len(rows):
        raise ValueError("Verified sample count or IDs changed")
    if (
        len({q["question_id"] for q in questions}) != len(questions)
        or Counter(q["cohort"] for q in questions) != spec.benchmark_counts
    ):
        raise ValueError("Question universe differs from frozen evaluation scope")
    validate_labels(questions, tree, labels)
    from Aevolve.data.leakage import canonical

    protected = {canonical(q["problem"]) for q in questions}
    if any(canonical(row["problem"]) in protected for row in rows):
        raise ValueError("Training problem overlaps the protected evaluation universe")
    if any(q.get("evaluation_role") for q in questions):
        raise ValueError("Fixed K must not silently use greedy decoding")
    for row in rows:
        if not all(row.get("clean_verifier", {}).get(k) is True for k in PROOF_FLAGS):
            raise ValueError("Unverified COMMON proof")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("problem", "teacher_solution")):
            raise ValueError("Empty problem or supervision")
        if row["primary_skill_id"] not in tree["leaves"]:
            raise ValueError("Unknown primary skill")
        up = row["upstream"]
        if (
            up["K"] != 16
            or type(up["hits"]) is not int
            or not 5 <= up["hits"] <= 12
            or not all(
                up.get(k) for k in ("source_sha256", "candidate_binding", "demo_ids", "demo_pool_identity")
            )
            or type(up.get("demo_seed")) is not int
        ):
            raise ValueError("Missing frozen generation/demo/K16 provenance")
    return dict(
        samples=len(rows),
        questions=len(questions),
        skills=dict(Counter(r["primary_skill_id"] for r in rows)),
        source_sha256={str(p): file_hash(p) for p in (spec.verified, spec.questions, spec.tree, spec.labels)},
        generation=False,
        input_proof_audit="Separate model audit, not independent formal certification",
    )


def prepare(spec, deployment, template_path, *, tokenizer=None, resume_preparation=False):
    from Aevolve.orchestration.deployment import environment

    if spec.run_root.exists() and not (
        resume_preparation
        and spec.manifest_path.exists()
        and not (spec.run_root / "preparation_receipt.json").exists()
    ):
        raise ValueError("Use a fresh run directory; preserve historical states and caches")
    audit = audit_inputs(spec)
    template = read(template_path)
    if template["training_method"] != "FULLSFT" or template["lora_enabled"]:
        raise ValueError("Expected a reviewed native full-SFT template")
    model = Path(deployment["initial_model"]).resolve()
    if model != Path(deployment["tokenizer_path"]).resolve():
        raise ValueError("Use the original E5 checkpoint and its native tokenizer together")
    if checkpoint_fingerprint(model) != template["model_identity"]:
        raise ValueError("Initialization differs from the reviewed E5 template")
    with environment(deployment, "train"):
        from Aevolve.training.allocation import allocation

        allowed, gpus = allocation()
    if len(gpus) != 4:
        raise ValueError("This frozen COMMON805 comparison requires four explicit training GPUs")
    rows = read(spec.verified)
    samples = [
        {k: row[k] for k in ("problem_id", "problem", "expected_answer", "teacher_solution")} for row in rows
    ]
    cfg = deepcopy(template["training"])
    steps = math.ceil(len(rows) / 4)
    cfg.update(
        gpu_count=4,
        epochs=spec.epochs,
        max_steps=steps * spec.epochs,
        lr=spec.learning_rate,
        seed=spec.seed,
        per_device_train_batch_size=1,
        gradient_accumulation=1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.0,
        max_length=8192,
        truncation_policy="REFUSE",
        model_checkpoint_steps=[steps * epoch for epoch in spec.checkpoint_epochs],
        save_epoch_models=True,
        save_training_state=True,
        rolling_checkpoint_steps=0,
    )
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    if tokenizer.eos_token_id != 151643:
        raise ValueError("Expected the native Qwen EOS151643")
    from Aevolve.training.full_sft import encode_sample

    encoded = [encode_sample(tokenizer, row, 8192, TARGET_MESSAGE_PROTOCOL) for row in samples]
    if any(row["truncated"] or row["labels"][-1] != 151643 for row in encoded):
        raise ValueError("Refuse truncated supervision or changed native EOS")
    output = spec.storage_root / "training_runs" / spec.name / "training"
    if output.exists():
        raise ValueError("Training output already exists")
    manifest = dict(
        version=PROTOCOL,
        training_method="FULLSFT",
        lora_enabled=False,
        model=str(model),
        model_identity=checkpoint_fingerprint(model),
        available_gpus=allowed,
        physical_gpus=gpus,
        training=cfg,
        samples=samples,
        target_message_protocol=TARGET_MESSAGE_PROTOCOL,
        assistant_termination_protocol="REPLACE_IM_END_NEWLINE_WITH_SUPERVISED_EOS151643",
        source_verified_sha256=file_hash(spec.verified),
        dataset_provenance=dict(
            **audit, code_identity=code_identity(), template_sha256=file_hash(template_path)
        ),
    )
    manifest["enhanced_run"] = dict(
        run_id=stable_hash(dict(manifest=manifest, output=str(output))),
        training_directory=str(output),
        fresh_base_optimizer_scheduler=True,
        plan=dict(
            rows=len(rows),
            epochs=spec.epochs,
            global_batch=4,
            steps_per_epoch=steps,
            total_steps=steps * spec.epochs,
            sampler_padding_per_epoch=steps * 4 - len(rows),
        ),
    )
    freeze(spec.manifest_path, manifest)
    receipt = dict(
        protocol=PROTOCOL,
        fixed_final_epoch=spec.epochs,
        fixed_final_step=steps * spec.epochs,
        manifest_sha256=file_hash(spec.manifest_path),
        inputs=audit,
        benchmark_counts=spec.benchmark_counts,
        seed_indices=list(spec.seed_indices),
        initial_model_identity=manifest["model_identity"],
        mean_full_chat_tokens=sum(len(r["input_ids"]) for r in encoded) / len(encoded),
        mean_supervised_tokens=sum(sum(t != -100 for t in r["labels"]) for r in encoded) / len(encoded),
        code_identity=code_identity(),
        training_started=False,
        interpretation="Fresh original-E5 initialization and optimizer; cosine covers the whole declared budget",
    )
    freeze(spec.run_root / "preparation_receipt.json", receipt)
    return receipt


def run(spec, deployment):
    from Aevolve.evaluation.runner import run_phase
    from Aevolve.orchestration.deployment import environment
    from Aevolve.training.coverage import audit_coverage
    from Aevolve.training.publication import publish_export
    from Aevolve.training.queue import run as train_queue

    prepared = read(spec.run_root / "preparation_receipt.json")
    if prepared["code_identity"] != code_identity() or prepared["inputs"] != audit_inputs(spec):
        raise ValueError("Prepared source or inputs changed")
    if prepared["manifest_sha256"] != file_hash(spec.manifest_path):
        raise ValueError("Prepared training manifest changed")
    with locked(spec.run_root, "pipeline.lock"):
        manifest = read(spec.manifest_path)
        with environment(
            deployment,
            "train",
            training_gpus=manifest["physical_gpus"],
            training_allowed=manifest["available_gpus"],
        ):
            train_queue(spec.run_root, [spec.name])
        freeze(spec.run_root / "training_coverage.json", audit_coverage(spec.manifest_path))
        receipt_path = spec.run_root / "final_export.json"
        export = publish_export(
            spec.manifest_path,
            prepared["fixed_final_step"],
            spec.storage_root / "exports" / spec.name / f"E{spec.epochs}",
            receipt_path,
            epoch=spec.epochs,
        )
        point = dict(
            label=spec.name + "_final",
            arm=spec.name,
            epoch=spec.epochs,
            kind="benchmark",
            step=prepared["fixed_final_step"],
        )
        payload = build_payload(
            point,
            export["model"],
            spec.questions,
            spec.storage_root / "evaluation" / point["label"],
            export_receipt=receipt_path,
            benchmark_counts=spec.benchmark_counts,
            seed_indices=spec.seed_indices,
        )
        for phase in ("raw", "grade"):
            run_phase(payload, phase, deployment)
        result = dict(
            status="FINAL_GRID_COMPLETE",
            final_export=export,
            evaluation=payload["output"],
            fixed_final_epoch=spec.epochs,
        )
        freeze(spec.run_root / "complete.json", result)
        return result


def report(spec, references, *, output, draws=2000):
    """Read completed evidence only; this does not launch a model or change data."""
    audit = audit_inputs(spec)
    questions, tree, labels = read(spec.questions), read(spec.tree), list(jsonl(spec.labels))
    if "E5" not in references or len(references) < 2:
        raise ValueError("Supply E5 and at least one other completed export")
    arms = {}
    bindings = {}
    for name, directory in references.items():
        arms[name], bindings[name] = read_export(directory, questions, spec.seed_indices)
    signatures = [b["numerical_signature"] for b in bindings.values()]
    if any(s != signatures[0] for s in signatures):
        raise ValueError("Numerical signatures differ: do not mix old and refactored execution caches")
    result = dict(
        protocol=PROTOCOL,
        components=spec.benchmark_counts,
        K=len(spec.seed_indices),
        seed_indices=list(spec.seed_indices),
        combined_weighting="500:600",
        arms={name: component_scores(rates, questions) for name, rates in arms.items()},
        compared_to_E5={
            name: paired_contrast(rates, arms["E5"], questions, draws=draws)
            for name, rates in arms.items()
            if name != "E5"
        },
        leaves=leaf_comparison(questions, tree, labels, arms),
        bindings=bindings,
        input_audit=audit,
        independently_new_observations=0,
        interpretation="Same-question development comparison; overlapping model-assisted leaf labels; no causal or independent-test claim",
    )
    freeze(output, result)
    return result
