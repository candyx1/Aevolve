"""Audit actual committed sample coverage and full-parameter training."""

from collections import Counter
from pathlib import Path

from Aevolve.core.io import file_hash, jsonl, read


def audit_coverage(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = read(manifest_path)
    plan = manifest["enhanced_run"]["plan"]
    output = Path(manifest["enhanced_run"]["training_directory"])
    expected = {row["problem_id"] for row in manifest["samples"]}
    result = read(output / "result.json")
    if (
        len(expected) != plan["rows"]
        or result["samples"] != plan["rows"]
        or result["steps"] != plan["total_steps"]
        or result["epochs"] != plan["epochs"]
        or result["effective_global_batch_size"] != 4
        or not result["full_training_state_saved"]
    ):
        raise ValueError("Training result differs from frozen coverage plan")
    # This exact global-step audit follows the four-rank COMMON805 protocol.
    if len(manifest["physical_gpus"]) != 4 or plan["global_batch"] != 4:
        raise ValueError("This coverage adapter requires four ranks and global batch4")
    ranks = []
    hashes = {}
    parameters = set()
    for rank in range(4):
        audit_path = output / f"fullsft_parameter_audit_rank_{rank}.json"
        audit = read(audit_path)
        if (
            audit["training_method"] != "FULLSFT"
            or audit["lora_enabled"]
            or audit["trainable_fraction"] != 1
            or audit["total_parameters"] <= 0
            or audit["trainable_parameters"] != audit["total_parameters"]
        ):
            raise ValueError("Incomplete full-parameter training audit")
        parameters.add(audit["total_parameters"])
        path = output / f"data_order_rank_{rank}.jsonl"
        steps = {}
        for row in jsonl(path):
            if len(row["ids"]) != 1 or row["ids"][0] not in expected:
                raise ValueError("Unexpected training sample")
            if row["step"] in steps and steps[row["step"]] != row["ids"]:
                raise ValueError("Resumed sample IDs differ")
            steps[row["step"]] = row["ids"]
        if set(steps) != set(range(plan["total_steps"])):
            raise ValueError("Missing committed sample steps")
        ranks.append(steps)
        hashes.update({str(path): file_hash(path), str(audit_path): file_hash(audit_path)})
    if len(parameters) != 1:
        raise ValueError("Ranks disagree about parameter count")
    epochs = []
    for epoch in range(plan["epochs"]):
        start = epoch * plan["steps_per_epoch"]
        order = [
            ranks[rank][step][0]
            for step in range(start, start + plan["steps_per_epoch"])
            for rank in range(4)
        ]
        counts = Counter(order)
        padding = len(order) - len(expected)
        if (
            set(counts) != expected
            or padding != plan["sampler_padding_per_epoch"]
            or sum(v - 1 for v in counts.values()) != padding
            or padding
            and order[-padding:] != order[:padding]
        ):
            raise ValueError("Epoch lost questions or changed sampler padding")
        epochs.append(dict(epoch=epoch + 1, unique_questions=len(counts), draws=len(order), padding=padding))
    return dict(
        epochs=epochs,
        total_parameters=parameters.pop(),
        all_parameters_trainable=True,
        actual_worker_sha256=hashes,
        manifest_sha256=file_hash(manifest_path),
    )
