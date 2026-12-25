"""Frozen COMMON dataset/provenance audit, with no experiment-global paths."""

import itertools
import math
from collections import Counter

from Aevolve.core.io import file_hash, read
from Aevolve.data.leakage import canonical


def audit_inputs(spec):
    root = spec.run_root
    pool_path = root / "candidate_pool.json"
    rule_path = root / "selection_rule.json"
    pool = read(pool_path)
    rule = read(rule_path)
    bank = {q["problem_id"]: q for q in pool}
    if len(bank) != len(pool) or file_hash(pool_path) != rule["source_pool_sha256"]:
        raise ValueError("Frozen candidate pool differs")
    benchmark = {canonical(q["problem"]) for q in read(spec.benchmark_questions)}
    if benchmark & {canonical(q["problem"]) for q in pool}:
        raise ValueError("Candidate/evaluation overlap")
    scores = root / "calibration/scores.json"
    if file_hash(scores) != read(root / "calibration/complete.json")["scores_sha256"]:
        raise ValueError("Calibration scores differ")
    cal = {q["problem_id"]: q["calibration_k"] for q in read(scores)}
    if cal.keys() != bank.keys():
        raise ValueError("Calibration and pool question sets differ")
    sources = {str(p): file_hash(p) for p in (pool_path, rule_path, scores, spec.benchmark_questions)}
    summaries = {}
    sets = {}
    parents = {}
    common = None
    model_identity = None
    keys = (
        "lr",
        "epochs",
        "seed",
        "warmup_ratio",
        "weight_decay",
        "max_grad_norm",
        "lr_scheduler_type",
        "max_length",
        "truncation_policy",
        "loss_implementation",
        "lm_head_chunk_size",
        "gradient_accumulation",
        "per_device_train_batch_size",
        "gpu_count",
    )
    for arm in spec.arms:
        path = spec.manifest_path(arm)
        m = read(path)
        samples = m["samples"]
        ids = {q["problem_id"] for q in samples}
        if (
            not samples
            or len(ids) != len(samples)
            or len({canonical(q["problem"]) for q in samples}) != len(samples)
        ):
            raise ValueError("Empty or duplicate training rows")
        if any(
            q["problem_id"] not in bank
            or any(
                q[k] != bank[q["problem_id"]][k] for k in ("problem", "expected_answer", "teacher_solution")
            )
            for q in samples
        ):
            raise ValueError("Training sample differs from reviewed frozen pool")
        if arm.startswith("basecal_"):
            source = root / (
                "old_medium_source_manifest.json" if "medium" in arm else "old_hard_source_manifest.json"
            )
            if samples != read(source)["samples"] or len(samples) != rule["target_rows"]:
                raise ValueError("Baseline selection differs from frozen source")
            sources[str(source)] = file_hash(source)
        elif arm in rule["arms"]:
            if (
                any(cal[qid] not in rule["arms"][arm] for qid in ids)
                or m["dataset_provenance"].get("selection_measurement_unused") is not True
            ):
                raise ValueError("Selection must use frozen CAL8 eligibility only")
            if m["source_verified_sha256"] != file_hash(pool_path) or m["dataset_provenance"][
                "scores_sha256"
            ] != file_hash(scores):
                raise ValueError("Selection provenance differs")
        else:
            raise ValueError("No selection adapter for configured arm " + arm)
        cfg = m["training"]
        hp = {k: cfg[k] for k in keys}
        if common is not None and hp != common:
            raise ValueError("Compared arms have different training hyperparameters")
        common = hp
        if cfg["gpu_count"] * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation"] != 4:
            raise ValueError("COMMON requires global batch four")
        steps = math.ceil(len(samples) / 4)
        if cfg["model_checkpoint_steps"] != [steps * epoch for epoch in spec.epochs] or cfg[
            "max_steps"
        ] != steps * max(spec.epochs):
            raise ValueError("Training checkpoint schedule differs from study")
        if model_identity is not None and m["model_identity"] != model_identity:
            raise ValueError("Mixed initialization identities")
        model_identity = m["model_identity"]
        rows = [bank[qid] for qid in ids]
        counts = Counter(q.get("parent_id", q["problem_id"].split(":")[0]) for q in rows)
        if arm in rule["arms"] and max(counts.values()) > rule["parent_cap"]:
            raise ValueError("Parent concentration exceeds frozen cap")
        demos = [q.get("demo_metadata") or {} for q in rows]
        summaries[arm] = dict(
            rows=len(samples),
            unique_parents=len(counts),
            max_per_parent=max(counts.values()),
            coarse_skills=dict(Counter(q.get("primary_feature", "UNKNOWN") for q in rows)),
            candidate_sources=dict(Counter(q.get("candidate_source", "UNKNOWN") for q in rows)),
            reviewed_demo_metadata_present=sum(bool(d.get("demo_ids")) for d in demos),
            demo_pool_identities=dict(Counter(d.get("pool_identity", "ABSENT") for d in demos)),
        )
        sets[arm] = ids
        parents[arm] = set(counts)
        sources[str(path)] = file_hash(path)
    initial_path = root / "initial_checkpoint_audit.json"
    if initial_path.exists():
        initial = read(initial_path)
        if initial["model_identity"] != model_identity:
            raise ValueError("Training initialization differs from study audit")
        sources[str(initial_path)] = file_hash(initial_path)
    elif spec.baseline_mode == "historical_common368_e1":
        from Aevolve.orchestration.inspection import benchmark_questions

        from .baselines import baseline_records

        baseline_records(spec, benchmark_questions(spec))
    else:
        raise ValueError("Initialization audit missing")
    overlap = [
        dict(
            arm_a=a,
            arm_b=b,
            shared_questions=len(sets[a] & sets[b]),
            shared_parents=len(parents[a] & parents[b]),
        )
        for a, b in itertools.combinations(spec.arms, 2)
    ]
    return dict(
        status="PASS_FROZEN_DATASETS",
        arms=summaries,
        overlaps=overlap,
        common_hyperparameters=common,
        source_sha256=sources,
        generation="Frozen historical provenance retained; no new generation or uniqueness claim",
    )
