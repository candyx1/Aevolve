import copy
import math
import time
from collections import Counter
from pathlib import Path

from Aevolve.core.io import atomic_json, file_hash, freeze, read, stable_hash
from Aevolve.data.diversity import canonical


def select(spec, checkpoint_root):
    root = spec.run_root
    rule = read(root / "selection_rule.json")
    pool = read(root / "candidate_pool.json")
    assert file_hash(root / "candidate_pool.json") == rule["source_pool_sha256"]
    assert (
        file_hash(root / "calibration/scores.json")
        == read(root / "calibration/complete.json")["scores_sha256"]
    )
    # Project calibration-only values before selection. No measurement access below.
    cal = {r["problem_id"]: r["calibration_k"] for r in read(root / "calibration/scores.json")}
    bank = {r["problem_id"]: r for r in pool}
    assert bank.keys() == cal.keys()
    frozen = {arm: read(root / f"old_{arm}_source_manifest.json") for arm in ["medium", "hard"]}
    target = Counter(
        bank[q["problem_id"]].get("primary_feature", "UNKNOWN") for q in frozen["medium"]["samples"]
    )
    benchmark = read(root / "benchmarks1100.json")
    protected = {canonical(q["problem"]) for q in benchmark}
    assert not protected & {canonical(q["problem"]) for q in pool}
    receipts = {}
    for arm, eligible_counts in rule["arms"].items():
        eligible = [q for q in pool if cal[q["problem_id"]] in eligible_counts]
        parents = Counter(q.get("parent_id", q["problem_id"].split(":")[0]) for q in eligible)
        capacity = sum(min(rule["parent_cap"], n) for n in parents.values())
        n = min(rule["target_rows"], capacity)
        assert n > 0
        rows = []
        ids = set()
        counts = Counter()
        skills = Counter()
        while len(rows) < n:

            def rank(q):
                skill = q.get("primary_feature", "UNKNOWN")
                deficit = target[skill] * (len(rows) + 1) / sum(target.values()) - skills[skill]
                return (-deficit, stable_hash([rule["seed"], arm, q["problem_id"]]))

            q = min(
                (
                    q
                    for q in eligible
                    if q["problem_id"] not in ids
                    and counts[q.get("parent_id", q["problem_id"].split(":")[0])] < rule["parent_cap"]
                ),
                key=rank,
            )
            rows.append(q)
            ids.add(q["problem_id"])
            counts[q.get("parent_id", q["problem_id"].split(":")[0])] += 1
            skills[q.get("primary_feature", "UNKNOWN")] += 1
        freeze(root / "selected" / f"{arm}.json", rows)
        # All training settings match the old-label arms, including single-rank accum4.
        template = read(
            root
            / "training_runs"
            / ("basecal_medium250" if arm.endswith("medium") else "basecal_hard250")
            / "manifest.json"
        )
        m = copy.deepcopy(template)
        m["samples"] = [
            {k: q[k] for k in ["problem_id", "problem", "expected_answer", "teacher_solution"]} for q in rows
        ]
        steps = math.ceil(n / 4)
        m["training"].update(
            max_steps=steps * max(spec.epochs), model_checkpoint_steps=[steps * e for e in spec.epochs]
        )
        m["source_verified_sha256"] = file_hash(root / "candidate_pool.json")
        m["dataset_provenance"] = dict(
            difficulty_arm="MEDIUM" if arm.endswith("medium") else "HARD",
            calibration_model=m["model"],
            calibration_counts=eligible_counts,
            selection_measurement_unused=True,
            new_generation_used=False,
            quality_admission_path=str(root / "candidate_pool.json"),
            quality_admission_sha256=file_hash(root / "candidate_pool.json"),
            selection_path=str(root / "selected" / f"{arm}.json"),
            selection_sha256=file_hash(root / "selected" / f"{arm}.json"),
            selection_rule_sha256=file_hash(root / "selection_rule.json"),
            scores_sha256=file_hash(root / "calibration/scores.json"),
            historical_generation_demo_dedup_and_family_provenance_preserved=True,
        )
        out = Path(checkpoint_root) / root.name / arm / "training"
        run = stable_hash(
            dict(arm=arm, model=m["model"], training=m["training"], samples=m["samples"], output=str(out))
        )
        m["enhanced_run"] = dict(run_id=run, training_directory=str(out), fresh_base_optimizer_scheduler=True)
        freeze(root / "training_runs" / arm / "manifest.json", m)
        receipts[arm] = dict(
            selected=n,
            eligible=len(eligible),
            parent_capped_capacity=capacity,
            max_parent=max(counts.values()),
            skills=dict(skills),
            cal8_histogram=dict(Counter(cal[q["problem_id"]] for q in rows)),
            selection_measurement_used=False,
        )
    freeze(root / "selection_receipt.json", receipts)
    atomic_json(
        root / "selection_complete.json",
        dict(status="COMPLETE", at=time.time(), receipt_sha256=file_hash(root / "selection_receipt.json")),
    )
