"""Shared COMMON descriptive report and frozen paired family/seed bootstrap."""

import csv
import itertools
from pathlib import Path

from Aevolve.core.io import atomic_json, file_hash, read
from Aevolve.orchestration.inspection import benchmark_questions
from Aevolve.protocols.common.analysis import analysis_plan
from Aevolve.protocols.common.baselines import baseline_records

from .records import verified_records
from .summary import summary


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def report(spec, families_path, output, *, draws=20000, plots=False):
    import numpy as np

    from Aevolve.protocols.common.audit import audit_inputs

    from .statistics import paired_bootstrap
    from .trajectories import trajectories

    if type(draws) is not int or draws < 2:
        raise ValueError("Bootstrap draws must be at least two")
    verified = summary(spec)
    datasets = audit_inputs(spec)
    plan, primary = analysis_plan(spec)
    questions = benchmark_questions(spec)
    families = read(families_path)
    if not {q["question_id"] for q in questions} <= families.keys() or any(
        not isinstance(families[q["question_id"]], str) or not families[q["question_id"]] for q in questions
    ):
        raise ValueError("Explicit frozen family map required for every benchmark question")

    def array(rows):
        by = {(r["question_id"], r["seed_index"]): r["correct"] for r in rows}
        return np.array([[int(by[q["question_id"], seed]) for seed in range(8, 16)] for q in questions])

    arrays = {spec.baseline_label: array(baseline_records(spec, questions))}
    meta = {spec.baseline_label: dict(arm="initial", epoch=0)}
    hashes = {}
    diagnostics = []
    for point in verified["verified_points"]:
        if not point["label"].endswith("_benchmark"):
            continue
        folder = spec.storage_root / "evaluation" / point["label"]
        payload, records = verified_records(folder)
        name = point["label"].removesuffix("_benchmark")
        arrays[name] = array(records)
        meta[name] = dict(arm=payload["arm"], epoch=payload["epoch"])
        hashes[point["label"]] = point["complete_sha256"]
        diagnostics.append(
            dict(
                model=name,
                draws=len(records),
                mean_output_tokens=sum(r["generated_token_count"] for r in records) / len(records),
                length_capped=sum(r["finish_reason"] == "length" for r in records),
                empty_answer=sum(not str(r.get("predicted_answer", "")).strip() for r in records),
            )
        )
    scores = []
    estimates = {}
    for label, values in arrays.items():
        estimates[label] = {}
        for cohort in ("math500", "omni600", "ALL"):
            mask = np.array([cohort == "ALL" or q["cohort"] == cohort for q in questions])
            value = float(values[mask].mean())
            estimates[label][cohort] = value
            scores.append(
                dict(
                    model=label,
                    **meta[label],
                    cohort=cohort,
                    questions=int(mask.sum()),
                    draws=int(mask.sum() * 8),
                    correct=int(values[mask].sum()),
                    accuracy=value,
                    gain_from_initial_pp=100 * (value - arrays[spec.baseline_label][mask].mean()),
                )
            )
    peaks = []
    for arm in spec.arms:
        candidates = [label for label in arrays if meta[label]["arm"] == arm]
        if candidates:
            label = max(candidates, key=lambda name: estimates[name]["ALL"])
            peaks.append(
                dict(
                    arm=arm,
                    model=label,
                    epoch=meta[label]["epoch"],
                    math500=estimates[label]["math500"],
                    omni600=estimates[label]["omni600"],
                    combined=estimates[label]["ALL"],
                    gain_pp=100 * (estimates[label]["ALL"] - estimates[spec.baseline_label]["ALL"]),
                    interpretation="Exploratory observed peak, not proven ceiling",
                )
            )
    boot = paired_bootstrap(arrays, questions, families, draws)
    comparisons = []
    missing = []

    def contrast(left, right, primary=False):
        if left not in arrays or right not in arrays:
            missing.append(dict(left=left, right=right, primary=primary))
            return
        for cohort in ("math500", "omni600", "ALL"):
            low, high = np.quantile(100 * (boot[left][cohort] - boot[right][cohort]), [0.025, 0.975])
            comparisons.append(
                dict(
                    left=left,
                    right=right,
                    cohort=cohort,
                    gain_pp=100 * (estimates[left][cohort] - estimates[right][cohort]),
                    ci95_low_pp=float(low),
                    ci95_high_pp=float(high),
                    primary=primary,
                    multiplicity_adjusted=False,
                )
            )

    for label in arrays:
        if label != spec.baseline_label:
            contrast(label, spec.baseline_label)
    for left, right in primary:
        contrast(left, right, True)
    for arm in spec.arms:
        contrast(arm + "_E10", arm + "_E8")
    for left, right in itertools.combinations(peaks, 2):
        contrast(left["model"], right["model"])
    difficulty = trajectories(spec, {p["label"] for p in verified["verified_points"]})
    output = Path(output)
    assets = output.parent / output.stem
    assets.mkdir(parents=True, exist_ok=True)
    tables = {
        "benchmark_scores": scores,
        "output_diagnostics": diagnostics,
        "observed_peaks": peaks,
        "paired_contrasts": comparisons,
        "difficulty_distributions": difficulty["distributions"],
        "difficulty_per_question": difficulty["per_item"],
        "difficulty_transitions_from_initial": difficulty["transitions"],
        "fixed_initial_bin_independent_trajectories": difficulty["subgroups"],
    }
    for name, rows in tables.items():
        write_csv(assets / (name + ".csv"), rows)
    if plots:
        from .plots import plot

        plot(spec, scores, difficulty["distributions"], assets)
    result = dict(
        **verified,
        dataset_audit=datasets,
        paired_bootstrap=comparisons,
        missing_contrasts=missing,
        observed_peaks=peaks,
        bootstrap_draws=draws,
        bootstrap_seed=20261027,
        bootstrap_draws_override=draws != plan["bootstrap"]["draws"],
        analysis_plan_sha256=file_hash(spec.run_root / "analysis_plan.json"),
        family_map_sha256=file_hash(families_path),
        source_complete_sha256=hashes,
        outputs={p.name: file_hash(p) for p in assets.iterdir() if p.is_file()},
        statistical_scope="Paired family/seed intervals; one training seed; no multiplicity or equivalence/ceiling claim",
    )
    atomic_json(output, result)
    return result
