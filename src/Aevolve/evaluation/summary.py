from collections import Counter

from Aevolve.core.io import file_hash, read
from Aevolve.orchestration.inspection import benchmark_questions
from Aevolve.protocols.common.baselines import baseline_records

from .metrics import benchmark_scores
from .records import check_records, require, verified_records


def summary(spec, labels=None):
    questions = benchmark_questions(spec)
    baseline = benchmark_scores(baseline_records(spec, questions), questions)
    known = {p["label"]: p for p in spec.points()}
    if labels is not None:
        require(
            len(labels) == len(set(labels)) and set(labels) <= known.keys(),
            "Unknown or duplicate requested labels",
        )
    selected = list(known) if labels is None else labels
    scores = [dict(model=spec.baseline_label, arm="initial", epoch=0, scores=baseline)]
    difficulty_rows = []
    missing = []
    verified = []
    for label in selected:
        point = known[label]
        folder = spec.storage_root / "evaluation" / label
        if not (folder / "complete.json").is_file():
            missing.append(label)
            continue
        payload, rows = verified_records(folder)
        require(
            all(payload[k] == point[k] for k in ("label", "arm", "epoch", "kind")),
            "Payload differs from configured point",
        )
        export_path = spec.run_root / "export_receipts" / point["arm"] / f"E{point['epoch']}.json"
        export = read(export_path)
        require(
            file_hash(export_path) == payload["export_receipt_sha256"]
            and export["model_identity"] == payload["model_identity"],
            "Export differs from configured study",
        )
        point_questions = read(payload["questions"])
        require(
            isinstance(point_questions, list) and bool(point_questions),
            "Point questions must be a nonempty list",
        )
        if point["kind"] == "benchmark":
            require(
                point_questions == questions, "Point benchmark questions differ from configured questions"
            )
        else:
            manifest = read(spec.manifest_path(point["arm"]))
            require(
                {q["question_id"] for q in point_questions} == {q["problem_id"] for q in manifest["samples"]},
                "Difficulty rows differ from frozen training rows",
            )
            samples = {q["problem_id"]: q for q in manifest["samples"]}
            require(
                all(
                    all(q[k] == samples[q["question_id"]][k] for k in ("problem", "expected_answer"))
                    for q in point_questions
                ),
                "Difficulty statements or answers differ from training",
            )
        check_records(
            rows,
            point_questions,
            difficulty=point["kind"] == "difficulty",
            label=label,
            model_identity=payload["model_identity"],
        )
        if point["kind"] == "benchmark":
            values = benchmark_scores(rows, questions)
            scores.append(
                dict(
                    model=label.removesuffix("_benchmark"),
                    arm=point["arm"],
                    epoch=point["epoch"],
                    scores=values,
                    gain_from_initial_pp={k: 100 * (values[k] - baseline[k]) for k in values},
                )
            )
        else:
            counts = Counter()
            for row in rows:
                counts[row["question_id"], row["stream"]] += row["correct"]
            for stream in ("calibration", "measurement"):
                bins = Counter(
                    "ZERO" if k == 0 else "HARD" if k <= 2 else "MEDIUM" if k <= 6 else "EASY"
                    for q in point_questions
                    for k in [counts[q["question_id"], stream]]
                )
                difficulty_rows.append(
                    dict(
                        arm=point["arm"],
                        epoch=point["epoch"],
                        stream=stream,
                        questions=len(point_questions),
                        bins=dict(bins),
                        accuracy=sum(counts[q["question_id"], stream] for q in point_questions)
                        / (8 * len(point_questions)),
                    )
                )
        verified.append(dict(label=label, complete_sha256=file_hash(folder / "complete.json")))
    return dict(
        study=spec.name,
        status="VERIFIED_DESCRIPTIVE_SUMMARY",
        expected_points=spec.expected_points,
        requested_points=len(selected),
        verified_points=verified,
        missing_points=missing,
        benchmark_scores=scores,
        difficulty_distributions=difficulty_rows,
        historical_baseline_reused=spec.baseline_mode == "historical_common368_e1",
        final_scientific_report=False,
        observation="Existing published responses only; no new inference or statistical completion claim",
    )
