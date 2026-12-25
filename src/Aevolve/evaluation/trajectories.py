"""Fixed-item CAL8/MEASURE8 distributions and baseline-bin trajectories."""

from collections import Counter

from Aevolve.core.io import file_hash, jsonl, read

BINS = ("ZERO", "HARD", "MEDIUM", "EASY")


def bin_name(k):
    if type(k) is not int or not 0 <= k <= 8:
        raise ValueError("Difficulty count must be an integer in [0,8]")
    return "ZERO" if k == 0 else "HARD" if k <= 2 else "MEDIUM" if k <= 6 else "EASY"


def trajectories(spec, verified_points):
    path = spec.run_root / "calibration/scores.json"
    if file_hash(path) != read(spec.run_root / "calibration/complete.json")["scores_sha256"]:
        raise ValueError("Initial calibration changed")
    initial = {r["problem_id"]: r for r in read(path)}
    difficulty = {}
    for arm in spec.arms:
        manifest = read(spec.manifest_path(arm))
        difficulty[arm, 0] = {
            q["problem_id"]: {
                stream + "_k": initial[q["problem_id"]][stream + "_k"]
                for stream in ("calibration", "measurement")
            }
            for q in manifest["samples"]
        }
    for point in spec.points():
        if point["kind"] != "difficulty" or point["label"] not in verified_points:
            continue
        rows = list(jsonl(spec.storage_root / "evaluation" / point["label"] / "main/graded_records.jsonl"))
        counts = Counter()
        for row in rows:
            counts[row["question_id"], row["stream"]] += row["correct"]
        ids = difficulty[point["arm"], 0]
        difficulty[point["arm"], point["epoch"]] = {
            qid: {stream + "_k": counts[qid, stream] for stream in ("calibration", "measurement")}
            for qid in ids
        }
    distributions = []
    transitions = []
    per_item = []
    subgroups = []
    for (arm, epoch), items in sorted(difficulty.items()):
        for stream in ("calibration", "measurement"):
            values = [r[stream + "_k"] for r in items.values()]
            hist = Counter(values)
            bins = Counter(bin_name(k) for k in values)
            distributions.append(
                dict(
                    arm=arm,
                    epoch=epoch,
                    stream=stream,
                    questions=len(items),
                    accuracy=sum(values) / (8 * len(items)),
                    **{b: bins[b] for b in BINS},
                    **{f"k{k}": hist[k] for k in range(9)},
                )
            )
        baseline = difficulty[arm, 0]
        for qid, r in items.items():
            per_item.append(
                dict(
                    arm=arm,
                    epoch=epoch,
                    problem_id=qid,
                    calibration_k=r["calibration_k"],
                    measurement_k=r["measurement_k"],
                    calibration_bin=bin_name(r["calibration_k"]),
                    measurement_bin=bin_name(r["measurement_k"]),
                    initial_calibration_bin=bin_name(baseline[qid]["calibration_k"]),
                )
            )
        for name in BINS:
            selected = [qid for qid in items if bin_name(baseline[qid]["calibration_k"]) == name]
            if selected:
                subgroups.append(
                    dict(
                        arm=arm,
                        epoch=epoch,
                        initial_calibration_bin=name,
                        questions=len(selected),
                        independent_accuracy=sum(items[qid]["measurement_k"] for qid in selected)
                        / (8 * len(selected)),
                    )
                )
        counts = Counter(
            (bin_name(baseline[qid]["calibration_k"]), bin_name(r["calibration_k"]))
            for qid, r in items.items()
        )
        for (before, after), count in sorted(counts.items()):
            transitions.append(
                dict(arm=arm, epoch=epoch, initial_bin=before, current_bin=after, questions=count)
            )
    return dict(distributions=distributions, transitions=transitions, per_item=per_item, subgroups=subgroups)
