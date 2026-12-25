from Aevolve.core.io import stable_hash


def measurement_seeds(payload):
    """Explicit measurement grid, with historical K8 as the default."""
    values = payload.get("seed_indices", list(range(8, 16)))
    if (
        not isinstance(values, list)
        or not values
        or any(type(s) is not int or s < 0 for s in values)
        or values != sorted(set(values))
    ):
        raise ValueError("seed_indices must be sorted unique nonnegative integers")
    if "seed_indices" in payload and payload["kind"] not in {"benchmark", "probe"}:
        raise ValueError("An explicit measurement grid requires a benchmark or probe point")
    return values


def point_streams(payload):
    streams = [("measurement", measurement_seeds(payload))]
    if payload["kind"] == "difficulty":
        streams.insert(0, ("calibration", list(range(8))))
    return streams


def point_tasks(rows, payload, *, repeat=False):
    if "seed_indices" not in payload:
        profile = (
            ("K8_REPEAT_LAST" if repeat else "K8_MEASUREMENT_ONLY")
            if payload["kind"] == "benchmark"
            else ("stable_repeat" if repeat else "stable_k8_cal8")
        )
        return (benchmark_tasks if payload["kind"] == "benchmark" else tasks)(rows, "student", profile)
    seeds = measurement_seeds(payload)
    if any(q.get("evaluation_role") for q in rows):
        raise ValueError("Fixed stochastic grids must not silently use greedy decoding")
    return sorted(
        [
            dict(row=q, question_id=q["question_id"], stream="measurement", seed_index=s, greedy=False)
            for q in rows
            for s in (seeds[-1:] if repeat else seeds)
        ],
        key=lambda t: (t["seed_index"], stable_hash(t["question_id"])),
    )


def tasks(rows, mode, sampling_profile):
    if sampling_profile not in ["stable_k8_cal8", "stable_k8_cal2", "stable_repeat"]:
        raise ValueError(sampling_profile)
    result = []
    for row in rows:
        greedy = row.get("evaluation_role") == "benchmark" or mode == "benchmark"
        streams = (
            {"measurement": [0]}
            if greedy
            else {"measurement": [15]}
            if sampling_profile == "stable_repeat"
            else {
                "calibration": list(range(8 if sampling_profile == "stable_k8_cal8" else 2)),
                "measurement": list(range(8, 16)),
            }
        )
        for stream, seeds in streams.items():
            for index in seeds:
                result.append(
                    dict(
                        row=row,
                        question_id=row["question_id"],
                        stream=stream,
                        seed_index=index,
                        greedy=greedy,
                    )
                )
    return sorted(result, key=lambda t: (t["seed_index"], stable_hash(t["question_id"])))


def benchmark_tasks(rows, mode, sampling_profile):
    assert mode in ["base", "student"]
    assert sampling_profile in ["K8_MEASUREMENT_ONLY", "K8_REPEAT_LAST"]
    result = []
    for row in rows:
        assert row.get("evaluation_role") != "benchmark", "K8 must not silently use greedy decoding"
        seeds = [15] if sampling_profile == "K8_REPEAT_LAST" else list(range(8, 16))
        for s in seeds:
            result.append(
                dict(
                    row=row, question_id=row["question_id"], stream="measurement", seed_index=s, greedy=False
                )
            )
    return sorted(result, key=lambda t: (t["seed_index"], stable_hash(t["question_id"])))
