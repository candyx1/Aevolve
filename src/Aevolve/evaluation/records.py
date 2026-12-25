from pathlib import Path

from Aevolve.core.io import file_hash, jsonl, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_records(folder):
    folder = Path(folder)
    done = read(folder / "complete.json")
    payload = read(folder / "payload.json")
    records = folder / "main/graded_records.jsonl"
    require(done.get("status") == "COMPLETE", "Point is not COMPLETE")
    for path, expected in [
        (folder / "payload.json", done["payload_sha256"]),
        (records, done["graded_records_sha256"]),
        (folder / "scores.json", done["scores_sha256"]),
    ]:
        require(file_hash(path) == expected, "Changed published file: " + str(path))
    replay = read(folder / "replay_receipt.json")
    require(
        replay["status"] in {"PASS_16_EXACT_TOKEN_REPLAY", "PASS_EXACT_TOKEN_REPLAY"}, "Exact replay missing"
    )
    if "compared" in replay:
        require(replay["compared"] == len(read(folder / "repeat16.json")), "Replay coverage changed")
    else:
        require(replay["status"] == "PASS_16_EXACT_TOKEN_REPLAY", "Small-probe replay count missing")
    require(
        read(folder / "actual_wire_audit.json")["status"]
        == "PASS_ALL_ACTUAL_HTTP_BODIES_ROUTES_AND_TOKEN_IDS",
        "Wire audit missing",
    )
    require(
        file_hash(payload["questions"]) == payload["source_sha256"][payload["questions"]],
        "Questions differ from frozen payload",
    )
    rows = list(jsonl(records))
    require(len(rows) == done["observations"], "Published observation count differs")
    return payload, rows


def check_records(
    rows, questions, *, difficulty=False, label=None, model_identity=None, measurement_seeds=None
):
    ids = {q["question_id"] for q in questions}
    require(len(ids) == len(questions), "Duplicate question IDs")
    streams = [("measurement", range(8, 16) if measurement_seeds is None else measurement_seeds)]
    if difficulty:
        streams.insert(0, ("calibration", range(8)))
    expected = {(qid, stream, seed) for qid in ids for stream, seeds in streams for seed in seeds}
    actual = [(r["question_id"], r["stream"], r["seed_index"]) for r in rows]
    require(
        len(actual) == len(set(actual)) and set(actual) == expected, "Incomplete or duplicate logical trials"
    )
    lookup = {q["question_id"]: q for q in questions}
    for row in rows:
        require(type(row["correct"]) is bool, "correct must be an explicit boolean")
        require(row["cohort"] == lookup[row["question_id"]]["cohort"], "Question cohort changed")
        if label is not None:
            require(row["label"] == label, "Wrong evaluation label")
        if model_identity is not None:
            require(row["model_identity"] == model_identity, "Mixed model identities")
