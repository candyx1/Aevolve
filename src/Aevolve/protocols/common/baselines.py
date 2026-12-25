from Aevolve.core.io import file_hash, jsonl, read
from Aevolve.evaluation.records import check_records, require, verified_records


def baseline_records(spec, questions):
    if spec.baseline_mode == "published_point":
        payload, rows = verified_records(spec.baseline_directory)
        require(
            payload["label"] == spec.baseline_label and payload["kind"] == "benchmark",
            "Wrong baseline payload",
        )
        initial = read(spec.run_root / "initial_checkpoint_audit.json")
        require(
            payload["model_identity"] == initial["model_identity"],
            "Baseline initialization differs from study",
        )
        check_records(rows, questions, label=payload["label"], model_identity=payload["model_identity"])
    else:
        path = spec.baseline_directory / "main/graded_records.jsonl"
        done = read(spec.baseline_directory / "main/complete.json")
        digest = file_hash(path)
        require(
            done.get("grading_complete") is True and done["graded_records_sha256"] == digest,
            "Unverified historical baseline",
        )
        checks = [
            ("baseline_final_reuse_audit.json", "PASS_128_HISTORICAL_MATCH_AND_16_EXACT_REPLAY"),
            (
                "baseline_cross_allocation_token_receipt.json",
                "PASS_ALL128_REQUESTS_AND_EXACT_GENERATED_TOKENS",
            ),
        ]
        for name, state in checks:
            receipt = read(spec.run_root / name)
            require(
                receipt["status"] == state and receipt["source_graded_records_sha256"] == digest,
                "Historical baseline reuse receipt differs",
            )
        rows = list(jsonl(path))
        require(len(rows) == done["trials"], "Historical baseline trial count differs")
        check_records(rows, questions, label=spec.baseline_label)
    return rows
