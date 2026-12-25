from Aevolve.core.io import atomic_json, jsonl


def replay_receipt(main, repeat, destination, *, expected_count=16):
    original = {
        (r["question_id"], r["stream"], r["seed_index"]): r for r in jsonl(main / "graded_records.jsonl")
    }
    repeated = list(jsonl(repeat / "graded_records.jsonl"))
    assert len(repeated) == expected_count > 0
    differences = []
    for b in repeated:
        a = original[(b["question_id"], b["stream"], b["seed_index"])]
        changed = {
            k: [a[k], b[k]]
            for k in [
                "generated_token_ids_sha256",
                "generated_token_count",
                "raw_request_hash",
                "correct",
                "strict_correct",
                "predicted_answer",
            ]
            if a[k] != b[k]
        }
        if changed:
            differences.append(dict(question_id=b["question_id"], changed=changed))
    passed = "PASS_16_EXACT_TOKEN_REPLAY" if expected_count == 16 else "PASS_EXACT_TOKEN_REPLAY"
    atomic_json(
        destination,
        dict(status=passed if not differences else "FAIL", compared=expected_count, differences=differences),
    )
    if differences:
        raise RuntimeError("New checkpoint numerical replay failed")
