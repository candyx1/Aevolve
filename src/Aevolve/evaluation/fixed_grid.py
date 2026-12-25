"""Audit fixed stochastic grids and compare paired question accuracies.

Historical exports are read as historical evidence, never relabeled as new
shared-runner caches. Reuse requires matching numerical signatures and exact
question/gold/seed grids. No model, HTTP, or optional numeric imports at import.
"""

from collections import Counter, defaultdict
from pathlib import Path

from Aevolve.core.io import file_hash, jsonl, read, stable_hash

NUMERICAL_FIELDS = (
    "numerical_protocol",
    "worker_sha256",
    "guard_sha256",
    "stable_adapter_sha256",
    "hf_overrides",
    "max_model_len",
    "max_tokens",
    "enforce_eager",
    "enable_prefix_caching",
)


def numerical_signature(contract):
    keys = ("temperature", "top_p", "max_new_tokens", "max_model_length", "seed_formula")
    if any(k not in contract for k in keys) or any(k not in contract["model"] for k in NUMERICAL_FIELDS):
        raise ValueError("Incomplete numerical protocol; reuse is not established")
    return dict(
        sampling={k: contract[k] for k in keys}, model={k: contract["model"][k] for k in NUMERICAL_FIELDS}
    )


def validate_grid(records, questions, seeds, *, model_identity):
    lookup = {q["question_id"]: q for q in questions}
    if not lookup or len(lookup) != len(questions):
        raise ValueError("Empty or duplicate question IDs")
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or list(seeds) != sorted(set(seeds)):
        raise ValueError("Invalid fixed seed grid")
    expected = {(q, s) for q in lookup for s in seeds}
    observed = [(r["question_id"], r["seed_index"]) for r in records]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Incomplete or duplicate fixed-grid trials")
    for row in records:
        question = lookup[row["question_id"]]
        if (
            row["model_identity"] != model_identity
            or row["stream"] != "measurement"
            or type(row["correct"]) not in (bool, int)
            or row["correct"] not in (0, 1)
            or row["expected_answer"] != question["expected_answer"]
            or row["cohort"] != question["cohort"]
            or row["seed"] != 20261020 + row["seed_index"] * 1000003
        ):
            raise ValueError("Changed model, gold, cohort, correctness or seed")
        if not all(
            row.get(k) for k in ("raw_request_hash", "raw_response_sha256", "generated_token_ids_sha256")
        ):
            raise ValueError("Missing physical response/token provenance")
    grouped = defaultdict(list)
    for row in records:
        grouped[row["question_id"]].append(int(row["correct"]))
    return {q: sum(values) / len(seeds) for q, values in grouped.items()}


def _same_questions(actual, expected):
    fields = ("problem", "expected_answer", "cohort")
    a = {q["question_id"]: tuple(q[k] for k in fields) for q in actual}
    b = {q["question_id"]: tuple(q[k] for k in fields) for q in expected}
    if len(a) != len(actual) or a != b:
        raise ValueError("Export questions differ from requested question/gold/cohort set")


def read_export(directory, questions, seeds):
    """Read shared points, audited historical unions, or completed shard unions."""
    directory = Path(directory)
    binding = dict(directory=str(directory))
    if (directory / "payload.json").exists():
        from .records import verified_records

        payload, records = verified_records(directory)
        _same_questions(read(payload["questions"]), questions)
        protocol = read(directory / "main/evaluations/stage" / payload["label"] / "protocol.json")
        if protocol["payload_sha256"] != stable_hash(payload):
            raise ValueError("Shared contract/payload binding changed")
        done = read(directory / "main/complete.json")
        if done["protocol_sha256"] != file_hash(
            directory / "main/evaluations/stage" / payload["label"] / "protocol.json"
        ) or done["graded_records_sha256"] != file_hash(directory / "main/graded_records.jsonl"):
            raise ValueError("Shared graded contract changed")
        binding.update(
            layout="shared_point",
            records_sha256=file_hash(directory / "main/graded_records.jsonl"),
            complete_sha256=file_hash(directory / "complete.json"),
        )
    elif (directory / "comparison_complete.json").exists():
        done = read(directory / "comparison_complete.json")
        record_file = directory / "final_graded_records.jsonl"
        summary = directory / "comparison_summary.json"
        if (
            not done["grading_complete"]
            or done["records_sha256"] != file_hash(record_file)
            or done["summary_sha256"] != file_hash(summary)
        ):
            raise ValueError("Historical comparison completion hashes changed")
        plan = read(directory / "evaluation_plan.json")
        values = []
        contracts = []
        for source in read(summary)["source_exports"]:
            for key in ("records", "protocol", "questions", "marker"):
                if file_hash(source[key]) != source[key + "_sha256"]:
                    raise ValueError("Historical shard binding changed: " + key)
            contract = read(source["protocol"])
            part = read(source["questions"])
            lookup = {q["question_id"]: q for q in questions}
            _same_questions(part, [lookup[q["question_id"]] for q in part])
            contracts.append(contract)
            values.extend(jsonl(source["records"]))
        if not contracts or any(
            numerical_signature(c) != numerical_signature(contracts[0]) for c in contracts
        ):
            raise ValueError("Mixed numerical protocols in shard union")
        protocol = contracts[0]
        if protocol["model"]["identity"] != plan["model_identity"]:
            raise ValueError("Historical comparison model changed")
        records = list(jsonl(record_file))
        if sorted(values, key=lambda r: (r["question_id"], r["seed_index"])) != sorted(
            records, key=lambda r: (r["question_id"], r["seed_index"])
        ):
            raise ValueError("Historical final export differs from source shards")
        binding.update(
            layout="historical_shard_union",
            records_sha256=file_hash(record_file),
            complete_sha256=file_hash(directory / "comparison_complete.json"),
        )
    else:
        done = read(directory / "complete.json")
        record_file = directory / "graded_records.jsonl"
        protocol_file = directory / "protocol.json"
        if not protocol_file.exists():
            matches = list((directory / "evaluations/stage").glob("*/protocol.json"))
            if len(matches) != 1:
                raise ValueError("Expected exactly one bound historical protocol")
            protocol_file = matches[0]
        if (
            not done["grading_complete"]
            or done["protocol_sha256"] != file_hash(protocol_file)
            or done["graded_records_sha256"] != file_hash(record_file)
        ):
            raise ValueError("Historical export completion hashes changed")
        protocol = read(protocol_file)
        inputs = directory / "inputs/questions.json"
        if inputs.exists():
            if protocol["questions_sha256"] != file_hash(inputs):
                raise ValueError("Historical input bytes changed")
            _same_questions(read(inputs), questions)
        else:
            # Historical merged BASE/E5 use a file-bound question universe.
            if not protocol.get("sources"):
                raise ValueError("Unbound historical question universe")
            union = {}
            for source in protocol["sources"]:
                for key in ("questions", "protocol", "records", "marker"):
                    if file_hash(source[key]) != source[key + "_sha256"]:
                        raise ValueError("Historical source changed: " + key)
                for q in read(source["questions"]):
                    previous = union.setdefault(q["question_id"], q)
                    _same_questions([q], [previous])
            _same_questions([union[q["question_id"]] for q in questions], questions)
        records = list(jsonl(record_file))
        binding.update(
            layout="historical_export",
            records_sha256=file_hash(record_file),
            complete_sha256=file_hash(directory / "complete.json"),
        )
    rates = validate_grid(records, questions, seeds, model_identity=protocol["model"]["identity"])
    binding.update(
        model_identity=protocol["model"]["identity"],
        numerical_signature=numerical_signature(protocol),
        observations=len(records),
        independently_new_observations=0,
    )
    return rates, binding


def component_scores(rates, questions):
    counts = Counter(q["cohort"] for q in questions)
    if set(counts) != {"math500", "omni600"} or set(rates) != {q["question_id"] for q in questions}:
        raise ValueError("Expected the same MATH/OMNI question universe")
    scores = {
        c: sum(rates[q["question_id"]] for q in questions if q["cohort"] == c) / counts[c] for c in counts
    }
    scores["combined_500_600"] = (5 * scores["math500"] + 6 * scores["omni600"]) / 11
    return scores


def paired_contrast(candidate, reference, questions, *, draws=2000, seed=20261031):
    """Paired question bootstrap within each dataset; fixed K, weights 5:6."""
    import numpy as np

    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be positive")
    if set(candidate) != set(reference) or set(candidate) != {q["question_id"] for q in questions}:
        raise ValueError("Paired comparisons require identical questions")
    rng = np.random.default_rng(seed)
    results = []
    means = []
    for cohort in ("math500", "omni600"):
        ids = sorted(q["question_id"] for q in questions if q["cohort"] == cohort)
        if not ids:
            raise ValueError("Missing MATH or OMNI stratum")
        delta = np.array([candidate[q] - reference[q] for q in ids])
        results.append(delta[rng.integers(0, len(ids), size=(draws, len(ids)))].mean(axis=1))
        means.append(delta.mean())
    return dict(
        delta_pp=float(100 * (5 * means[0] + 6 * means[1]) / 11),
        paired_stratified_question_bootstrap_ci95_pp=(
            100 * np.quantile((5 * results[0] + 6 * results[1]) / 11, [0.025, 0.975])
        ).tolist(),
        draws=draws,
        unit="question within dataset; fixed model/seed grid; no training-seed uncertainty",
    )
