"""Budgeted R5 trace-only replay: fixed R4 candidates, independent train calibration."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time
from contextlib import nullcontext

import httpx

from .client import DeepSeekClient
from .contracts import SolverConfig, canonical_problem, stable_hash
from .difficulty_calibration import DifficultyCalibrator, calibration_fingerprint, COMPLETION_VERSION, TEACHER_PROTOCOL
from .difficulty_trace import CandidateUtilityTrace, difficulty_trace, completion_and_kbu, aggregate_difficulty, diagnostic_category
from .equivalence import compare_answers, parse_exact_rational
from .parsing import parse_solve
from .store import Store
from .utility import atomic_json, cached_post


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_calibration(rows, excluded, count, seed):
    seen = set(excluded)
    eligible = []
    for row in rows:
        problem = canonical_problem(row["problem"])
        if problem in seen or row.get("source_split") != "train" or row.get("level") not in (2, 3, 4, 5):
            continue
        if row.get("answer_type") not in ("INTEGER", "RATIONAL") or not row.get("solution"):
            continue
        try:
            parse_exact_rational(row["gold_answer"], row["answer_type"])
        except (ValueError, ZeroDivisionError):
            continue
        seen.add(problem)
        eligible.append(row)
    random.Random(seed).shuffle(eligible)
    if len(eligible) < count:
        raise ValueError(f"only {len(eligible)} eligible calibration rows; requested {count}")
    return eligible[:count]


def teacher_config(source):
    gold, settings = source["gold"], source["settings"]
    return SolverConfig(base_url=settings["gold_api_base"], model=gold["model"],
        reasoning_effort=gold["reasoning_effort"], max_tokens=gold["max_tokens"],
        provider_epoch=settings["provider_epoch"], concurrency=8, transport_retries=0,
        request_timeout_seconds=300.0, role_deadline_seconds=330.0,
        max_http_attempts_per_run=1000)


def label_key(row, cfg):
    return stable_hash({"row": row, "teacher_config": cfg.model_dump(), "protocol": TEACHER_PROTOCOL})


def migrate_legacy_labels(output, selected, cfg, old_manifest):
    """Trust legacy row-only keys only when their original teacher identity matches."""
    if not old_manifest or old_manifest.get("teacher_config") != cfg.model_dump() or old_manifest.get("teacher_protocol") != TEACHER_PROTOCOL:
        return
    directory = output / "calibration_labels"
    for row in selected:
        old = directory / f"{stable_hash(row)}.json"
        new = directory / f"{label_key(row, cfg)}.json"
        if old.exists() and not new.exists():
            result = read(old)
            if result.get("input") == canonical_problem(row["problem"]) and result.get("teacher_protocol") == TEACHER_PROTOCOL:
                atomic_json(new, result)


async def prepare_labels(selected, cfg, output, seconds):
    semaphore = asyncio.Semaphore(cfg.concurrency)
    results = {}
    directory = output / "calibration_labels"
    directory.mkdir(exist_ok=True)
    for row in selected:
        key = label_key(row, cfg)
        path = directory / f"{key}.json"
        if path.exists():
            results[key] = read(path)
    if len(results) == len(selected):
        print(f"RESUME: reused all {len(selected)} Solver A results (including rejects); no API calls or API key needed.", flush=True)
        return [results[label_key(row, cfg)] for row in selected if results[label_key(row, cfg)]["status"] == "REFERENCE_MATCH"]
    print(f"Calibration cache: {len(results)}/{len(selected)} reused; {len(selected)-len(results)} pending.", flush=True)
    store = Store(output / "calibration_gold.sqlite")
    client = DeepSeekClient(cfg, store, "r5_calibration_v1")
    async def one(row):
        key = label_key(row, cfg)
        path = directory / f"{key}.json"
        if path.exists():
            results[key] = read(path)
            return
        async with semaphore:
            raw = await client.solve(row["problem"], row["answer_type"], "A")
            parsed = parse_solve(raw)
            valid = (parsed.status == "SOLVED" and raw.returned_model == cfg.model
                     and compare_answers(parsed.answer_text, row["gold_answer"], row["answer_type"]).status == "EQUIVALENT")
            result = {"source_id": row["problem_id"], "input": canonical_problem(row["problem"]),
                      "status": "REFERENCE_MATCH" if valid else "TEACHER_REJECT",
                      "teacher_protocol": TEACHER_PROTOCOL, "raw_request_key": raw.request_key,
                      "response_id": raw.response_id, "parse_reason": parsed.parse_reason}
            if valid:
                # Same canonical Solver A label construction as training_text(pair).
                answer = str(parse_exact_rational(parsed.answer_text, row["answer_type"]))
                result["output"] = parsed.solution.strip() + "\n\nFINAL_ANSWER: \\boxed{" + answer + "}"
            atomic_json(path, result)
            results[key] = result
            print(f"Calibration teacher {len(results)}/{len(selected)}: {result['status']}", flush=True)
    tasks = [asyncio.create_task(one(row)) for row in selected]
    errors = []
    try:
        done, pending = await asyncio.wait(tasks, timeout=seconds)
        for task in done:
            try:
                task.result()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}:{exc}")
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        atomic_json(output / "calibration_preparation.json", {"selected": len(selected), "finished": len(results),
            "unfinished": len(pending), "errors": errors, "http_ledger": store.snapshot("r5_calibration_v1")})
    finally:
        await client.aclose()
        store.close()
    return [results[label_key(row, cfg)] for row in selected
            if label_key(row, cfg) in results and results[label_key(row, cfg)]["status"] == "REFERENCE_MATCH"]


def raw_rollouts(parent, candidates):
    wanted = {canonical_problem(c["problem"]): c["sample_id"] for c in candidates}
    grouped = {c["sample_id"]: {} for c in candidates}
    for path in (parent / "raw_calls").glob("*.json"):
        data = read(path)
        request = data["request"]
        if "messages" not in request:
            continue
        problem = canonical_problem(request["messages"][0]["content"].rsplit("\nPlease reason", 1)[0])
        if problem not in wanted:
            continue
        trials = grouped[wanted[problem]]
        seed = request["seed"]
        if seed in trials:
            raise ValueError("duplicate rollout seed in parent cache")
        trials[seed] = data["response"]
    expected = [read(parent / "utility_manifest.json")["seed"] + j*997 for j in range(8)]
    if any(set(trials) != set(expected) for trials in grouped.values()):
        raise ValueError("parent raw rollouts incomplete")
    return {key: [trials[seed] for seed in expected] for key, trials in grouped.items()}


def measure(args, parent, labels, manifest):
    candidates = parent["results"]
    rollouts = raw_rollouts(args.parent, candidates)
    started = time.monotonic()
    saved_nll = read(args.output / "vllm_nll_results.json") if getattr(args, "nll_backend", "hf") == "vllm" else None
    with (nullcontext(None) if saved_nll else httpx.Client(timeout=300)) as http:
        if saved_nll:
            if saved_nll["status"] != "COMPLETE":
                raise ValueError("vLLM stage incomplete")
            worker = saved_nll["worker"]
            expected_rows = [{"input": c["problem"], "output": c["training_output"]} for c in candidates]
            expected_rows += [{"input": r["input"], "output": r["output"]} for r in labels]
            if saved_nll["input_hash"] != stable_hash(expected_rows):
                raise ValueError("vLLM NLL input mismatch")
        else:
            response = http.get(args.api_base.rstrip("/") + "/utility-config")
            response.raise_for_status()
            worker = response.json()
        if not worker.get("strict_supervision", worker.get("strict_gradient")) or "difficulty_metric_version" not in worker:
            raise ValueError("requires the R5 strict HF worker")
        old = parent["worker"]
        compare_keys = ["checkpoint_stat_fingerprint", "template_hash", "max_length", "seed", "parameter_dtype"]
        if not saved_nll:
            compare_keys += ["lora_rank", "lora_alpha", "lora_dropout", "target_modules", "loss", "gradient_mode"]
        for key in compare_keys:
            if worker[key] != old[key]:
                raise ValueError(f"R4/R5 supervision or target configuration mismatch: {key}")
        frozen = args.output / "worker_config.json"
        atomic_json(frozen, worker)
        def nll(row):
            if time.monotonic() - started >= args.seconds:
                raise TimeoutError("R5 forward budget exhausted; cached results are resumable")
            if saved_nll:
                return saved_nll["results"][stable_hash({"input": row["input"], "output": row["output"]})]
            cache_dir = args.nll_cache or args.output
            cache_dir.mkdir(parents=True, exist_ok=True)
            result = cached_post(http, cache_dir, args.api_base.rstrip("/") + "/nll",
                {"samples": [{"input": row["input"], "output": row["output"]}]}, worker["fingerprint"])
            if result["worker_fingerprint"] != worker["fingerprint"] or len(result["results"]) != 1:
                raise ValueError("NLL worker identity/result mismatch")
            return result["results"][0]
        # Measure candidates first, preserving raw NLL even if calibration remains unresolved.
        candidate_nll = {c["sample_id"]: nll({"input": c["problem"], "output": c["training_output"]}) for c in candidates}
        atomic_json(args.output / "candidate_raw_nll.json", candidate_nll)
        calibration_rows = []
        for i, label in enumerate(labels, 1):
            calibration_rows.append({"source_id": label["source_id"], **nll(label)})
            print(f"Calibration forward {i}/{len(labels)}", flush=True)
        atomic_json(args.output / "calibration_raw_nll.json", calibration_rows)
    values = [r["raw_gold_mean_nll"] for r in calibration_rows if r["raw_gold_mean_nll"] is not None]
    fingerprint = calibration_fingerprint(worker, labels)
    calibrator = DifficultyCalibrator.from_values(values, fingerprint) if len(values) >= 64 else None
    atomic_json(args.output / "calibration.json", {"fingerprint": fingerprint, "resolved": len(values),
        "selected": manifest["calibration_count"], "minimum": 64, "sorted_nlls": sorted(values),
        "teacher_protocol": TEACHER_PROTOCOL, "status": "RESOLVED" if calibrator else "UNRESOLVED",
        "note": "Conditional on teacher reference match and sequence fitting; report exclusion counts."})
    traces, groups = [], {}
    for c in candidates:
        completion, behavior = completion_and_kbu(rollouts[c["sample_id"]], c["answer_type"], c["gold_answer"])
        trace = CandidateUtilityTrace(candidate_id=c["sample_id"], difficulty=difficulty_trace(candidate_nll[c["sample_id"]], calibrator),
            completion=completion, gradient_alignment=c["gradient"]["gradient_alignment"],
            gold_valid=True, structure_valid=True, **behavior)
        traces.append({"slot_id": c["slot_id"], "requested_hypothesis": c["requested_hypothesis"],
                       "observed_dependency": c["observed_dependency"], "diagnosis": diagnostic_category(trace), **trace.model_dump()})
        groups.setdefault(c["requested_hypothesis"], []).append(trace)
    programs = {key: aggregate_difficulty(group) for key, group in groups.items()}
    # Real OpenEvolve artifact envelopes, addressed by exact generator fingerprint.
    from ..regenerate_schema import GeneratorProgram
    artifact_dir = args.output / "openevolve_artifacts"
    artifact_dir.mkdir(exist_ok=True)
    for hypothesis, summary in programs.items():
        program = GeneratorProgram.model_validate_json((args.seeds / f"{hypothesis}.json").read_text(encoding="utf-8"))
        atomic_json(artifact_dir / f"{program.fingerprint}.json", {"program_fingerprint": program.fingerprint,
            "r5_manifest_hash": stable_hash(manifest), "scope": "R4_FIXED_CANDIDATES_ONLY",
            "difficulty": summary, "candidate_count": len(groups[hypothesis]),
            "selection_note": "dual skill observed A_TO_B; original direction mismatches retained",
            "kbu_categories": dict(Counter(t.category for t in groups[hypothesis])),
            "gradient_mean": sum(t.gradient_alignment for t in groups[hypothesis])/len(groups[hypothesis])})
    result = {"evaluation_status": "COMPLETE" if calibrator else "DIFFICULTY_UNRESOLVED",
              "mode": "trace_only", "parent_run": str(args.parent), "manifest": manifest,
              "candidate_traces": traces, "program_traces": programs,
              "category_counts": dict(Counter(t["category"] for t in traces)),
              "combined_score_policy": "UNCHANGED; parent utility report has no combined_score",
              "formal_claims_allowed": False}
    atomic_json(args.output / "r5_result.json", result)
    print(json.dumps({"evaluation_status": result["evaluation_status"], "category_counts": result["category_counts"],
                      "calibration_resolved": len(values)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "measure"], required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--exclude-dataset", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nll-cache", type=Path, help="Reusable raw NLL cache, independent of calibration pool")
    parser.add_argument("--nll-backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--calibration-count", type=int, default=200)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--api-base", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed teacher/NLL caches; overwrite reports")
    args = parser.parse_args()
    if args.calibration_count < 64 or args.seconds <= 0:
        parser.error("at least 64 selected calibration examples and positive time budget required")
    args.output = args.output.resolve()
    for path in [args.parent, args.train, args.exclude_dataset, args.source_manifest, args.seeds]:
        resolved = path.resolve()
        if args.output == resolved or args.output in resolved.parents or resolved in args.output.parents:
            raise ValueError("R5 output must be independent of all inputs")
    parent = read(args.parent / "final_result.json")
    if args.nll_cache:
        args.nll_cache = args.nll_cache.resolve()
        if args.nll_cache == args.parent.resolve() or args.parent.resolve() in args.nll_cache.parents:
            raise ValueError("NLL cache must not modify the R4 run")
    source = read(args.source_manifest)
    cfg = teacher_config(source)
    rows = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded_rows = [json.loads(line) for line in args.exclude_dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded = {canonical_problem(r.get("input", r.get("problem", ""))) for r in excluded_rows}
    excluded.update(canonical_problem(c["problem"]) for c in parent["results"])
    selected = select_calibration(rows, excluded, args.calibration_count, 42)
    manifest = {"version": "R5_TRACE_ONLY_V1", "parent_hash": stable_hash(parent), "calibration_count": args.calibration_count,
                "selection_hash": stable_hash(selected), "excluded_hash": stable_hash(sorted(excluded)),
                "teacher_config": cfg.model_dump(), "teacher_protocol": TEACHER_PROTOCOL,
                "completion_semantics": COMPLETION_VERSION, "mode": "trace_only", "nll_backend": args.nll_backend,
                "seed_program_hashes": {p.name: stable_hash(read(p)) for p in sorted(args.seeds.glob("*.json"))},
                "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))},
                "changes": ["difficulty_trace_added", "completion_separated_from_kbu", "combined_score_unchanged"]}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "r5_manifest.json"
    old_manifest = read(path) if path.exists() else None
    migrate_legacy_labels(args.output, selected, cfg, old_manifest)
    # Output reports are replaceable. Reuse is guarded by content/config cache keys,
    # not by requiring an empty folder or identical source-code hashes.
    atomic_json(path, manifest)
    atomic_json(args.output / "calibration_selection.json", selected)
    if args.dry_run:
        rollouts = raw_rollouts(args.parent, parent["results"])
        offline = []
        for candidate in parent["results"]:
            completion, behavior = completion_and_kbu(rollouts[candidate["sample_id"]], candidate["answer_type"], candidate["gold_answer"])
            offline.append({"candidate_id": candidate["sample_id"], "slot_id": candidate["slot_id"],
                            "completion": completion.model_dump(), **behavior})
        atomic_json(args.output / "offline_completion.json", {"candidate_traces": offline,
                    "category_counts": dict(Counter(t["category"] for t in offline)),
                    "difficulty_status": "NOT_RUN"})
        print(json.dumps({"candidate_count": len(parent["results"]), "calibration_count": len(selected),
                          "max_new_logical_teacher_calls": len(selected), "new_target_rollouts": 0,
                          "new_gradient_calls": 0, "output": str(args.output)}, indent=2))
        return
    try:
        if args.stage == "prepare":
            labels = asyncio.run(prepare_labels(selected, cfg, args.output, args.seconds))
            atomic_json(args.output / "calibration_labels.json", labels)
        else:
            measure(args, parent, read(args.output / "calibration_labels.json"), manifest)
    except Exception as exc:
        atomic_json(args.output / "r5_error.json", {"status": "INCOMPLETE", "error": f"{type(exc).__name__}:{exc}"})
        raise


if __name__ == "__main__":
    main()
