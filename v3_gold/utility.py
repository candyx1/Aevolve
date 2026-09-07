"""Fixed-candidate KBU and per-example LoRA gradient diagnostics; no generation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path

import httpx

from .contracts import PairResult, Proposal, StructuralReview, stable_hash, structural_decision
from .equivalence import compare_answers, parse_exact_rational
from .parsing import unwrap_boxed
from .supervision import training_text
from .probe_reference import checked_brick_reference

PROTOCOL = "R4_FIXED_CANDIDATE_KBU_GRADIENT_V1"


def select_candidates(report: dict) -> tuple[list[dict], list[dict]]:
    if report.get("structure_review_protocol") != "TWO_SOLUTION_TRAJECTORY_V3_R4":
        raise ValueError("requires an R4 trajectory review report")
    selected, excluded = [], []
    seen = set()
    for program in report["programs"]:
        for row in program["results"]:
            reason = "NO_ACCEPTED_DUAL_SKILL_TRAJECTORY"
            if row.get("pair") and row.get("review"):
                pair = PairResult.model_validate(row["pair"])
                review = StructuralReview.model_validate(row["review"])
                actual = review.solution_1.observed_dependency
                if pair.status == "CONSENSUS_PASS" and actual in {"A_TO_B", "B_TO_A", "JOINT"}:
                    if structural_decision(review, actual) == "STRUCTURE_PASS":
                        proposal = Proposal.model_validate(row["proposal"])
                        if proposal.problem_id != pair.problem_id or pair.training_solution != pair.a.solution:
                            raise ValueError("proposal/gold/canonical solution mismatch")
                        if compare_answers(pair.a.answer_text, pair.b.answer_text, proposal.answer_type).status != "EQUIVALENT":
                            raise ValueError("invalid stored gold consensus")
                        if pair.problem_id in seen:
                            reason = "EXACT_DUPLICATE_PROBLEM"
                        else:
                            seen.add(pair.problem_id)
                            selected.append({
                                "sample_id": pair.problem_id, "slot_id": row["slot_id"],
                                "requested_hypothesis": program["hypothesis"], "observed_dependency": actual,
                                "direction_matched": actual == program["hypothesis"],
                                "problem": proposal.problem, "answer_type": proposal.answer_type,
                                "gold_answer": str(parse_exact_rational(pair.normalized_answer, proposal.answer_type)),
                                "training_output": training_text(pair),
                                "gold_response_ids": [pair.a.response_id, pair.b.response_id],
                                "lineage_id": row["lineage"]["lineage_id"],
                            })
                            continue
            excluded.append({"slot_id": row["slot_id"], "reason": reason})
    if not selected:
        raise ValueError("no eligible dual-skill candidates")
    return selected, excluded


def load_probe(context: dict, dataset: Path) -> list[dict]:
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = context["probe_sample_ids"]
    forbidden = set(context.get("test_sample_ids", [])) | set(context.get("calibration_sample_ids", []))
    if not ids or len(set(ids)) != len(ids) or set(ids) & forbidden:
        raise ValueError("probe split is empty, duplicated or overlaps heldout splits")
    probe = []
    for identifier in ids:
        row = rows[int(identifier)]  # EvalTree lineage ids are positional row indices.
        problem = row.get("input", row.get("problem", row.get("question", "")))
        solution = row.get("solution") or row.get("metadata", {}).get("reference_solution")
        provenance = {"label_origin": "DATASET_REFERENCE"}
        if row.get("metadata", {}).get("reference_solution_kind") == "answer_only" or (
                solution and str(solution).startswith("Reference answer only")):
            solution, provenance = checked_brick_reference(problem, row.get("answer", ""))
        if not problem or not solution:
            raise ValueError(f"probe {identifier} lacks a problem or full reference solution")
        probe.append({"sample_id": identifier, "input": problem, "output": solution, **provenance})
    return probe


def parse_target(payload: dict, answer_type: str, *, allow_terminal_answer=False) -> dict:
    try:
        choice = payload["choices"][0]
        if choice["finish_reason"] != "stop":
            return {"status": "PROTOCOL_FAILED", "reason": "finish_reason_" + str(choice["finish_reason"])}
        content = choice["message"].get("content") or ""
        # The HF target returns its thinking prefix in content; never cluster it.
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1]
        elif "<think>" in content:
            return {"status": "PROTOCOL_FAILED", "reason": "unclosed_thinking"}
        start = content.rfind("\\boxed{")
        if start < 0:
            if allow_terminal_answer:
                # Only an explicit last-line answer assertion, never a number in the reasoning.
                line=content.strip().splitlines()[-1].strip().strip("*").strip()
                lines=[s.strip() for s in content.strip().splitlines() if s.strip()]
                if len(lines)>1 and re.fullmatch(r"(?:The )?(?:final answer|answer|probability[^\n]{0,180})\s*(?:is)?\s*:",lines[-2],re.I):
                    line=lines[-2]+" "+line
                line=re.sub(r"^(?:So|Therefore|Thus)[,:]?\s+", "", line, flags=re.I)
                if "\\boxed" in content:
                    raise ValueError("malformed_box_no_fallback")
                match=re.fullmatch(r"(?:[-*]\s*)?(?:(?:the\s+)?(?:final\s+)?answer|(?:the\s+)?(?:correct\s+)?probability[^:=\n]{0,180}|P\([^\n]{1,120}\))\s*(?:is\s*|[:=]\s*)(.+)", line, re.I)
                if match:
                    value=match.group(1).strip().rstrip('.').strip().strip('$').strip()
                    # Approximation/equality chains allowed only after an explicit answer label.
                    parts=re.split(r"\s*(?:=|≈|\\approx)\s*",value)
                    value=parts[-1].strip().strip('$').strip()
                    answer=str(parse_exact_rational(value,answer_type))
                    return {"status":"PARSED","answer":answer,"extraction_method":"EXPLICIT_TERMINAL_ANSWER"}
            raise ValueError("no_final_boxed_answer")
        answer = None
        for end in range(start + 8, len(content) + 1):
            if content[end - 1] == "}":
                try:
                    answer = unwrap_boxed(content[start:end])
                    break
                except ValueError:
                    pass
        if answer is None:
            raise ValueError("incomplete_final_box")
        return {"status": "PARSED", "answer": str(parse_exact_rational(answer, answer_type))}
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        return {"status": "PROTOCOL_FAILED", "reason": str(exc)[:200]}


def kbu_summary(trials: list[dict], gold: str, q_low: float, q_high: float) -> dict:
    answers = [row["answer"] for row in trials if row["status"] == "PARSED"]
    counts = Counter(answers)
    n = len(answers)
    entropy = (-sum((v / n) * math.log(v / n) for v in counts.values()) / math.log(n)) if n > 1 else None
    failures = len(trials) - n
    p_correct = sum(answer == gold for answer in answers) / n if n else None
    if failures or n < 2:
        category, desirability = "protocol_failed", 0.0
    else:
        category = ("stable_correct" if p_correct >= 0.5 else "stable_wrong") if entropy < q_low else (
            "boundary" if entropy <= q_high else "chaotic")
        center, sigma = (q_low + q_high) / 2, (q_high - q_low) / 2
        desirability = math.exp(-((entropy - center) ** 2) / (2 * sigma ** 2))
    return {"category": category, "kbu": entropy, "p_correct_valid_trials": p_correct,
            "correct_yield_all_trials": sum(answer == gold for answer in answers) / len(trials),
            "answer_classes": dict(counts), "protocol_failures": failures,
            "valid_trials": n, "attempted_trials": len(trials), "boundary_desirability": desirability}


def atomic_json(path: Path, data: dict | list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def cached_post(http, output: Path, endpoint: str, body: dict, worker_hash: str) -> dict:
    key = stable_hash({"protocol": PROTOCOL, "worker": worker_hash, "endpoint": endpoint, "body": body})
    directory = output / "raw_calls"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{key}.json"
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))["response"]
    response = http.post(endpoint, json=body)
    response.raise_for_status()
    payload = response.json()
    atomic_json(destination, {"request_key": key, "request": body, "response": payload})
    return payload


def evaluate(candidates: list[dict], probe: list[dict], args, worker: dict, http) -> list[dict]:
    output = args.output
    probe_rows = [{"input": r["input"], "output": r["output"]} for r in probe]
    frozen_kbu = None
    if getattr(args, "kbu_results", None):
        saved = json.loads(args.kbu_results.read_text(encoding="utf-8"))
        manifest = json.loads((output / "utility_manifest.json").read_text(encoding="utf-8"))
        if saved["manifest_hash"] != stable_hash(manifest) or saved["evaluation_status"] != "KBU_COMPLETE":
            raise ValueError("KBU stage input/config mismatch")
        if saved["sampling_config"]["model"] != worker["model"]:
            raise ValueError("KBU/gradient checkpoint paths differ")
        if saved["sampling_config"]["checkpoint_stat_fingerprint"] != worker["checkpoint_stat_fingerprint"]:
            raise ValueError("KBU/gradient checkpoint fingerprint differs")
        frozen_kbu = saved["trials"]
        if set(frozen_kbu) != {c["sample_id"] for c in candidates}:
            raise ValueError("KBU candidate set mismatch")
    results = []
    for i, candidate in enumerate(candidates, 1):
        trials = []
        for j in range(0 if frozen_kbu is not None else args.kbu_samples):
            seed = args.seed + j * 997
            body = {"model": args.target_model, "messages": [{"role": "user", "content":
                candidate["problem"] + "\nPlease reason step by step and put the final answer in \\boxed{}."}],
                "temperature": 0.7, "top_p": 0.9, "max_tokens": args.target_max_tokens,
                "seed": seed, "chat_template_kwargs": {"enable_thinking": True}}
            raw = cached_post(http, output, args.api_base.rstrip("/") + "/chat/completions", body, worker["fingerprint"])
            trials.append({"seed": seed, **parse_target(raw, candidate["answer_type"])})
        if frozen_kbu is not None:
            trials = frozen_kbu[candidate["sample_id"]]
            if len(trials) != args.kbu_samples or [t["seed"] for t in trials] != [args.seed + j * 997 for j in range(args.kbu_samples)]:
                raise ValueError("KBU trial count/seed mismatch")
        behavior = kbu_summary(trials, candidate["gold_answer"], args.q_low, args.q_high)
        # User requested diagnostics for all candidates, including those outside
        # the boundary. Only boundary candidates are eligible for later ranking.
        body = {"cache_key": stable_hash({"probe": probe_rows, "worker": worker["fingerprint"]}),
                "probe": probe_rows, "samples": [{"input": candidate["problem"], "output": candidate["training_output"]}]}
        gradient = cached_post(http, output, args.api_base.rstrip("/") + "/gradient", body, worker["fingerprint"])
        if gradient.get("worker_fingerprint") != worker["fingerprint"]:
            raise ValueError("gradient worker identity changed")
        for name in ("gradient_alignment", "gradient_norm", "target_gradient_norm"):
            if not math.isfinite(float(gradient[name])):
                raise ValueError("nonfinite gradient result")
        if gradient["gradient_norm"] <= 0 or gradient["target_gradient_norm"] <= 0:
            raise ValueError("zero gradient norm")
        if not -1 <= gradient["gradient_alignment"] <= 1:
            raise ValueError("gradient cosine outside [-1,1]")
        row = {**candidate, "kbu_result": behavior, "target_trials": trials, "gradient": gradient,
               "positive_gradient_alignment": max(0.0, gradient["gradient_alignment"]),
               "boundary_eligible": behavior["category"] == "boundary"}
        results.append(row)
        atomic_json(output / "progress.json", {"evaluation_status": "IN_PROGRESS", "completed": len(results), "results": results})
        print(f"[{i}/{len(candidates)}] {candidate['slot_id']}: {behavior['category']}, G={gradient['gradient_alignment']:.6f}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lineage-context", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--target-model", default="qwen-target-gradient")
    parser.add_argument("--kbu-samples", type=int, default=8)
    parser.add_argument("--target-max-tokens", type=int, default=8192)
    parser.add_argument("--q-low", type=float, default=0.25)
    parser.add_argument("--q-high", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kbu-results", type=Path, help="Completed dual-vLLM stage; skip HF sampling")
    args = parser.parse_args()
    if args.kbu_samples < 2 or not 0 < args.q_low < args.q_high <= 1:
        parser.error("need >=2 trials and 0 < q_low < q_high <=1")
    args.output = args.output.resolve()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    context = json.loads(args.lineage_context.read_text(encoding="utf-8"))
    candidates, excluded = select_candidates(report)
    if any(row["lineage_id"] != context["lineage_id"] for row in candidates):
        raise ValueError("lineage mismatch")
    probe = load_probe(context, args.dataset)
    frozen_inputs = [args.report.resolve(), args.lineage_context.resolve(), args.dataset.resolve()]
    if any(args.output == path or args.output in path.parents for path in frozen_inputs):
        raise ValueError("output must not contain input files")
    manifest = {"protocol": PROTOCOL, "source_report_hash": stable_hash(report),
                "probe_hash": stable_hash(probe), "probe_ids": context["probe_sample_ids"],
                "candidate_ids": [r["sample_id"] for r in candidates], "candidate_count": len(candidates),
                "original_attempted_slots": sum(p["attempted_slots"] for p in report["programs"]),
                "selection_policy": "dual_skill_trajectory_support_ignore_requested_direction",
                "planned_target_calls": len(candidates) * args.kbu_samples,
                "planned_gradient_calls": len(candidates), "kbu_samples": args.kbu_samples,
                "kbu_band": [args.q_low, args.q_high], "seed": args.seed, "target_model": args.target_model,
                "target_max_tokens": args.target_max_tokens, "api_base": args.api_base,
                "kbu_results": str(args.kbu_results.resolve()) if args.kbu_results else None,
                "code_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(Path(__file__).parent.glob("*.py"))},
                "formal_claims_allowed": False, "gradient_policy": "all_candidates_diagnostic",
                "canonical_solution": "SOLVER_A_FIXED_NO_DOWNSTREAM_SELECTION"}
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "utility_manifest.json"
    if any(args.output.iterdir()):
        if not args.resume or not destination.exists():
            raise ValueError("output nonempty; use new directory or --resume")
        if json.loads(destination.read_text(encoding="utf-8")) != manifest:
            raise ValueError("resume input/config mismatch")
    atomic_json(destination, manifest)
    atomic_json(args.output / "candidates.json", candidates)
    atomic_json(args.output / "excluded.json", excluded)
    atomic_json(args.output / "probe.json", probe)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    try:
        with httpx.Client(timeout=1800.0) as http:
            response = http.get(args.api_base.rstrip("/") + "/utility-config")
            response.raise_for_status()
            worker = response.json()
            if not worker.get("strict_gradient"):
                raise ValueError("worker must run with --strict-gradient")
            if worker.get("served_model_name") != args.target_model:
                raise ValueError("served target model mismatch")
            worker_path = args.output / "worker_config.json"
            if worker_path.exists() and json.loads(worker_path.read_text(encoding="utf-8")) != worker:
                raise ValueError("worker/LoRA/checkpoint configuration changed on resume")
            atomic_json(worker_path, worker)
            results = evaluate(candidates, probe, args, worker, http)
        boundary = [r for r in results if r["boundary_eligible"]]
        ranking = sorted(boundary, key=lambda r: -r["positive_gradient_alignment"])
        final = {"evaluation_status": "COMPLETE", "manifest": manifest, "worker": worker,
                 "category_counts": dict(Counter(r["kbu_result"]["category"] for r in results)),
                 "boundary_count": len(boundary), "boundary_yield_selected": len(boundary) / len(candidates),
                 "boundary_yield_original_slots": len(boundary) / manifest["original_attempted_slots"],
                 "ranking_boundary_by_gradient": [r["sample_id"] for r in ranking],
                 "results": results, "formal_claims_allowed": False,
                 "note": "Frozen single-probe diagnostics; no training, no calibrated combined fitness."}
        atomic_json(args.output / "final_result.json", final)
        print(json.dumps({k: final[k] for k in ("evaluation_status", "category_counts", "boundary_count")}, indent=2))
    except Exception as exc:
        atomic_json(args.output / "evaluation_error.json", {"evaluation_status": "EVALUATION_INCOMPLETE", "error": f"{type(exc).__name__}:{exc}"})
        raise


if __name__ == "__main__":
    main()
