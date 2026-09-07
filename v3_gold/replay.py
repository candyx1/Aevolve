"""Replay frozen gold replies; optionally re-audit structure on the remote host.

Default mode is strictly offline. Old structure verdicts are retained only as
audit evidence and never promoted to the new protocol's fitness.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from .consensus import establish_consensus
from .contracts import (
    Proposal, RawSolve, stable_hash, structural_decision, derive_review_codes,
    TRAJECTORY_PROTOCOL_VERSION, NECESSITY_EVIDENCE_LEVEL,
)
from .parsing import PARSER_VERSION
from .protocol import semantic_source_fingerprint


def load_replay(source: Path) -> tuple[list[dict], str]:
    source = source.resolve()
    files = sorted(source.glob("*.program_result.json"))
    if not files:
        raise ValueError("no program_result.json files in source reliability directory")
    context = json.loads((source.parent / "lineage_context.json").read_text(encoding="utf-8"))
    if len(context["weakness_ids"]) != 2:
        raise ValueError("replay requires exactly two fixed skills")
    db_uri = (source / "v3_gold.sqlite").as_uri() + "?mode=ro"
    db = sqlite3.connect(db_uri, uri=True)
    raw_by_id = {}
    try:
        for raw_json, in db.execute("SELECT raw_json FROM raw_calls WHERE state='DONE'"):
            raw = RawSolve.model_validate_json(raw_json)
            if raw.response_id in raw_by_id:
                raise ValueError("ambiguous duplicate response id in raw cache")
            raw_by_id[raw.response_id] = raw
    finally:
        db.close()
    programs = []
    provenance = {"context": context, "programs": [], "raw": {}}
    for file in files:
        old = json.loads(file.read_text(encoding="utf-8"))
        provenance["programs"].append(old)
        hypothesis = old["hypothesis"]
        if old["lineage_id"] != context["lineage_id"]:
            raise ValueError("lineage mismatch")
        planned = old["program"]["output"]["attempted_candidates"]
        if planned <= 0 or len(old["results"]) != planned:
            raise ValueError("incomplete fixed-slot input; finish/resume the source run first")
        proposals = {row["slot_id"]: row for row in old["proposals"]}
        slots = [row["slot_id"] for row in old["results"]]
        if len(set(slots)) != planned or set(proposals) != set(slots):
            raise ValueError("duplicate or unmatched slot ids")
        lineage = {
            "lineage_id": old["lineage_id"],
            "skill_a": context["weakness_ids"][0],
            "skill_b": context["weakness_ids"][1],
            "weakness_description": context["weakness_description"],
            "dependency_hypothesis": hypothesis,
            "formal_claims_allowed": False,
        }
        records = []
        for previous in old["results"]:
            row = {
                "slot_id": previous["slot_id"],
                "original_terminal_status": previous["terminal_status"],
                "original_gold_status": previous.get("gold_status"),
                "original_review": previous.get("review"),
                "terminal_status": previous["terminal_status"],
                "pair": None,
                "review": None,
                "structure_pass": False,
            }
            old_pair = previous.get("pair")
            if old_pair is not None:
                proposal = Proposal.model_validate(proposals[row["slot_id"]]["proposal"])
                if proposal.certificate.dependency != hypothesis:
                    raise ValueError("proposal hypothesis mismatch")
                pair_raw = [raw_by_id[old_pair[role]["response_id"]] for role in ("a", "b")]
                if any(raw.problem_id != proposal.problem_id for raw in pair_raw):
                    raise ValueError("raw reply does not match the frozen proposal")
                for raw in pair_raw:
                    provenance["raw"][raw.response_id] = raw.model_dump(mode="json")
                pair = establish_consensus(*pair_raw, proposal.answer_type)
                row.update({"proposal": proposal.model_dump(mode="json"),
                            "pair": pair.model_dump(mode="json"), "lineage": lineage})
                row["terminal_status"] = (
                    "STRUCTURE_REVIEW_REQUIRED" if pair.status == "CONSENSUS_PASS" else pair.status
                )
            elif previous.get("api_routed") or previous.get("gold_pass"):
                # Never silently re-solve a missing pair or assign it a quality score.
                row["terminal_status"] = "RAW_PAIR_MISSING"
            records.append(row)
        programs.append({"hypothesis": hypothesis, "attempted_slots": planned,
                         "original_metrics": old["metrics"], "results": records})
    return programs, stable_hash(provenance)


def summarize(programs: list[dict]) -> list[dict]:
    summary = []
    for program in programs:
        rows = program["results"]
        count = program["attempted_slots"]
        gold = sum(row["pair"] is not None and row["pair"]["status"] == "CONSENSUS_PASS" for row in rows)
        pending = sum(row["terminal_status"] in {
            "STRUCTURE_REVIEW_REQUIRED", "STRUCTURE_RECHECK_INCOMPLETE", "RAW_PAIR_MISSING"
        } for row in rows)
        structure = sum(row["structure_pass"] for row in rows)
        reasons = Counter(
            solve["parse_reason"] for row in rows if row["pair"]
            for solve in (row["pair"]["a"], row["pair"]["b"]) if solve["parse_reason"]
        )
        summary.append({
            "hypothesis": program["hypothesis"], "attempted_slots": count,
            "gold_consensus_count": gold, "gold_consensus_yield": gold / count,
            "structure_pass_count": structure, "structure_yield": None if pending else structure / count,
            "trajectory_support_yield": None if pending else structure / count,
            "pending_count": pending,
            "terminal_counts": dict(Counter(row["terminal_status"] for row in rows)),
            "solver_parse_reasons": dict(reasons),
        })
    return summary


async def recheck_structure(programs: list[dict], backend) -> None:
    from .contracts import PairResult
    from .verifier_adapter import JsonVerifierAdapter
    from ..regenerate_v3_runtime import V3EvaluationIncomplete, V3ProtocolFailure

    verifier = JsonVerifierAdapter(backend)
    # Sequential review bounds cost and permits cache-based resumption. Each
    # completed protocol rejection remains an outcome, never a semantic retry.
    for program in programs:
        for row in program["results"]:
            if row["terminal_status"] != "STRUCTURE_REVIEW_REQUIRED":
                continue
            try:
                proposal = Proposal.model_validate(row["proposal"])
                pair = PairResult.model_validate(row["pair"])
                review = await verifier.review(proposal, pair, row["lineage"])
                row["review"] = review.model_dump(mode="json")
                row["review_failure_codes"] = derive_review_codes(review, proposal.certificate.dependency)
                row["terminal_status"] = structural_decision(review, proposal.certificate.dependency)
                row["structure_pass"] = row["terminal_status"] == "STRUCTURE_PASS"
                row["necessity_evidence_level"] = NECESSITY_EVIDENCE_LEVEL if row["structure_pass"] else "NONE"
            except V3EvaluationIncomplete:
                row["terminal_status"] = "STRUCTURE_RECHECK_INCOMPLETE"
                return
            except (V3ProtocolFailure, ValidationError, ValueError, TypeError) as exc:
                row["terminal_status"] = "POSTCHECK_PROTOCOL_REJECT:" + type(exc).__name__


async def run(args: argparse.Namespace) -> dict:
    if args.recheck_structure and not args.allow_paid_api:
        raise ValueError("--recheck-structure requires --allow-paid-api")
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("output must be separate from the source reliability directory")
    programs, source_hash = load_replay(source)
    manifest = {
        "source_fingerprint": source_hash, "semantic_fingerprint": semantic_source_fingerprint(),
        "parser_version": PARSER_VERSION, "recheck_structure": args.recheck_structure,
        "structure_review_protocol": TRAJECTORY_PROTOCOL_VERSION,
        "necessity_evidence_level": NECESSITY_EVIDENCE_LEVEL,
        "verifier": {"api_base": args.verifier_api_base, "model": args.verifier_model,
                     "max_tokens": args.verifier_max_tokens, "provider_epoch": args.provider_epoch},
    }
    manifest_path = output / "replay_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not args.resume or not manifest_path.exists():
            raise ValueError("nonempty output; choose a new directory or --resume")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("resume source/protocol/settings mismatch; choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    queue = [row for p in programs for row in p["results"] if row["terminal_status"] == "STRUCTURE_REVIEW_REQUIRED"]
    (output / "review_queue.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in queue), encoding="utf-8"
    )
    calls = 0
    if args.recheck_structure:
        from ..regenerate_v3_runtime import AsyncContentChat, ChatEndpoint
        key = os.environ.get("AEVOLVE_VERIFIER_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("set AEVOLVE_VERIFIER_API_KEY or DEEPSEEK_API_KEY on the remote host")
        backend = AsyncContentChat(ChatEndpoint(
            args.verifier_api_base, args.verifier_model, key,
            max_tokens=args.verifier_max_tokens, concurrency=1,
            thinking=args.verifier_model.startswith("deepseek-"),
            provider_epoch=args.provider_epoch,
        ), output / "raw_verifier_calls")
        try:
            await recheck_structure(programs, backend)
            calls = backend.request_count
        finally:
            await backend.aclose()
    summary = summarize(programs)
    incomplete = any(row["terminal_status"] in {"RAW_PAIR_MISSING", "STRUCTURE_RECHECK_INCOMPLETE"}
                     for p in programs for row in p["results"])
    report = {
        "schema_version": 3, "mode": "STRUCTURE_RECHECK" if args.recheck_structure else "OFFLINE_GOLD_REPLAY",
        "evaluation_status": ("EVALUATION_INCOMPLETE" if incomplete else
                              "PENDING_REVIEW" if any(p["pending_count"] for p in summary) else "COMPLETE"),
        "source_directory": str(source), **manifest,
        "formal_claims_allowed": False, "kbu_status": "NOT_RUN", "gradient_status": "NOT_RUN",
        "gold_api_calls": 0, "editor_api_calls": 0, "verifier_api_calls": calls,
        "next_phase_allowed": False,
        "promotion_note": "Audit only: original precheck decisions are frozen; rerun a fresh pilot for promotion.",
        "summary": summary, "programs": programs,
    }
    temporary = output / "replay_report.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output / "replay_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="existing reliability directory")
    parser.add_argument("--output", type=Path, required=True, help="separate audit output directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recheck-structure", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--verifier-api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--verifier-model", default="deepseek-v4-flash")
    parser.add_argument("--verifier-max-tokens", type=int, default=16384)
    parser.add_argument("--provider-epoch", default="2026-09-05-flash0731-observed-not-pinned")
    args = parser.parse_args()
    if args.verifier_max_tokens < 256:
        parser.error("--verifier-max-tokens must be at least 256")
    report = asyncio.run(run(args))
    print(json.dumps({key: report[key] for key in (
        "mode", "evaluation_status", "gold_api_calls", "verifier_api_calls", "summary"
    )}, ensure_ascii=False, indent=2))
    if any(row["terminal_status"] in {"RAW_PAIR_MISSING", "STRUCTURE_RECHECK_INCOMPLETE"}
           for p in report["programs"] for row in p["results"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
