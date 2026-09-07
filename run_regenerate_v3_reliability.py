from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

from .anchors.cli import run_preflight
from .anchors.core import read_jsonl
from .anchors.schema import AnchorBundle
from .evaltree_bridge import EvalTreeBridge, synthetic400_artifacts
from .regenerate_schema import LineageContext, sha256_json
from .regenerate_seeds import compile_v3_reliability_seeds
from .regenerate_v3_runtime import (
    ChatEndpoint,
    RegenerateV3ReliabilityRuntime,
    V3RuntimeConfig,
    protocol_fingerprint,
)
from .v3_gold.contracts import SolverConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the fixed 48-slot REGENERATE AnchorPool V3 reliability pilot."
        )
    )
    parser.add_argument("--evaltree-root", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lineage-id",
        default="COMB_ENUM+PROBABILITY",
        help="V3 pilot defaults to the best-supported documented lineage.",
    )
    parser.add_argument("--evaluation-bundles-per-program", type=int, default=2)
    parser.add_argument(
        "--slots-per-hypothesis",
        type=int,
        choices=(8, 16, 32, 64),
        default=16,
    )
    parser.add_argument("--editor-api-base", default="http://127.0.0.1:8002/v1")
    parser.add_argument(
        "--editor-model",
        default="DeepSeek-R1-Distill-Qwen-32B-FP8",
    )
    parser.add_argument("--editor-max-tokens", type=int, default=16384)
    parser.add_argument("--editor-workers", type=int, default=4)
    parser.add_argument("--verifier-api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--verifier-model", default="deepseek-v4-flash")
    parser.add_argument("--verifier-max-tokens", type=int, default=16384)
    parser.add_argument("--verifier-workers", type=int, default=4)
    parser.add_argument("--gold-api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--gold-model", default="deepseek-v4-flash")
    parser.add_argument(
        "--gold-effort",
        choices=("low", "high", "max"),
        default="high",
    )
    parser.add_argument("--gold-max-tokens", type=int, default=16384)
    parser.add_argument("--gold-workers", type=int, default=4)
    parser.add_argument("--gold-request-timeout", type=float, default=600.0)
    parser.add_argument("--gold-role-deadline", type=float, default=1500.0)
    parser.add_argument("--gold-pair-deadline", type=float, default=1560.0)
    parser.add_argument("--gold-transport-retries", type=int, default=2)
    parser.add_argument("--max-http-attempts", type=int, default=288)
    parser.add_argument(
        "--provider-epoch",
        default="2026-09-05-flash0731-observed-not-pinned",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-paid-api",
        action="store_true",
        help="Required for any real DeepSeek solver/verifier request.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    positive_limits = (
        args.evaluation_bundles_per_program,
        args.editor_max_tokens,
        args.editor_workers,
        args.verifier_max_tokens,
        args.verifier_workers,
        args.gold_max_tokens,
        args.gold_workers,
        args.max_http_attempts,
    )
    if min(positive_limits) < 1:
        parser.error("all budgets and worker counts must be positive")
    if not 0 <= args.gold_transport_retries <= 3:
        parser.error("--gold-transport-retries must be in [0,3]")
    if not args.dry_run and not args.allow_paid_api:
        parser.error("real V3 execution requires --allow-paid-api")

    evaltree_root = args.evaltree_root.expanduser().resolve()
    anchor_root = args.anchor_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    dataset_path = (
        evaltree_root / "Datasets" / "SyntheticMath400" / "dataset.jsonl"
    ).resolve()
    preflight = run_preflight(anchor_root, formal=False, heldout_dataset=dataset_path)
    if not preflight["passed"]:
        raise RuntimeError(
            "anchor preflight failed: " + "; ".join(preflight["failures"][:12])
        )

    artifacts = synthetic400_artifacts(evaltree_root)
    imported = EvalTreeBridge(evaltree_root).load(
        artifacts,
        use_fixed_crossover=True,
        min_support=15,
        accuracy_threshold=0.5,
        min_interaction_gain=0.2,
    )
    cards = {card.id: card for card in imported.joint_cards}
    if args.lineage_id not in cards:
        raise RuntimeError(
            f"unknown lineage {args.lineage_id!r}; available={sorted(cards)}"
        )
    card = cards[args.lineage_id]
    anchor_records_path = (anchor_root / "anchor_records.jsonl").resolve()
    bundle_dir = (anchor_root / "bundles").resolve()
    bundle_path = (bundle_dir / f"{card.id.replace('+', '__')}.jsonl").resolve()
    bundles = read_jsonl(bundle_path, AnchorBundle)
    selected_bundles = bundles[: args.evaluation_bundles_per_program]
    if len(selected_bundles) != args.evaluation_bundles_per_program:
        raise RuntimeError(
            f"lineage has {len(bundles)} frozen bundles; "
            f"{args.evaluation_bundles_per_program} requested"
        )
    anchor_ids = tuple(
        dict.fromkeys(
            problem_id
            for bundle in selected_bundles
            for problem_id in bundle.all_anchor_ids
        )
    )
    split = _context_splits(card.positive_samples, args.seed)
    gold_config = SolverConfig(
        base_url=args.gold_api_base,
        model=args.gold_model,
        reasoning_effort=args.gold_effort,
        max_tokens=args.gold_max_tokens,
        request_timeout_seconds=args.gold_request_timeout,
        role_deadline_seconds=args.gold_role_deadline,
        pair_deadline_seconds=args.gold_pair_deadline,
        transport_retries=args.gold_transport_retries,
        concurrency=args.gold_workers,
        max_http_attempts_per_run=args.max_http_attempts,
        provider_epoch=args.provider_epoch,
    )
    editor_key = os.environ.get("AEVOLVE_EDITOR_API_KEY", "dummy")
    verifier_key = os.environ.get("AEVOLVE_VERIFIER_API_KEY") or os.environ.get(
        "DEEPSEEK_API_KEY", ""
    )
    editor_endpoint = ChatEndpoint(
        args.editor_api_base,
        args.editor_model,
        editor_key,
        args.editor_max_tokens,
        1000.0,
        args.editor_workers,
        False,
        "high",
        "local-editor-checkpoint-v3",
        0.8,
    )
    verifier_endpoint = ChatEndpoint(
        args.verifier_api_base,
        args.verifier_model,
        verifier_key,
        args.verifier_max_tokens,
        1000.0,
        args.verifier_workers,
        args.verifier_model.startswith("deepseek-"),
        "high",
        args.provider_epoch,
    )
    protocol_hash = protocol_fingerprint(
        editor_endpoint,
        verifier_endpoint,
        gold_config,
    )
    context = LineageContext(
        run_class="EXPLORATORY_REGENERATE_V3_RELIABILITY",
        lineage_id=card.id,
        weakness_ids=tuple(card.components),
        logic="AND",
        dependency_hypothesis="PROGRAM_SEED_EXPLICIT",
        weakness_description=card.description,
        dataset_path=str(dataset_path),
        anchor_dataset_path=str(anchor_records_path),
        anchor_bundle_manifest=str(bundle_path),
        evaluation_bundle_ids=tuple(bundle.bundle_id for bundle in selected_bundles),
        anchor_sample_ids=anchor_ids,
        probe_sample_ids=split["probe"],
        calibration_sample_ids=split["calibration"],
        test_sample_ids=split["test"],
        control_sample_ids=tuple(card.control_samples),
        target_hash="NOT_RUN_IN_RELIABILITY_PHASE",
        source_manifest_hash=sha256_json(
            {
                "card": card.to_dict(),
                "dataset": str(dataset_path),
                "results": str(artifacts.results_path.resolve()),
                "bundles": [bundle.bundle_id for bundle in selected_bundles],
                "protocol": protocol_hash,
            }
        ),
    )
    seeds = compile_v3_reliability_seeds(
        attempts=args.slots_per_hypothesis,
        correct_count=4,
        incorrect_count=0,
    )
    manifest = {
        "schema_version": 3,
        "run_class": context.run_class,
        "formal_claims_allowed": False,
        "score_phase": "RELIABILITY",
        "lineage_id": card.id,
        "hypotheses": ["A_TO_B", "B_TO_A", "JOINT"],
        "slots_per_hypothesis": args.slots_per_hypothesis,
        "planned_slots": 3 * args.slots_per_hypothesis,
        "max_logical_gold_calls": 6 * args.slots_per_hypothesis,
        "max_http_attempts": args.max_http_attempts,
        "semantic_editor_attempts_per_slot": 1,
        "kbu_status": "NOT_RUN",
        "gradient_status": "NOT_RUN",
        "protocol_fingerprint": protocol_hash,
        "gold": {
            "model": args.gold_model,
            "thinking": "enabled",
            "reasoning_effort": args.gold_effort,
            "max_tokens": args.gold_max_tokens,
            "roles": ["A", "B"],
            "semantic_resamples_per_role": 0,
        },
        "anchor_manifest": str(bundle_path),
        "evaluation_bundle_ids": list(context.evaluation_bundle_ids),
        "settings": _public_settings(args),
    }
    _prepare_output(output, manifest, args.resume)
    lineage_dir = output / "lineages" / card.id
    lineage_dir.mkdir(parents=True, exist_ok=True)
    (lineage_dir / "lineage_context.json").write_text(
        context.model_dump_json(indent=2),
        encoding="utf-8",
    )
    seed_dir = lineage_dir / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    for seed_program, hypothesis in zip(
        seeds,
        ("A_TO_B", "B_TO_A", "JOINT"),
    ):
        (seed_dir / f"{hypothesis}.json").write_text(
            seed_program.model_dump_json(indent=2),
            encoding="utf-8",
        )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is required and must not be put on CLI")
    asyncio.run(
        _run(
            context,
            seeds,
            V3RuntimeConfig(
                output_dir=lineage_dir / "reliability",
                run_id=f"v3-{protocol_hash[:16]}",
                editor_endpoint=editor_endpoint,
                verifier_endpoint=verifier_endpoint,
                gold_config=gold_config,
            ),
            output,
        )
    )


async def _run(
    context: LineageContext,
    seeds,
    config: V3RuntimeConfig,
    output: Path,
) -> None:
    runtime = RegenerateV3ReliabilityRuntime(context, config)
    results = []
    try:
        generated = [await runtime.generate_program(seed) for seed in seeds]
        generated = runtime.reject_cross_hypothesis_duplicates(generated)
        for seed, (hypothesis, records) in zip(seeds, generated):
            results.append(
                await runtime.evaluate_generated(seed, hypothesis, records)
            )
    finally:
        await runtime.aclose()
    final = {
        "schema_version": 3,
        "score_phase": "RELIABILITY",
        "evaluation_status": "COMPLETE",
        "lineage_id": context.lineage_id,
        "programs": [
            {
                "hypothesis": row["hypothesis"],
                "metrics": row["metrics"],
                "result_path": str(
                    config.output_dir
                    / f"{row['hypothesis']}.program_result.json"
                ),
            }
            for row in results
        ],
        "mean_reliability_score": sum(
            row["metrics"]["combined_score"] for row in results
        )
        / len(results),
        "next_phase_allowed": all(
            row["metrics"]["structure_yield"] >= 0.25 for row in results
        ),
    }
    destination = output / "final_result.json"
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(final, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(destination)
    print(json.dumps(final, ensure_ascii=False, indent=2))


def _context_splits(sample_ids, seed: int) -> dict[str, tuple[str, ...]]:
    values = list(map(str, sample_ids))
    random.Random(seed).shuffle(values)
    if len(values) < 3:
        raise ValueError("joint card needs at least three samples for context splits")
    return {
        "probe": tuple(values[:1]),
        "calibration": tuple(values[1:2]),
        "test": tuple(values[2:]),
    }


def _prepare_output(output: Path, manifest: dict, resume: bool) -> None:
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise RuntimeError(
                f"output already contains a V3 run; pass --resume or choose a new path: {output}"
            )
        if existing.get("protocol_fingerprint") != manifest["protocol_fingerprint"]:
            raise RuntimeError("resume protocol fingerprint mismatch")
        return
    if resume and output.exists() and any(output.iterdir()):
        raise RuntimeError("cannot resume a non-empty directory without run_manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _public_settings(args: argparse.Namespace) -> dict:
    values = vars(args).copy()
    for key, value in tuple(values.items()):
        if isinstance(value, Path):
            values[key] = str(value.expanduser().resolve())
        if "key" in key.casefold():
            values[key] = "<redacted>"
    return values


if __name__ == "__main__":
    main()
