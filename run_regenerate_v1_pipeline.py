from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import quantiles

from .evaltree_bridge import EvalTreeBridge, synthetic400_artifacts
from .openevolve_regenerate_adapter import (
    RegenerateOpenEvolveAdapter,
    RegenerateOpenEvolveSettings,
)
from .regenerate_schema import LineageContext, sha256_json
from .regenerate_seeds import compile_joint_seeds
from .v1_editor import EditorEndpoint, OpenAICompatibleTargetModel
from .v1_surrogate import semantic_entropy
from .anchors.cli import run_preflight
from .anchors.core import read_jsonl
from .anchors.schema import AnchorBundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the cost-bounded exploratory REGENERATE-only V1 pilot."
    )
    parser.add_argument("--evaltree-root", type=Path, required=True)
    parser.add_argument("--openevolve-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--anchor-root",
        type=Path,
        required=True,
        help="Preflight-passed MATH L3/L4 stable-correct anchor artifact root.",
    )
    parser.add_argument("--evaluation-bundles-per-program", type=int, default=2)
    parser.add_argument(
        "--lineage-id",
        action="append",
        help="Joint weakness card id. Repeat to select specific lineages; default runs up to four.",
    )
    parser.add_argument("--max-lineages", type=int, default=4)
    parser.add_argument("--optimizer-api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--optimizer-model", default="deepseek-v4-flash")
    parser.add_argument(
        "--optimizer-api-key",
        default=os.environ.get("AEVOLVE_OPTIMIZER_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY", ""),
    )
    parser.add_argument("--editor-api-base", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--editor-model", default="auto")
    parser.add_argument("--editor-api-key", default="dummy")
    parser.add_argument("--verifier-api-base", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--verifier-model", default="auto")
    parser.add_argument(
        "--verifier-api-key",
        default=os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy"),
    )
    parser.add_argument("--target-api-base", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--target-model", default="auto")
    parser.add_argument("--target-api-key", default="dummy")
    parser.add_argument("--target-max-tokens", type=int, default=6144)
    parser.add_argument("--editor-max-tokens", type=int, default=16384)
    parser.add_argument("--verifier-max-tokens", type=int, default=16384)
    parser.add_argument("--gradient-api-base", default="http://127.0.0.1:8004/v1")
    parser.add_argument("--gradient-api-key", default="dummy")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--num-islands", type=int, default=1)
    parser.add_argument("--seed-count", type=int, default=2)
    parser.add_argument(
        "--attempted-candidates", type=int, choices=(8, 16, 32, 64), default=8
    )
    parser.add_argument("--kbu-samples", type=int, default=8)
    parser.add_argument("--kbu-q-low", type=float, default=0.25)
    parser.add_argument("--kbu-q-high", type=float, default=0.75)
    parser.add_argument("--min-boundary-count", type=int, default=2)
    parser.add_argument("--gradient-subset-size", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=100)
    parser.add_argument("--invalid-patch-retries", type=int, default=2)
    parser.add_argument(
        "--editor-attempts-per-source",
        type=int,
        default=2,
        help="Bounded repair attempts for each fixed anchor; the scoring denominator stays fixed.",
    )
    parser.add_argument("--editor-checkpoint", default="")
    parser.add_argument("--verifier-checkpoint", default="")
    parser.add_argument("--target-checkpoint", default="")
    parser.add_argument(
        "--recompute-kbu-calibration",
        action="store_true",
        help="Opt in to target resampling; default reuses EvalTree outcomes and a fixed KBU band.",
    )
    parser.add_argument(
        "--skip-kbu-calibration",
        action="store_true",
        help="Deprecated alias for the default no-resampling behavior.",
    )
    parser.add_argument("--editor-workers", type=int, default=4)
    parser.add_argument("--target-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.iterations,
            args.num_islands,
            args.max_lineages,
            args.seed_count,
            args.kbu_samples,
            args.min_boundary_count,
            args.gradient_subset_size,
            args.editor_workers,
            args.target_workers,
            args.target_max_tokens,
            args.editor_max_tokens,
            args.verifier_max_tokens,
            args.editor_attempts_per_source,
            args.evaluation_bundles_per_program,
        )
        < 1
    ):
        parser.error("all run limits must be positive")
    if args.invalid_patch_retries < 0:
        parser.error("--invalid-patch-retries must be non-negative")
    if args.seed_count > 4:
        parser.error("at most four deliberately diverse seed programs are available")
    if args.recompute_kbu_calibration:
        parser.error(
            "--recompute-kbu-calibration is disabled for AnchorPool V1: Synthetic400 "
            "must not participate in anchor mastery or KBU calibration"
        )

    evaltree_root = args.evaltree_root.expanduser().resolve()
    openevolve_root = args.openevolve_root.expanduser().resolve()
    anchor_root = args.anchor_root.expanduser().resolve()
    dataset_path = (
        evaltree_root / "Datasets" / "SyntheticMath400" / "dataset.jsonl"
    ).resolve()
    anchor_preflight = run_preflight(
        anchor_root, formal=False, heldout_dataset=dataset_path
    )
    if not anchor_preflight["passed"]:
        raise RuntimeError(
            "MATH anchor preflight failed before evolution: "
            + "; ".join(anchor_preflight["failures"][:12])
        )
    anchor_records_path = (anchor_root / "anchor_records.jsonl").resolve()
    anchor_bundle_dir = (anchor_root / "bundles").resolve()
    anchor_bundle_manifest = json.loads(
        (anchor_bundle_dir / "manifest.json").read_text(encoding="utf-8")
    )
    output = args.output_dir.expanduser().resolve()
    stale_markers = [
        path
        for path in (
            output / "run_manifest.json",
            output / "final_result.json",
            output / "lineages",
        )
        if path.exists()
    ]
    if stale_markers:
        raise RuntimeError(
            "output directory contains a previous scientific run; choose a new --output-dir: "
            + ", ".join(map(str, stale_markers))
        )
    output.mkdir(parents=True, exist_ok=True)
    artifacts = synthetic400_artifacts(evaltree_root)
    _load_evaltree_outcomes(artifacts.results_path)
    imported = EvalTreeBridge(evaltree_root).load(
        artifacts,
        use_fixed_crossover=True,
        min_support=15,
        accuracy_threshold=0.5,
        min_interaction_gain=0.2,
    )
    if not imported.joint_cards:
        raise RuntimeError("no validated exploratory joint weakness card is available")
    available = {card.id: card for card in imported.joint_cards}
    if args.lineage_id:
        requested = []
        for value in args.lineage_id:
            requested.extend(part.strip() for part in value.split(",") if part.strip())
        unknown = [value for value in requested if value not in available]
        if unknown:
            raise RuntimeError(
                f"unknown --lineage-id values {unknown!r}; available: "
                + ", ".join(sorted(available))
            )
        cards = [available[value] for value in dict.fromkeys(requested)]
    else:
        cards = sorted(imported.joint_cards, key=lambda row: (-row.support, row.id))[
            : args.max_lineages
        ]

    target_hash = sha256_json(
        {
            "api_base": args.target_api_base,
            "model": args.target_model,
            "checkpoint": args.target_checkpoint or None,
            "protocol": "JSON_ANSWER_SOLUTION_v3",
            "chat_template": "target_worker_apply_chat_template_enable_thinking_true",
            "max_output_tokens": args.target_max_tokens,
            "lora_config": {
                "rank": 64,
                "alpha": 128,
                "dropout": 0.05,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "loss": "mean_assistant_token_nll_prompt_masked",
            },
        }
    )
    prepared = []
    for lineage_index, card in enumerate(cards):
        split = _split_joint_evaluation_samples(
            card.positive_samples,
            card.control_samples,
            args.seed + lineage_index * 1009,
        )
        anchor_lineage_id = card.id.replace("+", "__")
        bundle_path = (anchor_bundle_dir / f"{anchor_lineage_id}.jsonl").resolve()
        available_bundles = read_jsonl(bundle_path, AnchorBundle)
        selected_bundles = available_bundles[: args.evaluation_bundles_per_program]
        if len(selected_bundles) != args.evaluation_bundles_per_program:
            raise RuntimeError(
                f"{card.id} has {len(available_bundles)} frozen bundles, but "
                f"{args.evaluation_bundles_per_program} are required"
            )
        anchor_ids = tuple(
            dict.fromkeys(
                sample_id
                for bundle in selected_bundles
                for sample_id in bundle.all_anchor_ids
            )
        )
        context = LineageContext(
            run_class="EXPLORATORY_REGENERATE_V1",
            lineage_id=card.id,
            weakness_ids=tuple(card.components),
            logic="AND",
            dependency_hypothesis="serial_or_joint",
            weakness_description=card.description,
            dataset_path=str(dataset_path),
            anchor_dataset_path=str(anchor_records_path),
            anchor_bundle_manifest=str(bundle_path),
            evaluation_bundle_ids=tuple(row.bundle_id for row in selected_bundles),
            anchor_sample_ids=anchor_ids,
            probe_sample_ids=split["probe"],
            calibration_sample_ids=split["calibration"],
            test_sample_ids=split["test"],
            control_sample_ids=split["control"],
            target_hash=target_hash,
            source_manifest_hash=sha256_json(
                {
                    "dataset": str(dataset_path),
                    "results": str(artifacts.results_path.resolve()),
                    "joint_card": card.to_dict(),
                    "anchor_manifest_fingerprint": anchor_bundle_manifest[
                        "manifest_fingerprint"
                    ],
                    "anchor_bundle_ids": [row.bundle_id for row in selected_bundles],
                }
            ),
        )
        lineage_dir = output / "lineages" / card.id
        lineage_dir.mkdir(parents=True, exist_ok=False)
        context_path = lineage_dir / "lineage_context.json"
        context_path.write_text(context.model_dump_json(indent=2), encoding="utf-8")
        (lineage_dir / "evaltree_baseline_split.json").write_text(
            json.dumps(
                {
                    "source": str(anchor_records_path),
                    "recomputed": False,
                    "anchor_policy": "MATH_L3_L4_STABLE_CORRECT_ATOMIC_ONLY",
                    "synthetic400_used_as_anchor": False,
                    "bundle_manifest": str(bundle_path),
                    "evaluation_bundle_ids": [
                        row.bundle_id for row in selected_bundles
                    ],
                    "anchor_ids": list(anchor_ids),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        lineage_seeds = compile_joint_seeds(
            attempts=args.attempted_candidates,
            correct_count=4,
            incorrect_count=0,
        )[: args.seed_count]
        seed_dir = lineage_dir / "seeds"
        seed_dir.mkdir()
        for index, seed_program in enumerate(lineage_seeds):
            (seed_dir / f"seed_{index:02d}.json").write_text(
                seed_program.model_dump_json(indent=2), encoding="utf-8"
            )
        prepared.append((card, context, context_path, lineage_dir, lineage_seeds))

    estimated_programs = len(cards) * args.seed_count * (args.iterations + 1)
    public_settings = vars(args).copy()
    for key in tuple(public_settings):
        if key.endswith("api_key"):
            public_settings[key] = "<set>" if public_settings[key] else "<unset>"
    manifest = {
        "schema_version": 1,
        "run_class": "EXPLORATORY_REGENERATE_V1",
        "formal_claims_allowed": False,
        "reason": "weakness cards originate from SyntheticMath400 synthetic behavior",
        "program_schema": "REGENERATE_ONLY_V1",
        "lineage_count": len(cards),
        "lineage_ids": [card.id for card in cards],
        "seed_track_count_per_lineage": args.seed_count,
        "estimated_program_evaluations": estimated_programs,
        "attempted_candidates_per_program": args.attempted_candidates,
        "estimated_candidate_attempts": estimated_programs * args.attempted_candidates,
        "budget_profile": "approximately_2_to_3h_on_4x_RTX5090",
        "selection_metric": "bootstrap_lcb(positive_gradient^0.7 * attempted_boundary_yield^0.3)",
        "attempted_denominator": True,
        "baseline_outcomes": {
            "source": str(artifacts.results_path.resolve()),
            "recomputed": False,
            "role": "weakness_discovery_only_not_anchor_mastery",
        },
        "anchors": {
            "root": str(anchor_root),
            "source": "MATH_train_Level_3_4",
            "stable_correct": "4_of_4_or_resolved_3_of_4",
            "atomic_only": True,
            "frozen_bundle_manifest_fingerprint": anchor_bundle_manifest[
                "manifest_fingerprint"
            ],
            "evaluation_bundles_per_program": args.evaluation_bundles_per_program,
            "synthetic400_used_as_anchor": False,
        },
        "independent_gold_solver": args.verifier_model,
        "target_final_answer_protocol": "JSON_answer_solution_thinking_with_schema_retries",
        "math_verify": "typed_process_isolated_when_installed",
        "old_cache_reuse": False,
        "global_cross_lineage_top_k": True,
        "models": {
            "optimizer": {"served_name": args.optimizer_model},
            "editor": {
                "served_name": args.editor_model,
                "checkpoint": args.editor_checkpoint or None,
            },
            "verifier": {
                "served_name": args.verifier_model,
                "checkpoint": args.verifier_checkpoint or None,
            },
            "target": {
                "served_name": args.target_model,
                "checkpoint": args.target_checkpoint or None,
            },
        },
        "settings": public_settings
        | {
            "evaltree_root": str(evaltree_root),
            "openevolve_root": str(openevolve_root),
            "output_dir": str(output),
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
        for _, _, context_path, _, _ in prepared:
            print(f"prepared lineage context: {context_path}")
        return

    settings = RegenerateOpenEvolveSettings(
        optimizer_api_base=args.optimizer_api_base,
        optimizer_model=args.optimizer_model,
        optimizer_api_key=args.optimizer_api_key,
        editor_api_base=args.editor_api_base,
        editor_model=args.editor_model,
        editor_api_key=args.editor_api_key,
        verifier_api_base=args.verifier_api_base,
        verifier_model=args.verifier_model,
        verifier_api_key=args.verifier_api_key,
        target_api_base=args.target_api_base,
        target_model=args.target_model,
        target_api_key=args.target_api_key,
        target_max_tokens=args.target_max_tokens,
        editor_max_tokens=args.editor_max_tokens,
        verifier_max_tokens=args.verifier_max_tokens,
        gradient_api_base=args.gradient_api_base,
        gradient_api_key=args.gradient_api_key,
        iterations=args.iterations,
        num_islands=args.num_islands,
        random_seed=args.seed,
        editor_workers=args.editor_workers,
        target_workers=args.target_workers,
        kbu_samples=args.kbu_samples,
        kbu_q_low=args.kbu_q_low,
        kbu_q_high=args.kbu_q_high,
        min_boundary_count=args.min_boundary_count,
        gradient_subset_size=args.gradient_subset_size,
        bootstrap_samples=args.bootstrap_samples,
        invalid_patch_retries=args.invalid_patch_retries,
        editor_attempts_per_source=args.editor_attempts_per_source,
    )
    adapter = RegenerateOpenEvolveAdapter(openevolve_root)
    base_resolved = adapter.resolve_models(settings)
    manifest["lineages"] = []
    lineage_results = []
    for lineage_index, (
        card,
        context,
        context_path,
        lineage_dir,
        lineage_seeds,
    ) in enumerate(prepared):
        resolved = replace(base_resolved, random_seed=args.seed + lineage_index * 1009)
        if args.recompute_kbu_calibration and not args.skip_kbu_calibration:
            calibration = _calibrate_kbu(
                dataset_path,
                context.calibration_sample_ids,
                api_base=resolved.target_api_base,
                model=resolved.target_model,
                api_key=resolved.target_api_key,
                k=resolved.kbu_samples,
                workers=resolved.target_workers,
            )
            calibration_path = lineage_dir / "kbu_calibration.json"
            calibration_path.write_text(
                json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            calibration_summary = {
                "path": str(calibration_path),
                "status": calibration["status"],
                "boundary_band": [resolved.kbu_q_low, resolved.kbu_q_high],
                "uses_synthetic_correctness": False,
            }
            manifest["lineages"].append(
                {
                    "lineage_id": card.id,
                    "status": "calibrating",
                    "kbu_calibration": calibration_summary,
                }
            )
            (output / "run_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            if calibration["status"] != "calibrated":
                manifest["lineages"][-1]["status"] = "calibration_failed"
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                raise RuntimeError(
                    f"KBU calibration failed for {card.id}; refusing to run evolution. "
                    f"See {calibration_path}"
                )
            resolved = replace(
                resolved,
                kbu_q_low=float(calibration["q_low"]),
                kbu_q_high=float(calibration["q_high"]),
            )
            manifest["lineages"][-1]["kbu_calibration"]["boundary_band"] = [
                resolved.kbu_q_low,
                resolved.kbu_q_high,
            ]
        else:
            calibration_path = lineage_dir / "kbu_calibration.json"
            calibration = {
                "status": "fixed_band_from_experiment_config",
                "source": str(artifacts.results_path.resolve()),
                "evaltree_outcomes_reused": True,
                "target_resampling": False,
                "q_low": resolved.kbu_q_low,
                "q_high": resolved.kbu_q_high,
                "note": (
                    "EvalTree supplies frozen baseline correctness for split construction; "
                    "a single correctness bit cannot estimate stochastic entropy, so the "
                    "pre-registered KBU band is used without resampling old questions."
                ),
            }
            calibration_path.write_text(
                json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            manifest["lineages"].append(
                {
                    "lineage_id": card.id,
                    "status": "evaltree_baseline_reused",
                    "kbu_calibration": {
                        "path": str(calibration_path),
                        "status": calibration["status"],
                        "boundary_band": [resolved.kbu_q_low, resolved.kbu_q_high],
                        "uses_synthetic_correctness": False,
                        "target_resampling": False,
                    },
                }
            )
        result = adapter.run_lineage(
            context_path=context_path,
            seeds=lineage_seeds,
            output_dir=lineage_dir / "openevolve",
            settings=resolved,
        )
        lineage_results.append(result)
        manifest["lineages"][-1]["status"] = "complete"
        (output / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    ranked_tracks = []
    for result in lineage_results:
        for track in result.get("tracks", []):
            ranked_tracks.append({"lineage_id": result["lineage_id"], **track})
    global_top_k = sorted(
        ranked_tracks, key=lambda row: float(row.get("best_score", -1.0)), reverse=True
    )[:3]
    final = {
        **manifest,
        "result": {
            "scientific_lineage_count": len(lineage_results),
            "lineages": lineage_results,
            "global_top_k": global_top_k,
        },
    }
    (output / "final_result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(final["result"], ensure_ascii=False, indent=2))


def _split_joint_evaluation_samples(positive, control, seed: int):
    """Freeze Synthetic400 only as probe/test evidence, never as generation anchors."""
    members = sorted(set(map(str, positive)), key=int)
    if len(members) < 6:
        raise RuntimeError(
            f"joint weakness has only {len(members)} samples; at least 6 are required"
        )
    rng = random.Random(seed)
    rng.shuffle(members)
    probe_n = max(2, len(members) // 3)
    calibration_n = max(2, (len(members) - probe_n) // 2)
    probe = tuple(members[:probe_n])
    calibration = tuple(members[probe_n : probe_n + calibration_n])
    test = tuple(members[probe_n + calibration_n :])
    if not test:
        test, calibration = (calibration[-1],), calibration[:-1]
    controls = sorted(set(map(str, control)) - set(members), key=int)
    rng.shuffle(controls)
    return {
        "probe": probe,
        "calibration": calibration,
        "test": test,
        "control": tuple(controls[: min(16, len(controls))]),
    }


def _split_joint_samples(positive, control, outcomes, seed: int):
    members = sorted(set(map(str, positive)), key=int)
    member_set = set(members)
    if len(members) < 12:
        raise RuntimeError(
            f"joint weakness has only {len(members)} samples; at least 12 are required"
        )
    rng = random.Random(seed)
    correct = [sample_id for sample_id in members if outcomes[int(sample_id)]]
    incorrect = [sample_id for sample_id in members if not outcomes[int(sample_id)]]
    if not correct or not incorrect:
        raise RuntimeError(
            "EvalTree results cannot supply both correct and incorrect anchors "
            f"anchors: correct={len(correct)}, incorrect={len(incorrect)}"
        )
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    correct_n = min(2, len(correct))
    incorrect_n = min(2, len(incorrect))
    missing = 4 - correct_n - incorrect_n
    if missing:
        extra_correct = min(missing, len(correct) - correct_n)
        correct_n += extra_correct
        missing -= extra_correct
    if missing:
        incorrect_n += min(missing, len(incorrect) - incorrect_n)
    anchor_correct = tuple(correct[:correct_n])
    anchor_incorrect = tuple(incorrect[:incorrect_n])
    anchor = list(anchor_correct + anchor_incorrect)
    rng.shuffle(anchor)
    members = correct[correct_n:] + incorrect[incorrect_n:]
    rng.shuffle(members)
    remaining = len(members)
    probe_n = max(2, remaining // 3)
    calibration_n = max(2, (remaining - probe_n) // 2)
    probe = tuple(members[:probe_n])
    calibration = tuple(members[probe_n : probe_n + calibration_n])
    test = tuple(members[probe_n + calibration_n :])
    if not test:
        test = (calibration[-1],)
        calibration = calibration[:-1]
    controls = sorted(set(map(str, control)) - member_set, key=int)
    rng.shuffle(controls)
    return {
        "anchor": tuple(anchor),
        "anchor_correct": anchor_correct,
        "anchor_incorrect": anchor_incorrect,
        "probe": probe,
        "calibration": calibration,
        "test": test,
        "control": tuple(controls[: min(16, len(controls))]),
    }


def _load_evaltree_outcomes(path: Path) -> tuple[bool, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"EvalTree results must be a non-empty JSON list: {path}")
    outcomes = []
    for index, value in enumerate(payload):
        if type(value) is bool:
            outcomes.append(value)
        elif type(value) is int and value in {0, 1}:
            outcomes.append(bool(value))
        else:
            raise RuntimeError(
                f"EvalTree result {index} must be JSON true/false or integer 0/1, got {value!r}"
            )
    return tuple(outcomes)


def _calibrate_kbu(
    dataset_path: Path,
    sample_ids,
    *,
    api_base: str,
    model: str,
    api_key: str,
    k: int,
    workers: int,
):
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target = OpenAICompatibleTargetModel(EditorEndpoint(api_base, model, api_key, 1000))
    seeds = (211, 223, 227, 229, 233, 239, 241, 251)[:k]

    def evaluate(sample_id: str):
        row = rows[int(sample_id)]
        problem = str(row.get("input", row.get("problem", row.get("question", ""))))
        answers, errors = [], []
        for seed in seeds:
            try:
                answers.append(
                    target.solve_final_answer(
                        problem, temperature=0.7, top_p=0.9, seed=seed
                    ).answer
                )
            except Exception as exc:
                error = {
                    "seed": seed,
                    "error": f"{type(exc).__name__}:{exc}"[:500],
                }
                raw_response = getattr(exc, "raw_response", "")
                if raw_response:
                    error["raw_response_excerpt"] = str(raw_response)[:2000]
                errors.append(error)
        return {
            "sample_id": sample_id,
            "answers": answers,
            "protocol_failures": len(errors),
            "errors": errors,
            "kbu": semantic_entropy(answers) if len(answers) >= 2 else None,
        }

    with ThreadPoolExecutor(
        max_workers=max(1, min(workers, len(sample_ids)))
    ) as executor:
        details = list(executor.map(evaluate, sample_ids))
    values = [float(row["kbu"]) for row in details if row["kbu"] is not None]
    if len(values) < 2:
        return {
            "status": "insufficient_resolved_calibration",
            "q_low": 0.25,
            "q_high": 0.75,
            "details": details,
        }
    if len(values) >= 4:
        quartiles = quantiles(values, n=4, method="inclusive")
        low, high = quartiles[0], quartiles[2]
    else:
        ordered = sorted(values)
        low, high = ordered[0], ordered[-1]
    if high - low < 0.05:
        center = sum(values) / len(values)
        low, high = max(0.0, center - 0.10), min(1.0, center + 0.10)
    return {
        "status": "calibrated",
        "source": "frozen_target_calibration_split",
        "q_low": low,
        "q_high": high,
        "details": details,
    }


if __name__ == "__main__":
    main()
