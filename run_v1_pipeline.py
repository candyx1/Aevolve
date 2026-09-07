from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import quantiles
from pathlib import Path

from .evaltree_bridge import (
    EvalTreeBridge,
    EvalTreeImportResult,
    synthetic400_artifacts,
)
# Import the newest runtime symbol in the driver process as a deployment
# preflight. This makes a partial rsync fail immediately, before EvalTree import
# and OpenEvolve initialization consume several minutes.
from .v1_editor import OpenAICompatibleTargetModel as _TargetRuntimePreflight  # noqa: F401
from .openevolve_v1_adapter import V1OpenEvolveAdapter, V1OpenEvolveSettings
from .v1_genome import serialize_v1_genome
from .v1_interpreter import (
    build_fixed_evaluation_pool,
    load_fixed_evaluation_pool,
    load_jsonl,
)
from .v1_schema import validate_v1_program
from .v1_seeds import V1SeedCompiler
from .v1_strength_compiler import strength_compiler_fingerprint
from .v1_topk import export_top_k
from .v1_editor import (
    EditorEndpoint,
    OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier,
    _is_placeholder_answer,
    discover_model,
)
from .v1_surrogate import semantic_entropy


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run V1 evolution with an API optimizer, editor, legality verifier, and measured target model."
    )
    parser.add_argument(
        "--evaltree-root",
        type=Path,
        default=_default_evaltree_root(),
        help="EvalTree checkout root; defaults to the directory next to Aevolve.",
    )
    parser.add_argument(
        "--openevolve-root",
        type=Path,
        default=_default_openevolve_root(),
        help="OpenEvolve checkout containing openevolve/api.py.",
    )
    evaltree_environment = parser.add_mutually_exclusive_group()
    evaltree_environment.add_argument(
        "--evaltree-python",
        type=Path,
        help="Python executable override for local debugging.",
    )
    evaltree_environment.add_argument(
        "--evaltree-conda-env",
        help="Named conda environment used to run the isolated EvalTree worker.",
    )
    parser.add_argument(
        "--conda-executable",
        default=os.environ.get("CONDA_EXE", "conda"),
        help="Conda executable used by --evaltree-conda-env.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/aevolve_v1"))
    parser.add_argument("--optimizer-api-base", default="http://localhost:8001/v1")
    parser.add_argument(
        "--optimizer-model", default=os.environ.get("AEVOLVE_OPTIMIZER_MODEL", "auto")
    )
    parser.add_argument(
        "--optimizer-api-key",
        default=os.environ.get("AEVOLVE_OPTIMIZER_API_KEY", "dummy"),
    )
    parser.add_argument("--editor-api-base", "--editor1-api-base", dest="editor_api_base", default="http://localhost:8002/v1")
    parser.add_argument(
        "--editor-model", "--editor1-model", dest="editor_model", default=os.environ.get("AEVOLVE_EDITOR_MODEL", "auto")
    )
    parser.add_argument(
        "--editor-api-key", "--editor1-api-key", dest="editor_api_key",
        default=os.environ.get("AEVOLVE_EDITOR_API_KEY", "dummy"),
    )
    parser.add_argument("--verifier-api-base", "--editor2-api-base", dest="verifier_api_base", default="http://localhost:8003/v1")
    parser.add_argument(
        "--verifier-model", "--editor2-model", dest="verifier_model", default=os.environ.get("AEVOLVE_VERIFIER_MODEL", "auto")
    )
    parser.add_argument(
        "--verifier-api-key", "--editor2-api-key", dest="verifier_api_key",
        default=os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy"),
    )
    parser.add_argument("--target-api-base", default="http://localhost:8004/v1")
    parser.add_argument(
        "--target-model", default=os.environ.get("AEVOLVE_TARGET_MODEL", "auto")
    )
    parser.add_argument(
        "--target-api-key", default=os.environ.get("AEVOLVE_TARGET_API_KEY", "dummy")
    )
    parser.add_argument("--gradient-api-base", default="http://localhost:8004/v1")
    parser.add_argument("--gradient-api-key", default="dummy")
    parser.add_argument("--kbu-samples", type=int, default=4)
    parser.add_argument("--kbu-q-low", type=float, default=0.25)
    parser.add_argument("--kbu-q-high", type=float, default=0.75)
    parser.add_argument("--kbu-min-coverage", type=float, default=0.50)
    parser.add_argument("--kbu-calibration-size", type=int, default=12)
    parser.add_argument("--skip-kbu-calibration", action="store_true")
    parser.add_argument("--gradient-subset-size", type=int, default=6)
    parser.add_argument("--score-mode", choices=("gate_then_gradient", "geometric"), default="geometric")
    parser.add_argument(
        "--baseline-anchor-workers",
        type=int,
        default=8,
        help="Concurrent target/verifier requests used to screen the complete dataset.",
    )
    parser.add_argument(
        "--baseline-anchor-margin",
        type=int,
        default=2,
        help="Extra baseline-correct anchors retained beyond --legal-sample-count.",
    )
    parser.add_argument(
        "--baseline-target-api-base",
        help="Optional faster API used only for baseline anchor solving.",
    )
    parser.add_argument(
        "--baseline-target-model",
        help="Model served by --baseline-target-api-base; should match the frozen target checkpoint.",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--num-islands", type=int, default=4)
    parser.add_argument("--max-seeds", type=int, default=4)
    parser.add_argument("--seed-mode", choices=("joint",), default="joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--editor-workers", type=int, default=4)
    parser.add_argument(
        "--legal-sample-count",
        type=int,
        default=16,
        help="Deprecated compatibility option; scoring now uses every valid edit in the fixed pool.",
    )
    parser.add_argument("--verifier-max-attempts", type=int, default=4)
    parser.add_argument(
        "--eval-pool-size",
        type=int,
        default=50,
        help="Number of immutable candidate source IDs persisted in the evaluation pool.",
    )
    parser.add_argument(
        "--eval-pool-seed",
        type=int,
        default=42,
        help="Stable seed used only to materialize the isolated fitness pool.",
    )
    parser.add_argument("--duplicate-retries", type=int, default=2)
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of globally ranked legal datasets to export after search.",
    )
    parser.add_argument("--finetune-eval-size", type=int, default=64)
    parser.add_argument("--finetune-eval-seed", type=int, default=1042)
    parser.add_argument("--recompute-crossover", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(
        args.iterations,
        args.num_islands,
        args.max_seeds,
        args.editor_workers,
        args.verifier_max_attempts,
        args.baseline_anchor_workers,
        args.top_k,
        args.finetune_eval_size,
    ) < 1:
        parser.error("numeric run limits must be positive")
    if args.duplicate_retries < 0:
        parser.error("--duplicate-retries must be non-negative")
    if args.baseline_anchor_margin < 0:
        parser.error("--baseline-anchor-margin must be non-negative")
    eval_pool_size = args.eval_pool_size

    evaltree_root = args.evaltree_root.expanduser().resolve()
    openevolve_root = args.openevolve_root.expanduser().resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = synthetic400_artifacts(evaltree_root)
    dataset_path = evaltree_root / "Datasets" / "SyntheticMath400" / "dataset.jsonl"
    if args.evaltree_python or args.evaltree_conda_env:
        imported = _load_evaltree_subprocess(
            args.evaltree_python,
            args.evaltree_conda_env,
            args.conda_executable,
            evaltree_root,
            output / "evaltree_import.json",
            args.recompute_crossover,
        )
    else:
        imported = EvalTreeBridge(evaltree_root).load(
            artifacts,
            use_fixed_crossover=not args.recompute_crossover,
            min_support=15,
            accuracy_threshold=0.50,
            min_interaction_gain=0.20,
        )
    involved = {identifier for card in imported.joint_cards for identifier in card.components}
    atomic = tuple(card for card in imported.atomic_cards if card.id in involved)
    cards_path = output / "weakness_cards.json"
    cards_path.write_text(
        json.dumps(
            {
                "atomic": [card.to_dict() for card in atomic],
                "joint": [card.to_dict() for card in imported.joint_cards],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output / "crossover_report.json").write_text(
        json.dumps(imported.crossover_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dataset = load_jsonl(dataset_path)
    correctness = [
        int(value)
        for value in json.loads(artifacts.results_path.read_text(encoding="utf-8"))
    ]
    seeds = V1SeedCompiler().compile(atomic, imported.joint_cards)
    if args.seed_mode == "joint":
        seeds = [row for row in seeds if row.origin == "evaltree_crossover"]
    seeds = _balanced_prefix(seeds, args.max_seeds)
    known = {card.id for card in atomic}
    for seed in seeds:
        report = validate_v1_program(seed, known, regenerate_only=True, joint_only=True)
        if not report.valid:
            raise RuntimeError(f"invalid compiled seed {seed.program_id}: {report.violations}")

    atomic_by_id = {card.id: card for card in atomic}
    target_members = {}
    for seed in seeds:
        target = tuple(seed.target.weakness_ids)
        member_sets = [set(atomic_by_id[value].positive_samples) for value in target]
        target_members[target] = set.intersection(*member_sets)

    baseline_screen_path = output / "target_baseline_screen.json"
    if args.dry_run:
        baseline_correct_ids = set(map(str, range(len(dataset))))
        baseline_screen = {
            "kind": "target_baseline_screen",
            "status": "skipped_in_dry_run",
            "correct_ids": sorted(baseline_correct_ids, key=int),
        }
    else:
        baseline_screen = _screen_target_baselines(
            dataset,
            set(map(str, range(len(dataset)))),
            cache_path=baseline_screen_path,
            target_api_base=args.baseline_target_api_base or args.target_api_base,
            target_model=args.baseline_target_model or args.target_model,
            target_api_key=args.target_api_key,
            verifier_api_base=args.verifier_api_base,
            verifier_model=args.verifier_model,
            verifier_api_key=args.verifier_api_key,
            max_workers=args.baseline_anchor_workers,
        )
        baseline_correct_ids = set(baseline_screen["correct_ids"])

    targets = list(target_members)
    assigned = _strict_lineage_pools(
        baseline_correct_ids,
        target_members,
        max_size=eval_pool_size,
        seed=args.eval_pool_seed,
    )
    for target in targets:
        print(
            "strict baseline-correct A+B pool for {}: {}/{} samples (cap={})".format(
                "+".join(target), len(assigned[target]), len(target_members[target]),
                eval_pool_size,
            )
        )
        if not assigned[target]:
            raise RuntimeError(
                "lineage {} has no baseline-correct strict A+B source; it cannot be "
                "scored without violating target membership".format("+".join(target))
            )
    selected_ids = sorted(
        {index_id for target in targets for index_id in assigned[target]}, key=int
    )
    eval_pool_path = output / "eval_pool.json"
    expected_pool = build_fixed_evaluation_pool(
        dataset,
        correctness,
        size=len(selected_ids),
        seed=args.eval_pool_seed,
        candidate_ids=selected_ids,
    )
    if eval_pool_path.exists():
        eval_pool = load_fixed_evaluation_pool(eval_pool_path)
        if eval_pool != expected_pool:
            raise RuntimeError(
                f"existing permanent evaluation pool conflicts with the 400-question "
                f"baseline screen: {eval_pool_path}; use a new --output-dir"
            )
    else:
        eval_pool = expected_pool
        eval_pool_path.write_text(
            json.dumps(eval_pool.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    target_pool_dir = output / "target_eval_pools"
    target_pool_dir.mkdir(exist_ok=True)
    target_eval_pools = {}
    for index, seed in enumerate(seeds):
        target = tuple(seed.target.weakness_ids)
        eligible = assigned[target]
        target_pool = build_fixed_evaluation_pool(
            dataset,
            correctness,
            size=len(eligible),
            seed=args.eval_pool_seed + index,
            candidate_ids=eligible,
            target_weakness_ids=target,
        )
        target_pool_path = target_pool_dir / ("__AND__".join(target) + ".json")
        if target_pool_path.exists():
            existing_target_pool = load_fixed_evaluation_pool(target_pool_path)
            if existing_target_pool != target_pool:
                raise RuntimeError(
                    f"existing target anchor pool conflicts with requested settings: "
                    f"{target_pool_path}; use a new --output-dir"
                )
        else:
            target_pool_path.write_text(
                json.dumps(target_pool.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        target_eval_pools[target] = target_pool_path
    all_anchor_ids = {
        sample_id
        for path in target_eval_pools.values()
        for sample_id in load_fixed_evaluation_pool(path).sample_ids
    }
    finetune_holdout_path = output / "finetune_holdout.json"
    finetune_holdout = _build_finetune_holdout(
        dataset,
        excluded_ids=set(eval_pool.sample_ids) | all_anchor_ids,
        size=args.finetune_eval_size,
        seed=args.finetune_eval_seed,
    )
    if finetune_holdout_path.exists():
        existing_holdout = json.loads(finetune_holdout_path.read_text(encoding="utf-8"))
        if existing_holdout != finetune_holdout:
            raise RuntimeError(
                "existing fine-tune holdout conflicts with requested settings; "
                "use the original size/seed/data or a new --output-dir"
            )
    else:
        finetune_holdout_path.write_text(
            json.dumps(finetune_holdout, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    population_dir = output / "initial_population"
    population_dir.mkdir(exist_ok=True)
    for index, seed in enumerate(seeds):
        (population_dir / f"seed_{index:02d}.json").write_text(
            serialize_v1_genome(seed), encoding="utf-8"
        )
    kbu_low, kbu_high = args.kbu_q_low, args.kbu_q_high
    calibration_path = output / "kbu_calibration.json"
    if not args.dry_run and not args.skip_kbu_calibration:
        calibration = _calibrate_kbu(
            dataset, correctness, eval_pool.sample_ids,
            api_base=args.target_api_base, model=args.target_model,
            api_key=args.target_api_key, sample_size=args.kbu_calibration_size,
            k=args.kbu_samples,
        )
        calibration_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
        kbu_low, kbu_high = calibration["q_low"], calibration["q_high"]
    settings = V1OpenEvolveSettings(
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
        gradient_api_base=args.gradient_api_base,
        gradient_api_key=args.gradient_api_key,
        iterations=args.iterations,
        num_islands=args.num_islands,
        random_seed=args.seed,
        editor_workers=args.editor_workers,
        stage2_sample_limit=args.legal_sample_count,
        stage3_sample_limit=args.legal_sample_count,
        verifier_max_attempts=args.verifier_max_attempts,
        duplicate_retries=args.duplicate_retries,
        eval_pool_path=str(eval_pool_path),
        kbu_samples=args.kbu_samples,
        kbu_q_low=kbu_low,
        kbu_q_high=kbu_high,
        min_boundary_coverage=args.kbu_min_coverage,
        gradient_subset_size=args.gradient_subset_size,
        score_mode=args.score_mode,
    )
    manifest = {
        "schema_version": 1,
        "object": "WeaknessEditProgram",
        "primitive_operators": ["REGENERATE"],
        "controls": [],
        "optimizer": {
            "api_base": settings.optimizer_api_base,
            "model": settings.optimizer_model,
            "duplicate_retries": settings.duplicate_retries,
        },
        "editor": {"api_base": settings.editor_api_base, "model": settings.editor_model},
        "verifier": {"api_base": settings.verifier_api_base, "model": settings.verifier_model},
        "target_model": {
            "mode": "fixed_seed_kbu_sampling",
            "api_base": settings.target_api_base,
            "model": settings.target_model,
            "kbu_samples": settings.kbu_samples,
            "boundary_band": [settings.kbu_q_low, settings.kbu_q_high],
            "combined_score": settings.score_mode,
            "selection_metric": (
                "geometric_positive_gradient_alignment_x_kbu_boundary_score"
                if settings.score_mode == "geometric"
                else "positive_lora_gradient_alignment_after_kbu_gate"
            ),
            "baseline_cache": "source_id_scoped",
            "baseline_anchor_filter": "target_model_correct_only",
            "baseline_anchor_margin": args.baseline_anchor_margin,
        },
        "gradient_worker": {
            "api_base": settings.gradient_api_base,
            "subset_size": settings.gradient_subset_size,
            "lora_parameter_space": "q_proj,k_proj,v_proj,o_proj",
            "weakness_gradient_cache": True,
        },
        "kbu_calibration": {
            "path": str(calibration_path),
            "empirical": not args.dry_run and not args.skip_kbu_calibration,
            "sample_size": args.kbu_calibration_size,
        },
        "editor_execution": "fixed_candidate_pool_until_verifier_legal_quota",
        "verifier_max_attempts_per_source": settings.verifier_max_attempts,
        "crossover_mode": "recomputed" if args.recompute_crossover else "fixed",
        "seed_ids": [seed.program_id for seed in seeds],
        "uses_real_openevolve": not args.dry_run,
        "uses_editor": not args.dry_run,
        "uses_peer_review": False,
        "uses_math_verify": False,
        "evaluation_pool": {
            "mode": "full400_strict_A+B_baseline_correct_up_to_50_per_lineage",
            "path": str(eval_pool_path),
            "size": len(eval_pool.sample_ids),
            "seed": eval_pool.seed,
            "fingerprint": eval_pool.fingerprint,
            "required_legal_samples": None,
            "immutable_source_ids": True,
            "score_all_valid_edits_after_fixed_pool_exhaustion": True,
            "mutable_program_fields_used_for_selection": [],
            "conditioning_field": "frozen TARGET.weakness_ids",
            "calibration_pool_only": False,
            "unrelated_baseline_correct_fallback": False,
            "target_pools": [
                {
                    "target": list(target),
                    "path": str(path),
                    "size": len(load_fixed_evaluation_pool(path).sample_ids),
                }
                for target, path in target_eval_pools.items()
            ],
            "baseline_screen": {
                "path": str(baseline_screen_path),
                "status": baseline_screen.get("status", "complete"),
                "screened": int(baseline_screen.get("screened", 0)),
                "correct": len(baseline_screen.get("correct_ids", ())),
                "failed": len(baseline_screen.get("failed_ids", ())),
            },
        },
        "mutation_protocol": {
            "type": "typed_semantic_patch",
            "one_patch_per_iteration": True,
            "parent_trace_feedback": "compressed_external_trace_v2",
            "parent_context_snapshot": "immutable_before_optimizer",
            "child_evaluation": "independent",
            "trace_store": "append_only_jsonl_plus_json_indexes",
            "system_managed_fields": [
                "program_id",
                "parent_program_id",
                "version",
                "origin",
            ],
        },
        "strength_compiler": {
            "version": "operator_specific_v1",
            "entry_count": 90,
            "fingerprint": strength_compiler_fingerprint(),
        },
        "top_k": {
            "size": args.top_k,
            "selection_metric": "combined_score",
            "post_search_dataset_export": True,
            "post_finetune_metric": "finetuned_accuracy_minus_baseline_accuracy",
            "heldout_path": str(finetune_holdout_path),
            "heldout_size": len(finetune_holdout["samples"]),
            "heldout_seed": args.finetune_eval_seed,
            "heldout_fingerprint": finetune_holdout["fingerprint"],
        },
        "paths": {
            "aevolve_source": str(Path(__file__).resolve().parent),
            "evaltree_root": str(evaltree_root),
            "openevolve_root": str(openevolve_root),
            "evaltree_python": str(args.evaltree_python) if args.evaltree_python else None,
            "evaltree_conda_env": args.evaltree_conda_env,
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f"\nPrepared V1 pipeline: {output}")
        return
    adapter = V1OpenEvolveAdapter(openevolve_root)
    resolved = adapter.resolve_models(settings)
    result = adapter.run_population(
        seeds,
        weakness_ids=known,
        cards_path=cards_path,
        dataset_path=dataset_path,
        results_path=artifacts.results_path,
        output_dir=output / "openevolve",
        settings=resolved,
        eval_pool_paths=target_eval_pools,
    )
    top_k_error = None
    try:
        top_k = export_top_k(output, top_k=args.top_k)
    except RuntimeError as exc:
        top_k = ()
        top_k_error = str(exc)
        (output / "top_k_failure.json").write_text(
            json.dumps({"error": top_k_error}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    final = {
        **manifest,
        "resolved_models": {
            "optimizer": resolved.optimizer_model,
            "editor": resolved.editor_model,
            "verifier": resolved.verifier_model,
            "target": resolved.target_model,
        },
        "best_seed_id": result.best.seed_id if result.best else None,
        "best_score": result.best.best_score if result.best else None,
        "best_program": result.best.best_genome.program.to_dict() if result.best else None,
        "top_k_candidates": [candidate.to_dict() for candidate in top_k],
        "top_k_error": top_k_error,
    }
    (output / "final_result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(final, ensure_ascii=False, indent=2))


def _balanced_prefix(programs, limit: int):
    by_target: dict[tuple[str, ...], list] = {}
    for program in programs:
        by_target.setdefault(program.target.weakness_ids, []).append(program)
    output = []
    groups = [by_target[key] for key in sorted(by_target)]
    # First cover distinct weaknesses, rotating the initial primitive family.
    for index, group in enumerate(groups):
        if len(output) >= limit:
            break
        output.append(group.pop(index % len(group)))
    # Then fill remaining budget round-robin across targets and operators.
    while len(output) < limit and any(groups):
        for group in groups:
            if group and len(output) < limit:
                output.append(group.pop(0))
    return output


def _strict_lineage_pools(correct_ids, target_members, *, max_size: int, seed: int):
    """Build fixed pools from baseline-correct strict A+B members only."""
    correct = set(map(str, correct_ids))
    output = {}
    for index, (target, members) in enumerate(target_members.items()):
        eligible = sorted(correct & set(map(str, members)), key=int)
        if len(eligible) > max_size:
            eligible = random.Random(seed + index).sample(eligible, max_size)
        output[tuple(target)] = tuple(eligible)
    return output


def _build_finetune_holdout(dataset, *, excluded_ids, size: int, seed: int):
    excluded = {int(value) for value in excluded_ids}
    available = [index for index in range(len(dataset)) if index not in excluded]
    if size > len(available):
        raise ValueError("fine-tune holdout exceeds data remaining after the search pool")
    chosen = random.Random(seed).sample(available, size)
    samples = []
    for index in chosen:
        row = dataset[index]
        samples.append(
            {
                "source_index_id": str(index),
                "problem": str(row.get("problem", row.get("input", row.get("question", "")))),
                "answer": str(row.get("answer", row.get("output", ""))),
                "solution": str(row.get("solution", row.get("rationale", ""))),
            }
        )
    canonical = json.dumps(samples, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "kind": "fixed_finetune_holdout",
        "seed": seed,
        "excluded_search_pool_ids": sorted(map(str, excluded_ids), key=int),
        "samples": samples,
        "fingerprint": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _screen_target_baselines(
    dataset,
    candidate_ids,
    *,
    required_groups=None,
    required_correct_per_group: int | None = None,
    cache_path: Path,
    target_api_base: str,
    target_model: str,
    target_api_key: str,
    verifier_api_base: str,
    verifier_model: str,
    verifier_api_key: str,
    max_workers: int,
):
    """Persistently retain only A+B sources the frozen target solves correctly."""
    candidate_ids = sorted(set(map(str, candidate_ids)), key=int)
    resolved_target = (
        discover_model(target_api_base, target_api_key)
        if target_model == "auto"
        else target_model
    )
    resolved_verifier = (
        discover_model(verifier_api_base, verifier_api_key)
        if verifier_model == "auto"
        else verifier_model
    )
    source_rows = []
    for index_id in candidate_ids:
        row = dataset[int(index_id)]
        source_rows.append(
            {
                "source_index_id": index_id,
                "problem": str(row.get("problem", row.get("input", row.get("question", "")))),
                "answer": str(row.get("answer", row.get("output", ""))),
                "solution": str(row.get("solution", row.get("rationale", ""))),
            }
        )
    source_fingerprint = hashlib.sha256(
        json.dumps(
            source_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    identity = {
        "schema_version": 1,
        "kind": "target_baseline_screen",
        "target_api_base": target_api_base,
        "target_model": resolved_target,
        "verifier_api_base": verifier_api_base,
        "verifier_model": resolved_verifier,
        "source_fingerprint": source_fingerprint,
        "candidate_ids": candidate_ids,
    }
    rows = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if any(cached.get(key) != value for key, value in identity.items()):
            raise RuntimeError(
                f"existing target baseline screen conflicts with this run: {cache_path}; "
                "use a new --output-dir"
            )
        rows = {
            str(row["source_index_id"]): row
            for row in cached.get("rows", ())
        }
        # Older target prompts used the literal text "final answer" as a schema
        # example.  Some models copied it, and a permissive LLM judge could then
        # produce a false-positive verdict.  Repair such cache rows locally.
        for row in rows.values():
            if _is_placeholder_answer(str(row.get("prediction_answer", ""))):
                row["correct"] = False
                row["screen_error"] = "invalid_cached_placeholder_answer"
                row["verdict_reason"] = "placeholder answer cannot be a correct anchor"

    target = OpenAICompatibleTargetModel(
        EditorEndpoint(target_api_base, resolved_target, target_api_key, 1000)
    )
    verifier = OpenAICompatibleVerifier(
        EditorEndpoint(verifier_api_base, resolved_verifier, verifier_api_key, 1000)
    )

    def evaluate_one(source):
        prediction = target.solve(source["problem"])
        verdict = verifier.judge_target_answer(
            problem=source["problem"],
            reference_answer=source["answer"],
            reference_solution=source["solution"],
            prediction=prediction,
        )
        return {
            "source_index_id": source["source_index_id"],
            "correct": bool(verdict.correct),
            "prediction_answer": prediction.answer,
            "prediction_solution": prediction.solution,
            "verdict_reason": verdict.reason,
        }

    def persist(status):
        ordered = [rows[index_id] for index_id in candidate_ids if index_id in rows]
        correct_ids = [row["source_index_id"] for row in ordered if row["correct"]]
        failed_ids = [
            row["source_index_id"] for row in ordered if row.get("screen_error")
        ]
        payload = {
            **identity,
            "status": status,
            "screened": len(ordered),
            "correct_ids": correct_ids,
            "failed_ids": failed_ids,
            "rows": ordered,
        }
        cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return payload

    source_by_id = {row["source_index_id"]: row for row in source_rows}
    groups = {
        str(name): set(map(str, members))
        for name, members in (required_groups or {}).items()
    }

    def group_deficits():
        if not groups or required_correct_per_group is None:
            return {}
        correct = {index_id for index_id, row in rows.items() if row["correct"]}
        return {
            name: max(0, required_correct_per_group - len(members & correct))
            for name, members in groups.items()
        }

    missing_ids = [index_id for index_id in candidate_ids if index_id not in rows]
    if missing_ids:
        print(
            f"screening target baseline anchors: {len(rows)}/{len(candidate_ids)} cached, "
            f"{len(missing_ids)} remaining"
        )
        while missing_ids:
            deficits = group_deficits()
            if deficits and not any(deficits.values()):
                break
            if deficits:
                needed = {name for name, value in deficits.items() if value > 0}
                missing_ids.sort(
                    key=lambda index_id: (
                        -sum(index_id in groups[name] for name in needed), int(index_id)
                    )
                )
            batch_ids = missing_ids[:max_workers]
            missing_ids = missing_ids[max_workers:]
            with ThreadPoolExecutor(max_workers=len(batch_ids)) as executor:
                futures = {
                    executor.submit(evaluate_one, source_by_id[index_id]): source_by_id[index_id]
                    for index_id in batch_ids
                }
                for future in as_completed(futures):
                    source = futures[future]
                    try:
                        result = future.result()
                        rows[result["source_index_id"]] = result
                        payload = persist("in_progress")
                        print(
                            "baseline screened {}/{}; correct={}".format(
                                payload["screened"], len(candidate_ids), len(payload["correct_ids"])
                            )
                        )
                    except Exception as exc:
                        # A malformed/empty response is evidence that this source is
                        # not a usable baseline-correct anchor.  Persist it as an
                        # incorrect row instead of discarding all completed work and
                        # aborting the whole experiment.
                        error = f"{type(exc).__name__}:{exc}"
                        raw_response = getattr(exc, "raw_response", None)
                        result = {
                            "source_index_id": source["source_index_id"],
                            "correct": False,
                            "prediction_answer": "",
                            "prediction_solution": "",
                            "verdict_reason": "baseline screening request failed",
                            "screen_error": error,
                        }
                        if raw_response:
                            result["raw_error_response"] = str(raw_response)[:4000]
                        rows[source["source_index_id"]] = result
                        payload = persist("in_progress_with_errors")
                        print(
                            "baseline screened {}/{}; correct={}; failed={} [{}]".format(
                                payload["screened"],
                                len(candidate_ids),
                                len(payload["correct_ids"]),
                                len(payload["failed_ids"]),
                                source["source_index_id"],
                            )
                        )
    deficits = group_deficits()
    failed_count = sum(
        int(str(row.get("screen_error", "")).strip() != "") for row in rows.values()
    )
    if deficits and not any(deficits.values()):
        status = "quota_satisfied_with_errors" if failed_count else "quota_satisfied"
    else:
        status = "complete_with_errors" if failed_count else "complete"
    payload = persist(status)
    print(
        "target baseline screen {}: {} correct, {} failed among {} screened "
        "({} candidates)".format(
            status,
            len(payload["correct_ids"]),
            len(payload["failed_ids"]),
            payload["screened"],
            len(candidate_ids),
        )
    )
    return payload


def _calibrate_kbu(
    dataset, correctness, pool_ids, *, api_base: str, model: str,
    api_key: str, sample_size: int, k: int,
):
    if sample_size < 4 or k < 2:
        raise ValueError("KBU calibration requires at least 4 questions and K>=2")
    resolved = discover_model(api_base, api_key) if model == "auto" else model
    target = OpenAICompatibleTargetModel(EditorEndpoint(api_base, resolved, api_key, 1000))
    hard = [str(i) for i in pool_ids if int(correctness[int(i)]) == 0]
    easy = [str(i) for i in pool_ids if int(correctness[int(i)]) == 1]
    half = sample_size // 2
    chosen = (hard[:half] + easy[:half])
    if len(chosen) < sample_size:
        chosen += [str(i) for i in pool_ids if str(i) not in chosen][:sample_size-len(chosen)]
    seeds = (11, 23, 37, 53, 71, 89, 107, 131)[:k]
    values, rows = [], []
    for index_id in chosen:
        row = dataset[int(index_id)]
        problem = str(row.get("problem", row.get("input", row.get("question", ""))))
        answers = [target.solve(problem, temperature=0.7, top_p=0.9, seed=seed).answer for seed in seeds]
        value = semantic_entropy(answers)
        values.append(value)
        rows.append({"source_index_id": index_id, "kbu": value})
    cuts = quantiles(values, n=5, method="inclusive")
    low, high = float(cuts[0]), float(cuts[3])
    # With K=4 entropy is discrete and Q20 often collapses to zero. Zero means a
    # stable prediction (correct or confidently wrong), not the capability boundary.
    positive = sorted(value for value in values if value > 1e-9)
    if low <= 1e-9 and positive:
        low = float(positive[0])
    if high - low < 1e-6:
        low, high = max(0.0, low - 0.20), min(1.0, high + 0.20)
    return {"schema_version": 1, "kind": "empirical_kbu_band", "q_low": low,
            "q_high": high, "k": k, "sampling_seeds": list(seeds), "samples": rows}


def _load_evaltree_subprocess(
    python: Path | None,
    conda_env: str | None,
    conda_executable: str,
    evaltree_root: Path,
    artifact_path: Path,
    recompute: bool,
) -> EvalTreeImportResult:
    if conda_env:
        conda = shutil.which(conda_executable)
        if conda is None:
            raise FileNotFoundError(f"Conda executable not found: {conda_executable}")
        prefix = [conda, "run", "--no-capture-output", "-n", conda_env, "python"]
    elif python is not None:
        executable = python.expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"EvalTree Python executable not found: {executable}")
        prefix = [str(executable)]
    else:
        raise ValueError("an EvalTree conda environment or Python executable is required")
    command = [
        *prefix,
        str(Path(__file__).resolve().with_name("evaltree_worker.py")),
        "--evaltree-root",
        str(evaltree_root),
        "--output",
        str(artifact_path),
    ]
    if recompute:
        command.append("--recompute-crossover")
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"EvalTree worker failed ({completed.returncode}): {detail[-2000:]}")
    return EvalTreeImportResult.from_dict(
        json.loads(artifact_path.read_text(encoding="utf-8"))
    )


def _default_evaltree_root() -> Path:
    return Path(__file__).resolve().parent.parent / "EvalTree"


def _default_openevolve_root() -> Path:
    package_root = Path(__file__).resolve().parent
    candidates = (
        package_root / "openevolve",
        package_root.parents[1] / "openevolve",
    )
    return next(
        (path for path in candidates if (path / "openevolve" / "api.py").is_file()),
        candidates[0],
    )


if __name__ == "__main__":
    main()
