from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .evaltree_bridge import EvalTreeBridge, synthetic400_artifacts
from .genome_io import serialize_genome
from .openevolve_adapter import OpenEvolveDSLAdapter, OpenEvolveSettings
from .seeds import SeedCompiler, SeedCompilerConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run EvalTree + Stage 4.5 crossover + real OpenEvolve DSL evolution."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/aevolve_openevolve"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--num-islands", type=int, default=4)
    parser.add_argument("--max-ast-edits", type=int, default=2)
    parser.add_argument("--max-seeds", type=int, default=4)
    parser.add_argument("--seed-mode", choices=("joint", "single", "all"), default="joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recompute-crossover", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=os.environ.get("AEVOLVE_LLM_MODEL", ""))
    parser.add_argument("--api-base", default=os.environ.get("AEVOLVE_LLM_API_BASE", ""))
    parser.add_argument("--api-key", default=os.environ.get("AEVOLVE_LLM_API_KEY", ""))
    args = parser.parse_args()
    if args.iterations < 1 or args.max_seeds < 1 or args.max_ast_edits < 1:
        parser.error("iterations, max-seeds, and max-ast-edits must be positive")

    project_root = args.project_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = synthetic400_artifacts(project_root)
    imported = EvalTreeBridge(project_root).load(
        artifacts,
        use_fixed_crossover=not args.recompute_crossover,
        min_support=15,
        accuracy_threshold=0.50,
        min_interaction_gain=0.20,
    )
    involved = {identifier for card in imported.joint_cards for identifier in card.components}
    atomic_cards = tuple(card for card in imported.atomic_cards if card.id in involved)
    compiler = SeedCompiler(
        SeedCompilerConfig(include_identity=False, include_generic_hardness=False)
    )
    seeds = compiler.compile(atomic_cards, imported.joint_cards)
    if args.seed_mode == "joint":
        seeds = [program for program in seeds if program.origin == "interaction_joint"]
    elif args.seed_mode == "single":
        seeds = [program for program in seeds if program.origin == "evaltree_single"]
    seeds = seeds[: args.max_seeds]
    if not seeds:
        raise RuntimeError("EvalTree import produced no seeds for the requested seed mode")

    cards_payload = {
        "atomic": [card.to_dict() for card in atomic_cards],
        "joint": [card.to_dict() for card in imported.joint_cards],
    }
    (output / "weakness_cards.json").write_text(
        json.dumps(cards_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "crossover_report.json").write_text(
        json.dumps(imported.crossover_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    seed_dir = output / "initial_population"
    seed_dir.mkdir(exist_ok=True)
    for index, program in enumerate(seeds):
        (seed_dir / f"seed_{index:02d}.json").write_text(
            serialize_genome(program), encoding="utf-8"
        )
    manifest = {
        "evaltree_source": str(project_root / "src_module" / "EvalTree"),
        "openevolve_source": str(project_root / "openevolve" / "openevolve"),
        "uses_real_evaltree_crossover": True,
        "crossover_mode": "recomputed" if args.recompute_crossover else "fixed",
        "uses_real_openevolve": not args.dry_run,
        "seed_mode": args.seed_mode,
        "seed_ids": [program.id for program in seeds],
        "iterations": args.iterations,
        "num_islands": args.num_islands,
        "max_ast_edits": args.max_ast_edits,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f"\nPrepared EvalTree/crossover/DSL inputs: {output}")
        return
    if not args.model or not args.api_base or not args.api_key:
        parser.error(
            "real OpenEvolve requires --model/--api-base/--api-key or "
            "AEVOLVE_LLM_MODEL/AEVOLVE_LLM_API_BASE/AEVOLVE_LLM_API_KEY"
        )
    weakness_ids = {card.id for card in atomic_cards}
    adapter = OpenEvolveDSLAdapter(project_root)
    result = adapter.run_population(
        seeds,
        weakness_ids=weakness_ids,
        source_dir=artifacts.results_path.parent,
        output_dir=output / "openevolve",
        settings=OpenEvolveSettings(
            model=args.model,
            api_base=args.api_base,
            api_key=args.api_key,
            iterations=args.iterations,
            num_islands=args.num_islands,
            max_ast_edits=args.max_ast_edits,
            random_seed=args.seed,
        ),
    )
    final = {
        **manifest,
        "best_seed_id": result.best.seed_id if result.best else None,
        "best_score": result.best.best_score if result.best else None,
        "best_program": result.best.best_program.to_dict() if result.best else None,
    }
    (output / "final_result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
