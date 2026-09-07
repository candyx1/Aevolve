"""Recover KBU/gradient scoring from already generated Stage3 traces."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from .evaltree_bridge import synthetic400_artifacts
from .v1_editor import (
    EditedSample, EditorEndpoint, EditorTrace, OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier, TargetModelEvaluator, VerifierVerdict,
)
from .v1_interpreter import EditorRequest, SelectedSample, load_jsonl
from .v1_runtime import V1RuntimeConfig, V1RuntimeEvaluator
from .v1_schema import WeaknessEditProgram
from .v1_surrogate import GradientClient
from .v1_topk import export_top_k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaltree-root", type=Path, required=True)
    parser.add_argument("--verifier-api-base", required=True)
    parser.add_argument("--verifier-model", required=True)
    parser.add_argument("--target-api-base", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--gradient-api-base", required=True)
    parser.add_argument(
        "--api-key", default=os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy")
    )
    parser.add_argument("--kbu-samples", type=int, default=4)
    parser.add_argument("--gradient-subset-size", type=int, default=6)
    parser.add_argument("--min-validity", type=float, default=0.80)
    parser.add_argument("--min-boundary-coverage", type=float, default=0.50)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    root = args.output_dir.expanduser().resolve()
    calibration = json.loads((root / "kbu_calibration.json").read_text(encoding="utf-8"))
    q_low = float(calibration["q_low"])
    if q_low <= 1e-9:
        positive = sorted(float(row["kbu"]) for row in calibration.get("samples", [])
                          if float(row["kbu"]) > 1e-9)
        if positive:
            q_low = positive[0]
    evaltree = args.evaltree_root.expanduser().resolve()
    artifacts = synthetic400_artifacts(evaltree)
    dataset_path = evaltree / "Datasets" / "SyntheticMath400" / "dataset.jsonl"
    dataset = load_jsonl(dataset_path)
    verifier = OpenAICompatibleVerifier(EditorEndpoint(
        args.verifier_api_base, args.verifier_model, args.api_key, 1000))
    target_evaluator = TargetModelEvaluator(
        OpenAICompatibleTargetModel(EditorEndpoint(
            args.target_api_base, args.target_model, args.api_key, 1000)),
        verifier, max_workers=4, kbu_samples=args.kbu_samples,
    )
    gradient_client = GradientClient(args.gradient_api_base, args.api_key, 1000)
    runtimes = {}

    def runtime_for(program: WeaknessEditProgram) -> V1RuntimeEvaluator:
        target = tuple(program.target.weakness_ids)
        if target in runtimes:
            return runtimes[target]
        target_path = root / "target_eval_pools" / ("__AND__".join(target) + ".json")
        # Old artifacts used one unconditioned pool.  Preserve recovery support
        # for them, while new runs recover with the exact A+B anchor pool used
        # during their original lineage.
        pool_path = target_path if target_path.exists() else root / "eval_pool.json"
        runtime = V1RuntimeEvaluator.from_files(
            cards_path=root / "weakness_cards.json", dataset_path=dataset_path,
            results_path=artifacts.results_path, generation=None,  # unused in recovery
            target_evaluator=target_evaluator,
            gradient_client=gradient_client,
            config=V1RuntimeConfig(
                eval_pool_path=str(pool_path),
                kbu_q_low=q_low,
                kbu_q_high=float(calibration["q_high"]),
                min_boundary_coverage=args.min_boundary_coverage,
                gradient_subset_size=args.gradient_subset_size,
            ),
        )
        runtimes[target] = runtime
        return runtime
    source_paths = [p for p in sorted(root.glob("openevolve/**/editor_traces/*.stage3.json"))
                    if ".recovered.stage3.json" not in p.name]
    recovered = skipped = 0
    for path in source_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        program = WeaknessEditProgram.from_dict(payload["program"])
        traces = payload.get("traces", [])
        accepted = []
        for row in traces:
            edited_row, verdict_row = row.get("edited"), row.get("verification")
            if not edited_row or not verdict_row or not verdict_row.get("legal", False):
                continue
            index_id = str(row["source_index_id"])
            source_row = dataset[int(index_id)]
            source = SelectedSample(
                index_id, str(source_row.get("id", index_id)),
                str(source_row.get("problem", source_row.get("input", source_row.get("question", "")))),
                str(source_row.get("answer", "")),
                str(source_row.get("solution", source_row.get("metadata", {}).get("reference_solution", ""))),
                dict(source_row.get("metadata", {})),
            )
            request = EditorRequest(str(row.get("request_id", "recovered")), source,
                                    int(row.get("variant_index", 0)), program, (), "")
            accepted.append(EditorTrace(request, EditedSample(**edited_row),
                                        VerifierVerdict(**verdict_row)))
        validity = len(accepted) / max(1, len(traces))
        if validity < args.min_validity:
            skipped += 1
            continue
        results = target_evaluator.evaluate(accepted)
        metrics = dict(payload.get("metrics", {}))
        metrics.update(runtime_for(program)._surrogate_metrics(program, accepted, results))
        metrics.update({"validity_rate": validity, "validity_gate_passed": 1.0,
                        "generation_complete": 1.0, "stage3_passed": 1.0,
                        "recovered_from_existing_trace": 1.0})
        payload["metrics"] = metrics
        payload["target_evaluations"] = [asdict(row) for row in results]
        recovered_path = path.with_name(path.name[:-12] + ".recovered.stage3.json")
        recovered_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        recovered += 1
        print(f"recovered {recovered}/{len(source_paths)}: {recovered_path.name} score={metrics['combined_score']:.4f}")
    top_k_error = None
    try:
        candidates = export_top_k(root, top_k=args.top_k)
    except RuntimeError as exc:
        candidates = ()
        top_k_error = str(exc)
    print(json.dumps({"source_traces": len(source_paths), "recovered": recovered,
                      "skipped_low_validity": skipped,
                      "top_k_error": top_k_error,
                      "top_k": [row.to_dict() for row in candidates]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
