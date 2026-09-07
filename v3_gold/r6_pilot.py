"""Bounded live pilot: fixed seeds first, then one difficulty-stage mutation."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

from ..openevolve_regenerate_adapter import RegenerateOpenEvolveAdapter, RegenerateOpenEvolveSettings
from ..regenerate_schema import GeneratorProgram
from .utility import atomic_json
from .r6_config import resolve_config
from .contracts import stable_hash


def main():
    import signal
    from .r6_services import terminate_owned
    def interrupted(signum, frame):
        terminate_owned()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openevolve-root", type=Path, default=Path(__file__).resolve().parents[1] / "openevolve")
    parser.add_argument("--skip-mutation", action="store_true")
    args = parser.parse_args()
    try:
        cfg = resolve_config(json.loads(args.config.read_text(encoding="utf-8")))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(f"R6 configuration preflight failed: {exc}")
    if not cfg.get("allow_paid_api"):
        parser.error("live pilot requires allow_paid_api=true; use r6_replay for offline evaluation")
    config_dir = args.output.resolve() / "resolved_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    args.config = config_dir / f"{stable_hash(cfg)}.json"
    atomic_json(args.config, cfg)
    print("R6 target identity: " + cfg["target"]["checkpoint_fingerprint"], flush=True)
    def key(name):
        return os.environ.get(cfg[name].get("api_key_env", "DEEPSEEK_API_KEY"), "")
    adapter = RegenerateOpenEvolveAdapter(args.openevolve_root)
    settings = RegenerateOpenEvolveSettings(
        optimizer_api_base=cfg["optimizer"]["api_base"], optimizer_model=cfg["optimizer"]["model"], optimizer_api_key=key("optimizer"),
        editor_api_base=cfg["editor"]["api_base"], editor_model=cfg["editor"]["model"], editor_api_key=key("editor"),
        verifier_api_base=cfg["verifier"]["api_base"], verifier_model=cfg["verifier"]["model"], verifier_api_key=key("verifier"),
        target_api_base=cfg["target"]["api_bases"][0], target_model=cfg["target"]["model"], target_api_key=key("target"),
        gradient_api_base=cfg.get("gradient_api_base", "http://127.0.0.1:8004/v1"),
        r6_config=str(args.config.resolve()), r6_output=str(args.output.resolve() / "evaluations"), iterations=0)
    seeds = [GeneratorProgram.model_validate_json((args.seeds / f"{name}.json").read_text(encoding="utf-8"))
             for name in ("A_TO_B", "B_TO_A", "JOINT")]
    if any(s.output.attempted_candidates != 16 for s in seeds):
        raise ValueError("pilot freezes 16 attempted slots per seed")
    args.output.mkdir(parents=True, exist_ok=True)
    def run(programs, phase, iterations=0):
        return adapter.run_lineage(context_path=cfg["context_path"], seeds=programs,
            output_dir=args.output / ("one_mutation" if iterations else "fixed"),
            settings=replace(settings, score_phase=phase, iterations=iterations))
    import asyncio
    from .r6_services import services
    async def fixed_reliability():
        async with services(cfg, "editor", args.output / "fixed_editor_logs"):
            return await asyncio.to_thread(run, seeds, "RELIABILITY")
    reliability = asyncio.run(fixed_reliability())
    eligible = [s for s,t in zip(seeds,reliability["tracks"]) if t["metrics"].get("structure_yield",0) >= .25]
    summary = {"reliability": reliability, "reliable_seed_count": len(eligible)}
    if any(t.get("evaluation_status") == "INFRA_FAILED" for t in reliability["tracks"]):
        summary.update({"evaluation_status":"INFRA_FAILED", "score":None})
        atomic_json(args.output / "pilot_result.json", summary)
        print("Reliability infrastructure failure; resume before ranking the full pilot.",flush=True)
        return
    atomic_json(args.output / "pilot_result.json", summary)
    if not eligible:
        print("No seed passed reliability; pilot stops before difficulty search.", flush=True)
        return
    difficulty = run(eligible, "DIFFICULTY_POSITIONING")
    summary["difficulty"] = difficulty
    atomic_json(args.output / "pilot_result.json", summary)
    if difficulty["best_program"] is None:
        summary.update({"evaluation_status":"INFRA_FAILED","score":None})
        atomic_json(args.output / "pilot_result.json", summary)
        return
    best = GeneratorProgram.model_validate_json(json.dumps(difficulty["best_program"]))
    if not args.skip_mutation:
        # One optimizer iteration total, using the best fixed difficulty seed.
        mutation = run([best], "DIFFICULTY_POSITIONING", 1)
        summary["one_mutation"] = mutation
        if mutation["best_program"] is None:
            summary.update({"evaluation_status":"MUTATION_FAILED","score":None,"child":None})
            atomic_json(args.output / "pilot_result.json", summary)
            return
        best = GeneratorProgram.model_validate_json(json.dumps(mutation["best_program"]))
        atomic_json(args.output / "pilot_result.json", summary)
    # Utility is separately invoked only if BOTH promotion checks on this exact best program pass.
    from .r6_runtime import evaluate_live
    import asyncio
    measured = asyncio.run(evaluate_live(best, args.config, "DIFFICULTY_POSITIONING", args.output / "evaluations"))
    artifact = json.loads(measured.artifacts["behavioral_difficulty"])
    summary["next_phase_allowed"] = artifact["next_phase_allowed"]
    if artifact["next_phase_allowed"] and cfg.get("run_utility", False):
        summary["utility"] = run([best], "UTILITY")
    atomic_json(args.output / "pilot_result.json", summary)
    print(json.dumps({"evaluation_status":"COMPLETE", "reliable_seed_count":len(eligible),
                      "next_phase_allowed":summary["next_phase_allowed"]}, indent=2))


if __name__ == "__main__": main()
