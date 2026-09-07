"""Live V3 -> behavioral difficulty -> gated utility for OpenEvolve R6."""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path

import httpx

from ..regenerate_runtime import _bootstrap_lcb
from ..regenerate_schema import LineageContext
from ..regenerate_v3_runtime import ChatEndpoint, RegenerateV3ReliabilityRuntime, V3RuntimeConfig
from .behavioral_difficulty import (aggregate, archive_result, candidate_trace, classify_rollout,
                                   evaluation_result, protocol_identity, stage_result, ScorePhase)
from .contracts import PairResult, SolverConfig, stable_hash
from .supervision import training_text
from .utility import atomic_json, load_probe
from .r6_config import resolve_config
from .r6_services import services
from dataclasses import replace


async def evaluate_live(program, config_path: Path, phase: str, output: Path):
    """Config is frozen outside the genome; every child gets a fresh measured trace."""
    phase = ScorePhase(phase).value
    cfg = resolve_config(json.loads(config_path.read_text(encoding="utf-8")))
    if not cfg.get("allow_paid_api", False):
        raise ValueError("live V3 gold/verifier requires allow_paid_api=true in run config")
    context = LineageContext.read(cfg["context_path"])
    anchored = cfg.get("trace_version") == "R6.2"
    pool = None
    if anchored:
        from . import r62_anchored as r62
        from ..regenerate_v3_runtime import _program_hypothesis
        pool = r62.load_pool(cfg["parent_pool_path"], context, cfg, program.output.attempted_candidates,
                             _program_hypothesis(program))
    target = cfg["target"]
    # Explicit capacity and model identity prevent silently changing a truncation-sensitive protocol.
    if not target.get("checkpoint_fingerprint") or target["checkpoint_fingerprint"].startswith("REPLACE_"):
        raise ValueError("target.checkpoint_fingerprint is required")
    if target["max_tokens"] >= target["max_model_len"]:
        raise ValueError("reserve context space for the problem: max_tokens must be below max_model_len")
    sampling = {**target, "temperature": .7, "top_p": .9, "top_k": -1, "enable_thinking": True,
                "k": 8, "seed": cfg.get("seed", 42)}
    manifest = {"behavioral": protocol_identity(sampling),
                "structure_policy":"BOTH_SKILLS_DIRECTION_FREE_V2",
                "live_config": {k:v for k,v in cfg.items() if k not in {"optimizer", "run_utility", "allow_paid_api"}},
                "context": context.model_dump(mode="json"),
                "runtime_hash": stable_hash(Path(__file__).read_text(encoding="utf-8"))}
    if cfg.get("trace_version") == "R6.1":
        from .r61_trace import POLICY
        manifest["r61_trace_policy"] = POLICY
        manifest["r61_trace_source"] = stable_hash(Path(__file__).with_name("r61_trace.py").read_text(encoding="utf-8"))
    if anchored:
        manifest["anchored"] = {"version":r62.VERSION, "parent_pool_hash":pool["parent_pool_hash"],
            "generation_guidance_version":r62.GENERATION_GUIDANCE_VERSION, "feedback_version":r62.FEEDBACK_VERSION,
            "parent_behavior_protocol_hash":stable_hash(r62.target_protocol(cfg)),
            "parent_mechanism_summary_version":r62.SUMMARY_VERSION,
            "relation_verifier_version":r62.RELATION_VERSION, "boundary_movement_version":r62.MOVEMENT_VERSION,
            "source_hash":stable_hash(Path(r62.__file__).read_text(encoding="utf-8")),
            "generator_hash":stable_hash((Path(__file__).parents[1]/"regenerate_v3_runtime.py").read_text(encoding="utf-8"))}
    protocol_hash = stable_hash(manifest)
    work = output / "measurements" / protocol_hash / program.fingerprint
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work / "manifest.json", manifest)
    if anchored:
        r62.atomic_json(work / "parent_pool" / "pool.json", pool)
    def endpoint(name):
        values = dict(cfg[name])
        values.pop("api_bases", None)
        env = values.pop("api_key_env", "DEEPSEEK_API_KEY")
        return ChatEndpoint(**values, api_key=os.environ.get(env, ""))
    gold_values = dict(cfg["gold"])
    # SolverConfig obtains credentials through the existing DeepSeek client.
    gold = SolverConfig(**gold_values)
    saved_reliability = work / "completed_reliability.json"
    if saved_reliability.exists():
        reliable = json.loads(saved_reliability.read_text(encoding="utf-8"))
    else:
        async with services(cfg, "editor", work / "service_logs"):
            editor = endpoint("editor")
            replicas = tuple(replace(editor, api_base=url) for url in cfg["editor"].get("api_bases", []))
            runtime = RegenerateV3ReliabilityRuntime(context, V3RuntimeConfig(
                output_dir=work / "reliability", run_id=protocol_hash + program.fingerprint,
                editor_endpoint=editor, editor_endpoints=replicas,
                verifier_endpoint=endpoint("verifier"), gold_config=gold,
                anchored_pool=pool, anchored_variant=cfg.get("anchored_variant","full")))
            try:
                reliable = await runtime.evaluate_program(program)
                atomic_json(saved_reliability, reliable)
            finally:
                await runtime.aclose()
    reliability_metrics = reliable["metrics"]
    relations = None
    if anchored:
        relations = await r62.review_relations(reliable, pool, endpoint("relation" if "relation" in cfg else "verifier"), work)
    attempted = program.output.attempted_candidates
    if phase == "RELIABILITY":
        result = stage_result(phase, aggregate([], attempted), reliability_metrics)
        archive_result(output, program.fingerprint, protocol_hash, result)
        return evaluation_result(result)
    proposals = {p["slot_id"]: p["proposal"] for p in reliable["proposals"]}
    candidates = []
    for r in reliable["results"]:
        if not r["gold_pass"] or not r["structure_pass"]:
            continue
        p = proposals[r["slot_id"]]
        pair = PairResult.model_validate(r["pair"])
        candidates.append({"sample_id": pair.problem_id, "slot_id": r["slot_id"], "problem": p["problem"],
                           "gold_answer": pair.normalized_answer, "answer_type": p["answer_type"],
                           "training_output": training_text(pair)})
    endpoints = target["api_bases"]
    if not endpoints:
        raise ValueError("no target replicas configured")
    semaphore = asyncio.Semaphore(target.get("concurrency", 4))
    calls = work / "target_calls"
    calls.mkdir(exist_ok=True)
    # Release both editors before reserving these GPUs for target replicas.
    records_path = work / "completed_target_records.json"
    service_cfg = cfg if candidates and not records_path.exists() else {**cfg, "managed_services": {"enabled": False}}
    async with services(service_cfg, "target", work / "service_logs"), httpx.AsyncClient(timeout=target.get("timeout_seconds", 600)) as http:
        async def sample(c, j, index):
            body = {"model": target["model"], "messages": [{"role": "user", "content": c["problem"] +
                    "\nPlease reason step by step and put the final answer in \\boxed{}."}],
                    "temperature": .7, "top_p": .9, "top_k": -1, "max_tokens": target["max_tokens"],
                    "seed": cfg.get("seed", 42) + 997*j, "chat_template_kwargs": {"enable_thinking": True}}
            url = endpoints[index % len(endpoints)].rstrip("/") + "/chat/completions"
            key = stable_hash({"protocol": protocol_hash, "body": body, "url": url})
            path = calls / f"{key}.json"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))["response"]
            else:
                async with semaphore:
                    response = await http.post(url, json=body, headers={"Authorization": "Bearer " + os.environ.get(target.get("api_key_env", "TARGET_API_KEY"), "dummy")})
                    response.raise_for_status()  # infrastructure failures never become INCORRECT
                    payload = response.json()
                atomic_json(path, {"request": body, "response": payload})
            return classify_rollout(payload, c["answer_type"], c["gold_answer"])
        records = json.loads(records_path.read_text(encoding="utf-8")) if records_path.exists() else await asyncio.gather(*(sample(c, j, i*8+j) for i, c in enumerate(candidates) for j in range(8)))
        atomic_json(records_path, records)
    traces = [candidate_trace(records[i*8:(i+1)*8], gold=c["gold_answer"], gold_valid=True, structure_valid=True)
              for i, c in enumerate(candidates)]
    summary = aggregate(traces, attempted)
    if anchored:
        pairs = r62.pair_traces(reliable, pool, relations, candidates, traces)
        summary = aggregate(traces, attempted)
        local = r62.summarize_pairs(pairs, attempted)
        local["parent_pool_hash"] = pool["parent_pool_hash"]
        summary.update({"anchored":local,"feedback_code":local["feedback_code"],"feedback_text":local["feedback_text"],
            "difficulty_promotion_ready":local["boundary_positioned_yield"] >= .25 and summary["mean_completion_rate_assessed"] >= .60})
        r62.atomic_json(work/"boundary_movement"/"parent_child_traces.json",pairs)
        r62.atomic_json(work/"kbu"/"gated_candidates.json", [
            {"slot_id":p["slot_id"],"child_id":p["child_id"],"child_kbu":p["child_kbu"],
             "effective_boundary_weight":p["effective_boundary_weight"]} for p in pairs])
    if cfg.get("trace_version") == "R6.1":
        from .r61_trace import summarize
        summary = summarize(traces, attempted, sum(r["structure_pass"] for r in reliable["results"]))
    difficulty = stage_result("DIFFICULTY_POSITIONING", summary, reliability_metrics)
    if anchored:
        difficulty["metrics"].update({"combined_score":local["movement_score"],
            "boundary_positioned_yield":local["boundary_positioned_yield"],
            "related_valid_rate":local["relation_rates_attempted"]["RELATED_VALID"]})
        difficulty["measurement_protocol_hash"] = protocol_hash
        difficulty["behavioral_difficulty_version"] = r62.VERSION
    if cfg.get("trace_version") == "R6.1":
        from .r61_trace import scored_result
        difficulty = scored_result(difficulty)
        difficulty["measurement_protocol_hash"] = protocol_hash
    archive_result(output, program.fingerprint, protocol_hash, difficulty)
    atomic_json(work / "candidate_traces.json", [{**c, **t} for c, t in zip(candidates, traces)])
    if phase == "DIFFICULTY_POSITIONING":
        return evaluation_result(difficulty)
    if not difficulty["next_phase_allowed"]:
        raise ValueError("program has not passed both R6 promotion gates")
    boundary = [(c, t) for c, t in zip(candidates, traces) if t["boundary_eligible"]]
    if len(boundary) < cfg.get("min_boundary_count", 4):
        utility = {"combined_score": 0., "boundary_gate_passed": 0., "boundary_count": len(boundary)}
    else:
        from ..v1_surrogate import GradientClient
        ranked = sorted(boundary, key=lambda row: -row[1]["kbu_debug"]["boundary_desirability"])[:cfg.get("gradient_subset_size", 4)]
        probe = load_probe(context.model_dump(mode="json"), Path(cfg["dataset_path"]))
        probe = [{"input": r["input"], "output": r["output"]} for r in probe]
        samples = [{"input": c["problem"], "output": c["training_output"]} for c, t in ranked]
        gradient = await asyncio.to_thread(GradientClient(cfg["gradient_api_base"], os.environ.get("GRADIENT_API_KEY", "dummy"), 1000).score,
                                         cache_key=stable_hash({"probe": probe, "target": sampling}), probe=probe, samples=samples)
        alignment = float(gradient["gradient_alignment"])
        if not math.isfinite(alignment) or not -1 <= alignment <= 1:
            raise ValueError("invalid gradient alignment")
        if anchored:
            # The existing gradient service returns subset aggregate alignment,
            # not per-child alignment. Never invent a per-child score.
            r62.atomic_json(work/"gradient"/"subset_result.json", {"sample_ids":[c["sample_id"] for c,t in ranked],
                        "scope":"SUBSET_AGGREGATE", "result":gradient})
        contributions = [t["kbu_debug"]["boundary_desirability"] if t["eligible_for_formal_kbu"] else 0. for t in traces]
        contributions += [0.] * (attempted-len(contributions))
        mean = sum(contributions)/attempted
        lcb = _bootstrap_lcb(contributions, samples=cfg.get("bootstrap_samples", 200), seed=cfg.get("seed",42))
        positive = max(0., alignment)
        utility = {**gradient, "combined_score": positive**.7*lcb**.3, "score_raw": positive**.7*mean**.3,
                   "boundary_yield": mean, "boundary_yield_lcb": lcb, "boundary_gate_passed": 1., "boundary_count": len(boundary)}
    result = stage_result("UTILITY", summary, reliability_metrics, utility_metrics=utility)
    if anchored:
        result["measurement_protocol_hash"] = protocol_hash
        result["behavioral_difficulty_version"] = r62.VERSION
    archive_result(output, program.fingerprint, protocol_hash, result)
    return evaluation_result(result)
