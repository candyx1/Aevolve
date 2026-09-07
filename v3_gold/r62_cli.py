"""R6.2 fixed-parent experiments; no automatic large-scale evolution."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from ..regenerate_schema import GeneratorProgram, LineageContext
from .contracts import stable_hash
from .r6_config import resolve_config
from .r61_optimizer import optimize
from .r61_generation import validate_effect
from .r62_anchored import (read, import_measurement, freeze_pool, load_pool, review_relations,
                           anchored_prompt, parent_for_slot)
from .r62_anchored import atomic_json


def effective_inputs(program, cfg, pool):
    from ..anchors.core import read_jsonl
    from ..anchors.schema import AnchorBundle, AnchorRecord
    from ..regenerate_v3_runtime import _proposal_prompt, _program_hypothesis
    context = LineageContext.read(cfg["context_path"])
    records = {r.problem_id:r for r in read_jsonl(context.anchor_dataset_path,AnchorRecord)}
    bundles = {r.bundle_id:r for r in read_jsonl(context.anchor_bundle_manifest,AnchorBundle)}
    return [stable_hash(anchored_prompt(_proposal_prompt(program,context,
        bundles[context.evaluation_bundle_ids[i%len(context.evaluation_bundle_ids)]],records,
        _program_hypothesis(program),i), parent_for_slot(pool,i),cfg.get("anchored_variant","full")))
        for i in range(program.output.attempted_candidates)]


async def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage == "pool":
        sources = sorted(args.source.rglob("completed_reliability.json"))
        rows = read(args.parent_records) if args.parent_records else [r for p in sources for r in import_measurement(p.parent)]
        if args.lineage:
            rows = [r for r in rows if r["lineage_id"]==args.lineage]
        identities = {(r["lineage_id"],r["behavior_protocol_hash"]) for r in rows}
        if len(identities) != 1:
            raise ValueError("Select one lineage/dependency/target-protocol source directory")
        pool = freeze_pool(rows,args.mode)
        atomic_json(args.output/"parent_pool"/"pool.json",pool)
        source_program = read(args.program) if args.parent_records else read(Path(pool["parents"][0]["source_dir"])/"completed_reliability.json")["program"]
        source_program["output"]["attempted_candidates"] = len(pool["parents"])*pool["children_per_parent"]
        GeneratorProgram.model_validate_json(json.dumps(source_program))
        atomic_json(args.output/"seed_program.json",source_program)
        return {"evaluation_status":"COMPLETE", "mode":"POOL_IMPORT", "parent_count":len(pool["parents"]),
                "attempted_slots":source_program["output"]["attempted_candidates"],
                "source_kinds":sorted({p["source_kind"] for p in pool["parents"]}), "new_api_calls":0}
    cfg = resolve_config(read(args.config))
    cfg.update({"trace_version":"R6.2", "parent_pool_path":str(args.pool.resolve()),
                "anchored_variant":args.variant})
    program = GeneratorProgram.model_validate_json(args.program.read_text(encoding="utf-8"))
    from ..regenerate_v3_runtime import _program_hypothesis
    pool = load_pool(args.pool,LineageContext.read(cfg["context_path"]),cfg,program.output.attempted_candidates,
                     _program_hypothesis(program))
    config_path = args.output/"configs"/(stable_hash(cfg)+".json")
    atomic_json(config_path,cfg)
    before = effective_inputs(program,cfg,pool)
    if args.stage == "audit":
        return {"evaluation_status":"COMPLETE", "mode":"FROZEN_PARENT_AUDIT", "parent_pool_hash":pool["parent_pool_hash"],
                "generation_input_hashes":before, "new_api_calls":0}
    if not cfg.get("allow_paid_api"):
        raise ValueError("allow_paid_api=true required for live experiment")
    if args.stage == "evolve":
        from ..openevolve_regenerate_adapter import RegenerateOpenEvolveAdapter, RegenerateOpenEvolveSettings
        def key(role):
            return os.environ.get(cfg[role].get("api_key_env","DEEPSEEK_API_KEY"),"")
        settings = RegenerateOpenEvolveSettings(
            optimizer_api_base=cfg["optimizer"]["api_base"], optimizer_model=cfg["optimizer"]["model"],optimizer_api_key=key("optimizer"),
            editor_api_base=cfg["editor"]["api_base"], editor_model=cfg["editor"]["model"],editor_api_key=key("editor"),
            verifier_api_base=cfg["verifier"]["api_base"], verifier_model=cfg["verifier"]["model"],verifier_api_key=key("verifier"),
            target_api_base=cfg["target"]["api_bases"][0], target_model=cfg["target"]["model"],target_api_key=key("target"),
            gradient_api_base=cfg.get("gradient_api_base","http://127.0.0.1:8004/v1"),
            r6_config=str(config_path.resolve()),r6_output=str((args.output/"evaluations").resolve()),
            score_phase="DIFFICULTY_POSITIONING",iterations=args.iterations)
        adapter = RegenerateOpenEvolveAdapter(Path(__file__).resolve().parents[1]/"openevolve")
        evolved = await asyncio.to_thread(adapter.run_lineage,context_path=cfg["context_path"],seeds=[program],
                                          output_dir=args.output/"openevolve",settings=settings)
        failed = [t for t in evolved["tracks"] if t.get("evaluation_status","COMPLETE") != "COMPLETE"]
        return {**evolved,"evaluation_status":failed[0]["evaluation_status"] if failed else "COMPLETE"}
    if args.stage == "calibrate":
        from ..regenerate_v3_runtime import ChatEndpoint
        fixtures = read(args.fixtures)
        from collections import Counter
        if Counter(f["expected"] for f in fixtures) != {"TOO_CLOSE":5,"RELATED_VALID":5,"DRIFTED":5}:
            raise ValueError("Calibration requires 5 independently labeled cases for each relation")
        endpoint_cfg = dict(cfg.get("relation",cfg["verifier"]))
        env = endpoint_cfg.pop("api_key_env","DEEPSEEK_API_KEY")
        endpoint_cfg.pop("api_bases",None)
        endpoint = ChatEndpoint(**endpoint_cfg,api_key=os.environ.get(env,""))
        calibration_pool = {"parents":[f["parent"] for f in fixtures],"children_per_parent":1}
        reliable = {"proposals":[{"slot_id":str(i),"proposal":{"problem":f["child_problem"]}} for i,f in enumerate(fixtures)]}
        reviewed = await review_relations(reliable,calibration_pool,endpoint,args.output/"relation_calibration"/stable_hash(fixtures))
        confusion = Counter((f["expected"],reviewed[str(i)]["relation"]) for i,f in enumerate(fixtures))
        return {"evaluation_status":"COMPLETE", "mode":"RELATION_CALIBRATION", "count":15,
            "correct":sum(reviewed[str(i)]["relation"]==f["expected"] for i,f in enumerate(fixtures)),
            "confusion":[{"expected":a,"predicted":b,"count":n} for (a,b),n in confusion.items()]}
    from .r6_runtime import evaluate_live
    phase = "UTILITY" if args.stage == "utility" else "DIFFICULTY_POSITIONING"
    baseline = await evaluate_live(program,config_path,phase,args.output/"evaluations")
    trace = json.loads(baseline.artifacts["behavioral_difficulty"])
    result = {"evaluation_status":"COMPLETE","baseline_program":program.fingerprint,
              "baseline_metrics":baseline.metrics,"baseline_trace":trace,"parent_pool_hash":pool["parent_pool_hash"]}
    if args.stage != "compare":
        return result
    # Only aggregate observations go to the optimizer, never problem pairs or target CoT.
    mutation = await optimize(program,trace["difficulty"],cfg["optimizer"],args.output/"optimizer")
    result["optimizer"] = mutation
    if mutation["evaluation_status"] != "COMPLETE":
        result.update({"evaluation_status":mutation["evaluation_status"],"score":None})
        return result
    child = GeneratorProgram.model_validate_json(json.dumps(mutation["child"]))
    validate_effect(program,child)
    after = effective_inputs(child,cfg,pool)
    effect = {"parent_input_hashes":before,"child_input_hashes":after,
              "changed_slots":sum(a!=b for a,b in zip(before,after))}
    atomic_json(args.output/"generation_effect.json",effect)
    if not effect["changed_slots"]:
        result.update({"evaluation_status":"MUTATION_FAILED","reason":"MUTATION_NO_EFFECT","score":None})
        return result
    atomic_json(args.output/"child_program.json",mutation["child"])
    measured = await evaluate_live(child,config_path,phase,args.output/"evaluations")
    result.update({"child_program":child.fingerprint,"child_metrics":measured.metrics,
                   "child_trace":json.loads(measured.artifacts["behavioral_difficulty"]),
                   "score_delta":measured.metrics["combined_score"]-baseline.metrics["combined_score"]})
    return result


def main():
    import sys
    import signal
    from .r6_services import terminate_owned
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openevolve"))
    def stop(signum,frame):
        terminate_owned()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("pool","audit","run","compare","utility","calibrate","evolve"),default="pool")
    p.add_argument("--mode",choices=("single","easy","hard","mixed"),default="easy")
    p.add_argument("--source",type=Path,default=root/"artifacts/v3_r6_live_seed42/evaluations/measurements")
    p.add_argument("--lineage",default="COMB_ENUM+PROBABILITY")
    p.add_argument("--output",type=Path,default=root/"artifacts/r62_anchored")
    p.add_argument("--config",type=Path,default=root/"r6_live.json")
    p.add_argument("--pool",type=Path)
    p.add_argument("--program",type=Path)
    p.add_argument("--fixtures",type=Path)
    p.add_argument("--parent-records",type=Path,help="Verified real weakness parent records (JSON list); also supply --program")
    p.add_argument("--iterations",type=int,default=3)
    p.add_argument("--variant",choices=("full","problem_only","unanchored"),default="full")
    args = p.parse_args()
    args.pool = args.pool or args.output/"parent_pool/pool.json"
    args.program = args.program or args.output/"seed_program.json"
    try:
        result = asyncio.run(run(args))
    except Exception as exc:
        result = {"evaluation_status":"INFRA_FAILED","score":None,"reason":str(exc)}
    atomic_json(args.output/(args.stage+"_result.json"),result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result.get("evaluation_status","COMPLETE") != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
