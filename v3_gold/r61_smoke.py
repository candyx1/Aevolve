"""Frozen measured A_TO_B parent -> validated optimizer patch -> one fresh child."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from ..regenerate_schema import GeneratorProgram
from .behavioral_difficulty import candidate_trace
from .contracts import stable_hash
from .r6_config import resolve_config
from .r61_optimizer import optimize
from .r61_trace import POLICY, summarize, failure
from .utility import atomic_json
from .r61_generation import generation_effect
from ..regenerate_schema import LineageContext


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def import_parent(root):
    sources = [p for p in root.rglob("completed_reliability.json") if read(p).get("hypothesis") == "A_TO_B"]
    if len(sources) != 1:
        raise ValueError("Specify --parent-root containing exactly one completed A_TO_B measurement")
    path = sources[0]
    reliability = read(path)
    if reliability["metrics"].get("evaluation_status") != "COMPLETE":
        raise ValueError("parent reliability incomplete")
    parent = GeneratorProgram.model_validate_json(json.dumps(reliability["program"]))
    if parent.fingerprint != path.parent.name:
        raise ValueError("parent program fingerprint mismatch")
    saved = read(path.parent/"candidate_traces.json")
    records = read(path.parent/"completed_target_records.json")
    accepted = [r for r in reliability["results"] if r["gold_pass"] and r["structure_pass"]]
    if len(reliability["results"]) != parent.output.attempted_candidates or len(saved) != len(accepted):
        raise ValueError("parent slot/accepted count mismatch")
    if len(records) != 8*len(saved): raise ValueError("parent rollout count mismatch")
    by_slot = {r["slot_id"]:r for r in accepted}
    if len(by_slot) != len(accepted) or {t["slot_id"] for t in saved} != set(by_slot):
        raise ValueError("parent candidate identity mismatch")
    traces = []
    for i,t in enumerate(saved):
        source = by_slot[t["slot_id"]]
        if source["pair"]["normalized_answer"] != t["gold_answer"] or source["pair"]["problem_id"] != t["sample_id"]:
            raise ValueError("parent gold identity mismatch")
        if t["records"] != records[i*8:(i+1)*8]: raise ValueError("parent rollout records mismatch")
        traces.append(candidate_trace(t["records"],gold=t["gold_answer"],gold_valid=True,structure_valid=True))
    manifest = read(path.parent/"manifest.json")
    for name in ("utility.py","equivalence.py","parsing.py"):
        digest = hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
        if manifest["behavioral"]["code_hashes"][name] != digest:
            raise ValueError("parent parser/grader changed: "+name)
    provenance = {"source_dir":str(path.parent.resolve()),
        "file_hashes":{name:hashlib.sha256((path.parent/name).read_bytes()).hexdigest() for name in
                       ("completed_reliability.json","candidate_traces.json","completed_target_records.json","manifest.json")}}
    summary = summarize(traces,parent.output.attempted_candidates,len(accepted))
    return parent, reliability["metrics"], summary, manifest, provenance


def check_protocol(cfg, source):
    old = source["live_config"]
    # Lifecycle/scoring changes are allowed. Problem generation, grader and target protocols are frozen.
    for role in ("editor","verifier","gold","target"):
        if stable_hash(cfg[role]) != stable_hash(old[role]):
            raise ValueError(f"{role} differs from measured parent protocol; use the source resolved config")
    if cfg.get("seed",42) != old.get("seed",42): raise ValueError("parent sampling seed mismatch")
    context = read(Path(cfg["context_path"]))
    if stable_hash(context) != stable_hash(source["context"]):
        raise ValueError("frozen weakness/anchor context differs")


def comparison_row(metrics, trace):
    return {"reliability":{k:metrics[k] for k in ("schema_yield","gold_consensus_yield","structure_yield")},
            "too_easy_rate_resolved":trace["too_easy_rate_resolved"],
            "moderate_yield":trace["moderate_difficulty_yield"],
            "positioning_score":trace["difficulty_positioning_score"],
            "completion_unresolved":trace["region_counts"].get("COMPLETION_UNRESOLVED",0),
            "attempted_count":trace["attempted_count"]}


async def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        parent, metrics, trace, source, provenance = import_parent(args.parent_root)
        atomic_json(args.output/"parent_trace.json",{"program":parent.model_dump(mode="json"),"trace":trace,
            "reliability_metrics":metrics,"provenance":provenance,"policy":POLICY})
        if args.stage == "audit":
            return {"evaluation_status":"COMPLETE","mode":"OFFLINE_PARENT_AUDIT","parent":comparison_row(metrics,trace),
                    "feedback_code":trace["feedback_code"],"new_api_calls":0}
        if args.config is None: raise ValueError("--config required for optimizer/child execution")
        cfg = resolve_config(read(args.config))
        if not cfg.get("allow_paid_api"): raise ValueError("allow_paid_api=true required")
        check_protocol(cfg, source)
        # Preflight calls optimizer only. Target/editor processes are started only after valid child.
        optimizer_trace = {**trace,"frozen_weakness":{k:source["context"][k] for k in
            ("lineage_id","weakness_ids","weakness_description","dependency_hypothesis")}}
        mutation = await optimize(parent,optimizer_trace,cfg["optimizer"],args.output/"optimizer")
        result = {"evaluation_status":mutation["evaluation_status"],"score":None,
                  "parent":comparison_row(metrics,trace),"optimizer":mutation,"child":None}
        atomic_json(args.output/"result.json",result)
        if mutation["evaluation_status"] != "COMPLETE": return result
        child = GeneratorProgram.model_validate_json(json.dumps(mutation["child"]))
        effect = generation_effect(parent, child, LineageContext.read(cfg["context_path"]))
        atomic_json(args.output/"generation_effect.json", effect)
        result["generation_effect"] = effect
        if not effect["changed_slots"]:
            result.update({"evaluation_status":"MUTATION_FAILED", "child_status":"MUTATION_NO_EFFECT",
                           "gpu_evaluation_started":False})
            atomic_json(args.output/"result.json", result)
            return result
        atomic_json(args.output/"child_program.json",mutation["child"])
        if args.stage == "preflight":
            result.update({"mode":"OPTIMIZER_PREFLIGHT","patch_status":"PATCH_VALID","child_status":"CHILD_VALID",
                           "gpu_evaluation_started":False})
            return result
        from .r6_runtime import evaluate_live
        cfg = {**cfg,"trace_version":"R6.1","run_utility":False}
        configs = args.output/"resolved_configs"
        configs.mkdir(exist_ok=True)
        config_path = configs/f"{stable_hash(cfg)}.json"
        atomic_json(config_path,cfg)
        # evaluate_live's real OpenEvolve EvaluationResult interface is retained.
        measured = await evaluate_live(child,config_path,"DIFFICULTY_POSITIONING",args.output/"child_evaluations")
        artifact = json.loads(measured.artifacts["behavioral_difficulty"])
        completed = args.output/"child_evaluations/measurements"/artifact["measurement_protocol_hash"]/child.fingerprint/"completed_reliability.json"
        child_metrics = read(completed)["metrics"]
        result.update({"evaluation_status":"COMPLETE","mode":"PARENT_TO_ONE_CHILD",
            "child":comparison_row(child_metrics,artifact["difficulty"]),"score":measured.metrics["combined_score"],
            "next_phase_allowed":artifact["next_phase_allowed"],"gradient_status":"NOT_RUN",
            "child_program_fingerprint":child.fingerprint})
        lines = ["# R6.1 Parent → Child", "", "| Metric | Parent | Child |", "| --- | ---: | ---: |"]
        for name in ("too_easy_rate_resolved","moderate_yield","positioning_score","completion_unresolved"):
            lines.append(f'| {name} | {result["parent"][name]} | {result["child"][name]} |')
        lines.extend(["", "One child is a smoke test, not evidence of a general optimizer improvement. Gradient was not run."])
        (args.output/"COMPARISON.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        return result
    except Exception as exc:
        return failure("INFRA_FAILED",exc)


def main():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openevolve"))
    import signal
    from .r6_services import terminate_owned
    def stop(signum,frame):
        terminate_owned()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("audit","preflight","smoke"),default="audit")
    parser.add_argument("--parent-root",type=Path,default=root/"artifacts/v3_r6_live_seed42/evaluations/measurements")
    parser.add_argument("--output",type=Path,default=root/"artifacts/v3_r61_optimizer_trace_seed42")
    parser.add_argument("--config",type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    atomic_json(args.output/(args.stage+"_result.json"),result)
    if args.stage == "smoke": atomic_json(args.output/"result.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result["evaluation_status"] != "COMPLETE": raise SystemExit(2)


if __name__ == "__main__": main()
