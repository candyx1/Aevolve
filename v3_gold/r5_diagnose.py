"""Offline calibration audit and small, separate token-NLL diagnostic experiment."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from .contracts import stable_hash
from .utility import atomic_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranks(values):
    ordered = sorted(values)
    return [1 + ordered.index(v) + (ordered.count(v)-1)/2 for v in values]


def spearman(left, right):
    if len(left) < 3 or len(set(left)) < 2 or len(set(right)) < 2:
        return None
    x,y=ranks(left),ranks(right)
    mx,my=statistics.mean(x),statistics.mean(y)
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))


def describe(rows):
    valid=[r for r in rows if r.get("raw_gold_mean_nll") is not None]
    return {"count":len(rows),"resolved_count":len(valid),
            "median_nll":statistics.median(r["raw_gold_mean_nll"] for r in valid) if valid else None,
            "median_response_tokens":statistics.median(r["supervised_token_count"] for r in valid) if valid else None}


def audit(parent):
    selection=read(parent/"calibration_selection.json")
    labels={r["source_id"]:r for r in read(parent/"calibration_labels.json")}
    raw={r["source_id"]:r for r in read(parent/"calibration_raw_nll.json")}
    rows=[{**r,**raw.get(r["problem_id"],{}),"teacher_accepted":r["problem_id"] in labels} for r in selection]
    groups={}
    for field in ["math_type","level"]:
        groups[field]={str(value):{**describe([r for r in rows if r[field]==value]),
            "teacher_accepted":sum(r["teacher_accepted"] for r in rows if r[field]==value)}
            for value in sorted({r[field] for r in rows},key=str)}
    valid=[r for r in rows if r.get("raw_gold_mean_nll") is not None]
    bins={}
    for low,high in [(0,200),(200,400),(400,800),(800,1000000)]:
        bins[f"{low}..{high}"]=describe([r for r in valid if low<=r["supervised_token_count"]<high])
    return {"selection_count":len(selection),"teacher_accepted":len(labels),"calibration":describe(rows),
        "groups":groups,"length_bins":bins,
        "spearman_nll_vs_response_tokens":spearman([r["raw_gold_mean_nll"] for r in valid],[r["supervised_token_count"] for r in valid]),
        "interpretation":"Descriptive associations, not causal effects; domain, topic and teacher style may be confounded."},valid,labels


def variants(candidate):
    original=candidate["training_output"]
    return [
        {"name":"original", "input":candidate["problem"],"output":original},
        {"name":"ascii_quotes_only", "input":candidate["problem"],"output":original.replace('\u201c','"').replace('\u201d','"')},
        {"name":"concise_same_answer", "input":candidate["problem"],
         "output":"The sum of two odd integers is even, whereas 7 and 11 are odd. The stated event is impossible, so its probability is zero.\n\nFINAL_ANSWER: \\boxed{0}"},
        {"name":"original_without_footer", "input":candidate["problem"],"output":original.rsplit("\n\nFINAL_ANSWER:",1)[0]},
    ]


def token_summary(result):
    tokens=result["token_contributions"]
    total=math.fsum(t["nll"] for t in tokens)
    if not math.isclose(total/len(tokens),result["raw_gold_mean_nll"],abs_tol=1e-9):
        raise ValueError("token losses do not reconstruct mean NLL")
    top=sorted(tokens,key=lambda t:-t["nll"])[:20]
    return {"mean_nll":result["raw_gold_mean_nll"],"response_tokens":len(tokens),"total_nll":total,
        "top_10_loss_share":sum(t["nll"] for t in top[:10])/total if total else 0.,
        "first_16_loss_share":sum(t["nll"] for t in tokens[:16])/total if total else 0.,
        "last_16_loss_share":sum(t["nll"] for t in tokens[-16:])/total if total else 0.,
        "top_tokens":top}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--r4-parent",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",default=str(Path.home()/"models"))
    parser.add_argument("--stage",choices=["prepare","report"],default="prepare")
    args=parser.parse_args()
    if args.output.resolve()==args.parent.resolve() or args.parent.resolve() in args.output.resolve().parents:
        raise ValueError("diagnostic output must be separate from R5 baseline")
    args.output.mkdir(parents=True,exist_ok=True)
    distribution,valid,labels=audit(args.parent)
    atomic_json(args.output/"calibration_distribution.json",distribution)
    r5=read(args.parent/"r5_result.json")
    r4=read(args.r4_parent/"final_result.json")
    candidate=next(r for r in r4["results"] if r["slot_id"]=="JOINT:bundle00:slot08")
    # These handcrafted equivalent controls apply only to the inspected dice problem.
    if candidate["gold_answer"]!="0" or "both dice show odd numbers" not in candidate["problem"]:
        raise ValueError("counterexample changed; review controls before scoring")
    original_trace=next(t for t in r5["candidate_traces"] if t["candidate_id"]==candidate["sample_id"])
    value=original_trace["difficulty"]["raw_gold_mean_nll"]
    sensitivity={}
    for name,subset in {
        "all":valid,
        "counting_probability":[r for r in valid if r["math_type"]=="Counting & Probability"],
        "short_response_80_200":[r for r in valid if 80<=r["supervised_token_count"]<=200]
    }.items():
        sensitivity[name]={"n":len(subset),"percentile":sum(r["raw_gold_mean_nll"]<=value for r in subset)/len(subset) if len(subset)>=20 else None,
                           "status":"DESCRIPTIVE" if len(subset)>=20 else "TOO_SMALL"}
    atomic_json(args.output/"counterexample_sensitivity.json",sensitivity)
    rows=variants(candidate)
    controls=sorted([r for r in valid if r["math_type"]=="Counting & Probability"],key=lambda r:r["raw_gold_mean_nll"])
    if controls:
        for idx in sorted(set([0,len(controls)//2,len(controls)-1])):
            source=controls[idx];label=labels[source["problem_id"]]
            rows.append({"name":"calibration_control_"+source["problem_id"],"input":label["input"],"output":label["output"]})
    manifest={"baseline_hash":stable_hash(r5),"baseline_worker":read(args.parent/"worker_config.json"),
              "candidate_id":candidate["sample_id"],"rows":rows,
              "note":"Controls change teacher wording/length only, not the original candidate, score or calibration."}
    if args.stage=="prepare":
        atomic_json(args.output/"diagnostic_manifest.json",manifest)
        job={"replica":"diagnostic","model":args.model,"batch_size":1,"token_trace":True,
             "cache":str((args.output/"token_cache").resolve()),"result":str((args.output/"token_results.json").resolve()),
             "rows":[{"input":r["input"],"output":r["output"]} for r in rows]}
        atomic_json(args.output/"token_job.json",job)
        print(json.dumps({"diagnostic_examples":len(rows),"new_teacher_calls":0,"new_rollouts":0,"calibration_audit":distribution},indent=2))
        return
    if read(args.output/"diagnostic_manifest.json")!=manifest:
        raise ValueError("diagnostic inputs changed")
    measured=read(args.output/"token_results.json")
    for key in ["checkpoint_stat_fingerprint","template_hash","tokenizer_hash","max_length","builder_hash"]:
        if measured["worker"][key]!=manifest["baseline_worker"][key]:
            raise ValueError("baseline supervision/model mismatch: "+key)
    summaries={r["name"]:token_summary(measured["results"][stable_hash({"input":r["input"],"output":r["output"]})]) for r in rows}
    report={"summaries":summaries,"baseline_original_nll":value,
            "original_rerun_delta":summaries["original"]["mean_nll"]-value,
            "calibration_sensitivity":sensitivity,"new_percentiles_not_assigned":True}
    atomic_json(args.output/"token_analysis.json",report)
    lines=["# R5 token NLL diagnostic", "", "Descriptive comparisons only; original scores and calibration are unchanged.", "",
           "| Label | Mean NLL | Tokens | Top 10 loss share |", "|---|---:|---:|---:|"]
    for name,s in summaries.items():lines.append(f"| {name} | {s['mean_nll']:.6f} | {s['response_tokens']} | {s['top_10_loss_share']:.1%} |")
    lines += ["",f"Original remeasurement delta: {report['original_rerun_delta']:.6f}", "",
              "Token text is decoded one token at a time; byte-level fragments may display imperfectly. Token IDs and NLL are authoritative.",
              "Variants are diagnostic labels, not additional independent problems; new labels do not inherit old calibration percentiles."]
    (args.output/"TOKEN_ANALYSIS.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":main()
