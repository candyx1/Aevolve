"""Read-only raw target completion audit; never upgrades formal rollout status."""
import argparse
import json
import re
from pathlib import Path
from collections import Counter
from .utility import parse_target
from .equivalence import parse_exact_rational
from .r62_anchored import read, atomic_json


def boxes(text, answer_type):
    answers=[]
    for match in re.finditer(r"\\(?:boxed|fbox)\{",text):
        start=match.end();depth=1
        for end in range(start,len(text)):
            depth += (text[end]=="{")-(text[end]=="}")
            if depth==0:
                try: answers.append(str(parse_exact_rational(text[start:end],answer_type)))
                except (ValueError,TypeError,ZeroDivisionError): answers.append("UNPARSEABLE")
                break
    return answers


def audit(folder,output):
    ts=read(folder/"candidate_traces.json")
    by_problem={t["problem"]:t for t in ts}
    rows=[]
    for file in sorted((folder/"target_calls").glob("*.json")):
        raw=read(file);prompt=raw["request"]["messages"][0]["content"]
        problem=prompt.removesuffix("\nPlease reason step by step and put the final answer in \\boxed{}.")
        t=by_problem[problem];choice=raw["response"]["choices"][0];text=choice["message"].get("content") or ""
        gold=str(parse_exact_rational(t["gold_answer"],t["answer_type"]))
        final=text.rsplit("</think>",1)[1] if "</think>" in text else ""
        final_boxes=boxes(final,t["answer_type"])
        all_boxes=boxes(text,t["answer_type"])
        rows.append({"slot_id":t["slot_id"],"raw_file":str(file.resolve()),"finish_reason":choice["finish_reason"],
            "completion_tokens":raw["response"].get("usage",{}).get("completion_tokens"),
            "has_think_end":"</think>" in text,"final_boxes":final_boxes,"all_content_boxes":all_boxes,
            "gold":gold,"final_box_diagnostic":"CORRECT" if final_boxes and set(final_boxes)=={gold} else
                "CONFLICT_OR_WRONG" if final_boxes else "NO_BOX",
            "any_correct_box_in_content":gold in all_boxes,
            "tail_excerpt":text[-600:]})
    summary=[]
    for t in ts:
        rs=[r for r in rows if r["slot_id"]==t["slot_id"]]
        if len(rs)!=8: raise ValueError("expected exactly eight raw requests per problem")
        truncated=[r for r in rs if r["finish_reason"]=="length"]
        summary.append({"slot_id":t["slot_id"],"original_outcomes":t["outcome_counts"],
            "truncated":len(truncated),"truncated_with_think_end":sum(r["has_think_end"] for r in truncated),
            "truncated_with_correct_final_box":sum(r["final_box_diagnostic"]=="CORRECT" for r in truncated),
            "truncated_with_any_correct_box":sum(r["any_correct_box_in_content"] for r in truncated),
            "truncated_with_conflict_or_wrong_final_box":sum(r["final_box_diagnostic"]=="CONFLICT_OR_WRONG" for r in truncated)})
    result={"mode":"OFFLINE_COMPLETION_DIAGNOSTIC","new_api_calls":0,"formal_results_modified":False,
            "finish_counts":dict(Counter(r["finish_reason"] for r in rows)),"summary":summary,"rows":rows}
    atomic_json(output/"audit.json",result)
    lines=["# Target completion diagnostic", "", "Diagnostic evidence only. Truncated answers are not converted into formal successes.","",
        "| Slot | Truncated / 8 | End of thinking before cutoff | Correct box in final segment | Correct box anywhere* |",
        "|---|---:|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| {s['slot_id']} | {s['truncated']} | {s['truncated_with_think_end']} | {s['truncated_with_correct_final_box']} | {s['truncated_with_any_correct_box']} |")
    lines += ["", "*May occur inside unfinished reasoning. This is not a correctness rate or a final-answer judgment.",
              "No box does not imply a wrong answer; intermediate unboxed calculations are not graded here."]
    (output/"AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {k:v for k,v in result.items() if k!="rows"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.measurement,a.output),indent=2))
