"""R6.1 scoring and diagnostics; historical R6 summaries remain unchanged."""
from collections import Counter
from enum import Enum

from .behavioral_difficulty import aggregate, feedback, DifficultyConfig
from .contracts import stable_hash

VERSION = "R6_1_DUAL_DENOMINATOR_V1"
WEIGHTS = {"TOO_EASY":0., "NEAR_EASY":.5, "PREFERRED":1., "NEAR_HARD":.5, "TOO_HARD":0.}
POLICY = {"version":VERSION, "weights":WEIGHTS, "score_denominator":"attempted",
          "direction_denominator":"difficulty_resolved", "feedback_version":"COARSE_RESOLVED_V1"}


class RunState(str, Enum):
    COMPLETE = "COMPLETE"
    INFRA_FAILED = "INFRA_FAILED"
    MUTATION_FAILED = "MUTATION_FAILED"


def failure(state, reason):
    state = RunState(state)
    if state == RunState.COMPLETE:
        raise ValueError("failure requires a failure state")
    return {"evaluation_status":state.value,"score":None,"child":None,"reason":str(reason)[:1500]}


def rank_complete(rows):
    return sorted((r for r in rows if r.get("evaluation_status") == "COMPLETE" and r.get("score") is not None),
                  key=lambda r:r["score"], reverse=True)


def summarize(traces, attempted, reliability_pass_count=None):
    result = aggregate(traces, attempted)
    count = Counter(t["region"] for t in traces)
    resolved = sum(count[k] for k in WEIGHTS)
    rates = {k:count[k]/resolved if resolved else None for k in WEIGHTS}
    reliability = len(traces) if reliability_pass_count is None else reliability_pass_count
    if not len(traces) <= reliability <= attempted:
        raise ValueError("invalid reliability/measured counts")
    code, text = feedback({k:v or 0. for k,v in rates.items()}, result["moderate_difficulty_yield"],
                          result["mean_completion_rate_assessed"])
    if not resolved and result["mean_completion_rate_assessed"] >= .6:
        code, text = "DIFFICULTY_UNRESOLVED", "Resolve completion and judgment failures before choosing a difficulty direction."
    text += " Do not fake difficulty through large constants, irrelevant constraints, repetitive arithmetic, verbose or obscure wording, or unrelated subquestions."
    result.update({"trace_version":VERSION,"trace_policy_fingerprint":stable_hash(POLICY),
        "reliability_pass_count":reliability, "difficulty_measured_count":resolved,
        "difficulty_unresolved_count":len(traces)-resolved, "not_measured_count":attempted-len(traces),
        "region_rates_resolved":rates, "feedback_code":code,"feedback_text":text,
        "difficulty_positioning_score":sum(WEIGHTS.get(t["region"],0.) for t in traces
            if t["gold_valid"] and t["structure_valid"])/attempted})
    for k in WEIGHTS:
        result[k.lower()+"_count"] = count[k]
        result[k.lower()+"_rate_attempted"] = count[k]/attempted
        result[k.lower()+"_rate_resolved"] = rates[k]
    return result


def scored_result(result):
    """Only the positioning scalar changes; promotion still uses broad moderate yield."""
    result = {**result,"behavioral_difficulty_version":VERSION}
    if result["score_phase"] == "DIFFICULTY_POSITIONING":
        score = result["difficulty"]["difficulty_positioning_score"]
        result["metrics"] = {**result["metrics"],"combined_score":score,"difficulty_positioning_score":score}
    return result
