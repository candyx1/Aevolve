"""Separate binary training rewards from holdout evaluation and post-hoc feedback."""

import re
from collections import Counter, defaultdict
from fractions import Fraction

from ..core.io import stable_hash
from ..evaluation.answers import extract_final_answer
from ..evaluation.programs import grade_program
from .metrics import feedback
from .pool import index_questions, pairs


def render(row: dict) -> str:
    """The only view of a question sent to a text model."""
    if row["domain"] == "math":
        return "Solve the mathematical problem. Give your final answer in \\boxed{}.\n\n" + row["prompt"]
    if row["domain"] != "coding":
        raise ValueError("Unknown question domain")
    interface = (
        "Implement the required function" if row.get("kind") == "callable" else "Read stdin and write stdout"
    )
    return f"Write a complete Python solution. {interface}. Return a Python code block.\n\n{row['prompt']}"


def grade(row: dict, response: str, *, full: bool) -> dict:
    if row["domain"] == "math":
        final = extract_final_answer(response)
        if final.status != "OK":
            return {"correct": False, "reason": final.status.lower()}
        actual, expected = final.value.strip(), str(row["answer"]).strip()
        # The included generators use integer targets. Do not accept a stray
        # numeral from an unfinished derivation or a different boxed expression.
        if all(re.fullmatch(r"[+-]?\d{1,128}(?:\.\d{1,128})?", x) for x in (actual, expected)):
            ok = Fraction(actual) == Fraction(expected)
        else:
            from ..evaluation.equivalence import equivalent

            ok = equivalent(actual, expected)
        return {
            "correct": bool(ok),
            "reason": "passed" if ok else "wrong_answer" if ok is False else "unresolved",
        }
    if row["domain"] != "coding":
        raise ValueError("Unknown question domain")
    spec = {key: row[key] for key in ("function", "positional_arguments") if key in row}
    tests = list(row["tests"])
    if full:
        tests.extend(row.get("hidden_tests", []))
    result = grade_program(response, dict(spec, kind=row.get("kind", "stdio"), cases=tests))
    if result["reason"] in {"invalid_spec", "sandbox_unavailable"}:
        raise RuntimeError(f"{row['question_id']}: {result['reason']}")
    return result


def reward(row, response):
    return float(grade(row, response, full=False)["correct"])


def score(bank, answers, *, purpose, k, arm="", seed=0, panel=""):
    """Grade a complete K-sample grid. Calibration can only use training tests."""
    if purpose not in ("calibration", "evaluation") or type(k) is not int or k < 1:
        raise ValueError("Invalid purpose or sample count")
    evaluation = purpose == "evaluation"
    if evaluation and not (arm and panel):
        raise ValueError("An evaluation needs an arm and a panel")
    items = index_questions(bank)
    expected = "heldout" if evaluation else "train"
    if any(q["split"] != expected for q in items.values()):
        raise ValueError(f"{purpose} requires an exclusively {expected} bank")
    seen, lengths, results = set(), {}, defaultdict(Counter)
    for answer in answers:
        qid, draw = answer["question_id"], answer["sample_index"]
        if qid not in items or type(draw) is not int or not 0 <= draw < k or (qid, draw) in seen:
            raise ValueError(f"Unknown or duplicate draw: {qid!r}, {draw!r}")
        seen.add((qid, draw))
        if not evaluation:
            length = answer["prompt_tokens"]
            if type(length) is not int or length < 1 or lengths.setdefault(qid, length) != length:
                raise ValueError(f"{qid}: inconsistent token count")
        result = grade(items[qid], answer["response"], full=evaluation)
        results[qid][result["reason"]] += 1
    if len(seen) != k * len(items):
        raise ValueError(f"Expected {k * len(items)} answers, got {len(seen)}")
    rows = []
    for qid in items:
        metadata = dict(arm=arm, panel=panel, seed=seed) if evaluation else dict(prompt_tokens=lengths[qid])
        rows.append(
            dict(
                question_id=qid,
                passed=results[qid]["passed"],
                total=k,
                reasons=dict(results[qid]),
                **metadata,
            )
        )
    return dict(purpose=purpose, k=k, bank_hash=stable_hash(bank), rows=rows)


def compare_scores(documents, **kwargs):
    """Reject comparisons that reuse a panel name with different tests or prompts."""
    from .metrics import compare

    hashes, rows = {}, []
    for doc in documents:
        if doc["purpose"] != "evaluation" or not doc["rows"]:
            raise ValueError("Expected nonempty evaluation scores")
        for r in doc["rows"]:
            if hashes.setdefault(r["panel"], doc["bank_hash"]) != doc["bank_hash"]:
                raise ValueError(f"Panel contents changed: {r['panel']}")
            rows.append(r)
    return compare(rows, **kwargs)


def replay_feedback(course, traces):
    """Check each complete epoch and replay negative High answers on the opposite specification."""
    idx = index_questions(course)
    if any(q["domain"] != "coding" or q["split"] != "train" for q in course):
        raise ValueError("Opposite-program replay requires a Coding training course")
    paired = dict(pairs(course))
    groups = defaultdict(dict)
    for trace in traces:
        question, epoch, sample = (trace[k] for k in ("question_id", "epoch", "sample_index"))
        if question not in idx or trace["prompt"] != render(idx[question]):
            raise ValueError(f"Unrecognized training prompt for {question}")
        if type(epoch) is not int or epoch < 1 or type(sample) is not int or sample < 0:
            raise ValueError("Invalid epoch or sample index")
        group = groups[epoch, question]
        if sample in group or trace["reward"] not in (0, 1):
            raise ValueError("Expected distinct samples with binary rewards")
        group[sample] = trace
    epochs = {ep for ep, _ in groups}
    if not epochs or max(epochs) != len(epochs) or len(groups) != len(epochs) * len(idx):
        raise ValueError("Feedback requires complete epochs, starting at one")
    rows = []
    for (epoch, qid), draws in groups.items():
        q = idx[qid]
        high = q["level"] == "high"
        other = paired[q["pair_id"]][1 - q["side"]]
        if set(draws) != set(range(len(draws))):
            raise ValueError("Missing group sample")
        samples = []
        for t in draws.values():
            opposite = high and t["advantage"] < 0 and grade(other, t["response"], full=True)["correct"]
            samples.append(
                dict(advantage=t["advantage"], correct=bool(t["reward"]), opposite_correct=opposite)
            )
        rows.append(dict(epoch=epoch, pair_id=q["pair_id"], side=q["side"], high=high, samples=samples))
    return feedback(rows)
