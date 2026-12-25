"""Bind calibration observations to ordered, paired curricula."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from ..core.io import stable_hash
from .selection import Candidate, select


def index_questions(rows: Iterable[dict]) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        qid = row["question_id"]
        if not isinstance(qid, str) or not qid.strip() or qid in indexed:
            raise ValueError(f"Invalid or duplicate question_id: {qid!r}")
        if not isinstance(row["prompt"], str) or not row["prompt"].strip():
            raise ValueError(f"Empty prompt for {qid}")
        indexed[qid] = row
    if not indexed:
        raise ValueError("Empty question bank")
    return indexed


def pairs(rows: Iterable[dict]):
    """Check pairing by semantic side, never by observed success or final answer."""
    grouped = defaultdict(dict)
    for row in index_questions(rows).values():
        key, side = row["pair_id"], row["side"]
        if type(side) is not int or side not in (0, 1) or side in grouped[key]:
            raise ValueError(f"Invalid or duplicate side in pair {key}")
        grouped[key][side] = row
    for key, group in grouped.items():
        if set(group) != {0, 1}:
            raise ValueError(f"Incomplete pair {key}")
        left, right = group[0], group[1]
        for name in ("source_id", "source", "version", "split", "level", "domain", "block"):
            if left[name] != right[name]:
                raise ValueError(f"Mismatched {name} in pair {key}")
        if left["level"] not in ("high", "low"):
            raise ValueError(f"Invalid level in {key}")
        high = left["level"] == "high"
        if (left["decision"] != right["decision"]) != high:
            raise ValueError(f"Decision labels contradict the level in {key}")
        if left["domain"] == "coding":
            for split in ("tests", "hidden_tests"):
                a, b = left[split], right[split]
                if not a or [x["input"] for x in a] != [x["input"] for x in b]:
                    raise ValueError(f"Unpaired {split} inputs in {key}")
                if any(x["output"] != y["output"] for x, y in zip(a, b, strict=True)) != high:
                    raise ValueError(f"Missing or contradictory output witness in {key}")
        yield key, (left, right)


def calibrate(bank: list[dict], scores: Mapping[str, Any]) -> list[Candidate]:
    """Consume only the frozen calibration grid. Never select on later evaluation draws."""
    if scores["purpose"] != "calibration" or scores["bank_hash"] != stable_hash(bank):
        raise ValueError("Expected calibration scores for this exact question bank")
    table = {r["question_id"]: r for r in scores["rows"]}
    if len(table) != len(scores["rows"]) or set(table) != set(index_questions(bank)):
        raise ValueError("Calibration must cover every question exactly once")
    result = []
    for key, pair in pairs(bank):
        item = pair[0]
        if item["split"] != "train":
            raise ValueError("Held-out examples cannot enter course selection")
        stats = [table[q["question_id"]] for q in pair]
        if any(
            r["total"] != scores["k"] or type(r["prompt_tokens"]) is not int or r["prompt_tokens"] <= 0
            for r in stats
        ):
            raise ValueError(f"Inconsistent counts for {key}")
        result.append(
            Candidate(
                key,
                item["block"],
                item["source"],
                item["source_id"],
                item["version"],
                item["level"] == "high",
                tuple(r["passed"] for r in stats),
                sum(r["prompt_tokens"] for r in stats),
            )
        )
    return result


def build_courses(bank, scores, *, mode, seed, per_stratum=1, quotas=None):
    """Return aligned question lists. Keep the answers and tests out of model prompts."""
    candidates = calibrate(bank, scores)
    if quotas is None:
        quotas = {c.stratum: per_stratum for c in candidates}
    assignments = select(candidates, quotas, mode=mode, k=scores["k"], seed=seed)
    lookup = dict(pairs(bank))
    return {arm: [row for key in ids for row in lookup[key]] for arm, ids in assignments.items()}
