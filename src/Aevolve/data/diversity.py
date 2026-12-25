"""V8 statement-only demos and explicit reference scopes, including cumulative banks."""

import re

from Aevolve.core.io import stable_hash

from .leakage import canonical, grams, jaccard
from .selection import sample_demos

ANTI_COPY = (
    "Demonstrations are frozen diversity references. Only their problem statements are shown. "
    "Do not copy their numerical templates, object configurations, or problem skeletons. "
    "Change mathematical dependencies, not just numbers or wording. "
    "Preserve the primary feature as a necessary step in the shortest natural solution. "
    "Return a well-posed short-answer problem, not an open proof or algorithm task."
)


def demos_for(pool, feature, seed, *, mock=False):
    for row in pool:
        if row.get("dataset_role") in {"eval_probe", "heldout_test", "evaluation", "test"}:
            raise ValueError("Protected problem in demonstration pool")
        if not row.get("reviewed") or not row.get("review_evidence") or not row.get("skills"):
            raise ValueError("Demonstration is not reviewed with feature attribution")
        if not mock and row.get("evidence_origin") == "MOCK":
            raise ValueError("Mock demonstration in real pipeline")
    selected = sample_demos(pool, [feature], seed, count=2, min_overlap=1)
    return {
        "pool_identity": stable_hash(pool),
        "sampling_seed": seed,
        "demo_ids": [r["problem_id"] for r in selected],
        "demonstrations": [{"problem": r["problem"]} for r in selected],
        "instruction": ANTI_COPY,
    }


def numeric_skeleton(text):
    # Conservative nomination only. A positive hit is quarantined for review.
    return re.sub(r"\d+(?:\.\d+)?", "#", canonical(text))


def reference_scan(question, references, *, threshold=0.8, own_id=None, protected_only=False):
    hits = []
    key = canonical(question)
    g = grams(question)
    for ref in references:
        if ref["reference"] == own_id:
            continue
        if protected_only and ref["scope"] != "evaluation":
            continue
        rk = canonical(ref["problem"])
        score = jaccard(g, grams(rk))
        same_numeric = numeric_skeleton(key) == numeric_skeleton(rk)
        if key == rk or same_numeric or score >= threshold:
            hits.append(
                {
                    "reference": ref["reference"],
                    "scope": ref["scope"],
                    "score": score,
                    "kind": "exact" if key == rk else "numeric_template" if same_numeric else "near",
                }
            )
    return {
        "status": "REVIEW" if hits else "PASS",
        "hits": hits,
        "reference_scope": {
            scope: sum(r["scope"] == scope for r in references)
            for scope in sorted({r["scope"] for r in references})
        },
        "reference_hash": stable_hash(references),
        "limits": "Lexical/numeric screen; semantic family check required separately",
    }
