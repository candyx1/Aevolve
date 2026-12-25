"""Reference audit for frozen questions; training overlap is not eval leakage."""

import re
import unicodedata


def canonical(text):
    # Preserve letter case and all mathematical tokens.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def grams(text, n=5):
    text = canonical(text)
    return {text[i : i + n] for i in range(max(0, len(text) - n + 1))}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def audit(rows, references, n=5, threshold=0.8):
    refs = [(ref, grams(ref["problem"], n), canonical(ref["problem"])) for ref in references]
    seen = {}
    results = {}
    for row in sorted(rows, key=lambda r: r["question_id"]):
        key = canonical(row["question"])
        hits = []
        if key in seen:
            hits.append(dict(scope="input", kind="exact", reference=seen[key], score=1))
        else:
            seen[key] = row["question_id"]
        g = grams(key, n)
        for ref, rg, rk in refs:
            score = jaccard(g, rg)
            if key == rk or score >= threshold:
                hits.append(
                    dict(
                        scope=ref["scope"],
                        kind="exact" if key == rk else "near",
                        reference=ref["reference"],
                        score=score,
                    )
                )
        protected = [h for h in hits if h["scope"] in {"evaluation", "input"}]
        verdict = (
            "reject" if any(h["kind"] == "exact" for h in protected) else "review" if protected else "pass"
        )
        results[row["question_id"]] = dict(
            verdict=verdict, hits=hits, reason_code="REFERENCE_SCAN", n=n, threshold=threshold
        )
    # Input near duplicates are review candidates, not automatic mathematical duplicates.
    ordered = sorted(rows, key=lambda r: r["question_id"])
    gs = [grams(r["question"], n) for r in ordered]
    for i, a in enumerate(ordered):
        for j in range(i):
            score = jaccard(gs[i], gs[j])
            if score >= threshold and canonical(a["question"]) != canonical(ordered[j]["question"]):
                for left, right in ((a, ordered[j]), (ordered[j], a)):
                    r = results[left["question_id"]]
                    r["hits"].append(
                        dict(scope="input", kind="near", reference=right["question_id"], score=score)
                    )
                    if r["verdict"] == "pass":
                        r["verdict"] = "review"
    return results
