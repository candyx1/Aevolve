"""STEPS-lite: hierarchy scope, empirical support, and explicit coherence review."""

import math
import random
from collections import Counter
from itertools import takewhile

from Aevolve.core.io import stable_hash


def shortlist(graph, core, limit=24, *, coherence_threshold=0.05):
    if not 0 < coherence_threshold <= 1:
        raise ValueError("Coherence threshold must be in (0, 1]")
    if len(core) != 2 or len(set(core)) != 2 or any(s not in graph["leaves"] for s in core):
        raise ValueError("Core must contain two distinct graph leaves")
    nodes = graph["nodes"]
    counts = Counter()
    for row in graph["problem_skill_membership"]:
        if row["included"] and set(core) <= set(row["canonical_skills"]):
            counts.update(set(row["canonical_skills"]) - set(core))
    edges = {frozenset((e["a"], e["b"])): e for e in graph["cooccurrence_edges"]}
    selected = []
    for c in graph["leaves"]:
        if c in core or counts[c] < 2:
            continue
        paths = [nodes[s]["path"] for s in core]
        path = nodes[c]["path"]
        common = max(sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(path, q))) for q in paths)
        scope = len(path) - common
        similarities = [max(0.0, edges.get(frozenset((c, s)), {}).get("cosine", 0.0)) for s in core]
        coherence = min(similarities)
        if coherence < coherence_threshold:
            continue
        novelty = 1 - max(similarities)
        support = math.log1p(counts[c])
        selected.append(
            dict(
                skill_id=c,
                name=nodes[c]["name"],
                description=nodes[c]["description"],
                path=path,
                scope=scope,
                triple_support=counts[c],
                novelty=novelty,
                graph_support=support,
                coherence=coherence,
                pair_cosines=dict(zip(core, similarities)),
                score=novelty + 0.25 * support,
            )
        )
    return sorted(selected, key=lambda r: (r["scope"], -r["score"], r["skill_id"]))[:limit]


def choose_tuples(candidates, reviews, count):
    accepted = []
    for c in candidates:
        result = reviews.get(c["skill_id"], {})
        v = result.get("value", {})
        if (
            result.get("ok")
            and all(v.get(k) is True for k in ("distinct", "coherent", "adds_reasoning"))
            and v.get("evidence", "").strip()
        ):
            accepted.append(dict(c, coherence_review=v, selector="STEPS_LITE"))
    if len(accepted) < count:
        raise ValueError(f"Only {len(accepted)} coherent third skills; need {count}; do not pad")
    return accepted[:count]


def sample_demos(pool, required, seed, count=3, *, min_overlap=2):
    if count not in (2, 3):
        raise ValueError("Use two or three demonstrations")
    rng = random.Random(seed)
    shuffled = sorted(pool, key=lambda r: r["problem_id"])
    rng.shuffle(shuffled)
    ranked = sorted(shuffled, key=lambda r: -len(set(required) & set(r["skills"])))
    chosen = []
    families = set()
    for row in ranked:
        if len(set(required) & set(row["skills"])) < min_overlap or row["family_id"] in families:
            continue
        chosen.append(row)
        families.add(row["family_id"])
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise ValueError("Need two demonstrations meeting the overlap rule from distinct families")
    if count == 2:
        return chosen
    for row in ranked:
        if row["family_id"] not in families and set(required) & set(row["skills"]):
            chosen.append(row)
            families.add(row["family_id"])
            break
    if len(chosen) != 3:
        raise ValueError("Need a third related demonstration from a different family")
    return chosen


def slots(tuples, core, demos, attempts_per_tuple, seed, groups="ABCD", *, demo_count=3):
    if not groups or len(set(groups)) != len(groups) or set(groups) - set("ABCD"):
        raise ValueError("Choose distinct experimental groups from A/B/C/D")
    result = []
    for index, item in enumerate(tuples):
        for trial in range(attempts_per_tuple):
            sampling_seed = int(stable_hash([seed, index, trial])[:8], 16) % (2**31)
            required = [*core, item["skill_id"]]
            examples = (
                sample_demos(demos, required, sampling_seed, demo_count) if set(groups) & set("CD") else []
            )
            for arm in groups:
                result.append(
                    dict(
                        candidate_id=f"{arm}_{index:02d}_{trial:03d}",
                        group=arm,
                        seed=sampling_seed,
                        core_skills=core,
                        required_skills=core if arm == "A" else required,
                        selected_skill=None if arm == "A" else item,
                        demo_ids=[r["problem_id"] for r in examples] if arm in "CD" else [],
                        rank_noise_alpha=0.75 if arm == "D" else 0.0,
                    )
                )
    return result
