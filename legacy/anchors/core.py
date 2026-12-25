from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .schema import (
    AnchorBundle,
    AnchorRecord,
    AnswerType,
    BehaviorSummary,
    MasteryTier,
    SkillAnnotation,
    SourceProblem,
    TargetTrial,
    TrialStatus,
)


TAXONOMY_VERSION = "math_skills_v1"
SKILLS: dict[str, str] = {
    "ALG_MANIPULATION": "Nontrivial algebraic transformation, substitution, elimination, factoring, equation rearrangement, or symbolic simplification is necessary.",
    "ALG_SEQUENCES": "A sequence, recurrence, term relation, or finite-series property is necessary.",
    "R_OPTIMIZE": "A maximum, minimum, extremal parameter, or optimal feasible value under constraints must be identified.",
    "COMB_ENUM": "A finite set of arrangements, subsets, assignments, states, or cases must be counted.",
    "PROBABILITY": "Event probability, conditional probability, expectation, or a finite sample space is necessary.",
    "R_CASES": "An exhaustive split into mutually exclusive cases based on signs, parity, congruence, intervals, or structure is necessary.",
}
LINEAGES: dict[str, tuple[str, str]] = {
    "ALG_MANIPULATION__ALG_SEQUENCES": ("ALG_MANIPULATION", "ALG_SEQUENCES"),
    "ALG_MANIPULATION__R_OPTIMIZE": ("ALG_MANIPULATION", "R_OPTIMIZE"),
    "COMB_ENUM__PROBABILITY": ("COMB_ENUM", "PROBABILITY"),
    "COMB_ENUM__R_CASES": ("COMB_ENUM", "R_CASES"),
}
ALLOWED_MATH_TYPES = frozenset(
    {
        "Algebra",
        "Intermediate Algebra",
        "Precalculus",
        "Counting & Probability",
        "Number Theory",
        "Prealgebra",
    }
)
_LEVEL = re.compile(r"(\d+)")
_FINAL = re.compile(r"FINAL_ANSWER\s*:\s*(.+)", re.IGNORECASE)


def stable_json_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_problem_text(text: str) -> str:
    return re.sub(
        r"\s+", " ", text.strip().replace(r"\left", "").replace(r"\right", "")
    )


def problem_hash(problem: str) -> str:
    return hashlib.sha256(normalize_problem_text(problem).encode("utf-8")).hexdigest()


def parse_level(raw: str | int) -> int:
    match = _LEVEL.search(str(raw))
    if match is None or int(match.group(1)) not in {1, 2, 3, 4, 5}:
        raise ValueError(f"cannot parse MATH level: {raw!r}")
    return int(match.group(1))


def extract_last_boxed(text: str) -> str | None:
    starts = [match.start() for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    opening = text.find("{", starts[-1])
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : index].strip()
    return None


def extract_final_answer(raw: str) -> tuple[str | None, str | None, str | None]:
    matches = list(_FINAL.finditer(raw[-6000:]))
    if matches:
        candidate = matches[-1].group(1).strip().splitlines()[0].strip()
        return extract_last_boxed(candidate) or candidate, "FINAL_ANSWER_MARKER", None
    boxed = extract_last_boxed(raw)
    if boxed is not None:
        return boxed, "LAST_BOXED", None
    return None, None, "no_final_answer_found"


def classify_answer_type(answer: str) -> AnswerType:
    value = answer.strip()
    if re.fullmatch(r"[+-]?\d+", value):
        return AnswerType.INTEGER
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", value) or r"\frac" in value:
        return AnswerType.RATIONAL
    if value.startswith(("{", r"\{")) and value.endswith(("}", r"\}")):
        return AnswerType.FINITE_SET
    if value.startswith("(") and value.endswith(")") and "," in value:
        return AnswerType.ORDERED_TUPLE
    return AnswerType.EXACT_EXPRESSION if value else AnswerType.OTHER


def probable_multi_part(problem: str) -> bool:
    return any(
        re.search(pattern, problem, re.IGNORECASE)
        for pattern in (r"\(a\).+\(b\)", r"\bpart\s+a\b.+\bpart\s+b\b")
    )


def source_from_row(
    raw: Mapping[str, Any], index: int, *, dataset: str, split: str
) -> SourceProblem:
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
    features = (
        metadata.get("math_features")
        if isinstance(metadata.get("math_features"), Mapping)
        else {}
    )
    problem = str(raw.get("problem", raw.get("input", ""))).strip()
    solution = str(raw.get("solution", metadata.get("reference_solution", ""))).strip()
    gold = str(raw.get("answer", "")).strip() or (extract_last_boxed(solution) or "")
    raw_level = raw.get("level", features.get("difficulty"))
    raw_type = raw.get("type", features.get("subject", ""))
    problem_id = str(raw.get("problem_id", raw.get("id", f"math_train_{index:06d}")))
    return SourceProblem(
        problem_id=problem_id,
        source_dataset=dataset,
        source_split=split,
        source_revision=None,
        problem=problem,
        solution=solution,
        gold_answer=gold,
        answer_type=classify_answer_type(gold),
        math_type=str(raw_type).strip(),
        level=parse_level(raw_level),
        contains_asymptote="[asy]" in problem.casefold()
        or "asymptote" in problem.casefold(),
        is_multi_part=probable_multi_part(problem),
        normalized_problem_hash=problem_hash(problem),
        source_hash=stable_json_hash(raw),
    )


def read_jsonl(path: str | Path, model=None) -> list[Any]:
    output = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                output.append(
                    model.model_validate_json(line, strict=True)
                    if model
                    else json.loads(line)
                )
    return output


def iter_local_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    if path.suffix.casefold() == ".jsonl":
        yield from read_jsonl(path)
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("local MATH JSON must contain a list")
    yield from payload


def static_filter(
    row: SourceProblem, *, levels: set[int] = {3, 4}
) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    if row.source_split != "train":
        reasons.append("not_train")
    if row.level not in levels:
        reasons.append("level_not_allowed")
    if row.math_type not in ALLOWED_MATH_TYPES:
        reasons.append("math_type_not_allowed")
    if row.contains_asymptote:
        reasons.append("asymptote_rejected")
    if row.is_multi_part:
        reasons.append("multi_part_rejected")
    if re.search(r"\b(prove|show that|demonstrate that)\b", row.problem, re.I):
        reasons.append("proof_prompt_rejected")
    if row.answer_type is AnswerType.OTHER or not row.gold_answer:
        reasons.append("missing_or_unsupported_gold")
    if len(row.problem) > 5000:
        reasons.append("problem_too_long")
    if len(row.solution) > 12000:
        reasons.append("solution_too_long")
    return not reasons, tuple(reasons)


def stratified_limit(
    rows: Sequence[SourceProblem], limit: int, seed: int
) -> list[SourceProblem]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    groups: dict[tuple[str, int], list[SourceProblem]] = {}
    for row in rows:
        groups.setdefault((row.math_type, row.level), []).append(row)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    selected: list[SourceProblem] = []
    keys = sorted(groups)
    while len(selected) < limit and keys:
        next_keys = []
        for key in keys:
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
    return sorted(selected, key=lambda row: row.problem_id)


def remove_near_duplicate_sources(
    rows: Sequence[SourceProblem],
    heldout_problems: Sequence[str],
    max_cosine: float = 0.92,
) -> tuple[list[SourceProblem], list[str]]:
    """Remove exact and local char-ngram near duplicates against frozen evaluation data."""
    if not rows or not heldout_problems:
        return list(rows), []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise RuntimeError("leakage filtering requires scikit-learn") from exc
    heldout_hashes = {problem_hash(value) for value in heldout_problems}
    exact = [
        row.problem_id for row in rows if row.normalized_problem_hash in heldout_hashes
    ]
    candidates = [
        row for row in rows if row.normalized_problem_hash not in heldout_hashes
    ]
    if not candidates:
        return [], exact
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=8192
    )
    matrix = vectorizer.fit_transform(
        [row.problem for row in candidates] + list(heldout_problems)
    ).astype("float32")
    left = matrix[: len(candidates)]
    right = matrix[len(candidates) :]
    keep = []
    removed = list(exact)
    for index, row in enumerate(candidates):
        similarity = left[index].dot(right.T).toarray()[0]
        if float(similarity.max(initial=0.0)) >= max_cosine:
            removed.append(row.problem_id)
        else:
            keep.append(row)
    return keep, removed


def build_protocol_fingerprint(config: Mapping[str, Any]) -> str:
    keys = (
        "model",
        "checkpoint_revision",
        "chat_template_hash",
        "prompt_template_hash",
        "enable_thinking",
        "temperature",
        "top_p",
        "max_tokens",
        "parser_version",
    )
    return stable_json_hash({key: config.get(key) for key in keys})


def trial_key(row: TargetTrial) -> tuple[str, str, int, int | None]:
    return row.problem_id, row.protocol_fingerprint, row.trial_index, row.seed


def summarize_trials(
    problem_id: str, fingerprint: str, trials: Sequence[TargetTrial]
) -> BehaviorSummary:
    counts = Counter(row.status for row in trials)
    total = len(trials)
    correct = counts[TrialStatus.CORRECT]
    unresolved = counts[TrialStatus.UNRESOLVED]
    failed = counts[TrialStatus.PROTOCOL_FAILED]
    all_resolved = unresolved == 0 and failed == 0
    if all_resolved and correct == total:
        tier, eligible = MasteryTier.PRIMARY, True
    elif all_resolved and correct == total - 1:
        tier, eligible = MasteryTier.SECONDARY, True
    elif all_resolved and correct == total // 2:
        tier, eligible = MasteryTier.LIGHT_BOUNDARY, False
    else:
        tier, eligible = MasteryTier.INELIGIBLE, False
    return BehaviorSummary(
        problem_id=problem_id,
        protocol_fingerprint=fingerprint,
        num_trials=total,
        num_correct=correct,
        num_incorrect=counts[TrialStatus.INCORRECT],
        num_unresolved=unresolved,
        num_protocol_failed=failed,
        fixed_budget_correct_rate=correct / max(1, total),
        all_parse_success=failed == 0,
        all_resolved=all_resolved,
        mastery_tier=tier,
        anchor_eligible=eligible,
    )


def required_skill_confidence(annotation: SkillAnnotation, skill_id: str) -> float:
    return max(
        (
            row.confidence
            for row in annotation.required_skills
            if row.skill_id == skill_id and row.necessary
        ),
        default=0.0,
    )


def atomic_purity(
    annotation: SkillAnnotation, positive: str, forbidden: set[str]
) -> float:
    negative = max(
        (required_skill_confidence(annotation, skill) for skill in forbidden),
        default=0.0,
    )
    return max(
        0.0, min(1.0, required_skill_confidence(annotation, positive) - negative)
    )


def build_anchor_record(
    source: SourceProblem,
    behavior: BehaviorSummary | None,
    annotation: SkillAnnotation | None,
    positive: str,
    forbidden: set[str],
) -> AnchorRecord | None:
    if behavior is None or annotation is None:
        return None
    if not behavior.anchor_eligible or annotation.annotation_status != "VERIFIED":
        return None
    if required_skill_confidence(annotation, positive) < 0.80:
        return None
    if any(required_skill_confidence(annotation, skill) > 0.20 for skill in forbidden):
        return None
    purity = atomic_purity(annotation, positive, forbidden)
    if purity < 0.60:
        return None
    mastery = 1.0 if behavior.mastery_tier is MasteryTier.PRIMARY else 0.75
    quality = min(1.0, 0.45 * mastery + 0.35 * purity + 0.20)
    return AnchorRecord(
        problem_id=source.problem_id,
        source_problem=source,
        behavior=behavior,
        skill_annotation=annotation,
        primary_skill=positive,
        excluded_skills=tuple(sorted(forbidden)),
        atomic_purity=purity,
        quality_score=quality,
        embedding_cluster=None,
    )


def deduplicate_exact(rows: Sequence[AnchorRecord]) -> list[AnchorRecord]:
    seen: set[str] = set()
    output = []
    for row in sorted(rows, key=lambda item: (-item.quality_score, item.problem_id)):
        key = row.source_problem.normalized_problem_hash
        if key not in seen:
            seen.add(key)
            output.append(row)
    return output


def assign_local_embeddings(
    rows: Sequence[AnchorRecord], *, clusters: int, max_cosine: float, seed: int
) -> list[AnchorRecord]:
    """CPU-only char-ngram embedding for near-dedup and diversity, never skill labeling."""
    if not rows:
        return []
    try:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise RuntimeError(
            "anchor pool building requires numpy and scikit-learn"
        ) from exc
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=4096
    )
    matrix = vectorizer.fit_transform(
        [row.source_problem.problem for row in rows]
    ).astype("float32")
    selected_indices: list[int] = []
    for index in range(len(rows)):
        if not selected_indices:
            selected_indices.append(index)
            continue
        similarities = matrix[index].dot(matrix[selected_indices].T).toarray()[0]
        if float(similarities.max(initial=0.0)) < max_cosine:
            selected_indices.append(index)
    selected = [rows[index] for index in selected_indices]
    dense = matrix[selected_indices].toarray()
    count = min(max(1, clusters), len(selected))
    labels = KMeans(n_clusters=count, random_state=seed, n_init=10).fit_predict(dense)
    return [
        row.model_copy(update={"embedding_cluster": int(label)})
        for row, label in zip(selected, labels)
    ]


def compatibility_score(a: AnchorRecord, b: AnchorRecord) -> float:
    score = 0.0
    gap = abs(a.source_problem.level - b.source_problem.level)
    score += 0.25 if gap == 0 else 0.15 if gap == 1 else 0.0
    score += 0.20 if a.source_problem.math_type == b.source_problem.math_type else 0.0
    score += (
        0.15 if a.source_problem.answer_type == b.source_problem.answer_type else 0.0
    )
    score += (
        0.15
        if a.skill_annotation.reasoning_depth_bin
        == b.skill_annotation.reasoning_depth_bin
        else 0.0
    )
    score += (
        0.25
        if a.behavior.mastery_tier is MasteryTier.PRIMARY
        and b.behavior.mastery_tier is MasteryTier.PRIMARY
        else 0.0
    )
    return min(score, 1.0)


def _select_pool(
    rows: Sequence[AnchorRecord], count: int, seed: int, usage: Counter[str]
) -> list[AnchorRecord]:
    if len(rows) < count:
        raise ValueError(f"need {count} anchors, got {len(rows)}")
    rng = random.Random(seed)
    tie = {row.problem_id: rng.random() for row in rows}
    selected: list[AnchorRecord] = []
    while len(selected) < count:
        used_clusters = {row.embedding_cluster for row in selected}
        candidates = [
            row
            for row in rows
            if row.problem_id not in {x.problem_id for x in selected}
        ]
        candidates.sort(
            key=lambda row: (
                usage[row.problem_id],
                row.embedding_cluster in used_clusters,
                -row.quality_score,
                tie[row.problem_id],
                row.problem_id,
            )
        )
        selected.append(candidates[0])
    return selected


def build_joint_bundles(
    lineage: str,
    a_pool: Sequence[AnchorRecord],
    b_pool: Sequence[AnchorRecord],
    *,
    count: int,
    seed: int,
    pool_fingerprint: str,
) -> list[AnchorBundle]:
    skill_a, skill_b = LINEAGES[lineage]
    usage: Counter[str] = Counter()
    output = []
    for index in range(count):
        a_rows = _select_pool(a_pool, 2, seed + index, usage)
        preferred_b = sorted(
            b_pool,
            key=lambda row: (
                -max(compatibility_score(a, row) for a in a_rows),
                usage[row.problem_id],
                -row.quality_score,
                row.problem_id,
            ),
        )
        b_rows = _select_pool(preferred_b, 2, seed + 10_000 + index, usage)
        ids = tuple(row.problem_id for row in a_rows + b_rows)
        bundle = AnchorBundle(
            bundle_id=stable_json_hash(
                {
                    "lineage": lineage,
                    "ids": ids,
                    "seed": seed + index,
                    "pool": pool_fingerprint,
                }
            )[:20],
            lineage_id=lineage,
            lineage_kind="JOINT",
            skill_a=skill_a,
            skill_b=skill_b,
            skill_a_anchor_ids=tuple(row.problem_id for row in a_rows),
            skill_b_anchor_ids=tuple(row.problem_id for row in b_rows),
            all_anchor_ids=ids,
            selection_seed=seed + index,
            selector_version="anchor_selector_v1",
            pool_fingerprint=pool_fingerprint,
        )
        output.append(bundle)
        usage.update(ids)
    return output


def tagger_prompt(row: SourceProblem) -> str:
    taxonomy = "\n".join(f"- {key}: {value}" for key, value in SKILLS.items())
    return f"""You assign necessary mathematical skills to one verified problem. For every taxonomy skill, mark necessary only when the verified solution cannot be completed without it. Related words are not enough. Cite concise evidence from both problem and solution. Do not judge a model or modify the sample.\n\nTAXONOMY\n{taxonomy}\n\nPROBLEM\n{row.problem}\n\nVERIFIED SOLUTION\n{row.solution}\n\nGOLD ANSWER\n{row.gold_answer}\n\nReturn exactly one JSON object with: required_skills (array of objects with skill_id, necessary JSON boolean, confidence number, evidence_from_problem, evidence_from_solution), supporting_skills (same schema), dependency_edges (array of two-string arrays), reasoning_depth_bin (LOW|MEDIUM|HIGH), annotation_status (VERIFIED|UNRESOLVED). Include all six taxonomy skills in required_skills."""


def parse_skill_annotation(
    problem_id: str, raw: str, payload: Mapping[str, Any]
) -> SkillAnnotation:
    allowed = set(SKILLS)
    required = payload.get("required_skills")
    if (
        not isinstance(required, list)
        or len(required) != len(allowed)
        or {str(x.get("skill_id")) for x in required if isinstance(x, Mapping)}
        != allowed
    ):
        raise ValueError(
            "required_skills must contain every taxonomy skill exactly once"
        )
    clean = dict(payload)
    clean.update(
        {
            "problem_id": problem_id,
            "taxonomy_version": TAXONOMY_VERSION,
            "raw_tagger_output": raw,
        }
    )
    annotation = SkillAnnotation.model_validate_json(
        json.dumps(clean, ensure_ascii=False), strict=True
    )
    if any(
        row.skill_id not in allowed
        for row in annotation.required_skills + annotation.supporting_skills
    ):
        raise ValueError("unknown skill id")
    return annotation


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            value = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(target)
