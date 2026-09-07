from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence


def normalize_math_answer(value: str) -> str:
    text = value.strip().casefold()
    boxed = re.search(r"\\boxed\s*\{([^{}]+)\}", text)
    if boxed:
        text = boxed.group(1)
    text = re.sub(r"\\(?:d?frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    text = text.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return f"rational:{Fraction(text)}"
    except (ValueError, ZeroDivisionError):
        return "text:" + "".join(text.split())


def semantic_entropy(
    answers: Sequence[str], *, classes: Sequence[int] | None = None
) -> float:
    if len(answers) < 2:
        return 0.0
    counts: dict[str, int] = {}
    if classes is not None and len(classes) != len(answers):
        raise ValueError("answer class count must match answer count")
    for index, answer in enumerate(answers):
        key = str(classes[index]) if classes is not None else normalize_math_answer(answer)
        counts[key] = counts.get(key, 0) + 1
    entropy = -sum((n / len(answers)) * math.log(n / len(answers)) for n in counts.values())
    return entropy / math.log(len(answers))


@dataclass(frozen=True, slots=True)
class BoundarySummary:
    mean_kbu: float
    std_kbu: float
    boundary_score: float
    boundary_coverage: float
    per_sample: tuple[Mapping[str, Any], ...]


def summarize_boundary(
    rows: Sequence[tuple[str, Sequence[str], Sequence[bool]]], *,
    q_low: float, q_high: float,
) -> BoundarySummary:
    center = (q_low + q_high) / 2.0
    sigma = max((q_high - q_low) / 2.0, 1e-6)
    details = []
    for sample_id, answers, correctness in rows:
        uncertainty = semantic_entropy(answers)
        desirability = math.exp(-((uncertainty - center) ** 2) / (2.0 * sigma * sigma))
        p_correct = mean(map(float, correctness)) if correctness else 0.0
        if uncertainty < q_low:
            category = "stable_correct" if p_correct >= 0.5 else "stable_wrong"
        elif uncertainty <= q_high:
            category = "boundary"
        else:
            category = "chaotic"
        details.append({"source_index_id": sample_id, "kbu": uncertainty,
                        "boundary_score": desirability, "p_correct": p_correct,
                        "category": category})
    values = [float(row["kbu"]) for row in details]
    return BoundarySummary(
        mean(values), pstdev(values) if len(values) > 1 else 0.0,
        mean(float(row["boundary_score"]) for row in details),
        mean(float(q_low <= value <= q_high) for value in values), tuple(details),
    )


class GradientClient:
    def __init__(self, api_base: str, api_key: str = "dummy", timeout: int = 1000) -> None:
        self.url = api_base.rstrip("/") + "/gradient"
        self.api_key, self.timeout = api_key, timeout

    def score(
        self, *, cache_key: str, probe: Sequence[Mapping[str, str]],
        samples: Sequence[Mapping[str, str]],
    ) -> Mapping[str, float]:
        body = json.dumps({"cache_key": cache_key, "probe": list(probe),
                           "samples": list(samples)}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            row = json.loads(response.read().decode("utf-8"))
        return {key: float(row[key]) for key in
                ("gradient_alignment", "gradient_inner_product", "gradient_norm")}
