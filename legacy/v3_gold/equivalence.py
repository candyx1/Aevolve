from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .contracts import AnswerType

LATEX_FRACTION = re.compile(
    r"([+-]?)\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{([+-]?\d+)\}"
)
PLAIN = re.compile(r"[+-]?(?:\d+/[+-]?\d+|\d+(?:\.\d+)?|\.\d+)")


@dataclass(frozen=True)
class Comparison:
    status: str
    canonical_a: str | None
    canonical_b: str | None
    reason: str


def parse_exact_rational(text: str, answer_type: AnswerType) -> Fraction:
    if len(text) > 512:
        raise ValueError("answer exceeds numeric parser budget")
    value = re.sub(r"\s+", "", text.strip())
    match = LATEX_FRACTION.fullmatch(value)
    if match:
        sign, numerator, denominator = match.groups()
        result = Fraction(int(numerator), int(denominator))
        if sign == "-":
            result = -result
    elif PLAIN.fullmatch(value):
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            result = Fraction(int(numerator), int(denominator))
        else:
            result = Fraction(value)
    else:
        raise ValueError("not a complete supported exact numeric answer")
    if answer_type == "INTEGER" and result.denominator != 1:
        raise ValueError("non-integer under an INTEGER contract")
    return result


def compare_answers(a: str, b: str, answer_type: AnswerType) -> Comparison:
    try:
        left = parse_exact_rational(a, answer_type)
        right = parse_exact_rational(b, answer_type)
    except (ValueError, ZeroDivisionError) as exc:
        return Comparison("UNRESOLVED", None, None, str(exc))
    return Comparison(
        "EQUIVALENT" if left == right else "NOT_EQUIVALENT",
        str(left),
        str(right),
        "FULL_EXACT_RATIONAL_COMPARISON",
    )

