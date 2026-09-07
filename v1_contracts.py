from __future__ import annotations

import re
from enum import StrEnum
from typing import Any


class AnswerStatus(StrEnum):
    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"
    UNRESOLVED = "UNRESOLVED"
    PROTOCOL_FAILED = "PROTOCOL_FAILED"


class GoldStatus(StrEnum):
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    UNRESOLVED = "UNRESOLVED"
    PROTOCOL_FAILED = "PROTOCOL_FAILED"


class SolutionStatus(StrEnum):
    VERIFIED = "VERIFIED"
    FINAL_ANSWER_ONLY = "FINAL_ANSWER_ONLY"
    INVALID = "INVALID"
    UNRESOLVED = "UNRESOLVED"


class WeaknessStatus(StrEnum):
    NECESSARY = "NECESSARY"
    PRESENT_NOT_NECESSARY = "PRESENT_NOT_NECESSARY"
    OFF_TARGET = "OFF_TARGET"
    UNRESOLVED = "UNRESOLVED"


def require_json_bool(value: Any, field: str) -> bool:
    """Accept only real JSON booleans, never Python truthiness.

    In particular, ``bool("false")`` is True.  Treating model-produced strings
    as booleans silently reverses legality and correctness decisions, so a
    schema violation must fail closed.
    """

    if type(value) is not bool:  # bool is deliberately stricter than isinstance
        raise ValueError(f"{field} must be a JSON boolean, got {type(value).__name__}")
    return value


_SIMPLE_FRACTION = re.compile(
    r"[+-]?(?:\d+(?:\.\d+)?|\\(?:d?frac|tfrac)\s*\{[+-]?\d+\}\s*\{\d+\}|\d+\s*/\s*\d+)"
)


def validate_single_answer(value: str, answer_type: str | None = None) -> str:
    """Validate the machine-facing, single-answer shape contract."""

    answer = str(value).strip()
    if not answer:
        raise ValueError("answer is empty")
    if len(answer) > 256:
        raise ValueError("answer exceeds 256 characters")
    if "\n" in answer or "\r" in answer:
        raise ValueError("answer must be a single line")
    lowered = answer.casefold()
    if re.search(
        r"\b(?:final[_ ]?answer|the answer|therefore|hence|because|where|is|equals)\b",
        lowered,
    ):
        raise ValueError("answer must contain only the mathematical value, not prose")
    if ";" in answer or re.search(r"\s+(?:and|or)\s+", lowered):
        raise ValueError("answer contains multiple clauses or results")

    kind = str(answer_type or "").strip().upper()
    unwrapped = answer.strip().strip("$").strip()
    if not kind and "=" in unwrapped:
        raise ValueError("answer must be a value, not an equation")
    if not kind and "," in unwrapped and not (
        (unwrapped[:1] in "([{\\" and unwrapped[-1:] in ")]}")
    ):
        raise ValueError("answer contains multiple unstructured results")
    if kind == "INTEGER" and re.fullmatch(r"[+-]?\d+", unwrapped) is None:
        raise ValueError("INTEGER answer must be one integer literal")
    if kind == "RATIONAL" and _SIMPLE_FRACTION.fullmatch(unwrapped) is None:
        raise ValueError("RATIONAL answer must be one integer, decimal, or fraction")
    if kind == "FINITE_DECIMAL" and re.fullmatch(r"[+-]?\d+\.\d+", unwrapped) is None:
        raise ValueError("FINITE_DECIMAL answer must be one decimal literal")
    if kind == "MULTIPLE_CHOICE" and re.fullmatch(r"[A-Ea-e]", unwrapped) is None:
        raise ValueError("MULTIPLE_CHOICE answer must be one option letter A-E")
    if kind == "ORDERED_TUPLE" and not (
        (unwrapped.startswith("(") and unwrapped.endswith(")"))
        or (unwrapped.startswith("[") and unwrapped.endswith("]"))
    ):
        raise ValueError("ORDERED_TUPLE answer must be one parenthesized tuple")
    if kind == "FINITE_SET" and not (
        (unwrapped.startswith("{") and unwrapped.endswith("}"))
        or (unwrapped.startswith(r"\{") and unwrapped.endswith(r"\}"))
    ):
        raise ValueError("FINITE_SET answer must be one braced set")
    if kind == "EXACT_REAL_EXPRESSION" and "=" in unwrapped:
        raise ValueError("EXACT_REAL_EXPRESSION answer must be a value, not an equation")
    return answer


def extract_final_answer(raw_text: str) -> str | None:
    """Extract only the submitted final answer, never an intermediate result."""

    # Reasoning models often append the submission marker to the final sentence,
    # or emit a literal ``\n`` sequence inside a JSON string.  Neither changes
    # the semantics: accept the last marker anywhere, but only consume text from
    # that marker to the end so an intermediate marker cannot silently win.
    markers = list(
        re.finditer(
            r"(?i)(?:\\n|(?<![A-Za-z0-9_]))FINAL_ANSWER\s*:\s*",
            raw_text,
        )
    )
    if markers:
        value = raw_text[markers[-1].end() :].strip()
        return value or None
    boxed = _last_boxed(raw_text)
    return boxed.strip() if boxed and boxed.strip() else None


def _last_boxed(text: str) -> str | None:
    marker = r"\boxed{"
    cursor = len(text)
    while True:
        start = text.rfind(marker, 0, cursor)
        if start < 0:
            return None
        depth = 1
        index = start + len(marker)
        while index < len(text) and depth:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            return text[start + len(marker) : index - 1]
        cursor = start
