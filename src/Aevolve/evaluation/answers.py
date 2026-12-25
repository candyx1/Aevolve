"""Versioned extraction of the final explicitly marked mathematics answer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

GRADER_VERSION = "explicit_final_answer_v2"
_MARKER = re.compile(r"\\(?:boxed|fbox)\s*\{")


@dataclass(frozen=True)
class FinalAnswer:
    status: str
    value: str | None = None
    marker: str | None = None
    marker_start: int | None = None
    content_start: int | None = None
    content_end: int | None = None
    previous_values: tuple[str, ...] = ()
    conflicting_previous: bool = False

    def audit(self) -> dict:
        return asdict(self)


def _escaped(text: str, index: int) -> bool:
    slashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        slashes += 1
        index -= 1
    return slashes % 2 == 1


def extract_final_answer(text: str) -> FinalAnswer:
    """Parse the last explicit box marker without falling back past a bad final marker."""
    matches = list(_MARKER.finditer(text or ""))
    if not matches:
        return FinalAnswer(status="MISSING")
    parsed = []
    for match in matches:
        content_start = match.end()
        depth = 1
        content_end = None
        for cursor in range(content_start, len(text)):
            if _escaped(text, cursor):
                continue
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    content_end = cursor
                    break
        if content_end is None:
            parsed.append((match, None, None))
        else:
            value = text[content_start:content_end].strip()
            parsed.append((match, value, content_end))

    match, value, content_end = parsed[-1]
    previous = tuple(item[1] for item in parsed[:-1] if item[1])
    common = dict(
        marker=match.group(0), marker_start=match.start(), content_start=match.end(), previous_values=previous
    )
    if content_end is None:
        return FinalAnswer(status="INCOMPLETE", **common)
    if not value:
        return FinalAnswer(status="EMPTY", content_end=content_end, **common)
    return FinalAnswer(
        status="OK",
        value=value,
        content_end=content_end,
        conflicting_previous=any(item != value for item in previous),
        **common,
    )


def require_final_answer(text: str) -> str:
    result = extract_final_answer(text)
    if result.status != "OK":
        raise ValueError("final answer marker is " + result.status.lower())
    return result.value
