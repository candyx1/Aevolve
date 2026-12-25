from __future__ import annotations

import re

from .contracts import ParsedSolve, RawSolve

PARSER_VERSION = "visible_solution_whitespace_v3_r3"

HEADER = re.compile(r"\ASOLUTION:[ \t]*(?:\n|(?=\S))")
FOOTER = re.compile(
    r"\nFINAL_STATUS: (SOLVED|ILL_POSED|AMBIGUOUS|NO_UNIQUE_ANSWER|"
    r"UNSOLVED|UNSUPPORTED_ANSWER)\n"
    r"FINAL_ANSWER: ([\s\S]+?)\nEND_SOLUTION\s*\Z"
)


def unwrap_boxed(text: str) -> str:
    prefix = "\\boxed{"
    text = text.strip()
    if not text.startswith(prefix):
        raise ValueError("answer must use a single complete boxed expression")
    depth = 1
    start = len(prefix)
    for index in range(start, len(text)):
        char = text[index]
        escaped = index > 0 and text[index - 1] == "\\"
        if char == "{" and not escaped:
            depth += 1
        elif char == "}" and not escaped:
            depth -= 1
            if depth == 0:
                if text[index + 1 :].strip():
                    raise ValueError("extra text after final boxed expression")
                body = text[start:index].strip()
                if not body:
                    raise ValueError("empty final answer")
                return body
    raise ValueError("unbalanced boxed expression")


def parse_solve(raw: RawSolve) -> ParsedSolve:
    base = {
        "role": raw.role,
        "problem_id": raw.problem_id,
        "response_id": raw.response_id,
    }
    if raw.finish_reason == "length":
        return ParsedSolve(
            **base,
            status="TRUNCATED",
            parse_reason="finish_reason_length",
        )
    if raw.finish_reason != "stop":
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason="non_stop_finish_reason",
        )
    # Never use reasoning_content as an answer or supervision fallback.
    # Markdown hard-break spaces and a same-line exposition do not change
    # mathematics. Never repair missing markers, truncated output or answers.
    content = "\n".join(
        line.rstrip(" \t") for line in raw.content.replace("\r\n", "\n").split("\n")
    ).strip()
    header = HEADER.match(content)
    if header is None:
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason="missing_visible_solution",
        )
    if (
        content.count("FINAL_STATUS:") != 1
        or content.count("FINAL_ANSWER:") != 1
        or content.count("END_SOLUTION") != 1
    ):
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason="ambiguous_terminal_markers",
        )
    match = FOOTER.search(content)
    if match is None:
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason="bad_terminal_footer",
        )
    body = content[header.end() : match.start()].strip()
    if len(body) < 20:
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason="missing_solution_exposition",
        )
    status, answer_field = match.group(1), match.group(2).strip()
    if status != "SOLVED":
        if answer_field != "null":
            return ParsedSolve(
                **base,
                status="PROTOCOL_FAILED",
                parse_reason="non_solved_must_have_null_answer",
            )
        return ParsedSolve(**base, status=status, solution=body)
    try:
        answer = unwrap_boxed(answer_field)
    except ValueError as exc:
        return ParsedSolve(
            **base,
            status="PROTOCOL_FAILED",
            parse_reason=str(exc),
        )
    return ParsedSolve(
        **base,
        status="SOLVED",
        solution=body,
        answer_text=answer,
    )
