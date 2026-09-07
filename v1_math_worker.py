"""Isolated Math-Verify worker executed in a process main thread."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from typing import Any


def _check(job: dict[str, Any], parsing_timeout: int) -> dict[str, Any]:
    from math_verify import parse, verify

    try:
        gold = parse(str(job["gold_text"]), parsing_timeout=parsing_timeout)
        prediction = parse(
            str(job["prediction_text"]), parsing_timeout=parsing_timeout
        )
        if not gold or not prediction:
            return {
                "parseable": False,
                "equivalent": None,
                "error": "math_verify_parse_empty",
            }
        return {
            "parseable": True,
            "equivalent": bool(verify(gold, prediction)),
            "error": "",
        }
    except Exception as exc:
        return {
            "parseable": False,
            "equivalent": None,
            "error": f"{type(exc).__name__}:{exc}"[:500],
        }


def main() -> None:
    payload = json.load(sys.stdin)
    parsing_timeout = max(1, int(payload.get("parsing_timeout", 3)))
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("jobs must be a list")
    with redirect_stdout(sys.stderr):
        results = [_check(job, parsing_timeout) for job in jobs]
    json.dump({"results": results}, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
