"""Grade Python programs outside the execution sandbox using fixed test cases."""

from __future__ import annotations

import json
import keyword
import re
from collections.abc import Callable

from .programs_sandbox import run_case

Runner = Callable[[str, dict], tuple[str, str]]
_FENCE = re.compile(r"```(?:py|python3?)?[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_MAX_CODE = 128 * 1024
_FAILURES = {
    "syntax_error",
    "invalid_interface",
    "invalid_json_return",
    "runtime_error",
    "timeout",
    "output_limit",
    "invalid_output",
    "sandbox_unavailable",
}


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _name(value):
    return isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value)


def _cases(spec):
    """Build requests containing only the current case's public execution inputs."""
    kind = spec["kind"]
    fields = {}
    if kind == "callable":
        function = spec["function"]
        names = spec.get("positional_arguments")
        if not _name(function) or (
            names is not None
            and (not isinstance(names, list) or not all(map(_name, names)) or len(names) != len(set(names)))
        ):
            raise ValueError("Invalid function signature")
        fields = {"function": function, "positional_arguments": names}
    elif kind != "stdio":
        raise ValueError("Unknown program interface")
    for case in spec["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Invalid case")
        if kind == "stdio":
            if not all(isinstance(case[key], str) for key in ("input", "output")):
                raise ValueError("stdio cases require text")
            yield {"kind": kind, "input": case["input"]}, case["output"].split()
        else:
            args = case["args"]
            if not isinstance(args, list) or (names is not None and len(args) != len(names)):
                raise ValueError("Callable arguments differ from the specified signature")
            _canonical(args)
            yield {"kind": kind, "args": args, **fields}, _canonical(case["result"])


def grade_program(response: str, spec: dict, *, runner: Runner = run_case) -> dict:
    """Stop at the first failure. Only trusted callers may supply a different runner."""
    cases = spec.get("cases") if isinstance(spec, dict) else None
    total = len(cases) if isinstance(cases, list) else 0

    def result(reason, passed=0):
        return {"correct": reason == "passed", "reason": reason, "passed": passed, "total": total}

    if not total:
        return result("invalid_spec")
    try:
        prepared = list(_cases(spec))
    except (ValueError, KeyError, TypeError, RecursionError):
        return result("invalid_spec")
    if not isinstance(response, str) or not response.strip():
        return result("missing")
    if len(response.encode("utf-8", errors="replace")) > _MAX_CODE:
        return result("code_limit")
    blocks = _FENCE.findall(response)
    code = (blocks[-1] if blocks else response).strip()
    if not code:
        return result("missing")

    for passed, (request, expected) in enumerate(prepared):
        try:
            status, output = runner(code, request)
        except OSError:
            return result("sandbox_unavailable", passed)
        if status != "executed":
            return result(status if status in _FAILURES else "sandbox_unavailable", passed)
        if not isinstance(output, str):
            return result("sandbox_unavailable", passed)
        if request["kind"] == "stdio":
            match = output.split() == expected
        else:
            try:
                match = _canonical(json.loads(output)) == expected
            except (ValueError, TypeError, RecursionError):
                return result("invalid_json_return", passed)
        if not match:
            return result("wrong_answer", passed)
    return result("passed", total)
