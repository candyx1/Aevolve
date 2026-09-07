from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .v1_contracts import extract_final_answer


ParseFunction = Callable[..., Any]
VerifyFunction = Callable[..., bool]


@dataclass(frozen=True, slots=True)
class MathVerificationInput:
    source_answer: str
    edited_answer: str
    edited_solution: str
    regenerate: bool


@dataclass(frozen=True, slots=True)
class MathVerification:
    mode: str
    parseable: bool
    equivalent: bool | None
    hard_passed: bool
    method: str
    error: str = ""
    checks_total: int = 0
    checks_passed: int = 0
    numeric_checks_total: int = 0
    numeric_checks_passed: int = 0


@dataclass(frozen=True, slots=True)
class _MathCheck:
    input_index: int
    kind: str
    gold_text: str
    prediction_text: str


class MathAnswerVerifier:
    """Fail-closed answer and solution gate backed by isolated Math-Verify."""

    def __init__(
        self,
        *,
        parsing_timeout: int = 3,
        parse_function: ParseFunction | None = None,
        verify_function: VerifyFunction | None = None,
        required: bool = True,
    ) -> None:
        self.parsing_timeout = max(1, int(parsing_timeout))
        self._parse = parse_function
        self._verify = verify_function
        self._worker_path = Path(__file__).with_name("v1_math_worker.py")
        if (parse_function is None) != (verify_function is None):
            raise ValueError("parse_function and verify_function must be supplied together")
        if parse_function is not None:
            return
        try:
            import math_verify  # noqa: F401
        except ImportError as exc:
            if required:
                raise RuntimeError(
                    "Math-Verify is required in the OpenEvolve conda environment; install "
                    "math-verify[antlr4_13_2]==0.9.0"
                ) from exc

    @property
    def available(self) -> bool:
        if self._parse is not None and self._verify is not None:
            return True
        try:
            import math_verify  # noqa: F401
        except ImportError:
            return False
        return self._worker_path.is_file()

    def check(
        self,
        *,
        source_answer: str,
        edited_answer: str,
        edited_solution: str,
        regenerate: bool,
    ) -> MathVerification:
        return self.check_many(
            (
                MathVerificationInput(
                    source_answer=source_answer,
                    edited_answer=edited_answer,
                    edited_solution=edited_solution,
                    regenerate=regenerate,
                ),
            )
        )[0]

    def check_many(
        self,
        inputs: Sequence[MathVerificationInput],
    ) -> tuple[MathVerification, ...]:
        if not inputs:
            return ()
        checks = tuple(
            check
            for index, item in enumerate(inputs)
            for check in _build_checks(index, item)
        )
        if not self.available:
            return tuple(
                _failure(item, "math_verify_unavailable", "math_verify_not_installed")
                for item in inputs
            )
        if self._parse is not None and self._verify is not None:
            rows = tuple(self._check_inline(check) for check in checks)
        else:
            rows = self._check_subprocess(checks)
            if isinstance(rows, tuple) and rows and isinstance(rows[0], MathVerification):
                return rows
        return _aggregate(inputs, checks, rows)

    def _check_inline(self, check: _MathCheck) -> dict[str, Any]:
        try:
            gold = self._parse(
                _prepare(check.gold_text), parsing_timeout=self.parsing_timeout
            )
            prediction = self._parse(
                _prepare(check.prediction_text), parsing_timeout=self.parsing_timeout
            )
            if not gold or not prediction:
                return {
                    "parseable": False,
                    "equivalent": None,
                    "error": "math_verify_parse_empty",
                }
            return {
                "parseable": True,
                "equivalent": bool(self._verify(gold, prediction)),
                "error": "",
            }
        except Exception as exc:
            return {
                "parseable": False,
                "equivalent": None,
                "error": f"{type(exc).__name__}:{exc}"[:500],
            }

    def _check_subprocess(
        self,
        checks: Sequence[_MathCheck],
    ) -> tuple[dict[str, Any], ...] | tuple[MathVerification, ...]:
        payload = {
            "parsing_timeout": self.parsing_timeout,
            "jobs": [
                {
                    "gold_text": _prepare(check.gold_text),
                    "prediction_text": _prepare(check.prediction_text),
                }
                for check in checks
            ],
        }
        # Stay below OpenEvolve's evaluator-level timeout. A pathological batch
        # is rejected after two minutes instead of leaving an executor thread
        # and its parser subprocess running indefinitely.
        outer_timeout = min(120, max(8, 2 * self.parsing_timeout * len(checks) + 5))
        try:
            completed = subprocess.run(
                [sys.executable, str(self._worker_path)],
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=outer_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # The caller recognizes MathVerification rows as a terminal batch failure.
            input_count = 1 + max(check.input_index for check in checks)
            return tuple(
                MathVerification(
                    mode="solution_answer" if all(
                        check.kind != "answer_preservation"
                        for check in checks
                        if check.input_index == index
                    ) else "preserve_answer",
                    parseable=False,
                    equivalent=None,
                    hard_passed=False,
                    method="math_verify_timeout",
                    error=f"worker_timeout_after_{outer_timeout}s",
                )
                for index in range(input_count)
            )
        except Exception as exc:
            return _batch_failure(checks, "math_verify_worker_error", exc)
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            return _batch_failure(
                checks,
                "math_verify_worker_error",
                RuntimeError(f"worker_exit_{completed.returncode}:{message}"[:500]),
            )
        try:
            response = json.loads(completed.stdout)
            rows = response["results"]
            if not isinstance(rows, list) or len(rows) != len(checks):
                raise ValueError("worker result count mismatch")
            if not all(isinstance(row, dict) for row in rows):
                raise TypeError("worker results must be objects")
            return tuple(rows)
        except Exception as exc:
            return _batch_failure(checks, "math_verify_worker_error", exc)


def _build_checks(index: int, item: MathVerificationInput) -> tuple[_MathCheck, ...]:
    checks: list[_MathCheck] = []
    if not item.regenerate:
        checks.append(
            _MathCheck(index, "answer_preservation", item.source_answer, item.edited_answer)
        )
    checks.append(
        _MathCheck(
            index,
            "solution_answer",
            item.edited_answer,
            _extract_final_answer(item.edited_solution),
        )
    )
    checks.extend(
        _MathCheck(index, f"numeric_step_{number}", left, right)
        for number, (left, right) in enumerate(
            _extract_numeric_equalities(item.edited_solution)[:32], start=1
        )
    )
    return tuple(checks)


def _aggregate(
    inputs: Sequence[MathVerificationInput],
    checks: Sequence[_MathCheck],
    rows: Sequence[dict[str, Any]],
) -> tuple[MathVerification, ...]:
    results: list[MathVerification] = []
    for index, item in enumerate(inputs):
        selected = [
            (check, row)
            for check, row in zip(checks, rows)
            if check.input_index == index
        ]
        parseable = all(row.get("parseable") is True for _, row in selected)
        passed = [
            check
            for check, row in selected
            if row.get("parseable") is True
            and row.get("equivalent") is True
            and not row.get("error")
        ]
        errors = []
        for check, row in selected:
            error = str(row.get("error", ""))
            if error:
                errors.append(f"{check.kind}:{error}")
            elif row.get("equivalent") is not True:
                errors.append(f"{check.kind}:not_equivalent")
        numeric = [check for check, _ in selected if check.kind.startswith("numeric_step_")]
        numeric_passed = [check for check in passed if check.kind.startswith("numeric_step_")]
        equivalent = all(row.get("equivalent") is True for _, row in selected)
        deterministic_negative = any(
            row.get("parseable") is True and row.get("equivalent") is False
            for _, row in selected
        )
        results.append(
            MathVerification(
                mode="solution_answer" if item.regenerate else "preserve_answer",
                parseable=parseable,
                equivalent=(False if deterministic_negative else (equivalent if parseable else None)),
                hard_passed=parseable and equivalent and not errors,
                method="math_verify" if parseable else "math_verify_error",
                error=";".join(errors)[:500],
                checks_total=len(selected),
                checks_passed=len(passed),
                numeric_checks_total=len(numeric),
                numeric_checks_passed=len(numeric_passed),
            )
        )
    return tuple(results)


def _batch_failure(
    checks: Sequence[_MathCheck],
    method: str,
    exc: Exception,
) -> tuple[MathVerification, ...]:
    count = 1 + max(check.input_index for check in checks)
    message = f"{type(exc).__name__}:{exc}"[:500]
    modes = {
        index: (
            "preserve_answer"
            if any(
                check.input_index == index and check.kind == "answer_preservation"
                for check in checks
            )
            else "solution_answer"
        )
        for index in range(count)
    }
    return tuple(
        MathVerification(modes[index], False, None, False, method, message)
        for index in range(count)
    )


def _failure(
    item: MathVerificationInput,
    method: str,
    error: str,
) -> MathVerification:
    mode = "solution_answer" if item.regenerate else "preserve_answer"
    return MathVerification(mode, False, None, False, method, error[:500])


_MATH_BLOCK = re.compile(
    r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}"
    r"|\\\[(.*?)\\\]"
    r"|\$\$(.*?)\$\$"
    r"|\\\((.*?)\\\)"
    r"|(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)",
    re.DOTALL,
)
_ALLOWED_COMMAND = re.compile(
    r"\\(?:frac|dfrac|tfrac|cdot|times|div|left|right|boxed|sqrt|overline|"
    r"lvert|rvert|vert|pm|mp)\b|\\(?:%|,|!|;|:)"
)


def _math_blocks(solution: str) -> tuple[str, ...]:
    blocks = []
    for match in _MATH_BLOCK.finditer(solution):
        value = next(group for group in match.groups() if group is not None)
        blocks.append(value.strip())
    return tuple(blocks)


def _extract_final_answer(solution: str) -> str:
    submitted = extract_final_answer(solution)
    if submitted:
        return submitted
    boxed = _last_boxed(solution)
    if boxed:
        return boxed
    blocks = _math_blocks(solution)
    if blocks:
        tail = blocks[-1].strip().rstrip(".,;")
        if "=" in tail:
            tail = tail.rsplit("=", 1)[-1].strip()
        return tail
    return solution.strip()


def _last_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    depth = 1
    content_start = start + len(marker)
    for index in range(content_start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:index].strip()
    return None


def _extract_numeric_equalities(solution: str) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for block in _math_blocks(solution):
        statements = re.split(r",\s*\\quad|;\s*\\quad|\\\\(?:\[[^]]*\])?", block)
        for statement in statements:
            statement = statement.replace("&", " ").strip()
            parts = [part.strip().rstrip(".,;") for part in statement.split("=")]
            if len(parts) < 2:
                continue
            for left, right in zip(parts, parts[1:]):
                if not left or not right:
                    continue
                if not (_is_numeric_math(left) and _is_numeric_math(right)):
                    continue
                pair = (left, right)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
    return tuple(pairs)


def _is_numeric_math(value: str) -> bool:
    text = _ALLOWED_COMMAND.sub("", value)
    text = re.sub(r"\\(?:,|!|;|:)", "", text)
    if re.search(r"[A-Za-z_]", text) or re.search(r"\\[A-Za-z]+", text):
        return False
    return bool(re.search(r"\d", text)) and re.fullmatch(
        r"[\d\s.,+\-*/^{}()\[\]|]+", text
    ) is not None


def _prepare(value: str) -> str:
    text = value.strip()
    if "\\" in text and not any(
        marker in text for marker in ("$", "\\(", "\\[", "\\boxed")
    ):
        return f"${text}$"
    return text


def _normalized(value: str) -> str:
    """Retained for diagnostics/backward imports; never used by the hard gate."""
    return re.sub(r"[\s$\\{}]", "", value).casefold().replace("boxed", "")
