from __future__ import annotations

import json
import os
import re
import ast
import warnings
from difflib import SequenceMatcher
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Callable, Mapping, Sequence

from .v1_interpreter import EditorRequest
from .v1_strength_compiler import compile_strength_instruction
from .v1_contracts import extract_final_answer, require_json_bool, validate_single_answer

Transport = Callable[
    [str, Mapping[str, str], Mapping[str, Any], int], Mapping[str, Any]
]


@dataclass(frozen=True, slots=True)
class EditorEndpoint:
    api_base: str
    model: str = "auto"
    api_key: str = "dummy"
    timeout: int = 180


@dataclass(frozen=True, slots=True)
class EditedSample:
    request_id: str
    source_index_id: str
    problem: str
    answer: str
    solution: str
    target_weakness_present: bool
    applied_operators: tuple[str, ...]
    editor_index: int
    editor_model: str
    raw_response: str = ""
    answer_type: str = ""
    protocol_repairs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VerifierVerdict:
    legal: bool
    problem_well_posed: bool
    solution_supports_answer: bool
    operator_realized: bool
    constraints_preserved: bool
    verifier_model: str
    reason: str = ""
    raw_response: str = ""
    skill_a_necessary: bool = True
    skill_b_necessary: bool = True
    dependency_realized: bool = True

    @property
    def passed(self) -> bool:
        return self.legal


@dataclass(frozen=True, slots=True)
class TargetPrediction:
    problem: str
    answer: str
    solution: str
    target_model: str
    raw_response: str = ""


@dataclass(frozen=True, slots=True)
class TargetAnswerVerdict:
    correct: bool
    verifier_model: str
    reason: str = ""
    raw_response: str = ""


@dataclass(frozen=True, slots=True)
class GoldAdjudication:
    candidate_correct: bool
    independent_correct: bool
    verifier_model: str
    reason: str = ""
    raw_response: str = ""


@dataclass(frozen=True, slots=True)
class TargetCaseResult:
    source_index_id: str
    baseline_prediction: TargetPrediction
    baseline_verdict: TargetAnswerVerdict
    edited_prediction: TargetPrediction
    edited_verdict: TargetAnswerVerdict
    kbu_predictions: tuple[TargetPrediction, ...] = ()
    kbu_verdicts: tuple[TargetAnswerVerdict, ...] = ()


@dataclass(frozen=True, slots=True)
class EditorAttempt:
    attempt_index: int
    request: EditorRequest
    edited: EditedSample | None
    verification: VerifierVerdict | None
    error: str | None = None
    raw_error_response: str = ""


@dataclass(frozen=True, slots=True)
class EditorTrace:
    request: EditorRequest
    edited: EditedSample | None
    verification: VerifierVerdict | None
    attempts: tuple[EditorAttempt, ...] = ()
    error: str | None = None
    raw_error_response: str = ""

    @property
    def passed(self) -> bool:
        return (
            self.edited is not None
            and self.verification is not None
            and self.verification.legal
        )


class OpenAICompatibleEditor:
    def __init__(
        self, endpoint: EditorEndpoint, *, transport: Transport | None = None
    ) -> None:
        self.endpoint = endpoint
        self.transport = transport or _http_transport
        self._resolved_model: str | None = None
        self._request_count = 0
        self._request_count_lock = Lock()

    @property
    def request_count(self) -> int:
        with self._request_count_lock:
            return self._request_count

    def _record_request(self) -> None:
        with self._request_count_lock:
            self._request_count += 1

    @property
    def model(self) -> str:
        if self._resolved_model is None:
            self._resolved_model = (
                discover_model(
                    self.endpoint.api_base, self.endpoint.api_key, self.endpoint.timeout
                )
                if self.endpoint.model == "auto"
                else self.endpoint.model
            )
        return self._resolved_model

    def edit(self, request: EditorRequest, editor_index: int) -> EditedSample:
        payload = self._chat(
            request.prompt,
            request.program.generate.temperature,
            request.program.generate.max_output_tokens,
        )
        raw = _message_text(payload)
        try:
            row = _extract_json(
                raw,
                required_keys=(
                    "problem",
                    "answer",
                    "solution",
                    "answer_type",
                    "target_weakness_present",
                    "applied_operators",
                ),
            )
            answer_type = str(row.get("answer_type", "")).strip().upper()
            answer, answer_repairs = _canonicalize_editor_answer(
                str(row.get("answer", "")).strip(), answer_type
            )
            solution, solution_repairs = _repair_solution_submission(
                str(row.get("solution", "")).strip(), answer
            )
            return EditedSample(
                request_id=request.request_id,
                source_index_id=request.source.index_id,
                problem=str(row.get("problem", "")).strip(),
                answer=answer,
                solution=solution,
                target_weakness_present=require_json_bool(
                    row.get("target_weakness_present"),
                    "target_weakness_present",
                ),
                applied_operators=tuple(map(str, row.get("applied_operators", ()))),
                editor_index=editor_index,
                editor_model=self.model,
                raw_response=raw,
                answer_type=answer_type,
                protocol_repairs=answer_repairs + solution_repairs,
            )
        except Exception as exc:
            raise EditorResponseError("edit", raw, exc) from exc

    def _chat(
        self, prompt: str, temperature: float, max_tokens: int
    ) -> Mapping[str, Any]:
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Execute the fixed editing specification. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        self._record_request()
        return self.transport(url, headers, body, self.endpoint.timeout)


class OpenAICompatibleVerifier(OpenAICompatibleEditor):
    def __init__(
        self,
        endpoint: EditorEndpoint,
        *,
        transport: Transport | None = None,
        max_output_tokens: int = 16384,
    ) -> None:
        super().__init__(endpoint, transport=transport)
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.max_output_tokens = int(max_output_tokens)

    def verify(self, request: EditorRequest, edited: EditedSample) -> VerifierVerdict:
        preserve = not request.program.is_regenerate
        compiled_operations = [
            {
                "op": operator.op,
                "mode": operator.mode,
                "strength": operator.strength,
                "required_semantics": compile_strength_instruction(
                    operator.op, operator.mode, operator.strength
                ),
            }
            for operator in request.program.edit.operators
        ]
        prompt = f"""You are the sole legality verifier for an edited math sample. Return JSON only.

Target weaknesses: {request.weakness_descriptions}
Compiled operator requirements: {json.dumps(compiled_operations, ensure_ascii=False)}
Transformation must preserve original answer: {preserve}

Original problem: {request.source.problem}
Original answer: {request.source.answer}
Original solution: {request.source.solution}

Candidate problem: {edited.problem}
Candidate answer: {edited.answer}
Candidate solution: {edited.solution}

Return exactly:
{{"legal": true, "problem_well_posed": true, "solution_supports_answer": true,
  "operator_realized": true, "constraints_preserved": true,
  "skill_a_necessary": true, "skill_b_necessary": true,
  "dependency_realized": true, "reason": "..."}}

Set legal=true only when every other boolean is true. For regeneration, the new answer need not
equal the original answer, but it must be supported by a complete, checkable new solution.
Independently check the candidate arithmetic and final answer. Reject vague assertions, omitted
derivations, variable/condition inconsistencies, internal contradictions, or a solution that
computes one result and then states another. Reject operator-family crossing and candidates that
do not realize the compiled mode and strength semantics. When uncertain, fail closed."""
        raw = ""
        row = None
        checks = None
        joint_checks = None
        protocol_attempts = max(
            1, int(os.environ.get("AEVOLVE_PROTOCOL_ATTEMPTS", "3"))
        )
        for protocol_attempt in range(protocol_attempts):
            raw = _message_text(self._chat(prompt, 0.0, self.max_output_tokens))
            try:
                row = _extract_json(
                    raw,
                    required_keys=(
                        "legal",
                        "problem_well_posed",
                        "solution_supports_answer",
                        "operator_realized",
                        "constraints_preserved",
                        "skill_a_necessary",
                        "skill_b_necessary",
                        "dependency_realized",
                    ),
                )
                checks = tuple(
                    require_json_bool(row.get(field), field)
                    for field in (
                        "problem_well_posed",
                        "solution_supports_answer",
                        "operator_realized",
                        "constraints_preserved",
                    )
                )
                joint_checks = tuple(
                    require_json_bool(row.get(field), field)
                    for field in (
                        "skill_a_necessary",
                        "skill_b_necessary",
                        "dependency_realized",
                    )
                )
                require_json_bool(row.get("legal"), "legal")
                break
            except Exception as exc:
                if protocol_attempt >= protocol_attempts - 1:
                    raise EditorResponseError("verify", raw, exc) from exc
                prompt += (
                    "\n\nYour previous verifier response was not valid JSON. Return exactly one "
                    "JSON object using double-quoted property names and JSON true/false values. "
                    f"Malformed response excerpt: {raw[:500]}"
                )
        assert row is not None and checks is not None and joint_checks is not None
        reason = str(row.get("reason", ""))[:500]
        reason_contradiction = _reason_reports_failure(reason)
        legal = (
            require_json_bool(row.get("legal"), "legal")
            and all(checks)
            and all(joint_checks)
            and not reason_contradiction
        )
        return VerifierVerdict(
            legal=legal,
            problem_well_posed=checks[0],
            solution_supports_answer=checks[1],
            operator_realized=checks[2],
            constraints_preserved=checks[3],
            verifier_model=self.model,
            reason=(
                "verifier_boolean_reason_contradiction: " + reason
                if reason_contradiction
                else reason
            )[:500],
            raw_response=raw,
            skill_a_necessary=joint_checks[0],
            skill_b_necessary=joint_checks[1],
            dependency_realized=joint_checks[2],
        )

    def judge_target_answer(
        self,
        *,
        problem: str,
        reference_answer: str,
        reference_solution: str,
        prediction: TargetPrediction,
    ) -> TargetAnswerVerdict:
        prompt = f"""You are an independent math-answer evaluator. Return JSON only.

Problem: {problem}
Reference answer: {reference_answer}
Reference solution: {reference_solution}

Target-model answer: {prediction.answer}
Target-model solution: {prediction.solution}

Judge mathematical equivalence, not literal formatting. Set correct=true only if the target-model
answer is supported by its solution and is mathematically equivalent to the reference answer.
Return exactly: {{"correct": true, "reason": "..."}}"""
        raw = ""
        row = None
        protocol_attempts = max(
            1, int(os.environ.get("AEVOLVE_PROTOCOL_ATTEMPTS", "3"))
        )
        for protocol_attempt in range(protocol_attempts):
            raw = _message_text(self._chat(prompt, 0.0, self.max_output_tokens))
            try:
                row = _extract_json(raw, required_keys=("correct",))
                break
            except Exception as exc:
                if protocol_attempt >= protocol_attempts - 1:
                    raise EditorResponseError("target_judge", raw, exc) from exc
                prompt += (
                    "\n\nReturn exactly one valid JSON object with double-quoted keys and "
                    "a JSON boolean in the correct field."
                )
        assert row is not None
        return TargetAnswerVerdict(
            require_json_bool(row.get("correct"), "correct"),
            self.model,
            str(row.get("reason", ""))[:500],
            raw,
        )

    def judge_answer_equivalence(
        self, *, problem: str, left_answer: str, right_answer: str
    ) -> TargetAnswerVerdict:
        """Fallback used only when deterministic math parsing is unresolved."""

        prompt = f"""You are a mathematical answer-equivalence judge. Return JSON only.

Problem: {problem}
Answer A: {left_answer}
Answer B: {right_answer}

Decide only whether A and B denote the same final mathematical result for this problem.
Ignore harmless notation or wording differences. Do not solve a different problem.
Return exactly: {{"correct": true, "reason": "..."}}"""
        raw = ""
        protocol_attempts = max(
            1, int(os.environ.get("AEVOLVE_PROTOCOL_ATTEMPTS", "3"))
        )
        for protocol_attempt in range(protocol_attempts):
            raw = _message_text(self._chat(prompt, 0.0, self.max_output_tokens))
            try:
                row = _extract_json(raw, required_keys=("correct",))
                return TargetAnswerVerdict(
                    require_json_bool(row.get("correct"), "correct"),
                    self.model,
                    str(row.get("reason", ""))[:500],
                    raw,
                )
            except Exception as exc:
                if protocol_attempt >= protocol_attempts - 1:
                    raise EditorResponseError("answer_equivalence", raw, exc) from exc
                prompt += "\n\nReturn exactly one valid JSON object with a JSON boolean."
        raise AssertionError("unreachable")

    def adjudicate_gold_disagreement(
        self,
        *,
        problem: str,
        candidate_answer: str,
        candidate_solution: str,
        independent_prediction: TargetPrediction,
    ) -> GoldAdjudication:
        """Judge both proposed solutions without declaring either one as ground truth."""

        prompt = f"""You are an independent mathematical adjudicator. Return JSON only.

Problem: {problem}

Candidate A answer: {candidate_answer}
Candidate A solution: {candidate_solution}

Candidate B answer: {independent_prediction.answer}
Candidate B solution: {independent_prediction.solution}

Check the problem and both derivations independently. Do not assume either answer is the
reference. Mark each answer correct only when its derivation and final value are mathematically
valid. It is allowed for both to be false; both may be true only if their answers are equivalent.
Return exactly:
{{"candidate_correct": true, "independent_correct": false, "reason": "..."}}"""
        raw = ""
        protocol_attempts = max(
            1, int(os.environ.get("AEVOLVE_PROTOCOL_ATTEMPTS", "3"))
        )
        for protocol_attempt in range(protocol_attempts):
            raw = _message_text(self._chat(prompt, 0.0, self.max_output_tokens))
            try:
                row = _extract_json(
                    raw,
                    required_keys=("candidate_correct", "independent_correct"),
                )
                candidate_correct = require_json_bool(
                    row.get("candidate_correct"), "candidate_correct"
                )
                independent_correct = require_json_bool(
                    row.get("independent_correct"), "independent_correct"
                )
                return GoldAdjudication(
                    candidate_correct,
                    independent_correct,
                    self.model,
                    str(row.get("reason", ""))[:500],
                    raw,
                )
            except Exception as exc:
                if protocol_attempt >= protocol_attempts - 1:
                    raise EditorResponseError("gold_adjudication", raw, exc) from exc
                prompt += (
                    "\n\nReturn exactly one valid JSON object with both required JSON booleans."
                )
        raise AssertionError("unreachable")

    def _chat(
        self, prompt: str, temperature: float, max_tokens: int
    ) -> Mapping[str, Any]:
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Judge mathematical validity independently and conservatively. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        self._record_request()
        return self.transport(url, headers, body, self.endpoint.timeout)


class EditorVerifierPool:
    """Generate one accepted sample per fixed source, retrying rejected realizations."""

    def __init__(
        self,
        editor: OpenAICompatibleEditor,
        verifier: OpenAICompatibleVerifier,
        *,
        max_workers: int = 4,
        max_attempts_per_source: int = 4,
    ) -> None:
        self.editor = editor
        self.verifier = verifier
        self.max_workers = max(1, max_workers)
        self.max_attempts_per_source = max(1, max_attempts_per_source)

    def execute(self, requests: Sequence[EditorRequest]) -> tuple[EditorTrace, ...]:
        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, max(1, len(requests)))
        ) as executor:
            return tuple(executor.map(self._execute_one, requests))

    def execute_fixed_pool(
        self, requests: Sequence[EditorRequest]
    ) -> tuple[EditorTrace, ...]:
        """Attempt every fixed source and remove duplicate accepted realizations."""
        traces = list(self.execute(requests))
        accepted_problems: list[str] = []
        for index, trace in enumerate(traces):
            if not trace.passed or trace.edited is None:
                continue
            if any(
                _near_duplicate(trace.edited.problem, prior)
                for prior in accepted_problems
            ):
                traces[index] = replace(
                    trace,
                    edited=None,
                    verification=None,
                    error="duplicate_generated_problem",
                )
                continue
            accepted_problems.append(trace.edited.problem)
        return tuple(traces)

    def execute_until_accepted(
        self,
        requests: Sequence[EditorRequest],
        *,
        required_count: int,
    ) -> tuple[EditorTrace, ...]:
        """Consume a fixed candidate sequence until exactly ``required_count`` pass.

        Requests are evaluated in stable, bounded batches.  A batch never contains
        more requests than the number of legal samples still required, so successful
        execution cannot overshoot the requested count.  Unconsumed candidate
        requests are deliberately left unevaluated.
        """
        if required_count < 1:
            raise ValueError("required accepted sample count must be positive")
        traces: list[EditorTrace] = []
        accepted = 0
        accepted_problems: list[str] = []
        cursor = 0
        while cursor < len(requests) and accepted < required_count:
            remaining = required_count - accepted
            batch_size = min(self.max_workers, remaining, len(requests) - cursor)
            batch = requests[cursor : cursor + batch_size]
            batch_traces = list(self.execute(batch))
            for index, trace in enumerate(batch_traces):
                if not trace.passed or trace.edited is None:
                    continue
                if any(
                    _near_duplicate(trace.edited.problem, prior)
                    for prior in accepted_problems
                ):
                    batch_traces[index] = replace(
                        trace,
                        edited=None,
                        verification=None,
                        error="duplicate_generated_problem",
                    )
                    continue
                accepted_problems.append(trace.edited.problem)
            traces.extend(batch_traces)
            accepted += sum(trace.passed for trace in batch_traces)
            cursor += batch_size
        return tuple(traces)

    def _execute_one(self, request: EditorRequest) -> EditorTrace:
        attempts: list[EditorAttempt] = []
        for attempt_index in range(self.max_attempts_per_source):
            prior_feedback = ""
            if attempts:
                previous = attempts[-1]
                reason = (
                    previous.verification.reason
                    if previous.verification is not None
                    else previous.error
                )
                prior_feedback = (
                    "\n\nThe previous realization was rejected by the independent verifier. "
                    f"Correct this specific failure without changing the editing specification: {reason}"
                )
            attempt_request = replace(
                request,
                request_id=f"{request.program.program_id}:{request.source.index_id}:a{attempt_index}",
                variant_index=attempt_index,
                prompt=(
                    request.prompt
                    + f"\n\nGeneration retry index: {attempt_index}"
                    + prior_feedback
                ),
            )
            edited: EditedSample | None = None
            try:
                edited = self.editor.edit(attempt_request, 0)
                _local_contract_check(attempt_request, edited)
                verdict = self.verifier.verify(attempt_request, edited)
                attempt = EditorAttempt(attempt_index, attempt_request, edited, verdict)
                attempts.append(attempt)
                if verdict.legal:
                    return EditorTrace(request, edited, verdict, tuple(attempts))
            except Exception as exc:
                attempts.append(
                    EditorAttempt(
                        attempt_index,
                        attempt_request,
                        edited,
                        None,
                        f"{type(exc).__name__}:{exc}"[:1000],
                        getattr(
                            exc, "raw_response", edited.raw_response if edited else ""
                        )[:65536],
                    )
                )
        error = f"no_legal_sample_after_{self.max_attempts_per_source}_attempts"
        raw = attempts[-1].raw_error_response if attempts else ""
        return EditorTrace(request, None, None, tuple(attempts), error, raw)


class OpenAICompatibleTargetModel(OpenAICompatibleEditor):
    """Run the measured target model without exposing the reference answer."""

    def __init__(
        self,
        endpoint: EditorEndpoint,
        *,
        transport: Transport | None = None,
        enable_thinking: bool = True,
        max_output_tokens: int = 6144,
    ) -> None:
        super().__init__(endpoint, transport=transport)
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.enable_thinking = bool(enable_thinking)
        self.max_output_tokens = int(max_output_tokens)

    def solve(
        self,
        problem: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> TargetPrediction:
        prompt = f"""Solve the following math problem independently. Return JSON only.

Problem: {problem}

Return one JSON object with string fields named "answer" and "solution". The answer
must be exactly one machine-readable mathematical value with no prose, explanation,
equation label, or multiple requested results. Never emit placeholders such as "final answer".
The solution must contain a concise derivation and end with a line
FINAL_ANSWER: <the exact same answer string>."""
        raw = ""
        row = None
        for protocol_attempt in range(3):
            raw = _message_text(
                self._chat_sample(
                    prompt,
                    temperature,
                    self.max_output_tokens,
                    top_p,
                    seed,
                )
            )
            try:
                row = _extract_json(raw, required_keys=("answer", "solution"))
                answer = str(row.get("answer", "")).strip()
                if _is_placeholder_answer(answer):
                    raise ValueError(
                        f"target response contains placeholder answer: {answer!r}"
                    )
                validate_single_answer(answer)
                break
            except Exception as exc:
                if protocol_attempt >= 2:
                    raise EditorResponseError("target", raw, exc) from exc
                prompt += (
                    "\n\nYour previous response did not match the required JSON schema. "
                    "Return one JSON object containing non-empty answer and solution strings."
                )
        assert row is not None
        answer, _ = _canonicalize_editor_answer(
            str(row.get("answer", "")).strip(), ""
        )
        solution, _ = _repair_solution_submission(
            str(row.get("solution", "")).strip(), answer, force=True
        )
        return TargetPrediction(
            problem,
            answer,
            solution,
            self.model,
            raw,
        )

    def solve_final_answer(
        self,
        problem: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> TargetPrediction:
        """Solve through the schema-constrained protocol used elsewhere in the pipeline.

        Qwen reasoning models can exhaust a short text completion before emitting a trailing
        ``FINAL_ANSWER`` marker.  The OpenAI-compatible JSON-object contract keeps the measured
        prompt stable while making the answer field machine-checkable and retryable.
        """

        return self.solve(
            problem,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def _chat_sample_text(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        seed: int | None,
    ) -> Mapping[str, Any]:
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Solve independently and submit one final answer.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if seed is not None:
            body["seed"] = seed
        self._record_request()
        return self.transport(url, headers, body, self.endpoint.timeout)

    def _chat_sample(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        seed: int | None,
    ) -> Mapping[str, Any]:
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Solve the math problem independently. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if seed is not None:
            body["seed"] = seed
        self._record_request()
        return self.transport(url, headers, body, self.endpoint.timeout)

    def _chat(
        self, prompt: str, temperature: float, max_tokens: int
    ) -> Mapping[str, Any]:
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Solve the math problem independently. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        self._record_request()
        return self.transport(url, headers, body, self.endpoint.timeout)


class TargetModelEvaluator:
    """Measure original-to-edited accuracy change for verifier-legal samples."""

    def __init__(
        self,
        target: OpenAICompatibleTargetModel,
        verifier: OpenAICompatibleVerifier,
        *,
        max_workers: int = 4,
        kbu_samples: int = 4,
        kbu_seeds: Sequence[int] = (11, 23, 37, 53),
        kbu_temperature: float = 0.7,
        kbu_top_p: float = 0.9,
    ) -> None:
        self.target = target
        self.verifier = verifier
        self.max_workers = max(1, max_workers)
        self.kbu_samples = max(2, int(kbu_samples))
        if len(kbu_seeds) < self.kbu_samples:
            raise ValueError("not enough fixed KBU seeds")
        self.kbu_seeds = tuple(kbu_seeds[: self.kbu_samples])
        self.kbu_temperature = float(kbu_temperature)
        self.kbu_top_p = float(kbu_top_p)
        self._baseline_cache: dict[
            str, tuple[TargetPrediction, TargetAnswerVerdict]
        ] = {}
        self._cache_lock = Lock()

    def evaluate(self, traces: Sequence[EditorTrace]) -> tuple[TargetCaseResult, ...]:
        if not all(trace.passed for trace in traces):
            raise ValueError("target evaluation requires verifier-legal editor traces")
        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, max(1, len(traces)))
        ) as executor:
            return tuple(executor.map(self._evaluate_one, traces))

    def _evaluate_one(self, trace: EditorTrace) -> TargetCaseResult:
        assert trace.edited is not None
        source = trace.request.source
        with self._cache_lock:
            baseline = self._baseline_cache.get(source.index_id)
        if baseline is None:
            baseline_prediction = self.target.solve(source.problem)
            baseline_verdict = self.verifier.judge_target_answer(
                problem=source.problem,
                reference_answer=source.answer,
                reference_solution=source.solution,
                prediction=baseline_prediction,
            )
            baseline = (baseline_prediction, baseline_verdict)
            with self._cache_lock:
                self._baseline_cache.setdefault(source.index_id, baseline)
                baseline = self._baseline_cache[source.index_id]
        predictions = tuple(
            self.target.solve(
                trace.edited.problem,
                temperature=self.kbu_temperature,
                top_p=self.kbu_top_p,
                seed=seed,
            )
            for seed in self.kbu_seeds
        )
        verdicts = tuple(
            self.verifier.judge_target_answer(
                problem=trace.edited.problem,
                reference_answer=trace.edited.answer,
                reference_solution=trace.edited.solution,
                prediction=prediction,
            )
            for prediction in predictions
        )
        edited_prediction, edited_verdict = predictions[0], verdicts[0]
        return TargetCaseResult(
            source.index_id,
            baseline[0],
            baseline[1],
            edited_prediction,
            edited_verdict,
            predictions,
            verdicts,
        )


class EditorResponseError(ValueError):
    def __init__(self, phase: str, raw_response: str, cause: Exception) -> None:
        super().__init__(
            f"{phase} response parse failed: {type(cause).__name__}:{cause}"
        )
        self.raw_response = raw_response


def discover_model(api_base: str, api_key: str = "dummy", timeout: int = 30) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(
        api_base.rstrip("/") + "/models",
        headers=headers,
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError(
                f"API key rejected by {api_base}/models; pass the key configured on that vLLM server"
            ) from exc
        raise
    rows = payload.get("data", [])
    if not rows or not rows[0].get("id"):
        raise RuntimeError(f"no model id returned by {api_base}/models")
    return str(rows[0]["id"])


def _canonicalize_editor_answer(
    answer: str, answer_type: str | None
) -> tuple[str, tuple[str, ...]]:
    """Normalize deterministic wrapper mistakes without changing the math value."""

    value = str(answer).strip()
    repairs: list[str] = []
    boxed = re.fullmatch(r"\s*\$?\s*\\boxed\s*\{(.*)\}\s*\$?\s*", value, re.S)
    if boxed is not None:
        value = boxed.group(1).strip()
        repairs.append("removed_answer_box_wrapper")

    if str(answer_type or "").strip().upper() == "EXACT_REAL_EXPRESSION":
        parts = value.split("=")
        if len(parts) == 2 and re.fullmatch(
            r"\s*[A-Za-z](?:_\{?[A-Za-z0-9]+\}?|\([A-Za-z0-9_, ]+\))?\s*",
            parts[0],
        ):
            value = parts[1].strip()
            repairs.append("removed_definitional_lhs")
    return value, tuple(repairs)


def _repair_solution_submission(
    solution: str, answer: str, *, force: bool = False
) -> tuple[str, tuple[str, ...]]:
    """Add a missing submission marker only when the answer is already explicit."""

    value = str(solution).strip()
    answer_value = str(answer).strip()
    if not value or not answer_value or extract_final_answer(value) is not None:
        return value, ()

    terminal = value.rstrip().rstrip(".;,").rstrip()
    answer_terminal = answer_value.rstrip().rstrip(".;,").rstrip()
    ends_with_answer = terminal.endswith(answer_terminal)
    if ends_with_answer and len(terminal) > len(answer_terminal):
        preceding = terminal[-len(answer_terminal) - 1]
        if preceding.isalnum() and answer_terminal[:1].isalnum():
            ends_with_answer = False
    if force or ends_with_answer:
        return (
            f"{value}\nFINAL_ANSWER: {answer_value}",
            ("appended_final_answer_marker",),
        )
    return value, ()


def _local_contract_check(request: EditorRequest, edited: EditedSample) -> None:
    if not edited.problem or not edited.answer or not edited.solution:
        raise ValueError("editor returned an empty problem/answer/solution")
    expected = tuple(operator.op for operator in request.program.edit.operators)
    if edited.applied_operators != expected:
        raise ValueError(
            f"editor operator trace mismatch: expected {expected}, got {edited.applied_operators}"
        )
    if not edited.target_weakness_present:
        raise ValueError(
            "editor did not attest that every target weakness is necessary"
        )
    validate_single_answer(edited.answer, edited.answer_type)
    submitted = extract_final_answer(edited.solution)
    if submitted is None:
        raise ValueError(
            "solution must end with one explicit FINAL_ANSWER line or boxed answer"
        )
    submitted, _ = _canonicalize_editor_answer(submitted, edited.answer_type)
    if _answer_surface(submitted) != _answer_surface(edited.answer):
        raise ValueError("solution final answer must repeat the answer field exactly")
    if request.program.is_regenerate and _near_duplicate(
        request.source.problem, edited.problem
    ):
        raise ValueError(
            "regenerated candidate is unchanged or a near-copy of its anchor"
        )


def _normalized_problem(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def _answer_surface(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip().strip("$")).casefold()


def _reason_reports_failure(reason: str) -> bool:
    text = " ".join(reason.casefold().split())
    if not text:
        return False
    text = re.sub(
        r"\b(?:no|without)\s+(?:error|errors|mismatch|discrepancy|contradiction|inconsistency)\b",
        "",
        text,
    )
    return re.search(
        r"\b(?:incorrect|inconsistent|contradiction|arithmetic error|"
        r"does not support|not supported|fails to|mismatch|discrepancy)\b",
        text,
    ) is not None


def _is_placeholder_answer(value: str) -> bool:
    normalized = _normalized_problem(value)
    return normalized in {
        "answer",
        "actual answer",
        "final answer",
        "final result",
        "mathematical result",
        "result",
    }


def _near_duplicate(left: str, right: str, threshold: float = 0.92) -> bool:
    a, b = _normalized_problem(left), _normalized_problem(right)
    if not a or not b:
        return True
    if a == b:
        return True
    return SequenceMatcher(None, a, b).ratio() >= threshold


def _message_text(payload: Mapping[str, Any]) -> str:
    """Return all textual model output from an OpenAI-compatible message.

    Reasoning models served by DeepSeek and some vLLM chat templates may put the
    only usable response in ``reasoning_content`` while leaving ``content``
    empty.  Keep the complete message as a diagnostic prefix in that case; the
    actual model text is appended last so that ``_extract_json`` still selects
    the model's final JSON object.
    """

    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        # Return a parseable diagnostic object instead of raising before the
        # caller can wrap and persist the malformed response.
        return json.dumps(
            {"_openai_payload": payload}, ensure_ascii=False, default=str
        )
    if not isinstance(message, Mapping):
        return json.dumps(
            {"_openai_message": message}, ensure_ascii=False, default=str
        )

    def text_part(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            chunks: list[str] = []
            for row in value:
                if isinstance(row, Mapping):
                    chunks.append(str(row.get("text", row.get("content", ""))))
                elif row is not None:
                    chunks.append(str(row))
            return "".join(chunks)
        if isinstance(value, Mapping):
            return str(value.get("text", value.get("content", "")))
        return str(value)

    reasoning = text_part(
        message.get("reasoning_content", message.get("reasoning"))
    ).strip()
    content = text_part(message.get("content")).strip()
    parts = [part for part in (reasoning, content) if part]

    if parts:
        return "\n".join(parts)
    return json.dumps(
        {"_openai_message": dict(message)}, ensure_ascii=False, default=str
    )


def _extract_json(
    text: str, *, required_keys: Sequence[str] = ()
) -> Mapping[str, Any]:
    value = text.strip()
    candidates = [
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", value, re.S | re.I)
    ]
    candidates.append(value)
    decoder = json.JSONDecoder()
    mappings: list[Mapping[str, Any]] = []
    literal_mappings: list[Mapping[str, Any]] = []
    for candidate in candidates:
        repaired = _protect_latex_backslashes(candidate)
        variants = [repaired, _quote_unquoted_keys(repaired)]
        for variant in variants:
            try:
                decoded = json.loads(variant)
                if isinstance(decoded, Mapping):
                    mappings.append(decoded)
            except json.JSONDecodeError:
                pass
            for index, char in enumerate(variant):
                if char != "{":
                    continue
                try:
                    decoded, _end = decoder.raw_decode(variant[index:])
                except json.JSONDecodeError:
                    continue
                if isinstance(decoded, Mapping):
                    mappings.append(decoded)
        # Qwen occasionally emits a Python dict despite a JSON-only prompt.
        # literal_eval is deliberately limited to literals and does not execute code.
        for start in (index for index, char in enumerate(candidate) if char == "{"):
            end = candidate.rfind("}")
            if end <= start:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    decoded = ast.literal_eval(candidate[start : end + 1])
            except (ValueError, SyntaxError):
                continue
            if isinstance(decoded, Mapping):
                literal_mappings.append(decoded)
    required = frozenset(required_keys)

    def select(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        eligible = [row for row in rows if required.issubset(row)]
        if not eligible:
            return None
        # Prefer the complete outer response over nested metadata objects.  On
        # equal width, the later object is normally the model's final answer.
        return max(enumerate(eligible), key=lambda item: (len(item[1]), item[0]))[1]

    # Prefer strict/repaired JSON over Python literals so LaTeX backslashes are
    # not interpreted as Python escape sequences such as form-feed.
    selected = select(mappings)
    if selected is not None:
        return selected
    selected = select(literal_mappings)
    if selected is not None:
        return selected
    if mappings or literal_mappings:
        if required:
            raise ValueError(
                "response JSON omitted required fields: "
                + ", ".join(sorted(required))
            ) from None
        raise AssertionError("unreachable")
    raise ValueError("editor response contains no JSON object") from None


def _quote_unquoted_keys(value: str) -> str:
    return re.sub(
        r"([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:",
        lambda match: f'{match.group(1)}"{match.group(2)}":',
        value,
    )


def _protect_latex_backslashes(value: str) -> str:
    """Repair common model JSON containing unescaped LaTeX commands."""
    output: list[str] = []
    index = 0
    in_string = False
    while index < len(value):
        char = value[index]
        if char == '"':
            in_string = not in_string
            output.append(char)
            index += 1
            continue
        if in_string and ord(char) < 0x20:
            output.append(
                {
                    "\b": "\\b",
                    "\f": "\\f",
                    "\n": "\\n",
                    "\r": "\\r",
                    "\t": "\\t",
                }.get(char, f"\\u{ord(char):04x}")
            )
            index += 1
            continue
        if char != "\\" or not in_string or index + 1 >= len(value):
            output.append(char)
            index += 1
            continue
        following = value[index + 1]
        if following in {'"', "\\", "/"}:
            output.extend((char, following))
            index += 2
            continue
        if following == "u" and len(value) >= index + 6:
            digits = value[index + 2 : index + 6]
            if all(digit in "0123456789abcdefABCDEF" for digit in digits):
                output.extend((char, following))
                index += 2
                continue
        is_latex_word = following in "bfnrt" and (
            index + 2 < len(value) and value[index + 2].isalpha()
        )
        if following not in "bfnrt" or is_latex_word:
            output.extend(("\\", "\\", following))
        else:
            output.extend((char, following))
        index += 2
    return "".join(output)


def _http_transport(
    url: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    timeout: int,
) -> Mapping[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("editor endpoint returned a non-object JSON response")
    return payload
