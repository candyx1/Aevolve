from __future__ import annotations

import asyncio
import os
import random
from typing import Awaitable, Callable

import httpx

from .contracts import (
    AnswerType,
    RawSolve,
    Role,
    SolverConfig,
    canonical_problem,
    stable_hash,
)
from .prompts import build_payload, raw_request_key
from .store import Store


class ProviderFatal(RuntimeError):
    pass


class ProviderTransportFailure(RuntimeError):
    pass


class ProviderResponseMalformed(RuntimeError):
    pass


class DeepSeekClient:
    """One shared per-run broker for two blind DeepSeek solver roles."""

    def __init__(
        self,
        cfg: SolverConfig,
        store: Store,
        run_id: str,
        http_client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        api_key: str | None = None,
    ):
        self.cfg, self.store, self.run_id = cfg, store, run_id
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ProviderFatal("missing DEEPSEEK_API_KEY; do not put it in YAML")
        self._api_key = key
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.request_timeout_seconds, connect=20.0),
            limits=httpx.Limits(
                max_connections=cfg.concurrency,
                max_keepalive_connections=cfg.concurrency,
            ),
        )
        self._owns_http = http_client is None
        self._semaphore = asyncio.Semaphore(cfg.concurrency)
        self._locks: dict[str, asyncio.Lock] = {}
        self._sleep = sleep

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def solve(
        self,
        problem: str,
        answer_type: AnswerType,
        role: Role,
    ) -> RawSolve:
        problem = canonical_problem(problem)
        problem_id = stable_hash({"problem": problem})
        payload = build_payload(problem, answer_type, role, self.cfg)
        key = raw_request_key(problem_id, role, payload, self.cfg)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.store.load(key)
            if cached is not None:
                return cached
            self.store.claim(key, self.run_id)
            try:
                async with asyncio.timeout(self.cfg.role_deadline_seconds):
                    raw = await self._post(payload, key, role, problem_id)
                self.store.save_raw(key, raw)
                return raw
            except asyncio.CancelledError:
                self.store.fail(
                    key,
                    "CLIENT_CANCELLED_REMOTE_STATUS_UNKNOWN",
                    unknown=True,
                )
                raise
            except TimeoutError:
                self.store.fail(
                    key,
                    "ROLE_DEADLINE_REMOTE_STATUS_UNKNOWN",
                    unknown=True,
                )
                raise
            except Exception as exc:
                self.store.fail(
                    key,
                    type(exc).__name__,
                    unknown=isinstance(exc, ProviderTransportFailure),
                )
                raise

    async def _post(
        self,
        payload: dict,
        key: str,
        role: Role,
        problem_id: str,
    ) -> RawSolve:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        retry_codes = {429, 500, 502, 503, 504}
        for transport_try in range(self.cfg.transport_retries + 1):
            attempt_id: int | None = None
            response: httpx.Response | None = None
            try:
                async with self._semaphore:
                    attempt_id = self.store.reserve_http(
                        self.run_id,
                        key,
                        transport_try,
                        self.cfg.max_http_attempts_per_run,
                    )
                    response = await self._http.post(
                        url,
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        timeout=self.cfg.request_timeout_seconds,
                    )
            except asyncio.CancelledError:
                if attempt_id is not None:
                    self.store.finish_http(
                        attempt_id,
                        "UNKNOWN_CANCELLED",
                        None,
                    )
                raise
            except httpx.TransportError as exc:
                if attempt_id is not None:
                    self.store.finish_http(
                        attempt_id,
                        "UNKNOWN_TRANSPORT",
                        None,
                    )
                if transport_try >= self.cfg.transport_retries:
                    raise ProviderTransportFailure(type(exc).__name__) from exc
                await self._sleep(min(30.0, 2.0**transport_try) + random.random())
                continue

            assert response is not None and attempt_id is not None
            code = response.status_code
            if code in retry_codes:
                self.store.finish_http(attempt_id, "RETRYABLE_HTTP", code)
                if transport_try >= self.cfg.transport_retries:
                    raise ProviderTransportFailure(
                        f"HTTP {code}; retry budget exhausted"
                    )
                try:
                    delay = float(response.headers.get("retry-after", "0"))
                except ValueError:
                    delay = 0.0
                await self._sleep(
                    min(120.0, max(delay, 2.0**transport_try)) + random.random()
                )
                continue
            if code != 200:
                self.store.finish_http(attempt_id, "FATAL_HTTP", code)
                raise ProviderFatal(
                    f"HTTP {code}; inspect provider configuration/account"
                )
            try:
                data = response.json()
                choices = data["choices"]
                if not isinstance(choices, list) or len(choices) != 1:
                    raise ValueError("expected one completion per independent request")
                message = choices[0]["message"]
                content = message.get("content") or ""
                reasoning = message.get("reasoning_content") or ""
                if not isinstance(content, str) or not isinstance(reasoning, str):
                    raise TypeError("expected textual content channels")
                usage = data.get("usage") or {}
                result = RawSolve(
                    role=role,
                    problem_id=problem_id,
                    request_key=key,
                    response_id=data["id"],
                    requested_model=self.cfg.model,
                    returned_model=data["model"],
                    system_fingerprint=data.get("system_fingerprint"),
                    finish_reason=choices[0]["finish_reason"],
                    content=content,
                    reasoning_content=reasoning,
                    usage=usage,
                    raw_response=data,
                )
            except (ValueError, KeyError, TypeError) as exc:
                self.store.finish_http(attempt_id, "MALFORMED_HTTP_200", 200)
                raise ProviderResponseMalformed(type(exc).__name__) from exc
            self.store.finish_http(attempt_id, "HTTP_200", 200, usage)
            return result
        raise AssertionError("retry loop should always return or raise")

    async def solve_pair(
        self,
        problem: str,
        answer_type: AnswerType,
    ) -> tuple[RawSolve, RawSolve]:
        async with asyncio.timeout(self.cfg.pair_deadline_seconds):
            rows = await asyncio.gather(
                self.solve(problem, answer_type, "A"),
                self.solve(problem, answer_type, "B"),
                return_exceptions=True,
            )
        failures = [row for row in rows if isinstance(row, BaseException)]
        if failures:
            # A successful counterpart is already cached.  Recovery will reuse
            # it and must not create a third semantic response.
            raise failures[0]
        a_raw, b_raw = rows
        assert isinstance(a_raw, RawSolve) and isinstance(b_raw, RawSolve)
        return a_raw, b_raw
