"""Resumable OpenAI-compatible model calls; interrupted requests are not retried blindly."""

import asyncio
import json
import os
import random
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from Aevolve.core.io import atomic_json, read, stable_hash


def instruction_user_text(spec, instruction, payload):
    """Render structured-task input consistently for every client entry point."""
    user_text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    if spec.get("instruction_in_user"):
        return "Input data:\n" + user_text + "\n\nTask (apply to the input data above):\n" + instruction
    return user_text


def structured(text, *, strict=False):
    if not isinstance(text, str):
        raise ValueError("Missing model content")
    # Distill models may emit a reasoning prefix before their final JSON.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    elif text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("Non-JSON numeric constant: " + value)

    result = json.loads(
        text, **({"object_pairs_hook": unique_keys, "parse_constant": invalid_constant} if strict else {})
    )
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


async def gather_requests(*coroutines):
    """Cancel and drain sibling calls before their model phase shuts down."""
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class ReplicaDispatcher:
    """Reserve capacity only when an endpoint is ready, sharing one waiting queue."""

    def __init__(self, api_bases, concurrency):
        if not api_bases or len(set(api_bases)) != len(api_bases) or concurrency < 1:
            raise ValueError("Replica endpoints must be distinct and concurrency positive")
        self.api_bases = tuple(api_bases)
        self.capacity = concurrency
        self.active = [0] * len(api_bases)
        self.next_replica = 0
        self.condition = asyncio.Condition()

    @asynccontextmanager
    async def slot(self):
        async with self.condition:
            await self.condition.wait_for(lambda: min(self.active) < self.capacity)
            order = [(self.next_replica + i) % len(self.active) for i in range(len(self.active))]
            replica = min(order, key=self.active.__getitem__)
            self.active[replica] += 1
            self.next_replica = (replica + 1) % len(self.active)
        try:
            yield replica
        finally:
            async with self.condition:
                self.active[replica] -= 1
                self.condition.notify_all()


class Client:
    def __init__(self, spec, cache, *, dispatcher=None):
        if not spec.get("identity"):
            raise ValueError("Every model requires a pinned identity (revision or checkpoint fingerprint)")
        self.spec = spec
        self.cache = Path(cache)
        self.dispatcher = dispatcher or ReplicaDispatcher(spec["api_bases"], spec.get("concurrency", 8))
        if self.dispatcher.api_bases != tuple(spec["api_bases"]) or self.dispatcher.capacity != spec.get(
            "concurrency", 8
        ):
            raise ValueError("Shared dispatcher does not match the effective deployment")
        self.request_locks = {}
        self.tokenizer = None
        self.chat_slots = asyncio.Semaphore(spec.get("concurrency", 8) * len(spec["api_bases"]))

    def path(self, body, endpoint):
        identity = {k: v for k, v in self.spec.items() if k != "api_key_env"}
        return self.cache / (stable_hash(dict(model=identity, body=body, endpoint=endpoint)) + ".json")

    async def post(self, endpoint, body):
        path = self.path(body, endpoint)
        async with self.request_locks.setdefault(path, asyncio.Lock()):
            return await self._post(endpoint, body)

    async def _post(self, endpoint, body):
        path = self.path(body, endpoint)
        if path.exists():
            return read(path)["response"]
        pending = path.with_suffix(".pending.json")
        if pending.exists():
            raise RuntimeError(f"Unresolved request: inspect {pending}; no automatic paid retry")
        urls = self.spec["api_bases"]
        headers = {"Authorization": "Bearer " + os.environ.get(self.spec.get("api_key_env", ""), "dummy")}
        http_retries = int(self.spec.get("http_retries", 0))
        retry_backoff = float(self.spec.get("http_retry_backoff_seconds", 2))
        for http_attempt in range(http_retries + 1):
            retry_transient = False
            async with self.dispatcher.slot() as replica:
                base = urls[replica].rstrip("/")
                async with httpx.AsyncClient(timeout=self.spec.get("timeout", 1800)) as http:
                    rate_limit_retries = int(self.spec.get("rate_limit_retries", 0))
                    for attempt in range(rate_limit_retries + 1):
                        atomic_json(
                            pending,
                            dict(
                                request=body,
                                endpoint=endpoint,
                                api_base=base,
                                state="STARTED",
                                attempt=attempt + 1,
                                http_attempt=http_attempt + 1,
                            ),
                        )
                        try:
                            response = await http.post(base + endpoint, json=body, headers=headers)
                        except httpx.TransportError as error:
                            atomic_json(
                                pending,
                                dict(
                                    request=body,
                                    endpoint=endpoint,
                                    api_base=base,
                                    state="TRANSPORT_ERROR",
                                    error=repr(error),
                                    http_attempt=http_attempt + 1,
                                ),
                            )
                            if http_attempt < http_retries:
                                retry_transient = True
                                break
                            raise
                        if response.status_code >= 500 and http_attempt < http_retries:
                            atomic_json(
                                path.with_suffix(f".http-retry-{http_attempt + 1}.json"),
                                {
                                    "request_hash": stable_hash(body),
                                    "endpoint": endpoint,
                                    "api_base": base,
                                    "status": response.status_code,
                                    "attempt": http_attempt + 1,
                                },
                            )
                            atomic_json(
                                pending,
                                dict(
                                    request=body,
                                    endpoint=endpoint,
                                    api_base=base,
                                    state="HTTP_RETRY_BACKOFF",
                                    status=response.status_code,
                                    http_attempt=http_attempt + 1,
                                    sleep_seconds=retry_backoff * (2**http_attempt),
                                ),
                            )
                            retry_transient = True
                            break
                        if response.status_code == 429 and attempt < rate_limit_retries:
                            retry_after = response.headers.get("Retry-After")
                            try:
                                server_delay = float(retry_after) if retry_after else 0.0
                            except ValueError:
                                server_delay = 0.0
                            base_delay = float(self.spec.get("rate_limit_backoff_seconds", 5))
                            max_delay = float(self.spec.get("rate_limit_backoff_max_seconds", 60))
                            delay = max(server_delay, min(max_delay, base_delay * (2**attempt)))
                            jitter = random.Random(stable_hash(body) + str(attempt)).uniform(0, 1)
                            atomic_json(
                                path.with_suffix(f".rate-limit-{attempt + 1}.json"),
                                {
                                    "request_hash": stable_hash(body),
                                    "endpoint": endpoint,
                                    "api_base": base,
                                    "status": 429,
                                    "attempt": attempt + 1,
                                    "sleep_seconds": delay + jitter,
                                },
                            )
                            atomic_json(
                                pending,
                                dict(
                                    request=body,
                                    endpoint=endpoint,
                                    api_base=base,
                                    state="RATE_LIMIT_BACKOFF",
                                    status=429,
                                    attempt=attempt + 1,
                                    sleep_seconds=delay + jitter,
                                ),
                            )
                            await asyncio.sleep(delay + jitter)
                            continue
                        if response.status_code >= 400:
                            atomic_json(
                                pending,
                                dict(
                                    request=body,
                                    endpoint=endpoint,
                                    api_base=base,
                                    state="HTTP_REJECTED",
                                    status=response.status_code,
                                    response=response.text,
                                    attempt=attempt + 1,
                                    http_attempt=http_attempt + 1,
                                ),
                            )
                        response.raise_for_status()
                        payload = response.json()
                        break
            if retry_transient:
                await asyncio.sleep(retry_backoff * (2**http_attempt))
                continue
            break
        atomic_json(path, dict(request=body, response=payload, api_base=base))
        pending.unlink()
        return payload

    async def chat(
        self,
        system,
        user,
        *,
        seed=42,
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        request_options=None,
    ):
        async with self.chat_slots:
            return await self._chat(
                system,
                user,
                seed=seed,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                request_options=request_options,
            )

    async def _chat(
        self,
        system,
        user,
        *,
        seed=42,
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        request_options=None,
    ):
        token_parameter = self.spec.get("token_parameter", "max_tokens")
        if token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("token_parameter must be max_tokens or max_completion_tokens")
        body = dict(
            model=self.spec["model"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            seed=seed,
        )
        body[token_parameter] = max_tokens or self.spec.get("max_tokens", 4096)
        if self.spec.get("supports_seed") is False:
            body.pop("seed")
        if self.spec.get("supports_temperature") is False:
            body.pop("temperature")
        if self.spec.get("top_p") is not None:
            body["top_p"] = self.spec["top_p"]
        if self.spec.get("top_k") is not None:
            body["top_k"] = self.spec["top_k"]
        if self.spec.get("repetition_penalty") is not None:
            penalty = float(self.spec["repetition_penalty"])
            if penalty <= 0:
                raise ValueError("repetition_penalty must be positive")
            body["repetition_penalty"] = penalty
        if self.spec.get("thinking") is not None:
            body["thinking"] = self.spec["thinking"]
        if self.spec.get("reasoning_effort") is not None:
            body["reasoning_effort"] = self.spec["reasoning_effort"]
        template_kwargs = self.spec.get("chat_template_kwargs", {})
        if template_kwargs:
            body["chat_template_kwargs"] = template_kwargs
        if self.spec.get("checkpoint_path") and self.spec.get("max_model_len"):
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.spec.get("tokenizer_path", self.spec["checkpoint_path"]), local_files_only=True
                )
            prompt_tokens = len(
                self.tokenizer.apply_chat_template(
                    body["messages"],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                    **template_kwargs,
                )
            )
            remaining = self.spec["max_model_len"] - prompt_tokens - 64
            if remaining < 1:
                raise ValueError(f"Input alone exceeds the local context budget: {prompt_tokens} tokens")
            if self.spec.get("require_full_output_budget") and remaining < body[token_parameter]:
                raise ValueError("Input leaves insufficient room for the fixed comparison output budget")
            body[token_parameter] = min(body[token_parameter], remaining)
        if response_format is not None:
            body["response_format"] = response_format
        if self.spec.get("thinking_token_budget") is not None:
            budget = self.spec["thinking_token_budget"]
            if (
                self.spec.get("managed") is not True
                or not self.spec.get("checkpoint_path")
                or not self.spec.get("reasoning_parser")
            ):
                raise ValueError("thinking_token_budget requires a local managed reasoning model")
            if type(budget) is not int or not 0 <= budget < body[token_parameter]:
                raise ValueError(
                    "thinking_token_budget must be a nonnegative integer below the output budget"
                )
            body["thinking_token_budget"] = budget
        if request_options:
            if set(request_options) - {"vllm_xargs", "logprobs", "top_logprobs"}:
                raise ValueError("Unsupported per-request sampling option")
            body.update(request_options)
        payload = await self.post("/chat/completions", body)
        choice = payload["choices"][0]
        return dict(
            **({"logprobs": choice.get("logprobs")} if body.get("logprobs") else {}),
            text=choice["message"].get("content") or "",
            finish_reason=choice["finish_reason"],
            reasoning=choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or "",
            usage=payload.get("usage", {}),
            request_hash=stable_hash(body),
        )

    async def object(self, system, user, *, schema=None, strict_json=False, **kwargs):
        user_text = instruction_user_text(self.spec, system, user)
        if self.spec.get("structured_output"):
            kwargs["response_format"] = (
                {
                    "type": "json_schema",
                    "json_schema": {"name": "task_output", "strict": True, "schema": schema},
                }
                if schema
                else {"type": "json_object"}
            )
        result = await self.chat(system, user_text, **kwargs)
        if result["finish_reason"] != "stop":
            raise ValueError("Structured model output did not finish normally: " + result["request_hash"])
        return structured(result["text"], strict=strict_json)

    async def embed(self, texts, *, purpose="capability"):
        import numpy as np

        if purpose not in {"query", "document", "capability"}:
            raise ValueError("Unknown embedding purpose")
        if purpose == "query" and self.spec.get("query_instruction"):
            texts = [f"Instruct: {self.spec['query_instruction']}\nQuery: {text}" for text in texts]
        batch_size = self.spec.get("batch_size", 64)
        replicas = len(self.spec["api_bases"])
        vectors = []

        async def batch_vectors(batch):
            payload = await self.post("/embeddings", dict(model=self.spec["model"], input=batch))
            data = sorted(payload["data"], key=lambda x: x["index"])
            if [x["index"] for x in data] != list(range(len(batch))):
                raise ValueError("Embedding response lost or duplicated rows")
            return [x["embedding"] for x in data]

        for start in range(0, len(texts), batch_size * replicas):
            batches = [
                texts[i : i + batch_size]
                for i in range(start, min(start + batch_size * replicas, len(texts)), batch_size)
            ]
            for result in await gather_requests(*(batch_vectors(batch) for batch in batches)):
                vectors.extend(result)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != len(texts) or not np.isfinite(matrix).all():
            raise ValueError("Invalid embedding matrix")
        if self.spec.get("dimension") is not None and matrix.shape[1] != self.spec["dimension"]:
            raise ValueError("Embedding dimension does not match the configured protocol")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if (norms <= 0).any():
            raise ValueError("Zero embedding vector")
        return matrix / norms
