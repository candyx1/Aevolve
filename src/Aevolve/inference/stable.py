import asyncio
from contextlib import asynccontextmanager

from Aevolve.core.io import stable_hash

from .client import Client, ReplicaDispatcher


class PinnedDispatcher(ReplicaDispatcher):
    def __init__(self, api_bases, concurrency):
        super().__init__(api_bases, concurrency)
        self.gates = [asyncio.Semaphore(concurrency) for _ in api_bases]

    def for_key(self, key, offset=0):
        parent = self
        index = (int(stable_hash(key), 16) + offset) % len(self.api_bases)

        class Route:
            api_bases = parent.api_bases
            capacity = parent.capacity

            @asynccontextmanager
            async def slot(self):
                async with parent.gates[index]:
                    yield index

        return Route()


class StableClient(Client):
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
        if response_format or request_options:
            raise ValueError("Stable Student protocol does not alter per-request options")
        messages = [dict(role="system", content=system), dict(role="user", content=user)]
        dispatcher = self.dispatcher
        if hasattr(dispatcher, "for_key"):
            self.dispatcher = dispatcher.for_key(messages)
        body = dict(
            model=self.spec["model"],
            messages=messages,
            temperature=temperature,
            top_p=self.spec.get("top_p", 1.0 if temperature == 0 else 0.95),
            seed=seed,
            max_tokens=max_tokens or 16384,
            return_token_ids=True,
        )
        raw = await self.post("/chat/completions", body)
        choice = raw["choices"][0]
        tokens = choice.get("token_ids")
        if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
            raise ValueError("Server did not return actual generated token IDs")
        return dict(
            text=choice["message"].get("content") or "",
            finish_reason=choice["finish_reason"],
            reasoning=choice["message"].get("reasoning") or "",
            usage=raw.get("usage", {}),
            request_hash=stable_hash(body),
            generated_token_ids=tokens,
        )
