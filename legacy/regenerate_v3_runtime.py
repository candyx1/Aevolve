from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
from pydantic import ValidationError

from .anchors.core import read_jsonl as read_anchor_jsonl
from .anchors.schema import AnchorBundle, AnchorRecord
from .regenerate_schema import GeneratorProgram, LineageContext, sha256_json
from .v3_gold.client import (
    DeepSeekClient,
    ProviderFatal,
    ProviderResponseMalformed,
    ProviderTransportFailure,
)
from .v3_gold.contracts import (
    PairResult,
    Proposal,
    SolverConfig,
    StructuralPrecheck,
    StructuralReview,
    TRAJECTORY_PROTOCOL_VERSION,
    NECESSITY_EVIDENCE_LEVEL,
    derive_review_codes,
    parse_strict_json,
    stable_hash,
    structural_decision,
)
from .v3_gold.consensus import establish_consensus
from .v3_gold.pipeline import CandidateResult, reliability_score
from .v3_gold.store import AlreadyClaimed, BudgetExceeded, Store
from .v3_gold.verifier_adapter import JsonVerifierAdapter
from .v3_gold.protocol import DEPENDENCY_SEMANTICS, semantic_source_fingerprint


V3_PROTOCOL_VERSION = "REGENERATE_ANCHORPOOL_V3_20260905_R4"
EDITOR_PROMPT_VERSION = "editor_problem_only_v3_20260905_R3"
CHAT_BACKEND_VERSION = "content_only_json_chat_v3_20260905_R2"


class V3EvaluationIncomplete(RuntimeError):
    """Infrastructure failure: no mathematical fitness may be assigned."""


class V3ProtocolFailure(ValueError):
    """A completed model response did not satisfy its public protocol."""


@dataclass(frozen=True, slots=True)
class ChatEndpoint:
    api_base: str
    model: str
    api_key: str
    max_tokens: int = 16384
    timeout_seconds: float = 1000.0
    concurrency: int = 4
    thinking: bool = False
    reasoning_effort: str = "high"
    provider_epoch: str = "unspecified"
    temperature: float = 0.0
    provider: str = "openai_compatible"


class AsyncContentChat:
    """Small OpenAI-compatible backend that never merges hidden reasoning."""

    def __init__(
        self,
        endpoint: ChatEndpoint,
        trace_dir: Path | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.endpoint = endpoint
        self._semaphore = asyncio.Semaphore(endpoint.concurrency)
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(endpoint.timeout_seconds, connect=30.0),
            limits=httpx.Limits(
                max_connections=endpoint.concurrency,
                max_keepalive_connections=endpoint.concurrency,
            ),
        )
        self._owns_http = http_client is None
        self.trace_dir = trace_dir
        self.request_count = 0
        self._count_lock = asyncio.Lock()

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        return await self.complete(messages)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "max_tokens": self.endpoint.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.endpoint.thinking:
            body["thinking"] = {"type": "enabled"}
            body["reasoning_effort"] = self.endpoint.reasoning_effort
        else:
            if self.endpoint.provider == "deepseek":
                body["thinking"] = {"type": "disabled"}
            body["temperature"] = self.endpoint.temperature
            if seed is not None and self.endpoint.provider != "deepseek":
                # This is a local/OpenAI-compatible editor option.  The V3
                # DeepSeek gold payload never sends seed or temperature.
                body["seed"] = seed
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        url = self.endpoint.api_base.rstrip("/") + "/chat/completions"
        request_key = stable_hash(
            {
                "protocol": CHAT_BACKEND_VERSION,
                "provider": self.endpoint.provider,
                "api_base": self.endpoint.api_base.rstrip("/"),
                "model": self.endpoint.model,
                "max_tokens": self.endpoint.max_tokens,
                "thinking": self.endpoint.thinking,
                "reasoning_effort": self.endpoint.reasoning_effort,
                "provider_epoch": self.endpoint.provider_epoch,
                "temperature": self.endpoint.temperature,
                "seed": seed,
                "messages": messages,
            }
        )
        cache_path = (
            self.trace_dir / f"{request_key}.json" if self.trace_dir else None
        )
        if cache_path is not None and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("status") != "COMPLETE":
                raise V3ProtocolFailure(
                    "cached completed response failed protocol: "
                    + str(cached.get("error", "unknown"))
                )
            content = cached.get("content")
            if not isinstance(content, str) or not content.strip():
                raise V3ProtocolFailure("cached public content is empty")
            return content
        started = time.monotonic()
        try:
            async with self._semaphore:
                async with self._count_lock:
                    self.request_count += 1
                response = await self._http.post(url, headers=headers, json=body)
        except httpx.TransportError as exc:
            raise V3EvaluationIncomplete(
                f"{self.endpoint.model} transport failed: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise V3EvaluationIncomplete(
                f"{self.endpoint.model} returned HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            await self._write_trace(
                {
                    "protocol": CHAT_BACKEND_VERSION,
                    "request_key": request_key,
                    "status": "PROTOCOL_FAILED",
                    "error": "HTTP 200 body is not JSON",
                    "model": self.endpoint.model,
                    "messages_hash": stable_hash(messages),
                    "raw_response_text": response.text,
                    "wall_time_seconds": time.monotonic() - started,
                }
            )
            raise V3ProtocolFailure("HTTP 200 body is not JSON") from exc
        try:
            choices = payload["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("expected exactly one completion")
            choice = choices[0]
            message = choice["message"]
            content = message.get("content") or ""
            reasoning_present = bool(message.get("reasoning_content"))
            failure = None
            if choice.get("finish_reason") != "stop":
                failure = f"finish_reason={choice.get('finish_reason')!r}"
            elif not isinstance(content, str) or not content.strip():
                failure = "public content is empty"
        except (KeyError, TypeError, ValueError) as exc:
            await self._write_trace(
                {
                    "protocol": CHAT_BACKEND_VERSION,
                    "request_key": request_key,
                    "status": "PROTOCOL_FAILED",
                    "error": f"malformed HTTP 200: {type(exc).__name__}",
                    "model": self.endpoint.model,
                    "messages_hash": stable_hash(messages),
                    "raw_response": payload,
                    "wall_time_seconds": time.monotonic() - started,
                }
            )
            raise V3ProtocolFailure(
                f"malformed HTTP 200: {type(exc).__name__}"
            ) from exc
        await self._write_trace(
            {
                "protocol": CHAT_BACKEND_VERSION,
                "request_key": request_key,
                "status": "PROTOCOL_FAILED" if failure else "COMPLETE",
                "error": failure,
                "model": self.endpoint.model,
                "messages_hash": stable_hash(messages),
                "response_id": payload.get("id"),
                "returned_model": payload.get("model"),
                "finish_reason": choice.get("finish_reason"),
                "content": content,
                "reasoning_content_present": reasoning_present,
                "usage": payload.get("usage") or {},
                "wall_time_seconds": time.monotonic() - started,
                "raw_response": payload,
            }
        )
        if failure:
            raise V3ProtocolFailure(failure)
        return content

    async def _write_trace(self, row: Mapping[str, Any]) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        key = str(row["request_key"])
        path = self.trace_dir / f"{key}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(dict(row), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)


@dataclass(frozen=True, slots=True)
class ProposalRecord:
    slot_id: str
    status: str
    proposal: Proposal | None
    raw_content: str = ""
    error: str | None = None
    bundle_id: str = ""
    prompt_hash: str = ""
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class V3RuntimeConfig:
    output_dir: Path
    run_id: str
    editor_endpoint: ChatEndpoint
    verifier_endpoint: ChatEndpoint
    gold_config: SolverConfig
    near_duplicate_threshold: float = 0.90
    editor_endpoints: tuple[ChatEndpoint, ...] = ()
    anchored_pool: dict | None = None
    anchored_variant: str = "full"


class EditorReplicaPool:
    """Independent editors; deterministic routing and per-replica concurrency."""
    def __init__(self, endpoints, trace_dir):
        self.clients = [AsyncContentChat(e, trace_dir / f"replica_{i}") for i, e in enumerate(endpoints)]

    @property
    def request_count(self):
        return sum(c.request_count for c in self.clients)

    async def complete(self, messages, *, seed=None):
        return await self.clients[(seed or 0) % len(self.clients)].complete(messages, seed=seed)

    async def aclose(self):
        await asyncio.gather(*(c.aclose() for c in self.clients))


class RegenerateV3ReliabilityRuntime:
    """V3 Phase A: fixed-slot proposal -> blind gold -> structure pipeline."""

    def __init__(self, context: LineageContext, config: V3RuntimeConfig):
        self.context = context
        self.config = config
        self.output_dir = config.output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._anchor_records = {
            row.problem_id: row
            for row in read_anchor_jsonl(context.anchor_dataset_path, AnchorRecord)
        }
        available = {
            row.bundle_id: row
            for row in read_anchor_jsonl(context.anchor_bundle_manifest, AnchorBundle)
        }
        missing = set(context.evaluation_bundle_ids) - set(available)
        if missing:
            raise ValueError(f"unknown frozen bundle ids: {sorted(missing)}")
        self._bundles = tuple(available[value] for value in context.evaluation_bundle_ids)
        if not self._bundles:
            raise ValueError("V3 requires at least one frozen anchor bundle")
        self.editor = EditorReplicaPool(config.editor_endpoints, self.output_dir / "raw_editor_calls") if config.editor_endpoints else AsyncContentChat(
            config.editor_endpoint, self.output_dir / "raw_editor_calls")
        self.verifier_backend = AsyncContentChat(
            config.verifier_endpoint,
            self.output_dir / "raw_verifier_calls",
        )
        self.verifier = JsonVerifierAdapter(self.verifier_backend)
        self.gold_store = Store(self.output_dir / "v3_gold.sqlite")
        self.gold = DeepSeekClient(
            config.gold_config,
            self.gold_store,
            config.run_id,
        )

    async def aclose(self) -> None:
        await self.editor.aclose()
        await self.verifier_backend.aclose()
        await self.gold.aclose()
        self.gold_store.close()

    async def evaluate_program(self, program: GeneratorProgram) -> dict[str, Any]:
        hypothesis, records = await self.generate_program(program)
        return await self.evaluate_generated(program, hypothesis, records)

    async def generate_program(
        self, program: GeneratorProgram
    ) -> tuple[str, list[ProposalRecord]]:
        hypothesis = _program_hypothesis(program)
        records = await self._generate_fixed_slots(program, hypothesis)
        return hypothesis, self._apply_local_filters(records)

    def reject_cross_hypothesis_duplicates(
        self,
        generated: Sequence[tuple[str, Sequence[ProposalRecord]]],
    ) -> list[tuple[str, list[ProposalRecord]]]:
        """Give no hypothesis credit for a problem emitted in multiple tracks."""

        owners: dict[str, set[str]] = {}
        for hypothesis, records in generated:
            for record in records:
                if record.status == "SCHEMA_PASS" and record.proposal is not None:
                    owners.setdefault(record.proposal.problem_id, set()).add(hypothesis)
        repeated = {
            problem_id for problem_id, hypotheses in owners.items() if len(hypotheses) > 1
        }
        output: list[tuple[str, list[ProposalRecord]]] = []
        for hypothesis, records in generated:
            filtered = []
            for record in records:
                if (
                    record.status == "SCHEMA_PASS"
                    and record.proposal is not None
                    and record.proposal.problem_id in repeated
                ):
                    filtered.append(
                        replace(
                            record,
                            status="CROSS_HYPOTHESIS_DUPLICATE",
                            error=(
                                "same problem was emitted under multiple dependency "
                                "hypotheses; every copy receives zero credit"
                            ),
                        )
                    )
                else:
                    filtered.append(record)
            output.append((hypothesis, filtered))
        return output

    async def evaluate_generated(
        self,
        program: GeneratorProgram,
        hypothesis: str,
        records: Sequence[ProposalRecord],
    ) -> dict[str, Any]:
        verifier_calls_before = self.verifier_backend.request_count
        ledger_before = self.gold_store.snapshot(self.config.run_id)
        tasks = [
            asyncio.create_task(self._evaluate_record(record, hypothesis))
            for record in records
        ]
        results: list[CandidateResult] = []
        for task in tasks:
            try:
                results.append(await task)
            except (
                ProviderFatal,
                ProviderTransportFailure,
                BudgetExceeded,
                AlreadyClaimed,
                TimeoutError,
                V3EvaluationIncomplete,
            ) as exc:
                for pending in tasks:
                    if not pending.done():
                        pending.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise V3EvaluationIncomplete(
                    f"infrastructure failure; resume without assigning fitness: "
                    f"{type(exc).__name__}:{exc}"
                ) from exc
        metrics = reliability_score(results, program.output.attempted_candidates)
        failures = Counter(result.terminal_status for result in results)
        ledger_after = self.gold_store.snapshot(self.config.run_id)
        ledger_delta = {
            key: ledger_after.get(key, 0) - ledger_before.get(key, 0)
            for key in sorted(set(ledger_before) | set(ledger_after))
            if ledger_after.get(key, 0) - ledger_before.get(key, 0)
        }
        metrics.update(
            {
                "score_phase": "RELIABILITY",
                "evaluation_status": "COMPLETE",
                "attempted_slots": float(program.output.attempted_candidates),
                "failure_counts": dict(sorted(failures.items())),
                "kbu_status": "NOT_RUN",
                "gradient_status": "NOT_RUN",
                "formal_claims_allowed": False,
                "gold_evidence_level": "TWO_BLIND_SAME_MODEL",
                "structure_review_protocol": TRAJECTORY_PROTOCOL_VERSION,
                "necessity_evidence_level": NECESSITY_EVIDENCE_LEVEL,
                "editor_api_calls": float(
                    sum(not record.cache_hit for record in records)
                ),
                "verifier_api_calls": float(
                    self.verifier_backend.request_count - verifier_calls_before
                ),
                "gold_http_ledger": ledger_delta,
                "gold_http_ledger_cumulative": ledger_after,
            }
        )
        payload = {
            "schema_version": 3,
            "protocol_version": V3_PROTOCOL_VERSION,
            "lineage_id": self.context.lineage_id,
            "hypothesis": hypothesis,
            "program": program.model_dump(mode="json"),
            "metrics": metrics,
            "proposals": [_proposal_record_json(row) for row in records],
            "results": [_candidate_result_json(row, hypothesis) for row in results],
        }
        destination = self.output_dir / f"{hypothesis}.program_result.json"
        _atomic_write_json(destination, payload)
        return payload

    async def _generate_fixed_slots(
        self,
        program: GeneratorProgram,
        hypothesis: str,
    ) -> list[ProposalRecord]:
        tasks = []
        for index in range(program.output.attempted_candidates):
            bundle = self._bundles[index % len(self._bundles)]
            slot_id = f"{hypothesis}:bundle{index % len(self._bundles):02d}:slot{index:02d}"
            tasks.append(
                asyncio.create_task(
                    self._generate_one(program, hypothesis, bundle, slot_id, index)
                )
            )
        return list(await asyncio.gather(*tasks))

    async def _generate_one(
        self,
        program: GeneratorProgram,
        hypothesis: str,
        bundle: AnchorBundle,
        slot_id: str,
        slot_index: int,
    ) -> ProposalRecord:
        effective_program=program
        if self.config.anchored_pool is not None:
            from .v3_gold.r62_anchored import parent_for_slot
            from .v3_gold.r62_pair_feedback import effective_slot_program
            effective_program=effective_slot_program(program,parent_for_slot(self.config.anchored_pool,slot_index))
        prompt = _proposal_prompt(
            effective_program,
            self.context,
            bundle,
            self._anchor_records,
            _program_hypothesis(effective_program),
            slot_index,
        )
        if self.config.anchored_pool is not None:
            from .v3_gold.r62_anchored import anchored_prompt, parent_for_slot
            prompt = anchored_prompt(prompt, parent_for_slot(self.config.anchored_pool, slot_index),
                                     self.config.anchored_variant)
        prompt_hash = stable_hash(
            {
                "version": EDITOR_PROMPT_VERSION,
                "model": self.config.editor_endpoint.model,
                "max_tokens": self.config.editor_endpoint.max_tokens,
                "slot_id": slot_id,
                "prompt": prompt,
            }
        )
        cache_path = self.output_dir / "proposal_cache" / f"{prompt_hash}.json"
        if cache_path.exists():
            row = json.loads(cache_path.read_text(encoding="utf-8"))
            proposal = (
                Proposal.model_validate(row["proposal"], strict=True)
                if row.get("proposal") is not None
                else None
            )
            return ProposalRecord(
                slot_id=slot_id,
                status=str(row["status"]),
                proposal=proposal,
                raw_content=str(row.get("raw_content", "")),
                error=row.get("error"),
                bundle_id=bundle.bundle_id,
                prompt_hash=prompt_hash,
                cache_hit=True,
            )
        raw = ""
        try:
            raw = await self.editor.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "Generate one new mathematics problem under the fixed "
                            "V3 proposal schema. Return JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                seed=int(prompt_hash[:8], 16),
            )
            proposal = parse_strict_json(raw, Proposal)
            assert isinstance(proposal, Proposal)
            record = ProposalRecord(
                slot_id,
                "SCHEMA_PASS",
                proposal,
                raw,
                bundle_id=bundle.bundle_id,
                prompt_hash=prompt_hash,
            )
        except V3EvaluationIncomplete:
            raise
        except (V3ProtocolFailure, ValidationError, ValueError, TypeError) as exc:
            record = ProposalRecord(
                slot_id,
                "SCHEMA_REJECT",
                None,
                raw,
                f"{type(exc).__name__}:{exc}"[:1000],
                bundle.bundle_id,
                prompt_hash,
            )
        _atomic_write_json(cache_path, _proposal_record_json(record))
        return record

    def _apply_local_filters(
        self,
        records: Sequence[ProposalRecord],
    ) -> list[ProposalRecord]:
        anchor_texts = [
            record.source_problem.problem for record in self._anchor_records.values()
        ]
        seen: set[str] = set()
        output = []
        for record in records:
            proposal = record.proposal
            if proposal is None:
                output.append(record)
                continue
            normalized = " ".join(proposal.problem.casefold().split())
            if proposal.problem_id in seen:
                output.append(
                    replace(
                        record,
                        status="DUPLICATE_PROBLEM",
                        error="duplicate problem within fixed program slots",
                    )
                )
                continue
            seen.add(proposal.problem_id)
            if any(
                SequenceMatcher(
                    None,
                    normalized,
                    " ".join(anchor.casefold().split()),
                ).ratio()
                >= self.config.near_duplicate_threshold
                for anchor in anchor_texts
            ):
                output.append(
                    replace(
                        record,
                        status="NEAR_DUPLICATE_ANCHOR",
                        error="near duplicate of a frozen anchor",
                    )
                )
            else:
                output.append(record)
        return output

    async def _evaluate_record(
        self,
        record: ProposalRecord,
        hypothesis: str,
    ) -> CandidateResult:
        if record.proposal is None:
            return CandidateResult(
                record.slot_id,
                "",
                record.status,
                False,
                False,
                False,
                False,
            )
        if record.status != "SCHEMA_PASS":
            return CandidateResult(
                record.slot_id,
                record.proposal.proposal_id,
                record.status,
                True,
                False,
                False,
                False,
            )
        proposal = record.proposal
        lineage = {
            "lineage_id": self.context.lineage_id,
            "skill_a": self.context.weakness_ids[0],
            "skill_b": self.context.weakness_ids[1],
            "weakness_description": self.context.weakness_description,
            "dependency_hypothesis": hypothesis,
            "formal_claims_allowed": False,
        }
        try:
            precheck = await self.verifier.precheck(proposal, lineage)
        except V3EvaluationIncomplete:
            raise
        except (V3ProtocolFailure, ValidationError, ValueError, TypeError) as exc:
            return CandidateResult(
                record.slot_id,
                proposal.proposal_id,
                f"PRECHECK_PROTOCOL_REJECT:{type(exc).__name__}",
                True,
                False,
                False,
                False,
            )
        if precheck.status == "REJECT":
            return CandidateResult(
                record.slot_id,
                proposal.proposal_id,
                "PRECHECK_REJECT",
                True,
                False,
                False,
                False,
                precheck=precheck,
            )
        try:
            a_raw, b_raw = await self.gold.solve_pair(
                proposal.problem,
                proposal.answer_type,
            )
            pair = establish_consensus(a_raw, b_raw, proposal.answer_type)
        except ProviderResponseMalformed as exc:
            return CandidateResult(
                record.slot_id,
                proposal.proposal_id,
                f"GOLD_HTTP_PROTOCOL_REJECT:{type(exc).__name__}",
                True,
                True,
                False,
                False,
                precheck=precheck,
            )
        if pair.status != "CONSENSUS_PASS":
            return CandidateResult(
                record.slot_id,
                proposal.proposal_id,
                pair.status,
                True,
                True,
                False,
                False,
                pair=pair,
                precheck=precheck,
            )
        try:
            review = await self.verifier.review(proposal, pair, lineage)
            decision = structural_decision(review, proposal.certificate.dependency)
        except V3EvaluationIncomplete:
            raise
        except (V3ProtocolFailure, ValidationError, ValueError, TypeError) as exc:
            return CandidateResult(
                record.slot_id,
                proposal.proposal_id,
                f"POSTCHECK_PROTOCOL_REJECT:{type(exc).__name__}",
                True,
                True,
                True,
                False,
                pair=pair,
                precheck=precheck,
            )
        return CandidateResult(
            record.slot_id,
            proposal.proposal_id,
            decision,
            True,
            True,
            True,
            decision == "STRUCTURE_PASS",
            pair=pair,
            precheck=precheck,
            review=review,
        )


def _program_hypothesis(program: GeneratorProgram) -> str:
    hypotheses = [
        constructor.mode
        for constructor in program.synthesis.constructors
        if constructor.type.value == "COMPOSE"
        and constructor.mode in {"A_TO_B", "B_TO_A", "JOINT"}
    ]
    if len(hypotheses) != 1:
        raise ValueError(
            "V3 reliability program must contain exactly one explicit COMPOSE "
            "hypothesis: A_TO_B, B_TO_A, or JOINT"
        )
    return hypotheses[0]


def _proposal_prompt(
    program: GeneratorProgram,
    context: LineageContext,
    bundle: AnchorBundle,
    records: Mapping[str, AnchorRecord],
    hypothesis: str,
    slot_index: int,
) -> str:
    diversity_lenses = (
        "conditional sample-space partition",
        "stopping rule with a finite state description",
        "arrangement under a nonlocal restriction",
        "occupancy or allocation with distinguishability made explicit",
        "selection without replacement and a structural constraint",
        "symmetry classes followed by exact weighting",
        "complement event whose count needs a recurrence",
        "random construction with an order-sensitive outcome",
        "digit or word formation under adjacency restrictions",
        "graph or path choice with a finite combinatorial state space",
        "parameterized family followed by an exact event probability",
        "inclusion-exclusion feeding a probability calculation",
        "case partition with unequal case multiplicities",
        "random permutation with a positional constraint",
        "subset selection with an intersection-size condition",
        "two-stage experiment whose second distribution depends on the first count",
    )
    diversity_lens = diversity_lenses[slot_index % len(diversity_lenses)]
    anchors = []
    for label, identifiers in (
        ("SKILL A", bundle.skill_a_anchor_ids),
        ("SKILL B", bundle.skill_b_anchor_ids),
    ):
        anchors.append(label + " ATOMIC CONCEPT EXAMPLES")
        for index, identifier in enumerate(identifiers, 1):
            source = records[identifier].source_problem
            anchors.append(
                f"[{label[-1]}{index}] Problem: {source.problem}\n"
                f"Verified solution: {source.solution}\n"
                f"Verified answer: {source.gold_answer}"
            )
    certificate_rule = (
        "For A_TO_B or B_TO_A, bridge_quantity must be a non-empty quantity "
        "produced by the first skill and consumed by the second; merge_operation "
        "may be null. For JOINT, merge_operation must be non-empty; "
        "bridge_quantity may be null."
    )
    return f"""Generate one new, self-contained mathematics problem for two target skills.

Target lineage: {context.lineage_id}
Skill A id: {context.weakness_ids[0]}
Skill B id: {context.weakness_ids[1]}
Capability description: {context.weakness_description}
Suggested dependency (not a constraint): {hypothesis}
A_TO_B, B_TO_A and JOINT are all acceptable. Both skills must be substantive; report the actual structure.
{DEPENDENCY_SEMANTICS}
Representation: {program.representation.mode.value}
Reasoning depth: {program.reasoning.depth_band.value}
Constructors: {json.dumps([row.model_dump(mode='json') for row in program.synthesis.constructors])}
Slot index: {slot_index}
Mandatory structural diversity lens for this slot: {diversity_lens}

The anchors below are concept examples only. Never copy, paraphrase, substitute
numbers into, or preserve the concrete task, wording, equations, story, or template
of an anchor. Preserve only the target capabilities, mathematical domain, exact
answer contract, and both target capabilities.

{chr(10).join(anchors)}

Create one coherent task, not two independent exercises. Both skills must be
material parts of one solution path. Define every random mechanism, domain,
objective, and constraint required by the question. Avoid decorative arithmetic,
huge numbers, irrelevant prose, and a second skill used only to verify an answer.
Use the slot's diversity lens as structural guidance while keeping the requested
skills central; any dependency direction is acceptable. Do not fall back to a generic repeated template.

Return only one JSON object matching this exact schema:
{json.dumps(Proposal.model_json_schema(), ensure_ascii=False)}

The only allowed answer_type values in this pilot are INTEGER and RATIONAL.
{certificate_rule}
The certificate is an intended dependency claim, not a correctness proof.
Do not output answer, solution, candidate_answer, candidate_solution, a guessed
final number, program id, slot id, anchor id, or applied_operators.
"""


def _proposal_record_json(record: ProposalRecord) -> dict[str, Any]:
    return {
        "slot_id": record.slot_id,
        "status": record.status,
        "proposal": (
            record.proposal.model_dump(mode="json") if record.proposal else None
        ),
        "raw_content": record.raw_content,
        "error": record.error,
        "bundle_id": record.bundle_id,
        "prompt_hash": record.prompt_hash,
        "cache_hit": record.cache_hit,
    }


def _candidate_result_json(result: CandidateResult, requested: str) -> dict[str, Any]:
    return {
        "slot_id": result.slot_id,
        "proposal_id": result.proposal_id,
        "terminal_status": result.terminal_status,
        "schema_pass": result.schema_pass,
        "api_routed": result.precheck_pass,
        "gold_pass": result.gold_pass,
        "structure_pass": result.structure_pass,
        "gold_status": result.pair.status if result.pair else None,
        "gold_evidence_level": result.pair.evidence_level if result.pair else None,
        "pair": result.pair.model_dump(mode="json") if result.pair else None,
        "precheck": (
            result.precheck.model_dump(mode="json") if result.precheck else None
        ),
        "review": result.review.model_dump(mode="json") if result.review else None,
        "review_failure_codes": derive_review_codes(result.review, requested) if result.review else [],
        "structure_review_protocol": TRAJECTORY_PROTOCOL_VERSION,
        "necessity_evidence_level": NECESSITY_EVIDENCE_LEVEL if result.structure_pass else "NONE",
        "kbu_status": "NOT_RUN",
        "gradient_status": "NOT_RUN",
    }


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def protocol_fingerprint(
    editor: ChatEndpoint,
    verifier: ChatEndpoint,
    gold: SolverConfig,
) -> str:
    return sha256_json(
        {
            "protocol": V3_PROTOCOL_VERSION,
            "editor_prompt": EDITOR_PROMPT_VERSION,
            "chat_backend": CHAT_BACKEND_VERSION,
            "semantic_sources": semantic_source_fingerprint(),
            "editor": asdict(editor) | {"api_key": "<redacted>"},
            "verifier": asdict(verifier) | {"api_key": "<redacted>"},
            "gold": gold.model_dump(mode="json"),
        }
    )
