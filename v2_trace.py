from __future__ import annotations

import copy
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .v1_genome import parse_v1_genome
from .v1_schema import WeaknessEditProgram, v1_fingerprint


@dataclass(frozen=True, slots=True)
class ParentContext:
    """Immutable snapshot of the parent selected for one OpenEvolve mutation."""

    event_id: str
    openevolve_program_id: str
    program_id: str
    phenotype_fingerprint: str
    lineage_id: str
    iteration: int
    program_snapshot: Mapping[str, Any]
    trace_id: str | None
    trace_summary: Mapping[str, Any] | None
    fitness: Mapping[str, Any]
    descriptors: Mapping[str, Any]
    recent_history: tuple[Mapping[str, Any], ...]
    visited_neighbors: tuple[Mapping[str, Any], ...]

    def feedback(self) -> dict[str, Any]:
        return {
            "parent": {
                "program_id": self.program_id,
                "openevolve_program_id": self.openevolve_program_id,
                "phenotype_fingerprint": self.phenotype_fingerprint,
                "trace_id": self.trace_id,
                "trace_available": self.trace_id is not None,
            },
            "parent_result": dict(self.trace_summary or _metric_fallback(self.fitness)),
            "recent_history": [dict(row) for row in self.recent_history],
            "visited_neighbors": [dict(row) for row in self.visited_neighbors],
        }


class TraceStore:
    """Small append-only event store plus rebuildable JSON indexes.

    A store belongs to one lineage, so normal V1 execution has a single writer.
    Raw traces and events are persisted before the archive is updated.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.raw_dir = self.root / "raw"
        self.programs_dir = self.root.parent / "programs"
        self.optimizer_prompt_dir = self.root.parent / "optimizer" / "prompts"
        self.optimizer_response_dir = self.root.parent / "optimizer" / "responses"
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.programs_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer_prompt_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer_response_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.root / "events.jsonl"
        self.program_index_path = self.root / "program_index.json"
        self.phenotype_index_path = self.root / "phenotype_index.json"

    @classmethod
    def from_environment(cls) -> "TraceStore | None":
        value = os.environ.get("AEVOLVE_PARENT_TRACE_DIR", "").strip()
        return cls(value) if value else None

    def append_event(self, event: Mapping[str, Any]) -> None:
        row = {"timestamp": time.time(), **copy.deepcopy(dict(event))}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    def save_evaluation(
        self,
        program: WeaknessEditProgram,
        raw_trace: Mapping[str, Any],
        metrics: Mapping[str, Any],
        *,
        stage: int,
    ) -> str:
        trace_id = "trace_" + uuid.uuid4().hex
        fingerprint = v1_fingerprint(program)
        parent_fingerprint = os.environ.get("AEVOLVE_PARENT_FINGERPRINT") or None
        parent_trace_id = os.environ.get("AEVOLVE_PARENT_TRACE_ID") or None
        mutation = _environment_json("AEVOLVE_MUTATION_JSON")
        payload = copy.deepcopy(dict(raw_trace))
        payload["identity"] = {
            "trace_id": trace_id,
            "program_id": program.program_id,
            "phenotype_fingerprint": fingerprint,
            "parent_program_id": program.parent_program_id,
            "parent_fingerprint": parent_fingerprint,
            "parent_trace_id": parent_trace_id,
            "parent_event_id": os.environ.get("AEVOLVE_PARENT_EVENT_ID") or None,
            "stage": stage,
        }
        payload["mutation"] = mutation
        self._atomic_json(self.raw_dir / f"{trace_id}.json", payload)

        programs = self._read_index(self.program_index_path)
        programs[program.program_id] = {
            "program_id": program.program_id,
            "parent_program_id": program.parent_program_id,
            "phenotype_fingerprint": fingerprint,
            "version": program.version,
            "origin": program.origin,
            "parent_trace_id": parent_trace_id,
            "latest_trace_id": trace_id,
            "evaluation_trace_ids": [
                *programs.get(program.program_id, {}).get("evaluation_trace_ids", []),
                trace_id,
            ],
        }
        self._atomic_json(self.program_index_path, programs)
        self._atomic_json(self.programs_dir / f"{program.program_id}.json", program.to_dict())

        phenotypes = self._read_index(self.phenotype_index_path)
        previous = phenotypes.get(fingerprint, {})
        trace_ids = [*previous.get("evaluation_trace_ids", []), trace_id]
        old_n = int(previous.get("aggregate_metrics", {}).get("n_eval", 0))
        old_mean = float(previous.get("aggregate_metrics", {}).get("mean_score", 0.0))
        score = float(metrics.get("combined_score", 0.0))
        phenotypes[fingerprint] = {
            "phenotype_fingerprint": fingerprint,
            "canonical_program": _semantic_program(program),
            "first_seen_program_id": previous.get("first_seen_program_id", program.program_id),
            "evaluation_trace_ids": trace_ids,
            "aggregate_metrics": {
                "mean_score": (old_mean * old_n + score) / (old_n + 1),
                "n_eval": old_n + 1,
            },
        }
        self._atomic_json(self.phenotype_index_path, phenotypes)
        return trace_id

    def save_optimizer_prompt(
        self, event_id: str, attempt: int, prompt: Mapping[str, Any]
    ) -> None:
        self._atomic_json(
            self.optimizer_prompt_dir / f"{event_id}.attempt{attempt}.json",
            copy.deepcopy(dict(prompt)),
        )

    def save_optimizer_response(self, event_id: str, attempt: int, response: str) -> None:
        path = self.optimizer_response_dir / f"{event_id}.attempt{attempt}.txt"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(response, encoding="utf-8")
        os.replace(temporary, path)

    def get_latest_trace_for_program(self, program_id: str) -> dict[str, Any] | None:
        record = self._read_index(self.program_index_path).get(program_id)
        if not record or not record.get("latest_trace_id"):
            return None
        path = self.raw_dir / f"{record['latest_trace_id']}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def phenotype_exists(self, fingerprint: str) -> bool:
        return fingerprint in self._read_index(self.phenotype_index_path)

    def get_lineage_history(self, program_id: str, limit: int = 4) -> tuple[dict[str, Any], ...]:
        programs = self._read_index(self.program_index_path)
        events = self._events()
        output: list[dict[str, Any]] = []
        current = program_id
        while current and len(output) < limit:
            event = next(
                (
                    row
                    for row in reversed(events)
                    if row.get("type") == "CHILD_EVALUATED"
                    and row.get("child", {}).get("program_id") == current
                ),
                None,
            )
            if event:
                output.append(
                    {
                        "mutation": event.get("mutation"),
                        "score_before": event.get("parent", {}).get("combined_score"),
                        "score_after": event.get("evaluation", {}).get("combined_score"),
                        "delta": event.get("evaluation", {}).get("score_delta"),
                    }
                )
            current = programs.get(current, {}).get("parent_program_id")
        return tuple(output)

    def get_visited_neighbors(self, program_id: str) -> tuple[dict[str, Any], ...]:
        rows = []
        for event in self._events():
            if event.get("type") not in {"CHILD_COMPILED", "MUTATION_REJECTED"}:
                continue
            if event.get("parent", {}).get("program_id") != program_id:
                continue
            rows.append(
                {
                    "mutation": event.get("mutation"),
                    "phenotype_fingerprint": event.get("child", {}).get(
                        "phenotype_fingerprint"
                    ),
                    "status": event.get("type"),
                    "reason": event.get("reason"),
                }
            )
        return tuple(rows[-24:])

    def _events(self) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        output = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                output.append(json.loads(line))
        return output

    @staticmethod
    def _read_index(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)


def build_parent_context(
    *,
    openevolve_program_id: str,
    parent_code: str,
    metrics: Mapping[str, Any],
    descriptors: Mapping[str, Any],
    lineage_id: str,
    iteration: int,
    trace_store: TraceStore,
) -> ParentContext:
    program = parse_v1_genome(parent_code).program
    raw = trace_store.get_latest_trace_for_program(program.program_id)
    return ParentContext(
        event_id="evt_" + uuid.uuid4().hex,
        openevolve_program_id=openevolve_program_id,
        program_id=program.program_id,
        phenotype_fingerprint=v1_fingerprint(program),
        lineage_id=lineage_id,
        iteration=iteration,
        program_snapshot=copy.deepcopy(program.to_dict()),
        trace_id=(raw or {}).get("identity", {}).get("trace_id"),
        trace_summary=compress_trace(raw) if raw else None,
        fitness=copy.deepcopy(dict(metrics)),
        descriptors=copy.deepcopy(dict(descriptors)),
        recent_history=trace_store.get_lineage_history(program.program_id),
        visited_neighbors=trace_store.get_visited_neighbors(program.program_id),
    )


def compress_trace(trace: Mapping[str, Any] | None) -> dict[str, Any]:
    if not trace:
        return {"trace_available": False}
    traces = list(trace.get("traces", []))
    attempts = [attempt for row in traces for attempt in row.get("attempts", [])]
    accepted = [row for row in traces if (row.get("verification") or {}).get("legal")]
    failures: dict[str, int] = {}
    representatives: dict[str, dict[str, Any]] = {}
    for attempt in attempts:
        category = _failure_category(attempt)
        if not category:
            continue
        failures[category] = failures.get(category, 0) + 1
        representatives.setdefault(
            category,
            {
                "source_id": _source_id(attempt.get("request_id", "")),
                "reason": str((attempt.get("verification") or {}).get("reason") or attempt.get("error") or "")[:240],
            },
        )
    positive = None
    if accepted:
        positive = {
            "source_id": accepted[0].get("source_index_id"),
            "note": "verifier accepted the independently generated edit",
        }
    metrics = trace.get("metrics", {})
    behavior = list(trace.get("behavior", {}).get("samples", []))
    effects = [row for row in behavior if row.get("valid") and row.get("target_hardening")]
    no_effects = [
        row for row in behavior if row.get("valid") and not row.get("target_effect")
    ]
    return {
        "trace_available": True,
        "combined_score": metrics.get("combined_score"),
        "legal_samples": len(accepted),
        "required_legal_samples": int(
            metrics.get("required_legal_sample_count", len(accepted))
        ),
        "candidate_sources_evaluated": len(traces),
        "generation_attempts": len(attempts),
        "target_hardening_success": len(effects),
        "valid_but_no_effect": len(no_effects),
        "failure_summary": failures,
        "representative_examples": {
            "positive": (
                {
                    "source_id": effects[0].get("source_id"),
                    "note": "legal edit changed the frozen target answer from correct to incorrect",
                }
                if effects
                else positive
            ),
            "no_effect": (
                {
                    "source_id": no_effects[0].get("source_id"),
                    "note": "legal edit did not make the frozen target model less accurate",
                }
                if no_effects
                else None
            ),
            "failures": representatives,
        },
    }


def parent_selected_event(context: ParentContext) -> dict[str, Any]:
    return {
        "type": "PARENT_SELECTED",
        "event_id": context.event_id,
        "iteration": context.iteration,
        "lineage_id": context.lineage_id,
        "parent_program_id": context.program_id,
        "parent_openevolve_id": context.openevolve_program_id,
        "parent_fingerprint": context.phenotype_fingerprint,
        "parent_trace_id": context.trace_id,
        "program_snapshot": copy.deepcopy(dict(context.program_snapshot)),
    }


def _failure_category(attempt: Mapping[str, Any]) -> str | None:
    if attempt.get("error"):
        return "editor_or_protocol_error"
    verdict = attempt.get("verification") or {}
    if verdict.get("legal"):
        return None
    reason = str(verdict.get("reason", "")).casefold()
    if not verdict.get("problem_well_posed", True):
        return "ill_posed"
    if not verdict.get("solution_supports_answer", True):
        return "math_invalid" if "math" in reason or "calculation" in reason else "answer_changed"
    if not verdict.get("operator_realized", True):
        return "operator_not_realized"
    if not verdict.get("constraints_preserved", True):
        return "constraints_not_preserved"
    return "verifier_rejected"


def _source_id(request_id: str) -> str | None:
    parts = request_id.split(":")
    return parts[-2] if len(parts) >= 2 else None


def _semantic_program(program: WeaknessEditProgram) -> dict[str, Any]:
    row = program.to_dict()
    for key in ("program_id", "parent_program_id", "version", "origin"):
        row.pop(key, None)
    return row


def _metric_fallback(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "trace_available": False,
        "combined_score": metrics.get("combined_score"),
        "metrics": {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        },
    }


def _environment_json(name: str) -> Any:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {"raw": value[:1000]}
