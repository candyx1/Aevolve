from __future__ import annotations

import importlib
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .regenerate_genome import parse_regenerate_genome, serialize_regenerate_genome
from .regenerate_schema import GeneratorProgram, LineageContext
from .v1_editor import discover_model


@dataclass(frozen=True, slots=True)
class RegenerateOpenEvolveSettings:
    optimizer_api_base: str
    optimizer_model: str
    optimizer_api_key: str
    editor_api_base: str
    editor_model: str
    editor_api_key: str
    verifier_api_base: str
    verifier_model: str
    verifier_api_key: str
    target_api_base: str
    target_model: str
    target_api_key: str
    gradient_api_base: str
    target_max_tokens: int = 6144
    editor_max_tokens: int = 16384
    verifier_max_tokens: int = 16384
    gradient_api_key: str = "dummy"
    iterations: int = 1
    num_islands: int = 1
    random_seed: int = 42
    editor_workers: int = 4
    target_workers: int = 4
    timeout: int = 3000
    kbu_samples: int = 8
    kbu_q_low: float = 0.25
    kbu_q_high: float = 0.75
    min_boundary_count: int = 4
    gradient_subset_size: int = 4
    bootstrap_samples: int = 200
    invalid_patch_retries: int = 2
    editor_attempts_per_source: int = 2
    r6_config: str | None = None
    r6_output: str | None = None
    score_phase: str = "RELIABILITY"


class RegenerateOpenEvolveAdapter:
    def __init__(self, openevolve_root: str | Path) -> None:
        self.root = Path(openevolve_root).expanduser().resolve()
        self.evaluator = Path(__file__).with_name("openevolve_regenerate_evaluator.py")
        if not (self.root / "openevolve" / "api.py").exists():
            raise FileNotFoundError(f"OpenEvolve source missing: {self.root}")

    def resolve_models(
        self, settings: RegenerateOpenEvolveSettings
    ) -> RegenerateOpenEvolveSettings:
        values = dict(settings.__dict__) if hasattr(settings, "__dict__") else {
            field: getattr(settings, field) for field in settings.__dataclass_fields__
        }
        for prefix in ("optimizer", "editor", "verifier", "target"):
            key = f"{prefix}_model"
            if values[key] == "auto":
                values[key] = discover_model(
                    values[f"{prefix}_api_base"], values[f"{prefix}_api_key"], settings.timeout
                )
        return RegenerateOpenEvolveSettings(**values)

    def run_lineage(
        self,
        *,
        context_path: str | Path,
        seeds: Sequence[GeneratorProgram],
        output_dir: str | Path,
        settings: RegenerateOpenEvolveSettings,
    ) -> Mapping[str, Any]:
        context = LineageContext.read(context_path)
        output = Path(output_dir).resolve()
        if settings.r6_config:
            from .v3_gold.behavioral_difficulty import ScorePhase, protocol_identity
            from .v3_gold.contracts import stable_hash
            phase = ScorePhase(settings.score_phase)
            # A phase/config-specific engine database prevents cross-stage comparisons.
            frozen_config = json.loads(Path(settings.r6_config).read_text(encoding="utf-8"))
            identity = protocol_identity(frozen_config)
            identity["structure_policy"] = "BOTH_SKILLS_DIRECTION_FREE_V2"
            if frozen_config.get("trace_version") in {"R6.1", "R6.2"}:
                from .v3_gold.r61_trace import POLICY
                identity["r61_policy"] = POLICY
            if frozen_config.get("trace_version") == "R6.2":
                from .v3_gold import r62_anchored
                identity["parent_pool"] = json.loads(Path(frozen_config["parent_pool_path"]).read_text(encoding="utf-8"))
                identity["r62_source"] = stable_hash(Path(r62_anchored.__file__).read_text(encoding="utf-8"))
            config_hash = stable_hash(identity)
            folder = {"RELIABILITY": "reliability_archive", "DIFFICULTY_POSITIONING": "difficulty_archive", "UTILITY": "utility_archive"}[phase.value]
            output = output / folder / config_hash
        output.mkdir(parents=True, exist_ok=True)
        tracks = []
        for index, seed in enumerate(seeds):
            tracks.append(
                self._run_seed_track(
                    context=context,
                    context_path=Path(context_path),
                    seed=seed,
                    output=output / "seed_tracks" / f"seed_{index:02d}",
                    settings=settings,
                    random_seed=settings.random_seed + index,
                )
            )
        completed = [row for row in tracks if row.get("evaluation_status", "COMPLETE") == "COMPLETE" and row["best_score"] is not None]
        best = max(completed, key=lambda row: row["best_score"], default=None)
        top_k = sorted(completed, key=lambda row: row["best_score"], reverse=True)[:3]
        summary = {
            "lineage_id": context.lineage_id,
            "scientific_lineage_count": 1,
            "seed_track_count": len(tracks),
            "best_score": best["best_score"] if best else None,
            "best_program": best["best_program"] if best else None,
            "top_k_within_lineage": top_k,
            "tracks": tracks,
        }
        (output / "lineage_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    def _run_seed_track(
        self,
        *,
        context: LineageContext,
        context_path: Path,
        seed: GeneratorProgram,
        output: Path,
        settings: RegenerateOpenEvolveSettings,
        random_seed: int,
    ) -> Mapping[str, Any]:
        output.mkdir(parents=True, exist_ok=True)
        started = time.time()
        initial = output / "initial_program.json"
        initial.write_text(serialize_regenerate_genome(seed), encoding="utf-8")
        api, config_module = self._imports()
        config = config_module.Config()
        config.max_iterations = settings.iterations
        config.random_seed = random_seed
        config.language = "json"
        config.file_suffix = ".json"
        config.diff_based_evolution = False
        config.max_code_length = 40000
        config.max_consecutive_iteration_errors = 6
        model = config_module.LLMModelConfig(
            name=settings.optimizer_model,
            api_base=settings.optimizer_api_base,
            api_key=settings.optimizer_api_key or "local",
            temperature=0.6,
            max_tokens=2048,
            timeout=180,
            retries=1,
            random_seed=random_seed,
        )
        config.llm.models = [model]
        config.llm.evaluator_models = [model]
        config.llm.api_base = settings.optimizer_api_base
        config.llm.api_key = settings.optimizer_api_key or "local"
        config.llm.temperature = 0.6
        config.llm.max_tokens = 2048
        config.llm.timeout = 180
        config.prompt.system_message = _optimizer_prompt()
        if settings.r6_config:
            config.prompt.system_message += ("\nCurrent score phase: " + settings.score_phase +
                ". Use the measured behavioral difficulty artifact. NLL is diagnostic only. "
                "In DIFFICULTY_POSITIONING optimize moderate difficulty yield per attempted slot. "
                "Follow coarse feedback; never modify evaluation thresholds or sampling budgets.")
        config.prompt.num_top_programs = 2
        config.prompt.num_diverse_programs = 2
        config.prompt.num_previous_programs = 1
        config.prompt.include_artifacts = True
        config.prompt.max_artifact_bytes = 2500
        config.database.population_size = 16
        config.database.archive_size = 24
        config.database.num_islands = settings.num_islands
        config.database.feature_dimensions = ["mean_kbu", "semantic_novelty"]
        config.database.feature_bins = {"mean_kbu": 8, "semantic_novelty": 8}
        if settings.r6_config:
            config.database.feature_dimensions = ["combined_score"]
            config.database.feature_bins = {"combined_score": 8}
        config.database.migration_interval = max(2, settings.iterations // 2)
        config.evaluator.timeout = 3000
        config.evaluator.max_retries = 0
        config.evaluator.parallel_evaluations = 1
        config.evaluator.cascade_evaluation = False
        config.evolution_trace.enabled = True
        config.evolution_trace.format = "jsonl"
        config.evolution_trace.include_code = True
        environment = {
            "AEVOLVE_PROGRAM_SCHEMA": "REGENERATE_ONLY_V1",
            "AEVOLVE_LINEAGE_CONTEXT": str(context_path.resolve()),
            "AEVOLVE_EDITOR_API_BASE": settings.editor_api_base,
            "AEVOLVE_EDITOR_MODEL": settings.editor_model,
            "AEVOLVE_EDITOR_API_KEY": settings.editor_api_key,
            "AEVOLVE_VERIFIER_API_BASE": settings.verifier_api_base,
            "AEVOLVE_VERIFIER_MODEL": settings.verifier_model,
            "AEVOLVE_VERIFIER_API_KEY": settings.verifier_api_key,
            "AEVOLVE_TARGET_API_BASE": settings.target_api_base,
            "AEVOLVE_TARGET_MODEL": settings.target_model,
            "AEVOLVE_TARGET_API_KEY": settings.target_api_key,
            "AEVOLVE_TARGET_MAX_TOKENS": str(settings.target_max_tokens),
            "AEVOLVE_EDITOR_MAX_TOKENS": str(settings.editor_max_tokens),
            "AEVOLVE_VERIFIER_MAX_TOKENS": str(settings.verifier_max_tokens),
            "AEVOLVE_GRADIENT_API_BASE": settings.gradient_api_base,
            "AEVOLVE_GRADIENT_API_KEY": settings.gradient_api_key,
            "AEVOLVE_EDITOR_TIMEOUT": str(settings.timeout),
            "AEVOLVE_PROTOCOL_ATTEMPTS": "2",
            "AEVOLVE_EDITOR_WORKERS": str(settings.editor_workers),
            "AEVOLVE_EDITOR_ATTEMPTS_PER_SOURCE": str(
                settings.editor_attempts_per_source
            ),
            "AEVOLVE_TARGET_WORKERS": str(settings.target_workers),
            "AEVOLVE_KBU_SAMPLES": str(settings.kbu_samples),
            "AEVOLVE_KBU_Q_LOW": str(settings.kbu_q_low),
            "AEVOLVE_KBU_Q_HIGH": str(settings.kbu_q_high),
            "AEVOLVE_MIN_BOUNDARY_COUNT": str(settings.min_boundary_count),
            "AEVOLVE_GRADIENT_SUBSET": str(settings.gradient_subset_size),
            "AEVOLVE_BOOTSTRAP_SAMPLES": str(settings.bootstrap_samples),
            "AEVOLVE_SELECTOR_SEED": str(random_seed),
            "AEVOLVE_EDITOR_TRACE_DIR": str(output / "traces"),
            "AEVOLVE_OPTIMIZER_RESPONSE_DIR": str(output / "optimizer_responses"),
            "AEVOLVE_TYPED_PATCH_MODE": "1",
            "AEVOLVE_REQUIRE_ACTUAL_PARENT": "1",
            "AEVOLVE_REJECT_DUPLICATE_CODE": "1",
            "AEVOLVE_DUPLICATE_RETRIES": "0",
            # Invalid/malformed optimizer output gets its own schema-correction
            # retries.  Duplicate retries remain disabled and cannot mask a
            # malformed first proposal.
            "AEVOLVE_INVALID_PATCH_RETRIES": str(settings.invalid_patch_retries),
        }
        if settings.r6_config:
            environment.update({"AEVOLVE_R6_CONFIG": str(Path(settings.r6_config).resolve()),
                                "AEVOLVE_R6_PHASE": settings.score_phase,
                                "AEVOLVE_R6_OUTPUT": settings.r6_output or str(output / "r6_evaluations")})
            if json.loads(Path(settings.r6_config).read_text(encoding="utf-8")).get("trace_version") in {"R6.1", "R6.2"}:
                environment.update({"AEVOLVE_R61_OPTIMIZER_CONFIG":str(Path(settings.r6_config).resolve()),
                                    "AEVOLVE_INVALID_PATCH_RETRIES":"0"})
        with _temporary_environment(environment):
            try:
                result = api.run_evolution(
                    initial_program=initial, evaluator=self.evaluator, config=config,
                    iterations=settings.iterations, output_dir=str(output / "engine"), cleanup=False)
            except Exception as exc:
                if not settings.r6_config: raise
                row = {"evaluation_status":"INFRA_FAILED","best_score":None,"best_program":None,"metrics":{},
                       "seed_program_hash":seed.fingerprint,"output_dir":str(output),"reason":str(exc)[:1500]}
                (output/"result.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf-8")
                return row
        best = parse_regenerate_genome(result.best_code).program
        row = {
            "seed_program_hash": seed.fingerprint,
            "best_score": float(result.best_score),
            "best_program": best.model_dump(mode="json"),
            "metrics": dict(result.metrics),
            "output_dir": str(output),
            "evaluation_status": "COMPLETE",
        }
        if settings.r6_config and ("error" in result.metrics or result.metrics.get("runtime_ok") == 0):
            row.update({"evaluation_status":"INFRA_FAILED", "best_score":None, "best_program":None,
                        "raw_error_metrics":dict(result.metrics), "metrics":{}})
        if settings.r6_config and settings.iterations > 0 and row["evaluation_status"] == "COMPLETE":
            trace_path = output / "engine" / "evolution_trace.jsonl"
            if not trace_path.exists() or not trace_path.read_text(encoding="utf-8").strip():
                row.update({"evaluation_status":"MUTATION_FAILED", "best_score":None, "best_program":None,
                            "metrics":{}, "reason":"No successfully evaluated child in evolution trace"})
                for log in (output/"optimizer_responses/failures").glob("*.json"):
                    failure = json.loads(log.read_text(encoding="utf-8"))
                    if failure["time"] >= started and failure["evaluation_status"] == "INFRA_FAILED":
                        row.update({"evaluation_status":"INFRA_FAILED","reason":failure["reason"]})
        (output / "result.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return row

    def _imports(self) -> tuple[Any, Any]:
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        return importlib.import_module("openevolve.api"), importlib.import_module(
            "openevolve.config"
        )


def _optimizer_prompt() -> str:
    return """You optimize a strict REGENERATE-only GeneratorProgram. The target weakness is
external and immutable. Propose exactly one top-level block mutation and return JSON only:
{"block":"anchor|synthesis|representation|reasoning|novelty|answer_space",
 "old_value":<exact current block>,"new_value":<complete replacement block>,
 "reason":"short fitness-grounded reason"}

Hard rules: change one block only; synthesis has 1-2 unique constructors from BRIDGE, COMPOSE,
INVERT, REFRAME; low/medium/high bands move only one adjacent step; never emit TARGET, evaluator,
threshold, output budget, executable code, imports, identity fields, or a complete program.
Use attempted-denominator boundary yield and gradient alignment feedback. Increase structurally
necessary target-skill use and novelty without merely maximizing difficulty. JSON only."""


@contextmanager
def _temporary_environment(values: Mapping[str, str]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
