from __future__ import annotations

import importlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .v1_editor import discover_model
from .v1_genome import V1Genome, parse_v1_genome, serialize_v1_genome
from .v1_schema import WeaknessEditProgram


@dataclass(frozen=True, slots=True)
class V1OpenEvolveSettings:
    optimizer_api_base: str = "http://localhost:8001/v1"
    optimizer_model: str = "auto"
    optimizer_api_key: str = "dummy"
    editor_api_base: str = "http://localhost:8002/v1"
    editor_model: str = "auto"
    editor_api_key: str = "dummy"
    verifier_api_base: str = "http://localhost:8003/v1"
    verifier_model: str = "auto"
    verifier_api_key: str = "dummy"
    target_api_base: str = "http://localhost:8004/v1"
    target_model: str = "auto"
    target_api_key: str = "dummy"
    gradient_api_base: str = "http://localhost:8004/v1"
    gradient_api_key: str = "dummy"
    iterations: int = 20
    num_islands: int = 4
    random_seed: int = 42
    optimizer_temperature: float = 0.65
    optimizer_max_tokens: int = 2048
    timeout: int = 180
    editor_workers: int = 4
    stage2_sample_limit: int = 16
    stage3_sample_limit: int = 16
    verifier_max_attempts: int = 4
    duplicate_retries: int = 2
    eval_pool_path: str | None = None
    kbu_samples: int = 4
    kbu_q_low: float = 0.25
    kbu_q_high: float = 0.75
    min_boundary_coverage: float = 0.50
    gradient_subset_size: int = 6
    score_mode: str = "geometric"


@dataclass(frozen=True, slots=True)
class V1LineageResult:
    seed_id: str
    best_genome: V1Genome
    best_score: float
    metrics: Mapping[str, Any]
    output_dir: Path


@dataclass(frozen=True, slots=True)
class V1PopulationResult:
    lineages: tuple[V1LineageResult, ...]

    @property
    def best(self) -> V1LineageResult | None:
        return max(self.lineages, key=lambda row: row.best_score, default=None)


class V1OpenEvolveAdapter:
    """Run primitive weakness-edit programs through an OpenEvolve checkout."""

    def __init__(self, openevolve_root: str | Path) -> None:
        self.openevolve_root = Path(openevolve_root).expanduser().resolve()
        self.evaluator_path = Path(__file__).resolve().with_name(
            "openevolve_v1_evaluator.py"
        )
        if not (self.openevolve_root / "openevolve" / "api.py").exists():
            raise FileNotFoundError(f"OpenEvolve source missing: {self.openevolve_root}")

    def resolve_models(self, settings: V1OpenEvolveSettings) -> V1OpenEvolveSettings:
        values = asdict(settings)
        for prefix in ("optimizer", "editor", "verifier", "target"):
            model_key = f"{prefix}_model"
            if values[model_key] == "auto":
                values[model_key] = discover_model(
                    values[f"{prefix}_api_base"],
                    values[f"{prefix}_api_key"],
                    settings.timeout,
                )
        return V1OpenEvolveSettings(**values)

    def build_config(
        self,
        settings: V1OpenEvolveSettings,
        weakness_ids: Iterable[str],
    ) -> Any:
        if settings.optimizer_model == "auto":
            raise ValueError("resolve optimizer model before building OpenEvolve config")
        # The OpenAI SDK requires a non-empty key even for an unauthenticated
        # localhost OpenAI-compatible server. vLLM ignores this placeholder when
        # it was launched without --api-key.
        optimizer_client_key = settings.optimizer_api_key or "local-vllm"
        api, config_module = self._imports()
        del api
        config = config_module.Config()
        config.max_iterations = settings.iterations
        config.random_seed = settings.random_seed
        config.language = "json"
        config.file_suffix = ".json"
        config.diff_based_evolution = False
        config.max_code_length = 40000
        config.max_consecutive_iteration_errors = 8
        model = config_module.LLMModelConfig(
            name=settings.optimizer_model,
            api_base=settings.optimizer_api_base,
            api_key=optimizer_client_key,
            temperature=settings.optimizer_temperature,
            max_tokens=settings.optimizer_max_tokens,
            timeout=settings.timeout,
            retries=1,
            random_seed=settings.random_seed,
        )
        config.llm.models = [model]
        config.llm.evaluator_models = [model]
        config.llm.api_base = settings.optimizer_api_base
        config.llm.api_key = optimizer_client_key
        config.llm.temperature = settings.optimizer_temperature
        config.llm.max_tokens = settings.optimizer_max_tokens
        config.llm.timeout = settings.timeout
        config.prompt.system_message = _optimizer_prompt(tuple(sorted(set(weakness_ids))))
        config.prompt.num_top_programs = 1
        config.prompt.num_diverse_programs = 2
        config.prompt.num_previous_programs = 1
        config.prompt.include_artifacts = True
        config.prompt.max_artifact_bytes = 3000
        config.database.population_size = max(24, settings.iterations * 2)
        config.database.archive_size = max(24, settings.iterations * 2)
        config.database.num_islands = max(1, settings.num_islands)
        config.database.elite_selection_ratio = 0.20
        config.database.exploitation_ratio = 0.65
        config.database.similarity_threshold = 0.98
        config.database.random_seed = settings.random_seed
        config.database.feature_dimensions = [
            "weakness_scope",
            "operator_depth",
            "intervention_strength",
        ]
        config.database.feature_bins = {
            "weakness_scope": 2,
            "operator_depth": 2,
            "intervention_strength": 6,
        }
        config.database.migration_interval = max(3, settings.iterations // 3)
        config.database.migration_rate = 0.15
        # A full V1 evaluation fans out into editor, verifier, and target-model
        # requests.  Real runs regularly take 7--12 minutes, so the previous
        # 4 * 180 = 720 second ceiling discarded otherwise healthy candidates.
        config.evaluator.timeout = 1000
        config.evaluator.max_retries = 0
        config.evaluator.parallel_evaluations = 1
        # Stage1 validation is called by the V1 evaluator itself. A single full
        # evaluation avoids generating a second, different legal sample set in Stage3.
        config.evaluator.cascade_evaluation = False
        config.evolution_trace.enabled = True
        config.evolution_trace.format = "jsonl"
        config.evolution_trace.include_code = True
        config.evolution_trace.include_prompts = False
        config.evolution_trace.buffer_size = 1
        return config

    def run_seed(
        self,
        seed: WeaknessEditProgram,
        *,
        weakness_ids: Iterable[str],
        cards_path: str | Path,
        dataset_path: str | Path,
        results_path: str | Path,
        output_dir: str | Path,
        settings: V1OpenEvolveSettings,
    ) -> V1LineageResult:
        api, _ = self._imports()
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        initial = output / "initial_v1_genome.json"
        initial.write_text(serialize_v1_genome(seed), encoding="utf-8")
        config = self.build_config(settings, weakness_ids)
        environment = {
            "AEVOLVE_WEAKNESS_CARDS": str(Path(cards_path).resolve()),
            "AEVOLVE_DATASET_PATH": str(Path(dataset_path).resolve()),
            "AEVOLVE_RESULTS_PATH": str(Path(results_path).resolve()),
            "AEVOLVE_EDITOR_API_BASE": settings.editor_api_base,
            "AEVOLVE_EDITOR_MODEL": settings.editor_model,
            "AEVOLVE_EDITOR_API_KEY": settings.editor_api_key,
            "AEVOLVE_VERIFIER_API_BASE": settings.verifier_api_base,
            "AEVOLVE_VERIFIER_MODEL": settings.verifier_model,
            "AEVOLVE_VERIFIER_API_KEY": settings.verifier_api_key,
            "AEVOLVE_TARGET_API_BASE": settings.target_api_base,
            "AEVOLVE_TARGET_MODEL": settings.target_model,
            "AEVOLVE_TARGET_API_KEY": settings.target_api_key,
            "AEVOLVE_GRADIENT_API_BASE": settings.gradient_api_base,
            "AEVOLVE_GRADIENT_API_KEY": settings.gradient_api_key,
            "AEVOLVE_KBU_SAMPLES": str(settings.kbu_samples),
            "AEVOLVE_KBU_Q_LOW": str(settings.kbu_q_low),
            "AEVOLVE_KBU_Q_HIGH": str(settings.kbu_q_high),
            "AEVOLVE_KBU_MIN_COVERAGE": str(settings.min_boundary_coverage),
            "AEVOLVE_GRADIENT_SUBSET": str(settings.gradient_subset_size),
            "AEVOLVE_SCORE_MODE": settings.score_mode,
            "AEVOLVE_EDITOR_TIMEOUT": str(settings.timeout),
            "AEVOLVE_EDITOR_WORKERS": str(settings.editor_workers),
            "AEVOLVE_STAGE2_SAMPLE_LIMIT": str(settings.stage2_sample_limit),
            "AEVOLVE_STAGE3_SAMPLE_LIMIT": str(settings.stage3_sample_limit),
            "AEVOLVE_SELECTOR_SEED": str(settings.random_seed),
            "AEVOLVE_EVAL_POOL_PATH": str(Path(settings.eval_pool_path).resolve())
            if settings.eval_pool_path
            else "",
            "AEVOLVE_EDITOR_TRACE_DIR": str(output / "editor_traces"),
            "AEVOLVE_PARENT_TRACE_DIR": str(output / "trace"),
            "AEVOLVE_LINEAGE_ID": output.name,
            "AEVOLVE_VERIFIER_MAX_ATTEMPTS": str(settings.verifier_max_attempts),
            "AEVOLVE_REQUIRE_ACTUAL_PARENT": "1",
            "AEVOLVE_REJECT_DUPLICATE_CODE": "1",
            "AEVOLVE_DUPLICATE_RETRIES": str(settings.duplicate_retries),
            "AEVOLVE_INVALID_PATCH_RETRIES": str(settings.duplicate_retries),
            "AEVOLVE_TYPED_PATCH_MODE": "1",
        }
        with _temporary_environment(environment):
            result = api.run_evolution(
                initial_program=initial,
                evaluator=self.evaluator_path,
                config=config,
                iterations=settings.iterations,
                output_dir=str(output / "engine"),
                cleanup=False,
            )
        genome = parse_v1_genome(result.best_code)
        payload = {
            "seed_id": seed.program_id,
            "best_score": result.best_score,
            "best_genome": json.loads(serialize_v1_genome(genome.program, genome.parent_program)),
            "metrics": result.metrics,
            "optimizer_model": settings.optimizer_model,
            "editor_model": settings.editor_model,
            "verifier_model": settings.verifier_model,
            "target_model": settings.target_model,
        }
        (output / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return V1LineageResult(
            seed.program_id,
            genome,
            float(result.best_score),
            dict(result.metrics),
            output,
        )

    def run_population(
        self,
        seeds: Iterable[WeaknessEditProgram],
        *,
        weakness_ids: Iterable[str],
        cards_path: str | Path,
        dataset_path: str | Path,
        results_path: str | Path,
        output_dir: str | Path,
        settings: V1OpenEvolveSettings,
        eval_pool_paths: Mapping[tuple[str, ...], str | Path] | None = None,
    ) -> V1PopulationResult:
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        rows: list[V1LineageResult] = []
        for index, seed in enumerate(seeds):
            values = asdict(settings)
            values["random_seed"] = settings.random_seed + index
            if eval_pool_paths is not None:
                target = tuple(seed.target.weakness_ids)
                if target not in eval_pool_paths:
                    raise ValueError(f"missing fixed anchor pool for target {target}")
                values["eval_pool_path"] = str(Path(eval_pool_paths[target]).resolve())
            rows.append(
                self.run_seed(
                    seed,
                    weakness_ids=weakness_ids,
                    cards_path=cards_path,
                    dataset_path=dataset_path,
                    results_path=results_path,
                    output_dir=root / f"lineage_{index:02d}_{_safe(seed.program_id)}",
                    settings=V1OpenEvolveSettings(**values),
                )
            )
        population = V1PopulationResult(tuple(rows))
        summary = {
            "best_seed_id": population.best.seed_id if population.best else None,
            "best_score": population.best.best_score if population.best else None,
            "lineages": [
                {
                    "seed_id": row.seed_id,
                    "best_score": row.best_score,
                    "best_program": row.best_genome.program.to_dict(),
                    "output_dir": str(row.output_dir),
                }
                for row in rows
            ],
        }
        (root / "population_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return population

    def _imports(self) -> tuple[Any, Any]:
        root = str(self.openevolve_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        return importlib.import_module("openevolve.api"), importlib.import_module("openevolve.config")


def _optimizer_prompt(weakness_ids: tuple[str, ...]) -> str:
    return f"""You are the 27B OpenEvolve optimizer for a WeaknessEditProgram. You choose exactly
ONE typed semantic mutation. Trusted runtime code applies it to the actual selected parent and
assigns program_id, parent_program_id, version, origin, and all lineage metadata. Never output or
modify identity fields, a complete program, parent_program, schema, compiler semantics, evaluator,
fixed data, legality rules, or free-form editor instructions.

Return exactly one JSON object with these keys:
{{
  "mutation_type": "...",
  "target": {{}},
  "old_value": <exact current value or null>,
  "new_value": <legal new value or null>,
  "reason": "short fitness-grounded reason"
}}

Supported mutation types and targets (TARGET and REGENERATE operator family are immutable):
- SET_OPERATOR_MODE: target={{"operator_index":i}}, old/new values are mode strings
- SET_OPERATOR_STRENGTH: target={{"operator_index":i}}, old/new values are integers 1..3
- SET_OPERATOR_NOVELTY: target={{"operator_index":i}}, old/new values are null or low/medium/high

Example:
{{"mutation_type":"SET_OPERATOR_STRENGTH","target":{{"operator_index":0}},
"old_value":2,"new_value":3,"reason":"test a deeper fixed intervention"}}

REGENERATE modes: bridge, compose_serial, compose_joint, invert, reframe, novel_instance.

Hard rules: exactly one REGENERATE operator; strength 1..3; novelty low/medium/high;
exactly two frozen weakness ids with AND logic. SINGLE and SET_TARGET are forbidden.
Allowed weakness ids: {json.dumps(weakness_ids)}. The complete SELECT section is immutable because
fitness uses a fixed isolated evaluation pool. Each (operator, mode, strength) has immutable,
operator-specific compiler semantics. Structural mutations may update depth and derived REGENERATE
defaults in trusted code; do not express those changes separately.

Use the current parent and evaluator feedback shown in the prompt. old_value must exactly match the
current parent. Choose a legal, unvisited semantic neighbor and optimize combined_score while
maintaining weakness_scope, operator_depth, and intervention_strength diversity. Output JSON only;
no markdown, complete program, parent snapshot, identity field, or explanation outside reason."""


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


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)[:90]
