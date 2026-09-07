from __future__ import annotations

import importlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .genome_io import DSLGenome, parse_genome, serialize_genome
from .models import DataEvolutionProgram


@dataclass(frozen=True, slots=True)
class OpenEvolveSettings:
    model: str
    api_base: str
    api_key: str
    iterations: int = 20
    num_islands: int = 4
    max_ast_edits: int = 2
    random_seed: int = 42
    temperature: float = 0.65
    max_tokens: int = 2200
    timeout: int = 180


@dataclass(frozen=True, slots=True)
class OpenEvolveLineageResult:
    seed_id: str
    best_program: DataEvolutionProgram
    best_genome: DSLGenome
    best_score: float
    metrics: Mapping[str, Any]
    output_dir: Path


@dataclass(frozen=True, slots=True)
class OpenEvolvePopulationResult:
    lineages: tuple[OpenEvolveLineageResult, ...]

    @property
    def best(self) -> OpenEvolveLineageResult | None:
        return max(self.lineages, key=lambda row: row.best_score, default=None)


class OpenEvolveDSLAdapter:
    """Calls the vendored OpenEvolve engine without copying or modifying its source."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.openevolve_root = self.project_root / "openevolve"
        self.evaluator_path = (
            Path(__file__).resolve().with_name("openevolve_evaluator.py")
        )
        if not (self.openevolve_root / "openevolve" / "api.py").exists():
            raise FileNotFoundError(f"vendored OpenEvolve source missing: {self.openevolve_root}")

    def build_config(
        self,
        settings: OpenEvolveSettings,
        weakness_ids: Iterable[str],
    ) -> Any:
        api, config_module = self._imports()
        del api
        config = config_module.Config()
        config.max_iterations = settings.iterations
        config.random_seed = settings.random_seed
        config.language = "json"
        config.file_suffix = ".json"
        config.diff_based_evolution = False
        config.max_code_length = 24000
        config.max_consecutive_iteration_errors = 8
        model = config_module.LLMModelConfig(
            name=settings.model,
            api_base=settings.api_base,
            api_key=settings.api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout=settings.timeout,
            retries=1,
            random_seed=settings.random_seed,
        )
        config.llm.models = [model]
        config.llm.evaluator_models = [model]
        config.llm.api_base = settings.api_base
        config.llm.api_key = settings.api_key
        config.llm.temperature = settings.temperature
        config.llm.max_tokens = settings.max_tokens
        config.llm.timeout = settings.timeout
        config.prompt.system_message = _system_prompt(
            tuple(sorted(set(weakness_ids))), settings.max_ast_edits
        )
        config.prompt.num_top_programs = 1
        config.prompt.num_diverse_programs = 2
        config.prompt.num_previous_programs = 1
        config.prompt.max_artifact_bytes = 1800
        config.database.population_size = max(16, settings.iterations * 2)
        config.database.archive_size = max(16, settings.iterations * 2)
        config.database.num_islands = max(1, settings.num_islands)
        config.database.elite_selection_ratio = 0.20
        config.database.exploitation_ratio = 0.65
        config.database.similarity_threshold = 0.98
        config.database.random_seed = settings.random_seed
        config.database.feature_dimensions = ["weakness_scope", "intervention_strength"]
        config.database.feature_bins = {"weakness_scope": 3, "intervention_strength": 6}
        config.database.migration_interval = max(3, settings.iterations // 3)
        config.database.migration_rate = 0.15
        config.evaluator.timeout = max(60, settings.timeout)
        config.evaluator.max_retries = 0
        config.evaluator.parallel_evaluations = 1
        config.evaluator.cascade_evaluation = True
        config.evaluator.cascade_thresholds = [-0.10, -0.10]
        config.evolution_trace.enabled = True
        config.evolution_trace.format = "jsonl"
        config.evolution_trace.include_code = True
        config.evolution_trace.include_prompts = False
        config.evolution_trace.buffer_size = 1
        return config

    def run_seed(
        self,
        seed: DataEvolutionProgram,
        *,
        weakness_ids: Iterable[str],
        source_dir: str | Path,
        output_dir: str | Path,
        settings: OpenEvolveSettings,
        simulation_environment: Mapping[str, str] | None = None,
    ) -> OpenEvolveLineageResult:
        api, _ = self._imports()
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        initial_path = output / "initial_genome.json"
        initial_path.write_text(serialize_genome(seed), encoding="utf-8")
        config = self.build_config(settings, weakness_ids)
        environment = {
            "AEVOLVE_SYNTHETIC400_SOURCE": str(Path(source_dir).resolve()),
            "AEVOLVE_MAX_AST_EDITS": str(settings.max_ast_edits),
            "AEVOLVE_SIMULATION_SEED": str(settings.random_seed),
            **dict(simulation_environment or {}),
        }
        with _temporary_environment(environment):
            result = api.run_evolution(
                initial_program=initial_path,
                evaluator=self.evaluator_path,
                config=config,
                iterations=settings.iterations,
                output_dir=str(output / "engine"),
                cleanup=False,
            )
        best_genome = parse_genome(result.best_code)
        payload = {
            "seed_id": seed.id,
            "best_score": result.best_score,
            "best_program": best_genome.program.to_dict(),
            "best_genome": json.loads(serialize_genome(best_genome.program, best_genome.parent_program)),
            "metrics": result.metrics,
            "engine_output_dir": result.output_dir,
        }
        (output / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return OpenEvolveLineageResult(
            seed.id,
            best_genome.program,
            best_genome,
            float(result.best_score),
            dict(result.metrics),
            output,
        )

    def run_population(
        self,
        seeds: Iterable[DataEvolutionProgram],
        *,
        weakness_ids: Iterable[str],
        source_dir: str | Path,
        output_dir: str | Path,
        settings: OpenEvolveSettings,
        simulation_environment: Mapping[str, str] | None = None,
    ) -> OpenEvolvePopulationResult:
        root = Path(output_dir).resolve()
        results = []
        for index, seed in enumerate(seeds):
            lineage_settings = OpenEvolveSettings(
                **{**asdict(settings), "random_seed": settings.random_seed + index}
            )
            results.append(
                self.run_seed(
                    seed,
                    weakness_ids=weakness_ids,
                    source_dir=source_dir,
                    output_dir=root / f"lineage_{index:02d}_{_safe(seed.id)}",
                    settings=lineage_settings,
                    simulation_environment=simulation_environment,
                )
            )
        population = OpenEvolvePopulationResult(tuple(results))
        summary = {
            "best_seed_id": population.best.seed_id if population.best else None,
            "best_score": population.best.best_score if population.best else None,
            "lineages": [
                {
                    "seed_id": row.seed_id,
                    "best_score": row.best_score,
                    "best_program": row.best_program.to_dict(),
                    "output_dir": str(row.output_dir),
                }
                for row in population.lineages
            ],
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "population_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return population

    def _imports(self) -> tuple[Any, Any]:
        root = str(self.openevolve_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        return importlib.import_module("openevolve.api"), importlib.import_module("openevolve.config")


def _system_prompt(weakness_ids: tuple[str, ...], max_ast_edits: int) -> str:
    return (
        "Evolve exactly one Aevolve Data Evolution DSL JSON genome. The grammar, interpreter, "
        "fixed EvalTree artifacts, evaluator, reference answers, and validation code are immutable. "
        "Return JSON only, with schema_version=1, parent_program copied exactly from the current "
        "genome's program object, and program containing the child. Change between 1 and "
        f"{max_ast_edits} DSL leaf fields. Increment generation by one, set parent_id to the copied "
        "parent id, and give the child a new id. Never change more fields through a wholesale rewrite. "
        "Allowed program sections are target, select, strategy, constraint, and validate. Preserve "
        "constraint.preserve_answer=true. Do not output Python, markdown, explanations, evaluator code, "
        "or data samples. Allowed weakness ids: "
        + json.dumps(weakness_ids, ensure_ascii=False)
        + ". Optimize combined_score while exploring weakness_scope and intervention_strength niches."
    )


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
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)[:80]
