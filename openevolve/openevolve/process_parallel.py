"""
Process-based parallel controller for true parallelism
"""

import asyncio
import base64
import json
import logging
import multiprocessing as mp
import os
import time
import uuid
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.utils.metrics_utils import safe_numeric_average

logger = logging.getLogger(__name__)


def _persist_r6_failure(state, reason):
    destination = os.environ.get("AEVOLVE_OPTIMIZER_RESPONSE_DIR")
    if not destination or not os.environ.get("AEVOLVE_R6_CONFIG"):
        return
    root = Path(destination) / "failures"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{uuid.uuid4()}.json").write_text(json.dumps({"evaluation_status":state,
        "score":None,"reason":str(reason),"time":time.time()}),encoding="utf-8")


def _persist_typed_patch_response(
    response: str, *, iteration: int, attempt: int, parent_id: str
) -> None:
    """Persist every raw optimizer proposal, including malformed responses."""

    configured = os.environ.get("AEVOLVE_OPTIMIZER_RESPONSE_DIR", "").strip()
    if not configured:
        return
    root = Path(configured)
    root.mkdir(parents=True, exist_ok=True)
    safe_parent = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(parent_id)
    )[:80]
    destination = root / (
        f"iteration_{int(iteration):04d}.parent_{safe_parent}.attempt_{int(attempt):02d}.txt"
    )
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(str(response), encoding="utf-8")
    temporary.replace(destination)


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes"""

    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    iteration: int = 0
    error: Optional[str] = None
    target_island: Optional[int] = None  # Island where child should be placed
    skipped: bool = False
    skip_reason: Optional[str] = None
    parent_event_id: Optional[str] = None


def _find_duplicate_program_id(programs: Dict[str, Any], child_code: str) -> Optional[str]:
    if os.environ.get("AEVOLVE_TYPED_PATCH_MODE", "0") == "1":
        try:
            try:
                from Aevolve.v1_patch import v1_phenotype_fingerprint_from_code
            except ImportError:
                from Aevolve.v1_patch import (
                    v1_phenotype_fingerprint_from_code,
                )

            child_fingerprint = v1_phenotype_fingerprint_from_code(child_code)
            return next(
                (
                    program.id
                    for program in programs.values()
                    if v1_phenotype_fingerprint_from_code(program.code)
                    == child_fingerprint
                ),
                None,
            )
        except (ImportError, ValueError, TypeError):
            pass
    normalized_child = child_code.strip()
    return next(
        (
            program.id
            for program in programs.values()
            if program.code.strip() == normalized_child
        ),
        None,
    )


def _worker_init(config_dict: dict, evaluation_file: str, parent_env: dict = None) -> None:
    """Initialize worker process with necessary components"""
    import os

    # Set environment from parent process
    if parent_env:
        os.environ.update(parent_env)

    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    # Store config for later use
    # Reconstruct Config object from nested dictionaries
    from openevolve.config import (
        Config,
        DatabaseConfig,
        EvaluatorConfig,
        LLMConfig,
        LLMModelConfig,
        PromptConfig,
    )

    # Reconstruct model objects
    models = [LLMModelConfig(**m) for m in config_dict["llm"]["models"]]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict["llm"]["evaluator_models"]]

    # Create LLM config with models
    llm_dict = config_dict["llm"].copy()
    llm_dict["models"] = models
    llm_dict["evaluator_models"] = evaluator_models
    llm_config = LLMConfig(**llm_dict)

    # Create other configs
    prompt_config = PromptConfig(**config_dict["prompt"])
    database_config = DatabaseConfig(**config_dict["database"])
    evaluator_config = EvaluatorConfig(**config_dict["evaluator"])

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        **{
            k: v
            for k, v in config_dict.items()
            if k not in ["llm", "prompt", "database", "evaluator"]
        },
    )
    _worker_evaluation_file = evaluation_file

    # These will be lazily initialized on first use
    _worker_evaluator = None
    _worker_llm_ensemble = None
    _worker_prompt_sampler = None


def _lazy_init_worker_components():
    """Lazily initialize expensive components on first use"""
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    if _worker_llm_ensemble is None:
        from openevolve.llm.ensemble import LLMEnsemble

        _worker_llm_ensemble = LLMEnsemble(_worker_config.llm.models)

    if _worker_prompt_sampler is None:
        from openevolve.prompt.sampler import PromptSampler

        _worker_prompt_sampler = PromptSampler(_worker_config.prompt)

    if _worker_evaluator is None:
        from openevolve.evaluator import Evaluator
        from openevolve.llm.ensemble import LLMEnsemble
        from openevolve.prompt.sampler import PromptSampler

        # Create evaluator-specific components
        evaluator_llm = LLMEnsemble(_worker_config.llm.evaluator_models)
        evaluator_prompt = PromptSampler(_worker_config.prompt)
        evaluator_prompt.set_templates("evaluator_system_message")

        _worker_evaluator = Evaluator(
            _worker_config.evaluator,
            _worker_evaluation_file,
            evaluator_llm,
            evaluator_prompt,
            database=None,  # No shared database in worker
            suffix=getattr(_worker_config, "file_suffix", ".py"),
        )


def _run_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> SerializableResult:
    """Run a single iteration in a worker process"""
    try:
        # Lazy initialization
        _lazy_init_worker_components()

        # Reconstruct programs from snapshot
        programs = {pid: Program(**prog_dict) for pid, prog_dict in db_snapshot["programs"].items()}

        parent = programs[parent_id]
        inspirations = [programs[pid] for pid in inspiration_ids if pid in programs]

        # Get parent artifacts if available
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)

        # Get island-specific programs for context
        parent_island = parent.metadata.get("island", db_snapshot["current_island"])
        trace_store = None
        parent_ctx = None
        if os.environ.get("AEVOLVE_PARENT_TRACE_DIR"):
            try:
                try:
                    from Aevolve.v2_trace import (
                        TraceStore,
                        build_parent_context,
                        parent_selected_event,
                    )
                except ImportError:
                    from Aevolve.v2_trace import (
                        TraceStore,
                        build_parent_context,
                        parent_selected_event,
                    )

                trace_store = TraceStore.from_environment()
                if trace_store is not None:
                    descriptors = {
                        key: parent.metrics.get(key)
                        for key in db_snapshot.get("feature_dimensions", [])
                    }
                    parent_ctx = build_parent_context(
                        openevolve_program_id=parent.id,
                        parent_code=parent.code,
                        metrics=parent.metrics,
                        descriptors=descriptors,
                        lineage_id=os.environ.get("AEVOLVE_LINEAGE_ID", str(parent_island)),
                        iteration=iteration,
                        trace_store=trace_store,
                    )
                    trace_store.append_event(parent_selected_event(parent_ctx))
                    parent_artifacts = dict(parent_artifacts or {})
                    parent_artifacts["parent_trace_feedback.json"] = json.dumps(
                        parent_ctx.feedback(), ensure_ascii=False, separators=(",", ":")
                    )
            except Exception as exc:
                logger.warning("Parent trace snapshot unavailable: %s", exc)
                trace_store = None
                parent_ctx = None
        island_programs = [
            programs[pid] for pid in db_snapshot["islands"][parent_island] if pid in programs
        ]

        # Sort by metrics for top programs
        island_programs.sort(
            key=lambda p: p.metrics.get("combined_score", safe_numeric_average(p.metrics)),
            reverse=True,
        )

        # Use config values for limits instead of hardcoding
        # Programs for LLM display (includes both top and diverse for inspiration)
        programs_for_prompt = island_programs[
            : _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        ]
        # Best programs only (for previous attempts section, focused on top performers)
        best_programs_only = island_programs[: _worker_config.prompt.num_top_programs]

        # Build prompt
        if _worker_config.prompt.programs_as_changes_description:
            parent_changes_desc = (
                parent.changes_description or _worker_config.prompt.initial_changes_description
            )
            child_changes_desc = parent_changes_desc
        else:
            parent_changes_desc = None
            child_changes_desc = None

        prompt = _worker_prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent.code,
            program_metrics=parent.metrics,
            previous_programs=[p.to_dict() for p in best_programs_only],
            top_programs=[p.to_dict() for p in programs_for_prompt],
            inspirations=[p.to_dict() for p in inspirations],
            language=_worker_config.language,
            evolution_round=iteration,
            diff_based_evolution=_worker_config.diff_based_evolution,
            program_artifacts=parent_artifacts,
            feature_dimensions=db_snapshot.get("feature_dimensions", []),
            current_changes_description=parent_changes_desc,
        )
        if trace_store is not None and parent_ctx is not None:
            trace_store.save_optimizer_prompt(parent_ctx.event_id, 0, prompt)

        iteration_start = time.time()

        generation_seed = (
            int(_worker_config.random_seed or 0)
            + int(iteration) * 1009
            + int(db_snapshot.get("sampling_island", 0) or 0) * 100003
        )

        # Generate code modification (sync wrapper for async)
        try:
            if os.environ.get("AEVOLVE_R61_OPTIMIZER_CONFIG"):
                from Aevolve.regenerate_genome import parse_regenerate_genome
                from Aevolve.v3_gold.r61_optimizer import optimize
                settings = json.loads(Path(os.environ["AEVOLVE_R61_OPTIMIZER_CONFIG"]).read_text(encoding="utf-8"))
                artifact = (parent_artifacts or {}).get("behavioral_difficulty")
                if not artifact:
                    raise ValueError("INFRA_FAILED: missing measured R6.1 parent trace")
                artifact = json.loads(artifact) if isinstance(artifact, str) else artifact
                outcome = asyncio.run(optimize(parse_regenerate_genome(parent.code).program,
                    artifact["difficulty"], settings["optimizer"],
                    Path(os.environ["AEVOLVE_OPTIMIZER_RESPONSE_DIR"]) / "r61"))
                if outcome["evaluation_status"] != "COMPLETE":
                    _persist_r6_failure(outcome["evaluation_status"],outcome["reason"])
                    return SerializableResult(error=outcome["evaluation_status"]+": "+outcome["reason"],
                                              parent_id=parent.id, iteration=iteration)
                llm_response = json.dumps(outcome["patch"], ensure_ascii=False)
            else:
                llm_response = asyncio.run(_worker_llm_ensemble.generate_with_context(
                    system_message=prompt["system"],
                    messages=[{"role": "user", "content": prompt["user"]}],
                    seed=generation_seed,
                ))
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            if trace_store is not None and parent_ctx is not None:
                trace_store.append_event(
                    {
                        "type": "MUTATION_FAILED",
                        "event_id": parent_ctx.event_id,
                        "parent": {"program_id": parent_ctx.program_id},
                        "reason": f"LLM_GENERATION_ERROR:{type(e).__name__}:{e}"[:1000],
                    }
                )
            return SerializableResult(error=f"LLM generation failed: {str(e)}", iteration=iteration)

        # Check for None response
        if llm_response is None:
            if trace_store is not None and parent_ctx is not None:
                trace_store.append_event(
                    {
                        "type": "MUTATION_FAILED",
                        "event_id": parent_ctx.event_id,
                        "parent": {"program_id": parent_ctx.program_id},
                        "reason": "LLM_RETURNED_NONE",
                    }
                )
            return SerializableResult(error="LLM returned None response", iteration=iteration)
        if trace_store is not None and parent_ctx is not None:
            trace_store.save_optimizer_response(parent_ctx.event_id, 0, llm_response)

        child_id = str(uuid.uuid4())
        typed_patch_payload = None
        proposal_attempt = 0

        # Parse response based on evolution mode
        if _worker_config.diff_based_evolution:
            from openevolve.utils.code_utils import (
                apply_diff,
                apply_diff_blocks,
                extract_diffs,
                format_diff_summary,
                split_diffs_by_target,
            )

            diff_blocks = extract_diffs(llm_response, _worker_config.diff_pattern)
            if not diff_blocks:
                return SerializableResult(
                    error="No valid diffs found in response", iteration=iteration
                )

            if _worker_config.prompt.programs_as_changes_description:
                try:
                    code_blocks, desc_blocks, _unmatched = split_diffs_by_target(
                        diff_blocks,
                        code_text=parent.code,
                        changes_description_text=parent_changes_desc,
                    )
                except Exception as e:
                    return SerializableResult(error=str(e), iteration=iteration)

                child_code, _ = apply_diff_blocks(parent.code, code_blocks)
                child_changes_desc, desc_applied = apply_diff_blocks(
                    parent_changes_desc, desc_blocks
                )

                # Must update the previous changes description
                if (
                    desc_applied == 0
                    or not child_changes_desc.strip()
                    or child_changes_desc.strip() == parent_changes_desc.strip()
                ):
                    return SerializableResult(
                        error="changes_description was not updated or empty, program is discarded",
                        iteration=iteration,
                    )

                changes_summary = format_diff_summary(
                    code_blocks,
                    max_line_len=_worker_config.prompt.diff_summary_max_line_len,
                    max_lines=_worker_config.prompt.diff_summary_max_lines,
                )
            else:
                # All diffs applied only to code
                child_code = apply_diff(parent.code, llm_response, _worker_config.diff_pattern)
                changes_summary = format_diff_summary(
                    diff_blocks,
                    max_line_len=_worker_config.prompt.diff_summary_max_line_len,
                    max_lines=_worker_config.prompt.diff_summary_max_lines,
                )
        else:
            from openevolve.utils.code_utils import parse_full_rewrite

            new_code = parse_full_rewrite(llm_response, _worker_config.language)
            typed_patch_mode = os.environ.get("AEVOLVE_TYPED_PATCH_MODE", "0") == "1"
            if not new_code and not typed_patch_mode:
                return SerializableResult(
                    error="No valid code found in response", iteration=iteration
                )

            if typed_patch_mode:
                try:
                    from Aevolve.v1_patch import (
                        materialize_v1_typed_candidate,
                        parse_v1_typed_patch,
                    )
                except ImportError:
                    from Aevolve.v1_patch import (
                        materialize_v1_typed_candidate,
                        parse_v1_typed_patch,
                    )

                invalid_retries = max(
                    0,
                    int(
                        os.environ.get(
                            "AEVOLVE_INVALID_PATCH_RETRIES",
                            os.environ.get("AEVOLVE_DUPLICATE_RETRIES", "0"),
                        )
                    ),
                )
                proposal_attempt = 0
                candidate_response = llm_response
                while True:
                    typed_patch_payload = None
                    try:
                        _persist_typed_patch_response(
                            candidate_response,
                            iteration=iteration,
                            attempt=proposal_attempt,
                            parent_id=parent.id,
                        )
                        # Parse the raw model response. parse_full_rewrite is a
                        # source-code helper and can select an illustrative JSON
                        # block instead of the final typed patch.
                        typed_patch_payload = dict(
                            parse_v1_typed_patch(candidate_response, parent.code)
                        )
                        if trace_store is not None and parent_ctx is not None:
                            trace_store.append_event(
                                {
                                    "type": "MUTATION_PROPOSED",
                                    "event_id": parent_ctx.event_id,
                                    "attempt": proposal_attempt,
                                    "parent": {"program_id": parent_ctx.program_id},
                                    "mutation": typed_patch_payload,
                                }
                            )
                        child_code = materialize_v1_typed_candidate(
                            parent.code, candidate_response, child_id
                        )
                        llm_response = candidate_response
                        break
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        if trace_store is not None and parent_ctx is not None:
                            trace_store.append_event(
                                {
                                    "type": "MUTATION_REJECTED",
                                    "event_id": parent_ctx.event_id,
                                    "attempt": proposal_attempt,
                                    "parent": {"program_id": parent_ctx.program_id},
                                    "mutation": typed_patch_payload,
                                    "reason": f"INVALID_TYPED_PATCH:{type(exc).__name__}:{exc}"[:1000],
                                }
                            )
                        if proposal_attempt >= invalid_retries:
                            logger.warning(
                                "Typed patch rejected after %d attempt(s): %s",
                                proposal_attempt + 1,
                                exc,
                            )
                            return SerializableResult(
                                error=(
                                    "Invalid typed patch after "
                                    f"{proposal_attempt + 1} attempt(s): "
                                    f"{type(exc).__name__}: {exc}"
                                ),
                                parent_id=parent.id,
                                iteration_time=time.time() - iteration_start,
                                prompt=prompt,
                                llm_response=candidate_response,
                                iteration=iteration,
                                parent_event_id=parent_ctx.event_id if parent_ctx else None,
                            )
                        proposal_attempt += 1
                        logger.warning(
                            "Typed patch attempt %d/%d was invalid; requesting corrected JSON: %s",
                            proposal_attempt,
                            invalid_retries + 1,
                            exc,
                        )
                        correction_instruction = (
                            "Your previous JSON typed patch was rejected by deterministic validation: "
                            f"{type(exc).__name__}: {exc}. Return exactly one JSON object and nothing "
                            "else: no analysis, Markdown, summary, or full program. Required fields: "
                            "block, old_value, new_value, reason. Copy old_value from the actual parent below; "
                            "new_value must satisfy every hard rule. CURRENT PARENT PROGRAM:\n" + parent.code
                        )
                        correction_messages = [
                            {"role": "user", "content": prompt["user"]},
                            {"role": "assistant", "content": candidate_response},
                            {"role": "user", "content": correction_instruction},
                        ]
                        candidate_response = asyncio.run(
                            _worker_llm_ensemble.generate_with_context(
                                system_message=prompt["system"],
                                messages=correction_messages,
                                seed=generation_seed + proposal_attempt * 6151,
                            )
                        )
                        if trace_store is not None and parent_ctx is not None:
                            trace_store.save_optimizer_prompt(
                                parent_ctx.event_id,
                                proposal_attempt,
                                {"system": prompt["system"], "messages": correction_messages},
                            )
                            trace_store.save_optimizer_response(
                                parent_ctx.event_id, proposal_attempt, candidate_response
                            )
                changes_summary = (
                    "System-applied typed semantic patch: "
                    + str(
                        typed_patch_payload.get(
                            "mutation_type", typed_patch_payload.get("block", "unknown")
                        )
                    )
                )
            else:
                assert new_code is not None
                child_code = new_code
                changes_summary = "Full rewrite"

        # Check code length
        if len(child_code) > _worker_config.max_code_length:
            return SerializableResult(
                error=f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})",
                iteration=iteration,
            )
        if os.environ.get("AEVOLVE_REJECT_DUPLICATE_CODE", "0") == "1":
            duplicate_id = _find_duplicate_program_id(programs, child_code)
            if duplicate_id is None and trace_store is not None:
                try:
                    try:
                        from Aevolve.v1_patch import v1_phenotype_fingerprint_from_code
                    except ImportError:
                        from Aevolve.v1_patch import (
                            v1_phenotype_fingerprint_from_code,
                        )

                    stored_fingerprint = v1_phenotype_fingerprint_from_code(child_code)
                    if trace_store.phenotype_exists(stored_fingerprint):
                        duplicate_id = f"trace_store:{stored_fingerprint[:16]}"
                except (ValueError, TypeError):
                    pass
            duplicate_retries = max(
                0, int(os.environ.get("AEVOLVE_DUPLICATE_RETRIES", "0"))
            )
            if duplicate_id is not None and not _worker_config.diff_based_evolution:
                from openevolve.utils.code_utils import parse_full_rewrite

                for retry_index in range(1, duplicate_retries + 1):
                    if trace_store is not None and parent_ctx is not None:
                        trace_store.append_event(
                            {
                                "type": "MUTATION_REJECTED",
                                "event_id": parent_ctx.event_id,
                                "attempt": proposal_attempt + retry_index - 1,
                                "parent": {"program_id": parent_ctx.program_id},
                                "mutation": typed_patch_payload,
                                "reason": "DUPLICATE_PHENOTYPE",
                                "duplicate_program_id": duplicate_id,
                            }
                        )
                    typed_mode = os.environ.get("AEVOLVE_TYPED_PATCH_MODE", "0") == "1"
                    retry_instruction = (
                        "The candidate you just returned produces a phenotype that duplicates an "
                        f"existing program ({duplicate_id}). Return a DIFFERENT valid typed patch "
                        "of the same current parent. Choose a different mutation type or value. "
                        "Output only the typed patch JSON."
                        if typed_mode
                        else
                        "The candidate you just returned exactly duplicates an existing program "
                        f"({duplicate_id}). Return a DIFFERENT valid child of the same current "
                        "parent. Keep exactly one mutation factor, but choose a different mutation "
                        "kind or value from your previous candidate. Output the complete JSON only."
                    )
                    try:
                        retry_response = asyncio.run(
                            _worker_llm_ensemble.generate_with_context(
                                system_message=prompt["system"],
                                messages=[
                                    {"role": "user", "content": prompt["user"]},
                                    {"role": "assistant", "content": llm_response},
                                    {"role": "user", "content": retry_instruction},
                                ],
                                seed=generation_seed + retry_index * 7919,
                            )
                        )
                    except Exception as exc:
                        logger.warning(
                            "Duplicate retry %d failed during generation: %s",
                            proposal_attempt + retry_index,
                            exc,
                        )
                        continue
                    if retry_response is None:
                        continue
                    if trace_store is not None and parent_ctx is not None:
                        trace_store.save_optimizer_prompt(
                            parent_ctx.event_id,
                            retry_index,
                            {
                                "system": prompt["system"],
                                "messages": [
                                    {"role": "user", "content": prompt["user"]},
                                    {"role": "assistant", "content": llm_response},
                                    {"role": "user", "content": retry_instruction},
                                ],
                            },
                        )
                        trace_store.save_optimizer_response(
                            parent_ctx.event_id,
                            proposal_attempt + retry_index,
                            retry_response,
                        )
                    retry_code = parse_full_rewrite(
                        retry_response, _worker_config.language
                    )
                    if retry_code and typed_mode:
                        try:
                            try:
                                from Aevolve.v1_patch import (
                                    materialize_v1_typed_candidate,
                                    parse_v1_typed_patch,
                                )
                            except ImportError:
                                from Aevolve.v1_patch import (
                                    materialize_v1_typed_candidate,
                                    parse_v1_typed_patch,
                                )

                            typed_patch_payload = dict(
                                parse_v1_typed_patch(retry_code, parent.code)
                            )
                            if trace_store is not None and parent_ctx is not None:
                                trace_store.append_event(
                                    {
                                        "type": "MUTATION_PROPOSED",
                                        "event_id": parent_ctx.event_id,
                                        "attempt": proposal_attempt + retry_index,
                                        "parent": {"program_id": parent_ctx.program_id},
                                        "mutation": typed_patch_payload,
                                    }
                                )
                            retry_code = materialize_v1_typed_candidate(
                                parent.code, retry_code, child_id
                            )
                        except (ValueError, TypeError, KeyError) as exc:
                            logger.warning(
                                "Duplicate retry %d returned invalid typed patch: %s",
                                retry_index,
                                exc,
                            )
                            continue
                    if not retry_code or len(retry_code) > _worker_config.max_code_length:
                        continue
                    retry_duplicate_id = _find_duplicate_program_id(programs, retry_code)
                    if retry_duplicate_id is None and trace_store is not None:
                        try:
                            try:
                                from Aevolve.v1_patch import v1_phenotype_fingerprint_from_code
                            except ImportError:
                                from Aevolve.v1_patch import (
                                    v1_phenotype_fingerprint_from_code,
                                )
                            retry_fingerprint = v1_phenotype_fingerprint_from_code(retry_code)
                            if trace_store.phenotype_exists(retry_fingerprint):
                                retry_duplicate_id = f"trace_store:{retry_fingerprint[:16]}"
                        except (ImportError, ValueError, TypeError):
                            pass
                    if retry_duplicate_id is None:
                        child_code = retry_code
                        llm_response = retry_response
                        duplicate_id = None
                        changes_summary = f"Full rewrite after duplicate retry {retry_index}"
                        break
                    duplicate_id = retry_duplicate_id
            if duplicate_id is not None:
                if trace_store is not None and parent_ctx is not None:
                    trace_store.append_event(
                        {
                            "type": "MUTATION_REJECTED",
                            "event_id": parent_ctx.event_id,
                            "attempt": proposal_attempt + duplicate_retries,
                            "parent": {"program_id": parent_ctx.program_id},
                            "mutation": typed_patch_payload,
                            "reason": "DUPLICATE_PHENOTYPE",
                            "duplicate_program_id": duplicate_id,
                        }
                    )
                return SerializableResult(
                    skipped=True,
                    skip_reason=f"Generated code duplicates existing program {duplicate_id}",
                    parent_id=parent.id,
                    iteration_time=time.time() - iteration_start,
                    prompt=prompt,
                    llm_response=llm_response,
                    iteration=iteration,
                    parent_event_id=parent_ctx.event_id if parent_ctx else None,
                )

        child_trace_identity = None
        if trace_store is not None and parent_ctx is not None:
            try:
                try:
                    from Aevolve.v1_genome import parse_v1_genome
                    from Aevolve.v1_schema import v1_fingerprint
                except ImportError:
                    from Aevolve.v1_genome import parse_v1_genome
                    from Aevolve.v1_schema import v1_fingerprint

                child_dsl = parse_v1_genome(child_code).program
                child_trace_identity = {
                    "program_id": child_dsl.program_id,
                    "openevolve_program_id": child_id,
                    "phenotype_fingerprint": v1_fingerprint(child_dsl),
                }
                trace_store.append_event(
                    {
                        "type": "CHILD_COMPILED",
                        "event_id": parent_ctx.event_id,
                        "parent": {
                            "program_id": parent_ctx.program_id,
                            "phenotype_fingerprint": parent_ctx.phenotype_fingerprint,
                            "trace_id": parent_ctx.trace_id,
                        },
                        "mutation": typed_patch_payload,
                        "child": child_trace_identity,
                    }
                )
                os.environ["AEVOLVE_PARENT_EVENT_ID"] = parent_ctx.event_id
                os.environ["AEVOLVE_PARENT_FINGERPRINT"] = parent_ctx.phenotype_fingerprint
                os.environ["AEVOLVE_PARENT_TRACE_ID"] = parent_ctx.trace_id or ""
                os.environ["AEVOLVE_MUTATION_JSON"] = json.dumps(
                    typed_patch_payload, ensure_ascii=False, separators=(",", ":")
                )
            except Exception as exc:
                logger.warning("Child provenance event unavailable: %s", exc)

        # Evaluate the child program
        os.environ["WME_CURRENT_ISLAND"] = str(parent_island)
        os.environ["WME_CURRENT_PROGRAM_ID"] = child_id
        os.environ["WME_PARENT_PROGRAM_ID"] = str(parent.id)
        os.environ["WME_PARENT_PROGRAM_CODE_B64"] = base64.b64encode(
            parent.code.encode("utf-8")
        ).decode("ascii")
        os.environ["WME_EVOLUTION_ITERATION"] = str(iteration)
        try:
            child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, child_id))
        except Exception as exc:
            _persist_r6_failure("INFRA_FAILED",exc)
            raise

        # Evaluator timeouts are failed attempts, not programs.  In particular,
        # the generic timeout payload only contains ``error`` and ``timeout``;
        # archiving it would later fail while calculating configured MAP-Elites
        # dimensions such as weakness_scope.
        if child_metrics.get("timeout") is True:
            artifacts = _worker_evaluator.get_pending_artifacts(child_id)
            return SerializableResult(
                error=f"Evaluator timed out after {_worker_config.evaluator.timeout}s",
                parent_id=parent.id,
                iteration_time=time.time() - iteration_start,
                prompt=prompt,
                llm_response=llm_response,
                artifacts=artifacts,
                iteration=iteration,
                parent_event_id=parent_ctx.event_id if parent_ctx else None,
            )

        if trace_store is not None and parent_ctx is not None and child_trace_identity is not None:
            child_raw = trace_store.get_latest_trace_for_program(
                child_trace_identity["program_id"]
            )
            child_trace_id = (child_raw or {}).get("identity", {}).get("trace_id")
            parent_score = parent.metrics.get("combined_score")
            child_score = child_metrics.get("combined_score")
            score_delta = (
                child_score - parent_score
                if isinstance(parent_score, (int, float))
                and isinstance(child_score, (int, float))
                else None
            )
            trace_store.append_event(
                {
                    "type": "CHILD_EVALUATED",
                    "event_id": parent_ctx.event_id,
                    "parent": {
                        "program_id": parent_ctx.program_id,
                        "phenotype_fingerprint": parent_ctx.phenotype_fingerprint,
                        "trace_id": parent_ctx.trace_id,
                        "combined_score": parent_score,
                    },
                    "mutation": typed_patch_payload,
                    "child": child_trace_identity,
                    "evaluation": {
                        "trace_id": child_trace_id,
                        "combined_score": child_score,
                        "score_delta": score_delta,
                    },
                }
            )

        # Get artifacts
        artifacts = _worker_evaluator.get_pending_artifacts(child_id)

        # Create child program
        child_program = Program(
            id=child_id,
            code=child_code,
            changes_description=child_changes_desc,
            language=_worker_config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=child_metrics,
            iteration_found=iteration,
            metadata={
                "changes": changes_summary,
                "parent_metrics": parent.metrics,
                "island": parent_island,
                "typed_patch": typed_patch_payload,
            },
        )

        iteration_time = time.time() - iteration_start

        # Get target island from snapshot (where child should be placed)
        target_island = db_snapshot.get("sampling_island")

        return SerializableResult(
            child_program_dict=child_program.to_dict(),
            parent_id=parent.id,
            iteration_time=iteration_time,
            prompt=prompt,
            llm_response=llm_response,
            artifacts=artifacts,
            iteration=iteration,
            target_island=target_island,
            parent_event_id=parent_ctx.event_id if parent_ctx else None,
        )

    except Exception as e:
        logger.exception(f"Error in worker iteration {iteration}")
        store = locals().get("trace_store")
        context = locals().get("parent_ctx")
        if store is not None and context is not None:
            try:
                store.append_event(
                    {
                        "type": "MUTATION_FAILED",
                        "event_id": context.event_id,
                        "parent": {"program_id": context.program_id},
                        "reason": f"{type(e).__name__}:{e}"[:1000],
                    }
                )
            except Exception:
                pass
        return SerializableResult(error=str(e), iteration=iteration)


def _wait_for_processes(processes: tuple[mp.Process, ...], timeout: float) -> list[mp.Process]:
    """Wait for process handles to observe worker exits without blocking indefinitely."""
    deadline = time.monotonic() + timeout
    alive = list(processes)
    while alive:
        next_alive = []
        for process in alive:
            try:
                process.join(timeout=0)
                if process.is_alive():
                    next_alive.append(process)
            except (AssertionError, ValueError):
                continue
        alive = next_alive
        remaining = deadline - time.monotonic()
        if not alive or remaining <= 0:
            break
        time.sleep(min(0.001, remaining))
    return alive


def _terminate_process_pool(executor: ProcessPoolExecutor) -> None:
    """Cancel queued work and ensure all process-pool workers have exited."""
    # Python < 3.14 has no public force-shutdown API. Capture only this
    # executor's workers before shutdown clears its private process mapping.
    process_map = getattr(executor, "_processes", None) or {}
    processes = tuple(process_map.copy().values())
    terminate_workers = getattr(executor, "terminate_workers", None)

    if callable(terminate_workers):
        terminate_workers()
    else:
        executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except (ProcessLookupError, ValueError):
                continue

    surviving_processes = _wait_for_processes(processes, timeout=1.0)
    for process in surviving_processes:
        try:
            process.kill()
        except (ProcessLookupError, ValueError):
            continue

    surviving_processes = _wait_for_processes(tuple(surviving_processes), timeout=1.0)
    if surviving_processes:
        logger.warning(
            "Process-pool workers did not exit: %s",
            [process.pid for process in surviving_processes],
        )


class ProcessParallelController:
    """Controller for process-based parallel evolution"""

    def __init__(
        self,
        config: Config,
        evaluation_file: str,
        database: ProgramDatabase,
        evolution_tracer=None,
        file_suffix: str = ".py",
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix

        self.executor: Optional[ProcessPoolExecutor] = None
        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""
        # Manual serialization to handle nested objects properly

        # The asdict() call itself triggers the deepcopy which tries to serialize novelty_llm. Remove it first.
        config.database.novelty_llm = None

        return {
            "llm": {
                "models": [asdict(m) for m in config.llm.models],
                "evaluator_models": [asdict(m) for m in config.llm.evaluator_models],
                "api_base": config.llm.api_base,
                "api_key": config.llm.api_key,
                "temperature": config.llm.temperature,
                "top_p": config.llm.top_p,
                "max_tokens": config.llm.max_tokens,
                "timeout": config.llm.timeout,
                "retries": config.llm.retries,
                "retry_delay": config.llm.retry_delay,
            },
            "prompt": asdict(config.prompt),
            "database": asdict(config.database),
            "evaluator": asdict(config.evaluator),
            "max_iterations": config.max_iterations,
            "checkpoint_interval": config.checkpoint_interval,
            "log_level": config.log_level,
            "log_dir": config.log_dir,
            "random_seed": config.random_seed,
            "diff_based_evolution": config.diff_based_evolution,
            "max_code_length": config.max_code_length,
            "language": config.language,
            "file_suffix": self.file_suffix,
        }

    def start(self) -> None:
        """Start the process pool"""
        # Convert config to dict for pickling
        # We need to be careful with nested dataclasses
        config_dict = self._serialize_config(self.config)

        # Pass current environment to worker processes
        import os
        import sys

        current_env = dict(os.environ)

        executor_kwargs = {
            "max_workers": self.num_workers,
            "initializer": _worker_init,
            "initargs": (config_dict, self.evaluation_file, current_env),
        }
        if sys.version_info >= (3, 11):
            logger.info(f"Set max {self.config.max_tasks_per_child} tasks per child")
            executor_kwargs["max_tasks_per_child"] = self.config.max_tasks_per_child
        elif self.config.max_tasks_per_child is not None:
            logger.warn(
                "max_tasks_per_child is only supported in Python 3.11+. "
                "Ignoring max_tasks_per_child and using spawn start method."
            )
            executor_kwargs["mp_context"] = mp.get_context("spawn")

        # Create process pool with initializer
        self.executor = ProcessPoolExecutor(**executor_kwargs)
        logger.info(f"Started process pool with {self.num_workers} processes")

    def stop(self) -> None:
        """Stop the process pool"""
        self.shutdown_event.set()

        executor = self.executor
        self.executor = None
        if executor:
            _terminate_process_pool(executor)

        logger.info("Stopped process pool")

    def request_shutdown(self) -> None:
        """Request graceful shutdown"""
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _create_database_snapshot(self) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state"""
        # Only include necessary data for workers
        snapshot = {
            "programs": {pid: prog.to_dict() for pid, prog in self.database.programs.items()},
            "islands": [list(island) for island in self.database.islands],
            "current_island": self.database.current_island,
            "feature_dimensions": self.database.config.feature_dimensions,
            "artifacts": {},  # Will be populated selectively
        }

        # Include artifacts for programs that might be selected
        # This limits artifacts (execution outputs/errors) to avoid large snapshot sizes.
        # This does NOT affect program code - all programs are fully serialized above.
        # With max_artifact_bytes=20KB and population_size=1000, artifacts could be 20MB total,
        # which would significantly slow worker process initialization. The default limit of 100
        # keeps artifact data under 2MB while still providing execution context for recent programs.
        # Workers can still evolve properly as they have access to ALL program code.
        # Configure via database.max_snapshot_artifacts (None for unlimited).
        max_artifacts = self.database.config.max_snapshot_artifacts
        program_ids = list(self.database.programs.keys())
        if max_artifacts is not None:
            program_ids = program_ids[:max_artifacts]
        for pid in program_ids:
            artifacts = self.database.get_artifacts(pid)
            if artifacts:
                snapshot["artifacts"][pid] = artifacts

        return snapshot

    async def run_evolution(
        self,
        start_iteration: int,
        max_iterations: int,
        target_score: Optional[float] = None,
        checkpoint_callback=None,
    ):
        """Run evolution with process-based parallelism"""
        if not self.executor:
            raise RuntimeError("Process pool not started")

        total_iterations = start_iteration + max_iterations

        logger.info(
            f"Starting process-based evolution from iteration {start_iteration} "
            f"for {max_iterations} iterations (total: {total_iterations})"
        )

        # Track pending futures by island to maintain distribution
        pending_futures: Dict[int, Future] = {}
        island_pending: Dict[int, List[int]] = {i: [] for i in range(self.num_islands)}
        # Do not queue more snapshots than workers. Queuing one task per empty
        # island when only one worker exists gives every task the same stale
        # parent; with deterministic LLM seeds this produced duplicate children.
        batch_size = min(max(1, self.num_workers), max_iterations)

        # Submit initial batch - distribute across islands
        batch_per_island = 1 if batch_size > 0 else 0
        current_iteration = start_iteration

        # Round-robin distribution across islands
        for slot in range(batch_size):
            island_id = slot % self.num_islands
            if current_iteration < total_iterations:
                future = self._submit_iteration(current_iteration, island_id)
                if future:
                    pending_futures[current_iteration] = future
                    island_pending[island_id].append(current_iteration)
                current_iteration += 1

        next_iteration = current_iteration
        next_island_cursor = batch_size % self.num_islands
        completed_iterations = 0

        # Early stopping tracking
        early_stopping_enabled = self.config.early_stopping_patience is not None
        if early_stopping_enabled:
            best_score = float("-inf")
            iterations_without_improvement = 0
            if self.config.early_stopping_patience < 0:
                logger.info(
                    f"Early stopping patience is set to a negative value, running event-based early-stopping, "
                    f"Early stop when metric '{self.config.early_stopping_metric}' reaches {self.config.convergence_threshold}"
                )
            else:
                logger.info(
                    f"Early stopping enabled: patience={self.config.early_stopping_patience}, "
                    f"threshold={self.config.convergence_threshold}, "
                    f"metric={self.config.early_stopping_metric}"
                )
        else:
            logger.info("Early stopping disabled")

        # Repeated invalid LLM/evaluator results indicate a broken protocol or
        # service. Abort instead of spending the whole experiment budget while
        # silently retaining only the initial program.
        consecutive_iteration_errors = 0
        fatal_iteration_error = ""
        require_successful_iterations = os.environ.get("WME_REQUIRE_SUCCESSFUL_ITERATIONS") == "1"

        # Process results as they complete
        while (
            pending_futures
            and completed_iterations < max_iterations
            and not self.shutdown_event.is_set()
        ):
            # Find completed futures
            completed_iteration = None
            for iteration, future in list(pending_futures.items()):
                if future.done():
                    completed_iteration = iteration
                    break

            if completed_iteration is None:
                await asyncio.sleep(0.01)
                continue

            # Process completed result
            future = pending_futures.pop(completed_iteration)
            iteration_succeeded = False

            try:
                # Use evaluator timeout + buffer to gracefully handle stuck processes
                timeout_seconds = self.config.evaluator.timeout + 30
                result = future.result(timeout=timeout_seconds)

                if result.skipped:
                    iteration_succeeded = True
                    consecutive_iteration_errors = 0
                    logger.info(
                        "Iteration %d skipped without error: %s",
                        completed_iteration,
                        result.skip_reason or "unspecified non-fatal reason",
                    )
                elif result.error:
                    logger.warning(f"Iteration {completed_iteration} error: {result.error}")
                    consecutive_iteration_errors += 1
                    if (
                        self.config.max_consecutive_iteration_errors > 0
                        and consecutive_iteration_errors
                        >= self.config.max_consecutive_iteration_errors
                    ):
                        fatal_iteration_error = (
                            "Aborting evolution after "
                            f"{consecutive_iteration_errors} consecutive iteration errors; "
                            f"last error: {result.error}"
                        )
                elif result.child_program_dict:
                    iteration_succeeded = True
                    consecutive_iteration_errors = 0
                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)

                    # Add to database with explicit target_island to ensure proper island placement
                    # This fixes issue #391: children should go to the target island, not inherit
                    # from the parent (which may be from a different island due to fallback sampling)
                    archive_island = (
                        result.target_island
                        if result.target_island is not None
                        else self.database.current_island
                    ) % len(self.database.islands)
                    archive_coords = self.database._calculate_feature_coords(child_program)
                    archive_key = self.database._feature_coords_to_key(archive_coords)
                    previous_cell_program = self.database.island_feature_maps[
                        archive_island
                    ].get(archive_key)
                    runtime_valid = not (
                        child_program.metrics.get("runtime_ok") == 0.0
                        or child_program.metrics.get("spec_valid") == 0.0
                    )
                    if runtime_valid:
                        self.database.add(
                            child_program,
                            iteration=completed_iteration,
                            target_island=result.target_island,
                        )
                    current_cell_program = self.database.island_feature_maps[
                        archive_island
                    ].get(archive_key)
                    if not runtime_valid or current_cell_program != child_program.id:
                        archive_action = "REJECT"
                    elif previous_cell_program is None:
                        archive_action = "INSERT"
                    else:
                        archive_action = "REPLACE"
                    if result.parent_event_id and os.environ.get("AEVOLVE_PARENT_TRACE_DIR"):
                        try:
                            try:
                                from Aevolve.v2_trace import TraceStore
                            except ImportError:
                                from Aevolve.v2_trace import TraceStore

                            store = TraceStore.from_environment()
                            if store is not None:
                                store.append_event(
                                    {
                                        "type": "ARCHIVE_UPDATED",
                                        "event_id": result.parent_event_id,
                                        "child_program_id": child_program.id,
                                        "action": archive_action,
                                        "target_island": archive_island,
                                        "cell": list(archive_coords),
                                        "replaced_program_id": (
                                            previous_cell_program
                                            if archive_action == "REPLACE"
                                            else None
                                        ),
                                    }
                                )
                        except Exception as exc:
                            logger.warning("Archive trace event unavailable: %s", exc)

                    # Store artifacts
                    if runtime_valid and result.artifacts:
                        self.database.store_artifacts(child_program.id, result.artifacts)

                    # Log evolution trace
                    if self.evolution_tracer:
                        # Retrieve parent program for trace logging
                        parent_program = (
                            self.database.get(result.parent_id) if result.parent_id else None
                        )
                        if parent_program:
                            # Determine island ID
                            island_id = child_program.metadata.get(
                                "island", self.database.current_island
                            )

                            self.evolution_tracer.log_trace(
                                iteration=completed_iteration,
                                parent_program=parent_program,
                                child_program=child_program,
                                prompt=result.prompt,
                                llm_response=result.llm_response,
                                artifacts=result.artifacts,
                                island_id=island_id,
                                metadata={
                                    "iteration_time": result.iteration_time,
                                    "changes": child_program.metadata.get("changes", ""),
                                },
                            )

                    # Log prompts
                    if result.prompt:
                        self.database.log_prompt(
                            template_key=(
                                "full_rewrite_user"
                                if not self.config.diff_based_evolution
                                else "diff_user"
                            ),
                            program_id=child_program.id,
                            prompt=result.prompt,
                            responses=[result.llm_response] if result.llm_response else [],
                        )

                    # Island management
                    # get current program island id
                    island_id = child_program.metadata.get("island", self.database.current_island)
                    # use this to increment island generation
                    self.database.increment_island_generation(island_idx=island_id)

                    # Check migration
                    if self.database.should_migrate():
                        logger.info(f"Performing migration at iteration {completed_iteration}")
                        self.database.migrate_programs()
                        self.database.log_island_status()

                    # Log progress
                    logger.info(
                        f"Iteration {completed_iteration}: "
                        f"Program {child_program.id} "
                        f"(parent: {result.parent_id}) "
                        f"completed in {result.iteration_time:.2f}s"
                    )

                    if child_program.metrics:
                        metrics_str = ", ".join(
                            [
                                f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                                for k, v in child_program.metrics.items()
                            ]
                        )
                        logger.info(f"Metrics: {metrics_str}")

                        # Check if this is the first program without combined_score
                        if not hasattr(self, "_warned_about_combined_score"):
                            self._warned_about_combined_score = False

                        if (
                            "combined_score" not in child_program.metrics
                            and not self._warned_about_combined_score
                        ):
                            avg_score = safe_numeric_average(child_program.metrics)
                            logger.warning(
                                f"[WARN] No 'combined_score' metric found in evaluation results. "
                                f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                                f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                                f"metric that properly weights different aspects of program performance."
                            )
                            self._warned_about_combined_score = True

                    # Check for new best
                    if self.database.best_program_id == child_program.id:
                        logger.info(
                            f"🌟 New best solution found at iteration {completed_iteration}: "
                            f"{child_program.id}"
                        )

                    # Checkpoint callback
                    # Don't checkpoint at iteration 0 (that's just the initial program)
                    if (
                        completed_iteration > 0
                        and completed_iteration % self.config.checkpoint_interval == 0
                    ):
                        logger.info(
                            f"Checkpoint interval reached at iteration {completed_iteration}"
                        )
                        self.database.log_island_status()
                        if checkpoint_callback:
                            checkpoint_callback(completed_iteration)

                    # Check target score
                    if target_score is not None and child_program.metrics:
                        if (
                            "combined_score" in child_program.metrics
                            and child_program.metrics["combined_score"] >= target_score
                        ):
                            logger.info(
                                f"Target score {target_score} reached at iteration {completed_iteration}"
                            )
                            break

                    # Check early stopping
                    if early_stopping_enabled and child_program.metrics:
                        # Get the metric to track for early stopping
                        current_score = None
                        if self.config.early_stopping_metric in child_program.metrics:
                            current_score = child_program.metrics[self.config.early_stopping_metric]
                        elif self.config.early_stopping_metric == "combined_score":
                            # Default metric not found, use safe average (standard pattern)
                            current_score = safe_numeric_average(child_program.metrics)
                        else:
                            # User specified a custom metric that doesn't exist
                            logger.warning(
                                f"Early stopping metric '{self.config.early_stopping_metric}' not found, using safe numeric average"
                            )
                            current_score = safe_numeric_average(child_program.metrics)

                        if current_score is not None and isinstance(current_score, (int, float)):
                            # Check for improvement
                            if self.config.early_stopping_patience > 0:
                                improvement = current_score - best_score
                                if improvement >= self.config.convergence_threshold:
                                    best_score = current_score
                                    iterations_without_improvement = 0
                                    logger.debug(
                                        f"New best score: {best_score:.4f} (improvement: {improvement:+.4f})"
                                    )
                                else:
                                    iterations_without_improvement += 1
                                    logger.debug(
                                        f"No improvement: {iterations_without_improvement}/{self.config.early_stopping_patience}"
                                    )

                                # Check if we should stop
                                if (
                                    iterations_without_improvement
                                    >= self.config.early_stopping_patience
                                ):
                                    self.early_stopping_triggered = True
                                    logger.info(
                                        f"🛑 Early stopping triggered at iteration {completed_iteration}: "
                                        f"No improvement for {iterations_without_improvement} iterations "
                                        f"(best score: {best_score:.4f})"
                                    )
                                    break

                            else:
                                # Event-based early stopping
                                if current_score == self.config.convergence_threshold:
                                    best_score = current_score
                                    logger.info(
                                        f"🛑 Early stopping (event-based) triggered at iteration {completed_iteration}: "
                                        f"Task successfully solved with score {best_score:.4f}."
                                    )
                                    self.early_stopping_triggered = True
                                    break

            except FutureTimeoutError:
                consecutive_iteration_errors += 1
                logger.error(
                    f"⏰ Iteration {completed_iteration} timed out after {timeout_seconds}s "
                    f"(evaluator timeout: {self.config.evaluator.timeout}s + 30s buffer). "
                    f"Canceling future and continuing with next iteration."
                )
                # Cancel the future to clean up the process
                future.cancel()
            except Exception as e:
                consecutive_iteration_errors += 1
                logger.error(f"Error processing result from iteration {completed_iteration}: {e}")

            if (
                not fatal_iteration_error
                and self.config.max_consecutive_iteration_errors > 0
                and consecutive_iteration_errors
                >= self.config.max_consecutive_iteration_errors
            ):
                fatal_iteration_error = (
                    "Aborting evolution after "
                    f"{consecutive_iteration_errors} consecutive iteration errors"
                )
            if fatal_iteration_error:
                logger.error(fatal_iteration_error)
                for pending in pending_futures.values():
                    pending.cancel()
                raise RuntimeError(fatal_iteration_error)

            if require_successful_iterations and not iteration_succeeded:
                # A failed LLM/evaluator request is an attempted iteration, not
                # an evolutionary generation. Extend the target so WME still
                # receives the configured number of successfully evaluated
                # children. Consecutive-error protection prevents an infinite
                # retry loop when a service or prompt is persistently broken.
                total_iterations += 1
                logger.info(
                    "Retrying failed WME generation: successful=%d/%d next_attempt=%d",
                    completed_iterations,
                    max_iterations,
                    total_iterations,
                )
            else:
                completed_iterations += 1

            # Remove completed iteration from island tracking
            for island_id, iteration_list in island_pending.items():
                if completed_iteration in iteration_list:
                    iteration_list.remove(completed_iteration)
                    break

            # Submit next iterations maintaining island balance
            for offset in range(self.num_islands):
                island_id = (next_island_cursor + offset) % self.num_islands
                if (
                    len(island_pending[island_id]) < batch_per_island
                    and next_iteration < total_iterations
                    and not self.shutdown_event.is_set()
                ):
                    future = self._submit_iteration(next_iteration, island_id)
                    if future:
                        pending_futures[next_iteration] = future
                        island_pending[island_id].append(next_iteration)
                        next_iteration += 1
                        next_island_cursor = (island_id + 1) % self.num_islands
                        break  # Only submit one iteration per completion to maintain balance

        # Handle shutdown
        if self.shutdown_event.is_set():
            logger.info("Shutdown requested, canceling remaining evaluations...")
            for future in pending_futures.values():
                future.cancel()

        # Log completion reason
        if self.early_stopping_triggered:
            logger.info("[OK] Evolution completed - Early stopping triggered due to convergence")
        elif self.shutdown_event.is_set():
            logger.info("[OK] Evolution completed - Shutdown requested")
        else:
            logger.info("[OK] Evolution completed - Maximum iterations reached")

        return self.database.get_best_program()

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island"""
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Use thread-safe sampling that doesn't modify shared state
            # This fixes the race condition from GitHub issue #246
            # Inspirations are the diverse/creative examples; size them by
            # num_diverse_programs (not num_top_programs) so the config parameter
            # actually controls the inspiration count (GitHub issue #452).
            parent, inspirations = self.database.sample_from_island(
                island_id=target_island,
                num_inspirations=self.config.prompt.num_diverse_programs,
            )

            # Create database snapshot
            db_snapshot = self._create_database_snapshot()
            db_snapshot["sampling_island"] = target_island  # Mark which island this is for

            # Submit to process pool
            future = self.executor.submit(
                _run_iteration_worker,
                iteration,
                db_snapshot,
                parent.id,
                [insp.id for insp in inspirations],
            )

            return future

        except Exception as e:
            logger.error(f"Error submitting iteration {iteration}: {e}")
            return None
