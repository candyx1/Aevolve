from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

from .core import (
    LINEAGES,
    SKILLS,
    assign_local_embeddings,
    build_anchor_record,
    build_joint_bundles,
    build_protocol_fingerprint,
    extract_final_answer,
    iter_local_rows,
    parse_skill_annotation,
    read_jsonl,
    remove_near_duplicate_sources,
    source_from_row,
    stable_json_hash,
    static_filter,
    stratified_limit,
    summarize_trials,
    tagger_prompt,
    trial_key,
    write_jsonl,
)
from .schema import (
    AnchorBundle,
    AnchorRecord,
    BehaviorSummary,
    SkillAnnotation,
    SourceProblem,
    TargetTrial,
    TrialStatus,
)


PARSER_VERSION = "balanced_final_answer_math_verify_threadsafe_v2"


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("non-JSON YAML config requires PyYAML") from exc
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise TypeError("anchor config must be an object")
    return value


def _nested(config: Mapping[str, Any], *keys: str, default=None):
    value: Any = config
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def _extract_json(text: str) -> Mapping[str, Any]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            return value
    raise ValueError("response contains no JSON object")


def _chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
    thinking: bool,
    timeout: int,
) -> tuple[str, dict[str, int]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if seed is not None:
        body["seed"] = seed
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    message = payload["choices"][0]["message"]
    reasoning = str(message.get("reasoning_content") or "")
    content = str(message.get("content") or "")
    raw = reasoning + ("\n" if reasoning and content else "") + content
    usage = payload.get("usage") or {}
    return raw, {
        key: int(usage.get(key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def _verify_equivalent(gold: str, prediction: str) -> tuple[TrialStatus, str | None]:
    try:
        from math_verify import parse, verify
    except ImportError as exc:
        raise RuntimeError("math-verify is required for anchor construction") from exc
    try:
        # math-verify's default parser timeout uses signal.alarm(), which is only
        # legal in Python's main thread. Anchor screening intentionally grades
        # responses in a ThreadPoolExecutor, so disable that internal timeout.
        # HTTP generation still has its own bounded timeout.
        left = parse(
            gold if gold.startswith("$") else f"${gold}$", parsing_timeout=None
        )
        right = parse(
            prediction if prediction.startswith("$") else f"${prediction}$",
            parsing_timeout=None,
        )
        if not left or not right:
            return TrialStatus.UNRESOLVED, "empty_parse_result"
        return (
            TrialStatus.CORRECT if bool(verify(left, right)) else TrialStatus.INCORRECT
        ), None
    except Exception as exc:
        return TrialStatus.UNRESOLVED, f"{type(exc).__name__}:{exc}"[:500]


def _regrade_trial(
    trial: TargetTrial, source: SourceProblem, fingerprint: str
) -> TargetTrial:
    answer, method, extraction_reason = extract_final_answer(trial.raw_response)
    if answer is None:
        status = TrialStatus.PROTOCOL_FAILED
        judge_method = None
        judge_reason = extraction_reason
    else:
        status, judge_reason = _verify_equivalent(source.gold_answer, answer)
        judge_method = "MATH_VERIFY"
    return trial.model_copy(
        update={
            "protocol_fingerprint": fingerprint,
            "extracted_answer": answer,
            "extraction_method": method,
            "status": status,
            "judge_method": judge_method,
            "judge_reason": judge_reason,
        }
    )


def _behavior_diagnostics(
    trials: Sequence[TargetTrial], summaries: Sequence[BehaviorSummary]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "trial_statuses": dict(Counter(row.status.value for row in trials)),
        "judge_reasons": dict(
            Counter(row.judge_reason or "NONE" for row in trials).most_common(20)
        ),
        "mastery_tiers": dict(
            Counter(row.mastery_tier.value for row in summaries)
        ),
        "anchor_eligible": sum(row.anchor_eligible for row in summaries),
        "problem_count": len(summaries),
    }


def _write_behavior_outputs(
    *,
    trials: Sequence[TargetTrial],
    summaries: Sequence[BehaviorSummary],
    trial_output: Path,
    summary_output: Path,
    protocol: Mapping[str, Any],
) -> None:
    write_jsonl(trial_output, trials)
    write_jsonl(summary_output, summaries)
    protocol_path = summary_output.parent / "target_protocol.json"
    protocol_path.write_text(
        json.dumps(dict(protocol), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    diagnostics = _behavior_diagnostics(trials, summaries)
    (summary_output.parent / "behavior_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _cmd_regrade(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    """Re-run extraction and grading over cached raw generations, with no API calls."""
    sources = {row.problem_id: row for row in read_jsonl(args.input, SourceProblem)}
    cached = read_jsonl(args.trial_cache, TargetTrial)
    protocol_path = args.protocol or args.summary_output.parent / "target_protocol.json"
    if not protocol_path.exists():
        raise FileNotFoundError(f"target protocol not found: {protocol_path}")
    prior_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    old_fingerprint = str(prior_protocol.get("fingerprint", ""))
    seeds = tuple(
        args.seeds
        or _nested(config, "target", "seeds", default=[101, 211, 307, 401])
    )
    if len(seeds) != 4:
        raise ValueError("anchor regrading requires exactly four fixed seeds")
    protocol = {
        key: prior_protocol.get(key)
        for key in (
            "model",
            "checkpoint_revision",
            "chat_template_hash",
            "prompt_template_hash",
            "enable_thinking",
            "temperature",
            "top_p",
            "max_tokens",
        )
    }
    protocol["parser_version"] = PARSER_VERSION
    fingerprint = build_protocol_fingerprint(protocol)
    by_slot = {
        (row.problem_id, row.trial_index, row.seed): row
        for row in cached
        if row.problem_id in sources
    }
    missing = [
        f"{problem_id}:{index}:{seed}"
        for problem_id in sources
        for index, seed in enumerate(seeds)
        if (problem_id, index, seed) not in by_slot
    ]
    if missing:
        raise RuntimeError(
            f"cannot regrade incomplete raw cache: {len(missing)} trial(s) missing; "
            f"first={missing[:8]}"
        )
    regraded: list[TargetTrial] = []
    summaries: list[BehaviorSummary] = []
    for problem_id, source in sources.items():
        problem_trials = [
            _regrade_trial(by_slot[(problem_id, index, seed)], source, fingerprint)
            for index, seed in enumerate(seeds)
        ]
        regraded.extend(problem_trials)
        summaries.append(summarize_trials(problem_id, fingerprint, problem_trials))
    output_cache = args.output_trial_cache or args.trial_cache
    output_protocol = protocol | {
        "fingerprint": fingerprint,
        "endpoints": prior_protocol.get("endpoints", []),
        "regraded_without_model_calls": True,
        "regraded_from_protocol_fingerprint": old_fingerprint,
    }
    _write_behavior_outputs(
        trials=regraded,
        summaries=summaries,
        trial_output=output_cache,
        summary_output=args.summary_output,
        protocol=output_protocol,
    )
    diagnostics = _behavior_diagnostics(regraded, summaries)
    print(
        "regraded cached target responses without API calls: "
        f"eligible={diagnostics['anchor_eligible']}/{len(summaries)}; "
        f"statuses={diagnostics['trial_statuses']}; fingerprint={fingerprint}"
    )


def _cmd_ingest(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    rows: Sequence[Mapping[str, Any]]
    if args.input:
        rows = list(iter_local_rows(args.input))
        dataset = args.dataset_id or "local/MATH_train"
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("install datasets or provide --input") from exc
        dataset = args.dataset_id or _nested(
            config, "source", "dataset_id", default="qwedsacf/competition_math"
        )
        rows = list(load_dataset(dataset, split="train", revision=args.revision))
    output = [
        source_from_row(row, index, dataset=dataset, split="train")
        for index, row in enumerate(rows)
    ]
    write_jsonl(args.output, output)
    print(f"ingested {len(output)} MATH train rows -> {args.output}")


def _cmd_filter(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    rows = read_jsonl(args.input, SourceProblem)
    accepted: list[SourceProblem] = []
    reasons: Counter[str] = Counter()
    for row in rows:
        ok, failures = static_filter(row)
        if ok:
            status, reason = _verify_equivalent(row.gold_answer, row.gold_answer)
            if status is TrialStatus.CORRECT:
                accepted.append(row)
            else:
                reasons[f"gold_unresolved:{reason}"] += 1
        else:
            reasons.update(failures)
    accepted_before_leakage = len(accepted)
    leakage_removed: list[str] = []
    if args.exclude_dataset:
        heldout_rows = read_jsonl(args.exclude_dataset)
        heldout = [
            str(row.get("input", row.get("problem", row.get("question", ""))))
            for row in heldout_rows
        ]
        accepted, leakage_removed = remove_near_duplicate_sources(
            accepted, heldout, args.max_heldout_cosine
        )
    limit = (
        args.limit
        if args.limit is not None
        else int(_nested(config, "pilot", "screen_limit", default=480))
    )
    accepted = stratified_limit(accepted, limit, args.seed)
    write_jsonl(args.output, accepted)
    report = {
        "input": len(rows),
        "accepted_before_gold_and_leakage": accepted_before_leakage,
        "heldout_near_duplicates_removed": len(leakage_removed),
        "heldout_near_duplicate_ids": leakage_removed,
        "written": len(accepted),
        "limit": limit,
        "rejections": dict(reasons),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"static filter wrote {len(accepted)} rows -> {args.output}")


def _endpoint_values(values: Sequence[str] | None, fallback: str) -> list[str]:
    expanded = [
        piece.strip()
        for value in (values or [fallback])
        for piece in value.split(",")
        if piece.strip()
    ]
    if not expanded:
        raise ValueError("at least one endpoint is required")
    return expanded


def _cmd_screen(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    rows = read_jsonl(args.input, SourceProblem)
    endpoints = _endpoint_values(
        args.target_base_url,
        _nested(config, "target", "base_url", default="http://127.0.0.1:8010/v1"),
    )
    seeds = tuple(
        args.seeds or _nested(config, "target", "seeds", default=[101, 211, 307, 401])
    )
    if len(seeds) != 4:
        raise ValueError("anchor screening requires exactly four fixed seeds")
    model = args.model or _nested(config, "target", "model", default="Qwen3-14B-anchor")
    temperature = float(_nested(config, "target", "temperature", default=0.6))
    top_p = float(_nested(config, "target", "top_p", default=0.95))
    max_tokens = args.max_tokens or int(
        _nested(config, "target", "max_tokens", default=6144)
    )
    protocol = {
        "model": model,
        "checkpoint_revision": args.checkpoint_revision,
        "chat_template_hash": "vllm_qwen_enable_thinking_true",
        "prompt_template_hash": stable_json_hash("MATH_ANCHOR_FINAL_ANSWER_v1"),
        "enable_thinking": True,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "parser_version": PARSER_VERSION,
    }
    fingerprint = build_protocol_fingerprint(protocol)
    cached_rows = (
        read_jsonl(args.trial_cache, TargetTrial) if args.trial_cache.exists() else []
    )
    cache = {trial_key(row): row for row in cached_rows}
    jobs = []
    for row in rows:
        for index, seed in enumerate(seeds):
            key = (row.problem_id, fingerprint, index, seed)
            if key not in cache:
                jobs.append((row, index, seed, endpoints[index % len(endpoints)]))
    print(
        f"screening target anchors: {len(cache)} cached trial rows, {len(jobs)} remaining; endpoints={len(endpoints)}"
    )
    args.trial_cache.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(job) -> TargetTrial:
        row, index, seed, endpoint = job
        prompt = f"Solve the following mathematics problem carefully.\n\n{row.problem}\n\nAfter completing your reasoning, end with exactly:\nFINAL_ANSWER: \\boxed{{your final answer}}"
        started = time.perf_counter()
        try:
            raw, usage = _chat(
                endpoint,
                args.api_key,
                model,
                prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed,
                thinking=True,
                timeout=args.timeout,
            )
        except Exception as exc:
            return TargetTrial(
                problem_id=row.problem_id,
                protocol_fingerprint=fingerprint,
                trial_index=index,
                seed=seed,
                raw_response="",
                extracted_answer=None,
                extraction_method=None,
                status=TrialStatus.PROTOCOL_FAILED,
                judge_method=None,
                judge_reason=f"request_failed:{type(exc).__name__}:{exc}"[:500],
                latency_seconds=time.perf_counter() - started,
                usage={},
            )
        answer, method, reason = extract_final_answer(raw)
        if answer is None:
            status, judge_reason = TrialStatus.PROTOCOL_FAILED, reason
        else:
            status, judge_reason = _verify_equivalent(row.gold_answer, answer)
        return TargetTrial(
            problem_id=row.problem_id,
            protocol_fingerprint=fingerprint,
            trial_index=index,
            seed=seed,
            raw_response=raw,
            extracted_answer=answer,
            extraction_method=method,
            status=status,
            judge_method="MATH_VERIFY" if answer else None,
            judge_reason=judge_reason,
            latency_seconds=time.perf_counter() - started,
            usage=usage,
        )

    completed = 0
    with (
        args.trial_cache.open("a", encoding="utf-8") as handle,
        ThreadPoolExecutor(
            max_workers=max(1, len(endpoints) * args.workers_per_endpoint)
        ) as executor,
    ):
        futures = [executor.submit(evaluate, job) for job in jobs]
        for future in as_completed(futures):
            trial = future.result()
            cache[trial_key(trial)] = trial
            handle.write(trial.model_dump_json() + "\n")
            handle.flush()
            completed += 1
            if completed % 25 == 0 or completed == len(jobs):
                print(f"screened {completed}/{len(jobs)} missing trials")
    summaries = []
    for row in rows:
        trials = [
            cache[(row.problem_id, fingerprint, index, seed)]
            for index, seed in enumerate(seeds)
        ]
        summaries.append(summarize_trials(row.problem_id, fingerprint, trials))
    selected_trials = [
        cache[(row.problem_id, fingerprint, index, seed)]
        for row in rows
        for index, seed in enumerate(seeds)
    ]
    write_jsonl(args.summary_output, summaries)
    protocol_path = args.summary_output.parent / "target_protocol.json"
    regrade_provenance: dict[str, Any] = {}
    if protocol_path.exists():
        prior_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if prior_protocol.get("fingerprint") == fingerprint:
            regrade_provenance = {
                key: prior_protocol[key]
                for key in (
                    "regraded_without_model_calls",
                    "regraded_from_protocol_fingerprint",
                )
                if key in prior_protocol
            }
    protocol_path.write_text(
        json.dumps(
            protocol
            | regrade_provenance
            | {"fingerprint": fingerprint, "endpoints": endpoints},
            indent=2,
        ),
        encoding="utf-8",
    )
    counts = Counter(row.mastery_tier.value for row in summaries)
    diagnostics = _behavior_diagnostics(selected_trials, summaries)
    (args.summary_output.parent / "behavior_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"target summary -> {args.summary_output}; tiers={dict(counts)}; fingerprint={fingerprint}"
    )


def _cmd_tag(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    sources = {row.problem_id: row for row in read_jsonl(args.input, SourceProblem)}
    behavior = {
        row.problem_id: row for row in read_jsonl(args.behavior, BehaviorSummary)
    }
    eligible = [
        sources[key]
        for key, row in behavior.items()
        if row.anchor_eligible and key in sources
    ]
    if not eligible:
        diagnostics_path = args.behavior.parent / "behavior_diagnostics.json"
        detail = (
            diagnostics_path.read_text(encoding="utf-8")
            if diagnostics_path.exists()
            else "behavior diagnostics unavailable"
        )
        raise RuntimeError(
            "no anchor-eligible target behaviors; refusing empty skill tagging. "
            f"Inspect {diagnostics_path}. Diagnostics: {detail[:1000]}"
        )
    endpoints = _endpoint_values(
        args.tagger_base_url,
        _nested(
            config, "skill_tagging", "base_url", default="http://127.0.0.1:8010/v1"
        ),
    )
    model = args.model or _nested(
        config, "skill_tagging", "model", default="Qwen3-14B-anchor"
    )
    # Keep the primary-prompt fingerprint backward-compatible: cached valid v1
    # annotations remain valid. The repair strategy only applies after a v1
    # response has already failed strict schema validation.
    tagger_protocol = {
        "schema": "SKILL_ANNOTATION_v1",
        "taxonomy": SKILLS,
        "model": model,
        "checkpoint_revision": args.checkpoint_revision,
        "thinking": False,
        "max_tokens": args.max_tokens,
    }
    tagger_fingerprint = stable_json_hash(tagger_protocol)
    protocol_path = args.output.parent / "skill_tagging_protocol.json"
    if args.output.exists() and protocol_path.exists():
        prior = json.loads(protocol_path.read_text(encoding="utf-8"))
        if prior.get("fingerprint") != tagger_fingerprint:
            raise RuntimeError(
                "skill tag cache protocol changed; choose a new anchor root"
            )
    protocol_path.write_text(
        json.dumps(
            tagger_protocol
            | {
                "fingerprint": tagger_fingerprint,
                "repair_strategy": "validation_error_feedback_v2",
                "max_attempts": 2,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    cached_rows = (
        read_jsonl(args.output, SkillAnnotation) if args.output.exists() else []
    )
    cache = {row.problem_id: row for row in cached_rows}
    jobs = [
        (row, endpoints[index % len(endpoints)])
        for index, row in enumerate(eligible)
        if row.problem_id not in cache
    ]
    print(f"skill tagging: {len(cache)} cached, {len(jobs)} remaining eligible rows")

    def tag(job) -> SkillAnnotation:
        row, endpoint = job
        raw = ""
        prompt = tagger_prompt(row)
        for attempt in range(2):
            raw, _ = _chat(
                endpoint,
                args.api_key,
                model,
                prompt,
                temperature=0.0,
                top_p=1.0,
                max_tokens=args.max_tokens,
                seed=None,
                thinking=False,
                timeout=args.timeout,
            )
            try:
                return parse_skill_annotation(row.problem_id, raw, _extract_json(raw))
            except Exception as exc:
                if attempt == 1:
                    raise
                prompt = (
                    tagger_prompt(row)
                    + "\n\nYour previous response failed strict validation with: "
                    + f"{type(exc).__name__}: {exc}.\n"
                    + "Return a corrected JSON object only. required_skills must "
                    + "contain exactly these six skill_id values once each: "
                    + ", ".join(SKILLS)
                    + ". Do not omit skills judged unnecessary; include them with "
                    + "necessary=false and a calibrated confidence. Previous response:\n"
                    + raw[-6000:]
                )
        raise AssertionError("unreachable")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failures: list[dict[str, str]] = []
    with (
        args.output.open("a", encoding="utf-8") as handle,
        ThreadPoolExecutor(
            max_workers=max(1, len(endpoints) * args.workers_per_endpoint)
        ) as executor,
    ):
        futures = {executor.submit(tag, job): job[0].problem_id for job in jobs}
        for future in as_completed(futures):
            problem_id = futures[future]
            try:
                annotation = future.result()
            except Exception as exc:
                print(f"tag failed {problem_id}: {type(exc).__name__}:{exc}")
                failures.append(
                    {
                        "problem_id": problem_id,
                        "error": f"{type(exc).__name__}:{exc}"[:1000],
                    }
                )
                continue
            cache[problem_id] = annotation
            handle.write(annotation.model_dump_json() + "\n")
            handle.flush()
            completed += 1
            if completed % 20 == 0 or completed == len(jobs):
                print(f"tagged {completed}/{len(jobs)}")
    write_jsonl(args.output.parent / "skill_annotation_failures.jsonl", failures)
    eligible_ids = {row.problem_id for row in eligible}
    usable = sum(problem_id in eligible_ids for problem_id in cache)
    print(
        f"skill annotations -> {args.output}; usable={usable}/{len(eligible)}; "
        f"failed={len(failures)}"
    )


def _cmd_pools(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    sources = {row.problem_id: row for row in read_jsonl(args.source, SourceProblem)}
    behaviors = {
        row.problem_id: row for row in read_jsonl(args.behavior, BehaviorSummary)
    }
    annotations = {
        row.problem_id: row for row in read_jsonl(args.skills, SkillAnnotation)
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    union: dict[str, AnchorRecord] = {}
    summary = {"schema_version": 1, "lineages": {}}
    fingerprint_rows: dict[str, dict[str, list[str]]] = {}
    for lineage, (skill_a, skill_b) in LINEAGES.items():
        lineage_dir = args.output_dir / lineage
        lineage_dir.mkdir(exist_ok=True)
        pools = {}
        fingerprint_rows[lineage] = {}
        for role, positive, forbidden in (
            ("A", skill_a, {skill_b}),
            ("B", skill_b, {skill_a}),
        ):
            records = (
                [
                    record
                    for key, source in sources.items()
                    if (
                        record := build_anchor_record(
                            source,
                            behaviors.get(key),
                            annotations.get(key),
                            positive,
                            forbidden,
                        )
                    )
                    is not None
                ]
                if behaviors and annotations
                else []
            )
            records = assign_local_embeddings(
                records,
                clusters=args.clusters,
                max_cosine=args.max_near_duplicate_cosine,
                seed=args.seed,
            )
            write_jsonl(lineage_dir / f"{role}.jsonl", records)
            pools[role] = {
                "skill": positive,
                "total": len(records),
                "primary": sum(
                    row.behavior.mastery_tier.value == "PRIMARY" for row in records
                ),
                "clusters": len({row.embedding_cluster for row in records}),
            }
            for row in records:
                union.setdefault(row.problem_id, row)
            fingerprint_rows[lineage][role] = [
                stable_json_hash(row.model_dump(mode="json")) for row in records
            ]
        summary["lineages"][lineage] = pools
    write_jsonl(args.output_dir.parent / "anchor_records.jsonl", union.values())
    summary["pool_fingerprint"] = stable_json_hash(fingerprint_rows)
    (args.output_dir / "pool_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    insufficient = [
        f"{lineage}:{role}={row['total']}"
        for lineage, roles in summary["lineages"].items()
        for role, row in roles.items()
        if row["total"] < 2
    ]
    if insufficient:
        raise RuntimeError(
            "atomic anchor pools cannot form 2+2 bundles: "
            + ", ".join(insufficient)
            + "; inspect behavior_diagnostics.json and skill annotations"
        )


def _cmd_bundles(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    report = json.loads(
        (args.pool_dir / "pool_report.json").read_text(encoding="utf-8")
    )
    fingerprint = str(report["pool_fingerprint"])
    # Every bundle consumes two anchors per role. With the audited maximum reuse
    # of two, at least bundle_count distinct anchors are necessary per role.
    minimum_unique = max(2, args.bundle_count)
    insufficient = [
        f"{lineage}:{role}={int(report['lineages'][lineage][role]['total'])}<{minimum_unique}"
        for lineage in LINEAGES
        for role in ("A", "B")
        if int(report["lineages"][lineage][role]["total"]) < minimum_unique
    ]
    if insufficient:
        raise RuntimeError(
            "refusing bundle construction because the max-reuse=2 capacity is "
            "insufficient: "
            + ", ".join(insufficient)
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_bundles = []
    for index, lineage in enumerate(LINEAGES):
        a_pool = read_jsonl(args.pool_dir / lineage / "A.jsonl", AnchorRecord)
        b_pool = read_jsonl(args.pool_dir / lineage / "B.jsonl", AnchorRecord)
        bundles = build_joint_bundles(
            lineage,
            a_pool,
            b_pool,
            count=args.bundle_count,
            seed=args.seed + index * 1009,
            pool_fingerprint=fingerprint,
        )
        write_jsonl(args.output_dir / f"{lineage}.jsonl", bundles)
        all_bundles.extend(bundles)
    manifest = {
        "schema_version": 1,
        "frozen": True,
        "selector_version": "anchor_selector_v1",
        "pool_fingerprint": fingerprint,
        "bundle_count": len(all_bundles),
        "bundles_per_lineage": args.bundle_count,
        "selection_seed": args.seed,
        "evaluation_bundles_per_program": args.evaluation_bundles_per_program,
        "manifest_fingerprint": stable_json_hash(
            [row.model_dump(mode="json") for row in all_bundles]
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"froze {len(all_bundles)} bundles -> {args.output_dir}")


def run_preflight(
    anchor_root: Path,
    *,
    formal: bool = False,
    heldout_dataset: Path | None = None,
) -> dict[str, Any]:
    failures = []
    warnings = []
    records_path = anchor_root / "anchor_records.jsonl"
    bundle_dir = anchor_root / "bundles"
    pool_dir = anchor_root / "atomic_pools"
    protocol_path = anchor_root / "target_protocol.json"
    for path in (
        records_path,
        bundle_dir / "manifest.json",
        pool_dir / "pool_report.json",
        protocol_path,
    ):
        if not path.exists():
            failures.append(f"missing:{path}")
    if failures:
        return {
            "passed": False,
            "formal": formal,
            "failures": failures,
            "warnings": warnings,
        }
    records = {row.problem_id: row for row in read_jsonl(records_path, AnchorRecord)}
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("frozen") is not True:
        failures.append("bundle_manifest_not_frozen")
    all_bundle_rows = []
    global_reuse: Counter[tuple[str, str]] = Counter()
    bundles_per_lineage = int(manifest.get("bundles_per_lineage", 0))
    min_total, min_primary, min_clusters = (
        (40, 24, 4)
        if formal
        else (max(2, bundles_per_lineage), 0, 2)
    )
    for lineage, (skill_a, skill_b) in LINEAGES.items():
        bundles = read_jsonl(bundle_dir / f"{lineage}.jsonl", AnchorBundle)
        all_bundle_rows.extend(bundles)
        if len(bundles) < (8 if formal else 2):
            failures.append(f"{lineage}:insufficient_bundles:{len(bundles)}")
        for role, positive, forbidden in (
            ("A", skill_a, skill_b),
            ("B", skill_b, skill_a),
        ):
            pool = read_jsonl(pool_dir / lineage / f"{role}.jsonl", AnchorRecord)
            primary = sum(row.behavior.mastery_tier.value == "PRIMARY" for row in pool)
            clusters = len({row.embedding_cluster for row in pool})
            if len(pool) < min_total:
                failures.append(f"{lineage}:{role}:support={len(pool)}<{min_total}")
            elif not formal and len(pool) < 8:
                warnings.append(
                    f"{lineage}:{role}:thin_pilot_support={len(pool)}; "
                    "suitable for framework validation, not a formal result"
                )
            if primary < min_primary:
                failures.append(f"{lineage}:{role}:primary={primary}<{min_primary}")
            if clusters < min_clusters:
                failures.append(f"{lineage}:{role}:clusters={clusters}<{min_clusters}")
            for row in pool:
                if (
                    row.source_problem.source_split != "train"
                    or row.source_problem.level not in {3, 4}
                ):
                    failures.append(f"{row.problem_id}:invalid_source_split_or_level")
                if not row.behavior.all_resolved or row.behavior.num_protocol_failed:
                    failures.append(f"{row.problem_id}:unstable_behavior")
                confidences = {
                    x.skill_id: x.confidence
                    for x in row.skill_annotation.required_skills
                    if x.necessary
                }
                if (
                    confidences.get(positive, 0.0) < 0.8
                    or confidences.get(forbidden, 0.0) > 0.2
                ):
                    failures.append(f"{row.problem_id}:not_atomic_{positive}_only")
        for bundle in bundles:
            global_reuse.update((lineage, item) for item in bundle.all_anchor_ids)
            if any(item not in records for item in bundle.all_anchor_ids):
                failures.append(f"{bundle.bundle_id}:unknown_anchor")
            if bundle.pool_fingerprint != manifest.get("pool_fingerprint"):
                failures.append(f"{bundle.bundle_id}:pool_fingerprint_mismatch")
        expected = build_joint_bundles(
            lineage,
            read_jsonl(pool_dir / lineage / "A.jsonl", AnchorRecord),
            read_jsonl(pool_dir / lineage / "B.jsonl", AnchorRecord),
            count=int(manifest.get("bundles_per_lineage", 0)),
            seed=int(manifest.get("selection_seed", 0))
            + list(LINEAGES).index(lineage) * 1009,
            pool_fingerprint=str(manifest.get("pool_fingerprint", "")),
        )
        if bundles != expected:
            failures.append(f"{lineage}:bundle_reproducibility_failed")
    overused = [
        f"{lineage}:{item}:{count}"
        for (lineage, item), count in global_reuse.items()
        if count > 2
    ]
    if overused:
        failures.append("anchor_reuse_above_2:" + ",".join(sorted(overused)[:12]))
    actual_manifest_fingerprint = stable_json_hash(
        [row.model_dump(mode="json") for row in all_bundle_rows]
    )
    if actual_manifest_fingerprint != manifest.get("manifest_fingerprint"):
        failures.append("bundle_manifest_content_hash_mismatch")
    protocol_fingerprint = json.loads(protocol_path.read_text(encoding="utf-8")).get(
        "fingerprint"
    )
    if any(
        row.behavior.protocol_fingerprint != protocol_fingerprint
        for row in records.values()
    ):
        failures.append("anchor_behavior_protocol_fingerprint_mismatch")
    if heldout_dataset is not None:
        heldout_rows = read_jsonl(heldout_dataset)
        heldout = [
            str(row.get("input", row.get("problem", row.get("question", ""))))
            for row in heldout_rows
        ]
        _, leaked = remove_near_duplicate_sources(
            [row.source_problem for row in records.values()], heldout, 0.92
        )
        if leaked:
            failures.append(
                "anchor_heldout_near_duplicate:" + ",".join(sorted(leaked)[:12])
            )
    return {
        "schema_version": 1,
        "passed": not failures,
        "formal": formal,
        "failures": sorted(set(failures)),
        "warnings": warnings,
        "anchor_count": len(records),
        "bundle_manifest_fingerprint": manifest.get("manifest_fingerprint"),
        "target_protocol_fingerprint": protocol_fingerprint,
    }


def _cmd_preflight(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    result = run_preflight(
        args.anchor_root,
        formal=args.formal,
        heldout_dataset=args.heldout_dataset,
    )
    path = args.anchor_root / "preflight.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


def _cmd_report(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    preflight = json.loads(
        (args.anchor_root / "preflight.json").read_text(encoding="utf-8")
    )
    pools = json.loads(
        (args.anchor_root / "atomic_pools" / "pool_report.json").read_text(
            encoding="utf-8"
        )
    )
    lines = [
        "# MATH L3–L4 Stable-Correct Anchor Pool",
        "",
        f"- Preflight: **{'PASS' if preflight['passed'] else 'FAIL'}**",
        f"- Anchor records: {preflight.get('anchor_count', 0)}",
        f"- Target protocol: `{preflight.get('target_protocol_fingerprint')}`",
        "",
        "## Atomic support",
        "",
        "| Lineage | Role | Skill | Total | Primary | Clusters |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for lineage, roles in pools["lineages"].items():
        for role, row in roles.items():
            lines.append(
                f"| {lineage} | {role} | {row['skill']} | {row['total']} | {row['primary']} | {row['clusters']} |"
            )
    if preflight["failures"]:
        lines += ["", "## Failures", ""] + [
            f"- {value}" for value in preflight["failures"]
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report -> {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build stable-correct MATH L3/L4 atomic anchor bundles."
    )
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest-math")
    p.add_argument("--input", type=Path)
    p.add_argument("--dataset-id")
    p.add_argument("--revision")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=_cmd_ingest)
    p = sub.add_parser("static-filter")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-dataset", type=Path)
    p.add_argument("--max-heldout-cosine", type=float, default=0.92)
    p.set_defaults(func=_cmd_filter)
    p = sub.add_parser("screen-target")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--trial-cache", type=Path, required=True)
    p.add_argument("--summary-output", type=Path, required=True)
    p.add_argument("--target-base-url", action="append")
    p.add_argument("--model")
    p.add_argument("--api-key", default="dummy")
    p.add_argument("--checkpoint-revision", default="local")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--seeds", type=int, nargs=4)
    p.add_argument("--workers-per-endpoint", type=int, default=8)
    p.add_argument("--timeout", type=int, default=900)
    p.set_defaults(func=_cmd_screen)
    p = sub.add_parser("regrade-target")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--trial-cache", type=Path, required=True)
    p.add_argument("--output-trial-cache", type=Path)
    p.add_argument("--summary-output", type=Path, required=True)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--seeds", type=int, nargs=4)
    p.set_defaults(func=_cmd_regrade)
    p = sub.add_parser("tag-skills")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--behavior", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tagger-base-url", action="append")
    p.add_argument("--model")
    p.add_argument("--api-key", default="dummy")
    p.add_argument("--checkpoint-revision", default="local")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--workers-per-endpoint", type=int, default=4)
    p.add_argument("--timeout", type=int, default=300)
    p.set_defaults(func=_cmd_tag)
    p = sub.add_parser("build-pools")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--behavior", type=Path, required=True)
    p.add_argument("--skills", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--clusters", type=int, default=8)
    p.add_argument("--max-near-duplicate-cosine", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_pools)
    p = sub.add_parser("build-bundles")
    p.add_argument("--pool-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bundle-count", type=int, default=4)
    p.add_argument("--evaluation-bundles-per-program", type=int, default=2)
    p.add_argument("--seed", type=int, default=1000)
    p.set_defaults(func=_cmd_bundles)
    p = sub.add_parser("preflight")
    p.add_argument("--anchor-root", type=Path, required=True)
    p.add_argument("--heldout-dataset", type=Path)
    p.add_argument("--formal", action="store_true")
    p.set_defaults(func=_cmd_preflight)
    p = sub.add_parser("report")
    p.add_argument("--anchor-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=_cmd_report)
    args = parser.parse_args()
    config = _load_config(args.config)
    args.func(args, config)


if __name__ == "__main__":
    main()
