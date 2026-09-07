from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .v1_schema import WeaknessEditProgram, v1_fingerprint


@dataclass(frozen=True, slots=True)
class TopKCandidate:
    rank: int
    program_id: str
    phenotype_fingerprint: str
    static_score: float
    baseline_accuracy: float
    edited_accuracy: float
    trace_path: Path
    dataset_path: Path
    program: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "program_id": self.program_id,
            "phenotype_fingerprint": self.phenotype_fingerprint,
            "static_score": self.static_score,
            "static_metric": "combined_score",
            "baseline_accuracy": self.baseline_accuracy,
            "edited_accuracy": self.edited_accuracy,
            "trace_path": str(self.trace_path),
            "dataset_path": str(self.dataset_path),
            "program": dict(self.program),
        }


def export_top_k(
    search_output: str | Path,
    *,
    top_k: int,
    output_dir: str | Path | None = None,
) -> tuple[TopKCandidate, ...]:
    """Rank successful evaluations and persist their exact accepted datasets.

    Fitness is always recomputed from per-sample target verdicts. This also makes
    the exporter safe for old runs whose ``combined_score`` used the opposite sign.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    root = Path(search_output).expanduser().resolve()
    destination = (
        Path(output_dir).expanduser().resolve() if output_dir else root / "top_k"
    )
    destination.mkdir(parents=True, exist_ok=True)

    by_phenotype: dict[str, tuple[float, Path, Mapping[str, Any]]] = {}
    pattern = "openevolve/**/editor_traces/*.stage3.json"
    rejection_counts = {
        "invalid_json_or_schema": 0,
        "generation_or_gate_incomplete": 0,
        "kbu_boundary_gate_failed": 0,
        "missing_or_misaligned_target_evaluations": 0,
    }
    for path in sorted(root.glob(pattern)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            program = WeaknessEditProgram.from_dict(payload["program"])
            metrics = payload.get("metrics", {})
            if float(metrics.get("generation_complete", 0.0)) != 1.0:
                rejection_counts["generation_or_gate_incomplete"] += 1
                continue
            if "boundary_gate_passed" in metrics and float(metrics["boundary_gate_passed"]) != 1.0:
                rejection_counts["kbu_boundary_gate_failed"] += 1
                continue
            target_rows = payload.get("target_evaluations", [])
            accepted = [
                row
                for row in payload.get("traces", [])
                if row.get("edited")
                and (row.get("verification") or {}).get("legal", False)
            ]
            if not target_rows or len(accepted) != len(target_rows):
                rejection_counts["missing_or_misaligned_target_evaluations"] += 1
                continue
            score = float(metrics["combined_score"])
            fingerprint = v1_fingerprint(program)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            rejection_counts["invalid_json_or_schema"] += 1
            continue
        current = by_phenotype.get(fingerprint)
        if current is None or score > current[0]:
            by_phenotype[fingerprint] = (score, path, payload)

    ordered = sorted(
        by_phenotype.items(), key=lambda row: (-row[1][0], row[0])
    )[:top_k]
    if not ordered:
        found = len(list(root.glob(pattern)))
        raise RuntimeError(
            "no admissible Stage3 evaluations found under {}; found={} rejected={}. "
            "Inspect validity/KBU gates before rerunning Top-K export.".format(
                root, found, rejection_counts
            )
        )

    candidates: list[TopKCandidate] = []
    for rank, (fingerprint, (score, trace_path, payload)) in enumerate(ordered, 1):
        target_rows = payload["target_evaluations"]
        baseline_accuracy = sum(
            bool(row["baseline_verdict"]["correct"]) for row in target_rows
        ) / len(target_rows)
        edited_accuracy = sum(
            bool(row["edited_verdict"]["correct"]) for row in target_rows
        ) / len(target_rows)
        rank_dir = destination / f"rank_{rank:02d}_{fingerprint[:12]}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        records = _training_records(payload, fingerprint)
        dataset_path = rank_dir / "train.json"
        dataset_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (rank_dir / "train.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf-8",
        )
        (rank_dir / "program.json").write_text(
            json.dumps(payload["program"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        candidate = TopKCandidate(
            rank=rank,
            program_id=str(payload["program"]["program_id"]),
            phenotype_fingerprint=fingerprint,
            static_score=score,
            baseline_accuracy=baseline_accuracy,
            edited_accuracy=edited_accuracy,
            trace_path=trace_path,
            dataset_path=dataset_path,
            program=payload["program"],
        )
        candidates.append(candidate)
        (rank_dir / "static_result.json").write_text(
            json.dumps(candidate.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    manifest = {
        "schema_version": 1,
        "kind": "aevolve_top_k_static_search",
        "selection_metric": "combined_score",
        "selection_formula": "persisted evaluator combined_score after validity and KBU gates",
        "higher_is_better": True,
        "source_search_output": str(root),
        "requested_top_k": top_k,
        "exported_top_k": len(candidates),
        "candidates": [row.to_dict() for row in candidates],
    }
    (destination / "top_k_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return tuple(candidates)


def run_top_k_finetuning(
    candidates: Sequence[TopKCandidate],
    *,
    finetune_command_template: str,
    evaluation_command_template: str,
    finetune_conda_env: str | None = None,
    evaluation_conda_env: str | None = None,
    conda_executable: str = "conda",
) -> Mapping[str, Any]:
    """Run isolated fine-tuning/evaluation jobs and compare both rankings.

    The evaluation command must write JSON containing ``baseline_accuracy`` and
    ``finetuned_accuracy`` to ``{evaluation_output_path}``.
    """
    if not candidates:
        raise ValueError("at least one Top-K candidate is required")
    rows: list[dict[str, Any]] = []
    top_k_root = candidates[0].dataset_path.parent.parent
    top_k_manifest = json.loads(
        (top_k_root / "top_k_manifest.json").read_text(encoding="utf-8")
    )
    search_output = Path(top_k_manifest["source_search_output"]).resolve()
    heldout_path = search_output / "finetune_holdout.json"
    if not heldout_path.is_file():
        raise FileNotFoundError(f"fixed fine-tune holdout is missing: {heldout_path}")
    baseline_results_path = top_k_root / "baseline_evaluation.json"
    for candidate in candidates:
        rank_dir = candidate.dataset_path.parent
        adapter_dir = rank_dir / "finetuned_model"
        evaluation_path = rank_dir / "finetune_evaluation.json"
        values = {
            "rank": str(candidate.rank),
            "program_id": candidate.program_id,
            "dataset_path": str(candidate.dataset_path),
            "adapter_output_dir": str(adapter_dir),
            "evaluation_output_path": str(evaluation_path),
            "top_k_dir": str(top_k_root),
            "search_output": str(search_output),
            "heldout_dataset_path": str(heldout_path),
            "baseline_results_path": str(baseline_results_path),
        }
        _run_template(
            finetune_command_template,
            values,
            conda_env=finetune_conda_env,
            conda_executable=conda_executable,
        )
        _run_template(
            evaluation_command_template,
            values,
            conda_env=evaluation_conda_env,
            conda_executable=conda_executable,
        )
        if not evaluation_path.is_file():
            raise RuntimeError(
                f"evaluation command did not create {evaluation_path}"
            )
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        baseline = float(evaluation["baseline_accuracy"])
        finetuned = float(evaluation["finetuned_accuracy"])
        rows.append(
            {
                **candidate.to_dict(),
                "finetune_baseline_accuracy": baseline,
                "finetuned_accuracy": finetuned,
                "finetune_gain": finetuned - baseline,
                "evaluation_path": str(evaluation_path),
                "adapter_output_dir": str(adapter_dir),
            }
        )

    static_order = [row["program_id"] for row in rows]
    finetune_order = [
        row["program_id"]
        for row in sorted(rows, key=lambda value: -value["finetune_gain"])
    ]
    correlation = _spearman(
        [float(row["static_score"]) for row in rows],
        [float(row["finetune_gain"]) for row in rows],
    )
    summary = {
        "schema_version": 1,
        "kind": "aevolve_top_k_finetune_comparison",
        "static_metric": "combined_score",
        "finetune_metric": "finetuned_accuracy - baseline_accuracy",
        "static_order": static_order,
        "finetune_order": finetune_order,
        "same_order": static_order == finetune_order,
        "spearman_rank_correlation": correlation,
        "results": rows,
    }
    (top_k_root / "finetune_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _training_records(
    payload: Mapping[str, Any], phenotype_fingerprint: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    retained_problems: list[str] = []
    originals = {
        str(row.get("source_index_id")): str(
            (row.get("baseline_prediction") or {}).get("problem", "")
        )
        for row in payload.get("target_evaluations", [])
    }
    for trace in payload["traces"]:
        edited = trace.get("edited")
        verification = trace.get("verification")
        if not edited or not verification or not verification.get("legal", False):
            continue
        answer = str(edited.get("answer", "")).strip()
        solution = str(edited.get("solution", "")).strip()
        problem = str(edited.get("problem", "")).strip()
        source_id = str(trace["source_index_id"])
        original = originals.get(source_id, "")
        if original and _near_duplicate(problem, original):
            continue
        if any(_near_duplicate(problem, prior) for prior in retained_problems):
            continue
        retained_problems.append(problem)
        output = solution or f"The final answer is \\boxed{{{answer}}}."
        records.append(
            {
                "input": problem,
                "output": output,
                "answer": answer,
                "metadata": {
                    "source_index_id": source_id,
                    "program_id": str(payload["program"]["program_id"]),
                    "phenotype_fingerprint": phenotype_fingerprint,
                    "verifier_legal": True,
                },
            }
        )
    if not records:
        raise RuntimeError("selected Top-K trace contains no verifier-legal samples")
    return records


def _near_duplicate(left: str, right: str, threshold: float = 0.92) -> bool:
    def normalize(value: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())

    a, b = normalize(left), normalize(right)
    if not a or not b:
        return True
    return a == b or SequenceMatcher(None, a, b).ratio() >= threshold


def _run_template(
    template: str,
    values: Mapping[str, str],
    *,
    conda_env: str | None,
    conda_executable: str,
) -> None:
    args = [
        os.path.expandvars(os.path.expanduser(part.format_map(values)))
        for part in shlex.split(template)
    ]
    if not args:
        raise ValueError("command template is empty")
    if conda_env:
        args = [
            conda_executable,
            "run",
            "--no-capture-output",
            "-n",
            conda_env,
            *args,
        ]
    completed = subprocess.run(args, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Top-K command failed with exit code {completed.returncode}: {args[0]}"
        )


def _spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks)
    )
    left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left_ranks))
    right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right_ranks))
    if left_scale == 0.0 or right_scale == 0.0:
        return None
    return numerator / (left_scale * right_scale)


def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[cursor]]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[ordered[position]] = rank
        cursor = end
    return ranks
