from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path

from .v1_topk import export_top_k, run_top_k_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export OpenEvolve Top-K legal datasets and optionally run isolated "
            "fine-tuning plus held-out evaluation for every candidate."
        )
    )
    parser.add_argument("--search-output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--finetune-command-template",
        help=(
            "Argv-style command template. Available fields: {dataset_path}, "
            "{adapter_output_dir}, {evaluation_output_path}, {rank}, "
            "{program_id}, {top_k_dir}, {search_output}, "
            "{heldout_dataset_path}, {baseline_results_path}."
        ),
    )
    parser.add_argument("--evaluation-command-template")
    parser.add_argument("--finetune-conda-env")
    parser.add_argument("--evaluation-conda-env")
    parser.add_argument(
        "--base-model",
        type=Path,
        help="Use the built-in LoRA trainer/evaluator with this local target-model path.",
    )
    parser.add_argument("--verifier-api-base", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--verifier-model", default="qwen-verifier")
    parser.add_argument(
        "--verifier-api-key", default=os.environ.get("AEVOLVE_VERIFIER_API_KEY", "dummy")
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument(
        "--conda-executable", default=os.environ.get("CONDA_EXE", "conda")
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if bool(args.finetune_command_template) != bool(args.evaluation_command_template):
        parser.error(
            "--finetune-command-template and --evaluation-command-template must be supplied together"
        )
    if args.base_model and not args.finetune_command_template:
        base_model = shlex.quote(str(args.base_model.expanduser().resolve()))
        args.finetune_command_template = (
            "python -m Aevolve.train_v1_lora "
            f"--base-model {base_model} --epochs {args.epochs} "
            "--dataset {dataset_path} --output {adapter_output_dir}"
        )
        args.evaluation_command_template = (
            "python -m Aevolve.evaluate_v1_finetuned "
            f"--base-model {base_model} "
            "--adapter {adapter_output_dir} "
            "--heldout-dataset {heldout_dataset_path} "
            "--baseline-results {baseline_results_path} "
            "--output {evaluation_output_path} "
            f"--verifier-api-base {shlex.quote(args.verifier_api_base)} "
            f"--verifier-model {shlex.quote(args.verifier_model)} "
            f"--verifier-api-key {shlex.quote(args.verifier_api_key)}"
        )

    candidates = export_top_k(
        args.search_output, top_k=args.top_k, output_dir=args.output_dir
    )
    if not args.finetune_command_template:
        payload = {
            "status": "exported",
            "top_k": [candidate.to_dict() for candidate in candidates],
        }
    else:
        payload = run_top_k_finetuning(
            candidates,
            finetune_command_template=args.finetune_command_template,
            evaluation_command_template=args.evaluation_command_template,
            finetune_conda_env=args.finetune_conda_env,
            evaluation_conda_env=args.evaluation_conda_env,
            conda_executable=args.conda_executable,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
