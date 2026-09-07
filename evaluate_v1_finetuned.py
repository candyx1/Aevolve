from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .v1_editor import (
    EditorEndpoint,
    OpenAICompatibleVerifier,
    TargetPrediction,
    _extract_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Top-K LoRA adapter on the fixed held-out math set."
    )
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--heldout-dataset", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verifier-api-base", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--verifier-model", default="auto")
    parser.add_argument("--verifier-api-key", default="dummy")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    holdout = json.loads(args.heldout_dataset.read_text(encoding="utf-8"))
    samples = holdout["samples"]
    verifier = OpenAICompatibleVerifier(
        EditorEndpoint(
            args.verifier_api_base,
            args.verifier_model,
            args.verifier_api_key,
            180,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=args.device_map,
        trust_remote_code=True,
    )
    model.eval()

    if args.baseline_results.is_file():
        baseline_payload = json.loads(args.baseline_results.read_text(encoding="utf-8"))
        if baseline_payload.get("holdout_fingerprint") != holdout["fingerprint"]:
            raise RuntimeError("baseline cache belongs to a different fine-tune holdout")
    else:
        baseline_payload = _evaluate_model(
            model,
            tokenizer,
            samples,
            verifier,
            max_new_tokens=args.max_new_tokens,
        )
        baseline_payload["holdout_fingerprint"] = holdout["fingerprint"]
        baseline_payload["model"] = str(args.base_model)
        args.baseline_results.parent.mkdir(parents=True, exist_ok=True)
        args.baseline_results.write_text(
            json.dumps(baseline_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    finetuned_model = PeftModel.from_pretrained(model, str(args.adapter))
    finetuned_model.eval()
    finetuned_payload = _evaluate_model(
        finetuned_model,
        tokenizer,
        samples,
        verifier,
        max_new_tokens=args.max_new_tokens,
    )
    result = {
        "schema_version": 1,
        "kind": "aevolve_top_k_finetune_evaluation",
        "holdout_fingerprint": holdout["fingerprint"],
        "evaluated_samples": len(samples),
        "baseline_accuracy": float(baseline_payload["accuracy"]),
        "finetuned_accuracy": float(finetuned_payload["accuracy"]),
        "finetune_gain": float(finetuned_payload["accuracy"])
        - float(baseline_payload["accuracy"]),
        "baseline_results_path": str(args.baseline_results.resolve()),
        "finetuned_results": finetuned_payload["results"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _evaluate_model(
    model: Any,
    tokenizer: Any,
    samples: Sequence[Mapping[str, Any]],
    verifier: OpenAICompatibleVerifier,
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    results: list[dict[str, Any]] = []
    for sample in samples:
        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the math problem independently. Return one JSON object "
                    "with string fields answer and solution."
                ),
            },
            {"role": "user", "content": str(sample["problem"])},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        continuation = generated[0, inputs["input_ids"].shape[1] :]
        raw = tokenizer.decode(continuation, skip_special_tokens=True).strip()
        try:
            parsed = _extract_json(raw)
            answer = str(parsed.get("answer", "")).strip()
            solution = str(parsed.get("solution", raw)).strip()
        except Exception:
            answer = raw
            solution = raw
        prediction = TargetPrediction(
            str(sample["problem"]), answer, solution, "local_hf_checkpoint", raw
        )
        verdict = verifier.judge_target_answer(
            problem=str(sample["problem"]),
            reference_answer=str(sample["answer"]),
            reference_solution=str(sample.get("solution", "")),
            prediction=prediction,
        )
        results.append(
            {
                "source_index_id": str(sample["source_index_id"]),
                "prediction": {
                    "answer": answer,
                    "solution": solution,
                    "raw_response": raw,
                },
                "verdict": {
                    "correct": verdict.correct,
                    "reason": verdict.reason,
                    "verifier_model": verdict.verifier_model,
                },
            }
        )
    return {
        "accuracy": sum(row["verdict"]["correct"] for row in results) / len(results),
        "results": results,
    }


if __name__ == "__main__":
    main()
