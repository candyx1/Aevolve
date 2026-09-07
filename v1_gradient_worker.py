"""Persistent HF worker serving target sampling and LoRA-gradient alignment."""
from __future__ import annotations

import argparse
import threading
import time
import hashlib
import json
from pathlib import Path
from typing import Any


def _bounded_generation_budget(
    requested_tokens: int, input_tokens: int, max_model_len: int
) -> int:
    if requested_tokens < 1 or max_model_len < 1 or input_tokens < 0:
        raise ValueError("invalid generation length configuration")
    available = max_model_len - input_tokens
    if available < 1:
        raise ValueError(
            f"input uses {input_tokens} tokens, leaving no room in "
            f"max_model_len={max_model_len}"
        )
    return min(requested_tokens, available)


def _validate_supervision_lengths(full_tokens: int, prompt_tokens: int, max_length: int) -> None:
    if full_tokens > max_length:
        raise ValueError(f"supervision_too_long:{full_tokens}>{max_length}; refusing label truncation")
    if full_tokens <= prompt_tokens or full_tokens < 2:
        raise ValueError("empty_response_loss_mask")


def compute_response_mean_nll(model, ids, labels):
    """Same shifted, response-only model loss as gradient(); forward only."""
    import torch
    count = int(labels[:, 1:].ne(-100).sum().item())
    if count == 0:
        raise ValueError("empty_response_loss_mask")
    with torch.no_grad():
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite_nll")
    return float(loss.item()), count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name", default="qwen-target-gradient")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-gradient", action="store_true",
                        help="Reject truncated/empty supervision and invalid gradient norms.")
    args = parser.parse_args()

    import torch
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                value.strip()
                for value in args.target_modules.split(",")
                if value.strip()
            ],
        ),
    )
    lora_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if "lora_" in name and parameter.requires_grad
    ]
    if not lora_parameters:
        raise RuntimeError("no trainable LoRA parameters found")
    device = next(model.parameters()).device
    lock = threading.Lock()
    gradient_cache: dict[str, Any] = {}
    app = FastAPI()
    checkpoint = Path(args.model).resolve()
    from .v3_gold.r6_config import checkpoint_fingerprint
    checkpoint_files = {
        str(p.relative_to(checkpoint)): [p.stat().st_size, p.stat().st_mtime_ns]
        for p in sorted(checkpoint.rglob("*")) if p.is_file()
        and p.suffix in {".json", ".safetensors", ".bin", ".model"}
    }
    worker_config = {
        "protocol": "AEVOLVE_TARGET_GRADIENT_V2", "model": str(checkpoint),
        "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
        "served_model_name": args.served_model_name,
        "worker_source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "checkpoint_stat_fingerprint": hashlib.sha256(json.dumps(checkpoint_files, sort_keys=True).encode()).hexdigest(),
        "template_hash": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "max_length": args.max_length, "max_model_len": args.max_model_len,
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout, "target_modules": args.target_modules,
        "seed": args.seed, "strict_gradient": args.strict_gradient,
        "loss": "mean_response_token_loss_per_example_then_mean_examples",
        "gradient_mode": "eval_dropout_disabled_no_optimizer_step",
        "torch_version": torch.__version__,
        "supervision_builder_version": "GRADIENT_RESPONSE_MASK_V1",
        "supervision_builder_hash": hashlib.sha256(Path(__file__).with_name("v3_gold").joinpath("supervised_tokens.py").read_bytes()).hexdigest(),
        "difficulty_metric_version": "RESPONSE_MEAN_NLL_R5_V1",
        "tokenizer_hash": hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
    }
    worker_config["fingerprint"] = hashlib.sha256(json.dumps(worker_config, sort_keys=True).encode()).hexdigest()

    @app.get("/v1/utility-config")
    def utility_config():
        return worker_config

    def encode(row: dict[str, str]):
        from .v3_gold.supervised_tokens import supervision_tokens
        token_ids, prompt_len = supervision_tokens(tokenizer, row, args.max_length, args.strict_gradient)
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        labels = ids.clone()
        labels[:, : min(prompt_len, ids.shape[1])] = -100
        if args.strict_gradient and not bool(labels[:, 1:].ne(-100).any()):
            raise ValueError("empty_response_loss_mask")
        return ids, labels

    def gradient(rows):
        if not rows:
            raise ValueError("gradient batch is empty")
        model.eval()
        model.zero_grad(set_to_none=True)
        for row in rows:
            ids, labels = encode(row)
            loss = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                labels=labels,
            ).loss
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite_gradient_loss")
            loss.div(len(rows)).backward()
        vector = torch.cat(
            [
                (parameter.grad.detach().float().flatten().cpu() if parameter.grad is not None
                 else torch.zeros(parameter.numel(), dtype=torch.float32))
                for parameter in lora_parameters
            ]
        )
        model.zero_grad(set_to_none=True)
        return vector

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": args.served_model_name, "object": "model"}]}

    @app.post("/v1/nll")
    def nll(body: dict[str, Any]):
        if not args.strict_gradient:
            raise HTTPException(400, "NLL requires strict supervision")
        with lock:
            model.eval()
            rows = []
            for row in body["samples"]:
                try:
                    ids, labels = encode(row)
                    value, count = compute_response_mean_nll(model, ids, labels)
                    rows.append({"raw_gold_mean_nll": value, "supervised_token_count": count,
                                 "sequence_too_long": False, "unresolved_reason": None})
                except ValueError as exc:
                    too_long = str(exc).startswith("supervision_too_long")
                    rows.append({"raw_gold_mean_nll": None, "supervised_token_count": 0,
                                 "sequence_too_long": too_long,
                                 "unresolved_reason": "SUPERVISED_SEQUENCE_TOO_LONG" if too_long else str(exc)})
            return {"worker_fingerprint": worker_config["fingerprint"], "results": rows}

    @app.post("/v1/chat/completions")
    def chat(body: dict[str, Any]):
        try:
            with lock:
                model.eval()
                template_kwargs = body.get("chat_template_kwargs") or {}
                if not isinstance(template_kwargs, dict):
                    raise ValueError("chat_template_kwargs must be an object")
                text = tokenizer.apply_chat_template(
                    body["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
                inputs = tokenizer(text, return_tensors="pt").to(device)
                seed = int(body.get("seed", 0))
                torch.manual_seed(seed)
                do_sample = float(body.get("temperature", 0.0)) > 0
                requested_tokens = int(body.get("max_tokens", 1024))
                max_new_tokens = _bounded_generation_budget(
                    requested_tokens,
                    int(inputs.input_ids.shape[1]),
                    args.max_model_len,
                )
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=max(float(body.get("temperature", 0.0)), 1e-5),
                    top_p=float(body.get("top_p", 1.0)),
                    pad_token_id=tokenizer.pad_token_id,
                )
                generated = output[0, inputs.input_ids.shape[1] :]
                content = tokenizer.decode(generated, skip_special_tokens=True)
                finish_reason = "length" if generated.shape[0] >= max_new_tokens else "stop"
            return {
                "id": "gradient-worker",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": args.served_model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
            }
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}:{exc}") from exc

    @app.post("/v1/gradient")
    def score(body: dict[str, Any]):
        try:
            with lock:
                key = str(body["cache_key"])
                # Do not reuse a probe vector merely because a caller reused a name.
                key = hashlib.sha256(json.dumps({"caller": key, "probe": body["probe"],
                                                "worker": worker_config["fingerprint"]}, sort_keys=True).encode()).hexdigest()
                target = gradient_cache.get(key)
                if target is None:
                    target = gradient(body["probe"])
                    gradient_cache[key] = target
                candidate = gradient(body["samples"])
                dot = float(candidate.dot(target))
                norm = float(candidate.norm())
                target_norm = float(target.norm())
                if args.strict_gradient and (not bool(torch.isfinite(candidate).all())
                        or not bool(torch.isfinite(target).all()) or norm <= 0 or target_norm <= 0):
                    raise ValueError("invalid_or_zero_gradient_norm")
                alignment = dot / (norm * target_norm + 1e-12)
            return {
                "gradient_alignment": max(-1.0, min(1.0, alignment)),
                "gradient_inner_product": dot,
                "gradient_norm": norm,
                "target_gradient_norm": float(target.norm()),
                "cache_key": key,
                "worker_fingerprint": worker_config["fingerprint"],
            }
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}:{exc}") from exc

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
