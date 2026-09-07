"""One independent single-GPU vLLM engine scoring a fixed NLL shard."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .contracts import stable_hash
from .supervised_tokens import supervision_tokens
from .utility import atomic_json


def response_nll(ids, prefix, logprobs, tokenizer=None):
    if logprobs is None or len(logprobs) != len(ids):
        raise ValueError("missing_prompt_logprobs")
    losses = []
    for i in range(max(1, prefix), len(ids)):
        entry = (logprobs[i] or {}).get(ids[i])
        if entry is None:
            raise ValueError("missing_actual_token_logprob")
        value = float(entry.logprob)
        if not math.isfinite(value) or value > 1e-6:
            raise ValueError("invalid_token_logprob")
        losses.append(-value)
    if not losses:
        raise ValueError("empty_response_loss_mask")
    result = {"raw_gold_mean_nll": math.fsum(losses)/len(losses), "supervised_token_count": len(losses),
              "sequence_too_long": False, "unresolved_reason": None}
    if tokenizer is not None:
        result["token_contributions"] = [{"sequence_index": i, "response_index": j, "token_id": ids[i],
            "token_text": tokenizer.decode([ids[i]], skip_special_tokens=False), "nll": losses[j]}
            for j, i in enumerate(range(max(1, prefix), len(ids)))]
        result["response_start_index"] = max(1, prefix)
        result["total_response_nll"] = math.fsum(losses)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(job["model"], trust_remote_code=True)
    model_path = Path(job["model"]).resolve()
    files = {str(p.relative_to(model_path)): [p.stat().st_size, p.stat().st_mtime_ns]
             for p in sorted(model_path.rglob("*")) if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".model"}}
    worker = {"backend": "VLLM_PROMPT_LOGPROBS_R5_V1", "model": str(model_path),
        "checkpoint_stat_fingerprint": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "template_hash": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "tokenizer_hash": hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
        "parameter_dtype": "torch.bfloat16", "max_length": 4096, "max_model_len": 4500,
        "strict_supervision": True, "seed": 42, "tensor_parallel_size": 1,
        "gpu_memory_utilization": .95, "max_num_seqs": 16, "batch_size": job["batch_size"],
        "difficulty_metric_version": "VLLM_RESPONSE_MEAN_NLL_R5_V1",
        "supervision_builder_version": "GRADIENT_RESPONSE_MASK_V1", "vllm_version": vllm.__version__,
        "builder_hash": hashlib.sha256(Path(__file__).with_name("supervised_tokens.py").read_bytes()).hexdigest(),
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "loss": "response_token_mean", "adapter": "BASE_CHECKPOINT_NO_ADAPTER",
        "prompt_logprobs": 1, "generated_tokens_discarded": 1}
    worker["token_trace"] = bool(job.get("token_trace", False))
    worker["fingerprint"] = stable_hash(worker)
    cache = Path(job["cache"]) / worker["fingerprint"]
    cache.mkdir(parents=True, exist_ok=True)
    results, pending = {}, []
    for row in job["rows"]:
        key = stable_hash(row)
        path = cache / f"{key}.json"
        if path.exists():
            results[key] = json.loads(path.read_text(encoding="utf-8"))
            continue
        try:
            ids, prefix = supervision_tokens(tokenizer, row, 4096)
            pending.append((key, ids, prefix))
        except ValueError as exc:
            too_long = str(exc).startswith("supervision_too_long")
            result = {"raw_gold_mean_nll": None, "supervised_token_count": 0, "sequence_too_long": too_long,
                      "unresolved_reason": "SUPERVISED_SEQUENCE_TOO_LONG" if too_long else str(exc)}
            results[key] = result
            atomic_json(path, result)
    if pending:
        engine = LLM(model=str(model_path), tensor_parallel_size=1, dtype="bfloat16",
                     gpu_memory_utilization=.95, max_num_seqs=16, max_model_len=4500,
                     trust_remote_code=True, seed=42, enable_prefix_caching=False)
        params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False)
        for start in range(0, len(pending), job["batch_size"]):
            batch = pending[start:start+job["batch_size"]]
            outputs = engine.generate([{"prompt_token_ids": ids} for _, ids, _ in batch], params, use_tqdm=False)
            if len(outputs) != len(batch):
                raise ValueError("vLLM batch size mismatch")
            for (key, ids, prefix), result in zip(batch, outputs):
                if result.prompt_token_ids != ids:
                    raise ValueError("vLLM changed supervision tokens")
                scored = response_nll(ids, prefix, result.prompt_logprobs,
                                      tokenizer if job.get("token_trace") else None)
                results[key] = scored
                atomic_json(cache / f"{key}.json", scored)
            print(f"NLL shard {job['replica']}: {min(start+len(batch),len(pending))}/{len(pending)}", flush=True)
    atomic_json(Path(job["result"]), {"worker": worker, "results": results})


if __name__ == "__main__":
    main()
