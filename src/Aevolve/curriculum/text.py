"""Optional local Transformers backend. No model is loaded on package import."""

from pathlib import Path

from .pool import index_questions, pairs
from .scoring import render, reward


def load(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    return model.to(device), tokenizer


def sample(bank, model, tokenizer, *, k, seed, max_new_tokens, device):
    import torch

    if k < 1 or max_new_tokens < 1:
        raise ValueError("Sample count and response length must be positive")
    model.eval()
    for i, row in enumerate(index_questions(bank).values()):
        ids = tokenizer.encode(render(row), add_special_tokens=False, return_tensors="pt").to(device)
        n = ids.shape[1]
        for draw in range(k):
            # Isolate each draw from earlier EOS events and the caller's training state.
            draw_seed = seed + i * k + draw
            devices = [ids.device.index] if ids.is_cuda else []
            with torch.inference_mode(), torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(draw_seed)
                if ids.is_cuda:
                    torch.cuda.default_generators[ids.device.index].manual_seed(draw_seed)
                result = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=True,
                    top_p=0.95,
                    top_k=0,
                    temperature=0.7,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id,
                )
            yield dict(
                question_id=row["question_id"],
                sample_index=draw,
                prompt_tokens=n,
                response=tokenizer.decode(result[0, n:], skip_special_tokens=True),
            )


def train(course, model_path, output, settings, resume=None):
    from ..training.grpo import GRPOConfig, fit

    config = GRPOConfig(**settings)
    if any(row["split"] != "train" for row in course):
        raise ValueError("Training requires a selected training course")
    list(pairs(course))
    rows = [dict(row, prompt=render(row)) for row in course]
    model, tokenizer = load(Path(model_path), config.device)
    return fit(model, tokenizer, rows, reward, output, config=config, resume_from=resume)
