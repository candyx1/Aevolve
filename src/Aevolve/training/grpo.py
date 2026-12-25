"""Single-device online Group Relative Policy Optimization for causal text models.

PyTorch is loaded only when training starts. The caller owns model loading,
prompt rendering, and grading. No external inference service is required.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean, stdev
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class GRPOConfig:
    """One step samples a fresh group for each question in one prompt batch."""

    steps: int = 1
    batch_size: int = 1
    group_size: int = 8
    max_prompt_tokens: int = 1024
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.95
    learning_rate: float = 5e-7
    kl_coef: float = 0.001
    clip_ratio: float = 0.2
    max_grad_norm: float = 1.0
    update_epochs: int = 1
    micro_batch_size: int = 1
    save_every: int = 0
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self):
        for name in (
            "steps",
            "batch_size",
            "group_size",
            "max_prompt_tokens",
            "max_new_tokens",
            "update_epochs",
            "micro_batch_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.group_size < 2:
            raise ValueError("group_size must be at least two")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(self.save_every) is not int or self.save_every < 0:
            raise ValueError("save_every must be a nonnegative integer")
        for name in ("temperature", "top_p", "learning_rate", "max_grad_norm", "clip_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.top_p > 1 or self.clip_ratio >= 1 or self.kl_coef < 0 or not math.isfinite(self.kl_coef):
            raise ValueError("Expected top_p <= 1, clip_ratio < 1 and finite kl_coef >= 0")


def group_advantages(rewards):
    """Normalize within exactly one question, using the sample standard deviation."""
    if len(rewards) < 2 or not all(math.isfinite(x) for x in rewards):
        raise ValueError("A group needs at least two finite rewards")
    mean = fmean(rewards)
    scale = stdev(rewards) + 1e-6
    return [(score - mean) / scale for score in rewards]


def _logits(model, ids, attention):
    result = model(input_ids=ids, attention_mask=attention)
    if hasattr(result, "logits"):
        return result.logits
    if isinstance(result, dict):
        return result["logits"]
    return result[0] if isinstance(result, tuple) else result


def _sample(logits, top_p, generator):
    import torch

    if top_p == 1:
        return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1)
    values, ids = logits.sort(descending=True, dim=-1)
    probs = values.softmax(-1)
    # Retain the first token that crosses the nucleus threshold.
    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0)
    draw = torch.multinomial(probs, 1, generator=generator)
    return ids.gather(1, draw).squeeze(-1)


def _generate(model, prompt_ids, config, generator, eos, pad):
    """Sample K continuations and retain their pre-update full-policy log probabilities."""
    import torch

    size = config.group_size
    ids = prompt_ids.unsqueeze(0).expand(size, -1)
    attention = torch.ones_like(ids)
    active = torch.ones(size, dtype=torch.bool, device=ids.device)
    draws, logps, masks = [], [], []
    with torch.no_grad():
        for _ in range(config.max_new_tokens):
            logits = _logits(model, ids, attention)[:, -1, :].float() / config.temperature
            tokens = torch.full((size,), pad, dtype=torch.long, device=ids.device)
            tokens[active] = _sample(logits[active], config.top_p, generator)
            logps.append(logits.log_softmax(-1).gather(1, tokens[:, None]).squeeze(1))
            draws.append(tokens)
            masks.append(active)
            active = active & ~torch.isin(tokens, eos)
            if not active.any():
                break
            ids = torch.cat((ids, tokens[:, None]), dim=1)
            attention = torch.cat((attention, masks[-1][:, None].long()), dim=1)
    lengths = torch.stack(masks, dim=1).sum(-1).tolist()
    samples = torch.stack(draws, dim=1)
    old = torch.stack(logps, dim=1)
    return [(samples[i, :length], old[i, :length]) for i, length in enumerate(lengths)]


@dataclass
class _Rollout:
    prompt: object
    response: object
    old_logp: object
    trace: dict


def _rollout(model, tokenizer, row, index, reward, config, step, epoch, generator, eos, pad, device):
    import torch

    prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
    if not 1 <= len(prompt) <= config.max_prompt_tokens:
        raise ValueError(f"Prompt length outside configured bounds for {row['question_id']}")
    context = torch.tensor(prompt, dtype=torch.long, device=device)
    draws = _generate(model, context, config, generator, eos, pad)
    group = []
    for number, (response, old) in enumerate(draws):
        token_ids = response.tolist()
        answer = tokenizer.decode(token_ids, skip_special_tokens=True)
        score = float(reward(row, answer))
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite reward for {row['question_id']}, sample {number}")
        trace = dict(
            step=step,
            epoch=epoch,
            row_index=index,
            question_id=row["question_id"],
            prompt=row["prompt"],
            sample_index=number,
            response=answer,
            reward=score,
            response_tokens=len(token_ids),
            finish_reason="eos" if token_ids[-1] in eos.tolist() else "length",
        )
        group.append(_Rollout(context, response, old, trace))
    for item, advantage in zip(group, group_advantages([r.trace["reward"] for r in group]), strict=True):
        item.trace["advantage"] = advantage
    return group


def _pack(samples, pad):
    """Right-pad trajectories and align labels with their causal predecessor logits."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    seq = [torch.cat((record.prompt, record.response)) for record in samples]
    ids = pad_sequence(seq, batch_first=True, padding_value=pad)
    positions = torch.arange(ids.shape[1], device=ids.device)
    ends = ids.new_tensor([len(tokens) for tokens in seq])
    starts = ids.new_tensor([len(record.prompt) for record in samples])
    attention = positions[None, :] < ends[:, None]
    response = attention[:, 1:] & (positions[None, 1:] >= starts[:, None])
    old = torch.cat([item.old_logp for item in samples])
    advantages = old.new_tensor([item.trace["advantage"] for item in samples])
    return ids, attention.long(), response, old, advantages


def _response_logp(model, ids, attention, mask, temperature):
    logits = _logits(model, ids, attention)[:, :-1, :][mask].float() / temperature
    labels = ids[:, 1:][mask]
    return logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)


def _objective(current, old, reference, advantages, lengths, config):
    """Per-sequence token means, summed for unbiased micro-batch accumulation."""
    import torch

    advantage = torch.repeat_interleave(advantages, lengths)
    ratio = (current - old).clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
    pg = -torch.minimum(ratio * advantage, clipped * advantage)
    # Native dual clipping prevents exceptionally unlikely negative examples dominating.
    pg = torch.where(advantage < 0, torch.minimum(pg, -3 * advantage), pg)
    if reference is None:
        kl = torch.zeros_like(current)
    else:
        delta = (reference - current).clamp(-20, 20)
        kl = (delta.expm1() - delta).clamp(0, 10)
    weights = torch.repeat_interleave(lengths.float().reciprocal(), lengths)
    loss = ((pg + config.kl_coef * kl) * weights).sum()
    clipped_rate = ((ratio != clipped).float() * weights).sum()
    return loss, (kl * weights).sum().detach(), clipped_rate.detach()


def _update(model, reference, optimizer, samples, config, pad):
    import torch

    n = len(samples)
    for _ in range(config.update_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = kl_sum = clipped_sum = 0.0
        for start in range(0, n, config.micro_batch_size):
            batch = samples[start : start + config.micro_batch_size]
            ids, attention, mask, old, advantages = _pack(batch, pad)
            ref = None
            if reference is not None:
                with torch.no_grad():
                    ref = _response_logp(reference, ids, attention, mask, config.temperature)
            current = _response_logp(model, ids, attention, mask, config.temperature)
            loss, kl, clipped = _objective(current, old, ref, advantages, mask.sum(-1), config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite GRPO loss")
            (loss / n).backward()
            loss_sum += loss.detach().item()
            kl_sum += kl.item()
            clipped_sum += clipped.item()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
    return dict(loss=loss_sum / n, kl=kl_sum / n, clip_fraction=clipped_sum / n, grad_norm=float(norm))


def _save_checkpoint(path, policy, tokenizer, reference, optimizer, generator, progress):
    import torch

    with TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as temp:
        pending = Path(temp)
        hf = hasattr(policy, "save_pretrained") and hasattr(type(policy), "from_pretrained")
        if hf:
            policy.save_pretrained(pending)
            if hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(pending)
        else:
            torch.save(policy.state_dict(), pending / "policy.pt")
        state = dict(
            progress,
            pretrained=hf,
            optimizer=optimizer.state_dict(),
            rng=generator.get_state(),
            reference=reference.state_dict() if reference is not None else None,
        )
        torch.save(state, pending / "training_state.pt")
        pending.rename(path)


def _resume(path, model, reference, optimizer, generator, run_spec):
    import torch

    state = torch.load(path / "training_state.pt", weights_only=True, map_location="cpu")
    if state["run_spec"] != run_spec:
        raise ValueError("Cannot resume with different rows or training settings")
    if state["pretrained"]:
        loaded = type(model).from_pretrained(path, local_files_only=True)
        model.load_state_dict(loaded.state_dict())
    else:
        model.load_state_dict(torch.load(path / "policy.pt", map_location="cpu", weights_only=True))
    if reference is not None:
        reference.load_state_dict(state["reference"])
    optimizer.load_state_dict(state["optimizer"])
    generator.set_state(state["rng"])
    return {key: state[key] for key in ("step", "responses", "reward_sum", "run_spec", "log_bytes")}


def _append(path, records):
    with path.open("a", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def fit(
    model, tokenizer, rows, reward, output, *, config, reference_model=None, optimizer=None, resume_from=None
):
    """Train locally, returning JSON-ready counters and paths; see docs/grpo.md.

    Each row needs question_id and a rendered text prompt. The reward callback
    receives the original row and the decoded continuation, and returns a finite float.
    """
    import torch

    if not isinstance(config, GRPOConfig):
        raise TypeError("config must be a GRPOConfig")
    rows = list(rows)
    if not rows:
        raise ValueError("At least one training question is required")
    for row in rows:
        if not isinstance(row.get("question_id"), (str, int)) or not isinstance(row.get("prompt"), str):
            raise ValueError("Training rows need a question_id and a string prompt")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    traces, metrics = root / "trajectories.jsonl", root / "metrics.jsonl"
    settings = asdict(config)
    for key in ("steps", "save_every"):
        settings.pop(key)
    manifest = json.dumps(
        rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    spec = dict(settings=settings, ordered_rows_sha256=sha256(manifest).hexdigest())
    device = torch.device(config.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This implementation supports one CPU or CUDA device")
    if resume_from is None and (traces.exists() or metrics.exists() or any(root.glob("checkpoint-*"))):
        raise FileExistsError("Existing training output requires an explicit resume_from")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Policy has no trainable parameters")
    reference = None
    if config.kl_coef:
        if reference_model is model:
            raise ValueError("Use a separate, fixed reference model")
        reference = deepcopy(model) if reference_model is None else reference_model
        if {id(p) for p in model.parameters()} & {id(p) for p in reference.parameters()}:
            raise ValueError("Policy and reference cannot share parameters")
        reference.to(device).eval()
    if optimizer is None:
        optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.0)
    elif {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in params}:
        raise ValueError("Optimizer must own exactly the trainable policy parameters")
    generator = torch.Generator(device=device).manual_seed(config.seed)
    progress = dict(step=0, responses=0, reward_sum=0.0, run_spec=spec, log_bytes=[0, 0])
    if resume_from is not None:
        source = Path(resume_from)
        if source.resolve().parent != root.resolve():
            raise ValueError("Resume under the original output directory")
        progress = _resume(source, model, reference, optimizer, generator, spec)
        for path, expected in zip((traces, metrics), progress["log_bytes"], strict=True):
            if path.stat().st_size != expected:
                raise ValueError(f"Log length differs from checkpoint, refusing to duplicate steps: {path}")
        if progress["step"] >= config.steps:
            raise ValueError("steps must exceed the last completed rollout batch")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_ids = [] if eos_id is None else [eos_id] if isinstance(eos_id, int) else list(eos_id)
    eos = torch.tensor(eos_ids, dtype=torch.long, device=device)
    pad = getattr(tokenizer, "pad_token_id", None)
    pad = pad if pad is not None else (eos_ids[0] if eos_ids else 0)
    batches = math.ceil(len(rows) / config.batch_size)
    was_training = model.training
    # Match rollout and recomputed probabilities even for models with dropout.
    model.eval()
    try:
        for step in range(progress["step"] + 1, config.steps + 1):
            epoch, within = divmod(step - 1, batches)
            order = list(range(len(rows)))
            Random(config.seed + epoch).shuffle(order)
            first = within * config.batch_size
            indices = order[first : first + config.batch_size]
            samples = [
                item
                for index in indices
                for item in _rollout(
                    model,
                    tokenizer,
                    rows[index],
                    index,
                    reward,
                    config,
                    step,
                    epoch + 1,
                    generator,
                    eos,
                    pad,
                    device,
                )
            ]
            result = _update(model, reference, optimizer, samples, config, pad)
            rewards = [item.trace["reward"] for item in samples]
            progress["step"] = step
            progress["responses"] += len(samples)
            progress["reward_sum"] += sum(rewards)
            summary = dict(
                step=step,
                epoch=epoch + 1,
                updates=step * config.update_epochs,
                responses=len(samples),
                mean_reward=fmean(rewards),
                mean_response_tokens=fmean(len(r.response) for r in samples),
                **result,
            )
            _append(traces, (item.trace for item in samples))
            _append(metrics, [summary])
            if step == config.steps or (config.save_every and step % config.save_every == 0):
                checkpoint = root / f"checkpoint-{step:06d}"
                progress["log_bytes"] = [traces.stat().st_size, metrics.stat().st_size]
                _save_checkpoint(checkpoint, model, tokenizer, reference, optimizer, generator, progress)
    finally:
        model.train(was_training)
    return dict(
        steps=config.steps,
        updates=config.steps * config.update_epochs,
        responses=progress["responses"],
        mean_reward=progress["reward_sum"] / progress["responses"],
        trajectory_path=str(traces),
        checkpoint=str(checkpoint),
    )
