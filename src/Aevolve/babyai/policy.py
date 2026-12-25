"""Optional CPU reference network and language-attention adapters for Qwen2.5-VL."""

import math
import re
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

from .core import ACTIONS, draw_seed
from .course import Course, materialize


def action_prompt(obs) -> str:
    history = ", ".join(ACTIONS[i] for i in obs.history[-8:]) or "none"
    images = "Previous then current view" if len(obs.frames) == 2 else "Current view"
    return (
        "You control a MiniGrid robot. The red triangle is at bottom center facing up. "
        "Black is unseen. Left/right rotate 90 degrees. Forward moves one cell. "
        "Pickup, drop, and toggle act on the cell ahead. Follow the mission in order. "
        f"Mission: {obs.mission.rstrip('.')}. Recent actions: {history}. {images}. "
        f"Output exactly one next action: {', '.join(ACTIONS)}."
    )


def action_loss(logits, labels):
    """Mean negative log probability mass of all admissible shortest first actions."""
    import torch

    if logits.ndim != 2 or logits.shape != (len(labels), 6) or not labels:
        raise ValueError("Expected six action logits per nonempty training example")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite policy scores")
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for index, good in enumerate(labels):
        if not good or len(set(good)) != len(good) or any(i not in range(6) for i in good):
            raise ValueError("Every label is a nonempty subset of the six actions")
        mask[index, list(good)] = True
    scores = logits.float()
    return (scores.logsumexp(dim=1) - scores.masked_fill(~mask, -torch.inf).logsumexp(dim=1)).mean()


@dataclass
class TorchPolicy:
    """Keep optimizer-facing logits differentiable and actor-facing logits detached."""

    model: Any
    forward: Any
    config: dict

    def logits(self, items):
        import torch

        with torch.no_grad():
            return self.forward(items).float().cpu().tolist()

    def parameters(self):
        return {k: v for k, v in self.model.named_parameters() if v.requires_grad}

    def save(self, path):
        import torch

        with Path(path).open("xb") as stream:
            torch.save(
                {
                    "config": self.config,
                    "parameters": {k: v.detach().cpu() for k, v in self.parameters().items()},
                },
                stream,
            )

    def restore(self, path):
        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)
        params, saved = self.parameters(), data["parameters"]
        if data["config"] != self.config or params.keys() != saved.keys():
            raise ValueError("Checkpoint and policy configuration differ")
        if any(saved[k].shape != v.shape or not torch.isfinite(saved[k]).all() for k, v in params.items()):
            raise ValueError("Invalid weight shape or nonfinite checkpoint")
        with torch.no_grad():
            for key, parameter in params.items():
                parameter.copy_(saved[key])
        return self


def tiny_policy(*, seed: int = 0, device: str = "cpu") -> TorchPolicy:
    """Small multimodal baseline for checking the data path with no external weights."""
    import numpy as np
    import torch
    from torch import nn

    class TinyAgent(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = nn.Sequential(
                nn.AvgPool2d(10),
                nn.Conv2d(6, 16, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(16, 24, 3, 2, 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(3),
                nn.Flatten(),
            )
            self.word = nn.Embedding(4097, 12, padding_idx=0)
            self.past = nn.Embedding(7, 6, padding_idx=6)
            self.head = nn.Sequential(nn.Linear(24 * 9 + 12 * 24 + 6 * 8, 96), nn.ReLU(), nn.Linear(96, 6))

        def forward(self, frames, words, actions):
            vector = torch.cat(
                (self.vision(frames), self.word(words).flatten(1), self.past(actions).flatten(1)), 1
            )
            return self.head(vector)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TinyAgent().to(device).eval()

    def forward(batch):
        frames, words, actions = [], [], []
        for obs in batch:
            current = obs.frames[-1]
            previous = obs.frames[0] if len(obs.frames) == 2 else np.zeros_like(current)
            frames.append(np.concatenate([previous, current], axis=2))
            tokens = re.findall("[a-z]+", obs.mission.lower())[:24]
            words.append(
                [1 + draw_seed("instruction", word) % 4096 for word in tokens] + [0] * (24 - len(tokens))
            )
            actions.append([6] * (8 - len(obs.history)) + list(obs.history))
        imgs = torch.as_tensor(np.stack(frames), device=device).permute(0, 3, 1, 2).float() / 255
        return model(imgs, torch.tensor(words, device=device), torch.tensor(actions, device=device))

    return TorchPolicy(model, forward, dict(backend="tiny", actions=list(ACTIONS), version=1))


def add_attention_adapters(model, *, rank: int = 16, alpha: float = 32.0):
    """Attach a trainable low-rank residual to each language attention projection."""
    import torch
    from torch import nn
    from torch.nn import functional as functional

    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Rank and alpha must be positive")
    attentions = [
        module
        for key, module in model.named_modules()
        if key.endswith(".self_attn") and "visual" not in key and "vision" not in key
    ]
    projections = ("q_proj", "v_proj", "k_proj", "o_proj")
    if not attentions or any(
        not isinstance(getattr(layer, k, None), nn.Linear) for layer in attentions for k in projections
    ):
        raise ValueError("Expected unwrapped language attention with q, k, v and o projections")

    class Residual(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.base = original
            self.a = nn.Parameter(
                torch.empty(rank, original.in_features, device=original.weight.device, dtype=torch.float32)
            )
            self.b = nn.Parameter(
                torch.zeros(original.out_features, rank, device=original.weight.device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

        def forward(self, x):
            low = functional.linear(x, self.a.to(x.dtype))
            return self.base(x) + (alpha / rank) * functional.linear(low, self.b.to(x.dtype))

    model.requires_grad_(False)
    for attention in attentions:
        for name in projections:
            setattr(attention, name, Residual(getattr(attention, name)))
    model.eval()
    return model


def qwen_policy(
    path, *, seed: int = 0, device: str = "cpu", rank: int = 16, alpha: float = 32.0
) -> TorchPolicy:
    """Local Qwen2.5-VL checkpoint. Six single-token next-action logits, no text generation."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    root = Path(path)
    shards = sorted(root.glob("model*.safetensors"))
    if not shards:
        raise ValueError("Expected a local model.safetensors or sharded Qwen2.5-VL directory")
    fingerprint = sha256()
    for asset in (root / "config.json", root / "tokenizer.json", *shards):
        with asset.open("rb") as stream:
            fingerprint.update(file_digest(stream, "sha256").digest())
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    processor.tokenizer.padding_side = "left"
    ids = [processor.tokenizer.encode(word, add_special_tokens=False) for word in ACTIONS]
    if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != 6:
        raise ValueError("Action words must map to six distinct single tokens")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32 if str(device) == "cpu" else torch.bfloat16,
        attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        add_attention_adapters(model, rank=rank, alpha=alpha)
    model.to(device)
    choices = torch.tensor([tokens[0] for tokens in ids], device=device)

    def forward(observations):
        texts, images = [], []
        for obs in observations:
            content = [{"type": "image"} for _ in obs.frames] + [{"type": "text", "text": action_prompt(obs)}]
            texts.append(
                processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
            )
            images.extend(Image.fromarray(frame) for frame in obs.frames)
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(device)
        scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return scores.index_select(1, choices)

    return TorchPolicy(
        model,
        forward,
        dict(
            backend="qwen2.5-vl",
            rank=rank,
            alpha=alpha,
            base_digest=fingerprint.hexdigest(),
            token_ids=choices.tolist(),
            actions=list(ACTIONS),
            version=1,
        ),
    )


def train_course(
    policy: TorchPolicy, course: Course, *, lr: float = 5e-5, microbatch: int = 8, loss_scale: float = 0.16
) -> list[dict]:
    """One clipped AdamW step per batch. Microbatches contribute their exact item mass."""
    import torch

    if not course.steps or microbatch < 1 or not all(math.isfinite(x) and x > 0 for x in (loss_scale, lr)):
        raise ValueError("Bad schedule, microbatch or optimization settings")
    params = list(policy.parameters().values())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    policy.model.eval()
    statistics = []
    for batch in course.steps:
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for index in range(0, len(batch), microbatch):
            group = batch[index : index + microbatch]
            items = [materialize(decision) for decision in group]
            loss = (
                action_loss(policy.forward(items), [decision.good for decision in group])
                * len(group)
                / len(batch)
            )
            (loss_scale * loss).backward()
            total += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        statistics.append(dict(loss=total, gradient_norm=float(norm), examples=len(batch)))
    return statistics
