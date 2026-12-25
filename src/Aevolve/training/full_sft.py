"""Distributed full-parameter SFT worker for an explicitly assigned GPU set.

The parent launcher supplies CUDA_VISIBLE_DEVICES from AVAILABLE_GPUS and starts
this module with torchrun. FSDP shards model state across every visible GPU and
offloads shards to CPU between uses so AdamW fits on four 32-GiB cards. Only the
checkpoint policy is selected explicitly in the manifest. Full-state mode keeps
FSDP master weights, optimizer/scheduler and all-rank RNG states, with separate
BF16 inference exports at the configured important steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
import types
from pathlib import Path

from Aevolve.core.io import atomic_json, read, stable_hash
from Aevolve.data.messages import target_messages
from Aevolve.inference.identity import checkpoint_fingerprint
from Aevolve.inference.r6_services import gpu_list
from Aevolve.training.model_config import (
    export_inference_config as _export_inference_config,
)


def compact_safetensors_checkpoint(checkpoint: Path, disk_floor_gb: float) -> dict:
    """Rewrite a model-only checkpoint in BF16 before the next epoch is saved."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = sorted(checkpoint.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {checkpoint}")
    before = sum(path.stat().st_size for path in files)
    tensor_count = 0
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as source:
            metadata = source.metadata()
            tensors = {}
            for key in source.keys():
                tensor = source.get_tensor(key)
                tensors[key] = (
                    tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                ).contiguous()
        temporary = path.with_name(path.name + ".bf16.tmp")
        save_file(tensors, str(temporary), metadata=metadata)
        with safe_open(temporary, framework="pt", device="cpu") as compacted:
            keys = list(compacted.keys())
            if len(keys) != len(tensors):
                raise ValueError(f"BF16 checkpoint tensor count changed in {path}")
            if any(
                compacted.get_tensor(key).is_floating_point()
                and compacted.get_tensor(key).dtype != torch.bfloat16
                for key in keys
            ):
                raise ValueError(f"Floating checkpoint tensor did not compact to BF16 in {path}")
        tensor_count += len(tensors)
        del tensors
        os.replace(temporary, path)

    index = checkpoint / "model.safetensors.index.json"
    after = sum(path.stat().st_size for path in files)
    if index.exists():
        value = read(index)
        value.setdefault("metadata", {})["total_size"] = after
        atomic_json(index, value)
    free_gb = shutil.disk_usage(checkpoint).free / 2**30
    if free_gb < disk_floor_gb:
        raise RuntimeError(f"DISK_FLOOR after BF16 epoch checkpoint: {free_gb:.1f} < {disk_floor_gb:.1f} GiB")
    audit = {
        "format": "BF16_MODEL_ONLY_SAFETENSORS",
        "files": len(files),
        "tensors": tensor_count,
        "bytes_before": before,
        "bytes_after": after,
        "free_gb_after": free_gb,
        "disk_floor_gb": disk_floor_gb,
    }
    atomic_json(checkpoint / "bf16_compaction.json", audit)
    return audit


def _encode_chatml_sample(
    tokenizer, row: dict, max_length: int, message_protocol: str, truncation_policy: str = "REFUSE"
) -> dict:
    """Render once and mask every token before the assistant response boundary."""
    messages = target_messages(row["problem"], message_protocol)
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": row["teacher_solution"]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if not text.startswith(prefix):
        raise ValueError("Rendered chat template does not preserve the assistant boundary")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    original_length = len(ids)
    if original_length > max_length:
        if truncation_policy != "RIGHT_TRUNCATE_EXACT":
            raise ValueError(f"{row['problem_id']} uses {original_length} tokens > max_length={max_length}")
        ids = ids[:max_length]
        offsets = offsets[:max_length]
    labels = [
        token if start >= len(prefix) and end > start else -100 for token, (start, end) in zip(ids, offsets)
    ]
    if not any(value != -100 for value in labels[1:]):
        raise ValueError(f"{row['problem_id']} has no supervised response tokens")
    return {
        "input_ids": ids,
        "labels": labels,
        "problem_id": row["problem_id"],
        "original_length": original_length,
        "truncated": original_length > max_length,
    }


def encode_sample(tokenizer, row, max_length, message_protocol, truncation_policy="REFUSE"):
    if truncation_policy != "REFUSE":
        raise ValueError("No trace truncation allowed")
    # Native ChatML closes with im_end+newline. Supervise the student's own
    # EOS: Math BASE151643 and Qwen Instruct151645 deliberately differ.
    value = _encode_chatml_sample(tokenizer, row, max_length + 1, message_protocol, truncation_policy)
    suffix = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    assert value["input_ids"][-len(suffix) :] == suffix
    assert all(x != -100 for x in value["labels"][-len(suffix) :])
    value["input_ids"] = value["input_ids"][: -len(suffix)] + [tokenizer.eos_token_id]
    value["labels"] = value["labels"][: -len(suffix)] + [tokenizer.eos_token_id]
    value["original_length"] = len(value["input_ids"])
    value["truncated"] = False
    if len(value["input_ids"]) > max_length:
        raise ValueError("Complete example exceeds configured8192 context")
    if tokenizer.eos_token_id not in (151643, 151645):
        raise ValueError("Unsupported native Qwen EOS")
    assert value["labels"][-1] == tokenizer.eos_token_id
    return value


def export_inference_config(base, target):
    result = _export_inference_config(base, target)
    for name in ["generation_config.json", "chat_template.jinja", "special_tokens_map.json"]:
        p = Path(base) / name
        if p.exists():
            shutil.copyfile(p, Path(target) / name)
    return result


def validate_allocation(manifest: dict) -> list[int]:
    if "AVAILABLE_GPUS" not in os.environ:
        raise ValueError("AVAILABLE_GPUS is required")
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    assigned = [int(value) for value in manifest["physical_gpus"]]
    visible = [int(value) for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if not assigned or len(set(assigned)) != len(assigned) or not set(assigned) <= set(allowed):
        raise ValueError("physical_gpus must be a unique nonempty AVAILABLE_GPUS subset")
    if visible != assigned:
        raise ValueError("CUDA_VISIBLE_DEVICES must exactly match manifest physical_gpus")
    train_gpu = int(os.environ.get("TRAIN_GPU", allowed[0]))
    if train_gpu not in allowed or train_gpu != assigned[0]:
        raise ValueError("TRAIN_GPU must be the first assigned member and belong to AVAILABLE_GPUS")
    return assigned


def train(
    manifest: dict, output: Path, *, checkpoint_root=None, resume_from_checkpoint="none", stop_after_step=None
) -> None:
    physical_gpus = validate_allocation(manifest)
    model_path = Path(manifest["model"]).expanduser().resolve()
    if checkpoint_fingerprint(model_path) != manifest["model_identity"]:
        raise ValueError("Public checkpoint changed after preparation")
    message_protocol = manifest.get("target_message_protocol")
    if not isinstance(message_protocol, str) or not message_protocol:
        raise ValueError("Full SFT requires an explicit target message protocol")
    resume = manifest.get("model_only_resume") or {}
    initial_model = Path(resume.get("checkpoint_path", model_path)).expanduser().resolve()
    if resume and checkpoint_fingerprint(initial_model) != resume["checkpoint_identity"]:
        raise ValueError("Model-only resume checkpoint changed after preparation")

    # Full-vocabulary logits can leave large allocator segments. Expandable
    # segments complement CPU offload when FSDP needs a contiguous all-gather.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import transformers
    from transformers import Trainer, TrainerCallback, TrainingArguments

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != len(physical_gpus) or torch.cuda.device_count() != len(physical_gpus):
        raise ValueError("torchrun world size and visible GPUs must match physical_gpus")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Full SFT requires CUDA with BF16 support")

    cfg = manifest["training"]
    full_state = bool(cfg.get("save_training_state", False))
    if full_state and resume:
        raise ValueError("Full-state resume cannot be combined with model-only resume")
    runtime_versions = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        accelerate=__import__("accelerate").__version__,
    )
    checkpoint_signature = stable_hash(
        dict(
            training=cfg,
            samples=manifest["samples"],
            model_identity=manifest["model_identity"],
            message_protocol=message_protocol,
            runtime_versions=runtime_versions,
            physical_gpus=physical_gpus,
            format="FULL_FSDP_TRAINING_CHECKPOINT_V1",
        )
    )
    completed_epochs = int(resume.get("completed_epochs", 0))
    if completed_epochs < 0 or completed_epochs >= int(cfg["epochs"]):
        if resume or completed_epochs:
            raise ValueError("model_only_resume.completed_epochs must be within training epochs")
    run_epochs = int(cfg["epochs"]) - completed_epochs
    if cfg["max_length"] <= 0 or cfg["epochs"] <= 0 or cfg["lr"] <= 0:
        raise ValueError("Invalid full-SFT hyperparameters")
    per_device_batch_size = cfg["per_device_train_batch_size"]
    transformers.set_seed(cfg["seed"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Response masking requires a fast tokenizer")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    truncation_policy = cfg.get("truncation_policy", "REFUSE")
    rows = [
        encode_sample(tokenizer, row, cfg["max_length"], message_protocol, truncation_policy)
        for row in manifest["samples"]
    ]
    lengths = [len(row["input_ids"]) for row in rows]
    supervised = [sum(value != -100 for value in row["labels"]) for row in rows]
    steps_per_epoch = math.ceil(
        math.ceil(len(rows) / (world_size * per_device_batch_size)) / cfg["gradient_accumulation"]
    )
    epoch_steps = math.ceil(steps_per_epoch * run_epochs)
    configured_max_steps = int(cfg.get("max_steps", -1))
    expected_steps = min(epoch_steps, configured_max_steps) if configured_max_steps > 0 else epoch_steps
    warmup_steps = (
        0
        if resume or float(cfg["warmup_ratio"]) == 0
        else max(1, math.ceil(expected_steps * cfg["warmup_ratio"]))
    )
    learning_rate = float(resume.get("learning_rate", cfg["lr"]))

    # FSDP2 is part of the installed torch/accelerate stack and needs no extra
    # DeepSpeed dependency.  Activation checkpointing is configured at the FSDP
    # layer so it does not cause an additional all-gather in backward.
    save_epoch_models = bool(cfg.get("save_epoch_models", False))
    model_checkpoint_steps = [int(value) for value in cfg.get("model_checkpoint_steps", [])]
    if model_checkpoint_steps:
        if (
            not save_epoch_models
            or model_checkpoint_steps != sorted(set(model_checkpoint_steps))
            or model_checkpoint_steps[-1] != expected_steps
        ):
            raise ValueError(
                "model_checkpoint_steps must be sorted unique, end at expected steps, and require save_epoch_models"
            )
        save_interval = expected_steps
    else:
        save_interval = steps_per_epoch
    checkpoint_root = (
        Path(checkpoint_root).expanduser().resolve()
        if checkpoint_root
        else output
        / (
            "training_checkpoints"
            if full_state
            else "epoch_models"
            if save_epoch_models
            else "_discarded_checkpoints"
        )
    )
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    resume_path = None
    if full_state:
        from Aevolve.training.checkpoints import (
            complete_checkpoint,
            latest_checkpoint,
            retain_checkpoints,
            validate_checkpoint,
        )

        if resume_from_checkpoint == "auto":
            resume_path = latest_checkpoint(checkpoint_root, checkpoint_signature, world_size)
        elif resume_from_checkpoint != "none":
            resume_path = Path(resume_from_checkpoint).expanduser().resolve()
            validate_checkpoint(resume_path, checkpoint_signature, world_size)
        rolling_interval = int(cfg.get("rolling_checkpoint_steps", 0))
        rolling_keep = int(cfg.get("rolling_checkpoint_keep", 2))
        if rolling_interval < 0 or rolling_keep < 1:
            raise ValueError("Full-state rolling interval must be nonnegative and retention positive")
    elif resume_from_checkpoint != "none":
        raise ValueError("Full-state resume requires save_training_state=true")
    args = TrainingArguments(
        output_dir=str(checkpoint_root),
        num_train_epochs=run_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=cfg["gradient_accumulation"],
        bf16=True,
        optim="adamw_torch",
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        logging_steps=1,
        save_strategy="steps" if save_epoch_models else "no",
        save_steps=save_interval if save_epoch_models else 500,
        save_only_model=False if full_state else save_epoch_models,
        save_total_limit=None
        if full_state
        else (len(model_checkpoint_steps) if model_checkpoint_steps else math.ceil(cfg["epochs"]))
        if save_epoch_models
        else None,
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
        max_steps=configured_max_steps,
        torch_empty_cache_steps=cfg.get("torch_empty_cache_steps"),
        fsdp=True,
        fsdp_config={
            # FSDP1 is intentional here. In the installed torch/accelerate pair,
            # FSDP2 CPU-offloaded DTensor gradients are sent to NCCL by Trainer's
            # generic clipping path. FSDP1 supplies its own global clip_grad_norm.
            "version": 1,
            "reshard_after_forward": "FULL_SHARD",
            "activation_checkpointing": True,
            "cpu_offload": bool(cfg.get("fsdp_cpu_offload", True)),
            "cpu_ram_efficient_loading": True,
            "sync_module_states": True,
            "use_orig_params": True,
            "backward_prefetch": cfg.get("fsdp_backward_prefetch", "BACKWARD_PRE"),
            "limit_all_gathers": bool(cfg.get("fsdp_limit_all_gathers", False)),
            "forward_prefetch": bool(cfg.get("fsdp_forward_prefetch", False)),
            "state_dict_type": "FULL_STATE_DICT",
            "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "transformer_layer_cls_to_wrap": ["Qwen2DecoderLayer"],
        },
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        initial_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    from .parameter_audit import full_parameter_audit

    atomic_json(
        output / ("fullsft_parameter_audit_rank_" + os.environ.get("RANK", "0") + ".json"),
        full_parameter_audit(model),
    )
    model.config.use_cache = False

    loss_implementation = cfg.get("loss_implementation", "builtin_masked_causal_ce")
    if loss_implementation == "chunked_full_model_ce_v1":
        from torch.utils.checkpoint import checkpoint
        from transformers.modeling_outputs import CausalLMOutputWithPast

        requested_chunk_size = int(cfg.get("lm_head_chunk_size", 256))
        chunk_cap = int(os.environ.get("FULL_SFT_LM_HEAD_CHUNK_CAP", requested_chunk_size))
        chunk_size = min(requested_chunk_size, chunk_cap)
        if chunk_size <= 0:
            raise ValueError("lm_head_chunk_size must be positive")

        def chunked_forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            """Bound peak vocabulary-logit memory while remaining one FSDP root call."""
            if labels is None:
                raise ValueError("chunked_full_model_ce_v1 is training-only and requires labels")
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
                output_attentions=kwargs.get("output_attentions", False),
                output_hidden_states=kwargs.get("output_hidden_states", False),
            )
            hidden = outputs.last_hidden_state[:, :-1, :]
            shifted = labels[:, 1:]
            total = hidden.new_zeros((), dtype=torch.float32)
            count = (shifted != -100).sum().clamp_min(1)

            def chunk_loss(states, targets):
                logits = self.lm_head(states).float()
                return torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )

            for start in range(0, hidden.shape[1], chunk_size):
                stop = min(start + chunk_size, hidden.shape[1])
                total = total + checkpoint(
                    chunk_loss, hidden[:, start:stop, :], shifted[:, start:stop], use_reentrant=False
                )
            return CausalLMOutputWithPast(
                loss=total / count,
                logits=None,
                past_key_values=None,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        model.forward = types.MethodType(chunked_forward, model)
        # The replacement forward accepts **kwargs only to pass ordinary model
        # options through.  It does not consume Trainer's num_items_in_batch.
        # Without this flag Transformers both multiplies the loss by the data
        # parallel world size and skips gradient-accumulation normalization.
        model.accepts_loss_kwargs = False
    elif loss_implementation != "builtin_masked_causal_ce":
        raise ValueError("Unknown loss_implementation: " + str(loss_implementation))

    def collate(items):
        pad = torch.nn.utils.rnn.pad_sequence
        ids = [torch.tensor(row["input_ids"], dtype=torch.long) for row in items]
        labels = [torch.tensor(row["labels"], dtype=torch.long) for row in items]
        return {
            **({"_problem_ids": [row["problem_id"] for row in items]} if full_state else {}),
            "input_ids": pad(ids, batch_first=True, padding_value=tokenizer.pad_token_id),
            "attention_mask": pad(
                [torch.ones_like(value) for value in ids], batch_first=True, padding_value=0
            ),
            "labels": pad(labels, batch_first=True, padding_value=-100),
        }

    callbacks = []
    saved_epoch_models = dict(resume.get("prior_epoch_models", {}))
    retained_epochs = {
        int(value) for value in os.environ.get("FULL_SFT_PRESERVE_EPOCHS", "").split(",") if value.strip()
    }
    prune_intermediate_epochs = os.environ.get("FULL_SFT_PRUNE_INTERMEDIATE_EPOCHS") == "1"
    if save_epoch_models:
        disk_floor_gb = float(cfg.get("epoch_checkpoint_disk_floor_gb", 30))
        write_headroom_gb = float(cfg.get("epoch_checkpoint_write_headroom_gb", 20))
        exact_checkpoint_steps = set(model_checkpoint_steps)

        class CheckpointDiskPreflight(TrainerCallback):
            """Stop before a checkpoint write could consume the disk safety floor."""

            def on_step_end(self, args, state, control, **kwargs):
                will_save = (
                    (
                        state.global_step in exact_checkpoint_steps
                        or (rolling_interval > 0 and state.global_step % rolling_interval == 0)
                        or state.global_step == stop_after_step
                    )
                    if full_state
                    else state.global_step in exact_checkpoint_steps
                    if exact_checkpoint_steps
                    else state.global_step % save_interval == 0
                )
                if will_save:
                    free_gb = shutil.disk_usage(checkpoint_root if full_state else output).free / 2**30
                    required_gb = disk_floor_gb + write_headroom_gb
                    if free_gb < required_gb:
                        raise RuntimeError(
                            "DISK_CHECKPOINT_PREFLIGHT: "
                            f"{free_gb:.1f} GiB free < {required_gb:.1f} GiB required "
                            f"({disk_floor_gb:.1f} GiB floor + "
                            f"{write_headroom_gb:.1f} GiB write headroom)"
                        )
                return control

        callbacks.append(CheckpointDiskPreflight())
    if model_checkpoint_steps:
        exact_checkpoint_steps = set(model_checkpoint_steps)

        class ExactStepCheckpoint(TrainerCallback):
            """Request important saves and, optionally, rolling full-state saves."""

            def on_step_end(self, args, state, control, **kwargs):
                control.should_save = state.global_step in exact_checkpoint_steps or (
                    full_state
                    and (
                        (rolling_interval > 0 and state.global_step % rolling_interval == 0)
                        or state.global_step == stop_after_step
                    )
                )
                return control

        callbacks.append(ExactStepCheckpoint())
    if full_state:

        class FullStateCheckpoint(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                if args.should_save:
                    atomic_json(
                        output / "training_status.json",
                        dict(
                            state="RUNNING",
                            pid=os.getpid(),
                            step=state.global_step,
                            resume_from_checkpoint=str(resume_path) if resume_path else None,
                            total_steps=expected_steps,
                            updated=time.time(),
                        ),
                    )

            def on_step_end(self, args, state, control, **kwargs):
                if args.should_save:
                    atomic_json(
                        output / "training_status.json",
                        dict(
                            state="SAVING" if control.should_save else "RUNNING",
                            pid=os.getpid(),
                            step=state.global_step,
                            epoch=state.epoch,
                            total_steps=expected_steps,
                            updated=time.time(),
                            learning_rate=kwargs["optimizer"].param_groups[0]["lr"],
                        ),
                    )
                if stop_after_step and state.global_step >= stop_after_step:
                    control.should_training_stop = True
                    control.should_save = True
                return control

            def on_save(self, args, state, control, **kwargs):
                # Every rank must finish its RNG file before marking completion.
                torch.distributed.barrier()
                checkpoint = checkpoint_root / f"checkpoint-{state.global_step}"
                important = state.global_step in set(model_checkpoint_steps)
                if args.should_save:
                    tokenizer.save_pretrained(checkpoint)
                    # Keep FSDP's FP32 master weights untouched for exact resume.
                    # Compact only the separate HF inference export.
                    if important:
                        inference = checkpoint / "inference_model"
                        inference.mkdir(exist_ok=True)
                        for file in checkpoint.glob("model*.safetensors*"):
                            file.replace(inference / file.name)
                        compact_safetensors_checkpoint(
                            inference, float(cfg["epoch_checkpoint_disk_floor_gb"])
                        )
                        tokenizer.save_pretrained(inference)
                        export_inference_config(model_path, inference)
                        export = output / "epoch_models" / checkpoint.name
                        export.parent.mkdir(parents=True, exist_ok=True)
                        if not export.exists():
                            export.symlink_to(inference, target_is_directory=True)
                        elif export.resolve() != inference.resolve():
                            raise ValueError("Important checkpoint export path already occupied")
                    marker = complete_checkpoint(
                        checkpoint,
                        signature=checkpoint_signature,
                        step=state.global_step,
                        world_size=world_size,
                        important=important,
                        epoch=state.epoch,
                    )
                    atomic_json(
                        output / "latest_complete.json",
                        dict(path=str(checkpoint), step=state.global_step, signature=checkpoint_signature),
                    )
                    removed = (
                        retain_checkpoints(checkpoint_root, set(model_checkpoint_steps), rolling_keep)
                        if rolling_interval
                        else retain_checkpoints(checkpoint_root, set(model_checkpoint_steps), 0)
                        if important
                        else []
                    )
                    with (output / "checkpoint_events.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                dict(
                                    step=state.global_step,
                                    important=important,
                                    path=str(checkpoint),
                                    bytes=sum(marker["files"].values()),
                                    pruned_rolling=removed,
                                    updated=time.time(),
                                )
                            )
                            + "\n"
                        )
                torch.distributed.barrier()
                return control

        callbacks.append(FullStateCheckpoint())
    if not full_state and save_epoch_models and cfg.get("compact_epoch_models_bf16", False):
        disk_floor_gb = float(cfg["epoch_checkpoint_disk_floor_gb"])

        class CompactEpochCheckpoint(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                if args.should_save:
                    checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                    compact_safetensors_checkpoint(checkpoint, disk_floor_gb)
                    # A model-only epoch checkpoint must be independently loadable
                    # before the training process exits.  This makes a clean epoch
                    # boundary useful after SIGTERM, OOM, or host interruption.
                    tokenizer.save_pretrained(checkpoint)
                    export_inference_config(model_path, checkpoint)
                    composite_step = completed_epochs * steps_per_epoch + state.global_step
                    composite_epoch = completed_epochs + state.global_step // steps_per_epoch
                    saved_epoch_models[str(composite_step)] = {
                        "path": str(checkpoint),
                        "identity": checkpoint_fingerprint(checkpoint),
                        "epoch": float(composite_epoch),
                    }
                    atomic_json(
                        output / f"resume_state_epoch_{composite_epoch}.json",
                        {
                            "format": "MODEL_ONLY_EPOCH_RESUME_V1",
                            "completed_epochs": composite_epoch,
                            "completed_steps": composite_step,
                            "checkpoint_path": str(checkpoint),
                            "checkpoint_identity": saved_epoch_models[str(composite_step)]["identity"],
                            "prior_epoch_models": dict(saved_epoch_models),
                            "optimizer_scheduler_rng_reset_on_resume": True,
                            "disk_floor_gb": disk_floor_gb,
                        },
                    )
                    if prune_intermediate_epochs:
                        training_root = output.parents[1]
                        for previous_step, previous in list(saved_epoch_models.items()):
                            previous_epoch = int(round(float(previous["epoch"])))
                            previous_checkpoint = Path(previous["path"])
                            if (
                                previous_epoch in retained_epochs
                                or previous_epoch == composite_epoch
                                or not previous_checkpoint.exists()
                            ):
                                continue
                            size = sum(
                                path.stat().st_size
                                for path in previous_checkpoint.rglob("*")
                                if path.is_file()
                            )
                            shutil.rmtree(previous_checkpoint)
                            atomic_json(
                                training_root / "checkpoint_pruning" / f"epoch_{previous_epoch}.json",
                                {
                                    "deleted": True,
                                    "epoch": previous_epoch,
                                    "step": int(previous_step),
                                    "checkpoint_identity": previous["identity"],
                                    "bytes": size,
                                    "reason": "KEEP_CONFIGURED_EPOCHS_AND_LATEST_COMPLETE_EPOCH",
                                },
                            )
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                return control

        callbacks.append(CompactEpochCheckpoint())

    class AuditedTrainer(Trainer):
        def save_model(self, output_dir=None, _internal_call=False):
            # Temporary restart tests need only the exact FSDP master state,
            # which Trainer saves with its optimizer; avoid another large export.
            if full_state and _internal_call and self.state.global_step not in set(model_checkpoint_steps):
                if self.args.should_save:
                    path = Path(output_dir)
                    path.mkdir(parents=True, exist_ok=True)
                    self.model.config.save_pretrained(path)
                    torch.save(self.args, path / "training_args.bin")
                return
            return super().save_model(output_dir, _internal_call=_internal_call)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            ids = inputs.pop("_problem_ids", None)
            if full_state and ids:
                with (output / f"data_order_rank_{self.args.process_index}.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(dict(step=self.state.global_step, ids=ids, resumed=bool(resume_path)))
                        + "\n"
                    )
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if full_state and checkpoint:
                values = [float(v["step"]) for v in self.optimizer.state.values() if "step" in v]
                audit = dict(
                    checkpoint=str(checkpoint),
                    optimizer_state_entries=len(self.optimizer.state),
                    optimizer_step_min=min(values) if values else None,
                    optimizer_step_max=max(values) if values else None,
                    scheduler_last_epoch=self.lr_scheduler.state_dict().get("last_epoch"),
                    learning_rate=self.optimizer.param_groups[0]["lr"],
                )
                expected = validate_checkpoint(checkpoint)["step"]
                if (
                    not values
                    or min(values) != expected
                    or max(values) != expected
                    or audit["scheduler_last_epoch"] != expected
                ):
                    raise ValueError(f"Optimizer/scheduler did not restore: {audit}")
                atomic_json(output / f"restore_audit_rank_{self.args.process_index}.json", audit)

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if full_state and checkpoint:
                atomic_json(
                    output / f"rng_restore_rank_{self.args.process_index}.json",
                    dict(checkpoint=str(checkpoint), restored=True),
                )

    trainer = AuditedTrainer(
        model=model, train_dataset=rows, data_collator=collate, args=args, callbacks=callbacks
    )
    if full_state:
        atomic_json(
            output / f"runtime_rank_{args.process_index}.json",
            dict(versions=runtime_versions, signature=checkpoint_signature, world_size=world_size),
        )
    metrics = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None).metrics
    if stop_after_step and trainer.state.global_step == stop_after_step:
        if trainer.is_world_process_zero():
            atomic_json(
                output / "smoke_stop.json",
                dict(
                    state="SMOKE_STOPPED",
                    step=stop_after_step,
                    resume_from_checkpoint=str(resume_path) if resume_path else None,
                ),
            )
        torch.distributed.barrier()
        return
    if trainer.state.global_step != expected_steps:
        raise ValueError(f"Expected {expected_steps} optimizer steps, got {trainer.state.global_step}")

    model.config.use_cache = True
    save_final_model = bool(cfg.get("save_final_model", True))
    final_model = output / "final_model"
    inference_compatibility = None
    if save_final_model:
        trainer.save_model(final_model)
    epoch_models = dict(saved_epoch_models)
    if trainer.is_world_process_zero() and save_final_model:
        tokenizer.save_pretrained(final_model)
        # Training currently uses Transformers 5 while managed vLLM runs on
        # Transformers 4. Preserve the source checkpoint's unchanged model and
        # tokenizer configuration so the exported full-SFT weights load in the
        # inference environment (notably extra_special_tokens serialization).
        inference_compatibility = export_inference_config(model_path, final_model)
    if trainer.is_world_process_zero() and save_epoch_models:
        expected_epoch_steps = model_checkpoint_steps or [
            steps_per_epoch * epoch for epoch in range(1, math.ceil(run_epochs) + 1)
        ]
        for local_step in expected_epoch_steps:
            checkpoint = (
                (output / "epoch_models") if full_state else checkpoint_root
            ) / f"checkpoint-{local_step}"
            if not (
                (checkpoint / "model.safetensors").is_file()
                or (checkpoint / "model.safetensors.index.json").is_file()
            ):
                raise FileNotFoundError(f"Missing model-only epoch checkpoint: {checkpoint}")
            tokenizer.save_pretrained(checkpoint)
            export_inference_config(model_path, checkpoint)
            composite_step = completed_epochs * steps_per_epoch + local_step
            epoch_models[str(composite_step)] = {
                "path": str(checkpoint),
                "identity": checkpoint_fingerprint(checkpoint),
                "epoch": composite_step / steps_per_epoch,
            }
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    if trainer.is_world_process_zero():
        result = {
            "status": "COMPLETE",
            "samples": len(rows),
            "epochs": cfg["epochs"],
            "steps": completed_epochs * steps_per_epoch + trainer.state.global_step,
            "warmup_steps": warmup_steps,
            "effective_global_batch_size": (
                world_size * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation"]
            ),
            "metrics": metrics,
            "max_sequence_length": max(lengths),
            "mean_sequence_length": sum(lengths) / len(lengths),
            "supervised_tokens": sum(supervised),
            "model_identity": checkpoint_fingerprint(final_model) if save_final_model else None,
            "epoch_models": epoch_models,
            "steps_per_epoch": steps_per_epoch,
            "model_only_resume": (
                {
                    "checkpoint_path": str(initial_model),
                    "completed_epochs": completed_epochs,
                    "optimizer_scheduler_rng_reset": True,
                    "learning_rate": learning_rate,
                }
                if resume
                else None
            ),
            "full_state_resume": str(resume_path) if resume_path else None,
            "full_training_checkpoint_root": str(checkpoint_root) if full_state else None,
            "full_training_state_saved": full_state,
            "physical_gpus": physical_gpus,
            "runtime_versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "accelerate": __import__("accelerate").__version__,
            },
            "training_protocol_hash": stable_hash(
                {
                    "training": cfg,
                    "sample_ids": [row["problem_id"] for row in manifest["samples"]],
                    "target_message_protocol": message_protocol,
                }
            ),
            "loss_implementation": loss_implementation,
            "lm_head_chunk_size": chunk_size if loss_implementation == "chunked_full_model_ce_v1" else None,
            "loss_normalization": {
                "trainer_accepts_loss_kwargs": False
                if loss_implementation == "chunked_full_model_ce_v1"
                else None,
                "average_tokens_across_devices_applied": False,
                "parity_target": "builtin_masked_causal_ce",
            },
            "artifact_policy": (
                "FULL_STATE_CONFIGURED_IMPORTANT_STEPS; BF16_INFERENCE_EXPORTS"
                if full_state
                else "MODEL_ONLY_EPOCH_CHECKPOINTS; NO_OPTIMIZER_STATE"
                if save_epoch_models
                else (
                    "FINAL_MODEL_ONLY; NO_OPTIMIZER_OR_INTERMEDIATE_CHECKPOINTS"
                    if save_final_model
                    else "PREFLIGHT_ONLY; NO_MODEL_SAVED"
                )
            ),
            "inference_compatibility": inference_compatibility,
        }
        atomic_json(output / "result.json", result)
        if full_state:
            atomic_json(
                output / "training_status.json",
                dict(state="COMPLETE", step=result["steps"], total_steps=expected_steps, updated=time.time()),
            )
        discard = output / "_discarded_checkpoints"
        if not save_epoch_models and discard.exists() and any(discard.iterdir()):
            raise ValueError("save_strategy=no unexpectedly produced intermediate checkpoints")
        atomic_json(
            output / "token_audit.json",
            {
                "questions": len(rows),
                "maximum": max(lengths),
                "mean": sum(lengths) / len(lengths),
                "supervised_tokens": sum(supervised),
                "truncation_policy": truncation_policy,
                "truncated": sum(row["truncated"] for row in rows),
                "original_maximum": max(row["original_length"] for row in rows),
                "encoded_rows_sha256": hashlib.sha256(
                    json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--resume-from-checkpoint", default="none")
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train(
        read(args.manifest),
        args.output,
        checkpoint_root=args.checkpoint_root,
        resume_from_checkpoint=args.resume_from_checkpoint,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
