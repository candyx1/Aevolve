"""Create an inspectable full-SFT parameter template bound to a local model."""

from pathlib import Path

from Aevolve.core.io import freeze
from Aevolve.inference.identity import checkpoint_fingerprint


def create_template(model, output):
    value = dict(
        training_method="FULLSFT",
        lora_enabled=False,
        model_identity=checkpoint_fingerprint(Path(model).resolve()),
        training=dict(
            weight_decay=0.0,
            max_grad_norm=1.0,
            loss_implementation="chunked_full_model_ce_v1",
            lm_head_chunk_size=128,
            torch_empty_cache_steps=None,
            fsdp_backward_prefetch="BACKWARD_POST",
            fsdp_limit_all_gathers=True,
            fsdp_forward_prefetch=False,
            fsdp_cpu_offload=False,
            save_final_model=False,
            compact_epoch_models_bf16=True,
            epoch_checkpoint_disk_floor_gb=8.0,
            epoch_checkpoint_write_headroom_gb=31.0,
            rolling_checkpoint_keep=1,
        ),
    )
    freeze(output, value)
    return value
