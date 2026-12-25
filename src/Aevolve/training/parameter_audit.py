"""Verify full-parameter training before FSDP sharding."""


def full_parameter_audit(model):
    named = list(model.named_parameters())
    frozen = [name for name, p in named if not p.requires_grad]
    adapters = [name for name, p in named if "lora_" in name.lower() or "adapter_" in name.lower()]
    if frozen or adapters or getattr(model, "peft_config", None):
        raise ValueError(
            "FULLSFT requires all base parameters trainable and no adapters: "
            + str(dict(frozen=frozen[:10], adapters=adapters[:10]))
        )
    total = sum(p.numel() for _, p in named)
    if not total:
        raise ValueError("No model parameters")
    return dict(
        training_method="FULLSFT",
        lora_enabled=False,
        total_parameters=total,
        trainable_parameters=total,
        trainable_fraction=1.0,
        parameter_tensors=len(named),
    )
