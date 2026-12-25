"""Complete FSDP checkpoint validation and retention, without weight rehashing."""

import shutil
from pathlib import Path

from Aevolve.core.io import atomic_json, read

MARKER = "checkpoint_complete.json"


def validate_checkpoint(path, signature=None, world_size=None):
    path = Path(path).resolve()
    value = read(path / MARKER)
    if value.get("format") != "FULL_FSDP_TRAINING_CHECKPOINT_V1":
        raise ValueError("Not a complete full-state checkpoint")
    if signature is not None and value["signature"] != signature:
        raise ValueError("Checkpoint training/data/runtime protocol changed")
    if world_size is not None and value["world_size"] != world_size:
        raise ValueError("Checkpoint world size changed")
    required = [
        "pytorch_model_fsdp.bin",
        "optimizer.bin",
        "scheduler.pt",
        "trainer_state.json",
        "training_args.bin",
        *[f"rng_state_{rank}.pth" for rank in range(value["world_size"])],
    ]
    for name in required:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Missing checkpoint state: {name}")
    for name, size in value["files"].items():
        file = path / name
        if not file.is_file() or file.stat().st_size != size:
            raise ValueError(f"Checkpoint file missing or incomplete: {name}")
    if read(path / "trainer_state.json")["global_step"] != value["step"]:
        raise ValueError("Checkpoint trainer step differs from completion marker")
    return value


def complete_checkpoint(path, *, signature, step, world_size, important, epoch):
    path = Path(path).resolve()
    value = dict(
        format="FULL_FSDP_TRAINING_CHECKPOINT_V1",
        signature=signature,
        step=step,
        epoch=epoch,
        world_size=world_size,
        important=important,
        model_training_precision="FP32_FSDP_MASTER_STATE",
        optimizer_scheduler_rng_reset_on_resume=False,
        files={
            p.relative_to(path).as_posix(): p.stat().st_size
            for p in path.rglob("*")
            if p.is_file() and p.name != MARKER
        },
    )
    atomic_json(path / MARKER, value)
    try:
        validate_checkpoint(path, signature, world_size)
    except BaseException:
        (path / MARKER).unlink(missing_ok=True)
        raise
    return value


def latest_checkpoint(root, signature=None, world_size=None):
    root = Path(root)
    candidates = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for path in candidates:
        if (path / MARKER).exists():
            validate_checkpoint(path, signature, world_size)
            return path.resolve()
    return None


def retain_checkpoints(root, important_steps, rolling_keep=2):
    root = Path(root).resolve()
    rolling = sorted(
        (
            p
            for p in root.glob("checkpoint-*")
            if (p / MARKER).exists() and int(p.name.split("-")[-1]) not in important_steps
        ),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    removed = []
    for path in rolling[:-rolling_keep] if rolling_keep else rolling:
        validate_checkpoint(path)
        removed.append(str(path))
        shutil.rmtree(path)
    return removed
