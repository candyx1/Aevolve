"""COMMON368 four-arm full-SFT worker with explicit 1/2/4-card allocation.
AVAILABLE_GPUS mandatory; TRAIN_GPUS and TRAIN_GPU are explicit allowed members.
TARGET_GPUS/EDITOR_GPUS, when set, must be subsets. Global batch4 via gradient
accumulation. Native Qwen EOS, chunked CE and frozen full-state worker reused.
No serving/generation; only owned old fullstates pruned after a new commit.
"""

import argparse
from pathlib import Path

from Aevolve.core.io import atomic_json, read

from . import checkpoints as cp
from . import exports as helper
from .allocation import allocation


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a, _ = p.parse_known_args()
    m = read(a.manifest)
    allowed, gpus = allocation()
    cfg = m["training"]
    world = len(gpus)
    out = a.output.resolve()
    run = m["enhanced_run"]["run_id"]
    root = out / "training_checkpoints"
    assert gpus == m["physical_gpus"] and allowed == m["available_gpus"] and cfg["gpu_count"] == world
    assert world * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation"] == 4
    assert cfg["save_training_state"] and cfg["max_length"] == 8192 and cfg["truncation_policy"] == "REFUSE"
    assert read(out / helper.RUN_OWNER)["run_id"] == run
    layout = helper.hf_layout(Path(m["model"]))
    original = cp.complete_checkpoint
    native_eos = read(Path(m["model"]) / "config.json")["eos_token_id"]
    assert native_eos == m.get("assistant_eos_token_id", native_eos), (
        "Declared EOS differs from original student"
    )

    def complete(path, **kw):
        path = Path(path).resolve()
        step = kw["step"]
        assert path.parent == root and kw["world_size"] == world
        # Transformers uses the unsuffixed filename for a single distributed rank.
        if world == 1 and (path / "rng_state.pth").exists() and not (path / "rng_state_0.pth").exists():
            import shutil

            shutil.copyfile(path / "rng_state.pth", path / "rng_state_0.pth")
        target = None
        if kw["important"]:
            target = helper.detach_inference(
                path,
                out,
                run,
                step,
                kw["signature"],
                layout,
                dict(observed_trainer_epoch=kw["epoch"]),
                expected_eos=native_eos,
            )
        atomic_json(
            path / helper.OWNER,
            dict(
                run_id=run,
                checkpoint_root=str(root),
                step=step,
                signature=kw["signature"],
                inference_path=str(target) if target else None,
            ),
        )
        marker = original(path, **kw)
        atomic_json(
            out / "checkpoint_commits" / f"step_{step:08d}.json",
            dict(
                run_id=run,
                step=step,
                full_state_marker=marker,
                inference_path=str(target) if target else None,
            ),
        )
        return marker

    def retain(path, important_steps, rolling_keep=2):
        assert Path(path).resolve() == root
        latest = cp.latest_checkpoint(root, world_size=world)
        marker = cp.validate_checkpoint(latest)
        return helper.prune_owned_full_states(root, run, marker["signature"], world_size=world)

    cp.complete_checkpoint = complete
    cp.retain_checkpoints = retain
    # Single-rank FSDP restore may cast optimizer state before FP32 upcasting.
    # Restore the original FP32 checkpoint tensors after Trainer prepares FSDP,
    # preserving master weights and Adam moments rather than recasting rounded data.
    if world == 1:
        import torch
        import transformers

        original_load = transformers.Trainer._load_optimizer_and_scheduler

        def load_exact(self, checkpoint):
            original_load(self, checkpoint)
            if not checkpoint:
                return
            saved = torch.load(
                Path(checkpoint) / "pytorch_model_fsdp.bin", map_location="cpu", weights_only=False
            )
            named = {
                name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): param
                for name, param in self.model.named_parameters()
            }
            copied = 0
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            with FSDP.summon_full_params(self.model_wrapped, writeback=True), torch.no_grad():
                for name, param in named.items():
                    value = saved[name]
                    assert value.dtype == param.dtype == torch.float32 and value.numel() == param.numel(), (
                        name,
                        value.dtype,
                        param.dtype,
                    )
                    param.copy_(value.reshape(param.shape).to(param.device))
                    copied += 1
            del saved
            saved = torch.load(Path(checkpoint) / "optimizer.bin", map_location="cpu", weights_only=False)
            restored = 0
            for name, state in saved["state"].items():
                param = named[name]
                target = self.optimizer.state[param]
                for key, value in state.items():
                    if torch.is_tensor(value):
                        if key == "step":
                            target[key] = value.clone()
                        else:
                            assert value.dtype == torch.float32 and value.numel() == param.numel()
                            target[key] = value.reshape(param.shape).to(param.device)
                    else:
                        target[key] = value
                restored += 1
            assert restored == len(named) and copied == len(named)
            atomic_json(
                out / "single_rank_exact_restore.json",
                dict(
                    status="RESTORED_ORIGINAL_FP32_MASTERS_AND_ADAM",
                    checkpoint=str(checkpoint),
                    parameter_tensors=copied,
                    optimizer_entries=restored,
                    scheduler_last_epoch=self.lr_scheduler.state_dict()["last_epoch"],
                ),
            )

        transformers.Trainer._load_optimizer_and_scheduler = load_exact
    from . import full_sft

    full_sft.main()


if __name__ == "__main__":
    main()
