"""Resolve R6 target identity before starting OpenEvolve or calling models."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from .contracts import stable_hash

PREFIX = "local_checkpoint_metadata_v1:"


def checkpoint_fingerprint(directory: Path) -> str:
    directory = directory.expanduser().resolve()
    if not (directory / "config.json").is_file():
        raise ValueError(f"No config.json in target model directory {directory}; set target.checkpoint_path or TARGET_MODEL_DIR")
    weights = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix in {".safetensors", ".bin"})
    if not weights:
        raise ValueError(f"No model weight files in {directory}")
    files = {}
    for path in weights:
        stat = path.stat()
        files[path.relative_to(directory).as_posix()] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for path in directory.rglob("*.json"):
        if path.name.endswith(".index.json"):
            index = json.loads(path.read_text(encoding="utf-8"))
            for shard in set(index.get("weight_map", {}).values()):
                if not (path.parent / shard).is_file():
                    raise ValueError(f"Missing checkpoint shard: {shard}")
        files[path.relative_to(directory).as_posix()] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    # Fast local cache identity, explicitly NOT a full hash of multi-GB weights.
    return PREFIX + stable_hash(files)


def resolve_config(config: dict) -> dict:
    cfg = copy.deepcopy(config)
    target = cfg["target"]
    supplied = target.get("checkpoint_fingerprint")
    auto = not supplied or supplied == "auto" or str(supplied).startswith("REPLACE_")
    if auto or str(supplied).startswith(PREFIX):
        location = target.get("checkpoint_path") or os.environ.get("TARGET_MODEL_DIR") or str(Path.home() / "models")
        directory = Path(os.path.expandvars(location)).expanduser().resolve()
        computed = checkpoint_fingerprint(directory)
        if not auto and computed != supplied:
            raise ValueError("Target checkpoint metadata changed after preflight; restart with the original run config")
        target["checkpoint_path"] = str(directory)
        target["checkpoint_fingerprint"] = computed
        target["checkpoint_identity_kind"] = "LOCAL_METADATA_NOT_FULL_WEIGHT_HASH"
    elif not isinstance(supplied, str) or not supplied.strip():
        raise ValueError("target.checkpoint_fingerprint must be a nonempty identity or 'auto'")
    if not target.get("api_bases"):
        raise ValueError("target.api_bases must contain a running target endpoint")
    if not 0 < target["max_tokens"] < target["max_model_len"]:
        raise ValueError("reserve context space: 0 < target.max_tokens < target.max_model_len is required")
    if os.environ.get("R6_MANAGED_SERVICES") == "1" and "managed_services" not in cfg:
        cfg["editor"]["api_bases"] = [cfg["editor"]["api_base"], "http://127.0.0.1:8003/v1"]
        cfg["managed_services"] = {"enabled": True, "vllm_env": os.environ.get("VLLM_ENV", "vllm-cu128"),
            "editor": {"model_path": os.environ.get("EDITOR_MODEL_DIR", str(Path.home()/"new_models/DeepSeek-R1-Distill-Qwen-32B-FP8")),
                       "gpu_groups": [[0,1],[2,3]], "max_model_len":32768, "max_num_seqs":8},
            "target": {"model_path": target.get("checkpoint_path") or os.environ.get("TARGET_MODEL_DIR", str(Path.home()/"models")),
                       "gpu_groups": [[i] for i in range(len(target["api_bases"]))],
                       "max_model_len":target["max_model_len"], "max_num_seqs":32}}
    if cfg.get("managed_services", {}).get("enabled"):
        from .r6_services import launch_specs
        for role in ("editor", "target"):
            launch_specs(cfg, role, Path("logs"))  # validate both before any paid request
    return cfg
