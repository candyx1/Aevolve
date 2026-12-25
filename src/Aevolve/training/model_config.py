"""Keep merged LoRA architecture configuration readable by the inference env.
LoRA changes weights only. Transformers 5 saves rope_parameters, whereas the
managed Transformers 4 runtime consumes rope_theta/rope_scaling. Preserve the
original architecture config instead of letting old loaders use their defaults.
The tokenizer is unchanged by LoRA; preserve its original configuration too.
Transformers 5 serializes extra_special_tokens as a list, but Transformers 4
expects that field to be a dictionary.
"""

import json
import os
from pathlib import Path

from Aevolve.core.io import atomic_json, stable_hash


def export_inference_config(base, merged):
    original = json.loads((Path(base) / "config.json").read_text())
    # Merged q/k/v/o LoRA has exactly the original architecture and dimensions.
    original["use_cache"] = True
    atomic_json(Path(merged) / "config.json", original)
    tokenizer = Path(base) / "tokenizer_config.json"
    if tokenizer.exists():
        atomic_json(Path(merged) / tokenizer.name, json.loads(tokenizer.read_text()))
    return {
        "version": "ORIGINAL_ARCHITECTURE_AND_TOKENIZER_CONFIG_V2",
        "base_config_hash": stable_hash(json.loads((Path(base) / "config.json").read_text())),
        "inference_config_hash": stable_hash(original),
        "tokenizer_config_hash": stable_hash(json.loads(tokenizer.read_text()))
        if tokenizer.exists()
        else None,
        "reason": "Preserve original RoPE and unchanged tokenizer configuration across Transformers 5 training / 4 inference; no weight change",
    }


def compatible_copy(base, source, target):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    linked = []
    for p in source.iterdir():
        if p.name == "config.json" or (p.name == "tokenizer_config.json" and (Path(base) / p.name).exists()):
            continue
        if not p.is_file():
            raise ValueError("Unexpected directory in merged checkpoint")
        q = target / p.name
        if not q.exists():
            os.link(p, q)
        if p.stat().st_ino != q.stat().st_ino:
            raise ValueError("Compatibility copy weights are not original files")
        linked.append(p.name)
    audit = export_inference_config(base, target)
    audit.update(source=str(source.resolve()), same_inode_files=sorted(linked))
    return audit
