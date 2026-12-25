import hashlib
import json
import os
from pathlib import Path

from Aevolve.core.io import stable_hash

PREFIX = "local_checkpoint_metadata_v1:"


def checkpoint_fingerprint(directory: Path) -> str:
    directory = directory.expanduser().resolve()
    if not (directory / "config.json").is_file():
        raise ValueError(
            f"No config.json in target model directory {directory}; set target.checkpoint_path or TARGET_MODEL_DIR"
        )
    # Download/cache metadata is not part of a checkpoint. Prune hidden trees
    # before traversal, including caches owned by another download account.
    paths = []
    for parent, dirs, names in os.walk(directory):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        paths.extend(Path(parent) / name for name in names if not name.startswith("."))
    weights = sorted(p for p in paths if p.is_file() and p.suffix in {".safetensors", ".bin"})
    if not weights:
        raise ValueError(f"No model weight files in {directory}")
    files = {}
    for path in weights:
        stat = path.stat()
        files[path.relative_to(directory).as_posix()] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for path in sorted(p for p in paths if p.suffix == ".json"):
        if path.name.endswith(".index.json"):
            index = json.loads(path.read_text(encoding="utf-8"))
            for shard in set(index.get("weight_map", {}).values()):
                if not (path.parent / shard).is_file():
                    raise ValueError(f"Missing checkpoint shard: {shard}")
        files[path.relative_to(directory).as_posix()] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
    # Fast local cache identity, explicitly NOT a full hash of multi-GB weights.
    return PREFIX + stable_hash(files)
