import json
import math
import shutil
import struct
import uuid
from pathlib import Path

from Aevolve.core.io import atomic_json, read

from .checkpoints import validate_checkpoint

OWNER = "enhanced_checkpoint_owner.json"
INFERENCE_MARKER = "enhanced_inference_complete.json"
RUN_OWNER = "enhanced_run_owner.json"


def hf_layout(directory: Path, *, bf16=False) -> dict:
    """Read complete safetensors headers and payload bounds without loading tensors."""
    directory = Path(directory)
    files = sorted(directory.glob("model*.safetensors"))
    if not files:
        raise ValueError(f"No HF safetensors weights: {directory}")
    sizes = dict(BOOL=1, U8=1, I8=1, I16=2, U16=2, F16=2, BF16=2, I32=4, U32=4, F32=4, I64=8, U64=8, F64=8)
    layout, shards = {}, {}
    for path in files:
        with path.open("rb") as stream:
            first = stream.read(8)
            if len(first) != 8:
                raise ValueError(f"Truncated safetensors: {path}")
            n = struct.unpack("<Q", first)[0]
            if not 2 <= n <= min(64 * 2**20, path.stat().st_size - 8):
                raise ValueError(f"Invalid safetensors header: {path}")
            header = json.loads(stream.read(n))
        payload = path.stat().st_size - 8 - n
        intervals = []
        for key, item in header.items():
            if key == "__metadata__":
                continue
            dtype, shape = item["dtype"], item["shape"]
            begin, end = item["data_offsets"]
            if (
                key in layout
                or dtype not in sizes
                or not all(isinstance(x, int) and x >= 0 for x in shape)
                or begin < 0
                or end < begin
                or end > payload
                or end - begin != math.prod(shape) * sizes[dtype]
            ):
                raise ValueError(f"Invalid/duplicate tensor {key}: {path}")
            if bf16 and dtype in ("F16", "F32", "F64"):
                raise ValueError(f"Inference floating tensor is not BF16: {key}")
            layout[key] = list(shape)
            shards[key] = path.name
            intervals.append((begin, end))
        cursor = 0
        for begin, end in sorted(intervals):
            if begin != cursor:
                raise ValueError(f"Noncontiguous safetensors payload: {path}")
            cursor = end
        if cursor != payload:
            raise ValueError(f"Incomplete safetensors payload: {path}")
    index = directory / "model.safetensors.index.json"
    if index.exists() and read(index)["weight_map"] != shards:
        raise ValueError("HF index does not exactly match serialized tensors")
    if len(files) > 1 and not index.exists():
        raise ValueError("Sharded HF export has no index")
    return layout


def validate_inference(path, run_id=None, step=None, expected_layout=None, *, expected_eos=151643):
    path = Path(path).resolve()
    marker = read(path / INFERENCE_MARKER)
    if marker["format"] != "ENHANCED_BF16_HF_EXPORT_V1":
        raise ValueError("Unknown inference export marker")
    if run_id is not None and marker["run_id"] != run_id:
        raise ValueError("Inference export belongs to another run")
    if step is not None and marker["step"] != step:
        raise ValueError("Inference export step mismatch")
    for name, size in marker["files"].items():
        p = path / name
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError(f"Incomplete inference export: {name}")
    layout = hf_layout(path, bf16=True)
    if expected_layout is not None:
        validate_export_layout(path, layout, expected_layout)
    if read(path / "config.json").get("eos_token_id") != expected_eos:
        raise ValueError("HF export lost the declared native student EOS")
    if not (path / "tokenizer_config.json").is_file():
        raise ValueError("HF export has no tokenizer configuration")
    return marker


def validate_export_layout(path, layout, expected_layout):
    """Permit only a byte-identical explicit copy of the configured tied head.

    The frozen FSDP export serializes lm_head.weight while the Base safetensors
    omits that tied alias. All other names/shapes must still match exactly.
    Checking payload equality prevents accepting a genuinely untied head.
    """
    if layout == expected_layout:
        return
    head, embedding = "lm_head.weight", "model.embed_tokens.weight"
    if (
        set(layout) - set(expected_layout) != {head}
        or set(expected_layout) - set(layout)
        or any(layout[k] != v for k, v in expected_layout.items())
        or layout[head] != layout.get(embedding)
        or not read(Path(path) / "config.json").get("tie_word_embeddings")
    ):
        raise ValueError("HF export tensor names/shapes differ from base model")
    entries = {}
    for file in sorted(Path(path).glob("model*.safetensors")):
        with file.open("rb") as stream:
            n = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(n))
        for name in (head, embedding):
            if name in header:
                item = header[name]
                start, end = item["data_offsets"]
                entries[name] = (file, 8 + n + start, end - start, item["dtype"])
    a, b = entries[head], entries[embedding]
    if a[2:] != b[2:]:
        raise ValueError("Tied HF head has a different dtype or payload length")
    with a[0].open("rb") as left, b[0].open("rb") as right:
        left.seek(a[1])
        right.seek(b[1])
        remaining = a[2]
        while remaining:
            size = min(8 * 2**20, remaining)
            if left.read(size) != right.read(size):
                raise ValueError("Explicit tied HF head differs from embedding bytes")
            remaining -= size


def _checkpoint(path, root):
    path, root = Path(path), Path(root).resolve()
    if path.is_symlink() or path.parent.resolve() != root or path.resolve().parent != root:
        raise ValueError("Refusing checkpoint outside this run or through a symlink")
    try:
        step = int(path.name.removeprefix("checkpoint-"))
    except ValueError as error:
        raise ValueError("Invalid checkpoint name") from error
    if path.name != f"checkpoint-{step}" or step < 1:
        raise ValueError("Invalid checkpoint name")
    return path.resolve(), step


def prune_owned_full_states(root, run_id, signature, world_size=4):
    """Plan every deletion first; never delete a foreign/incomplete/latest state."""
    root = Path(root).resolve()
    completed = []
    for candidate in root.glob("checkpoint-*"):
        if not (candidate / "checkpoint_complete.json").exists():
            continue
        path, step = _checkpoint(candidate, root)
        owner = read(path / OWNER)
        if owner.get("run_id") != run_id or owner.get("checkpoint_root") != str(root):
            raise ValueError("Foreign checkpoint in run root; nothing pruned")
        value = validate_checkpoint(path, signature, world_size)
        if value["step"] != step or owner.get("step") != step:
            raise ValueError("Checkpoint owner/step mismatch")
        completed.append((step, path))
    if not completed:
        raise ValueError("No validated new full state; refusing retention")
    completed.sort()
    latest = completed[-1][1]
    removed = []
    for step, path in completed[:-1]:
        # The durable successor is rechecked immediately before each removal.
        validate_checkpoint(latest, signature, world_size)
        atomic_json(
            root.parent / "full_state_retention" / f"prune_{step:08d}.json",
            dict(
                run_id=run_id,
                removed=str(path),
                successor=str(latest),
                reason="NEWER_FULL_STATE_VALIDATED; BF16_EXPORT_RETAINED",
            ),
        )
        shutil.rmtree(path)
        removed.append(str(path))
    return removed


def detach_inference(
    checkpoint, output, run_id, step, signature, expected_layout, epoch_metadata=None, *, expected_eos=151643
):
    """Relocate the completed BF16 export out of the disposable full-state tree."""
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    source = checkpoint / "inference_model"
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Expected owned inference directory, not a link")
    root = output / "retained_models"
    if root.is_symlink():
        raise ValueError("Retained-model root must not be a symlink")
    root.mkdir(exist_ok=True)
    # Never overwrite an earlier export, including one left by an interrupted attempt.
    target = root / f"checkpoint-{step}-export-{uuid.uuid4().hex}"
    source.rename(target)
    atomic_json(
        target / INFERENCE_MARKER,
        dict(
            format="ENHANCED_BF16_HF_EXPORT_V1",
            run_id=run_id,
            step=step,
            signature=signature,
            **(epoch_metadata or {}),
            files={p.name: p.stat().st_size for p in target.iterdir() if p.is_file()},
        ),
    )
    validate_inference(target, run_id, step, expected_layout, expected_eos=expected_eos)
    export = output / "epoch_models" / f"checkpoint-{step}"
    if not export.is_symlink() or export.resolve() != source:
        raise ValueError("Frozen worker export link was unexpectedly replaced")
    temporary = export.with_name(export.name + ".enhanced-" + uuid.uuid4().hex)
    temporary.symlink_to(target, target_is_directory=True)
    temporary.replace(export)
    return target


def archive_uncommitted_export_links(output, run_id, resume_step):
    """Preserve weights from interrupted future saves while freeing their aliases."""
    output = Path(output).resolve()
    if read(output / RUN_OWNER).get("run_id") != run_id:
        raise ValueError("Cannot recover export aliases belonging to another run")
    exports, retained = output / "epoch_models", output / "retained_models"
    if exports.is_symlink() or retained.is_symlink():
        raise ValueError("Recovery directories must be owned real directories")
    operations = []
    for link in exports.glob("checkpoint-*"):
        step = int(link.name.removeprefix("checkpoint-"))
        if step <= resume_step:
            continue
        if not link.is_symlink():
            raise ValueError("Refusing a non-link inference alias during recovery")
        target = link.resolve()
        incomplete = output / "training_checkpoints" / link.name / "inference_model"
        if target.parent == retained:
            marker = read(target / INFERENCE_MARKER)
            if marker.get("run_id") != run_id or marker.get("step") != step:
                raise ValueError("Uncommitted export belongs to another run/step")
            relocate = False
        elif target == incomplete and target.is_dir() and not target.is_symlink():
            relocate = True
        else:
            raise ValueError("Recovery alias points outside owned model/checkpoint storage")
        operations.append((link, target, step, relocate))
    archived = []
    for link, target, step, relocate in operations:
        if relocate:
            retained.mkdir(exist_ok=True)
            moved = retained / f"uncommitted-checkpoint-{step}-{uuid.uuid4().hex}"
            target.rename(moved)
            target = moved
        archive = output / "recovery_export_links" / (link.name + "-" + uuid.uuid4().hex)
        archive.parent.mkdir(exist_ok=True)
        link.rename(archive)
        if relocate:
            replacement = archive.with_name(archive.name + ".replacement")
            replacement.symlink_to(target, target_is_directory=True)
            replacement.replace(archive)
        atomic_json(
            archive.with_suffix(".json"),
            dict(
                run_id=run_id,
                checkpoint_step=step,
                resume_step=resume_step,
                archived_link=str(archive),
                retained_weights=str(target),
                reason="UNCOMMITTED_FUTURE_EXPORT_PRESERVED; WILL_RECOMPUTE_FROM_FULL_STATE",
            ),
        )
        archived.append(str(archive))
    return archived
