"""Self-contained paired exercise generators. No archived prompts, labels or models."""

from collections.abc import Iterator

# Keep entire mechanisms out of training, including their compact variants.
HELD_OUT = {
    "math": {"c-math-functions-34-A", "t-math-backcheck-01-X", "limo_v2_0034", "limo_v2_0446"},
    "coding": {
        "c-coding-indexing-21-A",
        "c-coding-selection-55-A",
        "xcoder:success_00098488",
        "xcoder:rl_task_07338",
    },
}


def _banks(domain: str, compact: bool):
    if domain == "math":
        from . import math_adapted, math_internal

        yield "internal", "original", math_internal.build()
        yield "adapted", "original", math_adapted.build()
        return
    if domain != "coding":
        raise ValueError(f"Unknown domain: {domain}")
    from . import coding_adapted, coding_internal

    internal = coding_internal.build()
    adapted = coding_adapted.build()
    yield "internal", "original", internal
    yield "adapted", "original", adapted
    if compact:
        from . import (
            compact_adapted,
            compact_internal,
            controls_adapted,
            controls_internal,
        )

        first = compact_internal.build(internal)
        second = compact_adapted.build(adapted)
        left = controls_internal.build(first, internal, adapted + second)
        right = controls_adapted.build(second, adapted, internal + first + left)
        yield "internal", "compact", first + left
        yield "adapted", "compact", second + right


def generate(domain: str, *, compact: bool = True) -> Iterator[dict]:
    """Yield both training candidates and held-out tasks with explicit split tags."""
    if not __debug__:
        raise RuntimeError("Generator cross-checks require Python assertions. Disable -O.")
    seen = set()
    for source, version, bank in _banks(domain, compact):
        for raw in bank:
            item = raw.copy()
            qid = item.pop("id")
            fingerprint = " ".join(item["prompt"].split())
            if fingerprint in seen:
                raise ValueError(f"Duplicate prompt: {qid}")
            seen.add(fingerprint)
            yield dict(
                question_id=qid,
                source=source,
                domain=domain,
                version=version,
                split="heldout" if item["source_id"] in HELD_OUT[domain] else "train",
                pair_id=f"{item['block']}/{item['level']}",
                **item,
            )
