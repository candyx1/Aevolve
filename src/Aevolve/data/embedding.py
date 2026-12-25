"""V8 greedy cosine deduplication with identity-bound cumulative vector reuse.

Managed embedding uses AVAILABLE_GPUS and an explicit EDITOR_GPUS subset through
the shared model_phase/configure_resources. No allocation is guessed or expanded.
"""

from pathlib import Path

from Aevolve.core.io import file_hash, freeze, read, stable_hash

from .leakage import canonical


async def vectors(texts, spec, work, cache):
    import numpy as np

    from Aevolve.inference.client import Client
    from Aevolve.inference.resources import model_phase, resolve_spec

    spec = resolve_spec(spec)
    work, cache = Path(work), Path(cache)
    keys = [stable_hash(dict(model=spec, text=text, purpose="document")) for text in texts]
    missing = {key: text for key, text in zip(keys, texts) if not (cache / (key + ".json")).exists()}
    if missing:
        async with model_phase(spec, work) as effective:
            client = Client(effective, work / "calls")
            items = list(missing.items())
            size = int(spec.get("batch_size", 64))
            if size < 1:
                raise ValueError("Embedding batch_size must be positive")
            for start in range(0, len(items), size):
                part = items[start : start + size]
                payload = await client.post(
                    "/embeddings", dict(model=spec["model"], input=[text for _, text in part])
                )
                data = sorted(payload["data"], key=lambda row: row["index"])
                if [row["index"] for row in data] != list(range(len(part))):
                    raise ValueError("Lost or duplicate embedding rows")
                for (key, text), row in zip(part, data):
                    value = np.asarray(row["embedding"], dtype=np.float64)
                    norm = np.linalg.norm(value)
                    if value.ndim != 1 or not np.isfinite(value).all() or not norm > 0:
                        raise ValueError("Invalid embedding vector")
                    freeze(
                        cache / (key + ".json"),
                        dict(
                            model_identity=spec["identity"],
                            text_sha256=stable_hash(text),
                            vector=(value / norm).tolist(),
                        ),
                    )
    matrix = []
    for key, text in zip(keys, texts):
        row = read(cache / (key + ".json"))
        if row["model_identity"] != spec["identity"] or row["text_sha256"] != stable_hash(text):
            raise ValueError("Stale embedding vector")
        vector = np.asarray(row["vector"], dtype=np.float64)
        if not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 1e-5:
            raise ValueError("Invalid cached embedding vector")
        matrix.append(vector)
    result = np.asarray(matrix)
    if result.ndim != 2 or len(result) != len(texts):
        raise ValueError("Embedding shape changed")
    return result


async def deduplicate(rows, references, spec, work, *, cache, threshold=0.97):
    import numpy as np

    from Aevolve.inference.resources import resolve_spec

    spec = resolve_spec(spec)
    work = Path(work)
    binding = dict(
        candidates_sha256=stable_hash(rows),
        references_sha256=stable_hash(references),
        model=spec,
        threshold=threshold,
    )
    freeze(work / "binding.json", binding)
    if (work / "complete.json").exists():
        if read(work / "complete.json")["result_sha256"] != file_hash(work / "dedup.json"):
            raise ValueError("Embedding dedup result changed")
        return read(work / "dedup.json")
    if not 0 < threshold <= 1:
        raise ValueError("Invalid cosine threshold")
    combined = references + rows
    if not combined:
        raise ValueError("Empty embedding scope")
    matrix = await vectors([r["problem"] for r in combined], spec, work / "services", cache)
    prior = list(range(len(references)))
    exact = {canonical(r["problem"]) for r in references}
    kept = []
    decisions = []
    for index, row in enumerate(rows, len(references)):
        similarity = float(np.max(matrix[prior] @ matrix[index])) if prior else None
        duplicate = canonical(row["problem"]) in exact or similarity is not None and similarity >= threshold
        decisions.append(dict(problem_id=row["problem_id"], max_cosine=similarity, passed=not duplicate))
        if not duplicate:
            kept.append(row)
            prior.append(index)
            exact.add(canonical(row["problem"]))
    result = dict(
        kept=kept,
        decisions=decisions,
        threshold=threshold,
        reference_count=len(references),
        limits="Cosine and frozen family diagnostics do not prove mathematical novelty",
    )
    freeze(work / "dedup.json", result)
    freeze(work / "complete.json", dict(result_sha256=file_hash(work / "dedup.json")))
    return result
