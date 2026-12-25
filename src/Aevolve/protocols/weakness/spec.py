"""Portable COMMON805-style budgets; paths are bound to a caller workspace."""

import re
from dataclasses import dataclass
from pathlib import Path

from Aevolve.core.io import read
from Aevolve.evaluation.sampling import measurement_seeds

PROTOCOL = "WEAKNESS_FROZEN_COMMON_V1"
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class WeaknessSpec:
    name: str
    run_root: Path
    storage_root: Path
    verified: Path
    questions: Path
    tree: Path
    labels: Path
    sample_count: int
    epochs: int
    checkpoint_epochs: tuple
    learning_rate: float
    seed: int
    benchmark_counts: dict
    seed_indices: tuple

    @property
    def manifest_path(self):
        return self.run_root / "training_runs" / self.name / "manifest.json"


def load_spec(path, *, workspace=None):
    path = Path(path).resolve()
    root = Path.cwd().resolve() if workspace is None else Path(workspace).resolve()
    data = read(path)
    required = {
        "version",
        "protocol",
        "name",
        "run_root",
        "storage_root",
        "inputs",
        "sample_count",
        "training",
        "evaluation",
        "generation_policy",
    }
    if set(data) != required or data["version"] != 1 or data["protocol"] != PROTOCOL:
        raise ValueError("Unsupported weakness study schema")
    if not isinstance(data["name"], str) or not SAFE_NAME.fullmatch(data["name"]):
        raise ValueError("Invalid study name")
    if data["generation_policy"] != "frozen_verified_common":
        raise ValueError("This adapter consumes frozen verified proofs; generation is a separate protocol")
    if type(data["sample_count"]) is not int or data["sample_count"] < 1:
        raise ValueError("sample_count must be positive")
    training, evaluation = data["training"], data["evaluation"]
    if set(training) != {"epochs", "checkpoint_epochs", "learning_rate", "seed", "scheduler"}:
        raise ValueError("Unknown training budget field")
    epochs, saved = training["epochs"], training["checkpoint_epochs"]
    if (
        type(epochs) is not int
        or epochs < 1
        or not isinstance(saved, list)
        or not saved
        or any(type(e) is not int or not 1 <= e <= epochs for e in saved)
        or saved != sorted(set(saved))
        or saved[-1] != epochs
    ):
        raise ValueError("Checkpoints must include the fixed final epoch")
    if (
        training["scheduler"] != "cosine"
        or training["learning_rate"] != 1e-6
        or type(training["seed"]) is not int
    ):
        raise ValueError("This budget comparison fixes initial1e-6 cosine and explicit RNG seed")
    if set(evaluation) != {"counts", "seed_indices", "weights", "primary_epoch"}:
        raise ValueError("Unknown evaluation scope field")
    if evaluation["counts"] not in ({"math500": 500, "omni600": 600}, {"math500": 1500, "omni600": 1500}):
        raise ValueError("Only MATH/OMNI1100 or explicit3000 are supported")
    if evaluation["weights"] != {"math500": 500, "omni600": 600} or evaluation["primary_epoch"] != epochs:
        raise ValueError("Use500:600 weights and predeclare the final epoch")
    seeds = measurement_seeds(dict(kind="benchmark", seed_indices=evaluation["seed_indices"]))
    inputs = data["inputs"]
    if set(inputs) != {"verified", "questions", "tree", "labels"}:
        raise ValueError("Explicit verified proofs/questions/tree/labels required")

    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Empty artifact path")
        p = Path(value).expanduser()
        return p.resolve() if p.is_absolute() else (root / p).resolve()

    return WeaknessSpec(
        data["name"],
        resolve(data["run_root"]),
        resolve(data["storage_root"]),
        *(resolve(inputs[k]) for k in ("verified", "questions", "tree", "labels")),
        data["sample_count"],
        epochs,
        tuple(saved),
        training["learning_rate"],
        training["seed"],
        evaluation["counts"],
        tuple(seeds),
    )
