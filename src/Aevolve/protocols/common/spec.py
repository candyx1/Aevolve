"""Explicit experiment identity and paths; no per-experiment module globals."""

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


def default_repository():
    """Find a source checkout; installed wheels use the caller's workspace."""
    package = Path(__file__).resolve().parents[2]
    if (package / "configs" / "experiments").is_dir():
        return package  # Original cluster checkout, before the src-layout export.
    for parent in package.parents:
        metadata = parent / "pyproject.toml"
        if metadata.is_file():
            try:
                if tomllib.loads(metadata.read_text()).get("project", {}).get("name") == "aevolve":
                    return parent
            except (OSError, tomllib.TOMLDecodeError):
                continue
    return Path.cwd()


REPOSITORY = default_repository()
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class StudySpec:
    name: str
    run_root: Path
    storage_root: Path
    arms: tuple
    epochs: tuple
    initial_epoch: int
    baseline_label: str
    baseline_directory: Path
    baseline_mode: str
    benchmark_questions: Path
    scratch_root: Path

    @property
    def expected_points(self):
        return len(self.arms) * len(self.epochs) * 2

    def points(self):
        for arm in self.arms:
            for epoch in self.epochs:
                for kind in ("benchmark", "difficulty"):
                    yield dict(label=f"{arm}_E{epoch}_{kind}", arm=arm, epoch=epoch, kind=kind)

    def manifest_path(self, arm):
        return self.run_root / "training_runs" / arm / "manifest.json"


def load_spec(path, *, repository=None):
    repository = default_repository() if repository is None else Path(repository).expanduser().resolve()
    path = Path(path)
    if not path.is_absolute():
        path = Path(repository) / path
    data = json.loads(path.read_text())
    required = {
        "version",
        "name",
        "run_root",
        "storage_root",
        "arms",
        "epochs",
        "initial_epoch",
        "baseline",
        "benchmark_questions",
        "scratch_root",
        "benchmarks",
        "generation_policy",
    }
    if not isinstance(data, dict) or set(data) != required or data["version"] != 1:
        raise ValueError("Unsupported study schema or unknown/missing fields")
    if data["generation_policy"] != "frozen_existing":
        raise ValueError(
            "This adapter only consumes frozen existing problems; new generation needs its own reviewed adapter"
        )
    if data["benchmarks"] != {"math500": 500, "omni600": 600}:
        raise ValueError("Current benchmark scope is MATH500 + OMNI600 weighted 500:600")
    arms = data["arms"]
    if (
        not isinstance(arms, list)
        or not arms
        or any(not isinstance(a, str) or not SAFE_NAME.fullmatch(a) for a in arms)
    ):
        raise ValueError("Arms must be nonempty safe names")
    if len(set(arms)) != len(arms):
        raise ValueError("Duplicate arms")
    epochs = data["epochs"]
    if (
        not isinstance(epochs, list)
        or not epochs
        or any(type(e) is not int or e < 1 for e in epochs)
        or epochs != sorted(set(epochs))
    ):
        raise ValueError("Epochs must be sorted unique positive integers")
    if type(data["initial_epoch"]) is not int or data["initial_epoch"] < 0:
        raise ValueError("initial_epoch must be a nonnegative integer")
    if not isinstance(data["name"], str) or not SAFE_NAME.fullmatch(data["name"]):
        raise ValueError("Invalid study name")
    baseline = data["baseline"]
    if not isinstance(baseline, dict) or set(baseline) != {"label", "directory", "mode"}:
        raise ValueError("Explicit baseline label/directory/mode required")
    if baseline["mode"] not in ("published_point", "historical_common368_e1"):
        raise ValueError("Unknown baseline evidence adapter")
    if not isinstance(baseline["label"], str) or not SAFE_NAME.fullmatch(baseline["label"]):
        raise ValueError("Invalid baseline label")

    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Paths must be nonempty strings")
        p = Path(value).expanduser()
        return p if p.is_absolute() else Path(repository) / p

    return StudySpec(
        data["name"],
        resolve(data["run_root"]),
        resolve(data["storage_root"]),
        tuple(arms),
        tuple(epochs),
        data["initial_epoch"],
        baseline["label"],
        resolve(baseline["directory"]),
        baseline["mode"],
        resolve(data["benchmark_questions"]),
        resolve(data["scratch_root"]),
    )
