"""Deployment bindings, separate from scientific study configuration.

AVAILABLE_GPUS is mandatory for execution. TARGET_GPUS/EDITOR_GPUS and
TRAIN_GPUS must be subsets. TRAIN_GPU defaults to the first allowed member.
This module never infers allocation from GPU utilization.
"""

import os
from contextlib import contextmanager

from Aevolve.core.io import read
from Aevolve.inference.r6_services import gpu_list


def load_deployment(path):
    value = read(path)
    if set(value) - {"environment", "tokenizer_path", "vllm_env", "judge", "initial_model", "roles"}:
        raise ValueError("Unknown deployment setting")
    if not value.get("tokenizer_path") or not isinstance(value.get("environment"), dict):
        raise ValueError("Explicit tokenizer and environment required")
    return value


@contextmanager
def environment(deployment, phase, *, training_gpus=None, training_allowed=None):
    changes = dict(deployment["environment"])
    allowed = gpu_list(str(changes.get("AVAILABLE_GPUS", "")), "AVAILABLE_GPUS")
    for name in ("TARGET_GPUS", "EDITOR_GPUS", "TRAIN_GPUS"):
        chosen = gpu_list(str(changes.get(name, ",".join(map(str, allowed)))), name)
        if not set(chosen) <= set(allowed):
            raise ValueError(name + " outside AVAILABLE_GPUS")
        changes[name] = ",".join(map(str, chosen))
    if training_gpus is not None:
        if not training_gpus or not set(training_gpus) <= set(allowed):
            raise ValueError("Training manifest outside deployment allocation")
        changes.update(TRAIN_GPUS=",".join(map(str, training_gpus)), TRAIN_GPU=str(training_gpus[0]))
    if training_allowed is not None:
        if (
            not training_allowed
            or not set(training_allowed) <= set(allowed)
            or not set(training_gpus or []) <= set(training_allowed)
        ):
            raise ValueError("Frozen training allowlist outside deployment allocation")
        allowed = training_allowed
        changes["AVAILABLE_GPUS"] = ",".join(map(str, allowed))
        changes["TARGET_GPUS"] = changes["EDITOR_GPUS"] = changes["AVAILABLE_GPUS"]
    train = int(changes.get("TRAIN_GPU", allowed[0]))
    if train not in allowed:
        raise ValueError("TRAIN_GPU outside AVAILABLE_GPUS")
    changes["TRAIN_GPU"] = str(train)
    if phase == "raw":
        changes["TARGET_TP"] = "1"
    elif phase == "grade":
        if len(gpu_list(changes["EDITOR_GPUS"], "EDITOR_GPUS")) < 2:
            raise ValueError("TP2 grading needs at least two allowed editor GPUs")
        changes["EDITOR_TP"] = "2"
    changes.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    bypass = list(
        dict.fromkeys([*os.environ.get("NO_PROXY", "").split(","), "127.0.0.1", "localhost", "::1"])
    )
    changes["NO_PROXY"] = changes["no_proxy"] = ",".join(filter(None, bypass))
    previous = {key: os.environ.get(key) for key in changes}
    os.environ.update({key: str(value) for key, value in changes.items()})
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
