"""Sequential managed inference with explicit allocation and owned EOF cleanup.

AVAILABLE_GPUS is required for managed services. TARGET_GPUS and EDITOR_GPUS
are optional subsets. TRAIN_GPU defaults to the first allowed physical GPU.
"""

import asyncio
import os
import subprocess
import sys
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path

from Aevolve.core.io import atomic_json, freeze, stable_hash

from .identity import checkpoint_fingerprint
from .r6_services import configure_resources, gpu_list, validate_external
from .worker_guard import stop_owned

_service_session = ContextVar("managed_service_session", default=None)


class _ServiceSession:
    """One owned pool at a time; request batches remain sequential."""

    def __init__(self):
        self.active = None
        self.in_use = False

    async def acquire(self, cfg, path):
        key = stable_hash(
            dict(
                services=cfg["managed_services"],
                seed=cfg["seed"],
                model=cfg["target"]["model"],
                identity=cfg["target"]["identity"],
                api_bases=cfg["target"]["api_bases"],
            )
        )
        reused = self.active is not None and self.active["key"] == key
        if not reused:
            await self.release()
            token = uuid.uuid4().hex
            timing_path = path.parents[2] / "timing" / (token + ".json")
            started = time.monotonic()
            gpus = sum(map(len, cfg["managed_services"]["target"]["gpu_groups"]))
            stack = AsyncExitStack()
            try:
                await stack.enter_async_context(managed_target(path, path.parent / "logs"))
            except BaseException:
                await stack.aclose()
                self.record(timing_path, started, gpus, "FAILED", token)
                raise
            self.active = dict(
                key=key,
                stack=stack,
                path=path,
                token=token,
                timing_path=timing_path,
                started=started,
                gpus=gpus,
            )
        atomic_json(
            path.parents[2] / "service_binding.json",
            dict(
                session_id=self.active["token"],
                reused=reused,
                deployment=str(self.active["path"].resolve()),
                gpu_groups=cfg["managed_services"]["target"]["gpu_groups"],
                api_bases=cfg["target"]["api_bases"],
            ),
        )

    @staticmethod
    def record(path, started, gpus, status, token):
        seconds = time.monotonic() - started
        atomic_json(
            path,
            dict(
                wall_seconds=seconds,
                physical_gpu_count=gpus,
                gpu_hours=seconds * gpus / 3600,
                status=status,
                kind="service_lifetime",
                session_id=token,
            ),
        )

    async def release(self):
        active, self.active = self.active, None
        if active is None:
            return
        status = "FAILED"
        try:
            await active["stack"].aclose()
            status = "COMPLETE"
        finally:
            self.record(active["timing_path"], active["started"], active["gpus"], status, active["token"])


@asynccontextmanager
async def reuse_model_services():
    """Retain compatible pools within a scope; release before switching or exiting.

    Nested scopes share ownership. This does not combine prompts or responses,
    and it never adopts an external pool. Concurrent requests belong inside a
    batch, not in overlapping model_phase contexts.
    """
    if _service_session.get() is not None:
        yield
        return
    session = _ServiceSession()
    token = _service_session.set(session)
    try:
        yield
    finally:
        try:
            await session.release()
        finally:
            _service_session.reset(token)


def shared_service_timing():
    return _service_session.get() is not None


@contextmanager
def _target_environment(spec, target):
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    prefix = "TARGET" if target else "EDITOR"
    chosen = os.environ.get(prefix + "_GPUS", ",".join(map(str, allowed)))
    tp = os.environ.get(prefix + "_TP", str(spec.get("tp", 1)))
    original = {k: os.environ.get(k) for k in ("TARGET_GPUS", "TARGET_TP", "TARGET_SERVICE_MODE")}
    os.environ.update(TARGET_GPUS=chosen, TARGET_TP=tp, TARGET_SERVICE_MODE="managed")
    try:
        yield int(tp)
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@asynccontextmanager
async def guarded_process(command, directory, *, ready=None, env=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "guard.log").open("ab") as log:
        process = subprocess.Popen(
            command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=log, start_new_session=True
        )
        try:
            if ready is not None:
                deadline = time.monotonic() + 960
                while not ready.exists():
                    if process.poll() is not None:
                        raise RuntimeError(f"Managed guard exited; inspect {log.name}")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Managed startup timed out; inspect {log.name}")
                    await asyncio.sleep(0.5)
            yield process
        finally:
            process.stdin.close()
            deadline = time.monotonic() + 45
            while process.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.2)
            if process.poll() is None:
                stop_owned(process)
                raise RuntimeError(f"Guard cleanup timed out; inspect {log.name}")
            if process.returncode:
                raise RuntimeError(f"Guard failed ({process.returncode}); inspect {log.name}")


@asynccontextmanager
async def managed_target(config, directory):
    """Reuse the existing service guard, with polling for portable child reaping."""
    token = uuid.uuid4().hex
    directory = Path(directory).resolve()
    command = [
        sys.executable,
        "-m",
        "Aevolve.inference.stable_guard",
        "--config",
        str(config.resolve()),
        "--directory",
        str(directory),
        "--token",
        token,
    ]
    async with guarded_process(command, directory, ready=directory / (token + ".ready.json")):
        yield


def training_gpu():
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    gpu = int(os.environ.get("TRAIN_GPU", allowed[0]))
    if gpu not in allowed:
        raise ValueError("TRAIN_GPU must belong to AVAILABLE_GPUS")
    return gpu


def resolve_spec(spec):
    spec = dict(spec)
    if spec.get("checkpoint_path"):
        path = Path(os.path.expandvars(spec["checkpoint_path"])).expanduser().resolve()
        spec["checkpoint_path"] = str(path)
        identity = checkpoint_fingerprint(path)
        if (
            spec.get("identity", "").startswith("local_checkpoint_metadata_v1:")
            and spec["identity"] != identity
        ):
            raise ValueError("Configured checkpoint identity changed")
        spec["identity"] = identity
    if spec.get("tokenizer_path"):
        tokenizer = Path(os.path.expandvars(spec["tokenizer_path"])).expanduser().resolve()
        if not (tokenizer / "tokenizer_config.json").is_file():
            raise FileNotFoundError(f"Tokenizer config missing: {tokenizer}")
        spec["tokenizer_path"] = str(tokenizer)
        spec["tokenizer_identity"] = checkpoint_fingerprint(tokenizer)
    if not spec.get("identity"):
        raise ValueError("Pin model identity or supply checkpoint_path")
    return spec


@asynccontextmanager
async def model_phase(spec, work, *, target=False):
    spec = resolve_spec(spec)
    session = _service_session.get()
    if session is not None and session.in_use:
        raise RuntimeError("Overlapping model phases cannot share an owned service; batch requests together")
    if not spec.get("managed", False):
        # A true remote API consumes no local GPU and can run between two
        # batches served by the same managed checkpoint.  Keep that pool warm.
        # A non-managed local checkpoint may own GPUs outside this guard, so it
        # still forms a resource boundary and releases the managed pool first.
        if spec.get("checkpoint_path"):
            if session is not None:
                await session.release()
            await validate_external(
                dict(
                    target={**spec, "max_model_len": spec.get("max_model_len", 16384)},
                    managed_services={"target": {"model_path": spec["checkpoint_path"]}},
                ),
                "target",
            )
        yield spec
        return
    stack = AsyncExitStack()
    if session is not None:
        session.in_use = True
    try:
        # The guard inherits the effective allocation at launch. Restore the
        # caller's environment before yielding so later roles retain their own TP.
        with _target_environment(spec, target) as tp:
            spec["tp"] = tp
            cfg = configure_resources(
                dict(
                    seed=42,
                    target=spec,
                    managed_services=dict(
                        enabled=True,
                        vllm_env=spec.get("vllm_env", "vllm-cu128"),
                        target=dict(
                            model_path=spec["checkpoint_path"],
                            gpu_groups=[],
                            max_model_len=spec.get("max_model_len", 16384),
                            max_num_seqs=spec.get("concurrency", 8),
                            utilization=spec.get("utilization", 0.90),
                            **{
                                k: spec[k]
                                for k in (
                                    "hf_overrides",
                                    "runner",
                                    "convert",
                                    "pooler_config",
                                    "cpu_offload_gb",
                                    "enforce_eager",
                                    "enable_expert_parallel",
                                    "moe_backend",
                                    "language_model_only",
                                    "reasoning_config",
                                    "reasoning_parser",
                                    "reasoning_parser_plugin",
                                    "logits_processors",
                                    "logprobs_mode",
                                    "tokenizer_path",
                                    "max_num_batched_tokens",
                                    "enable_prefix_caching",
                                    "enable_chunked_prefill",
                                    "stable_worker_cls",
                                    "server_environment",
                                )
                                if k in spec
                            },
                        ),
                    ),
                ),
                "target",
            )
            path = Path(work) / "deployments" / stable_hash(cfg) / "config.json"
            freeze(path, cfg)
            if session is None:
                await stack.enter_async_context(managed_target(path, path.parent / "logs"))
            else:
                await session.acquire(cfg, path)
        yield cfg["target"]
    finally:
        try:
            await stack.aclose()
        finally:
            if session is not None:
                session.in_use = False


async def gpu_worker(command, work):
    """One training/gradient subprocess; its guard releases it on parent death."""
    await gpu_worker_on(command, work, [training_gpu()])


async def gpu_worker_on(command, work, physical_gpus):
    """Run one owned worker on an explicit nonempty AVAILABLE_GPUS subset.

    Separate callers may schedule disjoint subsets concurrently.  The worker
    receives both CUDA_VISIBLE_DEVICES and TRAIN_GPU, so old single-GPU workers
    and newer multi-GPU manifests share the same allocation contract.
    """
    session = _service_session.get()
    if session is not None:
        if session.in_use:
            raise RuntimeError("Cannot start training during an active inference batch")
        await session.release()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    physical_gpus = [int(gpu) for gpu in physical_gpus]
    if (
        not physical_gpus
        or len(set(physical_gpus)) != len(physical_gpus)
        or not set(physical_gpus) <= set(allowed)
    ):
        raise ValueError("Worker physical_gpus must be a unique nonempty AVAILABLE_GPUS subset")
    visible = ",".join(map(str, physical_gpus))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible, "TRAIN_GPU": str(physical_gpus[0])}
    async with guarded_process(
        [sys.executable, "-m", "Aevolve.inference.worker_guard", *command], work, env=env
    ) as process:
        while process.poll() is None:
            await asyncio.sleep(0.2)
