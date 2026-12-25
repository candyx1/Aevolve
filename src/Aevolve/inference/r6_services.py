"""Own only the Linux vLLM processes started by this phase."""

import asyncio
import copy
import json
import os
import signal
import socket
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx

OWNED_PROCESSES = []
ACTIVE_PHASES = {}


def startup_failure(role, index, spec, exit_code):
    url, group, _, log = spec
    try:
        with log.open("rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 12000))
            tail = "\n".join(handle.read().decode("utf-8", errors="replace").splitlines()[-60:])
    except OSError as exc:
        tail = f"Log unavailable: {type(exc).__name__}"
    return RuntimeError(
        f"{role} replica {index} exited (code={exit_code}, physical GPUs={group}, endpoint={url}); "
        f"inspect {log}\n--- service log tail ---\n{tail}"
    )


def gpu_list(value, name):
    parts = value.split(",")
    if not parts or any(not p.strip().isdigit() for p in parts):
        raise ValueError(f"{name} must be a nonempty comma-separated list of physical GPU indices")
    ids = [int(p.strip()) for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate GPUs")
    return ids


def configure_resources(cfg, role):
    """Apply explicit physical GPU allocation before manifesting or launching."""
    cfg = copy.deepcopy(cfg)
    service = cfg.get("managed_services", {})
    options = service.get(role, {})
    external = role == "target" and os.environ.get("TARGET_SERVICE_MODE", "managed") == "external"
    if role == "target" and os.environ.get("TARGET_SERVICE_MODE", "managed") not in {"managed", "external"}:
        raise ValueError("TARGET_SERVICE_MODE must be managed or external")
    if (
        role not in service
        or role not in cfg
        or not service.get("enabled")
        or (not options.get("enabled", True) and not external)
    ):
        return cfg
    if "AVAILABLE_GPUS" not in os.environ:
        raise ValueError("AVAILABLE_GPUS is required for managed services")
    prefix = role.upper()
    allowed = (
        gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS") if "AVAILABLE_GPUS" in os.environ else None
    )
    value = os.environ.get(prefix + "_GPUS")
    chosen = gpu_list(value, prefix + "_GPUS") if value is not None else allowed
    if allowed is not None and chosen is not None and not set(chosen).issubset(allowed):
        raise ValueError(f"{prefix}_GPUS must be a subset of AVAILABLE_GPUS")
    groups = options.get("gpu_groups", [])
    if chosen is not None:
        tp = int(os.environ.get(prefix + "_TP", len(groups[0]) if groups else 1))
        if tp <= 0 or len(chosen) < tp:
            raise ValueError(f"{prefix}_TP requires at least {tp} available GPUs")
        # A final incomplete TP group stays unused, never padded with another GPU.
        groups = [chosen[i : i + tp] for i in range(0, len(chosen) - tp + 1, tp)]
        options["gpu_groups"] = groups
        options["unused_available_gpus"] = chosen[len(groups) * tp :]
        if role != "target":
            endpoints = cfg[role].get("api_bases") or [cfg[role]["api_base"]]
            port = int(os.environ.get(prefix + "_BASE_PORT", urlparse(endpoints[0]).port or 8005))
            if not 1 <= port <= 65535 - len(groups) + 1:
                raise ValueError(f"Invalid {prefix}_BASE_PORT")
            cfg[role]["api_bases"] = [f"http://127.0.0.1:{port + i}/v1" for i in range(len(groups))]
    if role == "target":
        if not groups or any(not g or not 0 <= g[0] <= 57534 for g in groups):
            raise ValueError("Invalid target GPU groups for fixed port mapping")
        if "TARGET_BASE_PORT" in os.environ and os.environ["TARGET_BASE_PORT"] != "8001":
            raise ValueError("Target ports are fixed: 8001 + first physical GPU; remove TARGET_BASE_PORT")
        cfg[role]["api_bases"] = [f"http://127.0.0.1:{8001 + g[0]}/v1" for g in groups]
        options["port_policy"] = "8001_PLUS_FIRST_PHYSICAL_GPU"
        options["external"] = external
        options["enabled"] = not external
    return cfg


def is_listening(url):
    address = urlparse(url)
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", address.port)) == 0


async def wait_released(urls, timeout=30):
    deadline = time.monotonic() + timeout
    while True:
        busy = [url for url in urls if is_listening(url)]
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Owned vLLM shutdown left LISTEN endpoints: {busy}")
        await asyncio.sleep(0.5)


def terminate_owned():
    for p in list(OWNED_PROCESSES):
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def launch_specs(cfg, role, logs):
    cfg = configure_resources(cfg, role)
    service = cfg.get("managed_services", {})
    if not service.get("enabled"):
        return []
    options = service[role]
    if not options.get("enabled", True):
        return []
    model = Path(os.path.expandvars(options["model_path"])).expanduser().resolve()
    if not (model / "config.json").is_file():
        raise ValueError(f"{role} model missing: {model}")
    endpoints = cfg[role].get("api_bases") or [cfg[role]["api_base"]]
    groups = options["gpu_groups"]
    if (
        not groups
        or any(not g for g in groups)
        or len(set(endpoints)) != len(endpoints)
        or len(groups) != len(endpoints)
        or len({g for group in groups for g in group}) != sum(map(len, groups))
    ):
        raise ValueError(f"{role}: endpoints/GPU groups must match and GPUs must be disjoint")
    specs = []
    for i, (url, group) in enumerate(zip(endpoints, groups)):
        address = urlparse(url)
        if address.hostname not in {"127.0.0.1", "localhost"} or not address.port:
            raise ValueError("managed vLLM requires explicit localhost ports")
        cmd = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            service.get("vllm_env", "vllm-cu128"),
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(model),
            "--served-model-name",
            cfg[role]["model"],
            "--host",
            "127.0.0.1",
            "--port",
            str(address.port),
            "--tensor-parallel-size",
            str(len(group)),
            "--gpu-memory-utilization",
            str(options.get("utilization", 0.95)),
            "--max-model-len",
            str(options["max_model_len"]),
            "--generation-config",
            "vllm",
            "--trust-remote-code",
            "--seed",
            str(cfg.get("seed", 42)),
        ]
        if options.get("max_num_seqs", 32) is not None:
            cmd += ["--max-num-seqs", str(options.get("max_num_seqs", 32))]
        if options.get("max_num_batched_tokens") is not None:
            value = options["max_num_batched_tokens"]
            if type(value) is not int or value < 1:
                raise ValueError("max_num_batched_tokens must be a positive integer")
            cmd += ["--max-num-batched-tokens", str(value)]
        for option in ("enable_prefix_caching", "enable_chunked_prefill"):
            if option in options:
                if type(options[option]) is not bool:
                    raise ValueError(option + " must be boolean")
                flag = option.replace("_", "-")
                cmd += ["--" + ("" if options[option] else "no-") + flag]
        if options.get("cpu_offload_gb") is not None:
            if options["cpu_offload_gb"] < 0:
                raise ValueError("cpu_offload_gb must be nonnegative")
            cmd += ["--cpu-offload-gb", str(options["cpu_offload_gb"])]
        if "hf_overrides" in options:
            overrides = options["hf_overrides"]
            if not isinstance(overrides, dict) or not overrides:
                raise ValueError("hf_overrides must be a nonempty explicit mapping")
            cmd += ["--hf-overrides", json.dumps(overrides, sort_keys=True)]
        if options.get("enforce_eager"):
            cmd += ["--enforce-eager"]
        if options.get("language_model_only"):
            cmd += ["--language-model-only"]
        if options.get("moe_backend"):
            cmd += ["--moe-backend", options["moe_backend"]]
        if options.get("reasoning_config"):
            cmd += ["--reasoning-config", json.dumps(options["reasoning_config"])]
        if options.get("enable_expert_parallel"):
            cmd += ["--enable-expert-parallel"]
        if options.get("reasoning_parser"):
            cmd += ["--reasoning-parser", options["reasoning_parser"]]
        if options.get("reasoning_parser_plugin"):
            plugin = Path(options["reasoning_parser_plugin"]).expanduser().resolve()
            if not plugin.is_file():
                raise ValueError(f"Reasoning parser plugin missing: {plugin}")
            cmd += ["--reasoning-parser-plugin", str(plugin)]
        if options.get("logits_processors"):
            cmd += ["--logits-processors", *options["logits_processors"]]
        if options.get("logprobs_mode"):
            cmd += ["--logprobs-mode", options["logprobs_mode"]]
        if options.get("runner"):
            cmd += ["--runner", options["runner"]]
        if options.get("convert"):
            cmd += ["--convert", options["convert"]]
        if options.get("pooler_config"):
            cmd += ["--pooler-config", json.dumps(options["pooler_config"])]
        if options.get("tokenizer_path"):
            tokenizer = Path(os.path.expandvars(options["tokenizer_path"])).expanduser().resolve()
            if not (tokenizer / "tokenizer_config.json").is_file():
                raise ValueError(f"{role} tokenizer missing: {tokenizer}")
            cmd += ["--tokenizer", str(tokenizer)]
        specs.append((url, group, cmd, logs / f"{role}_{i}.log"))
    return specs


async def validate_external(cfg, role):
    """Read-only identity preflight; never adopt or stop a user-owned process."""
    options = cfg["managed_services"][role]
    expected = str(Path(os.path.expandvars(options["model_path"])).expanduser().resolve())
    model = cfg[role]["model"]
    headers = {
        "Authorization": "Bearer " + os.environ.get(cfg[role].get("api_key_env", "TARGET_API_KEY"), "dummy")
    }
    async with httpx.AsyncClient(timeout=30) as http:
        for url in cfg[role]["api_bases"]:
            response = await http.get(url.rstrip("/") + "/models", headers=headers)
            response.raise_for_status()
            matches = [r for r in response.json().get("data", []) if r.get("id") == model]
            if len(matches) != 1 or matches[0].get("root") != expected:
                raise ValueError(
                    f"External {role} at {url} must serve id={model}, root={expected}. "
                    "Restart your service with the requested checkpoint before this stage; "
                    "a base-model service cannot evaluate a post-LoRA checkpoint."
                )
            limit = matches[0].get("max_model_len")
            if limit is not None and limit < cfg[role]["max_model_len"]:
                raise ValueError(
                    f"External {role} at {url} has max_model_len={limit}; need {cfg[role]['max_model_len']}"
                )


@asynccontextmanager
async def services(cfg, role, logs):
    cfg = configure_resources(cfg, role)
    if cfg.get("managed_services", {}).get(role, {}).get("external"):
        await validate_external(cfg, role)
        yield
        return
    specs = launch_specs(cfg, role, logs)
    if not specs:
        yield
        return
    identity = [(url, group, cmd) for url, group, cmd, _ in specs]
    if role in ACTIVE_PHASES:
        active = ACTIVE_PHASES[role]
        if active[0] != identity or any(p.poll() is not None for p in active[1]):
            raise RuntimeError(f"{role} phase pool differs or exited")
        yield
        return
    if os.name != "posix":
        raise ValueError("Managed vLLM services run on the remote Linux host")
    processes, handles = [], []
    try:
        # Refuse occupied ports; never adopt or terminate someone else's service.
        for url, _, _, _ in specs:
            if is_listening(url):
                raise RuntimeError(f"Endpoint already LISTENing: {url}; refusing to adopt an unowned service")
        logs.mkdir(parents=True, exist_ok=True)
        for url, group, cmd, log in specs:
            handle = log.open("w", encoding="utf-8")
            handles.append(handle)
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, group)),
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
            processes.append(
                subprocess.Popen(
                    cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
            OWNED_PROCESSES.append(processes[-1])
            print(f"Starting {role}: {url}, GPUs={group}, TP={len(group)}; log={log}", flush=True)
        deadline = time.monotonic() + cfg["managed_services"].get("startup_timeout", 900)
        async with httpx.AsyncClient(timeout=5) as http:
            pending = set(range(len(specs)))
            while pending:
                # A replica that was ready can still die while others warm up.
                for i, process in enumerate(processes):
                    code = process.poll()
                    if code is not None:
                        raise startup_failure(role, i, specs[i], code)
                for i in list(pending):
                    try:
                        response = await http.get(specs[i][0].rstrip("/") + "/models")
                        if response.status_code == 200 and cfg[role]["model"] in {
                            r["id"] for r in response.json().get("data", [])
                        }:
                            pending.remove(i)
                    except (httpx.HTTPError, ValueError, KeyError):
                        pass
                if pending:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{role} replicas not ready: {sorted(pending)}; logs={logs}")
                    await asyncio.sleep(2)
        ACTIVE_PHASES[role] = (identity, processes)
        yield
    finally:
        ACTIVE_PHASES.pop(role, None)
        for p in processes:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for p in processes:
            try:
                await asyncio.to_thread(p.wait, timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await asyncio.to_thread(p.wait)
            # A conda launcher can exit before its vLLM descendants.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if p in OWNED_PROCESSES:
                OWNED_PROCESSES.remove(p)
        for handle in handles:
            handle.close()
        if processes:
            await wait_released([specs[i][0] for i in range(len(processes))])
