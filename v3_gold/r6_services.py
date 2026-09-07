"""Own only the Linux vLLM processes started by this phase."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.parse import urlparse

import httpx

OWNED_PROCESSES = []
ACTIVE_PHASES = {}


def is_listening(url):
    address = urlparse(url)
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex(("127.0.0.1", address.port)) == 0


async def wait_released(urls, timeout=30):
    deadline = time.monotonic()+timeout
    while True:
        busy = [url for url in urls if is_listening(url)]
        if not busy: return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Owned vLLM shutdown left LISTEN endpoints: {busy}")
        await asyncio.sleep(.5)


def terminate_owned():
    for p in list(OWNED_PROCESSES):
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass


def launch_specs(cfg, role, logs):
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
    if not groups or any(not g for g in groups) or len(set(endpoints)) != len(endpoints) or len(groups) != len(endpoints) or len({g for group in groups for g in group}) != sum(map(len, groups)):
        raise ValueError(f"{role}: endpoints/GPU groups must match and GPUs must be disjoint")
    specs = []
    for i, (url, group) in enumerate(zip(endpoints, groups)):
        address = urlparse(url)
        if address.hostname not in {"127.0.0.1", "localhost"} or not address.port:
            raise ValueError("managed vLLM requires explicit localhost ports")
        cmd = ["conda", "run", "--no-capture-output", "-n", service.get("vllm_env", "vllm-cu128"),
               "python", "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
               "--served-model-name", cfg[role]["model"], "--host", "127.0.0.1", "--port", str(address.port),
               "--tensor-parallel-size", str(len(group)), "--gpu-memory-utilization", str(options.get("utilization", .95)),
               "--max-model-len", str(options["max_model_len"]),
               "--generation-config", "vllm", "--trust-remote-code", "--seed", str(cfg.get("seed",42))]
        if options.get("max_num_seqs", 32) is not None:
            cmd += ["--max-num-seqs", str(options.get("max_num_seqs", 32))]
        specs.append((url, group, cmd, logs / f"{role}_{i}.log"))
    return specs


@asynccontextmanager
async def services(cfg, role, logs):
    specs = launch_specs(cfg, role, logs)
    if not specs:
        yield
        return
    identity = [(url, group, cmd) for url,group,cmd,_ in specs]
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
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, group)), "VLLM_WORKER_MULTIPROC_METHOD":"spawn"}
            processes.append(subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
            OWNED_PROCESSES.append(processes[-1])
            print(f"Starting {role}: {url}, GPUs={group}, TP={len(group)}; log={log}", flush=True)
        deadline = time.monotonic() + cfg["managed_services"].get("startup_timeout", 900)
        async with httpx.AsyncClient(timeout=5) as http:
            pending = set(range(len(specs)))
            while pending:
                for i in list(pending):
                    if processes[i].poll() is not None:
                        raise RuntimeError(f"{role} replica {i} exited; inspect {specs[i][3]}")
                    try:
                        response = await http.get(specs[i][0].rstrip("/")+"/models")
                        if response.status_code == 200 and cfg[role]["model"] in {r["id"] for r in response.json().get("data", [])}:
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
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        for p in processes:
            try: await asyncio.to_thread(p.wait, timeout=20)
            except subprocess.TimeoutExpired:
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                await asyncio.to_thread(p.wait)
            # A conda launcher can exit before its vLLM descendants.
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            if p in OWNED_PROCESSES:
                OWNED_PROCESSES.remove(p)
        for handle in handles: handle.close()
        if processes:
            await wait_released([specs[i][0] for i in range(len(processes))])
