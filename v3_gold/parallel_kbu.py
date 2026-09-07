"""Owned, identical dual-vLLM services for the fixed-candidate KBU stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import httpx

from .contracts import stable_hash
from .utility import atomic_json, cached_post, parse_target


def sample_all(candidates, manifest, config, output, http):
    """Fixed round-robin routing and independent per-replica concurrency limits."""
    pools = [ThreadPoolExecutor(max_workers=config["concurrency"]) for _ in config["ports"]]
    pending = []
    fingerprint = stable_hash(config)
    (output / "raw_calls").mkdir(exist_ok=True)

    def sample(candidate, j, replica):
        seed = manifest["seed"] + j * 997
        body = {"model": manifest["target_model"], "messages": [{"role": "user", "content":
                candidate["problem"] + "\nPlease reason step by step and put the final answer in \\boxed{}."}],
                "temperature": 0.7, "top_p": 0.9, "top_k": -1, "repetition_penalty": 1.0,
                "max_tokens": manifest["target_max_tokens"], "seed": seed,
                "chat_template_kwargs": {"enable_thinking": True}}
        endpoint = f"http://127.0.0.1:{config['ports'][replica]}/v1/chat/completions"
        raw = cached_post(http, output, endpoint, body, fingerprint)
        return {"seed": seed, "replica": replica, **parse_target(raw, candidate["answer_type"])}

    try:
        for i, candidate in enumerate(candidates):
            futures = []
            for j in range(manifest["kbu_samples"]):
                replica = (i * manifest["kbu_samples"] + j) % len(pools)
                futures.append(pools[replica].submit(sample, candidate, j, replica))
            pending.append((candidate, futures))
        trials = {}
        for i, (candidate, futures) in enumerate(pending, 1):
            trials[candidate["sample_id"]] = [f.result() for f in futures]
            print(f"KBU [{i}/{len(candidates)}] {candidate['slot_id']}", flush=True)
        return trials
    finally:
        for pool in pools:
            pool.shutdown(wait=True, cancel_futures=True)


def stop_services(processes):
    # Kill only groups created by this invocation, including surviving children.
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        alive = False
        for process in processes:
            process.poll()
            try:
                os.killpg(process.pid, 0)
                alive = True
            except ProcessLookupError:
                pass
        if not alive:
            break
        time.sleep(.5)
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vllm-env", default="vllm-cu128")
    parser.add_argument("--gpu-groups", default="0,1;2,3")
    parser.add_argument("--ports", default="8005,8006")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--memory-utilization", type=float, default=.9)
    parser.add_argument("--startup-timeout", type=int, default=900)
    args = parser.parse_args()
    groups = [g.split(",") for g in args.gpu_groups.split(";")]
    ports = [int(p) for p in args.ports.split(",")]
    devices = [d for group in groups for d in group]
    if (len(groups) != 2 or any(len(g) != 2 for g in groups) or len(set(devices)) != 4
            or len(ports) != 2 or len(set(ports)) != 2 or args.concurrency < 1):
        raise ValueError("need two disjoint two-GPU groups, two distinct ports and positive concurrency")
    model = args.model.resolve()
    if not (model / "config.json").is_file():
        raise ValueError("model must be a local checkpoint directory")
    manifest = json.loads((args.output / "utility_manifest.json").read_text(encoding="utf-8"))
    if Path(manifest["kbu_results"]).resolve() != (args.output / "kbu_results.json").resolve():
        raise ValueError("manifest is not configured for this staged KBU output")
    candidates = json.loads((args.output / "candidates.json").read_text(encoding="utf-8"))
    version = subprocess.check_output(["conda", "run", "--no-capture-output", "-n", args.vllm_env,
        "python", "-c", "import vllm; print(vllm.__version__)"], text=True).strip()
    files = {str(p.relative_to(model)): [p.stat().st_size, p.stat().st_mtime_ns]
             for p in sorted(model.rglob("*")) if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".model"}}
    shared = ["--model", str(model), "--served-model-name", manifest["target_model"],
              "--host", "127.0.0.1", "--tensor-parallel-size", "2", "--dtype", "bfloat16",
              "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", str(args.memory_utilization),
              "--max-num-seqs", str(args.concurrency), "--generation-config", "vllm",
              "--seed", str(manifest["seed"]), "--trust-remote-code"]
    config = {"backend": "dual_vllm", "model": str(model),
              "checkpoint_stat_fingerprint": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
              "vllm_version": version, "gpu_groups": groups, "ports": ports, "concurrency": args.concurrency,
              "shared_server_arguments": shared, "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path = args.output / "sampling_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("sampling configuration changed; use a new output directory")
    atomic_json(config_path, config)
    final_path = args.output / "kbu_results.json"
    if final_path.exists():
        previous = json.loads(final_path.read_text(encoding="utf-8"))
        if (previous["manifest_hash"] != stable_hash(manifest) or previous["sampling_config"] != config
                or previous["evaluation_status"] != "KBU_COMPLETE"):
            raise ValueError("completed KBU provenance mismatch")
        print("KBU already complete; reusing frozen stage without starting vLLM.", flush=True)
        return
    processes, logs = [], []
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        # Verify both ports before starting either service; do not attach to unrelated servers.
        for port in ports:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        (args.output / "logs").mkdir(exist_ok=True)
        for replica, (group, port) in enumerate(zip(groups, ports)):
            log = (args.output / "logs" / f"kbu_vllm_{replica}.log").open("a", encoding="utf-8")
            logs.append(log)
            process = subprocess.Popen(["conda", "run", "--no-capture-output", "-n", args.vllm_env,
                "python", "-m", "vllm.entrypoints.openai.api_server", *shared, "--port", str(port)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(group)},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            print(f"Starting KBU replica {replica}: GPU {','.join(group)}, port {port}", flush=True)
        with httpx.Client(timeout=1800.0) as http:
            deadline = time.monotonic() + args.startup_timeout
            waiting = set(ports)
            while waiting:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("vLLM exited; inspect logs/kbu_vllm_*.log")
                if time.monotonic() > deadline:
                    raise TimeoutError("vLLM startup timeout")
                for port in list(waiting):
                    try:
                        response = http.get(f"http://127.0.0.1:{port}/v1/models", timeout=2)
                        response.raise_for_status()
                        if manifest["target_model"] in [r["id"] for r in response.json()["data"]]:
                            waiting.remove(port)
                    except httpx.HTTPError:
                        pass
                if waiting:
                    time.sleep(2)
            trials = sample_all(candidates, manifest, config, args.output, http)
        atomic_json(final_path, {"evaluation_status": "KBU_COMPLETE", "manifest_hash": stable_hash(manifest),
                                "sampling_config": config, "trials": trials})
    finally:
        stop_services(processes)
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
