"""Launch four disjoint single-GPU vLLM NLL processes, then merge their shards."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .contracts import stable_hash
from .parallel_kbu import stop_services
from .utility import atomic_json


def partition_rows(rows, replicas=4):
    unique = {stable_hash(row): row for row in rows}
    shards = [[] for _ in range(replicas)]
    for i, row in enumerate(unique.values()):
        shards[i % replicas].append(row)
    return shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--vllm-env", default="vllm-cu128")
    parser.add_argument("--seconds", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",")]
    if len(gpus) != 4 or len(set(gpus)) != 4 or not all(gpus) or not 1 <= args.batch_size <= 32 or args.seconds <= 0:
        raise ValueError("requires four distinct GPUs, batch size 1..32 and positive time budget")
    for target in [args.output.resolve(), args.cache.resolve()]:
        if target == args.parent.resolve() or args.parent.resolve() in target.parents:
            raise ValueError("output/cache must not modify R4")
    parent = json.loads((args.parent / "final_result.json").read_text(encoding="utf-8"))
    labels = json.loads((args.output / "calibration_labels.json").read_text(encoding="utf-8"))
    rows = [{"input": c["problem"], "output": c["training_output"]} for c in parent["results"]]
    rows += [{"input": r["input"], "output": r["output"]} for r in labels]
    shards = partition_rows(rows)
    jobs = args.output / "vllm_jobs"; jobs.mkdir(exist_ok=True)
    logs_dir = args.output / "logs"; logs_dir.mkdir(exist_ok=True)
    processes, logs, paths = [], [], []
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for replica, (gpu, shard) in enumerate(zip(gpus, shards)):
            result_path = jobs / f"replica_{replica}.result.json"
            job = {"replica": replica, "model": str(args.model.resolve()), "rows": shard,
                   "batch_size": args.batch_size, "cache": str(args.cache.resolve()), "result": str(result_path.resolve())}
            job_path = jobs / f"replica_{replica}.json"
            atomic_json(job_path, job)
            # Never merge stale success files after a failed child process.
            if result_path.exists(): result_path.unlink()
            log = (logs_dir / f"nll_gpu_{gpu}.log").open("a", encoding="utf-8"); logs.append(log)
            process = subprocess.Popen(["conda", "run", "--no-capture-output", "-n", args.vllm_env,
                "python", "-m", "Aevolve.v3_gold.vllm_nll_worker", "--job", str(job_path.resolve())],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
                start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            processes.append(process); paths.append(result_path)
            print(f"Independent vLLM replica {replica}: GPU {gpu}, TP=1, utilization=0.95, max-num-seqs=32, {len(shard)} examples", flush=True)
        deadline = time.monotonic() + args.seconds
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("NLL child failed; inspect logs/nll_gpu_*.log")
            if time.monotonic() >= deadline:
                raise TimeoutError("four-GPU NLL deadline reached; per-example cache preserved")
            time.sleep(1)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("NLL child failed")
        results, worker = {}, None
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            if worker is not None and worker != data["worker"]:
                raise ValueError("replica configurations differ")
            worker = data["worker"]
            if set(results) & set(data["results"]):
                raise ValueError("duplicate shard result")
            results.update(data["results"])
        if set(results) != {stable_hash(row) for row in rows}:
            raise ValueError("missing/extra NLL results")
        atomic_json(args.output / "vllm_nll_results.json", {"worker": worker, "results": results,
            "replicas": gpus, "input_hash": stable_hash(rows), "status": "COMPLETE"})
    finally:
        stop_services(processes)
        for log in logs: log.close()


if __name__ == "__main__": main()
