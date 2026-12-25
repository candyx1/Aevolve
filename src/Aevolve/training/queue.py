"""Serial training. AVAILABLE_GPUS required; TRAIN_GPUS subset; TRAIN_GPU first allowed by default. Only owned workers/resources are used."""

import fcntl
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from Aevolve.core.io import atomic_json, file_hash, freeze, read
from Aevolve.inference.availability import gpu_free

from .allocation import allocation
from .checkpoints import latest_checkpoint, validate_checkpoint


def run(root, arms):
    allowed, gpus = allocation()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    for arm in arms:
        a = root / "training_runs" / arm
        while not (a / "manifest.json").exists():
            atomic_json(
                root / ("training_queue_" + str(gpus[0]) + "_status.json"),
                dict(stage="WAIT_CALIBRATION_SELECTION", arm=arm, at=time.time()),
            )
            time.sleep(30)
        m = read(a / "manifest.json")
        assert m["physical_gpus"] == gpus and m["available_gpus"] == allowed
        out = Path(m["enhanced_run"]["training_directory"])
        out.mkdir(parents=True, exist_ok=True)
        freeze(out / "enhanced_run_owner.json", m["enhanced_run"])
        identity = out / "shared_backend_identity.json"
        if not identity.exists() and (
            (out / "result.json").exists() or any((out / "training_checkpoints").glob("checkpoint-*"))
        ):
            raise ValueError(
                "Historical training output requires its frozen backend; select a fresh output directory"
            )
        package = Path(__file__).resolve().parents[1]
        names = [
            "training/full_sft.py",
            "training/worker.py",
            "training/exports.py",
            "training/checkpoints.py",
            "training/model_config.py",
            "data/messages.py",
            "core/io.py",
        ]
        freeze(
            identity,
            dict(
                backend="NATIVE_QWEN_FULLSFT_SHARED_V2",
                manifest_sha256=file_hash(a / "manifest.json"),
                code_sha256={name: file_hash(package / name) for name in names},
            ),
        )
        lease_root = root / "gpu_leases"
        lease_root.mkdir(exist_ok=True)
        leases = []
        for gpu in sorted(gpus):
            handle = (lease_root / f"gpu_{gpu}.lock").open("a")
            fcntl.flock(handle, fcntl.LOCK_EX)
            leases.append(handle)
        latest = latest_checkpoint(out / "training_checkpoints", world_size=len(gpus))
        if (
            latest
            and validate_checkpoint(latest)["step"] == m["training"]["max_steps"]
            and (out / "result.json").exists()
        ):
            for handle in leases:
                handle.close()
            continue
        launch = a / "launch.json"
        if launch.exists():
            record = read(launch)
            assert record.get("host") == socket.gethostname(), (
                "Cannot adopt a remote or host-unqualified worker"
            )
            proc = Path("/proc") / str(record["pid"])

            def alive():
                return (
                    proc.exists()
                    and proc.stat().st_uid == record["uid"]
                    and (proc / "stat").read_text().split()[21] == record["start_ticks"]
                    and (proc / "stat").read_text().split()[2] != "Z"
                )

            if alive():
                atomic_json(
                    root / ("training_queue_" + str(gpus[0]) + "_status.json"),
                    dict(stage="ADOPT_LIVE_OWN_WORKER", arm=arm, pid=record["pid"], at=time.time()),
                )
                while alive():
                    time.sleep(10)
                latest = latest_checkpoint(out / "training_checkpoints", world_size=len(gpus))
                assert (
                    latest
                    and validate_checkpoint(latest)["step"] == m["training"]["max_steps"]
                    and (out / "result.json").exists()
                ), "Adopted worker stopped before completion"
                freeze(
                    a / "complete.json",
                    dict(
                        status="COMPLETE",
                        at=time.time(),
                        manifest_sha256=file_hash(a / "manifest.json"),
                        result_sha256=file_hash(out / "result.json"),
                        latest_full_state=str(latest),
                    ),
                )
                for handle in leases:
                    handle.close()
                continue
        grace = float(os.environ.get("TRAIN_IDLE_GRACE_SECONDS", "0"))
        assert grace >= 0
        idle_since = None
        while True:
            now = time.monotonic()
            if gpu_free(gpus):
                if idle_since is None:
                    idle_since = now
                if now - idle_since >= grace:
                    break
            else:
                idle_since = None
            atomic_json(
                root / ("training_queue_" + str(gpus[0]) + "_status.json"),
                dict(
                    stage="WAIT_CONTINUOUS_IDLE_GPUS",
                    arm=arm,
                    physical_gpus=gpus,
                    idle_grace_seconds=grace,
                    at=time.time(),
                ),
            )
            time.sleep(10 if grace else 20)
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(len(gpus)),
            "-m",
            "Aevolve.training.worker",
            "--manifest",
            str(a / "manifest.json"),
            "--output",
            str(out),
            "--resume-from-checkpoint",
            str(latest or "none"),
        ]
        with (a / "controller.log").open("ab") as log:
            p = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=log, start_new_session=True)
        proc = Path("/proc") / str(p.pid)
        atomic_json(
            a / "launch.json",
            dict(
                pid=p.pid,
                host=socket.gethostname(),
                uid=proc.stat().st_uid,
                start_ticks=(proc / "stat").read_text().split()[21],
                command=cmd,
                at=time.time(),
            ),
        )
        atomic_json(
            root / ("training_queue_" + str(gpus[0]) + "_status.json"),
            dict(stage="TRAINING", arm=arm, pid=p.pid, at=time.time()),
        )
        try:
            code = p.wait()
        except BaseException:
            from Aevolve.inference.worker_guard import stop_owned

            stop_owned(p)
            raise
        assert code == 0, (arm, code)
        latest = latest_checkpoint(out / "training_checkpoints", world_size=len(gpus))
        assert (
            validate_checkpoint(latest)["step"] == m["training"]["max_steps"]
            and (out / "result.json").exists()
        )
        freeze(
            a / "complete.json",
            dict(
                status="COMPLETE",
                at=time.time(),
                manifest_sha256=file_hash(a / "manifest.json"),
                result_sha256=file_hash(out / "result.json"),
                latest_full_state=str(latest),
            ),
        )
        for handle in leases:
            handle.close()
    atomic_json(
        root / ("training_queue_" + str(gpus[0]) + "_complete.json"), dict(status="COMPLETE", at=time.time())
    )
