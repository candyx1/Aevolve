"""New evaluation guard retaining shared allocation and owned EOF cleanup.

AVAILABLE_GPUS is required. TARGET_GPUS and EDITOR_GPUS must be subsets;
TRAIN_GPU defaults to first allowed member. Never inspect/use unlisted devices.
Only explicitly declared Student specs receive the SM120 numerical worker.
"""

import argparse
import asyncio
import os
import signal
from pathlib import Path

from . import r6_services as shared
from .guard import guard

ORIGINAL = shared.launch_specs


def launch_specs(cfg, role, logs):
    specs = ORIGINAL(cfg, role, logs)
    worker = cfg[role].get("stable_worker_cls")
    if worker:
        if worker != "Aevolve.inference.sm120_worker.StableSM120Worker":
            raise ValueError("Unreviewed numerical worker")
        os.environ["AEVOLVE_NUMERIC_AUDIT_DIR"] = str(logs / "numeric_audit")
        specs = [(url, group, command + ["--worker-cls", worker], log) for url, group, command, log in specs]
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--token", required=True)
    a = p.parse_args()
    shared.launch_specs = launch_specs

    async def run():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, task.cancel)
        await guard(a.config, a.directory, a.token)

    try:
        asyncio.run(run())
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    main()
