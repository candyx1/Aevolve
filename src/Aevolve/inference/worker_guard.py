"""Release only the child worker when the orchestrator closes stdin."""

import os
import selectors
import signal
import subprocess
import sys


def stop_owned(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=20)


def run():
    process = subprocess.Popen(sys.argv[1:], start_new_session=True, stdin=subprocess.DEVNULL)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    selector = selectors.DefaultSelector()
    selector.register(0, selectors.EVENT_READ)
    try:
        while process.poll() is None and not stopped:
            if selector.select(timeout=0.2) and not os.read(0, 4096):
                stopped = True
        return process.returncode if process.returncode is not None else 1
    finally:
        selector.close()
        stop_owned(process)


if __name__ == "__main__":
    sys.exit(run())
