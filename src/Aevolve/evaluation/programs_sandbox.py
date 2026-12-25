"""Bounded Linux worker transport. A missing isolation acknowledgement is an infrastructure failure."""

import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

_WORKER = Path(__file__).with_name("programs_worker.py").resolve()
_MAX_OUTPUT = 256 * 1024
_WALL_SECONDS = 4
_EXIT = {0: "executed", 10: "syntax_error", 11: "invalid_interface", 12: "invalid_json_return"}


def run_case(code: str, request: dict) -> tuple[str, str]:
    """Run a new restricted interpreter per case. Never send expected answers."""
    if sys.platform != "linux" or not hasattr(os, "memfd_create"):
        return "sandbox_unavailable", ""
    try:
        with ExitStack() as stack:

            def stream():
                return stack.enter_context(os.fdopen(os.memfd_create("program-case"), "w+b"))

            control, ready, source, out, err = (stream() for _ in range(5))
            envelope = {key: value for key, value in request.items() if key != "input"}
            control.write(json.dumps(dict(envelope, code=code), allow_nan=False).encode())
            control.seek(0)
            source.write(request.get("input", "").encode())
            source.seek(0)
            command = [
                sys.executable,
                "-I",
                "-S",
                "-B",
                str(_WORKER),
                str(control.fileno()),
                str(ready.fileno()),
            ]
            with subprocess.Popen(
                command,
                stdin=source,
                stdout=out,
                stderr=err,
                pass_fds=(control.fileno(), ready.fileno()),
                env={"LANG": "C.UTF-8"},
                start_new_session=True,
            ) as process:
                try:
                    process.wait(timeout=_WALL_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    return ("timeout" if ready.tell() else "sandbox_unavailable"), ""
            ready.seek(0)
            if ready.read() != b"isolated":
                return "sandbox_unavailable", ""
            if any(os.fstat(file.fileno()).st_size > _MAX_OUTPUT for file in (out, err)):
                return "output_limit", ""
            if process.returncode == -signal.SIGXCPU:
                return "timeout", ""
            status = _EXIT.get(process.returncode, "runtime_error")
            out.seek(0)
            return status, out.read(_MAX_OUTPUT).decode("utf-8")
    except UnicodeError:
        return "invalid_output", ""
    except (OSError, subprocess.SubprocessError):
        return "sandbox_unavailable", ""
