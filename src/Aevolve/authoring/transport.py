"""CPU author transports: explicit mailbox or real Codex exec/resume events.

Codex inherits the caller's authentication. No API keys are copied. CLI turns
run with a read-only sandbox and empty CUDA allocation; local model services
are owned by the experiment's separate inference phases.
"""

import json
import os
import socket
import subprocess
import threading
from pathlib import Path

from Aevolve.core.io import atomic_json, file_hash, freeze, locked, read, stable_hash


class WaitingForAuthor(RuntimeError):
    pass


def request(root, key, prompt, schema):
    path = Path(root) / "requests" / (stable_hash(key) + ".json")
    value = dict(key=key, prompt=prompt, schema=schema)
    value["request_hash"] = stable_hash(value)
    freeze(path, value)
    return path, value


def validate_reply(reply, req):
    import jsonschema

    if reply.get("request_hash") != req["request_hash"] or not reply.get("author"):
        raise ValueError("Stale or anonymous author reply")
    try:
        jsonschema.Draft202012Validator(req["schema"]).validate(reply["value"])
    except jsonschema.ValidationError as error:
        raise ValueError("Author reply schema: " + error.message) from error
    return reply["value"]


def submit(root, key, reply):
    root = Path(root)
    req = read(root / "requests" / (stable_hash(key) + ".json"))
    validate_reply(reply, req)
    freeze(root / "replies" / (stable_hash(key) + ".json"), reply)


def author(root, key, prompt, schema, config, *, thread_key):
    root = Path(root)
    path, req = request(root, key, prompt, schema)
    reply_path = root / "replies" / (stable_hash(key) + ".json")
    if reply_path.exists():
        return validate_reply(read(reply_path), req)
    if config["mode"] == "mailbox":
        raise WaitingForAuthor(str(path))
    if config["mode"] != "codex":
        raise ValueError("Author mode must be mailbox or codex")
    thread = root / "threads" / stable_hash(thread_key)
    with locked(thread, "thread.lock", blocking=True):
        # A caller may have waited behind another task in this same session.
        if reply_path.exists():
            return validate_reply(read(reply_path), req)
        work = root / "turns" / stable_hash(key)
        work.mkdir(parents=True, exist_ok=True)
        pending = work / "pending.json"
        events = work / "events.jsonl"
        answer = work / "answer.json"
        if pending.exists():
            # A completed turn can be committed after a caller crash without
            # issuing another paid request. Unknown/failed turns stay visible.
            history = (
                [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
            )
            if answer.exists() and any(e.get("type") == "turn.completed" for e in history):
                value = dict(
                    request_hash=req["request_hash"],
                    author="CODEX_CLI",
                    value=read(answer),
                    thread_id=read(thread / "state.json")["thread_id"],
                    events_sha256=file_hash(events),
                )
                submit(root, key, value)
                pending.rename(work / "committed.json")
                return value["value"]
            raise RuntimeError("Unresolved Codex turn; inspect " + str(pending))
        state_path = thread / "state.json"
        state = read(state_path) if state_path.exists() else {}
        freeze(work / "schema.json", schema)
        command = [
            config.get("executable", "codex"),
            "-c",
            'approval_policy="never"',
            "-c",
            'sandbox_mode="read-only"',
            "exec",
        ]
        # Per-author overrides leave the user's global Codex configuration intact.
        for override_key, override_value in config.get("cli_overrides", {}).items():
            if override_key != "features.apps" or type(override_value) is not bool:
                raise ValueError("Unsupported author CLI override")
            command[1:1] = ["-c", override_key + "=" + json.dumps(override_value)]
        if state.get("thread_id"):
            command.append("resume")
        command += [
            "--json",
            "--skip-git-repo-check",
            "--output-schema",
            str(work / "schema.json"),
            "--output-last-message",
            str(answer),
        ]
        if config.get("model"):
            command += ["--model", config["model"]]
        if state.get("thread_id"):
            command.append(state["thread_id"])
        command.append("-")
        atomic_json(
            pending,
            dict(
                command=command,
                host=socket.gethostname(),
                request_hash=req["request_hash"],
                previous_thread_id=state.get("thread_id"),
            ),
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        completed = False
        with events.open("x") as log, (work / "stderr.log").open("x") as errors:
            process = subprocess.Popen(
                command,
                cwd=work,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                start_new_session=True,
            )
            from Aevolve.inference.worker_guard import stop_owned

            timer = threading.Timer(config.get("timeout_seconds", 900), lambda: stop_owned(process))
            timer.daemon = True
            timer.start()
            atomic_json(pending, dict(read(pending), pid=process.pid))
            try:
                process.stdin.write(prompt)
                process.stdin.close()
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    event = json.loads(line)
                    if event.get("type") == "thread.started":
                        identity = event["thread_id"]
                        if state.get("thread_id") and identity != state["thread_id"]:
                            raise ValueError("Codex resumed a different thread")
                        state = dict(
                            thread_id=identity, transport="codex", configured_model=config.get("model")
                        )
                        atomic_json(state_path, state)
                    completed |= event.get("type") == "turn.completed"
                code = process.wait()
                if code or not completed or not answer.exists() or not state.get("thread_id"):
                    raise RuntimeError("Codex turn did not complete; inspect " + str(work))
            finally:
                timer.cancel()
                if process.poll() is None:
                    stop_owned(process)
        reply = dict(
            request_hash=req["request_hash"],
            author="CODEX_CLI",
            value=read(answer),
            thread_id=state["thread_id"],
            events_sha256=file_hash(events),
        )
        submit(root, key, reply)
        pending.rename(work / "committed.json")
        return reply["value"]
