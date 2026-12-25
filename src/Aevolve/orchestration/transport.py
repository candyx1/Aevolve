"""Explicit local/SSH rsync transport; no experiment paths or host constants."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Location:
    path: str
    host: str | None = None

    def argument(self):
        if self.host and (not re.fullmatch(r"[A-Za-z0-9_.@-]+", self.host) or self.host.startswith("-")):
            raise ValueError("Invalid SSH host")
        if not self.path.startswith("/") or "\n" in self.path:
            raise ValueError("Transport requires an absolute path")
        return (self.host + ":" if self.host else "") + self.path.rstrip("/") + "/"


def sync_command(source, destination, exclude=()):
    if source.host and destination.host:
        raise ValueError("One transport endpoint must be local")
    return [
        "rsync",
        "-a",
        "--protect-args",
        "--no-owner",
        "--no-group",
        "--no-perms",
        "--omit-dir-times",
        *[value for pattern in exclude for value in ("--exclude", pattern)],
        "--",
        source.argument(),
        destination.argument(),
    ]


def sync(source, destination, exclude=()):
    if destination.host is None:
        Path(destination.path).mkdir(parents=True, exist_ok=True)
    subprocess.run(sync_command(source, destination, exclude), check=True)
