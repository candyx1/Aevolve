"""Portable identities, action vocabulary and the policy's observation boundary."""

import json
from dataclasses import asdict, dataclass
from enum import IntEnum
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol, Sequence


class Action(IntEnum):
    LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE = range(6)


ACTIONS = tuple(action.name.lower() for action in Action)
TASKS = ("goto", "pickup", "open", "putnext", "pick_up_seq_go_to")
SWAP_TASKS = TASKS[1:]
CONDITIONS = ("original", "swapped")


class Ineligible(ValueError):
    """This layout cannot provide the requested unambiguous contrast."""


def draw_seed(namespace, index: int | str) -> int:
    raw = json.dumps([namespace, index], separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(sha256(raw.encode()).digest()[:4], "big")


@dataclass(frozen=True)
class Layout:
    task: str
    seed: int
    which: int = 0
    split: str = "train"
    fingerprints: tuple[str, ...] = ()

    def __post_init__(self):
        if self.task not in TASKS or self.split not in ("train", "dev", "test"):
            raise ValueError("Unknown task or split")
        if (
            type(self.seed) is not int
            or self.seed < 0
            or type(self.which) is not int
            or self.which not in (0, 1)
        ):
            raise ValueError("Expected a nonnegative seed and lure index 0 or 1")
        if self.fingerprints and len(self.fingerprints) != (2 if self.task == "goto" else 3):
            raise ValueError("Missing or extra condition identity")

    @property
    def id(self) -> str:
        return f"{self.task}_{self.seed}"

    @property
    def conditions(self) -> tuple[str, ...]:
        return ("clean", "original") if self.task == "goto" else ("clean", *CONDITIONS)


@dataclass(frozen=True)
class Observation:
    """The policy sees the instruction, one or two local RGBs, and up to eight actions."""

    mission: str
    frames: tuple[Any, ...]
    history: tuple[int, ...]


class Policy(Protocol):
    def logits(self, observations: Sequence[Observation]) -> Any:
        """Return one row of six unnormalized action scores per observation."""


def save_panel(path: str | Path, layouts: Sequence[Layout]) -> None:
    if not layouts or any(not row.fingerprints for row in layouts):
        raise ValueError("Only certified layouts may be exported")
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump([asdict(row) for row in layouts], stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_panel(path: str | Path) -> list[Layout]:
    with Path(path).open(encoding="utf-8") as stream:
        raw = json.load(stream)
    layouts = [Layout(**dict(r, fingerprints=tuple(r["fingerprints"]))) for r in raw]
    if (
        not layouts
        or len({r.id for r in layouts}) != len(layouts)
        or any(not r.fingerprints for r in layouts)
    ):
        raise ValueError("Expected a nonempty panel of unique, certified layouts")
    return layouts
