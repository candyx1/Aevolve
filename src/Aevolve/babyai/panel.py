"""Deterministic layout enrollment and native success witnesses."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from typing import Iterable

from .core import SWAP_TASKS, TASKS, Ineligible, Layout, draw_seed
from .native import start
from .planner import witness


def _keys(ep):
    return {
        ("grid", sha256(ep.native.grid.encode().tobytes()).hexdigest()),
        ("view", ep.mission, sha256(ep.observe().frames[-1].tobytes()).hexdigest()),
    }


def _certify(layout, reserved):
    identities, keys = [], set()
    with start(layout, "clean") as clean:
        identities.append(clean.identity())
        reference = witness(clean)
    for condition in layout.conditions[1:]:
        with start(layout, condition) as ep:
            identities.append(ep.identity())
            current = _keys(ep)
            if reserved & current:
                raise Ineligible("A previous layout already supplies this start")
            if any(key[0] == "grid" for key in current & keys):
                raise Ineligible("Exchange did not change the grid")
            keys.update(current)
            route = witness(ep)
            if condition == "original" and route.actions != reference.actions:
                raise Ineligible("Decoy insertion changed the canonical route")
    return replace(layout, fingerprints=tuple(identities)), keys


def build_panel(
    per_task: int,
    *,
    split: str,
    base_seed: int,
    tasks: Iterable[str] = SWAP_TASKS,
    exclude: Iterable[Layout] = (),
    attempts: int = 10_000,
) -> list[Layout]:
    """Draw new layouts, balancing target exchanges within each task.

    Static grids and mission/initial RGB are unique across evaluated decoy pairs.
    Same-pair first views may coincide. Clean layouts are hidden generation controls.
    """
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError("Expected distinct supported tasks")
    if not 0 < per_task <= attempts <= 1_000_000:
        raise ValueError("Invalid roster or seed search limit")
    used, reserved = set(), set()
    for row in exclude:
        used.add(row.seed)
        for condition in row.conditions[1:]:
            with start(row, condition) as ep:
                reserved.update(_keys(ep))
    selected = []
    for task in tasks:
        counts = Counter()
        first = base_seed + TASKS.index(task) * 1_000_000
        for seed in range(first, first + attempts):
            if seed in used:
                continue
            preferred = draw_seed(["swap", task], seed) % 2
            candidates = sorted([preferred, 1 - preferred], key=counts.__getitem__) if task != "goto" else [0]
            for which in candidates:
                if task != "goto" and counts[which] >= (per_task + 1) // 2:
                    continue
                try:
                    row, keys = _certify(Layout(task, seed, which, split), reserved)
                except Ineligible:
                    continue
                counts[which] += 1
                used.add(seed)
                reserved.update(keys)
                selected.append(row)
                break
            if counts.total() == per_task:
                break
        if counts.total() != per_task:
            raise ValueError(f"{task}: only {counts.total()} eligible layouts in {attempts} candidate seeds")
    return selected
