"""Unassisted full rollouts, per-layout action streams and paired success statistics."""

import math
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from statistics import fmean
from typing import Sequence

from .core import CONDITIONS, Layout, Policy, draw_seed
from .native import start


@dataclass(frozen=True)
class Result:
    id: str
    task: str
    condition: str
    seed: int
    draw: int
    actions: tuple[int, ...]
    win: bool
    reason: str


class UniformPolicy:
    """An observation-independent CPU baseline for interface checks."""

    def logits(self, observations):
        return [[0.0] * 6 for _ in observations]


def _sample(logits, rng, temperature):
    scores = [float(x) for x in logits]
    if len(scores) != 6 or not all(map(math.isfinite, scores)):
        raise ValueError("The policy must return six finite action scores")
    maximum = max(scores)
    masses = [math.exp((s - maximum) / temperature) for s in scores]
    threshold = rng.random() * sum(masses)
    for index, mass in enumerate(masses):
        threshold -= mass
        if threshold < 0:
            return index
    return max(range(6), key=scores.__getitem__)


def evaluate(
    policy: Policy,
    layouts: Sequence[Layout],
    condition: str,
    *,
    namespace: str,
    draws: int = 1,
    block: int = 64,
    temperature: float = 1.0,
) -> list[Result]:
    """Collect native outcomes from empty histories. No prefix or planning API is accepted."""
    import numpy as np

    if not namespace or draws < 1 or block < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid sampling settings")
    if not layouts or len({row.id for row in layouts}) != len(layouts):
        raise ValueError("Duplicate or empty layout roster")
    if any(condition not in row.conditions for row in layouts):
        raise ValueError(f"Unsupported cohort for {condition}")
    specs = [(layout, j, draw_seed([namespace, layout.id], j)) for layout in layouts for j in range(draws)]
    if len({seed for _, _, seed in specs}) != len(specs):
        raise ValueError("Duplicate action draw seeds")
    results = []
    for k in range(0, len(specs), block):
        with ExitStack() as stack:
            active, completed = [], {}
            for layout, draw, seed in specs[k : k + block]:
                ep = stack.enter_context(start(layout, condition))
                active.append((ep, draw, seed, np.random.default_rng(seed)))
            while active:
                scores = policy.logits([ep.observe() for ep, *_ in active])
                keep = []
                for state, logits in zip(active, scores, strict=True):
                    ep, draw, seed, rng = state
                    ep.step(_sample(logits, rng, temperature))
                    if ep.done:
                        cause = (
                            "success"
                            if ep.success
                            else "horizon"
                            if len(ep.actions) == ep.max_steps
                            else "termination"
                        )
                        completed[seed] = Result(
                            ep.layout.id,
                            ep.layout.task,
                            condition,
                            seed,
                            draw,
                            tuple(ep.actions),
                            ep.success,
                            cause,
                        )
                    else:
                        keep.append(state)
                active = keep
            results.extend(completed[seed] for _, _, seed in specs[k : k + block])
    return results


def parent_wins(policy: Policy, layouts: Sequence[Layout], *, namespace: str) -> dict[str, int]:
    """Only the full-start native win bit crosses the curriculum boundary."""
    if any(row.split != "train" for row in layouts):
        raise ValueError("Parent diagnosis is restricted to training layouts")
    return {
        result.id: int(result.win) for result in evaluate(policy, layouts, "original", namespace=namespace)
    }


def replay(layout: Layout, record: Result) -> None:
    """CPU audit of the full native trajectory, including every intermediate termination."""
    if layout.id != record.id or layout.task != record.task or not record.actions:
        raise ValueError("Missing actions or wrong layout")
    with start(layout, record.condition) as ep:
        for i, action in enumerate(record.actions, 1):
            ep.step(action)
            if ep.done != (i == len(record.actions)):
                raise ValueError("Incomplete or overlong rollout")
        reason = "success" if ep.success else "horizon" if len(ep.actions) == ep.max_steps else "termination"
        if ep.success != record.win or reason != record.reason:
            raise ValueError("Native outcome differs on replay")


def paired_summary(left: Sequence[Result], right: Sequence[Result]) -> dict:
    """Task-macro joint success and positioning effects for exactly matched draws."""

    def index(rows):
        result = {(r.id, r.draw): r for r in rows}
        if not result or len(result) != len(rows) or any(type(r.win) is not bool for r in rows):
            raise ValueError("Expected one resolved episode per layout and draw")
        return result

    original, swapped = index(left), index(right)
    if original.keys() != swapped.keys():
        raise ValueError("Missing paired observations")
    by_task = defaultdict(list)
    for key, a in original.items():
        b = swapped[key]
        if a.task != b.task or (a.condition, b.condition) != CONDITIONS or a.seed == b.seed:
            raise ValueError("Pair has different tasks, incorrect sides or a shared random stream")
        by_task[a.task].append((a.win, b.win))

    def rates(group):
        a = fmean(x for x, y in group)
        b = fmean(y for x, y in group)
        return dict(
            original=a,
            swapped=b,
            both=fmean(x and y for x, y in group),
            neither=fmean(not x and not y for x, y in group),
            original_only=fmean(x and not y for x, y in group),
            swapped_only=fmean(y and not x for x, y in group),
            unpaired_expectation=a * b,
        )

    groups = {task: rates(pairs) for task, pairs in sorted(by_task.items())}
    macro = {metric: fmean(s[metric] for s in groups.values()) for metric in next(iter(groups.values()))}
    return dict(paired_draws=len(original), tasks=groups, task_macro=macro)


def evaluate_pairs(
    policy: Policy, layouts: Sequence[Layout], *, namespace: str, draws: int = 1, block: int = 64
) -> tuple[dict, dict[str, list[Result]]]:
    """Use distinct condition streams and a shared arm-independent namespace."""
    seeds = [
        draw_seed([f"{namespace}/{side}", row.id], j)
        for side in CONDITIONS
        for row in layouts
        for j in range(draws)
    ]
    if not namespace or len(seeds) != len(set(seeds)):
        raise ValueError("Missing namespace or colliding paired seed")
    results = {
        side: evaluate(policy, layouts, side, namespace=f"{namespace}/{side}", draws=draws, block=block)
        for side in CONDITIONS
    }
    return paired_summary(results["original"], results["swapped"]), results


def compare_arms(left, right, *, bootstrap: int = 20_000, seed: int = 0) -> dict:
    """Paired seed sign flips and a crossed bootstrap on joint completion.

    Inputs map independent training seeds to the records returned by evaluate_pairs.
    Repeated draws are averaged within layout before any resampling.
    """
    from itertools import product

    import numpy as np

    seeds = sorted(left)
    if set(seeds) != set(right) or not 2 <= len(seeds) <= 16 or bootstrap < 1:
        raise ValueError("Need 2 to 16 matched training seeds and a positive bootstrap count")
    differences, roster = [], None
    for parent in seeds:
        observed = []
        for arm in (left[parent], right[parent]):
            paired_summary(arm["original"], arm["swapped"])
            index = {(r.condition, r.id, r.draw): r for side in CONDITIONS for r in arm[side]}
            keys = {(r.task, r.id, r.draw, r.condition, r.seed) for r in index.values()}
            if roster is None:
                roster = keys
            if roster != keys:
                raise ValueError("Layouts or draw streams differ between seeds or arms")
            aggregate = defaultdict(list)
            for r in arm["original"]:
                aggregate[(r.task, r.id)].append(int(r.win and index["swapped", r.id, r.draw].win))
            observed.append({uid: fmean(z) for uid, z in aggregate.items()})
        ids = sorted(observed[0])
        differences.append([observed[0][uid] - observed[1][uid] for uid in ids])

    groups = defaultdict(list)
    for pos, (task, _) in enumerate(ids):
        groups[task].append(pos)
    diff = np.asarray(differences, dtype=float)
    effects = 100 * np.mean([diff[:, subset].mean(axis=1) for subset in groups.values()], axis=0)
    signs = np.asarray(list(product((-1, 1), repeat=len(seeds))))
    p = float(np.mean(np.abs(signs @ effects) >= abs(effects.sum()) - 1e-9))
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, bootstrap, 256):
        size = min(bootstrap - offset, 256)
        parents = rng.integers(len(seeds), size=(size, len(seeds), 1))
        task_samples = []
        for group in groups.values():
            cells = rng.choice(group, size=(size, 1, len(group)))
            task_samples.append(diff[parents, cells].mean(axis=(1, 2)))
        samples.extend(100 * np.mean(task_samples, axis=0))
    return dict(
        joint_difference_pp=float(effects.mean()),
        seed_effects_pp=dict(zip(seeds, effects.tolist())),
        exact_two_sided_p=p,
        crossed_bootstrap_95_pp=np.percentile(samples, (2.5, 97.5)).tolist(),
        paired_layouts=len(ids),
        bootstrap_draws=bootstrap,
    )
