"""Matched Hard, Structure and Finish schedules with replayable set-valued labels."""

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random
from typing import Mapping, Sequence

from .core import Action, Ineligible, Layout, Observation, draw_seed
from .native import start
from .planner import _solve, teacher


@dataclass(frozen=True)
class Decision:
    layout: Layout
    condition: str
    prefix: tuple[int, ...]
    good: tuple[int, ...]
    frames: tuple[str, ...]

    def __post_init__(self):
        if self.condition not in ("original", "swapped") or self.condition not in self.layout.conditions:
            raise ValueError("Training examples must use a supported decoy condition")
        if self.layout.split != "train" or not self.good or len(set(self.good)) != len(self.good):
            raise ValueError("Training decisions require a nonempty, unique label set and training identity")
        if len(self.frames) != 1 + int(bool(self.prefix)) or any(
            a not in range(6) for a in self.good + self.prefix
        ):
            raise ValueError("Bad frame count, label or action history")


@dataclass(frozen=True)
class Practice:
    ordinary: tuple[Decision, ...]
    pairs: tuple[tuple[Decision, Decision], ...]


@dataclass(frozen=True)
class Course:
    arm: str
    steps: tuple[tuple[Decision, ...], ...]
    focus_ids: tuple[str, ...]
    edits: tuple[tuple[str, int, int], ...]

    def counts(self):
        examples = [decision for batch in self.steps for decision in batch]
        return dict(
            updates=len(self.steps),
            labels=len(examples),
            images=sum(len(item.frames) for item in examples),
            replacements=len(self.edits),
            putnext_drops=sum(x.layout.task == "putnext" and Action.DROP in x.good for x in examples),
        )


def _frames(observation):
    return tuple(sha256(frame.tobytes()).hexdigest() for frame in observation.frames)


def _label(ep) -> Decision:
    route = teacher(ep)
    if not route.first or len(route.actions) + len(ep.actions) > ep.max_steps:
        raise Ineligible("A teacher route exceeds the remaining action budget")
    return Decision(
        ep.layout, ep.condition, tuple(ep.actions), tuple(sorted(route.first)), _frames(ep.observe())
    )


def _replay(ep, prefix):
    for move in prefix:
        ep.step(move)
        if ep.done:
            raise Ineligible("The practice prefix ended the task")


def materialize(decision: Decision) -> Observation:
    """Reconstruct the observation used to produce this training label."""
    with start(decision.layout, decision.condition) as ep:
        _replay(ep, decision.prefix)
        obs = ep.observe()
        if _frames(obs) != decision.frames:
            raise ValueError("A regenerated lesson differs from the frozen decision state")
        return obs


def _ordinary(layout):
    with start(layout) as ep:
        route = teacher(ep)
        items = []
        for index, action in enumerate(route.actions):
            item = _label(ep)
            if action not in item.good:
                raise Ineligible("An ordinary step is outside the shortest-action set")
            items.append(item)
            ep.step(action)
            if ep.done != (index + 1 == len(route.actions)):
                raise Ineligible("Unexpected termination on the ordinary route")
        if not ep.success:
            raise Ineligible("The ordinary witness did not pass the native verifier")
        return tuple(items)


def _verify_suffix(ep, label):
    """Certify one shortest complete native witness for every alternative first action."""
    route = teacher(ep)
    for first in label.good:
        if first == route.actions[0]:
            continue
        with start(label.layout, label.condition) as trial:
            _replay(trial, label.prefix)
            trial.step(first)
            if not trial.done:
                for move in teacher(trial).actions:
                    trial.step(move)
            if not trial.success or len(trial.actions) != len(label.prefix) + len(route.actions):
                raise Ineligible("Shortest first move has no native success witness")
    for action in route.actions:
        ep.step(action)
    if not ep.done or not ep.success:
        raise Ineligible("A matched route did not complete the mission")


def _contrast(layout, which, heldout):
    # Lure positions are independent of the selected exchange index.
    if layout.which != which:
        layout = replace(layout, which=which, fingerprints=())
    with start(layout) as original, start(layout, "swapped") as swapped:
        destination = tuple(original.decoys[which].cur_pos)
        prefix = _solve(original, face=destination).actions
        if not prefix or any(action >= Action.PICKUP for action in prefix):
            raise Ineligible("The matched prefix must contain only navigation")
        for ep in (original, swapped):
            _replay(ep, prefix)
            if tuple(ep.native.front_pos) != destination or ep.native.carrying is not None:
                raise Ineligible("The navigation prefix changed the wrong state")
        if (tuple(original.native.agent_pos), original.native.agent_dir) != (
            tuple(swapped.native.agent_pos),
            swapped.native.agent_dir,
        ):
            raise Ineligible("The paired prefixes ended at different poses")
        a, b = _label(original), _label(swapped)
        if (
            Action.PICKUP in a.good
            or Action.PICKUP not in b.good
            or set(a.good) & set(b.good)
            or a.frames == b.frames
        ):
            raise Ineligible("The paired decisions do not reverse the pickup decision")
        if any((original.mission, image) in heldout for image in a.frames + b.frames):
            raise Ineligible("A training twin repeats a held-out initial input")
        _verify_suffix(original, a)
        _verify_suffix(swapped, b)
        return a, b


def build_pool(layouts: Sequence[Layout], heldout: Sequence[Layout] = ()) -> dict[str, Practice]:
    """Generate ordinary and contrastive decisions using native training starts only."""
    if (
        not layouts
        or len({x.id for x in layouts}) != len(layouts)
        or any(x.split != "train" for x in layouts)
    ):
        raise ValueError("The practice pool requires distinct training layouts")
    if any(x.split == "train" for x in heldout) or {x.id for x in layouts} & {x.id for x in heldout}:
        raise ValueError("Held-out identities must be disjoint from training")
    grids, views = set(), set()
    for layout in heldout:
        for condition in layout.conditions:
            with start(layout, condition) as ep:
                grids.add(sha256(ep.native.grid.encode().tobytes()).hexdigest())
                views.add((ep.mission, _frames(ep.observe())[0]))
    result = {}
    for layout in layouts:
        ordinary = _ordinary(layout)
        with start(layout) as initial:
            mission = initial.mission
            if sha256(initial.native.grid.encode().tobytes()).hexdigest() in grids or any(
                (mission, item.frames[-1]) in views for item in ordinary
            ):
                raise ValueError(f"An ordinary training decision overlaps a held-out start for {layout.id}")
        pairs = []
        if layout.task != "goto":
            for which in (0, 1):
                try:
                    pair = _contrast(layout, which, views)
                    with start(pair[1].layout, "swapped") as ep:
                        if sha256(ep.native.grid.encode().tobytes()).hexdigest() in grids:
                            continue
                    pairs.append(pair)
                except Ineligible:
                    continue
        result[layout.id] = Practice(ordinary, tuple(pairs))
    return result


def _draw(seed, label, items, count):
    """Shuffle without replacement. Exhaust eligible failures before reusing any."""
    if not items:
        raise ValueError("No eligible failed layouts with paired practice states")
    rng = Random(draw_seed(["repair", label], seed))
    out = []
    while len(out) < count:
        order = list(items)
        rng.shuffle(order)
        out.extend(order)
    return out[:count]


def _finish(common, pool, seed, quota):
    """Replace one post-pickup rehearsal per eligible PutNext layout."""
    exposed = set()
    options = defaultdict(list)
    for index, item in enumerate(common):
        if item.layout.task != "putnext":
            continue
        if Action.DROP in item.good:
            exposed.add(item.layout.id)
        elif Action.PICKUP in item.prefix:
            options[item.layout.id].append(index)
    eligible = sorted(set(options) - exposed, key=lambda uid: draw_seed(["finish", "layout", uid], seed))
    if len(eligible) < quota:
        raise ValueError(f"Finish needs {quota} unused PutNext drop slots, found {len(eligible)}")
    edits = []
    for uid in eligible[:quota]:
        pos = min(options[uid], key=lambda i: draw_seed(["finish", "slot", uid, i], seed))
        old, last = common[pos], pool[uid].ordinary[-1]
        if (
            last.good != (Action.DROP,)
            or len(old.frames) != len(last.frames)
            or Action.PICKUP not in last.prefix
        ):
            raise ValueError("Expected an equal-frame terminal drop demonstration")
        common[pos] = last
        edits.append((uid, pos, len(old.prefix)))
    return tuple(edits)


def select_course(
    pool: Mapping[str, Practice], wins: Mapping[str, int], arm: str, *, seed: int, pairs_per_step: int = 8
) -> Course:
    """Compile one matched arm. Only the parent's binary training wins are consumed."""
    if arm not in ("hard", "structure", "finish"):
        raise ValueError("Expected hard, structure or finish")
    if (
        not pool
        or set(pool) != set(wins)
        or any(type(v) not in (int, bool) or v not in (0, 1) for v in wins.values())
    ):
        raise ValueError("Provide one binary parent outcome per training layout")
    if pairs_per_step <= 0 or len(pool) % pairs_per_step:
        raise ValueError("pairs_per_step must be a positive divisor of the number of training layouts")
    ids = sorted(pool)
    if any(not pool[uid].ordinary or any(x.layout.id != uid for x in pool[uid].ordinary) for uid in ids):
        raise ValueError("Ordinary layout identities differ from pool keys")
    common = [d for uid in ids for d in _draw(seed, ["review", uid], pool[uid].ordinary, 2)]
    Random(draw_seed(["repair", "order"], seed)).shuffle(common)
    eligible = [uid for uid in ids if not wins[uid] and pool[uid].pairs]
    focus_ids = _draw(seed, "focus", eligible, len(ids))
    fixed_pairs = {uid: _draw(seed, ["structure", uid], pool[uid].pairs, 1)[0] for uid in eligible}
    focus = []
    quota = 0
    for i, uid in enumerate(focus_ids):
        ordinary = _draw(seed, ["hard", i], pool[uid].ordinary, 2)
        pair = fixed_pairs[uid]
        if (
            any(x.layout.id != uid for x in pair)
            or pair[0].prefix != pair[1].prefix
            or set(pair[0].good) & set(pair[1].good)
        ):
            raise ValueError("Invalid matched practice example")
        if ordinary[0].layout.task == "putnext":
            quota += sum(Action.DROP in x.good for x in ordinary) - sum(Action.DROP in x.good for x in pair)
        focus.extend(ordinary if arm == "hard" else pair)
    edits = _finish(common, pool, seed, quota) if arm == "finish" else ()
    width = 2 * pairs_per_step
    batches = tuple(tuple(common[i : i + width] + focus[i : i + width]) for i in range(0, len(common), width))
    return Course(arm, batches, tuple(focus_ids), edits)
