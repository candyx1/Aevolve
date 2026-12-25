"""Select aligned courses from pair-level calibration counts."""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from random import Random

Stratum = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Candidate:
    """Two tasks, with calibration passes in a fixed semantic side order."""

    pair_id: str
    block: str
    source: str
    origin: str
    version: str
    high: bool
    sides: tuple[int, int]
    tokens: int

    @property
    def stratum(self) -> Stratum:
        return self.origin, self.version

    @property
    def layer(self) -> tuple[str, str]:
        return self.source, self.version

    @property
    def wins(self) -> int:
        return sum(self.sides)

    def mixed(self, k: int) -> int:
        return sum(0 < passed < k for passed in self.sides)


def _digest(seed: int, purpose: str, *keys: str) -> str:
    payload = json.dumps([seed, purpose, *keys], separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def _label(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _validate(candidates, quotas, mode, k, seed):
    if mode not in ("overlap", "matched", "learnable"):
        raise ValueError("mode must be 'overlap', 'matched' or 'learnable'")
    if type(k) is not int or k < 2 or type(seed) is not int:
        raise ValueError("k must be an integer >= 2 and seed must be an integer")
    if not isinstance(quotas, Mapping):
        raise TypeError("quotas must map (origin, version) to a count")
    wanted = {}
    for key, count in quotas.items():
        if not isinstance(key, tuple) or len(key) != 2 or not all(map(_label, key)):
            raise ValueError("quota keys must be (origin, version) string pairs")
        if type(count) is not int or count < 0:
            raise ValueError(f"invalid quota for {key!r}")
        if count:
            wanted[key] = count
    if not wanted:
        raise ValueError("at least one positive quota is required")

    groups = defaultdict(list)
    sources, blocks, ids, levels = {}, {}, set(), set()
    for row in candidates:
        if not isinstance(row, Candidate):
            raise TypeError("every candidate must be a Candidate")
        if not all(map(_label, (row.pair_id, row.block, row.source, row.origin, row.version))):
            raise ValueError("candidate identifiers must be nonempty, trimmed strings")
        if type(row.high) is not bool or type(row.tokens) is not int or row.tokens <= 0:
            raise ValueError(f"{row.pair_id}: high must be boolean and tokens a positive integer")
        if (
            not isinstance(row.sides, tuple)
            or len(row.sides) != 2
            or any(type(n) is not int or not 0 <= n <= k for n in row.sides)
        ):
            raise ValueError(f"{row.pair_id}: sides must be two integer counts in [0, k]")
        if row.pair_id in ids or (row.block, row.high) in levels:
            raise ValueError(f"duplicate pair_id or repeated level in block {row.block!r}")
        if sources.setdefault(row.origin, row.source) != row.source:
            raise ValueError(f"origin {row.origin!r} belongs to multiple sources")
        if blocks.setdefault(row.block, row.stratum) != row.stratum:
            raise ValueError(f"block {row.block!r} spans multiple strata")
        ids.add(row.pair_id)
        levels.add((row.block, row.high))
        if row.stratum in wanted and (mode != "learnable" or row.high):
            groups[row.stratum].append(row)

    for key, count in wanted.items():
        rows = groups[key]
        size = len({row.block for row in rows})
        if size < count:
            raise ValueError(f"quota {key!r} needs {count} distinct eligible blocks, found {size}")
        if mode == "matched" and len(rows) != 2 * size:
            raise ValueError("matched mode requires one High and one Low in each participating block")
        rows.sort(key=lambda row: row.pair_id)
    return {key: groups[key] for key in sorted(wanted)}, wanted


def _matched(groups, quotas, k, seed):
    courses = {"structure": [], "matched": [], "low": []}
    odd = defaultdict(int)
    order = sorted(groups, key=lambda key: _digest(seed, "quota", *key))
    for key in order:
        rows = groups[key]
        by_block = defaultdict(dict)
        for row in rows:
            by_block[row.block][row.high] = row

        def cost(block):
            high, low = (by_block[block][level].sides for level in (True, False))
            distance = sum(abs(x - y) for x, y in zip(high, low))
            saturated = sum(x in (0, k) for x in high + low)
            return distance + 2 * saturated, _digest(seed, "match", block)

        selected = sorted(by_block, key=cost)[: quotas[key]]
        # Alternate the extra High across odd quotas of the same source.
        source = rows[0].source
        n_high = len(selected) // 2
        if len(selected) % 2:
            n_high += odd[source] % 2
            odd[source] += 1
        blind = set(sorted(selected, key=lambda b: _digest(seed, "blind", b))[:n_high])
        for block in selected:
            versions = by_block[block]
            courses["structure"].append(versions[True].pair_id)
            courses["low"].append(versions[False].pair_id)
            courses["matched"].append(versions[block in blind].pair_id)
    return courses


@dataclass
class _Limit:
    coefficients: dict[int, int]
    lower: int | None
    upper: int


def _optimize(size: int, limits: list[_Limit], objectives: list[list[int]]) -> list[int]:
    """Solve successive integer objectives, fixing each optimum before the next stage."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise ImportError(
            "This course mode requires NumPy and SciPy >= 1.9 with scipy.optimize.milp"
        ) from exc

    selected = []
    for objective in objectives:
        if selected and not any(objective):
            continue
        rows, cols, values = [], [], []
        for index, limit in enumerate(limits):
            for column, value in limit.coefficients.items():
                if value:
                    rows.append(index)
                    cols.append(column)
                    values.append(value)
        matrix = coo_matrix((values, (rows, cols)), shape=(len(limits), size), dtype=float).tocsc()
        lower = [-np.inf if c.lower is None else c.lower for c in limits]
        upper = [c.upper for c in limits]
        fit = milp(
            objective,
            integrality=np.ones(size),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"mip_rel_gap": 0},
        )
        if not fit.success:
            raise RuntimeError(f"Course optimization failed: {fit.message}")
        rounded = np.rint(fit.x)
        if not (
            np.isfinite(fit.x).all()
            and (np.abs(rounded - fit.x) < 1e-6).all()
            and ((rounded == 0) | (rounded == 1)).all()
        ):
            raise RuntimeError("Course solver returned a non-binary solution")
        selected = np.flatnonzero(rounded).tolist()
        # Check with Python integers, including all previously frozen objectives.
        for limit in limits:
            total = sum(limit.coefficients.get(i, 0) for i in selected)
            if (limit.lower is not None and total < limit.lower) or total > limit.upper:
                raise RuntimeError("Course solver violated an exact integer constraint")
        optimum = sum(objective[i] for i in selected)
        limits.append(_Limit(dict(enumerate(objective)), optimum, optimum))
    return selected


def _indices(rows, key):
    result = defaultdict(list)
    for j, row in enumerate(rows):
        result[key(row)].append(j)
    return result


def _quota_limits(strata, quotas):
    return [_Limit(dict.fromkeys(indexes, 1), quotas[key], quotas[key]) for key, indexes in strata.items()]


def _learnable(groups, quotas, k, seed):
    rows = [row for group in groups.values() for row in group]
    baseline = []
    for key, group in groups.items():
        ordered = sorted(group, key=lambda row: _digest(seed, "uniform", row.pair_id))
        baseline.extend(ordered[: quotas[key]])
    ref = {row.pair_id for row in baseline}
    limits = _quota_limits(_indices(rows, lambda row: row.stratum), quotas)
    for indexes in _indices(rows, lambda row: row.origin).values():
        wins = {i: rows[i].wins for i in indexes}
        target = sum(w for i, w in wins.items() if rows[i].pair_id in ref)
        limits.append(_Limit(wins, target - 4, target + 4))
    for indexes in _indices(rows, lambda row: row.layer).values():
        for field in ("wins", "tokens"):
            values = {i: getattr(rows[i], field) for i in indexes}
            target = sum(v for i, v in values.items() if rows[i].pair_id in ref)
            margin = target // 20 if field == "tokens" else 0
            limits.append(_Limit(values, target - margin, target + margin))

    rank = {}
    for indexes in _indices(rows, lambda row: row.source).values():
        order = sorted(indexes, key=lambda i: _digest(seed, "learnable", rows[i].pair_id))
        rank.update({i: n for n, i in enumerate(order)})
    chosen = _optimize(
        len(rows),
        limits,
        [
            [-int(row.mixed(k) == 2) for row in rows],
            [int(row.wins == 0) for row in rows],
            [rank[i] for i in range(len(rows))],
        ],
    )
    selected = {rows[i].pair_id for i in chosen}
    replacements = defaultdict(list)
    for i in sorted(chosen, key=rank.get):
        row = rows[i]
        if row.pair_id not in ref:
            replacements[row.stratum].append(row.pair_id)
    # Retain the same positions for all pairs shared by the two courses.
    adjusted = [
        row.pair_id if row.pair_id in selected else replacements[row.stratum].pop() for row in baseline
    ]
    return {"uniform": [row.pair_id for row in baseline], "learnable": adjusted}


@dataclass(frozen=True, slots=True)
class _Slot:
    low: Candidate
    structure: Candidate

    @property
    def changed(self) -> bool:
        return self.low != self.structure


def _options(group, k):
    high = [row for row in group if row.high]
    for row in group:
        yield _Slot(row, row)
        if row.high or not row.mixed(k):
            continue
        for other in high:
            # Side order is semantic. Equality at zero or k is compulsory.
            if all(
                abs(a - b) <= 1 and (a == b or (0 < a < k and 0 < b < k))
                for a, b in zip(row.sides, other.sides)
            ):
                yield _Slot(row, other)


def _match_slots(groups, quotas, k, seed):
    options = [slot for group in groups.values() for slot in _options(group, k)]
    strata = _indices(options, lambda slot: slot.low.stratum)
    limits = _quota_limits(strata, quotas)
    blocks = defaultdict(dict)
    for i, slot in enumerate(options):
        # A cross-background replacement occupies both blocks, even if the
        # randomized arm ultimately takes only one of them.
        blocks[slot.low.block][i] = 1
        blocks[slot.structure.block][i] = 1
    limits.extend(_Limit(entries, 0, 1) for entries in blocks.values())
    for indexes in _indices(options, lambda slot: slot.low.layer).values():
        wins = {i: options[i].structure.wins - options[i].low.wins for i in indexes}
        limits.append(_Limit(wins, 0, 0))
        for sign in (1, -1):
            # 20 * abs(total_structure - total_low) <= total_low.
            scaled = {}
            for i in indexes:
                base = options[i].low.tokens
                scaled[i] = sign * 20 * (options[i].structure.tokens - base) - base
            limits.append(_Limit(scaled, None, 0))

    mixed = [slot.low.mixed(k) for slot in options]
    distances = [sum(abs(a - b) for a, b in zip(slot.low.sides, slot.structure.sides)) for slot in options]
    chosen = _optimize(
        len(options),
        limits,
        [
            [-int(slot.changed) for slot in options],
            [-int(slot.changed and count == 2) for slot, count in zip(options, mixed)],
            [-int(count == 2) for count in mixed],
            [-count for count in mixed],
            [int(slot.low.wins == 0) for slot in options],
            distances,
            [int(_digest(seed, "tie", slot.low.pair_id, slot.structure.pair_id)[:7], 16) for slot in options],
        ],
    )
    return [options[i] for i in chosen]


def _draw(rows: list[list[tuple[str, int]]], target: int, rng: Random) -> list[str]:
    """Sample one feasible assignment by its rank, using only pseudonyms and win counts."""
    # Count completions for each suffix. Equal counts on distinct options still
    # represent distinct assignments. Python integers preserve every rank.
    suffix = [{} for _ in range(len(rows) + 1)]
    suffix[-1] = {0: 1}
    for i in reversed(range(len(rows))):
        ways = defaultdict(int)
        for _, wins in rows[i]:
            for total, count in suffix[i + 1].items():
                if wins + total <= target:
                    ways[wins + total] += count
        suffix[i] = ways
    count = suffix[0].get(target, 0)
    if count == 0:
        raise ValueError("No assignment matches the requested calibration total")

    rank = rng.randrange(count)
    result = []
    for i, row in enumerate(rows):
        for anonymous_id, wins in row:
            ways = suffix[i + 1].get(target - wins, 0)
            if rank < ways:
                result.append(anonymous_id)
                target -= wins
                break
            rank -= ways
    if target or rank or len(result) != len(rows):
        raise RuntimeError("Invalid rank while sampling a calibrated course")
    return result


def _overlap(groups, quotas, k, seed):
    slots = _match_slots(groups, quotas, k, seed)
    courses = {
        "difficulty": [slot.low.pair_id for slot in slots],
        "structure": [slot.structure.pair_id for slot in slots],
        "low": [slot.low.pair_id for slot in slots],
    }
    swapped = _indices(slots, lambda slot: slot.low.layer)
    rng = Random(seed + 1)
    for layer in sorted(swapped):
        indexes = [i for i in swapped[layer] if slots[i].changed]
        if not indexes:
            continue
        anonymous = {}
        rows = []
        for i in indexes:
            choices = []
            for pair in (slots[i].low, slots[i].structure):
                code = _digest(seed, "anonymous", pair.pair_id)
                anonymous[code] = pair.pair_id
                choices.append((code, pair.wins))
            rows.append(sorted(choices))
        target = sum(slots[i].low.wins for i in indexes)
        chosen = _draw(rows, target, rng)
        for i, code in zip(indexes, chosen, strict=True):
            courses["difficulty"][i] = anonymous[code]
    return courses


def select(
    candidates: Iterable[Candidate],
    quotas: Mapping[Stratum, int],
    *,
    mode: str = "overlap",
    k: int = 8,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Select ordered pair IDs, with matching (origin, version) slots across arms.

    Use 'matched' for same-block High/Low controls, 'learnable' for High-only
    feedback selection, or 'overlap' for state-matched interchangeable slots.
    """
    groups, wanted = _validate(candidates, quotas, mode, k, seed)
    policy = {"matched": _matched, "learnable": _learnable, "overlap": _overlap}[mode]
    courses = policy(groups, wanted, k, seed)
    order = list(range(sum(wanted.values())))
    Random(seed).shuffle(order)
    return {arm: [ids[i] for i in order] for arm, ids in courses.items()}
