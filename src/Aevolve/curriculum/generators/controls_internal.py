"""Build Low companions for the frozen Learnable INTERNAL High pool."""

from collections import Counter
from itertools import accumulate, combinations
from random import Random

from . import coding_internal as old
from . import compact_internal as high

SPLITS = ("tests", "hidden_tests")
CONDITIONS = {
    "threshold": "Every reading is even and every requested value is odd.",
    "routing": "Whenever a connection u v is listed, the connection v u is also listed.",
    "routing_cycle": (
        "The listed connections form disjoint directed cycles of even length, with any other "
        "locations isolated. If s and t are on the same cycle, t is halfway around that cycle from s."
    ),
    "topology": "There is a directed path of listed prerequisites that visits every project once.",
    "board": "Each update spans at most two rows or at most two columns.",
    "capacity": "For every prefix of the requests, b plus the signed sum of that prefix is in [0,L].",
    "scheduling": "Every start and finish time is even, and g is odd.",
}

PROOFS = {
    "threshold": "Even readings cannot equal odd requests, so strict and weak comparisons select exactly the same rows.",
    "routing": "Each reverse edge is already listed. Allowing reverse traversal keeps all moves and shortest distances identical.",
    "routing_cycle": (
        "In different components the endpoints are unreachable under either rule. On an even directed cycle "
        "of length 2k, opposite endpoints are k moves apart in each ordered direction. After adding reverse "
        "arcs, the two ways around the cycle both have k moves, so every required endpoint distance or "
        "reachability report is unchanged."
    ),
    "topology": (
        "The spanning prerequisite path imposes its order on every valid schedule. At each step the next "
        "project on that path is available, and each later project still has an unfinished predecessor."
    ),
    "board": "A rectangle spanning at most two rows or two columns has no strictly interior cell, so both operations affect the same cells.",
    "capacity": (
        "Induct on prefix length. The current state equals b plus the previous prefix sum; adding the next "
        "request gives the next prefix sum, which is in range. Neither rejection nor clamping is reached."
    ),
    "scheduling": (
        "A second start minus the first finish is even and cannot equal odd g, so both rules admit the "
        "same ordered job pairs and every output objective is identical."
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def labels(block):
    _, mechanism, profile = block.split("_")
    layout, report = (int(digit) - 1 for digit in profile)
    return mechanism, layout, report


def condition_key(mechanism, layout):
    return "routing_cycle" if mechanism == "routing" and layout == 2 else mechanism


def normalized_prompt(row):
    return " ".join(row["prompt"].split())


def samples(rows):
    return ((row, case["input"]) for row in rows for split in SPLITS for case in row[split])


def canonical(mechanism, data):
    # Reporting directives and input layout do not change the algorithm instance.
    if mechanism == "threshold":
        a, requests = data
        return mechanism, tuple(sorted(a)), tuple(requests)
    if mechanism in {"routing", "topology", "scheduling"}:
        return mechanism, *data[:-1], tuple(sorted(data[-1]))
    if mechanism == "board":
        h, w, updates, queries = data
        return mechanism, h, w, tuple(sorted(updates)), queries
    return mechanism, *data


def decode(text, mechanism, layout, high):
    if mechanism == "capacity":
        head, *rows = text.strip().splitlines()
        fields = tuple(map(int, head.split()))
        if layout == 0:
            cap, start, change = fields
            return cap, start, (change,)
        if layout == 1:
            _, cap, start = fields
            (changes,) = rows
            return cap, start, tuple(map(int, changes.split()))
        cap, start, _ = fields
        changes = []
        for row in rows:
            op, value = row.split()
            changes.append(int(value) if op == "A" else -int(value))
        return cap, start, tuple(changes)

    head, *rows = high.parse(text)
    if mechanism == "threshold":
        if layout == 0:
            return rows[0], head[1:]
        if layout == 1:
            return tuple(row[0] for row in rows[:-1]), rows[-1]
        return tuple(rows)
    if mechanism == "routing":
        if layout == 0:
            n, _, s, t = head
            arcs = rows
        else:
            n, s, t = head
            if layout == 1:
                arcs = [(u, v) for u, row in enumerate(rows, 1) for v, value in enumerate(row, 1) if value]
            else:
                arcs = [(u, v) for u, v in enumerate(rows[0], 1) if v]
        return n, s, t, tuple(arcs)
    if mechanism == "topology":
        n = head[0]
        if layout == 0:
            arcs = rows
        elif layout == 1:
            arcs = [(u, v) for v, u in enumerate(rows[0], 1) if u]
        else:
            arcs = [(u, v) for v, row in enumerate(rows, 1) for u in row[1:]]
        return n, tuple(arcs)
    if mechanism == "board":
        h, w = head[:2]
        num_updates = head[2] if layout == 1 else 1
        return h, w, tuple(rows[:num_updates]), tuple(rows[num_updates:])
    _, gap = head
    if layout == 1:
        rows = [(start, start + duration, weight) for start, duration, weight in rows]
    elif layout == 2:
        rows = [(start, finish, 1) for start, finish in rows]
    return gap, tuple(rows)


def historical_semantics(high_rows, archive):
    seen = set()
    for row, sample in samples(high_rows):
        mechanism, layout, _ = labels(row["block"])
        seen.add(canonical(mechanism, decode(sample, mechanism, layout, high)))

    families = {family.key: family for family in old.FAMILIES if family.key in high.BUILDERS}
    for row, sample in samples(archive):
        _, mechanism, number = row["block"].split("-")
        if mechanism not in families:
            continue
        parsed = families[mechanism].parse(sample, row["level"], int(number) - 1)
        if mechanism == "threshold":
            data = parsed
        elif mechanism == "routing":
            n, s, t, _, arcs = parsed
            data = n, s, t, arcs
        elif mechanism == "topology":
            n, _, arcs = parsed
            data = n, arcs
        elif mechanism == "board":
            h, w, updates, (r, end_r, s, end_s) = parsed
            if r != end_r or s != end_s:
                continue
            data = h, w, updates, ((r, s),)
        elif mechanism == "capacity":
            cap, start, _, changes = parsed
            data = cap, start, changes
        else:
            _, gap, jobs = parsed
            data = gap, jobs
        seen.add(canonical(mechanism, data))
    return seen


def threshold_case(layout, rng, index, attempt):
    n = 1 if index == 1 else 8 if index == 2 else rng.randrange(2, 8)
    if index == 0:
        readings = sorted(2 * rng.randrange(45) for _ in range(n))
        boundary = rng.choice(readings)
        request = boundary + 1
    elif index == 1:
        request = 2 * rng.randrange(1, 45) + 1
        readings = [2 * rng.randrange((request + 1) // 2)]
    elif index == 2:
        request = 2 * rng.randrange(45) + 1
        readings = sorted([0, 90] + [2 * rng.randrange(46) for _ in range(n - 2)])
    elif index == 3:
        request = 2 * rng.randrange(44) + 1
        readings = sorted(2 * rng.randrange((request + 1) // 2, 46) for _ in range(n))
    elif index == 4:
        repeat = 2 * rng.randrange(1, 45)
        request = repeat - 1
        readings = sorted([repeat, repeat] + [2 * rng.randrange(46) for _ in range(n - 2)])
    else:
        request = 2 * rng.randrange(45) + 1
        readings = sorted(2 * rng.randrange(46) for _ in range(n))
    if layout == 2:
        q = 1 if index == 1 else 2 if index == 4 else 3
    else:
        q = 1
    requests = [request] + [2 * rng.randrange(45) + 1 for _ in range(q - 1)]
    return tuple(readings), tuple(requests)


def routing_case(layout, rng, index, attempt):
    if index == 2 and attempt < 25:
        n = 2
    elif index in (3, 4):
        n = 7
    else:
        n = rng.randint(3, 7)

    order = rng.sample(range(1, n + 1), n)
    if layout == 2:
        if index == 3:
            length = 6
        elif index == 4:
            length = 4
        elif index == 1 and n == 2:
            length = 0
        else:
            limit = n - 1 if index == 1 else n
            length = 2 * rng.randint(1, limit // 2)
        cycle = order[:length]
        arcs = set(zip(cycle, cycle[1:] + cycle[:1]))
        tail = order[length:]
        extra = 2 * rng.randrange(len(tail) // 2 + 1)
        if extra:
            another = tail[:extra]
            arcs.update(zip(another, another[1:] + another[:1]))
        s = order[0]
        if index == 1 or not length:
            t = rng.choice(tail if length else order[1:])
        else:
            t = cycle[length // 2]
    else:
        max_edges = 6 if layout == 0 else n * (n - 1) // 2
        if index == 1:
            # Separate the endpoints into different components.
            s, t = order[0], order[-1]
            cut = rng.randrange(1, n)
            choices = list(combinations(order[:cut], 2)) + list(combinations(order[cut:], 2))
            edges = rng.sample(choices, rng.randrange(min(max_edges, len(choices)) + 1))
        elif index == 3:
            # A chord-free path guarantees a nontrivial distance.
            length = rng.randrange(3, n + 1)
            s, t = order[0], order[length - 1]
            edges = list(zip(order[:length], order[1:length]))
        else:
            s, t = order[:2]
            choices = list(combinations(order, 2))
            available = min(max_edges, len(choices))
            count = (
                rng.randint(max(0, available - 4), available) if index == 4 else rng.randrange(available + 1)
            )
            edges = rng.sample(choices, count)
        arcs = set(edges) | {(v, u) for u, v in edges}
    shuffled = sorted(arcs)
    rng.shuffle(shuffled)
    return n, s, t, tuple(shuffled)


def topology_case(layout, rng, index, attempt):
    # Small chains have few distinct label orders. Exhausted cases may grow by size.
    min_size = min(6, 2 + attempt // 25)
    n = min_size if index == 1 else 7 if index == 2 else rng.randint(3, 7)
    order = rng.sample(range(1, n + 1), n)
    arcs = list(zip(order, order[1:]))
    if layout != 1 and index != 1:
        candidates = [(a, b) for i, a in enumerate(order) for b in order[i + 2 :]]
        space = min(len(candidates), 12 - len(arcs)) if layout == 0 else len(candidates)
        extras = space if index == 4 else rng.randrange(space + 1)
        arcs.extend(rng.sample(candidates, extras))
    rng.shuffle(arcs)
    return n, tuple(arcs)


def board_case(layout, rng, index, attempt):
    h, w = (3, 3) if index == 1 else (7, 7) if index == 2 else (rng.randint(3, 7), rng.randint(3, 7))
    m = 3 if layout == 1 and index in (2, 4) else rng.randint(1, 3) if layout == 1 else 1
    updates = []
    for _ in range(m):
        if index == 1:
            # Keep (1, 1) outside every rectangle.
            a = rng.randint(2, h)
        else:
            a = rng.randint(1, h)
        c = rng.randint(1, w)
        if rng.randrange(2):
            b, d = rng.randint(a, min(h, a + 1)), rng.randint(c, w)
        else:
            b, d = rng.randint(a, h), rng.randint(c, min(w, c + 1))
        amount = rng.randint(-9, 9)
        updates.append((a, b, c, d, amount))
    if index == 1:
        query = (1, 1)
    elif index in (0, 2, 4):
        a, b, c, d, amount = updates[0]
        amount = amount or rng.choice((-1, 1))
        updates[0] = (a, b, c, d, amount)
        query = (rng.randint(a, b), rng.randint(c, d))
    else:
        query = (rng.randint(1, h), rng.randint(1, w))
    queries = (query,)
    if layout == 2:
        queries += ((rng.randint(1, h), rng.randint(1, w)),)
    return h, w, tuple(updates), queries


def capacity_case(layout, rng, index, attempt):
    cap = 30 if index == 2 else rng.randint(2, 30)
    n = 1 if layout == 0 or index == 1 else 6 if index == 2 else rng.randint(2, 5)
    start = rng.randint(0, cap)
    if index == 1:
        levels = [start]
    elif index in (2, 3):
        boundary = rng.choice((0, cap))
        levels = [boundary, *(rng.randint(0, cap) for _ in range(n - 1))]
    elif index == 4:
        low = rng.randrange(cap)
        levels = [low + (i % 2) for i in range(n)]
    else:
        levels = [rng.randint(0, cap) for _ in range(n)]
    if index == 0 and all(value == start for value in levels):
        levels[0] = (start + 1) % (cap + 1)
    changes = tuple(after - before for before, after in zip((start, *levels), levels))
    return cap, start, changes


def scheduling_case(layout, rng, index, attempt):
    n = 2 if index == 1 else 6 if index == 2 else rng.randint(2, 6)
    gap = rng.choice((1, 3, 5))

    def job(start, finish):
        return start, finish, 1 if layout == 2 else rng.randint(1, 9)

    if index in (0, 3):
        start = 2 * rng.randrange(6)
        finish = start + 2 * rng.randint(1, 3)
        second = finish + gap + (1 if index == 0 else -1)
        end = second + 2 * rng.randint(1, 3)
        jobs = [job(start, finish), job(second, end)]
        jobs.extend(job(2 * rng.randint(0, start // 2), 2 * rng.randint(end // 2, 15)) for _ in range(n - 2))
    elif index == 1:
        # Every job covers time 14, so two jobs are infeasible.
        jobs = [job(2 * rng.randrange(7), 2 * rng.randrange(8, 16)) for _ in range(n)]
    elif index == 4:
        jobs = [job(0, 2), job(28, 30)]
        for _ in range(n - 2):
            start, end = sorted(rng.sample(range(16), 2))
            jobs.append(job(2 * start, 2 * end))
    else:
        jobs = []
        for _ in range(n):
            start, end = sorted(rng.sample(range(16), 2))
            jobs.append(job(2 * start, 2 * end))
    rng.shuffle(jobs)
    return gap, tuple(jobs)


GENERATORS = {
    "threshold": threshold_case,
    "routing": routing_case,
    "topology": topology_case,
    "board": board_case,
    "capacity": capacity_case,
    "scheduling": scheduling_case,
}


def encode(mechanism, layout, data, emit):
    if mechanism == "threshold":
        a, requests = data
        if layout == 0:
            return emit((len(a), requests[0]), a)
        if layout == 1:
            return emit(len(a), *a, requests[0])
        return emit((len(a), len(requests)), a, requests)
    if mechanism == "routing":
        n, s, t, arcs = data
        if layout == 0:
            return emit((n, len(arcs), s, t), *arcs)
        if layout == 1:
            arc_set = set(arcs)
            matrix = [[int((u, v) in arc_set) for v in range(1, n + 1)] for u in range(1, n + 1)]
            return emit((n, s, t), *matrix)
        successors = dict(arcs)
        return emit((n, s, t), [successors.get(u, 0) for u in range(1, n + 1)])
    if mechanism == "topology":
        n, arcs = data
        if layout == 0:
            return emit((n, len(arcs)), *arcs)
        if layout == 1:
            parents = {v: u for u, v in arcs}
            return emit(n, [parents.get(v, 0) for v in range(1, n + 1)])
        rows = [tuple(u for u, v in arcs if v == target) for target in range(1, n + 1)]
        return emit(n, *((len(row), *row) for row in rows))
    if mechanism == "board":
        h, w, updates, queries = data
        header = (h, w, len(updates)) if layout == 1 else (h, w)
        return emit(header, *updates, *queries)
    if mechanism == "capacity":
        cap, start, changes = data
        if layout == 0:
            return emit((cap, start, changes[0]))
        if layout == 1:
            return emit((len(changes), cap, start), changes)
        return emit((cap, start, len(changes)), *(("A" if v >= 0 else "R", abs(v)) for v in changes))
    gap, jobs = data
    if layout == 1:
        jobs = [(s, e - s, w) for s, e, w in jobs]
    elif layout == 2:
        jobs = [(s, e) for s, e, _ in jobs]
    return emit((len(jobs), gap), *jobs)


def even_cycles(n, arcs):
    successors = dict(arcs)
    if len(successors) != len(arcs) or set(successors) != set(successors.values()):
        return None
    remaining = set(range(1, n + 1))
    cycles = []
    while remaining:
        start = remaining.pop()
        if start not in successors:
            continue
        cycle = [start]
        node = successors[start]
        while node != start:
            cycle.append(node)
            remaining.remove(node)
            node = successors[node]
        if len(cycle) % 2:
            return None
        cycles.append(cycle)
    return cycles


def holds(mechanism, layout, data):
    if mechanism == "threshold":
        a, requests = data
        return all(v % 2 == 0 for v in a) and all(v % 2 == 1 for v in requests)
    if mechanism == "routing":
        n, s, t, arcs = data
        if layout != 2:
            return set(arcs) == {(v, u) for u, v in arcs}
        cycles = even_cycles(n, arcs)
        return cycles is not None and all(
            s not in cycle or t not in cycle or abs(cycle.index(s) - cycle.index(t)) == len(cycle) // 2
            for cycle in cycles
        )
    if mechanism == "topology":
        n, arcs = data
        pending = set(range(1, n + 1))
        while pending:
            ready = pending - {v for u, v in arcs if u in pending}
            if len(ready) != 1:
                return False
            pending.difference_update(ready)
        return True
    if mechanism == "board":
        _, _, updates, _ = data
        return all(b - a <= 1 or d - c <= 1 for a, b, c, d, _ in updates)
    if mechanism == "capacity":
        cap, start, changes = data
        return all(0 <= level <= cap for level in accumulate(changes, initial=start))
    gap, jobs = data
    return gap % 2 == 1 and all(s % 2 == e % 2 == 0 for s, e, _ in jobs)


def checked_output(high, mechanism, layout, report, sample):
    data = decode(sample, mechanism, layout, high)
    require(
        holds(mechanism, layout, data), f"Input violates its Low guarantee: {mechanism}/{layout}: {sample!r}"
    )
    solve = high.BUILDERS[mechanism][2]
    outputs = [solve(sample, layout, report, side, False) for side in (0, 1)]
    checks = [solve(sample, layout, report, side, True) for side in (0, 1)]
    require(
        outputs == checks and outputs[0] == outputs[1],
        f"Solvers or sides disagree: {mechanism}/{layout}/{report}",
    )
    return outputs[0]


def generate_suite(high, block, split, used_raw, used_semantic):
    mechanism, layout, report = labels(block)
    rng = Random(f"difficulty/internal/v1/{block}/{split}")
    examples = []
    for index in range(6):
        for attempt in range(2000):
            data = GENERATORS[mechanism](layout, rng, index, attempt)
            semantic = canonical(mechanism, data)
            candidate = encode(mechanism, layout, data, high.emit)
            raw = tuple(candidate.split())
            if raw in used_raw or semantic in used_semantic:
                continue
            encoded = canonical(mechanism, decode(candidate, mechanism, layout, high))
            require(encoded == semantic, f"Input round-trip failed: {block}/{split}/{index}")
            output = checked_output(high, mechanism, layout, report, candidate)
            if index == 5 and len({case["output"] for case in examples} | {output}) == 1:
                continue
            used_raw.add(raw)
            used_semantic.add(semantic)
            examples.append({"input": candidate, "output": output})
            break
        else:
            raise RuntimeError(f"Could not construct a distinct, nonconstant case: {block}/{split}/{index}")
    return examples


def build(high_rows, archive, other_rows):
    frozen_rows = [*high_rows, *archive, *other_rows]
    used_raw = {tuple(sample.split()) for _, sample in samples(frozen_rows)}
    used_semantic = historical_semantics(high_rows, archive)
    used_prompts = {normalized_prompt(row) for row in frozen_rows}
    used_ids = {row["id"] for row in frozen_rows}
    suites = {}
    output = []
    for row in high_rows:
        block = row["block"]
        mechanism, layout, _ = labels(block)
        key = condition_key(mechanism, layout)
        prompt = row["prompt"].replace("\n\nOutput\n", f" {CONDITIONS[key]}\n\nOutput\n", 1)
        require(prompt != row["prompt"], f"Cannot insert Low guarantee into {row['id']}")
        if block not in suites:
            suites[block] = {
                split: generate_suite(high, block, split, used_raw, used_semantic) for split in SPLITS
            }
        cases = suites[block]
        witness = cases["tests"][0]
        low = dict(
            row,
            id=row["id"].replace("_high_", "_low_"),
            level="low",
            prompt=prompt,
            **cases,
            witness=witness["input"],
            decision=witness["output"].strip(),
            proof=PROOFS[key],
        )
        canonical_prompt = normalized_prompt(low)
        require(
            low["id"] not in used_ids and canonical_prompt not in used_prompts,
            f"Duplicate Low item: {low['id']}",
        )
        used_ids.add(low["id"])
        used_prompts.add(canonical_prompt)
        output.append(low)
    require(
        len(output) == 144 and Counter(row["block"] for row in output) == dict.fromkeys(suites, 2),
        "Incomplete Low roster",
    )
    return output
