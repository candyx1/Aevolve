"""Build and verify a prospective English stdin/stdout Coding curriculum."""

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import combinations, permutations
from random import Random

SEED = "coding-internal-p0-20261223-v1"
CASES = ("witness", "min", "max", "boundary", "typical", "dense")
SPLITS = ("tests", "hidden_tests")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(*rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows)


def numeric(text):
    return [tuple(map(int, line.split())) for line in text.splitlines()]


def vector(values):
    return " ".join(map(str, values))


def size(rng, case, lower, upper):
    return {"min": lower, "max": upper}.get(case, rng.randint(lower + 1, upper - 1))


def title(name, contexts, block):
    return f"{name} — {contexts[block]}"


@dataclass(frozen=True)
class Family:
    key: str
    source_id: str
    skill: str
    backgrounds: tuple
    endpoint: str
    proof_high: str
    proof_low: str
    prompt: object
    make: object
    parse: object
    solve: object
    reference: object


def threshold_prompt(level, side, block):
    reverse = block % 2
    order = "nonincreasing" if reverse else "nondecreasing"
    relation = (("at most", "strictly less than") if reverse else ("at least", "strictly greater than"))[side]
    base = block // 2 % 2
    guarantee = " Every list value is even and every query value is odd." if level == "low" else ""
    return (
        f"A catalog stores rows already sorted in {order} order by their integer readings. "
        f"For each query x, locate the first row in the stored order whose reading is {relation} x. "
        "Repeated readings occupy separate rows.\n\n"
        "Input\n"
        "The first line contains n and q (1 <= n <= 28, 1 <= q <= 9). "
        "The second contains the n stored readings. The third contains the q queries. "
        f"All readings and queries are between -1000 and 1000, inclusive.{guarantee}\n\n"
        "Output\n"
        f"Print the q positions in query order on one line, separated by spaces, with {base}-based indices. "
        "Print -1 for a query without a qualifying row."
    )


def threshold_make(rng, level, block, case):
    n = size(rng, case, 1, 28)
    q = size(rng, case, 1, 9)
    samples = [2 * rng.randint(-150, 150) for _ in range(n)]
    if case in ("witness", "dense"):
        samples[: n // 2 + 1] = [samples[0]] * (n // 2 + 1)
    if case == "max":
        samples[0], samples[1] = -1000, 1000
    a = sorted(samples, reverse=bool(block % 2))
    queries = [2 * rng.randint(-160, 160) + (level == "low") for _ in range(q)]
    if case == "witness":
        queries[0] = samples[0] if level == "high" else samples[0] + 1
    if case == "boundary":
        queries[0] = (-999 if level == "low" else -1000) if block % 2 else (999 if level == "low" else 1000)
    return lines((n, q), a, queries)


def threshold_parse(text, level, block):
    (n, q), a, queries = numeric(text)
    require(1 <= n <= 28 and 1 <= q <= 9 and len(a) == n and len(queries) == q, "threshold sizes")
    require(all(-1000 <= v <= 1000 for v in a + queries), "threshold value bound")
    require(list(a) == sorted(a, reverse=bool(block % 2)), "catalog order")
    require(
        level != "low" or (all(v % 2 == 0 for v in a) and all(v % 2 for v in queries)),
        "threshold low guarantee",
    )
    return a, queries


def threshold_solve(data, side, block):
    a, queries = data
    multiplier = -1 if block % 2 else 1
    order = [multiplier * v for v in a]
    bisect = bisect_right if side else bisect_left
    ranks = [bisect(order, multiplier * x) for x in queries]
    return vector(i + block // 2 % 2 if i < len(a) else -1 for i in ranks)


def threshold_reference(data, side, block):
    a, queries = data
    output = []
    for x in queries:
        for i, value in enumerate(a, start=block // 2 % 2):
            if (value < x if side else value <= x) if block % 2 else (value > x if side else value >= x):
                output.append(i)
                break
        else:
            output.append(-1)
    return vector(output)


def intervals_prompt(level, side, block):
    link = (
        "the two ranges share at least one point, including a common endpoint"
        if side == 0
        else "the two ranges share a segment of strictly positive length"
    )
    reporting = (
        "Print the number of groups.",
        "Print the greatest span of a group (rightmost endpoint minus leftmost endpoint).",
        "Print each group span, in order of increasing leftmost endpoint.",
    )[block % 3]
    guarantee = " Every left endpoint is even and every right endpoint is odd." if level == "low" else ""
    return (
        f"Maintenance reports mark closed ranges on a line. Link two reports when {link}. "
        "A group contains all reports connected by a chain of such links. A report with no links forms its own group.\n\n"
        "Input\nThe first line contains n (1 <= n <= 20). Each of the next n lines gives the endpoints l r "
        f"of one report (-500 <= l < r <= 500). The reports can be in any order.{guarantee}\n\nOutput\n{reporting} "
        "Separate multiple numbers by spaces on one line."
    )


def intervals_make(rng, level, block, case):
    n = size(rng, case, 1, 20)
    ranges = []
    for i in range(n):
        lo = 2 * rng.randint(-110, 105)
        length = rng.randint(1, 34)
        if case == "dense":
            lo = 2 * rng.randint(0, 6)
        hi = lo + 2 * length + 1
        ranges.append((lo, hi))
    if case == "witness":
        a = 2 * rng.randint(-95, -30)
        b, c = a + 6, a + rng.randint(13, 28) * 2 + 1
        ranges[:2] = [(a, b + (level == "low")), (b, c)]
        # The shared endpoint is consequential even when other reports are present.
        ranges[2:] = [(10 + 12 * i, 15 + 12 * i) for i in range(n - 2)]
    elif case == "boundary":
        ranges[0] = (-500, -493)
        ranges[-1] = (492, 499)
    rng.shuffle(ranges)
    return lines((n,), *ranges)


def intervals_parse(text, level, _block):
    (n,), *ranges = numeric(text)
    require(n == len(ranges) and 1 <= n <= 20, "interval count")
    require(all(-500 <= left < r <= 500 for left, r in ranges), "interval bounds")
    require(
        level != "low" or all(left % 2 == 0 and r % 2 == 1 for left, r in ranges), "interval low guarantee"
    )
    return ranges


def intervals_report(groups, block):
    if block % 3 == 0:
        return str(len(groups))
    spans = [r - left for left, r in sorted(groups)]
    return str(max(spans)) if block % 3 == 1 else vector(spans)


def intervals_solve(ranges, side, block):
    groups = []
    for left, r in sorted(ranges):
        if groups and (left < groups[-1][1] if side else left <= groups[-1][1]):
            old_l, old_r = groups[-1]
            groups[-1] = old_l, max(old_r, r)
        else:
            groups.append((left, r))
    return intervals_report(groups, block)


def intervals_reference(ranges, side, block):
    links = [set() for _ in ranges]
    for i, j in combinations(range(len(ranges)), 2):
        l1, r1 = ranges[i]
        l2, r2 = ranges[j]
        overlap = min(r1, r2) - max(l1, l2)
        if overlap >= side:
            links[i].add(j)
            links[j].add(i)
    groups = []
    remaining = set(range(len(ranges)))
    while remaining:
        stack = [remaining.pop()]
        group = []
        while stack:
            i = stack.pop()
            group.append(ranges[i])
            event = links[i] & remaining
            remaining -= event
            stack.extend(event)
        groups.append((min(left for left, _ in group), max(r for _, r in group)))
    return intervals_report(groups, block)


def graph_prompt(level, side, block):
    travel = (
        "A listed link u v permits travel from u to v only."
        if side == 0
        else "A listed link u v permits travel in either direction."
    )
    guarantee = " Whenever a link u v is listed, v u is listed as well." if level == "low" else ""
    reporting = (
        "Print the smallest number of moves from s to t, or -1 if t cannot be reached.",
        "Print the number of locations reachable from s using at most d moves. Include s itself.",
        "Print two integers: the smallest number of moves from s to t (-1 if unreachable), and the number of "
        "locations reachable within d moves including s.",
    )[block % 3]
    return (
        f"A route map contains locations numbered 1 to n. {travel} Each traversed link costs one move.\n\n"
        f"Input\nThe first line contains n, m, s, t and d ({2 + block} <= n <= 22, 0 <= m <= n(n-1), "
        "1 <= s,t <= n, s != t, 0 <= d <= n). The next m lines each contain two distinct location labels u v. "
        f"No ordered pair is listed twice.{guarantee}\n\nOutput\n{reporting}"
    )


def graph_make(rng, level, block, case):
    n = size(rng, case, 2 + block, 22)
    order = rng.sample(range(1, n + 1), n)
    s, t = order[:2]
    d = 0 if case == "boundary" else rng.randint(1, n)
    if case == "witness" and level == "high":
        arcs = {(t, s)}
        arcs.update((order[i], order[i + 1]) for i in range(2, n - 1))
    else:
        pool = list(combinations(order, 2)) if level == "low" else list(permutations(order, 2))
        count = len(pool) if case == "dense" else rng.randint(0, len(pool))
        arcs = set(rng.sample(pool, count))
        if level == "low":
            arcs |= {(v, u) for u, v in arcs}
    ordered = sorted(arcs)
    rng.shuffle(ordered)
    return lines((n, len(arcs), s, t, d), *ordered)


def graph_parse(text, level, block):
    (n, m, s, t, d), *arcs = numeric(text)
    require(2 + block <= n <= 22 and 1 <= s <= n and 1 <= t <= n and s != t and 0 <= d <= n, "graph header")
    require(len(set(arcs)) == len(arcs) == m and 0 <= m <= n * (n - 1), "graph arc count")
    require(all(1 <= u <= n and 1 <= v <= n and u != v for u, v in arcs), "graph arc bounds")
    require(level != "low" or set(arcs) == {(v, u) for u, v in arcs}, "graph reciprocal guarantee")
    return n, s, t, d, arcs


def graph_report(distance, reachable, block):
    return (str(distance), str(reachable), vector((distance, reachable)))[block % 3]


def graph_solve(data, side, block):
    n, s, t, limit, arcs = data
    adj = [[] for _ in range(n + 1)]
    for u, v in arcs:
        adj[u].append(v)
        if side:
            adj[v].append(u)
    dist = {s: 0}
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return graph_report(dist.get(t, -1), sum(value <= limit for value in dist.values()), block)


def graph_reference(data, side, block):
    n, s, t, limit, arcs = data
    path = {(u, v) for u, v in arcs}
    if side:
        path |= {(v, u) for u, v in arcs}
    unreachable = n + 1
    d = [[unreachable] * (n + 1) for _ in range(n + 1)]
    for v in range(1, n + 1):
        d[v][v] = 0
    for u, v in path:
        d[u][v] = 1
    for k in range(1, n + 1):
        for u in range(1, n + 1):
            for v in range(1, n + 1):
                d[u][v] = min(d[u][v], d[u][k] + d[k][v])
    return graph_report(
        d[s][t] if d[s][t] < unreachable else -1,
        sum(d[s][v] != unreachable and d[s][v] <= limit for v in range(1, n + 1)),
        block,
    )


def topo_prompt(level, side, block):
    preference = "largest" if side else "smallest"
    guarantee = (
        " The graph has a directed path that visits every project exactly once." if level == "low" else ""
    )
    reporting = (
        "Print the full order as n space-separated project labels.",
        "Print the label of the project in position k, counting positions from 1.",
        "Print the one-based position occupied by the project with label k.",
    )[block % 3]
    return (
        "Projects are initially unfinished. A project is available when every one of its prerequisite "
        f"projects is finished. Repeatedly finish the available project with the {preference} label.\n\n"
        f"Input\nThe first line gives n, m and k ({2 + block} <= n <= 24, 0 <= m <= n(n-1)/2, 1 <= k <= n). "
        "Projects have labels 1 through n. The next m lines give distinct directed prerequisite pairs u v, "
        f"meaning finish u before v. The graph has no directed cycles.{guarantee} For a full-order report k is unused.\n\n"
        f"Output\n{reporting}"
    )


def topo_make(rng, level, block, case):
    n = size(rng, case, 2 + block, 24)
    order = rng.sample(range(1, n + 1), n)
    k = rng.randint(1, n)
    if case == "witness" and level == "high":
        interior = [v for v in order if v not in (1, n)]
        candidates = list(combinations(interior, 2))
        arcs = set(rng.sample(candidates, rng.randint(0, len(candidates))))
        k = 1
    else:
        pairs = list(combinations(order, 2))
        count = len(pairs) if case == "dense" else rng.randint(0, len(pairs))
        arcs = set(rng.sample(pairs, count))
        if level == "low":
            arcs.update(zip(order, order[1:]))
        if case == "boundary":
            k = n
    ordered = sorted(arcs)
    rng.shuffle(ordered)
    return lines((n, len(arcs), k), *ordered)


def topo_parse(text, level, block):
    (n, m, k), *arcs = numeric(text)
    require(
        2 + block <= n <= 24 and 1 <= k <= n and len(set(arcs)) == len(arcs) == m <= n * (n - 1) // 2,
        "topological header",
    )
    require(all(1 <= u <= n and 1 <= v <= n and u != v for u, v in arcs), "prerequisite bounds")
    pending = set(range(1, n + 1))
    while pending:
        available = pending - {v for u, v in arcs if u in pending}
        require(
            available and (level != "low" or len(available) == 1), "cycle or missing unique-order guarantee"
        )
        pending.remove(min(available))
    return n, k, arcs


def topo_report(order, k, block):
    if block % 3 == 1:
        return str(order[k - 1])
    if block % 3 == 2:
        return str(order.index(k) + 1)
    return vector(order)


def topo_solve(data, side, block):
    n, k, arcs = data
    incoming = [0] * (n + 1)
    adj = [[] for _ in incoming]
    for u, v in arcs:
        adj[u].append(v)
        incoming[v] += 1
    sign = -1 if side else 1
    avail = [sign * i for i in range(1, n + 1) if incoming[i] == 0]
    heapify(avail)
    order = []
    while avail:
        u = sign * heappop(avail)
        order.append(u)
        for v in adj[u]:
            incoming[v] -= 1
            if not incoming[v]:
                heappush(avail, sign * v)
    return topo_report(order, k, block)


def topo_reference(data, side, block):
    n, k, arcs = data
    order = []
    pending = set(range(1, n + 1))
    while pending:
        ready = [v for v in pending if all(b != v or a not in pending for a, b in arcs)]
        next_vertex = (max if side else min)(ready)
        pending.remove(next_vertex)
        order.append(next_vertex)
    return topo_report(order, k, block)


def grid_prompt(level, side, block):
    affected = (
        "every cell in the rectangle"
        if side == 0
        else "only cells on the rectangle boundary (their row or column equals an endpoint)"
    )
    guarantee = (
        " Each update rectangle has at most two rows or at most two columns." if level == "low" else ""
    )
    reporting = (
        "The query is a single cell (a=b and c=d). Print its final value.",
        "Print the sum of final cell values in the query rectangle.",
        "Print the sum of squares of final cell values in the query rectangle.",
    )[block % 3]
    return (
        f"A rectangular sensor board starts at zero. Each update adds v to {affected}. "
        "A cell receives v once per applicable update, including at corners. Updates can overlap.\n\n"
        "Input\nThe first line gives h, w and m (2 <= h,w <= 10, 1 <= m <= 15). "
        "Each of the next m lines gives a b c d v, specifying rows a through b and columns c through d, both inclusive. "
        f"All coordinates are 1-based, 1 <= a <= b <= h, 1 <= c <= d <= w, and -100 <= v <= 100.{guarantee} "
        "The final line gives query coordinates a b c d using the same rectangle bounds.\n\n"
        f"Output\n{reporting}"
    )


def rectangle(rng, h, w):
    a, b = sorted((rng.randint(1, h), rng.randint(1, h)))
    c, d = sorted((rng.randint(1, w), rng.randint(1, w)))
    return a, b, c, d


def grid_make(rng, level, block, case):
    h, w = size(rng, case, 2, 10), size(rng, case, 2, 10)
    m = size(rng, case, 1, 15)
    updates = []
    for i in range(m):
        a, b, c, d = rectangle(rng, h, w)
        if level == "low":
            if (i + block) % 2:
                b = min(b, a + 1)
            else:
                d = min(d, c + 1)
        updates.append((a, b, c, d, rng.randint(-100, 100)))
    query = rectangle(rng, h, w)
    if case == "witness":
        x, y = rng.randint(2, h - 1), rng.randint(2, w - 1)
        if level == "high":
            updates = [(x - 1, x + 1, y - 1, y + 1, rng.randint(1, 100))]
        query = x, x, y, y
    elif case == "boundary":
        updates[0] = 1, 1, 1, w, -100 if block % 2 else 100
        query = (1, 1, 1, w)
    if block % 3 == 0:
        a, _, c, _ = query
        query = a, a, c, c
    return lines((h, w, len(updates)), *updates, query)


def grid_parse(text, level, block):
    (h, w, m), *remaining = numeric(text)
    *updates, query = remaining
    require(2 <= h <= 10 and 2 <= w <= 10 and m == len(updates) and 1 <= m <= 15, "grid dimensions")
    a, b, c, d = query
    require(block % 3 != 0 or (a == b and c == d), "grid point query")
    for a, b, c, d, value in updates + [(*query, 0)]:
        require(1 <= a <= b <= h and 1 <= c <= d <= w and -100 <= value <= 100, "grid bounds")
    require(
        level != "low" or all(b - a <= 1 or d - c <= 1 for a, b, c, d, _ in updates), "grid thin guarantee"
    )
    return h, w, updates, query


def grid_report(values, block):
    return str(sum(v * v if block % 3 == 2 else v for v in values))


def grid_solve(data, side, block):
    h, w, updates, (top, bottom, left, right) = data
    delta = [[0] * (w + 2) for _ in range(h + 2)]

    def add(a, b, c, d, value):
        delta[a][c] += value
        delta[b + 1][c] -= value
        delta[a][d + 1] -= value
        delta[b + 1][d + 1] += value

    for a, b, c, d, v in updates:
        add(a, b, c, d, v)
        if side and b - a >= 2 and d - c >= 2:
            add(a + 1, b - 1, c + 1, d - 1, -v)
    for x in range(1, h + 1):
        for y in range(1, w + 1):
            delta[x][y] += delta[x - 1][y] + delta[x][y - 1] - delta[x - 1][y - 1]
    return grid_report((delta[x][y] for x in range(top, bottom + 1) for y in range(left, right + 1)), block)


def grid_reference(data, side, block):
    _, _, updates, (top, bottom, left, right) = data
    values = []
    for x in range(top, bottom + 1):
        for y in range(left, right + 1):
            value = 0
            for a, b, c, d, amount in updates:
                if a <= x <= b and c <= y <= d and (side == 0 or x in (a, b) or y in (c, d)):
                    value += amount
            values.append(value)
    return grid_report(values, block)


def balance_prompt(level, side, block):
    out_of_range = (
        "If the proposed level is outside [0,L], reject this request and leave the level unchanged.",
        "If the proposed level is below zero set the level to zero. If it exceeds L set it to L.",
    )[side]
    threshold = block % 3 == 2
    header = "n, L, b and p" if threshold else "n, L and b"
    threshold_bound = " The alert level p satisfies 0 <= p <= L." if threshold else ""
    guarantee = (
        " For every prefix of the request list, b plus the sum of that prefix is in [0,L]."
        if level == "low"
        else ""
    )
    reporting = (
        "Print the final level.",
        "Print the sum of the levels immediately after each request. Do not include the initial level.",
        "Print the number of requests after which the level is strictly larger than the alert level p.",
    )[block % 3]
    return (
        "A container starts at level b and holds between 0 and L units inclusive. Process signed requests "
        f"in the listed order. A request x proposes the current level plus x. Accept a proposal in [0,L]. {out_of_range}\n\n"
        f"Input\nThe first line contains {header} (1 <= n <= 26, 0 <= b <= L <= 120). "
        f"The next line contains n signed integers x, each between -150 and 150, inclusive.{threshold_bound}{guarantee}\n\n"
        f"Output\n{reporting}"
    )


def balance_make(rng, level, block, case):
    n = size(rng, case, 1, 26)
    cap = rng.randint(10, 120)
    start = rng.randint(0, cap)
    threshold = rng.randint(0, cap)
    if case == "witness" and level == "high":
        start = threshold = rng.randint(1, cap - 1)
        changes = [cap - start + rng.randint(1, 25)] + [0] * (n - 1)
    elif level == "low" or case == "boundary":
        level_now = start
        changes = []
        for i in range(n):
            nxt = (cap if i % 2 else 0) if case == "boundary" else rng.randint(0, cap)
            changes.append(nxt - level_now)
            level_now = nxt
    else:
        changes = [rng.randint(-150, 150) for _ in range(n)]
    return lines((n, cap, start, threshold) if block % 3 == 2 else (n, cap, start), changes)


def balance_parse(text, level, block):
    header, changes = numeric(text)
    n, cap, start, *tail = header
    require(
        1 <= n <= 26
        and len(changes) == n
        and 0 <= start <= cap <= 120
        and len(tail) == int(block % 3 == 2)
        and all(0 <= v <= cap for v in tail),
        "balance header",
    )
    require(all(-150 <= v <= 150 for v in changes), "change bounds")
    if level == "low":
        current = start
        for value in changes:
            current += value
            require(0 <= current <= cap, "balance legal prefix guarantee")
    return cap, start, tail[0] if tail else None, changes


def balance_report(levels, threshold, block):
    if block % 3 == 0:
        return str(levels[-1])
    if block % 3 == 1:
        return str(sum(levels))
    return str(sum(value > threshold for value in levels))


def balance_solve(data, side, block):
    cap, current, threshold, changes = data
    levels = []
    for value in changes:
        proposed = current + value
        if side:
            current = min(cap, max(0, proposed))
        elif 0 <= proposed <= cap:
            current = proposed
        levels.append(current)
    return balance_report(levels, threshold, block)


def balance_reference(data, side, block):
    cap, start, threshold, changes = data
    table = {current: [] for current in range(cap + 1)}
    for amount in changes:
        positive = [(current, current + amount) for current in table if 0 <= current + amount <= cap]
        transition = dict(positive)

        def defaults(current):
            return (cap if amount > 0 else 0) if side else current

        for current in table:
            table[current].append(transition.get(current, defaults(current)))
    levels = []
    current = start
    for i in range(len(changes)):
        current = table[current][i]
        levels.append(current)
    return balance_report(levels, threshold, block)


def permutation_prompt(level, side, block):
    one_step = (
        "a token at label x moves to label P[x]"
        if side == 0
        else "a token at label x moves to the unique label y with P[y]=x"
    )
    guarantee = (
        " For every query (x,k), the length c of the cycle containing x is even, and k mod c = c/2."
        if level == "low"
        else ""
    )
    reporting = (
        "Print the final labels in query order on one line, separated by spaces.",
        "Print the sum of all final labels in one integer.",
        "Print the final labels in query order on one line, then their sum on a second line.",
    )[block % 3]
    return (
        f"A machine has numbered labels and a permutation P. In one step {one_step}. "
        "Each query starts a fresh token and asks for its label after the given number of steps. "
        "At zero steps the token stays at its start.\n\n"
        "Input\nThe first line gives n and q (2 <= n <= 26, 1 <= q <= 9). The next line gives P[1] through P[n], "
        "a permutation of the labels 1 through n. Each of the next q lines gives a start x and a step count k "
        f"(1 <= x <= n, 0 <= k <= 1000000001).{guarantee}\n\nOutput\n{reporting}"
    )


def perm_make(rng, level, _block, case):
    n = size(rng, case, 2, 26)
    if level == "low" and n % 2:
        n += 1
    q = size(rng, case, 1, 9)
    order = rng.sample(range(1, n + 1), n)
    cycles = []
    if level == "high" and case == "witness":
        cycles.append(order[:3])
        order = order[3:]
    while order:
        span = 2 * rng.randint(1, len(order) // 2) if level == "low" else rng.randint(1, len(order))
        cycles.append(order[:span])
        order = order[span:]
    p = {}
    lengths = {}
    for cycle in cycles:
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            p[a] = b
            lengths[a] = len(cycle)
    queries = []
    for _ in range(q):
        x = rng.randint(1, n)
        if level == "low":
            c = lengths[x]
            last = (1_000_000_001 - c // 2) // c
            k = c * (last if case == "boundary" else rng.randint(0, last)) + c // 2
        else:
            k = 0 if case == "boundary" else rng.randint(0, 1_000_000_001)
        queries.append((x, k))
    if level == "high" and case == "witness":
        queries = [(cycles[0][rng.randrange(3)], 3 * rng.randint(0, 10000) + 1)]
    return lines((n, len(queries)), [p[i] for i in range(1, n + 1)], *queries)


def permutation_parse(text, level, _block):
    (n, q), p, *queries = numeric(text)
    require(
        2 <= n <= 26 and len(p) == n and set(p) == set(range(1, n + 1)) and len(queries) == q and 1 <= q <= 9,
        "permutation dimensions",
    )
    require(all(1 <= x <= n and 0 <= k <= 1_000_000_001 for x, k in queries), "permutation query bounds")
    if level == "low":
        for x, k in queries:
            v, count = p[x - 1], 1
            while v != x:
                v = p[v - 1]
                count += 1
            require(count % 2 == 0 and k % count == count // 2, "permutation half-cycle guarantee")
    return p, queries


def permutation_report(positions, block):
    if block % 3 == 1:
        return str(sum(positions))
    if block % 3 == 2:
        return vector(positions) + "\n" + str(sum(positions))
    return vector(positions)


def perm_solve(data, side, block):
    p, queries = data
    jump = [0] + list(p)
    if side:
        for i, v in enumerate(p, start=1):
            jump[v] = i
    powers = [jump]
    for _ in range(30):
        prev = powers[-1]
        powers.append([prev[prev[v]] for v in range(len(prev))])
    positions = []
    for x, k in queries:
        for i, power in enumerate(powers):
            if (k >> i) & 1:
                x = power[x]
        positions.append(x)
    return permutation_report(positions, block)


def perm_reference(data, side, block):
    p, queries = data
    positions = []
    for x, k in queries:
        cycle = [x]
        v = p[x - 1]
        while v != x:
            cycle.append(v)
            v = p[v - 1]
        positions.append(cycle[(-k if side else k) % len(cycle)])
    return permutation_report(positions, block)


def jobs_prompt(level, side, block):
    gap = "at least g" if side == 0 else "strictly greater than g"
    target = (
        "Use at most k jobs and maximize their total reward. Choosing no jobs earns zero.",
        "Use exactly k jobs and maximize their total reward.",
        "Use exactly k jobs and minimize their total charge.",
    )[block % 3]
    missing = " If exactly k jobs cannot be scheduled, print -1." if block % 3 else ""
    guarantee = " Every start and finish time is even, and g is odd." if level == "low" else ""
    return (
        f"One worker can do jobs without interrupting them. Every job occupies its listed start-to-finish period. "
        f"For two consecutive jobs in a schedule, the second start minus the first finish must be {gap}. "
        f"Each listed job can be used at most once. {target}\n\n"
        "Input\nThe first line gives n, k and g (1 <= n <= 12, 0 <= k <= n, 0 <= g <= 19). "
        "The next n lines give s, e and w (0 <= s < e <= 500, 1 <= w <= 100). "
        f"The value w is the job reward or charge as specified above.{guarantee}\n\n"
        f"Output\nPrint the optimal total.{missing}"
    )


def jobs_make(rng, level, _block, case):
    n = size(rng, case, 1, 12)
    k = rng.randint(0, n)
    g = 2 * rng.randint(0, 9) + 1 if level == "low" else rng.randint(0, 19)
    jobs = []
    for _ in range(n):
        s = 2 * rng.randint(0, 130)
        e = s + 2 * rng.randint(1, 60)
        jobs.append((s, e, rng.randint(1, 100)))
    if case == "witness":
        k = 2
        start = 2 * rng.randint(10, 55)
        end = start + 2 * rng.randint(2, 8)
        start2 = end + g + (level == "low")
        end2 = start2 + 2 * rng.randint(2, 8)
        jobs[:2] = [(start, end, rng.randint(21, 61)), (start2, end2, rng.randint(21, 61))]
        jobs[2:] = [
            (start - 2 * rng.randint(1, 8), end2 + 2 * rng.randint(1, 8), rng.randint(1, 10))
            for _ in range(n - 2)
        ]
    elif case == "boundary":
        jobs[0] = (0, 500, 100)
        k = n
    rng.shuffle(jobs)
    return lines((n, k, g), *jobs)


def jobs_parse(text, level, _block):
    (n, k, g), *jobs = numeric(text)
    require(1 <= n <= 12 and len(jobs) == n and 0 <= k <= n and 0 <= g <= 19, "jobs header")
    require(all(0 <= s < e <= 500 and 1 <= w <= 100 for s, e, w in jobs), "jobs bounds")
    require(
        level != "low" or (g % 2 and all(s % 2 == e % 2 == 0 for s, e, _ in jobs)), "jobs parity guarantee"
    )
    return k, g, jobs


def jobs_solve(data, side, block):
    k, g, jobs = data
    order = sorted(jobs, key=lambda r: r[1])
    ends = [e for _, e, _ in order]
    minimizing = block % 3 == 2
    best = [[0] + [None] * k for _ in range(len(order) + 1)]
    for i, (s, _, w) in enumerate(order, start=1):
        compatible = bisect_right(ends, s - g - side, hi=i - 1)
        for count in range(1, k + 1):
            old = best[i - 1][count]
            prev = best[compatible][count - 1]
            if prev is None:
                best[i][count] = old
            else:
                take = prev - w if minimizing else prev + w
                best[i][count] = take if old is None else max(take, old)
    if block % 3 == 0:
        return str(max(value for value in best[-1] if value is not None))
    selected = best[-1][k]
    return str(-1 if selected is None else -selected if minimizing else selected)


def jobs_reference(data, side, block):
    k, g, jobs = data
    candidates = []
    for count in range(k + 1) if block % 3 == 0 else (k,):
        for subset in combinations(jobs, count):
            order = sorted(subset)
            gaps = [s2 - e1 for (_, e1, _), (s2, _, _) in zip(order, order[1:])]
            if all((gap > g if side else gap >= g) for gap in gaps):
                candidates.append(sum(w for _, _, w in order))
    if not candidates:
        return "-1"
    return str((min if block % 3 == 2 else max)(candidates))


FAMILIES = (
    Family(
        "threshold",
        "c-coding-selection-37-A",
        "binary-search-boundary",
        (
            "Tidal station catalog",
            "Ballast measurements",
            "Workshop tolerances",
            "Parcel size classes",
            "Seismic reading index",
            "Cistern level log",
            "Optical calibration marks",
            "Nursery temperature bands",
            "Conveyor speed registers",
            "Battery test records",
            "Archive shelf clearances",
            "Railway grade survey",
        ),
        "The returned qualifying row index, for each query.",
        "An equality reading at a queried boundary is eligible on side 0 and ineligible on side 1. "
        "In sorted order their first eligible positions differ for the witness.",
        "Even readings cannot equal odd queries. Consequently weak and strict comparisons select identical "
        "rows at every legal query, in either supported sort direction.",
        threshold_prompt,
        threshold_make,
        threshold_parse,
        threshold_solve,
        threshold_reference,
    ),
    Family(
        "intervals",
        "c-coding-selection-55-A",
        "interval-connectivity",
        (
            "Fence inspection",
            "Aqueduct work zones",
            "Reef survey",
            "Fiber access corridors",
            "Road resurfacing",
            "Stall canopy coverage",
            "Retaining wall repairs",
            "Marsh survey lanes",
            "Fig orchard drip lines",
            "Cable tray certification",
            "Harbor berth closures",
            "Ridge trail reports",
        ),
        "The connectivity groups induced by the overlap rule, reported as the requested count or span.",
        "Two marked reports in the witness touch at one endpoint and are isolated from the other reports. "
        "They form one group on side 0 and two groups on side 1, changing the requested report.",
        "The beginning of every range is even and the end of every range odd. "
        "An overlap of zero length would equate a left endpoint with a right endpoint, which is impossible. "
        "Thus both rules give identical edges and components on every legal input.",
        intervals_prompt,
        intervals_make,
        intervals_parse,
        intervals_solve,
        intervals_reference,
    ),
    Family(
        "routing",
        "t-coding-best-04-X",
        "shortest-path-reachability",
        (
            "Ferry dispatch",
            "Print relay map",
            "Water sampling links",
            "Mine cart switches",
            "Foothill courier route",
            "Museum service doors",
            "Canal towpaths",
            "Hospital paging relays",
            "Greenhouse collector links",
            "City hall passage map",
            "Cold-chain depots",
            "Film studio access",
        ),
        "The shortest-route or bounded-reachability report of the same source.",
        "The designated target has an arc into the source, which has no outgoing arc. "
        "Side 1 can reverse this arc but side 0 cannot, changing both target distance and bounded reachability.",
        "Each listed directed arc has a listed reverse arc. Allowing both directions therefore adds no "
        "reachable neighbors and changes neither shortest distance nor distance-budget counts.",
        graph_prompt,
        graph_make,
        graph_parse,
        graph_solve,
        graph_reference,
    ),
    Family(
        "topology",
        "c-coding-selection-25-A",
        "topological-availability",
        (
            "Restoration checklist",
            "Visual effects subtasks",
            "Observatory maintenance",
            "Publication queue",
            "Motor assembly jobs",
            "Orchard certification",
            "Street lighting upgrades",
            "Depot inventory audit",
            "Textile dyeing runs",
            "Weather station rollout",
            "Parcel sorting setup",
            "Museum exhibit assembly",
        ),
        "The priority choice among currently eligible jobs, reported as an order or requested position.",
        "Projects 1 and n are initially available. The priorities choose opposite extremes first. "
        "The witness full order or its requested first position/project position records that difference.",
        "A directed path visiting every project imposes the path order on any valid topological order. "
        "Exactly one project can be available at each stage of a DAG with this guarantee.",
        topo_prompt,
        topo_make,
        topo_parse,
        topo_solve,
        topo_reference,
    ),
    Family(
        "board",
        "c-coding-indexing-01-A",
        "two-dimensional-rectangle-update",
        (
            "Mural undercoat",
            "Infrared sensor board",
            "Seed bed watering",
            "Silicon wafer readings",
            "Archival image repair",
            "Freezer tray sensors",
            "Mosaic glaze adjustment",
            "Balcony tile sealing",
            "Acoustic mat calibration",
            "Warehouse floor heat map",
            "Pond cell treatment",
            "Photo contact sheet",
        ),
        "The resulting grid summary under full versus perimeter updates.",
        "The witness probes a strictly interior cell of a single update with positive weight. "
        "The full update changes that cell and the perimeter update leaves it at zero.",
        "With at most two rows or at most two columns, every cell of a rectangle has an endpoint row or column. "
        "Every update therefore touches the same cells on both sides, independently of signs or overlaps.",
        grid_prompt,
        grid_make,
        grid_parse,
        grid_solve,
        grid_reference,
    ),
    Family(
        "capacity",
        "c-coding-simulation-33-A",
        "capacity-state-transition",
        (
            "Cider fermenter",
            "Rainwater cistern",
            "Feed storage bin",
            "Theater ticket reserve",
            "Pottery slip reservoir",
            "Hatchery aeration buffer",
            "Ice delivery hopper",
            "Canal basin gate",
            "Rehearsal sound limiter",
            "Greenhouse fertilizer tank",
            "Tool rental balance",
            "Stage lighting buffer",
        ),
        "The level after reject-versus-clamp transitions, reported through the requested history statistic.",
        "An overflowing first proposal starts below the cap and above zero. Rejection preserves the start, "
        "whereas clamping moves to the cap. Later requests are zero, so all requested history statistics differ.",
        "By induction, with every raw prefix in bounds, both policies follow exactly those prefix levels. "
        "Neither rejection nor clamping ever activates, and all three reports remain equal.",
        balance_prompt,
        balance_make,
        balance_parse,
        balance_solve,
        balance_reference,
    ),
    Family(
        "permutation",
        "c-coding-indexing-21-A",
        "permutation-jump-direction",
        (
            "Luggage carousel",
            "Planetarium filter wheel",
            "Lamp calibration loop",
            "Rotary tool magazine",
            "Filing carousel",
            "Sheet transfer index",
            "Warehouse sorter",
            "Broadcast channel rotor",
            "Inspection camera carousel",
            "Seed packet dispenser",
            "Meter scanning cycle",
            "Stencil exchange loop",
        ),
        "The ending label after stepping the permutation forward or backward.",
        "A query starts in a three-cycle and uses k congruent to 1 modulo 3. The successors in opposite "
        "directions are distinct. The witness has one query, so any reporting profile exposes the difference.",
        "In a cycle of even length c, if k is congruent to c/2 modulo c then so is -k. "
        "Both directions reach exactly the same label on every allowed query, including nontrivial cycles.",
        permutation_prompt,
        perm_make,
        permutation_parse,
        perm_solve,
        perm_reference,
    ),
    Family(
        "scheduling",
        "c-coding-selection-01-A",
        "cardinality-interval-dynamic-programming",
        (
            "Lighting technician slots",
            "Ferry pilot assignments",
            "Bridge crane bookings",
            "Community kitchen shifts",
            "Archaeology survey passes",
            "Astronomy instrument tasks",
            "Greenhouse pump service",
            "Museum loan handling",
            "Studio microphone bookings",
            "Ceramic kiln inspections",
            "Snow groomer rounds",
            "Research van departures",
        ),
        "The optimal value under the scheduled-gap rule and the fixed job budget.",
        "Two high-value jobs have a gap exactly g. All other jobs overlap both of them and each other. "
        "Side 0 permits the pair and side 1 cannot use it, changing the optimum or feasibility.",
        "Every finish and start is even so their difference is even. Since g is odd, a gap cannot equal g. "
        "The two compatibility rules permit precisely the same schedules, with the same objective.",
        jobs_prompt,
        jobs_make,
        jobs_parse,
        jobs_solve,
        jobs_reference,
    ),
)


def canonical(family, data):
    if family.key == "intervals":
        return tuple(sorted(data))
    if family.key in {"routing", "topology", "scheduling"}:
        return (*data[:-1], tuple(sorted(data[-1])))
    if family.key == "board":
        return (*data[:2], tuple(sorted(data[2])), data[-1])
    return repr(data)


def fixture(rng, family, block, level, case, used_inputs, used_semantics):
    for _ in range(1000):
        case_input = family.make(rng, level, block, case)
        tokens = " ".join(case_input.split())
        data = family.parse(case_input, level, block)
        semantic = (family.key, canonical(family, data))
        if tokens in used_inputs or semantic in used_semantics:
            continue
        result = tuple(family.solve(data, side, block) for side in (0, 1))
        independent = tuple(family.reference(data, side, block) for side in (0, 1))
        require(
            result == independent,
            f"{family.key} {block} {level} {case} disagrees: {result} versus {independent}",
        )
        if level == "low":
            require(result[0] == result[1], f"Unsafe low condition in {family.key} {block}")
        elif case == "witness":
            require(result[0] != result[1], f"High witness fails for {family.key} {block}")
        used_inputs.add(tokens)
        used_semantics.add(semantic)
        return case_input, result
    raise RuntimeError(f"Exhausted distinct {family.key} fixtures for {block}/{level}/{case}")


def build():
    used_inputs = set()
    used_semantics = set()
    records = []
    high_witnesses = 0
    for family in FAMILIES:
        for block in range(12):
            block_id = f"p0ci-{family.key}-{block + 1:02}"
            variant = block % 2 + 2 * (block // 2 % 2) if family.key == "threshold" else block % 3
            for level in ("high", "low"):
                suites = {}
                for split in SPLITS:
                    rng = Random(f"{SEED}/{block_id}/{level}/{split}")
                    suites[split] = [
                        fixture(rng, family, block, level, case, used_inputs, used_semantics)
                        for case in CASES
                    ]
                witness, choices = suites["tests"][0]
                high_witnesses += level == "high" and choices[0] != choices[1]
                for side in (0, 1):
                    tests = {
                        split: [
                            dict(input=case_input, output=decision[side] + "\n")
                            for case_input, decision in suite
                        ]
                        for split, suite in suites.items()
                    }
                    require(
                        len({case["output"] for suite in tests.values() for case in suite}) >= 2,
                        f"Degenerate outputs: {block_id}/{level}/{side}",
                    )
                    proof = (
                        family.endpoint + " " + (family.proof_high if level == "high" else family.proof_low)
                    )
                    heading = title(family.skill.replace("-", " ").capitalize(), family.backgrounds, block)
                    records.append(
                        dict(
                            id=f"{block_id}-{level}-{side}",
                            block=block_id,
                            template=f"{family.key}-{variant}",
                            source_id=family.source_id,
                            skill=family.skill,
                            level=level,
                            side=side,
                            prompt=heading + "\n\n" + family.prompt(level, side, block),
                            answer="",
                            tests=tests["tests"],
                            hidden_tests=tests["hidden_tests"],
                            decision=choices[side],
                            witness=witness,
                            proof=proof,
                        )
                    )
    require(
        len(FAMILIES) >= 8
        and len(records) == 48 * len(FAMILIES)
        and len({row["id"] for row in records}) == len(records)
        and len({row["prompt"] for row in records}) == len(records)
        and high_witnesses == 12 * len(FAMILIES),
        "Unexpected roster or duplicate prompt",
    )
    require(len({row["template"] for row in records}) == 25, "Unexpected template count")
    return records
