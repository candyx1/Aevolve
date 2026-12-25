"""Build small public-derived High pairs without model calls."""

import math
import re
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from random import Random

SEED = "p0-coding-public-learnable-20261224-v1"
SPLITS = ("tests", "hidden_tests")
COUNT = 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokens(text):
    return " ".join(text.split())


def skeleton(text):
    return tuple(re.findall(r"[a-z]+|#|[^\w\s]", re.sub(r"\d+", "#", text.lower())))


def emit(*rows):
    return "".join((row if isinstance(row, str) else " ".join(map(str, row))) + "\n" for row in rows)


def numbers(text):
    return [tuple(map(int, row.split())) for row in text.splitlines()]


def prompt(title, task, rule, inputs, outputs):
    return f"{title}\n\n{task} {rule}\n\nInput\n{inputs}\n\nOutput\n{outputs}"


def vector(values):
    return " ".join(map(str, values))


@dataclass(frozen=True)
class Family:
    key: str
    source: str
    skill: str
    titles: tuple
    task: str
    rules: tuple
    proof: str
    specification: object
    make: object
    decode: object
    solve: object
    verify: object


def rect_spec(i):
    encoding = (
        "Each following line has left bottom right top, with left < right and bottom < top. "
        "The four coordinates are between -16 and 16.",
        "Each following line has x y width height. The lower-left corner is (x,y), "
        "and the upper-right corner is (x+width,y+height). All resulting corners have coordinates "
        "between -16 and 16. Width and height are positive integers.",
    )[i // 4]
    output = (
        "Print the number of unordered pairs that meet the rule.",
        "For every rectangle, print its number of qualifying partners in input order on one line, separated by spaces.",
        "Print the number of qualifying partners of rectangle q.",
        "Print the number of rectangles with at least one qualifying partner.",
    )[i % 4]
    header = "The first line has n and q (1 <= q <= n)." if i % 4 == 2 else "The first line has n."
    return f"{header} There are 1 to 8 rectangles. {encoding}", output


def rect_make(rng, i, j, forced):
    x, y = rng.randint(-12, -5), rng.randint(-12, -5)
    a, b = rng.randint(1, 4), rng.randint(1, 4)
    n = 1 if j == 3 and not forced else rng.randint(2, 8)
    if forced:
        left = (x, y, x + a, y + b)
        if j % 3 == 0:
            next_x, next_y = x + a, y
        elif j % 3 == 1:
            next_x, next_y = x, y + b
        else:
            next_x, next_y = x + a, y + b
        items = [left, (next_x, next_y, next_x + rng.randint(1, 4), next_y + rng.randint(1, 4))]
        for k in range(n - 2):
            if k == 0 and j % 2:
                items.append(left)
            else:
                z = rng.randint(0, 12)
                items.append((z, z, z + rng.randint(1, 4), z + rng.randint(1, 4)))
        indexed = list(enumerate(items))
        rng.shuffle(indexed)
        q = next(j + 1 for j, (k, _) in enumerate(indexed) if k == 1)
        items = [row for _, row in indexed]
    elif j == 4:
        items = [(x, y, x + a, y + b)] * n
        q = rng.randint(1, n)
    else:
        items = []
        for _ in range(n):
            left, b = rng.randint(-16, 12), rng.randint(-16, 12)
            items.append((left, b, left + rng.randint(1, 4), b + rng.randint(1, 4)))
        q = rng.randint(1, n)
    rows = [(left, b, r - left, t - b) if i >= 4 else (left, b, r, t) for left, b, r, t in items]
    return emit((n, q) if i % 4 == 2 else (n,), *rows)


def rect_decode(text, i):
    header, *rows = numbers(text)
    n, *tail = header
    require(1 <= n <= 8 and len(rows) == n and len(tail) == int(i % 4 == 2), "rectangle header")
    q = tail[0] - 1 if tail else 0
    require(q in range(n), "rectangle query")
    rects = [(left, b, left + r, b + t) if i >= 4 else (left, b, r, t) for left, b, r, t in rows]
    require(all(-16 <= left < r <= 16 and -16 <= b < t <= 16 for left, b, r, t in rects), "rectangle bounds")
    return rects, q


def rect_report(degrees, q, i):
    if i % 4 == 0:
        return str(sum(degrees) // 2)
    if i % 4 == 1:
        return vector(degrees)
    if i % 4 == 2:
        return str(degrees[q])
    return str(sum(value > 0 for value in degrees))


def rect_solve(data, side, i):
    rects, q = data
    degree = [0] * len(rects)
    for a, b in combinations(range(len(rects)), 2):
        one, two = rects[a], rects[b]
        width = min(one[2], two[2]) - max(one[0], two[0])
        height = min(one[3], two[3]) - max(one[1], two[1])
        if min(width, height) >= 1 - side:
            degree[a] += 1
            degree[b] += 1
    return rect_report(degree, q, i)


def rect_reference(data, side, i):
    rects, q = data
    # Lower-left corners of unit cells for positive area; integer lattice points for contact.
    grids = [{(x, y) for x in range(left, r + side) for y in range(b, t + side)} for left, b, r, t in rects]
    degree = [sum(bool(a & b) for k, b in enumerate(grids) if k != j) for j, a in enumerate(grids)]
    return rect_report(degree, q, i)


def match_spec(i):
    input_shape = (
        "The first line contains the motif. The next line contains the tape."
        if i < 4
        else "The first line has q (2 <= q <= 4). The second line contains the motif. "
        "Each of the next q lines contains one tape. Treat each tape separately."
    )
    report = (
        "Print the number of accepted occurrences.",
        "Print the accepted starting positions in increasing order, separated by spaces. Print 0 if there are none.",
        "Print the sum of the one-based ending positions of accepted occurrences.",
        "Print the number of tape positions that belong to at least one accepted occurrence.",
    )[i % 4]
    if i >= 4:
        report = "For each tape print one line in input order. " + report
    return (
        input_shape + " All strings use only a, b, c and d. The motif has 1 to 4 letters and a tape has "
        "1 to 18 letters. Positions are numbered from 1."
    ), report


def match_make(rng, i, j, forced):
    a, b, gap = rng.sample("abcd", 3)
    if forced:
        motif, cluster = (
            (a + a, a * rng.randint(3, 7)),
            (a + b + a, a + b + a + b + a),
            (a + b + a + b, a + b + a + b + a + b),
        )[j % 3]
        prefix = gap * rng.randint(0, 3)
        suffix = gap * rng.randint(1, 3)
        tape = prefix + cluster + suffix
        if len(tape + motif) <= 18 and j % 2:
            tape += motif
    elif j == 3:
        motif = a
        tape = "".join(rng.choices("abcd", k=rng.randint(1, 18)))
    elif j == 4:
        motif = "abcd"
        tape = "".join(rng.choices("abcd", k=rng.randint(1, 3)))
    else:
        motif = "".join(rng.choices("abcd", k=rng.randint(1, 4)))
        tape = "".join(rng.choices("abcd", k=rng.randint(1, 18)))
    if i < 4:
        return emit(motif, tape)
    tapes = [tape]
    for _ in range(rng.randint(1, 3)):
        extra = "".join(rng.choices("abcd", k=rng.randint(1, 16)))
        tapes.append(extra)
    rng.shuffle(tapes)
    return emit((len(tapes),), motif, *tapes)


def match_decode(text, i):
    parts = text.splitlines()
    if i < 4:
        motif, tape = parts
        tapes = [tape]
    else:
        count, motif, *tapes = parts
        require(len(tapes) == int(count) and 2 <= len(tapes) <= 4, "tape count")
    require(
        1 <= len(motif) <= 4
        and all(1 <= len(t) <= 18 for t in tapes)
        and set(motif + "".join(tapes)) <= set("abcd"),
        "tape bounds",
    )
    return motif, tapes


def match_report(starts, length, i):
    if i % 4 == 0:
        return str(len(starts))
    if i % 4 == 1:
        return vector(p + 1 for p in starts) if starts else "0"
    if i % 4 == 2:
        return str(sum(p + length for p in starts))
    return str(len({p for a in starts for p in range(a, a + length)}))


def match_solve(data, side, i):
    motif, tapes = data
    output = []
    for tape in tapes:
        j = 0
        starts = []
        while j + len(motif) <= len(tape):
            if tape.startswith(motif, j):
                starts.append(j)
                j += len(motif) if side else 1
            else:
                j += 1
        output.append(match_report(starts, len(motif), i))
    return "\n".join(output)


def match_reference(data, side, i):
    motif, tapes = data
    answers = []
    for tape in tapes:
        taken = [False] * len(tape)
        accepted = []
        for p in range(len(tape) - len(motif) + 1):
            slots = range(p, p + len(motif))
            if all(tape[k] == c for k, c in zip(slots, motif, strict=True)):
                if side and any(taken[k] for k in slots):
                    continue
                accepted.append(p)
                for k in slots:
                    taken[k] = True
        answers.append(match_report(accepted, len(motif), i))
    return "\n".join(answers)


def job_spec(i):
    quantity = " The first line also gives k, with 0 <= k <= min(n,3)." if i % 4 == 3 else ""
    fields = "start end" if i < 4 else "start duration"
    value = " and reward" if i % 4 == 1 else " and charge" if i % 4 == 3 else ""
    output = (
        "Print the maximum number of sessions one room can accept.",
        "Print the maximum total reward of an accepted schedule.",
        "Print the maximum total occupied time of an accepted schedule.",
        "Print the minimum total charge of a schedule with exactly k sessions, or -1 if none exists.",
    )[i % 4]
    return (
        f"The first line has n (1 <= n <= 8).{quantity} The next n lines have {fields}{value}. "
        "Each start is nonnegative, each session has positive duration, and each end is at most 32. "
        "All fields are integers." + (" Rewards and charges are from 1 to 9." if value else "")
    ), output


def job_make(rng, i, j, forced):
    option = i % 4
    n = 1 if j == 3 and not forced else rng.randint(2, 8)
    count = rng.randint(0, min(n, 3))
    jobs = []
    if forced:
        count = min(n, 2 + j % 2)
        at = rng.randint(3, 9)
        for _ in range(count):
            end = at + rng.randint(2, 5)
            jobs.append((at, end, rng.randint(3, 9)))
            at = end
        earliest = jobs[0][0]
        jobs.extend(
            (rng.randint(0, earliest - 1), rng.randint(at + 1, 32), rng.randint(1, 2))
            for _ in range(n - count)
        )
        if option == 2:
            # Fillers overlap the chain and would be longer than the combined chain.
            # Leave the chain alone for the duration objective.
            jobs = jobs[:count]
            n = len(jobs)
    else:
        for _ in range(n):
            s = rng.randint(0, 28)
            jobs.append((s, rng.randint(s + 1, 32), rng.randint(1, 9)))
    rng.shuffle(jobs)
    body = []
    for s, e, v in jobs:
        row = (s, e - s if i >= 4 else e)
        body.append((*row, v) if option in (1, 3) else row)
    return emit((n, count) if option == 3 else (n,), *body)


def job_decode(text, i):
    header, *rows = numbers(text)
    n, *tail = header
    option = i % 4
    require(len(rows) == n and 1 <= n <= 8 and len(tail) == int(option == 3), "schedule header")
    k = tail[0] if tail else 0
    require(0 <= k <= min(n, 3), "schedule exact count")
    jobs = []
    for s, next_value, *weight in rows:
        end = s + next_value if i >= 4 else next_value
        require(
            0 <= s < end <= 32 and len(weight) == int(option in (1, 3)) and all(1 <= x <= 9 for x in weight),
            "schedule fields",
        )
        score = weight[0] if weight else end - s if option == 2 else 1
        jobs.append((s, end, score))
    return jobs, k


def job_solve(data, side, i):
    jobs, k = data
    order = sorted(jobs, key=lambda row: row[1])
    exact = i % 4 == 3
    limit = k if exact else len(jobs)
    states = [{0: 0}]
    for j, (s, e, w) in enumerate(order):
        cutoff = max((ix + 1 for ix, (_, f, _) in enumerate(order[:j]) if f <= s - side), default=0)
        next_state = states[-1].copy()
        for size, total in states[cutoff].items():
            if size < limit:
                candidate = total - w if exact else total + w
                next_state[size + 1] = max(next_state.get(size + 1, -10_000), candidate)
        states.append(next_state)
    if not exact:
        return str(max(states[-1].values()))
    return str(-states[-1][k] if k in states[-1] else -1)


def job_reference(data, side, i):
    jobs, k = data
    exact = i % 4 == 3
    qualities = []
    for length in [k] if exact else range(len(jobs) + 1):
        for subset in combinations(jobs, length):
            chosen = sorted(subset)
            if all((a[1] < b[0] if side else a[1] <= b[0]) for a, b in zip(chosen, chosen[1:])):
                qualities.append(sum(row[2] for row in chosen))
    if not qualities:
        return "-1"
    return str((min if exact else max)(qualities))


def path_spec(i):
    final = (
        ("s t", "Print the minimum cost from s to t."),
        ("s t u", "Print the minimum costs from s to t and s to u, in that order on one line."),
        ("s", "Print the minimum costs from s to all vertices in numerical order on one line."),
        ("s b", "Print how many vertices can be reached from s with total cost at most b. Include s."),
    )[i % 4]
    direction = "from a to b" if i < 4 else "between a and b, usable in either direction"
    pairs = "ordered pairs" if i < 4 else "unordered pairs"
    query_bounds = (
        "The budget b is an integer from 0 to 20 inclusive."
        if i % 4 == 3
        else "All query vertices are valid vertex numbers. Print -1 for an unreachable destination."
    )
    return (
        f"The first line has n m (2 <= n <= 7, 0 <= m <= 14). Vertices are numbered 1 through n. "
        f"The next m lines have integer a b length for a link {direction}, with a != b and "
        f"1 <= length <= 9. The listed {pairs} are distinct. The last line contains {final[0]}. "
        + query_bounds
    ), final[1]


def path_make(rng, i, j, forced):
    n = rng.randint(3 if forced else 2, 7)
    order = rng.sample(range(1, n + 1), n)
    s, target = order[:2]
    directed = i < 4
    combine = (lambda a, b: (a, b)) if directed else (lambda a, b: tuple(sorted((a, b))))
    options = [combine(a, b) for a, b in combinations(order, 2)]
    if directed:
        options += [(b, a) for a, b in options]
    if forced:
        middle = order[2]
        routes = {
            combine(s, target): rng.randint(6, 9),
            combine(s, middle): rng.randint(2, 3),
            combine(middle, target): rng.randint(2, 3),
        }
        fillers = [
            pair
            for pair in options
            if pair[0] not in (s, target, middle) and pair[1] not in (s, target, middle)
        ]
        for a, b in rng.sample(fillers, rng.randint(0, min(11, len(fillers)))):
            routes[a, b] = rng.randint(1, 9)
        budget = 1
    else:
        count = 0 if j == 3 else rng.randint(0, min(14, len(options)))
        selected = rng.sample(options, count)
        routes = {pair: 1 if 3 <= j <= 5 else rng.randint(1, 9) for pair in selected}
        budget = rng.randint(0, 20)
    links = [(a, b, c) for (a, b), c in routes.items()]
    rng.shuffle(links)
    tail = ((s, target), (s, target, rng.choice(order)), (s,), (s, budget))[i % 4]
    return emit((n, len(links)), *links, tail)


def path_decode(text, i):
    (n, m), *rest = numbers(text)
    *rows, query = rest
    require(2 <= n <= 7 and 0 <= m <= 14 and len(rows) == m, "graph dimensions")
    require(
        all(a in range(1, n + 1) and b in range(1, n + 1) and a != b and 1 <= w <= 9 for a, b, w in rows),
        "graph bounds",
    )
    pairs = [(a, b) if i < 4 else tuple(sorted((a, b))) for a, b, _ in rows]
    require(len(set(pairs)) == m, "duplicate graph link")
    require(len(query) == (2, 3, 1, 2)[i % 4] and query[0] in range(1, n + 1), "graph query")
    require(all(1 <= v <= n for v in query[1:]) if i % 4 != 3 else 0 <= query[1] <= 20, "graph query bounds")
    return n, rows, query


def path_report(distances, spec, i):
    def cost(k):
        return distances[k] if distances[k] < 1000 else -1

    if i % 4 == 0:
        return str(cost(spec[1]))
    if i % 4 == 1:
        return vector(cost(k) for k in spec[1:])
    if i % 4 == 2:
        return vector(cost(k) for k in range(1, len(distances)))
    return str(sum(value <= spec[1] for value in distances[1:]))


def path_solve(data, side, i):
    n, links, query = data
    adj = [[] for _ in range(n + 1)]
    for a, b, w in links:
        w = w if side else 1
        adj[a].append((b, w))
        if i >= 4:
            adj[b].append((a, w))
    source = query[0]
    heap = [(0, source)]
    dist = [1000] * (n + 1)
    dist[source] = 0
    while heap:
        d, node = heappop(heap)
        if dist[node] != d:
            continue
        for neighbor, length in adj[node]:
            new_distance = d + length
            if new_distance < dist[neighbor]:
                dist[neighbor] = new_distance
                heappush(heap, (new_distance, neighbor))
    return path_report(dist, query, i)


def path_reference(data, side, i):
    n, links, query = data
    dist = [1000] * (n + 1)
    dist[query[0]] = 0
    arcs = links + ([(b, a, w) for a, b, w in links] if i >= 4 else [])
    for _ in range(n - 1):
        following = dist[:]
        for a, b, w in arcs:
            following[b] = min(following[b], dist[a] + (w if side else 1))
        dist = following
    return path_report(dist, query, i)


BIT_SPECS = (
    ("The first line contains n. The second contains n integers.", "Combine all n integers."),
    (
        "The first line contains n l r (1 <= l <= r <= n). The second contains n integers.",
        "Combine only the values at positions l through r inclusive.",
    ),
    (
        "The first line contains n and a tag p. Each of the next n lines has a value and its tag. Tags are 0 or 1.",
        "Combine only the values whose tag equals p.",
    ),
    (
        "The first line contains n. Each of the next two lines contains n integers.",
        "Treat the two lists as separate groups.",
    ),
    (
        "The first line contains n and p, with p either 0 or 1. The second contains n integers.",
        "Combine only values at positions whose remainder after division by 2 is p.",
    ),
    (
        "The first line contains n and k (0 <= k <= n). The second contains n integers.",
        "Treat the first k positions as one group and the remaining positions as a second group.",
    ),
    (
        "The first line contains n. Each of the next n lines contains two values.",
        "Treat each pair on a line as its own group.",
    ),
    (
        "The first line contains n. Each of the next n lines contains a value and a tag, either 0 or 1.",
        "Treat tag 0 and tag 1 as separate groups. Report tag 0 first.",
    ),
)


def bit_spec(i):
    data, grouping = BIT_SPECS[i]
    return (
        f"{data} In every case 1 <= n <= 8, values are integers from 0 to 31, and positions start at 1.",
        f"{grouping} Print the group result or results in order on one line, separated by spaces.",
    )


def bit_make(rng, i, j, forced):
    n = rng.randint(4 if forced else 1, 8)

    def sample(size):
        if forced:
            return [2 * rng.randint(0, 15) + 1 for _ in range(size)]
        items = [rng.randint(0, 31) for _ in range(size)]
        if 3 <= j <= 5:
            items = [0] * size
            for k, slot in enumerate(rng.sample(range(size), min(size, 5))):
                items[slot] = 2**k
        return items

    values = sample(n)
    if i == 0:
        return emit((n,), values)
    if i == 1:
        left = rng.randint(1, n - 1) if forced else rng.randint(1, n)
        right = rng.randint(left + int(forced), n)
        return emit((n, left, right), values)
    if i == 2 or i == 7:
        t = rng.randrange(2)
        labels = [rng.randrange(2) for _ in values]
        if forced:
            labels[:2] = [t, t]
        return emit((n, t) if i == 2 else (n,), *zip(values, labels, strict=True))
    if i == 3:
        return emit((n,), values, sample(n))
    if i == 4:
        return emit((n, rng.randrange(2)), values)
    if i == 5:
        return emit((n, rng.randint(2 if forced else 0, n)), values)
    return emit((n,), *zip(values, sample(n), strict=True))


def bit_decode(text, i):
    head, *rows = numbers(text)
    n, *aux = head
    require(1 <= n <= 8 and len(aux) == (2 if i == 1 else int(i in (2, 4, 5))), "aggregation header")
    if i in (2, 6, 7):
        require(len(rows) == n and all(len(row) == 2 for row in rows), "aggregation row dimensions")
        if i in (2, 7):
            require(all(tag in (0, 1) for _, tag in rows), "aggregation tag")
            tags = aux if i == 2 else [0, 1]
            require(all(t in (0, 1) for t in tags), "requested tag")
            require(all(0 <= value <= 31 for value, _ in rows), "aggregation value bounds")
            return [[value for value, tag in rows if tag == t] for t in tags]
        groups = rows
    else:
        require(
            len(rows) == (2 if i == 3 else 1) and all(len(row) == n for row in rows),
            "aggregation list dimensions",
        )
        values = rows[0]
        if i == 1:
            left, right = aux
            require(1 <= left <= right <= n, "aggregation slice bounds")
            groups = [values[left - 1 : right]]
        elif i == 4:
            (parity,) = aux
            require(parity in (0, 1), "aggregation parity")
            groups = [[v for j, v in enumerate(values, 1) if j % 2 == parity]]
        elif i == 5:
            (split,) = aux
            require(0 <= split <= n, "aggregation split")
            groups = [values[:split], values[split:]]
        else:
            groups = rows
    require(all(0 <= v <= 31 for row in rows for v in row), "aggregation value bounds")
    return groups


def bit_solve(groups, side, _i):
    answer = []
    for group in groups:
        total = 0
        for value in group:
            total = total + value if side else total ^ value
        answer.append(total)
    return vector(answer)


def bit_reference(groups, side, _i):
    def combined(group):
        bit_counts = [sum((value // 2**pos) % 2 for value in group) for pos in range(5)]
        return sum((c if side else c % 2) * 2**pos for pos, c in enumerate(bit_counts))

    return vector(combined(g) for g in groups)


def ring_spec(i):
    fields = (
        "Each of the next q lines has m and d, with -17 <= d <= 17."
        if i < 4
        else "Each of the next q lines has m x y, with 0 <= x,y <= 17. The step amount d is x minus y."
    )
    output = (
        "Print one line with the smallest allowed press count for each round, in order and separated by spaces. "
        "Use -1 for a rejected round.",
        "Print the number of accepted rounds.",
        "Print the sum of the smallest allowed press counts across accepted rounds. Print 0 if none are accepted.",
        "Print the one-based numbers of accepted rounds, in increasing order and separated by spaces. "
        "Print 0 if none are accepted.",
    )[i % 4]
    return (
        f"The first line has q (2 <= q <= 6). {fields} In each round 2 <= m <= 17. All fields are integers.",
        output,
    )


def ring_make(rng, i, j, forced):
    q = rng.randint(3, 6)
    primes = (2, 3, 5, 7, 11, 13, 17)
    composites = (4, 6, 8, 9, 10, 12, 14, 15, 16)
    rows = []
    if forced:
        m = rng.choice(composites)
        options = [d for d in range(-17, 18) if math.gcd(d, m) == 1]
        rows.append((m, rng.choice(options)))
        p = rng.choice(primes)
        rows.append((p, rng.choice([d for d in range(-17, 18) if d % p])))
    for _ in range(q - len(rows)):
        m = rng.choice(primes) if 3 <= j <= 5 and not forced else rng.randint(2, 17)
        d = 0 if j % 3 == 0 and not forced and not rows else rng.randint(-17, 17)
        rows.append((m, d))
    rng.shuffle(rows)
    if i >= 4:
        encoded = []
        for m, d in rows:
            base = rng.randint(0, 17 - abs(d))
            encoded.append((m, base + max(d, 0), base + max(-d, 0)))
        rows = encoded
    return emit((q,), *rows)


def ring_decode(text, i):
    (q,), *rows = numbers(text)
    require(len(rows) == q and 2 <= q <= 6, "dial rounds")
    result = []
    for m, x, *tail in rows:
        require(2 <= m <= 17 and len(tail) == int(i >= 4), "dial size and fields")
        if i >= 4:
            require(0 <= x <= 17 and 0 <= tail[0] <= 17, "dial input bounds")
            x -= tail[0]
        require(-17 <= x <= 17, "dial step bound")
        result.append((m, x))
    return result


def ring_report(answers, i):
    if i % 4 == 0:
        return vector(answers)
    valid = [x for x in answers if x != -1]
    if i % 4 == 1:
        return str(len(valid))
    if i % 4 == 2:
        return str(sum(valid))
    accepted = [k for k, answer in enumerate(answers, 1) if answer != -1]
    return vector(accepted) if accepted else "0"


def ring_solve(data, side, i):
    results = []
    for m, step in data:
        composite = any(m % divider == 0 for divider in range(2, math.isqrt(m) + 1))
        result = -1
        if side or not composite:
            pos = 0
            for count in range(1, m):
                pos = (pos + step) % m
                if pos == 1:
                    result = count
                    break
        results.append(result)
    return ring_report(results, i)


def ring_reference(data, side, i):
    prime_lengths = set(range(2, 18)) - {a * b for a in range(2, 18) for b in range(2, 18)}
    results = []
    for m, step in data:
        landings = [(step * count) % m for count in range(m)]
        candidates = [count for count, pos in enumerate(landings) if pos == 1]
        results.append(min(candidates) if candidates and (side or m in prime_lengths) else -1)
    return ring_report(results, i)


FAMILIES = (
    Family(
        "rectangles",
        "xcoder:success_00035850",
        "interval-intersection",
        (
            "Adjacent Garden Beds",
            "Canvas Partners",
            "A Chosen Plot",
            "Connected Exhibition Mats",
            "Crates on a Deck",
            "Survey Card Partners",
            "A Chosen Canopy",
            "Quilt Pieces on the Floor",
        ),
        "Treat rectangles as closed, axis-aligned regions. Distinct input rows are distinct rectangles.",
        (
            "Two distinct rectangles qualify when their intersection has positive area.",
            "Two distinct rectangles qualify when they share any point, including an edge or corner.",
        ),
        "At least one distinct pair has a common endpoint or edge but no shared unit cell. "
        "Counting boundary contacts changes the requested result.",
        rect_spec,
        rect_make,
        rect_decode,
        rect_solve,
        rect_reference,
    ),
    Family(
        "pattern",
        "xcoder:success_00046273",
        "string-matching",
        (
            "A Printer’s Stamp Count",
            "A Tape’s Marker Positions",
            "A Motif’s Endings",
            "Marked Tape Cells",
            "Motif Counts on Several Tapes",
            "Label Positions Across Tapes",
            "Last Marker Totals",
            "Marked Cells by Tape",
        ),
        "An occurrence is a consecutive block of letters equal to the motif.",
        (
            "Accept every occurrence.",
            "Inspect occurrence starts from left to right. Accept an occurrence only when it shares no tape "
            "position with an earlier accepted occurrence.",
        ),
        "The witness has a shifted exact occurrence that overlaps an earlier one. "
        "The two acceptance rules change the requested report.",
        match_spec,
        match_make,
        match_decode,
        match_solve,
        match_reference,
    ),
    Family(
        "schedule",
        "xcoder:rl_task_06609",
        "interval-dynamic-programming",
        (
            "Room Reservations",
            "Rewards for Studio Time",
            "Busy Hours at the Workshop",
            "Required Coaching Slots",
            "Practice Sessions",
            "Booth Rental Rewards",
            "Microscope Occupancy",
            "A Fixed Number of Repairs",
        ),
        "One room holds one session at a time. Choose a subset and run it in order of start time. "
        "The empty schedule is allowed when it satisfies the requested count.",
        (
            "A session may begin at or after the previous session ends.",
            "A session may begin only after the previous session ends.",
        ),
        "The witness contains consecutive sessions whose starts equal the preceding ends, "
        "and this equality changes the maximum score or the existence of the required schedule.",
        job_spec,
        job_make,
        job_decode,
        job_solve,
        job_reference,
    ),
    Family(
        "graph",
        "xcoder:success_00044196",
        "shortest-path",
        (
            "One Courier Delivery",
            "Two Warehouse Destinations",
            "The Dispatch Map",
            "Destinations on a Budget",
            "One Walk Across Town",
            "Two Stops from the Shop",
            "Museum Room Distances",
            "Nearby Park Gates",
        ),
        "The trip cost is the sum of the costs of its traversed links. A trip of zero links costs zero.",
        ("Each traversed link costs one.", "Each traversed link costs its listed length."),
        "A direct link and a two-link route have different total costs under the two rules. "
        "The reported minima or budget count differ.",
        path_spec,
        path_make,
        path_decode,
        path_solve,
        path_reference,
    ),
    Family(
        "xor",
        "xcoder:success_00064843",
        "bitwise-aggregation",
        (
            "Mixer Register",
            "Selected Readings",
            "One Tray of Readings",
            "Two Instrument Rows",
            "Alternating Sensors",
            "Two Parts of a Log",
            "Pairs of Lamps",
            "Readings by Tag",
        ),
        "Compute a value for every group specified in the output section. An empty group has value zero.",
        (
            "Combine a group by taking the bitwise XOR of its values.",
            "Combine a group by adding its values as ordinary integers.",
        ),
        "At least two values in a reported group share a set bit. "
        "Its multiplicity contributes to the sum, while its parity contributes to XOR.",
        bit_spec,
        bit_make,
        bit_decode,
        bit_solve,
        bit_reference,
    ),
    Family(
        "modular",
        "xcoder:rl_task_00726",
        "modular-inverse",
        (
            "Small Dial Rounds",
            "Successful Dial Rounds",
            "Total Dial Presses",
            "Numbered Game Rounds",
            "Two-Step Dial Settings",
            "Rounds Completed",
            "Token Dial Totals",
            "Selected Dial Rounds",
        ),
        "Each round starts a token at cell 0 on a dial numbered 0 to m−1. A press adds d to the "
        "position and wraps around the dial. For a round to succeed, the token must reach cell 1 "
        "using fewer than m presses. A round that cannot succeed is rejected.",
        (
            "A round may be accepted only when m is prime. A prime integer has exactly two positive divisors.",
            "A round may be accepted for any allowed m.",
        ),
        "At least one composite-size dial permits a visit to cell 1. This round is rejected "
        "under the prime-length restriction and accepted under the unrestricted rule.",
        ring_spec,
        ring_make,
        ring_decode,
        ring_solve,
        ring_reference,
    ),
)


def semantic_key(family, data):
    if family.key == "schedule":
        rows, count = data
        return repr((sorted(rows), count))
    if family.key == "graph":
        n, links, query = data
        return repr((n, sorted(links), query))
    return repr(data)


def build_cases(family, profile, split, used_inputs, used_cases):
    rng = Random(f"{SEED}/{family.key}/{profile}/{split}")
    cases = []
    for j in range(COUNT):
        required_difference = True if j < 3 else False if j < 6 else None
        for _ in range(1000):
            case_input = family.make(rng, profile, j, j < 3)
            data = family.decode(case_input, profile)
            key = tokens(case_input)
            semantic = (family.key, profile, semantic_key(family, data))
            if key in used_inputs or semantic in used_cases:
                continue
            result = tuple(family.solve(data, side, profile) for side in (0, 1))
            independent = tuple(family.verify(data, side, profile) for side in (0, 1))
            require(
                result == independent,
                f"{family.key}/{profile}/{split}/{j}: CPU references differ: {result}, {independent}",
            )
            different = result[0] != result[1]
            if required_difference is not None and different != required_difference:
                continue
            used_inputs.add(key)
            used_cases.add(semantic)
            cases.append((case_input, result))
            break
        else:
            raise RuntimeError(f"Could not find a distinct case: {family.key}/{profile}/{split}/{j}")
    return cases


def build(archive):
    used_inputs = {tokens(c["input"]) for row in archive for split in SPLITS for c in row[split]}
    old_prompts = {skeleton(row["prompt"]) for row in archive}
    cases_seen = set()
    rows = []
    for family in FAMILIES:
        for profile, title in enumerate(family.titles):
            block = f"lp_{family.key}_{profile + 1:02}"
            suites = {split: build_cases(family, profile, split, used_inputs, cases_seen) for split in SPLITS}
            witness, decision = suites["tests"][0]
            for split, records in suites.items():
                different = sum(a != b for _, (a, b) in records)
                require(3 <= different <= COUNT - 3, f"Missing switch/invariant cases: {block}/{split}")
            input_spec, output_spec = family.specification(profile)
            for side in range(2):
                text = prompt(title, family.task, family.rules[side], input_spec, output_spec)
                require(skeleton(text) not in old_prompts, f"Historical prompt fingerprint: {block}")
                examples = {
                    split: [dict(input=value, output=answers[side] + "\n") for value, answers in cases]
                    for split, cases in suites.items()
                }
                outputs = {item["output"] for cases in examples.values() for item in cases}
                require(len(outputs) >= 2, f"Degenerate output distribution: {block}/{side}")
                rows.append(
                    dict(
                        id=f"{block}-high-{side}",
                        block=block,
                        template=block,
                        source_id=family.source,
                        skill=family.skill,
                        level="high",
                        side=side,
                        prompt=text,
                        answer="",
                        tests=examples["tests"],
                        hidden_tests=examples["hidden_tests"],
                        decision=decision[side],
                        witness=witness,
                        proof=family.proof,
                    )
                )
    require(
        len(rows) == len({row["id"] for row in rows}) == len({row["prompt"] for row in rows}) == 96,
        "Unexpected number of distinct prompts",
    )
    require(
        len({row["block"] for row in rows}) == len({row["template"] for row in rows}) == 48,
        "Unexpected number of structural profiles",
    )
    return rows
