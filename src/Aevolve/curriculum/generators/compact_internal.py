"""Build the six active internal Coding mechanisms as compact paired High tasks."""

import random
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import combinations, permutations

CASES_PER_SPLIT = 6
SOURCES = {
    "threshold": "c-coding-selection-37-A",
    "routing": "t-coding-best-04-X",
    "topology": "c-coding-selection-25-A",
    "board": "c-coding-indexing-01-A",
    "capacity": "c-coding-simulation-33-A",
    "scheduling": "c-coding-selection-01-A",
}
TITLES = {
    "threshold": (
        "Shelf Readings",
        "Water Gauge Log",
        "Speed Checkpoint",
        "Voucher Catalog",
        "Counter Stations",
        "Seating Tariffs",
        "Delivery Ledger",
        "Tram Timetable",
        "Reagent Requests",
        "Library Slips",
        "Parcel Weights",
        "Station Alerts",
    ),
    "routing": (
        "Museum Passages",
        "Office Deliveries",
        "Park Walkways",
        "Dormitory Tunnels",
        "Rail Connections",
        "Mailbox Links",
        "Gallery Corridors",
        "Workshop Doors",
        "Parcel Chutes",
        "Mechanical Switches",
        "Platform Changes",
        "Locker Returns",
    ),
    "topology": (
        "Repair Checklist",
        "Ceramic Preparations",
        "Archive Reading Order",
        "Laboratory Run Sheet",
        "Workshop Stages",
        "Exhibit Assembly",
        "Library Moves",
        "Site Survey Tasks",
        "Inspection Register",
        "Press Setup",
        "Studio Workflow",
        "Equipment Check-in",
    ),
    "board": (
        "Mural Panels",
        "Irrigation Square",
        "Paint Trial",
        "Warehouse Gloves Grid",
        "Garden Plots",
        "Board Touch Counter",
        "Inspection States",
        "Heating Patches",
        "Score Cells",
        "Printed Labels",
        "Tile Counter",
        "Floor Sensors",
    ),
    "capacity": (
        "Water Tank",
        "Syrup Vessel",
        "Material Hopper",
        "Small Pantry",
        "Storage Buffer",
        "Swimming Pool",
        "Reservoir Adjustments",
        "Workshop Bin",
        "Battery Charge",
        "Garden Supply",
        "Fuel Gauge",
        "Switching Bank",
    ),
    "scheduling": (
        "Clinic Sessions",
        "Stage Bookings",
        "Workshop Jobs",
        "Repair Appointments",
        "Desk Reservations",
        "Tool Permits",
        "Survey Flights",
        "Court Sessions",
        "Reading Room Terms",
        "Museum Visits",
        "Volunteer Shifts",
        "Truck Windows",
    ),
}
REPORT_NAMES = {
    "threshold": ("Row Position", "Row Reading", "Rows Before the Match", "Qualifying Rows"),
    "routing": ("Shortest Route", "Reachability", "Locations Visited", "Return Route"),
    "topology": ("First Project", "Last Project", "Opening Projects", "Project Order"),
    "board": ("Final Value", "Updates Received", "Changed Cell", "Absolute Value"),
    "capacity": ("Final Level", "Level Log", "Net Change", "Changed Requests"),
    "scheduling": ("Best Schedule", "Two-Job Schedule", "Compatible Pairs", "Best Schedule and Size"),
}
RULES = {
    "threshold": (
        "A row qualifies if its reading is at least the requested value.",
        "A row qualifies if its reading is strictly greater than the requested value.",
    ),
    "routing": (
        "A listed connection u v allows travel only from u to v.",
        "A listed connection u v allows travel in both directions.",
    ),
    "topology": (
        "When several projects are available, finish the one with the smallest label.",
        "When several projects are available, finish the one with the largest label.",
    ),
    "board": (
        "An update affects every cell inside its listed rectangle, including its boundary.",
        "An update affects only the boundary cells of its listed rectangle.",
    ),
    "capacity": (
        "If a request would leave the container outside its allowed range, ignore the request.",
        "If a request would leave the container outside its allowed range, set the level to the nearest allowed value.",
    ),
    "scheduling": (
        "A second job may start when its start minus the first job's finish is at least g.",
        "A second job may start when its start minus the first job's finish is strictly greater than g.",
    ),
}
PROOFS = {
    "threshold": "A query at a listed reading distinguishes the two rules. The shared witness has unequal required outputs, checked by binary search and linear selection.",
    "routing": "Reverse traversal changes directed reachability or distance on the shared witness. Breadth-first search and all-pairs shortest paths agree on both required outputs.",
    "topology": "The set of available projects admits more than one choice. Opposite label preferences produce unequal required outputs on the witness, checked by a direct prerequisite scan and an indegree queue.",
    "board": "A query cell strictly inside an update can receive the update under exactly one rule. The witness outputs differ, with pointwise testing and explicit grid replay agreeing.",
    "capacity": "A request would exceed the capacity or withdraw too much from a non-boundary level. Ignoring and clamping yield different reported behavior on the witness. Two transition calculations give the same output for each rule.",
    "scheduling": "The witness has compatible time slots separated by exactly g under only one rule. Exhaustive ordered choices and a finish-ordered comparison give different prescribed outputs.",
}


def emit(*rows):
    return (
        "\n".join(" ".join(map(str, row)) if isinstance(row, (tuple, list)) else str(row) for row in rows)
        + "\n"
    )


def parse(text):
    return [tuple(map(int, row.split())) for row in text.strip().splitlines()]


def threshold_prompt(layout, output):
    inputs = (
        "The first line gives n and x. The next line gives n readings.",
        "The first line gives n. The next n lines each give one reading. The final line gives x.",
        "The first line gives n and q. The next line gives n readings. The final line gives q requested values x. There are 1 to 3 requests.",
    )
    reports = (
        "Print the one-based position of the first qualifying row, or 0.",
        "Print the first qualifying reading, or -1.",
        "Print the number of rows before the first qualifying row, or n if there is none.",
        "Print how many rows qualify.",
    )
    return (
        "Readings are sorted in nondecreasing order. For each request x, apply the following rule. {rule}",
        inputs[layout]
        + " There are 1 to 8 readings. All readings and requested values are integers from 0 through 90.",
        reports[output] + (" Print one result per line in request order." if layout == 2 else ""),
    )


def threshold_data(layout, rng, corner):
    n = 1 if corner == 1 else 8 if corner == 2 else rng.randint(2, 7)
    x = rng.randint(2, 86)
    a = sorted([x] + [rng.randint(0, 90) for _ in range(n - 1)])
    if n > 2 and corner % 2:
        a[rng.randrange(n)] = x
        a.sort()
    if layout == 0:
        return emit((n, x), a)
    if layout == 1:
        return emit(n, *a, x)
    queries = [x, min(a) - 1 if min(a) > 0 else 0, min(max(a) + 1, 90)]
    return emit((n, len(queries)), a, queries)


def threshold_solve(text, layout, output, side, slow):
    head, *rows = parse(text)
    n = head[0]
    if layout == 0:
        (a,) = rows
        queries = head[1:]
    elif layout == 1:
        a, queries = [row[0] for row in rows[:-1]], rows[-1]
    else:
        a, queries = rows
        assert len(queries) == head[1]
    assert 1 <= n <= 8 and len(a) == n and list(a) == sorted(a)
    assert len(queries) in (1, 2, 3) and all(0 <= v <= 90 for v in [*a, *queries])
    answers = []
    for x in queries:
        if slow:
            choose = [i for i, v in enumerate(a) if v > x or (v == x and side == 0)]
            p = min(choose, default=n)
            count = len(choose)
        else:
            p = (bisect_right if side else bisect_left)(a, x)
            count = n - p
        answers.append((p + 1 if p < n else 0, a[p] if p < n else -1, p, count)[output])
    return emit(*answers)


def routing_prompt(layout, output):
    inputs = (
        "Read n m s t, then m distinct pairs u v on separate lines. The bounds are 0 <= m <= 12 and u != v.",
        "Read n s t, then n rows of n space-separated bits. Entry (u,v) is 1 for a listed connection u v. The diagonal is zero.",
        "Read n s t, then p1 through pn on one line. A nonzero pu lists connection u pu. Otherwise u lists no connection.",
    )
    reports = (
        "Print the fewest moves from s to t, or -1 if there is no route.",
        "Print YES if t can be reached from s, otherwise print NO.",
        "Print the number of locations on a route from s to t using the fewest moves, including both ends. Print 0 if there is no route.",
        "Print two numbers on one line: the fewest moves from s to t, then the fewest from t to s. Use -1 when no route exists.",
    )
    return (
        "Traversing a connection costs one move. {rule}",
        inputs[layout]
        + " Labels run from 1 to n (2 <= n <= 7). The start s and target t differ. All connections join distinct labels.",
        reports[output],
    )


def routing_data(layout, rng, corner, output):
    n = rng.randint(2, 5) if corner == 1 else 7 if corner == 2 else rng.randint(3, 6)
    order = list(range(1, n + 1))
    rng.shuffle(order)
    s, t = order[0], order[-1]
    if output != 1 and n >= 3 and (corner == 2 or rng.random() < 0.3):
        # Both rules reach t but the reverse arc shortens the bidirectional distance.
        edges = list(zip(order[:-1], order[1:])) + [(t, s)]
        extras = []
    else:
        edges = list(zip(order[1:], order[:-1]))
        if corner % 3 == 0:
            edges.append((t, s))
        if n >= 4 and corner % 2 == 1:
            # The directed walk may have useful outgoing connections but cannot reach t.
            edges.append((s, order[1]))
        extras = [(u, v) for u, v in permutations(order, 2) if u != s and rng.random() < 0.12]
    if layout == 2:
        one = dict(edges)
        return emit((n, s, t), [one.get(u, 0) for u in range(1, n + 1)])
    links = sorted(set(edges + extras))
    if len(links) > 12:
        extras = [link for link in links if link not in edges]
        links = sorted(set(edges + extras[: 12 - len(set(edges))]))
    if layout == 0:
        rng.shuffle(links)
        return emit((n, len(links), s, t), *links)
    return emit((n, s, t), *[[int((u, v) in links) for v in range(1, n + 1)] for u in range(1, n + 1)])


def routing_solve(text, layout, output, side, slow):
    head, *rows = parse(text)
    if layout == 0:
        n, m, s, t = head
        assert len(rows) == m and m <= 12 and len(set(rows)) == m
        arcs = rows
    else:
        n, s, t = head
        if layout == 1:
            assert len(rows) == n and all(
                len(row) == n and set(row) <= {0, 1} and not row[i] for i, row in enumerate(rows)
            )
            arcs = [(u, v) for u, row in enumerate(rows, 1) for v, cell in enumerate(row, 1) if cell]
        else:
            (p,) = rows
            assert len(p) == n and all(0 <= v <= n for v in p)
            arcs = [(u, v) for u, v in enumerate(p, 1) if v]
    assert 2 <= n <= 7 and 1 <= s <= n and 1 <= t <= n and s != t
    assert all(1 <= u <= n and 1 <= v <= n and u != v for u, v in arcs)
    arcs = arcs + [(v, u) for u, v in arcs] if side else arcs
    if slow:
        dist = [
            [0 if u == v else (1 if (u, v) in arcs else n + 1) for v in range(1, n + 1)]
            for u in range(1, n + 1)
        ]
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
        a, b = (value if value <= n else -1 for value in (dist[s - 1][t - 1], dist[t - 1][s - 1]))
    else:

        def distance(start, goal):
            todo = deque([(start, 0)])
            seen = {start}
            while todo:
                current, d = todo.popleft()
                if current == goal:
                    return d
                for u, v in arcs:
                    if u == current and v not in seen:
                        seen.add(v)
                        todo.append((v, d + 1))
            return -1

        a, b = distance(s, t), distance(t, s)
    return emit((a, "YES" if a >= 0 else "NO", a + 1, (a, b))[output])


def topology_prompt(layout, output):
    inputs = (
        "The first line gives n and m. The next m lines give distinct pairs u v, requiring project u before v. There are 0 to 12 such pairs.",
        "The first line gives n. The next line gives p1 through pn. A positive pi is the sole prerequisite of i. A zero means i has no prerequisite.",
        "The first line gives n. The next n lines give the prerequisites of projects 1 through n in order. Each line starts with its count, followed by that many distinct project labels.",
    )
    reports = (
        "Print the first label to be finished.",
        "Print the last label to be finished.",
        "Print the first two labels in order, separated by a space.",
        "Print all labels in order, separated by spaces.",
    )
    return (
        "A project is available after all of its prerequisites have been finished. Initially no project is finished. {rule}",
        inputs[layout]
        + " Project labels are 1 through n, with 2 <= n <= 7. No project is its own prerequisite and there are no prerequisite cycles.",
        reports[output],
    )


def topology_data(layout, rng, corner):
    n = rng.randint(2, 5) if corner == 1 else 7 if corner == 2 else rng.randint(3, 6)
    order = list(range(1, n))
    rng.shuffle(order)
    arcs = [(u, v) for pos, u in enumerate(order) for v in order[pos + 1 :] if rng.random() < 0.35]
    if layout == 0:
        arcs = arcs[:12]
        rng.shuffle(arcs)
        return emit((n, len(arcs)), *arcs)
    if layout == 1:
        parent = dict((v, u) for u, v in arcs)
        return emit(n, [parent.get(v, 0) for v in range(1, n + 1)])
    pres = [[u for u, v in arcs if v == target] for target in range(1, n + 1)]
    return emit(n, *[(len(a), *a) for a in pres])


def topology_solve(text, layout, output, side, slow):
    head, *rows = parse(text)
    n = head[0]
    if layout == 0:
        assert len(rows) == head[1] <= 12 and len(rows) == len(set(rows))
        arcs = rows
    elif layout == 1:
        (p,) = rows
        assert len(p) == n and all(0 <= v <= n for v in p)
        arcs = [(u, v) for v, u in enumerate(p, 1) if u]
    else:
        assert len(rows) == n and all(row[0] == len(row[1:]) == len(set(row[1:])) for row in rows)
        arcs = [(u, v) for v, row in enumerate(rows, 1) for u in row[1:]]
    assert 2 <= n <= 7 and all(1 <= u <= n and 1 <= v <= n and u != v for u, v in arcs)
    order = []
    if slow:
        pending = set(range(1, n + 1))
        while pending:
            available = [v for v in pending if not any(b == v and a in pending for a, b in arcs)]
            v = (max if side else min)(available)
            order.append(v)
            pending.remove(v)
    else:
        sign = -1 if side else 1
        indegree = {i: sum(v == i for _, v in arcs) for i in range(1, n + 1)}
        ready = [sign * i for i in indegree if not indegree[i]]
        heapify(ready)
        while ready:
            u = sign * heappop(ready)
            order.append(u)
            for a, b in arcs:
                if a == u:
                    indegree[b] -= 1
                    if indegree[b] == 0:
                        heappush(ready, sign * b)
    assert len(order) == n
    return emit((order[0], order[-1], order[:2], order)[output])


def board_prompt(layout, output):
    inputs = (
        "Read h w, then one update a b c d v, then one query r s, each on its own line.",
        "Read h w m, then m updates a b c d v (1 <= m <= 3), then one query r s. Each record occupies one line.",
        "Read h w, then one update a b c d v, then two queries r s. Each record occupies one line.",
    )
    reports = (
        "Print the queried cell's final value.",
        "Print how many updates affect the queried cell.",
        "Print YES if the queried cell's final value is nonzero, otherwise NO.",
        "Print the absolute value of the queried cell's final value.",
    )
    return (
        "A zero-filled board receives rectangle updates. Each affected cell gets v once per update. {rule} "
        "Boundary cells lie on either endpoint row or column.",
        inputs[layout]
        + " The inclusive rectangle has a <= b and c <= d. All coordinates are valid and one-based. "
        "The board sides h,w are 3 to 7, and v is -9 to 9.",
        reports[output] + (" Print one result per query on separate lines." if layout == 2 else ""),
    )


def board_data(layout, rng, corner):
    h, w = (3, 3) if corner == 1 else (7, 7) if corner == 2 else (rng.randint(4, 7), rng.randint(4, 7))
    r, s = rng.randrange(2, h), rng.randrange(2, w)
    a, b = rng.randint(1, r - 1), rng.randint(r + 1, h)
    c, d = rng.randint(1, s - 1), rng.randint(s + 1, w)
    v = rng.choice([j for j in range(-9, 10) if j])
    updates = [(a, b, c, d, v)]
    if layout == 1:
        updates.extend(
            (t, t, u, u, rng.randint(-9, 9))
            for t, u in [(rng.randint(1, h), rng.randint(1, w)) for _ in range(rng.randrange(3))]
        )
        rng.shuffle(updates)
        return emit((h, w, len(updates)), *updates, (r, s))
    return emit((h, w), *updates, (r, s), *([(a, c)] if layout == 2 else []))


def board_solve(text, layout, output, side, slow):
    head, *rows = parse(text)
    h, w = head[:2]
    m = head[2] if layout == 1 else 1
    updates, queries = rows[:m], rows[m:]
    assert (
        3 <= h <= 7
        and 3 <= w <= 7
        and len(updates) == m
        and 1 <= m <= 3
        and len(queries) == (2 if layout == 2 else 1)
    )
    assert all(1 <= a <= b <= h and 1 <= c <= d <= w and -9 <= v <= 9 for a, b, c, d, v in updates)
    assert all(1 <= x <= h and 1 <= y <= w for x, y in queries)
    if slow:
        grid = [[0] * (w + 1) for _ in range(h + 1)]
        hit = [[0] * (w + 1) for _ in range(h + 1)]
        for a, b, c, d, v in updates:
            band = {(i, j) for i in (a, b) for j in range(c, d + 1)} | {
                (i, j) for j in (c, d) for i in range(a, b + 1)
            }
            if not side:
                band = {(i, j) for i in range(a, b + 1) for j in range(c, d + 1)}
            for i, j in band:
                grid[i][j] += v
                hit[i][j] += 1
        query = [(grid[r][s], hit[r][s]) for r, s in queries]
    else:
        query = []
        for r, s in queries:
            contributions = [
                v
                for a, b, c, d, v in updates
                if a <= r <= b and c <= s <= d and (not side or r in (a, b) or s in (c, d))
            ]
            query.append((sum(contributions), len(contributions)))
    return emit(*[(amount, count, "YES" if amount else "NO", abs(amount))[output] for amount, count in query])


def capacity_prompt(layout, output):
    inputs = (
        "The input line contains L b x for one request.",
        "Read n L b, then the n signed requests on one line.",
        "Read L b n, then n lines A v or R v. A adds v and R requests subtracting v.",
    )
    reports = (
        "Print the final level.",
        "Print the level after each request, on one line separated by spaces.",
        "Print the final level minus the initial level.",
        "Print how many requests changed the level.",
    )
    bounds = "Signed requests range from -45 to 45." if layout != 2 else "Each amount v is 0 to 45."
    return (
        "A container starts at level b. Process requests in order. Add the signed amount if the new level lies in [0,L]. {rule}",
        inputs[layout]
        + " The bounds are 2 <= L <= 30, 0 <= b <= L"
        + (", 1 <= n <= 6." if layout else ".")
        + " "
        + bounds,
        reports[output],
    )


def capacity_data(layout, rng, corner):
    cap = rng.randint(2, 30)
    b = rng.randrange(1, cap)
    outside = rng.choice((-1, 1))
    first = -(b + rng.randint(1, 12)) if outside < 0 else cap - b + rng.randint(1, 12)
    if layout == 0:
        return emit((cap, b, first))
    amount = rng.randint(0, 1) if corner == 1 else 5 if corner == 2 else rng.randrange(1, 5)
    if amount and cap >= 4 and rng.random() < 0.7:
        first_valid = rng.randint(1 - b, cap - 1 - b)
        proposed = b + first_valid
        first = -(proposed + rng.randint(1, 12)) if outside < 0 else cap - proposed + rng.randint(1, 12)
        requests = [first_valid, first] + [rng.randint(-3, 3) for _ in range(amount - 1)]
    else:
        requests = [first] + [rng.randint(-3, 3) for _ in range(amount)]
    if layout == 1:
        return emit((len(requests), cap, b), requests)
    return emit((cap, b, len(requests)), *[("A" if v >= 0 else "R", abs(v)) for v in requests])


def capacity_solve(text, layout, output, side, slow):
    if layout == 2:
        first, *rows = text.strip().splitlines()
        cap, b, n = map(int, first.split())
        vals = []
        for row in rows:
            op, amount = row.split()
            v = int(amount)
            assert op in ("A", "R") and 0 <= v <= 45
            vals.append(v if op == "A" else -v)
    else:
        first, *rows = parse(text)
        if layout == 0:
            cap, b, v = first
            vals, n = [v], 1
        else:
            n, cap, b = first
            (vals,) = rows
    assert (
        2 <= cap <= 30
        and 0 <= b <= cap
        and len(vals) == n
        and 1 <= n <= 6
        and all(-45 <= v <= 45 for v in vals)
    )
    levels = [b]
    for x in vals:
        current = levels[-1]
        if slow:
            proposed = current + x
            if proposed < 0:
                updated = 0 if side else current
            elif proposed > cap:
                updated = cap if side else current
            else:
                updated = proposed
        elif side:
            updated = min(cap, max(0, current + x))
        else:
            updated = current + (x if -current <= x <= cap - current else 0)
        levels.append(updated)
    return emit(
        (levels[-1], levels[1:], levels[-1] - b, sum(x != y for x, y in zip(levels, levels[1:])))[output]
    )


def scheduling_prompt(layout, output):
    inputs = (
        "The first line gives n and g. Each of the next n lines gives start s, finish e and reward w.",
        "The first line gives n and g. Each of the next n lines gives start s, duration d and reward w. The finish is s+d.",
        "The first line gives n and g. Each of the next n lines gives start s and finish e. Every job earns one unit of reward.",
    )
    reports = (
        "Print the highest total reward when choosing zero, one, or two jobs.",
        "Print the highest total reward among schedules of exactly two jobs, or -1 if no such schedule exists.",
        "Print the number of distinct pairs of jobs that can both be scheduled. Count each pair once.",
        "Print the highest total reward when choosing zero, one, or two jobs, followed by the number of jobs used. Break ties in favor of fewer jobs.",
    )
    return (
        "A worker can do at most two jobs. Each listed job is a separate option and may be used once. "
        "If two jobs are chosen, schedule them in chronological order. {rule}",
        inputs[layout]
        + " There are 2 to 6 jobs. The bounds are 0 <= g <= 5, 0 <= s < e <= 30, and 1 <= w <= 9 when rewards are listed.",
        reports[output],
    )


def scheduling_data(layout, rng, corner):
    n = rng.randint(2, 3) if corner == 1 else 6 if corner == 2 else rng.randint(2, 5)
    g = rng.randrange(6)
    s = rng.randrange(9)
    e = s + rng.randint(1, 5)
    nxt = e + g
    a, b = rng.randint(6, 9), rng.randint(6, 9)
    jobs = [(s, e, a), (nxt, nxt + rng.randint(1, 5), b)]
    for _ in range(n - 2):
        left = rng.randrange(17)
        jobs.append((left, left + rng.randint(1, 8), rng.randint(1, 5)))
    rng.shuffle(jobs)
    if layout == 0:
        rows = jobs
    elif layout == 1:
        rows = [(a, b - a, w) for a, b, w in jobs]
    else:
        rows = [(a, b) for a, b, _ in jobs]
    return emit((n, g), *rows)


def scheduling_solve(text, layout, output, side, slow):
    (n, g), *raw = parse(text)
    if layout == 0:
        jobs = raw
    elif layout == 1:
        jobs = [(s, s + d, w) for s, d, w in raw]
    else:
        jobs = [(s, e, 1) for s, e in raw]
    assert (
        2 <= n <= 6
        and len(jobs) == n
        and 0 <= g <= 5
        and all(0 <= s < e <= 30 and 1 <= w <= 9 for s, e, w in jobs)
    )
    if slow:
        pairs = [
            a[2] + b[2]
            for i, a in enumerate(jobs)
            for j, b in enumerate(jobs)
            if i != j and (b[0] - a[1] > g or (not side and b[0] - a[1] == g))
        ]
    else:
        pairs = [
            a[2] + b[2]
            for a, b in combinations(sorted(jobs, key=lambda j: j[1]), 2)
            if b[0] >= a[1] + g + side
        ]
    best_pair = max(pairs, default=-1)
    best, selected = max([(best_pair, -2), *((w, -1) for _, _, w in jobs), (0, 0)])
    return emit((best, best_pair, len(pairs), (best, -selected))[output])


BUILDERS = {
    "threshold": (threshold_prompt, threshold_data, threshold_solve),
    "routing": (routing_prompt, routing_data, routing_solve),
    "topology": (topology_prompt, topology_data, topology_solve),
    "board": (board_prompt, board_data, board_solve),
    "capacity": (capacity_prompt, capacity_data, capacity_solve),
    "scheduling": (scheduling_prompt, scheduling_data, scheduling_solve),
}


def build(archive):
    historical = {
        tuple(case["input"].split())
        for q in archive
        for field in ("tests", "hidden_tests")
        for case in q[field]
    }
    used = set(historical)
    skills = {}
    for row in archive:
        old = skills.setdefault(row["source_id"], row["skill"])
        assert old == row["skill"]
    out = []
    for mechanism, (prompt_builder, data, solve) in BUILDERS.items():
        source_id = SOURCES[mechanism]
        for layout in range(3):
            for output in range(4):
                block = f"li_{mechanism}_{layout + 1}{output + 1}"
                template = f"li_{mechanism}_{layout + 1}"
                prompt = prompt_builder(layout, output)
                suites = []
                for split in ("train", "hidden"):
                    rng = random.Random(
                        int.from_bytes(sha256(f"{block}/{split}".encode()).digest()[:8], "big")
                    )
                    suite = []
                    for index in range(CASES_PER_SPLIT):
                        for _ in range(2400):
                            sample = (
                                data(layout, rng, index, output)
                                if mechanism == "routing"
                                else data(layout, rng, index)
                            )
                            key = tuple(sample.split())
                            if key in used:
                                continue
                            outputs = [solve(sample, layout, output, side, False) for side in (0, 1)]
                            if outputs[0] == outputs[1]:
                                continue
                            assert outputs == [solve(sample, layout, output, side, True) for side in (0, 1)]
                            used.add(key)
                            suite.append((sample, outputs))
                            break
                        else:
                            raise RuntimeError(
                                f"Could not construct unique witness in {block}/{split}/{index}"
                            )
                    suites.append(suite)
                train, hidden = suites
                x, outputs = train[0]
                for side in (0, 1):
                    statement, inputs, report = prompt
                    text = (
                        TITLES[mechanism][4 * layout + output]
                        + " — "
                        + REPORT_NAMES[mechanism][output]
                        + "\n\n"
                        + statement.format(rule=RULES[mechanism][side])
                        + "\n\nInput\n"
                        + inputs
                        + "\n\nOutput\n"
                        + report
                    )
                    out.append(
                        {
                            "id": f"{block}_high_{side}",
                            "block": block,
                            "template": template,
                            "source_id": source_id,
                            "skill": skills[source_id],
                            "level": "high",
                            "side": side,
                            "prompt": text,
                            "answer": "",
                            "tests": [{"input": case, "output": answer[side]} for case, answer in train],
                            "hidden_tests": [
                                {"input": case, "output": answer[side]} for case, answer in hidden
                            ],
                            "decision": outputs[side].strip(),
                            "witness": x,
                            "proof": PROOFS[mechanism],
                        }
                    )
    assert len(out) == len({r["id"] for r in out}) == len({r["prompt"] for r in out}) == 144
    assert Counter(q["source_id"] for q in out) == dict.fromkeys(SOURCES.values(), 24)
    return out
