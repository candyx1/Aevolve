"""Build new, verified X-Coder-derived programs without executing archived source code."""

import random
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import reduce
from hashlib import sha256
from heapq import heappop, heappush
from itertools import accumulate, combinations
from math import isqrt
from operator import xor

OPS = (
    ("x", lambda x, y: x),
    ("y", lambda x, y: y),
    ("x + y", lambda x, y: x + y),
    ("abs(x - y)", lambda x, y: abs(x - y)),
    ("min(x, y)", min),
    ("max(x, y)", max),
    ("x * y", lambda x, y: x * y),
    ("2 * x + y", lambda x, y: 2 * x + y),
)
FILTERS = (
    ("their tags are equal", lambda x, y: x == y),
    ("their tags are different", lambda x, y: x != y),
    ("the sum of their tags is even", lambda x, y: (x + y) % 2 == 0),
    ("the sum of their tags is odd", lambda x, y: (x + y) % 2 == 1),
    ("exactly one tag is zero", lambda x, y: (x == 0) != (y == 0)),
    ("neither tag is zero", lambda x, y: x != 0 and y != 0),
    ("their larger tag is 3", lambda x, y: max(x, y) == 3),
    ("their smaller tag is at least 2", lambda x, y: min(x, y) >= 2),
)
GRAPH_FILTERS = (
    ("its tag equals f", lambda tag, f: tag == f),
    ("its tag is at least f", lambda tag, f: tag >= f),
    ("its tag is at most f", lambda tag, f: tag <= f),
    ("its tag differs from f", lambda tag, f: tag != f),
    ("its tag and f have equal parity", lambda tag, f: tag % 2 == f % 2),
    ("its tag and f have different parity", lambda tag, f: tag % 2 != f % 2),
    ("its tag is 0 or f", lambda tag, f: tag in (0, f)),
    ("the ordinary sum of its tag and f is at least 3", lambda tag, f: tag + f >= 3),
)
XOR_FILTERS = (
    ("its tag is 0", lambda i, t: t == 0),
    ("its tag is nonzero", lambda i, t: t != 0),
    ("its tag is even", lambda i, t: t % 2 == 0),
    ("its tag is odd", lambda i, t: t % 2 == 1),
    ("its tag is 1 or 2", lambda i, t: t in (1, 2)),
    ("its tag is at least 2", lambda i, t: t >= 2),
    ("its tag equals i modulo 4", lambda i, t: t == i % 4),
    ("i plus its tag is even", lambda i, t: (i + t) % 2 == 0),
)
TESTS_PER_SPLIT = 10

SPECS = {
    "prefix": (
        "success_00098488",
        "prefix-search",
        [
            "Grain Drawdown",
            "Reservoir Releases",
            "Combined Deliveries",
            "Repair Backlog",
            "Paired Seat Allocation",
            "Daily Power Reservation",
            "Tiled Paving Budget",
            "Priority Parcel Quota",
        ],
    ),
    "rectangles": (
        "success_00035850",
        "interval-intersection",
        [
            "Duplicate Service Zones",
            "Conflicting Lease Maps",
            "Even-Class Survey",
            "Odd-Class Reconciliation",
            "Unzoned Parcels",
            "Registered Easements",
            "Priority Habitat Layers",
            "Licensed Overlay Review",
        ],
    ),
    "pattern": (
        "success_00046273",
        "string-matching",
        [
            "Entry Marker Counter",
            "Archive Index Charge",
            "End Position Ledger",
            "Sensor Checkpoints",
            "Binder Handover",
            "Paired Marker Weight",
            "Workstation Alert Credit",
            "Amplified Opening Fee",
        ],
    ),
    "schedule": (
        "rl_task_06609",
        "interval-dynamic-programming",
        [
            "Workshop Calendar",
            "Stage Rotation",
            "Combined Clinic Sessions",
            "Meter Calibration",
            "Two-Person Booking",
            "Support Desk Roster",
            "Inspection Windows",
            "Studio Overtime",
        ],
    ),
    "graph": (
        "success_00044196",
        "shortest-path",
        [
            "Archive Trolley Routes",
            "Seasonal Service Roads",
            "Road Capacity Review",
            "Diversion Tiers",
            "Parcel Transfer Days",
            "Crew Rotation Roads",
            "Public Shuttle Routes",
            "Priority Rail Links",
        ],
    ),
    "rotation": (
        "rl_task_07338",
        "circular-indexing",
        [
            "Turntable Pickup",
            "Carousel Backup Slot",
            "Conveyor Cell Total",
            "Adjacent Rack Gap",
            "Paired Rack Limit",
            "Storage Tray Reserve",
            "Product Sample Pair",
            "Bin Routing Weight",
        ],
    ),
    "xor": (
        "success_00064843",
        "bitwise-aggregation",
        [
            "Unclassified Sensor Banks",
            "Registered Device Banks",
            "Even Dispatch Codes",
            "Odd Dispatch Codes",
            "Laboratory Output Lines",
            "Priority Census Records",
            "Carousel Seat Lights",
            "Even Shift Routing",
        ],
    ),
    "modular": (
        "rl_task_00726",
        "modular-inverse",
        [
            "Filing Drum Reset",
            "Clock Knob Return",
            "Combined Gate Counter",
            "Paired Phase Offset",
            "Two-Dial Calibration",
            "Motor Counter Trim",
            "Gear Counter Adjustment",
            "Weighted Board Offset",
        ],
    ),
}


CONTEXTS = {
    "prefix": (
        "Grain trucks arrive carrying a primary load and a tally of packing material.",
        "A reservoir log lists a sensor estimate and a metered release for every batch.",
        "At each stop, two suppliers unload units into the same inventory.",
        "An inspection compares an estimated repair count against the number already cleared.",
        "Each event needs paired seating on two decks, so only the jointly supported seats add capacity.",
        "A plant records a baseline capacity and a standby capacity for each delivery.",
        "Each delivery supplies identical rectangular panels described by two dimensions.",
        "Priority parcels earn double unit credit; the two readings split priority and ordinary parcels.",
    ),
    "rectangles": (
        "Each utility has its own identifier, and the office checks duplicate coverage for the same utility.",
        "Different contractors can interfere across lease boundaries.",
        "A survey combines two layers only when their parity classes agree.",
        "An odd combined inspection code marks two layers that must be compared.",
        "An unzoned parcel has tag zero; inspectors compare it only with a zoned parcel.",
        "Tag zero denotes an unregistered easement; pairs in the register receive the count.",
        "A priority habitat is marked with tag 3; it can cause an overlap review with any registered tag.",
        "Only the two higher licence classes are covered by this overlay review.",
    ),
    "pattern": (
        "Count menu entries carrying a selected motif in a printer's tape.",
        "The archive assigns a larger charge when a marker starts farther into a roll.",
        "The ledger assigns charges using the positions at which marks finish.",
        "A sensor center attributes each marker's charge to the sensor at its start.",
        "The terminal checkpoint of each motif determines the binder fee.",
        "Both ends of an occurrence are billed as one shared alert.",
        "A workstation bills only the more expensive of the two endpoint alerts.",
        "Opening an incident incurs twice its start fee in addition to its end fee.",
    ),
    "schedule": (
        "One workshop runs a single bench; the first score lists the value of a booking.",
        "A theater is scheduling one stage using the second score as the reported value.",
        "A clinic adds patient throughput and coverage credit for each chosen session.",
        "A calibration session is valued by the absolute gap between two readings.",
        "A paired booking scores at the level that both operators can support.",
        "A support desk may claim the stronger of two ratings for a booking.",
        "An inspection earns the product of its coverage and urgency readings.",
        "A studio weights reserved hours twice and separately credits recording hours.",
    ),
    "graph": (
        "An archive dispatches a trolley on one designated track class.",
        "Seasonal service uses roads that meet a minimum permit level.",
        "A light van is limited to roads whose posted class is at most the current permit.",
        "A closure blocks the one road class carrying the diversion code.",
        "Parcel exchanges can use routes in the matching parity class for the day.",
        "Shift crews use the parity class opposite the dispatch board.",
        "An open public road has tag zero and remains available alongside the designated class.",
        "A rail junction is available only if its track class and the dispatch class reach a combined threshold.",
    ),
    "rotation": (
        "A turntable operator reads the newly aligned parcel at a pickup point.",
        "An operator plans to take the parcel in the backup slot just after the pickup.",
        "A conveyor sums the loads in two adjacent cells now presented to its reader.",
        "A tray inspector records the absolute imbalance between consecutive rack values.",
        "A sorter counts the smaller load in the two slots currently at its paired station.",
        "A dispatcher uses the larger of the two loads positioned for collection.",
        "Two neighboring samples are combined in a cross-product measurement.",
        "A routing station gives the first parcel double credit and keeps the next parcel's ordinary credit.",
    ),
    "xor": (
        "An instrumentation team reads the values on unclassified banks, marked with tag zero.",
        "A registration log excludes all blank tags before combining the recorded values.",
        "A dispatch team combines values listed under even class codes.",
        "A reporting desk combines values listed under odd class codes.",
        "A laboratory collects encoded output only on its first and second tagged lines.",
        "A census report keeps the two highest priority tags.",
        "A circular register keeps a record only when its tag matches the seat's four-position cycle.",
        "A shift register reconciles a row's position and tag by retaining even position-plus-tag codes.",
    ),
    "modular": (
        "A filing drum uses its first reading as the repeated rotation increment.",
        "The return knob uses the second of two readings for its step setting.",
        "A controller adds two gate advances to get the increment for one cycle.",
        "A phase controller chooses the absolute difference between its two advance readings.",
        "A paired dial is constrained by the smaller of two signed increments.",
        "A trim motor chooses the larger of two signed advances.",
        "A gear converter composes two signed scale steps by multiplying them.",
        "A synchronization board weights its primary setting twice and adds the secondary setting.",
    ),
}


def profile(template, text):
    head = text.splitlines()[0].split()
    if template == "graph":
        return tuple(head[:3])
    return tuple(head)


def lines(*parts):
    return "\n".join(" ".join(map(str, p)) if isinstance(p, (list, tuple)) else str(p) for p in parts) + "\n"


def source_rows(text):
    return [tuple(map(int, line.split())) for line in text.strip().splitlines()]


def draw_xy(rng, n, lo=0, hi=20, step=1):
    return [(rng.randrange(lo, hi + 1, step), rng.randrange(lo, hi + 1, step)) for _ in range(n)]


def prefix_prompt(v, low, side):
    condition = "at least" if side == 0 else "strictly greater than"
    domain = "Every x and y is even, and every k is odd." if low else "There are no parity restrictions."
    return (
        f"An inventory planner processes batches in the order given. Each batch contributes {OPS[v][0]} units, "
        f"using the two readings x and y for that batch. For each separate quota k, find the first batch at "
        f"which the total from batch 1 through that batch is {condition} k. Accumulation starts at zero for every quota.\n\n"
        "Input\nThe first line contains n and q (1 <= n <= 18, 1 <= q <= 6). "
        "The next n lines each contain x and y (0 <= x,y <= 20). The next q lines each contain k (1 <= k <= 4000). "
        f"{domain}\n\nOutput\nPrint the one-based batch number for each quota, one per line. Print -1 if no batch qualifies."
    )


def prefix_data(v, low, rng, mode):
    n = 18 if mode == 2 else 1 if mode == 1 else rng.randint(2, 16)
    values = draw_xy(rng, n, step=2 if low else 1)
    sums = list(accumulate(OPS[v][1](*row) for row in values))
    attainable = rng.choice([k for k in sums if k] or [1])
    if low:
        attainable |= 1
    qs = (
        [attainable, 3999 if low else 4000, 1]
        if mode == 1
        else [attainable, rng.randint(1, 80) * 2 - 1 if low else rng.randint(1, 160)]
    )
    return lines((n, len(qs)), *values, *qs)


def prefix_solve(text, v, side, independent):
    (n, q), *rows = source_rows(text)
    entries, queries = rows[:n], rows[n:]
    assert len(entries) == n and len(queries) == q and 1 <= n <= 18 and 1 <= q <= 6
    assert all(len(row) == 2 and all(0 <= x <= 20 for x in row) for row in entries)
    assert all(len(row) == 1 and 1 <= row[0] <= 4000 for row in queries)
    scores = [OPS[v][1](*row) for row in entries]
    if independent:
        indices = []
        for (k,) in queries:
            running = 0
            for i, s in enumerate(scores, 1):
                running += s
                if running > k or (side == 0 and running == k):
                    indices.append(i)
                    break
            else:
                indices.append(-1)
        return lines(*indices)
    sums = list(accumulate(scores))
    search = bisect_left if side == 0 else bisect_right
    indices = [search(sums, k) for (k,) in queries]
    return lines(*(i + 1 if i < n else -1 for i in indices))


def rectangles_prompt(v, low, side):
    rule = (
        "Count a candidate pair only if the rectangles intersect in a region of positive area."
        if side == 0
        else "Count a candidate pair if the closed rectangles have any point in common, including an edge or a corner."
    )
    domain = (
        "All x1 and y1 coordinates are even. All x2 and y2 coordinates are odd."
        if low
        else "Coordinates may have either parity."
    )
    return (
        f"A land office compares pairs of axis-aligned survey rectangles. Two rectangles form a candidate pair if {FILTERS[v][0]}. "
        f"{rule} Treat different input rows as different rectangles, even if their coordinates coincide.\n\n"
        "Input\nThe first line contains n (1 <= n <= 18). Each of the next n lines contains x1 y1 x2 y2 tag, "
        "where all coordinates are integers from -20 to 20, x1 < x2, y1 < y2, and 0 <= tag <= 3. "
        f"{domain}\n\nOutput\nPrint the number of counted unordered pairs."
    )


def rectangles_data(v, low, rng, mode):
    n = 18 if mode == 2 else 1 if mode == 1 else rng.randint(2, 10)
    tags = [(x, y) for x in range(4) for y in range(4) if FILTERS[v][1](x, y)]
    t0, t1 = rng.choice(tags)
    ax, ay = 2 * rng.randint(-8, 6), 2 * rng.randint(-8, 6)
    overlap_or_touch = ax + 2 if low else ax + 3
    base = [(ax, ay, ax + 3, ay + 3, t0), (overlap_or_touch, ay, ax + 5, ay + 3, t1)]
    for _ in range(max(0, n - 2)):
        x, y = (2 * rng.randint(-9, 6) for _ in range(2))
        dx, dy = (rng.choice((1, 3, 5)) if low else rng.randint(1, 5) for _ in range(2))
        base.append((x, y, x + dx, y + dy, rng.randrange(4)))
    return lines(n, *base[:n])


def rectangles_solve(text, v, side, independent):
    (n,), *r = source_rows(text)
    assert n == len(r) and 1 <= n <= 18
    assert all(-20 <= a < c <= 20 and -20 <= b < d <= 20 and 0 <= t <= 3 for a, b, c, d, t in r)
    keep = FILTERS[v][1]
    if independent:
        # Interval separation is equivalent to empty intersection (or zero area for side 0).
        separated = (lambda a, b: a <= b) if side == 0 else (lambda a, b: a < b)
        answer = sum(
            keep(t, s) and not (separated(c, e) or separated(g, a) or separated(d, f) or separated(h, b))
            for (a, b, c, d, t), (e, f, g, h, s) in combinations(r, 2)
        )
    else:
        limit = 1 if side == 0 else 0
        answer = sum(
            keep(t, s) and min(c, g) - max(a, e) >= limit and min(d, h) - max(b, f) >= limit
            for (a, b, c, d, t), (e, f, g, h, s) in combinations(r, 2)
        )
    return lines(answer)


PATTERN_SCORES = (
    ("1", lambda i, j, x, y: 1),
    ("i", lambda i, j, x, y: i),
    ("j", lambda i, j, x, y: j),
    ("x", lambda i, j, x, y: x),
    ("y", lambda i, j, x, y: y),
    ("x + y", lambda i, j, x, y: x + y),
    ("max(x, y)", lambda i, j, x, y: max(x, y)),
    ("2 * x + y", lambda i, j, x, y: 2 * x + y),
)


def pattern_prompt(v, low, side):
    rule = (
        "Accept every occurrence, even if two accepted occurrences share characters."
        if side == 0
        else "Scan starts in increasing order. Accept an exact occurrence only if it shares no characters with a previously accepted occurrence."
    )
    domain = (
        "The first character of the pattern occurs exactly once within the pattern itself."
        if low
        else "Characters may repeat anywhere in the pattern."
    )
    return (
        f"An editor marks exact occurrences of a motif in a tape of letters. {rule} For each accepted occurrence, "
        f"let i and j be its one-based first and last tape positions, and let x and y be the weights at i and j. "
        f"That occurrence contributes {PATTERN_SCORES[v][0]}. Add contributions over all accepted occurrences.\n\n"
        f"Input\nThe first line contains n and m (1 <= m <= n <= 36). The second line contains the n-letter tape. "
        f"The third line contains the m-letter motif. Letters are lowercase a through d. {domain} "
        "The fourth line contains n weights in tape order, each between 1 and 20.\n\n"
        "Output\nPrint the total contribution. Print 0 if there are no accepted occurrences."
    )


def pattern_data(v, low, rng, mode):
    n = 36 if mode == 2 else 1 if mode == 1 else rng.randint(8, 30)
    if mode == 1:
        tape, pattern = rng.choices("abcd", k=2)
    else:
        char = rng.choice("abcd")
        rest = "".join(c for c in "abcd" if c != char)
        pattern = char + "".join(rng.choices(rest if low else char, k=rng.randint(1, 3)))
        stamp = pattern * 2 if low else char * (len(pattern) + 1)
        arr = rng.choices("abcd", k=n - len(stamp))
        at = rng.randrange(len(arr) + 1)
        tape = "".join(arr[:at]) + stamp + "".join(arr[at:])
    return lines((n, len(pattern)), tape, pattern, tuple(rng.randint(1, 20) for _ in range(n)))


def pattern_solve(text, v, side, independent):
    head, a, b, weights = text.strip().splitlines()
    n, m = map(int, head.split())
    w = list(map(int, weights.split()))
    assert len(a) == len(w) == n and len(b) == m and 1 <= m <= n <= 36
    assert set(a + b) <= set("abcd") and all(1 <= x <= 20 for x in w)
    score = PATTERN_SCORES[v][1]
    if independent:
        # Python's substring search supplies the next occurrence from a given offset.
        at = 0
        total = 0
        while (i := a.find(b, at)) != -1:
            total += score(i + 1, i + m, w[i], w[i + m - 1])
            at = i + (1 if side == 0 else m)
    else:
        total, last = 0, 0
        for i in range(n - m + 1):
            if (side == 0 or i >= last) and all(a[i + j] == b[j] for j in range(m)):
                total += score(i + 1, i + m, w[i], w[i + m - 1])
                last = i + m
    return lines(total)


def schedule_prompt(v, low, side):
    rule = (
        "A following session may start exactly when the previous session ends."
        if side == 0
        else "A following session must start strictly after the previous session ends."
    )
    domain = "All start times are even and all end times are odd." if low else "Times may have either parity."
    return (
        f"A scheduler chooses a subset of sessions for one room. Each session has an opening time s, a closing time e, "
        f"and two scores x and y. Choosing that session yields {OPS[v][0]} points. Sessions must run in chronological order. "
        f"{rule} You may choose no sessions, scoring 0.\n\nInput\nThe first line contains n (1 <= n <= 10). "
        "The next n lines each contain s e x y (0 <= s < e <= 40 and 1 <= x,y <= 20). "
        f"{domain}\n\nOutput\nPrint the maximum total score."
    )


def schedule_data(v, low, rng, mode):
    n = 10 if mode == 2 else 1 if mode == 1 else rng.randint(2, 7)
    s = 2 * rng.randint(0, 8)
    first = [(s, s + 3, *xy) for xy in draw_xy(rng, 1, 1)]
    second = [(s + 4 if low else s + 3, s + 9, *xy) for xy in draw_xy(rng, 1, 1)]
    extra = []
    for _ in range(max(0, n - 2)):
        a = 2 * rng.randint(0, 16)
        b = a + (rng.choice((1, 3, 5, 7)) if low else rng.randint(1, 7))
        extra.append((a, b, *draw_xy(rng, 1, 1)[0]))
    return lines(n, *(first + second + extra)[:n])


def schedule_solve(text, v, side, independent):
    (n,), *rows = source_rows(text)
    assert n == len(rows) and 1 <= n <= 10
    assert all(0 <= s < e <= 40 and 1 <= x <= 20 and 1 <= y <= 20 for s, e, x, y in rows)

    def weight(r):
        return OPS[v][1](*r[2:])

    if independent:
        answer = 0
        for k in range(1, n + 1):
            for group in combinations(sorted(rows), k):
                if all(r[1] <= s[0] - side for r, s in zip(group, group[1:])):
                    answer = max(answer, sum(weight(r) for r in group))
    else:
        dp = [0]
        rows.sort(key=lambda r: r[1])
        ends = [r[1] for r in rows]
        for i, r in enumerate(rows):
            compatible = bisect_right(ends, r[0] - side, hi=i)
            dp.append(max(dp[i], dp[compatible] + weight(r)))
        answer = dp[n]
    return lines(answer)


def graph_prompt(v, low, side):
    rule = (
        "Each usable road costs exactly 1 per traversal, regardless of the listed length."
        if side == 0
        else "Each usable road costs its listed length per traversal."
    )
    domain = "Every listed length is 1." if low else "Listed lengths can vary."
    return (
        f"A dispatch planner needs a cheapest route through a directed road network. A road is usable exactly when "
        f"{GRAPH_FILTERS[v][0]}. {rule} Parallel roads are allowed. The empty route from a vertex to itself costs zero.\n\n"
        "Input\nThe first line contains n m q f (2 <= n <= 12, 0 <= m <= 30, 1 <= q <= 5, 0 <= f <= 3). "
        "Each of the next m lines contains u v length tag for one road from u to v. Vertices are numbered from 1 through n, "
        f"u and v are different, 1 <= length <= 12 and 0 <= tag <= 3. {domain} "
        "The next q lines each contain two valid vertex numbers s and t.\n\n"
        "Output\nPrint the minimum total cost from s to t for each query, one per line. Print -1 if no route exists."
    )


def graph_data(v, low, rng, mode):
    n = 12 if mode == 2 else rng.randint(4, 10)
    f, tag = rng.choice([(f, t) for f in range(4) for t in range(4) if GRAPH_FILTERS[v][1](t, f)])
    m = 0 if mode == 1 else 30 if mode == 2 else rng.randint(3, 18)
    edges = []
    if m:
        edges = [(1, n, 1 if low else rng.randint(3, 12), tag), (1, 2, 1, tag), (2, n, 1 if low else 2, tag)]
        for _ in range(m - 3):
            i, j = rng.sample(range(1, n + 1), 2)
            if i == 1 and j == n:
                i, j = j, i
            edges.append((i, j, 1 if low else rng.randint(2, 12), rng.randrange(4)))
    queries = [(1, n), (n, 1), (rng.randint(1, n), rng.randint(1, n))]
    return lines((n, len(edges), len(queries), f), *edges, *queries)


def graph_solve(text, v, side, independent):
    (n, m, q, f), *rows = source_rows(text)
    edges, queries = rows[:m], rows[m:]
    assert 2 <= n <= 12 and len(edges) == m <= 30 and len(queries) == q and 1 <= q <= 5 and 0 <= f <= 3
    assert all(
        1 <= a <= n and 1 <= b <= n and a != b and 1 <= c <= 12 and 0 <= t <= 3 for a, b, c, t in edges
    )
    assert all(1 <= a <= n and 1 <= b <= n for a, b in queries)
    usable = [(a, b, c if side else 1) for a, b, c, tag in edges if GRAPH_FILTERS[v][1](tag, f)]
    inf = 10**9
    vals = []
    for s, t in queries:
        distance = [inf] * (n + 1)
        distance[s] = 0
        if independent:
            for _ in range(n - 1):
                for a, b, c in usable:
                    distance[b] = min(distance[b], distance[a] + c)
        else:
            queue = [(0, s)]
            while queue:
                d, a = heappop(queue)
                if d != distance[a]:
                    continue
                for x, b, c in usable:
                    if x == a and d + c < distance[b]:
                        distance[b] = d + c
                        heappush(queue, (d + c, b))
        vals.append(-1 if distance[t] == inf else distance[t])
    return lines(*vals)


def rotation_prompt(v, low, side):
    direction = "right" if side == 0 else "left"
    domain = "For every query d is a multiple of n/2." if low else "Any d in the given range is allowed."
    return (
        f"A conveyor carries a circular row of numbered parcels. For each query, start again from the original row and rotate "
        f"it {direction} by d positions. A parcel that passes an end reappears at the other end. "
        f"Let x be the parcel value now at position i and y the parcel value immediately after it, wrapping from position n to position 1. "
        f"The reported value is {OPS[v][0]}.\n\nInput\nThe first line contains an even n and q (2 <= n <= 18, 1 <= q <= 6). "
        "The second line contains the n original values (1 to 30). The next q lines each contain d and i "
        f"(0 <= d <= 90, 1 <= i <= n), using one-based positions. {domain}\n\n"
        "Output\nPrint one reported value per query."
    )


def rotation_data(v, low, rng, mode):
    n = 18 if mode == 2 else 2 if mode == 1 else 2 * rng.randint(3, 8)
    a = [rng.randint(1, 30) for _ in range(n)]
    d = (n // 2) * rng.randint(1, 90 // (n // 2)) if low else rng.choice((1, 3, 5))
    if mode == 1:
        queries = [(0, 1), (90, n), (1, n)]
    else:
        queries = [(d, 1), (0, n), (2 * n, 1), (d, n), (d, rng.randint(1, n))]
    return lines((n, len(queries)), a, *queries)


def rotation_solve(text, v, side, independent):
    (n, q), a, *rows = source_rows(text)
    assert n == len(a) and 2 <= n <= 18 and n % 2 == 0 and len(rows) == q and 1 <= q <= 6
    assert all(1 <= x <= 30 for x in a) and all(0 <= d <= 90 and 1 <= i <= n for d, i in rows)
    op = OPS[v][1]
    out = []
    for d, i in rows:
        d %= n
        if independent:
            if side == 0:
                row = a[n - d :] + a[: n - d]
            else:
                row = a[d:] + a[:d]
            out.append(op(row[i - 1], row[i % n]))
        else:
            p = (i - 1 + (d if side else -d)) % n
            out.append(op(a[p], a[(p + 1) % n]))
    return lines(*out)


def xor_prompt(v, low, side):
    rule = (
        "take the bitwise XOR of their values"
        if side == 0
        else "add their values as ordinary nonnegative integers"
    )
    domain = (
        "No binary bit position is set in more than one row's value, including rows that will be ignored."
        if low
        else "Different rows may have common set bits."
    )
    return (
        f"A control panel reads a list of tagged integers. Keep row i exactly when {XOR_FILTERS[v][0]}, where i starts at 1. "
        f"To combine the values of the kept rows, {rule}. If none are kept, the result is zero.\n\n"
        f"Input\nThe first line contains n (1 <= n <= 12). The next n lines each contain value and tag (0 <= value < 4096, "
        f"0 <= tag <= 3). {domain}\n\nOutput\nPrint the combined integer in base 10."
    )


def xor_data(v, low, rng, mode):
    n = 12 if mode == 2 else 1 if mode == 1 else rng.randint(3, 11)
    tags = [rng.randrange(4) for _ in range(n)]
    if mode == 0:
        for i in (1, 2):
            tags[i - 1] = rng.choice([t for t in range(4) if XOR_FILTERS[v][1](i, t)])
    values = [0] * n
    if low:
        for bit in range(12):
            if rng.random() < 0.7:
                values[rng.randrange(n)] |= 1 << bit
    else:
        values = [rng.randrange(4096) for _ in range(n)]
        if mode == 0:
            values[0] |= 1
            values[1] |= 1
    return lines(n, *zip(values, tags))


def xor_solve(text, v, side, independent):
    (n,), *rows = source_rows(text)
    assert len(rows) == n and 1 <= n <= 12
    assert all(0 <= value < 4096 and 0 <= tag <= 3 for value, tag in rows)
    terms = [x for i, (x, t) in enumerate(rows, 1) if XOR_FILTERS[v][1](i, t)]
    if independent:
        bits = [sum((x >> bit) & 1 for x in terms) for bit in range(12)]
        count = sum((1 << bit) * (ones if side else ones % 2) for bit, ones in enumerate(bits))
    else:
        count = sum(terms) if side else reduce(xor, terms, 0)
    return lines(count)


def prime(m):
    return all(m % d for d in range(2, isqrt(m) + 1))


def modular_prompt(v, low, side):
    rule = (
        "A query is rejected if m is not prime. For a prime m, a valid inverse is still required."
        if side == 0
        else "A query may use any allowed m. A valid inverse is always required."
    )
    domain = "All listed m are prime." if low else "Both prime and composite m are permitted."
    return (
        f"A controller converts each pair of signed settings x and y into a single integer a = {OPS[v][0]}. "
        f"It needs the modular inverse of a for the listed cycle length m. A valid inverse is an integer t with "
        f"0 <= t < m and (a * t) modulo m equal to 1. The modulo operation takes the nonnegative remainder. "
        f"{rule}\n\nInput\nThe first line contains q (1 <= q <= 10). The next q lines contain x y m "
        f"(-20 <= x,y <= 20 and 2 <= m <= 61). {domain}\n\n"
        "Output\nFor each query print its valid inverse, or -1 if the query is rejected or no valid inverse exists."
    )


def modular_data(v, low, rng, mode):
    n = 10 if mode == 2 else 1 if mode == 1 else rng.randint(3, 9)
    moduli = [m for m in range(2, 62) if not low or prime(m)]
    vals = [(*r, rng.choice(moduli)) for r in draw_xy(rng, n, -20)]
    x, y, _ = vals[0]
    if mode == 1:
        vals[0] = (x, y, 2)
    elif mode == 0 and not low:
        vals[0] = (x, y, rng.choice([4, 9, 15, 21, 25, 35, 49]))
    if mode == 2:
        vals[-1] = (0, 0, 61)
    return lines(n, *vals)


def modular_solve(text, v, side, independent):
    (q,), *rows = source_rows(text)
    assert len(rows) == q and 1 <= q <= 10
    assert all(-20 <= x <= 20 and -20 <= y <= 20 and 2 <= m <= 61 for x, y, m in rows)
    out = []
    for x, y, m in rows:
        a = OPS[v][1](x, y)
        if independent:
            composite = any(m % d == 0 for d in range(2, m))
            out.append(-1 if side == 0 and composite else next((t for t in range(m) if a * t % m == 1), -1))
        else:
            if side == 0 and not prime(m):
                out.append(-1)
            else:
                # Extended Euclidean algorithm for the coefficient of a modulo m.
                r, s = a % m, m
                u, w = 1, 0
                while s:
                    k = r // s
                    r, s = s, r - k * s
                    u, w = w, u - k * w
                out.append(u % m if r == 1 else -1)
    return lines(*out)


PROOFS = {
    "prefix": (
        "On the shared witness, at least one quota is attained exactly at its first qualifying prefix. Requiring a greater total forces a later prefix or -1.",
        "For every legal input, every batch contribution is even, since the selected operation preserves evenness on even inputs. Every prefix total is even and every query quota is odd. Equality is impossible, so the predicates coincide at every prefix.",
    ),
    "rectangles": (
        "On the shared witness at least one tag-eligible pair touches at an edge or corner but has zero intersection area. Including contacts increases the count; it cannot remove any positive-area pair.",
        "In each dimension a maximum of lower endpoints is even and a minimum of upper endpoints is odd. Their coordinates cannot be equal. The condition for nonempty intersection and for strictly positive overlap therefore coincide in both dimensions, for every eligible pair.",
    ),
    "pattern": (
        "On the shared witness an exact occurrence skipped by the disjoint scan is counted by the scan of all occurrences. All contribution formulas are strictly positive, so the totals differ.",
        "If two copies overlapped then the first character of the later copy would occur strictly inside the earlier copy. The pattern excludes that character at all internal positions. Thus all exact occurrences are disjoint on every legal tape and both scans accept the same occurrences.",
    ),
    "schedule": (
        "The shared witness has an optimal schedule under the touching-allowed rule whose score cannot be attained with strict gaps. The independent optimum checks enumerate compatible subsets and optimize by end time.",
        "Each start is even and each end odd, so no following start can equal a preceding end. Both specifications identify exactly the same compatible subsets for every legal input. Session scores are identical and thus have the same maximum.",
    ),
    "graph": (
        "The shared network and queries give at least one different minimum when uniform traversal cost is replaced with listed length. Both sides use the same directed roads and tag predicate.",
        "Every usable road costs 1 under both rules, including all roads on every eligible route. The possible routes, their scores, and the unreachable outputs agree on the entire legal domain.",
    ),
    "rotation": (
        "The same rotation distance is interpreted in opposite directions, giving different reported values for at least one shared query.",
        "Writing d = k*n/2 yields 2*d congruent to zero modulo n. Therefore d and -d are the same offset modulo n. Every parcel, including both probed positions, is identical after either rotation for every legal query.",
    ),
    "xor": (
        "At least two kept values share the lowest set bit on the witness. Ordinary sum weights each bit by its multiplicity while XOR uses the parity, so the sum exceeds the XOR.",
        "Every bit has multiplicity at most one across all legal rows and hence across any retained subset. The multiplicity equals its parity in each bit position, so ordinary sum and XOR agree for every allowed input.",
    ),
    "modular": (
        "On the shared witness at least one derived integer has an inverse at a composite modulus. The prime-only rule outputs -1 for that query while the general rule must report the unique inverse.",
        "All legal moduli are prime, so the prime-only rejection never applies. Both sides impose the same inverse congruence and range, and both give -1 if it has no solution.",
    ),
}


def validate_low(template, input_text):
    if template == "pattern":
        pattern = input_text.strip().splitlines()[2]
        assert pattern.count(pattern[0]) == 1
        return
    rows = source_rows(input_text)
    if template == "prefix":
        n, q = rows[0]
        assert all(x % 2 == 0 and y % 2 == 0 for x, y in rows[1 : 1 + n]) and all(
            k % 2 == 1 for (k,) in rows[1 + n :]
        )
    elif template == "rectangles":
        assert all(x % 2 == y % 2 == 0 and u % 2 == v % 2 == 1 for x, y, u, v, t in rows[1:])
    elif template == "schedule":
        assert all(s % 2 == 0 and e % 2 == 1 for s, e, x, y in rows[1:])
    elif template == "graph":
        _, m, _, _ = rows[0]
        assert all(length == 1 for u, v, length, tag in rows[1 : 1 + m])
    elif template == "rotation":
        n, _ = rows[0]
        assert all(d % (n // 2) == 0 for d, i in rows[2:])
    elif template == "xor":
        vals = [v for v, t in rows[1:]]
        assert all(a & b == 0 for a, b in combinations(vals, 2))
    elif template == "modular":
        assert all(prime(m) for x, y, m in rows[1:])


BUILDERS = {
    "prefix": (prefix_prompt, prefix_data, prefix_solve),
    "rectangles": (rectangles_prompt, rectangles_data, rectangles_solve),
    "pattern": (pattern_prompt, pattern_data, pattern_solve),
    "schedule": (schedule_prompt, schedule_data, schedule_solve),
    "graph": (graph_prompt, graph_data, graph_solve),
    "rotation": (rotation_prompt, rotation_data, rotation_solve),
    "xor": (xor_prompt, xor_data, xor_solve),
    "modular": (modular_prompt, modular_data, modular_solve),
}


def build():
    items = []
    used = set()
    for template, (source_key, skill, titles) in SPECS.items():
        source_id = "xcoder:" + source_key
        prompt, data, solve = BUILDERS[template]
        for v, title in enumerate(titles):
            block = f"xcoder-derived-{template}-{v + 1:02}"
            high_shapes = {}
            for level in ("high", "low"):
                low = level == "low"
                suites = []
                for split in ("training", "hidden"):
                    seed = int.from_bytes(sha256(f"{block}/{level}/{split}".encode()).digest()[:8], "big")
                    rng = random.Random(seed)
                    suite = []
                    for i in range(TESTS_PER_SPLIT):
                        mode = i if i < 3 else 0 if i in (3, 4) else 3
                        must_switch = not low and i in (0, 3, 4)
                        for _ in range(1500):
                            text = data(v, low, rng, mode)
                            key = tuple(text.split())
                            shape = profile(template, text)
                            if key in used or (low and shape != high_shapes[split, i]):
                                continue
                            if low:
                                validate_low(template, text)
                            outputs = [solve(text, v, s, False) for s in (0, 1)]
                            for s in (0, 1):
                                assert outputs[s] == solve(text, v, s, True), (block, level, split, s, text)
                            if low:
                                assert outputs[0] == outputs[1], (block, split, text)
                            if must_switch and outputs[0] == outputs[1]:
                                continue
                            used.add(key)
                            if not low:
                                high_shapes[split, i] = shape
                            suite.append((text, outputs))
                            break
                        else:
                            raise RuntimeError(
                                f"No unused fixture for {block}, {level}, {split}, position {i}"
                            )
                    suites.append(suite)
                train, hidden = suites
                witness, decisions = train[0]
                assert (decisions[0] == decisions[1]) == low
                for side in (0, 1):
                    items.append(
                        {
                            "id": f"{block}-{level}-{side}",
                            "block": block,
                            "template": template,
                            "source_id": source_id,
                            "skill": skill,
                            "level": level,
                            "side": side,
                            "prompt": title + "\n\n" + CONTEXTS[template][v] + "\n\n" + prompt(v, low, side),
                            "answer": "",
                            "tests": [{"input": x, "output": y[side]} for x, y in train],
                            "hidden_tests": [{"input": x, "output": y[side]} for x, y in hidden],
                            "decision": decisions[side].rstrip("\n"),
                            "witness": witness,
                            "proof": PROOFS[template][low],
                        }
                    )
    assert len({row["id"] for row in items}) == len({row["prompt"] for row in items}) == 256
    assert Counter(item["template"] for item in items) == {key: 32 for key in SPECS}
    return items
