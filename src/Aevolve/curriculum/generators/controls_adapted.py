"""Build Low companions to the frozen learnable Public High pairs on CPU."""

from random import Random

from . import compact_adapted as high

SEED = "p0-coding-difficulty-public-low-20261224-v1"
PRIMES = (2, 3, 5, 7, 11, 13, 17)


require = high.require


CONSTRAINTS = {
    "rectangles": (
        "Each lower-left coordinate is even and each upper-right coordinate is odd.",
        "In each dimension, the larger lower endpoint is even and the smaller upper endpoint is odd. "
        "They cannot be equal. Therefore any common point implies positive overlap in both dimensions. "
        "The qualifying pairs and every requested report agree.",
    ),
    "pattern": (
        "The first letter of the motif occurs exactly once in the motif.",
        "If two exact occurrences overlapped, the first letter of the later occurrence would be at "
        "an internal position in the earlier copy. The motif excludes that letter internally. "
        "All occurrences are disjoint; both scans accept the same starts on every tape.",
    ),
    "schedule": (
        "Every start time is even and every end time is odd.",
        "A previous end is odd and the next start is even. Equality is impossible, so strict and "
        "weak sequencing admit exactly the same subsets, with identical scores and feasibility.",
    ),
    "graph": (
        "Every listed length is 1.",
        "Every traversable link has cost 1 under both rules; hence each route, including a route with "
        "zero links, has the same cost. Reachability, all minima and all budget counts agree.",
    ),
    "xor": (
        "In each reported group, each binary bit is set in at most one value.",
        "In every reported group, each bit has multiplicity zero or one. Summation has no carries and "
        "its bit multiplicities equal the XOR parities. Both rules also return zero for empty groups.",
    ),
    "modular": (
        "Each dial size m belongs to the set {2, 3, 5, 7, 11, 13, 17}.",
        "All legal dial sizes are prime. Thus the prime-only rule excludes no otherwise eligible round. "
        "The walk and its press limit are the same, so both sides accept the same rounds at the same counts.",
    ),
}


def low_prompt(prompt, family):
    before, output = prompt.rsplit("\n\nOutput\n", 1)
    constraint, _ = CONSTRAINTS[family.key]
    return f"{before} {constraint}\n\nOutput\n{output}"


def shape(family, data, text):
    if family.key == "pattern":
        motif, tapes = data
        return (len(motif), *(len(tape) for tape in tapes))
    if family.key == "graph":
        n, links, query = data
        return (n, len(links), len(query))
    if family.key == "schedule":
        jobs, count = data
        return (len(jobs), count)
    if family.key == "xor":
        n = int(text.split()[0])
        return (n, *map(len, data))
    if family.key == "rectangles":
        return (len(data[0]),)
    return (len(data),)


def rectangle_input(rng, profile, j, target):
    rects, _ = target
    common = (rng.randrange(-14, 14, 2), rng.randrange(-14, 14, 2))
    rows = []
    for _ in rects:
        left, bottom = common if j % 4 == 0 else (rng.randrange(-16, 16, 2), rng.randrange(-16, 16, 2))
        right = rng.randrange(left + 1, 16, 2)
        top = rng.randrange(bottom + 1, 16, 2)
        rows.append(
            (left, bottom, right - left, top - bottom) if profile >= 4 else (left, bottom, right, top)
        )
    head = (len(rows), rng.randint(1, len(rows))) if profile % 4 == 2 else (len(rows),)
    return high.emit(head, *rows)


def tape_input(rng, profile, j, target):
    old_motif, old_tapes = target
    first = rng.choice("abcd")
    others = "abcd".replace(first, "")
    motif = first + "".join(rng.choices(others, k=len(old_motif) - 1))
    tapes = []
    for previous in old_tapes:
        size = len(previous)
        tape = list(rng.choices(others if j % 5 == 4 else "abcd", k=size))
        if j % 5 != 4 and size >= len(motif):
            possible = range(size - len(motif) + 1)
            starts = sorted(rng.sample(possible, rng.randint(1, min(3, len(possible)))))
            end = 0
            for start in starts:
                if start >= end:
                    end = start + len(motif)
                    tape[start:end] = motif
        tapes.append("".join(tape))
    return high.emit((len(tapes),), motif, *tapes) if profile >= 4 else high.emit(motif, *tapes)


def schedule_input(rng, profile, j, target):
    old_jobs, count = target
    n = len(old_jobs)
    head = (n, count) if profile % 4 == 3 else (n,)
    starts = rng.sample(range(0, 32, 2), n)
    rows = []
    for slot in range(n):
        start = starts[slot] if j % 3 == 0 else rng.randrange(0, 32, 2)
        end = start + 1 if j % 3 == 0 else rng.randrange(start + 1, 32, 2)
        row = (start, end - start if profile >= 4 else end)
        rows.append((*row, rng.randint(1, 9)) if profile % 4 in (1, 3) else row)
    return high.emit(head, *rows)


def graph_input(rng, profile, prefer_link, target, fallback):
    n, links, _ = target
    m = len(links)
    directed = profile < 4
    if fallback:
        vertex_delta, edge_delta = fallback
        n = min(7, n + vertex_delta)
        capacity = n * (n - 1) // (1 if directed else 2)
        m = min(capacity, 14, m + edge_delta)
    possible = [(a, b) for a in range(1, n + 1) for b in range(1, n + 1) if (a != b if directed else a < b)]
    pairs = rng.sample(possible, m)
    if not directed:
        pairs = [(a, b) if rng.randrange(2) else (b, a) for a, b in pairs]
    source = rng.randint(1, n)
    dest = rng.randint(1, n)
    if pairs and prefer_link:
        source, dest = rng.choice(pairs)
    queries = ((source, dest), (source, dest, rng.randint(1, n)), (source,), (source, rng.randint(0, 20)))
    return high.emit((n, m), *[(a, b, 1) for a, b in pairs], queries[profile % 4])


def bit_input(rng, profile, j, original, groups):
    head, *_ = high.numbers(original)
    n = head[0]
    selected = list(range(n))
    if profile == 1:
        count = len(groups[0])
        left = rng.randint(1, n + 1 - count)
        head = (n, left, left + count - 1)
        selected = selected[left - 1 : left - 1 + count]
    elif profile in (2, 7):
        tag = rng.randrange(2) if profile == 2 else 0
        head = (n, tag) if profile == 2 else (n,)
        selected = sorted(rng.sample(selected, len(groups[0])))
    elif profile == 4:
        selected = [pos for pos in selected if (pos + 1) % 2 == head[1]]
    elif profile == 5:
        selected = selected[: head[1]]

    if profile == 3:
        slots = [selected, list(range(n, 2 * n))]
    elif profile in (5, 7):
        occupied = set(selected)
        slots = [selected, [pos for pos in range(n) if pos not in occupied]]
    elif profile == 6:
        slots = [[2 * k, 2 * k + 1] for k in range(n)]
    else:
        slots = [selected]
    values = [rng.randrange(32) for _ in range(n * (2 if profile in (3, 6) else 1))]
    for group in slots:
        for pos in group:
            values[pos] = 0
        if group:
            for bit in rng.sample(range(5), rng.randint(1 if j % 5 == 0 else 0, 5)):
                values[rng.choice(group)] |= 1 << bit
    if profile in (2, 7):
        chosen = set(selected)
        return high.emit(head, *[(value, tag if k in chosen else 1 - tag) for k, value in enumerate(values)])
    if profile == 3:
        return high.emit(head, values[:n], values[n:])
    if profile == 6:
        return high.emit(head, *[values[k : k + 2] for k in range(0, 2 * n, 2)])
    return high.emit(head, values)


def dial_input(rng, profile, j, target):
    rows = []
    for k in range(len(target)):
        size = rng.choice(PRIMES)
        options = range(-17, 18)
        if j % 5 == 0 and k < 2:
            options = [step for step in options if (step % size == 0) == (k == 0)]
        step = rng.choice(options)
        if profile >= 4:
            offset = rng.randint(0, 17 - abs(step))
            rows.append((size, offset + max(step, 0), offset + max(-step, 0)))
        else:
            rows.append((size, step))
    rng.shuffle(rows)
    return high.emit((len(rows),), *rows)


MAKERS = {
    "rectangles": rectangle_input,
    "pattern": tape_input,
    "schedule": schedule_input,
    "modular": dial_input,
}


def make_candidate(family, rng, profile, j, original, raw, fallback, attempt):
    if family.key == "graph":
        return graph_input(rng, profile, j % 4 == 0 and attempt < 80, raw, fallback)
    if family.key == "xor":
        return bit_input(rng, profile, j, original, raw)
    return MAKERS[family.key](rng, profile, j, raw)


def legal_low(family, data):
    if family.key == "rectangles":
        return all(left % 2 == b % 2 == 0 and r % 2 == t % 2 == 1 for left, b, r, t in data[0])
    if family.key == "pattern":
        motif, _ = data
        return motif.count(motif[0]) == 1
    if family.key == "schedule":
        return all(start % 2 == 0 and end % 2 == 1 for start, end, _ in data[0])
    if family.key == "graph":
        return all(length == 1 for _, _, length in data[1])
    if family.key == "xor":
        return all(sum((value >> bit) & 1 for value in group) <= 1 for group in data for bit in range(5))
    if family.key == "modular":
        return all(size in PRIMES for size, _ in data)
    raise ValueError(f"No Low specification for {family.key}")


def normalized_case(family, profile, case, data):
    if family.key == "graph":
        n, links, query = data
        edges = links if profile < 4 else [(min(a, b), max(a, b), w) for a, b, w in links]
        return repr((n, sorted(edges), query))
    if family.key == "rectangles" and profile % 4 != 1:
        rects, q = data
        if profile % 4 == 2:
            return repr((rects[q], sorted(rect for j, rect in enumerate(rects) if j != q)))
        return repr(sorted(rects))
    if family.key == "xor":
        return high.tokens(case)
    return high.semantic_key(family, data)


def case_output(family, profile, data):
    require(legal_low(family, data), f"Low-domain violation: {family.key}/{profile + 1}")
    primary = [family.solve(data, side, profile) for side in range(2)]
    reference = [family.verify(data, side, profile) for side in range(2)]
    require(primary == reference, f"CPU algorithms disagree: {primary}, {reference}")
    require(primary[0] == primary[1], f"Low rules disagree: {primary}")
    return primary[0] + "\n"


def choose_case(family, profile, split, index, original, used_inputs, used_variants, reject_result):
    raw = family.decode(original, profile)
    target = shape(family, raw, original)
    rng = Random(f"{SEED}/{family.key}/{profile}/{split}/{index}")
    # Tiny unit graphs can exhaust distinct inputs because the High pool had
    # the same graph layouts. Try to keep the vertex count before increasing it.
    graph_fallbacks = (None, (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1))
    for fallback in graph_fallbacks if family.key == "graph" else (None,):
        for attempt in range(240):
            case = make_candidate(family, rng, profile, index, original, raw, fallback, attempt)
            token_key = high.tokens(case)
            if token_key in used_inputs:
                continue
            data = family.decode(case, profile)
            variant = normalized_case(family, profile, case, data)
            if variant in used_variants:
                continue
            case_shape = shape(family, data, case)
            require(fallback or case_shape == target, f"Shape mismatch: {family.key}/{profile + 1}")
            result = case_output(family, profile, data)
            if result == reject_result:
                continue
            used_inputs.add(token_key)
            used_variants.add(variant)
            return dict(input=case, output=result), (target, case_shape)
    raise ValueError(f"No distinct Low case for {family.key}/{profile + 1}/{split}/{index}")


def distinct_inputs(rows):
    return {high.tokens(case["input"]) for row in rows for split in high.SPLITS for case in row[split]}


def build(high_rows, archive, other_rows):
    existing = [*high_rows, *archive, *other_rows]
    used_inputs = distinct_inputs(existing)
    used_prompts = {high.skeleton(row["prompt"]) for row in existing}
    by_id = {row["id"]: row for row in high_rows}
    rows = []
    for family in high.FAMILIES:
        for profile in range(len(family.titles)):
            block = f"lp_{family.key}_{profile + 1:02}"
            pair = [by_id[f"{block}-high-{side}"] for side in range(2)]
            used_variants = {
                normalized_case(family, profile, case["input"], family.decode(case["input"], profile))
                for split in high.SPLITS
                for case in pair[0][split]
            }
            fixtures = {}
            for split in high.SPLITS:
                suite = []
                for index, (first, second) in enumerate(zip(pair[0][split], pair[1][split], strict=True)):
                    require(
                        first["input"] == second["input"], f"Mismatched High pair inputs: {block}/{split}"
                    )
                    distinct = {case["output"] for case in suite}
                    reject_result = distinct.pop() if len(distinct) == 1 and index == high.COUNT - 1 else None
                    case, _ = choose_case(
                        family,
                        profile,
                        split,
                        index,
                        first["input"],
                        used_inputs,
                        used_variants,
                        reject_result,
                    )
                    suite.append(case)
                fixtures[split] = suite
            witness = fixtures["tests"][0]
            for side, original in enumerate(pair):
                prompt = low_prompt(original["prompt"], family)
                fingerprint = high.skeleton(prompt)
                require(fingerprint not in used_prompts, f"Repeated prompt: {block}/{side}")
                used_prompts.add(fingerprint)
                rows.append(
                    original
                    | dict(
                        id=f"{block}-low-{side}",
                        level="low",
                        prompt=prompt,
                        **fixtures,
                        witness=witness["input"],
                        decision=witness["output"].rstrip("\n"),
                        proof=CONSTRAINTS[family.key][1],
                    )
                )
    require(len(rows) == len(by_id) == 96, "Invalid row count")
    return rows
