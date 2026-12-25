"""Generate and independently verify the internal MATH High/Low quartet pool."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, isqrt, lcm

CONDITION = "<CONDITION>"


@dataclass(frozen=True)
class Draft:
    parameter: int
    answer: int
    decision: bool
    proof: str


def checked(parameter, first, second, label, proof_a, proof_b):
    """Each solver must independently return the integer and the target fact."""
    assert first == second and type(first[0]) is int and type(first[1]) is bool
    return Draft(
        parameter, *first, f"Decision {int(first[1])} records whether {label}.\n\n{proof_a}\n\n{proof_b}"
    )


def quadratic_integer_roots(b, c):
    delta = b * b - 4 * c
    d = isqrt(delta)
    assert d * d == delta and (-b - d) % 2 == (-b + d) % 2 == 0
    return sorted({(-b - d) // 2, (-b + d) // 2})


def indefinite(noun):
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def radical_context(i):
    devices = (
        "audio meter",
        "gate actuator",
        "spring gauge",
        "depth recorder",
        "beam sensor",
        "motion dial",
        "pressure cell",
        "field probe",
        "scanner",
        "flow monitor",
        "load transducer",
        "calibration board",
    )
    r = -17 + 3 * i
    s = r + 8 + (3 * i) % 5
    prompt = (
        f"{indefinite(devices[i]).capitalize()} operates at a real setting x and uses reference offset c = {CONDITION}. "
        f"Its displayed reading is the principal square root of (x - c)^2 - (x - ({r}))(x - ({s})), "
        "when this square root is defined. The device passes calibration exactly when the displayed reading "
        "equals the signed value x - c. What is the sum of the displayed readings at all passing settings?"
    )
    drafts = []
    for c in range(r - 4, r + 5):
        accepted = [x for x in (r, s) if x >= c]
        primary = sum(x - c for x in accepted), r in accepted
        linear, intercept = r + s - 2 * c, c * c - r * s
        candidates = quadratic_integer_roots(-2 * c - linear, c * c - intercept)
        readings = {}
        for x in candidates:
            radicand = linear * x + intercept
            if radicand >= 0 and isqrt(radicand) ** 2 == radicand and isqrt(radicand) == x - c:
                readings[x] = isqrt(radicand)
        second = sum(readings.values()), r in readings
        drafts.append(
            checked(
                c,
                primary,
                second,
                f"setting x = {r} passes the principal-root check",
                f"Squaring cancels (x-c)^2 and leaves (x-({r}))(x-({s}))=0. A principal root is nonnegative, so "
                f"only roots at least {c} survive: {accepted}. Their x-c readings sum to {primary[0]}.",
                f"Expand the radicand to {linear}x+({intercept}). The quadratic formula after squaring yields "
                f"{candidates}. Directly evaluating the original principal root and signed reading gives "
                f"the passing (setting,reading) pairs {list(readings.items())}, with total {second[0]}.",
            )
        )
    return prompt, drafts


def rational_context(i):
    contexts = (
        "satellite dish",
        "robot gripper",
        "projector",
        "water gate",
        "thermostat",
        "light rail sensor",
        "weather vane",
        "sonar unit",
        "caliper",
        "aperture",
        "oscillator",
        "drone gimbal",
    )
    r = -23 + 3 * i
    s = r + 7 + i % 5
    prompt = (
        f"{indefinite(contexts[i]).capitalize()} is adjusted using a real setting x. Its error reading is "
        f"((x - ({r}))(x - ({s})))/(x - h), where the excluded setting is h = {CONDITION}. "
        "A setting is usable if the displayed expression is defined and its value is zero. "
        "For each distinct usable setting, compute the squared distance (x - h)^2. What is the sum of those squared distances?"
    )
    drafts = []
    for h in range(r - 4, r + 5):
        usable = [x for x in (r, s) if x != h]
        primary = sum((x - h) ** 2 for x in usable), r in usable
        b, c = -(r + s), r * s
        roots = quadratic_integer_roots(b, c)
        scores = {x: (x - h) ** 2 for x in roots if x != h and Fraction(x * x + b * x + c, x - h) == 0}
        secondary = sum(scores.values()), r in scores
        drafts.append(
            checked(
                h,
                primary,
                secondary,
                f"the candidate x = {r} remains usable",
                f"The numerator factors give roots {r} and {s}. The denominator forbids x = {h}; "
                f"the surviving roots are {usable}. Summing their squared distances from {h} yields {primary[0]}.",
                f"Use the discriminant of x^2+({b})x+({c}) to obtain candidates {roots}. Direct substitution into "
                f"the original fraction verifies the (setting,squared distance) entries {list(scores.items())}, "
                f"giving {secondary[0]}.",
            )
        )
    return prompt, drafts


def interval_context(i):
    contexts = (
        "oven",
        "incubator",
        "greenhouse pump",
        "laser stage",
        "sprayer",
        "charging bench",
        "conveyor",
        "resonance tuner",
        "camera mount",
        "cooling loop",
        "water sampler",
        "wind tunnel",
    )
    v, a, b = -10 + 2 * i, 1 + i % 5, 8 + 3 * i
    u = v + 5 + i % 4
    prompt = (
        f"{indefinite(contexts[i]).capitalize()} records R(x) = {a}(x - ({v}))^2 + {b} at real setting x. "
        f"The allowed settings are the closed interval [L, {u}], where L = {CONDITION}. "
        "What is the largest possible reading minus the smallest possible reading on this interval?"
    )
    drafts = []
    for low in range(v - 10, v + 5):
        closest = max(low, v)
        far = max(abs(low - v), u - v)
        primary = a * (far**2 - (closest - v) ** 2), low <= v <= u
        linear, const = -2 * a * v, a * v * v + b
        stationary = -Fraction(linear, 2 * a)
        points = [low, u] + ([int(stationary)] if low <= stationary <= u else [])
        vals = [a * x * x + linear * x + const for x in points]
        secondary = max(vals) - min(vals), int(stationary) in points and low <= stationary <= u
        drafts.append(
            checked(
                low,
                primary,
                secondary,
                f"the vertex x = {v} is an allowed minimizer",
                f"R grows with distance from x={v}. The smallest distance is {closest - v} and the largest is "
                f"{far}, so the range has width {primary[0]} after squaring and scaling.",
                f"The expanded derivative is {2 * a}x+({linear}); its sole zero is x={stationary}. "
                f"Checking endpoints and any allowed stationary point gives readings {vals} at {points}; "
                f"the largest minus smallest is {secondary[0]}.",
            )
        )
    return prompt, drafts


def orientation_context(i):
    contexts = (
        "trail survey",
        "harbor chart",
        "field survey",
        "canal plan",
        "rail survey",
        "park map",
        "campus map",
        "quarry survey",
        "runway map",
        "river chart",
        "survey of an orchard",
        "robotics map",
    )
    marker, slope, span = 6 + 2 * i, 1 + (3 * i) % 5, 2 + i % 4
    lo, hi = marker - 5, marker + 4 + i % 3
    prompt = (
        f"For {indefinite(contexts[i])}, a directed reference segment goes from O = (0, 0) to B = "
        f"({span}, {span * slope}). The markers are P_t = (t, H) for each integer t from {lo} through {hi}, "
        f"where H = {CONDITION}. The order O, B, P_t passes the survey's orientation check exactly when it is "
        "strictly counterclockwise. Collinear points do not pass. What is the sum of t over all passing markers?"
    )
    drafts = []
    for height in (slope * j for j in range(marker - 3, marker + 5)):
        passed = [t for t in range(lo, hi + 1) if span * height - span * slope * t > 0]
        primary = sum(passed), marker in passed
        last = min(hi, (height - 1) // slope)
        total = (last - lo + 1) * (lo + last) // 2 if last >= lo else 0
        secondary = total, lo <= marker <= last
        drafts.append(
            checked(
                height,
                primary,
                secondary,
                f"marker t = {marker} is strictly counterclockwise",
                f"The oriented area numerator for each t is {span}*{height} - {span * slope}t. "
                f"The positive cases are {passed}, giving sum {primary[0]}.",
                f"B lies to the right of O on y={slope}x. The passing markers are strictly above that line. "
                f"The resulting integer upper cutoff is {last}, and the arithmetic progression sums to {secondary[0]}.",
            )
        )
    return prompt, drafts


def union_context(i):
    contexts = (
        "parcel labels",
        "seat numbers",
        "bench labels",
        "shelf numbers",
        "ticket numbers",
        "locker numbers",
        "catalog entries",
        "job numbers",
        "gate numbers",
        "work-order labels",
        "sample IDs",
        "record numbers",
    )
    n, fixed = 46 + 5 * i + (i * i) % 9, (4, 5, 6, 7, 8, 9, 10, 11, 5, 6, 7, 9)[i]
    prompt = (
        f"A clerk processes {contexts[i]} numbered 1 through {n}, inclusive. The clerk marks a label if its "
        f"number is divisible by at least one of {fixed} and d, where d = {CONDITION}. "
        "Labels satisfying both conditions receive only one mark. How many labels are marked?"
    )
    drafts = []
    for d in range(3, 31):
        if d == fixed:
            continue
        step = lcm(fixed, d)
        common = n // step
        first = n // fixed + n // d - common, common != 0
        accepted = [t for t in range(1, n + 1) if t % fixed == 0 or t % d == 0]
        double = [t for t in accepted if t % fixed == 0 and t % d == 0]
        second = len(accepted), bool(double)
        drafts.append(
            checked(
                d,
                first,
                second,
                "the two divisibility rules overlap in the numbered range",
                f"The two counts are {n // fixed} and {n // d}. Common labels are multiples of lcm({fixed},{d}) "
                f"= {step}, so there are {common} duplicates and {first[0]} distinct marks.",
                f"Scanning the integers 1 through {n} with the two divisibility tests marks {second[0]} labels "
                f"and finds these double hits: {double}.",
            )
        )
    return prompt, drafts


def sample_context(i):
    contexts = (
        "quality-control sample",
        "library display",
        "photo exhibit",
        "parcel check",
        "coin display",
        "token sample",
        "archive check",
        "museum display",
        "seed-bank sample",
        "ticket audit",
        "stationery bundle",
        "parts inspection",
    )
    red, blue = 4 + (3 * i) % 7, 6 + i % 6
    prompt = (
        f"For {indefinite(contexts[i])}, a technician can use {red} individually labeled red items and {blue} individually labeled "
        f"blue items. A group of exactly k = {CONDITION} items is selected without replacement, and at most three "
        "selected items may be red. How many different selections are possible, counting a group only once "
        "regardless of the order of selection?"
    )
    drafts = []
    for total in range(blue - 3, blue + 4):
        choices = [(v, comb(red, v) * comb(blue, total - v)) for v in range(4) if 0 <= total - v <= blue]
        first = sum(count for _, count in choices), total <= blue
        states = {(0, 0): 1}
        for item_is_red in [1] * red + [0] * blue:
            next_states = states.copy()
            for (n, r), ways in states.items():
                if n < total and r + item_is_red <= 3:
                    key = (n + 1, r + item_is_red)
                    next_states[key] = next_states.get(key, 0) + ways
            states = next_states
        counts = [states.get((total, r), 0) for r in range(4)]
        second = sum(counts), bool(counts[0])
        drafts.append(
            checked(
                total,
                first,
                second,
                "an all-blue group is feasible",
                f"Choose red and blue items separately and sum over the disjoint red counts. "
                f"The nonempty (red count, number of selections) entries are {choices}, totaling {first[0]}.",
                f"Insert each labeled item once into a subset-count recurrence, carrying states (selected,red). "
                f"Each old state can skip the item or include it if the red limit permits. At size {total} the "
                f"counts by red count 0,1,2,3 are {counts}, totaling {second[0]}.",
            )
        )
    return prompt, drafts


def dice_context(i):
    contexts = (
        "board game",
        "classroom experiment",
        "tabletop tournament",
        "probability demonstration",
        "randomized game",
        "math fair booth",
        "scoring drill",
        "dice challenge",
        "arcade trial",
        "club contest",
        "lesson on chance",
        "practice match",
    )
    m, n = 4 + i % 6, 5 + (3 * i) % 7
    maximum = min(m, n)
    prompt = (
        f"In {indefinite(contexts[i])}, two distinguishable fair dice are rolled independently. The first has faces "
        f"numbered 1 through {m}, and the second has faces numbered 1 through {n}. The record is kept only "
        f"when the sum is at most L, with L = {CONDITION}. Given that the record was kept, write the probability "
        "that the dice show equal numbers as A/B in lowest terms with B positive. Find A + B."
    )
    drafts = []
    for limit in range(3, m + n + 1):
        denominator = sum(max(0, min(n, limit - x)) for x in range(1, m + 1))
        favorable = min(maximum, limit // 2)
        if not 0 < favorable < denominator:
            continue
        prob = Fraction(favorable, denominator)
        first = prob.numerator + prob.denominator, favorable == maximum
        allowed = [(x, y) for x in range(1, m + 1) for y in range(1, n + 1) if x + y <= limit]
        ties = [(x, y) for x, y in allowed if x == y]
        enum = Fraction(len(ties), len(allowed))
        second = enum.numerator + enum.denominator, (maximum, maximum) in ties
        drafts.append(
            checked(
                limit,
                first,
                second,
                f"the largest possible tie ({maximum},{maximum}) is retained",
                f"For a first-die value x, there are max(0,min({n},{limit}-x)) retained second faces, "
                f"giving {denominator} ordered outcomes. A tie v has 2v <= {limit}, giving {favorable} ties "
                f"and reduced probability {prob}.",
                f"Enumerating ordered pairs of faces retains {len(allowed)} records. The equal records are "
                f"{ties}; their fraction reduces to {enum} and gives {second[0]}.",
            )
        )
    return prompt, drafts


def piecewise_context(i):
    contexts = (
        "mixing console",
        "automatic feeder",
        "numeric controller",
        "display processor",
        "test instrument",
        "signal converter",
        "route planner's scoring module",
        "temperature readout",
        "motor governor",
        "calibration tool",
        "audio processor",
        "valve controller",
    )
    a, b = 2 + i % 4, 3 + i // 2
    c, d = a + 2 + (i % 2), -2 + i % 5
    u, v = 1 + i % 5, 3 + i % 5 + i // 4
    p, q = a * u + b, a * v + b
    reference, middle = (u, p) if i % 2 == 0 else (v, q)
    prompt = (
        f"{indefinite(contexts[i]).capitalize()} applies the same rule on each pass. For an input x it returns {a}x + ({b}) if x < T, "
        f"and {c}x + ({d}) if x is at least T, where T = {CONDITION}. "
        f"The separate starting inputs {u} and {v} each go through two passes, feeding the first-pass "
        "output into the second pass. What is the sum of the two final outputs?"
    )
    drafts = []
    for threshold in (p, p + 1, q, q + 1):
        assert v < threshold and p + 1 < q
        second_low = [w for w in (p, q) if w < threshold]
        second_high = [w for w in (p, q) if w >= threshold]
        first = (
            a * sum(second_low) + b * len(second_low) + c * sum(second_high) + d * len(second_high),
            (middle in second_high),
        )

        def track(start):
            steps = []
            for _ in range(2):
                high = start >= threshold
                mul, add = ((a, b), (c, d))[int(high)]
                start = mul * start + add
                steps.append((start, high))
            return steps

        tracks = [track(start) for start in (u, v)]
        second = sum(track[-1][0] for track in tracks), tracks[int(reference == v)][-1][1]
        drafts.append(
            checked(
                threshold,
                first,
                second,
                f"starting input {reference} uses the x >= T rule on its second pass",
                f"Both starting inputs use the lower rule and become {p} and {q}. Group those readings at the "
                f"cutoff {threshold}: the lower group is {second_low} and the upper group is {second_high}. "
                f"Summing the second-pass outputs by group gives {first[0]}.",
                f"Simulate each signal for two passes, testing x >= {threshold} at each pass. "
                f"The two traces (new value, used upper rule) are {tracks}; the final values sum to {second[0]}.",
            )
        )
    return prompt, drafts


TEMPLATES = (
    ("radical_sign", "algebra_radicals", "t-math-backcheck-01-X", radical_context),
    ("rational_pole", "algebra_rational_domain", "c-math-algebra2-03-A", rational_context),
    ("interval_vertex", "functions_extrema", "c-math-functions-35-A", interval_context),
    ("oriented_markers", "geometry_orientation", "t-math-backcheck-16-X", orientation_context),
    ("divisibility_union", "counting_inclusion_exclusion", "c-math-probability-34-A", union_context),
    ("limited_sample", "counting_without_replacement", "c-math-probability-01-A", sample_context),
    ("conditional_ties", "probability_conditioning", "c-math-probability-33-A", dice_context),
    ("piecewise_twopass", "functions_composition", "c-math-functions-34-A", piecewise_context),
)


def select(drafts, prefer_low):
    """Match numeric answer changes without ever using them to label High or Low."""
    by_level = {"high": [], "low": []}
    for a, b in combinations(drafts, 2):
        if a.answer != b.answer:
            by_level["high" if a.decision != b.decision else "low"].append((a, b))
    scored = []
    for h0, h1 in by_level["high"]:
        for l0, l1 in by_level["low"]:
            if len({h0.parameter, h1.parameter, l0.parameter, l1.parameter}) != 4:
                continue
            high_gap, low_gap = abs(h1.answer - h0.answer), abs(l1.answer - l0.answer)
            # Prefer similar answer movement, background scale, and numeric edit size.
            rank = (
                Fraction(abs(high_gap - low_gap), max(high_gap, low_gap))
                + Fraction(
                    abs(h1.answer + h0.answer - l1.answer - l0.answer),
                    1 + max(abs(h1.answer + h0.answer), abs(l1.answer + l0.answer)),
                ),
                abs(abs(h1.parameter - h0.parameter) - abs(l1.parameter - l0.parameter)),
                l0.decision != prefer_low,
                h0.parameter,
                h1.parameter,
                l0.parameter,
                l1.parameter,
            )
            scored.append((rank, (h0, h1), (l0, l1)))
    assert scored, "No answer-varying four-condition match"
    _, high, low = min(scored, key=lambda candidate: candidate[0])
    return {"high": high, "low": low}


def build():
    items = []
    backgrounds = set()
    for name, skill, source, make in TEMPLATES:
        for index in range(12):
            prompt, drafts = make(index)
            assert prompt.count(CONDITION) == 1 and prompt not in backgrounds
            backgrounds.add(prompt)
            block = f"internal-{name}-{index + 1:02d}"
            chosen = select(drafts, prefer_low=bool(index % 2))
            for level, pair in chosen.items():
                if level == "high":
                    pair = tuple(sorted(pair, key=lambda draft: draft.decision != bool(index % 2)))
                elif index % 2:
                    pair = pair[::-1]
                assert (pair[0].decision != pair[1].decision) == (level == "high")
                assert pair[0].answer != pair[1].answer
                for side, draft in enumerate(pair):
                    wording = prompt.replace(CONDITION, str(draft.parameter))
                    items.append(
                        dict(
                            id=f"{block}-{level}-{side}",
                            block=block,
                            template=name,
                            source_id=source,
                            skill=skill,
                            level=level,
                            side=side,
                            prompt=wording,
                            answer=str(draft.answer),
                            tests=[],
                            decision="1" if draft.decision else "0",
                            proof=draft.proof,
                        )
                    )
    assert len(items) == len({r["id"] for r in items}) == len({r["prompt"] for r in items}) == 384
    assert len({r["block"] for r in items}) == len(backgrounds) == 96
    assert Counter((r["level"], r["side"]) for r in items) == {
        (level, side): 96 for level in ("high", "low") for side in (0, 1)
    }
    assert sum(r["decision"] == "1" for r in items if r["level"] == "high" and r["side"] == 0) == 48
    return items
