"""Build offline LIMO-anchored High/Low blocks, with two exact solution paths."""

from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from math import comb, gcd, isqrt

COUNT = 8


def pair(level, prompt, rules, values):
    """Render both sides of a fixed background using one condition placeholder."""
    assert prompt.count("{rule}") == 1
    rows = []
    for side, (rule, (answer, decision, proof)) in enumerate(zip(rules, values, strict=True)):
        assert type(answer) is int and isinstance(decision, str)
        rows.append(
            {
                "level": level,
                "side": side,
                "prompt": prompt.format(rule=rule),
                "answer": str(answer),
                "tests": [],
                "decision": decision,
                "proof": proof,
            }
        )
    same = level == "low"
    assert (rows[0]["decision"] == rows[1]["decision"]) == same
    assert (rows[0]["answer"] == rows[1]["answer"]) == same
    return rows


def congruence(i):
    p, q, c, d = [
        (5, 3, 7, 5),
        (7, 4, 8, 5),
        (4, 7, 9, 7),
        (5, 6, 11, 8),
        (9, 4, 10, 7),
        (7, 5, 13, 9),
        (8, 5, 12, 7),
        (4, 9, 17, 11),
    ][i]
    a, b, limit = (i * 2 + 1) % p, (i + 2) % q, 22 + 3 * i
    candidates = [
        (c * x + d * y, x, y)
        for x in range(limit + 1)
        for y in range(limit + 1)
        if (x + 2 * y) % p == a and (x + y) % q == b
    ]

    def by_grid(threshold):
        return min(row for row in candidates if 2 * row[1] + row[2] >= threshold)

    def by_residues(threshold):
        best = []
        for x in range(limit + 1):
            floor = max(0, threshold - 2 * x)
            start = floor + (b - x - floor) % q
            options = (y for y in range(start, limit + 1, q) if (x + 2 * y - a) % p == 0)
            y = next(options, None)
            if y is not None:
                best.append((c * x + d * y, x, y))
        return min(best)

    cut = None
    for threshold in range(limit + i // 2, 2 * limit):
        if by_grid(threshold - 1)[0] == by_grid(threshold)[0] < by_grid(threshold + 1)[0]:
            cut = threshold
            break
    assert cut is not None

    def build(level, threshold):
        prompt = (
            f"A warehouse orders two supplies in quantities x and y, both integers from 0 through {limit}. "
            f"On division by {p}, x + 2y must leave remainder {a}; on division by {q}, x + y must leave remainder {b}. "
            f"For the order to qualify, 2x + y {{rule}} {threshold}. If its cost is {c}x + {d}y dollars, "
            "what is the lowest possible cost in dollars?"
        )
        values = []
        for side in (0, 1):
            cost, x, y = by_grid(threshold + side)
            assert (cost, x, y) == by_residues(threshold + side)
            values.append(
                (
                    cost,
                    str(cost),
                    (
                        f"Exhaustively compare all integer pairs in the box satisfying both remainders and "
                        f"2x+y >= {threshold + side}. The least cost is {cost} at ({x},{y}). "
                        f"Independently, for each x start at max(0,{threshold + side}-2x) and enumerate "
                        f"only y congruent to {b}-x modulo {q}; the first y satisfying the other remainder "
                        f"minimizes cost for that x and gives the same global least cost."
                    ),
                )
            )
        return pair(level, prompt, ("is at least", "is greater than"), values)

    return build("high", cut) + build("low", cut - 1)


def rational_extension(i):
    hole, root, other = [
        (3, 8, 11),
        (7, 1, 13),
        (8, 12, 2),
        (2, 15, 9),
        (11, 3, 14),
        (5, 18, 10),
        (13, 9, 2),
        (4, 7, 16),
    ][i]
    rows = []
    for level in ("high", "low"):
        roots = [hole, root, hole if level == "high" else other]
        upper = max(roots) + 3
        expression = "".join(f"(x - {r})" for r in roots)
        prompt = (
            f"For real x different from {hole}, define f(x) = {expression}/(x - {hole}). "
            f"At x = {hole}, {{rule}}. Find the sum of the squares of all integers x from 0 "
            f"through {upper} for which f(x) is defined and equals zero."
        )
        values = []
        for fill in (False, True):
            remaining = roots.copy()
            remaining.remove(hole)
            factoring = sorted({r for r in remaining if fill or r != hole})
            # Multiply out all three numerator factors and use P'(hole) for the limit.
            a, b, c = roots
            s, t, u = a + b + c, a * b + a * c + b * c, a * b * c

            def polynomial(x):
                return x**3 - s * x**2 + t * x - u

            derivative_at_hole = 3 * hole**2 - 2 * s * hole + t
            enumerated = [
                x
                for x in range(upper + 1)
                if (x != hole and polynomial(x) == 0) or (x == hole and fill and derivative_at_hole == 0)
            ]
            assert factoring == enumerated
            answer = sum(x * x for x in factoring)
            values.append(
                (
                    answer,
                    "zeros: " + ", ".join(map(str, factoring)),
                    (
                        f"Canceling one factor leaves roots from {remaining}. Apply the stated rule at the "
                        f"removed point and keep the distinct zeros {factoring}. Independently expand the numerator "
                        f"and test the integers, using its derivative {derivative_at_hole} for the limit "
                        f"at {hole}; the resulting squared sum is {answer}."
                    ),
                )
            )
        rows += pair(
            level, prompt, ("f is undefined", "f is defined to be its two-sided limit there"), values
        )
    return rows


def rounding(i):
    base, x_floor, offset, b = [
        (7, 4, 2, 11),
        (9, 7, 1, 5),
        (11, 5, 8, 13),
        (13, 9, 4, 21),
        (8, 6, 3, 17),
        (15, 4, 11, 29),
        (12, 8, 5, 19),
        (17, 11, 6, 23),
    ][i]
    rows = []
    for level in ("high", "low"):
        p = base * x_floor + (offset if level == "high" else 0)
        prompt = (
            f"A controller's positive setting x is determined by {base}x + {b} = {p + b}. "
            "The controller selects n, the {rule}, and records the product of its calibrated "
            f"quantity {base}x and n. What integer does it record?"
        )
        values = []
        for ceil in (False, True):
            q, remainder = divmod(p, base)
            n = q + int(ceil and remainder != 0)
            direct = next(
                k
                for k in range(p + 1)
                if ((base * (k - 1) < p <= base * k) if ceil else (base * k <= p < base * (k + 1)))
            )
            assert direct == n
            answer = p * n
            values.append(
                (
                    answer,
                    str(n),
                    (
                        f"The calibrated quantity is {p}. Integer division of {p} by {base} has "
                        f"quotient {q} and remainder {remainder}, so the rounding rule gives n={n}. "
                        f"Checking the adjacent integer inequalities after multiplying them by {base} gives the "
                        f"same n. The recorded product is {answer}."
                    ),
                )
            )
        rows += pair(
            level, prompt, ("greatest integer no larger than x", "least integer no smaller than x"), values
        )
    return rows


def marble_events(i):
    only_color, only_star, neither, overlap = [
        (4, 5, 8, 2),
        (7, 3, 11, 4),
        (5, 9, 6, 3),
        (11, 6, 9, 3),
        (7, 4, 14, 5),
        (9, 8, 12, 2),
        (6, 11, 10, 5),
        (12, 5, 17, 4),
    ][i]
    rows = []
    for level in ("high", "low"):
        both = overlap if level == "high" else 0
        marbles = (
            [(True, True)] * both
            + [(True, False)] * only_color
            + [(False, True)] * only_star
            + [(False, False)] * neither
        )
        prompt = (
            f"A bag holds {both} red marbles with stars, {only_color} plain red marbles, "
            f"{only_star} blue marbles with stars, and {neither} plain blue marbles. "
            "One marble is drawn uniformly. A draw qualifies when the marble {rule}. "
            "Write the probability of qualifying as a fraction in lowest terms. "
            "What is the sum of its numerator and denominator?"
        )
        values = []
        for exclusive in (False, True):
            count = sum((red != starred) if exclusive else (red or starred) for red, starred in marbles)
            count_by_sets = (only_color + both) + (only_star + both) - (1 + exclusive) * both
            assert count == count_by_sets
            probability = Fraction(count, len(marbles))
            answer = probability.numerator + probability.denominator
            values.append(
                (
                    answer,
                    str(probability),
                    (
                        f"Direct counting gives {count} qualifying marbles among {len(marbles)}. "
                        f"Independently add the red and starred set sizes and subtract the intersection "
                        f"{1 + exclusive} time(s), also giving {count}. The reduced probability is {probability}."
                    ),
                )
            )
        rows += pair(
            level,
            prompt,
            (
                "is red or has a star, including when both properties hold",
                "has exactly one of the two properties of being red and having a star",
            ),
            values,
        )
    return rows


def prime_divisor_count(n):
    out = 1
    prime = 2
    while prime * prime <= n:
        exponent = 0
        while n % prime == 0:
            exponent += 1
            n //= prime
        out *= exponent + 1
        prime += 1
    return out * (2 if n > 1 else 1)


def common_divisors(i):
    prime = [5, 7, 11, 13, 17, 19, 23, 29][i]
    twos, threes = 2 + i % 3, 1 + i % 2
    a = 2 ** (twos + 1) * 3**threes * prime
    b = 2**twos * 3 ** (threes + 1) * prime
    rows = []
    for level in ("high", "low"):
        c = 2 ** (twos + 1) * 3 ** (threes + 1) * (1 if level == "high" else prime)
        prompt = (
            f"Three boards list all positive divisors of {a}, {b}, and {c}, respectively, "
            "with each divisor appearing once on its board. How many different integers appear {rule}?"
        )
        values = []
        for all_boards in (False, True):
            numbers = [a, b, c] if all_boards else [a, b]
            common = gcd(*numbers)
            count = prime_divisor_count(common)
            direct = sum(all(number % k == 0 for number in numbers) for k in range(1, min(numbers) + 1))
            assert count == direct
            values.append(
                (
                    count,
                    str(count),
                    (
                        f"Direct enumeration checks each positive integer through {min(numbers)} against "
                        f"the selected board numbers. It finds {count}. Independently the common numbers "
                        f"are precisely the divisors of gcd{tuple(numbers)} = {common}; the prime-exponent "
                        f"divisor formula also gives {count}."
                    ),
                )
            )
        rows += pair(level, prompt, ("on both the first and second boards", "on all three boards"), values)
    return rows


def maximum_tie(i):
    faces = [
        (1, 2, 6, 9),
        (2, 5, 8, 12),
        (1, 4, 7, 12, 13),
        (3, 6, 11, 13, 17),
        (2, 4, 8, 9, 14),
        (1, 3, 5, 10, 17),
        (4, 8, 9, 15, 21, 25),
        (3, 5, 10, 13, 19, 22),
    ][i]
    m, n, weight = len(faces), 3 + i % 2, 1 + i
    rows = []
    for level in ("high", "low"):
        replacement = level == "high"
        draws = (
            "After each draw the card is replaced and the box is mixed again."
            if replacement
            else "A drawn card is set aside before the next draw."
        )
        prompt = (
            "A box contains one card of each of the following values: "
            + ", ".join(map(str, faces))
            + f". Draw {n} cards in sequence, uniformly among the available cards. {draws} "
            f"Let v be the largest value drawn and let k be the position of its {{rule}}, numbering the "
            f"draws from 1. The score is v + {weight} times the square of k. Write the expected score "
            "as a fraction in lowest terms. What is the sum of the numerator and denominator?"
        )
        values = []
        for latest in (False, True):
            cases = list(product(faces, repeat=n) if replacement else permutations(faces, n))
            scores = []
            positions = []
            for sample in cases:
                v = max(sample)
                positions_of_max = [j for j, number in enumerate(sample, 1) if number == v]
                k = positions_of_max[-1 if latest else 0]
                scores.append(v + weight * k * k)
                positions.append(k)
            mean = Fraction(sum(scores), len(cases))
            mean_position = Fraction(sum(positions), len(cases))
            if replacement:
                independent_total = 0
                independent_pos = 0
                for j, v in enumerate(faces):
                    for k in range(1, n + 1):
                        # To put the first maximum at k, values before k must be strictly smaller.
                        before, after = (j + 1, j) if latest else (j, j + 1)
                        frequency = before ** (k - 1) * after ** (n - k)
                        independent_total += (v + weight * k * k) * frequency
                        independent_pos += k * frequency
                independently = Fraction(independent_total, m**n)
                independently_pos = Fraction(independent_pos, m**n)
                second = "Count sequences for each maximum value and position, distinguishing smaller from at-most-equal cards."
            else:
                expected_maximum = Fraction(sum(v * comb(j, n - 1) for j, v in enumerate(faces)), comb(m, n))
                independently_pos = Fraction(n + 1, 2)
                independently = expected_maximum + weight * Fraction(sum(k * k for k in range(1, n + 1)), n)
                second = (
                    "Count subsets by their maximum and then use the uniform position of that unique maximum."
                )
            assert mean == independently and mean_position == independently_pos
            answer = mean.numerator + mean.denominator
            values.append(
                (
                    answer,
                    str(mean_position),
                    (
                        f"Enumerating the {len(cases)} equally likely ordered sequences gives expected position "
                        f"{mean_position} and expected score {mean}. Independently: {second} The same two means follow."
                    ),
                )
            )
        rows += pair(level, prompt, ("first occurrence", "last occurrence"), values)
    return rows


def admissions(i):
    a, b = [(4, 6), (7, 5), (6, 8), (9, 4), (5, 7), (8, 7), (9, 6), (6, 10)][i]
    rows = []
    for level in ("high", "low"):
        n = max(a, b) + (0 if level == "high" else 1 + i % 2)
        prompt = (
            f"There are {n} distinct students and two universities, A and B. Each student is admitted "
            f"by exactly one of the two. A may admit at most {a} students, and B may admit at most {b}. "
            "The enrollment rule says {rule}. How many different assignments of students to universities are possible?"
        )
        values = []
        for every in (False, True):
            direct = 0
            for allocation in product((0, 1), repeat=n):
                m = sum(allocation)
                direct += m <= a and n - m <= b and (not every or 0 < m < n)
            valid_counts = [m for m in range(max(0, n - b), min(a, n) + 1) if not every or 0 < m < n]
            formula = sum(comb(n, m) for m in valid_counts)
            assert formula == direct
            values.append(
                (
                    formula,
                    str(formula),
                    (
                        f"Enumerating assignments of all {n} students and checking both capacity limits gives "
                        f"{formula}. Independently the admissible A enrollment sizes are {valid_counts}, "
                        f"and choosing the students for A for each size gives the same total."
                    ),
                )
            )
        rows += pair(
            level,
            prompt,
            (
                "either university may admit no students",
                "each university must admit at least one student",
            ),
            values,
        )
    return rows


def triangle_angles(i):
    p, q = [(3, 4), (5, 12), (8, 15), (7, 24), (20, 21), (9, 40), (12, 35), (11, 60)][i]
    rows = []
    for level in ("high", "low"):
        a, b = sorted((p if level == "high" else p + 1, q))
        limit = a * a + b * b
        prompt = (
            f"Two sides of a triangle have lengths {a} and {b}. Its third side has integer length t, "
            f"with t at least {b}. The triangle must have {{rule}}. What is the sum of all possible values of t?"
        )
        values = []
        for acute in (False, True):
            found = []
            for t in range(b, a + b):
                # Put A=(0,0), B=(b,0), and C=(projection, height); all dot products are rational.
                projection = Fraction(b * b + a * a - t * t, 2 * b)
                height_squared = a * a - projection * projection
                assert height_squared > 0
                dot_products = (
                    b * projection,
                    b * (b - projection),
                    height_squared + projection * (projection - b),
                )
                if min(dot_products) > 0 or (not acute and min(dot_products) == 0):
                    found.append(t)
            upper = min(a + b - 1, isqrt(limit - acute))
            derived = list(range(b, upper + 1))
            assert found == derived and found
            answer = sum(found)
            assert answer == (b + upper) * len(found) // 2
            values.append(
                (
                    answer,
                    f"third side from {b} through {upper}",
                    (
                        f"Checking all three vertex dot products over integer t in [{b},{a + b - 1}] "
                        f"gives lengths {b} through {upper}. For a second derivation t is a longest side, "
                        f"so it suffices to compare t squared with {limit}; combining the integer bound "
                        f"with triangle inequality gives the same interval and arithmetic sum {answer}."
                    ),
                )
            )
        rows += pair(
            level,
            prompt,
            (
                "no angle greater than 90 degrees",
                "all three angles strictly less than 90 degrees",
            ),
            values,
        )
    return rows


TEMPLATES = {
    "congruence_optimum": ("limo_v2_0682", "number_theory", congruence),
    "rational_extension": ("limo_v2_0209", "algebra", rational_extension),
    "rounding_calibration": ("limo_v2_0108", "algebra", rounding),
    "marble_event_overlap": ("limo_v2_0446", "probability", marble_events),
    "common_divisor_boards": ("limo_v2_0151", "number_theory", common_divisors),
    "maximum_tie_policy": ("limo_v2_0206", "probability", maximum_tie),
    "admissions_with_capacity": ("limo_v2_0414", "combinatorics", admissions),
    "triangle_angle_condition": ("limo_v2_0034", "geometry", triangle_angles),
}


def build():
    bank = []
    for template, (source_id, skill, generate) in TEMPLATES.items():
        for i in range(COUNT):
            block = f"limo_adapt_{template}_{i + 1:02d}"
            rows = generate(i)
            assert len(rows) == 4 and {(r["level"], r["side"]) for r in rows} == set(
                product(("high", "low"), (0, 1))
            )
            for row in rows:
                bank.append(
                    {
                        "id": "limo_adapt_" + sha256(row["prompt"].encode()).hexdigest()[:20],
                        "block": block,
                        "template": template,
                        "source_id": source_id,
                        "skill": skill,
                        **row,
                    }
                )
    assert len(bank) == len({r["id"] for r in bank}) == len({r["prompt"] for r in bank}) == 256
    assert len({r["block"] for r in bank}) == 64 and len({r["source_id"] for r in bank}) == 8
    return bank
