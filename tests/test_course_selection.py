"""Synthetic checks for slot alignment, exact matching and conditional sampling."""

import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from unittest.mock import patch

from Aevolve.curriculum.selection import Candidate, _draw, select

QUOTA = {("prototype", "old"): 1}
HAS_MILP = find_spec("numpy") is not None and find_spec("scipy") is not None


def candidate(block, high, sides, *, origin="prototype", source="internal", version="old", tokens=100):
    return Candidate(f"{block}-{'H' if high else 'L'}", block, source, origin, version, high, sides, tokens)


def block(name, high, low, **metadata):
    return [candidate(name, True, high, **metadata), candidate(name, False, low, **metadata)]


class SelectionTests(unittest.TestCase):
    def test_invalid_counts_identifiers_and_quotas(self):
        base = candidate("A", True, (2, 3))
        for change in (
            dict(pair_id=""),
            dict(block=" "),
            dict(source=None),
            dict(origin=" x"),
            dict(high=1),
            dict(sides=(0, 9)),
            dict(sides=(False, 1)),
            dict(sides=(3,)),
            dict(sides=[3, 4]),
            dict(tokens=0),
            dict(tokens=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                select([replace(base, **change)], QUOTA)
        for quotas in (
            {},
            {"origin": 1},
            {("", "old"): 1},
            {("prototype", "old"): True},
            {("prototype", "old"): -1},
            {("prototype", "old"): 0},
            {("prototype", "old"): 2},
        ):
            with self.subTest(quotas=quotas), self.assertRaises(ValueError):
                select([base], quotas)
        for fields in ({"k": 1}, {"k": True}, {"seed": 2.5}, {"mode": "unknown"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                select([base], QUOTA, **fields)
        with self.assertRaises(TypeError):
            select([{}], QUOTA)
        with self.assertRaises(TypeError):
            select([base], [("prototype", "old")])

    def test_crossed_ids_origins_and_blocks(self):
        base = candidate("A", True, (2, 3))
        for conflict in (
            replace(base, block="B"),
            replace(base, pair_id="other"),
            replace(base, pair_id="other", high=False, version="new"),
            replace(base, pair_id="other", block="B", source="public"),
        ):
            with self.subTest(row=conflict), self.assertRaises(ValueError):
                select([base, conflict], QUOTA)

    def test_matched_penalty_and_odd_quota_balance(self):
        rows = (
            block("a", (2, 4), (2, 4))
            + block("b", (1, 3), (1, 3))
            + block("c", (3, 4), (3, 5))
            + block("saturated", (0, 8), (0, 8))
            + block("d", (1, 6), (1, 6), origin="other")
        )
        quotas = {("prototype", "old"): 3, ("other", "old"): 1}
        result = select(rows, quotas, mode="matched", seed=2)
        self.assertEqual(set(result), {"structure", "matched", "low"})
        self.assertEqual(set(result["structure"]), {"a-H", "b-H", "c-H", "d-H"})
        self.assertEqual(sum(p.endswith("-H") for p in result["matched"]), 2)
        for hi, choice, lo in zip(*result.values(), strict=True):
            self.assertEqual(hi[:-1], lo[:-1])
            self.assertIn(choice, (hi, lo))
        self.assertEqual(
            result, select(reversed(rows), dict(reversed(list(quotas.items()))), mode="matched", seed=2)
        )
        with self.assertRaisesRegex(ValueError, "one High and one Low"):
            select(rows[1:], quotas, mode="matched")

    def test_matched_is_usable_without_optional_packages(self):
        rows = block("A", (1, 1), (1, 1))
        with patch.dict("sys.modules", {"numpy": None, "scipy": None, "scipy.optimize": None}):
            self.assertEqual(select(rows, QUOTA, mode="matched", k=2)["low"], ["A-L"])
            with self.assertRaisesRegex(ImportError, "SciPy"):
                select(rows, QUOTA, mode="overlap")


class ConditionalDrawTests(unittest.TestCase):
    class Rank:
        def __init__(self, rank, expected_count):
            self.rank = rank
            self.expected_count = expected_count

        def randrange(self, population):
            if population != self.expected_count:
                raise AssertionError((population, self.expected_count))
            return self.rank

    def test_every_feasible_anonymous_assignment_has_one_rank(self):
        options = [[("a", 1), ("b", 2)], [("c", 1), ("d", 2)], [("e", 3), ("f", 3)]]
        feasible = {
            tuple(key for key, _ in draw) for draw in product(*options) if sum(w for _, w in draw) == 6
        }
        observed = [tuple(_draw(options, 6, self.Rank(i, len(feasible)))) for i in range(len(feasible))]
        self.assertEqual(Counter(observed), Counter({row: 1 for row in feasible}))
        with self.assertRaisesRegex(ValueError, "No assignment"):
            _draw(options, 0, self.Rank(0, 0))

    def test_equal_scores_keep_distinct_choices_beyond_float_precision(self):
        options = [[("u", 2), ("v", 2)] for _ in range(70)]
        self.assertEqual(_draw(options, 140, self.Rank(2**70 - 1, 2**70)), ["v"] * 70)


@unittest.skipUnless(HAS_MILP, "Optimization modes require SciPy and NumPy")
class OverlapTests(unittest.TestCase):
    def test_opposite_deltas_cancel_only_in_the_same_layer(self):
        rows = block("a", (3, 0), (2, 0), origin="left") + block("b", (8, 3), (8, 4), origin="right")
        quotas = {("left", "old"): 1, ("right", "old"): 1}
        result = select(rows, quotas, seed=12)
        self.assertEqual(set(result), {"difficulty", "structure", "low"})
        self.assertEqual(set(result["structure"]), {"a-H", "b-H"})
        self.assertEqual(set(result["low"]), {"a-L", "b-L"})
        self.assertIn(result["difficulty"], (result["low"], result["structure"]))
        self.assertEqual(result, select(reversed(rows), quotas, seed=12))
        for separate in (dict(source="public"), dict(version="new")):
            other = [replace(row, **separate) if row.origin == "right" else row for row in rows]
            count = {(row.origin, row.version): 1 for row in other}
            split = select(other, count)
            self.assertEqual(split["structure"], split["low"])

    def test_side_order_state_and_mixed_side_are_required(self):
        for high, low in (((1, 2), (0, 3)), ((4, 2), (3, 3)), ((0, 4), (0, 4)), ((3, 1), (1, 3))):
            with self.subTest(high=high, low=low):
                course = select(block("a", high, low), QUOTA, k=4)
                self.assertEqual(course["structure"], course["low"])
                self.assertEqual(course["difficulty"], course["low"])

    def test_swaps_reserve_both_blocks_and_static_slots_can_be_high(self):
        rows = [
            candidate("a", False, (1, 1)),
            candidate("b", True, (1, 1)),
            candidate("b", False, (0, 0)),
            candidate("fixed", True, (8, 8)),
        ]
        selected = select(rows, {("prototype", "old"): 2})
        self.assertEqual(set(selected["structure"]), {"b-H", "fixed-H"})
        self.assertEqual(set(selected["low"]), {"a-L", "fixed-H"})
        self.assertEqual(len({arm.index("fixed-H") for arm in selected.values()}), 1)

    def test_exact_five_percent_length_bound(self):
        for size, allowed in ((94, False), (95, True), (105, True), (106, False)):
            with self.subTest(tokens=size):
                rows = [candidate("A", False, (2, 3)), candidate("A", True, (3, 2), tokens=size)]
                result = select(rows, QUOTA)
                self.assertEqual(result["structure"] != result["low"], allowed)

    def test_lexicographic_swaps_then_dual_mix_then_distance(self):
        rows = block("one", (1, 0), (1, 0)) + [candidate("common", True, (5, 5))]
        self.assertEqual(select(rows, QUOTA)["structure"], ["one-H"])
        rows += block("two", (3, 1), (2, 2))
        selected = select(rows, QUOTA)
        self.assertEqual(selected["structure"], ["two-H"])
        rows += [candidate("exact", True, (2, 2))]
        self.assertNotEqual(select(rows, QUOTA)["structure"], ["two-H"])
        for seed in (0, 1, 25):
            pool = [candidate("bad", False, (0, 0)), candidate("good", True, (8, 8))]
            self.assertEqual(select(pool, QUOTA, seed=seed)["structure"], ["good-H"])

    def test_blind_arm_samples_equal_score_choices_and_keeps_semantic_positions(self):
        rows = block("single", (1, 2), (2, 1))
        choices = {select(rows, QUOTA, seed=seed)["difficulty"][0] for seed in range(12)}
        self.assertEqual(choices, {"single-L", "single-H"})


@unittest.skipUnless(HAS_MILP, "Optimization modes require SciPy and NumPy")
class LearnableTests(unittest.TestCase):
    def test_origin_drift_and_shared_slots(self):
        def courses(diff):
            # For seed zero the score-blind reference is a2, b1 and a fixed slot.
            rows = [
                Candidate("a2", "A2", "src", "a", "old", True, (0, 1), 100),
                Candidate("a1", "A1", "src", "a", "old", True, (2, diff - 1), 100),
                Candidate("b1", "B1", "src", "b", "old", True, (8, 1), 100),
                Candidate("b2", "B2", "src", "b", "old", True, (2, 7 - diff), 100),
                candidate("fixed", True, (5, 5), source="src", origin="c"),
                candidate("unused", False, (3, 4), source="src", origin="b"),
            ]
            quotas = {("a", "old"): 1, ("b", "old"): 1, ("c", "old"): 1}
            return select(rows, quotas, mode="learnable")

        good = courses(4)
        self.assertEqual(set(good["uniform"]), {"a2", "b1", "fixed-H"})
        self.assertEqual(set(good["learnable"]), {"a1", "b2", "fixed-H"})
        self.assertEqual(good["uniform"].index("fixed-H"), good["learnable"].index("fixed-H"))
        blocked = courses(5)
        self.assertEqual(blocked["learnable"], blocked["uniform"])

    def test_uniform_blindness_and_layer_totals(self):
        control = Candidate("u", "U", "src", "p", "old", True, (0, 4), 100)
        better = Candidate("v", "V", "src", "p", "old", True, (2, 2), 105)
        quotas = {("p", "old"): 1}
        for row, expected in (
            (better, "v"),
            (replace(better, tokens=106), "u"),
            (replace(better, sides=(2, 3)), "u"),
        ):
            with self.subTest(row=row):
                result = select([control, row], quotas, mode="learnable")
                self.assertEqual(result, {"uniform": ["u"], "learnable": [expected]})
        with self.assertRaisesRegex(ValueError, "eligible blocks"):
            select([replace(control, high=False)], quotas, mode="learnable")


if __name__ == "__main__":
    unittest.main()
