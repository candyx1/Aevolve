"""Small deterministic question grids and signed pair fixtures."""

import importlib.util
import json
import math
import sys
import unittest
from unittest.mock import patch

from Aevolve.curriculum.metrics import compare, feedback


def paired(panel, seed, q, left, right, k=4):
    return [
        dict(panel=panel, seed=seed, question_id=q, arm=arm, passed=n, total=k)
        for arm, n in (("structure", left), ("difficulty", right))
    ]


def group(pair, side, marks, *, epoch=1, high=True):
    outcomes = {
        "+": (1.0, True, False),
        "-": (-0.5, False, False),
        "*": (-0.5, False, True),
        "0": (0.0, False, True),
        "1": (0.0, True, False),
    }
    return dict(
        pair_id=pair,
        high=high,
        side=side,
        epoch=epoch,
        samples=[
            dict(advantage=value, correct=own, opposite_correct=other)
            for value, own, other in (outcomes[s] for s in marks)
        ],
    )


class GridValidationTests(unittest.TestCase):
    def test_fail_closed_grid(self):
        good = paired("A", 1, "x", 3, 1)
        for rows in (
            [],
            good[:1],
            good + good,
            good + paired("B", 2, "y", 0, 0),
            good + paired("A", 2, "x", 0, 0, 8),
            good + [dict(good[0], arm="unknown")],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compare(rows)
        for key, invalid in (
            ("panel", ""),
            ("question_id", "  "),
            ("seed", True),
            ("passed", -1),
            ("passed", 5),
            ("passed", False),
            ("total", 0),
            ("total", 3),
        ):
            with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                compare([dict(good[0], **{key: invalid}), good[1]])
        for kwargs in ({"treatment": "difficulty"}, {"seed": -1}, {"draws": 0}, {"draws": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare(good, **kwargs)

    def test_optional_numpy(self):
        with patch.dict(sys.modules, {"numpy": None}):
            self.assertEqual(feedback([group("x", 0, "00"), group("x", 1, "11")])["item_groups"], 2)
            with self.assertRaisesRegex(ImportError, "NumPy"):
                compare(paired("A", 1, "x", 3, 1))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "comparison requires NumPy")
class CompareTests(unittest.TestCase):
    def test_two_seeds_share_question_draws(self):
        rows = (
            paired("code", 3, "x", 4, 0)
            + paired("code", 5, "x", 0, 4)
            + paired("code", 3, "y", 0, 4)
            + paired("code", 5, "y", 4, 0)
        )
        result = compare(iter(rows), seed=17, draws=200)
        self.assertEqual(result, compare(reversed(rows), seed=17, draws=200))
        self.assertEqual(result["rows"], 8)
        stats = result["overall"]
        self.assertEqual(stats["pooled"]["win_tie_loss"], [0, 2, 0])
        self.assertEqual(stats["pooled"]["question_ci95"], [0.0, 0.0])
        self.assertEqual(stats["per_seed"]["3"]["question_ci95"], [-100.0, 100.0])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_macro_estimate_weights_questions_panels_and_fixed_seeds(self):
        rows = []
        for seed, a in [(40, 1), (41, 0)]:
            rows.extend(paired("single", seed, "x", a, 0, 1))
            rows.extend(paired("large", seed, "x", 0, 1, 1))
            rows.extend(paired("large", seed, "y", 1, 1, 16))
            rows.extend(paired("large", seed, "z", 1, 2, 2))
        result = compare(rows, draws=120, seed=99)
        self.assertEqual(result["training_seeds"], [40, 41])
        self.assertEqual(result["panels"]["large"]["pooled"]["pp"], -50)
        self.assertEqual(result["overall"]["per_seed"]["40"]["pp"], 25)
        self.assertEqual(result["overall"]["per_seed"]["41"]["pp"], -25)
        self.assertEqual(result["overall"]["pooled"]["pp"], 0)
        self.assertEqual(result["overall"]["pooled"]["win_tie_loss"], [1, 1, 2])

    def test_matches_explicit_fixed_grid_bootstrap(self):
        import numpy as np

        # On a K8 grid each success gap contributes 12.5 percentage points.
        rows = []
        expected = []
        rng = np.random.default_rng(7)
        for panel, differences in (("a", [1, 2, 4]), ("b", [-3, 1])):
            for i, diff in enumerate(differences):
                rows.extend(paired(panel, 10, str(i), 4 + diff, 4, 8))
            n = len(differences)
            indices = rng.integers(0, n, (201, n), dtype=np.int32)
            expected.append((12.5 * np.asarray(differences))[indices].mean(1))
        result = compare(rows, seed=7, draws=201)
        bounds = np.quantile(np.mean(expected, axis=0), [0.025, 0.975]).tolist()
        self.assertEqual(result["overall"]["pooled"]["question_ci95"], bounds)
        swapped = compare(rows, seed=7, draws=201, treatment="difficulty", baseline="structure")
        self.assertEqual(swapped["overall"]["pooled"]["win_tie_loss"], [1, 0, 4])
        self.assertAlmostEqual(swapped["overall"]["pooled"]["pp"], -result["overall"]["pooled"]["pp"])


class FeedbackTests(unittest.TestCase):
    def test_count_once_per_signed_group_and_exclude_low(self):
        rows = [
            group("A", 0, "+**-"),
            group("A", 1, "+---"),
            group("B", 0, "+**-", high=False),
            group("B", 1, "+**-", high=False),
            group("C", 0, "0000"),
            group("C", 1, "1111"),
        ]
        result = feedback(iter(rows))
        self.assertEqual(result["pair_epochs"], 3)
        self.assertEqual(result["both_mixed_same_epoch"], 2)
        self.assertEqual(result["mixed_groups"], 4)
        self.assertEqual(result["high_groups"], 4)
        self.assertEqual(result["high_mixed_groups"], 2)
        self.assertEqual(result["other_full"], 2)
        self.assertEqual(result["with_other_full"], 1)
        self.assertEqual(result["strict_rate_high"], 0.25)
        self.assertEqual(result["strict_rate_mixed"], 0.5)
        self.assertIsNone(result["by_level"]["low"]["strict_rate_high"])
        self.assertEqual(result["zero_advantage"], 8)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_same_epoch_and_ever_are_distinct(self):
        rows = [
            group("q", 0, "+*"),
            group("q", 1, "00"),
            group("q", 0, "11", epoch=2),
            group("q", 1, "+*", epoch=2),
        ]
        result = feedback(reversed(rows))
        self.assertEqual(result["both_sides_ever_mixed"], 1)
        self.assertEqual(result["both_mixed_same_epoch"], 0)
        self.assertEqual(result["both_strict_same_epoch"], 0)
        self.assertEqual(result["by_epoch"]["2"]["with_other_full"], 1)
        rows[2] = group("q", 0, "+*", epoch=2)
        self.assertEqual(feedback(rows)["both_strict_same_epoch"], 1)

    def test_reject_missing_duplicates_and_inconsistent_signs(self):
        a, b = group("q", 0, "+*"), group("q", 1, "00")
        cases = [
            [],
            [a],
            [a, b, b],
            [a, dict(b, side=True)],
            [a, dict(b, high=False)],
            [a, dict(b, samples=[])],
            [a, group("q", 1, "000")],
            [a, dict(b, epoch=3)],
            [a, group("q", 1, "+0")],
        ]
        for key, value in [
            ("advantage", math.inf),
            ("advantage", math.nan),
            ("advantage", True),
            ("correct", 1),
            ("correct", False),
            ("opposite_correct", None),
        ]:
            cases.append([dict(a, samples=[dict(a["samples"][0], **{key: value}), a["samples"][1]]), b])
        for i, rows in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                feedback(rows)


if __name__ == "__main__":
    unittest.main()
