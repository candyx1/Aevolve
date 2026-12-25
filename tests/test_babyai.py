"""CPU checks for BabyAI native starts, selection, evaluation, and replay."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from Aevolve import babyai as b
from Aevolve.babyai.rollout import Result

HAS_GRID = all(importlib.util.find_spec(package) for package in ("minigrid", "gymnasium", "numpy", "PIL"))
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class LightApiTests(unittest.TestCase):
    def test_import_without_scientific_stack(self):
        source = Path(__file__).resolve().parents[1] / "src"
        snippet = """
import sys
import Aevolve.babyai as b
assert len(b.ACTIONS)==6
assert not set(sys.modules) & {'torch','numpy','minigrid','PIL','transformers','gymnasium'}
"""
        subprocess.run(
            [sys.executable, "-BS", "-c", snippet], check=True, env=dict(os.environ, PYTHONPATH=str(source))
        )

    def test_empty_or_invalid_courses_fail_closed(self):
        with self.assertRaises(ValueError):
            b.build_pool([b.Layout("pickup", 0, split="test")])
        with self.assertRaises(ValueError):
            b.select_course({}, {}, "hard", seed=1)
        with self.assertRaises(ValueError):
            b.Decision(b.Layout("open", 0, split="dev"), "original", (), (3,), ("rgb",))

    def test_joint_success_and_incomplete_pairs(self):
        def sample(side, seed, wins):
            return [
                Result(str(i), "pickup", side, seed + i, 0, (0,), win, "success" if win else "horizon")
                for i, win in enumerate(wins)
            ]

        a = sample("original", 11, [True, False, True, False])
        z = sample("swapped", 21, [True, True, False, False])
        report = b.paired_summary(a, list(reversed(z)))
        for key in ("both", "neither", "original_only", "swapped_only"):
            self.assertEqual(report["task_macro"][key], 0.25)
        with self.assertRaises(ValueError):
            b.paired_summary(a, z[:-1])
        with self.assertRaises(ValueError):
            b.paired_summary(a, sample("swapped", 11, [True] * 4))
        if HAS_NUMPY:
            baseline = dict(original=a, swapped=z)
            increase = dict(original=a, swapped=sample("swapped", 21, [True] * 4))
            contrasts = b.compare_arms(
                {i: increase for i in range(4)}, {i: baseline for i in range(4)}, bootstrap=32, seed=20
            )
            self.assertEqual(contrasts["joint_difference_pp"], 25)
            self.assertEqual(contrasts["exact_two_sided_p"], 2 / 16)
            with self.assertRaises(ValueError):
                b.compare_arms({0: increase, 1: increase}, {1: baseline}, bootstrap=32)


@unittest.skipUnless(HAS_GRID, "Install the BabyAI optional dependencies for native checks")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = b.build_panel(4, split="train", base_seed=300, tasks=b.TASKS)
        cls.test = b.build_panel(1, split="test", base_seed=5000, exclude=cls.train)
        cls.pool = b.build_pool(cls.train)
        cls.mask = {uid: 0 for uid in cls.pool}

    def test_native_verification_swap_and_complete_replay(self):
        import numpy as np

        for task in b.TASKS:
            row = next(r for r in self.train if r.task == task)
            for condition in row.conditions:
                with self.subTest(task=task, condition=condition), b.start(row, condition) as ep:
                    self.assertEqual(ep.native.step_count, 0)
                    self.assertIsNone(ep.native.carrying)
                    self.assertEqual(ep.max_steps, 64 if task in ("goto", "pickup") else 128)
                    self.assertEqual(ep.observe().history, ())
                    self.assertEqual(len(ep.observe().frames), 1)
                    route = b.teacher(ep)
                    self.assertIn(route.actions[0], route.first)
                    for index, move in enumerate(route.actions, 1):
                        ep.step(move)
                        self.assertEqual(ep.done, index == len(route.actions))
                    self.assertTrue(ep.success)
                    with self.assertRaises(RuntimeError):
                        ep.step(0)
            if task == "goto":
                with self.assertRaises(ValueError):
                    b.start(row, "swapped")
                continue
            with b.start(row) as left, b.start(row, "swapped") as right:
                before, after = left.native, right.native
                source = tuple(before.target.cur_pos)
                dest = tuple(left.decoys[row.which].cur_pos)
                self.assertEqual(tuple(after.target.cur_pos), dest)
                self.assertEqual(tuple(right.decoys[row.which].cur_pos), source)
                self.assertEqual(before.mission, after.mission)
                self.assertEqual(tuple(before.agent_pos), tuple(after.agent_pos))
                self.assertEqual(before.agent_dir, after.agent_dir)
                first, other = before.grid.encode(), after.grid.encode()
                self.assertEqual(set(map(tuple, np.argwhere((first != other).any(axis=2)))), {source, dest})
                np.testing.assert_array_equal(first[source], other[dest])
                np.testing.assert_array_equal(first[dest], other[source])
                if task == "open":
                    self.assertTrue(before.fixed.is_locked and after.fixed.is_locked)
                    self.assertEqual(before.target.type, "key")
                    self.assertEqual(before.target.color, after.fixed.color)
                    self.assertEqual(tuple(before.fixed.cur_pos), tuple(after.fixed.cur_pos))

    def test_panel_persistence_and_reset_tamper_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "roster.json"
            b.save_panel(dest, self.test)
            self.assertEqual(b.load_panel(dest), self.test)
            with self.assertRaises(FileExistsError):
                b.save_panel(dest, self.test)
        changed = replace(self.test[0], fingerprints=("0" * 64,) * 3)
        with self.assertRaisesRegex(ValueError, "Frozen reset changed"):
            b.start(changed)
        with b.start(self.test[0]) as ep, self.assertRaises(ValueError):
            b.teacher(ep)
        with self.assertRaises(ValueError):
            b.parent_wins(b.UniformPolicy(), self.test, namespace="invalid")

    def test_matching_prefix_disjoint_labels_and_key_mission(self):
        eligible = set()
        for practice in self.pool.values():
            for original, swapped in practice.pairs:
                eligible.add(original.layout.task)
                self.assertEqual(original.prefix, swapped.prefix)
                self.assertTrue(all(a in (0, 1, 2) for a in original.prefix))
                self.assertTrue(set(original.good).isdisjoint(swapped.good))
                self.assertNotIn(b.Action.PICKUP, original.good)
                self.assertIn(b.Action.PICKUP, swapped.good)
                self.assertNotEqual(original.frames, swapped.frames)
                self.assertEqual(
                    b.action_prompt(b.materialize(original)), b.action_prompt(b.materialize(swapped))
                )
        self.assertEqual(eligible, set(b.SWAP_TASKS))

    def test_matched_schedules_and_drop_exposure(self):
        def plan(name):
            return b.select_course(self.pool, self.mask, name, seed=2, pairs_per_step=4)

        hard, structure, finish = [plan(arm) for arm in ("hard", "structure", "finish")]
        self.assertEqual(plan("finish"), finish)
        self.assertEqual(hard.focus_ids, structure.focus_ids)
        self.assertEqual(hard.focus_ids, finish.focus_ids)
        self.assertTrue(finish.edits, "Fixture should exercise at least one replacement")
        self.assertEqual(hard.counts()["putnext_drops"], finish.counts()["putnext_drops"])
        self.assertEqual(structure.counts()["images"], finish.counts()["images"])
        edits = []
        for ordinary, paired, adjusted in zip(hard.steps, structure.steps, finish.steps, strict=True):
            self.assertEqual(len(ordinary), 16)
            self.assertEqual(ordinary[:8], paired[:8])
            self.assertEqual(paired[8:], adjusted[8:])
            self.assertEqual([row.layout.id for row in ordinary], [row.layout.id for row in adjusted])
            edits.extend((a, z) for a, z in zip(paired, adjusted) if a != z)
        self.assertEqual(len(edits), len(finish.edits))
        self.assertTrue(
            all(
                a.layout == z.layout
                and z.good == (b.Action.DROP,)
                and b.Action.PICKUP in a.prefix
                and a.layout.task == "putnext"
                for a, z in edits
            )
        )
        self.assertEqual(len({a.layout.id for a, _ in edits}), len(edits))
        with self.assertRaisesRegex(ValueError, "eligible failed"):
            b.select_course(self.pool, dict.fromkeys(self.pool, 1), "structure", seed=0, pairs_per_step=4)
        with self.assertRaisesRegex(ValueError, "binary"):
            b.select_course(self.pool, dict.fromkeys(self.pool, 0.25), "structure", seed=0, pairs_per_step=4)

    def test_unassisted_native_sampling_and_replay(self):
        seen = []

        testcase = self

        class CameraOnly:
            def logits(self, observations):
                for obs in observations:
                    testcase.assertEqual(set(vars(obs)), {"mission", "frames", "history"})
                    testcase.assertEqual(len(obs.frames), 2 if obs.history else 1)
                    testcase.assertLessEqual(len(obs.history), 8)
                    seen.append(obs.history)
                return [[0.0, -1e6, -1e6, -1e6, -1e6, -1e6] for _ in observations]

        with patch("Aevolve.babyai.planner._solve", side_effect=AssertionError("teacher in rollout")):
            report, raw = b.evaluate_pairs(CameraOnly(), self.test, namespace="audit", block=2)
            self.assertEqual(report["paired_draws"], len(self.test))
            self.assertEqual(seen.count(()), 2 * len(self.test))
            self.assertNotEqual([r.seed for r in raw["original"]], [r.seed for r in raw["swapped"]])
            for runs in raw.values():
                for row, result in zip(self.test, runs, strict=True):
                    self.assertFalse(result.win)
                    self.assertEqual(len(result.actions), 64 if row.task == "pickup" else 128)
                    b.replay(row, result)
        with self.assertRaises(ValueError):
            b.replay(self.test[0], replace(raw["original"][0], actions=(0,)))

    def test_sampling_does_not_depend_on_block_size(self):
        actor = b.UniformPolicy()
        first = b.evaluate(actor, self.test, "original", namespace="stable", block=1)
        second = b.evaluate(actor, self.test, "original", namespace="stable", block=4)
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "six finite"):

            class Invalid:
                def logits(self, batch):
                    return [[float("nan")] * 6 for _ in batch]

            b.evaluate(Invalid(), self.test, "original", namespace="invalid")


if __name__ == "__main__":
    unittest.main()
