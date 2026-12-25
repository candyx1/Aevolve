"""Run the complete local GRPO loop without network access, model files, or a GPU."""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from Aevolve.training.grpo import GRPOConfig, fit, group_advantages


def read_lines(path):
    return [json.loads(row) for row in Path(path).read_text(encoding="utf-8").splitlines()]


class GroupTests(unittest.TestCase):
    def test_center_and_scale_per_question(self):
        self.assertEqual(group_advantages([3.5] * 4), [0.0] * 4)
        low, high = group_advantages([-1, 1])
        self.assertAlmostEqual(high, 1 / (math.sqrt(2) + 1e-6))
        self.assertEqual(low, -high)
        for values in ([0.0], [1, math.nan], [math.inf, 0]):
            with self.assertRaises(ValueError):
                group_advantages(values)

    def test_invalid_training_settings(self):
        for settings in (
            {"batch_size": 0},
            {"group_size": 1},
            {"max_new_tokens": -1},
            {"top_p": 1.1},
            {"temperature": 0},
            {"learning_rate": math.nan},
            {"kl_coef": -1},
            {"micro_batch_size": 0},
            {"save_every": -1},
            {"update_epochs": 1.5},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                GRPOConfig(**settings)


class Tokenizer:
    # EOS and padding share ID 0. An answer may stop on its very first draw.
    eos_token_id = pad_token_id = 0

    @staticmethod
    def encode(prompt, add_special_tokens):
        return [1] * len(prompt)

    @staticmethod
    def decode(tokens, skip_special_tokens):
        return "".join(("", "p", "a", "b")[i] for i in tokens)


def tiny_model():
    import torch

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(4, 4)
            with torch.no_grad():
                self.table.weight.copy_(
                    torch.tensor(
                        [[0, 0, 0, 0], [-100, -100, 0, 0], [0, -100, -100, -100], [-100, -100, 0, -100]],
                        dtype=torch.float,
                    )
                )

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=self.table(input_ids))

    return TinyPolicy()


def reward(row, response):
    return float(response == row["target"])


ROWS = [dict(question_id="alpha", prompt="x", target="a"), dict(question_id="beta", prompt="xx", target="ba")]


@unittest.skipUnless(find_spec("torch"), "training needs optional torch")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        self.config = GRPOConfig(
            steps=2,
            group_size=8,
            max_new_tokens=4,
            top_p=1.0,
            temperature=1.0,
            learning_rate=0.15,
            micro_batch_size=3,
            seed=8,
            update_epochs=2,
        )

    def test_online_training_updates_actor_and_preserves_frozen_reference(self):
        import torch

        model, reference = tiny_model(), tiny_model()
        initial = model.table.weight.detach().clone()
        result = fit(
            model,
            Tokenizer(),
            ROWS[:1],
            reward,
            self.output,
            config=replace(self.config, clip_ratio=0.05),
            reference_model=reference,
        )
        self.assertTrue(model.training)
        self.assertGreater(model.table.weight[1, 2].item(), initial[1, 2].item())
        self.assertTrue(torch.equal(reference.table.weight, initial))
        self.assertIsNone(reference.table.weight.grad)
        self.assertEqual((result["steps"], result["updates"], result["responses"]), (2, 4, 16))
        self.assertTrue((Path(result["checkpoint"]) / "training_state.pt").is_file())
        rows = read_lines(result["trajectory_path"])
        self.assertEqual(len(rows), 16)
        self.assertEqual([record["epoch"] for record in rows], [1] * 8 + [2] * 8)
        self.assertEqual({row["response"] for row in rows}, {"a", "ba"})
        for row in rows:
            self.assertEqual(row["finish_reason"], "eos")
            self.assertEqual(row["response_tokens"], len(row["response"]) + 1)
            self.assertEqual(row["reward"], reward(ROWS[0], row["response"]))
        metrics = read_lines(self.output / "metrics.jsonl")
        self.assertEqual(len(metrics), 2)
        self.assertGreater(metrics[-1]["kl"], 0.0)
        self.assertGreater(metrics[0]["clip_fraction"], 0.0)

    def test_mask_ignores_prompt_and_padding_but_keeps_the_first_eos(self):
        import torch

        from Aevolve.training.grpo import _pack, _response_logp, _Rollout

        records = [
            _Rollout(torch.tensor(p), torch.tensor(r), torch.zeros(len(r)), {"advantage": a})
            for p, r, a in (([1, 1], [2, 0], 1), ([1], [0], -1), ([1, 1, 1], [3, 2, 0], 0))
        ]
        ids, attention, mask, old, _ = _pack(records, 0)
        self.assertEqual(ids[:, 1:][mask].tolist(), [2, 0, 0, 3, 2, 0])
        self.assertEqual(mask.sum(-1).tolist(), [2, 1, 3])
        self.assertEqual(attention.sum(-1).tolist(), [4, 2, 6])
        actor = tiny_model()
        log_probs = _response_logp(actor, ids, attention, mask, 1.0)
        self.assertEqual(log_probs.numel(), old.numel())
        self.assertTrue(
            torch.allclose(log_probs, torch.tensor([-math.log(2), 0, -100 - math.log(2), -math.log(2), 0, 0]))
        )

    def test_objective_clipping_and_sequence_averaging(self):
        import torch

        from Aevolve.training.grpo import _objective

        logps = torch.full((4,), math.log(8.0), requires_grad=True)
        loss, kl, clipped = _objective(
            logps, torch.zeros(4), None, torch.tensor([1.0, -1.0]), torch.tensor([1, 3]), self.config
        )
        self.assertAlmostEqual(loss.item(), -1.2 + 3.0, places=5)
        self.assertAlmostEqual(clipped.item(), 2.0, places=5)
        self.assertEqual(kl.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(logps.grad, torch.zeros_like(logps)))
        same = torch.zeros(4, requires_grad=True)
        loss, kl, _ = _objective(
            same, same.detach(), torch.full((4,), -1.0), torch.zeros(2), torch.tensor([1, 3]), self.config
        )
        self.assertAlmostEqual(kl.item(), 2 / math.e, places=5)
        self.assertAlmostEqual(loss.item(), self.config.kl_coef * 2 / math.e, places=6)
        loss.backward()
        self.assertTrue((same.grad > 0).all())

    def test_checkpoint_resume_matches_uninterrupted_sampling_and_updates(self):
        import torch

        continuous = tiny_model()
        fit(continuous, Tokenizer(), ROWS, reward, self.output / "continuous", config=self.config)
        resumed, destination = tiny_model(), self.output / "resumed"
        first = fit(
            tiny_model(), Tokenizer(), ROWS, reward, destination, config=replace(self.config, steps=1)
        )
        report = fit(
            resumed,
            Tokenizer(),
            ROWS,
            reward,
            destination,
            config=self.config,
            resume_from=first["checkpoint"],
        )
        self.assertTrue(torch.equal(continuous.table.weight, resumed.table.weight))
        self.assertEqual(
            (self.output / "continuous/trajectories.jsonl").read_bytes(),
            Path(report["trajectory_path"]).read_bytes(),
        )
        self.assertEqual(
            (self.output / "continuous/metrics.jsonl").read_bytes(),
            (destination / "metrics.jsonl").read_bytes(),
        )
        with self.assertRaisesRegex(ValueError, "Log length"):
            fit(
                tiny_model(),
                Tokenizer(),
                ROWS,
                reward,
                destination,
                config=replace(self.config, steps=3),
                resume_from=first["checkpoint"],
            )
        with self.assertRaises(FileExistsError):
            fit(tiny_model(), Tokenizer(), ROWS, reward, destination, config=self.config)

    def test_resume_checks_answers_tests_and_slot_order(self):
        rows = [dict(row, tests=[{"input": "0", "output": "A"}]) for row in ROWS]
        result = fit(
            tiny_model(), Tokenizer(), rows, reward, self.output, config=replace(self.config, steps=1)
        )
        for updated in (
            [dict(rows[0], target="b"), rows[1]],
            list(reversed(rows)),
            [rows[0], dict(rows[1], tests=[{"input": "0", "output": "B"}])],
        ):
            with self.assertRaisesRegex(ValueError, "different rows"):
                fit(
                    tiny_model(),
                    Tokenizer(),
                    updated,
                    reward,
                    self.output,
                    config=self.config,
                    resume_from=result["checkpoint"],
                )
        self.assertEqual(len(read_lines(result["trajectory_path"])), 8)

    def test_identical_reward_has_no_policy_signal_without_kl_and_tails_stay_grouped(self):
        import torch

        actor = tiny_model()
        before = actor.table.weight.detach().clone()
        config = replace(self.config, batch_size=2, kl_coef=0, max_new_tokens=1, save_every=1)
        more = [*ROWS, dict(question_id=3, prompt="xxx", target="ignored")]
        out = fit(actor, Tokenizer(), more, lambda row, answer: 0.25, self.output, config=config)
        traces = read_lines(out["trajectory_path"])
        self.assertEqual(len(traces), 24)
        self.assertTrue(all(r["finish_reason"] == "length" and r["advantage"] == 0 for r in traces))
        self.assertTrue(torch.equal(actor.table.weight, before))
        self.assertTrue((self.output / "checkpoint-000001/policy.pt").exists())
        self.assertEqual({r["question_id"] for r in traces}, {"alpha", "beta", 3})

    def test_nonfinite_reward_and_overlong_prompt_fail_before_update(self):
        import torch

        actor = tiny_model()
        before = actor.table.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "Nonfinite reward"):
            fit(actor, Tokenizer(), ROWS[:1], lambda r, a: float("nan"), self.output, config=self.config)
        with self.assertRaisesRegex(ValueError, "Prompt length"):
            fit(
                actor,
                Tokenizer(),
                ROWS[1:],
                reward,
                self.output,
                config=replace(self.config, max_prompt_tokens=1),
            )
        self.assertTrue(torch.equal(actor.table.weight, before))

    @unittest.skipUnless(find_spec("transformers"), "requires optional transformers")
    def test_tiny_hf_policy_serializes_and_reloads_without_network(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(24)
            actor = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=4,
                    n_positions=10,
                    n_layer=1,
                    n_head=1,
                    n_embd=8,
                    bos_token_id=1,
                    eos_token_id=0,
                    pad_token_id=0,
                )
            )
        config = replace(
            self.config, steps=1, group_size=4, max_new_tokens=3, update_epochs=1, learning_rate=0.001
        )
        result = fit(actor, Tokenizer(), ROWS[:1], reward, self.output, config=config)
        restored = GPT2LMHeadModel.from_pretrained(result["checkpoint"], local_files_only=True)
        self.assertTrue(
            all(
                torch.equal(left, right)
                for left, right in zip(actor.parameters(), restored.parameters(), strict=True)
            )
        )
        result2 = fit(
            restored,
            Tokenizer(),
            ROWS[:1],
            reward,
            self.output,
            config=replace(config, steps=2),
            resume_from=result["checkpoint"],
        )
        self.assertEqual(result2["responses"], 8)


if __name__ == "__main__":
    unittest.main()
