"""CPU integration checks spanning generation, grading, training and analysis."""

import io
import unittest
from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Aevolve.core.io import atomic_json, jsonl, read, write_jsonl
from Aevolve.curriculum import text
from Aevolve.curriculum.cli import main
from Aevolve.curriculum.generators import generate
from Aevolve.curriculum.pool import calibrate, pairs
from Aevolve.curriculum.scoring import compare_scores, grade, render, replay_feedback, score


def quartet():
    return [
        dict(
            question_id=f"q{i}",
            prompt=f"Compute {i}+1",
            answer=str(i + 1),
            source="test",
            source_id="sum",
            version="v1",
            split="train",
            domain="math",
            block="b",
            pair_id=f"pair{i // 2}",
            level="high" if i < 2 else "low",
            side=i % 2,
            decision=str(i == 0),
        )
        for i in range(4)
    ]


def draws(bank):
    for q in bank:
        for draw, response in enumerate((r"\boxed{" + q["answer"] + "}", "unfinished")):
            yield dict(question_id=q["question_id"], sample_index=draw, response=response, prompt_tokens=9)


class GeneratedBanks(unittest.TestCase):
    def test_source_split_and_intended_decision_change(self):
        for domain, n in [("math", 480), ("coding", 960)]:
            with self.subTest(domain=domain):
                rows = list(generate(domain))
                self.assertEqual(Counter(r["split"] for r in rows), dict(train=n, heldout=160))
                train = {q["source_id"] for q in rows if q["split"] == "train"}
                test = {q["source_id"] for q in rows if q["split"] == "heldout"}
                self.assertEqual((len(train), len(test), train & test), (12, 4, set()))
                paired = dict(pairs(rows))
                self.assertEqual(len(paired) * 2, len(rows))
                if domain == "math":
                    # Low labels can cover different final answers.
                    self.assertTrue(
                        any(a["level"] == "low" and a["answer"] != b["answer"] for a, b in paired.values())
                    )
                else:
                    for row in rows:
                        self.assertTrue(
                            {x["input"] for x in row["tests"]}.isdisjoint(
                                x["input"] for x in row["hidden_tests"]
                            )
                        )


class Workflow(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.bank = quartet()
        atomic_json(self.root / "bank.json", self.bank)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()):
            main(list(map(str, args)))

    def test_cli_calibration_and_selection(self):
        bank, answers, scores = (self.root / name for name in ("bank.json", "answers.jsonl", "scores.json"))
        prompts = self.root / "prompts.jsonl"
        self.cli("prompts", "--bank", bank, "--out", prompts)
        self.assertEqual(
            list(jsonl(prompts)), [dict(question_id=q["question_id"], prompt=render(q)) for q in self.bank]
        )
        write_jsonl(answers, draws(self.bank))
        self.cli(
            "score",
            "--bank",
            bank,
            "--answers",
            answers,
            "--purpose",
            "calibration",
            "--k",
            2,
            "--out",
            scores,
        )
        self.cli(
            "select", "--bank", bank, "--scores", scores, "--mode", "matched", "--out", self.root / "courses"
        )
        self.assertEqual(read(self.root / "courses/structure.json"), self.bank[:2])
        self.assertEqual(read(self.root / "courses/low.json"), self.bank[2:])
        self.bank[0]["answer"] = "changed"
        with self.assertRaises(ValueError):
            calibrate(self.bank, read(scores))

    def test_duplicate_missing_and_heldout_draws_are_rejected(self):
        raw = list(draws(self.bank))
        for bad in (raw[:-1], raw + [raw[0]], raw[1:] + [raw[1]]):
            with self.assertRaises(ValueError):
                score(self.bank, bad, purpose="calibration", k=2)
        with self.assertRaises(ValueError):
            score(self.bank, raw, purpose="evaluation", k=2, arm="s", panel="x")
        self.bank[0]["split"] = "heldout"
        with self.assertRaises(ValueError):
            score(self.bank, raw, purpose="calibration", k=2)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_compare_complete_evaluations_and_reject_changed_panels(self):
        held = [dict(q, split="heldout") for q in self.bank]
        scores = [
            score(held, draws(held), purpose="evaluation", k=2, arm=a, panel="math", seed=7)
            for a in ("structure", "difficulty")
        ]
        self.assertEqual(compare_scores(scores, draws=20)["overall"]["pooled"]["pp"], 0)
        scores[1]["bank_hash"] = "other-checks"
        with self.assertRaises(ValueError):
            compare_scores(scores)

    def test_training_scores_never_consult_hidden_cases(self):
        row = dict(
            domain="coding",
            question_id="stdin",
            tests=[{"input": "1", "output": "2"}],
            hidden_tests=[{"input": "4", "output": "8"}],
        )
        with patch(
            "Aevolve.curriculum.scoring.grade_program", return_value={"correct": True, "reason": "passed"}
        ) as judge:
            grade(row, "solution", full=False)
            self.assertEqual(judge.call_args.args[1]["cases"], row["tests"])
            grade(row, "solution", full=True)
            self.assertEqual(len(judge.call_args.args[1]["cases"]), 2)
            judge.return_value = {"reason": "sandbox_unavailable", "correct": False}
            with self.assertRaises(RuntimeError):
                grade(row, "solution", full=True)

    def test_replay_requires_two_sides_and_independent_opposite_pass(self):
        course = [
            dict(
                q,
                domain="coding",
                tests=[dict(input="1", output=str(i))],
                hidden_tests=[dict(input="2", output=str(i))],
            )
            for i, q in enumerate(self.bank[:2])
        ]
        records = [
            dict(
                epoch=1,
                prompt=render(q),
                question_id=q["question_id"],
                sample_index=i,
                reward=1 - i,
                advantage=1 - 2 * i,
                response="answer",
            )
            for q in course
            for i in range(2)
        ]
        with patch(
            "Aevolve.curriculum.scoring.grade_program", return_value={"correct": True, "reason": "passed"}
        ) as judge:
            result = replay_feedback(course, records)
            self.assertEqual((result["with_other_full"], result["both_strict_same_epoch"]), (2, 1))
            self.assertEqual(
                judge.call_args_list[0].args[1]["cases"], course[1]["tests"] + course[1]["hidden_tests"]
            )
            with self.assertRaises(ValueError):
                replay_feedback(course, records[:2])


@unittest.skipUnless(
    all(find_spec(k) for k in ("torch", "transformers", "tokenizers")), "requires train extra"
)
class LocalModel(unittest.TestCase):
    def test_train_reload_and_sample_without_model_downloads(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        with TemporaryDirectory() as work:
            model_path = Path(work) / "tiny"
            tok = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "<pad>": 2, "1": 3}, unk_token="<unk>"))
            tok.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
            )
            tokenizer.save_pretrained(model_path)
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=4,
                    n_embd=8,
                    n_head=1,
                    n_layer=1,
                    n_positions=64,
                    eos_token_id=1,
                    pad_token_id=2,
                    bos_token_id=1,
                )
            )
            model.save_pretrained(model_path)
            course = quartet()[:2]
            result = text.train(
                course,
                model_path,
                Path(work) / "run",
                dict(steps=1, batch_size=2, group_size=2, max_new_tokens=2, device="cpu"),
            )
            self.assertEqual(result["responses"], 4)
            self.assertTrue(all(row["epoch"] == 1 for row in jsonl(result["trajectory_path"])))
            model, tokenizer = text.load(result["checkpoint"], "cpu")
            samples = text.sample(course, model, tokenizer, k=2, seed=0, device="cpu", max_new_tokens=2)
            rng_before = torch.get_rng_state()
            first = next(samples)
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            outputs = [first, *samples]
            self.assertEqual(len(outputs), 4)
            self.assertEqual(len(score(course, outputs, purpose="calibration", k=2)["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
