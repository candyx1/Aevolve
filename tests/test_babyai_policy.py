"""Optional CPU contracts for likelihood mass, attention adapters and actual optimizer steps."""

import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from Aevolve.babyai import Course, Layout, action_loss, build_pool, materialize, tiny_policy, train_course
from Aevolve.babyai.policy import add_attention_adapters


@unittest.skipUnless(find_spec("torch"), "Install torch for the optimizer contracts")
class PolicyTests(unittest.TestCase):
    def test_all_admissible_first_moves_receive_mass(self):
        import torch

        scores = torch.zeros((2, 6), requires_grad=True)
        loss = action_loss(scores, [(0,), (2, 3)])
        self.assertAlmostEqual(float(loss.detach()), (math.log(6) + math.log(3)) / 2, places=5)
        loss.backward()
        self.assertLess(scores.grad[1, 2].item(), 0)
        self.assertLess(scores.grad[1, 3].item(), 0)
        self.assertGreater(scores.grad[1, 1].item(), 0)
        for invalid in ([], [(0,), ()], [(0,), (6,)], [(0,), (2, 2)]):
            with self.assertRaises(ValueError):
                action_loss(scores, invalid)

    def test_attention_adapters_freeze_base_and_preserve_initial_scores(self):
        import torch
        from torch import nn

        model = nn.Module()
        model.language = nn.Module()
        model.language.self_attn = nn.Module()
        model.vision = nn.Module()
        model.vision.self_attn = nn.Module()
        for branch in (model.language, model.vision):
            for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(branch.self_attn, kind, nn.Linear(5, 7))
        x = torch.randn(2, 5)
        expected = model.language.self_attn.q_proj(x).detach()
        add_attention_adapters(model, rank=2, alpha=4)
        actual = model.language.self_attn.q_proj(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        tuned = [name for name, param in model.named_parameters() if param.requires_grad]
        self.assertEqual(len(tuned), 8)
        self.assertTrue(all(name.startswith("language.") and name.endswith((".a", ".b")) for name in tuned))
        self.assertGreater(model.language.self_attn.q_proj.b.grad.abs().sum().item(), 0)

    @unittest.skipUnless(find_spec("minigrid"), "Install the native MiniGrid extras")
    def test_actual_cpu_update_and_weights_roundtrip(self):
        import torch

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        layout = Layout("open", 0)
        items = build_pool([layout])[layout.id].ordinary[:2]
        course = Course("hard", (items,), (layout.id,), ())
        actor = tiny_policy(seed=19)
        obs = [materialize(item) for item in items]
        initial = actor.logits(obs)
        trace = train_course(actor, course, lr=0.001, microbatch=1)
        self.assertTrue(math.isfinite(trace[0]["loss"]) and trace[0]["gradient_norm"] > 0)
        self.assertNotEqual(initial, actor.logits(obs))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            actor.save(path)
            reloaded = tiny_policy(seed=3).restore(path)
            self.assertEqual(actor.logits(obs), reloaded.logits(obs))
            with self.assertRaises(FileExistsError):
                actor.save(path)


if __name__ == "__main__":
    unittest.main()
