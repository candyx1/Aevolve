import json
import tempfile
import unittest
from pathlib import Path

from Aevolve.training.checkpoints import (
    complete_checkpoint,
    latest_checkpoint,
    retain_checkpoints,
    validate_checkpoint,
)


class FullCheckpointTest(unittest.TestCase):
    def make_checkpoint(self, root, step, important=False):
        path = root / f"checkpoint-{step}"
        path.mkdir()
        for name in [
            "pytorch_model_fsdp.bin",
            "optimizer.bin",
            "scheduler.pt",
            "training_args.bin",
            *[f"rng_state_{r}.pth" for r in range(4)],
        ]:
            (path / name).write_bytes(b"state")
        (path / "trainer_state.json").write_text(json.dumps(dict(global_step=step)))
        complete_checkpoint(
            path, signature="protocol", step=step, world_size=4, important=important, epoch=step / 187
        )
        return path

    def test_latest_ignores_uncommitted_save_and_rejects_changed_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = self.make_checkpoint(root, 25)
            (root / "checkpoint-50").mkdir()
            self.assertEqual(latest_checkpoint(root, "protocol", 4), saved)
            with self.assertRaisesRegex(ValueError, "protocol changed"):
                latest_checkpoint(root, "changed", 4)

    def test_incomplete_file_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = self.make_checkpoint(Path(directory), 25)
            (saved / "rng_state_3.pth").unlink()
            with self.assertRaisesRegex(ValueError, "Missing checkpoint state"):
                validate_checkpoint(saved)

    def test_retention_preserves_important_and_two_latest_rolling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in [25, 50, 75, 94, 100]:
                self.make_checkpoint(root, step, step == 94)
            removed = retain_checkpoints(root, {94}, 2)
            self.assertEqual(len(removed), 2)
            self.assertEqual(
                {p.name for p in root.iterdir()}, {"checkpoint-75", "checkpoint-94", "checkpoint-100"}
            )

    def test_four_point_policy_removes_only_temporary_smoke_states(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in [2, 4, 94, 187]:
                self.make_checkpoint(root, step, step in {94, 187})
            retain_checkpoints(root, {94, 187, 374, 935}, 0)
            self.assertEqual({p.name for p in root.iterdir()}, {"checkpoint-94", "checkpoint-187"})


if __name__ == "__main__":
    unittest.main()
