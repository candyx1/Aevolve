"""CPU checks for reusable payload and export components, without a coordinator."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from Aevolve.core.identity import code_identity
from Aevolve.core.io import atomic_json, file_hash, read
from Aevolve.evaluation.payloads import PROTOCOL, build_payload, verify_payload
from Aevolve.training.exports import INFERENCE_MARKER
from Aevolve.training.publication import publish_export


class PayloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "model"
        atomic_json(self.model / "config.json", {})
        (self.model / "model.safetensors").write_bytes(b"metadata fixture")
        self.questions = self.root / "questions.json"
        self.rows = [dict(question_id="q", cohort="arm", problem="Compute 1+1.")]
        atomic_json(self.questions, self.rows)
        self.point = dict(label="arm_E1_difficulty", arm="arm", epoch=1, kind="difficulty")

    def payload(self):
        return build_payload(self.point, self.model, self.questions, self.root / "output")

    def test_payload_reuses_source_identity_and_binds_optional_export(self):
        receipt = self.root / "export.json"
        atomic_json(receipt, dict(model="fixture"))
        before = deepcopy(self.point)
        payload = build_payload(
            self.point, self.model, self.questions, self.root / "output", export_receipt=receipt
        )
        self.assertEqual(verify_payload(payload), self.rows)
        self.assertEqual(payload["export_receipt_sha256"], file_hash(receipt))
        self.assertEqual(payload["execution_protocol"], PROTOCOL)
        self.assertEqual(self.point, before)
        self.assertFalse((self.root / "output").exists())
        # Preserve the previous coordinator's path keys and hashing algorithm.
        package = Path(__file__).resolve().parents[1] / "src/Aevolve"
        previous = {p.relative_to(package).as_posix(): file_hash(p) for p in sorted(package.rglob("*.py"))}
        self.assertEqual(payload["code_identity"], previous)

    def test_changed_source_protocol_model_or_question_binding_is_rejected(self):
        payload = self.payload()
        for changes, message in [
            (dict(execution_protocol="old"), "protocol"),
            (dict(code_identity={}), "source identity"),
            (dict(model_identity="other"), "Model identity"),
            (dict(source_sha256={}), "must be bound"),
            (dict(kind="utility"), "point kind"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                verify_payload(dict(payload, **changes))
        atomic_json(self.questions, [dict(self.rows[0], problem="Changed")])
        with self.assertRaisesRegex(ValueError, "Payload source changed"):
            verify_payload(payload)

    def test_rebuilt_payload_still_rejects_duplicate_questions_and_wrong_benchmark(self):
        atomic_json(self.questions, self.rows * 2)
        with self.assertRaisesRegex(ValueError, "duplicate questions"):
            verify_payload(self.payload())
        atomic_json(self.questions, self.rows)
        self.point["kind"] = "benchmark"
        with self.assertRaisesRegex(ValueError, "MATH500"):
            verify_payload(self.payload())

    def test_package_source_additions_edits_and_removals_change_identity(self):
        root = self.root / "source"
        root.mkdir()
        source = root / "module.py"
        source.write_text("original")
        initial = code_identity(root)
        (root / "runtime.json").write_text("ignored runtime data")
        self.assertEqual(code_identity(root), initial)
        source.write_text("changed")
        self.assertNotEqual(code_identity(root), initial)
        source.write_text("original")
        extra = root / "other.py"
        extra.write_text("added")
        self.assertNotEqual(code_identity(root), initial)
        extra.unlink()
        self.assertEqual(code_identity(root), initial)
        source.unlink()
        self.assertEqual(code_identity(root), {})

    def test_payload_verification_and_publication_import_without_protocol_or_optional_runtime(self):
        source = Path(__file__).resolve().parents[1] / "src"
        code = """
import importlib.abc
import sys
class BlockCoordinator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'Aevolve.protocols' or fullname.startswith('Aevolve.protocols.'):
            raise AssertionError('Reusable component imported a coordinator: ' + fullname)
sys.meta_path.insert(0, BlockCoordinator())
from Aevolve.evaluation.payloads import build_payload, verify_payload
from Aevolve.training.publication import publish_export
from Aevolve.core.io import read
assert verify_payload(read(sys.argv[1]))
assert not {'torch', 'transformers', 'pydantic', 'httpx', 'numpy', 'sympy'} & sys.modules.keys()
"""
        path = self.root / "payload.json"
        atomic_json(path, self.payload())
        subprocess.run(
            [sys.executable, "-S", "-c", code, str(path)],
            cwd="/",
            env=dict(os.environ, PYTHONPATH=str(source)),
            check=True,
        )
        # The execution runner needs HTTPX, but must also stay independent of
        # the COMMON coordinator when imported in its execution environment.
        subprocess.run(
            [sys.executable, "-c", code + "\nimport Aevolve.evaluation.runner\n", str(path)],
            cwd="/",
            env=dict(os.environ, PYTHONPATH=str(source)),
            check=True,
        )


class ExportPublicationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "committed-model"
        self.source.mkdir()
        header = json.dumps({"weight": dict(dtype="BF16", shape=[1], data_offsets=[0, 2])}).encode()
        (self.source / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")
        atomic_json(self.source / "config.json", dict(eos_token_id=151643))
        atomic_json(self.source / "tokenizer_config.json", {})
        atomic_json(
            self.source / INFERENCE_MARKER,
            dict(
                format="ENHANCED_BF16_HF_EXPORT_V1",
                run_id="run",
                step=6,
                files={p.name: p.stat().st_size for p in self.source.iterdir()},
            ),
        )
        self.manifest = self.root / "manifest.json"
        self.work = self.root / "training"
        atomic_json(
            self.manifest,
            dict(samples=[{}] * 9, enhanced_run=dict(run_id="run", training_directory=str(self.work))),
        )
        self.commit = self.work / "checkpoint_commits/step_00000006.json"
        atomic_json(self.commit, dict(run_id="run", step=6, inference_path=str(self.source)))
        self.destination = self.root / "exports/arm/E2"
        self.receipt = self.root / "receipts/arm/E2.json"

    def publish(self):
        return publish_export(self.manifest, 6, self.destination, self.receipt, epoch=2)

    def test_publication_is_idempotent_and_common_epoch_mapping_is_preserved(self):
        from Aevolve.protocols.common.pipeline import promote_export
        from Aevolve.protocols.common.spec import StudySpec

        spec = StudySpec(
            "fixture",
            self.root,
            self.root,
            ("arm",),
            (2,),
            0,
            "base",
            self.root / "baseline",
            "published_point",
            self.root / "questions.json",
            self.root / "scratch",
        )
        atomic_json(spec.manifest_path("arm"), read(self.manifest))
        value = promote_export(spec, "arm", 2)
        self.assertEqual((value["epoch"], value["step"]), (2, 6))
        self.assertEqual(value, promote_export(spec, "arm", 2))
        self.assertEqual(value["weights"][0]["sha256"], file_hash(self.source / "model.safetensors"))
        self.assertEqual(
            (self.destination / "model.safetensors").read_bytes(),
            (self.source / "model.safetensors").read_bytes(),
        )

    def test_publication_rejects_foreign_commit_or_wrong_step_before_copy(self):
        original = read(self.commit)
        for changes in (dict(run_id="foreign"), dict(step=7)):
            atomic_json(self.commit, dict(original, **changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "another run or step"):
                self.publish()
            self.assertFalse(self.destination.exists())
            self.assertFalse(self.receipt.exists())

    def test_publication_preserves_unreceipted_or_interrupted_outputs(self):
        for output, message in [
            (self.destination, "Unreceipted"),
            (self.destination.with_name("E2.copying"), "Interrupted"),
        ]:
            output.mkdir(parents=True)
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve")
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, message):
                self.publish()
            self.assertEqual(sentinel.read_text(), "preserve")
            self.assertFalse(self.receipt.exists())
            sentinel.unlink()
            output.rmdir()

    def test_published_weights_are_rehashed_even_if_size_and_mtime_match(self):
        self.publish()
        weight = self.destination / "model.safetensors"
        before = weight.stat()
        data = weight.read_bytes()
        weight.write_bytes(data[:-2] + b"\1\1")
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "weight changed"):
            self.publish()


if __name__ == "__main__":
    unittest.main()
