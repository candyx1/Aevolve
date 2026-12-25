"""CPU regression fixtures for shared study tools; no GPUs or model calls."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from Aevolve import __file__ as package_file
from Aevolve.core.io import file_hash
from Aevolve.evaluation.records import check_records
from Aevolve.evaluation.summary import summary
from Aevolve.orchestration.inspection import local_process, plan, staging_phases, status
from Aevolve.protocols.common.spec import StudySpec, load_spec


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = StudySpec(
            "fixture",
            self.root / "run",
            self.root / "storage",
            ("arm",),
            (1,),
            4,
            "baseline",
            self.root / "baseline",
            "published_point",
            self.root / "benchmarks.json",
            self.root / "scratch",
        )
        self.questions = [
            dict(question_id=f"{cohort}_{i}", cohort=cohort)
            for cohort, n in [("math500", 500), ("omni600", 600)]
            for i in range(n)
        ]
        write(self.spec.benchmark_questions, self.questions)
        write(
            self.spec.run_root / "initial_checkpoint_audit.json",
            dict(model_identity="model", initial_epoch=4),
        )
        self.publish(self.spec.baseline_directory, "baseline", "initial", 0)

    def records(self, label):
        return [
            dict(
                question_id=q["question_id"],
                cohort=q["cohort"],
                stream="measurement",
                seed_index=seed,
                correct=(q["cohort"] == "math500"),
                label=label,
                model_identity="model",
            )
            for q in self.questions
            for seed in range(8, 16)
        ]

    def publish(self, folder, label, arm, epoch):
        payload = dict(
            label=label,
            arm=arm,
            epoch=epoch,
            kind="benchmark",
            questions=str(self.spec.benchmark_questions),
            model_identity="model",
            source_sha256={str(self.spec.benchmark_questions): file_hash(self.spec.benchmark_questions)},
        )
        if arm != "initial":
            export = self.spec.run_root / "export_receipts" / arm / f"E{epoch}.json"
            write(export, dict(model_identity="model"))
            payload["export_receipt_sha256"] = file_hash(export)
        write(folder / "payload.json", payload)
        rows = self.records(label)
        p = folder / "main/graded_records.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(folder / "scores.json", [])
        write(folder / "replay_receipt.json", dict(status="PASS_16_EXACT_TOKEN_REPLAY"))
        write(
            folder / "actual_wire_audit.json", dict(status="PASS_ALL_ACTUAL_HTTP_BODIES_ROUTES_AND_TOKEN_IDS")
        )
        write(
            folder / "complete.json",
            dict(
                status="COMPLETE",
                observations=len(rows),
                payload_sha256=file_hash(folder / "payload.json"),
                graded_records_sha256=file_hash(p),
                scores_sha256=file_hash(folder / "scores.json"),
            ),
        )

    def test_one_config_builds_every_point_and_phase_dependency(self):
        spec = deepcopy(self.spec)
        object.__setattr__(spec, "arms", ("a", "b", "c", "d"))
        object.__setattr__(spec, "epochs", (1, 2, 3, 4, 8, 10))
        result = plan(spec)
        self.assertEqual(result["expected_points"], 48)
        self.assertEqual(result["expected_phases"], 96)
        self.assertFalse(result["executable"])
        self.assertEqual(len({p["label"] for p in result["points"]}), 48)
        self.assertEqual(result["points"][0]["phases"][1]["min_gpus"], 2)
        self.assertTrue(result["points"][0]["phases"][1]["requires"][0].endswith("/raw_complete.json"))

    def test_complete_marker_required_and_no_final_completion_claim(self):
        label = "arm_E1_benchmark"
        folder = self.spec.storage_root / "evaluation" / label
        self.publish(folder, label, "arm", 1)
        result = summary(self.spec)
        self.assertEqual(len(result["verified_points"]), 1)
        self.assertEqual(result["missing_points"], ["arm_E1_difficulty"])
        self.assertFalse(result["final_scientific_report"])
        self.assertAlmostEqual(result["benchmark_scores"][1]["scores"]["ALL"], 500 / 1100)
        (folder / "complete.json").unlink()
        result = summary(self.spec)
        self.assertEqual(result["verified_points"], [])
        self.assertEqual(status(self.spec)["published_marker_count"], 0)

    def test_published_record_tampering_rejected(self):
        label = "arm_E1_benchmark"
        folder = self.spec.storage_root / "evaluation" / label
        self.publish(folder, label, "arm", 1)
        with (folder / "main/graded_records.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "Changed published file"):
            summary(self.spec, [label])

    def test_missing_replay_rejected(self):
        label = "arm_E1_benchmark"
        folder = self.spec.storage_root / "evaluation" / label
        self.publish(folder, label, "arm", 1)
        write(folder / "replay_receipt.json", dict(status="PENDING"))
        with self.assertRaisesRegex(ValueError, "replay"):
            summary(self.spec, [label])

    def test_foreign_study_export_rejected_even_when_row_hashes_are_valid(self):
        label = "arm_E1_benchmark"
        folder = self.spec.storage_root / "evaluation" / label
        self.publish(folder, label, "arm", 1)
        write(self.spec.run_root / "export_receipts/arm/E1.json", dict(model_identity="foreign-study"))
        with self.assertRaisesRegex(ValueError, "Export differs"):
            summary(self.spec, [label])

    def test_trial_coverage_duplicate_label_model_and_cohort_checks(self):
        rows = self.records("point")
        for mutate, message in [
            (lambda r: r.pop(), "logical trials"),
            (lambda r: r.append(deepcopy(r[0])), "logical trials"),
            (lambda r: r[0].update(model_identity="other"), "model identities"),
            (lambda r: r[0].update(cohort="utility500"), "cohort"),
            (lambda r: r[0].update(correct=1), "boolean"),
            (lambda r: r[0].update(label="other"), "label"),
        ]:
            changed = deepcopy(rows)
            mutate(changed)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check_records(changed, self.questions, label="point", model_identity="model")

    def test_calibration_and_measurement_are_separate(self):
        questions = [dict(question_id="q", cohort="arm")]
        rows = [
            dict(question_id="q", cohort="arm", stream=stream, seed_index=seed, correct=True)
            for stream, seeds in [("calibration", range(8)), ("measurement", range(8, 16))]
            for seed in seeds
        ]
        check_records(rows, questions, difficulty=True)
        with self.assertRaisesRegex(ValueError, "logical trials"):
            check_records(rows[:8], questions, difficulty=True)

    def test_repeat_progress_does_not_require_main_status(self):
        root = self.root / "staging"
        write(root / "label/repeat/status.json", dict(updated_at=5))
        result = staging_phases(root)
        self.assertEqual(result["label"]["latest_phase"], "repeat")
        write(root / "label/main/status.json", dict(updated_at=2))
        self.assertEqual(staging_phases(root)["label"]["latest_phase"], "repeat")

    def test_remote_or_unqualified_pids_are_not_checked_locally(self):
        self.assertIsNone(local_process(dict(pid=os.getpid()))["alive"])
        self.assertIsNone(local_process(dict(pid=os.getpid(), host="not-this-host"))["alive"])
        tail = (Path("/proc") / str(os.getpid()) / "stat").read_text().rsplit(")", 1)[1].split()
        record = dict(pid=os.getpid(), uid=os.getuid(), start_ticks=tail[19], host=socket.gethostname())
        self.assertTrue(local_process(record)["alive"])
        record["start_ticks"] = "wrong"
        self.assertFalse(local_process(record)["alive"])

    def test_existing_baseline_requires_same_source_hash_in_both_receipts(self):
        spec = deepcopy(self.spec)
        object.__setattr__(spec, "baseline_mode", "historical_common368_e1")
        p = spec.baseline_directory / "main/graded_records.jsonl"
        digest = file_hash(p)
        write(
            spec.baseline_directory / "main/complete.json",
            dict(grading_complete=True, graded_records_sha256=digest, trials=8800),
        )
        for name, state in [
            ("baseline_final_reuse_audit.json", "PASS_128_HISTORICAL_MATCH_AND_16_EXACT_REPLAY"),
            (
                "baseline_cross_allocation_token_receipt.json",
                "PASS_ALL128_REQUESTS_AND_EXACT_GENERATED_TOKENS",
            ),
        ]:
            write(spec.run_root / name, dict(status=state, source_graded_records_sha256=digest))
        self.assertTrue(summary(spec, [])["historical_baseline_reused"])
        write(
            spec.run_root / "baseline_final_reuse_audit.json",
            dict(
                status="PASS_128_HISTORICAL_MATCH_AND_16_EXACT_REPLAY", source_graded_records_sha256="other"
            ),
        )
        with self.assertRaisesRegex(ValueError, "reuse receipt"):
            summary(spec, [])


class ConfigTests(unittest.TestCase):
    def test_cli_from_other_cwd_is_cpu_only_and_writes_no_run_files(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, PYTHONPATH=str(Path(package_file).resolve().parent.parent))
            command = [
                sys.executable,
                "-m",
                "Aevolve.experiment_core",
                "plan",
                "--config",
                "configs/experiments/common368_e4.json",
            ]
            result = subprocess.run(command, cwd=d, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["expected_points"], 48)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_explicit_workspace_controls_relative_paths_from_any_cwd(self):
        source = Path(__file__).parents[1] / "configs/experiments/common368_e4.json"
        with tempfile.TemporaryDirectory() as d:
            workspace = Path(d)
            write(workspace / "study.json", json.loads(source.read_text()))
            spec = load_spec("study.json", repository=workspace)
            self.assertEqual(
                spec.run_root, workspace / "artifacts/common368_e4_fourarm_state_difficulty_20261027_v1"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "Aevolve.experiment_core",
                    "plan",
                    "--config",
                    "study.json",
                    "--workspace",
                    str(workspace),
                ],
                cwd="/",
                env=dict(os.environ, PYTHONPATH=str(Path(package_file).resolve().parent.parent)),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(result.stdout)["expected_points"], 48)

    def test_two_profiles_share_one_implementation_and_paths_ignore_cwd(self):
        one = load_spec("configs/experiments/common368_e1.json")
        four = load_spec("configs/experiments/common368_e4.json")
        self.assertEqual(one.expected_points, four.expected_points)
        self.assertNotEqual(one.initial_epoch, four.initial_epoch)
        self.assertNotEqual(one.run_root, four.run_root)

    def test_unsupported_scope_generation_and_ambiguous_matrix_rejected(self):
        source = Path(__file__).parents[1] / "configs/experiments/common368_e4.json"
        original = json.loads(source.read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            for values in [
                dict(benchmarks={"math500": 500, "omni600": 600, "utility500": 500}),
                dict(generation_policy="disable_demos"),
                dict(arms=["a", "a"]),
                dict(epochs=[True]),
                dict(epochs=[4, 1]),
                dict(typo="unknown"),
                dict(arms=["../../other"]),
            ]:
                write(path, dict(original, **values))
                with self.subTest(values=values), self.assertRaises(ValueError):
                    load_spec(path)
            write(path, [])
            with self.assertRaisesRegex(ValueError, "schema"):
                load_spec(path)


if __name__ == "__main__":
    unittest.main()
