"""Synthetic CPU checks for fresh-output TEST recovery, never real evaluation."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("gru_test_recovery_runner", ROOT / "scripts/prepare_gru_test_recovery.py")
fixtures = load("gru_test_recovery_fixtures", ROOT / "tests/test_gru_test_recovery.py")


class GRURecoveryRunnerTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.GRUTestRecoveryAuditTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.states = self.fixture.root, self.fixture.states
        split = self.root / "data/test.csv"
        split.write_text("rgb_path,depth_path,skel_path,label\na.mp4,,a.npy,0\nb.mp4,,b.npy,1\n")
        self.fixture.manifest["input_sha256"]["data/test.csv"] = runner.sha256(split)
        self.fixture.bind_manifest()
        report = self.fixture.audit()
        self.report = self.root / "analysis/audit.json"
        self.report.write_text(json.dumps(report))
        self.batch = self.root / "analysis/recovery"
        self.before = self.original_hashes()

    def original_hashes(self):
        return {str(p): runner.sha256(p) for p in self.fixture.outputs.rglob("*") if p.is_file()}

    def prepare(self):
        self.manifest = runner.prepare(self.batch, self.report, runner.sha256(self.report),
                                       sys.executable, self.root, self.states)
        self.digest = runner.sha256(self.batch / "manifest.json")
        return self.manifest

    def verify(self, task=0):
        return runner.verify(self.batch, self.digest, task, self.states)

    def rebind(self):
        (self.batch / "manifest.json").write_text(json.dumps(self.manifest))
        self.digest = runner.sha256(self.batch / "manifest.json")

    def fake_test(self, command, cwd, env, check):
        self.assertEqual(command[-2:], ["-m", "TEST"])
        self.assertEqual(cwd, str(self.root))
        self.assertEqual(env["PYTHONPATH"], str(self.fixture.batch / "runtime/src"))
        config = yaml.safe_load(Path(command[command.index("-c") + 1]).read_text())
        save = Path(config["save"])
        self.assertTrue((save / "checkpoints").is_dir())
        self.assertFalse((save / "predictions").exists())
        predictions = save / "predictions"
        predictions.mkdir()
        stem = Path(config["test_checkpoint"]).name
        (predictions / f"{stem}.predictions.csv").write_text(
            "test_video,label,label_word,prediction,prediction_word\n"
            "a.mp4::::::::a.npy,0,a,1,b\nb.mp4::::::::b.npy,1,b,0,a\n")
        (predictions / f"{stem}.metrics.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0)

    def test_prepare_freezes_six_test_only_configs_without_creating_outputs(self):
        manifest = self.prepare()
        self.assertEqual(len(manifest["runs"]), 6)
        for task, run in enumerate(manifest["runs"]):
            original = yaml.safe_load(Path(run["original_config"]).read_text())
            config = yaml.safe_load(Path(run["config"]).read_text())
            self.assertEqual(config, dict(original, save=run["save"], test_checkpoint=run["checkpoint"]))
            self.assertFalse(Path(run["save"]).exists())
            self.assertEqual(run["command"][-2:], ["-m", "TEST"])
            self.verify(task)
        self.assertEqual(self.before, self.original_hashes())

    def test_stale_evidence_and_existing_batch_are_refused(self):
        self.report.write_text(self.report.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            runner.prepare(self.batch, self.report, "wrong", sys.executable, self.root, self.states)
        self.assertFalse(self.batch.exists())
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_changed_training_evidence_requires_new_audit(self):
        config = Path(json.loads(self.report.read_text())["runs"][0]["original_config"])
        config.write_text(config.read_text() + "# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            self.prepare()
        self.assertFalse(self.batch.exists())

    def test_manifest_runtime_config_and_checkpoint_hash_guards(self):
        self.prepare()
        for target in (self.batch / "manifest.json", self.batch / "runtime/prepare_gru_test_recovery.py",
                       Path(self.manifest["runs"][0]["config"]),
                       Path(self.manifest["runs"][0]["checkpoint"])):
            with self.subTest(target=target):
                original = target.read_bytes()
                target.write_bytes(original + b"changed")
                with self.assertRaisesRegex(ValueError, "Frozen file changed"):
                    self.verify()
                target.write_bytes(original)

    def test_invalid_task_and_non_test_command_are_refused(self):
        self.prepare()
        for task in (-1, 6, True):
            with self.assertRaisesRegex(ValueError, "identity/mode/task"):
                self.verify(task)
        self.manifest["runs"][0]["command"][-1] = "TRAIN"
        self.rebind()
        with self.assertRaisesRegex(ValueError, "only the original TEST"):
            self.verify()

    def test_extra_config_change_is_rejected_even_with_refreshed_config_hash(self):
        self.prepare()
        path = Path(self.manifest["runs"][0]["config"])
        config = yaml.safe_load(path.read_text())
        config["num_frames"] = 64
        path.write_text(yaml.safe_dump(config))
        self.manifest["frozen_sha256"][str(path.relative_to(self.batch))] = runner.sha256(path)
        self.rebind()
        with self.assertRaisesRegex(ValueError, "beyond save/test_checkpoint"):
            self.verify()

    def test_live_original_job_blocks_recovery(self):
        self.prepare()
        job = self.manifest["runs"][0]["original_job_id"]
        self.states[job] = {"state": "RUNNING", "exit_code": None}
        with self.assertRaisesRegex(ValueError, "terminal attempt"):
            self.verify()

    def test_aged_out_terminal_task_uses_accounting_and_expanded_owned_live_queue(self):
        job = "15971148_0"
        accounting = subprocess.CompletedProcess([], 0, stdout=f"{job}|FAILED|1:0\n")
        empty_live = subprocess.CompletedProcess([], 0, stdout="")
        with patch.object(runner.subprocess, "run", side_effect=[accounting, empty_live]) as call:
            states = runner.original_states([job])
        self.assertEqual(states, {job: {"state": "FAILED", "exit_code": "1:0"}})
        live_command = call.call_args_list[1].args[0]
        self.assertIn("--array", live_command)
        self.assertTrue(any(arg.startswith("--user=") for arg in live_command))
        self.assertNotIn("-j", live_command)

    def test_live_state_overrides_failed_accounting_and_scheduler_errors_are_not_swallowed(self):
        job = "15971148_0"
        accounting = subprocess.CompletedProcess([], 0, stdout=f"{job}|FAILED|1:0\n")
        live = subprocess.CompletedProcess([], 0, stdout=f"{job}|RUNNING\n")
        with patch.object(runner.subprocess, "run", side_effect=[accounting, live]):
            states = runner.original_states([job])
        self.assertEqual(states[job], {"state": "RUNNING", "exit_code": None})
        with patch.object(runner.subprocess, "run", side_effect=[
                accounting, subprocess.CalledProcessError(1, ["squeue"])]):
            with self.assertRaises(subprocess.CalledProcessError):
                runner.original_states([job])

    def test_original_predictions_or_existing_new_output_block_without_deletion(self):
        self.prepare()
        original_predictions = self.fixture.first_save() / "predictions/keep.csv"
        original_predictions.write_text("keep")
        with self.assertRaisesRegex(FileExistsError, "Original prediction artifacts"):
            self.verify()
        self.assertEqual(original_predictions.read_text(), "keep")
        original_predictions.unlink()
        Path(self.manifest["runs"][0]["save"]).mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError, "already claimed"):
            self.verify()

    def test_successful_test_uses_original_runtime_and_records_provenance_without_retraining(self):
        self.prepare()
        with patch.object(runner, "original_states", return_value=self.states), \
                patch.object(runner.subprocess, "run", side_effect=self.fake_test) as call:
            runner.run_task(self.batch, self.digest, 0)
        self.assertEqual(call.call_count, 1)
        receipt = json.loads((self.batch / "state/0.completed.json").read_text())
        self.assertEqual(receipt["rows"], 2)
        self.assertFalse(receipt["trained"])
        self.assertEqual(receipt["original_job_id"], "15971148_0")
        self.assertEqual(self.before, self.original_hashes())
        self.assertEqual(list((self.fixture.first_save() / "predictions").iterdir()), [])
        with self.assertRaisesRegex(FileExistsError, "already claimed"):
            self.verify()
        # Other array members can still start after the shared output root exists.
        self.verify(1)

    def test_failed_test_preserves_partial_output_and_cannot_auto_retry(self):
        self.prepare()
        with patch.object(runner, "original_states", return_value=self.states), \
                patch.object(runner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["TEST"])):
            with self.assertRaises(subprocess.CalledProcessError):
                runner.run_task(self.batch, self.digest, 0)
        self.assertTrue((self.batch / "state/0.started.json").exists())
        self.assertFalse((self.batch / "state/0.completed.json").exists())
        self.assertTrue(Path(self.manifest["runs"][0]["save"]).exists())
        with self.assertRaisesRegex(FileExistsError, "already claimed"):
            self.verify()
        self.assertEqual(self.before, self.original_hashes())

    def test_bad_prediction_order_is_not_marked_complete(self):
        self.prepare()

        def wrong_order(*args, **kwargs):
            result = self.fake_test(*args, **kwargs)
            save = Path(self.manifest["runs"][0]["save"])
            path = next((save / "predictions").glob("*.predictions.csv"))
            lines = path.read_text().splitlines()
            path.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
            return result

        with patch.object(runner, "original_states", return_value=self.states), \
                patch.object(runner.subprocess, "run", side_effect=wrong_order):
            with self.assertRaisesRegex(ValueError, "examples/order"):
                runner.run_task(self.batch, self.digest, 0)
        self.assertFalse((self.batch / "state/0.completed.json").exists())


if __name__ == "__main__":
    unittest.main()
