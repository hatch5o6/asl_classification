"""Validate pilot isolation and launch prerequisites without training or GPUs."""

from copy import deepcopy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("first_gru_pilot", ROOT / "scripts/run_gru_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class GRUPilotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_gru_pilot_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "data/gsl"
        self.data.mkdir(parents=True)
        self.skeletons = []
        for index in range(3):
            path = self.root / f"clip_{index}.npy"
            values = np.arange(5 * 543 * 4, dtype=np.float32).reshape(5, 543, 4) + 1
            np.save(path, values + index)
            self.skeletons.append(path)
        self.write_split("train", [(0, 0), (1, 1)])
        self.write_split("val", [(2, 1)])
        with (self.data / "class_ids.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("ClassId", "TR", "EN"))
            writer.writerows(((0, "zero", "zero"), (1, "one", "one")))
        self.bundle = self.root / "bundle"
        self.output = self.root / "output"

    def write_split(self, name, entries):
        with (self.data / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("rgb_path", "depth_path", "skel_path", "label"))
            writer.writerows(("", "", str(self.skeletons[index]), label) for index, label in entries)

    def prepare(self):
        return pilot.prepare(self.bundle, self.root, self.output)

    def test_templates_are_matched_and_contain_no_test_split(self):
        configs = {name: yaml.safe_load((ROOT / f"configs/acl2027/gru_gsl_pilot_{name}.yaml").read_text())
                   for name in pilot.CONDITIONS}
        pilot.validate_pair(configs)
        for key in ("classifier_dropout", "label_smoothing", "num_frames", "max_steps"):
            changed = deepcopy(configs)
            changed["selector"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.validate_pair(changed)
        for config in configs.values():
            config["test_csv"] = "not_allowed.csv"
        with self.assertRaisesRegex(ValueError, "No test access"):
            pilot.validate_pair(configs)

    def test_bundle_has_frozen_runtime_and_separate_fresh_outputs(self):
        manifest = self.prepare()
        self.assertFalse(self.output.exists())
        self.assertFalse(manifest["test_evaluation"])
        self.assertEqual(pilot.verify_bundle(self.bundle), manifest)
        for relative in ("runtime/src/train.py", "runtime/src/models/lightning_asl.py",
                         "runtime/scripts/run_gru_pilot.py", "runtime/sbatch/run_gru_pilot.sh"):
            self.assertIn(relative, manifest["source_and_input_sha256"])
        saves = []
        for phase, conditions in manifest["configs"].items():
            for name, relative in conditions.items():
                config = yaml.safe_load((self.bundle / relative).read_text())
                self.assertNotIn("test_csv", config)
                self.assertEqual(config["max_steps"], 32 if phase == "smoke" else 40000)
                self.assertEqual(config["joint_pruning"], name == "selector")
                self.assertTrue(Path(config["train_csv"]).is_relative_to(self.bundle))
                saves.append(config["save"])
        self.assertEqual(len(saves), len(set(saves)))

    def test_existing_bundle_and_output_are_not_overwritten(self):
        self.bundle.mkdir()
        marker = self.bundle / "preserve.txt"
        marker.write_text("preserve")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(marker.read_text(), "preserve")
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            pilot.prepare(self.root / "other_bundle", self.root, self.output)
        self.assertFalse((self.root / "other_bundle").exists())

    def test_runtime_and_configuration_changes_invalidate_frozen_bundle(self):
        self.prepare()
        path = self.bundle / "runtime/src/train.py"
        path.write_text(path.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            pilot.verify_bundle(self.bundle)

    def test_real_preprocessing_and_all_input_hashes_are_recorded(self):
        self.prepare()
        report = pilot.preflight(self.bundle)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["split_rows"], {"train": 2, "val": 1})
        self.assertEqual(report["skeleton_files"], 3)
        self.assertEqual(len(report["preprocessed_sample_sha256"]), 3)
        self.assertFalse(report["test_evaluated"])
        inventory = json.loads((self.bundle / "inputs/skeleton_inventory.json").read_text())
        self.assertEqual({item["sha256"] for item in inventory},
                         {pilot.sha256(path) for path in self.skeletons})
        self.assertEqual(pilot.verify_data_preflight(self.bundle), report)
        with self.assertRaises(FileExistsError):
            pilot.preflight(self.bundle)

    def test_split_overlap_is_rejected(self):
        self.write_split("val", [(0, 0)])
        self.prepare()
        with self.assertRaisesRegex(ValueError, "share a skeleton"):
            pilot.preflight(self.bundle)
        self.assertFalse((self.bundle / "state/preflight.passed.json").exists())

    def test_wrong_extraction_layout_is_rejected(self):
        np.save(self.skeletons[1], np.ones((5, 133, 3), dtype=np.float32))
        self.prepare()
        with self.assertRaisesRegex(ValueError, "Unexpected MediaPipe skeleton"):
            pilot.preflight(self.bundle)

    def test_changed_dataset_metadata_is_rejected_after_hashing(self):
        self.prepare()
        pilot.preflight(self.bundle)
        np.save(self.skeletons[0], np.ones((6, 543, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Input metadata changed"):
            pilot.verify_data_preflight(self.bundle)

    def test_training_cannot_start_without_both_gpu_smoke_tests(self):
        self.prepare()
        pilot.preflight(self.bundle)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1):
            with self.assertRaises(FileNotFoundError):
                pilot.run_condition(self.bundle, "baseline", "train")
        self.assertFalse((self.bundle / "state/train_baseline.started.json").exists())
        self.assertFalse(self.output.exists())

    def test_empty_smoke_summary_cannot_unlock_training(self):
        self.prepare()
        pilot.preflight(self.bundle)
        pilot.write_new(self.bundle / "state/smoke.passed.json", {
            "status": "passed", "manifest_sha256": pilot.sha256(self.bundle / "manifest.json"),
            "report_sha256": {}})
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "Smoke test"):
                pilot.run_condition(self.bundle, "baseline", "train")
        self.assertFalse(self.output.exists())


    def test_every_corpus_template_pair_is_matched_and_differs_only_in_splits(self):
        load = lambda corpus, name: yaml.safe_load(
            (ROOT / f"configs/acl2027/gru_{corpus}_pilot_{name}.yaml").read_text())
        for corpus in pilot.CORPORA:
            configs = {name: load(corpus, name) for name in pilot.CONDITIONS}
            pilot.validate_pair(configs)
            for name in pilot.CONDITIONS:
                reference = load("gsl", name)
                changed = {key for key in reference if reference[key] != configs[name][key]}
                with self.subTest(corpus=corpus, condition=name):
                    self.assertLessEqual(changed, {"train_csv", "val_csv", "class_id_csv"})

    def test_seed_override_reaches_every_generated_configuration(self):
        manifest = pilot.prepare(self.bundle, self.root, self.output, corpus="gsl", seed=4201)
        self.assertEqual((manifest["corpus"], manifest["seed"]), ("gsl", 4201))
        for conditions in manifest["configs"].values():
            for relative in conditions.values():
                self.assertEqual(yaml.safe_load((self.bundle / relative).read_text())["seed"], 4201)

    def test_unknown_corpus_is_rejected_before_creating_a_bundle(self):
        with self.assertRaisesRegex(ValueError, "Unknown corpus"):
            pilot.prepare(self.bundle, self.root, self.output, corpus="wlasl")
        self.assertFalse(self.bundle.exists())

    def test_launcher_uses_the_supplied_interpreter_and_no_personal_path(self):
        launcher = ROOT / "sbatch/run_gru_pilot.sh"
        self.assertNotIn("/home/", launcher.read_text())
        (self.bundle / "runtime").mkdir(parents=True)
        record = self.root / "arguments.txt"
        fake = self.root / "fake_python"
        fake.write_text(f'#!/bin/bash\nprintf "%s\\n" "$PWD" "$@" > "{record}"\n')
        fake.chmod(0o755)
        environment = {key: value for key, value in os.environ.items() if key != "ASL_PYTHON"}
        missing = subprocess.run(["bash", str(launcher), str(self.bundle), "preflight"],
                                 env=environment, capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("ASL_PYTHON", missing.stderr)
        self.assertFalse(record.exists())
        subprocess.run(["bash", str(launcher), str(self.bundle), "train", "--condition", "baseline"],
                       env={**environment, "ASL_PYTHON": str(fake)}, check=True)
        self.assertEqual(record.read_text().splitlines(), [
            str(self.bundle / "runtime"), "-B", "scripts/run_gru_pilot.py", "train",
            "--bundle", str(self.bundle), "--condition", "baseline"])

    def test_amp_overflow_is_recorded_when_the_scaler_skips_the_step(self):
        # Mirrors Lightning's 16-mixed order: backward, unscale, hook, step, update.
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 17)
        guard = pilot.OverflowGuard(scaler)
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        model.weight.grad[0, 0] = float("inf")  # stands in for an fp16 overflow
        before = model.weight.detach().clone()
        scaler.unscale_(optimizer)
        nonfinite = [name for name, parameter in model.named_parameters()
                     if not torch.isfinite(parameter.grad).all()]
        self.assertFalse(guard.check(38500, nonfinite))
        scaler.step(optimizer)
        scaler.update()
        guard.confirm()
        self.assertTrue(torch.equal(before, model.weight.detach()))
        self.assertEqual(guard.events, [{
            "step": 38500, "first_parameter": "weight", "nonfinite_parameters": 1,
            "scale_before": 2.0 ** 17, "scale_after": 2.0 ** 16}])
        optimizer.zero_grad()
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        scaler.unscale_(optimizer)
        self.assertTrue(guard.check(38600, []))

    def test_nonfinite_gradients_still_fail_without_a_skipping_scaler(self):
        for scaler in (None, torch.amp.GradScaler("cpu", enabled=False)):
            guard = pilot.OverflowGuard(scaler)
            self.assertTrue(guard.check(100, []))
            with self.assertRaisesRegex(RuntimeError, "Nonfinite unscaled gradient: proj.weight"):
                guard.check(200, ["proj.weight"])

        class StuckScaler:
            def is_enabled(self):
                return True

            def get_scale(self):
                return 1024.0

        guard = pilot.OverflowGuard(StuckScaler())
        self.assertFalse(guard.check(100, ["proj.weight"]))
        with self.assertRaisesRegex(RuntimeError, "did not back off"):
            guard.confirm()
        with self.assertRaisesRegex(RuntimeError, "collapsed"):
            pilot.OverflowGuard(torch.amp.GradScaler("cpu", init_scale=0.5)).check(100, [])


if __name__ == "__main__":
    unittest.main()
