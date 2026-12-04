"""Checks for scripts/prepare_frozen_batch.py on a fake project, without training."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("frozen_batch", ROOT / "scripts/prepare_frozen_batch.py")
frozen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frozen)


class FrozenBatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_frozen_batch_")
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        self.root = base / "project"
        (self.root / "src/models").mkdir(parents=True)
        (self.root / "src/train.py").write_text("print('train')\n")
        (self.root / "src/models/encoder.py").write_text("WIDTH = 64\n")
        data = self.root / "data/gsl"
        data.mkdir(parents=True)
        for name in ("train", "val", "test", "class_ids"):
            (data / f"{name}.csv").write_text(f"gsl,{name}\n")
        template = {"save": None, "seed": 4200, "num_pose_points": 543, "max_steps": 40000,
                    "joint_indices_file": None, "skeleton_encoder": "gru",
                    "train_csv": "data/gsl/train.csv", "val_csv": "data/gsl/val.csv",
                    "class_id_csv": "data/gsl/class_ids.csv"}
        (self.root / "configs").mkdir()
        (self.root / "configs/template.yaml").write_text(yaml.safe_dump(template))
        (self.root / "analysis").mkdir()
        (self.root / "analysis/selector.json").write_text(json.dumps({"ranking": list(range(543))[::-1]}))
        self.existing = base / "outputs/stage1_baseline"
        (self.existing / "checkpoints").mkdir(parents=True)
        (self.existing / "checkpoints/epoch=9-step=10-val_loss=1.0-val_acc=0.5.ckpt").write_text("x")
        self.output = base / "outputs/batch"
        self.batch = self.root / "analysis/frozen"

    def spec(self, runs):
        path = Path(self.directory.name) / "spec.json"
        path.write_text(json.dumps({"batch_name": "gru_stage2_test", "purpose": "unit test", "runs": runs}))
        return path

    def runs(self):
        return [
            {"name": "top10_seed4200", "corpus": "gsl", "source": "configs/template.yaml",
             "overrides": {"seed": 4200, "test_csv": "data/gsl/test.csv", "test_checkpoint": None},
             "subset": list(range(542, 532, -1)), "subset_source": "analysis/selector.json#ranking[:10]",
             "mode": "train_test"},
            {"name": "full_seed4200", "corpus": "gsl", "source": "configs/template.yaml",
             "overrides": {"test_csv": "data/gsl/test.csv", "test_checkpoint": None}, "subset": None,
             "mode": "test", "existing_save": str(self.existing)},
        ]

    def prepare(self, runs=None):
        return frozen.prepare(self.spec(runs or self.runs()), self.batch, self.output, root=self.root)

    def test_train_test_and_test_runs_get_the_expected_configs(self):
        manifest = self.prepare()
        trained, tested = manifest["runs"]
        config = yaml.safe_load((self.root / trained["config"]).read_text())
        self.assertEqual(config["num_pose_points"], 10)
        self.assertEqual(json.loads((self.root / config["joint_indices_file"]).read_text()), list(range(533, 543)))
        self.assertEqual(config["save"], str(self.output / "gsl/top10_seed4200"))
        self.assertLessEqual(set(trained["changed_keys"]), frozen.ALLOWED)
        self.assertEqual(yaml.safe_load((self.root / tested["config"]).read_text())["save"], str(self.existing))
        self.assertEqual(tested["tested_checkpoints"], ["epoch=9-step=10-val_loss=1.0-val_acc=0.5.ckpt"])
        lines = (self.batch / "configs_gsl.txt").read_text().splitlines()
        self.assertEqual([line.split("\t")[2] for line in lines], ["train_test", "test"])
        self.assertIn("analysis/selector.json", manifest["input_sha256"])

    def test_missing_test_checkpoint_key_can_be_set_explicitly(self):
        runs = self.runs()
        for run in runs:
            run["overrides"]["test_checkpoint"] = None
        manifest = self.prepare(runs)
        for run in manifest["runs"]:
            config = yaml.safe_load((self.root / run["config"]).read_text())
            self.assertIn("test_checkpoint", config)
            self.assertIsNone(config["test_checkpoint"])

    def test_missing_test_checkpoint_is_rejected_before_any_training_or_output(self):
        runs = self.runs()
        del runs[0]["overrides"]["test_checkpoint"]
        with self.assertRaisesRegex(ValueError, "explicit test_checkpoint"):
            self.prepare(runs)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.batch.exists())

    def test_training_only_needs_no_test_split_and_cannot_carry_one(self):
        runs = self.runs()[:1]
        runs[0]["mode"] = "train"
        with self.assertRaisesRegex(ValueError, "validation-only"):
            self.prepare(runs)
        runs[0]["overrides"].pop("test_csv")
        runs[0]["overrides"].pop("test_checkpoint")
        manifest = self.prepare(runs)
        run = manifest["runs"][0]
        config = yaml.safe_load((self.root / run["config"]).read_text())
        self.assertNotIn("test_csv", config)
        self.assertEqual(run["mode"], "train")
        self.assertTrue((self.batch / "configs_gsl.txt").read_text().rstrip().endswith("\ttrain"))

    def test_additional_graph_and_reference_inputs_are_hashed_and_verified(self):
        graph = self.root / "configs/graph.json"
        graph.write_text("{}")
        spec_path = self.spec(self.runs())
        spec = json.loads(spec_path.read_text())
        spec["extra_inputs"] = ["configs/graph.json"]
        spec_path.write_text(json.dumps(spec))
        manifest = frozen.prepare(spec_path, self.batch, self.output, root=self.root)
        run = manifest["runs"][0]
        frozen.verify(self.batch, run["config"], root=self.root)
        graph.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "Input changed"):
            frozen.verify(self.batch, run["config"], root=self.root)

    def launch_train_only(self, list_mode="train"):
        (self.root / "src/train.py").write_text(
            "import sys\nprint('EXECUTED_MODE=' + sys.argv[-1])\n")
        runs = self.runs()[:1]
        runs[0]["mode"] = "train"
        runs[0]["overrides"].pop("test_csv")
        runs[0]["overrides"].pop("test_checkpoint")
        self.prepare(runs)
        path = self.batch / "configs_gsl.txt"
        columns = path.read_text().strip().split("\t")
        columns[2] = list_mode
        path.write_text("\t".join(columns) + "\n")
        commands = self.root / "stub_commands"
        commands.mkdir()
        for name, source in (("scontrol", "#!/bin/sh\nexit 0\n"),
                             ("nvidia-smi", "#!/bin/sh\nexit 0\n"),
                             ("srun", '#!/bin/sh\nexec "$@"\n')):
            path = commands / name
            path.write_text(source)
            path.chmod(0o755)
        environment = dict(os.environ, ASL_PYTHON=sys.executable, SLURM_SUBMIT_DIR=str(self.root),
                           SLURM_ARRAY_TASK_ID="0", SLURM_ARRAY_JOB_ID="12345",
                           PATH=str(commands) + os.pathsep + os.environ["PATH"])
        return subprocess.run(["bash", str(ROOT / "sbatch/run_frozen_batch.sh"), str(self.batch),
                               str(self.batch / "configs_gsl.txt")],
                              capture_output=True, text=True, env=environment)

    def test_train_only_launcher_never_calls_test_or_real_slurm_commands(self):
        completed = self.launch_train_only()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.count("EXECUTED_MODE=TRAIN"), 1)
        self.assertNotIn("EXECUTED_MODE=TEST", completed.stdout)

    def test_changed_list_mode_is_rejected_before_any_train_or_test_invocation(self):
        completed = self.launch_train_only("train_test")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("disagrees with manifest mode", completed.stderr)
        self.assertNotIn("EXECUTED_MODE=", completed.stdout)

    def test_verifier_requires_any_supplied_dispatch_mode_to_match_manifest(self):
        manifest = self.prepare()
        for run in manifest["runs"]:
            for mode in frozen.MODES:
                if mode == run["mode"]:
                    self.assertEqual(frozen.verify(self.batch, run["config"], self.root, mode)["mode"], mode)
                else:
                    with self.assertRaisesRegex(ValueError, "disagrees with manifest mode"):
                        frozen.verify(self.batch, run["config"], self.root, mode)

    def test_disallowed_overrides_missing_test_split_and_untestable_runs_are_rejected(self):
        runs = self.runs()
        runs[0]["overrides"]["max_steps"] = 10
        with self.assertRaisesRegex(ValueError, "not allowed"):
            self.prepare(runs)
        runs = self.runs()
        del runs[0]["overrides"]["test_csv"]
        with self.assertRaisesRegex(ValueError, "needs test_csv"):
            frozen.prepare(self.spec(runs), self.root / "analysis/b2", self.output, root=self.root)
        runs = self.runs()
        runs[1]["existing_save"] = str(Path(self.directory.name) / "missing")
        with self.assertRaisesRegex(ValueError, "No validation checkpoints"):
            frozen.prepare(self.spec(runs), self.root / "analysis/b3", self.output, root=self.root)
        # Failed preparations write nothing, so a corrected spec can still be prepared.
        self.assertFalse((self.root / "data/region_subsets/gru_stage2_test").exists())
        self.assertFalse((self.root / "configs/acl2027/gru_stage2_test").exists())
        self.assertEqual(len(self.prepare()["runs"]), 2)

    def test_already_tested_directory_is_not_tested_again(self):
        (self.existing / "predictions").mkdir()
        with self.assertRaisesRegex(FileExistsError, "Already tested"):
            self.prepare()

    def test_verify_detects_changed_subset_runtime_and_checkpoints(self):
        manifest = self.prepare()
        trained, tested = manifest["runs"]
        self.assertEqual(frozen.verify(self.batch, trained["config"], root=self.root)["mode"], "train_test")
        subset = self.root / trained["joint_indices_file"]
        original = subset.read_text()
        subset.write_text(json.dumps(list(range(10))))
        with self.assertRaisesRegex(ValueError, "Subset changed"):
            frozen.verify(self.batch, trained["config"], root=self.root)
        subset.write_text(original)
        (self.existing / "checkpoints/epoch=19-step=20-val_loss=0.9-val_acc=0.6.ckpt").write_text("y")
        with self.assertRaisesRegex(ValueError, "Checkpoints to test changed"):
            frozen.verify(self.batch, tested["config"], root=self.root)
        runtime = self.batch / "runtime/src/train.py"
        runtime.write_text("print('changed')\n")
        with self.assertRaisesRegex(ValueError, "Frozen runtime changed"):
            frozen.verify(self.batch, trained["config"], root=self.root)

    def test_frozen_copy_verifies_from_the_project_root_and_never_reuses_outputs(self):
        manifest = self.prepare()
        result = subprocess.run([sys.executable, "-B", str(self.batch / "runtime/prepare_frozen_batch.py"),
                                 "verify", "--batch", str(self.batch), "--config", manifest["runs"][0]["config"]],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-400:])
        with self.assertRaises(FileExistsError):
            frozen.prepare(self.spec(self.runs()), self.root / "analysis/other", self.output, root=self.root)


if __name__ == "__main__":
    unittest.main()
