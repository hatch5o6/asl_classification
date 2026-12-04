"""Checks for the K=10 allocation-versus-identity batch preparation, on a fake project."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("allocation_batch", ROOT / "scripts/prepare_allocation_batch.py")
batch_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch_module)

LEARNED = {"autsl": [481, 501, 502, 503, 504, 505, 509, 513, 517, 521],
           "asl_citizen": [484, 501, 505, 509, 522, 523, 525, 526, 530, 534],
           "gsl": [505, 522, 523, 524, 525, 526, 529, 530, 539, 542]}
HANDS = {"autsl": "left", "asl_citizen": "right", "gsl": "right"}


def region_of(index):
    for region, (lo, hi) in batch_module.REGIONS.items():
        if lo <= index < hi:
            return region


class AllocationBatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_alloc_batch_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "project"
        (self.root / "src/models").mkdir(parents=True)
        (self.root / "src/train.py").write_text("print('train')\n")
        (self.root / "src/models/encoder.py").write_text("WIDTH = 512\n")
        for corpus, source in batch_module.SOURCES.items():
            data = self.root / "data" / corpus
            data.mkdir(parents=True)
            for name in ("train", "val", "test", "class_ids"):
                (data / f"{name}.csv").write_text(f"{corpus},{name}\n")
            (data / "top_10.json").write_text(json.dumps(LEARNED[corpus]))
            config = {"save": f"/old/{corpus}", "seed": 4000, "num_pose_points": 10,
                      "max_steps": 40000, "joint_indices_file": f"data/{corpus}/top_10.json",
                      **{key: f"data/{corpus}/{name}.csv" for key, name in
                         zip(batch_module.SPLIT_KEYS, ("train", "val", "test", "class_ids"))}}
            path = self.root / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(config))
        hand_path = self.root / batch_module.HAND_CHOICE
        hand_path.parent.mkdir(parents=True)
        hand_path.write_text(json.dumps({"hand_choice": {c: {"hand": h} for c, h in HANDS.items()}}))
        self.batch = self.root / "analysis/alloc"
        self.output = Path(self.directory.name) / "outputs"

    def prepare(self, draws=3):
        return batch_module.prepare(self.batch, self.output, draws, root=self.root)

    def test_every_draw_matches_its_allocation_counts_exactly(self):
        manifest = self.prepare()
        self.assertEqual(len(manifest["runs"]), 3 * (3 * 3 + 3))
        expected = {"bilateral": {"left": 5, "right": 5}}
        for run in manifest["runs"]:
            indices = run["indices"]
            self.assertEqual(len(indices), 10)
            self.assertEqual(len(set(indices)), 10)
            counts = {r: sum(region_of(i) == r for i in indices) for r in batch_module.REGIONS}
            if run["allocation"] == "learned":
                target = {r: sum(region_of(i) == r for i in LEARNED[run["corpus"]])
                          for r in batch_module.REGIONS}
            elif run["allocation"] == "onehand":
                target = {r: 10 if r == HANDS[run["corpus"]] else 0 for r in batch_module.REGIONS}
            elif run["allocation"] == "bilateral":
                target = {r: expected["bilateral"].get(r, 0) for r in batch_module.REGIONS}
            else:
                self.assertEqual(indices, sorted(LEARNED[run["corpus"]]))
                continue
            self.assertEqual(counts, target, run["config"])
            self.assertEqual(run["seed"], 4000 + run["draw"])

    def test_draws_are_prefix_stable_and_keyed(self):
        counts = {"left": 5, "right": 5}
        self.assertEqual(batch_module.draw_subsets(counts, 3, (0, 1)),
                         batch_module.draw_subsets(counts, 6, (0, 1))[:3])
        self.assertNotEqual(batch_module.draw_subsets(counts, 3, (0, 1)),
                            batch_module.draw_subsets(counts, 3, (1, 1)))
        with self.assertRaises(ValueError):
            batch_module.draw_subsets({"left": 22}, 1, (0, 0))

    def test_configs_change_only_seed_save_and_subset(self):
        manifest = self.prepare()
        for run in manifest["runs"]:
            base = yaml.safe_load((self.root / run["source"]).read_text())
            config = yaml.safe_load((self.root / run["config"]).read_text())
            changed = {k for k in set(base) | set(config) if base.get(k) != config.get(k)}
            self.assertLessEqual(changed, batch_module.CHANGED_KEYS)
            self.assertTrue(config["save"].startswith(str(self.output)))
        saves = [run["save"] for run in manifest["runs"]]
        self.assertEqual(len(saves), len(set(saves)))

    def test_verify_accepts_the_batch_and_rejects_any_change(self):
        manifest = self.prepare()
        run = manifest["runs"][0]
        self.assertEqual(batch_module.verify(self.batch, run["config"], root=self.root)["save"], run["save"])
        index_path = self.root / run["joint_indices_file"]
        original = index_path.read_text()
        index_path.write_text(json.dumps(list(range(10))))
        with self.assertRaisesRegex(ValueError, "Subset changed"):
            batch_module.verify(self.batch, run["config"], root=self.root)
        index_path.write_text(original)
        runtime = self.batch / "runtime/src/train.py"
        frozen = runtime.read_text()
        runtime.write_text("print('changed')\n")
        with self.assertRaisesRegex(ValueError, "Frozen runtime changed"):
            batch_module.verify(self.batch, run["config"], root=self.root)
        runtime.write_text(frozen)
        with self.assertRaisesRegex(ValueError, "not in this batch"):
            batch_module.verify(self.batch, "configs/other.yaml", root=self.root)

    def test_frozen_copy_verifies_from_the_project_root_as_the_launcher_runs_it(self):
        import subprocess, sys
        manifest = self.prepare()
        run = manifest["runs"][-1]
        result = subprocess.run([sys.executable, "-B", str(self.batch / "runtime/prepare_allocation_batch.py"),
                                 "verify", "--batch", str(self.batch), "--config", run["config"]],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        self.assertEqual(json.loads(result.stdout)["save"], run["save"])

    def test_existing_outputs_are_never_reused(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            batch_module.prepare(self.root / "analysis/other", self.output, 3, root=self.root)


if __name__ == "__main__":
    unittest.main()
