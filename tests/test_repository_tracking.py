"""Keep reproducibility code visible and local-only artifacts out of Git."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    shutil.which("git") and (PROJECT_ROOT / ".git").exists(),
    "Tracking checks require a Git checkout.",
)
class RepositoryTrackingTests(unittest.TestCase):
    def git(self, *args, **kwargs):
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, text=True,
            capture_output=True, check=True, **kwargs,
        ).stdout

    def assert_ignored(self, paths, expected):
        for path in paths:
            with self.subTest(path=path):
                result = subprocess.run(
                    ["git", "check-ignore", "--no-index", "-q", path],
                    cwd=PROJECT_ROOT, capture_output=True, text=True,
                )
                self.assertIn(result.returncode, (0, 1), result.stderr)
                self.assertEqual(result.returncode == 0, expected)

    def test_source_and_reproduction_inputs_are_visible(self):
        self.assert_ignored([
            "LICENSE",
            "README.md",
            "src/analysis/new_analysis.py",
            "src/analysis/__init__.py",
            "src/utils/landmark_overlap_null.py",
            "scripts/audit_seed_extension.py",
            "tests/test_overlap_null.py",
            "configs/stage2_hc/autsl/topk48_seed4000.yaml",
            "configs/handcrafted_matched_20261012/manifest.json",
            "configs/handcrafted_matched_20261012/train_test_configs.txt",
            "configs/encoder_comparison/batch3_configs.txt",
            "configs/visfilt/visfilt_configs.txt",
            "data/download_data/download_class_ids.sh",
            "data/informed_selection_hc/topk/top_48_indices.json",
            "data/asl_citizen/informed_selection_hc/matched/top88.json",
            "data/region_subsets/matched_random/autsl_k10_draw0.json",
            "data/stage1_seeds/autsl_s4001_top10.json",
            "data/mediapipe_edges.json",
            "logs/handcrafted_matched_20261012/.gitkeep",
        ], expected=False)

    def test_dataset_records_are_ignored(self):
        self.assert_ignored([
            "data/asl_citizen/signer_map.json",
            "data/multilingual/signer_map.json",
            "data/SignList_ClassId_TR_EN.csv",
            "data/asl_citizen/class_ids.csv",
            "data/gsl/train.csv",
            "data/nested/splits/test.csv",
            "data/asl_citizen/landmark_visibility.json",
            "data/detection_rates.json",
            "data/informed_selection_hc/joint_probabilities.csv",
            "data/informed_selection_hc/topk/top_selection_summary.json",
            "data/asl_citizen/videos/clip.mp4",
            "data/asl_citizen/skel/clip.npy",
        ], expected=True)

    def test_generated_and_private_files_are_ignored(self):
        self.assert_ignored([
            "analysis/report.json",
            "docs/emnlp_v3.tex",
            "plots/shared_skeleton/fig5_consensus_indices_topk.json",
            "logs/handcrafted_matched_20261012/run.out",
            "lightning_logs/version_0/events.out.tfevents.example",
            "models/run/checkpoints/last.ckpt",
            "nested/run/model.safetensors",
            "nested/run/test.predictions.csv",
            "nested/run/test.metrics.json",
            "scripts/.make_paper_figures.py.bak",
            "scripts/.make_paper_figures.py.bak2",
            "scripts/export_revisions_docx.py",
            "EXPERIMENT_PROVENANCE.md",
            "configs/encoder_comparison/untested_20261115_120000.txt",
            "configs/test_all_remaining.txt",
            "configs/handcrafted_matched_20261012/submission.json",
            ".env",
            "nested/.env.local",
            "nested/private.key",
        ], expected=True)

    def test_no_currently_tracked_file_is_ignored(self):
        tracked = self.git("ls-files", "-z").split("\0")[:-1]
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "-z", "--stdin"],
            cwd=PROJECT_ROOT, input="\0".join(tracked) + "\0",
            text=True, capture_output=True,
        )
        self.assertIn(result.returncode, (0, 1), result.stderr)
        self.assertEqual(result.stdout, "", result.stdout.replace("\0", "\n"))

    def test_tracked_data_jsons_contain_only_generic_landmark_indices(self):
        paths = self.git("ls-files", "-z", "--", "data").split("\0")[:-1]
        for path in paths:
            if not path.endswith(".json"):
                continue
            with self.subTest(path=path):
                data = json.loads((PROJECT_ROOT / path).read_text())
                self.assertIsInstance(data, list)
                if path == "data/mediapipe_edges.json":
                    self.assertTrue(all(isinstance(edge, list) and len(edge) == 2
                                        for edge in data))
                    indices = [index for edge in data for index in edge]
                else:
                    indices = data
                    self.assertEqual(len(indices), len(set(indices)))
                self.assertTrue(all(type(index) is int and 0 <= index < 543
                                    for index in indices))


if __name__ == "__main__":
    unittest.main()
