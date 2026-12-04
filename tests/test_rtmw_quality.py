"""Freeze a diverse extraction diagnostic on fake clips/models; never infer."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rtmw_quality", ROOT / "scripts/prepare_rtmw_quality.py")
quality = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quality)


class RTMWQualityPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="asl_rtmw_quality_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/extract_rtmw.py", self.root / "scripts/extract_rtmw.py")
        self.batch, self.outputs = self.root / "analysis/quality", self.root / "outputs/quality"
        self.data = self.root / "data/gsl"
        self.data.mkdir(parents=True)
        self.rows = {}
        for split, signers, recordings in (("train", (1, 2, 4, 5, 6, 7), 5), ("val", (3,), 9)):
            rows = []
            for signer in signers:
                for recording in range(recordings):
                    for clip in range(2):
                        video = self.data / f"scene{recording}_signer{signer}_rep1_glosses_glosses{clip:04}.mp4"
                        skeleton = video.with_suffix(".npy")
                        video.write_bytes(b"fake video, must not decode")
                        np.save(skeleton, np.zeros((3, 543, 4), dtype=np.float32))
                        rows.append({"rgb_path": str(video), "depth_path": "", "skel_path": str(skeleton),
                                     "label": str(recording * 2 + clip)})
            self.rows[split] = rows
            self.write_split(split)
        self.python = self.root / "environment/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.write_bytes(b"fake interpreter")
        package = self.python.parent.parent / "lib/python3.10/site-packages/rtmlib"
        for relative in quality.PACKAGE_FILES:
            path = package / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fake package input, do not import\n")
        self.report = self.root / "models.json"
        models, expected = {}, {}
        for role in ("det", "pose"):
            path = self.root / f"{role}.onnx"
            path.write_bytes(role.encode())
            expected[role] = quality.sha256(path)
            models[f"{role}_onnx"] = {"path": str(path), "sha256": expected[role]}
        self.report.write_text(json.dumps(models))
        self.expected = expected

    def write_split(self, split):
        with (self.data / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("rgb_path", "depth_path", "skel_path", "label"))
            writer.writeheader()
            writer.writerows(self.rows[split])

    def prepare(self):
        with patch.object(quality, "MODEL_HASHES", self.expected):
            return quality.prepare(self.batch, self.outputs, self.report, self.python, root=self.root)

    def test_freezes_32_diverse_clips_and_no_test_or_output_directory(self):
        manifest = self.prepare()
        self.assertEqual(len(manifest["sample"]), 32)
        self.assertFalse(manifest["test_evaluation"])
        self.assertFalse(self.outputs.exists())
        self.assertEqual(manifest["split_signer_counts"], {
            "train/signer1": 4, "train/signer2": 4, "train/signer4": 4,
            "train/signer5": 4, "train/signer6": 4, "train/signer7": 4, "val/signer3": 8})
        self.assertFalse(any(Path(path).name == "test.csv" for path in manifest["input_sha256"]))
        self.assertEqual({row["expected_frames"] for row in manifest["sample"]}, {3})
        self.assertIn("--profile-warmup", manifest["command"])
        self.assertIn("--write-xy", manifest["command"])
        self.assertEqual(len({row["recording"] for row in manifest["sample"][:4]}), 4)
        quality.verify(self.batch, quality.sha256(self.batch / "manifest.json"))

    def test_sampling_is_order_independent_and_does_not_modify_rows(self):
        rows = quality.source_rows(self.root, "train")
        before = json.dumps(rows, sort_keys=True)
        a = quality.diverse_sample(rows, 8, 100)
        b = quality.diverse_sample(list(reversed(rows)), 8, 100)
        self.assertEqual([r["rgb_path"] for r in a], [r["rgb_path"] for r in b])
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        self.assertEqual(len({row["rgb_path"] for row in a}), 8)

    def test_changed_video_and_frozen_extractor_are_refused(self):
        manifest = self.prepare()
        digest = quality.sha256(self.batch / "manifest.json")
        video = Path(manifest["sample"][0]["rgb_path"])
        original = video.read_bytes()
        video.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Quality input changed"):
            quality.verify(self.batch, digest)
        video.write_bytes(original)
        with (self.batch / "runtime/extract_rtmw.py").open("a") as stream:
            stream.write("# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen quality file changed"):
            quality.verify(self.batch, digest)

    def test_external_package_and_model_hashes_are_bound(self):
        self.prepare()
        digest = quality.sha256(self.batch / "manifest.json")
        path = self.root / "pose.onnx"
        path.write_bytes(b"different weights")
        with self.assertRaisesRegex(ValueError, "Quality input changed"):
            quality.verify(self.batch, digest)

    def test_wrong_signer_split_is_rejected_before_any_output(self):
        self.rows["val"][0]["rgb_path"] = self.rows["train"][0]["rgb_path"]
        self.write_split("val")
        with self.assertRaisesRegex(ValueError, "signer-disjoint"):
            self.prepare()
        self.assertFalse(self.batch.exists())
        self.assertFalse(self.outputs.exists())

    def test_duplicate_source_clips_and_bad_layout_are_rejected_before_output(self):
        self.rows["train"].append(dict(self.rows["train"][0]))
        self.write_split("train")
        with self.assertRaisesRegex(ValueError, "duplicated"):
            self.prepare()
        self.rows["train"].pop()
        self.write_split("train")
        for row in self.rows["train"]:
            np.save(row["skel_path"], np.zeros((3, 133, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "MediaPipe array"):
            self.prepare()
        self.assertFalse(self.batch.exists())

    def test_existing_batch_or_outputs_and_manifest_tampering_are_refused(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        digest = quality.sha256(self.batch / "manifest.json")
        with (self.batch / "manifest.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            quality.verify(self.batch, digest)

    def test_sampling_fills_when_recordings_repeat_but_count_must_be_valid(self):
        rows = quality.source_rows(self.root, "val")
        self.assertEqual(len(quality.diverse_sample(rows, len(rows), 1)), len(rows))
        for count in (0, -1, len(rows) + 1, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                quality.diverse_sample(rows, count, 1)


if __name__ == "__main__":
    unittest.main()
