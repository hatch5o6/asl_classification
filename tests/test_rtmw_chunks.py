"""Extraction-bundle integrity and failure handling on fake videos/models only."""

import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rtmw_chunks", ROOT / "scripts/prepare_rtmw_chunks.py")
chunks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chunks)


class RTMWChunkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="asl_rtmw_chunks_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        for relative in ("scripts/extract_rtmw.py", "scripts/audit_rtmw_quality.py", "sbatch/run_rtmw_chunk.sh"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        self.data = self.root / "data/gsl"
        self.data.mkdir(parents=True)
        self.rows, self.counts = {}, {"train": 6, "val": 3, "test": 2}
        for split, signers in (("train", (1, 2, 4, 5, 6, 7)), ("val", (3, 3, 3)), ("test", (3, 3))):
            self.rows[split] = []
            for i, signer in enumerate(signers):
                video = self.data / f"{split}{i}_signer{signer}_rep1_glosses_glosses0000.mp4"
                skeleton = video.with_suffix(".npy")
                video.write_bytes(b"fake video, never decode")
                np.save(skeleton, np.zeros((3, 543, 4), dtype=np.float32))
                self.rows[split].append({"rgb_path": str(video), "skel_path": str(skeleton), "label": str(i)})
            self.write_split(split)
        self.batch, self.output = self.root / "analysis/chunks", self.root / "outputs/chunks"
        self.python = Path(sys.executable).resolve()
        self.environment = {"python": "test-only", "executable": str(self.python),
                            "packages": {"rtmlib": "0.0.16", "onnxruntime-gpu": "1.23.2", "numpy": np.__version__},
                            "opencv": "fake-opencv"}
        self.models, self.inputs = {}, {}
        for role in ("det", "pose"):
            path = self.root / f"{role}.onnx"
            path.write_bytes(role.encode())
            self.models[role] = str(path)
            self.inputs[str(path)] = chunks.sha256(path)

    def write_split(self, split):
        with (self.data / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("rgb_path", "skel_path", "label"))
            writer.writeheader()
            writer.writerows(self.rows[split])

    def prepare(self, **kwargs):
        with patch.object(chunks, "diagnostic_inputs", return_value=(self.inputs.copy(), self.models.copy())), \
                patch.object(chunks, "environment_record", return_value=self.environment):
            self.manifest = chunks.prepare(self.batch, self.output, self.root / "diagnostic", self.root / "inspection",
                                           self.python, max_clips=kwargs.get("max_clips", 2),
                                           max_frames=kwargs.get("max_frames", 6), root=self.root, counts=self.counts)
        self.digest = chunks.sha256(self.batch / "manifest.json")
        return self.manifest

    def fake_report(self, chunk_id=0):
        chunk, target, _ = chunks.locations(self.manifest, chunk_id)
        poses = target / "poses"
        profiles = poses / "profiles"
        profiles.mkdir(parents=True, exist_ok=True)
        evidence = {}
        for role in ("det", "pose"):
            profile = profiles / f"{role}.json"
            profile.write_text(json.dumps([{"cat": "Node", "args": {"provider": "CUDAExecutionProvider"}}]))
            evidence[role] = {"providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                              "warmup_profile": {"path": str(profile), "sha256": chunks.sha256(profile)}}
        records = []
        rows = self.manifest["clips"][chunk["start"]:chunk["stop"]]
        for row in rows:
            raw, xy = poses / f"{row['clip_id']}_rtmw.npy", poses / f"{row['clip_id']}_rtmw_xy.npy"
            np.save(raw, np.full((3, 133, 3), .5, dtype=np.float32))
            np.save(xy, np.full((3, 133, 2), .5, dtype=np.float32))
            records.append({"video": row["rgb_path"], "source_metadata": {k: str(row[k]) for k in chunks.FIELDS},
                            "output": str(raw), "output_sha256": chunks.sha256(raw),
                            "recognizer_xy": str(xy), "recognizer_xy_sha256": chunks.sha256(xy),
                            "frames": 3, "decoded_frames": 3, "declared_frames": 3,
                            "height_width": [10, 10], "person_counts": [1, 1, 1],
                            "selected_person_indices": [0, 0, 0], "selected_boxes_xyxy": [[0., 0., 10., 10.]] * 3,
                            "missing_frames": 0, "multi_person_frames": 0})
        report = {"schema_version": 2, "device": "cuda", "extractor_sha256": chunks.EXTRACTOR_SHA,
                  "input_list_sha256": self.manifest["frozen_sha256"]["videos.csv"],
                  "videos": len(rows), "frames": chunk["expected_frames"], "records": records,
                  "software_versions": self.environment["packages"], "opencv_version": self.environment["opencv"],
                  "session_evidence": evidence}
        report.update({f"{role}_onnx": {"path": path, "sha256": self.inputs[path]} for role, path in self.models.items()})
        (target / "report.json").write_text(json.dumps(report))
        return report

    def rewrite_report(self, report, chunk_id=0):
        _, target, _ = chunks.locations(self.manifest, chunk_id)
        (target / "report.json").write_text(json.dumps(report))

    def run_fake(self, action=None):
        def execute(command, **kwargs):
            self.assertIn("-I", command)
            self.assertNotIn("PYTHONPATH", kwargs["env"])
            self.assertIn("--profile-warmup", command)
            self.assertIn("--write-xy", command)
            self.assertEqual(command[command.index("--limit") + 1], "2")
            self.fake_report()
            if action:
                action()
            return subprocess.CompletedProcess(command, 0)
        with patch.object(chunks, "environment_record", return_value=self.environment), \
                patch.object(chunks.subprocess, "run", side_effect=execute):
            chunks.run(self.batch, self.digest, 0)

    def test_partition_is_exhaustive_disjoint_split_preserving_and_frame_bounded(self):
        manifest = self.prepare()
        covered = []
        self.assertEqual(len(manifest["chunks"]), 6)
        for item in manifest["chunks"]:
            covered.extend(range(item["start"], item["stop"]))
            self.assertLessEqual(item["stop"] - item["start"], 2)
            self.assertLessEqual(item["expected_frames"], 6)
            self.assertEqual({c["split"] for c in manifest["clips"][item["start"]:item["stop"]]}, {item["split"]})
        self.assertEqual(covered, list(range(11)))
        self.assertEqual(manifest["split_counts"], self.counts)
        self.assertTrue(manifest["test_pose_extraction"])
        self.assertFalse(manifest["test_evaluation"])
        self.assertFalse(manifest["input_labels"])
        self.assertFalse(self.output.exists())
        with (self.batch / "videos.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertNotIn("label", rows[0])
        self.assertTrue(all("label" not in row for row in manifest["clips"]))

    def test_partition_uses_frame_bound_even_below_clip_bound(self):
        manifest = self.prepare(max_clips=100, max_frames=5)
        self.assertEqual(len(manifest["chunks"]), 11)

    def test_bad_bounds_and_oversized_clip_fail_without_output(self):
        for maximum in (0, -1, 2, True):
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                self.prepare(max_frames=maximum)
            self.assertFalse(self.batch.exists())
            self.assertFalse(self.output.exists())

    def test_count_signer_duplicate_and_layout_errors_fail_before_bundle_creation(self):
        self.rows["val"][0]["rgb_path"] = self.rows["train"][0]["rgb_path"]
        self.write_split("val")
        with self.assertRaisesRegex(ValueError, "signer split"):
            self.prepare()
        self.assertFalse(self.batch.exists())

    def test_wrong_split_count_is_not_silently_excluded(self):
        self.counts["test"] = 3
        with self.assertRaisesRegex(ValueError, "split size"):
            self.prepare()
        self.assertFalse(self.batch.exists())

    def test_bad_original_layout_is_rejected(self):
        np.save(self.rows["train"][0]["skel_path"], np.zeros((3, 133, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "MediaPipe layout"):
            self.prepare()
        self.assertFalse(self.batch.exists())

    def test_frozen_sources_independent_of_working_tree_and_mutation_detected(self):
        self.prepare()
        (self.root / "sbatch/run_rtmw_chunk.sh").write_text("working copy changed\n")
        (self.root / "scripts/extract_rtmw.py").write_text("working copy changed\n")
        chunks.verify(self.batch, self.digest, 0)
        (self.batch / "launcher.sh").write_text("frozen copy changed\n")
        with self.assertRaisesRegex(ValueError, "Changed RTMW"):
            chunks.verify(self.batch, self.digest, 0)

    def test_selected_inputs_and_shared_weights_are_hash_checked(self):
        self.prepare()
        path = Path(self.manifest["clips"][0]["rgb_path"])
        path.write_bytes(b"changed input")
        with self.assertRaisesRegex(ValueError, "Changed RTMW"):
            chunks.verify(self.batch, self.digest, 0)
        chunks.verify(self.batch, self.digest, 1)
        Path(self.models["det"]).write_bytes(b"changed model")
        with self.assertRaisesRegex(ValueError, "Changed RTMW"):
            chunks.verify(self.batch, self.digest, 1)

    def test_original_absolute_csv_paths_are_preserved_including_symlink_alias(self):
        alias = self.root / "dataset_alias"
        alias.symlink_to(self.data, target_is_directory=True)
        for key in ("rgb_path", "skel_path"):
            self.rows["train"][0][key] = str(alias / Path(self.rows["train"][0][key]).name)
        self.write_split("train")
        self.prepare()
        self.assertEqual(self.manifest["clips"][0]["rgb_path"], self.rows["train"][0]["rgb_path"])
        chunks.verify(self.batch, self.digest, 0)

    def test_differently_named_cross_split_video_and_skeleton_aliases_are_rejected(self):
        for key, suffix in (("rgb_path", ".mp4"), ("skel_path", ".npy")):
            alias = self.data / f"alias_signer3_rep1_glosses_glosses9999{suffix}"
            alias.symlink_to(self.rows["train"][0][key])
            original = self.rows["test"][0][key]
            self.rows["test"][0][key] = str(alias)
            self.write_split("test")
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Canonical.*aliases"):
                self.prepare()
            self.assertFalse(self.batch.exists())
            self.assertFalse(self.output.exists())
            self.rows["test"][0][key] = original

    def test_repointed_alias_is_rejected_even_when_video_bytes_are_identical(self):
        alias = self.data / "alias_signer1_rep1_glosses_glosses9999.mp4"
        alias.symlink_to(self.rows["train"][0]["rgb_path"])
        self.rows["train"][0]["rgb_path"] = str(alias)
        self.write_split("train")
        self.prepare()
        alias.unlink()
        alias.symlink_to(self.rows["train"][1]["rgb_path"])
        # All fake videos have identical bytes; only canonical identity changes.
        with self.assertRaisesRegex(ValueError, "Canonical source identity changed"):
            chunks.verify(self.batch, self.digest, 0)

    def test_manifest_tampering_invalid_id_and_output_reuse_are_rejected(self):
        self.prepare()
        for chunk_id in (-1, True, 6):
            with self.subTest(chunk_id=chunk_id), self.assertRaisesRegex(ValueError, "Invalid chunk"):
                chunks.verify(self.batch, self.digest, chunk_id)
        with self.assertRaises(FileExistsError):
            self.prepare()
        with (self.batch / "manifest.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Changed RTMW"):
            chunks.verify(self.batch, self.digest, 0)

    def test_valid_fake_run_audit_and_no_rerun(self):
        self.prepare()
        self.run_fake()
        result = chunks.audit_chunk(self.batch, self.digest, 0)
        self.assertEqual((result["videos"], result["frames"]), (2, 6))
        _, _, state = chunks.locations(self.manifest, 0)
        self.assertTrue((state / "started.json").is_file())
        self.assertTrue((state / "completed.json").is_file())
        self.assertFalse((state / "failed.json").exists())
        with patch.object(chunks, "environment_record", return_value=self.environment), \
                self.assertRaisesRegex(FileExistsError, "already attempted"):
            chunks.run(self.batch, self.digest, 0)

    def test_failed_subprocess_preserves_partial_arrays_and_refuses_retry(self):
        self.prepare()
        def fail(command, **kwargs):
            target = self.output / "chunk_0000/poses"
            target.mkdir(parents=True)
            np.save(target / "partial.npy", np.zeros(3))
            raise subprocess.CalledProcessError(1, command)
        with patch.object(chunks, "environment_record", return_value=self.environment), \
                patch.object(chunks.subprocess, "run", side_effect=fail), \
                self.assertRaises(subprocess.CalledProcessError):
            chunks.run(self.batch, self.digest, 0)
        _, target, state = chunks.locations(self.manifest, 0)
        self.assertTrue((target / "poses/partial.npy").is_file())
        self.assertEqual(json.loads((state / "failed.json").read_text())["partial_npy_files"], 1)
        self.assertFalse((state / "completed.json").exists())
        with patch.object(chunks, "environment_record", return_value=self.environment), self.assertRaises(FileExistsError):
            chunks.run(self.batch, self.digest, 0)

    def test_interrupted_state_is_not_treated_as_restart_permission(self):
        self.prepare()
        _, _, state = chunks.locations(self.manifest, 0)
        chunks.dump_new(state / "started.json", {"job_id": "unknown; may still be live"})
        with patch.object(chunks, "environment_record", return_value=self.environment), self.assertRaises(FileExistsError):
            chunks.run(self.batch, self.digest, 0)

    def test_post_inference_input_mutation_prevents_completion(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "Changed RTMW"):
            self.run_fake(action=lambda: Path(self.manifest["clips"][0]["rgb_path"]).write_bytes(b"changed mid-run"))
        _, _, state = chunks.locations(self.manifest, 0)
        self.assertTrue((state / "failed.json").exists())
        self.assertFalse((state / "completed.json").exists())

    def test_wrong_environment_stops_before_starting(self):
        self.prepare()
        with patch.object(chunks, "environment_record", return_value={}), self.assertRaisesRegex(ValueError, "environment"):
            chunks.run(self.batch, self.digest, 0)
        self.assertFalse((self.batch / "state").exists())

    def test_report_order_counts_software_and_unlabeled_metadata_are_checked(self):
        self.prepare()
        report = self.fake_report()
        variants = []
        wrong = copy.deepcopy(report)
        wrong["records"].reverse()
        variants.append(wrong)
        wrong = copy.deepcopy(report)
        wrong["frames"] += 1
        variants.append(wrong)
        wrong = copy.deepcopy(report)
        wrong["software_versions"]["rtmlib"] = "other"
        variants.append(wrong)
        wrong = copy.deepcopy(report)
        wrong["records"][0]["source_metadata"]["label"] = "do not use"
        variants.append(wrong)
        for wrong in variants:
            self.rewrite_report(wrong)
            with self.subTest(wrong=wrong.get("frames")), self.assertRaises(ValueError):
                chunks.validate_report(self.manifest, 0)

    def test_changed_xy_is_not_accepted_even_with_an_updated_file_hash(self):
        self.prepare()
        report = self.fake_report()
        path = report["records"][0]["recognizer_xy"]
        xy = np.load(path)
        xy[0, 0, 0] = .9
        np.save(path, xy)
        report["records"][0]["recognizer_xy_sha256"] = chunks.sha256(path)
        self.rewrite_report(report)
        with self.assertRaisesRegex(ValueError, "preserve raw coordinates"):
            chunks.validate_report(self.manifest, 0)

    def test_cpu_only_profile_and_output_escape_are_refused(self):
        self.prepare()
        report = self.fake_report()
        profile = report["session_evidence"]["det"]["warmup_profile"]
        Path(profile["path"]).write_text(json.dumps([{"cat": "Node", "args": {"provider": "CPUExecutionProvider"}}]))
        profile["sha256"] = chunks.sha256(profile["path"])
        self.rewrite_report(report)
        with self.assertRaisesRegex(ValueError, "CUDA warmup"):
            chunks.validate_report(self.manifest, 0)
        report = self.fake_report()
        report["records"][0]["output"] = str(self.root / "other.npy")
        self.rewrite_report(report)
        with self.assertRaisesRegex(ValueError, "escapes or mismatches"):
            chunks.validate_report(self.manifest, 0)

    def test_completed_report_tampering_is_detected(self):
        self.prepare()
        self.run_fake()
        _, target, _ = chunks.locations(self.manifest, 0)
        with (target / "report.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            chunks.audit_chunk(self.batch, self.digest, 0)

    def test_all_corpus_gate_refuses_missing_chunks_despite_valid_first_chunk(self):
        self.prepare()
        self.run_fake()
        self.assertEqual(chunks.audit_chunk(self.batch, self.digest, 0)["videos"], 2)
        with self.assertRaises(FileNotFoundError):
            chunks.audit_all(self.batch, self.digest)

    def test_all_corpus_gate_accepts_only_exhaustive_completed_membership(self):
        self.prepare()
        for chunk in self.manifest["chunks"]:
            self.fake_report(chunk["id"])
            evidence = chunks.validate_report(self.manifest, chunk["id"])
            _, _, state = chunks.locations(self.manifest, chunk["id"])
            chunks.dump_new(state / "completed.json", {"manifest_sha256": self.digest,
                            "chunk": chunk["id"], **evidence})
        result = chunks.audit_all(self.batch, self.digest)
        self.assertEqual((result["videos"], result["frames"], result["audited_chunks"]), (11, 33, 6))
        self.assertEqual(result["split_counts"], self.counts)

    def test_descendant_environment_removes_inherited_python_paths(self):
        with patch.dict(os.environ, PYTHONPATH="injected", PYTHONHOME="injected", PYTHONSTARTUP="injected",
                        CUDA_VISIBLE_DEVICES="7"):
            environment = chunks.isolated_environment()
        self.assertFalse(any(k in environment for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")))
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "7")

    def test_actual_environment_probe_ignores_injected_same_version_cv2(self):
        # Use the separate extraction environment when discovery runs in `asl`.
        python = Path(sys.executable).resolve().parents[2] / "rtmw/bin/python"
        if not python.is_file():
            self.skipTest("Requires the dedicated RTMW environment for the actual import-isolation probe")
        baseline = chunks.environment_record(python)
        injection, marker = self.root / "injected", self.root / "unexpected_import"
        injection.mkdir()
        (injection / "cv2.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n__version__={baseline['opencv']!r}\n")
        with patch.dict(os.environ, PYTHONPATH=str(injection), PYTHONHOME=str(self.root / "bad_home")):
            actual = chunks.environment_record(python)
        self.assertEqual(actual, baseline)
        self.assertEqual(actual["isolated"], 1)
        self.assertNotEqual(Path(actual["modules"]["cv2"]), injection / "cv2.py")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
