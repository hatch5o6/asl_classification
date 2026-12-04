"""Reference dispatch must preserve outputs and bind weights, not filenames."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reference_guard", ROOT / "scripts/run_frozen_reference.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class ReferenceGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="asl_reference_guard_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.save = self.root / "trained"
        (self.save / "checkpoints").mkdir(parents=True)
        self.checkpoint = self.save / "checkpoints/best.ckpt"
        self.checkpoint.write_bytes(b"audited weights")
        self.policy = {"batch": str(self.root), "references": []}
        self.entry = {"task": 5, "save": str(self.save), "save_resolved": str(self.save.resolve()),
                      "checkpoint": str(self.checkpoint), "checkpoint_sha256": guard.digest(self.checkpoint)}

    def test_clean_reference_is_verified_without_creating_predictions(self):
        guard.claim_reference(self.policy, self.entry)
        self.assertFalse((self.save / "predictions").exists())
        self.assertEqual(self.checkpoint.read_bytes(), b"audited weights")
        report = json.loads((self.root / "reference_dispatch/task5.verified.json").read_text())
        self.assertTrue(report["prediction_path_absent"])

    def test_duplicate_dispatch_fails_even_without_predictions(self):
        guard.claim_reference(self.policy, self.entry)
        with self.assertRaises(FileExistsError):
            guard.claim_reference(self.policy, self.entry)

    def test_existing_predictions_are_not_removed(self):
        output = self.save / "predictions"
        output.mkdir()
        (output / "keep.txt").write_text("old predictions")
        with self.assertRaises(FileExistsError):
            guard.claim_reference(self.policy, self.entry)
        self.assertEqual((output / "keep.txt").read_text(), "old predictions")

    def test_dangling_prediction_symlink_is_not_followed_or_removed(self):
        output = self.save / "predictions"
        output.symlink_to(self.root / "absent")
        with self.assertRaises(FileExistsError):
            guard.claim_reference(self.policy, self.entry)
        self.assertTrue(output.is_symlink())

    def test_changed_weights_with_same_filename_are_rejected_and_claim_retained(self):
        self.checkpoint.write_bytes(b"different data")
        with self.assertRaisesRegex(ValueError, "Changed dispatch input"):
            guard.claim_reference(self.policy, self.entry)
        with self.assertRaises(FileExistsError):
            guard.claim_reference(self.policy, self.entry)

    def test_checkpoint_symlink_is_rejected(self):
        other = self.root / "other.ckpt"
        other.write_bytes(b"audited weights")
        self.checkpoint.unlink()
        self.checkpoint.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "regular file"):
            guard.claim_reference(self.policy, self.entry)

    def test_repointed_output_identity_is_rejected(self):
        self.entry["save_resolved"] = str(self.root / "other")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            guard.claim_reference(self.policy, self.entry)

    def test_fifo_is_rejected_without_blocking_or_reading(self):
        self.checkpoint.unlink()
        os.mkfifo(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "regular file"):
            guard.claim_reference(self.policy, self.entry)

    def test_temporary_audited_file_swap_cannot_verify_wrong_path(self):
        # Open audited bytes,then restore wrong bytes at the original pathname.
        good = self.root / "audited.ckpt"
        wrong = self.root / "wrong.ckpt"
        self.checkpoint.rename(good)
        wrong.write_bytes(b"wrong checkpoint")
        wrong.rename(self.checkpoint)
        real_open = os.open
        def swapped_open(path, flags, *args, **kwargs):
            self.checkpoint.rename(wrong)
            good.rename(self.checkpoint)
            descriptor = real_open(path, flags, *args, **kwargs)
            self.checkpoint.rename(good)
            wrong.rename(self.checkpoint)
            return descriptor
        with patch.object(guard.os, "open", side_effect=swapped_open):
            with self.assertRaisesRegex(ValueError, "identity changed"):
                guard.claim_reference(self.policy, self.entry)
        self.assertEqual(self.checkpoint.read_bytes(), b"wrong checkpoint")


if __name__ == "__main__":
    unittest.main()
