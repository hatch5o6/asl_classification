"""Synthetic integration checks for corrected allocation checkpoint routing."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("allocation_binding_fixtures", ROOT / "tests/test_allocation_analysis.py")
fixtures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixtures)
analysis = fixtures.analysis


class CorrectedAllocationSelectionTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.AllocationArtifactTests(methodName="runTest")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.root = self.case.root

    def selected(self, run, *, changed=False):
        name = "epoch=1-step=20-val_loss=1.0-val_acc=0.800000.ckpt"
        rid = f"alloc_k10_20261202__{run['corpus']}__{Path(run['config']).stem}"
        return {"id": rid, "checkpoint": name, "changed": changed,
                "predictions": str(Path(run["save"]) / "predictions" / (name + ".predictions.csv")),
                "binding": {"profile": "synthetic", "selected_checkpoint_sha256":
                    hashlib.sha256(b"synthetic checkpoint, never deserialized").hexdigest(),
                    "recorded_artifact_hashes": {}}}

    def test_lower_filename_score_routes_to_receipted_fresh_prediction(self):
        run = self.case.design["runs"][0]
        old_prediction, old_metrics = self.case.output(run["settings"], 12)
        name = "epoch=2-step=40-val_loss=1.0-val_acc=0.700000.ckpt"
        checkpoint = Path(run["save"]) / "checkpoints" / name
        checkpoint.write_bytes(b"selected by per-example validation")
        fresh_folder = self.root / "corrected-test-output/predictions"
        fresh_folder.mkdir(parents=True)
        prediction = fresh_folder / (name + ".predictions.csv")
        metrics = fresh_folder / (name + ".metrics.json")
        shutil.copyfile(old_prediction, prediction)
        shutil.copyfile(old_metrics, metrics)
        # If the old glob-based route is used, it will fail to parse this file.
        old_prediction.write_text("old output must not be used")
        selected = {"id": "fixture", "checkpoint": name, "changed": True,
                    "predictions": str(prediction), "binding": {"profile": "synthetic",
                    "selected_checkpoint_sha256": analysis.sha256(checkpoint),
                    "recorded_artifact_hashes": {str(prediction): analysis.sha256(prediction),
                                                   str(metrics): analysis.sha256(metrics)}}}
        reader = analysis.Predictions(self.root)
        result, _ = reader.read(run["settings"], selection=selected)
        self.assertEqual(result["accuracy_percent"], 60.)
        self.assertEqual(result["checkpoint"], str(checkpoint))
        self.assertEqual(result["predictions"], str(prediction))
        bad = deepcopy(selected)
        bad["binding"]["selected_checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            analysis.Predictions(self.root).read(run["settings"], selection=bad)
        bad = deepcopy(selected)
        bad["binding"]["recorded_artifact_hashes"][str(prediction)] = "0" * 64
        with self.assertRaisesRegex(ValueError, "TEST receipt"):
            analysis.Predictions(self.root).read(run["settings"], selection=bad)

    def test_status_and_incomplete_primary_never_call_binder(self):
        with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no outcomes")):
            binder = unittest.mock.Mock(side_effect=AssertionError("no metadata binding before gate"))
            result = analysis.collect(self.case.design, self.case.snapshot, selection_binder=binder)
            self.assertFalse(result["results_inspected"])
            snapshot = deepcopy(self.case.snapshot)
            snapshot[self.case.design["runs"][0]["task_id"]] = {"state": "RUNNING", "exit_code": None}
            result = analysis.collect(self.case.design, snapshot, results=True, selection_binder=binder)
            self.assertFalse(result["results_inspected"])
            binder.assert_not_called()

    def test_production_requires_binder_before_any_artifact_read(self):
        design = dict(self.case.design, manifest_sha256=analysis.MANIFEST_SHA256)
        with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no outcomes")):
            with self.assertRaisesRegex(ValueError, "binder required"):
                analysis.collect(design, self.case.snapshot, results=True)

    def test_all_current_routes_are_bound_before_first_outcome_and_stats_unchanged(self):
        self.case.outputs(historical=False)
        design = dict(self.case.design, manifest_sha256=analysis.MANIFEST_SHA256)
        selections = {self.selected(r)["id"]: self.selected(r) for r in design["runs"] if r["corpus"] != "asl_citizen"}
        called = []
        def binder(path, rid):
            called.append(rid)
            if path.name == "selection.json" and "hist" in str(path):
                raise FileNotFoundError("synthetic missing historical evidence")
            return selections[rid]
        original = analysis.Predictions.read
        def read(reader, config, **kwargs):
            self.assertTrue(set(selections) <= set(called))
            return original(reader, config, **kwargs)
        with patch.object(analysis.Predictions, "read", read):
            result = analysis.collect(design, self.case.snapshot, results=True, selection_binder=binder)
        self.assertEqual(len(result["statistics"]["primary"]), 9)
        self.assertEqual(result["statistics"]["primary_family_size"], 9)
        self.assertEqual(len(result["runs"]), 144)
        for row in result["runs"]:
            self.assertEqual(row["corrected_selection"] is None, row["corpus"] == "asl_citizen")

    def test_bad_current_route_fails_before_any_outcome_not_fallback(self):
        design = dict(self.case.design, manifest_sha256=analysis.MANIFEST_SHA256)
        with patch.object(analysis.Predictions, "read", side_effect=AssertionError("no outcomes")):
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                analysis.collect(design, self.case.snapshot, results=True,
                                 selection_binder=lambda *a: {"id": "wrong run"})


if __name__ == "__main__":
    unittest.main()
