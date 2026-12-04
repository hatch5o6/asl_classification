"""Synthetic provenance fixtures and independent oracles for the GRU audit."""

from copy import deepcopy
import csv
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gru_stage1_analysis", ROOT / "scripts/analyze_gru_stage1.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GRUStage1AnalysisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="asl_gru_stage1_audit_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"
        self.output = self.root / "output"
        self.states = {"17": {"state": "COMPLETED", "exit_code": "0:0"},
                       "18": {"state": "COMPLETED", "exit_code": "0:0"}}
        self.prepare_fixture()

    def prepare_fixture(self):
        config = {"skeleton_encoder": "gru", "num_frames": 16, "num_pose_points": 543,
                  "num_coords": 2, "max_steps": 40000, "normalization_scope": "global",
                  "joint_pruning_location": "input", "gate_type": "hard_concrete",
                  "use_gating": False, "joint_indices_file": None, "seed": 4201,
                  "hc_beta": 2 / 3, "n_gpus": 1, "use_z_coord": False}
        for key, filename in zip(audit.INPUT_KEYS, ("train.csv", "val.csv", "class_ids.csv")):
            path = self.bundle / "inputs" / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic " + filename)
            config[key] = str(path)
        for relative in ("runtime/src/train.py", "runtime/src/models/skeleton_encoders.py",
                         "runtime/src/models/lightning_asl.py", "runtime/src/models/joint_pruning.py",
                         "runtime/requirements.txt"):
            path = self.bundle / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic frozen fixture\n")
        for name in ("selector", "baseline"):
            path = self.bundle / f"configs/train_{name}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            values = dict(config, joint_pruning=name == "selector", save=str(self.output / f"train_{name}"))
            path.write_text(yaml.safe_dump(values))
        self.manifest = {"schema_version": 1, "corpus": "gsl", "seed": 4201,
                         "bundle": str(self.bundle), "output_root": str(self.output),
                         "test_evaluation": False, "configs": {"train": {
                             name: f"configs/train_{name}.yaml" for name in ("selector", "baseline")}},
                         "source_and_input_sha256": {str(path.relative_to(self.bundle)): audit.sha256(path)
                                                      for path in self.bundle.rglob("*") if path.is_file()}}
        dump(self.bundle / "manifest.json", self.manifest)
        self.manifest_hash = audit.sha256(self.bundle / "manifest.json")
        dump(self.bundle / "submission.json", {"manifest_sha256": self.manifest_hash,
             "test_evaluation": False, "jobs": {"baseline": {"job_id": "17"}, "selector": {"job_id": "18"}}})
        dump(self.bundle / "inputs/skeleton_inventory.json", [])
        dump(self.bundle / "state/preflight.passed.json", {"status": "passed", "test_evaluated": False,
             "manifest_sha256": self.manifest_hash,
             "inventory_sha256": audit.sha256(self.bundle / "inputs/skeleton_inventory.json")})
        for name, job in (("baseline", "17"), ("selector", "18")):
            dump(self.bundle / f"state/train_{name}.started.json",
                 {"slurm_job_id": job, "manifest_sha256": self.manifest_hash})
            protocol = {"version": 1, "encoder": "gru", "joint_pruning": name == "selector",
                        "gate_type": "hard_concrete" if name == "selector" else None,
                        "hc_beta": 2 / 3 if name == "selector" else None,
                        "joint_pruning_location": "input" if name == "selector" else None,
                        "stgcn_input_bn_layout": None}
            state = {"classifier.weight": torch.ones(2, 3)}
            report = {"status": "passed", "phase": "train", "condition": name,
                      "test_evaluated": False, "manifest_sha256": self.manifest_hash,
                      "global_step": 40000, "checked_gradients": 400,
                      "validation_accuracy_at_end": 0.6, "selection_protocol": protocol,
                      "completed_utc": "2026-12-03T00:35:00+00:00"}
            if name == "selector":
                logits = torch.linspace(0.6, -0.8, 543)
                state["joint_pruning.joint_logits"] = logits
                report.update(ranking=list(range(543)), gate_logit_range=[float(logits[542]), float(logits[0])],
                              open_probability_range=[1 / (1 + math.exp(-float(logits[i])
                              + (2 / 3) * math.log(0.1 / 1.1))) for i in (542, 0)])
            checkpoint = {"global_step": 40000, "state_dict": state, "landmark_selection_protocol": protocol}
            path = self.output / f"train_{name}/checkpoints/fixed_budget_final.ckpt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, path)
            report.update(checkpoint=str(path), checkpoint_sha256=audit.sha256(path))
            dump(self.bundle / f"state/train_{name}.passed.json", report)
            csv_path = self.output / f"train_{name}/logs/lightning_logs/version_0/metrics.csv"
            csv_path.parent.mkdir(parents=True)
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("step", "epoch", "val_acc_epoch", "val_acc_step", "lr-AdamW/pg1"))
                writer.writerows(((1000, 1, .1, .99, .01), (10000, 2, .65, .98, .005),
                                  (39930, 3, .6, .97, 0)))

    def run_audit(self):
        return audit.analyze([(self.bundle, self.bundle)], [10, 48], states=self.states)

    def update_report(self, name, **changes):
        path = self.bundle / f"state/train_{name}.passed.json"
        report = audit.read_json(path)
        report.update(changes)
        dump(path, report)

    def change_checkpoint(self, name, mutation):
        report = audit.read_json(self.bundle / f"state/train_{name}.passed.json")
        path = Path(report["checkpoint"])
        values = torch.load(path, map_location="cpu", weights_only=True)
        mutation(values)
        torch.save(values, path)
        self.update_report(name, checkpoint_sha256=audit.sha256(path))

    def test_actual_tensor_audit_distinguishes_validation_and_checkpoint_steps(self):
        report = self.run_audit()
        gsl = report["corpora"]["gsl"]
        pair = gsl["pairs"][0]
        self.assertEqual(gsl["selector_replicates"], 1)
        self.assertFalse(report["test_evaluated"])
        self.assertEqual(pair["selector"]["checkpoint_global_step"], 40000)
        validation = pair["selector"]["validation"]
        self.assertEqual(validation["latest"], {"logged_step": 39930, "epoch": 3, "accuracy": .6})
        self.assertEqual(validation["best"]["accuracy"], .65)
        self.assertFalse(validation["exact_final_checkpoint_evaluation_verified"])
        self.assertEqual(gsl["ranking_stability"]["48"]["all_seed_intersection"], 48)
        gates = pair["selector"]["gates"]
        self.assertTrue(gates["exact_cpu_ranking_match"])
        self.assertAlmostEqual(gates["open_probability_range"][0], 1 / (1 + math.exp(.8 + (2 / 3) * math.log(.1 / 1.1))), places=6)

    def test_changed_frozen_source_is_rejected(self):
        path = self.bundle / "runtime/src/train.py"
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            self.run_audit()

    def test_failed_attempt_is_never_used_even_with_a_passed_report(self):
        dump(self.bundle / "state/train_baseline.failed.json", {"message": "old attempt"})
        with self.assertRaisesRegex(ValueError, "failure marker"):
            self.run_audit()

    def test_live_unknown_and_failed_jobs_cannot_be_reported_as_complete(self):
        for state in (None, {"state": "RUNNING", "exit_code": None},
                      {"state": "COMPLETED", "exit_code": "1:0"}):
            with self.subTest(state=state):
                self.states["18"] = state
                with self.assertRaisesRegex(ValueError, "not independently confirmed complete"):
                    self.run_audit()

    def test_modified_checkpoint_and_best_checkpoint_substitution_are_rejected(self):
        passed = audit.read_json(self.bundle / "state/train_selector.passed.json")
        checkpoint = Path(passed["checkpoint"])
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(original + b"changed")
        with self.assertRaisesRegex(ValueError, "path or content"):
            self.run_audit()
        checkpoint.write_bytes(original)
        self.update_report("selector", checkpoint=str(checkpoint.with_name("best.ckpt")))
        with self.assertRaisesRegex(ValueError, "path or content"):
            self.run_audit()

    def test_ranking_must_match_saved_gates_and_be_a_permutation(self):
        for ranking in ([0] * 543, list(reversed(range(543))), [True] + list(range(1, 543))):
            self.update_report("selector", ranking=ranking)
            with self.subTest(first=ranking[0]), self.assertRaisesRegex(ValueError, "ranking"):
                self.run_audit()

    def test_actual_checkpoint_step_protocol_and_ungated_baseline_are_checked(self):
        self.change_checkpoint("selector", lambda checkpoint: checkpoint.update(global_step=39999))
        with self.assertRaisesRegex(ValueError, "fixed training budget"):
            self.run_audit()
        self.change_checkpoint("selector", lambda checkpoint: checkpoint.update(global_step=40000))
        self.change_checkpoint("baseline", lambda checkpoint: checkpoint["state_dict"].update(
            {"joint_pruning.joint_logits": torch.zeros(543)}))
        with self.assertRaisesRegex(ValueError, "Ungated baseline"):
            self.run_audit()

    def test_wrong_job_receipt_and_test_access_are_rejected(self):
        marker = self.bundle / "state/train_selector.started.json"
        original = marker.read_text()
        dump(marker, {"slurm_job_id": "99", "manifest_sha256": self.manifest_hash})
        with self.assertRaisesRegex(ValueError, "Job receipt"):
            self.run_audit()
        marker.write_text(original)
        self.update_report("selector", test_evaluated=True)
        with self.assertRaisesRegex(ValueError, "Completion report"):
            self.run_audit()

    def test_duplicate_seed_pairs_cannot_inflate_replication(self):
        with self.assertRaisesRegex(ValueError, "Duplicate corpus/seed"):
            audit.analyze([(self.bundle, self.bundle)] * 2, [10], states=self.states)

    def test_different_seeds_do_not_hide_different_recognition_recipes(self):
        one = {"manifest": {"corpus": "gsl", "seed": 4200}, "job_id": "20",
               "canonical_config": {"seed": 4200, "dropout": .1}, "runtime": {"source": "hash"}}
        two = deepcopy(one)
        two["manifest"]["seed"] = two["canonical_config"]["seed"] = 4201
        two["canonical_config"]["dropout"] = .2
        two["job_id"] = "21"
        with patch.object(audit, "metadata", side_effect=[one, one, two, two]), \
                self.assertRaisesRegex(ValueError, "Selector replicates use different"):
            audit.analyze([("a", "a"), ("b", "b")], [10], states={})

    def test_within_pair_seed_and_runtime_mismatches_are_rejected(self):
        one = {"manifest": {"corpus": "gsl", "seed": 4200}, "job_id": "20",
               "canonical_config": {"seed": 4200}, "runtime": {"source": "hash"}}
        for changed in ("seed", "runtime"):
            two = deepcopy(one)
            if changed == "seed":
                two["manifest"]["seed"] = 4201
            else:
                two["runtime"]["source"] = "different"
            with self.subTest(changed=changed), \
                    patch.object(audit, "metadata", side_effect=[one, two]), \
                    self.assertRaisesRegex(ValueError, "Baseline/selector"):
                audit.analyze([("a", "b")], [10], states={})

    def test_relocated_content_needs_explicit_permission_and_retains_origin(self):
        original = self.bundle
        moved = self.root / "moved"
        original.rename(moved)
        with self.assertRaisesRegex(ValueError, "relocation permission"):
            audit.analyze([(moved, moved)], [10], states=self.states)
        report = audit.analyze([(moved, moved)], [10], allow_relocated=[moved], states=self.states)
        selector = report["corpora"]["gsl"]["pairs"][0]["selector"]
        self.assertTrue(selector["relocated_read_only"])
        self.assertEqual(selector["original_bundle"], str(original))
        self.assertFalse(original.exists())

    def test_old_manifest_identity_requires_an_explicit_content_hash_registration(self):
        manifest_path = self.bundle / "manifest.json"
        old = audit.read_json(manifest_path)
        old.pop("corpus")
        old.pop("seed")
        dump(manifest_path, old)
        digest = audit.sha256(manifest_path)
        with self.assertRaisesRegex(ValueError, "Unregistered historical manifest"):
            audit.metadata(self.bundle, "selector")
        # Rebind only fixture receipts to the fixture's new immutable manifest.
        for relative in ("submission.json", "state/preflight.passed.json", "state/train_selector.started.json"):
            path = self.bundle / relative
            content = audit.read_json(path)
            content["manifest_sha256"] = digest
            dump(path, content)
        with patch.dict(audit.LEGACY_PILOTS, {digest: ("gsl", 4201)}):
            metadata = audit.metadata(self.bundle, "selector")
        self.assertEqual(metadata["manifest"]["seed"], 4201)
        self.assertEqual(metadata["identity_source"], "registered_immutable_first_pilot_manifest_hash")
        self.assertNotIn("seed", audit.read_json(manifest_path))

    def test_latest_validation_value_must_match_report_not_last_batch(self):
        self.update_report("selector", validation_accuracy_at_end=.97)
        with self.assertRaisesRegex(ValueError, "Latest logged validation"):
            self.run_audit()

    def test_validation_rejects_nonfinite_duplicate_and_future_epoch_records(self):
        path = self.root / "bad_metrics.csv"
        for value, step in (("nan", 12), ("1.5", 12), (".5", 10), (".5", 40000)):
            path.write_text(f"step,epoch,val_acc_epoch\n10,0,.4\n{step},1,{value}\n")
            with self.subTest(value=value, step=step), self.assertRaises(ValueError):
                audit.validation_history(path, 40000, .5)

    def test_hand_calculated_composition_and_jaccard(self):
        entries = [{"seed": 1, "selector": {"gates": {"ranking": [501, 522, 468, 0]}}},
                   {"seed": 2, "selector": {"gates": {"ranking": [501, 502, 468, 1]}}}]
        summary = audit.summarize_rankings(entries, [3])["3"]
        self.assertEqual(summary["per_seed"][0]["composition"],
                         {"face": 0, "body": 1, "left_hand": 1, "right_hand": 1})
        self.assertEqual(summary["pairwise"], [{"seeds": [1, 2], "intersection": 2, "jaccard": .5}])
        self.assertEqual(summary["all_seed_intersection"], 2)
        for budgets in ([], [0], [544], [10, 10], [True]):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(ValueError, "Budgets"):
                audit.summarize_rankings(entries, budgets)

    def test_live_scheduler_state_overrides_accounting_and_missing_stays_unknown(self):
        accounting = subprocess.CompletedProcess([], 0, "17|COMPLETED|0:0\n18|COMPLETED|0:0\n", "")
        queue = subprocess.CompletedProcess([], 0, "18|RUNNING\n", "")
        with patch.object(audit.subprocess, "run", side_effect=[accounting, queue]):
            states = audit.query_states(["17", "18", "19"])
        self.assertEqual(states["18"]["state"], "RUNNING")
        self.assertNotIn("19", states)

    def test_safe_checkpoint_loading_is_required(self):
        actual = torch.load
        calls = []

        def checked(*args, **kwargs):
            calls.append(kwargs)
            return actual(*args, **kwargs)

        with patch.object(torch, "load", side_effect=checked):
            self.run_audit()
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call == {"map_location": "cpu", "weights_only": True} for call in calls))

    def test_cli_refuses_to_overwrite_before_any_scheduler_or_checkpoint_access(self):
        output = self.root / "keep.json"
        output.write_text("preserve")
        result = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_gru_stage1.py"),
            "--pair", "missing", "missing", "--budgets", "10", "--out", str(output)],
            capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Output must be new", result.stderr)
        self.assertEqual(output.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
