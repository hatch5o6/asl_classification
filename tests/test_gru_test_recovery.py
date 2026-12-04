"""CPU-only recovery auditing against synthetic completed runs, never Slurm."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gru_recovery_audit", ROOT / "scripts/audit_gru_test_recovery.py")
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class GRUTestRecoveryAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="asl_gru_recovery_audit_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        self.batch = self.root / recovery.BATCH
        (self.batch / "logs").mkdir(parents=True)
        self.outputs = Path(self.temporary.name) / "outputs/original"
        self.manifest = {"schema_version": 1, "batch": str(self.batch),
                         "output_root": str(self.outputs), "runtime_sha256": {},
                         "input_sha256": {}, "runs": []}
        for name in ("train.py", "models/lightning_asl.py", "models/skeleton_encoders.py",
                     "models/joint_pruning.py", "data/asl_dataset.py"):
            path = self.batch / "runtime/src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Synthetic fixture; must never execute\n")
            self.manifest["runtime_sha256"][str(path.relative_to(self.batch))] = recovery.sha256(path)
        (self.root / "data").mkdir()
        for name in ("train", "val", "test", "classes"):
            path = self.root / "data" / f"{name}.csv"
            path.write_text(f"fixture,{name}\n")
            self.manifest["input_sha256"][str(path.relative_to(self.root))] = recovery.sha256(path)
        self.states = {job: {"state": "FAILED", "exit_code": "1:0"}
                       for job in recovery.JOBS.values()}
        for name, job in recovery.JOBS.items():
            k, seed = map(int, name.removeprefix("top").split("_seed"))
            save = self.outputs / "autsl" / name
            checkpoints = save / "checkpoints"
            checkpoints.mkdir(parents=True)
            self.write_checkpoint(checkpoints / "last.ckpt", 40000)
            self.write_checkpoint(checkpoints / "epoch=0-step=10-val_loss=1.0-val_acc=0.800000.ckpt", 10)
            (save / "predictions").mkdir()
            metrics = save / "logs/lightning_logs/version_0/metrics.csv"
            metrics.parent.mkdir(parents=True)
            metrics.write_text("step,epoch,val_acc_epoch\n9,0,0.8\n")
            subset = self.root / "data" / f"{name}.json"
            subset.write_text(json.dumps(list(range(k))))
            cfg = self.root / "configs" / f"{name}.yaml"
            cfg.parent.mkdir(exist_ok=True)
            config = {"save": str(save), "skeleton_encoder": "gru", "seed": seed,
                      "num_frames": 16, "num_coords": 2, "num_pose_points": k,
                      "max_steps": 40000, "joint_pruning": False, "use_gating": False,
                      "normalization_scope": "global", "test_csv": "data/test.csv",
                      "joint_indices_file": str(subset.relative_to(self.root))}
            cfg.write_text(yaml.safe_dump(config))
            self.manifest["runs"].append({"name": name, "corpus": "autsl", "mode": "train_test",
                                          "save": str(save), "config": str(cfg.relative_to(self.root)),
                                          "config_sha256": recovery.sha256(cfg),
                                          "joint_indices_file": str(subset.relative_to(self.root)),
                                          "indices": list(range(k))})
            (self.batch / "logs" / f"gru2_autsl_{job}.out").write_text(
                "Trainer.fit stopped: max_steps=40000 reached\n"
                "KeyError: 'test_checkpoint'\ntask=0 status=1 end=2026-12-03T01:00:00Z\n")
        self.bind_manifest()

    def write_checkpoint(self, path, step, protocol=None):
        torch.save({"global_step": step, "state_dict": {"weight": torch.ones(2)},
                    "landmark_selection_protocol": recovery.PROTOCOL if protocol is None else protocol}, path)

    def bind_manifest(self):
        path = self.batch / "manifest.json"
        path.write_text(json.dumps(self.manifest))
        self.manifest_hash = recovery.sha256(path)

    def audit(self):
        return recovery.audit(self.root, self.manifest_hash, self.states)

    def first_save(self):
        return Path(self.manifest["runs"][0]["save"])

    def test_six_complete_trainings_are_audited_without_creating_or_deleting_outputs(self):
        before = {str(p): recovery.sha256(p) for p in self.outputs.rglob("*") if p.is_file()}
        result = self.audit()
        after = {str(p): recovery.sha256(p) for p in self.outputs.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(len(result["runs"]), 6)
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["runtime_to_use"], str(self.batch / "runtime/src/train.py"))
        for run in result["runs"]:
            self.assertEqual(run["completed_training"]["global_step"], 40000)
            self.assertEqual(run["selected_checkpoint"]["global_step"], 10)
            self.assertEqual(run["original_predictions_directory"], "empty")
            proposed = run["proposed_test_only_overrides"]
            self.assertEqual(set(proposed), {"save", "test_checkpoint"})
            self.assertEqual(proposed["test_checkpoint"], run["selected_checkpoint"]["path"])
            self.assertFalse(Path(proposed["save"]).exists())
            self.assertNotEqual(proposed["save"], run["original_save"])

    def test_any_live_or_unconfirmed_original_job_blocks_recovery(self):
        job = next(iter(recovery.JOBS.values()))
        self.states[job] = {"state": "RUNNING", "exit_code": None}
        with self.assertRaisesRegex(ValueError, "terminal failed"):
            self.audit()
        del self.states[job]
        with self.assertRaisesRegex(ValueError, "terminal failed"):
            self.audit()

    def test_original_predictions_are_never_read_or_removed(self):
        path = self.first_save() / "predictions/keep.csv"
        path.write_text("preserve me")
        with self.assertRaisesRegex(FileExistsError, "already has prediction"):
            self.audit()
        self.assertEqual(path.read_text(), "preserve me")

    def test_existing_recovery_output_blocks_even_if_empty(self):
        (self.outputs.parent / "gru_stage2_autsl_test_recovery_20261203").mkdir()
        with self.assertRaisesRegex(FileExistsError, "Recovery output already exists"):
            self.audit()

    def test_changed_runtime_and_data_are_refused(self):
        path = self.batch / "runtime/src/train.py"
        original = path.read_text()
        path.write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            self.audit()
        path.write_text(original)
        (self.root / "data/test.csv").write_text("different test split")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            self.audit()

    def test_config_hash_and_effective_protocol_are_checked(self):
        run = self.manifest["runs"][0]
        path = self.root / run["config"]
        cfg = yaml.safe_load(path.read_text())
        cfg["num_frames"] = 64
        path.write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            self.audit()
        run["config_sha256"] = recovery.sha256(path)
        self.bind_manifest()
        with self.assertRaisesRegex(ValueError, "affected agreed training protocol"):
            self.audit()

    def test_mutated_subset_is_refused(self):
        run = self.manifest["runs"][0]
        (self.root / run["joint_indices_file"]).write_text(json.dumps(list(range(1, 11))))
        with self.assertRaisesRegex(ValueError, "Original subset differs"):
            self.audit()

    def test_incomplete_training_or_gated_checkpoint_is_refused(self):
        path = self.first_save() / "checkpoints/last.ckpt"
        self.write_checkpoint(path, 39999)
        with self.assertRaisesRegex(ValueError, "training step"):
            self.audit()
        protocol = dict(recovery.PROTOCOL, joint_pruning=True)
        self.write_checkpoint(path, 40000, protocol)
        with self.assertRaisesRegex(ValueError, "not an ungated GRU"):
            self.audit()

    def test_failure_log_must_identify_known_pre_prediction_error(self):
        job = next(iter(recovery.JOBS.values()))
        (self.batch / "logs" / f"gru2_autsl_{job}.out").write_text("CUDA out of memory")
        with self.assertRaisesRegex(ValueError, "known pre-prediction TEST failure"):
            self.audit()

    def test_checkpoint_choice_is_verified_against_validation_not_test(self):
        metrics = self.first_save() / "logs/lightning_logs/version_0/metrics.csv"
        metrics.write_text("step,epoch,val_acc_epoch\n9,0,0.7\n")
        with self.assertRaisesRegex(ValueError, "recorded validation selection"):
            self.audit()

    def test_equal_validation_scores_bind_original_directory_order(self):
        save = self.first_save()
        path = save / "checkpoints/epoch=1-step=20-val_loss=1.1-val_acc=0.800000.ckpt"
        self.write_checkpoint(path, 20)
        (save / "logs/lightning_logs/version_0/metrics.csv").write_text(
            "step,epoch,val_acc_epoch\n9,0,0.8\n19,1,0.8\n")
        run = self.audit()["runs"][0]
        first = run["retained_validation_checkpoints_in_directory_order"][0]["name"]
        self.assertEqual(Path(run["selected_checkpoint"]["path"]).name, first)

    def test_runtime_escape_and_missing_required_inventory_are_refused(self):
        self.manifest["runtime_sha256"]["../outside.py"] = "irrelevant"
        self.bind_manifest()
        with self.assertRaisesRegex(ValueError, "escapes original batch"):
            self.audit()
        del self.manifest["runtime_sha256"]["../outside.py"]
        del self.manifest["runtime_sha256"]["runtime/src/train.py"]
        self.bind_manifest()
        with self.assertRaisesRegex(ValueError, "Missing required frozen runtime"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
