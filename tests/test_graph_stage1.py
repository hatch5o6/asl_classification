"""CPU checks for graph scientific preparation, exact-final saving and ranking."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("graph_stage1", ROOT / "scripts/run_graph_stage1.py")
stage1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage1)
SOURCE = ROOT / "configs/acl2027/graph_recipe_followup_20261204_v1/gsl/adamw1e3_t16_40k.yaml"
sys.path.insert(0, str(ROOT / "src"))
from models.joint_pruning import JointPruningModule


class ToyModel(torch.nn.Module):
    def __init__(self, selector=True):
        super().__init__()
        self.classifier = torch.nn.Linear(2, 2)
        if selector:
            self.joint_pruning = JointPruningModule(543, init_keep_prob=.5, gate_type="hard_concrete")
        self.device = torch.device("cpu")

    def _landmark_selection_protocol(self):
        return {"encoder": "synthetic_not_a_graph", "joint_pruning": hasattr(self, "joint_pruning")}


def optimizer(model, lr=.001):
    gate = model.joint_pruning.joint_logits if hasattr(model, "joint_pruning") else None
    groups = [{"params": [p for p in model.parameters() if p is not gate], "lr": lr,
               "initial_lr": lr, "weight_decay": .01}]
    if gate is not None:
        groups.append({"params": [gate], "lr": lr, "initial_lr": lr, "weight_decay": 0.})
    return torch.optim.AdamW(groups)


class Stage1ProtocolTests(unittest.TestCase):
    @unittest.skipUnless(SOURCE.exists(), "Needs the local 40k development config, a per-run record not kept in the repository")
    def test_all_three_pairs_share_the_validated_recipe_except_io_and_hook(self):
        base = yaml.safe_load(SOURCE.read_text())
        before = deepcopy(base)
        configs = stage1.configurations(base, "/bundle", "/outputs")
        self.assertEqual(base, before)
        self.assertEqual(set(configs), {f"{c}/{k}" for c in stage1.CORPORA for k in stage1.CONDITIONS})
        for corpus in stage1.CORPORA:
            a, b = (dict(configs[f"{corpus}/{c}"]) for c in stage1.CONDITIONS)
            self.assertFalse(a.pop("joint_pruning"))
            self.assertTrue(b.pop("joint_pruning"))
            self.assertEqual(a.pop("joint_pruning_location"), "input")
            self.assertEqual(b.pop("joint_pruning_location"), "post_input_normalization")
            self.assertNotEqual(a.pop("save"), b.pop("save"))
            self.assertEqual(a, b)
            self.assertEqual((a["train_csv"], a["val_csv"], a["class_id_csv"]), stage1.SPLITS[corpus])
            self.assertEqual((a["max_steps"], a["warmup_steps"]), (40000, 2000))
            self.assertIsNone(a["joint_indices_file"])
            self.assertEqual(a["num_pose_points"], 543)
            self.assertFalse(any(k.startswith("test_") for k in a))
        self.assertEqual(configs["autsl/baseline"]["train_csv"], "data/train.csv")

    @unittest.skipUnless(SOURCE.exists(), "Needs the local 40k development config, a per-run record not kept in the repository")
    def test_real_recognizer_builds_and_runs_for_every_generated_condition(self):
        """Regression: an ungated config with post-normalization placement is rejected by the model."""
        import train as runtime
        from models.lightning_asl import SignClassificationLightning
        graph = ROOT / "analysis/graph_full_readiness_20261204_v1/mediapipe_holistic_543_connected_v2.json"
        if not graph.exists():
            self.skipTest("Accepted readiness graph unavailable")
        configs = stage1.configurations(yaml.safe_load(SOURCE.read_text()), "/bundle", "/outputs")
        torch.manual_seed(0)
        values = torch.randn(2, 16, 543, 2)
        for corpus in stage1.CORPORA:
            for condition in stage1.CONDITIONS:
                config = dict(configs[f"{corpus}/{condition}"], stgcnpp_graph_file=str(graph))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.yaml"
                    path.write_text(yaml.safe_dump(config, sort_keys=False))
                    cwd = Path.cwd()
                    try:
                        import os
                        os.chdir(ROOT)
                        model = SignClassificationLightning(runtime.read_config(str(path))).eval()
                    finally:
                        os.chdir(cwd)
                self.assertEqual(hasattr(model, "joint_pruning"), condition == "selector")
                with torch.no_grad():
                    logits = model(skeleton_keypoints=values)
                self.assertEqual(logits.shape[0], 2)
                self.assertTrue(torch.isfinite(logits).all())

    @unittest.skipUnless(SOURCE.exists(), "Needs the local 40k development config, a per-run record not kept in the repository")
    def test_protocol_drift_is_rejected_before_preparation(self):
        base = yaml.safe_load(SOURCE.read_text())
        for changes in ({"max_steps": 10000}, {"warmup_steps": 500}, {"num_frames": 64},
                        {"seed": 4301}, {"effective_batch_size": 32}, {"early_stop": 10},
                        {"hc_beta": 1.}, {"l0_anneal_steps": 10000}, {"l0_end_weight": 1.},
                        {"test_csv": None}, {"test_checkpoint": None}, {"gate_learning_rate": .0001},
                        {"selected_joint_indices": list(range(48))}, {"skel_learning_rate": .002},
                        {"signer_balanced_sampling": True}, {"augment_skeleton": True},
                        {"stgcnpp_adaptive": None}, {"weight_decay": .0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                stage1.configurations(dict(base, **changes), "/bundle", "/outputs")
        higher = dict(base, **{k: .002 for k in stage1.RATES})
        self.assertEqual(stage1.validate_recipe(higher), .002)

    def test_decision_binds_completed_comparisons_and_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.yaml"
            path.write_text("fixture")
            decision = {"status": "accepted_completed_validation_recipe", "recipe_sha256": stage1.sha256(path),
                        "learning_rate": .001, "max_steps": 40000, "test_outcomes_used": False,
                        "rationale": "fixture", "completed_comparison_jobs": ["16018297_2", "16018297_3"]}
            stage1.validate_decision(decision, path, .001)
            for change in ({"status": "partial"}, {"recipe_sha256": "f" * 64}, {"learning_rate": .002},
                           {"test_outcomes_used": True}, {"max_steps": 10000},
                           {"completed_comparison_jobs": ["16018297_2"]}, {"rationale": ""}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    stage1.validate_decision(dict(decision, **change), path, .001)

    def fixture_bundle(self, folder):
        bundle = Path(folder)
        metric = bundle / "runtime/src/models/lightning_asl.py"
        metric.parent.mkdir(parents=True)
        metric.write_text("fixture")
        source = bundle / "source.yaml"
        source.write_text("{}")
        manifest = {"schema_version": 1, "bundle": str(bundle), "seed": 4300, "max_steps": 40000,
                    "test_evaluation": False, "require_additional_gate_readiness": False,
                    "configs": {f"{c}/{k}": f"configs/{c}/{k}.yaml" for c in stage1.CORPORA for k in stage1.CONDITIONS},
                    "input_sha256": {str(source): stage1.sha256(source)},
                    "frozen_sha256": {str(metric.relative_to(bundle)): stage1.sha256(metric)}}
        stage1.write_json(bundle / "manifest.json", manifest)
        return metric, source, manifest

    def test_verification_rejects_tampering_and_unreviewed_rate_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            metric, source, manifest = self.fixture_bundle(directory)
            bundle = Path(directory)
            with patch.object(stage1, "METRIC_SHA", stage1.sha256(metric)):
                stage1.verify(bundle)
                with self.assertRaises(FileNotFoundError):
                    stage1.verify(bundle, require_review=True)
                review = {"status": "accepted_for_graph_stage1", "reviewer": "independent",
                          "test_evaluation": False, "manifest_sha256": stage1.sha256(bundle / "manifest.json")}
                stage1.write_json(bundle / "review.json", review)
                stage1.verify(bundle, require_review=True)
                added = bundle / "runtime/src/unlisted.py"
                added.write_text("# injected")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    stage1.verify(bundle)
                added.unlink()
                source.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Input changed"):
                    stage1.verify(bundle)
                source.write_text("{}")
                manifest["require_additional_gate_readiness"] = True
                (bundle / "manifest.json").write_text(json.dumps(manifest))
                review["manifest_sha256"] = stage1.sha256(bundle / "manifest.json")
                (bundle / "review.json").write_text(json.dumps(review))
                with self.assertRaisesRegex(ValueError, "gate-dynamics"):
                    stage1.verify(bundle, require_review=True)

    def test_optimizer_every_parameter_once_and_explicit_gate_rate_and_decay(self):
        for selector in (False, True):
            model = ToyModel(selector)
            opt = optimizer(model)
            self.assertTrue(stage1.optimizer_membership(model, opt, selector, .001)["exactly_once"])
            for change in ("rate", "decay", "omission", "duplication"):
                broken = optimizer(model)
                if change == "rate":
                    broken.param_groups[0]["initial_lr"] = .002
                elif change == "decay":
                    broken.param_groups[-1]["weight_decay"] = .1
                elif change == "omission":
                    broken.param_groups[0]["params"].pop()
                else:
                    broken.param_groups[0]["params"].append(broken.param_groups[0]["params"][0])
                with self.subTest(selector=selector, change=change), self.assertRaises(RuntimeError):
                    stage1.optimizer_membership(model, broken, selector, .001)

    def test_ranking_uses_saved_final_logits_and_stable_tie_break_not_best_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "final.ckpt"
            logits = torch.zeros(543)
            logits[500], logits[510] = 2., 2.
            logits[2] = -2.
            torch.save({"state_dict": {"joint_pruning.joint_logits": logits}}, path)
            report = stage1.ranking_from_checkpoint(path)
            self.assertEqual(report["ranking"][:4], [500, 510, 0, 1])
            self.assertEqual(report["ranking"][-1], 2)
            import math
            expected = 1 / (1 + math.exp((2 / 3) * math.log(.1 / 1.1)))
            self.assertAlmostEqual(report["open_probs"][0], expected, places=14)
            self.assertEqual(sorted(report["ranking"]), list(range(543)))
            logits[0] = float("nan")
            torch.save({"state_dict": {"joint_pruning.joint_logits": logits}}, path)
            with self.assertRaises(RuntimeError):
                stage1.ranking_from_checkpoint(path)

    def test_callback_saves_exact_fixed_step_and_requires_full_l0_and_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            helper = SimpleNamespace(
                gate_endpoints=lambda *a: {"synthetic": True},
                gate_evidence=lambda model, x, y, step: {"step": step, "l0_weight": 2 * min(step / 5000, 1)},
                reload_agreement=lambda *a: 0.)
            guard_spec = importlib.util.spec_from_file_location("stage1_test_guard", ROOT / "scripts/run_gru_pilot.py")
            guard = importlib.util.module_from_spec(guard_spec)
            guard_spec.loader.exec_module(guard)
            manifest = {"learning_rate": .001, "train_examples": {"gsl": 2},
                        "fixed_train_samples": {"gsl": [{"row_index": 0, "label": 0}, {"row_index": 1, "label": 1}]}}
            config = {"max_steps": 40000, "save": str(bundle / "out"), "hc_beta": 2 / 3}
            model = ToyModel()
            opt = optimizer(model)
            dataset = [{"skeleton_keypoints": torch.zeros(16, 543, 2), "labels": i} for i in range(2)]
            trainer = SimpleNamespace(train_dataloader=SimpleNamespace(batch_size=64, dataset=dataset),
                                      accumulate_grad_batches=1, num_devices=1, max_steps=40000,
                                      optimizers=[opt], precision_plugin=SimpleNamespace(), global_step=40000)
            saved_steps = []
            def save(path):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                saved_steps.append(trainer.global_step)
                torch.save({"global_step": trainer.global_step, "state_dict": model.state_dict()}, path)
            trainer.save_checkpoint = save
            with patch.object(stage1, "load_module", side_effect=[helper, guard]), \
                    patch("torch.cuda.reset_peak_memory_stats"), patch("torch.cuda.get_device_name", return_value="CPU fixture"):
                callback = stage1.diagnostics_callback(bundle, "gsl", "selector", manifest, config)
                callback.on_train_start(trainer, model)
                callback.gradient_checks = 2
                with torch.no_grad():
                    model.classifier.weight.add_(1)
                    model.joint_pruning.joint_logits[542] = 1.
                with self.assertRaisesRegex(RuntimeError, "Full-strength"):
                    callback.on_train_end(trainer, model)
                self.assertEqual(saved_steps, [])
                callback.snapshot(model, 5001)
                self.assertEqual(json.loads((bundle / "state/gsl/selector.gates_5001.json").read_text())["last_training_l0_weight"], 2.)
                trainer.global_step = 39999
                with self.assertRaisesRegex(RuntimeError, "fixed training budget"):
                    callback.on_train_end(trainer, model)
                trainer.global_step = 40000
                callback.on_train_end(trainer, model)
                self.assertEqual(saved_steps, [40000])
                self.assertEqual(callback.report["ranking"][0], 542)
                self.assertFalse(callback.report["test_evaluation"])
                self.assertEqual(callback.report["last_applied_l0_weight"], 2.)

    def test_exclusive_json_never_overwrites_prior_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "started.json"
            stage1.write_json(path, {"attempt": 1})
            with self.assertRaises(FileExistsError):
                stage1.write_json(path, {"attempt": 2})
            self.assertEqual(json.loads(path.read_text()), {"attempt": 1})


if __name__ == "__main__":
    unittest.main()
