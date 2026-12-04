"""CPU math, legacy-regression, state-resume and native graph gate checks."""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.optimization import (configure_explicit_optimization, has_explicit_optimization,
                                 optimization_protocol, resolve_optimization, step_multiplier)
from models.lightning_asl import SignClassificationLightning, get_linear_schedule_with_warmup
from transformers import VideoMAEConfig


class OptimizationMathTests(unittest.TestCase):
    def config(self, **changes):
        return dict({"optimizer_name": "sgd", "lr_schedule": "cosine", "max_steps": 10,
                     "warmup_steps": 2, "weight_decay": .0005,
                     "skel_learning_rate": .05, "class_learning_rate": .01}, **changes)

    def parameters(self):
        return [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)),
                torch.nn.Parameter(torch.tensor([.5], dtype=torch.float64))]

    def groups(self, parameters):
        return [{"params": [parameters[0]], "lr": .05, "weight_decay": .0005},
                {"params": [parameters[1]], "lr": .01, "weight_decay": 0.}]

    def test_native_sgd_receives_explicit_group_rates_decay_and_nesterov(self):
        configured = configure_explicit_optimization(self.groups(self.parameters()), self.config())
        opt = configured["optimizer"]
        self.assertIs(type(opt), torch.optim.SGD)
        self.assertEqual(opt.defaults["momentum"], .9)
        self.assertTrue(opt.defaults["nesterov"])
        self.assertEqual([group["weight_decay"] for group in opt.param_groups], [.0005, 0.])
        self.assertEqual(configured["lr_scheduler"]["scheduler"].base_lrs, [.05, .01])
        self.assertEqual(configured["lr_scheduler"]["interval"], "step")

    def test_zero_warmup_matches_native_cosine_annealing_until_horizon(self):
        params = self.parameters()
        ours = configure_explicit_optimization(self.groups(params)[:1], self.config(
            warmup_steps=0, cosine_min_lr_ratio=.2))
        p = torch.nn.Parameter(params[0].detach().clone())
        native_opt = torch.optim.SGD([p], lr=.05, momentum=.9, nesterov=True, weight_decay=.0005)
        native = torch.optim.lr_scheduler.CosineAnnealingLR(native_opt, T_max=10, eta_min=.01)
        for _ in range(11):
            self.assertAlmostEqual(ours["optimizer"].param_groups[0]["lr"], native.get_last_lr()[0], places=14)
            params[0].grad, p.grad = torch.ones_like(params[0]), torch.ones_like(p)
            ours["optimizer"].step()
            native_opt.step()
            ours["lr_scheduler"]["scheduler"].step()
            native.step()

    def test_warmup_endpoints_floor_and_no_implicit_restart(self):
        settings = resolve_optimization(self.config())
        for step, expected in ((0, 0.), (1, .5), (2, 1.), (6, .5), (10, 0.), (11, 0.), (30, 0.)):
            self.assertAlmostEqual(step_multiplier(step, settings), expected, places=14)
        settings = resolve_optimization(self.config(cosine_min_lr_ratio=.2))
        self.assertAlmostEqual(step_multiplier(6, settings), .6)
        self.assertEqual(step_multiplier(30, settings), .2)

    def test_lr_ratios_between_groups_survive_cosine_floor(self):
        configured = configure_explicit_optimization(self.groups(self.parameters()), self.config(
            warmup_steps=0, cosine_min_lr_ratio=.2))
        opt, schedule = configured["optimizer"], configured["lr_scheduler"]["scheduler"]
        for _ in range(15):
            self.assertAlmostEqual(opt.param_groups[0]["lr"] / opt.param_groups[1]["lr"], 5.)
            opt.step()
            schedule.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .01)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], .002)

    def test_explicit_linear_agrees_with_historical_lambda(self):
        settings = resolve_optimization(self.config(lr_schedule="linear"))
        historical = get_linear_schedule_with_warmup(2, 10)
        self.assertEqual([step_multiplier(step, settings) for step in range(20)],
                         [historical(step) for step in range(20)])

    def test_explicit_adam_and_adamw_and_plateau_are_available(self):
        for name, klass in (("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW)):
            configured = configure_explicit_optimization(self.groups(self.parameters()), self.config(
                optimizer_name=name, lr_schedule="plateau"))
            self.assertIs(type(configured["optimizer"]), klass)
            self.assertIsInstance(configured["lr_scheduler"]["scheduler"],
                                  torch.optim.lr_scheduler.ReduceLROnPlateau)
            self.assertEqual(configured["lr_scheduler"]["monitor"], "val_acc")
            self.assertEqual(configured["lr_scheduler"]["interval"], "epoch")

    def test_conflicting_unknown_and_unused_settings_fail(self):
        changes = ({"optimizer_name": "rmsprop"}, {"optimizer_name": None},
                   {"lr_schedule": "cosinee"}, {"lr_schedule": None},
                   {"use_adam_optimizer": True}, {"use_reduce_lr_on_plateau": True},
                   {"optimizer_name": "adamw", "sgd_momentum": .9},
                   {"lr_schedule": "linear", "cosine_min_lr_ratio": 0.})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_optimization(self.config(**change))

    def test_invalid_sgd_momentum_nesterov_and_rates_fail(self):
        changes = ({"sgd_momentum": -1.}, {"sgd_momentum": 1.}, {"sgd_momentum": float("nan")},
                   {"sgd_momentum": True}, {"sgd_momentum": 0.}, {"sgd_nesterov": "true"})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_optimization(self.config(**change))
        for rate in (None, True, -1., float("inf")):
            groups = self.groups(self.parameters())
            groups[0]["lr"] = rate
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                configure_explicit_optimization(groups, self.config())
        groups = self.groups(self.parameters())
        del groups[0]["lr"]
        with self.assertRaisesRegex(ValueError, "explicit learning rate"):
            configure_explicit_optimization(groups, self.config())
        self.assertEqual(resolve_optimization(self.config(sgd_momentum=0., sgd_nesterov=False))["sgd_momentum"], 0.)

    def test_invalid_schedule_lengths_and_floor_fail(self):
        changes = ({"max_steps": 0}, {"max_steps": 10.}, {"max_steps": True},
                   {"warmup_steps": -1}, {"warmup_steps": 10}, {"warmup_steps": True},
                   {"cosine_min_lr_ratio": -1.}, {"cosine_min_lr_ratio": 1.1},
                   {"cosine_min_lr_ratio": float("nan")})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_optimization(self.config(**change))

    def test_legacy_flags_alone_do_not_enable_new_path_or_metadata(self):
        for cfg in ({}, {"use_adam_optimizer": True}, {"use_reduce_lr_on_plateau": True}):
            self.assertFalse(has_explicit_optimization(cfg))
            self.assertIsNone(optimization_protocol(cfg))

    def test_cpu_optimizer_scheduler_state_roundtrip_matches_uninterrupted_updates(self):
        params = self.parameters()
        config = self.config(cosine_min_lr_ratio=.1)
        original = configure_explicit_optimization(self.groups(params), config)

        def update(configured, values, step):
            for value in values:
                value.grad = torch.full_like(value, .2 + step)
            configured["optimizer"].step()
            configured["lr_scheduler"]["scheduler"].step()

        for step in range(4):
            update(original, params, step)
        checkpoint = {"params": [p.detach().clone() for p in params],
                      "optimizer": deepcopy(original["optimizer"].state_dict()),
                      "schedule": deepcopy(original["lr_scheduler"]["scheduler"].state_dict())}
        stream = io.BytesIO()
        torch.save(checkpoint, stream)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        resumed_params = [torch.nn.Parameter(p) for p in checkpoint["params"]]
        resumed = configure_explicit_optimization(self.groups(resumed_params), config)
        resumed["optimizer"].load_state_dict(checkpoint["optimizer"])
        resumed["lr_scheduler"]["scheduler"].load_state_dict(checkpoint["schedule"])
        for step in range(4, 12):
            update(original, params, step)
            update(resumed, resumed_params, step)
            self.assertEqual(original["lr_scheduler"]["scheduler"].get_last_lr(),
                             resumed["lr_scheduler"]["scheduler"].get_last_lr())
            for a, b in zip(params, resumed_params):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(original["optimizer"].state[a]["momentum_buffer"],
                                           resumed["optimizer"].state[b]["momentum_buffer"], rtol=0, atol=0)


class LegacyOptimizationRegressionTests(unittest.TestCase):
    def harness(self, **changes):
        class TinyEncoder(torch.nn.Linear):
            def get_optimizer_param_groups(self, lr, weight_decay):
                return [{"params": self.parameters(), "lr": lr, "weight_decay": weight_decay}]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            return SimpleNamespace(
                config=dict({"modalities": ["skeleton"], "joint_pruning": False,
                             "skel_learning_rate": .001, "class_learning_rate": .002,
                             "weight_decay": .01, "max_steps": 10, "warmup_steps": 2}, **changes),
                skel_encoder_module=TinyEncoder(2, 2), modality_weights=torch.nn.Parameter(torch.ones(1)),
                classifier=torch.nn.Linear(2, 2))

    def legacy_reference(self, h):
        c = h.config
        groups = h.skel_encoder_module.get_optimizer_param_groups(c["skel_learning_rate"], c["weight_decay"])
        groups += [{"params": [h.modality_weights], "lr": c["class_learning_rate"], "weight_decay": c["weight_decay"]},
                   {"params": h.classifier.parameters(), "lr": c["class_learning_rate"], "weight_decay": c["weight_decay"]}]
        optimizer = (torch.optim.Adam if c.get("use_adam_optimizer", False) else torch.optim.AdamW)(groups)
        if c.get("use_reduce_lr_on_plateau", False):
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=5)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_linear_schedule_with_warmup(2, 10))
        return optimizer, scheduler

    def test_default_and_legacy_adam_updates_match_pre_change_reference_bitwise(self):
        for adam in (False, True):
            a, b = self.harness(use_adam_optimizer=adam), self.harness(use_adam_optimizer=adam)
            actual = SignClassificationLightning.configure_optimizers(a)
            expected, schedule = self.legacy_reference(b)
            for _ in range(7):
                for optimizer in (actual["optimizer"], expected):
                    for group in optimizer.param_groups:
                        for p in group["params"]:
                            p.grad = torch.full_like(p, .125)
                    optimizer.step()
                actual["lr_scheduler"]["scheduler"].step()
                schedule.step()
                self.assertIs(type(actual["optimizer"]), type(expected))
                for left, right in zip(actual["optimizer"].param_groups, expected.param_groups):
                    self.assertEqual(left["lr"], right["lr"])
                    for p, q in zip(left["params"], right["params"]):
                        torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_legacy_plateau_return_and_reductions_are_unchanged(self):
        actual = SignClassificationLightning.configure_optimizers(self.harness(use_reduce_lr_on_plateau=True))
        expected, schedule = self.legacy_reference(self.harness(use_reduce_lr_on_plateau=True))
        self.assertEqual({k: v for k, v in actual["lr_scheduler"].items() if k != "scheduler"},
                         {"monitor": "val_acc", "interval": "epoch", "frequency": 1})
        for _ in range(15):
            actual["lr_scheduler"]["scheduler"].step(.5)
            schedule.step(.5)
            self.assertEqual(actual["lr_scheduler"]["scheduler"].get_last_lr(), schedule.get_last_lr())


class RecognizerOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_optimizer_integration_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        labels, classes = self.root / "train.csv", self.root / "classes.csv"
        with labels.open("w", newline="") as f:
            csv.writer(f).writerows([["rgb_path", "depth_path", "skel_path", "label"],
                                    ["", "", "", 0], ["", "", "", 1]])
        with classes.open("w", newline="") as f:
            csv.writer(f).writerows([["ClassId", "TR", "EN"], [0, "zero", "zero"], [1, "one", "one"]])
        self.config = {"modalities": ["skeleton"], "skeleton_encoder": "gru", "num_pose_points": 4,
                       "num_frames": 16, "num_coords": 2, "fusion_dim": 8, "batch_size": 3,
                       "train_csv": str(labels), "class_id_csv": str(classes), "joint_pruning": False,
                       "joint_pruning_location": "input", "use_gating": False, "classifier_dropout": 0.,
                       "gru_hidden_dim": 8, "gru_num_layers": 1, "gru_dropout": 0.,
                       "gate_type": "hard_concrete", "init_keep_probability": .5, "l0_end_weight": 0.,
                       "skel_learning_rate": .05, "class_learning_rate": .05, "weight_decay": .0005,
                       "warmup_steps": 0, "max_steps": 10, "optimizer_name": "sgd", "lr_schedule": "cosine"}

    def model(self, **overrides):
        with redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch("models.lightning_asl.VideoMAEConfig.from_pretrained", return_value=VideoMAEConfig()):
            torch.manual_seed(717)
            return SignClassificationLightning(dict(self.config, **overrides))

    def test_actual_model_uses_new_recipe_and_binds_it_to_checkpoints(self):
        model = self.model()
        self.assertIs(type(model.configure_optimizers()["optimizer"]), torch.optim.SGD)
        checkpoint = {"state_dict": model.state_dict()}
        model.on_save_checkpoint(checkpoint)
        settings = checkpoint["landmark_selection_protocol"]["optimization"]
        self.assertEqual(settings["optimizer_name"], "sgd")
        self.assertEqual(settings["lr_schedule"], "cosine")
        restored = self.model()
        restored.on_load_checkpoint(checkpoint)
        restored.load_state_dict(checkpoint["state_dict"], strict=True)

    def test_optimizer_schedule_rate_and_horizon_mismatch_are_rejected(self):
        model = self.model()
        checkpoint = {"state_dict": model.state_dict()}
        model.on_save_checkpoint(checkpoint)
        for change in ({"optimizer_name": "adamw"}, {"lr_schedule": "linear"},
                       {"skel_learning_rate": .01}, {"max_steps": 20}, {"warmup_steps": 1},
                       {"sgd_momentum": .8}, {"sgd_nesterov": False}, {"cosine_min_lr_ratio": .1}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "protocol does not match"):
                self.model(**change).on_load_checkpoint(deepcopy(checkpoint))
        with self.assertRaisesRegex(ValueError, "require checkpoint protocol"):
            model.on_load_checkpoint({"state_dict": model.state_dict()})

    def test_new_recipe_is_opt_in_and_legacy_checkpoint_metadata_stays_identical(self):
        del self.config["optimizer_name"]
        del self.config["lr_schedule"]
        model = self.model()
        self.assertNotIn("optimization", model._landmark_selection_protocol())
        self.assertIs(type(model.configure_optimizers()["optimizer"]), torch.optim.AdamW)

    def test_real_native_graph_data_loss_updates_gates_with_sgd(self):
        reference = ROOT / "analysis/stgcnpp_reference_20261202_v2"
        if not (reference / "reference_manifest.json").exists():
            self.skipTest("Pinned native graph reference unavailable")
        graph, subset = self.root / "graph.json", self.root / "indices.json"
        indices = [468, 501, 505, 522]
        graph.write_text(json.dumps({"schema_version": 1, "landmark_space": "mediapipe_holistic_543",
                                     "node_indices": indices, "inward": [[501, 468], [505, 501], [522, 468]],
                                     "provenance": "Synthetic optimizer integration fixture"}))
        subset.write_text(json.dumps(indices))
        model = self.model(skeleton_encoder="stgcnpp", joint_pruning=True,
                           joint_pruning_location="post_input_normalization", joint_indices_file=str(subset),
                           stgcnpp_graph_file=str(graph), stgcnpp_subset_policy="induced", stgcnpp_adaptive="init",
                           stgcnpp_base_channels=12, stgcnpp_num_stages=3, stgcnpp_reference_dir=str(reference)).train()
        values = torch.randn(3, 16, 4, 2, generator=torch.Generator().manual_seed(117))
        before = model.joint_pruning.joint_logits.detach().clone()
        with patch.object(model, "log"), torch.random.fork_rng(devices=[]):
            torch.manual_seed(411)
            loss = model.training_step({"skeleton_keypoints": values, "labels": torch.tensor([0, 1, 0])}, 0)
        loss.backward()
        gradient = model.joint_pruning.joint_logits.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0.)
        configured = model.configure_optimizers()
        groups = configured["optimizer"].param_groups
        optimized = [id(p) for group in groups for p in group["params"]]
        self.assertEqual(set(optimized), {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual(len(optimized), len(set(optimized)))
        gate_group = next(group for group in groups if any(p is model.joint_pruning.joint_logits for p in group["params"]))
        self.assertEqual(gate_group["weight_decay"], 0.)
        configured["optimizer"].step()
        configured["lr_scheduler"]["scheduler"].step()
        self.assertTrue(torch.isfinite(model.joint_pruning.joint_logits).all())
        self.assertFalse(torch.equal(before, model.joint_pruning.joint_logits))
        self.assertEqual(model.config["l0_end_weight"], 0.)  # data-loss gradients, not L0-only updates


if __name__ == "__main__":
    unittest.main()
