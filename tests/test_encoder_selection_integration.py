"""Exercise encoder-specific gates through the actual recognizer and training loss.

All inputs and label tables are synthetic. Optimizers are inspected but never
stepped. Only the unused RGB-config download and Lightning logging are mocked.
"""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.lightning_asl import SignClassificationLightning
from transformers import VideoMAEConfig

SPEC = importlib.util.spec_from_file_location(
    "selection_integration_audit", ROOT / "scripts/audit_encoder_gates.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class EncoderSelectionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_selection_integration_")
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.annotations = root / "labels.csv"
        with self.annotations.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("rgb_path", "depth_path", "skel_path", "label"))
            writer.writerows(("", "", "", label) for label in (0, 1, 0, 1))
        self.classes = root / "classes.csv"
        with self.classes.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("ClassId", "TR", "EN"))
            writer.writerows(((0, "synthetic zero", "synthetic zero"),
                             (1, "synthetic one", "synthetic one")))
        generator = torch.Generator().manual_seed(311)
        self.value = torch.randn(4, 8, 6, 2, generator=generator)
        self.labels = torch.tensor([0, 1, 0, 1])

    def config(self, name="stgcn", location="input", **overrides):
        config = probe.small_config(name)
        config.update({
            "modalities": ["skeleton"], "train_csv": str(self.annotations),
            "class_id_csv": str(self.classes), "joint_pruning": True,
            "joint_pruning_location": location, "init_keep_probability": 0.5,
            "gate_type": "hard_concrete", "classifier_dropout": 0.0,
            "batch_size": 4,
            "skel_learning_rate": 0.001, "class_learning_rate": 0.001,
            "weight_decay": 0.01, "warmup_steps": 1, "max_steps": 10,
            "l0_end_weight": 0.0,
        })
        config.update(overrides)
        return config

    def model(self, name="stgcn", location="input", **overrides):
        with torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()), \
                patch("models.lightning_asl.VideoMAEConfig.from_pretrained", return_value=VideoMAEConfig()):
            torch.manual_seed(571)
            return SignClassificationLightning(self.config(name, location, **overrides))

    def test_actual_stochastic_training_loss_reaches_each_encoders_own_gates(self):
        conditions = [(name, "input") for name in ("bert", "gru", "spoter")]
        conditions.append(("stgcn", "post_input_normalization"))
        for name, location in conditions:
            with self.subTest(encoder=name):
                model = self.model(name, location).train()
                self.assertTrue(model.joint_pruning.training)
                with torch.random.fork_rng(devices=[]), patch.object(model, "log"):
                    torch.manual_seed(44)
                    loss = model.training_step(
                        {"skeleton_keypoints": self.value, "labels": self.labels}, 0)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                gradient = model.joint_pruning.joint_logits.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.norm().item(), 0)
                self.assertTrue(model.joint_pruning.training)
                # The L0 weight is zero, so these are data-loss gradients, not
                # merely gradients provided by the sparsity regularizer.
                self.assertEqual(model.config["l0_end_weight"], 0.0)

    def test_optimizer_contains_each_gate_once_with_no_weight_decay(self):
        for name in ("bert", "gru", "stgcn", "spoter"):
            with self.subTest(encoder=name):
                location = "post_input_normalization" if name == "stgcn" else "input"
                model = self.model(name, location)
                optimizer = model.configure_optimizers()["optimizer"]
                parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
                self.assertEqual(len(parameters), len({id(parameter) for parameter in parameters}))
                groups = [group for group in optimizer.param_groups
                          if any(parameter is model.joint_pruning.joint_logits for parameter in group["params"])]
                self.assertEqual(len(groups), 1)
                self.assertEqual(groups[0]["weight_decay"], 0.0)
                self.assertEqual({id(parameter) for parameter in parameters},
                                 {id(parameter) for parameter in model.parameters()})

    def test_gcn_gate_is_applied_once_after_the_correct_joint_normalization(self):
        model = self.model(location="post_input_normalization").train()
        model.joint_pruning.eval()
        with torch.no_grad():
            model.joint_pruning.joint_logits.copy_(torch.tensor([20., -20., 0., 0.4, -0.4, 20.]))
        captured = []
        handle = model.skel_encoder_module.st_layers[0].register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach().clone()))
        try:
            with torch.no_grad():
                model(skeleton_keypoints=self.value)
        finally:
            handle.remove()
        batch, frames, joints, coords = self.value.shape
        bn = model.skel_encoder_module.bn_in
        grouped = self.value.permute(0, 3, 2, 1).reshape(batch, coords * joints, frames)
        normalized = torch.nn.functional.batch_norm(
            grouped, None, None, bn.weight, bn.bias, training=True, eps=bn.eps)
        expected = normalized.reshape(batch, coords, joints, frames).permute(0, 1, 3, 2)
        mask = model.joint_pruning._hard_concrete_mask().detach().view(1, 1, 1, joints)
        torch.testing.assert_close(captured[0], expected * mask)
        self.assertEqual(torch.count_nonzero(captured[0][..., 1]), 0)

    def test_all_open_post_normalization_gates_match_the_ungated_recognizer(self):
        gated = self.model(location="post_input_normalization").train()
        ungated = self.model(joint_pruning=False).train()
        ungated.load_state_dict({name: value for name, value in gated.state_dict().items()
                                if not name.startswith("joint_pruning.")}, strict=True)
        gated.joint_pruning.eval()
        with torch.no_grad():
            gated.joint_pruning.joint_logits.fill_(20.)
            a = gated(skeleton_keypoints=self.value)
            b = ungated(skeleton_keypoints=self.value)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_all_closed_post_normalization_gates_remove_input_dependence(self):
        model = self.model(location="post_input_normalization").train()
        model.joint_pruning.eval()
        with torch.no_grad():
            model.joint_pruning.joint_logits.fill_(-20.)
            original = model(skeleton_keypoints=self.value)
            changed = model(skeleton_keypoints=self.value * -17 + 42)
        torch.testing.assert_close(original, changed, rtol=0, atol=0)

    def test_full_checkpoint_round_trip_preserves_predictions_and_rankings(self):
        model = self.model(location="post_input_normalization").eval()
        with torch.no_grad():
            model.joint_pruning.joint_logits.copy_(torch.linspace(-1, 1, 6))
            expected = model(skeleton_keypoints=self.value)
        checkpoint = {"state_dict": deepcopy(model.state_dict())}
        model.on_save_checkpoint(checkpoint)
        self.assertEqual(checkpoint["landmark_selection_protocol"]["joint_pruning_location"],
                         "post_input_normalization")
        stream = io.BytesIO()
        torch.save(checkpoint, stream)
        stream.seek(0)
        loaded = torch.load(stream, map_location="cpu", weights_only=True)
        restored = self.model(location="post_input_normalization").eval()
        restored.on_load_checkpoint(loaded)
        restored.load_state_dict(loaded["state_dict"], strict=True)
        with torch.no_grad():
            actual = restored(skeleton_keypoints=self.value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(
            model.joint_pruning.get_selection_probs().argsort(descending=True),
            restored.joint_pruning.get_selection_probs().argsort(descending=True)))

    def test_new_checkpoint_rejects_silent_gate_or_layout_changes(self):
        original = self.model(location="post_input_normalization")
        checkpoint = {"state_dict": original.state_dict()}
        original.on_save_checkpoint(checkpoint)
        for target in (self.model(),
                       self.model(location="post_input_normalization", gate_type="sigmoid")):
            with self.subTest(protocol=target._landmark_selection_protocol()):
                with self.assertRaisesRegex(ValueError, "landmark-selection protocol"):
                    target.on_load_checkpoint(checkpoint)
        ungated = self.model(joint_pruning=False)
        ungated_checkpoint = {"state_dict": ungated.state_dict()}
        ungated.on_save_checkpoint(ungated_checkpoint)
        legacy_layout = self.model(joint_pruning=False, stgcn_input_bn_layout="legacy_reshape")
        with self.assertRaisesRegex(ValueError, "landmark-selection protocol"):
            legacy_layout.on_load_checkpoint(ungated_checkpoint)

    def test_historical_checkpoints_without_protocol_metadata_remain_loadable(self):
        original = self.model()
        checkpoint = {"state_dict": deepcopy(original.state_dict())}
        restored = self.model()
        restored.on_load_checkpoint(checkpoint)
        restored.load_state_dict(checkpoint["state_dict"], strict=True)

    def test_invalid_gate_placement_combinations_fail_before_any_download(self):
        cases = [
            self.config(location="typo"),
            self.config("gru", "post_input_normalization"),
            self.config(location="post_input_normalization", joint_pruning=False),
            self.config(location="post_input_normalization", use_gating=True),
            self.config(location="post_input_normalization", stgcn_input_bn_layout="legacy_reshape"),
        ]
        with patch("models.lightning_asl.VideoMAEConfig.from_pretrained") as download:
            for config in cases:
                with self.subTest(config=config), self.assertRaises(ValueError):
                    SignClassificationLightning(config)
            download.assert_not_called()

    def test_post_normalization_gate_retains_a_measurable_soft_intervention(self):
        before = probe.audit_encoder("stgcn")
        after = probe.audit_encoder("stgcn", gate_location="post_input_normalization")
        self.assertTrue(all(after["checks"].values()))
        self.assertLess(before["measurements"]["positive_gate_post_bn_relative_change"], .001)
        self.assertGreater(after["measurements"]["positive_gate_post_bn_relative_change"], .1)
        self.assertGreater(after["measurements"]["data_gradient_l2"],
                           100 * before["measurements"]["data_gradient_l2"])
        self.assertFalse(after["ready_for_training"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
