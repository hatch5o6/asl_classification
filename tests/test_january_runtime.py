"""Exercise real loader paths and ST-GCN normalization on synthetic CPU inputs.

No benchmark data, network downloads, GPU allocation, or optimizer runs are used.
Lightning models are stopped or mocked only after the real datasets/loaders exist.
"""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("january_train_runtime", ROOT / "src/train.py")
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)
from models.skeleton_encoders import STGCNSkeletonEncoder
from data.asl_dataset import RGBDSkel_Dataset
from utils.inference_benchmark import benchmark_recognizer


class StopBeforeOptimization(RuntimeError):
    """The loader checks deliberately stop before an optimizer can be created."""


class FrameConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_january_runtime_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        skeleton = self.root / "synthetic.npy"
        values = np.arange(7 * 543 * 4, dtype=np.float32).reshape(7, 543, 4) + 1
        np.save(skeleton, values)
        self.annotations = self.root / "synthetic.csv"
        with self.annotations.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("rgb_path", "depth_path", "skel_path", "label"))
            writer.writerow(("", "", str(skeleton), 0))
        self.seen = []

    def config(self, frames):
        return {
            "seed": 9123, "save": str(self.root / "output"), "num_frames": frames,
            "modalities": ["skeleton"], "train_csv": str(self.annotations),
            "val_csv": str(self.annotations), "test_csv": str(self.annotations),
            "num_workers": 0, "batch_size": 1, "device": "cpu",
            "test_checkpoint": str(self.root / "dummy.ckpt"),
        }

    def capture_loader(self, dataset, *args, **kwargs):
        loader = torch.utils.data.DataLoader(dataset, *args, **kwargs)
        batch = next(iter(loader))
        self.seen.append((dataset.num_frames, tuple(batch["skeleton_keypoints"].shape)))
        return loader

    def mocked_boundaries(self):
        stack = ExitStack()
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(runtime, "DataLoader", side_effect=self.capture_loader))
        stack.enter_context(patch.object(runtime.L, "seed_everything"))
        stack.enter_context(patch.object(runtime, "rank_zero_info"))
        stack.enter_context(patch.object(runtime.VideoMAEImageProcessor, "from_pretrained", return_value=None))
        return stack

    def test_train_and_validation_use_configured_frames_in_real_batches(self):
        for frames in (16, 64):
            with self.subTest(frames=frames), self.mocked_boundaries():
                self.seen.clear()
                config = self.config(frames)
                # Each invocation owns a new output; no historical run can be deleted.
                config["save"] = str(self.root / f"train_{frames}")
                with patch.object(runtime, "SignClassificationLightning", side_effect=StopBeforeOptimization):
                    with self.assertRaises(StopBeforeOptimization):
                        runtime.train(config)
                self.assertEqual(self.seen, [(frames, (1, frames, 543, 2))] * 2)

    def test_test_and_augmented_test_use_configured_frames_in_real_batches(self):
        for frames in (16, 64):
            with self.subTest(frames=frames), self.mocked_boundaries():
                self.seen.clear()
                config = self.config(frames)
                config["save"] = str(self.root / f"test_{frames}")
                (Path(config["save"]) / "checkpoints").mkdir(parents=True)
                config["tta_augments"] = 1
                model_class = MagicMock()
                with patch.object(runtime, "SignClassificationLightning", model_class), \
                        patch.object(runtime.L, "Trainer"), \
                        patch.object(runtime, "_collect_logits", side_effect=[torch.zeros(1, 2), StopBeforeOptimization]):
                    with self.assertRaises(StopBeforeOptimization):
                        runtime.test(config)
                self.assertEqual(self.seen, [(frames, (1, frames, 543, 2))] * 2)

    def test_videomae_alias_uses_the_local_default(self):
        with self.mocked_boundaries(), \
                patch.object(runtime, "SignClassificationLightning", side_effect=StopBeforeOptimization):
            with self.assertRaises(StopBeforeOptimization):
                runtime.train(self.config("video_mae"))
        expected = runtime.video_mae_config.num_frames
        self.assertEqual(self.seen, [(expected, (1, expected, 543, 2))] * 2)

    def test_invalid_frame_counts_are_rejected_before_outputs_are_touched(self):
        output = self.root / "output"
        predictions = output / "predictions"
        predictions.mkdir(parents=True)
        marker = predictions / "preserve.txt"
        marker.write_text("existing result")
        for value in (0, -1, True, False, 16.5, "64", "typo", None):
            for entry_point in (runtime.train, runtime.test):
                with self.subTest(value=value, entry_point=entry_point.__name__):
                    with self.assertRaisesRegex(ValueError, "num_frames"):
                        entry_point(self.config(value))
                    self.assertEqual(marker.read_text(), "existing result")

    def test_valid_training_config_cannot_replace_an_existing_run(self):
        output = self.root / "output"
        output.mkdir()
        marker = output / "preserve.txt"
        marker.write_text("existing result")
        with self.mocked_boundaries(), \
                patch.object(runtime, "SignClassificationLightning") as constructor:
            with self.assertRaisesRegex(FileExistsError, "Refusing to replace"):
                runtime.train(self.config(16))
        constructor.assert_not_called()
        self.assertEqual(marker.read_text(), "existing result")

    def test_real_subset_batch_reaches_the_corrected_graph_recognizer(self):
        classes = self.root / "classes.csv"
        with classes.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("ClassId", "TR", "EN"))
            writer.writerow((0, "synthetic", "synthetic"))
        selected = list(range(479, 485)) + list(range(501, 543))
        indices = self.root / "indices.json"
        indices.write_text(json.dumps(selected))
        config = self.config(16)
        config.update({
            "class_id_csv": str(classes), "skeleton_encoder": "stgcn",
            "stgcn_channels": [4], "stgcn_kernel_size": 3,
            "stgcn_edges_file": str(ROOT / "data/mediapipe_edges.json"),
            "stgcn_input_bn_layout": "joint_coordinate",
            "joint_indices_file": str(indices), "selected_joint_indices": selected,
            "num_pose_points": len(selected), "num_coords": 2, "fusion_dim": 4,
            "joint_pruning": False, "classifier_dropout": 0.0,
        })
        dataset = RGBDSkel_Dataset(
            str(self.annotations), processor=None, num_frames=config["num_frames"],
            modalities=("skeleton",), selected_joint_indices=selected)
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=1)))
        # Mock only the unused RGB configuration download, not the model or encoder.
        with redirect_stdout(io.StringIO()), \
                patch.object(runtime.VideoMAEConfig, "from_pretrained", return_value=runtime.VideoMAEConfig()):
            model = runtime.SignClassificationLightning(config)
        self.assertEqual(batch["skeleton_keypoints"].shape, (1, 16, 48, 2))
        self.assertEqual(model.skel_encoder_module.input_bn_layout, "joint_coordinate")
        self.assertGreater(torch.count_nonzero(model.skel_encoder_module.st_layers[0].A), 48)
        logits = model(skeleton_keypoints=batch["skeleton_keypoints"])
        self.assertEqual(logits.shape, (1, 1))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                            if parameter.grad is not None))
        timing = benchmark_recognizer(
            model, batch["skeleton_keypoints"], warmup=1, repeats=2,
            input_origin="synthetic_test")
        self.assertEqual(timing["scope"], "recognizer_only_with_device_resident_inputs")
        self.assertNotIn("classifier", timing["excluded"])


class STGCNNormalizationTests(unittest.TestCase):
    @staticmethod
    def encoder(joints=3, coords=2, layout=None):
        config = {"stgcn_channels": [4], "stgcn_kernel_size": 3}
        if layout is not None:
            config["stgcn_input_bn_layout"] = layout
        with redirect_stdout(io.StringIO()):
            return STGCNSkeletonEncoder(joints, coords, 3, config)

    @staticmethod
    def input(joints=3, coords=2, frames=5):
        generator = torch.Generator().manual_seed(123)
        value = torch.randn(2, frames, joints, coords, generator=generator)
        return value + torch.arange(joints).view(1, 1, joints, 1) * 17

    def normalized_input(self, model, value):
        captured = []
        handle = model.st_layers[0].register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach().clone()))
        try:
            output = model(value)
        finally:
            handle.remove()
        self.assertEqual(output.shape, (value.shape[0], 3))
        return captured[0]

    def check_layout(self, training):
        model, value = self.encoder(), self.input()
        model.train(training)
        with torch.no_grad():
            model.bn_in.weight.copy_(torch.arange(1, 7))
            model.bn_in.bias.copy_(torch.arange(6) * 0.4)
            model.bn_in.running_mean.copy_(torch.arange(6) * 2.0)
            model.bn_in.running_var.copy_(torch.arange(1, 7) * 0.7)
        reference = deepcopy(model.bn_in)
        batch, frames, joints, coords = value.shape
        expected = reference(value.permute(0, 3, 2, 1).reshape(batch, coords * joints, frames))
        expected = expected.reshape(batch, coords, joints, frames).permute(0, 1, 3, 2)
        actual = self.normalized_input(model, value)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.bn_in.running_mean, reference.running_mean)
        torch.testing.assert_close(model.bn_in.running_var, reference.running_var)

    def test_training_normalizes_each_joint_coordinate_over_batch_and_time(self):
        self.check_layout(training=True)

    def test_evaluation_uses_the_same_joint_coordinate_channels(self):
        self.check_layout(training=False)

    def test_identity_normalization_preserves_coordinate_order(self):
        model, value = self.encoder(), self.input()
        model.bn_in = torch.nn.Identity()
        torch.testing.assert_close(self.normalized_input(model, value), value.permute(0, 3, 1, 2))

    def test_explicit_legacy_mode_reproduces_the_historical_normalization(self):
        model, value = self.encoder(layout="legacy_reshape"), self.input()
        reference = deepcopy(model.bn_in)
        batch, frames, joints, coords = value.shape
        old_input = value.permute(0, 3, 1, 2).reshape(batch, coords * joints, frames)
        expected = reference(old_input).reshape(batch, coords, frames, joints)
        torch.testing.assert_close(self.normalized_input(model, value), expected)

    def test_unknown_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "stgcn_input_bn_layout"):
            self.encoder(layout="typo")

    def test_finite_forward_and_backward_at_paper_budgets(self):
        for joints in (48, 50, 543):
            for frames in (16, 64):
                with self.subTest(joints=joints, frames=frames):
                    model = self.encoder(joints=joints)
                    value = self.input(joints=joints, frames=frames).requires_grad_()
                    output = model(value)
                    self.assertTrue(torch.isfinite(output).all())
                    output.square().mean().backward()
                    self.assertTrue(torch.isfinite(value.grad).all())
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                        if p.grad is not None))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
