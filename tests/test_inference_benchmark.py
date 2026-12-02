"""Check measurement semantics on CPU; no speed or GPU claims follow from these tests."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.joint_pruning import JointPruningModule
from models.skeleton_encoders import build_skeleton_encoder
from utils.inference_benchmark import benchmark_recognizer, state_sha256


class RecordingRecognizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(2)
        self.dropout = torch.nn.Dropout(0.5)
        self.head = torch.nn.Linear(2, 3)
        self.calls = []

    def forward(self, skeleton_keypoints):
        self.calls.append((self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        return self.head(self.dropout(self.norm(skeleton_keypoints.mean(dim=(1, 2)))))


class InferenceBenchmarkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        self.model = RecordingRecognizer()
        self.value = torch.randn(2, 4, 6, 2)

    def test_measures_the_supplied_model_and_preserves_its_state_and_modes(self):
        self.model.train()
        self.model.dropout.eval()
        original_modes = [module.training for module in self.model.modules()]
        original_state = state_sha256(self.model)
        result = benchmark_recognizer(self.model, self.value, warmup=2, repeats=3,
                                      input_origin="synthetic_test")
        self.assertEqual(len(self.model.calls), 1 + 2 + 3 + 3)
        self.assertTrue(all(call == (False, False, True) for call in self.model.calls))
        self.assertEqual([module.training for module in self.model.modules()], original_modes)
        self.assertEqual(state_sha256(self.model), original_state)
        self.assertEqual(result["state_sha256"], original_state)
        self.assertEqual(result["input_shape"], [2, 4, 6, 2])
        self.assertEqual(result["latency_unit"], "milliseconds_per_batch")
        self.assertIn("pose_extraction", result["excluded"])
        self.assertIsNone(result["cuda_peak_allocated_bytes"])
        self.assertEqual(result["input_origin"], "synthetic_test")
        self.assertGreater(result["throughput_clips_per_second"], 0)
        json.dumps(result, allow_nan=False)

    def test_percentiles_and_batch_throughput_have_distinct_denominators(self):
        # Four batch latencies of 1, 2, 3, and 4 ms; throughput loop is 8 ms.
        clock = [0, .001, 1, 1.002, 2, 2.003, 3, 3.004, 4, 4.008]
        with patch("utils.inference_benchmark.time.perf_counter", side_effect=clock):
            result = benchmark_recognizer(self.model, self.value, warmup=0, repeats=4)
        self.assertAlmostEqual(result["latency_median_ms"], 2.5)
        self.assertAlmostEqual(result["latency_p95_ms"], 3.85)
        self.assertAlmostEqual(result["throughput_clips_per_second"], 1000)

    def test_training_flags_are_restored_after_an_invalid_forward(self):
        self.model.train()
        self.model.dropout.eval()
        original = [module.training for module in self.model.modules()]
        with patch.object(self.model, "forward", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                benchmark_recognizer(self.model, self.value, warmup=0, repeats=1)
        self.assertEqual([module.training for module in self.model.modules()], original)

    def test_gated_models_are_rejected_even_when_penalty_weight_is_zero(self):
        self.model.pruner = JointPruningModule(6)
        self.model.config = {"joint_pruning": True, "l0_end_weight": 0.0}
        with self.assertRaisesRegex(ValueError, "ungated stage-2"):
            benchmark_recognizer(self.model, self.value)

    def test_content_gating_and_wrong_actual_landmark_counts_are_rejected(self):
        self.model.config = {"use_gating": True}
        with self.assertRaisesRegex(ValueError, "ungated stage-2"):
            benchmark_recognizer(self.model, self.value)
        self.model.config = {"num_pose_points": 48}
        with self.assertRaisesRegex(ValueError, "landmark count"):
            benchmark_recognizer(self.model, self.value)

    def test_invalid_inputs_and_loop_lengths_fail_before_inference(self):
        for value in (torch.zeros(2, 4, 6), torch.zeros(0, 4, 6, 2),
                      torch.ones(2, 4, 6, 2, dtype=torch.long),
                      torch.full((2, 4, 6, 2), float("nan"))):
            with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                benchmark_recognizer(self.model, value)
        for warmup, repeats in ((-1, 2), (0, 0), (True, 2), (0, 1.5)):
            with self.subTest(warmup=warmup, repeats=repeats), self.assertRaises(ValueError):
                benchmark_recognizer(self.model, self.value, warmup=warmup, repeats=repeats)
        self.assertEqual(self.model.calls, [])

    def test_nonfinite_outputs_are_rejected(self):
        with patch.object(self.model, "forward", return_value=torch.full((2, 3), float("nan"))):
            with self.assertRaisesRegex(ValueError, "finite batched output"):
                benchmark_recognizer(self.model, self.value, warmup=0, repeats=1)

    def test_weight_fingerprint_changes_when_weights_change(self):
        original = state_sha256(self.model)
        with torch.no_grad():
            self.model.head.weight.add_(1)
        self.assertNotEqual(state_sha256(self.model), original)

    def test_the_four_real_encoder_classes_can_be_measured_without_surrogates(self):
        config = {
            "num_pose_points": 6, "num_coords": 2, "num_frames": 4, "fusion_dim": 8,
            "bert_hidden_dim": 16, "bert_hidden_layers": 1, "bert_att_heads": 2,
            "bert_intermediate_size": 32, "bert_dropout": 0.0,
            "gru_hidden_dim": 8, "gru_num_layers": 1,
            "stgcn_channels": [4], "stgcn_kernel_size": 3,
            "spoter_hidden_dim": 16, "spoter_hidden_layers": 2, "spoter_att_heads": 2,
        }
        for name in ("bert", "gru", "stgcn", "spoter"):
            with self.subTest(encoder=name), redirect_stdout(io.StringIO()):
                with torch.random.fork_rng(devices=[]):
                    model = build_skeleton_encoder(dict(config, skeleton_encoder=name))
                result = benchmark_recognizer(model, self.value, warmup=1, repeats=2,
                                              input_origin="synthetic_test")
                self.assertEqual(result["model_class"].split(".")[-1], type(model).__name__)
                self.assertEqual(result["scope"], "encoder_only_with_device_resident_inputs")
                self.assertIn("classifier", result["excluded"])
                self.assertEqual(result["input_shape"][2], 6)
                self.assertEqual(len(result["latency_samples_ms"]), 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
