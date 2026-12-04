"""Real Lightning aggregation on deliberately uneven synthetic minibatches."""

from contextlib import redirect_stdout
import csv
import io
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning as L
import torch
from torch.utils.data import DataLoader
from transformers import VideoMAEConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.lightning_asl import SignClassificationLightning


class MetricAggregationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_metric_aggregation_")
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        train, classes = root / "train.csv", root / "classes.csv"
        with train.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["rgb_path", "depth_path", "skel_path", "label"])
            writer.writerows([["", "", "", index] for index in range(6)])
        with classes.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ClassId", "TR", "EN"])
            writer.writerows([[index, str(index), str(index)] for index in range(6)])
        self.config = {"modalities": ["skeleton"], "skeleton_encoder": "gru", "num_pose_points": 4,
                       "num_frames": 16, "num_coords": 2, "fusion_dim": 8, "batch_size": 2,
                       "train_csv": str(train), "class_id_csv": str(classes), "joint_pruning": False,
                       "joint_pruning_location": "input", "use_gating": False, "classifier_dropout": 0.,
                       "gru_hidden_dim": 8, "gru_num_layers": 1, "gru_dropout": 0.,
                       "use_class_weights": False, "label_smoothing": 0.,
                       "skel_learning_rate": .001, "class_learning_rate": .001,
                       "weight_decay": 0., "max_steps": 2, "warmup_steps": 0}
        self.targets = torch.tensor([0, 1, 5])
        self.scores = torch.tensor([[6., 5., 4., 3., 2., 1.],
                                   [5., 6., 4., 3., 2., 1.],
                                   [6., 5., 4., 3., 2., 1.]])
        self.samples = []
        for index, target in enumerate(self.targets):
            values = torch.zeros(16, 4, 2)
            values[0, 0, 0] = index
            self.samples.append({"skeleton_keypoints": values, "labels": target})
        logger = logging.getLogger("lightning.pytorch")
        previous = logger.level
        logger.setLevel(logging.ERROR)
        self.addCleanup(logger.setLevel, previous)

    def model(self):
        with redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch("models.lightning_asl.VideoMAEConfig.from_pretrained", return_value=VideoMAEConfig()):
            torch.manual_seed(719)
            model = SignClassificationLightning(dict(self.config))
        return model

    def validate(self, batch_size):
        model = self.model()
        model.config["batch_size"] = batch_size
        def scores(**kwargs):
            indices = kwargs["skeleton_keypoints"][:, 0, 0, 0].long()
            return self.scores[indices]
        loader = DataLoader(self.samples, batch_size=batch_size, shuffle=False)
        trainer = L.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                            enable_progress_bar=False, enable_model_summary=False,
                            default_root_dir=self.directory.name, num_sanity_val_steps=0)
        with patch.object(model, "forward", side_effect=scores), redirect_stdout(io.StringIO()):
            result, = trainer.validate(model, dataloaders=loader, verbose=False)
        return result

    def test_uneven_validation_top1_counts_examples_not_minibatches(self):
        # First2 both correct,last1 wrong: true2/3,legacy minibatch mean1/2.
        self.assertAlmostEqual(self.validate(2)["val_acc_epoch"], 2 / 3, places=6)

    def test_uneven_validation_top5_counts_examples_not_minibatches(self):
        # The last label5 ranks sixth,so the same2/3 oracle applies to top5.
        self.assertAlmostEqual(self.validate(2)["val_top5_acc"], 2 / 3, places=6)

    def test_uneven_unweighted_cross_entropy_matches_concatenated_examples(self):
        expected = float(torch.nn.functional.cross_entropy(self.scores, self.targets))
        self.assertAlmostEqual(self.validate(2)["val_loss_epoch"], expected, places=6)

    def test_full_batches_keep_the_same_accuracy(self):
        for size in (1, 3):
            with self.subTest(batch_size=size):
                self.assertAlmostEqual(self.validate(size)["val_acc_epoch"], 2 / 3, places=6)

    def test_training_loss_log_uses_actual_short_batch_size(self):
        model = self.model()
        batch = next(iter(DataLoader(self.samples[2:], batch_size=2)))
        with patch.object(model, "log") as log:
            loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        call, = [call for call in log.call_args_list if call.args[0] == "train_loss"]
        self.assertEqual(call.kwargs["batch_size"], 1)


if __name__ == "__main__":
    unittest.main()
