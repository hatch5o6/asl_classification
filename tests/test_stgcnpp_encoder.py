"""Audit the adapter using explicit toy graphs and the pinned upstream operators.

No benchmark clips, pretrained weights, optimizer steps or GPU allocations.
Native-operator tests require the previously captured local reference; graph
validation tests remain runnable without it or an installed MMAction package.
"""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import stgcnpp_encoder as adapter
from models.joint_pruning import JointPruningModule
from models.skeleton_encoders import build_skeleton_encoder


class GraphFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_stgcnpp_adapter_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.graph = self.root / "graph.json"
        self.subset = self.root / "indices.json"
        self.spec = {"schema_version": 1, "landmark_space": "mediapipe_holistic_543",
                     "node_indices": [468, 501, 505, 522],
                     "inward": [[501, 468], [505, 501], [522, 468]],
                     "provenance": "Synthetic directed tree, not a proposed anatomical graph"}
        self.graph.write_text(json.dumps(self.spec))
        self.subset.write_text(json.dumps(self.spec["node_indices"]))
        self.config = {"skeleton_encoder": "stgcnpp", "num_pose_points": 4,
                       "num_coords": 2, "fusion_dim": 8, "num_frames": 16,
                       "joint_indices_file": str(self.subset),
                       "stgcnpp_graph_file": str(self.graph),
                       "stgcnpp_subset_policy": "induced", "stgcnpp_adaptive": "init",
                       "stgcnpp_base_channels": 12, "stgcnpp_num_stages": 3}


class GraphSpecificationTests(GraphFixture):
    def test_global_to_local_remapping_preserves_the_input_axis_order(self):
        self.subset.write_text(json.dumps([505, 468, 522, 501]))
        graph, metadata = adapter.load_graph_spec(self.config, 4)
        self.assertEqual(graph["layout"]["inward"], [(3, 1), (0, 3), (2, 1)])
        self.assertEqual(metadata["input_global_indices"], [505, 468, 522, 501])
        self.assertEqual(metadata["isolated_global_indices"], [])
        self.assertEqual(metadata["connected_components"], [[468, 501, 505, 522]])

    def test_induced_edges_do_not_invent_connections_through_removed_nodes(self):
        self.subset.write_text(json.dumps({"indices": [505, 468, 522]}))
        graph, metadata = adapter.load_graph_spec(self.config, 3)
        self.assertEqual(graph["layout"]["inward"], [(2, 1)])
        self.assertEqual(metadata["isolated_global_indices"], [505])
        self.assertEqual(sorted(metadata["connected_components"]), [[468, 522], [505]])

    def test_missing_topology_or_policy_fails_without_importing_mmaction(self):
        with patch.object(adapter, "pinned_backbone_class") as load:
            base = dict(self.config, stgcnpp_reference_dir="unused")
            for key in ("stgcnpp_graph_file", "stgcnpp_subset_policy", "stgcnpp_adaptive",
                        "stgcnpp_reference_dir"):
                config = dict(base)
                del config[key]
                with self.subTest(key=key), self.assertRaises(ValueError):
                    build_skeleton_encoder(config)
            load.assert_not_called()

    def test_invalid_node_and_edge_metadata_are_rejected(self):
        changes = ({"node_indices": [468, 468]}, {"node_indices": [True]},
                   {"node_indices": [543]}, {"inward": [[468, 468]]},
                   {"inward": [[468, 501], [468, 501]]},
                   {"inward": [[0, 468]]}, {"provenance": ""}, {"schema_version": 2})
        for change in changes:
            self.graph.write_text(json.dumps(dict(self.spec, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                adapter.load_graph_spec(self.config, 4)

    def test_compact_identity_mapping_cannot_be_omitted_or_duplicated(self):
        with self.assertRaises(ValueError):
            adapter.load_graph_spec(dict(self.config, joint_indices_file=None), 4)
        for selected in ([468, 501, 501, 522], [468, 501, 505, 0], [468, 501]):
            self.subset.write_text(json.dumps(selected))
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                adapter.load_graph_spec(self.config, 4)


class NativeAdapterTests(GraphFixture):
    @classmethod
    def setUpClass(cls):
        directory = ROOT / "analysis/stgcnpp_reference_20261202_v2"
        if not (directory / "reference_manifest.json").is_file():
            raise unittest.SkipTest("Capture the pinned ST-GCN++ reference before native-operator tests")
        cls.reference_dir = directory

    def setUp(self):
        super().setUp()
        self.config["stgcnpp_reference_dir"] = str(self.reference_dir)
        from mmengine.logging import MMLogger
        logger = MMLogger.get_current_instance()
        previous = logger.level
        logger.setLevel(40)
        self.addCleanup(logger.setLevel, previous)
        generator = torch.Generator().manual_seed(117)
        self.values = torch.randn(3, 16, 4, 2, generator=generator)

    def encoder(self, **overrides):
        with redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]):
            torch.manual_seed(717)
            return build_skeleton_encoder(dict(self.config, **overrides))

    def pruner(self):
        return JointPruningModule(4, init_keep_prob=.5, gate_type="hard_concrete")

    def test_actual_upstream_sources_are_checked_not_only_version_strings(self):
        with adapter.pinned_backbone_class(self.reference_dir) as (backbone_class, hashes):
            self.assertEqual(hashes, adapter.SOURCE_HASHES)
            with patch.dict(adapter.SOURCE_HASHES, {"backbone": "0" * 64}):
                with self.assertRaisesRegex(RuntimeError, "differs from audited"):
                    adapter.verify_native_source(backbone_class)

    def test_loader_leaves_no_mmaction_namespace_and_refuses_a_foreign_one(self):
        model = self.encoder()
        self.assertEqual([n for n in sys.modules if n == "mmaction" or n.startswith("mmaction.")], [])
        self.assertEqual(model(self.values).shape, (3, 8))  # still runs after the namespace is gone
        sys.modules["mmaction"] = type(sys)("mmaction")
        try:
            with self.assertRaisesRegex(RuntimeError, "already loaded"):
                self.encoder()
        finally:
            del sys.modules["mmaction"]

    def test_tampered_reference_file_is_refused_before_it_runs(self):
        copy = self.root / "tampered"
        for relative in adapter.REFERENCE_FILES.values():
            target = copy / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((self.reference_dir / relative).read_bytes())
        backbone = copy / adapter.REFERENCE_FILES["backbone"]
        backbone.write_text(backbone.read_text() + "\nraise SystemExit('tampered file executed')\n")
        with self.assertRaisesRegex(RuntimeError, "differs from audited"):
            self.encoder(stgcnpp_reference_dir=str(copy))
        with self.assertRaisesRegex(ValueError, "stgcnpp_reference_dir"):
            self.encoder(stgcnpp_reference_dir=None)

    def test_features_match_direct_native_forward_and_explicit_pooling(self):
        model = self.encoder().eval()
        model.head = torch.nn.Identity()
        with torch.no_grad():
            native = model.backbone(self.values[:, None])
            expected = native[:, 0].mean(dim=-1).mean(dim=-1)
            actual = model(self.values)
        self.assertEqual(actual.shape, (3, 12))
        torch.testing.assert_close(actual, expected)

    def test_all_open_gates_match_ungated_features_and_all_closed_remove_input(self):
        model, pruner = self.encoder().eval(), self.pruner().eval()
        with torch.no_grad():
            pruner.joint_logits.fill_(20)
            actual = model.forward_with_joint_pruning(self.values, pruner, location="post_input_normalization")
            torch.testing.assert_close(actual, model(self.values), rtol=0, atol=0)
            pruner.joint_logits.fill_(-100)
            a = model.forward_with_joint_pruning(self.values, pruner, location="post_input_normalization")
            b = model.forward_with_joint_pruning(self.values * 3 + 5, pruner, location="post_input_normalization")
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_post_normalization_layout_matches_independent_coordinate_oracle(self):
        model, pruner = self.encoder().eval(), self.pruner().eval()
        bn = model.backbone.data_bn
        masks = torch.tensor([.2, .4, .6, .8])
        with torch.no_grad():
            bn.running_mean.copy_(torch.arange(8) / 5)
            bn.running_var.copy_(torch.arange(8) / 4 + .5)
            bn.weight.copy_(torch.arange(8) / 10 + 1)
            bn.bias.copy_(torch.arange(8) / 100)
            pruner.joint_logits.copy_(torch.logit((masks + .1) / 1.2))
        captured = []
        handle = model.backbone.gcn[0].register_forward_pre_hook(
            lambda _module, inputs: captured.append(inputs[0].detach().clone()))
        try:
            model.forward_with_joint_pruning(self.values, pruner, location="post_input_normalization")
        finally:
            handle.remove()
        expected = torch.empty(3, 2, 16, 4)
        for b in range(3):
            for t in range(16):
                for j in range(4):
                    for p in range(2):
                        c = j * 2 + p
                        expected[b, p, t, j] = ((self.values[b, t, j, p] - bn.running_mean[c])
                                                / (bn.running_var[c] + bn.eps).sqrt()
                                                * bn.weight[c] + bn.bias[c]) * masks[j]
        torch.testing.assert_close(captured[0], expected)

    def test_interior_data_gradient_survives_after_but_not_before_input_bn(self):
        model, pruner = self.encoder().train(), self.pruner().eval()
        with torch.no_grad():
            pruner.joint_logits.copy_(torch.linspace(-.5, .7, 4))
        naive = model(pruner(self.values)).square().mean()
        before = torch.autograd.grad(naive, pruner.joint_logits)[0].norm().item()
        corrected = model.forward_with_joint_pruning(self.values, pruner, location="post_input_normalization")
        after = torch.autograd.grad(corrected.square().mean(), pruner.joint_logits)[0].norm().item()
        self.assertGreater(after, 1e-5)
        self.assertLess(before, .1 * after)

    def test_hook_is_removed_after_a_failed_native_forward(self):
        model, pruner = self.encoder(), self.pruner()
        with patch.object(model.backbone.gcn[0], "forward", side_effect=RuntimeError("probe")):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                model.forward_with_joint_pruning(self.values, pruner, location="post_input_normalization")
        self.assertEqual(len(model.backbone.data_bn._forward_hooks), 0)
        self.assertFalse(model._gated_forward_active)
        self.assertEqual(model(self.values).shape, (3, 8))

    def test_input_gate_placement_and_wrong_coordinate_count_are_rejected(self):
        model = self.encoder()
        with self.assertRaisesRegex(ValueError, "post_input_normalization"):
            model.forward_with_joint_pruning(self.values, self.pruner())
        with self.assertRaises(ValueError):
            self.encoder(num_coords=3)
        with self.assertRaises(ValueError):
            model(self.values[:, :, :3])

    def test_explicit_frame_count_is_enforced_at_config_and_runtime(self):
        for value in (None, True, 0, -1, "video_mae"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "num_frames"):
                self.encoder(num_frames=value)
        model = self.encoder()
        with self.assertRaisesRegex(ValueError, "configured frames"):
            model(self.values[:, :8])
        self.assertEqual(model.graph_protocol["frames"], 16)
        self.assertEqual(model.graph_protocol["native_runtime"]["torch"], str(torch.__version__))

    def test_fixed_adjacency_is_explicit_and_has_no_trainable_adjacency(self):
        adaptive = self.encoder()
        fixed = self.encoder(stgcnpp_adaptive=None)
        adaptive_names = [n for n, _ in adaptive.named_parameters() if n.endswith(".A")]
        fixed_names = [n for n, _ in fixed.named_parameters() if n.endswith(".A")]
        self.assertEqual(len(adaptive_names), 3)
        self.assertEqual(fixed_names, [])
        self.assertIsNone(fixed.graph_protocol["adaptive"])

    def test_recognizer_training_and_checkpoint_guard_cover_its_own_graph_gates(self):
        from models.lightning_asl import SignClassificationLightning
        from transformers import VideoMAEConfig
        classes, labels = self.root / "classes.csv", self.root / "train.csv"
        with classes.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([["ClassId", "TR", "EN"], [0, "zero", "zero"], [1, "one", "one"]])
        with labels.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([["rgb_path", "depth_path", "skel_path", "label"],
                              ["", "", "", 0], ["", "", "", 1]])
        config = dict(self.config, modalities=["skeleton"], num_frames=16,
                      class_id_csv=str(classes), train_csv=str(labels),
                      joint_pruning=True, joint_pruning_location="post_input_normalization",
                      gate_type="hard_concrete", init_keep_probability=.5,
                      batch_size=3,
                      classifier_dropout=0., l0_end_weight=0., max_steps=10,
                      warmup_steps=1,
                      skel_learning_rate=.001, class_learning_rate=.001, weight_decay=.01)
        with patch("models.lightning_asl.VideoMAEConfig.from_pretrained", return_value=VideoMAEConfig()), \
                redirect_stdout(io.StringIO()):
            model = SignClassificationLightning(deepcopy(config)).train()
            with patch.object(model, "log"), torch.random.fork_rng(devices=[]):
                torch.manual_seed(411)
                loss = model.training_step({"skeleton_keypoints": self.values,
                                            "labels": torch.tensor([0, 1, 0])}, 0)
                loss.backward()
            gradient = model.joint_pruning.joint_logits.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0)
            optimizer = model.configure_optimizers()["optimizer"]
            optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
            self.assertEqual(len(optimized), len(set(optimized)))
            self.assertEqual(set(optimized), {id(p) for p in model.parameters() if p.requires_grad})
            self.assertEqual(optimized.count(id(model.joint_pruning.joint_logits)), 1)
            checkpoint = {"state_dict": model.state_dict()}
            model.on_save_checkpoint(checkpoint)
            restored = SignClassificationLightning(deepcopy(config))
            restored.on_load_checkpoint(checkpoint)
            restored.load_state_dict(checkpoint["state_dict"], strict=True)
            self.assertIn("graph_encoder", checkpoint["landmark_selection_protocol"])
            with self.assertRaisesRegex(ValueError, "require explicit graph"):
                restored.on_load_checkpoint({"state_dict": model.state_dict()})
            altered = deepcopy(checkpoint)
            altered["landmark_selection_protocol"]["graph_encoder"]["subset_policy"] = "other"
            with self.assertRaisesRegex(ValueError, "protocol does not match"):
                restored.on_load_checkpoint(altered)


if __name__ == "__main__":
    unittest.main()
