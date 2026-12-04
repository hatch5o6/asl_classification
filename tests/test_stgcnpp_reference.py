"""Test reference provenance and native-layout gate hooks offline on tiny fixtures."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stgcnpp_reference_audit", ROOT / "scripts/audit_stgcnpp_reference.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class PerJointScale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_joints = 3
        self.scale = torch.nn.Parameter(torch.tensor([0., 0.5, 1.]))

    def forward(self, values):
        return values * self.scale.view(1, 1, 3, 1)


class ReferenceAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="asl_graph_reference_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def capture_fixture(self):
        target = self.root / "reference"
        with patch.object(audit, "urlopen", side_effect=lambda url, timeout: io.BytesIO(url.encode())):
            manifest = audit.fetch_reference(target)
        return target, manifest

    def test_capture_pins_every_source_and_preserves_downloaded_bytes(self):
        target, manifest = self.capture_fixture()
        self.assertFalse(manifest["training_approved"])
        self.assertEqual(audit.verify_reference(target), manifest)
        for relative, metadata in manifest["files"].items():
            self.assertIn(audit.COMMIT, metadata["url"])
            self.assertEqual((target / relative).read_bytes(), metadata["url"].encode())
            self.assertEqual(audit.sha256(target / relative), metadata["sha256"])

    def test_existing_capture_is_not_replaced_or_downloaded_again(self):
        target = self.root / "existing"
        target.mkdir()
        marker = target / "preserve"
        marker.write_text("keep")
        with patch.object(audit, "urlopen") as download:
            with self.assertRaises(FileExistsError):
                audit.fetch_reference(target)
        download.assert_not_called()
        self.assertEqual(marker.read_text(), "keep")

    def test_partial_capture_has_no_valid_manifest(self):
        target = self.root / "partial"
        with patch.object(audit, "urlopen", side_effect=[io.BytesIO(b"license"), OSError("download failed")]):
            with self.assertRaises(OSError):
                audit.fetch_reference(target)
        self.assertTrue((target / "LICENSE").exists())
        self.assertFalse((target / "reference_manifest.json").exists())
        with self.assertRaises(FileNotFoundError):
            audit.verify_reference(target)

    def test_changed_source_is_rejected_before_import(self):
        target, _ = self.capture_fixture()
        path = target / "mmaction/models/backbones/stgcn.py"
        path.write_text("raise AssertionError('must not execute')")
        with self.assertRaisesRegex(ValueError, "Reference source changed"):
            with audit.reference_classes(target):
                self.fail("Changed source must never load")

    def test_changed_reference_identity_is_rejected(self):
        target, manifest = self.capture_fixture()
        manifest["commit"] = "wrong"
        (target / "reference_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unexpected reference identity"):
            audit.verify_reference(target)

    def test_existing_mmaction_namespace_is_not_replaced(self):
        target, _ = self.capture_fixture()
        existing = types.ModuleType("mmaction")
        with patch.dict(sys.modules, {"mmaction": existing}):
            with self.assertRaisesRegex(RuntimeError, "already loaded"):
                with audit.reference_classes(target):
                    self.fail("Do not replace an existing framework namespace")
            self.assertIs(sys.modules["mmaction"], existing)

    def test_vc_hook_matches_an_independent_joint_coordinate_oracle(self):
        values = torch.arange(2 * 6 * 5, dtype=torch.float32).reshape(2, 6, 5)
        pruner = PerJointScale()
        actual = audit.gate_normalized_vc(values, pruner)
        expected = values.clone()
        for joint in range(3):
            for coordinate in range(2):
                expected[:, joint * 2 + coordinate, :] *= pruner.scale[joint].detach()
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected_gradient = torch.stack([values[:, joint * 2:joint * 2 + 2].sum() for joint in range(3)])
        torch.testing.assert_close(pruner.scale.grad, expected_gradient)

    def test_vc_hook_rejects_wrong_axes_or_three_coordinate_features(self):
        for shape in ((2, 4, 5), (2, 9, 5), (2, 6, 5, 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "native VC"):
                audit.gate_normalized_vc(torch.ones(shape), PerJointScale())

    def test_invalid_gated_input_fails_before_backbone_execution(self):
        backbone = Mock()
        for values in (torch.ones(2, 16, 3, 2), torch.ones(2, 2, 16, 3, 2), torch.ones(2, 1, 16, 3, 3)):
            with self.assertRaisesRegex(ValueError, "one person"):
                audit.gated_forward(backbone, values, PerJointScale())
        with self.assertRaisesRegex(ValueError, "Unknown diagnostic"):
            audit.gated_forward(backbone, torch.ones(2, 1, 16, 3, 2), location="wrong")
        backbone.assert_not_called()

    def test_temporary_post_normalization_hook_is_removed_after_failure(self):
        class FailingBackbone(torch.nn.Module):
            data_bn_type = "VC"

            def __init__(self):
                super().__init__()
                self.data_bn = torch.nn.Identity()

            def forward(self, values):
                batch, people, frames, joints, coords = values.shape
                self.data_bn(values.permute(0, 1, 3, 4, 2).reshape(batch * people, joints * coords, frames))
                raise RuntimeError("intentional fixture failure")

        backbone = FailingBackbone()
        with self.assertRaisesRegex(RuntimeError, "intentional fixture failure"):
            audit.gated_forward(backbone, torch.ones(2, 1, 4, 3, 2), PerJointScale(),
                                location="post_input_normalization")
        self.assertEqual(len(backbone.data_bn._forward_hooks), 0)

    def test_report_writer_does_not_replace_an_existing_result(self):
        path = self.root / "report.json"
        audit.write_new(path, {"keep": True})
        with self.assertRaises(FileExistsError):
            audit.write_new(path, {"keep": False})
        self.assertEqual(json.loads(path.read_text()), {"keep": True})

    def test_parameter_counts_separate_adjacency_normalization_and_other_weights(self):
        class ToyBackbone(torch.nn.Module):
            def __init__(self, graph_cfg, **kwargs):
                super().__init__()
                joints = graph_cfg["layout"]["num_node"]
                self.num_stages = 2
                self.gcn = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
                for cell in self.gcn:
                    cell.A = torch.nn.Parameter(torch.zeros(3, joints, joints))
                self.data_bn = torch.nn.BatchNorm1d(2 * joints)
                self.head = torch.nn.Linear(2, 3)

        result = audit.parameter_scaling(ToyBackbone)
        self.assertFalse(result["anatomical_topology_proposal"])
        self.assertTrue(result["non_joint_dependent_parameter_count_is_constant"])
        self.assertEqual([case["joints"] for case in result["cases"]], [10, 24, 48, 100, 270, 543])
        for case in result["cases"]:
            joints = case["joints"]
            self.assertEqual(case["adjacency_parameters"], 6 * joints**2)
            self.assertEqual(case["input_normalization_parameters"], 4 * joints)
            self.assertEqual(case["remaining_parameters"], 9)
            self.assertEqual(case["backbone_parameters"], 6 * joints**2 + 4 * joints + 9)
            self.assertTrue(case["adjacency_count_matches_native_stages"])


if __name__ == "__main__":
    unittest.main()
