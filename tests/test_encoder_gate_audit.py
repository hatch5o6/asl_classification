"""Verify the synthetic diagnostics without mistaking them for model validation."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "encoder_gate_audit", ROOT / "scripts/audit_encoder_gates.py")
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)
from models.skeleton_encoders import BertSkeletonEncoder


class GateAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_module.audit()

    def test_all_four_existing_encoders_pass_basic_gate_checks(self):
        self.assertEqual([row["encoder"] for row in self.report["results"]],
                         ["bert", "gru", "stgcn", "spoter"])
        for row in self.report["results"]:
            with self.subTest(encoder=row["encoder"]):
                self.assertTrue(all(row["checks"].values()), row["checks"])
                self.assertGreater(row["measurements"]["data_gradient_l2"], 0)

    def test_diagnostics_cannot_be_reported_as_training_approval(self):
        self.assertEqual(self.report["status"], "synthetic_diagnostics_only")
        self.assertEqual(self.report["device"], "cpu")
        self.assertEqual(self.report["optimizer_steps"], 0)
        self.assertFalse(self.report["benchmark_data_used"])
        self.assertTrue(all(row["ready_for_training"] is False
                            for row in self.report["results"]))
        json.dumps(self.report, allow_nan=False)

    def test_gcn_normalization_risk_remains_explicit(self):
        row = next(row for row in self.report["results"] if row["encoder"] == "stgcn")
        measurements = row["measurements"]
        self.assertGreater(measurements["positive_gate_input_relative_change"], 0.1)
        self.assertLess(measurements["positive_gate_post_bn_relative_change"], 0.001)
        self.assertTrue(any("Gate placement needs validation" in value for value in row["warnings"]))

    def test_spoter_variant_is_not_claimed_as_a_published_reproduction(self):
        row = next(row for row in self.report["results"] if row["encoder"] == "spoter")
        self.assertTrue(any("not a faithful" in value for value in row["warnings"]))

    def test_report_hashes_match_the_audited_sources(self):
        for relative, digest in self.report["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)

    def test_writer_refuses_to_replace_an_existing_report(self):
        with tempfile.TemporaryDirectory(prefix="asl_gate_audit_test_") as directory:
            path = Path(directory) / "audit.json"
            audit_module.write_new(path, {"original": True})
            with self.assertRaises(FileExistsError):
                audit_module.write_new(path, {"replacement": True})
            self.assertEqual(json.loads(path.read_text()), {"original": True})

    def test_unknown_encoder_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown encoders"):
            audit_module.audit(["unverified_model"])


class BertAttentionDropoutTests(unittest.TestCase):
    def encoder(self, rate=None):
        config = audit_module.small_config("bert")
        if rate is not None:
            config["bert_attention_dropout"] = rate
        with redirect_stdout(io.StringIO()):
            return BertSkeletonEncoder(6, 2, 8, config)

    def check_effective_rate(self, encoder, expected):
        self.assertEqual(encoder.encoder.config.attention_probs_dropout_prob, expected)
        for layer in encoder.encoder.encoder.layer:
            attention = layer.attention.self
            self.assertEqual(attention.dropout.p, expected)
            if hasattr(attention, "dropout_prob"):
                self.assertEqual(attention.dropout_prob, expected)

    def test_default_preserves_the_historical_effective_rate(self):
        self.check_effective_rate(self.encoder(), 0.1)

    def test_explicit_override_reaches_the_actual_attention_modules(self):
        self.check_effective_rate(self.encoder(0.27), 0.27)
        self.check_effective_rate(self.encoder(0.0), 0.0)

    def test_no_unused_attention_dropout_attribute_is_added(self):
        self.assertFalse(hasattr(self.encoder().encoder.config, "attention_dropout"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
