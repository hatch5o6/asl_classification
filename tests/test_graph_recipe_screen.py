"""Check the proposed small graph recipe matrix without any training or data."""

import copy
import importlib.util
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("graph_recipe", ROOT / "scripts/prepare_graph_recipe_screen.py")
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


SMOKE = ROOT / "configs/acl2027/stgcnpp_routeb_smoke/stgcnpp_gsl_full_smoke.yaml"


@unittest.skipUnless(SMOKE.exists(), "Needs the local GPU-tested smoke config, a per-run record not kept in the repository")
class GraphRecipeTests(unittest.TestCase):
    def setUp(self):
        self.base = yaml.safe_load(SMOKE.read_text())
        self.base.update(max_steps=10000, num_frames=16, seed=4300, joint_pruning=False, use_gating=False)
        self.base.pop("test_csv", None)

    def test_only_prespecified_recipe_fields_change_and_source_is_unchanged(self):
        before = copy.deepcopy(self.base)
        allowed = set(screen.RATES) | {"optimizer_name", "lr_schedule", "warmup_steps", "num_frames", "weight_decay",
                                       "sgd_momentum", "sgd_nesterov", "cosine_min_lr_ratio"}
        for config in screen.variants(self.base).values():
            changed = screen.typed_difference_keys(self.base, config)
            self.assertLessEqual(changed, allowed)
            self.assertFalse(config["joint_pruning"])
            self.assertFalse(config["use_gating"])
            self.assertNotIn("test_csv", config)
        self.assertEqual(self.base, before)

    def test_three_uniform_group_adamw_rates_are_not_sgd_rates(self):
        variants = screen.variants(self.base)
        self.assertEqual(len(variants), 5)
        for name, lr in (("adamw1e4_t16", .0001), ("adamw3e4_t16", .0003), ("adamw1e3_t16", .001)):
            config = variants[name]
            self.assertEqual({config[k] for k in screen.RATES}, {lr})
            self.assertEqual((config["num_frames"], config["optimizer_name"], config["lr_schedule"]), (16, "adamw", "linear"))
            self.assertEqual(config["weight_decay"], .01)
            self.assertNotIn("sgd_momentum", config)

    def test_temporal_pair_differs_only_in_frame_count(self):
        variants = screen.variants(self.base)
        a, b = variants["adamw3e4_t16"], variants["adamw3e4_t64"]
        self.assertEqual(screen.typed_difference_keys(a, b), {"num_frames"})
        self.assertEqual(b["num_frames"], 64)

    def test_sgd_anchor_records_all_adaptations_and_no_gates(self):
        config = screen.variants(self.base)["sgd5e2_t64"]
        self.assertEqual({config[k] for k in screen.RATES}, {.05})
        self.assertEqual((config["optimizer_name"], config["lr_schedule"], config["num_frames"]), ("sgd", "cosine", 64))
        self.assertEqual(config["weight_decay"], .0005)
        self.assertEqual(config["sgd_momentum"], .9)
        self.assertTrue(config["sgd_nesterov"])
        self.assertEqual(config["cosine_min_lr_ratio"], 0.)

    def test_development_protocol_cannot_silently_change(self):
        for change in ({"seed": 4301}, {"num_frames": 64}, {"max_steps": 20000}, {"joint_pruning": True},
                       {"test_csv": "data/gsl/test.csv"}, {"skeleton_encoder": "gru"}, {"use_adam_optimizer": True}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "development source"):
                screen.variants(dict(self.base, **change))

    def test_type_sensitive_lineage_detects_float_epoch_vs_integer_step_cadence(self):
        self.assertEqual({"val_interval"}, screen.typed_difference_keys(
            {"val_interval": 1.0, "max_steps": 32}, {"val_interval": 1, "max_steps": 32}))
        self.assertEqual(set(), screen.typed_difference_keys({"val_interval": 1.0}, {"val_interval": 1.0}))

    def test_type_sensitive_lineage_checks_nested_values_and_bool_is_not_int(self):
        self.assertEqual({"nested", "flag"}, screen.typed_difference_keys(
            {"nested": {"values": [1.0]}, "flag": True}, {"nested": {"values": [1]}, "flag": 1}))


if __name__ == "__main__":
    unittest.main()
