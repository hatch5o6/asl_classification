"""Prevent the initial-five seed history from reverting to a first-ten split."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_seed_extension.py"
SPEC = importlib.util.spec_from_file_location("audit_seed_extension", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class SeedExtensionTests(unittest.TestCase):
    def test_initial_and_added_partition_pooled_seeds(self):
        for corpus in audit.CORPORA:
            with self.subTest(corpus=corpus):
                initial = audit.INITIAL_SEEDS[corpus]
                added = audit.ADDED_SEEDS[corpus]
                self.assertEqual(initial, tuple(range(4000, 4005)))
                self.assertEqual(added[0], 4005)
                self.assertEqual(len(added), 15 if corpus == "GSL" else 5)
                self.assertFalse(set(initial) & set(added))
                self.assertEqual(
                    audit.POOLED_SEEDS[corpus],
                    tuple(range(4000, 4020 if corpus == "GSL" else 4010)),
                )

    def test_each_analysis_has_a_separate_fifteen_contrast_family(self):
        def fake_comparison(corpus, budget, seeds):
            return {
                "corpus": corpus,
                "K": budget,
                "n": len(seeds),
                "delta": 1.0,
                "ci95": [-1.0, 3.0],
                "p": .5,
            }

        with patch.object(audit, "comparison", side_effect=fake_comparison) as compare:
            with patch.object(audit, "holm_adjust", wraps=audit.holm_adjust) as holm:
                result = audit.sensitivity_results()

        self.assertEqual(compare.call_count, 45)
        self.assertEqual(holm.call_count, 3)
        self.assertTrue(all(len(call.args[0]) == 15 for call in holm.call_args_list))
        for name, groups in (
            ("initial_five", audit.INITIAL_SEEDS),
            ("added_only", audit.ADDED_SEEDS),
            ("pooled", audit.POOLED_SEEDS),
        ):
            self.assertEqual(len(result[name]), 15)
            for row in result[name]:
                self.assertEqual(row["n"], len(groups[row["corpus"]]))
            self.assertEqual(result["summary"][name]["holm_significant_contrasts"], 0)
        self.assertNotIn("first_ten", result)
        self.assertNotIn("additional_ten_gsl", result)
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
