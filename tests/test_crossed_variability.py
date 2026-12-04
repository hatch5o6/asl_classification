"""Arithmetic checks for the descriptive draw-by-seed reanalysis."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "crossed_variability", ROOT / "scripts/analyze_crossed_variability.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class CrossedVariabilityTests(unittest.TestCase):
    def test_independent_additive_and_interaction_oracle(self):
        # Grand mean 10, draw effects [-2, 2], seed effects [-1, 1],
        # and interaction [[.5, -.5], [-.5, .5]].
        result = analysis.describe_matrix([[7.5, 8.5], [10.5, 13.5]])
        self.assertEqual(result["mean_learned_minus_matched_pp"], 10)
        self.assertEqual(result["draw_mean_differences_pp"], [8, 12])
        self.assertEqual(result["seed_mean_differences_pp"], [9, 11])
        self.assertEqual(result["observed_centered_sums_of_squares_pp2"], {
            "draw": 16, "seed": 4, "interaction_remainder": 1})
        self.assertEqual(result["observed_total_centered_sum_of_squares_pp2"], 21)
        self.assertEqual(result["interaction_remainder_pp"], [[.5, -.5], [-.5, .5]])
        self.assertAlmostEqual(sum(result["observed_sum_of_squares_fractions"].values()), 1)

    def test_shared_seed_effect_is_not_reinterpreted_as_independent_cells(self):
        result = analysis.describe_matrix([[0, 6], [0, 6], [0, 6]])
        self.assertEqual(result["matched_draw_means_range_pp"], 0)
        self.assertEqual(result["draw_mean_sample_sd_pp"], 0)
        self.assertEqual(result["observed_sum_of_squares_fractions"]["seed"], 1)
        self.assertEqual(result["n_recognizer_seeds"], 2)

    def test_constant_data_have_undefined_fractions_not_nan(self):
        result = analysis.describe_matrix([[3, 3], [3, 3]])
        self.assertTrue(all(x is None for x in result["observed_sum_of_squares_fractions"].values()))
        json.dumps(result, allow_nan=False)

    def test_rectangular_decomposition_is_translation_and_transpose_consistent(self):
        values = [[1, 2, 3], [-3, 4, 7]]
        a = analysis.describe_matrix(values)
        b = analysis.describe_matrix([[x + 8 for x in row] for row in values])
        c = analysis.describe_matrix([list(column) for column in zip(*values)])
        for name, value in a["observed_centered_sums_of_squares_pp2"].items():
            self.assertAlmostEqual(value, b["observed_centered_sums_of_squares_pp2"][name])
        self.assertAlmostEqual(a["observed_centered_sums_of_squares_pp2"]["draw"],
                               c["observed_centered_sums_of_squares_pp2"]["seed"])

    def test_invalid_designs_and_values_are_rejected(self):
        cases = ([], [[1, 2]], [[1], [2]], [[1, 2], [3, 4, 5]],
                 [[1, True], [3, 4]], [[1, float("nan")], [3, 4]],
                 [[1, float("inf")], [3, 4]], [[1, 101], [3, 4]])
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                analysis.describe_matrix(case)

    def source(self):
        control = {"n_draws": 2, "n_seeds": 2, "learned_mean": 70,
                   "matched_mean": 60, "learned_minus_matched": 10,
                   "paired_differences_draw_by_seed": [[7.5, 8.5], [10.5, 13.5]]}
        return {"units": "test accuracy percentage points", "crossed_k10": {
            corpus: deepcopy(control) for corpus in analysis.CORPORA},
            "rules": {corpus: {"learned10": {"values": [69, 71]}}
                      for corpus in analysis.CORPORA}}

    def test_arm_specific_seed_variation_is_not_mistaken_for_shared_noise(self):
        source = self.source()
        for corpus in analysis.CORPORA:
            source["rules"][corpus]["learned10"]["values"] = [60, 80]
            source["crossed_k10"][corpus].update(
                paired_differences_draw_by_seed=[[-1, 19], [1, 21]],
                matched_mean=60)
        result = analysis.analyze(source)["results"]["gsl"]
        self.assertGreater(result["seed_mean_sample_sd_pp"], 14)
        self.assertEqual(result["arms"]["matched_seed_mean_sample_sd_pp"], 0)
        self.assertEqual(result["arms"]["matched_accuracy_by_draw_and_seed_percent"],
                         [[61, 61], [59, 59]])

    def test_missing_or_inconsistent_learned_seed_values_are_rejected(self):
        for values in (None, [70], [70, 75], [float("nan"), 70], [True, 70]):
            source = self.source()
            source["rules"]["gsl"]["learned10"]["values"] = values
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "learned-arm"):
                analysis.analyze(source)

    def test_aggregate_means_and_dimensions_are_cross_checked(self):
        source = self.source()
        result = analysis.analyze(source)
        self.assertEqual(result["results"]["gsl"]["matched_accuracy_by_draw_percent"], [62, 58])
        self.assertFalse(result["new_predictions_generated"])
        for key in ("n_draws", "n_seeds", "learned_mean", "learned_minus_matched"):
            changed = deepcopy(source)
            changed["crossed_k10"]["gsl"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                analysis.analyze(changed)
        source["units"] = "accuracy fraction"
        with self.assertRaises(ValueError):
            analysis.analyze(source)

    def test_missing_corpus_and_existing_output_are_rejected(self):
        source = self.source()
        del source["crossed_k10"]["gsl"]
        with self.assertRaises(ValueError):
            analysis.analyze(source)
        with tempfile.TemporaryDirectory(prefix="asl_crossed_variability_") as directory:
            path = Path(directory) / "report.json"
            analysis.write_new(path, {"preserve": True})
            with self.assertRaises(FileExistsError):
                analysis.write_new(path, {"preserve": False})
            self.assertEqual(json.loads(path.read_text()), {"preserve": True})


if __name__ == "__main__":
    unittest.main()
