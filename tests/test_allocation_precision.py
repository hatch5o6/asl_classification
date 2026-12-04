"""Independent checks for the allocation-contrast precision projection."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


precision = load("allocation_precision", "scripts/estimate_allocation_precision.py")
crossed = load("crossed_variability_for_precision", "scripts/analyze_crossed_variability.py")


def two_way(matrix):
    """Draw and interaction sums of squares, computed directly with numpy."""
    matrix = np.asarray(matrix, dtype=float)
    grand = matrix.mean()
    rows = matrix.mean(axis=1, keepdims=True)
    columns = matrix.mean(axis=0, keepdims=True)
    return (matrix.shape[1] * ((rows - grand) ** 2).sum(),
            ((matrix - rows - columns + grand) ** 2).sum())


class AllocationPrecisionTests(unittest.TestCase):
    def test_fixed_learned_arm_leaves_matched_draw_and_interaction_terms(self):
        generator = np.random.default_rng(7)
        learned = generator.normal(60, 2, size=3)
        matched = generator.normal(58, 1.5, size=(5, 3))
        result = crossed.describe_matrix((learned[None, :] - matched).tolist())
        draw, interaction = two_way(matched)
        sums = result["observed_centered_sums_of_squares_pp2"]
        self.assertAlmostEqual(sums["draw"], draw, places=9)
        self.assertAlmostEqual(sums["interaction_remainder"], interaction, places=9)

    def result(self, ms_draw, ms_residual):
        return {"n_draws": 5, "n_recognizer_seeds": 3,
                "observed_centered_sums_of_squares_pp2": {
                    "draw": 4 * ms_draw, "seed": 0.0,
                    "interaction_remainder": 8 * ms_residual}}

    def test_hand_computed_components_and_contrast(self):
        parts = precision.components(self.result(3.0, 0.6))
        self.assertAlmostEqual(parts["sigma2_draw"], 0.8)
        self.assertAlmostEqual(parts["sigma2_run"], 0.6)
        row = precision.contrast(0.8, 0.6, draws=5, seeds=3, paired=False)
        # Var(allocation mean) = (0.8 + 0.6 / 3) / 5 = 0.2; t quantiles from tables, df = 8.
        self.assertEqual((row["df"], row["runs_per_allocation"]), (8, 15))
        self.assertAlmostEqual(row["standard_error_pp"], 0.4 ** 0.5)
        self.assertAlmostEqual(row["nominal_ci_half_width_pp"], 2.306004 * 0.4 ** 0.5, places=5)
        self.assertAlmostEqual(row["quantile_approximation_difference_at_target_power_pp"],
                               (2.306004 + 0.888890) * 0.4 ** 0.5, places=5)
        paired = precision.contrast(0.8, 0.6, draws=5, seeds=3)
        self.assertEqual(paired["df"], 4)
        self.assertAlmostEqual(paired["nominal_ci_half_width_pp"], 2.776445 * 0.4 ** 0.5, places=5)

    def test_standard_error_matches_simulated_random_effects_design(self):
        generator = np.random.default_rng(11)
        sigma_draw, sigma_run, draws, seeds, trials = 1.3, 0.8, 8, 2, 40000
        def allocation_means():
            effects = generator.normal(0, sigma_draw, size=(trials, draws, 1))
            noise = generator.normal(0, sigma_run, size=(trials, draws, seeds))
            return (effects + noise).mean(axis=(1, 2))
        simulated = np.std(allocation_means() - allocation_means())
        expected = precision.contrast(sigma_draw ** 2, sigma_run ** 2, draws, seeds)
        self.assertAlmostEqual(simulated / expected["standard_error_pp"], 1, delta=0.02)

    def test_negative_draw_component_is_truncated_and_bounds_are_wider(self):
        self.assertEqual(precision.components(self.result(0.5, 0.9))["sigma2_draw"], 0)
        point = precision.components(self.result(3.0, 0.6))
        upper = precision.components(self.result(3.0, 0.6), inflate_mean_squares=True)
        self.assertGreater(upper["ms_draw"], point["ms_draw"])
        self.assertGreater(upper["ms_residual"], point["ms_residual"])

    def test_report_shape_and_invalid_inputs(self):
        report = {"budget": 10, "encoder": "toy", "results": {"gsl": self.result(3.0, 0.6)}}
        out = precision.analyze(report, designs=((5, 3), (15, 1)))
        rows = out["results"]["gsl"]["conditional_point_estimate"]["designs"]
        self.assertEqual([row["runs_per_allocation"] for row in rows], [15, 15])
        self.assertLess(rows[1]["nominal_ci_half_width_pp"], rows[0]["nominal_ci_half_width_pp"])
        self.assertEqual(rows[1]["df"], 14)
        self.assertIn("not a joint bound", out["sensitivity_definition"])
        with self.assertRaises(ValueError):
            precision.analyze({"budget": 24, "results": {}})
        bad = self.result(3.0, 0.6)
        bad["n_recognizer_seeds"] = 1
        with self.assertRaises(ValueError):
            precision.components(bad)
        with self.assertRaises(ValueError):
            precision.contrast(1.0, 1.0, draws=1, seeds=3)
        for variances in ((-1, 1), (1, float("nan")), (float("inf"), 1)):
            with self.subTest(variances=variances), self.assertRaises(ValueError):
                precision.contrast(*variances, draws=15, seeds=1)


if __name__ == "__main__":
    unittest.main()
