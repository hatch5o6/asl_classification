"""Validate the overlap null against exhaustive small-population enumeration."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.landmark_overlap_null import (
    collapse_hand_sides,
    exact_overlap_test,
    hand_side_invariant_overlap_test,
    hand_union_intersection_pmf,
    holm_adjust,
    results_for_budgets,
    stratified_expectation,
    triple_intersection_pmf,
)


class OverlapNullTests(unittest.TestCase):
    def test_matches_exhaustive_enumeration(self):
        for counts in ((2, 2, 1), (3, 2, 2), (0, 3, 2), (4, 4, 4)):
            with self.subTest(counts=counts):
                choices = [list(itertools.combinations(range(4), count)) for count in counts]
                histogram = np.zeros(min(counts) + 1)
                for selected in itertools.product(*choices):
                    histogram[len(set.intersection(*(set(s) for s in selected)))] += 1
                histogram /= histogram.sum()
                np.testing.assert_allclose(triple_intersection_pmf(4, counts), histogram)

    def test_null_mean(self):
        pmf = triple_intersection_pmf(21, (9, 3, 1))
        self.assertAlmostEqual(pmf.sum(), 1.0)
        self.assertAlmostEqual(np.dot(np.arange(len(pmf)), pmf), 3 / 49)

    def test_hands_are_separate_groups(self):
        subsets = [{501, 522}, {501, 523}, {501, 524}]
        self.assertAlmostEqual(stratified_expectation(subsets), 2 / 441)

    def test_empty_subset_has_no_overlap(self):
        self.assertEqual(exact_overlap_test([set(), {501}, {501}]), (0, 0.0, 1.0))

    def test_holm_order(self):
        np.testing.assert_allclose(holm_adjust([0.04, 0.001, 0.01]), [0.04, 0.003, 0.02])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            triple_intersection_pmf(4, (5, 1, 1))
        with self.assertRaises(ValueError):
            stratified_expectation([{543}, set(), set()])

    def test_current_paper_regression(self):
        rows = results_for_budgets()
        self.assertEqual([row["observed"] for row in rows], [213, 72, 42, 8, 1])
        self.assertAlmostEqual(rows[-1]["expected"], 3 / 49)
        self.assertAlmostEqual(rows[-1]["p"], 3 / 49)
        self.assertTrue(all(row["adjusted_p"] < 0.05 for row in rows[:-1]))
        self.assertGreater(rows[-1]["adjusted_p"], 0.05)


    def test_hand_side_mapping(self):
        self.assertEqual(
            collapse_hand_sides({0, 468, 501, 522, 542}),
            {0, 468, 501, 521},
        )
        with self.assertRaises(ValueError):
            collapse_hand_sides({543})

    def test_opposite_hand_positions_agree_after_collapsing(self):
        subsets = [{501}, {522}, {522}]
        self.assertEqual(exact_overlap_test(subsets), (0, 0.0, 1.0))
        observed, expected, p_value = hand_side_invariant_overlap_test(subsets)
        self.assertEqual(observed, 1)
        self.assertAlmostEqual(expected, 1 / 441)
        self.assertAlmostEqual(p_value, 1 / 441)

    def test_hand_union_null_matches_exhaustive_enumeration(self):
        population = 4
        for counts in (
            ((2, 1), (1, 2), (2, 2)),
            ((2, 0), (0, 1), (1, 1)),
            ((0, 0), (4, 4), (1, 1)),
        ):
            with self.subTest(counts=counts):
                choices = [
                    [
                        set(left) | set(right)
                        for left in itertools.combinations(range(population), a)
                        for right in itertools.combinations(range(population), b)
                    ]
                    for a, b in counts
                ]
                histogram = np.zeros(population + 1)
                for selected in itertools.product(*choices):
                    histogram[len(set.intersection(*selected))] += 1
                histogram /= histogram.sum()
                np.testing.assert_allclose(
                    hand_union_intersection_pmf(population, counts), histogram
                )

    def test_hand_union_null_mean(self):
        counts = ((9, 0), (3, 6), (1, 9))
        pmf = hand_union_intersection_pmf(21, counts)
        expected = 21 * np.prod([
            1 - (1 - left / 21) * (1 - right / 21)
            for left, right in counts
        ])
        self.assertAlmostEqual(pmf.sum(), 1.0)
        self.assertAlmostEqual(np.dot(np.arange(len(pmf)), pmf), expected)

    def test_invalid_hand_union_counts(self):
        for counts in (((5, 0), (1, 1), (1, 1)), ((1, 1), (1, 1))):
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    hand_union_intersection_pmf(4, counts)

    def test_hand_side_invariant_paper_regression(self):
        rows = results_for_budgets((10, 24), hand_side_invariant=True)
        self.assertEqual([row["observed"] for row in rows], [5, 12])
        np.testing.assert_allclose(
            [row["expected"] for row in rows],
            [1.5905872553102876, 9.044271695136864],
        )
        np.testing.assert_allclose(
            [row["p"] for row in rows],
            [0.0035072803635106216, 0.04644046601108579],
        )
        np.testing.assert_allclose(
            [row["adjusted_p"] for row in rows],
            [0.007014560727021243, 0.04644046601108579],
        )


if __name__ == "__main__":
    unittest.main()
