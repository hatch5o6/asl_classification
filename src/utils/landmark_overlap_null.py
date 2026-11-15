"""Exact three-language overlap tests for anatomy-stratified landmark subsets.

Run ``python src/utils/landmark_overlap_null.py`` to reproduce the overlap table.
Add ``--hand-side-invariant`` for the exploratory K=10 and K=24 follow-up.
The analysis only reads landmark JSONs. It does not train models or write results.
"""

import argparse
import json
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom


GROUPS = ((0, 468), (468, 501), (501, 522), (522, 543))
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RANK_DIRS = (
    PROJECT_ROOT / "data/informed_selection_hc/topk",
    PROJECT_ROOT / "data/asl_citizen/informed_selection_hc/topk",
    PROJECT_ROOT / "data/gsl/informed_selection_hc/topk",
)


def stratified_expectation(subsets):
    """Expected three-way overlap, preserving exact counts in each hand separately."""
    if len(subsets) != 3:
        raise ValueError("The null requires exactly three language subsets.")
    if any(not 0 <= index < 543 for subset in subsets for index in subset):
        raise ValueError("Landmark indices must be in [0, 542].")
    return sum(
        prod(sum(lo <= index < hi for index in subset) for subset in subsets)
        / (hi - lo) ** 2
        for lo, hi in GROUPS
    )


def triple_intersection_pmf(population, counts):
    """Finite-population PMF for three independent uniform fixed-size subsets."""
    if len(counts) != 3 or population < 1:
        raise ValueError("Provide three counts and a positive population size.")
    if any(count < 0 or count > population or int(count) != count for count in counts):
        raise ValueError("Subset counts must be integers within the population.")
    a, b, c = (int(count) for count in counts)
    values = np.arange(min(a, b, c) + 1)
    pmf = np.zeros(len(values))
    for pair_overlap in range(max(0, a + b - population), min(a, b) + 1):
        pair_probability = hypergeom.pmf(pair_overlap, population, a, b)
        pmf += pair_probability * hypergeom.pmf(values, population, pair_overlap, c)
    return pmf


def exact_overlap_test(subsets):
    """Return observed overlap, null expectation, and a one-sided exact p-value."""
    expectation = stratified_expectation(subsets)
    distribution = np.array([1.0])
    for lo, hi in GROUPS:
        counts = [sum(lo <= index < hi for index in subset) for subset in subsets]
        distribution = np.convolve(
            distribution, triple_intersection_pmf(hi - lo, counts)
        )
    if not np.isclose(distribution.sum(), 1.0):
        raise ArithmeticError("The null PMF does not sum to one.")
    if not np.isclose(np.dot(np.arange(len(distribution)), distribution), expectation):
        raise ArithmeticError("The PMF mean disagrees with the analytical expectation.")
    observed = len(set.intersection(*(set(subset) for subset in subsets)))
    p_value = float(distribution[observed:].sum())
    return observed, expectation, min(1.0, p_value)


def collapse_hand_sides(subset):
    """Merge corresponding hand positions, leaving face and body IDs unchanged."""
    if any(not 0 <= index < 543 or int(index) != index for index in subset):
        raise ValueError("Landmark indices must be integers in [0, 542].")
    return {index - 21 if index >= 522 else index for index in subset}


def hand_union_intersection_pmf(population, side_counts):
    """Exact intersection PMF for three independently sampled left/right unions.

    Each language samples its left and right hand independently, preserving both
    original counts. Their intersection is hypergeometric. Conditional on the
    resulting union size, that union is uniform over anatomical hand positions.
    Mixing over all three union sizes avoids conditioning on observed bilateral
    duplication or treating the two hands as 42 interchangeable positions.
    """
    if population < 1 or int(population) != population or len(side_counts) != 3:
        raise ValueError("Provide a positive population and three count pairs.")
    population = int(population)
    union_choices = []
    for counts in side_counts:
        if len(counts) != 2 or any(
            count < 0 or count > population or int(count) != count for count in counts
        ):
            raise ValueError("Each pair must contain valid left/right counts.")
        left, right = (int(count) for count in counts)
        union_choices.append([
            (
                left + right - overlap,
                float(hypergeom.pmf(overlap, population, left, right)),
            )
            for overlap in range(
                max(0, left + right - population), min(left, right) + 1
            )
        ])
    distribution = np.zeros(population + 1)
    for choices in product(*union_choices):
        counts = [size for size, _ in choices]
        weight = prod(probability for _, probability in choices)
        pmf = triple_intersection_pmf(population, counts)
        distribution[:len(pmf)] += weight * pmf
    return distribution


def hand_side_invariant_overlap_test(subsets):
    """Test collapsed overlap against the original per-hand-count-preserving null."""
    stratified_expectation(subsets)  # Validate the three subsets and index range.
    subsets = [set(subset) for subset in subsets]
    collapsed = [collapse_hand_sides(subset) for subset in subsets]
    side_counts = [
        (
            sum(501 <= index < 522 for index in subset),
            sum(522 <= index < 543 for index in subset),
        )
        for subset in subsets
    ]
    distribution = hand_union_intersection_pmf(21, side_counts)
    expectation = 21 * prod(
        1 - (1 - left / 21) * (1 - right / 21)
        for left, right in side_counts
    )
    for lo, hi in GROUPS[:2]:
        counts = [sum(lo <= index < hi for index in subset) for subset in subsets]
        expectation += prod(counts) / (hi - lo) ** 2
        distribution = np.convolve(
            distribution, triple_intersection_pmf(hi - lo, counts)
        )
    if not np.isclose(distribution.sum(), 1.0):
        raise ArithmeticError("The hand-side-invariant null PMF does not sum to one.")
    if not np.isclose(np.dot(np.arange(len(distribution)), distribution), expectation):
        raise ArithmeticError("The collapsed PMF mean disagrees with its expectation.")
    observed = len(set.intersection(*collapsed))
    p_value = float(distribution[observed:].sum())
    return observed, expectation, min(1.0, p_value)


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in the input order."""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("P-values must be in [0, 1].")
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        previous = min(1.0, max(previous, p_values[index] * (len(p_values) - rank)))
        adjusted[index] = previous
    return adjusted


def results_for_budgets(
    budgets=(270, 100, 48, 24, 10), rank_dirs=RANK_DIRS,
    hand_side_invariant=False,
):
    """Read top-K JSONs and apply Holm correction within the supplied budgets."""
    rows = []
    for budget in budgets:
        subsets = []
        for directory in rank_dirs:
            indices = json.loads((Path(directory) / f"top_{budget}_indices.json").read_text())
            if len(indices) != budget or len(set(indices)) != budget:
                raise ValueError(f"Expected {budget} unique landmarks in {directory}.")
            subsets.append(set(indices))
        test = hand_side_invariant_overlap_test if hand_side_invariant else exact_overlap_test
        observed, expected, p_value = test(subsets)
        rows.append(dict(K=budget, observed=observed, expected=expected, p=p_value))
    adjusted = holm_adjust([row["p"] for row in rows])
    for row, adjusted_p in zip(rows, adjusted):
        row["adjusted_p"] = adjusted_p
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--hand-side-invariant", action="store_true")
    args = parser.parse_args()
    budgets = args.budgets or (
        [10, 24] if args.hand_side_invariant else [270, 100, 48, 24, 10]
    )
    print("K\tobserved\texpected\texact_p\tHolm_p")
    for row in results_for_budgets(budgets, hand_side_invariant=args.hand_side_invariant):
        print(
            f"{row['K']}\t{row['observed']}\t{row['expected']:.8f}\t"
            f"{row['p']:.9g}\t{row['adjusted_p']:.9g}"
        )


if __name__ == "__main__":
    main()
