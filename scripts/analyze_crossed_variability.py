"""Describe existing K=10 draw-by-seed controls without new model evaluation.

The additive decomposition is exact arithmetic for the observed matrix. Its
sums of squares are not population variance components, significance tests,
equivalence tests, or prospective power estimates. Selector uncertainty is not
represented because the source conditions on one stage-1 ranking per corpus.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


CORPORA = ("autsl", "asl_citizen", "gsl")


def mean(values):
    return math.fsum(values) / len(values)


def describe_matrix(values):
    """Decompose Y[d,s] = grand mean + draw + seed + interaction remainder."""
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError("Need at least two draw rows")
    if any(not isinstance(row, list) or len(row) < 2 for row in values):
        raise ValueError("Need at least two seeds in each draw row")
    draws, seeds = len(values), len(values[0])
    if any(len(row) != seeds for row in values):
        raise ValueError("Draw-by-seed matrix must be rectangular")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or not -100 <= x <= 100
           for row in values for x in row):
        raise ValueError("Expected finite accuracy differences in percentage points")
    draw_means = [mean(row) for row in values]
    seed_means = [mean([row[s] for row in values]) for s in range(seeds)]
    grand = mean(draw_means)
    draw_effects = [x - grand for x in draw_means]
    seed_effects = [x - grand for x in seed_means]
    residual = [[values[d][s] - grand - draw_effects[d] - seed_effects[s]
                 for s in range(seeds)] for d in range(draws)]
    ss = {
        "draw": seeds * math.fsum(x * x for x in draw_effects),
        "seed": draws * math.fsum(x * x for x in seed_effects),
        "interaction_remainder": math.fsum(x * x for row in residual for x in row),
    }
    total = math.fsum((x - grand) ** 2 for row in values for x in row)
    if not math.isclose(math.fsum(ss.values()), total, abs_tol=1e-9, rel_tol=1e-12):
        raise ValueError("Crossed decomposition failed to reconstruct total variation")
    return {
        "n_draws": draws, "n_recognizer_seeds": seeds, "n_cells": draws * seeds,
        "mean_learned_minus_matched_pp": grand,
        "draw_mean_differences_pp": draw_means,
        "seed_mean_differences_pp": seed_means,
        "matched_draw_means_range_pp": max(draw_means) - min(draw_means),
        "draw_mean_sample_sd_pp": statistics.stdev(draw_means),
        "seed_mean_sample_sd_pp": statistics.stdev(seed_means),
        "observed_centered_sums_of_squares_pp2": ss,
        "observed_total_centered_sum_of_squares_pp2": total,
        "observed_sum_of_squares_fractions": {
            name: value / total if total > 0 else None for name, value in ss.items()
        },
        "interaction_remainder_pp": residual,
    }


def analyze(source):
    if source.get("units") != "test accuracy percentage points":
        raise ValueError("Source must explicitly use test accuracy percentage points")
    controls = source.get("crossed_k10", {})
    if set(controls) != set(CORPORA):
        raise ValueError("Expected controls for all three historical corpora")
    results = {}
    for corpus in CORPORA:
        control = controls[corpus]
        result = describe_matrix(control["paired_differences_draw_by_seed"])
        if (result["n_draws"], result["n_recognizer_seeds"]) != (
                control["n_draws"], control["n_seeds"]):
            raise ValueError(f"Source dimension mismatch for {corpus}")
        expected = control["learned_mean"] - control["matched_mean"]
        for value in (control["learned_minus_matched"], expected):
            if not math.isclose(result["mean_learned_minus_matched_pp"], value,
                                abs_tol=1e-9, rel_tol=1e-12):
                raise ValueError(f"Source mean mismatch for {corpus}")
        result["matched_accuracy_by_draw_percent"] = [
            control["learned_mean"] - difference
            for difference in result["draw_mean_differences_pp"]
        ]
        learned = source.get("rules", {}).get(corpus, {}).get("learned10", {}).get("values")
        if (not isinstance(learned, list) or len(learned) != result["n_recognizer_seeds"]
                or any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or not math.isfinite(x) or not 0 <= x <= 100 for x in learned)
                or not math.isclose(mean(learned), control["learned_mean"], abs_tol=1e-9)):
            raise ValueError(f"Missing or inconsistent learned-arm seed accuracies for {corpus}")
        matched = [[learned[s] - difference for s, difference in enumerate(row)]
                   for row in control["paired_differences_draw_by_seed"]]
        if any(not 0 <= x <= 100 for row in matched for x in row):
            raise ValueError(f"Reconstructed accuracy outside [0, 100] for {corpus}")
        matched_seed_means = [mean([row[s] for row in matched])
                              for s in range(result["n_recognizer_seeds"])]
        result["arms"] = {
            "column_order": "Same seed order as the source learned10.values and difference matrix",
            "learned_accuracy_by_seed_percent": learned,
            "learned_seed_sample_sd_pp": statistics.stdev(learned),
            "matched_accuracy_by_draw_and_seed_percent": matched,
            "matched_mean_accuracy_by_seed_percent": matched_seed_means,
            "matched_seed_mean_sample_sd_pp": statistics.stdev(matched_seed_means),
        }
        results[corpus] = result
    return {
        "schema_version": 2, "budget": 10,
        "encoder": "historical Transformer",
        "uses_existing_test_aggregates": True,
        "new_predictions_generated": False,
        "scope": "One fixed learned subset/allocation and the observed recognizer seeds per corpus",
        "interpretation": [
            "Each draw mean averages the same observed recognizer seeds, not independent new seeds.",
            "The matched-draw range is unchanged by subtracting the shared learned mean.",
            "The difference-matrix seed component mixes learned-arm and matched-arm seed variation; it is not shared recognizer-seed noise.",
            "Arm-specific seed summaries show whether either arm drives that component; shared seeds do not guarantee cancellation.",
            "Sums-of-squares fractions describe these cells, not population variance components.",
            "The remainder combines draw-by-seed interaction and any unseparated run effects.",
            "No selector-seed uncertainty, new confidence interval, equivalence test, or power estimate is supplied.",
            "These historical controls cannot establish precision for a new encoder or allocation.",
        ],
        "results": results,
    }


def write_new(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to replace existing analysis: {args.out}")
    raw = args.source.read_bytes()
    report = analyze(json.loads(raw))
    report.update(
        created_utc=datetime.now(timezone.utc).isoformat(),
        source={"path": str(args.source.resolve()), "sha256": hashlib.sha256(raw).hexdigest()},
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if args.out is not None:
        write_new(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
