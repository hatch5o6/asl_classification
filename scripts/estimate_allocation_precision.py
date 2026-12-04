"""Project allocation-contrast precision from the existing K=10 crossed controls.

The input is a report from scripts/analyze_crossed_variability.py. The learned
arm there is one fixed subset, so its accuracy is constant across draw rows. The
draw and interaction sums of squares of learned-minus-matched differences are
therefore exactly those of the matched arm. Two-way moment estimates give

    sigma2_draw = max(0, (MS_draw - MS_residual) / seeds)
    sigma2_run  = MS_residual

These are conditional random-effects moment estimates. The remainder combines
draw-by-seed interaction and unseparated run effects, not pure training noise.
The seed sum of squares of learned-minus-matched differences mixes both arms.
This scenario assumes a common additive seed effect cancels across allocations;
shared seeds alone do not establish that assumption. Any allocation-by-seed
variation is unestimated, so the scenario can understate uncertainty.

With D independent draws per allocation and S recognizer seeds per draw, an
allocation mean has variance (sigma2_draw + sigma2_run / S) / D. Two allocations
are compared on paired block differences with D - 1 degrees of freedom. The
optional unpaired scenario retains 2(D - 1) degrees of freedom.

These are planning numbers, not guarantees. They come from one allocation, one
encoder and five draws per corpus, so the variance estimates have only 4 and 8
degrees of freedom. A sensitivity scenario inflates both mean squares using
marginal chi-square bounds; it is not a joint confidence bound or a guaranteed
conservative design. Power figures use a quantile approximation, not an exact
noncentral-t calculation, and are nominal per-comparison figures without Holm.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from scipy import stats


DESIGNS = ((5, 3), (8, 2), (10, 1), (15, 1), (20, 1))
UPPER_BOUND_LEVEL = 0.8


def components(result, inflate_mean_squares=False):
    """Conditional moment estimates from one allocation, not pure variance attribution."""
    draws, seeds = result["n_draws"], result["n_recognizer_seeds"]
    if draws < 2 or seeds < 2:
        raise ValueError("Need at least two draws and two seeds to separate run noise")
    sums = result["observed_centered_sums_of_squares_pp2"]
    df_draw, df_residual = draws - 1, (draws - 1) * (seeds - 1)
    ms_draw, ms_residual = sums["draw"] / df_draw, sums["interaction_remainder"] / df_residual
    if inflate_mean_squares:
        lower = 1 - UPPER_BOUND_LEVEL
        ms_draw *= df_draw / stats.chi2.ppf(lower, df_draw)
        ms_residual *= df_residual / stats.chi2.ppf(lower, df_residual)
    return {"ms_draw": ms_draw, "ms_residual": ms_residual,
            "df_draw": df_draw, "df_residual": df_residual,
            "sigma2_draw": max(0.0, (ms_draw - ms_residual) / seeds),
            "sigma2_run": ms_residual}


def contrast(sigma2_draw, sigma2_run, draws, seeds, alpha=0.05, power=0.8, *, paired=True):
    """Nominal precision scenario conditional on common additive seed cancellation."""
    if type(draws) is not int or type(seeds) is not int or draws < 2 or seeds < 1:
        raise ValueError("Each allocation needs at least two draws and one seed")
    if (any(not math.isfinite(x) or x < 0 for x in (sigma2_draw, sigma2_run))
            or not 0 < alpha < 1 or not 0 < power < 1):
        raise ValueError("Expected nonnegative finite variances and valid alpha/power")
    standard_error = (2 * (sigma2_draw + sigma2_run / seeds) / draws) ** 0.5
    df = draws - 1 if paired else 2 * (draws - 1)
    critical = stats.t.ppf(1 - alpha / 2, df)
    return {"draws": draws, "seeds_per_draw": seeds, "runs_per_allocation": draws * seeds,
            "paired_blocks": paired, "alpha": alpha, "target_power": power,
            "df": df, "standard_error_pp": standard_error,
            "nominal_ci_half_width_pp": critical * standard_error,
            "quantile_approximation_difference_at_target_power_pp":
                (critical + stats.t.ppf(power, df)) * standard_error}


def analyze(report, designs=DESIGNS):
    if report.get("budget") != 10 or "results" not in report:
        raise ValueError("Expected a K=10 crossed-variability report")
    results = {}
    for corpus, result in report["results"].items():
        entry = {}
        for name, inflated in (("conditional_point_estimate", False), ("mean_square_sensitivity", True)):
            parts = components(result, inflated)
            entry[name] = {"components": parts, "designs": [
                contrast(parts["sigma2_draw"], parts["sigma2_run"], draws, seeds)
                for draws, seeds in designs]}
        results[corpus] = entry
    return {
        "schema_version": 2, "budget": 10, "encoder": report.get("encoder"),
        "contrast": "paired allocation differences under assumed common additive seed cancellation",
        "sensitivity_definition": f"inflate each mean square using its marginal {UPPER_BOUND_LEVEL:.0%} chi-square upper bound; not a joint bound",
        "limitations": [
            "Shared seeds do not guarantee cancellation; allocation-by-seed variation is unestimated.",
            "The residual combines interaction and unseparated run effects, not pure training noise.",
            "Nominal per-comparison widths omit Holm correction; power is a quantile approximation.",
            "The inflated-mean-square scenario is not a guaranteed conservative confidence bound.",
            "Variance components come from the learned-count allocation only; other allocations may differ.",
            "Five draws and three seeds per corpus give imprecise variance estimates.",
            "One fixed stage-1 ranking per corpus; selector-seed variation is not represented.",
            "Designs with one seed per draw cannot separate draw from seed variation within new data.",
            "Comparing the single learned subset with draws from its allocation is a different contrast, limited by that subset's own seed count.",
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
    parser.add_argument("--crossed", type=Path, required=True,
                        help="Report written by analyze_crossed_variability.py")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to replace existing analysis: {args.out}")
    raw = args.crossed.read_bytes()
    report = analyze(json.loads(raw))
    report.update(
        created_utc=datetime.now(timezone.utc).isoformat(),
        source={"path": str(args.crossed.resolve()), "sha256": hashlib.sha256(raw).hexdigest()},
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if args.out is not None:
        write_new(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
