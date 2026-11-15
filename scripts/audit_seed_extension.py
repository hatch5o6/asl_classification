"""Reproduce the initial, added-only, and pooled seed sensitivity analyses.

Run from the repository root with ``python -B scripts/audit_seed_extension.py``.
The script reads configurations and results, prints JSON, and never trains or
writes files. All p-values and confidence intervals are nominal fixed-N summaries.
Every corpus initially had five seeds. The extension added five seeds on AUTSL
and ASL Citizen and fifteen on GSL. Allocation was fixed before any added run
finished, but depended on the initial results rather than a prespecified design.
"""

from functools import cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from utils.landmark_overlap_null import holm_adjust


CORPORA = {
    "AUTSL": PROJECT_ROOT / "configs/stage2_hc/autsl",
    "ASL Citizen": PROJECT_ROOT / "configs/stage2_ext/asl_citizen",
    "GSL": PROJECT_ROOT / "configs/stage2_hc/gsl",
}
BUDGETS = (270, 100, 48, 24, 10)
INITIAL_SEEDS = {corpus: tuple(range(4000, 4005)) for corpus in CORPORA}
ADDED_SEEDS = {
    corpus: tuple(range(4005, 4020 if corpus == "GSL" else 4010))
    for corpus in CORPORA
}
POOLED_SEEDS = {
    corpus: INITIAL_SEEDS[corpus] + ADDED_SEEDS[corpus] for corpus in CORPORA
}


@cache
def accuracy(corpus, budget, seed):
    path = CORPORA[corpus] / f"topk{budget}_seed{seed}.yaml"
    config = yaml.safe_load(path.read_text())
    if config["seed"] != seed or config["joint_pruning"] is not False:
        raise ValueError(f"Unexpected seed or active gate in {path}.")
    files = list((Path(config["save"]) / "predictions").glob("*.metrics.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one test metrics file for {path}, got {len(files)}.")
    value = float(json.loads(files[0].read_text())["accuracy"])
    if not 0 <= value <= 1:
        raise ValueError(f"Accuracy is outside [0, 1] for {path}.")
    return value * 100


def comparison(corpus, budget, seeds):
    selected = np.array([accuracy(corpus, budget, seed) for seed in seeds])
    full = np.array([accuracy(corpus, 543, seed) for seed in seeds])
    differences = selected - full
    interval = stats.t.interval(
        .95, len(seeds) - 1, loc=differences.mean(), scale=stats.sem(differences)
    )
    return {
        "corpus": corpus,
        "K": budget,
        "n": len(seeds),
        "delta": float(differences.mean()),
        "ci95": [float(value) for value in interval],
        "p": float(stats.ttest_rel(selected, full).pvalue),
    }


def sensitivity_results():
    result = {
        "protocol": {
            "initial_seeds": INITIAL_SEEDS,
            "added_seeds": ADDED_SEEDS,
            "pooled_seeds": POOLED_SEEDS,
            "extension": "one allocation after inspecting five initial seeds per corpus",
            "allocation_fixed_before_added_runs_finished": True,
            "correction_family": "15 top-K versus full contrasts across three corpora",
            "holm_applied_separately_within_each_analysis": True,
            "inference": "nominal paired fixed-N intervals and p-values",
            "adaptive_sample_size_corrected": False,
        }
    }
    result["summary"] = {}
    for name, corpus_seeds in (
        ("initial_five", INITIAL_SEEDS),
        ("added_only", ADDED_SEEDS),
        ("pooled", POOLED_SEEDS),
    ):
        rows = []
        for corpus in CORPORA:
            seeds = corpus_seeds[corpus]
            rows.extend(comparison(corpus, budget, seeds) for budget in BUDGETS)
        for row, adjusted in zip(rows, holm_adjust([row["p"] for row in rows])):
            row["holm_p"] = float(adjusted)
        result[name] = rows
        result["summary"][name] = {
            "holm_significant_contrasts": sum(row["holm_p"] < .05 for row in rows),
            "all_nine_compact_contrasts_positive": all(
                row["delta"] > 0 for row in rows if row["K"] in (24, 48, 100)
            ),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(sensitivity_results(), sort_keys=True))
