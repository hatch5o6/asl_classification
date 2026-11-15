"""
Print and plot per-language test results for all multilingual models.

For each model the test was run four ways:
  - Combined multilingual test  → {model_dir}/predictions/
  - AUTSL only                  → {model_dir}/per_language/autsl/predictions/
  - ASL Citizen only            → {model_dir}/per_language/asl/predictions/
  - GSL only                    → {model_dir}/per_language/gsl/predictions/

Usage:
    python src/analysis/multilingual_results_table.py
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARCHIVE = os.path.expanduser(
    "~/groups/grp_asl_classification/nobackup/archive/SLR/models"
)

# Monolingual reference models — (joints, method, model_dir)
# Used to draw reference lines on per-language subplots.
MONOLINGUAL_MODELS = {
    "AUTSL": [
        (543, "baseline",   "s_tslformer_claude_v2"),
        (270, "topk",       "informed_selection/topk_270"),
        (100, "topk",       "informed_selection/topk_100"),
        ( 48, "topk",       "informed_selection/topk_48"),
        ( 24, "topk",       "informed_selection/topk_24"),
        ( 10, "topk",       "informed_selection/topk_10"),
        (100, "iterative",  "informed_selection/iterative_100"),
        ( 48, "iterative",  "informed_selection/iterative_48"),
        ( 24, "iterative",  "informed_selection/iterative_24"),
        ( 10, "iterative",  "informed_selection/iterative_10"),
    ],
    "ASL": [
        (543, "baseline",   "asl_citizen/s"),
        (270, "topk",       "asl_citizen/informed_selection/topk_270"),
        (100, "topk",       "asl_citizen/informed_selection/topk_100"),
        ( 48, "topk",       "asl_citizen/informed_selection/topk_48"),
        ( 24, "topk",       "asl_citizen/informed_selection/topk_24"),
        ( 10, "topk",       "asl_citizen/informed_selection/topk_10"),
        (100, "iterative",  "asl_citizen/informed_selection/iterative_100"),
        ( 48, "iterative",  "asl_citizen/informed_selection/iterative_48"),
        ( 24, "iterative",  "asl_citizen/informed_selection/iterative_24"),
        ( 10, "iterative",  "asl_citizen/informed_selection/iterative_10"),
    ],
    "GSL": [
        (543, "baseline",   "gsl/s"),
        (270, "topk",       "gsl/informed_selection/topk_270"),
        (100, "topk",       "gsl/informed_selection/topk_100"),
        ( 48, "topk",       "gsl/informed_selection/topk_48"),
        ( 24, "topk",       "gsl/informed_selection/topk_24"),
        ( 10, "topk",       "gsl/informed_selection/topk_10"),
        (100, "iterative",  "gsl/informed_selection/iterative_100"),
        ( 48, "iterative",  "gsl/informed_selection/iterative_48"),
        ( 24, "iterative",  "gsl/informed_selection/iterative_24"),
        ( 10, "iterative",  "gsl/informed_selection/iterative_10"),
    ],
}

# (display_name, model_dir, joints, method)
# method: "baseline" | "topk" | "iterative"
MULTILINGUAL_MODELS = [
    ("Baseline",     "multilingual/s",                                   543, "baseline"),
    ("Top-K 270",    "multilingual/informed_selection/topk_270",          270, "topk"),
    ("Top-K 100",    "multilingual/informed_selection/topk_100",          100, "topk"),
    ("Top-K 48",     "multilingual/informed_selection/topk_48",            48, "topk"),
    ("Top-K 24",     "multilingual/informed_selection/topk_24",            24, "topk"),
    ("Top-K 10",     "multilingual/informed_selection/topk_10",            10, "topk"),
    ("Iterative 100","multilingual/informed_selection/iterative_100",     100, "iterative"),
    ("Iterative 48", "multilingual/informed_selection/iterative_48",       48, "iterative"),
    ("Iterative 24", "multilingual/informed_selection/iterative_24",       24, "iterative"),
    ("Iterative 10", "multilingual/informed_selection/iterative_10",       10, "iterative"),
]


# ── helpers ──────────────────────────────────────────────────────────────────

def _read_metrics(pred_dir):
    """Return accuracy from the first *.metrics.json found in pred_dir, or None."""
    if not os.path.isdir(pred_dir):
        return None
    for f in os.listdir(pred_dir):
        if f.endswith(".metrics.json"):
            with open(os.path.join(pred_dir, f)) as fh:
                data = json.load(fh)
            return data.get("accuracy")
    return None


def get_best_val_acc(model_dir):
    ckpt_dir = os.path.join(ARCHIVE, model_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    best = None
    for f in os.listdir(ckpt_dir):
        m = re.search(r"val_acc=(\d+\.\d+)", f)
        if m:
            v = float(m.group(1))
            if best is None or v > best:
                best = v
    return best


def get_combined_test_acc(model_dir):
    return _read_metrics(os.path.join(ARCHIVE, model_dir, "predictions"))


def get_per_language_test_acc(model_dir, lang):
    return _read_metrics(
        os.path.join(ARCHIVE, model_dir, "per_language", lang, "predictions")
    )


def fmt(val):
    return "--" if val is None else f"{val * 100:.2f}%"


# ── table ────────────────────────────────────────────────────────────────────

def print_table():
    cols = ("Model", "Joints", "Val", "AUTSL", "ASL", "GSL", "Combined")
    widths = (15, 6, 7, 7, 7, 7, 9)
    header = "  ".join(f"{c:>{w}}" for c, w in zip(cols, widths))
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    rows = []
    prev_method = None
    for name, model_dir, joints, method in MULTILINGUAL_MODELS:
        if prev_method and method != prev_method:
            print(sep)
        prev_method = method

        val      = get_best_val_acc(model_dir)
        combined = get_combined_test_acc(model_dir)
        autsl    = get_per_language_test_acc(model_dir, "autsl")
        asl      = get_per_language_test_acc(model_dir, "asl")
        gsl      = get_per_language_test_acc(model_dir, "gsl")

        values = (name, joints, val, autsl, asl, gsl, combined)
        rows.append(values)

        line = "  ".join(
            f"{str(v) if i < 2 else fmt(v):>{w}}"
            for i, (v, w) in enumerate(zip(values, widths))
        )
        print(line)

    print(sep)
    return rows


# ── plot ─────────────────────────────────────────────────────────────────────

def plot_results(rows, out_path="multilingual_results.png"):
    """2×2 subplots: AUTSL / ASL / GSL / Combined.

    Each subplot shows accuracy vs number of joints for top-k and iterative.
    The baseline (543 joints) is shown as a dashed horizontal line.
    """
    LANGUAGES = [
        ("AUTSL",    2, "#4C72B0"),
        ("ASL",      3, "#DD8452"),
        ("GSL",      4, "#55A868"),
        ("Combined", 6, "#C44E52"),
    ]

    # Collect multilingual per-method data: {lang: {method: {joints: acc}}}
    data = {lang_name: {"topk": {}, "iterative": {}}
            for lang_name, _, _ in LANGUAGES}

    for name, model_dir, joints, method in MULTILINGUAL_MODELS:
        row_vals = {
            "AUTSL":    get_per_language_test_acc(model_dir, "autsl"),
            "ASL":      get_per_language_test_acc(model_dir, "asl"),
            "GSL":      get_per_language_test_acc(model_dir, "gsl"),
            "Combined": get_combined_test_acc(model_dir),
        }
        for lang_name, _, _ in LANGUAGES:
            acc = row_vals[lang_name]
            if acc is None:
                continue
            if method == "baseline":
                data[lang_name]["topk"][joints]      = acc * 100
                data[lang_name]["iterative"][joints] = acc * 100
            else:
                data[lang_name][method][joints] = acc * 100

    # No iterative_270 model — share topk_270 results at that point
    for lang_name, _, _ in LANGUAGES:
        if 270 in data[lang_name]["topk"] and 270 not in data[lang_name]["iterative"]:
            data[lang_name]["iterative"][270] = data[lang_name]["topk"][270]

    # Collect monolingual reference data: {lang: {method: {joints: acc}}}
    mono = {}
    for lang_name, mono_entries in MONOLINGUAL_MODELS.items():
        mono[lang_name] = {"topk": {}, "iterative": {}}
        for joints, method, model_dir in mono_entries:
            acc = get_combined_test_acc(model_dir)
            if acc is None:
                continue
            if method == "baseline":
                mono[lang_name]["topk"][joints]      = acc * 100
                mono[lang_name]["iterative"][joints] = acc * 100
            else:
                mono[lang_name][method][joints] = acc * 100
        # Share topk_270 for iterative at 270
        if 270 in mono[lang_name]["topk"] and 270 not in mono[lang_name]["iterative"]:
            mono[lang_name]["iterative"][270] = mono[lang_name]["topk"][270]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    JOINT_ORDER = [543, 270, 100, 48, 24, 10]
    X_LABELS    = ["543", "270", "100", "48", "24", "10"]
    x = np.arange(len(JOINT_ORDER))

    # (data_source_key, method_key, color, linestyle, label)
    # "multi" → multilingual data dict; "mono" → monolingual reference dict
    SERIES = [
        ("multi", "topk",      "#2166AC", "o-",   "Multi Top-K"),
        ("multi", "iterative", "#B2182B", "s--",  "Multi Iterative"),
        ("mono",  "topk",      "#4DAF4A", "^:",   "Mono Top-K"),
        ("mono",  "iterative", "#FF7F00", "D:",   "Mono Iterative"),
    ]

    for ax_idx, (lang_name, row_idx, _) in enumerate(LANGUAGES):
        ax = axes[ax_idx]
        lang_data = data[lang_name]
        has_any = any(lang_data[m] for m in ("topk", "iterative"))

        if not has_any:
            ax.set_title(f"{lang_name} (no data yet)", fontsize=13)
            ax.set_xticks(x)
            ax.set_xticklabels(X_LABELS)
            continue

        all_vals = []
        for src_key, method_key, color, linestyle, label in SERIES:
            # Monolingual reference not applicable to Combined subplot
            if src_key == "mono" and lang_name not in mono:
                continue
            src = lang_data if src_key == "multi" else mono[lang_name]
            ys = [src[method_key].get(j) for j in JOINT_ORDER]
            if all(v is None for v in ys):
                continue
            ys_plot = [v if v is not None else float("nan") for v in ys]
            lw = 2.0 if src_key == "multi" else 1.5
            ms = 7   if src_key == "multi" else 6
            ax.plot(x, ys_plot, linestyle, color=color, linewidth=lw,
                    markersize=ms, label=label)
            for xi, yi in zip(x, ys_plot):
                if not np.isnan(yi):
                    ax.annotate(f"{yi:.1f}", (xi, yi),
                                textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7, fontweight="bold",
                                color=color)
            all_vals.extend(v for v in ys if v is not None)

        if all_vals:
            y_lo = max(0, min(all_vals) - 5)
            y_hi = min(100, max(all_vals) + 5)
            ax.set_ylim(y_lo, y_hi)

        ax.set_xticks(x)
        ax.set_xticklabels(X_LABELS, fontsize=10)
        ax.set_xlabel("Number of Joints", fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title(f"Multilingual Model → {lang_name} Test Set",
                     fontsize=13, fontweight="bold")
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "Multilingual Model: Per-Language and Combined Test Accuracy",
        fontsize=15, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {out_path}")
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rows = print_table()
    plot_results(rows, out_path="multilingual_results.png")
