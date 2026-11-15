"""
Print a results table for all trained models across AUTSL, ASL Citizen, GSL, and Multilingual.

Reads best val_acc from checkpoint filenames and test_acc from predictions/*.metrics.json.
Missing values are shown as "--".

Usage:
    python src/analysis/results_table.py
"""

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARCHIVE = os.path.expanduser(
    "~/groups/grp_asl_classification/nobackup/archive/SLR/models"
)

# (display_name, model_dir, joints)
MODELS = [
    # AUTSL
    ("AUTSL", "s_tslformer_claude_v2", 543),
    ("AUTSL topk_270", "informed_selection/topk_270", 270),
    ("AUTSL topk_100", "informed_selection/topk_100", 100),
    ("AUTSL topk_48", "informed_selection/topk_48", 48),
    ("AUTSL topk_24", "informed_selection/topk_24", 24),
    ("AUTSL topk_10", "informed_selection/topk_10", 10),
    ("AUTSL iter_270", "informed_selection/topk_270", 270),  # same model as topk_270
    ("AUTSL iter_100", "informed_selection/iterative_100", 100),
    ("AUTSL iter_48", "informed_selection/iterative_48", 48),
    ("AUTSL iter_24", "informed_selection/iterative_24", 24),
    ("AUTSL iter_10", "informed_selection/iterative_10", 10),
    # ASL Citizen
    ("ASL baseline", "asl_citizen/s", 543),
    ("ASL topk_270", "asl_citizen/informed_selection/topk_270", 270),
    ("ASL topk_100", "asl_citizen/informed_selection/topk_100", 100),
    ("ASL topk_48", "asl_citizen/informed_selection/topk_48", 48),
    ("ASL topk_24", "asl_citizen/informed_selection/topk_24", 24),
    ("ASL topk_10", "asl_citizen/informed_selection/topk_10", 10),
    ("ASL iter_270", "asl_citizen/informed_selection/topk_270", 270),  # same model as topk_270
    ("ASL iter_100", "asl_citizen/informed_selection/iterative_100", 100),
    ("ASL iter_48", "asl_citizen/informed_selection/iterative_48", 48),
    ("ASL iter_24", "asl_citizen/informed_selection/iterative_24", 24),
    ("ASL iter_10", "asl_citizen/informed_selection/iterative_10", 10),
    # GSL
    ("GSL baseline", "gsl/s", 543),
    ("GSL topk_270", "gsl/informed_selection/topk_270", 270),
    ("GSL topk_100", "gsl/informed_selection/topk_100", 100),
    ("GSL topk_48", "gsl/informed_selection/topk_48", 48),
    ("GSL topk_24", "gsl/informed_selection/topk_24", 24),
    ("GSL topk_10", "gsl/informed_selection/topk_10", 10),
    ("GSL iter_270", "gsl/informed_selection/topk_270", 270),  # same model as topk_270
    ("GSL iter_100", "gsl/informed_selection/iterative_100", 100),
    ("GSL iter_48", "gsl/informed_selection/iterative_48", 48),
    ("GSL iter_24", "gsl/informed_selection/iterative_24", 24),
    ("GSL iter_10", "gsl/informed_selection/iterative_10", 10),
    # Multilingual
    ("Multi baseline", "multilingual/s", 543),
    ("Multi topk_270", "multilingual/informed_selection/topk_270", 270),
    ("Multi topk_100", "multilingual/informed_selection/topk_100", 100),
    ("Multi topk_48", "multilingual/informed_selection/topk_48", 48),
    ("Multi topk_24", "multilingual/informed_selection/topk_24", 24),
    ("Multi topk_10", "multilingual/informed_selection/topk_10", 10),
    ("Multi iter_270", "multilingual/informed_selection/topk_270", 270),  # same model as topk_270
    ("Multi iter_100", "multilingual/informed_selection/iterative_100", 100),
    ("Multi iter_48", "multilingual/informed_selection/iterative_48", 48),
    ("Multi iter_24", "multilingual/informed_selection/iterative_24", 24),
    ("Multi iter_10", "multilingual/informed_selection/iterative_10", 10),
]


def get_best_val_acc(model_dir):
    """Get best val_acc from checkpoint filenames."""
    ckpt_dir = os.path.join(ARCHIVE, model_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    best = None
    for f in os.listdir(ckpt_dir):
        m = re.search(r"val_acc=(\d+\.\d+)", f)
        if m:
            val = float(m.group(1))
            if best is None or val > best:
                best = val
    return best


def get_test_acc(model_dir):
    """Get test accuracy from predictions/*.metrics.json."""
    pred_dir = os.path.join(ARCHIVE, model_dir, "predictions")
    if not os.path.isdir(pred_dir):
        return None
    for f in os.listdir(pred_dir):
        if f.endswith(".metrics.json"):
            with open(os.path.join(pred_dir, f)) as fh:
                data = json.load(fh)
            return data.get("accuracy")
    return None


def fmt(val):
    if val is None:
        return "--"
    return f"{val * 100:.2f}%"


def main():
    rows = []
    for display_name, model_dir, joints in MODELS:
        val_acc = get_best_val_acc(model_dir)
        test_acc = get_test_acc(model_dir)
        rows.append((display_name, joints, val_acc, test_acc))

    # Column widths
    name_w = max(len(r[0]) for r in rows)
    joint_w = 6
    acc_w = 8

    header = (
        f"{'Model':<{name_w}}  {'Joints':>{joint_w}}  "
        f"{'Val':>{acc_w}}  {'Test':>{acc_w}}"
    )
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    prev_dataset = None
    for display_name, joints, val_acc, test_acc in rows:
        dataset = display_name.split()[0]
        if prev_dataset and dataset != prev_dataset:
            print(sep)
        prev_dataset = dataset

        line = (
            f"{display_name:<{name_w}}  {joints:>{joint_w}}  "
            f"{fmt(val_acc):>{acc_w}}  {fmt(test_acc):>{acc_w}}"
        )
        print(line)

    print(sep)

    return rows


def plot_results(rows, out_path="results.png"):
    """2x2 subplot grid: one per dataset, showing topk + iterative val/test bars."""
    ds_configs = [
        ("AUTSL", "#4C72B0"),
        ("ASL",   "#DD8452"),
        ("GSL",   "#55A868"),
        ("Multi", "#C44E52"),
    ]
    joint_levels = [543, 270, 100, 48, 24, 10]
    x_labels = ["543", "270", "100", "48", "24", "10"]

    # Collect data: data[ds]["topk"|"iter"][joints] = (val, test)
    data = {}
    for display_name, joints, val_acc, test_acc in rows:
        ds = display_name.split()[0]
        if ds not in {d[0] for d in ds_configs}:
            continue
        if ds not in data:
            data[ds] = {"topk": {}, "iter": {}}
        if "iter" in display_name:
            data[ds]["iter"][joints] = (val_acc, test_acc)
        elif "baseline" in display_name or joints == 543:
            data[ds]["topk"][joints] = (val_acc, test_acc)
            data[ds]["iter"][joints] = (val_acc, test_acc)  # baseline shown in both
        else:
            data[ds]["topk"][joints] = (val_acc, test_acc)

    # Consistent colors across all subplots so the legend is universal
    SERIES = [
        # (key, approach, metric_idx, color,      label)
        ("topk_val",  "topk", 0, "#2166AC", "Top-K Val"),
        ("topk_test", "topk", 1, "#92C5DE", "Top-K Test"),
        ("iter_val",  "iter", 0, "#B2182B", "Iter Val"),
        ("iter_test", "iter", 1, "#F4A582", "Iter Test"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.flatten()

    bar_width = 0.18

    for ax_idx, (ds_name, _base_color) in enumerate(ds_configs):
        ax = axes[ax_idx]
        ds_data = data.get(ds_name)

        if not ds_data or not any(
            ds_data["topk"].get(j, (None, None))[0] is not None
            for j in joint_levels
        ):
            ax.set_title(f"{ds_name} (no data yet)", fontsize=13)
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels)
            continue

        x = np.arange(len(joint_levels))

        for s_idx, (_key, approach, metric_idx, color, label) in enumerate(SERIES):
            heights = []
            for j in joint_levels:
                pair = ds_data[approach].get(j, (None, None))
                val = pair[metric_idx]
                heights.append(val * 100 if val is not None else 0)

            offset = (s_idx - 1.5) * bar_width
            bars = ax.bar(
                x + offset, heights, bar_width,
                label=label, color=color,
                edgecolor="white", linewidth=0.5,
            )

            for bar, h in zip(bars, heights):
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=6,
                        fontweight="bold",
                    )

        # Compute y-axis range from this dataset's values
        all_h = []
        for approach in ("topk", "iter"):
            for j in joint_levels:
                pair = ds_data[approach].get(j, (None, None))
                for v in pair:
                    if v is not None:
                        all_h.append(v * 100)
        y_lo = max(0, min(all_h) - 8) if all_h else 0
        y_hi = min(100, max(all_h) + 5) if all_h else 100

        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel("Number of Joints", fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title(ds_name, fontsize=14, fontweight="bold")
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        "Informed Joint Selection: Top-K vs Iterative (Val / Test)",
        fontsize=16, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    all_rows = main()
    plot_results(all_rows)