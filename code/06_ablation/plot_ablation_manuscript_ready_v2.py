#!/usr/bin/env python3
"""Create a manuscript-ready corrected feature-class ablation figure."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", ".cache/matplotlib"
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("private_workspace/corrected_radiomics_v2/ablation_strict_nested_20260729")
METRICS = OUT_DIR / "ablation_strict_nested_metrics.csv"


def main() -> None:
    metrics = pd.read_csv(METRICS)
    labels = metrics["label"].tolist()
    x = np.arange(len(labels))
    width = 0.24
    series = [
        ("auc", "ROC-AUC", "#2F5D7C"),
        ("ap_fd", "AP (FD)", "#D1843F"),
        ("ap_of", "AP (OF)", "#5A8F5B"),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for idx, (col, label, color) in enumerate(series):
        ax.bar(
            x + (idx - 1) * width,
            metrics[col].to_numpy(),
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.34), frameon=False)

    fig.subplots_adjust(left=0.10, right=0.99, top=0.98, bottom=0.34)
    fig.savefig(OUT_DIR / "Figure_ablation_corrected_manuscript.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure_ablation_corrected_manuscript.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
