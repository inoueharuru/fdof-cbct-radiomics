#!/usr/bin/env python3
"""Redraw Figure 3 from corrected strict n=60 OOF predictions.

The figure does not display sample size in panel text. The accompanying summary
records the actual number of aligned OOF predictions used for each analysis.
"""
from __future__ import annotations

import json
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
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ROOT = Path("private_workspace")
OUT_DIR = ROOT / "corrected_radiomics_v2" / "figure3_strict_oof_n60_20260729"

RAD_PATH = ROOT / "corrected_radiomics_v2" / "strict_nested_cv_20260729" / "oof_SVM.csv"
CLIN_PATH = ROOT / "data" / "clinical_only" / "oof_clinical.csv"
RESNET_PATH = (
    ROOT
    / "corrected_radiomics_v2"
    / "strict_dl_n60_valid_20260729"
    / "oof_strict_ResNet18_frozen.csv"
)
SIMPLE_PATH = (
    ROOT
    / "corrected_radiomics_v2"
    / "strict_dl_n60_valid_20260729"
    / "oof_strict_SimpleCNN.csv"
)


MODEL_STYLE = {
    "Radiomics SVM": {"color": "#1F5A7A", "lw": 2.2},
    "Clinical LR": {"color": "#8A8A8A", "lw": 2.0},
    "DL ResNet-18": {"color": "#C65D3B", "lw": 2.0},
    "Late fusion": {"color": "#2B7A4B", "lw": 2.2},
}


def _bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def _metric_block(y: np.ndarray, p: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(y, p)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    threshold = float(thresholds[best_idx])
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ci_low, ci_high = _bootstrap_auc_ci(y, p)
    return {
        "n": int(len(y)),
        "fd_positive": int(np.sum(y == 1)),
        "of_negative": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "auc_ci_low_bootstrap": ci_low,
        "auc_ci_high_bootstrap": ci_high,
        "ap_fd": float(average_precision_score(y, p)),
        "ap_of": float(average_precision_score(1 - y, 1 - p)),
        "brier": float(brier_score_loss(y, p)),
        "youden_threshold": threshold,
        "accuracy_youden": float((tp + tn) / len(y)),
        "sensitivity_youden": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity_youden": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision_youden": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
    }


def _decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    out = []
    n = len(y)
    for threshold in thresholds:
        pred = p >= threshold
        tp = np.sum((pred == 1) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        out.append(tp / n - fp / n * (threshold / (1 - threshold)))
    return np.asarray(out)


def load_aligned_data() -> tuple[pd.DataFrame, dict]:
    rad = pd.read_csv(RAD_PATH)[["patient_id", "y_true", "p_rad"]]
    clinical = pd.read_csv(CLIN_PATH)[["patient_id", "label", "p_clinical"]].rename(
        columns={"label": "y_clinical"}
    )
    resnet = pd.read_csv(RESNET_PATH).rename(columns={"y_true": "y_resnet"})
    simple = pd.read_csv(SIMPLE_PATH).rename(columns={"y_true": "y_simple"})

    all_counts = {
        "radiomics_SVM": int(len(rad)),
        "clinical_LR": int(len(clinical)),
        "ResNet18_frozen": int(len(resnet)),
        "SimpleCNN": int(len(simple)),
    }

    merged = (
        rad.merge(clinical, on="patient_id", how="inner")
        .merge(resnet, on="patient_id", how="inner")
        .merge(simple, on="patient_id", how="inner")
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    mismatch_cols = ["y_clinical", "y_resnet", "y_simple"]
    mismatches = {col: int((merged["y_true"] != merged[col]).sum()) for col in mismatch_cols}
    if any(mismatches.values()):
        raise ValueError(f"Label mismatches after patient_id alignment: {mismatches}")
    if len(merged) != 60:
        raise ValueError(f"Expected 60 aligned patients for Figure 3, got {len(merged)}.")

    missing = {
        "missing_from_resnet_vs_radiomics": sorted(set(rad.patient_id.astype(str)) - set(resnet.patient_id.astype(str))),
        "missing_from_simple_vs_radiomics": sorted(set(rad.patient_id.astype(str)) - set(simple.patient_id.astype(str))),
        "missing_from_clinical_vs_radiomics": sorted(set(rad.patient_id.astype(str)) - set(clinical.patient_id.astype(str))),
    }
    info = {
        "input_paths": {
            "radiomics_SVM": str(RAD_PATH),
            "clinical_LR": str(CLIN_PATH),
            "ResNet18_frozen": str(RESNET_PATH),
            "SimpleCNN": str(SIMPLE_PATH),
        },
        "file_sample_counts": all_counts,
        "common_aligned_sample_count_for_main_figure": int(len(merged)),
        "label_mismatches": mismatches,
        "missing_cases": missing,
    }
    return merged, info


def make_plot(df: pd.DataFrame, metrics: dict) -> None:
    y = df["y_true"].astype(int).to_numpy()
    prevalence = float(y.mean())
    models = {
        "Radiomics SVM": df["p_rad"].to_numpy(),
        "Clinical LR": df["p_clinical"].to_numpy(),
        "DL ResNet-18": df["p_ResNet18_frozen"].to_numpy(),
        "Late fusion": df["p_fusion_086_014"].to_numpy(),
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.5))
    ax_roc, ax_pr, ax_cal, ax_dca = axes.ravel()

    for name, p in models.items():
        style = MODEL_STYLE[name]
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(
            fpr,
            tpr,
            label=f"{name} (AUC {metrics[name]['roc_auc']:.3f})",
            color=style["color"],
            lw=style["lw"],
        )
    ax_roc.plot([0, 1], [0, 1], color="#B5B5B5", lw=1.0, ls="--")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.set_xlabel("1 - Specificity")
    ax_roc.set_ylabel("Sensitivity")
    ax_roc.set_title("A. ROC curve", loc="left", fontweight="bold")
    ax_roc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    for name, p in models.items():
        style = MODEL_STYLE[name]
        precision, recall, _ = precision_recall_curve(y, p)
        ax_pr.plot(
            recall,
            precision,
            label=f"{name} (AP {metrics[name]['ap_fd']:.3f})",
            color=style["color"],
            lw=style["lw"],
        )
    ax_pr.axhline(prevalence, color="#B5B5B5", lw=1.0, ls="--", label=f"Prevalence {prevalence:.2f}")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("B. Precision-recall curve", loc="left", fontweight="bold")
    ax_pr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    for name, p in models.items():
        style = MODEL_STYLE[name]
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
        ax_cal.plot(
            mean_pred,
            frac_pos,
            marker="o",
            ms=3.5,
            label=f"{name} (Brier {metrics[name]['brier']:.3f})",
            color=style["color"],
            lw=style["lw"],
        )
    ax_cal.plot([0, 1], [0, 1], color="#B5B5B5", lw=1.0, ls="--")
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1.02)
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Observed proportion")
    ax_cal.set_title("C. Calibration curve", loc="left", fontweight="bold")
    ax_cal.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    thresholds = np.linspace(0.01, 0.99, 99)
    treat_all = prevalence - (1 - prevalence) * (thresholds / (1 - thresholds))
    ax_dca.plot(thresholds, np.zeros_like(thresholds), color="#666666", lw=1.0, ls=":", label="Treat none")
    ax_dca.plot(thresholds, treat_all, color="#B5B5B5", lw=1.0, ls="--", label="Treat all")
    for name, p in models.items():
        style = MODEL_STYLE[name]
        nb = _decision_curve(y, p, thresholds)
        ax_dca.plot(thresholds, nb, label=name, color=style["color"], lw=style["lw"])
    ax_dca.set_xlim(0, 1)
    ax_dca.set_ylim(-0.10, 0.65)
    ax_dca.set_xlabel("Threshold probability")
    ax_dca.set_ylabel("Net benefit")
    ax_dca.set_title("D. Decision curve analysis", loc="left", fontweight="bold")
    ax_dca.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)

    for ax in axes.ravel():
        ax.grid(True, ls="--", lw=0.6, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.16, wspace=0.36, hspace=0.95)
    fig.savefig(OUT_DIR / "Figure3_JDR_strict_oof_n60.png", dpi=300)
    fig.savefig(OUT_DIR / "Figure3_JDR_strict_oof_n60.tiff", dpi=600)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, info = load_aligned_data()
    df["p_fusion_086_014"] = 0.86 * df["p_rad"] + 0.14 * df["p_ResNet18_frozen"]

    y = df["y_true"].astype(int).to_numpy()
    metrics = {
        "Radiomics SVM": _metric_block(y, df["p_rad"].to_numpy()),
        "Clinical LR": _metric_block(y, df["p_clinical"].to_numpy()),
        "DL ResNet-18": _metric_block(y, df["p_ResNet18_frozen"].to_numpy()),
        "DL SimpleCNN": _metric_block(y, df["p_SimpleCNN"].to_numpy()),
        "Late fusion": _metric_block(y, df["p_fusion_086_014"].to_numpy()),
    }

    df.to_csv(OUT_DIR / "aligned_strict_oof_for_figure3.csv", index=False)
    pd.DataFrame(
        [{"model": name, **vals} for name, vals in metrics.items()]
    ).to_csv(OUT_DIR / "figure3_strict_oof_metrics.csv", index=False)
    summary = {**info, "metrics": metrics}
    (OUT_DIR / "figure3_strict_oof_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    make_plot(df, metrics)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
