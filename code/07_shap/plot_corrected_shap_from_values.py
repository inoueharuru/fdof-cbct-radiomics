#!/usr/bin/env python3
"""Plot SHAP figures from precomputed SHAP values without calling shap plotting."""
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


BASE = Path("private_workspace/corrected_radiomics_v2/strict_nested_cv_20260729")
FINAL_DIR = BASE / "final_full_data_signature"
SHAP_DIR = BASE / "shap_interpretation"


def short_name(name: str) -> str:
    text = name.replace("base__", "")
    text = text.replace("interaction__", "")
    text = text.replace("__x__", " × ")
    text = text.replace("original_", "orig_")
    text = text.replace("firstorder", "FO")
    text = text.replace("GrayLevel", "GL")
    text = text.replace("Dependence", "Dep")
    text = text.replace("NonUniformity", "NonUnif")
    text = text.replace("Emphasis", "Emph")
    return text


def main() -> None:
    matrix = pd.read_csv(FINAL_DIR / "final_full_data_signature_matrix.csv")
    shap_values = pd.read_csv(SHAP_DIR / "shap_values_final_full_data_svm.csv")
    importance = pd.read_csv(SHAP_DIR / "shap_feature_importance.csv")
    feature_cols = [c for c in matrix.columns if c not in ["patient_id", "label"]]
    shap_matrix = shap_values[feature_cols].to_numpy(dtype=float)

    # Recompute importance defensively in case plotting was interrupted midway.
    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "short_feature": [short_name(c) for c in feature_cols],
            "mean_abs_shap": np.abs(shap_matrix).mean(axis=0),
            "mean_shap": shap_matrix.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(SHAP_DIR / "shap_feature_importance.csv", index=False)

    top = importance.head(20).iloc[::-1]
    plt.figure(figsize=(8.2, 7.2))
    plt.barh(top["short_feature"], top["mean_abs_shap"], color="#3A6EA5")
    plt.xlabel("Mean |SHAP value|")
    plt.title("Corrected radiomics SVM feature importance")
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "Figure_SHAP_bar_corrected.png", dpi=300, bbox_inches="tight")
    plt.savefig(SHAP_DIR / "Figure_SHAP_bar_corrected.tiff", dpi=600, bbox_inches="tight")
    plt.close()

    top_features = importance.head(20)["feature"].tolist()
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    cmap = plt.get_cmap("coolwarm")
    for y_pos, feature in enumerate(top_features[::-1]):
        vals = matrix[feature].to_numpy(dtype=float)
        sv = shap_values[feature].to_numpy(dtype=float)
        finite = np.isfinite(vals)
        if finite.any():
            lo, hi = np.nanpercentile(vals[finite], [5, 95])
            denom = hi - lo if hi > lo else 1.0
            color_value = np.clip((vals - lo) / denom, 0, 1)
        else:
            color_value = np.zeros_like(vals)
        jitter = rng.normal(0, 0.06, size=len(sv))
        ax.scatter(sv, np.full(len(sv), y_pos) + jitter, c=color_value, cmap=cmap, s=18, alpha=0.82, linewidths=0)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels([short_name(f) for f in top_features[::-1]], fontsize=8.5)
    ax.set_xlabel("SHAP value (impact on FD prediction)")
    ax.set_title("Corrected radiomics SVM SHAP summary")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value")
    fig.tight_layout()
    fig.savefig(SHAP_DIR / "Figure_SHAP_beeswarm_corrected.png", dpi=300, bbox_inches="tight")
    fig.savefig(SHAP_DIR / "Figure_SHAP_beeswarm_corrected.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    print("Saved SHAP plots from precomputed values:")
    print(SHAP_DIR / "Figure_SHAP_bar_corrected.png")
    print(SHAP_DIR / "Figure_SHAP_beeswarm_corrected.png")


if __name__ == "__main__":
    main()
