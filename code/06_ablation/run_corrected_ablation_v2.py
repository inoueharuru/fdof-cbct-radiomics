#!/usr/bin/env python3
"""Corrected feature-class ablation under strict nested OOF evaluation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", ".cache/matplotlib"
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_radiomics_nested_cv"))
from run_strict_nested_radiomics_v2 import (  # noqa: E402
    LABEL_COL,
    N_SPLITS,
    SEED,
    build_design_matrix,
    fit_predict_model,
    load_inputs,
    metrics_from_oof,
    select_features_for_training,
)


OUT_DIR = Path("private_workspace/corrected_radiomics_v2/ablation_strict_nested_20260729")


def is_shape(feature: str) -> bool:
    return "_shape_" in feature or feature.startswith("original_shape_")


def is_firstorder(feature: str) -> bool:
    return "firstorder" in feature.lower()


def is_texture(feature: str) -> bool:
    s = feature.lower()
    return any(k in s for k in ["_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_"])


def subset_features(all_features: list[str], subset: str) -> list[str]:
    selected = []
    for feature in all_features:
        shape = is_shape(feature)
        first = is_firstorder(feature)
        texture = is_texture(feature)
        if subset == "shape" and shape:
            selected.append(feature)
        elif subset == "firstorder" and first:
            selected.append(feature)
        elif subset == "texture" and texture:
            selected.append(feature)
        elif subset == "shape_firstorder" and (shape or first):
            selected.append(feature)
        elif subset == "shape_texture" and (shape or texture):
            selected.append(feature)
        elif subset == "firstorder_texture" and (first or texture):
            selected.append(feature)
        elif subset == "all_rad" and (shape or first or texture):
            selected.append(feature)
    return selected


def run_subset(subset_key: str, subset_label: str, all_features: list[str], a: pd.DataFrame, b: pd.DataFrame) -> dict:
    features = subset_features(all_features, subset_key)
    y = a[LABEL_COL].astype(int).to_numpy()
    ids = a["patient_id"].astype(str).to_numpy()
    outer = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rows = []
    fold_rows = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(a, y), 1):
        a_train = a.iloc[train_idx].reset_index(drop=True)
        b_train = b.iloc[train_idx].reset_index(drop=True)
        a_test = a.iloc[test_idx].reset_index(drop=True)
        y_train = y[train_idx]
        y_test = y[test_idx]

        base_features, info, _ = select_features_for_training(a_train, b_train, y_train, features)
        if not base_features:
            raise RuntimeError(f"{subset_key} fold {fold}: no base features selected.")
        x_train = build_design_matrix(a_train, base_features)
        x_test = build_design_matrix(a_test, base_features)
        prob, model_info = fit_predict_model("SVM", x_train, y_train, x_test)

        for pid, yt, pp in zip(ids[test_idx], y_test, prob):
            rows.append(
                {
                    "patient_id": pid,
                    "fold": fold,
                    "y_true": int(yt),
                    "p_rad": float(pp),
                    "subset": subset_key,
                }
            )
        fold_rows.append(
            {
                "subset": subset_key,
                "fold": fold,
                "candidate_feature_count": int(len(features)),
                "base_features": json.dumps(base_features, ensure_ascii=False),
                "design_feature_count": int(x_train.shape[1]),
                "model_info": json.dumps(model_info, ensure_ascii=False),
                **info,
            }
        )
        print(
            f"{subset_key} fold {fold:02d}: cand {len(features)} -> ICC {info['n_icc_ge_075']} -> "
            f"MW {info['n_mw_p_lt_005']} -> corr {info['n_corr_kept']} -> base {info['n_lasso_base']}",
            flush=True,
        )

    oof = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    oof_path = OUT_DIR / f"oof_{subset_key}.csv"
    oof.to_csv(oof_path, index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / f"fold_summary_{subset_key}.csv", index=False)
    return {"subset": subset_key, "label": subset_label, "candidate_feature_count": int(len(features)), "oof_path": str(oof_path), **metrics_from_oof(oof, "p_rad")}


def plot(metrics: pd.DataFrame) -> None:
    labels = metrics["label"].tolist()
    x = np.arange(len(labels))
    width = 0.24
    series = [
        ("auc", "ROC-AUC", "#2F5D7C"),
        ("ap_fd", "AP (FD)", "#D1843F"),
        ("ap_of", "AP (OF)", "#5A8F5B"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for idx, (col, label, color) in enumerate(series):
        ax.bar(x + (idx - 1) * width, metrics[col].to_numpy(), width=width, label=label, color=color, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_title("Corrected feature-class ablation (strict pooled OOF)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "Figure_ablation_corrected.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure_ablation_corrected.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a, b, _, all_features = load_inputs()
    subsets = [
        ("shape", "Shape only"),
        ("firstorder", "First-order only"),
        ("texture", "Texture only"),
        ("shape_firstorder", "Shape + First-order"),
        ("shape_texture", "Shape + Texture"),
        ("firstorder_texture", "First-order + Texture"),
        ("all_rad", "All features"),
    ]
    rows = [run_subset(key, label, all_features, a, b) for key, label in subsets]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / "ablation_strict_nested_metrics.csv", index=False)
    (OUT_DIR / "ablation_strict_nested_metrics.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot(metrics)
    print(metrics[["subset", "auc", "ap_fd", "ap_of", "brier"]].to_string(index=False))
    print(f"Saved corrected ablation outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
