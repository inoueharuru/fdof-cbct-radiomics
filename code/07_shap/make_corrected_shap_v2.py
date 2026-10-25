#!/usr/bin/env python3
"""Generate SHAP interpretation for the corrected final full-data SVM.

This uses the full-data final model for interpretation only. It is not an OOF
or external-validation performance estimate.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", ".cache/matplotlib"
)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


BASE = Path("private_workspace/corrected_radiomics_v2/strict_nested_cv_20260729")
FINAL_DIR = BASE / "final_full_data_signature"
OUT_DIR = BASE / "shap_interpretation"


def short_name(name: str) -> str:
    text = name.replace("base__", "")
    text = text.replace("interaction__", "")
    text = text.replace("__x__", " × ")
    text = text.replace("original_", "orig_")
    text = text.replace("firstorder", "FO")
    text = text.replace("GrayLevel", "GL")
    text = text.replace("Dependence", "Dep")
    text = text.replace("NonUniformity", "NonUnif")
    text = text.replace("SmallArea", "SmallArea")
    return text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matrix = pd.read_csv(FINAL_DIR / "final_full_data_signature_matrix.csv")
    model = joblib.load(FINAL_DIR / "final_svm_pipeline.joblib")

    feature_cols = [c for c in matrix.columns if c not in ["patient_id", "label"]]
    X = matrix[feature_cols].copy()
    y = matrix["label"].astype(int).to_numpy()
    ids = matrix["patient_id"].astype(str).to_numpy()

    def predict_fd(x):
        x_df = pd.DataFrame(x, columns=feature_cols)
        return model.predict_proba(x_df)[:, 1]

    background = X.sample(n=min(20, len(X)), random_state=42)
    explainer = shap.KernelExplainer(predict_fd, background)
    shap_values = explainer.shap_values(X, nsamples=300, silent=True)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)

    shap_df = pd.DataFrame(shap_values, columns=feature_cols)
    shap_df.insert(0, "patient_id", ids)
    shap_df.insert(1, "label", y)
    shap_df.to_csv(OUT_DIR / "shap_values_final_full_data_svm.csv", index=False)

    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "short_feature": [short_name(c) for c in feature_cols],
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(OUT_DIR / "shap_feature_importance.csv", index=False)

    top = importance.head(20).iloc[::-1]
    plt.figure(figsize=(8, 7))
    plt.barh(top["short_feature"], top["mean_abs_shap"], color="#3A6EA5")
    plt.xlabel("Mean |SHAP value|")
    plt.title("Corrected radiomics SVM feature importance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Figure_SHAP_bar_corrected.png", dpi=300, bbox_inches="tight")
    plt.savefig(OUT_DIR / "Figure_SHAP_bar_corrected.tiff", dpi=600, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X,
        feature_names=[short_name(c) for c in feature_cols],
        show=False,
        max_display=20,
        plot_size=(8, 7),
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Figure_SHAP_beeswarm_corrected.png", dpi=300, bbox_inches="tight")
    plt.savefig(OUT_DIR / "Figure_SHAP_beeswarm_corrected.tiff", dpi=600, bbox_inches="tight")
    plt.close()

    report = {
        "purpose": "Interpretation of final full-data corrected SVM only.",
        "n_patients": int(len(matrix)),
        "n_features": int(len(feature_cols)),
        "background_kmeans": int(min(20, len(X))),
        "nsamples": 300,
        "top10": importance.head(10).to_dict(orient="records"),
    }
    (OUT_DIR / "shap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
