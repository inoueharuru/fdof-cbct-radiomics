#!/usr/bin/env python
"""Apply the locked n=60 radiomics SVM to the independent external cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ASSETS = SCRIPT_DIR / "model_assets"
LOCKED_THRESHOLD = 0.5065043515870072
SEED = 42
N_BOOTSTRAP = 2000


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "是"})


def build_design_matrix(features: pd.DataFrame, base_features: list[str]) -> pd.DataFrame:
    missing = sorted(set(base_features) - set(features.columns))
    if missing:
        raise ValueError(f"External extraction is missing locked base features: {missing}")
    columns: dict[str, np.ndarray] = {}
    for feature in base_features:
        columns[f"base__{feature}"] = pd.to_numeric(features[feature], errors="coerce").to_numpy(dtype=float)
    for i, first in enumerate(base_features):
        for second in base_features[i + 1 :]:
            columns[f"interaction__{first}__x__{second}"] = (
                pd.to_numeric(features[first], errors="coerce").to_numpy(dtype=float)
                * pd.to_numeric(features[second], errors="coerce").to_numpy(dtype=float)
            )
    return pd.DataFrame(columns, index=features.index).replace([np.inf, -np.inf], np.nan)


def stratified_auc_ci(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    estimates = []
    for _ in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)]
        )
        estimates.append(roc_auc_score(y[sample], probability[sample]))
    return tuple(float(value) for value in np.percentile(estimates, [2.5, 97.5]))


def exact_binomial_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total == 0:
        return np.nan, np.nan
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high


def evaluate(analysis_set: pd.DataFrame) -> dict:
    y = analysis_set["label_fd_1_of_0"].astype(int).to_numpy()
    probability = analysis_set["p_fd_locked_svm"].astype(float).to_numpy()
    if len(np.unique(y)) != 2:
        raise RuntimeError("The external analysis set must contain both FD and OF.")
    predicted = (probability >= LOCKED_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, probability))
    auc_low, auc_high = stratified_auc_ci(y, probability)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    sensitivity_ci = exact_binomial_ci(int(tp), int(tp + fn))
    specificity_ci = exact_binomial_ci(int(tn), int(tn + fp))
    accuracy = float(accuracy_score(y, predicted))
    accuracy_ci = exact_binomial_ci(int((predicted == y).sum()), int(len(y)))
    return {
        "analysis": "Exploratory external testing against all Excel diagnosis labels with a locked development model",
        "n": int(len(y)),
        "FD": int(y.sum()),
        "OF": int((1 - y).sum()),
        "roc_auc": auc,
        "roc_auc_bootstrap_95ci": [auc_low, auc_high],
        "ap_fd": float(average_precision_score(y, probability)),
        "ap_of": float(average_precision_score(1 - y, 1 - probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "locked_threshold": LOCKED_THRESHOLD,
        "accuracy": accuracy,
        "accuracy_exact_95ci": list(accuracy_ci),
        "sensitivity_fd": float(sensitivity),
        "sensitivity_exact_95ci": list(sensitivity_ci),
        "specificity_of": float(specificity),
        "specificity_exact_95ci": list(specificity_ci),
        "confusion_matrix": {"TN_OF": int(tn), "FP_OF_as_FD": int(fp), "FN_FD_as_OF": int(fn), "TP_FD": int(tp)},
        "bootstrap_repetitions": N_BOOTSTRAP,
        "bootstrap_sampling": "stratified within FD and OF",
        "random_seed": SEED,
        "external_refitting_or_tuning": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = args.assets_dir.resolve()
    model_path = assets / "final_svm_pipeline.joblib"
    base_path = assets / "full_data_base_features.csv"
    design_path = assets / "full_data_design_features.csv"
    for path in (model_path, base_path, design_path):
        if not path.exists():
            raise FileNotFoundError(path)

    features = pd.read_csv(args.features).sort_values("patient_id").reset_index(drop=True)
    manifest = pd.read_csv(args.manifest).sort_values("patient_id").reset_index(drop=True)
    if features["patient_id"].duplicated().any() or manifest["patient_id"].duplicated().any():
        raise ValueError("patient_id must be unique in both inputs.")
    base_features = pd.read_csv(base_path)["base_feature"].astype(str).tolist()
    design_features = pd.read_csv(design_path)["design_feature"].astype(str).tolist()
    design = build_design_matrix(features, base_features)
    missing_design = sorted(set(design_features) - set(design.columns))
    unexpected_design = sorted(set(design.columns) - set(design_features))
    if missing_design or unexpected_design:
        raise ValueError(f"Locked design mismatch. Missing={missing_design}; unexpected={unexpected_design}")
    design = design.loc[:, design_features]

    model = joblib.load(model_path)
    fitted_names = list(getattr(model, "feature_names_in_", []))
    if fitted_names and fitted_names != design_features:
        raise ValueError("The model's fitted feature order differs from full_data_design_features.csv.")

    # Prediction only: the external cohort is never passed to fit, fit_resample, or GridSearchCV.
    probabilities = model.predict_proba(design)[:, 1]
    predictions = features[["patient_id"]].copy()
    predictions["p_fd_locked_svm"] = probabilities
    predictions["predicted_label_at_locked_threshold"] = (probabilities >= LOCKED_THRESHOLD).astype(int)
    predictions = predictions.merge(
        manifest[
            [
                "patient_id",
                "center",
                "filename_diagnosis",
                "label_fd_1_of_0",
                "analysis_eligible",
                "qc_status",
            ]
        ],
        on="patient_id",
        how="left",
        validate="one_to_one",
    )
    predictions.to_csv(out_dir / "predictions_ahmu_locked_svm_all_labeled_cases.csv", index=False, encoding="utf-8-sig")

    analysis_set = predictions.loc[as_bool(predictions["analysis_eligible"])].copy()
    if analysis_set.empty:
        raise RuntimeError("No external cases passed technical and label-consistency checks.")
    metrics = evaluate(analysis_set)
    metrics.update(
        {
            "model_path": str(model_path),
            "base_feature_count": len(base_features),
            "interaction_feature_count": len(design_features) - len(base_features),
            "design_feature_count": len(design_features),
        }
    )
    (out_dir / "metrics_ahmu_locked_svm_all_labeled.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame([metrics]).drop(columns=["confusion_matrix"]).to_csv(
        out_dir / "metrics_ahmu_locked_svm_all_labeled.csv", index=False, encoding="utf-8-sig"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
