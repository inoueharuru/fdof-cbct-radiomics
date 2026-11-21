"""Fit the clinical comparator using the RF outer-fold assignment."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix, log_loss, precision_score,
    recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
EXPECTED_N, EXPECTED_FD, EXPECTED_OF = 63, 37, 26
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
FEATURES = ["age", "sex", "side", "site"]
CATEGORICAL = ["sex", "side", "site"]



def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return [json_safe(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]
    return value


def normalize_id(series: pd.Series, role: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"{role} contains missing IDs.")
    ids = series.astype(str).str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{role} contains blank or duplicate IDs.")
    return ids


def build_pipeline() -> Pipeline:
    age_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop=None,
                                 sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("age", age_pipe, ["age"]),
        ("categorical", categorical_pipe, CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=True)
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(penalty="l2", solver="liblinear",
                                     class_weight=None, max_iter=5000,
                                     random_state=SEED)),
    ])


def bootstrap_auc_ci(y, p, n_boot=2000):
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y, int), np.asarray(p, float)
    positive, negative = np.where(y == 1)[0], np.where(y == 0)[0]
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(positive, len(positive), replace=True),
                              rng.choice(negative, len(negative), replace=True)])
        values.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def calibration_stats(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))

    def nll_ab(theta):
        q = expit(theta[0] + theta[1] * logits)
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -float(np.sum(y*np.log(q) + (1-y)*np.log(1-q)))

    fit = minimize(nll_ab, x0=np.array([0.0, 1.0]), method="BFGS")

    def nll_intercept(intercept):
        q = expit(float(intercept) + logits)
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -float(np.sum(y*np.log(q) + (1-y)*np.log(1-q)))

    citl = minimize_scalar(nll_intercept, bracket=(-2, 2), method="brent")
    return dict(calibration_intercept=float(fit.x[0]),
                calibration_slope=float(fit.x[1]),
                calibration_in_the_large=float(citl.x),
                calibration_fit_success=bool(fit.success and citl.success))


def make_calibration_bins(y, p, bins=5):
    frame = pd.DataFrame({"y": np.asarray(y, int), "p": np.asarray(p, float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), q=bins,
                            labels=False, duplicates="drop") + 1
    return frame.groupby("bin", as_index=False).agg(
        n=("y", "size"), predicted_mean=("p", "mean"),
        observed_rate=("y", "mean"), predicted_min=("p", "min"),
        predicted_max=("p", "max"))


def save_calibration_plot(bins: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=160)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Ideal")
    ax.plot(bins.predicted_mean, bins.observed_rate, marker="o",
            color="#1f4e79", linewidth=1.8, label="Clinical OOF")
    for row in bins.itertuples(index=False):
        ax.annotate(f"n={row.n}", (row.predicted_mean, row.observed_rate),
                    xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability of FD",
           ylabel="Observed FD proportion", title="Clinical-only OOF calibration")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def run_model(target: pd.DataFrame, rf_oof: pd.DataFrame, out: Path):
    rf = rf_oof.copy()
    rf["patient_id"] = normalize_id(rf["patient_id"], "RF OOF")
    if len(rf) != EXPECTED_N or set(rf.patient_id) != set(target.ct_name):
        raise ValueError("RF OOF IDs do not match the clinical cohort.")
    if rf.fold.isna().any() or set(rf.fold.astype(int)) != set(range(1, 11)):
        raise ValueError("RF OOF fold column is invalid.")
    data = target.set_index("ct_name").loc[rf.patient_id].reset_index()
    if not np.array_equal(data.label.astype(int).to_numpy(), rf.y_true.astype(int).to_numpy()):
        raise ValueError("RF OOF labels disagree with clinical labels.")
    data["fold"] = rf.fold.astype(int).to_numpy()
    assignments = data[["ct_name", "label", "fold"]].rename(columns={"ct_name": "patient_id"})
    assignments.to_csv(out / "outer_fold_assignments.csv", index=False, encoding="utf-8-sig")

    X = data[FEATURES].copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype("string")
    y = data.label.astype(int).to_numpy()
    oof = np.full(len(data), np.nan)
    fold_rows, grid_rows, missing_rows, warning_rows = [], [], [], []
    for fold in range(1, 11):
        test_idx = np.where(data.fold.to_numpy() == fold)[0]
        train_idx = np.where(data.fold.to_numpy() != fold)[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        search = GridSearchCV(build_pipeline(), {"model__C": C_GRID}, scoring="roc_auc",
            cv=inner, refit=True, n_jobs=1, return_train_score=True, error_score="raise")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X_train, y_train)
        for warning_item in caught:
            warning_rows.append(dict(outer_fold=fold, category=warning_item.category.__name__,
                message=str(warning_item.message), is_convergence_warning=issubclass(
                    warning_item.category, ConvergenceWarning)))
        probability = search.predict_proba(X_test)[:, 1]
        oof[test_idx] = probability
        results = pd.DataFrame(search.cv_results_)
        for row in results.itertuples(index=False):
            record = dict(outer_fold=fold, C=float(row.param_model__C),
                          mean_test_auc=float(row.mean_test_score),
                          std_test_auc=float(row.std_test_score), rank=int(row.rank_test_score))
            for split in range(5):
                record[f"split_{split+1}_auc"] = float(getattr(row, f"split{split}_test_score"))
            grid_rows.append(record)

        fitted = search.best_estimator_
        pre = fitted.named_steps["preprocess"]
        age_imputer = pre.named_transformers_["age"].named_steps["imputer"]
        cat_pipe = pre.named_transformers_["categorical"]
        cat_imputer = cat_pipe.named_steps["imputer"]
        onehot = cat_pipe.named_steps["onehot"]
        missing_record = dict(outer_fold=fold,
            age_train_missing=int(X_train.age.isna().sum()), age_test_missing=int(X_test.age.isna().sum()),
            age_training_median=float(age_imputer.statistics_[0]))
        for index, variable in enumerate(CATEGORICAL):
            missing_record[f"{variable}_train_missing"] = int(X_train[variable].isna().sum())
            missing_record[f"{variable}_test_missing"] = int(X_test[variable].isna().sum())
            missing_record[f"{variable}_training_mode"] = str(cat_imputer.statistics_[index])
            missing_record[f"{variable}_learned_categories"] = "|".join(map(str, onehot.categories_[index]))
        missing_rows.append(missing_record)
        tn, fp, fn, tp = confusion_matrix(y_test, probability >= .5, labels=[0, 1]).ravel()
        fold_rows.append(dict(outer_fold=fold, n_train=len(train_idx), n_test=len(test_idx),
            train_FD=int(y_train.sum()), train_OF=int((1-y_train).sum()),
            test_FD=int(y_test.sum()), test_OF=int((1-y_test).sum()),
            test_auc=float(roc_auc_score(y_test, probability)),
            test_ap=float(average_precision_score(y_test, probability)),
            test_brier=float(brier_score_loss(y_test, probability)),
            accuracy_05=float((tp+tn)/(tp+tn+fp+fn)),
            sensitivity_05=float(tp/(tp+fn)), specificity_05=float(tn/(tn+fp)),
            best_C=float(search.best_params_["model__C"]),
            best_inner_auc=float(search.best_score_),
            n_iter=int(fitted.named_steps["model"].n_iter_.max())))

    if not np.isfinite(oof).all():
        raise RuntimeError("OOF prediction vector is incomplete.")
    pred = oof >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, oof))
    metrics = dict(n=len(y), FD=int(y.sum()), OF=int((1-y).sum()),
        pooled_oof_auc=auc, pooled_oof_auc_bootstrap_95ci=bootstrap_auc_ci(y, oof),
        average_precision_FD=float(average_precision_score(y, oof)),
        brier_score=float(brier_score_loss(y, oof)), log_loss=float(log_loss(y, oof)),
        classification_threshold=0.5, threshold_source="Prespecified; not selected from pooled OOF",
        accuracy=float(accuracy_score(y, pred)), sensitivity=float(recall_score(y, pred)),
        specificity=float(tn/(tn+fp)), precision=float(precision_score(y, pred, zero_division=0)),
        confusion_matrix=dict(TN_OF=int(tn), FP_OF_as_FD=int(fp), FN_FD_as_OF=int(fn), TP_FD=int(tp)),
        **calibration_stats(y, oof), bootstrap_repetitions=2000,
        bootstrap_method="Stratified case bootstrap of pooled OOF predictions; seed=42",
        calibration_note="Pooled OOF calibration is descriptive; n=63 and five quantile bins.")

    oof_frame = assignments.copy()
    oof_frame["p_clinical_FD"] = oof
    oof_frame["predicted_label_at_0_5"] = pred.astype(int)
    oof_frame.to_csv(out / "clinical_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(out / "clinical_outer_fold_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(grid_rows).to_csv(out / "clinical_inner_grid_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: row[k] for k in ["outer_fold", "best_C", "best_inner_auc"]}
                  for row in fold_rows]).to_csv(out / "clinical_best_params.csv", index=False,
                                                encoding="utf-8-sig")
    pd.DataFrame(missing_rows).to_csv(out / "clinical_missing_data_handling.csv", index=False,
                                      encoding="utf-8-sig")
    pd.DataFrame(warning_rows, columns=["outer_fold", "category", "message",
        "is_convergence_warning"]).to_csv(out / "clinical_fit_warnings.csv", index=False,
                                           encoding="utf-8-sig")
    bins = make_calibration_bins(y, oof)
    bins.to_csv(out / "clinical_calibration_bins.csv", index=False, encoding="utf-8-sig")
    save_calibration_plot(bins, out / "clinical_calibration_plot.png")
    write_json(out / "clinical_metrics.json", json_safe(metrics))
    return data, metrics, pd.DataFrame(fold_rows), bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical-excel", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rf-oof", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest, dtype={"patient_id": str})
    manifest["patient_id"] = normalize_id(manifest["patient_id"], "Development manifest")
    counts = manifest.label.value_counts().to_dict()
    if len(manifest) != EXPECTED_N or counts != {1: EXPECTED_FD, 0: EXPECTED_OF}:
        raise ValueError("Development manifest must match the 63-case analysis.")
    columns = ["ct_name", "label", *FEATURES]
    book = pd.read_excel(args.clinical_excel, usecols=columns, dtype={"ct_name": str})
    book["ct_name"] = normalize_id(book["ct_name"], "Clinical workbook")
    target = book.set_index("ct_name").loc[manifest.patient_id].reset_index()
    for field in FEATURES:
        target[field] = pd.to_numeric(target[field], errors="coerce")
    if not np.array_equal(target.label.to_numpy(), manifest.label.to_numpy()):
        raise ValueError("Clinical and manifest labels differ.")
    rf_oof = pd.read_csv(args.rf_oof, dtype={"patient_id": str})
    args.out_dir.mkdir(parents=True, exist_ok=False)
    run_model(target, rf_oof, args.out_dir)


if __name__ == "__main__":
    main()
