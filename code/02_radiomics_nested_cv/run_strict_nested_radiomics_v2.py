#!/usr/bin/env python3
"""Strict corrected NIfTI-only radiomics nested CV.

Inputs are the corrected Windows PyRadiomics outputs:
- features_radiologist_A_nii.csv
- features_radiologist_B_nii.csv

Every outer training fold repeats ICC2 filtering, Mann-Whitney testing,
Spearman redundancy reduction, LASSO base-feature selection, interaction
generation, imputation/scaling, model tuning, and model fitting without using
the outer test fold.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


warnings.filterwarnings("ignore")

BASE = Path("private_workspace/corrected_radiomics_v2")
INPUT_DIR = BASE / "windows_results_20260729"
OUT_DIR = BASE / "strict_nested_cv_20260729"

A_CSV = INPUT_DIR / "features_radiologist_A_nii.csv"
B_CSV = INPUT_DIR / "features_radiologist_B_nii.csv"
AUDIT_CSV = INPUT_DIR / "corrected_ab_mask_pair_audit.csv"

ID_COL = "patient_id"
LABEL_COL = "label"
N_SPLITS = 10
SEED = 42
ICC_THRESHOLD = 0.75
MW_ALPHA = 0.05
CORR_THRESHOLD = 0.90
MAX_BASE_FEATURES = 10


def icc2_vectorized(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ICC(2,1): two-way random-effects, absolute-agreement, single-measure."""
    x = np.stack([a, b], axis=1).astype(float)  # n x 2 x p
    n, k, _ = x.shape
    grand = np.nanmean(x, axis=(0, 1))
    row_means = np.nanmean(x, axis=1)
    col_means = np.nanmean(x, axis=0)
    ss_rows = k * np.nansum((row_means - grand) ** 2, axis=0)
    ss_cols = n * np.nansum((col_means - grand) ** 2, axis=0)
    ss_err = np.nansum((x - row_means[:, None, :] - col_means[None, :, :] + grand) ** 2, axis=(0, 1))
    ms_rows = ss_rows / max(n - 1, 1)
    ms_cols = ss_cols / max(k - 1, 1)
    ms_err = ss_err / max((n - 1) * (k - 1), 1)
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = (ms_rows - ms_err) / denom
    return icc


def mann_whitney_filter(x_train: pd.DataFrame, y_train: np.ndarray, alpha: float) -> pd.DataFrame:
    rows = []
    y = np.asarray(y_train).astype(int)
    for feature in x_train.columns:
        values = pd.to_numeric(x_train[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        pos = values[y == 1].dropna().to_numpy(dtype=float)
        neg = values[y == 0].dropna().to_numpy(dtype=float)
        if len(pos) < 2 or len(neg) < 2:
            p_value = np.nan
            auc = np.nan
        else:
            try:
                stat, p_value = mannwhitneyu(pos, neg, alternative="two-sided")
                auc = stat / (len(pos) * len(neg))
                auc = max(float(auc), float(1 - auc))
            except Exception:
                p_value = np.nan
                auc = np.nan
        rows.append({"feature": feature, "p_value": p_value, "mw_auc": auc})
    result = pd.DataFrame(rows).sort_values(["p_value", "mw_auc"], ascending=[True, False])
    return result[result["p_value"] < alpha].copy()


def spearman_redundancy_filter(
    x_train: pd.DataFrame,
    ranked_features: list[str],
    p_values: dict[str, float],
    threshold: float,
) -> list[str]:
    kept: list[str] = []
    for feature in ranked_features:
        if feature not in x_train.columns:
            continue
        keep = True
        for existing in kept:
            try:
                r, _ = spearmanr(x_train[feature], x_train[existing], nan_policy="omit")
            except Exception:
                r = np.nan
            if np.isfinite(r) and abs(r) > threshold:
                keep = False
                # If current feature has stronger univariate evidence, replace.
                if p_values.get(feature, np.inf) < p_values.get(existing, np.inf):
                    kept.remove(existing)
                    kept.append(feature)
                break
        if keep:
            kept.append(feature)
    return kept


def lasso_select_base_features(x_train: pd.DataFrame, y_train: np.ndarray, ranked_features: list[str]) -> tuple[list[str], dict]:
    if not ranked_features:
        return [], {"fallback": "no_ranked_features"}

    x = x_train[ranked_features].replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imp = imputer.fit_transform(x)
    x_sc = scaler.fit_transform(x_imp)

    inner_splits = min(5, np.bincount(np.asarray(y_train).astype(int)).min())
    inner_splits = max(2, int(inner_splits))
    try:
        clf = LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 12),
            cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED),
            penalty="l1",
            solver="liblinear",
            scoring="roc_auc",
            class_weight="balanced",
            max_iter=5000,
            random_state=SEED,
            refit=True,
        )
        clf.fit(x_sc, y_train)
        coef = clf.coef_.ravel()
        nonzero_idx = np.where(np.abs(coef) > 1e-8)[0]
        if len(nonzero_idx) == 0:
            selected = ranked_features[: min(5, len(ranked_features))]
            return selected, {"fallback": "zero_lasso_coefficients", "lasso_C": float(clf.C_[0])}
        order = nonzero_idx[np.argsort(-np.abs(coef[nonzero_idx]))]
        if len(order) > MAX_BASE_FEATURES:
            order = order[:MAX_BASE_FEATURES]
        selected = [ranked_features[i] for i in order]
        return selected, {
            "fallback": "",
            "lasso_C": float(clf.C_[0]),
            "n_nonzero_before_cap": int(len(nonzero_idx)),
        }
    except Exception as exc:
        selected = ranked_features[: min(5, len(ranked_features))]
        return selected, {"fallback": f"lasso_failed:{exc!r}"}


def build_design_matrix(df: pd.DataFrame, base_features: list[str]) -> pd.DataFrame:
    cols = {}
    for feature in base_features:
        cols[f"base__{feature}"] = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
    for i in range(len(base_features)):
        for j in range(i + 1, len(base_features)):
            f1, f2 = base_features[i], base_features[j]
            name = f"interaction__{f1}__x__{f2}"
            cols[name] = (
                pd.to_numeric(df[f1], errors="coerce").to_numpy(dtype=float)
                * pd.to_numeric(df[f2], errors="coerce").to_numpy(dtype=float)
            )
    return pd.DataFrame(cols, index=df.index).replace([np.inf, -np.inf], np.nan)


def make_model_grid(name: str):
    if name == "SVM":
        pipe = ImbPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=SEED, k_neighbors=3)),
                ("model", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED)),
            ]
        )
        grid = {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.01, 0.1]}
    elif name == "LR-L1":
        pipe = ImbPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", max_iter=5000, random_state=SEED)),
            ]
        )
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    elif name == "RandomForest":
        pipe = ImbPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(class_weight="balanced", random_state=SEED)),
            ]
        )
        grid = {"model__n_estimators": [300], "model__max_depth": [None, 3, 5], "model__min_samples_leaf": [1, 2, 4]}
    else:
        raise ValueError(name)
    return pipe, grid


def fit_predict_model(name: str, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> tuple[np.ndarray, dict]:
    pipe, grid = make_model_grid(name)
    min_class = int(np.bincount(np.asarray(y_train).astype(int)).min())
    inner_splits = max(2, min(5, min_class))
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)
    # Use a single process so the workflow also runs under restricted desktop sandboxes.
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
    search.fit(x_train, y_train)
    prob = search.predict_proba(x_test)[:, 1]
    return prob, {"best_params": search.best_params_, "inner_auc": float(search.best_score_)}


def bootstrap_auc_ci(y_true: np.ndarray, prob: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    values = []
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob).astype(float)
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(roc_auc_score(y[idx], p[idx]))
    if not values:
        return (np.nan, np.nan)
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def metrics_from_oof(df: pd.DataFrame, prob_col: str) -> dict:
    y = df["y_true"].astype(int).to_numpy()
    p = df[prob_col].astype(float).to_numpy()
    auc = roc_auc_score(y, p)
    lo, hi = bootstrap_auc_ci(y, p)
    ap_fd = average_precision_score(y, p)
    ap_of = average_precision_score(1 - y, 1 - p)
    brier = brier_score_loss(y, p)
    fpr, tpr, thresholds = roc_curve(y, p)
    youden_idx = int(np.argmax(tpr - fpr))
    thr = float(thresholds[youden_idx])
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "n": int(len(df)),
        "positives_FD": int(y.sum()),
        "negatives_OF": int((1 - y).sum()),
        "auc": float(auc),
        "auc_ci_low_bootstrap": lo,
        "auc_ci_high_bootstrap": hi,
        "ap_fd": float(ap_fd),
        "ap_of": float(ap_of),
        "brier": float(brier),
        "youden_threshold": thr,
        "accuracy_youden": float(accuracy_score(y, pred)),
        "sensitivity_youden": float(recall_score(y, pred)),
        "specificity_youden": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "precision_youden": float(precision_score(y, pred, zero_division=0)),
    }


def select_features_for_training(a_train: pd.DataFrame, b_train: pd.DataFrame, y_train: np.ndarray, feature_cols: list[str]) -> tuple[list[str], dict, pd.DataFrame]:
    icc = icc2_vectorized(a_train[feature_cols].to_numpy(dtype=float), b_train[feature_cols].to_numpy(dtype=float))
    icc_table = pd.DataFrame({"feature": feature_cols, "ICC2_train": icc})
    icc_keep = icc_table.loc[icc_table["ICC2_train"] >= ICC_THRESHOLD, "feature"].astype(str).tolist()

    mw = mann_whitney_filter(a_train[icc_keep], y_train, MW_ALPHA) if icc_keep else pd.DataFrame(columns=["feature", "p_value", "mw_auc"])
    p_values = dict(zip(mw["feature"], mw["p_value"]))
    ranked = mw["feature"].astype(str).tolist()
    corr_keep = spearman_redundancy_filter(a_train, ranked, p_values, CORR_THRESHOLD)
    base_features, lasso_info = lasso_select_base_features(a_train, y_train, corr_keep)

    info = {
        "n_icc_ge_075": int(len(icc_keep)),
        "n_mw_p_lt_005": int(len(ranked)),
        "n_corr_kept": int(len(corr_keep)),
        "n_lasso_base": int(len(base_features)),
        **lasso_info,
    }
    selection_table = icc_table.merge(mw, how="left", on="feature")
    selection_table["passed_icc"] = selection_table["feature"].isin(icc_keep)
    selection_table["passed_mw"] = selection_table["feature"].isin(ranked)
    selection_table["passed_corr"] = selection_table["feature"].isin(corr_keep)
    selection_table["selected_base"] = selection_table["feature"].isin(base_features)
    return base_features, info, selection_table


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    a = pd.read_csv(A_CSV).sort_values(ID_COL).reset_index(drop=True)
    b = pd.read_csv(B_CSV).sort_values(ID_COL).reset_index(drop=True)
    audit = pd.read_csv(AUDIT_CSV).sort_values(ID_COL).reset_index(drop=True) if AUDIT_CSV.exists() else pd.DataFrame()
    if a[[ID_COL, LABEL_COL]].merge(b[[ID_COL, LABEL_COL]], on=[ID_COL, LABEL_COL], validate="one_to_one").shape[0] != len(a):
        raise ValueError("A/B feature tables are not aligned by patient_id and label.")
    feature_cols = sorted(set(a.columns).intersection(b.columns) - {ID_COL, LABEL_COL})
    if len(feature_cols) == 0:
        raise ValueError("No common radiomics feature columns found.")
    return a, b, audit, feature_cols


def run_nested_cv() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fold_feature_tables").mkdir(exist_ok=True)

    a, b, audit, feature_cols = load_inputs()
    y = a[LABEL_COL].astype(int).to_numpy()
    ids = a[ID_COL].astype(str).to_numpy()
    outer = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    model_names = ["SVM", "LR-L1", "RandomForest"]

    oof_records = {name: [] for name in model_names}
    fold_records = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(a, y), 1):
        a_train, b_train = a.iloc[train_idx].reset_index(drop=True), b.iloc[train_idx].reset_index(drop=True)
        a_test = a.iloc[test_idx].reset_index(drop=True)
        y_train, y_test = y[train_idx], y[test_idx]

        base_features, info, selection_table = select_features_for_training(a_train, b_train, y_train, feature_cols)
        selection_table.to_csv(OUT_DIR / "fold_feature_tables" / f"fold_{fold:02d}_selection_table.csv", index=False)

        x_train = build_design_matrix(a_train, base_features)
        x_test = build_design_matrix(a_test, base_features)
        design_cols = x_train.columns.astype(str).tolist()
        (OUT_DIR / "fold_feature_tables" / f"fold_{fold:02d}_design_features.txt").write_text("\n".join(design_cols), encoding="utf-8")

        fold_model_info = {}
        for model_name in model_names:
            prob, model_info = fit_predict_model(model_name, x_train, y_train, x_test)
            fold_model_info[model_name] = model_info
            for pid, yt, pp in zip(ids[test_idx], y_test, prob):
                oof_records[model_name].append(
                    {
                        "patient_id": pid,
                        "fold": fold,
                        "y_true": int(yt),
                        "p_rad": float(pp),
                        "model": model_name,
                    }
                )
        fold_records.append(
            {
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "train_FD": int(y_train.sum()),
                "train_OF": int((1 - y_train).sum()),
                "test_FD": int(y_test.sum()),
                "test_OF": int((1 - y_test).sum()),
                "base_features": json.dumps(base_features, ensure_ascii=False),
                "design_feature_count": int(len(design_cols)),
                "model_info": json.dumps(fold_model_info, ensure_ascii=False),
                **info,
            }
        )
        print(
            f"Fold {fold:02d}: ICC {info['n_icc_ge_075']} -> MW {info['n_mw_p_lt_005']} -> "
            f"corr {info['n_corr_kept']} -> base {info['n_lasso_base']} -> design {len(design_cols)}",
            flush=True,
        )

    metrics_rows = []
    for model_name, rows in oof_records.items():
        oof = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
        oof_path = OUT_DIR / f"oof_{model_name}.csv"
        oof.to_csv(oof_path, index=False)
        metrics = metrics_from_oof(oof, "p_rad")
        metrics_rows.append({"model": model_name, "oof_path": str(oof_path), **metrics})

    pd.DataFrame(fold_records).to_csv(OUT_DIR / "outer_fold_feature_selection_summary.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "strict_nested_cv_metrics.csv", index=False)
    (OUT_DIR / "strict_nested_cv_metrics.json").write_text(
        json.dumps(metrics_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not audit.empty:
        audit[[ID_COL, "group", "source_note", "qc_status", "qc_reasons"]].to_csv(
            OUT_DIR / "case_qc_status_used_in_cv.csv", index=False
        )


def build_final_full_data_signature() -> None:
    a, b, _, feature_cols = load_inputs()
    y = a[LABEL_COL].astype(int).to_numpy()
    base_features, info, selection_table = select_features_for_training(a, b, y, feature_cols)
    x_full = build_design_matrix(a, base_features)
    final_dir = OUT_DIR / "final_full_data_signature"
    final_dir.mkdir(parents=True, exist_ok=True)
    selection_table.to_csv(final_dir / "full_data_selection_table.csv", index=False)
    pd.DataFrame({"base_feature": base_features}).to_csv(final_dir / "full_data_base_features.csv", index=False)
    pd.DataFrame({"design_feature": x_full.columns.astype(str).tolist()}).to_csv(final_dir / "full_data_design_features.csv", index=False)
    pd.concat([a[[ID_COL, LABEL_COL]].reset_index(drop=True), x_full.reset_index(drop=True)], axis=1).to_csv(
        final_dir / "final_full_data_signature_matrix.csv", index=False
    )

    pipe, grid = make_model_grid("SVM")
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
    search.fit(x_full, y)
    joblib.dump(search.best_estimator_, final_dir / "final_svm_pipeline.joblib")
    report = {
        "purpose": "Full-data final signature for interpretation/future external validation only; not a generalization estimate.",
        **info,
        "design_feature_count": int(x_full.shape[1]),
        "best_params": search.best_params_,
        "inner_cv_auc_on_full_data_for_tuning_only": float(search.best_score_),
    }
    (final_dir / "final_full_data_signature_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    run_nested_cv()
    build_final_full_data_signature()
    print(f"Saved strict nested CV outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
