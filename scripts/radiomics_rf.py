"""Build the all-feature RF reference and outer-fold assignment for ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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




BASE = Path("private_inputs")
A_CSV = BASE / "development_features.csv"
FROZEN_STABLE_CSV = BASE / "stable_features_icc2_ge_075.csv"
FROZEN_FULL_CSV = BASE / "icc_true_interobserver_all_features.csv"
OUT_DIR = Path("outputs/rf_reference")
MANIFEST_CSV = None

ID_COL = "patient_id"
LABEL_COL = "label"
N_SPLITS = 10
SEED = 42
ICC_THRESHOLD = 0.75
MW_ALPHA = 0.05
CORR_THRESHOLD = 0.90
MAX_BASE_FEATURES = 10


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
    if name == "RandomForest":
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


def select_features_for_training(a_train: pd.DataFrame, y_train: np.ndarray, feature_cols: list[str]) -> tuple[list[str], dict, pd.DataFrame]:
    # This set was frozen on the historical 60-case V1 masks, never recomputed.
    # The actual per-fold selections below use only this fold's training cases.
    icc_table = pd.DataFrame({"feature": feature_cols})
    icc_keep = feature_cols
    mw = mann_whitney_filter(a_train[icc_keep], y_train, MW_ALPHA)
    p_values = dict(zip(mw["feature"], mw["p_value"]))
    ranked = mw["feature"].astype(str).tolist()
    corr_keep = spearman_redundancy_filter(a_train, ranked, p_values, CORR_THRESHOLD)
    base_features, lasso_info = lasso_select_base_features(a_train, y_train, corr_keep)
    if not base_features:
        raise RuntimeError('No radiomics feature survived this fold. Review the data; do not select features from the test fold.')
    info = {
        "n_icc_ge_075": int(len(icc_keep)),
        "icc_status": "FROZEN_60_CASE_V1",
        "n_mw_p_lt_005": int(len(ranked)),
        "n_corr_kept": int(len(corr_keep)),
        "n_lasso_base": int(len(base_features)),
        **lasso_info,
    }
    selection_table = icc_table.merge(mw, how="left", on="feature")
    selection_table["passed_icc"] = True
    selection_table["passed_mw"] = selection_table["feature"].isin(ranked)
    selection_table["passed_corr"] = selection_table["feature"].isin(corr_keep)
    selection_table["selected_base"] = selection_table["feature"].isin(base_features)
    return base_features, info, selection_table


def load_inputs() -> tuple[pd.DataFrame, list[str]]:
    a = pd.read_csv(A_CSV, dtype={"patient_id": str}).sort_values(ID_COL).reset_index(drop=True)
    if {ID_COL, LABEL_COL} - set(a.columns) or a[ID_COL].duplicated().any():
        raise ValueError('Invalid V2 features table: missing ID or label, or duplicated patient IDs.')
    if a.empty or not a[LABEL_COL].isin([0,1]).all() or a[LABEL_COL].nunique()!=2:
        raise ValueError('Features must have both FD=1 and OF=0 labels.')
    frozen = pd.read_csv(FROZEN_STABLE_CSV)
    full = pd.read_csv(FROZEN_FULL_CSV)
    if not {'feature','ICC2'}.issubset(frozen) or not {'feature','ICC2'}.issubset(full):
        raise ValueError('Frozen ICC tables must have feature and ICC2 columns.')
    if len(full)!=851 or len(frozen)!=228 or frozen.feature.duplicated().any():
        raise ValueError('Unexpected historical ICC schema.')
    if set(frozen.feature)!=set(full.loc[full.ICC2 >= 0.75, 'feature']):
        raise ValueError('The full and stable historical ICC sets disagree.')
    feature_cols = frozen.feature.astype(str).tolist()
    missing = sorted(set(feature_cols) - set(a.columns))
    if missing:
        raise ValueError(f'Missing frozen ICC features in V2 extraction: {missing}')
    if len([c for c in a.columns if c.startswith(('original_', 'wavelet-'))]) != 851:
        raise ValueError('The V2 table must contain exactly 851 original/wavelet radiomics features.')
    numeric = a[feature_cols].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite values in the frozen feature set.')
    if len(a) < N_SPLITS * 2 or a[LABEL_COL].value_counts().min() < N_SPLITS:
        raise ValueError(f'Not enough samples in each class for {N_SPLITS}-fold stratified CV.')
    if MANIFEST_CSV is not None:
        manifest = pd.read_csv(MANIFEST_CSV, dtype={'patient_id': str})
        if manifest.patient_id.duplicated().any() or set(manifest.patient_id) != set(a.patient_id):
            raise ValueError('Feature IDs differ from the current frozen V2 manifest.')
        if not {'patient_id','label','qc_status'}.issubset(manifest.columns):
            raise ValueError('V2 manifest missing patient_id, label, or qc_status.')
        expected = manifest.set_index('patient_id').loc[a.patient_id]
        if not np.array_equal(expected.label.astype(int).to_numpy(), a.label.astype(int).to_numpy()):
            raise ValueError('Feature labels disagree with the current V2 manifest.')
        if not expected.qc_status.eq('PASS').all():
            raise ValueError('V2 manifest contains cases without PASS technical QC.')
    return a, feature_cols


def run_nested_cv() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fold_feature_tables").mkdir(exist_ok=True)

    a, feature_cols = load_inputs()
    y = a[LABEL_COL].astype(int).to_numpy()
    ids = a[ID_COL].astype(str).to_numpy()
    outer = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    model_names = ["RandomForest"]

    oof_records = {name: [] for name in model_names}
    fold_records = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(a, y), 1):
        a_train = a.iloc[train_idx].reset_index(drop=True)
        a_test = a.iloc[test_idx].reset_index(drop=True)
        y_train, y_test = y[train_idx], y[test_idx]

        base_features, info, selection_table = select_features_for_training(a_train, y_train, feature_cols)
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



def main() -> None:
    global A_CSV, FROZEN_STABLE_CSV, FROZEN_FULL_CSV, MANIFEST_CSV, OUT_DIR, N_SPLITS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path,
                        help='Development table with 851 radiomics columns')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--icc-stable', type=Path, default=FROZEN_STABLE_CSV)
    parser.add_argument('--icc-full', type=Path, default=FROZEN_FULL_CSV)
    parser.add_argument('--expected-total', type=int, default=63)
    parser.add_argument('--outer-folds', type=int, default=10)
    args = parser.parse_args()
    A_CSV = args.features
    MANIFEST_CSV = args.manifest
    FROZEN_STABLE_CSV, FROZEN_FULL_CSV = args.icc_stable, args.icc_full
    OUT_DIR = args.out_dir
    N_SPLITS = args.outer_folds
    source, _ = load_inputs()
    if len(source)!=args.expected_total:
        raise ValueError(f'Expected {args.expected_total} patients, found {len(source)}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_digest = hashlib.sha256(FROZEN_STABLE_CSV.read_bytes()).hexdigest()
    (OUT_DIR/'v2_protocol.json').write_text(json.dumps({
        'icc_recomputed': False, 'frozen_icc_source': str(FROZEN_STABLE_CSV),
        'frozen_icc_sha256': frozen_digest, 'historical_icc_n': 60,
        'frozen_feature_count': 228, 'outer_folds': N_SPLITS,
        'outer_seed': SEED,
        'selection_note': 'Fixed historical ICC subset; U/Spearman/L1 within each outer training fold. '
            'L1 internal standardization and univariate screening are not nested again within RF GridSearchCV.'
    }, indent=2), encoding='utf-8')
    run_nested_cv()
    print(f"Saved frozen-ICC nested CV outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
