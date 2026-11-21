"""Combine the two study OOF probability columns with fixed equal weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)

CLIP_EPS = 1e-6


def normalize_ids(frame: pd.DataFrame, role: str) -> pd.DataFrame:
    if "patient_id" not in frame.columns:
        raise ValueError(f"{role}: missing patient_id column")
    if frame["patient_id"].isna().any():
        raise ValueError(f"{role}: missing patient_id values")
    frame = frame.copy()
    frame["patient_id"] = frame["patient_id"].astype(str).str.strip()
    if frame["patient_id"].eq("").any() or frame["patient_id"].duplicated().any():
        raise ValueError(f"{role}: blank or duplicate patient_id values")
    return frame


def check_probabilities(frame: pd.DataFrame, col: str, role: str) -> None:
    p = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"{role}: {col} contains NaN/Inf/non-numeric values")
    if ((p < 0) | (p > 1)).any():
        raise ValueError(f"{role}: {col} contains probabilities outside [0,1]")


def calibration_parameters(y: np.ndarray, p: np.ndarray):
    """Unpenalized logistic calibration: y ~ intercept + slope*logit(p)."""
    z = logit(np.clip(p, CLIP_EPS, 1 - CLIP_EPS))
    X = np.column_stack([np.ones(len(z)), z])

    def objective(beta):
        eta = X @ beta
        # Stable negative log likelihood.
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    fit = minimize(objective, np.zeros(2), method="BFGS")
    if not fit.success or not np.isfinite(fit.x).all():
        return np.nan, np.nan, False
    return float(fit.x[0]), float(fit.x[1]), True


def calculate_metrics(y: np.ndarray, p: np.ndarray, auc_ci=None):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    intercept, slope, calibration_ok = calibration_parameters(y, p)
    out = {
        "auc": float(roc_auc_score(y, p)),
        "auc_ci_lower": float(auc_ci[0]) if auc_ci is not None else np.nan,
        "auc_ci_upper": float(auc_ci[1]) if auc_ci is not None else np.nan,
        "AP_FD": float(average_precision_score(y, p)),
        "AP_OF": float(average_precision_score(1 - y, 1 - p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity_FD": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity_OF": float(tn / (tn + fp)) if tn + fp else np.nan,
        "precision_FD": float(tp / (tp + fp)) if tp + fp else np.nan,
        "TN_OF": int(tn), "FP_OF_as_FD": int(fp),
        "FN_FD_as_OF": int(fn), "TP_FD": int(tp),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "calibration_fit_success": bool(calibration_ok),
    }
    return out


def stratified_paired_bootstrap(y: np.ndarray, probability_map: dict[str, np.ndarray],
                                n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    names = list(probability_map)
    boot = np.empty((n_boot, len(names)), dtype=float)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        yb = y[idx]
        for j, name in enumerate(names):
            boot[b, j] = roc_auc_score(yb, probability_map[name][idx])
    return names, boot

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape-texture-oof", type=Path, required=True)
    ap.add_argument("--clinical-oof", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    rf = normalize_ids(pd.read_csv(args.shape_texture_oof, dtype={"patient_id": str}), "RF")
    lr = normalize_ids(pd.read_csv(args.clinical_oof, dtype={"patient_id": str}), "Clinical LR")
    if len(rf) != 63 or set(rf.patient_id) != set(lr.patient_id):
        raise ValueError("The two OOF tables must contain the same 63 development cases.")
    lr = lr.set_index("patient_id").loc[rf.patient_id]
    labels = pd.to_numeric(rf.y_true, errors="raise")
    folds = pd.to_numeric(rf.fold, errors="raise")
    if labels.value_counts().to_dict() != {0: 26, 1: 37}:
        raise ValueError("Expected 37 FD and 26 OF.")
    if set(folds) != set(range(1, 11)) or not np.array_equal(folds, lr.fold):
        raise ValueError("Outer-fold assignments do not match.")
    if not np.array_equal(labels, lr.label):
        raise ValueError("OOF labels do not match.")
    check_probabilities(rf, "p_rad", "RF")
    check_probabilities(lr, "p_clinical_FD", "Clinical LR")
    p_rf, p_lr = rf.p_rad.to_numpy(dtype=float), lr.p_clinical_FD.to_numpy(dtype=float)
    p_fusion = 0.5 * p_rf + 0.5 * p_lr
    by_model = {"Shape + Texture RF": p_rf, "Clinical LR": p_lr, "Fusion 50:50": p_fusion}
    y = labels.to_numpy(dtype=int)
    names, boot = stratified_paired_bootstrap(y, by_model, 5000, 42)
    stats = [{"model": name, **calculate_metrics(y, by_model[name], np.quantile(boot[:, j], [.025, .975]))}
             for j, name in enumerate(names)]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(stats).to_csv(args.out_dir / "fusion_metrics.csv", index=False)
    pd.DataFrame({
        "patient_id": rf.patient_id, "y_true": y, "fold": folds,
        "p_Shape_Texture_FD": p_rf, "p_Clinical_FD": p_lr,
        "p_Shape_Texture_Clinical_50_50_FD": p_fusion,
    }).to_csv(args.out_dir / "fusion_oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
