#!/usr/bin/env python
"""NJMU V2 seven-group radiomics feature-class ablation.

Without ``--run`` this program performs input/code audits and a synthetic-data
interface test only.  Real 63-patient model fitting is available only through
the explicit ``--run`` flag.  The All-features arm is always fitted first and
must reproduce the locked historical RF OOF file before any other arm runs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import logging
import os
import platform
import shutil
import sys
import traceback
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


ROOT = Path("private_inputs")
DEFAULT_FEATURES = ROOT / "development_features.csv"
DEFAULT_STABLE = ROOT / "stable_features_icc2_ge_075.csv"
DEFAULT_FULL_ICC = ROOT / "icc_true_interobserver_all_features.csv"
DEFAULT_RF_OOF = Path("outputs/rf_reference/oof_RandomForest.csv")
DEFAULT_RF_SOURCE = Path(__file__).with_name("radiomics_rf.py")
DEFAULT_OUT = Path("outputs/ablation")
DEFAULT_PREFLIGHT = Path("outputs/ablation_preflight")

EXPECTED_STABLE_SHA256 = "e64ae1e3c435aca25eba6cf2b099eb63ba31c5982b65b6dc6046d9f050dcfc19"
EXPECTED_RF_SOURCE_SHA256 = "6400b918a76c11d074498227e00b5451a591fb1cdc96febb5b05ab436e552006"
EXPECTED_RF_AUC = 0.7422037422
EXPECTED_COUNTS = {
    "shape_only": 12,
    "firstorder_only": 42,
    "texture_only": 174,
    "shape_firstorder": 54,
    "shape_texture": 186,
    "firstorder_texture": 216,
    "all_features": 228,
}
DISPLAY_NAMES = {
    "shape_only": "Shape only",
    "firstorder_only": "First-order only",
    "texture_only": "Texture only",
    "shape_firstorder": "Shape + First-order",
    "shape_texture": "Shape + Texture",
    "firstorder_texture": "First-order + Texture",
    "all_features": "All features",
}
FORMAL_EXECUTION_ORDER = [
    "all_features",
    "shape_only",
    "firstorder_only",
    "texture_only",
    "shape_firstorder",
    "shape_texture",
    "firstorder_texture",
]
REPORT_ORDER = list(EXPECTED_COUNTS)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def normalize_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def find_column(frame: pd.DataFrame, candidates: Iterable[str], label: str) -> str:
    lower = {str(column).strip().lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    raise ValueError(f"{label}: none of {list(candidates)} found; columns={list(frame.columns)}")


def stable_feature_names(frame: pd.DataFrame) -> list[str]:
    column = find_column(frame, ["feature", "feature_name", "features", "name"], "stable ICC feature column")
    values = frame[column].dropna().astype(str).str.strip().tolist()
    if any(not value for value in values):
        raise ValueError("Frozen ICC list contains an empty feature name")
    return values


def full_icc_columns(frame: pd.DataFrame) -> tuple[str, str]:
    feature = find_column(frame, ["feature", "feature_name", "features", "name"], "full ICC feature column")
    icc = find_column(frame, ["icc", "icc2", "icc_value", "icc_2_1"], "full ICC value column")
    return feature, icc


# Retains the legacy ZIP's name-based category recognition.
def is_shape_feature(name: str) -> bool:
    low = name.lower()
    return "_shape_" in low or low.startswith("original_shape_")


def is_firstorder_feature(name: str) -> bool:
    return "firstorder" in name.lower()


def is_texture_feature(name: str) -> bool:
    low = name.lower()
    return any(token in low for token in ("_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_"))


def define_groups(stable: list[str]) -> dict[str, list[str]]:
    shape = [name for name in stable if is_shape_feature(name)]
    first = [name for name in stable if is_firstorder_feature(name)]
    texture = [name for name in stable if is_texture_feature(name)]
    assigned = set(shape) | set(first) | set(texture)
    if len(assigned) != len(stable):
        missing = sorted(set(stable) - assigned)
        raise ValueError(f"{len(missing)} frozen features are not classifiable: {missing[:10]}")
    if (set(shape) & set(first)) or (set(shape) & set(texture)) or (set(first) & set(texture)):
        raise ValueError("Feature-class recognizers overlap")
    groups = {
        "shape_only": shape,
        "firstorder_only": first,
        "texture_only": texture,
        "shape_firstorder": shape + first,
        "shape_texture": shape + texture,
        "firstorder_texture": first + texture,
        "all_features": list(stable),
    }
    actual = {key: len(value) for key, value in groups.items()}
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Feature group counts differ from protocol: expected={EXPECTED_COUNTS}, actual={actual}")
    return groups


def load_locked_rf_source(path: Path):
    digest = sha256_file(path)
    if digest != EXPECTED_RF_SOURCE_SHA256:
        raise RuntimeError(f"RF source SHA256 mismatch: expected {EXPECTED_RF_SOURCE_SHA256}, got {digest}")
    spec = importlib.util.spec_from_file_location("njmu_v2_locked_rf", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import RF source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = ["select_features_for_training", "build_design_matrix", "make_model_grid", "fit_predict_model"]
    absent = [name for name in required if not hasattr(module, name)]
    if absent:
        raise AttributeError(f"Locked RF source lacks functions: {absent}")
    if (module.SEED, module.MW_ALPHA, module.CORR_THRESHOLD, module.MAX_BASE_FEATURES) != (42, 0.05, 0.90, 10):
        raise RuntimeError("Locked RF selection constants no longer match the historical protocol")
    pipeline, grid = module.make_model_grid("RandomForest")
    expected_grid = {
        "model__n_estimators": [300],
        "model__max_depth": [None, 3, 5],
        "model__min_samples_leaf": [1, 2, 4],
    }
    if grid != expected_grid:
        raise RuntimeError(f"RF parameter grid mismatch: {grid}")
    model = pipeline.named_steps.get("model")
    imputer = pipeline.named_steps.get("imputer")
    if model is None or imputer is None:
        raise RuntimeError("Historical RF pipeline no longer has imputer and model steps")
    if model.class_weight != "balanced" or model.random_state != 42 or imputer.strategy != "median":
        raise RuntimeError("Historical RF pipeline settings differ from the locked protocol")
    return module, expected_grid


@dataclass
class AuditedInputs:
    features: pd.DataFrame
    y: np.ndarray
    patient_ids: np.ndarray
    folds: np.ndarray
    reference: pd.DataFrame
    stable: list[str]
    groups: dict[str, list[str]]
    hashes: dict[str, str]
    audit: dict[str, Any]


def audit_inputs(args: argparse.Namespace) -> AuditedInputs:
    paths = {
        "features": args.features,
        "stable_icc": args.stable_icc,
        "full_icc": args.full_icc,
        "rf_oof": args.rf_oof,
        "rf_source": args.rf_source,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required input files missing: {missing}")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    if hashes["stable_icc"] != EXPECTED_STABLE_SHA256:
        raise RuntimeError("Frozen ICC SHA256 does not match the locked 228-feature file")

    data = pd.read_csv(args.features)
    pid_col = find_column(data, ["patient_id"], "feature matrix patient ID")
    label_col = find_column(data, ["label", "y_true"], "feature matrix label")
    data[pid_col] = normalize_id(data[pid_col])
    if data[pid_col].duplicated().any():
        raise ValueError("Feature matrix contains duplicate patient_id")
    data = data.sort_values(pid_col, kind="stable").reset_index(drop=True)
    data[label_col] = pd.to_numeric(data[label_col], errors="raise").astype(int)
    if len(data) != 63 or data[label_col].value_counts().to_dict() != {1: 37, 0: 26}:
        raise ValueError(f"Feature matrix cohort mismatch: n={len(data)}, labels={data[label_col].value_counts().to_dict()}")
    feature_cols = [str(column) for column in data.columns if str(column).startswith(("original_", "wavelet-"))]
    if len(feature_cols) != 851:
        raise ValueError(f"Expected 851 radiomics feature columns, found {len(feature_cols)}")
    values = data[feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains non-finite radiomics values")

    stable_frame = pd.read_csv(args.stable_icc)
    stable = stable_feature_names(stable_frame)
    if len(stable) != 228 or len(set(stable)) != 228:
        raise ValueError(f"Frozen ICC feature list must contain 228 unique names; got {len(stable)}/{len(set(stable))}")
    absent = sorted(set(stable) - set(data.columns))
    if absent:
        raise ValueError(f"Frozen ICC features absent from feature matrix: {absent[:10]}")

    full = pd.read_csv(args.full_icc)
    full_feature_col, full_icc_col = full_icc_columns(full)
    full_names = full[full_feature_col].astype(str).str.strip()
    full_values = pd.to_numeric(full[full_icc_col], errors="raise")
    if len(full_names) != 851 or full_names.duplicated().any():
        raise ValueError("Full ICC table must contain 851 unique feature names")
    ge075 = set(full_names.loc[full_values >= 0.75])
    if ge075 != set(stable):
        raise ValueError(f"Frozen ICC names differ from full ICC >=0.75 set: only_frozen={len(set(stable)-ge075)}, only_full={len(ge075-set(stable))}")
    groups = define_groups(stable)

    reference = pd.read_csv(args.rf_oof)
    ref_pid = find_column(reference, ["patient_id"], "RF OOF patient ID")
    ref_y = find_column(reference, ["y_true", "label"], "RF OOF label")
    ref_fold = find_column(reference, ["fold", "outer_fold"], "RF OOF fold")
    ref_p = find_column(reference, ["p_rad", "probability", "y_prob"], "RF OOF probability")
    reference = reference.rename(columns={ref_pid: "patient_id", ref_y: "y_true", ref_fold: "fold", ref_p: "p_rad"})
    reference["patient_id"] = normalize_id(reference["patient_id"])
    if len(reference) != 63 or reference["patient_id"].duplicated().any():
        raise ValueError("Historical RF OOF must contain one row for each of 63 unique patients")
    for column in ("y_true", "fold", "p_rad"):
        reference[column] = pd.to_numeric(reference[column], errors="raise")
    if not np.isfinite(reference["p_rad"]).all() or not reference["p_rad"].between(0, 1).all():
        raise ValueError("Historical RF OOF probabilities are invalid")
    reference = reference.set_index("patient_id").loc[data[pid_col]].reset_index()
    if not np.array_equal(reference["y_true"].astype(int).to_numpy(), data[label_col].to_numpy()):
        raise ValueError("Feature-matrix labels differ from historical RF OOF labels")
    folds = reference["fold"].astype(int).to_numpy()
    if sorted(np.unique(folds).tolist()) != list(range(1, 11)):
        raise ValueError(f"RF OOF outer folds must be 1..10; got {sorted(np.unique(folds).tolist())}")
    fold_counts: dict[str, Any] = {}
    for fold in range(1, 11):
        labels = reference.loc[reference["fold"] == fold, "y_true"].astype(int)
        counts = labels.value_counts().to_dict()
        if set(counts) != {0, 1}:
            raise ValueError(f"Outer fold {fold} does not contain both classes")
        fold_counts[str(fold)] = {"n": int(len(labels)), "FD": int(counts[1]), "OF": int(counts[0])}
    historical_auc = roc_auc_score(reference["y_true"], reference["p_rad"])
    if abs(historical_auc - EXPECTED_RF_AUC) > 1e-10:
        raise ValueError(f"Historical RF AUC mismatch: expected {EXPECTED_RF_AUC}, got {historical_auc}")
    audit = {
        "timestamp": now_iso(),
        "cohort": {"n": 63, "FD": 37, "OF": 26},
        "radiomics_feature_count": 851,
        "frozen_feature_count": 228,
        "group_counts": {key: len(value) for key, value in groups.items()},
        "historical_rf_auc": float(historical_auc),
        "outer_folds_from_file_only": str(args.rf_oof),
        "outer_fold_counts": fold_counts,
        "input_sha256": hashes,
    }
    return AuditedInputs(
        features=data,
        y=data[label_col].to_numpy(dtype=int),
        patient_ids=data[pid_col].to_numpy(dtype=str),
        folds=folds,
        reference=reference,
        stable=stable,
        groups=groups,
        hashes=hashes,
        audit=audit,
    )


def synthetic_interface_test(source: Any) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n = 60
    y = np.repeat([0, 1], n // 2)
    names = [
        "original_shape_VoxelVolume",
        "original_firstorder_Mean",
        "original_glcm_Contrast",
        "wavelet-HHH_firstorder_Mean",
        "wavelet-HLL_glrlm_RunEntropy",
        "wavelet-LLH_gldm_DependenceEntropy",
    ]
    x = rng.normal(size=(n, len(names)))
    x[:, 0] += 1.4 * y
    x[:, 1] += 1.0 * y
    x[:, 2] += 0.8 * y
    frame = pd.DataFrame(x, columns=names)
    train = np.arange(48)
    heldout = np.arange(48, 60)
    selected, detail, selection_table = source.select_features_for_training(frame.iloc[train], y[train], names)
    train_design = source.build_design_matrix(frame.iloc[train], selected)
    heldout_design = source.build_design_matrix(frame.iloc[heldout], selected)
    pipeline, _ = source.make_model_grid("RandomForest")
    pipeline = clone(pipeline).set_params(
        model__n_estimators=5, model__max_depth=3, model__min_samples_leaf=1
    )
    pipeline.fit(train_design, y[train])
    probabilities = pipeline.predict_proba(heldout_design)[:, 1]
    if not selected or train_design.shape[1] != heldout_design.shape[1]:
        raise RuntimeError("Synthetic RF interface test produced inconsistent design matrices")
    if not np.isfinite(probabilities).all() or not np.all((0 <= probabilities) & (probabilities <= 1)):
        raise RuntimeError("Synthetic RF interface test produced invalid probabilities")
    category_examples = {
        "shape": is_shape_feature(names[0]),
        "firstorder": is_firstorder_feature(names[1]),
        "texture": is_texture_feature(names[2]),
        "wavelet_firstorder": is_firstorder_feature(names[3]),
        "wavelet_texture": is_texture_feature(names[4]),
    }
    if not all(category_examples.values()):
        raise RuntimeError("Synthetic category-recognition test failed")
    return {
        "status": "passed",
        "real_patient_data_used_for_training": False,
        "n_synthetic": n,
        "n_synthetic_train": len(train),
        "n_synthetic_heldout": len(heldout),
        "selected_base_features": selected,
        "design_columns": int(train_design.shape[1]),
        "selection_detail_keys": sorted(detail.keys()) if isinstance(detail, dict) else str(type(detail)),
        "selection_table_columns": selection_table.columns.astype(str).tolist(),
        "category_examples": category_examples,
    }


def metric_bundle(y: np.ndarray, p: np.ndarray, bootstrap: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    auc = float(roc_auc_score(y, p))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    auc_samples = []
    for _ in range(bootstrap):
        index = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        auc_samples.append(roc_auc_score(y[index], p[index]))
    prediction = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "auc": auc,
        "auc_ci_lower": float(np.quantile(auc_samples, 0.025)),
        "auc_ci_upper": float(np.quantile(auc_samples, 0.975)),
        "ap_fd": float(average_precision_score(y, p)),
        "ap_of": float(average_precision_score(1 - y, 1 - p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy_at_0_5": float(accuracy_score(y, prediction)),
        "sensitivity_at_0_5": float(tp / (tp + fn)),
        "specificity_at_0_5": float(tn / (tn + fp)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "bootstrap_replicates": bootstrap,
    }


def fold_metric_rows(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for fold in range(1, 11):
        index = folds == fold
        fold_y, fold_p = y[index], p[index]
        prediction = (fold_p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(fold_y, prediction, labels=[0, 1]).ravel()
        rows.append({
            "outer_fold": fold,
            "n": int(index.sum()),
            "n_fd": int((fold_y == 1).sum()),
            "n_of": int((fold_y == 0).sum()),
            "auc": float(roc_auc_score(fold_y, fold_p)),
            "ap_fd": float(average_precision_score(fold_y, fold_p)),
            "ap_of": float(average_precision_score(1 - fold_y, 1 - fold_p)),
            "brier": float(brier_score_loss(fold_y, fold_p)),
            "accuracy_at_0_5": float(accuracy_score(fold_y, prediction)),
            "sensitivity_at_0_5": float(tp / (tp + fn)),
            "specificity_at_0_5": float(tn / (tn + fp)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    return rows


def extract_selection_rows(group: str, fold: int, selection_table: pd.DataFrame, detail: dict[str, Any]) -> list[dict[str, Any]]:
    table = selection_table.copy()
    table.insert(0, "outer_fold", fold)
    table.insert(0, "group", group)
    for key, value in detail.items():
        if np.isscalar(value) or value is None:
            table[f"selection_info__{key}"] = value
        else:
            table[f"selection_info__{key}"] = json.dumps(value, default=str, sort_keys=True)
    return table.to_dict(orient="records")


def fit_group(source: Any, audited: AuditedInputs, group: str, out: Path, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    candidates = audited.groups[group]
    probabilities = np.full(len(audited.y), np.nan)
    selection_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    for fold in range(1, 11):
        train = np.flatnonzero(audited.folds != fold)
        test = np.flatnonzero(audited.folds == fold)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            selected, detail, selection_table = source.select_features_for_training(
                audited.features.iloc[train], audited.y[train], candidates
            )
            x_train = source.build_design_matrix(audited.features.iloc[train], selected)
            x_test = source.build_design_matrix(audited.features.iloc[test], selected)
            result = source.fit_predict_model("RandomForest", x_train, audited.y[train], x_test)
        if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[1], dict):
            raise RuntimeError(f"Historical fit_predict_model returned unexpected value: {type(result)}")
        fold_p, fit_info = result
        if set(fit_info) != {"best_params", "inner_auc"}:
            raise RuntimeError(f"Historical RF result dictionary changed: {fit_info.keys()}")
        best_params = fit_info["best_params"]
        inner_auc = fit_info["inner_auc"]
        probabilities[test] = np.asarray(fold_p, dtype=float)
        selection_rows.extend(extract_selection_rows(group, fold, selection_table, detail))
        parameter_rows.append({
            "group": group,
            "outer_fold": fold,
            "n_outer_train": len(train),
            "n_outer_test": len(test),
            "n_candidate_features": len(candidates),
            "n_selected_base_features": len(selected),
            "n_design_features": x_train.shape[1],
            "selected_base_features": "|".join(selected),
            "inner_best_auc": float(inner_auc),
            "best_params_json": json.dumps(best_params, sort_keys=True),
        })
        for item in caught:
            warning_rows.append({"group": group, "outer_fold": fold, "category": item.category.__name__, "message": str(item.message)})
        logger.info("%s fold %d complete: candidates=%d selected=%d innerAUC=%.6f", group, fold, len(candidates), len(selected), inner_auc)
    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"{group}: incomplete OOF probabilities")
    oof = pd.DataFrame({
        "patient_id": audited.patient_ids,
        "y_true": audited.y,
        "fold": audited.folds,
        "p_rad": probabilities,
    })
    group_dir = out / group
    group_dir.mkdir(parents=True)
    oof.to_csv(group_dir / "oof_predictions.csv", index=False)
    save_csv(group_dir / "fold_feature_selection.csv", selection_rows)
    save_csv(group_dir / "fold_model_parameters.csv", parameter_rows)
    save_csv(group_dir / "warnings.csv", warning_rows)
    save_csv(group_dir / "fold_metrics.csv", fold_metric_rows(audited.y, probabilities, audited.folds))
    metrics = metric_bundle(audited.y, probabilities)
    atomic_json(group_dir / "pooled_metrics.json", metrics)
    return oof, metrics


def verify_all_reproduction(oof: pd.DataFrame, audited: AuditedInputs, atol: float) -> dict[str, Any]:
    reference = audited.reference[["patient_id", "y_true", "fold", "p_rad"]].copy()
    current = oof[["patient_id", "y_true", "fold", "p_rad"]].copy()
    exact_id = current["patient_id"].equals(reference["patient_id"])
    exact_y = np.array_equal(current["y_true"], reference["y_true"].astype(int))
    exact_fold = np.array_equal(current["fold"], reference["fold"].astype(int))
    differences = np.abs(current["p_rad"].to_numpy() - reference["p_rad"].to_numpy())
    max_difference = float(differences.max())
    probability_match = bool(np.all(differences <= atol))
    current_auc = float(roc_auc_score(current["y_true"], current["p_rad"]))
    reference_auc = float(roc_auc_score(reference["y_true"], reference["p_rad"]))
    report = {
        "passed": bool(exact_id and exact_y and exact_fold and probability_match),
        "probability_atol": atol,
        "patient_id_exact": exact_id,
        "y_true_exact": exact_y,
        "fold_exact": exact_fold,
        "probability_exact_within_atol": probability_match,
        "max_absolute_probability_difference": max_difference,
        "reconstructed_auc": current_auc,
        "historical_auc": reference_auc,
        "auc_absolute_difference": abs(current_auc - reference_auc),
    }
    if not report["passed"]:
        raise RuntimeError(f"All-features reproduction gate failed: {report}")
    return report


def paired_bootstrap(oofs: dict[str, pd.DataFrame], replicates: int = 2000) -> pd.DataFrame:
    y = next(iter(oofs.values()))["y_true"].to_numpy(dtype=int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(42)
    pairs = [(REPORT_ORDER[i], REPORT_ORDER[j]) for i in range(len(REPORT_ORDER)) for j in range(i + 1, len(REPORT_ORDER))]
    rows = []
    for a, b in pairs:
        pa, pb = oofs[a]["p_rad"].to_numpy(), oofs[b]["p_rad"].to_numpy()
        observed = {
            "auc": roc_auc_score(y, pa) - roc_auc_score(y, pb),
            "ap_fd": average_precision_score(y, pa) - average_precision_score(y, pb),
            "ap_of": average_precision_score(1-y, 1-pa) - average_precision_score(1-y, 1-pb),
            "brier": brier_score_loss(y, pa) - brier_score_loss(y, pb),
        }
        samples = {key: [] for key in observed}
        for _ in range(replicates):
            idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
            samples["auc"].append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
            samples["ap_fd"].append(average_precision_score(y[idx], pa[idx]) - average_precision_score(y[idx], pb[idx]))
            samples["ap_of"].append(average_precision_score(1-y[idx], 1-pa[idx]) - average_precision_score(1-y[idx], 1-pb[idx]))
            samples["brier"].append(brier_score_loss(y[idx], pa[idx]) - brier_score_loss(y[idx], pb[idx]))
        for metric, values in samples.items():
            arr = np.asarray(values)
            p_value = min(1.0, 2 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))))
            rows.append({
                "group_a": a, "group_b": b, "metric": metric,
                "difference_a_minus_b": observed[metric],
                "ci_lower": np.quantile(arr, 0.025), "ci_upper": np.quantile(arr, 0.975),
                "bootstrap_p_two_sided": p_value, "replicates": replicates,
            })
    return pd.DataFrame(rows)


def make_plots(oofs: dict[str, pd.DataFrame], summary: pd.DataFrame, out: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    for group in REPORT_ORDER:
        table = oofs[group]
        fpr, tpr, _ = roc_curve(table["y_true"], table["p_rad"])
        auc = roc_auc_score(table["y_true"], table["p_rad"])
        axis.plot(fpr, tpr, linewidth=1.8, label=f"{DISPLAY_NAMES[group]} ({auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="NJMU V2 feature-class ablation ROC")
    axis.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "seven_group_roc_comparison.png", dpi=300)
    plt.close(fig)

    ordered = summary.set_index("group").loc[REPORT_ORDER].reset_index()
    center = ordered["auc"].to_numpy()
    error = np.vstack([center - ordered["auc_ci_lower"], ordered["auc_ci_upper"] - center])
    fig, axis = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(ordered))
    axis.errorbar(positions, center, yerr=error, fmt="o", capsize=4)
    axis.set_xticks(positions, [DISPLAY_NAMES[name] for name in ordered["group"]], rotation=30, ha="right")
    axis.set(ylabel="Pooled OOF AUC (95% bootstrap CI)", title="NJMU V2 feature-class ablation")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "auc_95ci_comparison.png", dpi=300)
    plt.close(fig)


def protocol_text(args: argparse.Namespace, audited: AuditedInputs, formal: bool) -> str:
    return f"""# NJMU V2 feature-class ablation protocol

- Generated: {now_iso()}
- Stage: {'formal run' if formal else 'preflight/dry-run only'}
- Cohort: 63 patients (FD=37, OF=26); FD=1, OF=0.
- Candidates: the locked 228 ICC-stable features only; frozen ICC SHA256 `{EXPECTED_STABLE_SHA256}`.
- Groups: Shape 12; First-order 42; Texture 174; combinations 54, 186, 216; All 228.
- Texture families: GLCM, GLRLM, GLSZM, GLDM and NGTDM.
- Outer split: the `fold` column in `{args.rf_oof}` is consumed directly. No outer split is generated.
- Classifier: historical V2 RF pipeline imported from `{args.rf_source}` at locked SHA256 `{EXPECTED_RF_SOURCE_SHA256}`.
- Historical settings: seed=42; Mann-Whitney alpha=0.05; Spearman threshold=0.90; L1 selection capped at 10 base features; all pairwise products; median imputation; class_weight=balanced; 5-fold stratified inner CV scored by ROC-AUC; n_estimators=300, max_depth in [None,3,5], min_samples_leaf in [1,2,4].
- Selection location: for each group and outer fold, feature selection is fitted once on the complete outer-training set. The resulting fixed design is passed to inner RF hyperparameter CV. Feature selection is deliberately not repeated inside each inner-training split, matching the current V2 RF algorithm requested for this ablation. Consequently, inner-CV scores contain selection information from their validation partitions; outer-test predictions remain isolated.
- All-features gate: All features runs first. Patient ID, label and fold must match exactly and p_rad must match the historical RF OOF within absolute tolerance `{args.reproduction_atol}`. Failure stops the run before the other six groups and before publication of a final directory.
- Metrics: pooled OOF AUC with 2,000 stratified bootstrap replicates, AP for FD, AP for OF, Brier score, and sensitivity/specificity/accuracy at a fixed 0.5 threshold. No threshold tuning.
- Pairwise analysis: paired stratified bootstrap using identical resampled patients for both groups; all 21 group pairs; no multiplicity-driven model changes.
- Reader B is not read. ICC is not recomputed. No legacy 60-patient data or SVM is used.
"""


def prepare_new_directory(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {path}")
    path.mkdir(parents=True)


def setup_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger(f"ablation_{id(path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def write_membership(path: Path, groups: dict[str, list[str]]) -> None:
    base = groups["all_features"]
    rows = []
    for feature in base:
        feature_class = "shape" if is_shape_feature(feature) else "firstorder" if is_firstorder_feature(feature) else "texture"
        row = {"feature": feature, "feature_class": feature_class}
        row.update({group: feature in members for group, members in groups.items()})
        rows.append(row)
    save_csv(path, rows)


def run_preflight(args: argparse.Namespace) -> None:
    prepare_new_directory(args.preflight_dir)
    logger = setup_logger(args.preflight_dir / "preflight.log")
    try:
        source, grid = load_locked_rf_source(args.rf_source)
        audited = audit_inputs(args)
        synthetic = synthetic_interface_test(source)
        atomic_json(args.preflight_dir / "input_audit.json", audited.audit)
        atomic_json(args.preflight_dir / "synthetic_test.json", synthetic)
        write_membership(args.preflight_dir / "feature_group_membership.csv", audited.groups)
        (args.preflight_dir / "protocol_draft.md").write_text(protocol_text(args, audited, False), encoding="utf-8")
        shutil.copy2(Path(__file__), args.preflight_dir / Path(__file__).name)
        report = f"""# NJMU V2 seven-group feature-class ablation: code and input audit

**Status: passed. No real-patient model training was started.**

- Input audit: 63 unique patients, FD=37, OF=26; 851 radiomics columns.
- Frozen ICC: 228 unique features; SHA256 verified; full ICC >=0.75 set agrees exactly.
- Group counts: `{json.dumps(audited.audit['group_counts'], ensure_ascii=False)}`.
- Historical RF OOF: 63 unique predictions; labels and IDs align; outer folds 1-10 were read directly; pooled AUC `{audited.audit['historical_rf_auc']:.10f}`.
- Locked RF source SHA256 verified. RF grid: `{json.dumps(grid, default=str)}`.
- Synthetic interface test: passed with {synthetic['n_synthetic_train']} synthetic training and {synthetic['n_synthetic_heldout']} synthetic held-out cases.
- Formal result directory was not created: `{args.out_dir}`.
- Formal execution remains gated by explicit `--run` and All-features historical OOF reproduction.

## Method retained from the current V2 RF

Each outer training fold applies Mann-Whitney U filtering, Spearman redundancy filtering and L1 base-feature selection to that group's candidates. The retained base features and all pairwise products form the RF design matrix. Median imputation, RF hyperparameter selection and refitting follow the locked `03` implementation. The outer test fold is used only for prediction.

The current V2 algorithm performs feature selection once on the complete outer-training fold, before 5-fold RF parameter CV. It does **not** repeat feature selection within each inner-training partition. This means inner validation scores contain selection information, although the external outer-test predictions remain isolated. The ablation deliberately retains that location so its All-features arm can be compared with and reproduce the historical RF.

## Formal-run safeguards

1. A new `.__building__` directory is used; existing staging or final directories cause an immediate refusal.
2. All features runs before the other six groups.
3. `patient_id`, `y_true` and `fold` must match exactly; every `p_rad` must agree with historical RF within absolute tolerance `{args.reproduction_atol}`.
4. A failed gate leaves diagnostic files only in staging and does not create a final result directory.

## Expected formal computation and outputs

The full run contains 70 outer-fold jobs. Each job searches 9 RF configurations with 5-fold CV and refits the best model: approximately 3,220 RF fits, each with 300 trees (about 966,000 fitted trees). Runtime depends mainly on CPU and is expected to be several hours because the locked source uses `n_jobs=1`.

Each group will contain `oof_predictions.csv`, `fold_feature_selection.csv`, `fold_model_parameters.csv`, `fold_metrics.csv`, `pooled_metrics.json`, and `warnings.csv`. The top level will contain the seven-group summary, two comparison plots, all 21 paired-bootstrap comparisons, the All-features reproduction audit, protocol, log, run status, environment versions, code and input SHA256 values, and feature-group membership.

Formal command after review:

```powershell
python scripts/feature_ablation.py --run
```
"""
        (args.preflight_dir / "dry_run_report.md").write_text(report, encoding="utf-8")
        status = {
            "status": "preflight_passed",
            "timestamp": now_iso(),
            "formal_training_started": False,
            "real_patient_model_fit_called": False,
            "formal_output_directory_created": False,
            "script_sha256": sha256_file(Path(__file__)),
        }
        atomic_json(args.preflight_dir / "run_status.json", status)
        logger.info("Preflight passed; no real-patient model training was started")
    except Exception:
        atomic_json(args.preflight_dir / "run_status.json", {
            "status": "preflight_failed", "timestamp": now_iso(),
            "formal_training_started": False, "traceback": traceback.format_exc(),
        })
        logger.exception("Preflight failed")
        raise


def run_formal(args: argparse.Namespace) -> None:
    building = args.out_dir.with_name(args.out_dir.name + ".__building__")
    if args.out_dir.exists() or building.exists():
        raise FileExistsError(f"Refusing to overwrite final or staging output: {args.out_dir}, {building}")
    prepare_new_directory(building)
    logger = setup_logger(building / "run.log")
    atomic_json(building / "run_status.json", {"status": "running", "timestamp": now_iso(), "formal_training_started": True})
    try:
        source, _ = load_locked_rf_source(args.rf_source)
        audited = audit_inputs(args)
        atomic_json(building / "input_audit.json", audited.audit)
        write_membership(building / "feature_group_membership.csv", audited.groups)
        oofs: dict[str, pd.DataFrame] = {}
        metrics: dict[str, dict[str, Any]] = {}
        all_oof, all_metrics = fit_group(source, audited, "all_features", building, logger)
        reproduction = verify_all_reproduction(all_oof, audited, args.reproduction_atol)
        atomic_json(building / "all_features_reproduction_audit.json", reproduction)
        oofs["all_features"], metrics["all_features"] = all_oof, all_metrics
        logger.info("All-features reproduction gate passed")
        for group in FORMAL_EXECUTION_ORDER[1:]:
            oofs[group], metrics[group] = fit_group(source, audited, group, building, logger)
        summary_rows = [{"group": group, "display_name": DISPLAY_NAMES[group], "candidate_count": len(audited.groups[group]), **metrics[group]} for group in REPORT_ORDER]
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(building / "seven_group_performance_summary.csv", index=False)
        paired_bootstrap(oofs).to_csv(building / "paired_bootstrap_performance_differences.csv", index=False)
        make_plots(oofs, summary, building)
        (building / "protocol.md").write_text(protocol_text(args, audited, True), encoding="utf-8")
        shutil.copy2(Path(__file__), building / Path(__file__).name)
        environment = {
            "timestamp": now_iso(), "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "script_sha256": sha256_file(Path(__file__)),
            "input_sha256": audited.hashes,
        }
        atomic_json(building / "environment_and_sha256.json", environment)
        atomic_json(building / "run_status.json", {"status": "complete", "timestamp": now_iso(), "formal_training_started": True, "all_features_reproduction_passed": True})
        close_logger(logger)
        building.replace(args.out_dir)
        print(f"Formal experiment complete: {args.out_dir}")
    except Exception:
        atomic_json(building / "run_status.json", {"status": "failed", "timestamp": now_iso(), "traceback": traceback.format_exc()})
        logger.exception("Formal experiment failed; partial files retained only in staging directory")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--stable-icc", type=Path, default=DEFAULT_STABLE)
    parser.add_argument("--full-icc", type=Path, default=DEFAULT_FULL_ICC)
    parser.add_argument("--rf-oof", type=Path, default=DEFAULT_RF_OOF)
    parser.add_argument("--rf-source", type=Path, default=DEFAULT_RF_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preflight-dir", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--reproduction-atol", type=float, default=1e-12)
    parser.add_argument("--run", action="store_true", help="Explicitly start the formal seven-group experiment")
    args = parser.parse_args()
    if args.reproduction_atol < 0:
        parser.error("--reproduction-atol must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    if args.run:
        run_formal(args)
    else:
        run_preflight(args)


if __name__ == "__main__":
    main()
