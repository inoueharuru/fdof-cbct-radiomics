#!/usr/bin/env python3
"""Paired DeLong comparisons for patient-aligned OOF predictions.

This audited helper was added on 2026-10-13. It was not part of model training and
does not refit, tune, or change any prediction. Positive observations are ordered
before negative observations, as required by the fast DeLong implementation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.zeros(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[start:stop] = 0.5 * (start + stop - 1) + 1
        start = stop
    output = np.empty(len(values), dtype=float)
    output[order] = ranks
    return output


def fast_delong(predictions: np.ndarray, positive_count: int) -> tuple[np.ndarray, np.ndarray]:
    negative_count = predictions.shape[1] - positive_count
    positive = predictions[:, :positive_count]
    negative = predictions[:, positive_count:]
    tx = np.vstack([midrank(row) for row in positive])
    ty = np.vstack([midrank(row) for row in negative])
    tz = np.vstack([midrank(row) for row in predictions])
    aucs = (tz[:, :positive_count].sum(axis=1) - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )
    v01 = (tz[:, :positive_count] - tx) / negative_count
    v10 = 1 - (tz[:, positive_count:] - ty) / positive_count
    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    return aucs, covariance


def paired_delong(y_true: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    order = np.argsort(-y_true, kind="stable")
    positive_count = int(y_true.sum())
    aucs, covariance = fast_delong(np.vstack([first, second])[:, order], positive_count)
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast.T)
    if variance <= 0:
        p_value = float("nan")
    else:
        z_score = float((aucs[0] - aucs[1]) / math.sqrt(variance))
        p_value = float(math.erfc(abs(z_score) / math.sqrt(2)))
    return {
        "auc_first": float(aucs[0]),
        "auc_second": float(aucs[1]),
        "auc_difference": float(aucs[0] - aucs[1]),
        "p_value_two_sided": p_value,
    }


def read_prediction(path: Path, probability_column: str, label_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"patient_id", probability_column, label_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    output = frame[["patient_id", label_column, probability_column]].copy()
    output.columns = ["patient_id", "label", "probability"]
    if output["patient_id"].duplicated().any():
        raise ValueError(f"Duplicate patient IDs in {path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--first-prob", required=True)
    parser.add_argument("--first-label", required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--second-prob", required=True)
    parser.add_argument("--second-label", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    first = read_prediction(args.first, args.first_prob, args.first_label).rename(
        columns={"label": "label_first", "probability": "probability_first"}
    )
    second = read_prediction(args.second, args.second_prob, args.second_label).rename(
        columns={"label": "label_second", "probability": "probability_second"}
    )
    aligned = first.merge(second, on="patient_id", how="inner", validate="one_to_one")
    if len(aligned) != len(first) or len(aligned) != len(second):
        raise ValueError("Prediction files do not contain the same patient IDs")
    if not np.array_equal(aligned["label_first"], aligned["label_second"]):
        raise ValueError("Labels disagree after patient-ID alignment")

    result = paired_delong(
        aligned["label_first"].to_numpy(),
        aligned["probability_first"].to_numpy(),
        aligned["probability_second"].to_numpy(),
    )
    result["n"] = int(len(aligned))
    result["auc_first_sklearn_check"] = float(
        roc_auc_score(aligned["label_first"], aligned["probability_first"])
    )
    result["auc_second_sklearn_check"] = float(
        roc_auc_score(aligned["label_first"], aligned["probability_second"])
    )
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
