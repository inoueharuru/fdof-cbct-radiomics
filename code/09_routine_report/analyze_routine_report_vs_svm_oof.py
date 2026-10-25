#!/usr/bin/env python3
"""Merge routine-report labels with the locked 60-case SVM pooled OOF output."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import openpyxl


ROOT = Path("private_workspace")
CT_XLSX = ROOT / "clinical" / "ct.xlsx"
ANALYSIS_DIR = ROOT / "ct_report_analysis_20261011"
OOF_CSV = (
    ROOT
    / "corrected_radiomics_v2/strict_nested_cv_20260729/oof_SVM.csv"
)
METRICS_CSV = (
    ROOT
    / "corrected_radiomics_v2/strict_nested_cv_20260729/strict_nested_cv_metrics.csv"
)
EXCLUDED_IDS = {"po2", "po9", "pf39"}


def normalize_id(value: object) -> str:
    return str(value).strip().lower()


def natural_key(patient_id: str) -> tuple[str, int]:
    match = re.fullmatch(r"([a-z]+)(\d+)", patient_id)
    if not match:
        return patient_id, -1
    return match.group(1), int(match.group(2))


def read_ct_rows() -> dict[str, dict[str, object]]:
    workbook = openpyxl.load_workbook(CT_XLSX, data_only=True, read_only=True)
    sheet = workbook.active
    values = list(sheet.iter_rows(values_only=True))
    headers = list(values[0])
    required = ["ct_name", "label", "report_class"]
    missing = [name for name in required if name not in headers]
    if missing:
        raise ValueError(f"ct.xlsx is missing required columns: {missing}")

    indices = {name: headers.index(name) for name in required}
    rows: dict[str, dict[str, object]] = {}
    for row in values[1:]:
        patient_id = normalize_id(row[indices["ct_name"]])
        if not patient_id:
            continue
        if patient_id in rows:
            raise ValueError(f"Duplicate patient_id in ct.xlsx: {patient_id}")
        rows[patient_id] = {
            "label": int(row[indices["label"]]),
            "report_class": (
                int(row[indices["report_class"]])
                if row[indices["report_class"]] is not None
                else None
            ),
        }
    return rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_locked_threshold() -> float:
    rows = read_csv_rows(METRICS_CSV)
    svm_rows = [row for row in rows if row["model"] == "SVM"]
    if len(svm_rows) != 1:
        raise ValueError(f"Expected one SVM metrics row, found {len(svm_rows)}")
    return float(svm_rows[0]["youden_threshold"])


def merge_development_cases() -> tuple[list[dict[str, object]], float]:
    ct_rows = read_ct_rows()
    oof_rows = read_csv_rows(OOF_CSV)
    threshold = read_locked_threshold()

    if len(oof_rows) != 60:
        raise ValueError(f"Expected 60 pooled OOF rows, found {len(oof_rows)}")

    oof_ids = [normalize_id(row["patient_id"]) for row in oof_rows]
    if len(set(oof_ids)) != len(oof_ids):
        raise ValueError("Duplicate patient IDs found in pooled OOF predictions")
    if EXCLUDED_IDS & set(oof_ids):
        raise ValueError(f"Excluded IDs unexpectedly present in pooled OOF: {EXCLUDED_IDS & set(oof_ids)}")

    missing = sorted(set(oof_ids) - set(ct_rows), key=natural_key)
    if missing:
        raise ValueError(f"OOF patients missing from ct.xlsx: {missing}")

    merged: list[dict[str, object]] = []
    for oof_row in oof_rows:
        patient_id = normalize_id(oof_row["patient_id"])
        pathology_label = int(oof_row["y_true"])
        report = ct_rows[patient_id]
        if report["report_class"] is None:
            raise ValueError(f"Missing report_class for development case {patient_id}")
        if pathology_label != report["label"]:
            raise ValueError(
                f"Label mismatch for {patient_id}: OOF={pathology_label}, ct.xlsx={report['label']}"
            )

        probability = float(oof_row["p_rad"])
        predicted_label = int(probability >= threshold)
        merged.append(
            {
                "patient_id": patient_id,
                "pathology": "FD" if pathology_label == 1 else "OF",
                "label": pathology_label,
                "report_class": report["report_class"],
                "svm_oof_probability_fd": probability,
                "svm_predicted_class": predicted_label,
                "svm_predicted_diagnosis": "FD" if predicted_label == 1 else "OF",
                "correctness": predicted_label == pathology_label,
            }
        )

    merged.sort(key=lambda row: natural_key(str(row["patient_id"])))
    return merged, threshold


OUTPUT_FIELDS = [
    "patient_id",
    "pathology",
    "label",
    "report_class",
    "svm_oof_probability_fd",
    "svm_predicted_class",
    "svm_predicted_diagnosis",
    "correctness",
]


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(group_name: str, definition: str, rows: list[dict[str, object]]) -> dict[str, object]:
    n = len(rows)
    correct = sum(bool(row["correctness"]) for row in rows)
    fd_rows = [row for row in rows if row["label"] == 1]
    of_rows = [row for row in rows if row["label"] == 0]
    fd_correct = sum(bool(row["correctness"]) for row in fd_rows)
    of_correct = sum(bool(row["correctness"]) for row in of_rows)
    fd_recall = fd_correct / len(fd_rows) if fd_rows else None
    of_recall = of_correct / len(of_rows) if of_rows else None
    balanced_accuracy = (
        (fd_recall + of_recall) / 2
        if fd_recall is not None and of_recall is not None
        else None
    )
    return {
        "group": group_name,
        "definition": definition,
        "n": n,
        "correct_n": correct,
        "accuracy": correct / n if n else None,
        "fd_n": len(fd_rows),
        "fd_correct_n": fd_correct,
        "fd_correct_rate": fd_recall,
        "of_n": len(of_rows),
        "of_correct_n": of_correct,
        "of_correct_rate": of_recall,
        "balanced_accuracy": balanced_accuracy,
    }


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    merged, threshold = merge_development_cases()

    group_16 = [row for row in merged if row["report_class"] in (2, 3)]
    group_21 = [row for row in merged if row["report_class"] != row["label"]]
    if len(group_16) != 16:
        raise ValueError(f"Expected 16 report_class 2/3 cases, found {len(group_16)}")
    if len(group_21) != 21:
        raise ValueError(f"Expected 21 cases without a correct explicit report, found {len(group_21)}")

    write_rows(ANALYSIS_DIR / "merged_development_n60.csv", merged)
    write_rows(
        ANALYSIS_DIR / "routine_report_nonspecific_or_alternative_n16.csv",
        group_16,
    )
    write_rows(
        ANALYSIS_DIR / "routine_report_not_correct_explicit_n21.csv",
        group_21,
    )

    summaries = [
        summarize(
            "routine_report_nonspecific_or_alternative",
            "report_class is 2 or 3",
            group_16,
        ),
        summarize(
            "routine_report_not_correct_explicit",
            "report_class differs from pathology label; correct explicit report requires report_class == label",
            group_21,
        ),
    ]
    summary_fields = list(summaries[0])
    with (ANALYSIS_DIR / "routine_report_svm_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)

    print("=" * 78)
    print("Locked 60-case pooled OOF routine-report analysis")
    print(f"OOF source: {OOF_CSV}")
    print(f"Clinical report source: {CT_XLSX}")
    print(f"Locked threshold: {threshold:.16f} (FD=1, OF=0; predict FD if p >= threshold)")
    print(f"Development cases: {len(merged)} (FD={sum(r['label']==1 for r in merged)}, OF={sum(r['label']==0 for r in merged)})")
    print(f"Excluded IDs absent from OOF as required: {sorted(EXCLUDED_IDS)}")
    print("-" * 78)
    for summary in summaries:
        print(summary["group"])
        print(
            f"  n={summary['n']}; correct={summary['correct_n']}; "
            f"accuracy={summary['accuracy']:.3f}; balanced accuracy={summary['balanced_accuracy']:.3f}"
        )
        print(
            f"  FD: {summary['fd_correct_n']}/{summary['fd_n']} correct; "
            f"OF: {summary['of_correct_n']}/{summary['of_n']} correct"
        )
    print("=" * 78)
    print(f"Outputs: {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
