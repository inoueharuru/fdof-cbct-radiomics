#!/usr/bin/env python
"""Build and QC the Anhui Medical University all-label case manifest.

Only case IDs matching ``a(fd|pf|of)<number>`` are eligible for discovery. The
filename-derived diagnosis is checked against the diagnosis label in Excel.
Pathology status is not parsed or used to select cases in this exploratory run.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk


CASE_RE = re.compile(r"^a(fd|pf|of)\d+$", re.IGNORECASE)
MASK_SUFFIX = "mask.nii.gz"
IMAGE_SUFFIX = "original.nii.gz"

ID_CANDIDATES = ("patient_id", "case_id", "id", "病例编号", "编号")
DIAGNOSIS_CANDIDATES = ("diagnosis", "group", "label_name", "病种", "诊断")
def normalize_id(value: object) -> str:
    return re.sub(r"\s+", "", str(value)).lower()


def find_column(columns: list[str], requested: str | None, candidates: tuple[str, ...], role: str) -> str | None:
    lookup = {str(column).strip().lower(): str(column) for column in columns}
    if requested:
        key = requested.strip().lower()
        if key not in lookup:
            raise ValueError(f"Requested {role} column {requested!r} was not found. Columns: {columns}")
        return lookup[key]
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def read_clinical_table(path: Path, sheet: str | int | None) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    raise ValueError("Clinical table must be CSV, XLSX, or XLS.")


def filename_diagnosis(case_id: str) -> tuple[str, int]:
    match = CASE_RE.fullmatch(case_id)
    if not match:
        raise ValueError(case_id)
    diagnosis = match.group(1).upper()
    if diagnosis == "PF":
        diagnosis = "FD"
    return diagnosis, 1 if diagnosis == "FD" else 0


def list_matching_files(root: Path) -> dict[str, list[Path]]:
    by_name: dict[str, list[Path]] = {}
    for path in root.rglob("*.nii.gz"):
        by_name.setdefault(path.name.lower(), []).append(path.resolve())
    return by_name


def image_metadata(path: Path) -> dict:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayViewFromImage(image)
    unique = np.unique(array)
    return {
        "size": tuple(int(v) for v in image.GetSize()),
        "spacing": tuple(float(v) for v in image.GetSpacing()),
        "origin": tuple(float(v) for v in image.GetOrigin()),
        "direction": tuple(float(v) for v in image.GetDirection()),
        "pixel_type": image.GetPixelIDTypeAsString(),
        "unique_count": int(unique.size),
        "unique_preview": unique[:20].tolist(),
        "nonzero_voxels": int(np.count_nonzero(array)),
    }


def geometry_matches(image_meta: dict, mask_meta: dict) -> bool:
    return bool(
        image_meta["size"] == mask_meta["size"]
        and np.allclose(image_meta["spacing"], mask_meta["spacing"], atol=1e-6)
        and np.allclose(image_meta["origin"], mask_meta["origin"], atol=1e-5)
        and np.allclose(image_meta["direction"], mask_meta["direction"], atol=1e-6)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path, help="Root containing both centers' case folders.")
    parser.add_argument("--clinical-table", required=True, type=Path, help="CSV/XLSX containing the a-prefixed IDs.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sheet", default=None, help="Excel sheet name; defaults to the first sheet.")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--diagnosis-column", default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        raise FileNotFoundError(root)
    if not args.clinical_table.exists():
        raise FileNotFoundError(args.clinical_table)

    files = list_matching_files(root)
    discovered_ids = sorted(
        {
            name[: -len(MASK_SUFFIX)]
            for name in files
            if name.endswith(MASK_SUFFIX) and CASE_RE.fullmatch(name[: -len(MASK_SUFFIX)])
        }
    )
    if not discovered_ids:
        raise RuntimeError("No external IDs matching afd<number>/aof<number> were found.")

    clinical = read_clinical_table(args.clinical_table, args.sheet)
    clinical.columns = [str(column).strip() for column in clinical.columns]
    id_col = find_column(clinical.columns.tolist(), args.id_column, ID_CANDIDATES, "ID")
    if id_col is None:
        raise ValueError(f"Could not infer the patient ID column. Columns: {clinical.columns.tolist()}")
    diagnosis_col = find_column(clinical.columns.tolist(), args.diagnosis_column, DIAGNOSIS_CANDIDATES, "diagnosis")

    clinical = clinical.copy()
    clinical["patient_id"] = clinical[id_col].map(normalize_id)
    if clinical["patient_id"].duplicated().any():
        duplicates = clinical.loc[clinical["patient_id"].duplicated(False), "patient_id"].tolist()
        raise ValueError(f"Duplicate patient IDs in clinical table: {duplicates}")
    clinical_by_id = clinical.set_index("patient_id", drop=False)

    rows = []
    issues = []
    for case_id in discovered_ids:
        diagnosis, label = filename_diagnosis(case_id)
        mask_matches = files.get(f"{case_id}{MASK_SUFFIX}".lower(), [])
        image_matches = files.get(f"{case_id}{IMAGE_SUFFIX}".lower(), [])
        row = {
            "patient_id": case_id,
            "center": "Anhui Medical University",
            "filename_diagnosis": diagnosis,
            "label_fd_1_of_0": label,
            "mask_path": str(mask_matches[0]) if len(mask_matches) == 1 else "",
            "original_path": str(image_matches[0]) if len(image_matches) == 1 else "",
            "mask_match_count": len(mask_matches),
            "image_match_count": len(image_matches),
            "excel_record_found": case_id in clinical_by_id.index,
            "diagnosis_consistent": "",
            "geometry_match": False,
            "original_is_continuous_image": False,
            "mask_binary": False,
            "mask_nonzero_voxels": np.nan,
            "qc_status": "FAIL",
            "qc_reasons": "",
        }
        reasons = []
        if len(mask_matches) != 1:
            reasons.append(f"mask_count={len(mask_matches)}")
        if len(image_matches) != 1:
            reasons.append(f"image_count={len(image_matches)}")
        if case_id not in clinical_by_id.index:
            reasons.append("missing_excel_record")
        else:
            record = clinical_by_id.loc[case_id]
            if diagnosis_col:
                recorded = str(record[diagnosis_col]).strip().upper()
                if recorded in {"1", "1.0"}:
                    recorded = "FD"
                elif recorded in {"0", "0.0"}:
                    recorded = "OF"
                elif "FD" in recorded or "FIBROUS DYSPLASIA" in recorded:
                    recorded = "FD"
                elif "OF" in recorded or "OSSIFYING FIBROMA" in recorded:
                    recorded = "OF"
                row["diagnosis_consistent"] = recorded == diagnosis
                if recorded != diagnosis:
                    reasons.append(f"diagnosis_mismatch:{recorded}")

        if len(mask_matches) == 1 and len(image_matches) == 1:
            try:
                image_meta = image_metadata(image_matches[0])
                mask_meta = image_metadata(mask_matches[0])
                row["geometry_match"] = geometry_matches(image_meta, mask_meta)
                row["original_is_continuous_image"] = image_meta["unique_count"] > 2
                unique = set(float(v) for v in mask_meta["unique_preview"])
                row["mask_binary"] = mask_meta["unique_count"] <= 2 and unique.issubset({0.0, 1.0})
                row["mask_nonzero_voxels"] = mask_meta["nonzero_voxels"]
                if not row["geometry_match"]:
                    reasons.append("geometry_mismatch")
                if not row["original_is_continuous_image"]:
                    reasons.append("original_appears_to_be_a_mask")
                if not row["mask_binary"]:
                    reasons.append(f"mask_not_binary:{mask_meta['unique_preview']}")
                if mask_meta["nonzero_voxels"] == 0:
                    reasons.append("empty_mask")
            except Exception as exc:
                reasons.append(f"nifti_read_error:{exc!r}")

        technical_ok = not any(
            reason.startswith(
                ("mask_count", "image_count", "missing_excel", "geometry", "original_appears", "mask_not", "empty", "nifti")
            )
            for reason in reasons
        )
        diagnosis_ok = not any(reason.startswith("diagnosis_mismatch") for reason in reasons)
        row["analysis_eligible"] = bool(technical_ok and diagnosis_ok)
        row["qc_status"] = "PASS" if technical_ok else "FAIL"
        row["qc_reasons"] = ";".join(reasons)
        rows.append(row)
        if reasons:
            issues.append({"patient_id": case_id, "issues": reasons})

    manifest = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    manifest.to_csv(out_dir / "ahmu_external_manifest.csv", index=False, encoding="utf-8-sig")
    manifest.loc[manifest["analysis_eligible"]].to_csv(
        out_dir / "ahmu_external_all_labeled_cases.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "root": str(root),
        "clinical_table": str(args.clinical_table.resolve()),
        "id_column": id_col,
        "diagnosis_column": diagnosis_col,
        "reference_label": "Excel diagnosis label; pathology status not evaluated in this exploratory run",
        "external_cases_discovered": int(len(manifest)),
        "FD_discovered": int((manifest["filename_diagnosis"] == "FD").sum()),
        "OF_discovered": int((manifest["filename_diagnosis"] == "OF").sum()),
        "technical_qc_pass": int((manifest["qc_status"] == "PASS").sum()),
        "analysis_eligible": int(manifest["analysis_eligible"].sum()),
        "issues": issues,
    }
    (out_dir / "ahmu_external_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
