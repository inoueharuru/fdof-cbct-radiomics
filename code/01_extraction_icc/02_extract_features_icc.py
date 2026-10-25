#!/usr/bin/env python
"""Extract corrected A/B NIfTI PyRadiomics features and compute ICC.

The primary model-development feature table is Radiologist A only.
Radiologist B is used only to estimate true interobserver reproducibility.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor


RADIOMICS_SETTINGS = {
    "binWidth": 50,
    "resampledPixelSpacing": [0.3, 0.3, 0.3],
    "normalize": False,
    "label": 1,
    "additionalInfo": True,
}

ALLOWED_FEATURE_PREFIXES = (
    "original_",
    "wavelet-",
)


def make_extractor() -> featureextractor.RadiomicsFeatureExtractor:
    extractor = featureextractor.RadiomicsFeatureExtractor(**RADIOMICS_SETTINGS)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.enableImageTypeByName("Wavelet")
    extractor.enableAllFeatures()
    return extractor


def clean_feature_name(name: object) -> str:
    return str(name).strip()


def clean_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    first = ["patient_id", "label"]
    feature_cols = []
    for col in df.columns:
        col = clean_feature_name(col)
        if col in first:
            continue
        if col.startswith("diagnostics_") or col.startswith("Unnamed:"):
            continue
        if col.startswith(ALLOWED_FEATURE_PREFIXES):
            feature_cols.append(col)
    out = df[first + feature_cols].copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def extract_reader_features(manifest: pd.DataFrame, reader: str, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    extractor = make_extractor()
    mask_col = "A_path" if reader == "A" else "B_path"
    rows = []
    failures = []

    for i, row in manifest.iterrows():
        patient_id = str(row["patient_id"])
        image_path = str(row["original_path"])
        mask_path = str(row[mask_col])
        print(f"[{reader}] {i + 1:03d}/{len(manifest):03d} {patient_id}", flush=True)
        try:
            result = extractor.execute(image_path, mask_path)
            clean = {str(k): v for k, v in result.items()}
            clean["patient_id"] = patient_id
            clean["label"] = int(row["label"])
            rows.append(clean)
        except Exception as exc:
            failures.append(
                {
                    "reader": reader,
                    "patient_id": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "error": repr(exc),
                }
            )

    if failures:
        pd.DataFrame(failures).to_csv(out_dir / f"feature_extraction_failures_{reader}.csv", index=False)
        raise RuntimeError(f"Feature extraction failed for reader {reader}; see failure CSV.")

    df = pd.DataFrame(rows)
    first = ["patient_id", "label"]
    other = [c for c in df.columns if c not in first]
    df = df[first + other]
    return clean_feature_table(df), pd.DataFrame(failures)


def icc_two_rater(values: np.ndarray) -> dict:
    """Compute ICC2, ICC3, ICC2k, ICC3k for n targets x 2 raters."""
    x = np.asarray(values, dtype=float)
    mask = np.isfinite(x).all(axis=1)
    x = x[mask]
    n, k = x.shape
    if n < 2 or k != 2:
        return {"n": int(n), "ICC2": np.nan, "ICC3": np.nan, "ICC2k": np.nan, "ICC3k": np.nan}

    grand = x.mean()
    row_means = x.mean(axis=1)
    col_means = x.mean(axis=0)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = np.sum((x - row_means[:, None] - col_means[None, :] + grand) ** 2)
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))

    def safe(num: float, den: float) -> float:
        return float(num / den) if np.isfinite(den) and abs(den) > 1e-15 else np.nan

    icc2 = safe(ms_rows - ms_err, ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n)
    icc3 = safe(ms_rows - ms_err, ms_rows + (k - 1) * ms_err)
    icc2k = safe(ms_rows - ms_err, ms_rows + (ms_cols - ms_err) / n)
    icc3k = safe(ms_rows - ms_err, ms_rows)

    return {
        "n": int(n),
        "ICC2": icc2,
        "ICC3": icc3,
        "ICC2k": icc2k,
        "ICC3k": icc3k,
        "MS_rows": float(ms_rows),
        "MS_cols": float(ms_cols),
        "MS_error": float(ms_err),
    }


def compute_icc(features_a: pd.DataFrame, features_b: pd.DataFrame) -> pd.DataFrame:
    merged = features_a.merge(
        features_b,
        on=["patient_id", "label"],
        suffixes=("_A", "_B"),
        validate="one_to_one",
    )
    common_features = sorted(set(features_a.columns).intersection(features_b.columns) - {"patient_id", "label"})
    rows = []
    for feature in common_features:
        vals = merged[[f"{feature}_A", f"{feature}_B"]].to_numpy(dtype=float)
        stats = icc_two_rater(vals)
        diff = vals[:, 0] - vals[:, 1]
        rows.append(
            {
                "feature": feature,
                **stats,
                "mean_A": float(np.nanmean(vals[:, 0])),
                "mean_B": float(np.nanmean(vals[:, 1])),
                "median_abs_diff": float(np.nanmedian(np.abs(diff))),
            }
        )
    return pd.DataFrame(rows).sort_values("ICC2", ascending=False)


def validate_manifest(manifest: pd.DataFrame, exclude_manual_review: bool) -> pd.DataFrame:
    required = ["patient_id", "label", "A_path", "B_path", "original_path"]
    missing_cols = [c for c in required if c not in manifest.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {missing_cols}")

    if exclude_manual_review and "qc_status" in manifest.columns:
        manifest = manifest[manifest["qc_status"] != "MANUAL_REVIEW"].copy()

    problems = []
    for _, row in manifest.iterrows():
        for col in ["A_path", "B_path", "original_path"]:
            if not Path(str(row[col])).exists():
                problems.append({"patient_id": row["patient_id"], "missing": str(row[col])})
    if problems:
        raise FileNotFoundError(f"Missing files in manifest: {problems[:10]}")

    return manifest.sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="corrected_ab_mask_pair_audit.csv from step 1.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument(
        "--exclude-manual-review",
        action="store_true",
        help="Exclude rows marked MANUAL_REVIEW in the manifest.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    manifest = validate_manifest(manifest, exclude_manual_review=args.exclude_manual_review)

    features_a, _ = extract_reader_features(manifest, "A", out_dir)
    features_b, _ = extract_reader_features(manifest, "B", out_dir)

    common = sorted(set(features_a.columns).intersection(features_b.columns) - {"patient_id", "label"})
    missing_from_a = sorted(set(features_b.columns) - set(features_a.columns))
    missing_from_b = sorted(set(features_a.columns) - set(features_b.columns))

    features_a = features_a[["patient_id", "label"] + common]
    features_b = features_b[["patient_id", "label"] + common]

    path_a = out_dir / "features_radiologist_A_nii.csv"
    path_b = out_dir / "features_radiologist_B_nii.csv"
    features_a.to_csv(path_a, index=False)
    features_b.to_csv(path_b, index=False)

    pairing = features_a[["patient_id", "label"]].merge(
        features_b[["patient_id", "label"]],
        on=["patient_id", "label"],
        how="outer",
        indicator=True,
    )
    pairing.to_csv(out_dir / "features_AB_pairing_check.csv", index=False)
    pd.DataFrame({"missing_from_A": pd.Series(missing_from_a)}).to_csv(
        out_dir / "features_missing_from_A.csv", index=False
    )
    pd.DataFrame({"missing_from_B": pd.Series(missing_from_b)}).to_csv(
        out_dir / "features_missing_from_B.csv", index=False
    )

    icc = compute_icc(features_a, features_b)
    stable = icc[icc["ICC2"] >= 0.75].copy()
    icc_path = out_dir / "icc_true_interobserver_all_features.csv"
    stable_path = out_dir / "stable_features_icc2_ge_075.csv"
    icc.to_csv(icc_path, index=False)
    stable.to_csv(stable_path, index=False)

    stable_names = stable["feature"].astype(str).tolist()
    features_a_stable = features_a[["patient_id", "label"] + stable_names].copy()
    features_a_stable.to_csv(out_dir / "features_radiologist_A_stable_nii.csv", index=False)
    (out_dir / "stable_feature_names_icc2_ge_075.txt").write_text(
        "\n".join(stable_names), encoding="utf-8"
    )

    report = {
        "manifest": str(args.manifest),
        "n_patients": int(len(manifest)),
        "label_counts": {str(k): int(v) for k, v in manifest["label"].value_counts().to_dict().items()},
        "radiomics_settings": RADIOMICS_SETTINGS,
        "image_types": ["Original", "Wavelet"],
        "common_feature_count": int(len(common)),
        "missing_from_A_count": int(len(missing_from_a)),
        "missing_from_B_count": int(len(missing_from_b)),
        "stable_icc2_ge_075_count": int(len(stable)),
        "outputs": {
            "features_A": str(path_a),
            "features_B": str(path_b),
            "icc_all": str(icc_path),
            "stable": str(stable_path),
            "features_A_stable": str(out_dir / "features_radiologist_A_stable_nii.csv"),
        },
    }
    (out_dir / "radiomics_icc_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
