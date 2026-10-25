#!/usr/bin/env python
"""Extract Anhui external-cohort features without feature selection or fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from radiomics import featureextractor


SETTINGS = {
    "binWidth": 50,
    "resampledPixelSpacing": [0.3, 0.3, 0.3],
    "normalize": False,
    "label": 1,
    "additionalInfo": True,
}
ALLOWED_PREFIXES = ("original_", "wavelet-")


def make_extractor() -> featureextractor.RadiomicsFeatureExtractor:
    extractor = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.enableImageTypeByName("Wavelet")
    extractor.enableAllFeatures()
    return extractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    required = {"patient_id", "original_path", "mask_path", "qc_status", "analysis_eligible"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")

    manifest = manifest.loc[
        manifest["qc_status"].eq("PASS")
        & manifest["analysis_eligible"].astype(str).str.lower().isin({"true", "1"})
    ].copy()
    manifest = manifest.sort_values("patient_id").reset_index(drop=True)
    if manifest.empty:
        raise RuntimeError("No eligible external cases remain after manifest filtering.")

    extractor = make_extractor()
    rows = []
    failures = []
    for index, record in manifest.iterrows():
        patient_id = str(record["patient_id"])
        print(f"[{index + 1:03d}/{len(manifest):03d}] {patient_id}", flush=True)
        try:
            values = extractor.execute(str(record["original_path"]), str(record["mask_path"]))
            clean = {
                str(name): value
                for name, value in values.items()
                if str(name).startswith(ALLOWED_PREFIXES)
            }
            clean["patient_id"] = patient_id
            rows.append(clean)
        except Exception as exc:
            failures.append(
                {
                    "patient_id": patient_id,
                    "original_path": record["original_path"],
                    "mask_path": record["mask_path"],
                    "error": repr(exc),
                }
            )

    pd.DataFrame(failures).to_csv(out_dir / "external_feature_extraction_failures.csv", index=False)
    if failures:
        raise RuntimeError("Feature extraction failed; inspect external_feature_extraction_failures.csv.")

    features = pd.DataFrame(rows)
    feature_columns = sorted(column for column in features.columns if column != "patient_id")
    features = features[["patient_id"] + feature_columns]
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features.to_csv(out_dir / "features_ahmu_external_nii.csv", index=False, encoding="utf-8-sig")
    report = {
        "n": int(len(features)),
        "n_radiomics_features": int(len(feature_columns)),
        "settings": SETTINGS,
        "image_types": ["Original", "Wavelet"],
        "feature_selection_performed": False,
        "model_fitting_performed": False,
    }
    (out_dir / "external_feature_extraction_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
