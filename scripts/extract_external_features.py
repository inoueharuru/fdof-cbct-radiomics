# -*- coding: utf-8 -*-
"""Extract the frozen NJMU 851-feature schema for AHMU and Shikou. No model fitting."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from radiomics import featureextractor

SETTINGS = {"binWidth": 50, "resampledPixelSpacing": [0.3, 0.3, 0.3],
            "normalize": False, "label": 1, "additionalInfo": True}
PREFIXES = ("original_", "wavelet-")

def make_extractor():
    ex = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    ex.disableAllImageTypes()
    ex.enableImageTypeByName("Original")
    ex.enableImageTypeByName("Wavelet")
    ex.enableAllFeatures()
    return ex

def scalar(v):
    if isinstance(v, np.ndarray):
        return v.item() if v.size == 1 else np.nan
    if isinstance(v, np.generic):
        return v.item()
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, default=Path("private_inputs"))
    ap.add_argument("--external-dir", type=Path, default=Path("private_inputs/external"))
    ap.add_argument("--icc-full", type=Path, default=None)
    args = ap.parse_args()
    icc_path = args.icc_full or (args.base_dir / "icc_frozen" / "icc_true_interobserver_all_features.csv")
    if not icc_path.is_file():
        raise FileNotFoundError(f"Frozen ICC feature list not found: {icc_path}")
    icc = pd.read_csv(icc_path)
    if "feature" not in icc or icc["feature"].duplicated().any():
        raise ValueError("Frozen ICC table must contain unique 'feature' names.")
    feature_cols = icc["feature"].astype(str).tolist()
    expected = set(feature_cols)
    if len(feature_cols) != 851:
        raise ValueError(f"Expected 851 frozen features, found {len(feature_cols)}.")
    extractor = make_extractor()
    reports = {}
    for center in ("ahmu", "shikou"):
        cdir = args.external_dir / center
        mpath = cdir / f"{center}_external_manifest.csv"
        if not mpath.is_file():
            raise FileNotFoundError(f"Manifest not found: {mpath}")
        m = pd.read_csv(mpath, dtype={"patient_id": str})
        required = {"patient_id", "label", "original_path", "mask_path", "qc_status", "analysis_eligible"}
        if required - set(m):
            raise ValueError(f"{center} manifest missing {sorted(required-set(m))}")
        m = m[m.qc_status.eq("PASS") & m.analysis_eligible.astype(str).str.lower().isin({"true","1"})]
        m = m.sort_values("patient_id").reset_index(drop=True)
        if m.empty or m.patient_id.duplicated().any() or not m.label.isin([0,1]).all():
            raise ValueError(f"{center}: empty/duplicate IDs/invalid labels in eligible manifest.")
        rows, failures = [], []
        for i, rec in m.iterrows():
            pid = str(rec.patient_id)
            print(f"[{center}] {i+1:03d}/{len(m):03d} {pid}", flush=True)
            try:
                result = extractor.execute(str(rec.original_path), str(rec.mask_path))
                feats = {str(k): scalar(v) for k,v in result.items() if str(k).startswith(PREFIXES)}
                got = set(feats)
                if got != expected:
                    raise ValueError(f"Schema mismatch: missing={len(expected-got)}, extra={len(got-expected)}")
                vals = np.asarray([feats[k] for k in feature_cols], dtype=np.float64)
                if not np.isfinite(vals).all():
                    raise ValueError("NaN/Inf in extracted features.")
                rows.append({"patient_id":pid, "label":int(rec.label), **{k:float(feats[k]) for k in feature_cols}})
            except Exception as e:
                failures.append({"patient_id":pid, "error":repr(e),
                                 "original_path":rec.original_path, "mask_path":rec.mask_path})
        if failures:
            pd.DataFrame(failures).to_csv(cdir/"external_feature_extraction_failures.csv",index=False,encoding="utf-8-sig")
            raise RuntimeError(f"{center}: {len(failures)} feature extraction failure(s); inspect failure CSV.")
        out = pd.DataFrame(rows)[["patient_id","label"]+feature_cols]
        outpath = cdir/f"features_{center}_external_nii.csv"
        out.to_csv(outpath,index=False,encoding="utf-8-sig")
        report = {"center":center,"n":len(out),"FD":int(out.label.sum()),"OF":int((out.label==0).sum()),
                  "n_radiomics_features":len(feature_cols),"feature_schema_matches_frozen_NJMU_851":True,
                  "settings":SETTINGS,"image_types":["Original","Wavelet"],
                  "feature_selection_performed":False,"model_fitting_performed":False,
                  "icc_recomputed":False,"output":str(outpath)}
        (cdir/f"{center}_feature_extraction_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        reports[center]=report
        print(json.dumps(report,ensure_ascii=False,indent=2))
    args.external_dir.mkdir(parents=True,exist_ok=True)
    (args.external_dir/"external_feature_extraction_summary.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Both centers completed.")

if __name__=="__main__":
    main()
