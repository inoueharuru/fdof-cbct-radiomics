# -*- coding: utf-8 -*-
"""
NJMU V2 final model lock + two-center external validation.
Run from the Windows research environment after checking the CONFIG paths.
This script DOES NOT rerun OOF, feature ablation, ICC, or radiomics extraction.
"""
from __future__ import annotations
import hashlib, importlib.util, json, platform, shutil, sys, traceback
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    accuracy_score, confusion_matrix, log_loss
)


from release_paths import read_paths

CONFIG = {}

SEED = 42
CLINICAL_FEATURES = ["age", "sex", "side", "site"]
CATEGORICAL = ["sex", "side", "site"]
FUSION_WEIGHT_RF = 0.50
THRESHOLD = 0.50
BOOTSTRAP_N = 5000

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import source module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def check_paths():
    missing = [f"{k}: {v}" for k, v in CONFIG.items()
               if k != "out_dir" and not v.is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    if CONFIG["out_dir"].exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite:\n{CONFIG['out_dir']}\n"
            "Rename/archive it first if this is an intentional rerun."
        )

def normalize_ids(s, name):
    x = s.astype(str).str.strip()
    if x.eq("").any() or x.duplicated().any():
        raise ValueError(f"{name}: blank or duplicate IDs")
    return x

def is_shape(name):
    x = name.lower()
    return "_shape_" in x or x.startswith("original_shape_")

def is_texture(name):
    x = name.lower()
    return any(t in x for t in ("_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_"))

def metric_bundle(y, p, name):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs = []
    for _ in range(BOOTSTRAP_N):
        ix = np.r_[rng.choice(pos, len(pos), replace=True),
                   rng.choice(neg, len(neg), replace=True)]
        aucs.append(roc_auc_score(y[ix], p[ix]))
    return {
        "cohort": name, "n": int(len(y)), "FD": int(y.sum()), "OF": int((1-y).sum()),
        "auc": float(roc_auc_score(y, p)),
        "auc_95ci_percentile_bootstrap": [float(np.quantile(aucs, .025)), float(np.quantile(aucs, .975))],
        "average_precision_FD": float(average_precision_score(y, p)),
        "average_precision_OF": float(average_precision_score(1-y, 1-p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0,1])),
        "threshold": THRESHOLD, "accuracy": float(accuracy_score(y, pred)),
        "sensitivity_FD": float(tp/(tp+fn)) if tp+fn else None,
        "specificity_OF": float(tn/(tn+fp)) if tn+fp else None,
        "confusion_matrix": {"TN_OF": int(tn), "FP_OF_as_FD": int(fp),
                             "FN_FD_as_OF": int(fn), "TP_FD": int(tp)}
    }

def main():
    check_paths()
    out = CONFIG["out_dir"]
    out.mkdir(parents=True)
    (out / "run_status.json").write_text(json.dumps(
        {"status":"running", "started":datetime.now().astimezone().isoformat()},
        indent=2), encoding="utf-8")
    try:
        rfmod = load_module("njmu_rf_source", CONFIG["rf_source"])
        clmod = load_module("njmu_clinical_source", CONFIG["clinical_source"])

        # ---- Load and lock the 63-case NJMU development cohort ----
        manifest = pd.read_csv(CONFIG["njmu_manifest"], dtype={"patient_id":str})
        manifest["patient_id"] = normalize_ids(manifest["patient_id"], "NJMU manifest")
        manifest["label"] = pd.to_numeric(manifest["label"], errors="raise").astype(int)
        if len(manifest) != 63 or manifest["label"].value_counts().to_dict() != {1:37, 0:26}:
            raise ValueError(f"NJMU manifest cohort mismatch: {len(manifest)}, {manifest.label.value_counts().to_dict()}")
        if "qc_status" in manifest and not manifest.qc_status.eq("PASS").all():
            raise ValueError("NJMU manifest contains non-PASS cases.")

        nj = pd.read_csv(CONFIG["njmu_features"], dtype={"patient_id":str})
        nj["patient_id"] = normalize_ids(nj["patient_id"], "NJMU feature matrix")
        if len(nj) != 63 or set(nj.patient_id) != set(manifest.patient_id):
            raise ValueError("NJMU feature matrix IDs do not exactly match frozen 63-case manifest.")
        nj = manifest[["patient_id","label"]].merge(nj, on=["patient_id","label"], how="left", validate="one_to_one")
        full_icc = pd.read_csv(CONFIG["icc_full"])
        stable = pd.read_csv(CONFIG["icc_stable"])
        if len(full_icc) != 851 or len(stable) != 228:
            raise ValueError("Frozen ICC tables do not have expected 851/228 rows.")
        if set(stable.feature) != set(full_icc.loc[full_icc.ICC2 >= .75, "feature"]):
            raise ValueError("Frozen ICC stable set differs from full ICC table.")
        stable_features = stable.feature.astype(str).tolist()
        missing = sorted(set(stable_features) - set(nj.columns))
        if missing: raise ValueError(f"NJMU matrix missing frozen features: {missing[:10]}")
        njmu_radiomics_cols = [c for c in nj.columns if c.startswith(("original_","wavelet-"))]
        if len(njmu_radiomics_cols) != 851:
            raise ValueError("NJMU matrix does not contain exactly 851 radiomics features.")

        # Final radiomics signature: Shape + Texture only, using existing V2 selector.
        candidates = [f for f in stable_features if is_shape(f) or is_texture(f)]
        if len(candidates) != 186:
            raise ValueError(f"Shape+Texture candidate count expected 186, found {len(candidates)}")
        y = nj.label.to_numpy(dtype=int)
        selected, selection_info, selection_table = rfmod.select_features_for_training(
            nj, y, candidates
        )
        X_rf = rfmod.build_design_matrix(nj, selected)
        rf_pipe, rf_grid = rfmod.make_model_grid("RandomForest")
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        rf_search = GridSearchCV(rf_pipe, rf_grid, scoring="roc_auc", cv=inner,
                                 n_jobs=1, refit=True, error_score="raise")
        rf_search.fit(X_rf, y)
        rf_model = rf_search.best_estimator_

        # ---- Clinical LR: same predictors and preprocessing as clinical OOF ----
        book = pd.read_excel(CONFIG["clinical_excel"])
        book.columns = [str(c).strip() for c in book.columns]
        required = {"ct_name","label",*CLINICAL_FEATURES}
        if required - set(book.columns):
            raise ValueError(f"Clinical Excel missing: {sorted(required-set(book.columns))}")
        book["ct_name"] = book["ct_name"].astype(str).str.strip()
        if book.ct_name.duplicated().any():
            raise ValueError("Clinical Excel has duplicate ct_name values.")
        nj_clin = book[book.ct_name.isin(set(manifest.patient_id))].copy()
        if len(nj_clin) != 63:
            raise ValueError(f"Clinical Excel matched {len(nj_clin)}/63 NJMU IDs.")
        nj_clin = manifest[["patient_id","label"]].merge(
            nj_clin.rename(columns={"ct_name":"patient_id"}), on=["patient_id","label"],
            how="left", validate="one_to_one")
        if nj_clin[CLINICAL_FEATURES].isna().all(axis=1).any():
            raise ValueError("NJMU clinical predictors entirely missing for at least one case.")
        for c in CLINICAL_FEATURES:
            nj_clin[c] = pd.to_numeric(nj_clin[c], errors="coerce")
        X_clin = nj_clin[CLINICAL_FEATURES].copy()
        X_clin[CATEGORICAL] = X_clin[CATEGORICAL].astype("string")
        clinical_search = GridSearchCV(
            clmod.build_pipeline(), {"model__C": clmod.C_GRID},
            scoring="roc_auc",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
            n_jobs=1, refit=True, error_score="raise")
        clinical_search.fit(X_clin, y)
        clinical_model = clinical_search.best_estimator_

        # ---- Save locked artifacts and audit ----
        model_dir = out / "final_models"; model_dir.mkdir()
        joblib.dump(rf_model, model_dir / "final_radiomics_RF.joblib")
        joblib.dump(clinical_model, model_dir / "final_clinical_LR.joblib")
        selection_table.to_csv(model_dir / "full_data_feature_selection.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame({"base_feature":selected}).to_csv(model_dir / "selected_base_features.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame({"design_feature":X_rf.columns.astype(str)}).to_csv(model_dir / "design_feature_order.csv", index=False, encoding="utf-8-sig")
        report = {
            "development_cohort_n":63, "FD":37, "OF":26,
            "radiomics_candidate_features":len(candidates), "selected_base_features":selected,
            "n_design_features":int(X_rf.shape[1]), "radiomics_best_params":rf_search.best_params_,
            "radiomics_inner_cv_auc_for_tuning_only":float(rf_search.best_score_),
            "clinical_predictors":CLINICAL_FEATURES, "clinical_best_C":float(clinical_search.best_params_["model__C"]),
            "clinical_inner_cv_auc_for_tuning_only":float(clinical_search.best_score_),
            "fusion_weights":{"radiomics_RF":0.5,"clinical_LR":0.5},
            "decision_threshold":THRESHOLD,
            "note":"Inner-CV scores are tuning scores, not unbiased performance estimates. Internal performance remains the previously saved OOF results.",
            "input_sha256":{k:sha256(v) for k,v in CONFIG.items() if k!="out_dir"},
            "rf_source_sha256":sha256(CONFIG["rf_source"]),
            "clinical_source_sha256":sha256(CONFIG["clinical_source"]),
            "locked_at":datetime.now().astimezone().isoformat()
        }
        (model_dir/"model_lock_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

        # ---- External prediction; no external refitting or threshold tuning ----
        external_outputs = []
        for cohort, key in [("external_cohort1","ahmu"),("external_cohort2","shikou")]:
            m = pd.read_csv(CONFIG[f"{key}_manifest"], dtype={"patient_id":str,"ct_name":str})
            f = pd.read_csv(CONFIG[f"{key}_features"], dtype={"patient_id":str})
            m["patient_id"] = normalize_ids(m.patient_id, f"{key} manifest")
            f["patient_id"] = normalize_ids(f.patient_id, f"{key} features")
            if len(m) != (39 if key=="ahmu" else 54) or len(f) != len(m):
                raise ValueError(f"{key}: manifest/features row count mismatch.")
            if set(m.patient_id) != set(f.patient_id):
                raise ValueError(f"{key}: manifest/features patient IDs differ.")
            if f.patient_id.duplicated().any(): raise ValueError(f"{key}: duplicate feature IDs.")
            f = m[["patient_id","label"]].merge(f, on=["patient_id","label"], how="left", validate="one_to_one")
            external_cols = [c for c in f.columns if c not in {"patient_id","label"}]
            if len(external_cols) != 851:
                raise ValueError(f"{key}: expected 851 radiomics columns, found {len(external_cols)}")
            if set(external_cols) != set(njmu_radiomics_cols):
                missing_from_external = sorted(set(njmu_radiomics_cols) - set(external_cols))
                extra_in_external = sorted(set(external_cols) - set(njmu_radiomics_cols))
                raise ValueError(
                    f"{key}: 851-feature schema differs from NJMU. "
                    f"Missing={missing_from_external[:8]}, extra={extra_in_external[:8]}"
                )
            absent = sorted(set(stable_features) - set(f.columns))
            if absent: raise ValueError(f"{key}: missing stable feature columns {absent[:10]}")
            Xext_base = f.reindex(columns=["patient_id","label"]+stable_features)
            Xext_rf = rfmod.build_design_matrix(Xext_base, selected)
            p_rf = rf_model.predict_proba(Xext_rf)[:,1]

            # Merge clinical variables by ct_name, never by row order.
            ext_clin = m[["patient_id","ct_name","label"]].merge(
                book[["ct_name","label",*CLINICAL_FEATURES]], on=["ct_name","label"],
                how="left", validate="one_to_one")
            if len(ext_clin)!=len(m) or ext_clin[CLINICAL_FEATURES].isna().all(axis=1).any():
                missing_ids = ext_clin.loc[ext_clin[CLINICAL_FEATURES].isna().all(axis=1),"patient_id"].tolist()
                raise ValueError(f"{key}: clinical match missing for IDs {missing_ids}")
            for c in CLINICAL_FEATURES:
                ext_clin[c] = pd.to_numeric(ext_clin[c], errors="coerce")
            Xext_clin = ext_clin[CLINICAL_FEATURES].copy()
            Xext_clin[CATEGORICAL] = Xext_clin[CATEGORICAL].astype("string")
            p_clin = clinical_model.predict_proba(Xext_clin)[:,1]
            p_fusion = FUSION_WEIGHT_RF*p_rf + (1-FUSION_WEIGHT_RF)*p_clin

            pred = pd.DataFrame({
                "patient_id":m.patient_id, "ct_name":m.ct_name, "y_true":m.label.astype(int),
                "p_radiomics_RF_FD":p_rf, "p_clinical_LR_FD":p_clin,
                "p_fusion_50_50_FD":p_fusion,
                "pred_radiomics_at_0_5":(p_rf>=THRESHOLD).astype(int),
                "pred_clinical_at_0_5":(p_clin>=THRESHOLD).astype(int),
                "pred_fusion_at_0_5":(p_fusion>=THRESHOLD).astype(int)
            })
            cdir = out/cohort; cdir.mkdir()
            pred.to_csv(cdir/"predictions.csv",index=False,encoding="utf-8-sig")
            metrics = {model:metric_bundle(pred.y_true.to_numpy(),pred[col].to_numpy(),cohort)
                       for model,col in [("radiomics_RF","p_radiomics_RF_FD"),
                                         ("clinical_LR","p_clinical_LR_FD"),
                                         ("fusion_50_50","p_fusion_50_50_FD")]}
            (cdir/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
            external_outputs.append({"cohort":cohort,"n":len(pred),"metrics":metrics})
        (out/"external_validation_summary.json").write_text(json.dumps(external_outputs,ensure_ascii=False,indent=2),encoding="utf-8")
        shutil.copy2(Path(__file__), out/Path(__file__).name)
        (out/"run_status.json").write_text(json.dumps(
            {"status":"complete","completed":datetime.now().astimezone().isoformat()},
            indent=2),encoding="utf-8")
        print("MODEL LOCK + EXTERNAL VALIDATION COMPLETE")
        print(f"Output: {out}")
        print(json.dumps(external_outputs,ensure_ascii=False,indent=2))
    except Exception as e:
        (out/"run_status.json").write_text(json.dumps(
            {"status":"failed","error":repr(e),"failed":datetime.now().astimezone().isoformat()},
            indent=2),encoding="utf-8")
        (out/"error_traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise

if __name__ == "__main__":
    CONFIG.update(read_paths(shap=False))
    main()
