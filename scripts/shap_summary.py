# -*- coding: utf-8 -*-
"""
Generate a compact Top-15 SHAP beeswarm for the locked NJMU V2 full-data Radiomics RF.

This script:
1. Loads the already locked RF model from the completed external-validation run.
2. Reconstructs the exact Shape + Texture design matrix from the 63-case NJMU cohort.
3. Verifies cohort IDs, labels, selected features, design-feature order, and model-lock inputs.
4. Uses TreeExplainer with tree_path_dependent perturbation.
5. Exports a top-15 beeswarm plot, SHAP values, feature-importance tables, and metadata.

Important:
- This is full-data descriptive model interpretation, NOT OOF SHAP.
- It does not retrain the RF, redo feature selection, recalculate ICC, or change external predictions.
- Positive SHAP values should increase the model output for FD (label=1).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
try:
    import shap
except ImportError as exc:
    raise SystemExit(
        "The 'shap' package is not installed in this Python environment. "
        "Install it with: python -m pip install shap"
    ) from exc



from release_paths import read_paths

CONFIG = {}

SEED = 42
EXPECTED_N = 63
EXPECTED_FD = 37
EXPECTED_OF = 26
EXPECTED_STABLE = 228
EXPECTED_SHAPE_TEXTURE = 186
TOP_N = 15


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import RF source module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def normalize_ids(values: pd.Series, label: str) -> pd.Series:
    result = values.astype(str).str.strip()
    if result.eq("").any() or result.duplicated().any():
        raise ValueError(f"{label} contains blank or duplicated patient IDs.")
    return result


def is_shape(name: str) -> bool:
    x = name.lower()
    return "_shape_" in x or x.startswith("original_shape_")


def is_texture(name: str) -> bool:
    x = name.lower()
    return any(token in x for token in (
        "_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_"
    ))


def short_base_name(name: str) -> str:
    """
    Compact display label only. The original feature names remain unchanged
    in CSV/JSON audit files.
    """
    x = str(name).replace("base__", "")

    # Image/filter labels.
    prefix_map = (
        ("wavelet-HHH_", "HHH "),
        ("wavelet-HHL_", "HHL "),
        ("wavelet-HLH_", "HLH "),
        ("wavelet-HLL_", "HLL "),
        ("wavelet-LHH_", "LHH "),
        ("wavelet-LHL_", "LHL "),
        ("wavelet-LLH_", "LLH "),
        ("wavelet-LLL_", "LLL "),
        ("wavelet-", "W "),
        ("original_", "Orig "),
    )
    for old, new in prefix_map:
        x = x.replace(old, new)

    # Feature-family labels.
    family_map = (
        ("_shape_", " Shape "),
        ("_firstorder_", " FO "),
        ("_glcm_", " GLCM "),
        ("_glrlm_", " GLRLM "),
        ("_glszm_", " GLSZM "),
        ("_gldm_", " GLDM "),
        ("_ngtdm_", " NGTDM "),
    )
    for old, new in family_map:
        x = x.replace(old, new)

    # Common PyRadiomics feature abbreviations.
    feature_map = (
        ("GrayLevelNonUniformityNormalized", "GLNN"),
        ("GrayLevelNonUniformity", "GLN"),
        ("SizeZoneNonUniformityNormalized", "SZNN"),
        ("SizeZoneNonUniformity", "SZN"),
        ("SmallAreaHighGrayLevelEmphasis", "SAHGLE"),
        ("SmallAreaLowGrayLevelEmphasis", "SALGLE"),
        ("LargeAreaHighGrayLevelEmphasis", "LAHGLE"),
        ("LargeAreaLowGrayLevelEmphasis", "LALGLE"),
        ("LongRunHighGrayLevelEmphasis", "LRHGLE"),
        ("ShortRunHighGrayLevelEmphasis", "SRHGLE"),
        ("HighGrayLevelEmphasis", "HGLE"),
        ("LowGrayLevelEmphasis", "LGLE"),
        ("DependenceNonUniformityNormalized", "DNN"),
        ("DependenceNonUniformity", "DN"),
        ("GrayLevelVariance", "GLVar"),
        ("GrayLevelVariance", "GLVar"),
        ("Maximum2DDiameterColumn", "Max2D-Col"),
        ("Maximum2DDiameterRow", "Max2D-Row"),
        ("Maximum2DDiameterSlice", "Max2D-Slice"),
        ("Maximum3DDiameter", "Max3D-Diam"),
        ("Maximum2DDiameter", "Max2D-Diam"),
        ("MinorAxisLength", "MinorAxis"),
        ("MajorAxisLength", "MajorAxis"),
        ("LeastAxisLength", "LeastAxis"),
        ("VoxelVolume", "VoxelVol"),
        ("MeshVolume", "MeshVol"),
        ("SurfaceArea", "SurfArea"),
        ("SurfaceVolumeRatio", "SurfVolRatio"),
        ("Sphericity", "Sphericity"),
        ("Elongation", "Elongation"),
        ("Flatness", "Flatness"),
    )
    for old, new in feature_map:
        x = x.replace(old, new)

    x = x.replace("_", " ")
    x = " ".join(x.split())
    return x.strip()


def short_feature_name(name: str) -> str:
    if name.startswith("interaction__") and "__x__" in name:
        pair = name[len("interaction__"):].split("__x__", 1)
        label = short_base_name(pair[0]) + " × " + short_base_name(pair[1])
    else:
        label = short_base_name(name)

    # Keep labels concise without altering the actual feature names in the audit.
    if len(label) > 43:
        label = label[:40].rstrip() + "…"
    return label


def unique_plot_labels(names: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    output = []
    for name in names:
        label = short_feature_name(name)
        counts[label] = counts.get(label, 0) + 1
        if counts[label] > 1:
            label = f"{label} [{counts[label]}]"
        output.append(label)
    return output


def check_required_paths() -> None:
    required = [
        CONFIG["njmu_features"],
        CONFIG["njmu_manifest"],
        CONFIG["icc_stable"],
        CONFIG["icc_full"],
        CONFIG["rf_source"],
        CONFIG["model_run_dir"] / "run_status.json",
        CONFIG["model_dir"] / "final_radiomics_RF.joblib",
        CONFIG["model_dir"] / "selected_base_features.csv",
        CONFIG["model_dir"] / "design_feature_order.csv",
        CONFIG["model_dir"] / "model_lock_report.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input(s) are missing. First complete the existing "
            "08_lock_njmu_models_and_predict_external.py run, then rerun this script:\n"
            + "\n".join(missing)
        )

    status = json.loads((CONFIG["model_run_dir"] / "run_status.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise RuntimeError(
            "The model-lock/external-validation run is not marked complete. "
            f"Current status: {status.get('status')!r}"
        )

    if CONFIG["out_dir"].exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite:\n{CONFIG['out_dir']}\n"
            "Rename/archive it before an intentional rerun."
        )


def extract_class_shap(raw_values, class_index: int, n_samples: int, n_features: int) -> np.ndarray:
    if isinstance(raw_values, list):
        if class_index >= len(raw_values):
            raise ValueError("SHAP output does not contain the FD class.")
        values = np.asarray(raw_values[class_index], dtype=float)
    else:
        values = np.asarray(raw_values, dtype=float)
        if values.ndim == 3:
            # Newer SHAP versions: samples x features x classes.
            values = values[:, :, class_index]
    if values.shape != (n_samples, n_features):
        raise ValueError(
            f"Unexpected SHAP array shape {values.shape}; "
            f"expected {(n_samples, n_features)}."
        )
    return values


def extract_expected_value(raw_expected, class_index: int) -> float:
    values = np.asarray(raw_expected, dtype=float)
    if values.ndim == 0:
        return float(values)
    values = values.ravel()
    if class_index >= len(values):
        raise ValueError("SHAP expected_value does not contain the FD class.")
    return float(values[class_index])


def main() -> None:
    check_required_paths()

    # Read and validate the frozen NJMU cohort.
    manifest = pd.read_csv(CONFIG["njmu_manifest"], dtype={"patient_id": str})
    manifest["patient_id"] = normalize_ids(manifest["patient_id"], "NJMU manifest")
    manifest["label"] = pd.to_numeric(manifest["label"], errors="raise").astype(int)

    counts = manifest["label"].value_counts().to_dict()
    if len(manifest) != EXPECTED_N or counts != {1: EXPECTED_FD, 0: EXPECTED_OF}:
        raise ValueError(
            f"NJMU cohort mismatch: n={len(manifest)}, label counts={counts}; "
            f"expected n={EXPECTED_N}, FD={EXPECTED_FD}, OF={EXPECTED_OF}."
        )

    features = pd.read_csv(CONFIG["njmu_features"], dtype={"patient_id": str})
    features["patient_id"] = normalize_ids(features["patient_id"], "NJMU feature matrix")
    if len(features) != EXPECTED_N or set(features["patient_id"]) != set(manifest["patient_id"]):
        raise ValueError("Feature-matrix patient IDs do not exactly match the frozen manifest.")

    nj = manifest[["patient_id", "label"]].merge(
        features, on=["patient_id", "label"], how="left", validate="one_to_one"
    )

    full_icc = pd.read_csv(CONFIG["icc_full"])
    stable = pd.read_csv(CONFIG["icc_stable"])
    if len(full_icc) != 851 or len(stable) != EXPECTED_STABLE:
        raise ValueError(
            f"ICC schema mismatch: full={len(full_icc)}, stable={len(stable)}; "
            "expected 851 and 228."
        )
    if set(stable["feature"].astype(str)) != set(
        full_icc.loc[full_icc["ICC2"] >= 0.75, "feature"].astype(str)
    ):
        raise ValueError("Frozen ICC feature set differs from the full ICC table.")

    stable_features = stable["feature"].astype(str).tolist()
    candidates = [f for f in stable_features if is_shape(f) or is_texture(f)]
    if len(candidates) != EXPECTED_SHAPE_TEXTURE:
        raise ValueError(
            f"Shape + Texture candidate count is {len(candidates)}, expected "
            f"{EXPECTED_SHAPE_TEXTURE}."
        )

    # Verify that the model-lock run was built from the same inputs.
    lock_report = json.loads(
        (CONFIG["model_dir"] / "model_lock_report.json").read_text(encoding="utf-8")
    )
    if lock_report.get("development_cohort_n") != EXPECTED_N:
        raise ValueError("Model-lock report does not describe the 63-case NJMU cohort.")
    if lock_report.get("FD") != EXPECTED_FD or lock_report.get("OF") != EXPECTED_OF:
        raise ValueError("Model-lock report class counts do not match the current cohort.")
    if lock_report.get("radiomics_candidate_features") != EXPECTED_SHAPE_TEXTURE:
        raise ValueError("Model-lock report does not describe the 186 Shape + Texture candidates.")

    # Confirm that the locked model was created from these exact input files.
    locked_hashes = lock_report.get("input_sha256", {})
    for key in ("njmu_features", "njmu_manifest", "icc_stable", "icc_full", "rf_source"):
        current_hash = sha256(CONFIG[key])
        if locked_hashes.get(key) != current_hash:
            raise ValueError(
                f"Input hash mismatch for {key}. The current file differs from the "
                "file used to lock the RF model; refusing to explain a mismatched model."
            )

    selected_table = pd.read_csv(CONFIG["model_dir"] / "selected_base_features.csv")
    if "base_feature" not in selected_table.columns:
        raise ValueError("selected_base_features.csv has no 'base_feature' column.")
    selected = selected_table["base_feature"].astype(str).tolist()
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Selected base-feature list is empty or contains duplicates.")
    if not set(selected).issubset(set(candidates)):
        raise ValueError("The locked selected features are not a subset of the 186 Shape + Texture candidates.")
    if lock_report.get("selected_base_features") != selected:
        raise ValueError("Selected-feature CSV differs from the model-lock report.")

    design_table = pd.read_csv(CONFIG["model_dir"] / "design_feature_order.csv")
    if "design_feature" not in design_table.columns:
        raise ValueError("design_feature_order.csv has no 'design_feature' column.")
    design_order = design_table["design_feature"].astype(str).tolist()
    if lock_report.get("n_design_features") != len(design_order):
        raise ValueError("Design-feature count differs from the model-lock report.")

    # Reconstruct the exact model input matrix using the original RF source function.
    rfmod = load_module("njmu_rf_source_for_shap", CONFIG["rf_source"])
    X_design = rfmod.build_design_matrix(nj, selected)
    if X_design.columns.astype(str).tolist() != design_order:
        raise ValueError(
            "Reconstructed design-feature order differs from the saved locked model order. "
            "No SHAP result was generated."
        )
    if X_design.shape[1] != len(design_order):
        raise ValueError("Design-matrix column count mismatch.")

    # Load the already locked final RF; do not refit or retune.
    rf_pipeline = joblib.load(CONFIG["model_dir"] / "final_radiomics_RF.joblib")
    if not hasattr(rf_pipeline, "named_steps"):
        raise TypeError("The saved radiomics model is not the expected imblearn/sklearn Pipeline.")
    if "imputer" not in rf_pipeline.named_steps or "model" not in rf_pipeline.named_steps:
        raise ValueError(
            f"Unexpected RF pipeline steps: {list(rf_pipeline.named_steps.keys())}"
        )

    imputer = rf_pipeline.named_steps["imputer"]
    rf_estimator = rf_pipeline.named_steps["model"]
    classes = np.asarray(rf_estimator.classes_)
    class_matches = np.flatnonzero(classes == 1)
    if len(class_matches) != 1:
        raise ValueError(f"Cannot identify FD label=1 in model classes: {classes.tolist()}")
    fd_class_index = int(class_matches[0])

    X_model = np.asarray(imputer.transform(X_design), dtype=float)
    if not np.isfinite(X_model).all():
        raise ValueError("Imputed RF model-input matrix still contains non-finite values.")
    feature_names = design_order
    n_samples, n_features = X_model.shape

    # TreeSHAP is exact for the fitted tree ensemble under the selected perturbation
    # convention; no background sampling or model refitting is performed here.
    explainer = shap.TreeExplainer(
        rf_estimator,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    raw_shap = explainer.shap_values(X_model, check_additivity=False)
    shap_values = extract_class_shap(
        raw_shap, fd_class_index, n_samples, n_features
    )
    base_value = extract_expected_value(explainer.expected_value, fd_class_index)

    # Check that SHAP values reconstruct the RF's FD-class output.
    predicted_fd = rf_estimator.predict_proba(X_model)[:, fd_class_index]
    reconstructed_fd = base_value + shap_values.sum(axis=1)
    abs_error = np.abs(reconstructed_fd - predicted_fd)
    max_additivity_error = float(abs_error.max())
    mean_additivity_error = float(abs_error.mean())
    if max_additivity_error > 1e-3:
        raise RuntimeError(
            "SHAP additivity check failed for the FD class: "
            f"max absolute error={max_additivity_error:.6g}. "
            "The plot was not accepted."
        )

    # Rank all model-input terms, then plot exactly the top 20.
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    importance = pd.DataFrame({
        "design_feature": feature_names,
        "plot_label": unique_plot_labels(feature_names),
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_signed,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    top = importance.head(min(TOP_N, len(importance))).copy()
    top_names = top["design_feature"].tolist()
    top_indices = [feature_names.index(name) for name in top_names]
    top_labels = top["plot_label"].tolist()

    # Create a new output directory only after all input/model checks pass.
    CONFIG["out_dir"].mkdir(parents=True, exist_ok=False)

    out = CONFIG["out_dir"]
    shap_matrix = pd.DataFrame(
        shap_values,
        columns=[f"SHAP__{name}" for name in feature_names],
    )
    shap_matrix.insert(0, "label", nj["label"].astype(int).to_numpy())
    shap_matrix.insert(0, "patient_id", nj["patient_id"].astype(str).to_numpy())
    shap_matrix.to_csv(out / "shap_values_all_63_cases.csv", index=False, encoding="utf-8-sig")

    importance.to_csv(out / "shap_feature_importance_all_terms.csv", index=False, encoding="utf-8-sig")
    top.to_csv(out / "shap_feature_importance_top15.csv", index=False, encoding="utf-8-sig")

    # Save the exact feature values used in the top-15 beeswarm for reproducibility.
    top_feature_values = pd.DataFrame(
        X_model[:, top_indices],
        columns=top_labels,
    )
    top_feature_values.insert(0, "label", nj["label"].astype(int).to_numpy())
    top_feature_values.insert(0, "patient_id", nj["patient_id"].astype(str).to_numpy())
    top_feature_values.to_csv(
        out / "shap_top15_feature_values_all_63_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    # SHAP summary_plot creates the figure; plot_size controls its actual canvas.
    shap.summary_plot(
        shap_values[:, top_indices],
        features=X_model[:, top_indices],
        feature_names=top_labels,
        max_display=len(top_indices),
        plot_type="dot",
        show=False,
        plot_size=(11.0, 6.6),
        color_bar=True,
    )
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel("SHAP value (impact on predicted FD probability)", fontsize=9)
    ax.set_title("")
    ax.tick_params(axis="y", labelsize=8, pad=5)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()

    fig.savefig(out / "SHAP_beeswarm_top15_RF.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "SHAP_beeswarm_top15_RF.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out / "SHAP_beeswarm_top15_RF.tiff", dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"}, facecolor="white")
    plt.close(fig)

    metadata = {
        "status": "complete",
        "purpose": "Descriptive explanation of the final full-data Radiomics RF model; not an OOF or generalization-performance estimate.",
        "cohort": {"n": EXPECTED_N, "FD_label_1": EXPECTED_FD, "OF_label_0": EXPECTED_OF},
        "model": "Locked NJMU V2 Radiomics Random Forest",
        "candidate_feature_classes": "Shape + Texture",
        "candidate_feature_count": EXPECTED_SHAPE_TEXTURE,
        "selected_base_feature_count": len(selected),
        "design_feature_count": n_features,
        "design_features_include": "Selected base radiomic features and their pairwise product interaction terms",
        "explainer": "SHAP TreeExplainer",
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw (RandomForestClassifier class probability)",
        "explained_class": "FD (label=1)",
        "base_value_FD": base_value,
        "additivity_max_absolute_error": max_additivity_error,
        "additivity_mean_absolute_error": mean_additivity_error,
        "top_n": len(top_indices),
        "plot_label_abbreviation_note": "Display labels are abbreviated for readability; original feature names are preserved in the importance CSV and metadata.",
        "top_features": top_names,
        "shap_version": shap.__version__,
        "sklearn_version": sklearn.__version__,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_sha256": {
            key: sha256(path)
            for key, path in CONFIG.items()
            if key in {"njmu_features", "njmu_manifest", "icc_stable", "icc_full", "rf_source"}
        },
        "model_sha256": sha256(CONFIG["model_dir"] / "final_radiomics_RF.joblib"),
        "interpretation_note": (
            "Positive SHAP values increase the model output for FD; negative SHAP values decrease it. "
            "Feature importance is calculated over the model's actual design terms, including pairwise interactions."
        ),
    }
    (out / "shap_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "run_status.json").write_text(
        json.dumps({
            "status": "complete",
            "completed": datetime.now().astimezone().isoformat(timespec="seconds"),
        }, indent=2),
        encoding="utf-8",
    )

    print("FINAL RF SHAP COMPLETE")
    print(f"Output directory: {out}")
    print(f"Model input terms: {n_features}")
    print(f"Top-{len(top_indices)} SHAP figure: {out / 'SHAP_beeswarm_top15_RF.png'}")
    print(f"Additivity max absolute error: {max_additivity_error:.8g}")
    print("Interpretation: positive SHAP values increase predicted FD probability.")


if __name__ == "__main__":
    CONFIG.update(read_paths(shap=True))
    main()
