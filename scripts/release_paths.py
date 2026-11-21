"""Read user-local path configuration for locking and interpretation."""
import argparse
import json
from pathlib import Path


def read_paths(shap=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="Local JSON; see paths.example.json")
    args = ap.parse_args()
    options = json.loads(args.config.read_text(encoding="utf-8"))
    common = ["njmu_features", "njmu_manifest", "icc_stable", "icc_full"]
    if not shap:
        common += ["clinical_excel", "ahmu_manifest", "ahmu_features", "shikou_manifest", "shikou_features"]
    working_dir = args.config.resolve().parent
    paths = {key: working_dir / options[key] for key in common}
    scripts = Path(__file__).resolve().parent
    paths["rf_source"] = scripts / "radiomics_rf.py"
    model_run = working_dir / options["validation_out"]
    if shap:
        paths["model_run_dir"] = model_run
        paths["model_dir"] = model_run / "final_models"
        paths["out_dir"] = working_dir / options["shap_out"]
    else:
        paths["clinical_source"] = scripts / "clinical_lr.py"
        paths["out_dir"] = model_run
    return paths
