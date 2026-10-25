# Private inputs and workflow

This is a guide to the archived entry points, not an instruction to rerun the
study now. Never execute training scripts merely to browse their code. Obtain
authorized private inputs before reproduction. All commands below run from the
repository root and are examples of entry points, not evidence that they were
executed during packaging.

## Private tree

```text
private_workspace/
  images/FD/<id>/<id>original.nii.gz
  images/FD/<id>/<id>mask.nii.gz
  images/FD/<id>/<id>.nii.gz
  images/OF/<id>/...
  images/valid/<id>/...
  clinical/ct.xlsx
  data/clinical_only/oof_clinical.csv
  corrected_radiomics_v2/
    windows_results_20260729/
      features_radiologist_A_nii.csv
      features_radiologist_B_nii.csv
      corrected_ab_mask_pair_audit.csv
    strict_nested_cv_20260729/
      oof_SVM.csv
      oof_LR-L1.csv
      oof_RandomForest.csv
      final_full_data_signature/
        final_svm_pipeline.joblib
        full_data_base_features.csv
        full_data_design_features.csv
        final_full_data_signature_matrix.csv
    strict_dl_n60_valid_20260729/
      oof_strict_ResNet18_frozen.csv
      oof_strict_SimpleCNN.csv
```

The image named `<id>.nii.gz` in the paired-observer development workflow must
be observer B's mask, NOT the original CBCT. Verify file content and geometry;
do not infer it from its suffix alone. Original CBCT is `<id>original.nii.gz`.
The extraction outputs must contain `patient_id`, `label`, and numeric radiomics
columns only (no diagnostics, index, image path, or clinical data columns).

The code preserves pseudonym cohort checks (including restored-case checks and
three excluded IDs) from the historical study. It is not a generic-cohort package.
For exact reproduction use the original development cohort and spreadsheet row
order; do not replace case IDs or alter cohort membership during verification.

## Run order

1. Geometry QC and human review: `code/01_extraction_icc/01_build_manifest_resample_qc.py`.
2. Observer A/B extraction and full-data ICC summary: `code/01_extraction_icc/02_extract_features_icc.py`.
3. Outer-CV radiomics and separate full-data model: `code/02_radiomics_nested_cv/run_strict_nested_radiomics_v2.py`.
4. Comparators: clinical runner and the DL script. The latter will train both architectures when run.
5. Main pooled OOF figure/statistics and paired DeLong helper.
6. Ablation; then its manuscript plot. SHAP on the original full-data model/inputs.
7. External locked inference using the approved original final cohort manifest.
8. Routine-report descriptive analysis using the original SVM OOF threshold.

Example extraction commands (after manually reviewing QC):

```bash
python code/01_extraction_icc/01_build_manifest_resample_qc.py --work-root private_workspace/images --out-dir private_workspace/corrected_radiomics_v2/windows_results_20260729
python code/01_extraction_icc/02_extract_features_icc.py --manifest private_workspace/corrected_radiomics_v2/windows_results_20260729/corrected_ab_mask_pair_audit.csv --out-dir private_workspace/corrected_radiomics_v2/windows_results_20260729
```

The wrapper does not replace manual inspection. Review source images, overlays,
and resampled masks before extraction; automatic QC is not a diagnostic decision.

The clinical table needs `ct_name`, `label`, `age`, `sex`, `side`, `site`. The
report comparison also needs `report_class` (0 OF; 1 FD; 2 both diagnoses; 3 other).
Use the original study coding and development-only rows. The DL comparator also
reads `ct_name` and `label` from this private spreadsheet.

```bash
python code/03_clinical_model/clinical_only_runner.py --clinical_xlsx private_workspace/clinical/ct.xlsx --output_dir private_workspace/data/clinical_only --n_splits 10 --repeat_seeds 42
```

Radiomics OOF columns include `patient_id,y_true,p_rad`; clinical columns include
`patient_id,label,p_clinical`; DL columns include `patient_id,y_true,p_ResNet18_frozen`
or `p_SimpleCNN`. The Figure 3 script expects both DL outputs and validates the
common sample count as 60. None of these patient-level files is distributed here.

External prediction requires `--features`, `--manifest`, `--out-dir`, and an
explicit `--assets-dir` containing the ORIGINAL locked estimator and matching
schemas. The final eligible 34-case manifest must be supplied and independently
documented. The generic discovery script is not a substitute for that record.

```bash
python code/08_external_testing/all_label_pipeline/03_predict_locked_radiomics.py --features private_workspace/external/features_ahmu_external_nii.csv --manifest private_workspace/external/final_eligible_manifest.csv --assets-dir private_workspace/corrected_radiomics_v2/strict_nested_cv_20260729/final_full_data_signature --out-dir private_workspace/external/locked_outputs
```

Do not run nested CV on external data, fit a scaler externally, change the locked
feature schema, or optimize the threshold using external labels. Consult each
script's argparse block for all options. Paths can be configured in the public
copies; no configuration edits here changed archived hyperparameters.
