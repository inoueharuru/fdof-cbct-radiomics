# OF versus FD on CBCT

Analysis code for the whole-lesion radiomics study of ossifying fibroma (OF)
and fibrous dysplasia (FD). This version covers the random forest (RF) study
and supersedes the earlier SVM study on this branch.

| Step | Script |
| --- | --- |
| Historical dual-reader reproducibility | `calculate_icc.py` |
| Radiomic feature extraction | `extract_features.py`, `extract_external_features.py` |
| Reference RF and ten outer folds | `radiomics_rf.py` |
| Clinical logistic regression | `clinical_lr.py` |
| Seven feature sets | `feature_ablation.py` |
| Fixed equal-weight OOF fusion | `probability_fusion.py` |
| Final refit and external validation | `external_validation.py` |
| Pooled external discrimination and bootstrap intervals | `pooled_external_metrics.py` |
| Final RF Top-15 SHAP | `shap_summary.py` |

The historical 60-case reader study defined the frozen 228-feature list. The
development analysis included 63 patients (37 FD and 26 OF). The two locked
external evaluations included 39 patients at AHMU and 54 at Shikou. FD is label
1. At each outer training partition, feature selection was performed once
before inner RF tuning, not separately within each inner fold. The shape and
texture feature set was selected after reviewing the internal ablation; its
internal RF and fusion performance is exploratory. SHAP describes the
full-development-cohort locked RF, not held-out or external predictions.

## Inputs and execution

Use an isolated Python 3.11 environment and install `requirements.txt`. Only the
recorded key package versions are pinned here. Access to authorized data is
required for the study runs. The repository contains no clinical workbooks,
clinical images, masks, patient-level features, predictions or fitted models.
The CSVs under `schema/` contain feature identifiers only. They are not a
substitute for the original ICC score tables.

1. Create a local input directory and place the authorized, coded manifests,
   frozen ICC inputs and clinical sheet there. Use `paths.example.json` as the
   layout for a private configuration. Local paths are relative to that file.
2. Extract development and external features using their respective scripts
   (use `--help` for the arguments). To reproduce the final study, provide the
   original frozen ICC files; do not rerun ICC on the updated cohort.
3. Run `radiomics_rf.py` with the development features and manifest to obtain the
   all-feature RF reference OOF. Run the clinical comparator with the same RF
   OOF fold assignment. Run `feature_ablation.py` with the reference OOF and
   frozen inputs; its `--run` flag starts the seven-group analysis.
4. Pass the shape-and-texture ablation OOF and clinical OOF to
   `probability_fusion.py`. The release omits the historical stacking comparators,
   which are not part of the reported study.
5. Run `python scripts/external_validation.py --config paths.local.json`.
   The output contains models and predictions and must remain private. Give its
   two external prediction files to `pooled_external_metrics.py`. Pooled
   percentile intervals resample patients within center and diagnosis.
6. Run `python scripts/shap_summary.py --config paths.local.json` against a lock
   produced by this release. The source hash check intentionally rejects a
   mismatched archive lock rather than bypassing provenance.

Coded manifests use `patient_id` and `label`, with `qc_status` on the
development manifest and `ct_name` on the external manifests. Extraction
additionally requires the appropriate image and mask path fields. The clinical
sheet provides `ct_name, label, age, sex, side, site`; the three categorical
predictors are treated as unordered. No direct identifiers or report text are
needed.

## Source history

`provenance.json` lists the archival source and the release SHA-256 for each
ported script. The release changes path handling and entry points, and removes
unreported model branches and workbook report auditing. It preserves the
reported extraction, estimator and validation procedures. The source has
passed static checks; this release was not used to retrain the study models.
Do not commit local paths, patient data or generated output.
