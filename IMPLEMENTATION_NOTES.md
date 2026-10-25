# Implementation and reproduction notes

These notes describe preserved implementation details, not changes to the study.
The package was checked statically and with small synthetic unit tests. No study
performance was rerun and these checks are not certification of the full pipeline.

## Selection and validation boundaries

The radiomics script performs ICC, Mann-Whitney, correlation, and L1 feature
selection separately in each outer training fold. Model hyperparameter search
uses inner CV on the selected outer-training representation. The preceding
selectors are not reconstructed separately for each inner grid-search split.
Within L1 selection, median imputation and scaling precede LogisticRegressionCV
on the outer training data. These are the archived implementation, not a claim
that every selection step is fitted anew in every inner fold.

The shared radiomics loader sorts A and B by patient ID and validates a merged
ID/label count, but then pairs their arrays by row index. For the original study,
the input sets/order must be identical; independently validate exact ID/label
equality and absence of duplicate IDs before applying this code to new tables.
The code is retained rather than silently changing the fitting pipeline.

The full-data ICC selection output is separate from fold-specific filtering.
Do not feed a prefiltered full-data stable-feature table to the outer-CV script.

## Thresholds, fusion, and statistics

The clinical runner's own summary chooses an F1-maximizing threshold by default.
The main four-panel figure script instead calculates pooled Youden thresholds
from the aligned OOF predictions for its metric summaries. These are different
reporting outputs; use the appropriate final source for the manuscript table.
Pooled-threshold sensitivity and specificity are descriptive rather than
performance at a prospectively fixed development cutoff.

The plotting script uses the fixed fusion probability 0.86 * SVM + 0.14 * DL.
Its original weight-selection procedure is not an executable part of this archive.
Do not claim the weight was selected independently unless documented elsewhere.

Development AUC intervals use ordinary case bootstrap with single-class samples
skipped. The external inference script uses class-stratified bootstrap and exact
binomial intervals. These distinct procedures are intentionally unchanged.
Only the corrected positive-first paired DeLong helper is included.

## Deep learning

The archived script uses three orthogonal 2D slices, not the full 3D image volume.
Outer test patients are separate from the internal checkpoint/early-stopping set.
It executes data loading/training at module scope: do not import it for inspection
or tests. Running the file is a deliberate training action.

The code freezes backbone parameters but calls model.train(), allowing BatchNorm
running buffers to update. It also preserves geometry/ROI fallbacks and a
zero-image fallback after slice extraction exceptions. Geometry checks do not
compare origins in the same way as the radiomics QC script. No such behavior was
altered during packaging; original case QC remains necessary for reproducibility.
The script's restored-case ID check is preserved as part of the study workflow.

## SHAP and plots

SHAP uses KernelExplainer with a random sample of up to 20 background cases and
nsamples=300. The legacy JSON key background_kmeans does not mean clustering was
used. SHAP describes the separate fitted full-data model, not new validation.

The copied figure scripts are archived analysis plotters. They are not a claim
to reproduce every final Word figure's later typography or layout. Two ablation
legend strings were changed from PR-AUC to AP without changing calculations.

## External testing

External prediction calls predict_proba on an existing estimator and uses the
archived development threshold 0.5065043515870072; it does not fit externally.
The all-label discovery workflow does not establish pathology confirmation or
encode the final five image-quality exclusions. Clinical eligibility and
reference-standard evidence belong in a reviewed private source manifest.
The final 34-case selection script/manifest is missing from the source archive.
Supply the original locked model; do not retrain a replacement and claim it is
the estimator that generated the published external predictions.

## Environment and permissions

The historical dependency list is not a lockfile and the original GPU/CPU,
package versions, and operating system are not fully captured. No individual
consent, institutional data-sharing permission, or third-party source-code
license is inferred by this release candidate.
