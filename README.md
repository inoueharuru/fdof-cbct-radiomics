# OF versus FD CBCT radiomics

Analysis source code for the study of whole-lesion cone-beam CT radiomics for
differentiating ossifying fibroma (OF) and fibrous dysplasia (FD).

This is a code-only release candidate prepared from the archived analysis package.
It contains no clinical spreadsheets, radiomics feature-value tables, predictions,
images, segmentation masks, fitted model objects, or training checkpoints. The two
CSV files in `model_schema/` contain feature names only, not patient measurements.

## Status and scope

No analysis, training, feature extraction, or performance recomputation was run
when this candidate was prepared. Changes to archived scripts are limited to
local paths, one local import path, line endings, and AP legend labels. The source
checksums and changes are in `PROVENANCE.json`. Existing analysis behavior is
preserved, including the implementation details in `IMPLEMENTATION_NOTES.md`.

An author/institution-approved software license has not yet been selected. This
directory can be uploaded to a private repository for review. Do not describe it
as openly licensed software, and obtain the authors' and institution's approval
before making it public. See `LICENSE_STATUS.md`.

## Included workflow

| Directory | Purpose |
| --- | --- |
| `code/01_extraction_icc` | Development image/mask manifest, geometry QC, extraction, paired ICC |
| `code/02_radiomics_nested_cv` | Outer 10-fold radiomics evaluation and separate full-data signature |
| `code/03_clinical_model` | Clinical logistic-regression comparator |
| `code/04_deep_learning` | 2.5D ResNet-18 and SimpleCNN comparison scripts |
| `code/05_figures_statistics` | Patient-aligned paired DeLong tests and four-panel performance figure |
| `code/06_ablation` | Feature-class ablation evaluation and plotting |
| `code/07_shap` | KernelExplainer computation and plots from saved SHAP values |
| `code/08_external_testing/all_label_pipeline` | External discovery/QC, identical extraction settings, locked inference |
| `code/09_routine_report` | Descriptive routine-report versus pooled OOF comparison |
| `model_schema` | Ten base-feature names and 55 design-variable names from the archived full-data model |
| `tests` | Synthetic unit tests that do not read study data or train models |

## Environment

Use Python 3.11 and a separate virtual environment. `requirements.txt` is the
dependency list from the archive, not a fully pinned environment lock. It specifies
PyRadiomics 3.0.1; record the actual training environment before claiming exact
numerical reproducibility. Install a compatible PyTorch/torchvision pair for the
available hardware. The study used PyTorch 2.1 according to its Methods. This
packaging step did not verify the original full environment or run training.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Activate `.venv` before installing or running these commands. Platform-specific
PyRadiomics builds may be required. Do not install into a shared clinical runtime.

## Data organization and entry points

Run commands from this repository's root. Scripts with configured paths use the
ignored `private_workspace/` tree described in `docs/INPUTS_AND_RUN_ORDER.md`.
Other scripts accept CLI paths. Access to authorized private data is necessary;
downloading this code alone cannot reproduce the study's numerical results.

Development labels are FD = 1 and OF = 0. Two independent observer masks are used
for reproducibility assessment; classification uses observer A measurements.
Input ID sets, labels, row ordering, and inclusion criteria must match the archived
development analysis. Do not add external cases to development data.

The full-data feature schema is not a global prefilter for cross-validation.
Outer training folds select their own features. External inference requires the
original approved locked estimator and its matching schemas, supplied privately;
the estimator was intentionally excluded from this public candidate.

### External subset provenance

The supplied external scripts implement discovery, technical QC, extraction, and
locked prediction. The archive did not contain the exact generating script and
eligibility manifest for the final 34-case external analysis. Do not run the
discovery script and assume it necessarily reproduces that subset or its AUC.
The final five image-quality exclusions must be recorded independently of model
predictions and connected to the analysis manifest before claiming full external
reproducibility. No case selection was invented during packaging.

## Outputs and confidentiality

Scripts may create patient-level CSVs, SHAP matrices, model support vectors, image
overlays, and checkpoints. Keep these outside the public repository. `.gitignore`
is a guardrail, not a substitute for reviewing every upload, especially uploads
through the GitHub website. Never upload the original internal analysis archive.

## Citation

The manuscript is not yet linked to a published record in this candidate. Add the
approved authors, title, repository URL, software release, and article DOI when
available. No publication status or DOI is implied by this directory.
