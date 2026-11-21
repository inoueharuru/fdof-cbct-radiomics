# Input columns

All paths below are placeholders. Keep both input files and output files
outside version control.

- Development manifest: `patient_id,label,qc_status`. The extraction step also
  requires the original and final mask file paths specified by the script.
- External manifests: `patient_id,ct_name,label,qc_status,analysis_eligible,original_path,mask_path`.
- Clinical workbook: `ct_name,label,age,sex,side,site`. `ct_name` is the
  coded join key. Label 1 is FD and label 0 is OF.
- Frozen ICC inputs: full and stable tables with `feature,ICC2`. The archived
  stable file's fingerprint is checked during the study ablation. The
  feature-name lists here do not contain ICC values.
- Extracted features: `patient_id,label` followed by the 851 radiomic columns.

Fictitious manifest row for illustrating the CSV format, not for fitting or
evaluation:

```csv
patient_id,ct_name,label,qc_status,analysis_eligible,original_path,mask_path
example_001,example_001,1,PASS,true,private_inputs/example_volume.nii.gz,private_inputs/example_mask.nii.gz
```
