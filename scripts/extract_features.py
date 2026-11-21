#!/usr/bin/env python3
"""Extract revised-reader-A CBCT radiomics; do not calculate ICC or require B masks.

All extraction settings are copied from the archived 02_extract_features_icc.py.
Historical ICC tables are only checked and copied as frozen metadata.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = {'binWidth': 50, 'resampledPixelSpacing': [0.3, 0.3, 0.3], 'normalize': False,
            'label': 1, 'additionalInfo': True}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_icc(icc_full, stable):
    full = pd.read_csv(icc_full)
    keep = pd.read_csv(stable)
    if {'feature','ICC2'} - set(full) or {'feature','ICC2'} - set(keep):
        raise ValueError('The archived ICC tables must have feature and ICC2 columns.')
    if full.feature.duplicated().any() or keep.feature.duplicated().any():
        raise ValueError('Duplicate ICC feature name.')
    expect = full[full['ICC2'] >= 0.75]
    if len(full) != 851 or len(keep) != 228 or set(expect.feature) != set(keep.feature):
        raise ValueError('Frozen ICC signature does not match 851 full / 228 retained features.')
    merged = keep[['feature','ICC2']].merge(full[['feature','ICC2']], on='feature', validate='one_to_one', suffixes=('_stable','_full'))
    if not np.allclose(merged.ICC2_stable, merged.ICC2_full, rtol=0, atol=1e-12):
        raise ValueError('ICC values disagree between supplied tables.')
    return full, keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    default_frozen = Path('private_inputs')
    parser.add_argument('--icc-full', type=Path, default=default_frozen/'icc_true_interobserver_all_features.csv')
    parser.add_argument('--icc-stable', type=Path, default=default_frozen/'stable_features_icc2_ge_075.csv')
    parser.add_argument('--expected-total', type=int, default=63)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    full_icc, stable_icc = load_icc(args.icc_full, args.icc_stable)
    manifest = pd.read_csv(args.manifest, dtype={'patient_id': str})
    required = {'patient_id','label','original_path','A_path','qc_status'}
    if required - set(manifest):
        raise ValueError(f'Manifest missing columns {sorted(required-set(manifest))}')
    if len(manifest) != args.expected_total or manifest.patient_id.duplicated().any():
        raise ValueError(f'Unexpected case count or duplicated IDs: {len(manifest)}')
    if not manifest.qc_status.eq('PASS').all():
        raise ValueError('Manifest includes QC-failed cases.')
    if not manifest.label.isin([0,1]).all() or len(set(manifest.label)) < 2:
        raise ValueError('Labels must contain both FD=1 and OF=0.')

    from radiomics import featureextractor
    import radiomics
    version_raw = getattr(radiomics, '__version__', '?')
    version = str(version_raw).lstrip('vV')

    if version != '3.0.1':
        raise RuntimeError(
            f'This V2 comparison requires PyRadiomics 3.0.1; found {version_raw}.'
        )
    extractor = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName('Original')
    extractor.enableImageTypeByName('Wavelet')
    extractor.enableAllFeatures()

    first = ['patient_id', 'label']
    rows, fails = [], []
    allowed = set(full_icc.feature)
    for i, row in manifest.sort_values('patient_id').reset_index(drop=True).iterrows():
        pid = str(row.patient_id)
        print(f'{i+1:03d}/{len(manifest):03d} {pid}', flush=True)
        try:
            result = extractor.execute(str(row.original_path), str(row.A_path))
            numeric = {key: float(val) for key, val in result.items() if str(key).startswith(('original_', 'wavelet-'))}
            if set(numeric) != allowed:
                raise ValueError(f'Feature schema mismatch; missing {sorted(allowed-set(numeric))[:8]}, extra {sorted(set(numeric)-allowed)[:8]}')
            if not np.isfinite(list(numeric.values())).all():
                raise ValueError('NaN/Inf values in extracted radiomics features.')
            rows.append({'patient_id': pid, 'label': int(row.label), **numeric})
        except Exception as exc:
            fails.append({'patient_id': pid, 'error': repr(exc), 'image_path': str(row.original_path), 'mask_path': str(row.A_path)})

    if fails:
        pd.DataFrame(fails).to_csv(args.out_dir/'feature_extraction_failures.csv', index=False, encoding='utf-8-sig')
        raise RuntimeError(f'Feature extraction failed in {len(fails)} case(s); see feature_extraction_failures.csv. No final features saved.')
    features = pd.DataFrame(rows)
    ordered_all = full_icc.feature.tolist()
    features = features[first + ordered_all]
    features.to_csv(args.out_dir/'features_radiologist_A_nii.csv', index=False, encoding='utf-8-sig')
    features[first + stable_icc.feature.tolist()].to_csv(
        args.out_dir/'features_radiologist_A_stable_nii.csv', index=False, encoding='utf-8-sig')
    stable_icc.to_csv(args.out_dir/'stable_features_icc2_ge_075.csv', index=False, encoding='utf-8-sig')
    (args.out_dir/'stable_feature_names_icc2_ge_075.txt').write_text('\n'.join(stable_icc.feature.tolist()), encoding='utf-8')
    report = {'n': len(features), 'FD': int(features.label.sum()), 'OF': int((1-features.label).sum()),
              'n_radiomics_features': len(ordered_all), 'n_frozen_icc_stable_features': len(stable_icc),
              'icc_source_n': sorted(full_icc.n.unique().tolist()) if 'n' in full_icc else [],
              'icc_recomputed': False, 'reader_B_required': False,
              'frozen_icc_sha256_full': sha256(args.icc_full), 'frozen_icc_sha256_stable': sha256(args.icc_stable),
              'PyRadiomics': version, 'settings': SETTINGS, 'image_types': ['Original','Wavelet'],
              'fit_model_or_select_new_features': False}
    (args.out_dir/'extraction_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print('Saved:', args.out_dir/'features_radiologist_A_nii.csv')


if __name__ == '__main__':
    main()
