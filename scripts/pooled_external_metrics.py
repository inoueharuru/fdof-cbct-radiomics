"""Report pooled external AUC and center-by-diagnosis bootstrap intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def center_class_stratified_bootstrap(
    y: np.ndarray,
    center: np.ndarray,
    probability_map: dict[str, np.ndarray],
    replicates: int = 5000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Bootstrap independently within each center-by-class stratum."""
    strata = []
    for cohort in ("external_cohort1", "external_cohort2"):
        for label in (1, 0):
            index = np.flatnonzero((center == cohort) & (y == label))
            if len(index) == 0:
                raise RuntimeError(f"Empty bootstrap stratum: center={cohort}, label={label}")
            strata.append(index)
    names = list(probability_map)
    values = np.empty((replicates, len(names)), dtype=float)
    rng = np.random.default_rng(seed)
    for replicate in range(replicates):
        sampled = np.concatenate([rng.choice(index, len(index), replace=True) for index in strata])
        sampled_y = y[sampled]
        for column, name in enumerate(names):
            values[replicate, column] = roc_auc_score(sampled_y, probability_map[name][sampled])
    return {
        name: tuple(float(value) for value in np.quantile(values[:, column], [0.025, 0.975]))
        for column, name in enumerate(names)
    }

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ahmu", type=Path, required=True)
    ap.add_argument("--shikou", type=Path, required=True)
    args = ap.parse_args()
    frames = []
    for name, path, counts in [
        ("external_cohort1", args.ahmu, {1: 30, 0: 9}),
        ("external_cohort2", args.shikou, {1: 20, 0: 34}),
    ]:
        frame = pd.read_csv(path, dtype={"patient_id": str})
        if frame.y_true.value_counts().to_dict() != counts:
            raise ValueError(f"Unexpected class counts for {name}.")
        frames.append(frame.assign(center=name))
    joined = pd.concat(frames, ignore_index=True)
    if joined.patient_id.isna().any() or joined.patient_id.duplicated().any():
        raise ValueError("Expected unique patient IDs across the two centers.")
    y = joined.y_true.to_numpy(dtype=int)
    columns = ["p_radiomics_RF_FD", "p_clinical_LR_FD", "p_fusion_50_50_FD"]
    v = joined[columns].to_numpy(dtype=float)
    if not np.isfinite(v).all() or not ((0 <= v) & (v <= 1)).all():
        raise ValueError("Invalid external probabilities.")
    np.testing.assert_allclose(v[:, 2], 0.5*v[:, 0] + 0.5*v[:, 1], atol=1e-12, rtol=0)
    probs = dict(zip(columns, v.T))
    intervals = center_class_stratified_bootstrap(y, joined.center.to_numpy(), probs, replicates=5000, seed=42)
    aucs = {}
    for name, p in probs.items():
        aucs[name] = roc_auc_score(y, p)
        lo, hi = intervals[name]
        print(f"{name}: {aucs[name]:.6f} ({lo:.6f}, {hi:.6f})")
    print(f"Fusion minus RF AUC: {aucs[columns[2]] - aucs[columns[0]]:.9f}")


if __name__ == "__main__":
    main()
