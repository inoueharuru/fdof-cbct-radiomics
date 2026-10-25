#!/usr/bin/env python
"""Build corrected A/B mask manifest and resample geometry-failed A masks.

This script is intended for Windows, but also works on macOS/Linux.
It never overwrites source data. All derived files are written to --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk


GROUPS = {"FD": 1, "OF": 0}


def same_geometry(a: sitk.Image, b: sitk.Image, atol: float = 1e-6) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=1e-6, atol=atol)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=1e-6, atol=atol)
        and np.allclose(a.GetDirection(), b.GetDirection(), rtol=1e-6, atol=atol)
    )


def image_geometry(image: sitk.Image) -> dict:
    return {
        "size": tuple(int(x) for x in image.GetSize()),
        "spacing": tuple(float(x) for x in image.GetSpacing()),
        "origin": tuple(float(x) for x in image.GetOrigin()),
        "direction": tuple(float(x) for x in image.GetDirection()),
        "pixel_id": image.GetPixelIDTypeAsString(),
    }


def arr(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image)


def binary_unique_values(mask: np.ndarray) -> list[int]:
    values = []
    if np.any(mask == 0):
        values.append(0)
    if np.any(mask == 1):
        values.append(1)
    if np.any((mask != 0) & (mask != 1)):
        extra = np.unique(mask[(mask != 0) & (mask != 1)])
        values.extend(int(x) for x in extra.tolist())
    return values


def is_binary_mask(mask: np.ndarray) -> bool:
    return int(np.count_nonzero(mask)) > 0 and not bool(np.any((mask != 0) & (mask != 1)))


def bbox_zyx(mask: np.ndarray) -> object:
    nz = np.argwhere(mask != 0)
    if nz.size == 0:
        return None
    mins = nz.min(axis=0)
    maxs = nz.max(axis=0)
    return {
        "z": [int(mins[0]), int(maxs[0])],
        "y": [int(mins[1]), int(maxs[1])],
        "x": [int(mins[2]), int(maxs[2])],
    }


def bbox_within_fov(mask: np.ndarray) -> bool:
    box = bbox_zyx(mask)
    if box is None:
        return False
    zdim, ydim, xdim = mask.shape
    return (
        0 <= box["z"][0] <= box["z"][1] < zdim
        and 0 <= box["y"][0] <= box["y"][1] < ydim
        and 0 <= box["x"][0] <= box["x"][1] < xdim
    )


def bbox_touches_border(mask: np.ndarray) -> bool:
    box = bbox_zyx(mask)
    if box is None:
        return False
    zdim, ydim, xdim = mask.shape
    return (
        box["z"][0] == 0
        or box["y"][0] == 0
        or box["x"][0] == 0
        or box["z"][1] == zdim - 1
        or box["y"][1] == ydim - 1
        or box["x"][1] == xdim - 1
    )


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a_bin = a != 0
    b_bin = b != 0
    denom = int(a_bin.sum()) + int(b_bin.sum())
    if denom == 0:
        return float("nan")
    return float(2 * np.logical_and(a_bin, b_bin).sum() / denom)


def resample_to_reference(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    resampled = sitk.Resample(
        mask,
        reference,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return sitk.Cast(resampled > 0, sitk.sitkUInt8)


def center_from_mask(mask: np.ndarray) -> tuple[int, int, int]:
    nz = np.argwhere(mask != 0)
    if nz.size == 0:
        return tuple(int(s // 2) for s in mask.shape)
    return tuple(int(x) for x in np.round(nz.mean(axis=0)).astype(int))


def normalize_slice(image_slice: np.ndarray) -> np.ndarray:
    x = image_slice.astype(float)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x, dtype=float)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.zeros_like(x, dtype=float)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def save_overlay(original: sitk.Image, mask: sitk.Image, out_png: Path, title: str) -> None:
    image = arr(original)
    mask_arr = arr(mask)
    zc, yc, xc = center_from_mask(mask_arr)
    zc = int(np.clip(zc, 0, image.shape[0] - 1))
    yc = int(np.clip(yc, 0, image.shape[1] - 1))
    xc = int(np.clip(xc, 0, image.shape[2] - 1))

    panels = [
        ("Axial", image[zc, :, :], mask_arr[zc, :, :]),
        ("Coronal", image[:, yc, :], mask_arr[:, yc, :]),
        ("Sagittal", image[:, :, xc], mask_arr[:, :, xc]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=180)
    for ax, (name, image_slice, mask_slice) in zip(axes, panels):
        ax.imshow(np.flipud(normalize_slice(image_slice)), cmap="gray", interpolation="nearest")
        ax.imshow(
            np.flipud(np.ma.masked_where(mask_slice == 0, mask_slice)),
            cmap="autumn",
            alpha=0.45,
            interpolation="nearest",
        )
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def qc_status(row: dict) -> tuple[str, str]:
    reasons = []
    if row["A_nonzero"] == 0:
        reasons.append("empty_A_mask")
    if row["B_nonzero"] == 0:
        reasons.append("empty_B_mask")
    if set(row["A_unique"]) - {0, 1}:
        reasons.append("A_non_binary")
    if set(row["B_unique"]) - {0, 1}:
        reasons.append("B_non_binary")
    if not row["A_vs_original_same_geometry"]:
        reasons.append("A_geometry_not_original")
    if not row["B_vs_original_same_geometry"]:
        reasons.append("B_geometry_not_original")
    if not row["A_bbox_within_fov"]:
        reasons.append("A_bbox_outside_fov")
    if row["A_bbox_touches_border"]:
        reasons.append("A_bbox_touches_border")
    if row["source_note"] == "resampled_A_mask" and abs(row["A_volume_change_pct"]) > 50:
        reasons.append("A_volume_change_gt_50pct")
    if row["source_note"] == "resampled_A_mask" and row["dice"] < 0.05:
        reasons.append("near_zero_overlap_with_B")
    if reasons:
        return "MANUAL_REVIEW", ";".join(reasons)
    if row["source_note"] == "resampled_A_mask":
        return "PENDING_MANUAL_CONFIRMATION", "resampled_mask_requires_overlay_review"
    return "OK", ""


def find_cases(work_root: Path, include_valid_po16: bool, valid_po16_dir: Path | None) -> list[dict]:
    cases = []
    for group, label in GROUPS.items():
        group_dir = work_root / group
        if not group_dir.exists():
            continue
        for case_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            cid = case_dir.name
            cases.append(
                {
                    "group": group,
                    "label": label,
                    "patient_id": cid,
                    "case_dir": case_dir,
                    "A_path": case_dir / f"{cid}mask.nii.gz",
                    "B_path": case_dir / f"{cid}.nii.gz",
                    "original_path": case_dir / f"{cid}original.nii.gz",
                    "source_note": "source_case_folder",
                }
            )

    if include_valid_po16 and valid_po16_dir is not None:
        have_po16 = any(
            c["patient_id"] == "po16"
            and c["A_path"].exists()
            and c["B_path"].exists()
            and c["original_path"].exists()
            for c in cases
        )
        if not have_po16:
            cases = [c for c in cases if c["patient_id"] != "po16"]
            cases.append(
                {
                    "group": "OF",
                    "label": 0,
                    "patient_id": "po16",
                    "case_dir": valid_po16_dir,
                    "A_path": valid_po16_dir / "po16mask.nii.gz",
                    "B_path": valid_po16_dir / "po16.nii.gz",
                    "original_path": valid_po16_dir / "po16original.nii.gz",
                    "source_note": "valid_po16",
                }
            )
    return sorted(cases, key=lambda x: x["patient_id"])


def process_case(case: dict, out_dir: Path) -> tuple[dict | None, dict | None]:
    missing = [str(case[p]) for p in ("A_path", "B_path", "original_path") if not case[p].exists()]
    if missing:
        return None, {
            "group": case["group"],
            "patient_id": case["patient_id"],
            "missing_files": json.dumps(missing),
            "case_dir": str(case["case_dir"]),
        }

    resampled_dir = out_dir / "resampled_masks_A"
    overlay_dir = out_dir / "resampled_masks_A_overlays"
    resampled_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    original = sitk.ReadImage(str(case["original_path"]))
    mask_a_pre = sitk.ReadImage(str(case["A_path"]))
    mask_b = sitk.ReadImage(str(case["B_path"]))
    arr_a_pre = arr(mask_a_pre)
    pre_nonzero = int(np.count_nonzero(arr_a_pre))

    if same_geometry(mask_a_pre, original):
        mask_a = sitk.Cast(mask_a_pre > 0, sitk.sitkUInt8)
        final_a_path = case["A_path"]
        source_note = "original_A_mask" if case["source_note"] != "valid_po16" else "valid_po16"
        overlay_png = ""
    else:
        mask_a = resample_to_reference(mask_a_pre, original)
        final_a_path = resampled_dir / f"{case['patient_id']}mask.nii.gz"
        sitk.WriteImage(mask_a, str(final_a_path), True)
        source_note = "resampled_A_mask"
        overlay_png = overlay_dir / f"{case['patient_id']}_A_resampled_overlay.png"
        save_overlay(
            original,
            mask_a,
            overlay_png,
            f"{case['group']} {case['patient_id']}: original + resampled Radiologist A mask",
        )

    arr_a = arr(mask_a)
    arr_b = arr(mask_b)
    same_shape = arr_a.shape == arr_b.shape
    post_nonzero = int(np.count_nonzero(arr_a))
    b_nonzero = int(np.count_nonzero(arr_b))
    volume_change_pct = (
        (post_nonzero - pre_nonzero) / pre_nonzero * 100 if pre_nonzero else float("nan")
    )

    row = {
        "group": case["group"],
        "patient_id": case["patient_id"],
        "label": int(case["label"]),
        "A_path": str(final_a_path),
        "B_path": str(case["B_path"]),
        "original_path": str(case["original_path"]),
        "source_note": source_note,
        "source_A_mask_path": str(case["A_path"]),
        "overlay_png": str(overlay_png),
        "A_geometry": json.dumps(image_geometry(mask_a)),
        "B_geometry": json.dumps(image_geometry(mask_b)),
        "original_geometry": json.dumps(image_geometry(original)),
        "A_unique": binary_unique_values(arr_a),
        "B_unique": binary_unique_values(arr_b),
        "A_nonzero": post_nonzero,
        "B_nonzero": b_nonzero,
        "A_pre_nonzero": pre_nonzero,
        "A_volume_change_pct": float(volume_change_pct),
        "A_bbox": json.dumps(bbox_zyx(arr_a)),
        "B_bbox": json.dumps(bbox_zyx(arr_b)),
        "A_is_mask": is_binary_mask(arr_a),
        "B_is_mask": is_binary_mask(arr_b),
        "A_vs_original_same_geometry": same_geometry(mask_a, original),
        "B_vs_original_same_geometry": same_geometry(mask_b, original),
        "A_vs_B_same_geometry": same_geometry(mask_a, mask_b),
        "A_bbox_within_fov": bbox_within_fov(arr_a),
        "A_bbox_touches_border": bbox_touches_border(arr_a),
        "same_array": bool(same_shape and np.array_equal(arr_a, arr_b)),
        "dice": dice(arr_a, arr_b) if same_shape else float("nan"),
    }
    status, reasons = qc_status(row)
    row["qc_status"] = status
    row["qc_reasons"] = reasons
    return row, None


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", required=True, help="Path containing FD, OF, and optionally valid folders.")
    parser.add_argument("--out-dir", required=True, help="Output directory for corrected derived files.")
    parser.add_argument("--valid-po16-dir", default=None, help="Optional explicit path to valid/po16.")
    parser.add_argument("--no-valid-po16", action="store_true", help="Do not include valid/po16 fallback.")
    args = parser.parse_args()

    work_root = Path(args.work_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_po16_dir = Path(args.valid_po16_dir) if args.valid_po16_dir else work_root / "valid" / "po16"

    cases = find_cases(work_root, include_valid_po16=not args.no_valid_po16, valid_po16_dir=valid_po16_dir)
    rows = []
    missing = []
    for case in cases:
        row, missing_row = process_case(case, out_dir)
        if row is not None:
            rows.append(row)
        if missing_row is not None:
            missing.append(missing_row)

    manifest = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    manifest_path = out_dir / "corrected_ab_mask_pair_audit.csv"
    manifest.to_csv(manifest_path, index=False)
    write_csv(out_dir / "ab_mask_pair_missing.csv", missing)
    resampled_qc = manifest[manifest["source_note"] == "resampled_A_mask"].copy()
    resampled_qc.to_csv(out_dir / "resampled_masks_A_qc.csv", index=False)

    invalid = manifest[
        (~manifest["A_is_mask"].astype(bool))
        | (~manifest["B_is_mask"].astype(bool))
        | (~manifest["A_vs_original_same_geometry"].astype(bool))
        | (~manifest["B_vs_original_same_geometry"].astype(bool))
        | (~manifest["A_vs_B_same_geometry"].astype(bool))
    ]
    if len(invalid):
        invalid.to_csv(out_dir / "corrected_ab_mask_invalid_cases.csv", index=False)

    summary = {
        "n_discovered_case_folders": int(len(cases)),
        "n_manifest_cases": int(len(manifest)),
        "label_counts": {str(k): int(v) for k, v in manifest["label"].value_counts().to_dict().items()},
        "source_counts": {str(k): int(v) for k, v in manifest["source_note"].value_counts().to_dict().items()},
        "missing_cases": int(len(missing)),
        "invalid_geometry_or_mask_cases": int(len(invalid)),
        "manual_review_cases": manifest.loc[
            manifest["qc_status"] == "MANUAL_REVIEW", "patient_id"
        ].astype(str).tolist(),
        "pending_manual_confirmation_cases": manifest.loc[
            manifest["qc_status"] == "PENDING_MANUAL_CONFIRMATION", "patient_id"
        ].astype(str).tolist(),
        "manifest": str(manifest_path),
        "resampled_qc": str(out_dir / "resampled_masks_A_qc.csv"),
    }
    (out_dir / "corrected_manifest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
