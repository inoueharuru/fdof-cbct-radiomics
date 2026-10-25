#!/usr/bin/env python
"""Convenience wrapper for the corrected Windows radiomics pipeline."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", required=True, help="Path containing FD, OF, and valid folders.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--valid-po16-dir", default=None)
    parser.add_argument("--exclude-manual-review", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    step1 = here / "01_build_manifest_resample_qc.py"
    step2 = here / "02_extract_features_icc.py"
    out_dir = Path(args.out_dir)
    manifest = out_dir / "corrected_ab_mask_pair_audit.csv"

    cmd1 = [
        sys.executable,
        str(step1),
        "--work-root",
        args.work_root,
        "--out-dir",
        args.out_dir,
    ]
    if args.valid_po16_dir:
        cmd1.extend(["--valid-po16-dir", args.valid_po16_dir])
    run(cmd1)

    cmd2 = [
        sys.executable,
        str(step2),
        "--manifest",
        str(manifest),
        "--out-dir",
        args.out_dir,
    ]
    if args.exclude_manual_review:
        cmd2.append("--exclude-manual-review")
    run(cmd2)


if __name__ == "__main__":
    main()
