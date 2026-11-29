#!/usr/bin/env python3
"""Assign patient-level train/val/test splits (test held out of SSL) in place."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/
from src.data.manifest import load_manifest, save_manifest  # noqa: E402
from src.data.splits import assign_splits  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO / "Input" / "derived" / "manifest.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    manifest = assign_splits(manifest, args.seed, args.val_frac, args.test_frac)
    save_manifest(manifest, args.manifest)

    summary = (manifest.groupby(["dataset", "split"], dropna=False)
               .size().rename("frames").reset_index())
    summary_path = REPO / "Input" / "derived" / "split_summary.csv"
    summary.to_csv(summary_path, index=False)

    cpts = manifest[manifest["dataset"] == "cpts"]
    print(f"SSL frames (in_ssl): {int(manifest['in_ssl'].sum())} "
          f"(test patients held out)")
    print("\nCPTS frames by split:")
    print(cpts["split"].value_counts(dropna=False).to_string())
    print(f"\nWrote split columns into {args.manifest} and summary -> {summary_path}")


if __name__ == "__main__":
    main()
