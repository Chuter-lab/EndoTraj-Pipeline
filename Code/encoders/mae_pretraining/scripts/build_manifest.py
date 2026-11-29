#!/usr/bin/env python3
"""Build Input/derived/manifest.csv from the mirrored corpus (one row per frame)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/
from src.data.manifest import build_frame_manifest, save_manifest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-root",
                    default=os.environ.get("SCRATCH_ROOT", "Input/mae_scratch"))
    ap.add_argument("--out", default=str(REPO / "Input" / "derived" / "manifest.csv"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = build_frame_manifest(args.scratch_root)
    save_manifest(manifest, args.out)

    print(f"\nWrote {len(manifest)} frames -> {args.out}")
    print(manifest["dataset"].value_counts().to_string())
    cpts = manifest[manifest["dataset"] == "cpts"]
    if not cpts.empty:
        print("\nCPTS by timepoint:")
        print(cpts["timepoint"].value_counts().to_string())
        print(f"\ndonor frames with ECD label: {cpts['donor_ecd'].notna().sum()}")
        print(f"graft-failure eyes: {cpts[cpts['graft_failed']][['pt_id','eye']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
