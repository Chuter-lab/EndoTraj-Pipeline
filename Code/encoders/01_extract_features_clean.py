# v10: consumes upstream-cleaned PNGs (tissue crop + bright-text inpaint); study-side prep via image_preproc_clean_v10
"""01: Re-extract Virchow2 (or Contrastive) per-image features using the
cleaned preprocessing pipeline. Writes the *_v10.parquet that the v10
manuscript will read.

Mirrors sprint2v2_31_per_visit_features.py one-for-one except for the
per-image preprocessing call.

NO SMOKE TEST. NO IMPORT-TIME GPU TOUCH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(os.environ.get("CORNEALPINN_ROOT", "."))  # root of the working tree described in Code/encoders/README.md
RERUN_DIR = REPO_ROOT / "Code/scripts/dt/v9_image_bias_rerun"
SRC_DIR = RERUN_DIR / "src"
LOGS_DIR = RERUN_DIR / "logs"
DERIVED_DIR = REPO_ROOT / "Input" / "derived"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(REPO_ROOT / "Code"))

INPUT_SIZE = 224
BATCH_SIZE = 16


def _setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"extract_clean_{log_path.stem}")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_image_table(cohort: str) -> pd.DataFrame:
    """Walk the cohort's image tree. Caches the result to a CSV the next
    time round so the audit step and downstream scripts agree on the
    exact row set.
    """
    csv_path = DERIVED_DIR / f"per_visit_image_table_{cohort}_v10cleaned.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"v10 cleaned image table missing at {csv_path}; "
            "this table is not part of the repository; see Code/encoders/README.md"
        )
    return pd.read_csv(csv_path)


def _build_backbone(name: str):
    """Return (model, n_out_dims). Imports lazily so this script can be linted
    on CPU-only hosts."""
    import torch  # noqa: F401
    if name == "Virchow2":
        # We reuse the existing sprint2v2_31 builder which knows how to load
        # Virchow2 from the saved HF cache.
        from scripts.dt.sprint2v2_31_per_visit_features import (
            build_virchow2_frozen,
        )
        model, _ = build_virchow2_frozen()
        return model, 1280, "Virchow2_raw"
    if name == "Contrastive":
        from scripts.dt.sprint2v2_30_contrastive_invariant import (
            build_contrastive_dinov2s_frozen,
        )
        model = build_contrastive_dinov2s_frozen()
        return model, 384, "Contrastive_raw"
    raise ValueError(f"unknown backbone {name!r}")


class _CleanedImageDataset:
    """Lazy dataset that calls image_preproc_clean_v10.clean on each path."""

    def __init__(self, paths):
        import torch  # noqa
        self.paths = list(paths)
        from image_preproc_clean_v10 import clean  # type: ignore
        self._clean = clean

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch  # noqa: F401
        out, diag = self._clean(self.paths[i], out_size=INPUT_SIZE)
        # numpy -> torch tensor (caller wraps in DataLoader)
        return out, diag.to_dict() if diag is not None else {}


def _extract(model, paths, logger):
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError(
            "expected a CUDA device; image extraction must run on a CUDA GPU."
        )
    model = model.to(device).eval()

    ds = _CleanedImageDataset(paths)

    def _collate(batch):
        arrs = [b[0] for b in batch]
        diags = [b[1] for b in batch]
        return (
            torch.from_numpy(np.stack(arrs, axis=0)),
            diags,
        )

    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4,
        pin_memory=True, collate_fn=_collate,
    )
    feats = []
    diags_all = []
    with torch.no_grad():
        for i, (x, diags) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                emb = model.forward_features(x)
                if emb.ndim == 3:
                    emb = emb[:, 0, :]
            feats.append(emb.float().cpu().numpy())
            diags_all.extend(diags)
            if i % 50 == 0:
                logger.info("batch %d / %d", i, len(loader))
    return np.concatenate(feats, axis=0), diags_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True,
                        choices=["Virchow2", "Contrastive"])
    parser.add_argument("--cohort", required=True, choices=["cpts", "cds"])
    parser.add_argument("--limit", type=int, default=None,
                        help="cap rows per cohort for smoke runs; default no cap")
    args = parser.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"01_{args.backbone}_{args.cohort}_{ts}.log"
    logger = _setup_logging(log_path)

    logger.info("starting: backbone=%s cohort=%s", args.backbone, args.cohort)
    logger.info("git commit: %s", _git_commit())
    logger.info("hostname: %s", socket.gethostname())

    df_img = _load_image_table(args.cohort)
    logger.info("loaded %d image rows for cohort %s", len(df_img), args.cohort)
    if args.limit is not None:
        df_img = df_img.head(args.limit).reset_index(drop=True)
        logger.info("--limit applied: now %d rows", len(df_img))

    model, n_dims, raw_prefix = _build_backbone(args.backbone)
    feats, diags = _extract(model, df_img["image_path"].tolist(), logger)
    assert feats.shape[0] == len(df_img), \
        f"feature row count {feats.shape[0]} != image table count {len(df_img)}"
    assert feats.shape[1] == n_dims, \
        f"feature dim {feats.shape[1]} != expected {n_dims}"

    out_cols = [f"{raw_prefix}{i}" for i in range(n_dims)]
    feat_df = pd.DataFrame(feats, columns=out_cols)
    merged = pd.concat([df_img.reset_index(drop=True), feat_df], axis=1)

    out_path = DERIVED_DIR / (
        f"fm_pervisit_{args.backbone}_features_v10.parquet"
        if args.cohort == "cpts"
        else f"fm_pervisit_{args.backbone}_CDS_features_v10.parquet"
    )
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, engine="pyarrow", index=False)
    logger.info("wrote %s (%d rows, %d cols)", out_path, len(merged), len(merged.columns))

    diag_path = out_path.with_suffix(".diag.jsonl")
    with open(diag_path, "w") as f:
        for d in diags:
            f.write(json.dumps(d) + "\n")
    logger.info("wrote per-image diagnostics: %s", diag_path)

    provenance = {
        "script": "01_extract_features_clean.py",
        "backbone": args.backbone,
        "cohort": args.cohort,
        "hostname": socket.gethostname(),
        "git_commit": _git_commit(),
        "timestamp": ts,
        "out_parquet": str(out_path),
        "out_parquet_sha256": _sha256_file(out_path),
        "n_rows": int(len(merged)),
        "n_feature_dims": int(n_dims),
        "input_image_table": str(
            DERIVED_DIR / f"per_visit_image_table_{args.cohort}_v10cleaned.csv"
        ),
    }
    prov_path = out_path.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=2))
    logger.info("wrote provenance: %s", prov_path)


if __name__ == "__main__":
    main()
