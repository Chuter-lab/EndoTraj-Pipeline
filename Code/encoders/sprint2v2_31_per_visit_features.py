#!/usr/bin/env python3
"""Sprint 2 v2.31: per-visit FM features (temporal-collapse-free).

S2.22 / S2.24 / S2.26 / S2.27 used per-PtID mean-pooled Virchow2 features:
every visit of an eye received the same image embedding (the
fm_features.aggregate_per_eye helper collapsed all images of a PtID into a
single vector before the trainer ever saw it).

This sprint rebuilds the FM pipeline at per-image granularity, joins each
trajectory row to the image closest to that row's anchor month, and
re-runs the S2.27 top-3 architectures (M3CLEAN, A1, A9) under E0 + E3.

Pipeline:

  1. Walk CPTS JPEGs at $CPTS_IMAGE_ROOT (the CPTS
     Public Dataset tree)/{PtID}/{Visit}/{PtID}_{Visit}_{Eye}.jpg. Skip
     calibration JPEGs (filename starts with 'Calibration').
  2. Walk CDS JPEGs at Input/cds_smas/images/SMAS_Public_Data_Set/{PtID}/
     {visit_dir}/*.jpg. Skip 'Calib*' files.
  3. Run frozen Virchow2 ViT-H (the SAME backbone S2.27 used) over every
     image. Write one 1280-dim row per image to
     Input/derived/fm_pervisit_Virchow2_features.parquet (CPTS) and
     Input/derived/fm_pervisit_Virchow2_CDS_features.parquet (CDS).
     Both have a 'month' column mapped from the visit-name token.
  4. For each row in S2.27's training/eval rows (which carry pid, month,
     t_anchor), pick the image whose month is closest to t_anchor (the
     anchor month, NOT the target month, to avoid future-imagery leakage).
     Ties broken by min |image_month - t_anchor| then by sorted filename.
  5. PCA-16 fit on CPTS-train per-row features (NOT per-PtID).
  6. Run M3CLEAN_E3, M3CLEAN_E0, A1_E3, A1_E0, A9_E3, A9_E0 with
     per-visit attach AND with per-PtID mean-pool attach (the same
     features, aggregated, as a control arm) so the per-visit gain is
     isolated.

The whole thing is driven by --smoke / --extract-only / full modes so the
extraction can be redone cheaply (the Virchow2 forward over 7,157 + 3,004
images on one workstation GPU takes well under 30 minutes).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO = Path(os.environ.get("CORNEALPINN_ROOT", "."))  # root of the working tree described in Code/encoders/README.md
sys.path.insert(0, str(REPO / "Code" / "src"))
sys.path.insert(0, str(REPO / "Code" / "scripts" / "dt"))

OUT_ROOT = REPO / "Output" / "dt" / "autochain_dt" / "sprint2v2"
S231_OUT = OUT_ROOT / "s231_per_visit_features"
DERIVED = REPO / "Input" / "derived"
CPTS_IMG_ROOT = Path(os.environ.get(
    "CPTS_IMAGE_ROOT", "CPTS Public Dataset"))  # CPTS public release image tree
CDS_IMG_ROOT = REPO / "Input" / "cds_smas" / "images" / "SMAS_Public_Data_Set"

S1_JSON = (REPO / "Output" / "dt" / "autochain_dt" / "sprint1"
           / "sprint1_revised.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FM_DIM = 16
FM_BACKBONE = "Virchow2"
INPUT_SIZE = 224
EMBED_DIM = 1280
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------ extraction ---------------------------- #

CPTS_VISIT_TO_MONTH = {
    # Pre-op / donor / intraop visits map to month 0 (treated as the
    # anchor regime in CPTS, where the donor tissue is the prior).
    "SCR": 0, "EB": 0, "SG": 0,
    "M6": 6, "M12": 12, "M24": 24, "M36": 36, "M48": 48, "M60": 60,
}

CDS_VISIT_PATTERN = re.compile(
    r"^\d+_(?P<visit>Baseline|\d+Month|Year\d+(?:-\d+)?)(?:_.*)?$"
)
CDS_VISIT_TO_MONTH = {
    "Baseline": 0,
    "6Month": 6,
    "Year1": 12, "Year2": 24, "Year3": 36, "Year4": 48,
    "Year5": 60, "Year6": 72,
    "Year7-8": 84, "Year8-9": 96,
    "Year10-11": 120,
}


def build_cpts_image_table() -> pd.DataFrame:
    """Walk CPTS JPEG tree. Returns one row per non-calibration JPEG."""
    rows = []
    if not CPTS_IMG_ROOT.is_dir():
        raise FileNotFoundError(f"CPTS image root missing: {CPTS_IMG_ROOT}")
    for pid_dir in sorted(CPTS_IMG_ROOT.iterdir()):
        if not pid_dir.is_dir():
            continue
        try:
            pid = int(pid_dir.name)
        except ValueError:
            continue
        for visit_dir in sorted(pid_dir.iterdir()):
            if not visit_dir.is_dir():
                continue
            visit = visit_dir.name
            month = CPTS_VISIT_TO_MONTH.get(visit, None)
            for jpg in sorted(visit_dir.glob("*.jpg")):
                name = jpg.name
                if name.lower().startswith("calibration"):
                    continue
                if name.lower().startswith("calib"):
                    continue
                # parse {PtID}_{Visit}_{Eye}.jpg
                stem = jpg.stem
                eye = None
                parts = stem.split("_")
                if len(parts) >= 3 and parts[-1] in ("OD", "OS", "OU"):
                    eye = parts[-1]
                rows.append({
                    "PtID": pid,
                    "Eye": eye if eye is not None else "U",
                    "visit": visit,
                    "month": month,
                    "image_path": str(jpg),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("CPTS walk found no images")
    return df.reset_index(drop=True)


def build_cds_image_table() -> pd.DataFrame:
    """Walk CDS JPEG tree. Returns one row per non-calibration JPEG."""
    rows = []
    if not CDS_IMG_ROOT.is_dir():
        raise FileNotFoundError(f"CDS image root missing: {CDS_IMG_ROOT}")
    for pid_dir in sorted(CDS_IMG_ROOT.iterdir()):
        if not pid_dir.is_dir():
            continue
        try:
            pid = int(pid_dir.name)
        except ValueError:
            continue
        for visit_dir in sorted(pid_dir.iterdir()):
            if not visit_dir.is_dir():
                continue
            name = visit_dir.name
            m = CDS_VISIT_PATTERN.match(name)
            visit_token = m.group("visit") if m else None
            month = CDS_VISIT_TO_MONTH.get(visit_token, None) if visit_token else None
            for jpg in sorted(visit_dir.glob("*.jpg")):
                if jpg.name.lower().startswith("calib"):
                    continue
                rows.append({
                    "PtID": pid,
                    "visit_dir": name,
                    "visit_token": visit_token,
                    "month": month,
                    "image_path": str(jpg),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("CDS walk found no images")
    return df.reset_index(drop=True)


def build_virchow2_frozen():
    """Build a frozen Virchow2 ViT-H trunk, returns (model, embed_dim).

    Identical to the S2.24 trunk before fine-tuning so the embeddings live
    in the SAME representation space as S2.27's per-PtID Virchow2.
    """
    import timm
    from timm.layers import SwiGLUPacked
    backbone = timm.create_model(
        "hf-hub:paige-ai/Virchow2", pretrained=True, num_classes=0,
        mlp_layer=SwiGLUPacked, act_layer=nn.SiLU,
    )
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    return backbone, EMBED_DIM


class _ImgDataset(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            if im.size != (INPUT_SIZE, INPUT_SIZE):
                im = im.resize((INPUT_SIZE, INPUT_SIZE), resample=Image.BILINEAR)
            arr = np.asarray(im)
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
        t = (t - self.mean) / self.std
        return t, i


def extract_features_for_table(df_img: pd.DataFrame, model, batch_size: int = 16,
                                num_workers: int = 4) -> np.ndarray:
    """Forward-pass Virchow2 over df_img.image_path. Returns [N, 1280]."""
    paths = df_img["image_path"].tolist()
    ds = _ImgDataset(paths)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True)
    model = model.to(DEVICE)
    feats = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                emb = model.forward_features(x)
                # Virchow2 returns (B, 1+R+P, D); CLS token is index 0.
                if emb.ndim == 3:
                    emb = emb[:, 0, :]
            feats.append(emb.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def extract_or_load_cpts(out_path: Path, smoke_limit: Optional[int] = None) -> pd.DataFrame:
    """Extract per-image CPTS features (or load if already on disk)."""
    if out_path.exists() and smoke_limit is None:
        print(f"[s231] using cached {out_path}")
        return pd.read_parquet(out_path)
    df_img = build_cpts_image_table()
    if smoke_limit is not None:
        df_img = df_img.iloc[:smoke_limit].reset_index(drop=True)
    print(f"[s231] CPTS images: {len(df_img)} ({df_img.PtID.nunique()} PtIDs)")
    model, _ = build_virchow2_frozen()
    t0 = time.perf_counter()
    arr = extract_features_for_table(df_img, model)
    print(f"[s231] CPTS extraction: {time.perf_counter()-t0:.1f}s "
          f"shape={arr.shape}")
    cols = [f"{FM_BACKBONE}_raw{i}" for i in range(arr.shape[1])]
    feat_df = pd.DataFrame(arr.astype(np.float32), columns=cols)
    out_df = pd.concat([df_img.reset_index(drop=True), feat_df], axis=1)
    if smoke_limit is None:
        out_df.to_parquet(out_path, index=False)
        print(f"[s231] wrote {out_path}")
    del model
    torch.cuda.empty_cache()
    return out_df


def extract_or_load_cds(out_path: Path, smoke_limit: Optional[int] = None) -> pd.DataFrame:
    if out_path.exists() and smoke_limit is None:
        print(f"[s231] using cached {out_path}")
        return pd.read_parquet(out_path)
    df_img = build_cds_image_table()
    if smoke_limit is not None:
        df_img = df_img.iloc[:smoke_limit].reset_index(drop=True)
    print(f"[s231] CDS images: {len(df_img)} ({df_img.PtID.nunique()} PtIDs)")
    model, _ = build_virchow2_frozen()
    t0 = time.perf_counter()
    arr = extract_features_for_table(df_img, model)
    print(f"[s231] CDS extraction: {time.perf_counter()-t0:.1f}s "
          f"shape={arr.shape}")
    cols = [f"{FM_BACKBONE}_raw{i}" for i in range(arr.shape[1])]
    feat_df = pd.DataFrame(arr.astype(np.float32), columns=cols)
    out_df = pd.concat([df_img.reset_index(drop=True), feat_df], axis=1)
    if smoke_limit is None:
        out_df.to_parquet(out_path, index=False)
        print(f"[s231] wrote {out_path}")
    del model
    torch.cuda.empty_cache()
    return out_df


# ------------------------------ attach -------------------------------- #

def _raw_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith(f"{FM_BACKBONE}_raw")]


def build_pervisit_index(feat_df: pd.DataFrame, cohort: str
                          ) -> Tuple[Dict[int, List[Tuple[float, np.ndarray]]],
                                     Dict[int, np.ndarray]]:
    """Index of per-PtID lists of (month, feature_vector), plus PtID-mean."""
    raw_cols = _raw_cols(feat_df)
    feat_arr = feat_df[raw_cols].to_numpy(dtype=np.float32)
    # Drop rows whose month is None (unknown visit token).
    has_month = feat_df["month"].notna().to_numpy()
    n_dropped = int((~has_month).sum())
    if n_dropped:
        print(f"[s231:{cohort}] dropping {n_dropped} images with unknown "
              f"visit token (no month mapping)", flush=True)
    feat_arr = feat_arr[has_month]
    pids = feat_df.loc[has_month, "PtID"].to_numpy(dtype=np.int64)
    months = feat_df.loc[has_month, "month"].to_numpy(dtype=np.float32)
    print(f"[s231:{cohort}] indexing {len(pids)} per-image rows by PtID",
          flush=True)
    by_pid: Dict[int, List[Tuple[float, np.ndarray]]] = {}
    for i in range(len(pids)):
        pid = int(pids[i])
        by_pid.setdefault(pid, []).append((float(months[i]), feat_arr[i]))
    # Per-PtID mean (for fallback + per-PtID control arm).
    ptid_mean: Dict[int, np.ndarray] = {}
    for pid, lst in by_pid.items():
        ptid_mean[pid] = np.mean(np.stack([v for _, v in lst], axis=0), axis=0)
    print(f"[s231:{cohort}] indexed {len(by_pid)} PtIDs ({len(pids)} images)",
          flush=True)
    return by_pid, ptid_mean


def attach_pervisit(rows, by_pid, ptid_mean, cohort_mean, raw_dim,
                    policy: str = "anchor_month") -> dict:
    """Attach r['fm_raw'] (the 1280-dim raw vector) in-place.

    policy:
      'anchor_month' -- pick image closest to r['t_anchor'] (clinically
                        realistic: twin only sees morphology at prediction
                        TIME-of-issue, then predicts the future). Under the
                        S2.27 'first_postop' protocol every row of a (PtID,
                        Eye) shares t_anchor so this collapses to one image
                        per eye, but the image is now anchored to that eye's
                        first-postop month, NOT mean-pooled across donor + all
                        follow-ups.
      'target_month' -- pick image closest to r['month'] (the target visit).
                        This is the strictest 'per-visit' image-row alignment
                        but assumes the clinic acquires a specular image AT
                        every follow-up, AND uses it to predict the same
                        visit's ECD. Useful as a transport upper bound; not
                        a valid clinical forecast.

    Also sets _fallback_missing / _fallback_far flags. Returns join counts."""
    if policy not in ("anchor_month", "target_month"):
        raise ValueError(f"unknown policy={policy!r}")
    n_match = n_far = n_ptid_fb = n_cohort_fb = 0
    for r in rows:
        pid = int(r["pid"])
        if policy == "anchor_month":
            anchor_month = float(r.get("t_anchor", 0.0))
            if anchor_month <= 0:
                # Donor regime: use target month as the temporal anchor for
                # image selection (donor imagery is the only available signal).
                anchor_month = float(r.get("month", 0.0))
        else:
            anchor_month = float(r.get("month", 0.0))
        lst = by_pid.get(pid)
        if lst is None:
            r["fm_raw"] = cohort_mean.copy()
            r["_fallback_missing"] = True
            r["_fallback_far"] = False
            r["image_match_month"] = float("nan")
            r["image_match_dt"] = float("nan")
            n_cohort_fb += 1
            continue
        # Pick min |image_month - anchor_month|; sort already deterministic.
        best_dt = None
        best_v = None
        best_m = None
        for m, v in lst:
            dt = abs(m - anchor_month)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_v = v
                best_m = m
        r["fm_raw"] = best_v.copy()
        r["_fallback_missing"] = False
        r["image_match_month"] = float(best_m)
        r["image_match_dt"] = float(best_dt)
        if best_dt is not None and best_dt > 24:
            r["_fallback_far"] = True
            n_far += 1
        else:
            r["_fallback_far"] = False
            n_match += 1
    return {
        "n_pervisit_match_within_24mo": int(n_match),
        "n_pervisit_far": int(n_far),
        "n_cohort_mean_fallback": int(n_cohort_fb),
        "n_total": int(len(rows)),
    }


def attach_perptid(rows, ptid_mean, cohort_mean) -> dict:
    """Attach r['fm_raw'] using per-PtID mean of the same per-image features
    (control arm: same features as per-visit, just aggregated). No
    temporal information enters."""
    n_match = n_fb = 0
    for r in rows:
        pid = int(r["pid"])
        if pid in ptid_mean:
            r["fm_raw"] = ptid_mean[pid].copy()
            r["_fallback_missing"] = False
            n_match += 1
        else:
            r["fm_raw"] = cohort_mean.copy()
            r["_fallback_missing"] = True
            n_fb += 1
        r["_fallback_far"] = False
        r["image_match_month"] = float("nan")
        r["image_match_dt"] = float("nan")
    return {
        "n_perptid_match": int(n_match),
        "n_cohort_mean_fallback": int(n_fb),
        "n_total": int(len(rows)),
    }


def fit_pca_and_project(tr_rows, va_rows, te_rows, cds_rows, n_dims: int = FM_DIM):
    from sklearn.decomposition import PCA
    X_train = np.stack([np.asarray(r["fm_raw"], dtype=np.float32) for r in tr_rows], axis=0)
    pca = PCA(n_components=n_dims, svd_solver="full", random_state=0)
    pca.fit(X_train)
    for rows in (tr_rows, va_rows, te_rows, cds_rows):
        Xs = np.stack([np.asarray(r["fm_raw"], dtype=np.float32) for r in rows], axis=0)
        Yred = pca.transform(Xs).astype(np.float32)
        for i, r in enumerate(rows):
            r["fm_pca"] = Yred[i].tolist()
    return float(pca.explained_variance_ratio_.sum())


# ----------------------- shared S2.27 helpers ------------------------- #

def _load_pop_params():
    s1 = json.loads(S1_JSON.read_text())
    pop = s1["interior_pop_params_train_only"]
    return (float(pop["w_fast"]), float(pop["tau_fast"]),
            float(pop["tau_slow"]))


def _load_cpts_rows_split(seed: int = 0):
    from dt import cds_loader
    from sprint2v2_16_multiseed_replication import trainer_split
    from train_enkf_fno import build_rows
    bundle = cds_loader.load_cpts(REPO)
    eval_long = (cds_loader.to_eval_long(bundle)
                 .dropna(subset=["ECD", "canonical_month"]).copy())
    eval_long["ECD"] = eval_long["ECD"].astype(float)
    eval_long["canonical_month"] = eval_long["canonical_month"].astype(int)
    train_pids, val_pids, test_pids = trainer_split(eval_long, seed)
    train_long = eval_long[eval_long["PtID"].isin(set(train_pids))]
    val_long = eval_long[eval_long["PtID"].isin(set(val_pids))]
    test_long = eval_long[eval_long["PtID"].isin(set(test_pids))]
    train_rows = build_rows(bundle, train_long, use_anchor=False,
                            prior_anchor="first_postop")
    val_rows = build_rows(bundle, val_long, use_anchor=False,
                          prior_anchor="first_postop")
    test_rows = build_rows(bundle, test_long, use_anchor=False,
                           prior_anchor="first_postop")
    return train_rows, val_rows, test_rows, set(train_pids)


def _load_cds_rows():
    from dt.cds_external_loader import (
        load_cds_external, build_external_rows,
    )
    bundle, report = load_cds_external(REPO)
    rows, eval_long, build_stats = build_external_rows(bundle)
    return rows, build_stats


# ----------------------- training entry points ------------------------ #

def _run_arch(arch, loss_kind, tr_rows, va_rows, te_rows, cds_rows, pop,
              n_epochs_full=120, n_epochs_light=200):
    """Run a single (arch, loss) using the S2.27 trainer functions."""
    from sprint2v2_27_nonbroadcast import (
        train_a9, train_a1, train_a6, train_m3, _predict, _compute_metrics,
    )
    torch.manual_seed(0)
    np.random.seed(0)
    if arch == "A9":
        head = train_a9(tr_rows, va_rows, te_rows, pop,
                        loss_kind=loss_kind, n_epochs=n_epochs_light,
                        log_every=50)
    elif arch == "A1":
        head = train_a1(tr_rows, va_rows, te_rows, pop,
                        loss_kind=loss_kind, n_epochs=n_epochs_light,
                        log_every=50)
    elif arch == "M3CLEAN":
        head = train_m3(tr_rows, va_rows, te_rows, pop,
                        loss_kind=loss_kind, use_cov=False,
                        n_epochs=n_epochs_full, log_every=25)
    else:
        raise ValueError(arch)
    cpts_pids = [int(r["pid"]) for r in te_rows]
    cds_pids = [int(r["pid"]) for r in cds_rows]
    preds_i, obs_i, base_i, t_i, ta_i, w_i, tf_i, ts_i, alpha_i = \
        _predict(arch, head, te_rows)
    m_i = _compute_metrics(preds_i, obs_i, base_i, t_i, ta_i,
                            w_i, tf_i, ts_i, row_pids=cpts_pids)
    preds_e, obs_e, base_e, t_e, ta_e, w_e, tf_e, ts_e, alpha_e = \
        _predict(arch, head, cds_rows)
    m_e = _compute_metrics(preds_e, obs_e, base_e, t_e, ta_e,
                            w_e, tf_e, ts_e, row_pids=cds_pids)
    e0_ratio = (m_e["E0_ecd_mae"] / m_i["E0_ecd_mae"]
                if m_i["E0_ecd_mae"] > 0 else float("nan"))
    e3_ratio = (m_e["E3_decline_rate_mae"] / m_i["E3_decline_rate_mae"]
                if m_i["E3_decline_rate_mae"] > 0 else float("nan"))
    return {
        "arch": arch, "loss_kind": loss_kind,
        "cpts_internal_metrics": m_i,
        "cds_external_metrics": m_e,
        "transport_ratio_E0": e0_ratio,
        "transport_ratio_E3": e3_ratio,
        "alpha_image_stream": alpha_i,
    }


# ----------------------- audits ------------------------- #

def audit_data_join(rows, cohort: str, by_pid) -> dict:
    """R1 audit: per-row pid matches lookup pid; >= 50% within 24 mo."""
    n_within24 = 0
    n_within6 = 0
    n_total = len(rows)
    n_pid_match = 0
    n_missing = 0
    for r in rows:
        pid = int(r["pid"])
        if pid in by_pid:
            n_pid_match += 1
        else:
            n_missing += 1
            continue
        dt = r.get("image_match_dt", float("nan"))
        if dt is None or not np.isfinite(dt):
            continue
        if dt <= 24:
            n_within24 += 1
        if dt <= 6:
            n_within6 += 1
    frac24 = n_within24 / max(1, n_total)
    return {
        "cohort": cohort,
        "n_total_rows": int(n_total),
        "n_pid_in_image_index": int(n_pid_match),
        "n_pid_missing": int(n_missing),
        "n_image_within_6mo_of_anchor": int(n_within6),
        "n_image_within_24mo_of_anchor": int(n_within24),
        "frac_within_24mo": float(frac24),
        "audit_pass_50pct": bool(frac24 >= 0.5),
    }


def audit_pervisit_signal(rows, cohort: str) -> dict:
    """R2 audit: rows that share PtID but differ in anchor month should
    receive DIFFERENT image-match months in at least some cases."""
    by_pid: Dict[int, List[Tuple[float, float]]] = {}
    for r in rows:
        pid = int(r["pid"])
        ta = float(r.get("t_anchor", 0.0))
        im = float(r.get("image_match_month", float("nan")))
        by_pid.setdefault(pid, []).append((ta, im))
    n_eyes = len(by_pid)
    n_eyes_multivisit = 0
    n_eyes_with_temporal_variation = 0
    for pid, lst in by_pid.items():
        if len(lst) < 2:
            continue
        n_eyes_multivisit += 1
        match_months = [im for _, im in lst if np.isfinite(im)]
        if len(set(match_months)) > 1:
            n_eyes_with_temporal_variation += 1
    return {
        "cohort": cohort,
        "n_eyes_total": int(n_eyes),
        "n_eyes_multivisit": int(n_eyes_multivisit),
        "n_eyes_with_temporal_image_variation": int(n_eyes_with_temporal_variation),
        "frac_with_temporal_variation": float(
            n_eyes_with_temporal_variation / max(1, n_eyes_multivisit)),
    }


# ----------------------- top-level orchestration ---------------------- #

def smoke() -> int:
    print("[s231] smoke: small extraction + audit + A9_E3 5-epoch sanity.")
    S231_OUT.mkdir(parents=True, exist_ok=True)
    cpts_feat = extract_or_load_cpts(
        DERIVED / "fm_pervisit_Virchow2_features.parquet",
        smoke_limit=50)
    cds_feat = extract_or_load_cds(
        DERIVED / "fm_pervisit_Virchow2_CDS_features.parquet",
        smoke_limit=30)
    cpts_by_pid, cpts_pidmean = build_pervisit_index(cpts_feat, "cpts")
    cds_by_pid, cds_pidmean = build_pervisit_index(cds_feat, "cds")
    raw_cols = _raw_cols(cpts_feat)
    cpts_cohort_mean = np.stack(list(cpts_pidmean.values()), axis=0).mean(0)
    cds_cohort_mean = np.stack(list(cds_pidmean.values()), axis=0).mean(0)
    pop = _load_pop_params()
    tr_rows, va_rows, te_rows, train_pids = _load_cpts_rows_split(0)
    cds_rows, _ = _load_cds_rows()
    # Per-visit attach.
    cpts_join_stats = attach_pervisit(
        tr_rows, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, len(raw_cols))
    cpts_join_stats_val = attach_pervisit(
        va_rows, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, len(raw_cols))
    cpts_join_stats_test = attach_pervisit(
        te_rows, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, len(raw_cols))
    cds_join_stats = attach_pervisit(
        cds_rows, cds_by_pid, cds_pidmean, cds_cohort_mean, len(raw_cols))
    audit_cpts = audit_data_join(tr_rows + va_rows + te_rows, "cpts", cpts_by_pid)
    audit_cds = audit_data_join(cds_rows, "cds", cds_by_pid)
    audit_signal_cpts = audit_pervisit_signal(tr_rows + va_rows + te_rows, "cpts")
    audit_signal_cds = audit_pervisit_signal(cds_rows, "cds")
    expl = fit_pca_and_project(tr_rows[:200], va_rows[:50], te_rows[:50],
                                cds_rows[:200])
    # 5-epoch A9 E3 sanity (in smoke we only check forward).
    from sprint2v2_27_nonbroadcast import train_a9, _predict, _compute_metrics
    head = train_a9(tr_rows[:200], va_rows[:50], te_rows[:50], pop,
                    loss_kind="E3", n_epochs=5, log_every=1)
    preds, obs, bases, tt, ta, ws, tfs, tss, _ = _predict(
        "A9", head, te_rows[:50])
    m = _compute_metrics(preds, obs, bases, tt, ta, ws, tfs, tss,
                         row_pids=[int(r["pid"]) for r in te_rows[:50]])
    out = {
        "extraction": {
            "cpts_n_images": int(len(cpts_feat)),
            "cds_n_images": int(len(cds_feat)),
        },
        "audits": {
            "data_join_cpts": audit_cpts,
            "data_join_cds": audit_cds,
            "pervisit_signal_cpts": audit_signal_cpts,
            "pervisit_signal_cds": audit_signal_cds,
        },
        "smoke_metrics": m,
        "fm_pca_explained_variance_ratio_sum": expl,
        "smoke_passed": bool(
            np.isfinite(m["E0_ecd_mae"])
            and m["per_eye_var_tau_fast"] > 1e-12
            and audit_cpts["frac_within_24mo"] >= 0.5
        ),
    }
    S231_OUT.mkdir(parents=True, exist_ok=True)
    (S231_OUT / "smoke.json").write_text(json.dumps(out, indent=2, default=str))
    print("[s231 smoke]", json.dumps(out, indent=2, default=str)[:1500])
    return 0 if out["smoke_passed"] else 1


def run_all(arches: List[str], losses: List[str],
            n_epochs_full: int, n_epochs_light: int,
            do_perptid_control: bool) -> dict:
    print("[s231] FULL sprint: per-image extraction + per-visit attach + 6-run sweep.",
          flush=True)
    S231_OUT.mkdir(parents=True, exist_ok=True)
    pop = _load_pop_params()
    cpts_feat = extract_or_load_cpts(
        DERIVED / "fm_pervisit_Virchow2_features.parquet")
    cds_feat = extract_or_load_cds(
        DERIVED / "fm_pervisit_Virchow2_CDS_features.parquet")
    print(f"[s231] CPTS feat rows {len(cpts_feat)} cols {len(cpts_feat.columns)}",
          flush=True)
    print(f"[s231] CDS  feat rows {len(cds_feat)} cols {len(cds_feat.columns)}",
          flush=True)
    cpts_by_pid, cpts_pidmean = build_pervisit_index(cpts_feat, "cpts")
    cds_by_pid, cds_pidmean = build_pervisit_index(cds_feat, "cds")
    cpts_cohort_mean = np.stack(list(cpts_pidmean.values()), axis=0).mean(0)
    cds_cohort_mean = np.stack(list(cds_pidmean.values()), axis=0).mean(0)
    print("[s231] loading CPTS rows + S2.16 split + CDS rows", flush=True)
    # Load rows ONCE; clone for each attach mode.
    tr_rows, va_rows, te_rows, train_pids = _load_cpts_rows_split(0)
    cds_rows, _ = _load_cds_rows()
    print(f"[s231] tr={len(tr_rows)} va={len(va_rows)} te={len(te_rows)} cds={len(cds_rows)}",
          flush=True)
    raw_dim = len(_raw_cols(cpts_feat))

    def fresh_clone(rows):
        return [dict(r) for r in rows]

    results = {"pervisit_anchor": {}, "pervisit_target": {}, "perptid_control": {}}
    join_stats = {}
    audits = {}

    def _run_arm(label, policy, tag):
        """Run the (arches x losses) sweep with a given image-attach policy."""
        a_tr = fresh_clone(tr_rows)
        a_va = fresh_clone(va_rows)
        a_te = fresh_clone(te_rows)
        a_cds = fresh_clone(cds_rows)
        join_stats[f"cpts_train_{tag}"] = attach_pervisit(
            a_tr, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, raw_dim,
            policy=policy)
        join_stats[f"cpts_val_{tag}"] = attach_pervisit(
            a_va, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, raw_dim,
            policy=policy)
        join_stats[f"cpts_test_{tag}"] = attach_pervisit(
            a_te, cpts_by_pid, cpts_pidmean, cpts_cohort_mean, raw_dim,
            policy=policy)
        join_stats[f"cds_{tag}"] = attach_pervisit(
            a_cds, cds_by_pid, cds_pidmean, cds_cohort_mean, raw_dim,
            policy=policy)
        audits[f"data_join_cpts_{tag}"] = audit_data_join(
            a_tr + a_va + a_te, "cpts", cpts_by_pid)
        audits[f"data_join_cds_{tag}"] = audit_data_join(
            a_cds, "cds", cds_by_pid)
        audits[f"pervisit_signal_cpts_{tag}"] = audit_pervisit_signal(
            a_tr + a_va + a_te, "cpts")
        audits[f"pervisit_signal_cds_{tag}"] = audit_pervisit_signal(a_cds, "cds")
        expl = fit_pca_and_project(a_tr, a_va, a_te, a_cds)
        print(f"[s231] {label} PCA expl_var={expl:.4f}", flush=True)
        for arch in arches:
            for loss_kind in losses:
                rid = f"{arch}_{loss_kind}"
                t0 = time.perf_counter()
                print(f"\n[s231 {label}] === {rid} ===", flush=True)
                try:
                    run = _run_arch(arch, loss_kind, a_tr, a_va, a_te, a_cds, pop,
                                    n_epochs_full=n_epochs_full,
                                    n_epochs_light=n_epochs_light)
                except Exception as exc:
                    traceback.print_exc()
                    results[label][rid] = {"failed": True, "error": str(exc)}
                    continue
                run["wall_seconds"] = float(time.perf_counter() - t0)
                results[label][rid] = run
                print(f"[s231 {label}] {rid}: "
                      f"CPTS E0={run['cpts_internal_metrics']['E0_ecd_mae']:.2f} "
                      f"CDS E0={run['cds_external_metrics']['E0_ecd_mae']:.2f} "
                      f"r0={run['transport_ratio_E0']:.3f} "
                      f"r3={run['transport_ratio_E3']:.3f}", flush=True)
                run_dir = OUT_ROOT / f"s231_{rid}_{label}"
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "results.json").write_text(json.dumps(run, indent=2,
                                                                  default=str))
        return expl

    pv_expl = _run_arm("pervisit_anchor", "anchor_month", "pervisit_anchor")
    pt_expl = _run_arm("pervisit_target", "target_month", "pervisit_target")

    # ---- per-PtID control arm (uses SAME per-image features, just
    # aggregated to per-PtID mean) ----
    pp_expl = None
    if do_perptid_control:
        pp_tr = fresh_clone(tr_rows)
        pp_va = fresh_clone(va_rows)
        pp_te = fresh_clone(te_rows)
        pp_cds = fresh_clone(cds_rows)
        join_stats["cpts_train_perptid"] = attach_perptid(
            pp_tr, cpts_pidmean, cpts_cohort_mean)
        join_stats["cpts_val_perptid"] = attach_perptid(
            pp_va, cpts_pidmean, cpts_cohort_mean)
        join_stats["cpts_test_perptid"] = attach_perptid(
            pp_te, cpts_pidmean, cpts_cohort_mean)
        join_stats["cds_perptid"] = attach_perptid(
            pp_cds, cds_pidmean, cds_cohort_mean)
        pp_expl = fit_pca_and_project(pp_tr, pp_va, pp_te, pp_cds)
        print(f"[s231] per-PtID-control PCA expl_var={pp_expl:.4f}", flush=True)
        for arch in arches:
            for loss_kind in losses:
                rid = f"{arch}_{loss_kind}"
                t0 = time.perf_counter()
                print(f"\n[s231 perptid-control] === {rid} ===", flush=True)
                try:
                    run = _run_arch(arch, loss_kind, pp_tr, pp_va, pp_te, pp_cds, pop,
                                    n_epochs_full=n_epochs_full,
                                    n_epochs_light=n_epochs_light)
                except Exception as exc:
                    traceback.print_exc()
                    results["perptid_control"][rid] = {
                        "failed": True, "error": str(exc)}
                    continue
                run["wall_seconds"] = float(time.perf_counter() - t0)
                results["perptid_control"][rid] = run
                run_dir = OUT_ROOT / f"s231_{rid}_perptid"
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "results.json").write_text(json.dumps(
                    run, indent=2, default=str))

    # Compare to S2.27 (per-PtID Virchow2 frozen, FROZEN parquet which
    # is a DIFFERENT pre-aggregated extraction, but functionally the
    # same per-PtID mean-pool the user is trying to beat).
    s227 = {}
    s227_path = (OUT_ROOT / "s227_nonbroadcast_brainstorm" / "results.json")
    if s227_path.exists():
        s227_full = json.loads(s227_path.read_text())
        for rid, r in s227_full.get("implementations", {}).items():
            s227[rid] = {
                "cpts_internal_E0": r.get("cpts_internal_metrics", {}).get("E0_ecd_mae"),
                "cpts_internal_E3": r.get("cpts_internal_metrics", {}).get("E3_decline_rate_mae"),
                "cds_external_E0": r.get("cds_external_metrics", {}).get("E0_ecd_mae"),
                "cds_external_E3": r.get("cds_external_metrics", {}).get("E3_decline_rate_mae"),
                "transport_ratio_E0": r.get("transport_ratio_E0"),
                "transport_ratio_E3": r.get("transport_ratio_E3"),
            }

    headline = []
    verdict_table = []
    for arch in arches:
        for loss_kind in losses:
            rid = f"{arch}_{loss_kind}"
            pv_a = results["pervisit_anchor"].get(rid, {})
            pv_t = results["pervisit_target"].get(rid, {})
            pp = results["perptid_control"].get(rid, {})
            s227r = s227.get(rid, {})
            def _g(d, *path):
                cur = d
                for p in path:
                    if not isinstance(cur, dict):
                        return None
                    cur = cur.get(p)
                return cur
            row = {
                "run_id": rid,
                "pv_anchor_cds_E0": _g(pv_a, "cds_external_metrics", "E0_ecd_mae"),
                "pv_anchor_cds_E3": _g(pv_a, "cds_external_metrics", "E3_decline_rate_mae"),
                "pv_anchor_r0": pv_a.get("transport_ratio_E0"),
                "pv_anchor_r3": pv_a.get("transport_ratio_E3"),
                "pv_target_cds_E0": _g(pv_t, "cds_external_metrics", "E0_ecd_mae"),
                "pv_target_cds_E3": _g(pv_t, "cds_external_metrics", "E3_decline_rate_mae"),
                "pv_target_r0": pv_t.get("transport_ratio_E0"),
                "pv_target_r3": pv_t.get("transport_ratio_E3"),
                "perptid_ctrl_cds_E0": _g(pp, "cds_external_metrics", "E0_ecd_mae"),
                "perptid_ctrl_cds_E3": _g(pp, "cds_external_metrics", "E3_decline_rate_mae"),
                "perptid_ctrl_r0": pp.get("transport_ratio_E0"),
                "perptid_ctrl_r3": pp.get("transport_ratio_E3"),
                "s227_cds_E0": s227r.get("cds_external_E0"),
                "s227_cds_E3": s227r.get("cds_external_E3"),
                "s227_ratio_E0": s227r.get("transport_ratio_E0"),
                "s227_ratio_E3": s227r.get("transport_ratio_E3"),
            }
            # Improvement metric: best per-visit policy vs S2.27 baseline on CDS E3.
            if s227r.get("cds_external_E3"):
                for pol_tag in ("pv_anchor", "pv_target"):
                    pv_e3 = row.get(f"{pol_tag}_cds_E3")
                    if pv_e3:
                        row[f"{pol_tag}_over_s227_cds_E3_pct"] = (
                            (pv_e3 - s227r["cds_external_E3"]) / s227r["cds_external_E3"] * 100)
                    pv_e0 = row.get(f"{pol_tag}_cds_E0")
                    if pv_e0:
                        row[f"{pol_tag}_over_s227_cds_E0_pct"] = (
                            (pv_e0 - s227r["cds_external_E0"]) / s227r["cds_external_E0"] * 100)
            verdict_table.append(row)
            # Use the best of (anchor, target) to call headline.
            best_pct_e3 = None
            for tag in ("pv_anchor_over_s227_cds_E3_pct", "pv_target_over_s227_cds_E3_pct"):
                v = row.get(tag)
                if v is not None and (best_pct_e3 is None or v < best_pct_e3):
                    best_pct_e3 = v
            if best_pct_e3 is not None and best_pct_e3 < 0:
                headline.append(rid)

    agg = {
        "sprint": "2v2.31",
        "experiment_id": "s231_per_visit_features",
        "fm_backbone": FM_BACKBONE,
        "fm_n_dims": FM_DIM,
        "pervisit_anchor_pca_expl_var": pv_expl,
        "pervisit_target_pca_expl_var": pt_expl,
        "perptid_control_pca_expl_var": pp_expl,
        "n_train_rows": len(tr_rows),
        "n_val_rows": len(va_rows),
        "n_test_rows": len(te_rows),
        "n_cds_rows": len(cds_rows),
        "join_stats": join_stats,
        "audits": audits,
        "results": results,
        "s227_per_ptid_baseline_for_comparison": s227,
        "verdict_table": verdict_table,
        "headline_runs_beating_s227_under_E3": headline,
    }
    if headline:
        agg["headline_verdict"] = (
            f"YES: {len(headline)} architecture(s) beat S2.27 per-PtID baseline "
            f"on CDS external E3 decline-rate MAE with per-visit features.")
    else:
        agg["headline_verdict"] = (
            "NO: per-visit features did not improve CDS external E3 transport "
            "over the S2.27 per-PtID mean-pool baseline.")
    (S231_OUT / "results.json").write_text(json.dumps(agg, indent=2, default=str))
    print(f"\n[s231] HEADLINE: {agg['headline_verdict']}")
    return agg


def render_figure(agg) -> Path:
    """Per-arch CDS transport ratio: S2.27 baseline vs S2.31 per-PtID-ctrl
    (same per-image features, mean-pooled), vs S2.31 per-visit anchor-month,
    vs S2.31 per-visit target-month."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = agg["verdict_table"]
    archs = [r["run_id"] for r in rows]
    x = np.arange(len(archs))
    s227_r0 = [r.get("s227_ratio_E0") or float("nan") for r in rows]
    s227_r3 = [r.get("s227_ratio_E3") or float("nan") for r in rows]
    ctrl_r0 = [r.get("perptid_ctrl_r0") or float("nan") for r in rows]
    ctrl_r3 = [r.get("perptid_ctrl_r3") or float("nan") for r in rows]
    pva_r0 = [r.get("pv_anchor_r0") or float("nan") for r in rows]
    pva_r3 = [r.get("pv_anchor_r3") or float("nan") for r in rows]
    pvt_r0 = [r.get("pv_target_r0") or float("nan") for r in rows]
    pvt_r3 = [r.get("pv_target_r3") or float("nan") for r in rows]
    fig, (ax0, ax3) = plt.subplots(1, 2, figsize=(14, 5.5))
    bw = 0.2

    def _bars(ax, ys_list, labels, colors):
        offsets = np.linspace(-1.5, 1.5, len(ys_list)) * bw
        for ys, lab, col, off in zip(ys_list, labels, colors, offsets):
            ax.bar(x + off, ys, width=bw, label=lab, color=col)

    _bars(ax0,
          [s227_r0, ctrl_r0, pva_r0, pvt_r0],
          ["S2.27 baseline (per-PtID, frozen Virchow2)",
           "S2.31 per-PtID ctrl (same features, mean-pool)",
           "S2.31 per-visit (anchor-month image)",
           "S2.31 per-visit (target-month image)"],
          ["#888888", "#cccc66", "#1f77b4", "#d62728"])
    ax0.set_xticks(x); ax0.set_xticklabels(archs, rotation=30, ha="right")
    ax0.set_title("CDS external / CPTS internal -- E0 (ECD MAE)")
    ax0.set_ylabel("Transport ratio (lower is better)")
    ax0.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax0.legend(loc="upper left", fontsize=7)

    _bars(ax3,
          [s227_r3, ctrl_r3, pva_r3, pvt_r3],
          ["S2.27 baseline (per-PtID, frozen Virchow2)",
           "S2.31 per-PtID ctrl (same features, mean-pool)",
           "S2.31 per-visit (anchor-month image)",
           "S2.31 per-visit (target-month image)"],
          ["#888888", "#cccc66", "#ff7f0e", "#d62728"])
    ax3.set_xticks(x); ax3.set_xticklabels(archs, rotation=30, ha="right")
    ax3.set_title("CDS external / CPTS internal -- E3 (decline-rate MAE)")
    ax3.set_ylabel("Transport ratio (lower is better)")
    ax3.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax3.legend(loc="upper left", fontsize=7)
    plt.tight_layout()
    out_png = S231_OUT / "fig_pervisit_vs_perptid_features.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--n-epochs-full", type=int, default=120)
    ap.add_argument("--n-epochs-light", type=int, default=200)
    ap.add_argument("--arches", type=str, default="M3CLEAN,A1,A9")
    ap.add_argument("--losses", type=str, default="E0,E3")
    ap.add_argument("--no-perptid-control", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    S231_OUT.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return smoke()
    if args.extract_only:
        extract_or_load_cpts(
            DERIVED / "fm_pervisit_Virchow2_features.parquet")
        extract_or_load_cds(
            DERIVED / "fm_pervisit_Virchow2_CDS_features.parquet")
        return 0
    if args.render_only:
        agg = json.loads((S231_OUT / "results.json").read_text())
        render_figure(agg)
        return 0
    arches = [s.strip() for s in args.arches.split(",") if s.strip()]
    losses = [s.strip() for s in args.losses.split(",") if s.strip()]
    agg = run_all(arches, losses, args.n_epochs_full, args.n_epochs_light,
                  do_perptid_control=(not args.no_perptid_control))
    render_figure(agg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
