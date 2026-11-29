#!/usr/bin/env python3
"""Sprint 2 v2.30: cohort-invariant contrastive pretraining + transport test.

Hypothesis: image features learned via InfoNCE across CPTS + CDS with a
cohort-invariance (gradient-reversal) objective should transport better
than off-the-shelf frozen FM features (Virchow2 / DINOv2_L) when plugged
into the S2.27 winning non-broadcast architectures (M3CLEAN, A1, A9).

Pipeline:
  1. Load CPTS images (cpts_scr_jpeg_cache.h5: 670 64x64x3 uint8 crops,
     keyed by '<PtID>_<Eye>') and CDS images (5982 jpgs under
     Input/cds_smas/images/SMAS_Public_Data_Set/<PtID>/<visit>/*.jpg).
  2. Pretrain a ViT-S/14 DINOv2 backbone with a 2-layer projection head
     (384 -> 512 -> 128) on the union. Loss = NT-Xent (SimCLR / InfoNCE)
     on per-PtID positive pairs + gradient-reversed cohort discriminator
     on the projection embedding so cohort identity is wiped from the
     representation.
  3. Extract per-image CLS embeddings (384-d), aggregate per-PtID by
     mean-pool to match S2.22 / S2.27 protocol, then PCA-reduce to 16
     dims fit on CPTS-train PtIDs only. Swap into S2.27's
     {M3CLEAN, A1, A9} downstream training with loss_kind=E3 (the S2.27
     winners). Report CPTS internal + CDS external MAE under E0 and E3.

The S2.27 / S2.26 M11 anchors:
  * Virchow2 frozen FM -> M3CLEAN_E3 E0 ratio 2.51, E3 ratio 1.38.
  * Virchow2 frozen FM -> M3CLEAN_E3 CPTS per-eye var(tau_fast) 452.21.
  * S2.26 M11 (Virchow2 vs DINOv2_L vs UNI vs BiomedCLIP) all sit at
    CDS MAE ~519.65 under late-fusion. Per-PtID-mean-pool is the
    apples-to-apples comparator here.

Per-eye variance is the deciding diagnostic: if cohort-invariance
collapses the per-eye signal (variance falls below 1e-6 on the
downstream model), the contrastive objective has destroyed the
information we need for transport, and that is the headline finding.

Outputs:
  Output/dt/autochain_dt/sprint2v2/s230_contrastive_invariant/results.json
  Output/dt/autochain_dt/sprint2v2/s230_contrastive_invariant/fig_contrastive_vs_frozen_fm.png
  Output/dt/autochain_dt/sprint2v2/s230_contrastive_invariant/pretrain_log.json
"""
from __future__ import annotations
import argparse
import io
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(os.environ.get("CORNEALPINN_ROOT", "."))  # root of the working tree described in Code/encoders/README.md
sys.path.insert(0, str(REPO / "Code" / "src"))
sys.path.insert(0, str(REPO / "Code" / "scripts" / "dt"))

OUT_DIR = (REPO / "Output" / "dt" / "autochain_dt" / "sprint2v2"
           / "s230_contrastive_invariant")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CPTS_H5 = REPO / "Input" / "derived" / "cpts_scr_jpeg_cache.h5"
CDS_PARQUET_ROOT = str(
    REPO / "Input/cds_smas/images"
    "/SMAS_Public_Data_Set")

# DINOv2 small backbone (already cached at ~/.cache/huggingface/hub/
# models--timm--vit_small_patch14_dinov2.lvd142m).
BACKBONE_HANDLE = "vit_small_patch14_dinov2.lvd142m"
EMBED_DIM = 384            # ViT-S CLS dim
PROJ_DIM = 128             # projection head output for InfoNCE
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Downstream protocol (mirrors S2.27).
FM_DIM = 16                # matches S2.22 / S2.26 / S2.27 PCA basis size


# --------------------------------------------------------------------- #
# image loading utilities                                                #
# --------------------------------------------------------------------- #

def _list_cds_images() -> pd.DataFrame:
    """Return DataFrame [PtID, image_path] for every .jpg under the CDS
    SMAS tree. Per-visit directories are walked; PtID is the parent dir."""
    root = Path(CDS_PARQUET_ROOT)
    rows: List[dict] = []
    for ptid_dir in root.iterdir():
        if not ptid_dir.is_dir():
            continue
        try:
            pid = int(ptid_dir.name)
        except ValueError:
            continue
        for visit_dir in ptid_dir.iterdir():
            if not visit_dir.is_dir():
                continue
            for jpg in visit_dir.glob("*.jpg"):
                rows.append({"PtID": pid, "image_path": str(jpg)})
    return pd.DataFrame(rows)


def _list_cpts_images() -> pd.DataFrame:
    """Return DataFrame [PtID, image_key] for every CPTS crop in the H5
    cache. Keys are formatted '<PtID>_<Eye>'."""
    import h5py
    rows: List[dict] = []
    with h5py.File(CPTS_H5, "r") as h:
        for k in h.keys():
            try:
                pid_str, _eye = k.split("_", 1)
                pid = int(pid_str)
            except ValueError:
                continue
            rows.append({"PtID": pid, "image_key": k})
    return pd.DataFrame(rows)


def _read_cpts_arr(image_key: str) -> np.ndarray:
    import h5py
    with h5py.File(CPTS_H5, "r") as h:
        arr = np.asarray(h[image_key][...])
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        a = (a - a.min()) / max(1e-6, (a.max() - a.min())) * 255.0
        arr = a.astype(np.uint8)
    return arr


def _read_cds_arr(image_path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        arr = np.asarray(im)
    return arr


def _augment_and_normalize(arr_uint8: np.ndarray,
                            train: bool,
                            rng: np.random.Generator) -> torch.Tensor:
    """SimCLR-style augmentation: random crop + flip + brightness +
    Gaussian blur, then resize to INPUT_SIZE and ImageNet-normalize.
    At eval (train=False) we only resize + normalize.

    Returns (3, INPUT_SIZE, INPUT_SIZE) float32 tensor.
    """
    from PIL import Image, ImageFilter
    img = Image.fromarray(arr_uint8)
    if train:
        # Random resized crop.
        w, h = img.size
        scale = float(rng.uniform(0.5, 1.0))
        side = int(min(w, h) * math.sqrt(scale))
        side = max(8, side)
        x0 = int(rng.integers(0, max(1, w - side + 1)))
        y0 = int(rng.integers(0, max(1, h - side + 1)))
        img = img.crop((x0, y0, x0 + side, y0 + side))
        # Random horizontal flip.
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        # Random brightness.
        if rng.random() < 0.8:
            bf = float(rng.uniform(0.7, 1.3))
            arr2 = np.asarray(img).astype(np.float32) * bf
            arr2 = np.clip(arr2, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr2)
        # Random Gaussian blur.
        if rng.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(
                radius=float(rng.uniform(0.3, 1.5))))
    img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    t = torch.from_numpy(arr.transpose(2, 0, 1)).float()
    return t


# --------------------------------------------------------------------- #
# pretrain dataset                                                       #
# --------------------------------------------------------------------- #

class ContrastiveDataset(Dataset):
    """One row per image. __getitem__ returns two augmented views + PtID
    + cohort code (0 = CPTS, 1 = CDS).
    """
    def __init__(self, cpts_df: pd.DataFrame, cds_df: pd.DataFrame,
                  seed: int = 0):
        self.records: List[dict] = []
        for _, r in cpts_df.iterrows():
            self.records.append({"PtID": int(r["PtID"]),
                                  "cohort": 0,
                                  "image_key": str(r["image_key"]),
                                  "image_path": None})
        for _, r in cds_df.iterrows():
            self.records.append({"PtID": int(r["PtID"]),
                                  "cohort": 1,
                                  "image_key": None,
                                  "image_path": str(r["image_path"])})
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def _load(self, rec: dict) -> np.ndarray:
        if rec["cohort"] == 0:
            return _read_cpts_arr(rec["image_key"])
        return _read_cds_arr(rec["image_path"])

    def __getitem__(self, i: int):
        rec = self.records[i]
        arr = self._load(rec)
        # Two independent augmentations.
        view1 = _augment_and_normalize(arr, train=True, rng=self.rng)
        view2 = _augment_and_normalize(arr, train=True, rng=self.rng)
        return {
            "view1": view1,
            "view2": view2,
            "ptid": rec["PtID"],
            "cohort": rec["cohort"],
        }


# --------------------------------------------------------------------- #
# extraction dataset (no augmentation)                                   #
# --------------------------------------------------------------------- #

class ExtractDataset(Dataset):
    def __init__(self, records: List[dict]):
        self.records = records
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i: int):
        rec = self.records[i]
        if rec["cohort"] == 0:
            arr = _read_cpts_arr(rec["image_key"])
        else:
            arr = _read_cds_arr(rec["image_path"])
        t = _augment_and_normalize(arr, train=False, rng=self.rng)
        return {"image": t, "ptid": rec["PtID"], "cohort": rec["cohort"]}


# --------------------------------------------------------------------- #
# model                                                                  #
# --------------------------------------------------------------------- #

class GradReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.lambd * grad_out, None


def grad_reverse(x, lambd: float = 1.0):
    return GradReversal.apply(x, lambd)


class ContrastiveEncoder(nn.Module):
    def __init__(self, freeze_backbone: bool = False):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            BACKBONE_HANDLE, pretrained=True, num_classes=0,
            img_size=INPUT_SIZE, dynamic_img_size=False)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        # 2-layer projection head -> PROJ_DIM.
        self.proj = nn.Sequential(
            nn.Linear(EMBED_DIM, 512),
            nn.GELU(),
            nn.Linear(512, PROJ_DIM),
        )
        # Cohort discriminator on projection embedding.
        self.cohort_disc = nn.Sequential(
            nn.Linear(PROJ_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def encode(self, x):
        feats = self.backbone.forward_features(x)
        if feats.ndim == 3:
            feats = feats[:, 0, :]
        return feats

    def forward(self, x, grl_lambda: float):
        cls = self.encode(x)
        z = F.normalize(self.proj(cls), dim=-1)
        # Adversarial cohort branch through gradient reversal.
        z_rev = grad_reverse(z, grl_lambda)
        cohort_logits = self.cohort_disc(z_rev)
        return cls, z, cohort_logits


# --------------------------------------------------------------------- #
# losses                                                                 #
# --------------------------------------------------------------------- #

def build_contrastive_dinov2s_frozen():
    """Return the trained S2.30 ContrastiveEncoder.backbone with weights loaded
    from Output/dt/autochain_dt/sprint2v2/s230_contrastive_invariant/contrastive_encoder.pt,
    in eval mode with grad disabled, exposing timm forward_features so callers
    (e.g. v10 script 01_extract_features_clean.py) can extract per-image CLS.
    Output dim is 384 (DINOv2-S).
    """
    import torch as _t
    ckpt_path = REPO / "Output/dt/autochain_dt/sprint2v2/s230_contrastive_invariant/contrastive_encoder.pt"
    model = ContrastiveEncoder(freeze_backbone=True)
    if ckpt_path.exists():
        state = _t.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            import sys as _s
            print(f"[build_contrastive_dinov2s_frozen] missing={len(missing)} unexpected={len(unexpected)}", file=_s.stderr)
    else:
        import warnings as _w
        _w.warn(f"contrastive_encoder.pt not found at {ckpt_path}; using random-init backbone")
    model.eval()
    for _p in model.parameters():
        _p.requires_grad_(False)
    device = _t.device("cuda" if _t.cuda.is_available() else "cpu")
    backbone = model.backbone.to(device)
    backbone.eval()
    return backbone


def info_nce_with_ptid_positives(z: torch.Tensor,
                                  ptids: torch.Tensor,
                                  temperature: float = 0.1) -> torch.Tensor:
    """SupCon-style InfoNCE: for each sample i, positives are samples j != i
    with the same PtID; negatives are different PtID.

    z: (N, D) normalized embeddings.
    ptids: (N,) integer PtIDs.
    Returns scalar loss (mean over samples that have >= 1 positive).
    """
    N = z.shape[0]
    sim = z @ z.t() / max(temperature, 1e-6)
    # Mask: self-mask = 0 on diagonal.
    diag = torch.eye(N, dtype=torch.bool, device=z.device)
    sim.masked_fill_(diag, -1e4)
    # Positive mask: same PtID and not self.
    pid = ptids.view(-1, 1)
    pos_mask = (pid == pid.t()) & (~diag)
    # log-softmax denominator over all non-self entries.
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    # For samples with no positives, skip.
    has_pos = pos_mask.any(dim=1)
    if has_pos.sum() == 0:
        return z.sum() * 0.0
    pos_count = pos_mask.sum(dim=1).clamp_min(1)
    mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_count
    loss = -(mean_log_prob_pos[has_pos]).mean()
    return loss


# --------------------------------------------------------------------- #
# pretrain                                                               #
# --------------------------------------------------------------------- #

def pretrain(cpts_df: pd.DataFrame, cds_df: pd.DataFrame,
              n_epochs: int, batch_size: int,
              lr: float, grl_lambda_final: float,
              num_workers: int,
              freeze_backbone: bool) -> Tuple[ContrastiveEncoder, dict]:
    print(f"[s230-pretrain] CPTS images={len(cpts_df)} CDS images={len(cds_df)}")
    ds = ContrastiveDataset(cpts_df, cds_df, seed=0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                         num_workers=num_workers,
                         pin_memory=True, drop_last=True,
                         persistent_workers=(num_workers > 0))
    model = ContrastiveEncoder(freeze_backbone=freeze_backbone).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, n_epochs))
    log: dict = {"epochs": []}
    total_steps = max(1, len(loader) * n_epochs)
    step = 0
    t0 = time.perf_counter()
    for ep in range(1, n_epochs + 1):
        model.train()
        ep_nce = 0.0
        ep_dom = 0.0
        ep_dom_acc = 0.0
        n_b = 0
        for batch in loader:
            v1 = batch["view1"].to(DEVICE, non_blocking=True)
            v2 = batch["view2"].to(DEVICE, non_blocking=True)
            pid = batch["ptid"].to(DEVICE)
            cohort = batch["cohort"].to(DEVICE)
            # GRL lambda ramped from 0 to grl_lambda_final over training.
            p = step / total_steps
            lam = (2.0 / (1.0 + math.exp(-10 * p)) - 1.0) * grl_lambda_final
            x = torch.cat([v1, v2], dim=0)
            ptids_cat = torch.cat([pid, pid], dim=0)
            cohort_cat = torch.cat([cohort, cohort], dim=0)
            _cls, z, cohort_logits = model(x, lam)
            nce = info_nce_with_ptid_positives(z, ptids_cat)
            dom = F.cross_entropy(cohort_logits, cohort_cat)
            loss = nce + dom
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ep_nce += float(nce.detach())
            ep_dom += float(dom.detach())
            with torch.no_grad():
                acc = (cohort_logits.argmax(dim=-1) == cohort_cat).float().mean()
                ep_dom_acc += float(acc)
            n_b += 1
            step += 1
        sched.step()
        rec = {
            "epoch": ep,
            "info_nce": ep_nce / max(1, n_b),
            "cohort_xent": ep_dom / max(1, n_b),
            "cohort_acc": ep_dom_acc / max(1, n_b),
            "grl_lambda_end": lam,
            "lr": sched.get_last_lr()[0],
        }
        log["epochs"].append(rec)
        print(f"  [s230-pretrain] ep {ep}/{n_epochs} "
              f"nce={rec['info_nce']:.4f} "
              f"dom_xent={rec['cohort_xent']:.4f} "
              f"dom_acc={rec['cohort_acc']:.3f} lam={lam:.3f} "
              f"lr={rec['lr']:.2e}")
    log["wall_seconds"] = time.perf_counter() - t0
    return model, log


# --------------------------------------------------------------------- #
# extraction + PCA reduction                                             #
# --------------------------------------------------------------------- #

@torch.no_grad()
def extract_per_image(model: ContrastiveEncoder, records: List[dict],
                        batch_size: int, num_workers: int,
                        which: str = "proj") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-image embeddings.

    which='cls'  : raw backbone CLS (EMBED_DIM = 384).
    which='proj' : projection-head output (PROJ_DIM = 128). This is where
                   the contrastive + cohort-invariance objectives act; the
                   raw CLS is unaffected by either loss when the backbone
                   is frozen. Default 'proj' so frozen-backbone runs
                   actually return contrast-learned features.
    """
    ds = ExtractDataset(records)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)
    model.eval()
    all_emb: List[np.ndarray] = []
    all_pid: List[int] = []
    all_coh: List[int] = []
    for batch in loader:
        x = batch["image"].to(DEVICE, non_blocking=True)
        cls = model.encode(x)
        if which == "proj":
            emb = model.proj(cls)
            emb = F.normalize(emb, dim=-1)
        else:
            emb = cls
        all_emb.append(emb.cpu().numpy())
        all_pid.extend(batch["ptid"].tolist())
        all_coh.extend(batch["cohort"].tolist())
    emb = np.concatenate(all_emb, axis=0)
    return emb, np.asarray(all_pid, dtype=np.int64), np.asarray(all_coh, dtype=np.int64)


def aggregate_per_ptid(emb: np.ndarray, pids: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(emb)
    df.insert(0, "PtID", pids)
    return df.groupby("PtID").mean()


def fit_pca_on_cpts_train(cpts_per: pd.DataFrame,
                           cds_per: pd.DataFrame,
                           train_pids: set,
                           n_dims: int = FM_DIM) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], dict]:
    from sklearn.decomposition import PCA
    train_mask = cpts_per.index.astype(int).isin({int(p) for p in train_pids})
    train_X = cpts_per.loc[train_mask].to_numpy(dtype=np.float32)
    pca = PCA(n_components=n_dims, svd_solver="full", random_state=0)
    pca.fit(train_X)
    cpts_red = pca.transform(cpts_per.to_numpy(dtype=np.float32))
    cds_red = pca.transform(cds_per.to_numpy(dtype=np.float32))
    cpts_dict = {int(pid): cpts_red[i]
                  for i, pid in enumerate(cpts_per.index)}
    cds_dict = {int(pid): cds_red[i]
                 for i, pid in enumerate(cds_per.index)}
    meta = {
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "n_train_ptids_for_pca": int(train_mask.sum()),
        "n_input_dims": int(train_X.shape[1]),
        "n_output_dims": int(n_dims),
    }
    return cpts_dict, cds_dict, meta


# --------------------------------------------------------------------- #
# downstream: reuse S2.27 training functions                             #
# --------------------------------------------------------------------- #

def _attach_fm(rows, fm_dict):
    n_with = 0
    n_missing = 0
    for r in rows:
        pid = int(r["pid"])
        if pid in fm_dict:
            r["fm_pca"] = fm_dict[pid].tolist()
            n_with += 1
        else:
            r["fm_pca"] = [0.0] * FM_DIM
            n_missing += 1
    return n_with, n_missing


def downstream_eval(cpts_dict, cds_dict,
                     archs_losses: List[Tuple[str, str]],
                     n_epochs_full: int,
                     n_epochs_light: int) -> dict:
    """Train and evaluate the requested (arch, loss) combinations using the
    contrastive embeddings as fm_pca, then return the same per-arch metric
    dict that S2.27 emits.
    """
    import sprint2v2_27_nonbroadcast as s227
    pop = s227._load_pop_params()
    tr_rows, va_rows, te_rows, train_pids = s227._load_cpts_rows_split(0)
    cds_rows, _ = s227._load_cds_rows()
    n_tr = _attach_fm(tr_rows, cpts_dict)
    n_va = _attach_fm(va_rows, cpts_dict)
    n_te = _attach_fm(te_rows, cpts_dict)
    n_cds = _attach_fm(cds_rows, cds_dict)
    cpts_pids = [int(r["pid"]) for r in te_rows]
    cds_pids = [int(r["pid"]) for r in cds_rows]
    print(f"[s230-downstream] FM coverage: train={n_tr} val={n_va} "
          f"test={n_te} cds={n_cds}")
    out: dict = {}
    for arch, loss_kind in archs_losses:
        rid = f"{arch}_{loss_kind}"
        print(f"\n[s230-downstream] === {rid} ===")
        torch.manual_seed(0)
        np.random.seed(0)
        try:
            if arch == "A9":
                head = s227.train_a9(tr_rows, va_rows, te_rows, pop,
                                      loss_kind=loss_kind,
                                      n_epochs=n_epochs_light,
                                      log_every=50)
            elif arch == "A1":
                head = s227.train_a1(tr_rows, va_rows, te_rows, pop,
                                      loss_kind=loss_kind,
                                      n_epochs=n_epochs_light,
                                      log_every=50)
            elif arch == "M3CLEAN":
                head = s227.train_m3(tr_rows, va_rows, te_rows, pop,
                                      loss_kind=loss_kind, use_cov=False,
                                      n_epochs=n_epochs_full,
                                      log_every=25)
            else:
                raise ValueError(arch)
        except Exception as exc:
            traceback.print_exc()
            out[rid] = {"failed": True, "error": str(exc)}
            continue
        eff_arch = arch
        (preds_i, obs_i, base_i, t_i, ta_i,
         w_i, tf_i, ts_i, _alpha_i) = s227._predict(eff_arch, head, te_rows)
        m_i = s227._compute_metrics(preds_i, obs_i, base_i, t_i, ta_i,
                                     w_i, tf_i, ts_i, row_pids=cpts_pids)
        (preds_e, obs_e, base_e, t_e, ta_e,
         w_e, tf_e, ts_e, _alpha_e) = s227._predict(eff_arch, head, cds_rows)
        m_e = s227._compute_metrics(preds_e, obs_e, base_e, t_e, ta_e,
                                     w_e, tf_e, ts_e, row_pids=cds_pids)
        e0_r = (m_e["E0_ecd_mae"] / m_i["E0_ecd_mae"]
                 if m_i["E0_ecd_mae"] > 0 else float("nan"))
        e3_r = (m_e["E3_decline_rate_mae"] / m_i["E3_decline_rate_mae"]
                 if m_i["E3_decline_rate_mae"] > 0 else float("nan"))
        out[rid] = {
            "arch": arch,
            "loss_kind": loss_kind,
            "cpts_internal_metrics": m_i,
            "cds_external_metrics": m_e,
            "transport_ratio_E0": e0_r,
            "transport_ratio_E3": e3_r,
            "param_count": int(sum(p.numel() for p in head.parameters())),
        }
        print(f"[s230] {rid}: CPTS E0={m_i['E0_ecd_mae']:.2f} "
              f"CDS E0={m_e['E0_ecd_mae']:.2f} ratio={e0_r:.3f} | "
              f"CPTS E3={m_i['E3_decline_rate_mae']:.3f} "
              f"CDS E3={m_e['E3_decline_rate_mae']:.3f} ratio={e3_r:.3f}")
        print(f"  per-eye var: w={m_i['per_eye_var_w_fast']:.3e} "
              f"tf={m_i['per_eye_var_tau_fast']:.3e} "
              f"ts={m_i['per_eye_var_tau_slow']:.3e} "
              f"pred_norm={m_i['per_eye_var_pred_norm']:.3e}")
    return out


# --------------------------------------------------------------------- #
# figure                                                                 #
# --------------------------------------------------------------------- #

def render_figure(agg: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    impls = agg["downstream_results"]
    archs = [k for k in impls if not impls[k].get("failed")]
    archs.sort()
    e0 = [impls[a]["transport_ratio_E0"] for a in archs]
    e3 = [impls[a]["transport_ratio_E3"] for a in archs]
    # Pull S2.27 / S2.26 anchors from the saved comparison block.
    cmp = agg["frozen_fm_anchors"]
    archs_disp = list(archs)
    e0_anchor = [cmp.get(a, {}).get("transport_ratio_E0", float("nan")) for a in archs]
    e3_anchor = [cmp.get(a, {}).get("transport_ratio_E3", float("nan")) for a in archs]
    x = np.arange(len(archs))
    bw = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].bar(x - bw, e0_anchor, width=bw, label="Virchow2 frozen FM (S2.27)",
                 color="#1f77b4")
    axes[0].bar(x, e0, width=bw, label="Cohort-invariant contrastive (S2.30)",
                 color="#d62728")
    axes[0].axhline(1.0, color="gray", linestyle=":", linewidth=1)
    axes[0].axhline(1.5, color="green", linestyle="--", linewidth=1,
                     label="target ratio = 1.5")
    axes[0].axhline(agg["baselines"]["A4_E0_ratio"], color="orange",
                     linestyle="-.", linewidth=1,
                     label=f"A4 E0 baseline = {agg['baselines']['A4_E0_ratio']:.2f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(archs_disp, rotation=20, ha="right")
    axes[0].set_ylabel("CDS / CPTS transport ratio")
    axes[0].set_title("E0 (ECD absolute MAE) transport")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].bar(x - bw, e3_anchor, width=bw, label="Virchow2 frozen FM (S2.27)",
                 color="#1f77b4")
    axes[1].bar(x, e3, width=bw, label="Cohort-invariant contrastive (S2.30)",
                 color="#d62728")
    axes[1].axhline(1.0, color="gray", linestyle=":", linewidth=1)
    axes[1].axhline(1.5, color="green", linestyle="--", linewidth=1,
                     label="target ratio = 1.5")
    axes[1].axhline(agg["baselines"]["A4_E3_ratio"], color="orange",
                     linestyle="-.", linewidth=1,
                     label=f"A4 E3 baseline = {agg['baselines']['A4_E3_ratio']:.2f}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(archs_disp, rotation=20, ha="right")
    axes[1].set_ylabel("CDS / CPTS transport ratio")
    axes[1].set_title("E3 (decline-rate MAE) transport")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Sprint 2 v2.30: cohort-invariant contrastive vs Virchow2 frozen FM")
    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- #
# main                                                                   #
# --------------------------------------------------------------------- #

# S2.27 anchor numbers for Virchow2 frozen FM (read from per-run results
# at runtime; defaults written here for completeness if files missing).
S227_BASE_DIR = (REPO / "Output" / "dt" / "autochain_dt" / "sprint2v2")


def _read_s227_anchor(arch: str, loss: str) -> dict:
    rid = f"{arch}_{loss}"
    p = S227_BASE_DIR / f"s227_{rid}" / "results.json"
    if not p.is_file():
        return {}
    d = json.loads(p.read_text())
    return {
        "transport_ratio_E0": d.get("transport_ratio_E0"),
        "transport_ratio_E3": d.get("transport_ratio_E3"),
        "cpts_internal_E0": d.get("cpts_internal_metrics", {}).get("E0_ecd_mae"),
        "cpts_internal_E3": d.get("cpts_internal_metrics", {}).get("E3_decline_rate_mae"),
        "cds_external_E0": d.get("cds_external_metrics", {}).get("E0_ecd_mae"),
        "cds_external_E3": d.get("cds_external_metrics", {}).get("E3_decline_rate_mae"),
        "cpts_per_eye_var_tau_fast": (d.get("cpts_internal_metrics", {})
                                       .get("per_eye_var_tau_fast")),
        "cpts_per_eye_var_pred_norm": (d.get("cpts_internal_metrics", {})
                                        .get("per_eye_var_pred_norm")),
    }


def smoke() -> int:
    print("[s230 smoke] 1 pretrain epoch + 1 downstream epoch on M3CLEAN_E3.")
    cpts_df = _list_cpts_images()
    cds_df = _list_cds_images()
    # Subsample for smoke speed.
    cpts_df = cpts_df.sample(n=min(64, len(cpts_df)), random_state=0)
    cds_df = cds_df.sample(n=min(256, len(cds_df)), random_state=0)
    model, plog = pretrain(cpts_df, cds_df, n_epochs=1, batch_size=16,
                            lr=3e-4, grl_lambda_final=0.5,
                            num_workers=2, freeze_backbone=True)
    # Extract on the same tiny sample.
    cpts_records = [{"PtID": int(r["PtID"]), "cohort": 0,
                      "image_key": str(r["image_key"]), "image_path": None}
                     for _, r in cpts_df.iterrows()]
    cds_records = [{"PtID": int(r["PtID"]), "cohort": 1,
                     "image_key": None, "image_path": str(r["image_path"])}
                    for _, r in cds_df.iterrows()]
    emb_cpts, pid_cpts, _ = extract_per_image(model, cpts_records,
                                               batch_size=32, num_workers=2,
                                               which="proj")
    emb_cds, pid_cds, _ = extract_per_image(model, cds_records,
                                             batch_size=32, num_workers=2,
                                             which="proj")
    cpts_per = aggregate_per_ptid(emb_cpts, pid_cpts)
    cds_per = aggregate_per_ptid(emb_cds, pid_cds)
    import sprint2v2_27_nonbroadcast as s227
    _, _, _, train_pids = s227._load_cpts_rows_split(0)
    if len(cpts_per) <= FM_DIM:
        print("[s230 smoke] note: too few CPTS PtIDs in smoke for FM_DIM=16, "
              "using 4 dims.")
        cpts_dict, cds_dict, pca_meta = fit_pca_on_cpts_train(
            cpts_per, cds_per, set(train_pids), n_dims=min(4, len(cpts_per) - 1))
        # zero-pad
        for d in (cpts_dict, cds_dict):
            for k in list(d.keys()):
                v = list(d[k])
                v += [0.0] * (FM_DIM - len(v))
                d[k] = np.asarray(v, dtype=np.float32)
    else:
        cpts_dict, cds_dict, pca_meta = fit_pca_on_cpts_train(
            cpts_per, cds_per, set(train_pids))
    print(f"[s230 smoke] PCA expl_var={pca_meta['explained_variance_ratio_sum']:.4f}")
    # Run only M3CLEAN_E3 with 5 epochs.
    results = downstream_eval(cpts_dict, cds_dict,
                                archs_losses=[("M3CLEAN", "E3")],
                                n_epochs_full=5, n_epochs_light=5)
    out = {
        "smoke_passed": "M3CLEAN_E3" in results and not results["M3CLEAN_E3"].get("failed"),
        "pretrain_log": plog,
        "pca_meta": pca_meta,
        "results": results,
    }
    (OUT_DIR / "smoke.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"[s230 smoke] passed={out['smoke_passed']}")
    return 0 if out["smoke_passed"] else 1


def run_all(args) -> dict:
    print("[s230] FULL run: contrastive pretrain + downstream sweep.")
    cpts_df = _list_cpts_images()
    cds_df = _list_cds_images()
    print(f"[s230] CPTS imgs={len(cpts_df)} ({cpts_df['PtID'].nunique()} PtIDs) "
          f"CDS imgs={len(cds_df)} ({cds_df['PtID'].nunique()} PtIDs)")
    model, plog = pretrain(cpts_df, cds_df,
                            n_epochs=args.pretrain_epochs,
                            batch_size=args.pretrain_batch_size,
                            lr=args.pretrain_lr,
                            grl_lambda_final=args.grl_lambda,
                            num_workers=args.num_workers,
                            freeze_backbone=args.freeze_backbone)
    torch.save(model.state_dict(), OUT_DIR / "contrastive_encoder.pt")
    (OUT_DIR / "pretrain_log.json").write_text(json.dumps(plog, indent=2, default=str))
    # Extract embeddings for ALL CPTS and CDS images.
    cpts_records = [{"PtID": int(r["PtID"]), "cohort": 0,
                      "image_key": str(r["image_key"]), "image_path": None}
                     for _, r in cpts_df.iterrows()]
    cds_records = [{"PtID": int(r["PtID"]), "cohort": 1,
                     "image_key": None, "image_path": str(r["image_path"])}
                    for _, r in cds_df.iterrows()]
    print(f"[s230] extracting CPTS embeddings (which={args.extract_which})...")
    emb_cpts, pid_cpts, _ = extract_per_image(model, cpts_records,
                                               batch_size=args.extract_batch_size,
                                               num_workers=args.num_workers,
                                               which=args.extract_which)
    print(f"[s230] extracting CDS embeddings (which={args.extract_which})...")
    emb_cds, pid_cds, _ = extract_per_image(model, cds_records,
                                             batch_size=args.extract_batch_size,
                                             num_workers=args.num_workers,
                                             which=args.extract_which)
    cpts_per = aggregate_per_ptid(emb_cpts, pid_cpts)
    cds_per = aggregate_per_ptid(emb_cds, pid_cds)
    print(f"[s230] per-PtID CPTS shape={cpts_per.shape} CDS shape={cds_per.shape}")
    import sprint2v2_27_nonbroadcast as s227
    _, _, _, train_pids = s227._load_cpts_rows_split(0)
    cpts_dict, cds_dict, pca_meta = fit_pca_on_cpts_train(
        cpts_per, cds_per, set(train_pids))
    print(f"[s230] PCA expl_var_ratio_sum={pca_meta['explained_variance_ratio_sum']:.4f}")
    # Persist embeddings for reproducibility.
    np.savez_compressed(OUT_DIR / "embeddings.npz",
                         cpts_per=cpts_per.to_numpy(dtype=np.float32),
                         cpts_pids=np.asarray(cpts_per.index, dtype=np.int64),
                         cds_per=cds_per.to_numpy(dtype=np.float32),
                         cds_pids=np.asarray(cds_per.index, dtype=np.int64))
    # Downstream sweep.
    archs_losses = [("M3CLEAN", "E0"), ("M3CLEAN", "E3"),
                     ("A1", "E0"), ("A1", "E3"),
                     ("A9", "E0"), ("A9", "E3")]
    results = downstream_eval(cpts_dict, cds_dict,
                                archs_losses=archs_losses,
                                n_epochs_full=args.downstream_epochs_full,
                                n_epochs_light=args.downstream_epochs_light)
    # Frozen-FM (S2.27) anchors for comparison.
    anchors = {}
    for arch in ("M3CLEAN", "A1", "A9"):
        for loss in ("E0", "E3"):
            anchors[f"{arch}_{loss}"] = _read_s227_anchor(arch, loss)
    agg = {
        "sprint": "2v2.30",
        "experiment_id": "s230_contrastive_invariant",
        "headline_question": (
            "Do cohort-invariant contrastive embeddings transport better "
            "than Virchow2 / DINOv2_L frozen FM features?"),
        "backbone": BACKBONE_HANDLE,
        "embed_dim": EMBED_DIM,
        "proj_dim": PROJ_DIM,
        "input_size": INPUT_SIZE,
        "n_fm_dims_after_pca": FM_DIM,
        "extract_which": args.extract_which,
        "pca_meta": pca_meta,
        "pretrain": {
            "n_epochs": args.pretrain_epochs,
            "batch_size": args.pretrain_batch_size,
            "lr": args.pretrain_lr,
            "grl_lambda_final": args.grl_lambda,
            "freeze_backbone": args.freeze_backbone,
            "n_cpts_images": int(len(cpts_df)),
            "n_cds_images": int(len(cds_df)),
            "n_cpts_ptids": int(cpts_df["PtID"].nunique()),
            "n_cds_ptids": int(cds_df["PtID"].nunique()),
            "wall_seconds": plog["wall_seconds"],
            "final_cohort_acc": plog["epochs"][-1]["cohort_acc"],
            "final_info_nce": plog["epochs"][-1]["info_nce"],
        },
        "downstream_results": results,
        "frozen_fm_anchors": anchors,
        "baselines": {
            "A4_E0_ratio": 1.333,
            "A4_E3_ratio": 0.901,
            "S29_FM_E0_ratio": 2.158,
        },
        "fm_pca_explained_variance_ratio_sum": pca_meta["explained_variance_ratio_sum"],
    }
    # Headline verdict.
    table = []
    wins_e0 = 0
    wins_e3 = 0
    collapses = 0
    for rid, r in results.items():
        if r.get("failed"):
            continue
        anc = anchors.get(rid, {})
        new_e0 = r.get("transport_ratio_E0")
        new_e3 = r.get("transport_ratio_E3")
        old_e0 = anc.get("transport_ratio_E0")
        old_e3 = anc.get("transport_ratio_E3")
        var_tf = (r.get("cpts_internal_metrics", {})
                  .get("per_eye_var_tau_fast", 0.0))
        var_pn = (r.get("cpts_internal_metrics", {})
                  .get("per_eye_var_pred_norm", 0.0))
        collapsed = var_tf < 1e-6 and var_pn < 1e-6
        if collapsed:
            collapses += 1
        if old_e0 is not None and new_e0 is not None and new_e0 < old_e0:
            wins_e0 += 1
        if old_e3 is not None and new_e3 is not None and new_e3 < old_e3:
            wins_e3 += 1
        table.append({
            "run_id": rid,
            "new_E0_ratio": new_e0, "frozen_E0_ratio": old_e0,
            "new_E3_ratio": new_e3, "frozen_E3_ratio": old_e3,
            "per_eye_var_tau_fast_cpts": var_tf,
            "per_eye_var_pred_norm_cpts": var_pn,
            "per_eye_signal_preserved": (not collapsed),
        })
    agg["headline_table"] = table
    agg["headline_wins_E0_vs_frozen_FM"] = wins_e0
    agg["headline_wins_E3_vs_frozen_FM"] = wins_e3
    agg["headline_collapsed_per_eye_signal_n"] = collapses
    if wins_e0 + wins_e3 == 0:
        verdict = (
            f"NO: cohort-invariant contrastive embeddings did NOT beat "
            f"Virchow2 frozen FM under either E0 or E3 in any of "
            f"{len(table)} arch-loss runs. Per-eye signal collapsed in "
            f"{collapses}/{len(table)} runs.")
    else:
        verdict = (
            f"PARTIAL: cohort-invariant contrastive beat Virchow2 frozen "
            f"FM in {wins_e0}/{len(table)} E0 runs and "
            f"{wins_e3}/{len(table)} E3 runs. Per-eye signal collapsed in "
            f"{collapses}/{len(table)} runs.")
    agg["headline_verdict"] = verdict
    (OUT_DIR / "results.json").write_text(json.dumps(agg, indent=2,
                                                       default=str))
    print(f"\n[s230] {verdict}")
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--pretrain-batch-size", type=int, default=64)
    ap.add_argument("--pretrain-lr", type=float, default=3e-4)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--freeze-backbone", action="store_true",
                     help="Freeze backbone and train only proj+disc heads "
                          "(matches lightweight DINOv2-Small frozen variant).")
    ap.add_argument("--extract-batch-size", type=int, default=128)
    ap.add_argument("--extract-which", type=str, default="proj",
                     choices=["proj", "cls"],
                     help="proj = projection head output (default); cls = raw backbone CLS.")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--downstream-epochs-full", type=int, default=120,
                     help="M3CLEAN epoch count (S2.27 default)")
    ap.add_argument("--downstream-epochs-light", type=int, default=200,
                     help="A1 / A9 epoch count (S2.27 default)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return smoke()
    if args.render_only:
        agg = json.loads((OUT_DIR / "results.json").read_text())
        render_figure(agg, OUT_DIR / "fig_contrastive_vs_frozen_fm.png")
        print("[s230] wrote figure")
        return 0
    agg = run_all(args)
    render_figure(agg, OUT_DIR / "fig_contrastive_vs_frozen_fm.png")
    print(f"[s230] wrote figure: {OUT_DIR / 'fig_contrastive_vs_frozen_fm.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
