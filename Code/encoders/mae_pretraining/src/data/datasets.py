"""Torch datasets for Stage-1 (frame MAE) and Stage-2 (longitudinal heads)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

log = logging.getLogger(__name__)


def _default_transform(image_size: int, train: bool) -> transforms.Compose:
    """Frame transform for the SSL MAE and the longitudinal sequence head (these are
    not scale-dependent). The ECD head does NOT use this - it scale-normalizes via the
    calibration graticule (see ECDFrameDataset)."""
    ops = [transforms.Grayscale(num_output_channels=3)]  # specular frames are single-channel
    if train:
        ops += [transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip()]
    else:
        ops += [transforms.Resize(image_size), transforms.CenterCrop(image_size)]
    ops += [transforms.ToTensor()]
    return transforms.Compose(ops)


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("L")


class FrameDataset(Dataset):
    """One specular frame per item, for self-supervised MAE pretraining.

    Defaults to the SSL corpus (``in_ssl == True``), which already excludes the
    held-out test patients.
    """

    def __init__(self, manifest: pd.DataFrame, scratch_root: str | Path,
                 image_size: int = 224, train: bool = True, ssl_only: bool = True):
        self.scratch_root = Path(scratch_root)
        if ssl_only and "in_ssl" not in manifest.columns:
            raise ValueError("manifest has no 'in_ssl' column - run build_splits.py after build_manifest.py.")
        df = manifest[manifest["in_ssl"]] if ssl_only else manifest
        self.frames = df.reset_index(drop=True)
        self.transform = _default_transform(image_size, train)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rel = self.frames.iloc[idx]["rel_path"]
        return self.transform(_load_image(self.scratch_root / rel))


def _scale_to_target(img: Image.Image, ppc, target_ppc: float, size: int) -> Image.Image:
    """Resample so the graticule period (px/cell) equals target_ppc - a common physical
    scale across frames - then center-crop / zero-pad to size x size WITHOUT a further
    scale-changing resize. Falls back to a plain resize when the calibration scale is
    missing (scale not normalized; coverage logged at manifest-build time)."""
    if ppc is not None and ppc == ppc and float(ppc) > 0:
        # Clamp the resample so a mis-estimated graticule period can't trigger an
        # extreme up/downscale (and a multi-megapixel intermediate) before the crop.
        factor = min(max(target_ppc / float(ppc), 0.25), 4.0)
        w, h = img.size
        img = img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BILINEAR)
        w, h = img.size
        if w < size or h < size:
            pw, ph = max(0, size - w), max(0, size - h)
            img = ImageOps.expand(img, (pw // 2, ph // 2, pw - pw // 2, ph - ph // 2), fill=0)
        w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        return img.crop((left, top, left + size, top + size))
    return img.resize((size, size), Image.BILINEAR)


class ECDFrameDataset(Dataset):
    """CPTS frames with an ECD label, for the ECD regression head.

    Two selectable label sources:
      - ``invivo`` (primary): reading-center in-vivo central ECD (``rc_ecd``) on the
        SCR/M6-M60 reading-center frames - the in-DOMAIN target for longitudinal
        post-graft ECD (the ~5.8k-frame in-vivo set).
      - ``donor``: ex-vivo eye-bank donor ECD (``donor_ecd``) on EB-timepoint frames -
        cross-sectional and ex-vivo; kept as an arm and as the source domain for the
        ex-vivo->in-vivo transfer check (train on one source, evaluate on the other).

    ECD is cells/mm^2 and depends on magnification; with mixed native resolutions a
    plain resize distorts it. Each frame is resampled to a common physical scale
    (target_px_per_cell) using its calibration-graticule period from the manifest, then
    cropped/padded to image_size, so cells/mm^2 is comparable across frames.
    """

    _SOURCES = {"donor": "donor_ecd", "invivo": "rc_ecd"}

    def __init__(self, manifest: pd.DataFrame, scratch_root: str | Path,
                 split: str, image_size: int = 224, train: bool = False,
                 target_px_per_cell: float = 42.0, source: str = "invivo"):
        self.scratch_root = Path(scratch_root)
        self.image_size = int(image_size)
        self.target_ppc = float(target_px_per_cell)
        if source not in self._SOURCES:
            raise ValueError(f"ECDFrameDataset source must be one of {list(self._SOURCES)}; got {source!r}")
        if "split" not in manifest.columns:
            raise ValueError("manifest has no 'split' column - run build_splits.py after build_manifest.py.")
        self.source = source
        self.label_col = self._SOURCES[source]
        base = (manifest["dataset"] == "cpts") & (manifest["split"] == split)
        if source == "donor":
            sel = base & manifest["is_donor"]
        else:  # invivo: reading-center ECD frames (non-donor; rc_ecd is populated only there)
            sel = base & manifest["rc_ecd"].notna() & (~manifest["is_donor"])
        df = manifest[sel].copy()
        df[self.label_col] = pd.to_numeric(df[self.label_col], errors="coerce")
        df["px_per_cell"] = pd.to_numeric(df["px_per_cell"], errors="coerce")
        self.frames = df.dropna(subset=[self.label_col]).reset_index(drop=True)
        n_no_scale = int(self.frames["px_per_cell"].isna().sum())
        if n_no_scale:
            log.warning("ECDFrameDataset[%s/%s]: %d / %d frames lack px_per_cell - plain-resized "
                        "(scale NOT normalized, cells/mm^2 distorted for those).",
                        source, split, n_no_scale, len(self.frames))
        # post-resample ops only - no scale-changing resize (that already happened above)
        ops = [transforms.Grayscale(3)] + ([transforms.RandomHorizontalFlip()] if train else []) + [transforms.ToTensor()]
        self.post = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int):
        row = self.frames.iloc[idx]
        img = _load_image(self.scratch_root / row["rel_path"])
        img = _scale_to_target(img, row["px_per_cell"], self.target_ppc, self.image_size)
        return self.post(img), torch.tensor(float(row[self.label_col]), dtype=torch.float32)


class LongitudinalSequenceDataset(Dataset):
    """Super-landmark survival instances for the Stage-2 failure head.

    For each landmark day L (in `landmarks`), an at-risk eye contributes one instance:
    input is the frames in the FIXED window [0, L], outcome is failure within (L, L+H].
    Because the input window is identical for every eye within a landmark, observation-
    window length cannot encode the outcome. Stacking several landmarks (super-landmark)
    uses more of the ~83 events and lets the head see eyes at different post-op times;
    training stratifies the Cox risk set by landmark so each instance's time origin is
    its own L. An eye can appear under multiple landmarks (within-eye correlation),
    which is fine for point estimates but warrants cluster-by-eye standard errors at
    inference. landmarks/horizon_day are research choices - confirm with the analysis plan.
    """

    def __init__(self, manifest: pd.DataFrame, scratch_root: str | Path,
                 split: str, image_size: int = 224, train: bool = False,
                 landmarks=(365.0,), horizon_day: float = 730.0):
        self.scratch_root = Path(scratch_root)
        self.transform = _default_transform(image_size, train)
        self.landmarks = [float(L) for L in landmarks]
        self.horizon_day = float(horizon_day)
        if "split" not in manifest.columns:
            raise ValueError("manifest has no 'split' column - run build_splits.py after build_manifest.py.")
        df = manifest[(manifest["dataset"] == "cpts") & (manifest["split"] == split)
                      & (~manifest["is_preop"])].copy()
        for col in ("days_from_surgery", "graft_fail_days", "censor_day"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["days_from_surgery"])
        # Input frames must sit on the ACTUAL-day clock: a nominal day <= L (whose true
        # imaging date may be > L) would otherwise leak post-landmark imaging into the window.
        da = df["day_is_actual"]
        day_actual = da.astype(str).str.lower().eq("true") if da.dtype == object else da.astype(bool)
        df = df[day_actual].sort_values(["pt_id", "eye", "days_from_surgery"])
        H = self.horizon_day

        self.groups = []  # ((pt_id, eye, L), frame_df, surv_time, surv_event)
        unknown_fail = 0
        for L in self.landmarks:
            sub = df[df["days_from_surgery"] <= L]
            for (pt_id, eye), g in sub.groupby(["pt_id", "eye"]):
                failed = bool(g["graft_failed"].iloc[0])
                fd, cens = g["graft_fail_days"].iloc[0], g["censor_day"].iloc[0]
                has_fd = failed and pd.notna(fd)
                if has_fd and fd <= L:                      # already failed by L: not at risk
                    continue
                # observation boundary: a known failure was under observation through its
                # failure day, so use that (not the last clinical follow-up) to decide at-risk.
                obs_end = float(fd) if has_fd else (float(cens) if pd.notna(cens) else None)
                if obs_end is not None and obs_end < L:     # left observation before L
                    continue
                if failed and not has_fd:                   # known failure, unknown day
                    unknown_fail += 1
                if has_fd and L < fd <= L + H:
                    event, time = 1.0, float(fd)            # event within the horizon
                elif has_fd:                                # fd > L+H: known to survive the horizon
                    event, time = 0.0, L + H                # administrative censoring at the horizon
                else:                                       # never failed / unknown day
                    event, time = 0.0, (min(float(cens), L + H) if pd.notna(cens) else L + H)
                self.groups.append(((pt_id, eye, L), g, time, event))
        if unknown_fail:
            log.warning("LongitudinalSequenceDataset[%s]: %d at-risk failed instances have no "
                        "GraftFailDaysFromSurg and are treated as censored - known events lost.",
                        split, unknown_fail)
        log.info("LongitudinalSequenceDataset[%s] landmarks=%s H=%.0f: %d instances, %d events",
                 split, self.landmarks, H, len(self.groups), int(sum(e for *_, e in self.groups)))

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict:
        (pt_id, eye, landmark), g, surv_time, surv_event = self.groups[idx]
        imgs = torch.stack([self.transform(_load_image(self.scratch_root / r))
                            for r in g["rel_path"]])
        days = g["days_from_surgery"].to_numpy(dtype=np.float32)
        deltas = np.diff(days, prepend=days[0]).astype(np.float32)  # inter-visit gap, days
        return {
            "pt_id": pt_id, "eye": eye, "landmark": float(landmark),
            "frames": imgs,                                  # (T, 3, H, W); all days <= landmark
            "delta_days": torch.from_numpy(deltas),          # (T,)
            "days_from_surgery": torch.from_numpy(days),     # (T,) bounded by the landmark
            "surv_time": float(surv_time),                   # landmark-horizon survival time
            "surv_event": float(surv_event),                 # failure within (L, L+H]
        }


def sequence_collate(batch: list[dict]) -> list[dict]:
    """Sequences have variable length; keep them as a list (per-eye processing)."""
    return batch


def eye_time_event(eye: dict) -> tuple[float, float]:
    """(time, event) for the landmark survival window, precomputed by
    LongitudinalSequenceDataset (event = failure within (L, L+H]; time =
    failure day, or administrative censoring at L+H)."""
    return float(eye["surv_time"]), float(eye["surv_event"])
