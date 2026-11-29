"""v10 stripped variant of image_preproc_clean.

Upstream universal cleaning (luminance bbox crop + Telea inpaint of bright
connected components + lossless PNG re-encode) is performed
upstream, before this module runs. This module only applies
the study-side preparation on top of those cleaned PNGs.

Pipeline (in order):
  1. Load image (PNG, may be greyscale or RGB; if RGB, take luminance channel).
  2. Square pad with constant (zero) padding (upstream cleaned images are
     NOT 1:1). Switched from reflection padding 2026-06-14 (P1-C1 from
     the adversarial audit): reflection padding exposed up to about 25
     percent mirrored content to Virchow2 in non-square images and that
     mirrored content carried texture statistics, which the cohort
     classifier could exploit. Constant zero padding is information-free
     and the per-image z-score still excludes pad pixels via the pad
     mask.
  3. Resize to out_size with INTER_AREA.
  4. Per-image z-score over non-pad pixels.
  5. Replicate single channel to 3 channels.
  6. ImageNet mean/std normalization.

Returns (img_tensor, diag_dict). No RNG, byte-deterministic.

Differences from image_preproc_clean.py (v9):
  - dropped: luminance bbox crop (upstream)
  - dropped: Telea bright-text inpaint (upstream)
  - dropped: JPEG q=95 round-trip (replaced upstream with lossless PNG)
  - kept:    pad to square, resize, per-image z-score (with pad mask),
             3-channel replicate, ImageNet normalization
  - changed: zero-pad to square instead of reflection-pad (P1-C1)
  - diagnostics: bbox_* fields replaced with pad_pix_* fields and
                 mean_pixel_intensity_pre_zscore
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError as e:
    raise ImportError(
        "image_preproc_clean_v10 requires opencv-python (cv2). "
        "Install in the cornea_pinn env with: pip install opencv-python-headless"
    ) from e

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class CleanDiagnosticsV10:
    raw_h: int
    raw_w: int
    pad_pix_top: int
    pad_pix_bot: int
    pad_pix_left: int
    pad_pix_right: int
    mean_pixel_intensity_pre_zscore: float
    output_sha256: str

    def to_dict(self) -> dict:
        return {
            "raw_h": int(self.raw_h),
            "raw_w": int(self.raw_w),
            "pad_pix_top": int(self.pad_pix_top),
            "pad_pix_bot": int(self.pad_pix_bot),
            "pad_pix_left": int(self.pad_pix_left),
            "pad_pix_right": int(self.pad_pix_right),
            "mean_pixel_intensity_pre_zscore": float(
                self.mean_pixel_intensity_pre_zscore
            ),
            "output_sha256": self.output_sha256,
        }


def _is_calibration_filename(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith("calib") or "calibration" in name


def _load_luminance(raw_path: Path) -> np.ndarray:
    """Load PNG (or any PIL-readable) and return luminance uint8 ndarray."""
    with Image.open(raw_path) as im:
        # Image.convert("L") computes luminance from RGB if needed and yields
        # a single-channel uint8.
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _square_zero_pad(
    arr: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Constant-zero-pad to square. Returns padded array + (top, bot, left, right).

    Renamed from `_square_reflection_pad` 2026-06-14 (P1-C1). Reflection
    padding exposed mirrored content to the backbone; constant zero
    padding is information-free. The per-image z-score still excludes
    pad pixels via the pad mask so the mean/std are not biased by the
    pad region.
    """
    h, w = arr.shape[:2]
    if h == w:
        return arr, (0, 0, 0, 0)
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bot = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left
    padded = cv2.copyMakeBorder(
        arr, pad_top, pad_bot, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    return padded, (pad_top, pad_bot, pad_left, pad_right)


def _per_image_zscore_with_pad_mask(
    arr_u8: np.ndarray,
    pads: Tuple[int, int, int, int],
    out_size: int,
) -> Tuple[np.ndarray, float]:
    """Per-image z-score over non-pad pixels (post-resize).

    The pads are in the pre-resize coordinate frame, so we scale them to the
    resized frame to construct the valid-region mask. If everything is pad
    (pathological), z-score over the full frame.
    """
    arr = arr_u8.astype(np.float32)
    side_pre = arr_u8.shape[0]  # already squared
    # scale pads from pre-resize to post-resize coords
    scale = out_size / float(side_pre) if side_pre > 0 else 1.0
    pt = int(round(pads[0] * scale))
    pb = int(round(pads[1] * scale))
    pl = int(round(pads[2] * scale))
    pr = int(round(pads[3] * scale))
    h, w = arr.shape
    mask = np.ones((h, w), dtype=bool)
    if pt > 0:
        mask[:pt, :] = False
    if pb > 0:
        mask[h - pb:, :] = False
    if pl > 0:
        mask[:, :pl] = False
    if pr > 0:
        mask[:, w - pr:] = False
    if not mask.any():
        valid = arr
    else:
        valid = arr[mask]
    mu = float(valid.mean())
    sd = float(valid.std())
    if sd < 1e-3:
        sd = 1.0
    return (arr - mu) / sd, mu


def _imagenet_normalize(arr_3ch: np.ndarray) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    return (arr_3ch - mean) / std


def clean(
    raw_path: str | Path,
    out_size: int = 224,
    return_diagnostics: bool = True,
) -> Tuple[np.ndarray, Optional[CleanDiagnosticsV10]]:
    """Study-side prep of an upstream-cleaned specular microscopy image.

    Args:
        raw_path: path to an upstream-cleaned .png (greyscale or RGB).
        out_size: backbone input side (224 for Virchow2 / DINOv2).
        return_diagnostics: if False, returns (array, None).

    Returns:
        (img_tensor, diagnostics) where img_tensor has shape
        (3, out_size, out_size) and dtype float32 in ImageNet-normalized
        space.
    """
    raw_path = Path(raw_path)
    if _is_calibration_filename(raw_path):
        raise ValueError(
            f"refusing to preprocess a calibration image: {raw_path}. "
            "Filter these upstream."
        )

    arr_full = _load_luminance(raw_path)
    raw_h, raw_w = arr_full.shape

    padded, pads = _square_zero_pad(arr_full)
    resized = cv2.resize(
        padded, (out_size, out_size), interpolation=cv2.INTER_AREA,
    )
    zscored, mean_pre = _per_image_zscore_with_pad_mask(resized, pads, out_size)
    three_ch = np.stack([zscored, zscored, zscored], axis=0)
    out = _imagenet_normalize(three_ch).astype(np.float32)

    diag = None
    if return_diagnostics:
        out_hash = hashlib.sha256(out.tobytes()).hexdigest()
        diag = CleanDiagnosticsV10(
            raw_h=raw_h,
            raw_w=raw_w,
            pad_pix_top=pads[0],
            pad_pix_bot=pads[1],
            pad_pix_left=pads[2],
            pad_pix_right=pads[3],
            mean_pixel_intensity_pre_zscore=mean_pre,
            output_sha256=out_hash,
        )
    return out, diag
