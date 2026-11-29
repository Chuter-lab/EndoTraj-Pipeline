"""Per-frame physical scale from the CPTS calibration graticule.

Each timepoint folder ships a `Calibration Image.jpg` - a regular grid (graticule)
imaged at the same magnification as that frame. The grid period in pixels gives the
frame's physical scale: with mixed native resolutions across the corpus, two frames
of the same physical field occupy different pixel counts, so the ECD target
(cells/mm^2) is only comparable once frames are normalized to a common scale.

`grid_period_px` returns pixels-per-grid-cell (the relative scale). The absolute
cells/mm^2 conversion additionally needs the graticule's physical cell size (a single
constant from the CPTS protocol); it is not required for training because the ECD
labels (CalcFinalCD / EndoCellDensity) are already absolute - the model only needs
its inputs at a consistent scale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def grid_period_px(gray: np.ndarray) -> float | None:
    """Estimate the graticule period (pixels per grid cell) from a grid image, as the
    first prominent autocorrelation peak of the row- and column-mean profiles.
    Autocorrelation (not raw FFT) is insensitive to the graticule's illumination gradient,
    which otherwise pulls an FFT toward a subharmonic."""
    def period_1d(profile: np.ndarray) -> float | None:
        p = profile.astype(np.float64) - float(profile.mean())
        n = len(p)
        if n < 16:
            return None
        ac = np.correlate(p, p, mode="full")[n - 1:]
        if ac[0] <= 0:
            return None
        ac = ac / ac[0]
        lo, hi = 5, n // 2                  # min/max plausible period
        if hi <= lo + 2:
            return None
        seg = ac[lo:hi]
        peaks = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
        if not peaks:
            return None
        thr = 0.3 * max(seg[i] for i in peaks)
        for i in peaks:
            if seg[i] >= thr:              # first prominent peak = fundamental period
                return float(lo + i)
        return float(lo + peaks[0])

    px = [v for v in (period_1d(gray.mean(axis=0)), period_1d(gray.mean(axis=1))) if v]
    return float(np.mean(px)) if px else None


def calibration_scale(path: str | Path) -> float | None:
    """Pixels-per-graticule-cell for the calibration image at `path`, or None if the
    image is unreadable / too small to estimate."""
    try:
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    except Exception:
        return None
    if gray.ndim != 2 or min(gray.shape) < 16:
        return None
    return grid_period_px(gray)
