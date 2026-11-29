#!/usr/bin/env python3
"""
Universal artifact-removal cleaning pipeline (CPU-only).

Implements per-dataset recipes with three
staged output trees:
  Output/cleaned/<variant>/                 final lossless cleaned corpus
  Output/intermediate/<variant>/<step>/     FULL corpus snapshot at a kept step
                                            (e.g. topography render BEFORE colour loss)
  Output/preprocessing_samples/<variant>/<NN>_<step>/   first 10 images after EACH step

Universal-cleaning principle: remove only non-tissue acquisition artifacts; PRESERVE
native resolution, colour-where-signal, intensity. No resize / grayscale-on-colour /
CLAHE / per-model normalization / split design here (those are study-side).

Steps are generic and parameterized; recipes compose them per dataset. cv2 optional
(inpaint degrades to no-op + warning if absent).
"""
from __future__ import annotations
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

SAMPLE_N = 10
EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# ----------------------------- generic steps -----------------------------
# each step: (arr, ctx) -> arr   (arr is HxW gray or HxWx3 colour, uint8)

def _lum(arr):
    return arr[..., :3].mean(axis=2) if arr.ndim == 3 else arr


def luminance_bbox_crop(arr, ctx, thresh_frac=0.08):
    """Crop the largest active (non-black) rectangle, removing borders and vignette."""
    L = _lum(arr)
    col = L.mean(0); row = L.mean(1)
    cs = np.where(col > thresh_frac * (col.max() + 1e-9))[0]
    rs = np.where(row > thresh_frac * (row.max() + 1e-9))[0]
    if len(cs) == 0 or len(rs) == 0:
        return arr
    return np.ascontiguousarray(arr[rs[0]:rs[-1] + 1, cs[0]:cs[-1] + 1])


def constant_border_crop(arr, ctx, var_thresh=12.0):
    """Crop near-constant outer rows/cols (rendered frames / colorbars / legends
    that hug an edge). Iteratively peels low-variance border lines."""
    L = _lum(arr).astype(np.float32)
    H, W = L.shape
    t, b, l, r = 0, H, 0, W
    while b - t > 8 and L[t, l:r].std() < var_thresh:
        t += 1
    while b - t > 8 and L[b - 1, l:r].std() < var_thresh:
        b -= 1
    while r - l > 8 and L[t:b, l].std() < var_thresh:
        l += 1
    while r - l > 8 and L[t:b, r - 1].std() < var_thresh:
        r -= 1
    return np.ascontiguousarray(arr[t:b, l:r])


def tissue_crop(arr, ctx, black_thr=30, max_black_frac=0.6):
    """Crop to the contiguous tissue region, excluding black UI / annotation panels
    (e.g. the Konan specular right-hand text panel). Uses per-column/row BLACK-pixel
    fraction (unaffected by scattered burnt-in text that defeats a mean-based bbox): tissue
    lines have a low black fraction, the black panel a high one. Keeps the LARGEST
    contiguous low-black span so a stray text column can't re-bridge the panel."""
    L = _lum(arr)

    def longest(idx):
        if len(idx) == 0:
            return None
        best = (int(idx[0]), int(idx[0])); s = p = int(idx[0])
        for k in idx[1:]:
            k = int(k)
            if k == p + 1:
                p = k
            else:
                if p - s > best[1] - best[0]:
                    best = (s, p)
                s = p = k
        if p - s > best[1] - best[0]:
            best = (s, p)
        return best
    # 1) isolate the tissue COLUMNS (left strip); panel columns are mostly black.
    cr = longest(np.where((L < black_thr).mean(axis=0) < max_black_frac)[0])
    if cr is None:
        return arr
    c0, c1 = cr
    # 2) judge ROWS on the tissue columns ONLY (else each full row is ~70% black
    #    panel and gets wrongly dropped -> the 248x50 sliver bug).
    rr = longest(np.where((L[:, c0:c1 + 1] < black_thr).mean(axis=1) < max_black_frac)[0])
    if rr is None:
        return np.ascontiguousarray(arr[:, c0:c1 + 1])
    r0, r1 = rr
    return np.ascontiguousarray(arr[r0:r1 + 1, c0:c1 + 1])


def inpaint_bright(arr, ctx, thresh=235, max_cc_frac=0.005, dilate=3):
    """Telea-inpaint small bright connected components (burnt-in text/logos)."""
    if not HAS_CV2:
        warnings.warn("cv2 absent; inpaint_bright is a no-op.")
        return arr
    L = _lum(arr).astype(np.uint8)
    mask = (L > thresh).astype(np.uint8)
    if mask.sum() == 0:
        return arr
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask); area = L.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= max_cc_frac * area:
            keep[lab == i] = 1
    if keep.sum() == 0:
        return arr
    keep = cv2.dilate(keep, np.ones((dilate, dilate), np.uint8))
    return cv2.inpaint(np.ascontiguousarray(arr.astype(np.uint8)), keep, 3, cv2.INPAINT_TELEA)


def mask_roi_crop(arr, ctx):
    """Crop to the bbox of a provided ROI mask (e.g. eyelid/tarsal plate). The
    mask is resolved per image via ctx['mask_dir'] matched by file STEM. Falls
    back to luminance_bbox_crop when no mask is found."""
    mask_dir = ctx.get("mask_dir")
    stem = Path(ctx["path"]).stem
    mpath = None
    if mask_dir:
        for ext in (".png", ".PNG", ".jpg", ".tif", ".bmp"):
            cand = Path(mask_dir) / (stem + ext)
            if cand.exists():
                mpath = cand; break
    if mpath is None:
        ctx.setdefault("warnings", []).append(f"no ROI mask for {stem}; lum-bbox fallback")
        return luminance_bbox_crop(arr, ctx)
    m = np.asarray(Image.open(mpath).convert("L"))
    if m.shape != _lum(arr).shape:
        m = np.asarray(Image.fromarray(m).resize((arr.shape[1], arr.shape[0]), Image.NEAREST))
    ys, xs = np.where(m > 127)
    if len(xs) == 0:
        return luminance_bbox_crop(arr, ctx)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    return np.ascontiguousarray(arr[y0:y1, x0:x1])


def extract_colorbar_lut(arr, min_len=40):
    """Find a smooth colour-gradient strip (the rendered colorbar) and return it
    as an Nx3 LUT of ordered colours, or None. Heuristic: scan border-ish columns
    and rows for a long run where successive pixels vary smoothly through hue."""
    if arr.ndim != 3:
        return None
    H, W = arr.shape[:2]
    best = None
    for is_col, n, m in ((True, W, H), (False, H, W)):
        for idx in list(range(0, max(1, (W if is_col else H)), max(1, (W if is_col else H) // 24))):
            line = arr[:, idx, :3] if is_col else arr[idx, :, :3]
            line = line.astype(np.float32)
            d = np.abs(np.diff(line, axis=0)).sum(1)
            # a colorbar: long contiguous run of moderate, non-zero, smooth change
            run = (d > 1) & (d < 60)
            if run.sum() > min_len and line.std() > 25:
                seg = line[run.nonzero()[0].min():run.nonzero()[0].max() + 1]
                if best is None or len(seg) > len(best):
                    best = seg
    return None if best is None else np.clip(best, 0, 255).astype(np.uint8)


def decolormap(arr, ctx):
    """Invert the device colour-LUT to a single-channel scalar field. Best-effort:
    extract the rendered colorbar as the LUT, then map each pixel to its nearest
    LUT index (0..255). The intermediate RENDER is preserved upstream via a kept
    step, so this is non-destructive to the archive. If no colorbar is found, logs
    and returns the perceptual luminance as a documented fallback (flagged)."""
    if arr.ndim != 3:
        return arr
    lut = ctx.get("_lut")
    if lut is None:
        lut = extract_colorbar_lut(arr)
        ctx["_lut"] = lut
    flat = arr[..., :3].reshape(-1, 3).astype(np.int16)
    if lut is None:
        ctx.setdefault("warnings", []).append(f"decolormap: no colorbar for {Path(ctx['path']).name}; luminance fallback")
        scalar = _lum(arr).astype(np.uint8)
        return scalar
    L = lut.astype(np.int16)                      # Kx3
    # nearest LUT colour per pixel -> index scaled to 0..255
    d = ((flat[:, None, :] - L[None, :, :]) ** 2).sum(2)   # (P,K)  (chunked below for memory)
    idx = d.argmin(1)
    scalar = (idx.astype(np.float32) / max(1, len(L) - 1) * 255).astype(np.uint8)
    return scalar.reshape(arr.shape[0], arr.shape[1])


def decolormap_chunked(arr, ctx, chunk=200000):
    """Memory-safe decolormap for large maps."""
    if arr.ndim != 3:
        return arr
    lut = ctx.get("_lut") or extract_colorbar_lut(arr)
    ctx["_lut"] = lut
    if lut is None:
        ctx.setdefault("warnings", []).append(f"decolormap: no colorbar for {Path(ctx['path']).name}; luminance fallback")
        return _lum(arr).astype(np.uint8)
    L = lut.astype(np.int16)
    flat = arr[..., :3].reshape(-1, 3).astype(np.int16)
    out = np.empty(flat.shape[0], np.uint8)
    for s in range(0, flat.shape[0], chunk):
        seg = flat[s:s + chunk]
        d = ((seg[:, None, :] - L[None, :, :]) ** 2).sum(2)
        out[s:s + chunk] = (d.argmin(1).astype(np.float32) / max(1, len(L) - 1) * 255).astype(np.uint8)
    return out.reshape(arr.shape[0], arr.shape[1])


STEPS = {
    "luminance_bbox_crop": luminance_bbox_crop,
    "constant_border_crop": constant_border_crop,
    "tissue_crop": tissue_crop,
    "inpaint_bright": inpaint_bright,
    "mask_roi_crop": mask_roi_crop,
    "decolormap": decolormap_chunked,
}

# recipe = ordered list of (step_name, keep_full_intermediate?)
RECIPES = {
    # The external specular set is released pre-cropped to 260x477 grayscale -> lossless re-encode only.
    "external_specular": [],
    "meibography":    [("mask_roi_crop", False), ("inpaint_bright", False)],
    # Topography canonical = crop-to-disc + chrome-masked COLOUR RENDER (preserves
    # colour-as-signal; this IS the "intermediate before colour loss" to keep).
    # De-colormap is HELD as a separate derived pass (needs device LUTs); not run
    # here, to avoid the silent grayscale-on-colour fallback noted in review.
    "topography":     [("luminance_bbox_crop", False), ("constant_border_crop", False)],
    "ivcm_cropmask":  [("luminance_bbox_crop", False), ("inpaint_bright", False)],
    "ivcm_maskonly":  [("inpaint_bright", False)],
    # CPTS / CDS specular (P1 plan, universal layer): luminance bbox crop (black
    # borders) + Telea inpaint of burnt-in PACHY/scale-bar overlays + lossless
    # (kills q-table). Resize-224 + grayscale-3ch-std stay study-side (P1's FM
    # extraction). Cohort-prefix via --name (cpts/cds).
    "specular":       [("tissue_crop", False), ("inpaint_bright", False)],
}


# ----------------------------- driver -----------------------------
def enumerate_files(glob, exclude=None):
    import glob as g
    fs = [Path(p) for p in g.glob(glob, recursive=True)]
    fs = [p for p in fs if p.is_file() and p.suffix.lower() in EXTS]
    if exclude:
        import re
        rx = re.compile(exclude.replace("*", ".*"), re.I)
        fs = [p for p in fs if not rx.search(p.name)]
    return sorted(set(fs))


def save_lossless(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.dtype not in (np.uint8, np.uint16):          # guard odd dtypes (no silent crash)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="PNG", compress_level=4)   # lossless; kills q-table


def load_arr(p):
    """Load preserving intensity; squeeze channel-collapsed RGB (R==G==B) to L so
    grayscale modalities stored as RGB don't get carried as colour (registry: keep
    grayscale native)."""
    im = Image.open(p)
    if im.mode in ("L", "I;16", "I", "F"):
        return np.asarray(im)
    a = np.asarray(im.convert("RGB"))
    if a.ndim == 3 and a.shape[2] >= 3 and \
       np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]):
        return a[..., 0]
    return a


def run(variant, recipe, files, out_root, mask_dir=None, limit=0, resume=True, mantag="", base=None):
    """Unattended-safe: per-image try/except (one bad file won't abort the variant),
    resume (skip already-cleaned), incremental manifest + warning COUNTS (no 50-cap
    truncation), failures quarantined to failed/<variant>/. Shards (mantag) write to
    the SAME cleaned/ dir over disjoint file slices, each with its own manifest."""
    from collections import Counter
    cleaned = out_root / "cleaned" / variant
    inter = out_root / "intermediate" / variant
    samp = out_root / "preprocessing_samples" / variant
    failed = out_root / "failed" / variant
    for d in (cleaned, inter, samp):
        d.mkdir(parents=True, exist_ok=True)
    if limit:
        files = files[:limit]
    manpath = out_root / f"manifest_{variant}{mantag}.json"
    wc = Counter(); n_out = n_fail = n_skip = 0

    def write_manifest(done):
        manpath.write_text(json.dumps({
            "variant": variant, "recipe": [s for s, _ in recipe], "n_in": len(files),
            "n_out": n_out, "n_skip": n_skip, "n_fail": n_fail,
            "warning_counts": dict(wc), "done": done}, indent=2))

    for i, p in enumerate(files):
        try:                                  # output path preserves the input sub-path
            rel = p.relative_to(base).with_suffix("") if base else Path(p.stem)
        except Exception:
            rel = Path(p.stem)                 # collision-proofing: keep relative structure
        outp = (cleaned / rel).with_suffix(".png")
        if resume and outp.exists():
            n_skip += 1; continue
        try:
            arr = load_arr(p)
            ctx = {"path": str(p), "mask_dir": mask_dir, "warnings": []}
            if i < SAMPLE_N:
                save_lossless(arr, (samp / "00_raw" / rel).with_suffix(".png"))
            for j, (step, keep) in enumerate(recipe, 1):
                arr = STEPS[step](arr, ctx)
                if keep:
                    save_lossless(arr, (inter / step / rel).with_suffix(".png"))
                if i < SAMPLE_N:
                    save_lossless(arr, (samp / f"{j:02d}_{step}" / rel).with_suffix(".png"))
            save_lossless(arr, outp)
            n_out += 1
            for w in ctx.get("warnings", []):
                wc[w.split(":")[0][:48]] += 1
        except Exception as e:
            n_fail += 1; wc[f"EXC:{type(e).__name__}"] += 1
            failed.mkdir(parents=True, exist_ok=True)
            (failed / (p.stem + ".txt")).write_text(f"{p}\n{type(e).__name__}: {e}\n")
        if (i + 1) % 2000 == 0:
            write_manifest(False)
            print(f"[{variant}] {i+1}/{len(files)} out={n_out} skip={n_skip} fail={n_fail}", flush=True)
    write_manifest(True)
    print(f"[{variant}] DONE out={n_out} skip={n_skip} fail={n_fail} "
          f"warn_classes={dict(wc)} -> {cleaned}", flush=True)
    return {"variant": variant, "n_out": n_out, "n_skip": n_skip, "n_fail": n_fail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(RECIPES))
    ap.add_argument("--in-glob", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--name", default=None,
                    help="output dir name (default=variant); lets datasets share a recipe (e.g. altimemy/cornorb)")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--limit", type=int, default=0, help="0=all; else cap (smoke)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--shard", default=None, help="I:N -> process files[I::N] (parallel workers, shared cleaned/ dir)")
    a = ap.parse_args()
    files = enumerate_files(a.in_glob, a.exclude)
    if not files:
        print(f"ERROR: no images matched {a.in_glob}", file=sys.stderr); sys.exit(2)
    if not HAS_CV2:
        print("WARNING: cv2 absent -> inpaint steps are no-ops", file=sys.stderr)
    mantag = ""
    if a.shard:
        si, sn = (int(x) for x in a.shard.split(":"))
        files = files[si::sn]; mantag = f"_s{si}of{sn}"
    pre = a.in_glob.split("*")[0]             # collision-proof output naming base
    base = Path(pre.rstrip("/")) if "*" in a.in_glob else Path(a.in_glob)
    run(a.name or a.variant, RECIPES[a.variant], files, Path(a.out_root),
        mask_dir=a.mask_dir, limit=a.limit, resume=not a.no_resume, mantag=mantag, base=base)


if __name__ == "__main__":
    main()
