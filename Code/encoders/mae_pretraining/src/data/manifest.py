"""Build and load the EndoTraj frame manifest.

The manifest is one row per usable specular frame, joined to CPTS metadata. It is
written to Input/derived/manifest.csv and is the single source of truth that all
training/eval reads from, so Parts 3-4 of the notebook can run without the bulk
imagery. Paths are stored relative to ``scratch_root`` so the manifest is portable
across hosts.

Expected scratch layout (populate scratch_root with local copies of the datasets):
  <scratch_root>/cpts/CPTS Public Dataset/<PtID>/<TP>/<PtID>_<TP>_<Eye>.jpg
  <scratch_root>/cpts/Protocol/Data Tables - Text Files/*.txt
  <scratch_root>/external_specular/data/*.tiff
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.data import cpts_tables as ct
from src.data.calibration import calibration_scale

log = logging.getLogger(__name__)

MANIFEST_COLUMNS = [
    "frame_id", "dataset", "rel_path", "pt_id", "eye", "timepoint",
    "is_donor", "is_preop", "days_from_surgery", "day_is_actual",
    "donor_ecd", "rc_ecd", "rc_quality", "graft_failed", "graft_fail_days",
    "censor_day", "calibration_rel_path", "px_per_cell",
]

EXPECTED_CPTS_SPECULAR = 7157  # verified by direct file count over the CPTS specular tree

# Image timepoint folder -> RCImageSet.ImgVisit (verified against the CPTS metadata
# vocabulary). EB/SG donor/surgery frames have no reading-center ImgVisit and so
# leave rc_ecd null (logged, never fabricated).
TIMEPOINT_TO_IMGVISIT = {
    "SCR": "Pre-Operative",
    "M6": "6 Month Follow-Up", "M12": "12 Month Follow-Up",
    "M24": "24 Month Follow-Up", "M36": "36 Month Follow-Up",
    "M48": "48 Month Follow-Up", "M60": "60 Month Follow-Up",
}
# Post-op timepoint -> CPTSFollowUp.Visit prefix. Visit strings are
# "<prefix> <Eye>" (e.g. "6 Month Follow-Up OD"); the actual VisitDaysFromSurg is
# joined per (PtID, eye) to give exact days-from-surgery (the time-delta basis),
# falling back to the nominal day when a follow-up day is missing.
TIMEPOINT_TO_FOLLOWUP = {
    "M6": "6 Month Follow-Up", "M12": "12 Month Follow-Up",
    "M24": "24 Month Follow-Up", "M36": "36 Month Follow-Up",
    "M48": "48 Month Follow-Up", "M60": "60 Month Follow-Up",
}


def _cpts_frames(scratch_root: Path) -> pd.DataFrame:
    images_root = scratch_root / "cpts" / ct.IMAGES_SUBDIR
    rows, skipped, calib_ppc = [], [], {}  # calib_ppc: calibration path -> pixels-per-cell (parsed once)
    # Case-insensitive (matches the `find -iname` that produced the verified counts).
    for jpg in sorted(p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".png")):
        parsed = ct.parse_frame_filename(jpg.name)
        if parsed is None:
            if jpg.name.lower() not in ct.NON_FRAME_NAMES:  # not calibration: an unexpected name
                skipped.append(jpg.name)
            continue
        calib = jpg.parent / "Calibration Image.jpg"
        calib_rel = str(calib.relative_to(scratch_root)) if calib.exists() else None
        if calib_rel is not None and calib_rel not in calib_ppc:
            calib_ppc[calib_rel] = calibration_scale(calib)  # graticule period in pixels
        rows.append({
            "frame_id": jpg.stem,
            "dataset": "cpts",
            "rel_path": str(jpg.relative_to(scratch_root)),
            "pt_id": parsed["pt_id"],
            "eye": parsed["eye"],
            "timepoint": parsed["timepoint"],
            "is_donor": parsed["timepoint"] == "EB",
            "is_preop": parsed["timepoint"] in ct.PREOP_TIMEPOINTS,
            "days_from_surgery": ct.TIMEPOINT_NOMINAL_DAYS.get(parsed["timepoint"]),
            "day_is_actual": False,  # set True by _join_actual_days on a real follow-up match
            "calibration_rel_path": calib_rel,
            "px_per_cell": calib_ppc.get(calib_rel),  # physical scale from the graticule
        })
    if skipped:
        log.warning("_cpts_frames: %d .jpg skipped with unexpected (non 3-token, non-calibration) "
                    "names - examples: %s", len(skipped), skipped[:5])
    df = pd.DataFrame(rows)
    if len(df) != EXPECTED_CPTS_SPECULAR:
        log.warning("CPTS specular frame count %d != expected %d - investigate before training.",
                    len(df), EXPECTED_CPTS_SPECULAR)
    if len(df):
        log.info("px_per_cell parsed for %d / %d CPTS frames", int(df["px_per_cell"].notna().sum()), len(df))
    return df


def _join_labels(frames: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    frames["donor_ecd"] = pd.NA
    frames["rc_ecd"] = pd.NA
    frames["rc_quality"] = pd.NA
    frames["graft_failed"] = False
    frames["graft_fail_days"] = pd.NA

    # Donor ECD (EBDonor) -> EB-timepoint frames, keyed by PtID + FormEye.
    ebdonor = ct.load_table(tables_dir, "EBDonor.txt")
    dup = int(ebdonor.duplicated(["PtID", "FormEye"]).sum())
    if dup:
        log.warning("EBDonor has %d duplicate (PtID,FormEye) keys; keeping the first per eye.", dup)
    donor = ebdonor.groupby(["PtID", "FormEye"])["EndoCellDensity"].first().to_dict()
    eb = frames["timepoint"] == "EB"
    frames.loc[eb, "donor_ecd"] = [
        donor.get((p, e)) for p, e in zip(frames.loc[eb, "pt_id"], frames.loc[eb, "eye"])
    ]
    n_eb, n_ecd = int(eb.sum()), int(frames.loc[eb, "donor_ecd"].notna().sum())
    log.info("donor_ecd matched: %d / %d EB frames", n_ecd, n_eb)
    if n_eb and n_ecd == 0:
        raise ValueError(
            "EB frames exist but zero donor_ecd matched - likely an EBDonor FormEye/eye "
            "key mismatch. Check before training the ECD head.")
    if n_eb:  # ECD head consumes only EB frames, so report their scale coverage specifically
        eb_ppc = int(frames.loc[eb, "px_per_cell"].notna().sum())
        log.info("EB-donor px_per_cell coverage: %d / %d frames", eb_ppc, n_eb)
        if eb_ppc == 0:
            log.warning("NO EB donor frame has a px_per_cell - ECD scale normalization will be inert.")

    # Graft failure (CPTSGraftFailure) -> all frames of the failing eye.
    gf = ct.load_table(tables_dir, "CPTSGraftFailure.txt")
    dup = int(gf.duplicated(["PtID", "FormEye"]).sum())
    if dup:
        log.warning("CPTSGraftFailure has %d duplicate (PtID,FormEye) keys; keeping the first per eye.", dup)
    fail_days = gf.groupby(["PtID", "FormEye"])["GraftFailDaysFromSurg"].first().to_dict()
    keys = list(zip(frames["pt_id"], frames["eye"]))
    frames["graft_failed"] = [k in fail_days for k in keys]
    frames["graft_fail_days"] = [fail_days.get(k) for k in keys]
    matched_eyes = frames.loc[frames["graft_failed"], ["pt_id", "eye"]].drop_duplicates().shape[0]
    log.info("graft-failure: %d table events, %d eyes matched in frames", len(fail_days), matched_eyes)
    if len(fail_days) and matched_eyes == 0:
        raise ValueError(
            "CPTSGraftFailure has rows but zero matched in frames - likely an eye-key "
            "vocabulary mismatch (filename OD/OS vs table Eye/FormEye). Check before training.")

    # Reading-center ECD (RCImageSet), best-effort by PtID+Eye+ImgVisit.
    rc = ct.load_table(tables_dir, "RCImageSet.txt")
    rc_idx = rc.set_index(["PtID", "Eye", "ImgVisit"])
    matched = 0
    for i, row in frames.iterrows():
        imgvisit = TIMEPOINT_TO_IMGVISIT.get(row["timepoint"])
        if imgvisit is None:
            continue
        key = (row["pt_id"], row["eye"], imgvisit)
        if key in rc_idx.index:
            hit = rc_idx.loc[key]
            hit = hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit
            frames.at[i, "rc_ecd"] = hit["CalcFinalCD"]
            frames.at[i, "rc_quality"] = hit["CalcFinalQuality"]
            matched += 1
    log.info("rc_ecd matched: %d frames (timepoint->ImgVisit map covers %s)",
             matched, sorted(TIMEPOINT_TO_IMGVISIT))
    return frames


def _join_actual_days(frames: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Override post-op nominal days with actual CPTSFollowUp.VisitDaysFromSurg."""
    fu = ct.load_table(tables_dir, "CPTSFollowUp.txt")[["PtID", "Visit", "VisitDaysFromSurg"]].copy()
    fu["days"] = pd.to_numeric(fu["VisitDaysFromSurg"], errors="coerce")
    lut = fu.dropna(subset=["days"]).groupby(["PtID", "Visit"])["days"].min().to_dict()
    postop = int(frames["timepoint"].isin(TIMEPOINT_TO_FOLLOWUP).sum())
    matched = 0
    for tp, prefix in TIMEPOINT_TO_FOLLOWUP.items():
        sel = frames.index[frames["timepoint"] == tp]
        for i in sel:
            d = lut.get((frames.at[i, "pt_id"], f"{prefix} {frames.at[i, 'eye']}"))
            if d is not None:
                frames.at[i, "days_from_surgery"] = int(d)
                frames.at[i, "day_is_actual"] = True
                matched += 1
    rate = matched / postop if postop else 1.0
    log.info("actual days-from-surgery matched: %d / %d post-op frames (%.0f%%)", matched, postop, 100 * rate)
    if postop and rate < 0.5:
        log.warning("LOW actual-day match rate (%.0f%%) - likely a CPTSFollowUp.Visit/FormEye vocabulary "
                    "regression. Post-op frames are falling back to nominal days, which corrupts the "
                    "time-delta token and the forecasting cutoff. Investigate before training.", 100 * rate)
    return frames


def _join_censor_day(frames: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Per-eye clinical censoring day = last CPTSFollowUp.VisitDaysFromSurg for the
    eye (its last clinical contact), so survival censoring sits on the same actual-day
    clock as the failure events - not the last *imaging* day. Falls back to the eye's
    last imaging day where no follow-up record exists."""
    fu = ct.load_table(tables_dir, "CPTSFollowUp.txt")[["PtID", "FormEye", "VisitDaysFromSurg"]].copy()
    fu["days"] = pd.to_numeric(fu["VisitDaysFromSurg"], errors="coerce")
    last_fu = fu.dropna(subset=["days"]).groupby(["PtID", "FormEye"])["days"].max().to_dict()
    frames["censor_day"] = [last_fu.get((p, e)) for p, e in zip(frames["pt_id"], frames["eye"])]
    img_days = pd.to_numeric(frames["days_from_surgery"], errors="coerce")
    img_last = img_days.groupby([frames["pt_id"], frames["eye"]]).transform("max")
    frames["censor_day"] = pd.to_numeric(frames["censor_day"], errors="coerce").fillna(img_last)
    postop_eyes = frames.loc[~frames["is_preop"], ["pt_id", "eye"]].drop_duplicates()
    n_eyes = len(postop_eyes)
    n_fu = sum((p, e) in last_fu for p, e in zip(postop_eyes["pt_id"], postop_eyes["eye"]))
    log.info("censor_day from CPTSFollowUp: %d / %d post-op eyes (rest use last-imaging fallback)", n_fu, n_eyes)
    if n_eyes and n_fu / n_eyes < 0.5:
        log.warning("LOW censor-day follow-up match rate (%.0f%%) - most eyes fall back to last-imaging "
                    "day for censoring. Check the CPTSFollowUp FormEye vocabulary.", 100 * n_fu / n_eyes)
    return frames


def _external_specular_frames(scratch_root: Path) -> pd.DataFrame:
    data_root = scratch_root / "external_specular" / "data"
    rows = []
    for tif in sorted(p for p in data_root.glob("*") if p.is_file() and p.suffix.lower() in (".tiff", ".png")):
        rows.append({
            "frame_id": f"external_specular_{tif.stem}",
            "dataset": "external_specular",
            "rel_path": str(tif.relative_to(scratch_root)),
            "pt_id": None, "eye": None, "timepoint": None,
            "is_donor": False, "is_preop": False, "days_from_surgery": None,
            "day_is_actual": False,
            "donor_ecd": pd.NA, "rc_ecd": pd.NA, "rc_quality": pd.NA,
            "graft_failed": False, "graft_fail_days": pd.NA, "censor_day": pd.NA,
            "calibration_rel_path": None, "px_per_cell": pd.NA,
        })
    return pd.DataFrame(rows)


def build_frame_manifest(scratch_root: str | Path) -> pd.DataFrame:
    scratch_root = Path(scratch_root)
    tables_dir = scratch_root / "cpts" / ct.TABLES_SUBDIR

    cpts = _cpts_frames(scratch_root)
    if not cpts.empty:
        cpts = _join_labels(cpts, tables_dir)
        cpts = _join_actual_days(cpts, tables_dir)
        cpts = _join_censor_day(cpts, tables_dir)
    ext = _external_specular_frames(scratch_root)

    manifest = pd.concat([cpts, ext], ignore_index=True)
    manifest = manifest.reindex(columns=MANIFEST_COLUMNS)
    log.info("manifest: %d frames (cpts=%d, external_specular=%d)", len(manifest), len(cpts), len(ext))
    return manifest


def save_manifest(manifest: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)


def load_manifest(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"pt_id": str, "eye": str, "timepoint": str})
