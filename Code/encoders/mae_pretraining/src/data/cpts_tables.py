"""Parsing for the CPTS Public Dataset: image filenames and the metadata tables.

Everything here is grounded in the verified on-disk CPTS layout, not
assumed. The metadata tables live under
``Protocol/Data Tables - Text Files/`` and are pipe (``|``) delimited.
CPTS text files are cp1252-encoded.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLES_SUBDIR = "Protocol/Data Tables - Text Files"
IMAGES_SUBDIR = "CPTS Public Dataset"
TABLE_ENCODING = "cp1252"

# Files in a timepoint folder that are NOT specular frames.
NON_FRAME_NAMES = {"calibration image.jpg", "thumbs.db"}

PREOP_TIMEPOINTS = {"SCR", "EB", "SG"}          # screening, eye-bank donor, surgery
POSTOP_TIMEPOINTS = {"M6", "M12", "M24", "M36", "M48", "M60"}

# Nominal days-from-surgery per timepoint. Pre-op points are <= 0; the exact
# per-visit day can be refined from CPTSFollowUp.VisitDaysFromSurg where joinable.
TIMEPOINT_NOMINAL_DAYS = {
    "SCR": None, "EB": None, "SG": 0,
    "M6": 182, "M12": 365, "M24": 730, "M36": 1095, "M48": 1460, "M60": 1825,
}


def parse_pipe_table(path: str | Path) -> pd.DataFrame:
    """Read a pipe-delimited CPTS table as strings (no type coercion, no NaN guessing)."""
    return pd.read_csv(
        path, sep="|", dtype=str, encoding=TABLE_ENCODING,
        keep_default_na=False, na_values=[""],
    )


def load_table(tables_dir: str | Path, name: str) -> pd.DataFrame:
    return parse_pipe_table(Path(tables_dir) / name)


def is_frame_file(name: str) -> bool:
    return name.lower().endswith((".jpg", ".png")) and name.lower() not in NON_FRAME_NAMES


def parse_frame_filename(name: str) -> dict | None:
    """``1000_M12_OS.jpg`` -> {pt_id, timepoint, eye}. Also accepts a trailing
    repeat-capture index, ``1000_M12_OS_2.jpg`` (multiple specular frames at one
    visit/eye); the repeat is kept as a distinct frame (frame_id stays unique via
    the filename stem) and supplies the within-visit pairs the test-retest
    repeatability analysis needs. Returns None for non-frames / unrecognized names."""
    if not is_frame_file(name):
        return None
    stem = name[:-4]  # drop .jpg
    parts = stem.split("_")
    if len(parts) == 3:
        pt_id, timepoint, eye = parts
    elif len(parts) == 4 and parts[3].isdigit() and parts[1] in TIMEPOINT_NOMINAL_DAYS:
        # repeat capture: <PtID>_<TP>_<Eye>_<N>; validate TP so we never mis-split a stray name
        pt_id, timepoint, eye = parts[0], parts[1], parts[2]
    else:
        return None
    return {"pt_id": pt_id, "timepoint": timepoint, "eye": eye}
