"""Emit a per-eye graft-FAILURE-CAUSE table for the post-run cause-specific analysis.

Non-destructive: writes a SEPARATE parquet (cpts_fail_cause.parquet) keyed by
(PtID, Eye); the validated survival table cpts_eye_survival.parquet is NOT touched.
Cause is read from CPTSGraftFailure.GraftFailureCause (clinical-coordinator
adjudicated GraftFailureCauseCCAssess is emitted alongside as a sensitivity).

Cause buckets (verbatim CPTS labels grouped):
  endo   : "Non-rejection graft failure- endothelial decomp"   (biologic target)
  primary: "Primary donor failure" / "Early failure"           (day-1 donor/surgical QC)
  reject : "Graft rejection"
  other  : glaucoma/hypotony, infection, refractive/visual, blunt trauma,
           interface irregularity/opacity, Other
"""
import os
import pathlib
import numpy as np
import pandas as pd

# Same environment variables as build_dataset.py. CPTS_RAW_DIR (or CPTS_TABLES) is the folder of
# pipe-delimited release tables, and CPTS_INPUT_DIR (or CPTSF_IN) is where the tables are written.
_REPO = pathlib.Path(__file__).resolve().parents[2]
RAW = pathlib.Path(os.environ.get("CPTS_RAW_DIR", os.environ.get("CPTS_TABLES", str(_REPO / "Input" / "cpts_tables"))))
OUT = pathlib.Path(os.environ.get("CPTS_INPUT_DIR", os.environ.get("CPTSF_IN", str(_REPO / "Input"))))


def rd(name):
    return pd.read_csv(RAW / f"{name}.txt", sep="|", dtype=str,
                       na_values=["", "NA", "NULL", "."], encoding="latin-1")


def bucket(label):
    s = str(label).strip().lower()
    if "endothelial decomp" in s:
        return "endo"
    if "primary donor failure" in s or s == "early failure":
        return "primary"
    if "rejection" in s:
        return "reject"
    if s in ("nan", "none", ""):
        return np.nan
    return "other"


def build():
    gf = rd("CPTSGraftFailure").copy()
    gf["PtID"] = gf["PtID"].astype(str)
    gf["Eye"] = gf["FormEye"].astype(str).str.strip().str.upper()
    gf["fail_day"] = pd.to_numeric(gf["GraftFailDaysFromSurg"], errors="coerce")
    # one cause row per eye: the earliest recorded failure with a coded cause
    gf = gf.sort_values("fail_day")
    prim = gf.dropna(subset=["GraftFailureCause"]).drop_duplicates(["PtID", "Eye"])
    prim = prim.set_index(["PtID", "Eye"])
    out = pd.DataFrame(index=prim.index)
    out["fail_cause_raw"] = prim["GraftFailureCause"]
    out["fail_cause_cc_raw"] = prim["GraftFailureCauseCCAssess"]
    out["fail_cause"] = prim["GraftFailureCause"].map(bucket)
    out["fail_cause_cc"] = prim["GraftFailureCauseCCAssess"].map(bucket)
    out = out.reset_index()

    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "cpts_fail_cause.parquet"
    out.to_parquet(dest, index=False)
    print("WROTE", dest, "rows", len(out))
    print("\nfail_cause (primary GraftFailureCause) counts:")
    print(out["fail_cause"].value_counts(dropna=False).to_string())
    print("\nfail_cause_cc (coordinator-adjudicated) counts:")
    print(out["fail_cause_cc"].value_counts(dropna=False).to_string())
    return out


if __name__ == "__main__":
    build()
