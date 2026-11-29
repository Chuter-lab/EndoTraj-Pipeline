"""Agreement between the FOUR endothelial cell-density readings of the same corneas.

The manuscript argues the grading null may reflect a measurement ceiling. That argument is
currently an assertion. The release can settle it: the same cornea is counted up to four times,
and the readings can be compared directly.

  EBDonor.EndoCellDensity        the eye bank's pre-cut count, the release decision number
  EBDonor.EndoCellDensityRepeat  the SAME bank's immediate repeat count of the SAME cornea
  EBCutting.EndoCellDensity      the bank's post-preparation count
  rc_donor_cd                    the reading centre's independent count from the donor image

The bank-versus-own-repeat comparison is the important one: it bounds the measurement's
reliability without any between-observer or between-method confound.

SENTINEL. EBCutting.EndoCellDensity uses 9999 as a not-done marker. Values at or above 9000 are
dropped rather than averaged in, which would otherwise corrupt every statistic that touches it.
"""
import sys, os, csv, json
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import fusion_survival as FS

D = os.environ.get("CPTS_TABLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Input", "cpts_tables"))
print("CPTSF_IN =", os.environ.get("CPTSF_IN"), flush=True)

def load(fn, cols):
    rows = list(csv.DictReader(open(os.path.join(D, fn), encoding="latin-1"), delimiter="|"))
    out = []
    for r in rows:
        rec = {"PtID": str(r["PtID"]).strip(), "Eye": str(r.get("FormEye", r.get("Eye", ""))).strip()}
        for c in cols:
            v = (r.get(c) or "").strip()
            try: rec[c] = float(v)
            except ValueError: rec[c] = np.nan
        out.append(rec)
    return pd.DataFrame(out).drop_duplicates(subset=["PtID", "Eye"], keep="first")

don = load("EBDonor.txt", ["EndoCellDensity", "EndoCellDensityRepeat"])
cut = load("EBCutting.txt", ["EndoCellDensity"]).rename(columns={"EndoCellDensity": "PostCut"})
SENTINEL = 9000
for df_, col in ((don, "EndoCellDensity"), (don, "EndoCellDensityRepeat"), (cut, "PostCut")):
    n_sent = int((df_[col] >= SENTINEL).sum())
    df_.loc[df_[col] >= SENTINEL, col] = np.nan
    if n_sent: print("  dropped %d sentinel values (>=%d) from %s" % (n_sent, SENTINEL, col), flush=True)

surv = FS.load_survival()
surv["PtID"] = surv["PtID"].astype(str); surv["Eye"] = surv["Eye"].astype(str).str.upper()
don["Eye"] = don["Eye"].str.upper(); cut["Eye"] = cut["Eye"].str.upper()
m = surv[["PtID", "Eye", "rc_donor_cd"]].merge(don, on=["PtID", "Eye"], how="left") \
                                        .merge(cut, on=["PtID", "Eye"], how="left")
print("  release rows: %d" % len(m), flush=True)

def agree(a, b, label):
    ok = m[a].notna() & m[b].notna()
    x, y = m.loc[ok, a].to_numpy(float), m.loc[ok, b].to_numpy(float)
    d = x - y
    r = float(np.corrcoef(x, y)[0, 1])
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    print("  %-42s n=%4d  r=%.3f  bias %+.1f  LoA %+.0f to %+.0f" % (label, ok.sum(), r, bias, lo, hi), flush=True)
    return {"n": int(ok.sum()), "pearson_r": r, "mean_difference": bias,
            "loa_lower": lo, "loa_upper": hi, "sd_difference": sd}

out = {"meta": {"why": "agreement between repeated cell-density readings of the same corneas",
                "sentinel_dropped_at": SENTINEL,
                "note": "the release decision is made on a single one of these numbers"},
       "agreement": {}}
out["agreement"]["bank_vs_reading_centre"] = agree("EndoCellDensity", "rc_donor_cd",
    "bank pre-cut vs reading centre")
out["agreement"]["bank_vs_own_repeat"] = agree("EndoCellDensity", "EndoCellDensityRepeat",
    "bank vs ITS OWN repeat count, same cornea")
out["agreement"]["bank_vs_postcut"] = agree("EndoCellDensity", "PostCut",
    "bank pre-cut vs bank post-cut")

# how often does the release decision flip between readings?
FLOOR = 2300
for a, b, key in (("EndoCellDensity", "rc_donor_cd", "vs_reading_centre"),
                  ("EndoCellDensity", "EndoCellDensityRepeat", "vs_own_repeat")):
    ok = m[a].notna() & m[b].notna()
    above = ok & (m[a] >= FLOOR)
    flip = int((above & (m[b] < FLOOR)).sum())
    out["agreement"]["floor_crossings_" + key] = {
        "floor": FLOOR, "n_above_on_first_reading": int(above.sum()), "n_below_on_second": flip,
        "fraction": flip / max(int(above.sum()), 1)}
    print("  of %d corneas at or above the %d floor on the first reading, %d (%.1f%%) fall below it on the second (%s)"
          % (above.sum(), FLOOR, flip, 100 * flip / max(int(above.sum()), 1), key), flush=True)
json.dump(out, open(os.path.join(str(FS.OUT), "ecd_reliability.json"), "w"), indent=1)
print("RELIABILITY DONE", flush=True)
