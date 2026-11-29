"""Where the eye bank's cell-density disagreement comes from, and what the repeat count IS.

Written for the Frontiers revision (reviewer 2, major comment 1, 2026-09-17). The reviewer asked
for the sources of the r = 0.73 bank-versus-repeat variability, the counting method, and the
number of cells evaluated. The release answers all three, and reading the case report form
corrected a claim the submitted manuscript made.

WHAT THE REPEAT COUNT IS. The Donor Information Form's "Repeat Endothelial Cell Density" block is
completed only when the surgeon, not the bank, cuts the tissue (SurgCutTissue = Yes): the bank
re-images and recounts the cornea "as close to shipment as possible" on a NEW image
(CellCountDtRepeat / CellCountTimeRepeat are recorded separately from the first count). The
repeat is therefore the same bank's second reading of the same cornea, days later, on a fresh
image, before shipment. It is NOT a recount of the same image in the same sitting, which is what
the submitted text said. Measured here: the interval between the two counts is 0 to 13 days,
median 5, and only 16 of 343 pairs are same-day.

WHAT THE RELEASE RECORDS ABOUT COUNTING. EBDonor carries CountMeth (Center Method / Variable
Frame / Fixed Frame), NumOfFields and CellCountTotalNum for the first count and for the repeat,
and EBCutting carries the same three for the post-cut count. It carries no coefficient of
variation and no hexagonality for any reading, and RCImageSet carries only CalcFinalCD and
CalcFinalQuality for the reading centre.

POSITIVE CONTROL. The three Table 8 rows (bank vs reading centre, bank vs repeat, bank vs
post-cut) are recomputed here with the same loader conventions as ecd_reliability.py and must
match its JSON to the printed precision; the script refuses to write output if they do not.

    CPTS_TABLES=/path/to/"Data Tables - Text Files" python ecd_reliability_strata.py OUT.json

CPTS_TABLES defaults to Input/cpts_tables under the repository root, the same default as
ecd_reliability.py.
"""
import csv, json, os, sys
import numpy as np

D = os.environ.get("CPTS_TABLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Input", "cpts_tables"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "ecd_reliability_strata.json"
SENTINEL = 9000
FLOOR = 2300


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if x < SENTINEL else np.nan


def rows(fn):
    return list(csv.DictReader(open(os.path.join(D, fn), encoding="latin-1"), delimiter="|"))


def first_per_eye(recs, eyekey):
    out = {}
    for r in recs:
        k = (r["PtID"].strip(), r[eyekey].strip())
        out.setdefault(k, r)
    return out


eb = first_per_eye(rows("EBDonor.txt"), "FormEye")
cut = first_per_eye(rows("EBCutting.txt"), "FormEye")
rc = {}
for r in rows("RCImageSet.txt"):
    if r["ImgVisit"].strip() == "Pre-Operative" and r["CalcFinalQuality"].strip() == "Analyzable":
        k = (r["PtID"].strip(), r["Eye"].strip())
        v = num(r["CalcFinalCD"])
        if not np.isnan(v):
            rc[k] = min(rc.get(k, np.inf), v)   # ecd_reliability.py keeps the lowest analyzable read


def agree(pairs):
    a = np.array([p[0] for p in pairs], float)
    b = np.array([p[1] for p in pairs], float)
    if len(a) < 3:
        return {"n": int(len(a))}
    d = a - b
    sd = d.std(ddof=1)
    return {
        "n": int(len(a)),
        "pearson_r": float(np.corrcoef(a, b)[0, 1]),
        "mean_difference": float(d.mean()),
        "sd_difference": float(sd),
        "loa_lower": float(d.mean() - 1.96 * sd),
        "loa_upper": float(d.mean() + 1.96 * sd),
        "n_first_at_or_above_floor": int((a >= FLOOR).sum()),
        "n_below_floor_on_second_given_first_at_or_above": int(((a >= FLOOR) & (b < FLOOR)).sum()),
    }


def describe(xs):
    xs = np.array([x for x in xs if not np.isnan(x)], float)
    return {"n": int(len(xs)), "median": float(np.median(xs)), "q1": float(np.percentile(xs, 25)),
            "q3": float(np.percentile(xs, 75)), "min": float(xs.min()), "max": float(xs.max()),
            "mean": float(xs.mean())}


def counts(vals):
    c = {}
    for v in vals:
        c[v or "(blank)"] = c.get(v or "(blank)", 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


out = {"meta": {"tables_dir": D, "sentinel_dropped_at": SENTINEL, "floor": FLOOR,
                "n_release_eyes": len(eb)}}

# ---- what the first count, the repeat and the post-cut count are made of ------------------
out["counting"] = {
    "first_count": {
        "method": counts(r["CountMeth"].strip() for r in eb.values()),
        "fields": counts(r["NumOfFields"].strip() for r in eb.values()),
        "cells_counted": describe(num(r["CellCountTotalNum"]) for r in eb.values()),
        "n_exactly_100_cells": sum(1 for r in eb.values() if num(r["CellCountTotalNum"]) == 100),
        "n_under_100_cells": sum(1 for r in eb.values() if num(r["CellCountTotalNum"]) < 100),
    },
    "repeat_count": {
        "present_n": sum(1 for r in eb.values() if not np.isnan(num(r["EndoCellDensityRepeat"]))),
        "surgeon_cut_tissue": counts(r["SurgCutTissue"].strip() for r in eb.values()),
        "crosstab_surgcut_x_repeat_present": counts(
            "SurgCut=%s,repeat=%s" % (r["SurgCutTissue"].strip(),
                                      "yes" if not np.isnan(num(r["EndoCellDensityRepeat"])) else "no")
            for r in eb.values()),
        "method": counts(r["CountMethRepeat"].strip() for r in eb.values()
                         if not np.isnan(num(r["EndoCellDensityRepeat"]))),
        "fields": counts(r["NumOfFieldsRepeat"].strip() for r in eb.values()
                         if not np.isnan(num(r["EndoCellDensityRepeat"]))),
        "cells_counted": describe(num(r["CellCountTotalNumRepeat"]) for r in eb.values()
                                  if not np.isnan(num(r["EndoCellDensityRepeat"]))),
    },
    "post_cut_count": {
        "method": counts(r["CountMeth"].strip() for r in cut.values()),
        "fields": counts(r["NumOfFields"].strip() for r in cut.values()),
        "cells_counted": describe(num(r["CellCountTotalNum"]) for r in cut.values()),
    },
    "fields_absent_from_release": ["coefficient of variation of cell area", "hexagonality",
                                   "reading-centre cells counted", "donor lens status or prior cataract surgery",
                                   "which bank image the reading centre analysed", "technician identity"],
    "sentinel_note": "exactly one EBCutting record is coded 9999 in density, fields and cells; it is the only value dropped by the sentinel rule",
}

# ---- donor characteristics the reviewer named -------------------------------------------------
donor_age = [(num(r["DeathDaysFromEnroll"]) - num(r["BirthDaysFromEnroll"])) / 365.25 for r in eb.values()]
out["donor"] = {
    "age_years": describe(donor_age),
    "diabetes_history": counts(r["HxDiab"].strip() for r in eb.values()),
    "bank_ecd": describe(num(r["EndoCellDensity"]) for r in eb.values()),
    "reading_centre_ecd": describe(rc.values()),
}

# ---- repeat pairs, and what they stratify on ------------------------------------------------
P = []
for k, r in eb.items():
    a, b = num(r["EndoCellDensity"]), num(r["EndoCellDensityRepeat"])
    if np.isnan(a) or np.isnan(b):
        continue
    try:
        gap = int(float(r["CellCountRepeatDaysFromEnroll"])) - int(float(r["CellCountDaysFromEnroll"]))
    except ValueError:
        gap = None
    P.append(dict(a=a, b=b, gap=gap, m1=r["CountMeth"].strip(), m2=r["CountMethRepeat"].strip(),
                  n1=num(r["CellCountTotalNum"]), n2=num(r["CellCountTotalNumRepeat"]),
                  f1=r["NumOfFields"].strip(), f2=r["NumOfFieldsRepeat"].strip()))
gaps = [p["gap"] for p in P if p["gap"] is not None]
rep = {
    "all": agree([(p["a"], p["b"]) for p in P]),
    "interval_days": describe(np.array(gaps, float)),
    "n_same_day": int(sum(g == 0 for g in gaps)),
    "n_within_1_day": int(sum(g <= 1 for g in gaps)),
    "by_interval": {
        "0_to_1_days": agree([(p["a"], p["b"]) for p in P if p["gap"] is not None and p["gap"] <= 1]),
        "2_to_6_days": agree([(p["a"], p["b"]) for p in P if p["gap"] is not None and 2 <= p["gap"] <= 6]),
        "7_or_more_days": agree([(p["a"], p["b"]) for p in P if p["gap"] is not None and p["gap"] >= 7]),
    },
    "by_method": {
        "both_center_method": agree([(p["a"], p["b"]) for p in P if p["m1"] == p["m2"] == "Center Method"]),
        "both_variable_frame": agree([(p["a"], p["b"]) for p in P if p["m1"] == p["m2"] == "Variable Frame"]),
        "method_changed": agree([(p["a"], p["b"]) for p in P if p["m1"] != p["m2"]]),
    },
    "by_cells_counted": {
        "both_at_least_100": agree([(p["a"], p["b"]) for p in P if p["n1"] >= 100 and p["n2"] >= 100]),
        "either_under_100": agree([(p["a"], p["b"]) for p in P if p["n1"] < 100 or p["n2"] < 100]),
    },
    "by_fields": {
        "same_number_of_fields": agree([(p["a"], p["b"]) for p in P if p["f1"] == p["f2"]]),
        "different_number_of_fields": agree([(p["a"], p["b"]) for p in P if p["f1"] != p["f2"]]),
    },
}
try:
    from scipy.stats import spearmanr
    rho, pval = spearmanr([p["gap"] for p in P if p["gap"] is not None],
                          [abs(p["a"] - p["b"]) for p in P if p["gap"] is not None])
    rep["spearman_absdiff_vs_interval"] = {"rho": float(rho), "p": float(pval)}
except ImportError:
    rep["spearman_absdiff_vs_interval"] = "scipy unavailable"
# Four same-day repeat records are exact copies of the first count in every field (image date and
# time, density, method, fields, cells), most plausibly re-entries rather than second readings.
dup = [p for p in P if p["gap"] == 0 and p["a"] == p["b"] and p["m1"] == p["m2"]
       and p["n1"] == p["n2"] and p["f1"] == p["f2"]]
nodup = [p for p in P if p not in dup]
rep["exact_duplicate_same_day_records"] = {
    "n": len(dup),
    "definition": "gap 0 days and identical density, method, fields and cells counted in both blocks",
    "all_excluding_duplicates": agree([(p["a"], p["b"]) for p in nodup]),
    "0_to_1_days_excluding_duplicates": agree([(p["a"], p["b"]) for p in nodup if p["gap"] is not None and p["gap"] <= 1]),
}
try:
    from scipy.stats import spearmanr
    rho, pval = spearmanr([p["gap"] for p in nodup if p["gap"] is not None],
                          [abs(p["a"] - p["b"]) for p in nodup if p["gap"] is not None])
    rep["exact_duplicate_same_day_records"]["spearman_absdiff_vs_interval_excluding_duplicates"] = {"rho": float(rho), "p": float(pval)}
except ImportError:
    pass
out["bank_vs_own_repeat"] = rep

# ---- bank versus reading centre, by what the bank did ---------------------------------------
Q = []
for k, r in eb.items():
    a = num(r["EndoCellDensity"])
    if k in rc and not np.isnan(a):
        Q.append((a, rc[k], r["CountMeth"].strip(), num(r["CellCountTotalNum"]), r["NumOfFields"].strip()))
out["bank_vs_reading_centre"] = {
    "all": agree([(q[0], q[1]) for q in Q]),
    "by_method": {m: agree([(q[0], q[1]) for q in Q if q[2] == m])
                  for m in ("Center Method", "Variable Frame", "Fixed Frame")},
    "by_cells_counted": {
        "at_least_100": agree([(q[0], q[1]) for q in Q if q[3] >= 100]),
        "under_100": agree([(q[0], q[1]) for q in Q if q[3] < 100]),
    },
    "by_fields": {"1_field": agree([(q[0], q[1]) for q in Q if q[4] == "1"]),
                  "3_fields": agree([(q[0], q[1]) for q in Q if q[4] == "3"])},
}

# ---- the bank count made on the image the reading centre read ---------------------------------
# Benetz 2019 (Cornea 38:426): CIARC analysed the EB pre-operative image "after lamellar dissection
# ... by the EBs or before shipping, if surgeon prepared". So the bank count matched to the centre's
# reading is the POST-CUT count for bank-cut tissue and the REPEAT count for surgeon-cut tissue; the
# first (screening) count was made on an earlier image. The release does not name the image, so
# this matching is by the trial's stated procedure, not by an image identifier.
M = []
for k, r in eb.items():
    if k not in rc:
        continue
    if r["SurgCutTissue"].strip() == "Yes":
        b = num(r["EndoCellDensityRepeat"]); meth = r["CountMethRepeat"].strip()
        cells = num(r["CellCountTotalNumRepeat"]); fields = r["NumOfFieldsRepeat"].strip(); arm = "surgeon_cut_repeat"
    else:
        c = cut.get(k)
        if c is None:
            continue
        b = num(c["EndoCellDensity"]); meth = c["CountMeth"].strip()
        cells = num(c["CellCountTotalNum"]); fields = c["NumOfFields"].strip(); arm = "bank_cut_postcut"
    if np.isnan(b):
        continue
    M.append((b, rc[k], meth, cells, fields, arm, num(r["EndoCellDensity"])))
out["bank_matched_vs_reading_centre"] = {
    "definition": "bank count on the image the centre read per Benetz 2019: post-cut count if the bank cut, repeat count if the surgeon cut; difference = bank matched count minus centre",
    "all": agree([(m[0], m[1]) for m in M]),
    "by_tissue_preparation": {a: agree([(m[0], m[1]) for m in M if m[5] == a]) for a in ("bank_cut_postcut", "surgeon_cut_repeat")},
    "by_method": {mm: agree([(m[0], m[1]) for m in M if m[2] == mm]) for mm in ("Center Method", "Variable Frame", "Fixed Frame")},
    "by_cells_counted": {"at_least_100": agree([(m[0], m[1]) for m in M if m[3] >= 100]),
                         "under_100": agree([(m[0], m[1]) for m in M if m[3] < 100])},
    "by_fields": {"1_field": agree([(m[0], m[1]) for m in M if m[4] == "1"]),
                  "3_fields": agree([(m[0], m[1]) for m in M if m[4] == "3"])},
    "first_count_vs_centre_same_eyes": agree([(m[6], m[1]) for m in M if not np.isnan(m[6])]),
}

# ---- post-cut ------------------------------------------------------------------------------
R = []
for k, r in eb.items():
    a = num(r["EndoCellDensity"])
    c = cut.get(k)
    b = num(c["EndoCellDensity"]) if c else np.nan
    if not np.isnan(a) and not np.isnan(b):
        R.append((a, b))
out["bank_vs_postcut"] = {"all": agree(R)}

# ---- positive control against the shipped Table 8 numbers ----------------------------------
expected = {"bank_vs_reading_centre": (1289, 0.490, -22, -728, 684),
            "bank_vs_own_repeat": (343, 0.732, 13, -398, 423),
            "bank_vs_postcut": (986, 0.735, -50, -481, 380)}
got = {"bank_vs_reading_centre": out["bank_vs_reading_centre"]["all"],
       "bank_vs_own_repeat": out["bank_vs_own_repeat"]["all"],
       "bank_vs_postcut": out["bank_vs_postcut"]["all"]}
bad = []
for k, (n, r_, md, lo, hi) in expected.items():
    g = got[k]
    if g["n"] != n or round(g["pearson_r"], 3) != r_ or round(g["mean_difference"]) != md \
            or round(g["loa_lower"]) != lo or round(g["loa_upper"]) != hi:
        bad.append((k, g))
out["positive_control"] = {"expected_table8": expected, "status": "PASS" if not bad else "FAIL", "failures": bad}
print(json.dumps(out["positive_control"], indent=1, default=str))
if bad:
    sys.exit("REFUSING to write: Table 8 rows do not reproduce")
json.dump(out, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
