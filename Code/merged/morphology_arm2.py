"""Complete the eye-bank morphology arm across the two remaining confirmatory strata.

morphology_arm.py ran patient-CV, leave-site-out and leave-eye-bank-out. Table 3 in the
manuscript is a five-stratum grid, so a morphology row with three cells filled and two blank
would read as a selected subset rather than a complete arm. This adds the two missing cells,
using the SAME loader, the same PCA-8 reduction, the same tuned coxnet, the same folds and the
same patient-clustered bootstrap, so the row is commensurable with the four learned arms.

POSITIVE CONTROL. Each stratum asserts its clinical reference C against the value already in
fusion_results.json before the increment is accepted. Omitting CPTSF_IN/CPTSF_OUT silently
loads the pre-fix build, which is how an earlier script returned refC 0.6106 where 0.6495 was
correct and nothing in the output said so. A refC mismatch here aborts the stratum rather than
recording a number from the wrong cohort.
"""
import sys, json, csv, os
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import fusion_survival as FS
from fusion_survival import make_design
from postrun_analyses import tf_pca, _incremental, _pick

EB = os.path.join(os.environ.get("CPTS_TABLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Input", "cpts_tables")), "EBDonor.txt")
SEV  = {"None":0, "Mild":1, "Moderate":2, "Severe":3}
NUM  = {"None":0, "Few":1, "Several":2, "Numerous":3}
FIELDS = {"FoldsSev":SEV, "FoldsNum":NUM, "SnailCent":SEV, "SnailPeriph":SEV, "SnailDif":SEV,
          "SnailCentNum":NUM, "SnailPeriphNum":NUM, "SnailDifNum":NUM,
          "PleomPolym":SEV, "CellDamagePeriph":SEV, "CellDamageDif":SEV}

print("CPTSF_IN =", os.environ.get("CPTSF_IN", "<unset, using default>"), flush=True)

rows = list(csv.DictReader(open(EB, encoding="latin-1"), delimiter="|"))
rec = []
for r in rows:
    d = {"PtID": str(r["PtID"]).strip(), "Eye": str(r["FormEye"]).strip()}
    ok = True
    for f, mp in FIELDS.items():
        v = (r.get(f) or "").strip()
        if v not in mp: ok = False; break
        d["morph_" + f] = mp[v]
    if ok: rec.append(d)
eb = pd.DataFrame(rec).drop_duplicates(subset=["PtID","Eye"], keep="first")
mcols = [c for c in eb.columns if c.startswith("morph_")]
print("EBDonor graded eyes: %d, fields: %d" % (len(eb), len(mcols)), flush=True)

OUTJSON = os.path.join(str(FS.OUT), "morphology_arm.json")
out = json.load(open(OUTJSON))
df = FS.load_survival()

# (tag, within_fecd, late_landmark, expected reference C from fusion_results.json)
JOBS = [("full_siteCV_withsite",  False,  0, 0.649775, "site"),
        ("within_fecd_patientCV", True,   0, 0.685324, "PtID"),
        ("late90_patientCV",      False, 90, 0.650412, "PtID")]

for tag, wf, lm, ref_expected, gcol in JOBS:
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", "EndoTrajMAE",
                                             within_fecd=wf, late_landmark=lm)
    d["PtID"] = d["PtID"].astype(str); d["Eye"] = d["Eye"].astype(str)
    d = d.merge(eb, on=["PtID","Eye"], how="left")
    have = d[mcols].notna().all(axis=1)
    n_before = len(d)
    d = d[have].reset_index(drop=True)
    if gcol not in d.columns:
        print("  %s: %s absent, skipped" % (tag, gcol), flush=True); continue
    # full_siteCV_withsite keeps the site term in the reference; the others use it as the
    # grouping variable only where named above.
    base = clin
    r = _pick(_incremental(d, base, mcols, tf_pca(8), "coxnet", 5, 20, 1000, 1234,
                           group_col=gcol, tune=True))
    got = r["c_clinical"]
    if abs(got - ref_expected) > 0.004:
        print("  %-22s POSITIVE CONTROL FAILED refC=%.4f expected %.4f -- NOT RECORDED"
              % (tag, got, ref_expected), flush=True)
        continue
    r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
    out["strata"][tag] = r
    print("  %-22s dC=%+.4f CI=[%+.4f,%+.4f] refC=%.4f (ctrl ok, n=%d/%d) %s" % (
        tag, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1], got, len(d), n_before,
        "EXCLUDES 0" if r["excludes_zero"] else "includes 0"), flush=True)
    json.dump(out, open(OUTJSON, "w"), indent=1)
print("MORPH ARM 2 DONE", flush=True)
