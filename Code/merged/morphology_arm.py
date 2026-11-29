"""A FIFTH representation: the eye bank's own recorded morphology grades.

WHY. The Introduction motivates this study by saying cell size variation, shape irregularity
and mosaic texture "are not captured by a density scalar". The study then compares four LEARNED
representations against clinical covariates plus reading-centre cell density, and never tests
the structured morphology the eye bank records ALONGSIDE that density value, on every donor, in
the same release.

EBDonor.txt carries eleven usable ordinal grades, complete on all 1,330 eyes with zero missing:
folds severity and count, snail-track severity and count at three locations, pleomorphism /
polymegethism, and cell damage at two locations. PleomPolym is precisely the cell-shape and
cell-size variation the Introduction names.

TREATED EXACTLY LIKE THE OTHER ARMS so the comparison is commensurable by construction: the
grades are encoded ordinally, reduced to 8 components like every embedding, appended to the same
clinical block, and run through the same folds, the same tuned coxnet and the same
patient-clustered bootstrap.
"""
import sys, json, csv, re
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import fusion_survival as FS
from fusion_survival import make_design
from postrun_analyses import tf_pca, _incremental, _pick

EB = os.path.join(os.environ.get("CPTS_TABLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Input", "cpts_tables")), "EBDonor.txt")
SEV  = {"None":0, "Mild":1, "Moderate":2, "Severe":3}
NUM  = {"None":0, "Few":1, "Several":2, "Numerous":3}
FIELDS = {"FoldsSev":SEV, "FoldsNum":NUM, "SnailCent":SEV, "SnailPeriph":SEV, "SnailDif":SEV,
          "SnailCentNum":NUM, "SnailPeriphNum":NUM, "SnailDifNum":NUM,
          "PleomPolym":SEV, "CellDamagePeriph":SEV, "CellDamageDif":SEV}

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

df = FS.load_survival()
out = {"meta": {"arm": "eyebank_recorded_morphology", "n_fields": len(mcols),
                "fields": mcols, "reduction": "PCA-8, as for every embedding"}, "strata": {}}

# use any embedding to build the design (the clinical block and cohort are identical);
# then swap the embedding columns for the morphology block.
d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", "EndoTrajMAE")
d["PtID"] = d["PtID"].astype(str); d["Eye"] = d["Eye"].astype(str)
d = d.merge(eb, on=["PtID","Eye"], how="left")
have = d[mcols].notna().all(axis=1)
print("cohort eyes %d, with complete morphology %d" % (len(d), int(have.sum())), flush=True)
d = d[have].reset_index(drop=True)
clin_nosite = [c for c in clin if not c.startswith("site_")]

for tag, base, gcol in (("full_patientCV", clin, "PtID"),
                        ("full_siteCV", clin_nosite, "site"),
                        ("full_bankCV", clin_nosite, "eyebank_id")):
    if gcol not in d.columns:
        print("  %s: %s absent, skipped" % (tag, gcol), flush=True); continue
    r = _pick(_incremental(d, base, mcols, tf_pca(8), "coxnet", 5, 20, 1000, 1234,
                           group_col=gcol, tune=True))
    r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
    out["strata"][tag] = r
    print("  %-16s dC=%+.4f CI=[%+.4f,%+.4f] refC=%.4f %s" % (
        tag, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1], r["c_clinical"],
        "EXCLUDES 0" if r["excludes_zero"] else "includes 0"), flush=True)
    json.dump(out, open(os.path.join(str(FS.OUT), "morphology_arm.json"),"w"), indent=1)
print("MORPH ARM DONE", flush=True)
