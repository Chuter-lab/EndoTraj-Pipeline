"""The continuous-outcome test for all four learned arms, with intervals.

The first pass ran only the in-domain arm: the design frame was built from EndoTrajMAE, so the
other three arms' feature columns were absent and were skipped. That matters, because the first
pass found the in-domain representation ADDS to prediction of six-month cell density (dR2
+0.028) while the eye bank's grading does not (-0.008). Whether that is a property of in-domain
pretraining or simply of having any image representation cannot be read off one arm.

Adds a patient-clustered bootstrap interval, because a bare dR2 point estimate is not a finding.
"""
import sys, json, os, csv
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import fusion_survival as FS
from fusion_survival import make_design, grouped_folds, build_block
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA

EB = os.path.join(os.environ.get("CPTS_TABLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Input", "cpts_tables")), "EBDonor.txt")
SEV = {"None":0,"Mild":1,"Moderate":2,"Severe":3}; NUM = {"None":0,"Few":1,"Several":2,"Numerous":3}
FIELDS = {"FoldsSev":SEV,"FoldsNum":NUM,"SnailCent":SEV,"SnailPeriph":SEV,"SnailDif":SEV,
          "SnailCentNum":NUM,"SnailPeriphNum":NUM,"SnailDifNum":NUM,
          "PleomPolym":SEV,"CellDamagePeriph":SEV,"CellDamageDif":SEV}
rows = list(csv.DictReader(open(EB, encoding="latin-1"), delimiter="|"))
rec = []
for r in rows:
    dd = {"PtID": str(r["PtID"]).strip(), "Eye": str(r["FormEye"]).strip()}; ok = True
    for f, mp in FIELDS.items():
        v = (r.get(f) or "").strip()
        if v not in mp: ok = False; break
        dd["morph_" + f] = mp[v]
    if ok: rec.append(dd)
eb = pd.DataFrame(rec).drop_duplicates(subset=["PtID","Eye"], keep="first")
mcols = [c for c in eb.columns if c.startswith("morph_")]
df = FS.load_survival()
out = json.load(open(os.path.join(str(FS.OUT), "attackA.json")))
res = out.get("continuous_outcome_r2", {})

def build(emb):
    d, clin, ecd, ecols = make_design(df, "A", "failure", emb)
    d["PtID"] = d["PtID"].astype(str); d["Eye"] = d["Eye"].astype(str)
    d = d.merge(eb, on=["PtID","Eye"], how="left")
    d = d[d[mcols].notna().all(axis=1) & d["rc_m6_cd"].notna()].reset_index(drop=True)
    return d, clin, ecols

def oof_pred(dd, y, base_cols, extra_cols, reduce_to=8, ns=5, nr=20, seed0=1234):
    groups = dd["PtID"].astype(str).to_numpy()
    pred = np.zeros(len(dd)); cnt = np.zeros(len(dd))
    for rep in range(nr):
        for tr_m, te_m in grouped_folds(groups, ns, seed0 + rep * 101):
            tr, te = dd[tr_m], dd[te_m]
            Xtr, Xte = build_block(tr, te, base_cols)
            if extra_cols:
                Etr, Ete = build_block(tr, te, extra_cols)
                if reduce_to and Etr.shape[1] > reduce_to:
                    p = PCA(n_components=reduce_to, random_state=0).fit(Etr)
                    Etr, Ete = p.transform(Etr), p.transform(Ete)
                Xtr = np.hstack([Xtr, Etr]); Xte = np.hstack([Xte, Ete])
            m = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr, y[tr_m])
            pred[te_m] += m.predict(Xte); cnt[te_m] += 1
    return pred / np.maximum(cnt, 1)

def r2(y, p):
    return 1 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())

def boot_dr2(dd, y, pb, pf, n_boot=1000, seed=1234):
    """Patient-clustered bootstrap of the R-squared difference."""
    rng = np.random.RandomState(seed)
    pts = dd["PtID"].astype(str).to_numpy(); uniq = np.unique(pts)
    idx = {u: np.where(pts == u)[0] for u in uniq}
    ds = []
    for _ in range(n_boot):
        take = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        ds.append(r2(y[take], pf[take]) - r2(y[take], pb[take]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

for emb in ("Virchow2", "Contrastive", "Virchow2AdvInv", "EndoTrajMAE"):
    dd, clin, ecols = build(emb)
    keep = [c for c in ecols if c in dd.columns]
    y = dd["rc_m6_cd"].to_numpy(float)
    pb = oof_pred(dd, y, clin, None)
    pf = oof_pred(dd, y, clin, keep)
    base, fused = r2(y, pb), r2(y, pf)
    lo, hi = boot_dr2(dd, y, pb, pf)
    res[emb] = {"n": int(len(dd)), "r2_base": base, "r2_fused": fused,
                "dr2": fused - base, "dr2_ci": [lo, hi], "excludes_zero": (lo > 0) or (hi < 0)}
    print("  %-16s n=%d  base %.4f  fused %.4f  dR2 %+.4f [%+.4f,%+.4f] %s" % (
        emb, len(dd), base, fused, fused - base, lo, hi,
        "EXCLUDES 0" if (lo > 0 or hi < 0) else "includes 0"), flush=True)
    out["continuous_outcome_r2"] = res
    json.dump(out, open(os.path.join(str(FS.OUT), "attackA.json"), "w"), indent=1)

# and the grading arm, with the same interval treatment
dd, clin, _ = build("EndoTrajMAE")
y = dd["rc_m6_cd"].to_numpy(float)
pb = oof_pred(dd, y, clin, None); pg = oof_pred(dd, y, clin, mcols)
lo, hi = boot_dr2(dd, y, pb, pg)
res["grading"] = {"n": int(len(dd)), "r2_base": r2(y, pb), "r2_fused": r2(y, pg),
                  "dr2": r2(y, pg) - r2(y, pb), "dr2_ci": [lo, hi], "excludes_zero": (lo > 0) or (hi < 0)}
print("  %-16s n=%d  base %.4f  fused %.4f  dR2 %+.4f [%+.4f,%+.4f] %s" % (
    "grading", len(dd), r2(y, pb), r2(y, pg), r2(y, pg) - r2(y, pb), lo, hi,
    "EXCLUDES 0" if (lo > 0 or hi < 0) else "includes 0"), flush=True)
out["continuous_outcome_r2"] = res
json.dump(out, open(os.path.join(str(FS.OUT), "attackA.json"), "w"), indent=1)
print("ATTACK A2 DONE", flush=True)
