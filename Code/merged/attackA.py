"""Two analyses the reframe depends on.

PART 1, RANGE RESTRICTION. The reframe argues the grading null may be a measurement ceiling
rather than a biological finding. That argument needs a number. If released tissue grades "None"
on most of the eleven fields, the null is RANGE RESTRICTION and must be reported as such, not as
evidence that morphology carries no prognostic information. This can undermine the reframe,
which is why it runs first.

PART 2, THE OUTCOME-CHOICE ATTACK. The strongest reviewer line is that we tested a binary
outcome with 69 events when a continuous, far better powered one was available. The trial's own
publications report that screening cell density predicts later endothelial cell density. Here
the eleven grades, and each learned representation, are tested against rc_m6_cd, the
reading-centre six-month cell density, using out-of-fold R-squared under the SAME
patient-grouped folds. Roughly eight hundred eyes instead of 69 events.

Either answer helps. If the grades predict six-month cell density, our claim narrows honestly to
graft survival. If they do not, the null holds on the well-powered outcome too.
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
SEV = {"None": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
NUM = {"None": 0, "Few": 1, "Several": 2, "Numerous": 3}
FIELDS = {"FoldsSev": SEV, "FoldsNum": NUM, "SnailCent": SEV, "SnailPeriph": SEV, "SnailDif": SEV,
          "SnailCentNum": NUM, "SnailPeriphNum": NUM, "SnailDifNum": NUM,
          "PleomPolym": SEV, "CellDamagePeriph": SEV, "CellDamageDif": SEV}
INV = {0: "None", 1: "Mild/Few", 2: "Moderate/Several", 3: "Severe/Numerous"}

print("CPTSF_IN =", os.environ.get("CPTSF_IN"), flush=True)
rows = list(csv.DictReader(open(EB, encoding="latin-1"), delimiter="|"))
rec = []
for r in rows:
    dd = {"PtID": str(r["PtID"]).strip(), "Eye": str(r["FormEye"]).strip()}
    ok = True
    for f, mp in FIELDS.items():
        v = (r.get(f) or "").strip()
        if v not in mp: ok = False; break
        dd["morph_" + f] = mp[v]
    if ok: rec.append(dd)
eb = pd.DataFrame(rec).drop_duplicates(subset=["PtID", "Eye"], keep="first")
mcols = [c for c in eb.columns if c.startswith("morph_")]

df = FS.load_survival()
d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", "EndoTrajMAE")
d["PtID"] = d["PtID"].astype(str); d["Eye"] = d["Eye"].astype(str)
d = d.merge(eb, on=["PtID", "Eye"], how="left")
d = d[d[mcols].notna().all(axis=1)].reset_index(drop=True)
out = {"n_cohort": int(len(d))}

# ---------------- PART 1: range restriction -------------------------------------
print("\n=== RANGE RESTRICTION: distribution of each grade in released tissue ===", flush=True)
rr = {}
for c in mcols:
    vc = d[c].value_counts(normalize=True).sort_index()
    pct = {INV[int(k)]: round(100 * v, 1) for k, v in vc.items()}
    p = vc.to_numpy()
    ent = float(-(p * np.log2(p)).sum())
    top = float(vc.max())
    rr[c] = {"pct": pct, "entropy_bits": round(ent, 3), "modal_share": round(top, 4),
             "n_levels_present": int((vc > 0).sum())}
    print("  %-26s modal %5.1f%%  entropy %.2f bits  levels %d  %s"
          % (c.replace("morph_", ""), 100 * top, ent, (vc > 0).sum(), pct), flush=True)
n_degenerate = sum(1 for v in rr.values() if v["modal_share"] > 0.90)
print("\n  fields where one grade covers >90%% of released tissue: %d of %d" % (n_degenerate, len(mcols)), flush=True)
print("  mean entropy: %.2f bits (a uniform 4-level field would be 2.00)"
      % np.mean([v["entropy_bits"] for v in rr.values()]), flush=True)
out["range_restriction"] = rr
out["n_fields_over_90pct_modal"] = n_degenerate
json.dump(out, open(os.path.join(str(FS.OUT), "attackA.json"), "w"), indent=1)

# ---------------- PART 2: the continuous outcome --------------------------------
print("\n=== CONTINUOUS OUTCOME: 6-month reading-centre cell density ===", flush=True)
if "rc_m6_cd" not in d.columns:
    print("  rc_m6_cd absent from the design; cannot run", flush=True)
    raise SystemExit
dd = d[d["rc_m6_cd"].notna()].reset_index(drop=True)
y = dd["rc_m6_cd"].to_numpy(float)
print("  eyes with a 6-month reading and complete grading: %d (vs %d events in the survival arm)"
      % (len(dd), 69), flush=True)
out["n_continuous"] = int(len(dd))

def oof_r2(base_cols, extra_cols, reduce_to=None, n_splits=5, n_repeats=20, seed0=1234):
    """Out-of-fold R-squared, patient-grouped, folds seeded exactly as the survival arm."""
    groups = dd["PtID"].astype(str).to_numpy()
    pred = np.zeros(len(dd)); cnt = np.zeros(len(dd))
    for rep in range(n_repeats):
        for tr_m, te_m in grouped_folds(groups, n_splits, seed0 + rep * 101):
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
    pred = pred / np.maximum(cnt, 1)
    ss_res = float(((y - pred) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot

base = oof_r2(clin, None)
print("  clinical + donor ECD alone            R2 = %+.4f" % base, flush=True)
res = {"clinical_only": base}
g = oof_r2(clin, mcols, reduce_to=8)
res["plus_grading"] = g
print("  + eye-bank grading (PCA-8)            R2 = %+.4f   dR2 = %+.4f" % (g, g - base), flush=True)
for e in ("Virchow2", "Contrastive", "Virchow2AdvInv", "EndoTrajMAE"):
    _, clin_e, _, ecols = make_design(df, "A", "failure", e)
    keep = [c for c in ecols if c in dd.columns]
    if not keep:
        print("  + %-34s columns absent, skipped" % e, flush=True); continue
    v = oof_r2(clin, keep, reduce_to=8)
    res["plus_" + e] = v
    print("  + %-34s R2 = %+.4f   dR2 = %+.4f" % (e, v, v - base), flush=True)
out["continuous_outcome_r2"] = res
json.dump(out, open(os.path.join(str(FS.OUT), "attackA.json"), "w"), indent=1)
print("\nATTACK A DONE", flush=True)
