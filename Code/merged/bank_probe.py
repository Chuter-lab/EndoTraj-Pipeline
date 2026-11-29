"""Embedding -> EYE BANK recovery, run with the SAME method as the study's site probe.

WHY. Every acquisition analysis in the manuscript conditions on SURGICAL SITE, but donor
specular images are acquired by the EYE BANK, on the bank's microscope, before shipping.
eyebank_id is in the analysis table (23 levels, 0 missing) and was excluded from the covariate
list. A bank spans up to 8 sites, and 81.1% of eyes held out under leave-site-out come from a
bank that is still in the training folds, so leave-site-out did not hold out the acquisition
unit for most eyes.

This reuses fusion_survival.site_recovery_probe's method exactly (top levels with >=30 eyes,
patient-grouped folds, standardise -> PCA50 -> one-vs-rest logistic, macro AUROC) and only
changes the label column, so site and bank numbers are directly comparable.
"""
import sys, json
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fusion_survival as FS
from fusion_survival import make_design, grouped_folds
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def recovery(d, emb_cols, label_col, n_splits=5, seed=0, min_n=30):
    top = d[label_col].value_counts()
    keep = top[top >= min_n].index.tolist()
    if len(keep) < 2:
        return {"note": "too few large levels", "n_levels_probed": len(keep)}
    sub = d[d[label_col].isin(keep)].reset_index(drop=True)
    groups = sub["PtID"].to_numpy()
    y = sub[label_col].astype(str).to_numpy()
    X = sub[emb_cols].to_numpy(dtype=float)
    aucs = []
    for tr, te in grouped_folds(groups, n_splits, seed):
        sc = StandardScaler().fit(X[tr])
        p = PCA(n_components=min(50, int(tr.sum()) - 1), random_state=seed).fit(sc.transform(X[tr]))
        Xtr, Xte = p.transform(sc.transform(X[tr])), p.transform(sc.transform(X[te]))
        clf = LogisticRegression(max_iter=2000, C=0.5)
        try:
            clf.fit(Xtr, y[tr])
            proba = clf.predict_proba(Xte)
            per = []
            for i, c in enumerate(clf.classes_):
                yt = (y[te] == c).astype(int)
                if yt.sum() == 0 or yt.sum() == len(yt):
                    continue
                per.append(roc_auc_score(yt, proba[:, i]))
            if per:
                aucs.append(float(np.mean(per)))
        except Exception:
            continue
    return {"macro_auroc": float(np.mean(aucs)) if aucs else None,
            "n_levels_probed": len(keep), "n_eyes": int(len(sub)), "n_folds_ok": len(aucs)}

out = {}
df = FS.load_survival()
for emb in ("Virchow2", "Contrastive", "Virchow2AdvInv", "EndoTrajMAE"):
    d, clin, ecd, emb_cols = make_design(df, "A", "failure", emb)
    row = {}
    for col in ("site", "eyebank_id", "surgeon_id"):
        if col in d.columns:
            row[col] = recovery(d, emb_cols, col)
    out[emb] = row
    s = row.get("site", {}).get("macro_auroc")
    b = row.get("eyebank_id", {}).get("macro_auroc")
    g = row.get("surgeon_id", {}).get("macro_auroc")
    print("  %-16s site %.4f (%d lv) | BANK %.4f (%d lv) | surgeon %.4f (%d lv)" % (
        emb, s or 0, row.get("site",{}).get("n_levels_probed",0),
        b or 0, row.get("eyebank_id",{}).get("n_levels_probed",0),
        g or 0, row.get("surgeon_id",{}).get("n_levels_probed",0)), flush=True)
json.dump(out, open(os.path.join(str(FS.OUT), "bank_probe.json"), "w"), indent=1)
print("DONE", flush=True)
