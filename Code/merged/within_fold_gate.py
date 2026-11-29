"""Within-fold gate legs for EVERY arm, under BOTH standard errors.

WHY. Results states that the patient-grouped and within-Fuchs legs are "met by none" of the
arms. That holds under the pooled bootstrap interval. Under the WITHIN-FOLD statistic, which
Methods calls the trustworthy one under this design and which Table 7 already uses for leg 4,
three of four arms meet all three interval legs. The paper publishes one within-fold column and
withholds the other two.

The deposited GATE module computes a repeat-clustered standard error alongside its iid one, and
calls the iid version anti-conservative, but it does so for the PRIMARY arm only. The per-repeat
records needed for the clustered version are not stored for the others, so they are recomputed
here for all four arms and all three interval strata.

The two standard errors differ in what they treat as independent. The 100 fold records are 5
folds x 20 repeats over the SAME eyes, so they are not 100 independent observations; dividing by
sqrt(100) overstates precision. Clustering on the repeat divides by sqrt(20) instead. Both are
reported so the reader can see the verdict does not depend on a choice we made quietly.
"""
import sys, json, os, math
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fusion_survival as FS
from fusion_survival import make_design, oof_risk, cindex

NS, NR, SEED = 5, 20, 1234
print("CPTSF_IN =", os.environ.get("CPTSF_IN"), flush=True)
df = FS.load_survival()
out = {"meta": {"n_splits": NS, "n_repeats": NR, "seed0": SEED,
                "why": "within-fold gate legs for every arm under iid and repeat-clustered SE"},
       "arms": {}}

STRATA = [("full_patientCV", False, "PtID", True),
          ("full_siteCV", False, "site", False),
          ("within_fecd_patientCV", True, "PtID", True)]

for emb in ("Virchow2", "Contrastive", "Virchow2AdvInv", "EndoTrajMAE"):
    out["arms"][emb] = {}
    for tag, wf, gcol, keep_site in STRATA:
        d, clin, ecd, ecols = make_design(df, "A", "failure", emb, within_fecd=wf)
        base = clin if keep_site else [c for c in clin if not c.startswith("site_")]
        common = dict(endpoint="failure", model="coxnet", n_splits=NS, n_repeats=NR,
                      seed0=SEED, group_col=gcol)
        ev = d["_event"].to_numpy().astype(bool); tt = d["_time"].to_numpy().astype(float)
        _, _, _, fclin = oof_risk(d, base, tune=True, collect_folds=True, **common)
        _, _, _, ffus = oof_risk(d, base, emb_cols=ecols, n_pca=8, emb_mode="pca",
                                 tune=True, collect_folds=True, **common)
        deltas = []
        for (idxc, rc), (idxf, rf) in zip(fclin, ffus):
            cc = cindex(ev[idxc], tt[idxc], rc); cf = cindex(ev[idxf], tt[idxf], rf)
            deltas.append(np.nan if (np.isnan(cc) or np.isnan(cf)) else cf - cc)
        deltas = np.array(deltas, dtype=float)
        ok = ~np.isnan(deltas)
        # per-REPEAT means: fold records arrive in repeat-major order, NS folds per repeat
        rep_means = []
        for r in range(NR):
            block = deltas[r * NS:(r + 1) * NS]
            block = block[~np.isnan(block)]
            if len(block): rep_means.append(block.mean())
        rep_means = np.array(rep_means)
        m = float(np.nanmean(deltas))
        se_iid = float(np.nanstd(deltas, ddof=1) / math.sqrt(ok.sum()))
        se_rep = float(rep_means.std(ddof=1) / math.sqrt(len(rep_means)))
        rec = {"mean": m, "n_folds": int(ok.sum()), "n_repeats": int(len(rep_means)),
               "iid_se": se_iid, "iid_lower": m - 1.96 * se_iid,
               "repeat_clustered_se": se_rep, "repeat_clustered_lower": m - 1.96 * se_rep}
        rec["iid_met"] = rec["iid_lower"] > 0
        rec["repeat_clustered_met"] = rec["repeat_clustered_lower"] > 0
        out["arms"][emb][tag] = rec
        print("  %-16s %-22s mean %+.4f | iid lower %+.4f %s | clustered lower %+.4f %s" % (
            emb, tag, m, rec["iid_lower"], "MET" if rec["iid_met"] else "not",
            rec["repeat_clustered_lower"], "MET" if rec["repeat_clustered_met"] else "not"), flush=True)
        json.dump(out, open(os.path.join(str(FS.OUT), "within_fold_gate.json"), "w"), indent=1)
print("WITHIN-FOLD GATE DONE", flush=True)
