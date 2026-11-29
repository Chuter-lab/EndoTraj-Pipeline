"""Leave-EYE-BANK-out for the three learned arms the sweep did not cover.

lbo_sweep.py ran twenty seeds but only for the in-domain arm, because its question was seed
stability. Leave-eye-bank-out is now the paper's PRIMARY generalisation stratum, so Table 3 needs
a column for it, and a column needs the other three representations at the SAME configuration the
grid uses everywhere else: the default fold seed, the site-dropped clinical baseline, PCA-8.

That is three runs, not another sweep.

POSITIVE CONTROL. Each run asserts its clinical reference C against 0.6475, the leave-bank-out
reference already produced independently by both lbo_sweep.py and morphology_arm.py. The reference
model does not depend on which arm is appended, so all three must reproduce it. A mismatch means
the wrong input tree (the default CPTSF_IN is the PRE-FIX build and has no eyebank_id at all) and
the run is discarded rather than recorded.
"""
import sys, json, time
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion_survival as FS
from fusion_survival import make_design
from postrun_analyses import tf_pca, _incremental, _pick

SEED, NS, NR, NB = 1234, 5, 20, 1000
REF_EXPECTED = 0.6475          # leave-bank-out clinical reference, arm-independent
OUTF = os.path.join(str(FS.OUT), "lbo_other_arms.json")

df = FS.load_survival()
out = {"meta": {"seed": SEED, "reduction": "pca8", "baseline": "nosite",
                "group_col": "eyebank_id", "ref_expected": REF_EXPECTED,
                "why": "Table 3 leave-eye-bank-out column, default configuration"}, "arms": {}}

for emb in ("Virchow2", "Contrastive", "Virchow2AdvInv"):
    t0 = time.time()
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb)
    if "eyebank_id" not in d.columns:
        raise SystemExit("eyebank_id absent -> wrong input tree; refusing to run")
    clin_nosite = [c for c in clin if not c.startswith("site_")]
    r = _pick(_incremental(d, clin_nosite, emb_cols, tf_pca(8), "coxnet", NS, NR, NB, SEED,
                           group_col="eyebank_id", tune=True))
    if abs(r["c_clinical"] - REF_EXPECTED) > 0.004:
        print("  %-16s CONTROL FAILED refC=%.4f expected %.4f -- NOT RECORDED"
              % (emb, r["c_clinical"], REF_EXPECTED), flush=True)
        continue
    r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
    out["arms"][emb] = r
    print("  %-16s dC=%+.4f CI=[%+.4f,%+.4f] refC=%.4f (ctrl ok, %ds) %s" % (
        emb, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1], r["c_clinical"],
        time.time() - t0, "EXCLUDES 0" if r["excludes_zero"] else "includes 0"), flush=True)
    json.dump(out, open(OUTF, "w"), indent=1)
print("LBO OTHER ARMS DONE", flush=True)
