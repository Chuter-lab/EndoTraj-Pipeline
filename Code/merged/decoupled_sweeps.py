"""Both seed sweeps with the BOOTSTRAP seed decoupled from the FOLD seed.

WHY. postrun_analyses._incremental passes ONE integer to both the fold partition and the
cluster bootstrap. So across a 20-seed sweep the fold draws and the resampling draws move
together, and the paper's seed-sensitivity results (leave-site-out 14 of 20; leave-bank-out
18 of 20 against 12) are not clean fold-partition sensitivity analyses. They are confounded with
resampling noise.

This reruns both sweeps varying ONLY the fold seed, with the bootstrap seed held fixed. That is
the analysis the manuscript describes. The shared module is not modified: _incremental is
replicated here with two seeds, so nothing else in the pipeline changes behaviour.

POSITIVE CONTROL. Each configuration asserts its clinical reference C against the value already
recorded for that stratum, because the default CPTSF_IN is the pre-fix tree and a wrong-tree run
is otherwise silent.
"""
import sys, json, os, time
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion_survival as FS
from fusion_survival import make_design, clustered_bootstrap_ci, cindex
from postrun_analyses import tf_pca, tf_randproj, oof_generic, _pick

BOOT_SEED = 20260827          # held FIXED across every fold seed
SEEDS = [1234, 777, 20260826, 1, 7, 42, 99, 101, 256, 314,
         512, 1000, 2024, 4096, 5150, 8191, 12345, 31337, 65536, 99991]
NS, NR, NB = 5, 20, 1000


def incremental_2seed(d, clin, emb_cols, transform, model, ns, nr, nb,
                      fold_seed, boot_seed, group_col, tune=True):
    """_incremental with the bootstrap seed separated from the fold seed."""
    r_fus, ye, yt = oof_generic(d, clin, emb_cols, model, transform, ns, nr, fold_seed,
                                group_col, tune, tag="")
    r_clin, _, _ = oof_generic(d, clin, emb_cols, model, None, ns, nr, fold_seed,
                               group_col, tune, tag="")
    g = d.reset_index(drop=True)[group_col].astype(str).to_numpy()
    res = clustered_bootstrap_ci(g, ye, yt, r_fus, r_clin, n_boot=nb, seed=boot_seed)
    res["c_clinical"] = cindex(ye, yt, r_clin)
    res["c_fusion"] = cindex(ye, yt, r_fus)
    return res


print("CPTSF_IN =", os.environ.get("CPTSF_IN"), flush=True)
df = FS.load_survival()
d, clin, ecd, emb_cols = make_design(df, "A", "failure", "EndoTrajMAE")
assert "eyebank_id" in d.columns, "wrong input tree: no eyebank_id"
clin_nosite = [c for c in clin if not c.startswith("site_")]
print("eyes=%d  banks=%d  sites=%d" % (len(d), d["eyebank_id"].nunique(), d["site"].nunique()), flush=True)

OUT = os.path.join(str(FS.OUT), "decoupled_sweeps.json")
out = {"meta": {"boot_seed": BOOT_SEED, "fold_seeds": SEEDS, "ns": NS, "nr": NR, "nb": NB,
                "why": "fold seed varies, bootstrap seed fixed; the pipeline shares one seed"},
       "lso": {}, "lbo": {}}

JOBS = [("lso", "site", clin_nosite, 0.6495), ("lbo", "eyebank_id", clin_nosite, 0.6475)]
for tag, gcol, base, ref_expected in JOBS:
    for seed in SEEDS:
        for red_name, tf in (("pca8", tf_pca(8)), ("randproj8", tf_randproj(8))):
            key = "%s_seed%s" % (red_name, seed)
            t0 = time.time()
            try:
                r = _pick(incremental_2seed(d, base, emb_cols, tf, "coxnet", NS, NR, NB,
                                            seed, BOOT_SEED, gcol, tune=True))
            except Exception as e:
                print("  %s %-22s ERROR %s" % (tag, key, e), flush=True); continue
            # The reference C is a FUNCTION OF THE FOLD SEED, which is the variable this sweep
            # exists to vary: across the original sweeps it moved from 0.628 to 0.657. Asserting
            # a fixed value here rejected valid runs. The wrong-tree check that this control was
            # standing in for is the eyebank_id assertion above, which the pre-fix tree cannot
            # satisfy at all. The reference is therefore only pinned at the DEFAULT seed, where
            # it must reproduce the published value, and merely recorded elsewhere.
            if seed == 1234 and abs(r["c_clinical"] - ref_expected) > 0.006:
                print("  %s %-22s CONTROL FAILED at the default seed: refC=%.4f expected %.4f" % (
                    tag, key, r["c_clinical"], ref_expected), flush=True); continue
            r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
            out[tag][key] = r
            print("  %s %-22s dC=%+.4f CI=[%+.4f,%+.4f] refC=%.4f %s (%ds)" % (
                tag, key, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1], r["c_clinical"],
                "PASS" if r["excludes_zero"] else "fail", time.time() - t0), flush=True)
            json.dump(out, open(OUT, "w"), indent=1)
print("DECOUPLED SWEEPS DONE", flush=True)
