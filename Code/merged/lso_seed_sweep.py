"""20-seed sweep of the headline leave-site-out cell vs a random projection of the same embedding.

WHY. At the published seed (1234) the cell clears the pre-registered gate: dC +0.0518,
CI [+0.0090, +0.1007]. Three seeds showed that is not stable -- seed 777 gives
+0.0399 CI [-0.0054, +0.0931], which does NOT clear it -- and showed a random 8-d Gaussian
projection of the same embedding clearing the gate just as often. Three is too few to rest
a claim on, and drawing one from n=1 would have been wrong in the other direction, so this
characterises the DISTRIBUTION over fold seeds rather than any single draw.

The seed sets the leave-site-out fold assignment (which sites are grouped together) and the
projection. Both arms share a seed, so within a seed they are paired and comparable.

pca8 is the study's own reduction; randproj8 is a Gaussian JL map of the same features.
Reporting pass RATE for each: if they are equal, clearing the gate does not evidence
representation-specific value. Nothing here is a verdict on the biology -- see N9, which
shows the increment persisting under within-site stratification.
"""
import sys, json, time
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion_survival as FS
from fusion_survival import make_design
from postrun_analyses import tf_pca, tf_randproj, _incremental, _pick

EMB = "EndoTrajMAE"
NS, NR, NB = 5, 20, 1000
SEEDS = [1234, 777, 20260826, 1, 7, 42, 99, 101, 256, 314,
         512, 1000, 2024, 4096, 5150, 8191, 12345, 31337, 65536, 99991]
OUTF = os.path.join(str(FS.OUT), "lso_seed_sweep.json")

df = FS.load_survival()
d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", EMB)
clin_nosite = [c for c in clin if not c.startswith("site_")]
print("eyes=%d clin_nosite=%d emb=%d  seeds=%d" % (len(d), len(clin_nosite), len(emb_cols), len(SEEDS)), flush=True)

out = {"meta": {"emb": EMB, "ns": NS, "nr": NR, "nb": NB, "n_seeds": len(SEEDS),
                "design": "leave-site-out (group_col=site), site dropped from clinical block",
                "published_seed": 1234,
                "published_target": {"delta_c": 0.0518, "delta_ci": [0.0090, 0.1007]}},
       "arms": {}}

for i, seed in enumerate(SEEDS, 1):
    for name, tf in (("pca8", tf_pca(8)), ("randproj8", tf_randproj(8))):
        try:
            r = _pick(_incremental(d, clin_nosite, emb_cols, tf, "coxnet",
                                   NS, NR, NB, seed, group_col="site", tune=True))
            r["seed"] = seed
            r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
            out["arms"]["%s_seed%s" % (name, seed)] = r
            print("[%2d/%d %-9s seed=%-8s] dC=%+.4f CI=[%+.4f,%+.4f] gate=%s" % (
                i, len(SEEDS), name, seed, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1],
                "PASS" if r["excludes_zero"] else "fail"), flush=True)
        except Exception as e:
            out["arms"]["%s_seed%s" % (name, seed)] = {"error": str(e), "seed": seed}
            print("[%2d/%d %-9s seed=%-8s] ERROR %s" % (i, len(SEEDS), name, seed, e), flush=True)
        json.dump(out, open(OUTF, "w"), indent=1)

for nm in ("pca8", "randproj8"):
    a = [v for k, v in out["arms"].items() if k.startswith(nm + "_") and "delta_c" in v]
    p = sum(1 for v in a if v["excludes_zero"])
    ds = sorted(v["delta_c"] for v in a)
    print("SUMMARY %-9s gate %d/%d   median dC %+.4f   range %+.4f..%+.4f" % (
        nm, p, len(a), ds[len(ds)//2], ds[0], ds[-1]), flush=True)
print("SWEEP DONE", flush=True)
