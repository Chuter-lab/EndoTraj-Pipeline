"""STRATUM 6: leave-EYE-BANK-out, with the same seed sweep and random-projection control the
leave-site-out stratum got.

WHY THIS EXISTS. Donor specular images are acquired by the EYE BANK, on the bank's microscope,
before shipping. Every acquisition analysis in the manuscript conditions on SURGICAL SITE
instead. Measured on this cohort: 13 of 23 banks span more than one site (up to 8), and
1,079 of 1,330 eyes held out under leave-site-out (81.1%) come from a bank that is STILL in the
training folds. So leave-site-out held out the acquisition unit for 19% of eyes, and the paper's
stratum 2 cannot be read as generalisation to an unseen scanner.

Embedding->bank recovery also EXCEEDS embedding->site recovery in all four arms
(0.861-0.888 against 0.769-0.807, identical method), so bank is both the correct unit and the
more identifiable one.

TWO BASELINE VARIANTS, because the right clinical block is not obvious and the difference is
informative:
  nosite  site DROPPED from the clinical block. Matches the leave-site-out stratum exactly, so
          the numbers are directly comparable to the +0.052 headline.
  site    site RETAINED. Better specified: holding out a BANK does not make site unfittable,
          since a held-out bank's eyes sit at surgical sites that remain in training.

Both arms per seed: pca8 (the study's reduction) and randproj8 (Gaussian, data-independent),
so the random-projection control travels with the new stratum.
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
OUTF = os.path.join(str(FS.OUT), "lbo_sweep.json")

df = FS.load_survival()
d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", EMB)
clin_nosite = [c for c in clin if not c.startswith("site_")]
have_bank = "eyebank_id" in d.columns
print("eyes=%d  emb=%d  eyebank_id present=%s  banks=%s" % (
    len(d), len(emb_cols), have_bank, d["eyebank_id"].nunique() if have_bank else "-"), flush=True)
if not have_bank:
    raise SystemExit("eyebank_id absent from the design; cannot run stratum 6")

out = {"meta": {"emb": EMB, "ns": NS, "nr": NR, "nb": NB, "seeds": SEEDS,
                "group_col": "eyebank_id", "n_banks": int(d["eyebank_id"].nunique()),
                "design": "leave-EYE-BANK-out; two clinical baselines, site dropped and site retained",
                "lso_leakage_note": "81.1% of eyes held out under leave-SITE-out come from a bank still in training"},
       "arms": {}}

for seed in SEEDS:
    for base_name, base in (("nosite", clin_nosite), ("site", clin)):
        for red_name, tf in (("pca8", tf_pca(8)), ("randproj8", tf_randproj(8))):
            key = "%s_%s_seed%s" % (base_name, red_name, seed)
            t0 = time.time()
            try:
                r = _pick(_incremental(d, base, emb_cols, tf, "coxnet", NS, NR, NB, seed,
                                       group_col="eyebank_id", tune=True))
                r["seed"] = seed; r["baseline"] = base_name; r["reduction"] = red_name
                r["excludes_zero"] = bool(r["delta_ci"] and r["delta_ci"][0] > 0)
                out["arms"][key] = r
                print("[%-26s] dC=%+.4f CI=[%+.4f,%+.4f] refC=%.4f gate=%s (%.0fs)" % (
                    key, r["delta_c"], r["delta_ci"][0], r["delta_ci"][1], r["c_clinical"],
                    "PASS" if r["excludes_zero"] else "fail", time.time()-t0), flush=True)
            except Exception as e:
                out["arms"][key] = {"error": str(e), "seed": seed}
                print("[%-26s] ERROR %s" % (key, str(e)[:90]), flush=True)
            json.dump(out, open(OUTF, "w"), indent=1)

import statistics as st
for base_name in ("nosite", "site"):
    for red_name in ("pca8", "randproj8"):
        a = [v for k, v in out["arms"].items()
             if v.get("baseline") == base_name and v.get("reduction") == red_name and "delta_c" in v]
        if not a: continue
        p = sum(1 for v in a if v["excludes_zero"])
        dc = [v["delta_c"] for v in a]
        print("SUMMARY %-6s %-10s gate %d/%d  median %+.4f  range %+.4f..%+.4f" % (
            base_name, red_name, p, len(a), st.median(dc), min(dc), max(dc)), flush=True)
print("LBO SWEEP DONE", flush=True)
