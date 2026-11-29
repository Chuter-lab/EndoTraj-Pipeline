"""Recompute the leave-site-out bank-leakage fraction on OUR cohort and OUR fold scheme.

The manuscript prints 81.1 per cent in bold twice. That figure is a hardcoded string in a
script docstring with no computing code behind it. This recomputes it from the data, using the
same grouped_folds routine the leave-site-out stratum actually runs, so the printed number has
a source.
"""
import sys, os
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fusion_survival as FS
from fusion_survival import make_design, grouped_folds

print("CPTSF_IN =", os.environ.get("CPTSF_IN"))
df = FS.load_survival()
d, clin, ecd, emb = make_design(df, "A", "failure", "EndoTrajMAE")
d = d.reset_index(drop=True)
assert "eyebank_id" in d.columns, "wrong tree"
site = d["site"].astype(str).to_numpy()
bank = d["eyebank_id"].astype(str).to_numpy()
print("cohort eyes: %d, sites: %d, banks: %d" % (len(d), len(set(site)), len(set(bank))))
print("  bank NA-like values:", sorted({b for b in bank if b.lower() in ("<na>","nan","none","")})) 

# Exactly as the pipeline seeds it: seed = seed0 + rep*101 (fusion_survival.py:356).
tot = leak = 0
for rep in range(20):
    for tr, te in grouped_folds(site, n_splits=5, seed=1234 + rep * 101):
        banks_tr = set(bank[tr])
        tot += int(te.sum())          # te is a BOOLEAN MASK: len() returns 931 every fold
        leak += int(sum(1 for b in bank[te] if b in banks_tr))
print("\n5-fold grouped-by-site, 20 repeats (the stratum as run):")
print("  held-out eyes whose BANK is still in training: %d / %d = %.2f%%" % (leak, tot, 100*leak/tot))

# The alternative scheme the 81.1 appears to come from.
tot2 = leak2 = 0
for s in sorted(set(site)):
    te = site == s
    banks_tr = set(bank[~te])
    tot2 += int(te.sum())
    leak2 += int(sum(1 for b in bank[te] if b in banks_tr))
print("true leave-ONE-site-out on the same 931 cohort:")
print("  %d / %d = %.2f%%" % (leak2, tot2, 100*leak2/tot2))

import json
json.dump({"meta": {"why": "the leave-site-out bank-leakage fraction quoted in Results",
                    "cohort": "931-eye analysis cohort", "scheme": "5-fold grouped by site, 20 repeats",
                    "seeding": "seed0 + rep*101, matching fusion_survival.py",
                    "note": "the 81.1 per cent in lbo_sweep.py is the FULL 1,330-eye release under "
                            "leave-ONE-site-out, a different population and a different fold scheme"},
           "grouped_5fold_20rep": {"leaked": leak, "total": tot, "fraction": leak/tot},
           "leave_one_site_out": {"leaked": leak2, "total": tot2, "fraction": leak2/tot2}},
          open(os.path.join(str(FS.OUT), "leak_fraction.json"),"w"), indent=1)
print("wrote leak_fraction.json", flush=True)
