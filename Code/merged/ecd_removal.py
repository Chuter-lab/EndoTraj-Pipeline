"""Remove BOTH endothelial cell-density measurements, not just one.

WHY. run_cell builds clin_noecd as [c for c in clin if c != ecd_col], where ecd_col is
rc_donor_cd, the READING CENTRE's value. But CLIN_BASE also contains donor_ecd, the eye BANK's
own measurement of the same quantity, and it stays in the model. The two correlate at r = 0.475
on these 931 eyes, so "removing cell density" left a correlated measurement of the same thing
behind, and the resulting null is close to expected by construction.

The manuscript interprets that null as "the measurement eye banks use to accept or discard
tissue adds nothing to prediction of graft failure", which the analysis as run does not support.

This runs three variants so the contributions can be separated rather than conflated:
  full            both measurements present (the reference model)
  drop_rc         reading centre removed, bank value retained   <- what the paper actually ran
  drop_bank       bank value removed, reading centre retained
  drop_both       neither present                               <- what the paper claims to run

POSITIVE CONTROL: the full model must reproduce the published reference concordance, 0.686467.
"""
import sys, json, os
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion_survival as FS
from fusion_survival import make_design, oof_risk, cindex, clustered_bootstrap_ci

NS, NR, NB, SEED = 5, 20, 1000, 1234
print("CPTSF_IN =", os.environ.get("CPTSF_IN"), flush=True)
df = FS.load_survival()
d, clin, ecd_col, emb = make_design(df, "A", "failure", "EndoTrajMAE")
BANK, RC = "donor_ecd", ecd_col
assert BANK in clin and RC in clin, "expected both ECD columns in the clinical block"
print("  removing-only-%s is what the paper ran; %s also present" % (RC, BANK), flush=True)

VARIANTS = {"full": clin,
            "drop_rc": [c for c in clin if c != RC],
            "drop_bank": [c for c in clin if c != BANK],
            "drop_both": [c for c in clin if c not in (BANK, RC)]}

groups = d["PtID"].astype(str).to_numpy()
common = dict(endpoint="failure", model="coxnet", n_splits=NS, n_repeats=NR,
              seed0=SEED, group_col="PtID")
out = {"meta": {"why": "the paper's ECD-removal analysis dropped only the reading-centre value",
                "bank_col": BANK, "reading_centre_col": RC, "n_eyes": int(len(d)),
                "n_events": int(d["_event"].sum())}, "variants": {}}
risks = {}
for name, cols in VARIANTS.items():
    r, ye, yt = oof_risk(d, cols, tune=True, **common)
    c = float(cindex(ye, yt, r))
    risks[name] = (r, ye, yt)
    out["variants"][name] = {"c": c, "n_cols": len(cols)}
    print("  %-10s C = %.4f  (%d clinical columns)" % (name, c, len(cols)), flush=True)

ctrl = out["variants"]["full"]["c"]
if abs(ctrl - 0.686467) > 0.004:
    print("  CONTROL FAILED: full model C = %.4f, published 0.686467" % ctrl, flush=True)
    raise SystemExit(1)
print("  control ok: full model reproduces the published reference", flush=True)

# paired difference of each reduced model against the full one, patient-clustered
for name in ("drop_rc", "drop_bank", "drop_both"):
    r_red, ye, yt = risks[name]
    r_full, _, _ = risks["full"]
    res = clustered_bootstrap_ci(groups, ye, yt, r_red, r_full, n_boot=NB, seed=SEED)
    out["variants"][name]["delta_vs_full"] = res.get("delta_c")
    out["variants"][name]["delta_ci"] = res.get("delta_ci")
    print("  %-10s vs full: dC = %+.4f  CI [%+.4f, %+.4f]" % (
        name, res.get("delta_c"), res["delta_ci"][0], res["delta_ci"][1]), flush=True)
    json.dump(out, open(os.path.join(str(FS.OUT), "ecd_removal.json"), "w"), indent=1)
print("ECD REMOVAL DONE", flush=True)
