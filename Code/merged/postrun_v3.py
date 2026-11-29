"""Post-run audit v3 analyses for CPTS-Fusion-Survival.

A 2026-07-08 review surfaced a set of NEW, implementable analyses that the
prior v1/v2 post-run passes did not run. They test the two things the earlier
audit could NOT settle:

  (a) whether the +0.042 fusion increment (and the significant coherent
      permutation PU1 p=0.0099 over a SITE-INCLUDING baseline) is DEVICE
      structure that the linear device-loading R^2 (~0.11) under-states because
      Virchow-family FMs encode acquisition center NONLINEARLY (de Jong 2025,
      arXiv:2501.18055); and
  (b) whether the increment survives the strongest pooled site controls and an
      honest estimation-plus-resampling CI, and whether the ~30% donor-image
      attrition (imaged eyes carry 2x the event rate, p=0.010) biases it.

These are neutral diagnostics: each is reported as it comes out. They do NOT
assume the verdict in either direction. Every number is computed on the real
CPTS cohort with the SAME leakage-safe primitives as the primary/v2 run
(make_design/oof_generic/tf_*/clustered_bootstrap_ci); nothing is hard-coded.

Modules
  N16 nonlinear_device_share ... hard-site (linear + RF) R^2 vs a nonlinear soft
       device-fingerprint R^2 of the embedding-only OOF risk axis. Tests de Jong.
  N1  nonlinear_residual_site .. after INLP removes the LINEAR site-predictive
       subspace, can a NONLINEAR (RF) classifier still recover site? (linear
       contrast should collapse to chance by construction).
  N9  site_stratified_delta .... incremental ΔC under a per-site (stratified)
       concordance -- the strongest pooled site control (only within-site pairs).
  A5  withsite_randproj ........ JL random-projection incremental ΔC over the
       SITE-INCLUDING baseline vs the FM's ΔC over the same baseline (I4 only did
       the site-FREE baseline). Random-proj matching FM => device.
  A4  nested_bootstrap_ci ...... refit the tuned fusion+clinical pipeline INSIDE
       each patient-clustered bootstrap (estimation + resampling variance).
  N19 ipw_inclusion_delta ...... primary ΔC reweighted by inverse probability of
       donor-image inclusion (selection-bias / MNAR sensitivity).
  N11 acat_global_p ............ ACAT/Cauchy combination of the incremental-value
       p-values into one multiplicity-honest global test.

Run: python postrun_v3.py [--smoke] [--only N16,N9,...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fusion_survival as FS  # noqa: E402
import postrun_analyses as PA  # noqa: E402  (also caps BLAS threads on import)
from fusion_survival import (  # noqa: E402
    make_design, oof_risk, cindex, clustered_bootstrap_ci, grouped_folds,
    build_block, reduce_emb,
)
from postrun_analyses import (  # noqa: E402
    oof_generic, tf_pca, tf_randproj, tf_inlp, _incremental,
)
from sksurv.util import Surv  # noqa: E402
from sksurv.metrics import concordance_index_censored  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score, r2_score  # noqa: E402

OUT = FS.OUT

# --- CV repeat count -------------------------------------------------------
# The postrun used to run its own cross-validation at a hardcoded 5 repeats while the
# main analysis moved to 20, so every postrun-derived table and figure sat on a
# different protocol from the main tables. I6 was the tell: it reported Harrell C
# 0.6880 / 0.7127, the 5-repeat values, where the 20-repeat run gives 0.6865 / 0.7083
# for the same arm. Take the repeat count from the run actually being audited.
# CPTSF_NR overrides it; 5 stays the fallback if fusion_results.json is unreadable,
# so this can never fail closed into a crash.
def _main_nr(default=5):
    try:
        env = int(os.environ.get("CPTSF_NR", "0"))
        if env > 0:
            return env
    except ValueError:
        pass
    try:
        meta = json.loads((OUT / "fusion_results.json").read_text()).get("meta", {})
        return int(meta.get("n_repeats", default)) or default
    except Exception:
        return default


_NR = _main_nr()
print("[postrun] CV repeats = %d (source: %s)" % (_NR, OUT / "fusion_results.json"), flush=True)
# ---------------------------------------------------------------------------

PRIMARY_EMB = "Virchow2AdvInv"
SEED = 1234


def _hb(tag):
    print(f"[hb {tag}] t={time.strftime('%H:%M:%S')}", flush=True)


def _grouped_oof_pred(estimator_factory, X, y, groups, n_splits, seed, proba=False):
    """Patient-grouped OOF predictions. estimator_factory()-> fresh estimator per
    fold; preprocessing must be inside the factory or handled by caller. Returns
    (pred, mask_valid). proba=True -> returns (proba_matrix, classes, mask)."""
    n = len(y)
    groups = np.asarray(groups).astype(str)
    if proba:
        # class union taken from full y (OVR AUROC handles absent-in-fold classes)
        classes = np.unique(y)
        P = np.full((n, len(classes)), np.nan)
        for tr, te in grouped_folds(groups, n_splits, seed):
            est = estimator_factory()
            est.fit(X[tr], y[tr])
            pr = est.predict_proba(X[te])
            for jj, c in enumerate(est.classes_):
                gj = list(classes).index(c)
                P[np.where(te)[0], gj] = pr[:, jj]
        return P, classes
    pred = np.full(n, np.nan)
    for tr, te in grouped_folds(groups, n_splits, seed):
        est = estimator_factory()
        est.fit(X[tr], y[tr])
        pred[te] = est.predict(X[te])
    return pred


# --------------------------------------------------------------------------- #
# N16  Nonlinear device share of the embedding-derived RISK AXIS.
#   Target y = embedding-only OOF risk score (the axis that supplies the +0.042).
#   - hard-site linear R^2  : LinearRegression(site one-hot -> y)   [reproduces ~0.11]
#   - hard-site RF R^2      : RF(site one-hot -> y)   (site is categorical -> ~ the
#                              same as linear; confirms no *categorical* nonlinearity)
#   - soft device R^2       : OOF RF-classifier(embedding -> site) posterior F, then
#                              OOF RF-regressor(F -> y). F is the embedding's NONLINEAR
#                              device representation; if R^2(F->y) >> 0.11 the risk axis
#                              is more device-loaded than the linear number shows.
# --------------------------------------------------------------------------- #
def nonlinear_device_share(df, emb_name=PRIMARY_EMB, ns=5, seed=SEED, smoke=False):
    n_est = 60 if smoke else 400
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    groups = d["PtID"].astype(str).to_numpy()
    _hb("N16:embrisk")
    # embedding-only OOF risk (matches I10 device-loading estimand: untuned 1-rep PCA-8 coxnet)
    r_emb, _, _ = oof_generic(d, [], emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=False)
    m = np.isfinite(r_emb)
    y = r_emb[m]
    scols = [c for c in d.columns if c.startswith("site_")]
    S = d.loc[m, scols].to_numpy(float) if scols else np.zeros((m.sum(), 0))
    # standardize target for interpretable R^2
    out = {"n_valid": int(m.sum()), "n_site_dummies": len(scols),
           "note": ("Target = embedding-ONLY OOF risk (no clinical covariates), the axis "
                    "the FM adds. hard_site_* = variance of that axis explained by site "
                    "MEMBERSHIP (categorical -> RF~=linear = ceiling of a hard-site model). "
                    "soft_device = variance explained by the embedding's NONLINEAR site "
                    "representation (OOF RF site-posterior). soft >> hard => the risk axis "
                    "is device-loaded beyond what the linear ~0.11 shows (de Jong 2025).")}
    # hard-site linear (in-sample, matches I10 adjusted R^2 report) + OOF
    if S.shape[1] > 0:
        lin = LinearRegression().fit(S, y)
        r2_lin_insample = float(lin.score(S, y))
        nn = len(y); pp = S.shape[1]
        out["hard_site_linear_r2_insample"] = r2_lin_insample
        out["hard_site_linear_r2_adjusted"] = float(1 - (1 - r2_lin_insample) * (nn - 1) / max(1, nn - pp - 1))
        # OOF hard-site linear + RF
        pred_lin = _grouped_oof_pred(lambda: LinearRegression(), S, y, groups[m], ns, seed)
        pred_rf = _grouped_oof_pred(
            lambda: RandomForestRegressor(n_estimators=n_est, min_samples_leaf=8, n_jobs=4,
                                          random_state=seed), S, y, groups[m], ns, seed)
        ok = np.isfinite(pred_lin) & np.isfinite(pred_rf)
        out["hard_site_linear_r2_oof"] = float(r2_score(y[ok], pred_lin[ok]))
        out["hard_site_rf_r2_oof"] = float(r2_score(y[ok], pred_rf[ok]))
    _hb("N16:softfp")
    # soft device fingerprint: OOF RF classifier(embedding PCA-32 -> site), restricted to
    # sites with >=30 eyes (stable), then OOF RF regressor(posterior -> y).
    top = d.loc[m, "site"].astype(str).value_counts()
    big = top[top >= 30].index.tolist()
    if len(big) >= 2:
        sub_mask = d.loc[m, "site"].astype(str).isin(big).to_numpy()
        Xe = d.loc[m, emb_cols].to_numpy(float)[sub_mask]
        site_y = d.loc[m, "site"].astype(str).to_numpy()[sub_mask]
        gsub = groups[m][sub_mask]
        ysub = y[sub_mask]
        # reduce embedding once (leakage note: PCA here is only to build a device
        # representation as a REGRESSOR of r_emb; r_emb itself was computed leakage-safe
        # per-fold. The soft-device R^2 is an association measure, disclosed as such.)
        sc = StandardScaler().fit(Xe)
        Z = sc.transform(Xe)
        k = min(32, Z.shape[1], max(2, Z.shape[0] - 1))
        Zp = PCA(n_components=k, random_state=seed).fit_transform(Z)

        def _clf():
            return RandomForestClassifier(n_estimators=n_est, min_samples_leaf=5,
                                          n_jobs=4, random_state=seed)
        F, classes = _grouped_oof_pred(_clf, Zp, site_y, gsub, ns, seed, proba=True)
        okF = np.isfinite(F).all(1)
        # device-recovery AUROC (sanity: is F a real fingerprint?)
        aucs = []
        for jj, c in enumerate(classes):
            yc = (site_y[okF] == c).astype(int)
            if yc.sum() > 0 and yc.sum() < len(yc):
                aucs.append(roc_auc_score(yc, F[okF, jj]))
        out["soft_device_fingerprint_auroc"] = float(np.mean(aucs)) if aucs else None
        # OOF RF regressor(posterior -> y)
        pred_soft = _grouped_oof_pred(
            lambda: RandomForestRegressor(n_estimators=n_est, min_samples_leaf=8, n_jobs=4,
                                          random_state=seed),
            F[okF], ysub[okF], gsub[okF], ns, seed)
        okS = np.isfinite(pred_soft)
        out["soft_device_fingerprint_rf_r2_oof"] = float(r2_score(ysub[okF][okS], pred_soft[okS]))
        out["n_soft"] = int(okF.sum())
        out["sites_used"] = len(big)
    hlin = out.get("hard_site_linear_r2_adjusted")
    hsoft = out.get("soft_device_fingerprint_rf_r2_oof")
    if hlin is not None and hsoft is not None:
        out["verdict"] = ("soft_device >> hard_site => risk axis is nonlinearly device-loaded "
                          "(supports device attribution)" if hsoft > hlin + 0.05 else
                          "soft_device ~ hard_site => linear device R^2 already captures it "
                          "(risk axis not additionally device-loaded)")
    return out


# --------------------------------------------------------------------------- #
# N1  Nonlinear residual -> site recovery. After INLP removes the LINEAR
#     site-predictive subspace, does a NONLINEAR (RF) classifier still recover
#     site? Compares raw vs INLP-residual, RF vs Logistic, patient-grouped,
#     restricted to sites >=30 (mirrors FS.site_recovery_probe).
# --------------------------------------------------------------------------- #
def nonlinear_residual_site(df, emb_name=PRIMARY_EMB, ns=5, seed=SEED, smoke=False):
    n_est = 60 if smoke else 400
    inlp = tf_inlp(32, d0=(48 if smoke else 96), n_iter=(8 if smoke else 20))
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    top = d["site"].astype(str).value_counts()
    big = top[top >= 30].index.tolist()
    out = {"n_sites_probed": len(big),
           "note": ("Macro one-vs-rest AUROC recovering SITE from the embedding, patient-"
                    "grouped OOF, sites>=30 eyes. raw_* = original embedding; inlp_resid_* = "
                    "after train-only INLP nullspace-projection of the LINEAR site subspace. "
                    "If inlp_resid_rf stays >> 0.5 while inlp_resid_logistic falls toward 0.5, "
                    "residual site info is NONLINEAR device structure a linear guard cannot "
                    "remove.")}
    if len(big) < 2:
        out["error"] = "too few large sites"
        return out
    sub = d[d["site"].astype(str).isin(big)].reset_index(drop=True)
    groups = sub["PtID"].astype(str).to_numpy()
    ysite = sub["site"].astype(str).to_numpy()

    def _macro_auroc(feat_builder, clf_factory, tag):
        _hb("N1:" + tag)
        classes = np.unique(ysite)
        P = np.full((len(sub), len(classes)), np.nan)
        for tr, te in grouped_folds(groups, ns, seed):
            tr_df = sub[tr]; te_df = sub[te]
            Ftr, Fte = feat_builder(tr_df, te_df)
            clf = clf_factory()
            clf.fit(Ftr, ysite[tr])
            pr = clf.predict_proba(Fte)
            for jj, c in enumerate(clf.classes_):
                P[np.where(te)[0], list(classes).index(c)] = pr[:, jj]
        aucs = []
        okrow = np.isfinite(P).all(1)
        for jj, c in enumerate(classes):
            yc = (ysite[okrow] == c).astype(int)
            if yc.sum() > 0 and yc.sum() < len(yc):
                aucs.append(roc_auc_score(yc, P[okrow, jj]))
        return float(np.mean(aucs)) if aucs else None

    def _raw_feats(tr_df, te_df):
        Xtr = tr_df[emb_cols].to_numpy(float); Xte = te_df[emb_cols].to_numpy(float)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        k = min(32, Ztr.shape[1], max(2, Ztr.shape[0] - 1))
        p = PCA(n_components=k, random_state=seed).fit(Ztr)
        return p.transform(Ztr), p.transform(Zte)

    def _inlp_feats(tr_df, te_df):
        # tf_inlp returns PCA-k of the site-nullspace-projected embedding (leakage-safe)
        Etr, Ete = inlp(tr_df, te_df, emb_cols, seed)
        return Etr, Ete

    def _logit():
        return LogisticRegression(max_iter=2000, C=0.5, multi_class="ovr")

    def _rf():
        return RandomForestClassifier(n_estimators=n_est, min_samples_leaf=5, n_jobs=4,
                                      random_state=seed)

    out["raw_logistic_auroc"] = _macro_auroc(_raw_feats, _logit, "raw_lr")
    out["raw_rf_auroc"] = _macro_auroc(_raw_feats, _rf, "raw_rf")
    out["inlp_resid_logistic_auroc"] = _macro_auroc(_inlp_feats, _logit, "inlp_lr")
    out["inlp_resid_rf_auroc"] = _macro_auroc(_inlp_feats, _rf, "inlp_rf")
    rr = out.get("inlp_resid_rf_auroc"); rl = out.get("inlp_resid_logistic_auroc")
    if rr is not None and rl is not None:
        out["verdict"] = ("nonlinear device survives linear removal (inlp_resid_rf >> 0.5 & > "
                          "inlp_resid_logistic)" if (rr > 0.6 and rr > rl + 0.05) else
                          "residual site recovery near chance / not RF-specific")
    return out


# --------------------------------------------------------------------------- #
# N9  Site-stratified incremental ΔC. Concordance restricted to WITHIN-site
#     pairs = the discrimination analogue of a per-site baseline hazard (the
#     strongest pooled site control). Clinical baseline drops site dummies
#     (site now handled by stratification); embedding added as PCA-8. Patient-CV.
# --------------------------------------------------------------------------- #
def _stratified_cindex(ye, yt, risk, site):
    """Pooled within-site concordance: sum concordant/comparable pairs within each site."""
    conc = comp = 0.0
    for s in np.unique(site):
        idx = np.where((site == s) & np.isfinite(risk))[0]
        if len(idx) < 3 or ye[idx].sum() < 1:
            continue
        try:
            c, nc, nd, tr, _ = concordance_index_censored(ye[idx], yt[idx], risk[idx])
        except Exception:
            continue
        comp += (nc + nd + tr)
        conc += (nc + 0.5 * tr)
    return (conc / comp) if comp > 0 else np.nan, comp


def site_stratified_delta(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=SEED, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    clin_ns = [c for c in clin if not c.startswith("site_")]
    ye = d["_event"].to_numpy().astype(bool); yt = d["_time"].to_numpy().astype(float)
    site = d["site"].astype(str).to_numpy()
    g = d["PtID"].astype(str).to_numpy()
    _hb("N9:oof")
    # tuned coxnet, patient-CV, clinical baseline WITHOUT site (site -> stratification)
    r_clin, _, _ = oof_generic(d, clin_ns, None, "coxnet", None, ns, nr, seed, tune=True, tag="N9:clin")
    r_fus, _, _ = oof_generic(d, clin_ns, emb_cols, "coxnet", tf_pca(8), ns, nr, seed, tune=True, tag="N9:fus")
    m = np.isfinite(r_clin) & np.isfinite(r_fus)
    c_clin_s, comp = _stratified_cindex(ye, yt, r_clin, site)
    c_fus_s, _ = _stratified_cindex(ye, yt, r_fus, site)
    # unstratified (pooled) reference on same OOF risks
    c_clin_p = cindex(ye, yt, r_clin); c_fus_p = cindex(ye, yt, r_fus)
    # patient-clustered bootstrap of the stratified ΔC
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    idx_by_g = {p: np.where(g == p)[0] for p in uniq}
    deltas = []
    for _ in range(nb):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_g[p] for p in pick])
        cc, _ = _stratified_cindex(ye[rows], yt[rows], r_clin[rows], site[rows])
        cf, _ = _stratified_cindex(ye[rows], yt[rows], r_fus[rows], site[rows])
        if np.isfinite(cc) and np.isfinite(cf):
            deltas.append(cf - cc)
    deltas = np.asarray(deltas)
    ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))] if len(deltas) else None
    return {
        "c_clinical_stratified": (None if not np.isfinite(c_clin_s) else float(c_clin_s)),
        "c_fusion_stratified": (None if not np.isfinite(c_fus_s) else float(c_fus_s)),
        "delta_c_stratified": (None if not (np.isfinite(c_fus_s) and np.isfinite(c_clin_s)) else float(c_fus_s - c_clin_s)),
        "delta_ci_stratified": ci,
        "p_delta_le0": (float((np.sum(deltas <= 0) + 1) / (len(deltas) + 1)) if len(deltas) else None),
        "n_comparable_within_site_pairs": float(comp),
        "c_clinical_pooled_ref": float(c_clin_p), "c_fusion_pooled_ref": float(c_fus_p),
        "delta_c_pooled_ref": float(c_fus_p - c_clin_p),
        "note": ("Within-site (stratified) concordance = discrimination analogue of a per-site "
                 "baseline hazard, the strongest pooled site control. Clinical baseline has NO "
                 "site dummies (site handled by stratification). If delta_c_stratified collapses "
                 "toward 0 vs the pooled ref, the increment is between-site (device). If it "
                 "persists, signal survives full site control."),
    }


# --------------------------------------------------------------------------- #
# A5  With-site random-projection control. I4 tested JL-randproj over the
#     site-FREE baseline; here BOTH the FM (PCA-8) and a JL random projection
#     (8-d) are added over the SITE-INCLUDING baseline. If randproj reproduces
#     the FM's over-site ΔC, the FM's contribution is generic device-correlated
#     variance, not FM-specific signal.
# --------------------------------------------------------------------------- #
def withsite_randproj(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=SEED, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)  # clin INCLUDES site
    _hb("A5:fm")
    fm = _incremental(d, clin, emb_cols, tf_pca(8), "coxnet", ns, nr, nb, seed, tag="A5:fm")
    _hb("A5:rp")
    rp = _incremental(d, clin, emb_cols, tf_randproj(8), "coxnet", ns, nr, nb, seed, tag="A5:rp")
    return {
        "FM_pca8_over_site_including": {"delta_c": fm.get("delta_c"), "delta_ci": fm.get("delta_ci"),
                                        "p_delta_le0": fm.get("p_delta_le0"),
                                        "c_clinical": fm.get("c_clinical"), "c_fusion": fm.get("c_fusion")},
        "JL_randproj8_over_site_including": {"delta_c": rp.get("delta_c"), "delta_ci": rp.get("delta_ci"),
                                             "p_delta_le0": rp.get("p_delta_le0"),
                                             "c_clinical": rp.get("c_clinical"), "c_fusion": rp.get("c_fusion")},
        "note": ("Both blocks added over the SITE-INCLUDING clinical baseline (untuned coxnet, "
                 "matched to I4). random-proj ~ FM => the FM's over-site increment is generic "
                 "device-correlated variance (JL preserves the device signature), not FM-specific. "
                 "FM >> random-proj => FM-specific signal beyond a random linear map."),
    }


# --------------------------------------------------------------------------- #
# A4/PU8  Nested refit-in-bootstrap ΔC CI. Refit the TUNED fusion+clinical
#     pipeline inside each patient-clustered bootstrap so the CI reflects
#     estimation + resampling variance (the primary CI resampled fixed OOF risks).
# --------------------------------------------------------------------------- #
def nested_bootstrap_ci(df, emb_name=PRIMARY_EMB, ns=5, nb=200, seed=SEED, smoke=False):
    if smoke:
        nb = 15
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    ye = d["_event"].to_numpy().astype(bool); yt = d["_time"].to_numpy().astype(float)
    g = d["PtID"].astype(str).to_numpy()
    # point estimate = tuned single-repeat ΔC on full data (the refit target)
    r_clin, _, _ = oof_generic(d, clin, None, "coxnet", None, ns, 1, seed, tune=True)
    r_fus, _, _ = oof_generic(d, clin, emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=True)
    delta_point = float(cindex(ye, yt, r_fus) - cindex(ye, yt, r_clin))
    uniq = np.unique(g)
    idx_by_g = {p: np.where(g == p)[0] for p in uniq}  # precompute once (avoids per-boot scans)
    rng = np.random.default_rng(seed)
    deltas = []
    for b in range(nb):
        if b % 5 == 0:
            _hb(f"A4:boot{b}/{nb}")
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        # rebuild bootstrap frame via one vectorized iloc gather; duplicated patients get
        # distinct pseudo-PtIDs so grouped CV inside the refit treats resampled copies as
        # separate clusters. (avoids the slow pandas concat of ~800 tiny per-patient frames.)
        rows = np.concatenate([idx_by_g[p] for p in pick])
        pseudo = np.concatenate([np.repeat(f"{p}__b{k}", len(idx_by_g[p]))
                                 for k, p in enumerate(pick)])
        db = d.iloc[rows].copy()
        db["PtID"] = pseudo
        yeb = db["_event"].to_numpy().astype(bool); ytb = db["_time"].to_numpy().astype(float)
        try:
            rc, _, _ = oof_generic(db, clin, None, "coxnet", None, ns, 1, seed + b, tune=True)
            rf, _, _ = oof_generic(db, clin, emb_cols, "coxnet", tf_pca(8), ns, 1, seed + b, tune=True)
            dc = cindex(yeb, ytb, rf) - cindex(yeb, ytb, rc)
            if np.isfinite(dc):
                deltas.append(float(dc))
        except Exception:
            continue
    deltas = np.asarray(deltas)
    ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))] if len(deltas) else None
    return {
        "delta_c_point_tuned_1rep": delta_point,
        "nested_bootstrap_delta_ci": ci,
        "nested_bootstrap_mean": (float(np.mean(deltas)) if len(deltas) else None),
        "p_delta_le0": (float((np.sum(deltas <= 0) + 1) / (len(deltas) + 1)) if len(deltas) else None),
        "n_boot_valid": int(len(deltas)),
        "primary_fixed_oof_ci_ref": [-0.025859757248962435, 0.10247435478632805],
        "note": ("Refits the tuned clinical + PCA-8 fusion pipeline inside each patient-clustered "
                 "bootstrap (estimation + resampling variance), vs the primary CI which resampled "
                 "fixed OOF risks. A wider CI still spanning 0 strengthens the underpowered-negative "
                 "reading; a CI excluding 0 would mean the increment survives refitting."),
    }


# --------------------------------------------------------------------------- #
# N19  IPW-for-inclusion reweighted ΔC. Weight analyzed (donor-imaged) eyes by
#     inverse probability of image inclusion (propensity from clinical covariates
#     on the FULL cohort) and recompute the primary ΔC + a weighted clustered
#     bootstrap CI. Tests whether the ~30% non-MAR attrition drives the increment.
# --------------------------------------------------------------------------- #
def _weighted_cindex(ye, yt, risk, w):
    idx = np.where(np.isfinite(risk))[0]
    if len(idx) < 3:
        return np.nan
    R = risk[idx]; T = yt[idx]; E = ye[idx].astype(bool); W = w[idx]
    Ti = T[:, None]; Tj = T[None, :]
    comparable = (E[:, None]) & (Tj > Ti)
    Wij = W[:, None] * W[None, :]
    conc = (R[:, None] > R[None, :]).astype(float) + 0.5 * (R[:, None] == R[None, :])
    num = float((Wij * comparable * conc).sum())
    den = float((Wij * comparable).sum())
    return (num / den) if den > 0 else np.nan


def ipw_inclusion_delta(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=500, seed=SEED, smoke=False):
    if smoke:
        nr = 1; nb = 100
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    ye = d["_event"].to_numpy().astype(bool); yt = d["_time"].to_numpy().astype(float)
    g = d["PtID"].astype(str).to_numpy()
    _hb("N19:propensity")
    # propensity P(imaged | clinical covariates) fit on the FULL clinical cohort
    full = df.reset_index(drop=True).copy()
    imaged_keys = set(zip(d["PtID"].astype(str), d["Eye"].astype(str).str.upper()))
    full["_imaged"] = [(str(p), str(e).upper()) in imaged_keys
                       for p, e in zip(full["PtID"], full["Eye"])]
    covs = [c for c in ["donor_age", "donor_ecd", "donor_diab", "presv_days", "op_complication",
                        "dx_pace", "dx_fecd", "fecd_grade", "recip_age", "recip_diab"]
            if c in full.columns]
    X = full[covs].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    Xs = StandardScaler().fit_transform(X.to_numpy(float))
    yb = full["_imaged"].astype(int).to_numpy()
    lr = LogisticRegression(max_iter=3000).fit(Xs, yb)
    ehat_full = lr.predict_proba(Xs)[:, 1]
    p_marg = float(yb.mean())
    # map propensity onto the analyzed (imaged) eyes by (PtID, Eye)
    key_to_e = {(str(p), str(e).upper()): ev for p, e, ev
                in zip(full["PtID"], full["Eye"], ehat_full)}
    ehat = np.array([key_to_e.get((str(p), str(e).upper()), p_marg)
                     for p, e in zip(d["PtID"], d["Eye"].astype(str).str.upper())])
    ehat = np.clip(ehat, 0.02, 0.98)
    w = p_marg / ehat  # stabilized IPW for inclusion
    # trim to 1st/99th pct for stability (disclosed)
    lo, hi = np.percentile(w, [1, 99])
    w = np.clip(w, lo, hi)
    _hb("N19:oof")
    # tuned OOF risks matching the primary confirmatory config (patient-CV, coxnet, PCA-8)
    r_clin, _, _ = oof_generic(d, clin, None, "coxnet", None, ns, nr, seed, tune=True, tag="N19:clin")
    r_fus, _, _ = oof_generic(d, clin, emb_cols, "coxnet", tf_pca(8), ns, nr, seed, tune=True, tag="N19:fus")
    unw = float(cindex(ye, yt, r_fus) - cindex(ye, yt, r_clin))
    wc_clin = _weighted_cindex(ye, yt, r_clin, w)
    wc_fus = _weighted_cindex(ye, yt, r_fus, w)
    delta_w = (float(wc_fus - wc_clin) if (np.isfinite(wc_fus) and np.isfinite(wc_clin)) else None)
    # weighted clustered bootstrap CI
    uniq = np.unique(g)
    idx_by_g = {p: np.where(g == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(nb):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_g[p] for p in pick])
        dcf = _weighted_cindex(ye[rows], yt[rows], r_fus[rows], w[rows])
        dcc = _weighted_cindex(ye[rows], yt[rows], r_clin[rows], w[rows])
        if np.isfinite(dcf) and np.isfinite(dcc):
            deltas.append(dcf - dcc)
    deltas = np.asarray(deltas)
    ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))] if len(deltas) else None
    return {
        "propensity_auc_inclusion": float(roc_auc_score(yb, ehat_full)),
        "weight_summary": {"min": float(w.min()), "max": float(w.max()),
                           "mean": float(w.mean()), "cv": float(w.std() / w.mean())},
        "delta_c_unweighted_ref": unw,
        "delta_c_ipw": delta_w,
        "delta_ci_ipw": ci,
        "p_delta_le0_ipw": (float((np.sum(deltas <= 0) + 1) / (len(deltas) + 1)) if len(deltas) else None),
        "note": ("Inverse-probability-of-inclusion weighting from a clinical-covariate propensity "
                 "for donor-image availability (imaged eyes carry ~2x the event rate, p=0.010). "
                 "delta_c_ipw ~ unweighted => the ~30% attrition does not drive the increment; a "
                 "shift would flag attrition sensitivity. Propensity excludes outcome (residual "
                 "MNAR from the outcome-informative join is disclosed, not corrected here)."),
    }


# --------------------------------------------------------------------------- #
# N11  ACAT/Cauchy global p over the incremental-value tests. Multiplicity-honest
#     single combined test of the joint null 'imaging adds nothing on any axis'.
# --------------------------------------------------------------------------- #
def _acat(pvals, weights=None):
    p = np.asarray([x for x in pvals if x is not None and np.isfinite(x)], float)
    if len(p) == 0:
        return None
    p = np.clip(p, 1e-15, 1 - 1e-15)
    w = np.ones(len(p)) / len(p) if weights is None else np.asarray(weights, float)[:len(p)]
    w = w / w.sum()
    t = np.sum(w * np.tan((0.5 - p) * np.pi))
    return float(0.5 - np.arctan(t) / np.pi)


def acat_global_p(df=None, emb_name=PRIMARY_EMB, smoke=False):
    """Reads the incremental-value p-values already computed (primary + v2 postrun)
    and combines them. Self-contained: pulls from fusion_results.json + postrun_analyses.json."""
    comps = {}
    try:
        fr = json.loads((OUT / "fusion_results.json").read_text())
        comps["primary_patientCV_delta_p"] = fr["primary_confirmatory"][emb_name]["full_patientCV"].get("p_delta_le0")
    except Exception:
        pass
    try:
        pa = json.loads((OUT / "postrun_analyses.json").read_text())["results"]
        pu1 = pa.get("GATE", {}).get("PU1_coherent_permutation_null", {}).get("patientCV", {})
        comps["PU1_coherent_perm_p"] = pu1.get("perm_p")
        # I8 priority-lasso mid-penalty patientCV
        i8 = pa.get("I8", {}).get("patientCV", {}).get("mid_penalty", {})
        comps["I8_priority_mid_p"] = i8.get("p_delta_le0")
        # I6 Uno's C paired p (incremental_stats)
        i6 = pa.get("I6", {})
        # search for an Uno / paired-C p in I6 payload
        def _find_uno(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if "uno" in k.lower() and "p" in k.lower() and isinstance(v, (int, float)):
                        return v
                    r = _find_uno(v)
                    if r is not None:
                        return r
            return None
        comps["I6_uno_p"] = _find_uno(i6)
    except Exception:
        pass
    p_used = {k: v for k, v in comps.items() if v is not None and np.isfinite(v)}
    return {
        "components": comps,
        "p_values_used": p_used,
        "acat_global_p": _acat(list(p_used.values())),
        "note": ("ACAT/Cauchy combination (equal weights) of the incremental-value p-values. "
                 "Tests the JOINT null 'imaging adds nothing on ANY of these axes'; it is a "
                 "powerful global test, NOT a family-wise-error correction. A significant ACAT "
                 "means at least one axis carries signal (expected, given PU1); it does NOT "
                 "overturn the pre-registered patient-CV ΔC gate or the device attribution -- "
                 "reported as an honest single number, interpreted with the device analyses."),
    }


REG = {
    "N16": nonlinear_device_share,
    "N1": nonlinear_residual_site,
    "N9": site_stratified_delta,
    "A5": withsite_randproj,
    "A4": nested_bootstrap_ci,
    "N19": ipw_inclusion_delta,
    "N11": acat_global_p,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--emb", default=PRIMARY_EMB)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(OUT / "postrun_v3.json"))
    args = ap.parse_args()
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    t0 = time.time()
    df = FS.load_survival()
    payload = {"meta": {"smoke": args.smoke, "emb": args.emb, "seed": args.seed,
                        "primary_headline_delta_c": 0.04178532594625384,
                        "primary_headline_ci": [-0.025859757248962435, 0.10247435478632805],
                        "purpose": ("v3 device-vs-biology + sensitivity diagnostics (N16/N1/N9/A5/A4/"
                                    "N19/N11). Neutral: each reported as computed, no verdict assumed.")},
               "results": {}}
    out_path = pathlib.Path(args.out)

    def _flush(final=False):
        payload["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        payload["meta"]["complete"] = final
        tmp = str(out_path) + ".tmp"
        pathlib.Path(tmp).write_text(json.dumps(payload, indent=2, default=str))
        os.replace(tmp, out_path)

    for key, fn in REG.items():
        if only and key not in only:
            continue
        st = time.time()
        try:
            if key == "N11":
                payload["results"][key] = fn(df, emb_name=args.emb, smoke=args.smoke)
            else:
                payload["results"][key] = fn(df, emb_name=args.emb, smoke=args.smoke)
            print(f"[{key}] done ({time.time()-st:.1f}s)", flush=True)
        except Exception as e:
            import traceback
            payload["results"][key] = {"error": str(e), "trace": traceback.format_exc()[-1800:]}
            print(f"[{key}] ERROR {e}", flush=True)
        _flush(final=False)
    _flush(final=True)
    print(f"\nWROTE {out_path} ({payload['meta']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
