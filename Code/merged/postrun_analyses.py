"""Post-run audit analyses for CPTS-Fusion-Survival.

These STRESS-TEST and HARDEN the pre-registered NEGATIVE verdict (a frozen
specular endothelial FM embedding adds no detectable incremental prognostic
value over clinical+ECD for DSAEK graft failure). They do NOT try to reverse it.
Every number is computed on the real CPTS cohort; nothing is hard-coded/fabricated.

Reuses the validated leakage-safe primitives from fusion_survival.py (make_design,
oof_risk, cindex, clustered_bootstrap_ci, grouped_folds, build_block,
fit_predict_risk, EMB_SPECS, CLIN_BASE). Preprocessing (impute/scale/PCA/PLS/
harmonize/penalty) is fit INSIDE the training fold only; CV groups by patient.

Modules
  I1 power_mde ............ minimum-detectable-effect / power simulation (mandatory
                           interpretation of the negative). Riley Stat Med 2019.
  I2 external_benchmarks .. recreate the published CPTS RSF (O'Brien 2021, C=0.71;
                           top-2 predictors surgeon+eye-bank = site/operator) and
                           Terry-2018 clinical+ECD Cox; test FM added value over them.
  I3 compression_robustness  n_pca sweep + full-1280-d elastic-net Cox + supervised
                           PLS reduction: is the negative a PCA-8 compression artifact?
  I4 site_preserving_controls  JL random projection + site-only block reproduce the
                           weak "beats Gaussian noise" win => the ΔC is a device artifact.
  I5 harmonization_test ... train-only site-conditional centering of the embedding,
                           then re-test incremental ΔC (patient-CV + leave-site-out).
                           Highest single diagnostic: does any ΔC survive site removal?
  I6 incremental_stats .... reviewer-mandatory quartet: nested-Cox LR test, paired
                           Uno's-C, calibration slope+ICI, survival IDI/NRI, DCA.
  I7 cause_specific ....... endothelial-decomp failure endpoint with other-cause
                           failures as GENUINE competing risks (death is not coded in
                           this CPTS release, so death-competing-risk is degenerate).
  I11 matched_protocol .... MATCHED-PROTOCOL ARM against the external anchor. Our
                           headline C is patient-grouped-CV; the O'Brien 2021 anchor
                           (C=0.71) is a different estimand with no CI and no patient
                           grouping. Re-evaluates OUR data and OUR features under the
                           anchor's reconstructed design and reports both C values with
                           CIs at their own units, the paired delta, a one-change-at-a-
                           time decomposition, and a STATED-vs-INFERRED audit of every
                           protocol element. Adds a number; revises nothing.

Run: python postrun_analyses.py [--smoke] [--only I1,I3,...]
     python postrun_analyses.py --selfcheck        # named checks for the I11 arm
"""
import os
# Cap BLAS/OpenMP threads BEFORE numpy/sksurv import. On this 32-core node an
# uncapped OpenBLAS/MKL spawns one large workspace per core, which (with the
# full-1280-d elastic-net arm + inner-CV tuning) inflated RSS enough to risk the
# global OOM-killer. 4 threads keeps throughput while bounding memory.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import hashlib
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
from fusion_survival import (  # noqa: E402
    load_survival, make_design, oof_risk, cindex, cindex_ipcw,
    clustered_bootstrap_ci, grouped_folds, build_block, fit_predict_risk,
    site_cols, CLIN_BASE, ECD_A,
)
from sksurv.util import Surv  # noqa: E402
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.random_projection import GaussianRandomProjection  # noqa: E402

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

IN = FS.IN
PRIMARY_EMB = "Virchow2AdvInv"


def _primary(emb_name, *keys, default=None):
    """Read a value from the REAL primary run (fusion_results.json) rather than
    hard-coding it -- keeps every reported number computed/traceable (no drift on
    reseed/rerun). _primary(emb,'full_patientCV','c_clinical') -> that field."""
    try:
        fr = json.loads((FS.OUT / "fusion_results.json").read_text())
        node = fr["primary_confirmatory"][emb_name]
        for k in keys:
            node = node[k]
        return node
    except Exception:
        return default


# --------------------------------------------------------------------------- #
# Generic leakage-safe OOF backbone (parameterised embedding transform).
# Mirrors fusion_survival.oof_risk but the embedding reducer is a plug-in so
# I3/I4/I5 share one audited CV loop instead of duplicating it.
# --------------------------------------------------------------------------- #
def oof_generic(d, clin_cols, emb_cols, model, emb_transform, n_splits, n_repeats,
                seed0, group_col="PtID", tune=False, tag=""):
    """emb_transform(train_df, test_df, emb_cols, seed) -> (Etr, Ete) or (None,None)
    to skip the embedding block. Preprocessing fit on TRAIN only.
    tag: if set, prints a per-fold heartbeat so a long silent arm (e.g. the
    full-1280-d elastic-net) keeps the run log growing, so a long arm is not mistaken
    for a stalled one."""
    groups = d[group_col].astype(str).to_numpy()
    d = d.reset_index(drop=True)
    ye = d["_event"].to_numpy().astype(bool)
    yt = d["_time"].to_numpy().astype(float)
    n = len(d)
    acc = np.zeros(n); cnt = np.zeros(n)
    for rep in range(n_repeats):
        seed = seed0 + rep * 101
        for fi, (tr_mask, te_mask) in enumerate(grouped_folds(groups, n_splits, seed)):
            if tag:
                print(f"[hb {tag}] rep {rep+1}/{n_repeats} fold {fi+1} t={time.strftime('%H:%M:%S')}",
                      flush=True)
            tr = d[tr_mask]; te = d[te_mask]
            if tr["_event"].sum() < 3:
                continue
            blocks_tr, blocks_te = [], []
            if clin_cols:
                Xtr, Xte = build_block(tr, te, clin_cols)
                blocks_tr.append(Xtr); blocks_te.append(Xte)
            if emb_cols is not None and emb_transform is not None:
                Etr, Ete = emb_transform(tr, te, emb_cols, seed)
                if Etr is not None:
                    blocks_tr.append(Etr); blocks_te.append(Ete)
            if not blocks_tr:
                continue
            Xtr = np.hstack(blocks_tr); Xte = np.hstack(blocks_te)
            ytr = Surv.from_arrays(tr["_event"].to_numpy().astype(bool),
                                   tr["_time"].to_numpy().astype(float))
            gtr = tr[group_col].astype(str).to_numpy() if tune else None
            risk = fit_predict_risk(Xtr, ytr, Xte, model, seed, tune=tune, groups_tr=gtr)
            idx = np.where(te_mask)[0]
            fin = np.isfinite(risk)
            acc[idx[fin]] += risk[fin]; cnt[idx[fin]] += 1
    out = np.full(n, np.nan); v = cnt > 0
    out[v] = acc[v] / cnt[v]
    return out, ye, yt


# ---- embedding transforms (all fit on TRAIN only) ------------------------- #
def _std_fit(tr, te, emb_cols):
    Xtr = tr[emb_cols].to_numpy(float); Xte = te[emb_cols].to_numpy(float)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def tf_pca(k):
    def f(tr, te, emb_cols, seed):
        Xtr, Xte = _std_fit(tr, te, emb_cols)
        kk = min(k, Xtr.shape[1], max(1, Xtr.shape[0] - 1))
        p = PCA(n_components=kk, random_state=seed).fit(Xtr)
        return p.transform(Xtr), p.transform(Xte)
    return f


def tf_full():
    def f(tr, te, emb_cols, seed):
        return _std_fit(tr, te, emb_cols)  # full standardised embedding (elastic-net handles p>>n)
    return f


def tf_pls(k):
    def f(tr, te, emb_cols, seed):
        Xtr, Xte = _std_fit(tr, te, emb_cols)
        # supervised target = risk surrogate from TRAIN outcomes only (earlier=riskier)
        t = tr["_time"].to_numpy(float); e = tr["_event"].to_numpy(float)
        y = -np.log(np.clip(t, 1, None)) + 3.0 * e  # heuristic; TRAIN-only, leakage-safe
        kk = min(k, Xtr.shape[1], max(1, Xtr.shape[0] - 2))
        pls = PLSRegression(n_components=kk, scale=False).fit(Xtr, y)
        return pls.transform(Xtr), pls.transform(Xte)
    return f


def tf_randproj(k):
    def f(tr, te, emb_cols, seed):
        Xtr, Xte = _std_fit(tr, te, emb_cols)
        kk = min(k, Xtr.shape[1])
        rp = GaussianRandomProjection(n_components=kk, random_state=seed).fit(Xtr)
        return rp.transform(Xtr), rp.transform(Xte)  # JL: retains info incl. site signature
    return f


def tf_harmonize(k):
    """Train-only site-conditional centering (a simple, leakage-safe harmonization):
    subtract each embedding dim's TRAIN site mean; test eyes at an unseen site fall
    back to the global TRAIN mean. Then PCA-k. Removes the additive site/device axis."""
    def f(tr, te, emb_cols, seed):
        Xtr = tr[emb_cols].to_numpy(float); Xte = te[emb_cols].to_numpy(float)
        str_ = tr["site"].astype(str).to_numpy(); ste = te["site"].astype(str).to_numpy()
        gmean = Xtr.mean(0)
        site_means = {s: Xtr[str_ == s].mean(0) for s in np.unique(str_)}
        Xtr = Xtr - np.array([site_means[s] for s in str_])
        Xte = Xte - np.array([site_means.get(s, gmean) for s in ste])
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        kk = min(k, Xtr.shape[1], max(1, Xtr.shape[0] - 1))
        p = PCA(n_components=kk, random_state=seed).fit(Xtr)
        return p.transform(Xtr), p.transform(Xte)
    return f


def tf_combat(k):
    """Train-only ComBat-style per-site location+SCALE standardization, then PCA-k.
    I5's tf_harmonize removed only the additive site location; this ALSO removes the
    per-site variance/gain (the multiplicative device axis). Sites with <3 train eyes
    or unseen test sites fall back to the global train location/scale."""
    def f(tr, te, emb_cols, seed):
        Xtr = tr[emb_cols].to_numpy(float); Xte = te[emb_cols].to_numpy(float)
        str_ = tr["site"].astype(str).to_numpy(); ste = te["site"].astype(str).to_numpy()
        gmean = Xtr.mean(0); gstd = Xtr.std(0) + 1e-8
        mu = {}; sd = {}
        for s in np.unique(str_):
            xs = Xtr[str_ == s]
            mu[s] = xs.mean(0)
            sd[s] = (xs.std(0) + 1e-8) if xs.shape[0] >= 3 else gstd
        def _z(X, sites):
            M = np.array([mu.get(s, gmean) for s in sites])
            S = np.array([sd.get(s, gstd) for s in sites])
            return (X - M) / S
        Xtr = _z(Xtr, str_); Xte = _z(Xte, ste)
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        kk = min(k, Xtr.shape[1], max(1, Xtr.shape[0] - 1))
        p = PCA(n_components=kk, random_state=seed).fit(Xtr)
        return p.transform(Xtr), p.transform(Xte)
    return f


def _mat_pow(C, p, eps=1e-6):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, eps, None)
    return (V * (w ** p)) @ V.T


def tf_coral(k, d0=16, shrink=0.5):
    """Train-only CORAL second-moment (covariance) alignment across sites, performed in
    a pooled-train PCA-d0 subspace (per-site n~20 makes a full 1280-d covariance
    singular). Each train site is whitened toward the pooled-train covariance (shrinkage-
    regularized); sites with <d0+2 eyes and unseen leave-site-out test sites are only
    globally centered (fallback). Then PCA-k. Aligns the covariance/orientation part of
    the device fingerprint that location+scale (ComBat) leaves behind."""
    def f(tr, te, emb_cols, seed):
        Xtr = tr[emb_cols].to_numpy(float); Xte = te[emb_cols].to_numpy(float)
        sc0 = StandardScaler().fit(Xtr)
        Ztr = sc0.transform(Xtr); Zte = sc0.transform(Xte)
        dd = min(d0, Ztr.shape[1], max(2, Ztr.shape[0] - 1))
        pca0 = PCA(n_components=dd, random_state=seed).fit(Ztr)
        Ptr = pca0.transform(Ztr); Pte = pca0.transform(Zte)
        str_ = tr["site"].astype(str).to_numpy(); ste = te["site"].astype(str).to_numpy()
        mu_all = Ptr.mean(0); C_all = np.cov(Ptr.T) + 1e-6 * np.eye(dd)
        Aall = _mat_pow(C_all, 0.5)
        whiten = {}
        for s in np.unique(str_):
            xs = Ptr[str_ == s]
            if xs.shape[0] >= dd + 2:
                C_s = np.cov(xs.T) + 1e-6 * np.eye(dd)
                C_s = (1 - shrink) * C_s + shrink * C_all
            else:
                C_s = C_all  # too few to estimate -> no reshaping
            whiten[s] = (xs.mean(0), _mat_pow(C_s, -0.5))
        def _align(P, sites):
            out = np.array(P, float)
            for i, s in enumerate(sites):
                if s in whiten:
                    mu_s, W = whiten[s]
                    out[i] = (P[i] - mu_s) @ W @ Aall + mu_all
                # unseen site: leave globally-centered (no reshaping) -- disclosed
            return out
        Otr = _align(Ptr, str_); Ote = _align(Pte, ste)
        kk = min(k, dd, max(1, Otr.shape[0] - 1))
        p = PCA(n_components=kk, random_state=seed).fit(Otr)
        return p.transform(Otr), p.transform(Ote)
    return f


def tf_inlp(k, d0=96, n_iter=20, min_per_site=3, keep_frac=0.5):
    """Train-only Iterative Nullspace Projection (INLP, Ravfogel 2020): repeatedly fit a
    linear site classifier on the TRAIN embedding and project onto the nullspace of its
    weight directions, then PCA-k. Targets the linearly-site-predictive (mean-separable)
    SUBSPACE -- COMPLEMENTARY to (not strictly stronger than) removing per-site scale
    (ComBat) or covariance (CORAL), which a mean-separability projector does NOT touch.
    Runs in a pooled-train PCA-d0 subspace. With ~40 sites the full subspace would nuke
    the embedding, so total removed rank is CAPPED at (1-keep_frac)*d0 to leave >=keep_frac*d0
    dims -> a bounded partial linear-site guarding, not a degenerate all-zero projection.
    The SAME learned projection is applied to the held-out fold (leakage-safe)."""
    from sklearn.linear_model import LogisticRegression
    def f(tr, te, emb_cols, seed):
        Xtr = tr[emb_cols].to_numpy(float); Xte = te[emb_cols].to_numpy(float)
        sc0 = StandardScaler().fit(Xtr); Ztr = sc0.transform(Xtr); Zte = sc0.transform(Xte)
        dd = min(d0, Ztr.shape[1], max(2, Ztr.shape[0] - 1))
        pca0 = PCA(n_components=dd, random_state=seed).fit(Ztr)
        Ptr = pca0.transform(Ztr); Pte = pca0.transform(Zte)
        site = tr["site"].astype(str).to_numpy()
        uniq, counts = np.unique(site, return_counts=True)
        ok = np.array([s in set(uniq[counts >= min_per_site]) for s in site])
        cap = max(k + 1, int((1.0 - keep_frac) * dd))  # max dims to remove (leave >= keep_frac*dd)
        removed = 0
        P = np.eye(dd)
        if ok.sum() >= min_per_site * 2 and len(np.unique(site[ok])) >= 2:
            for _ in range(n_iter):
                if removed >= cap:
                    break
                A = Ptr @ P
                ys = site[ok]
                if len(np.unique(ys)) < 2:
                    break
                try:
                    W = np.atleast_2d(LogisticRegression(max_iter=1000, C=1.0).fit(A[ok], ys).coef_)
                except Exception:
                    break
                _, s_, Vt = np.linalg.svd(W, full_matrices=False)
                rk = int(np.sum(s_ > 1e-8))
                if rk == 0:
                    break
                rk = min(rk, cap - removed)          # respect the removal cap
                B = Vt[:rk]
                P = P @ (np.eye(dd) - B.T @ B)        # project OUT the site-predictive subspace
                removed += rk
                try:
                    A2 = Ptr @ P
                    acc = LogisticRegression(max_iter=1000).fit(A2[ok], site[ok]).score(A2[ok], site[ok])
                    if acc < (1.5 / len(np.unique(site[ok]))):  # ~chance -> site linearly gone
                        break
                except Exception:
                    break
        Otr = Ptr @ P; Ote = Pte @ P
        # guard: if the residual collapsed (near-zero variance), fall back to identity-PCA so
        # the arm reports a real ΔC rather than a degenerate 0 (disclosed as insufficient rank).
        if np.allclose(Otr.std(0), 0):
            Otr, Ote = Ptr, Pte
        kk = min(k, dd, max(1, Otr.shape[0] - 1))
        p = PCA(n_components=kk, random_state=seed).fit(Otr)
        return p.transform(Otr), p.transform(Ote)
    return f


def _incremental(d, clin, emb_cols, transform, model, ns, nr, nb, seed, group_col="PtID",
                 tune=False, tag=""):
    """ΔC of (clinical+transformed-embedding) vs clinical, patient-clustered CI."""
    r_fus, ye, yt = oof_generic(d, clin, emb_cols, model, transform, ns, nr, seed, group_col,
                                tune, tag=(tag + ":fus") if tag else "")
    r_clin, _, _ = oof_generic(d, clin, emb_cols, model, None, ns, nr, seed, group_col,
                               tune, tag=(tag + ":clin") if tag else "")
    g = d.reset_index(drop=True)[group_col].astype(str).to_numpy()
    res = clustered_bootstrap_ci(g, ye, yt, r_fus, r_clin, n_boot=nb, seed=seed)
    res["c_clinical"] = cindex(ye, yt, r_clin)
    res["c_fusion"] = cindex(ye, yt, r_fus)
    return res


def _clin_lp(tr, te, clin_cols, seed):
    """Leakage-safe clinical linear predictor = the study's OWN elastic-net Cox risk
    on the full clinical block (incl. site dummies), fit on TRAIN only. Used as a
    single low-dim adjustment covariate so downstream lifelines Cox fits converge
    (a 40-strata site Cox does not). Returns (lp_tr, lp_te), higher = worse."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.impute import SimpleImputer
    Xtr = tr[clin_cols].to_numpy(float); Xte = te[clin_cols].to_numpy(float)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    y = Surv.from_arrays(tr["_event"].to_numpy().astype(bool), tr["_time"].to_numpy(float))
    est = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50,
                                 max_iter=100000, normalize=False).fit(Xtr, y)
    a = est.alphas_[len(est.alphas_) // 2]
    return np.asarray(est.predict(Xtr, alpha=a), float), np.asarray(est.predict(Xte, alpha=a), float)


# --------------------------------------------------------------------------- #
# I1  Minimum-detectable-effect / power simulation
# --------------------------------------------------------------------------- #
def power_mde(df, emb_name=PRIMARY_EMB, n_rep=300, betas=None, seed=1234, smoke=False):
    from lifelines import CoxPHFitter
    from scipy.stats import chi2
    if betas is None:
        betas = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25]
    if smoke:
        n_rep = 30; betas = [0.0, 0.3, 0.6, 1.0]
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.impute import SimpleImputer
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    n = len(d)
    # frozen real clinical linear predictor = the STUDY'S OWN elastic-net Cox risk
    # score on the full clinical block (incl. site dummies + ECD). Using the pipeline's
    # own estimator avoids the 40-strata lifelines convergence failure and keeps the
    # simulated baseline discrimination consistent with the reported clinical model.
    Xc = d[clin].to_numpy(float)
    Xc = SimpleImputer(strategy="median").fit_transform(Xc)
    Xc = StandardScaler().fit_transform(Xc)
    yc = Surv.from_arrays(d["_event"].to_numpy().astype(bool), d["_time"].to_numpy(float))
    est = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50,
                                 max_iter=100000, normalize=False).fit(Xc, yc)
    lp = est.predict(Xc, alpha=est.alphas_[len(est.alphas_) // 2])
    lp = np.asarray(lp, dtype=float); lp = lp - lp.mean()
    Ctime = d["_time"].to_numpy(float)  # real censoring/observation times
    n_events_real = int(d["_event"].sum())
    # covariate-weighted exposure so the beta=0 simulated event count matches the real
    # count (avoids Jensen inflation from exp(lp) that would make the MDE optimistic).
    exposure = float(np.sum(Ctime * np.exp(lp)))
    h0 = n_events_real / max(exposure, 1.0)  # exponential baseline matched to real rate

    from sksurv.linear_model import CoxPHSurvivalAnalysis
    groups = d["PtID"].astype(str).to_numpy()
    n_oof = 40 if not smoke else 8  # cap OOF-ΔC reps (the LR-test power uses all reps)

    def _oof_dc(b, tt, ev, dcseed):
        """OOF patient-grouped ΔC of [lp,b] vs [lp] -- SAME estimand/scale as the
        real observed +0.042 (so the power-at-observed mapping is like-for-like)."""
        r0 = np.full(n, np.nan); r1 = np.full(n, np.nan)
        X0 = lp.reshape(-1, 1); X1 = np.column_stack([lp, b])
        for tr, te in grouped_folds(groups, 5, dcseed):
            if ev[tr].sum() < 3:
                continue
            y = Surv.from_arrays(ev[tr].astype(bool), tt[tr])
            try:
                m0 = CoxPHSurvivalAnalysis().fit(X0[tr], y)
                m1 = CoxPHSurvivalAnalysis().fit(X1[tr], y)
                r0[te] = m0.predict(X0[te]); r1[te] = m1.predict(X1[te])  # both or neither
            except Exception:
                continue
        msk = np.isfinite(r0) & np.isfinite(r1)  # score BOTH arms on the SAME eyes
        if msk.sum() < 5 or ev[msk].sum() < 2:
            return np.nan
        c0 = cindex(ev.astype(bool), tt, r0, mask=msk)  # baseline [lp]
        c1 = cindex(ev.astype(bool), tt, r1, mask=msk)  # [lp, injected marker]
        return c1 - c0

    def one_rep(beta, rng, want_oof):
        b = rng.standard_normal(n)
        # -0.5*beta**2 mean-corrects the injected term so E[exp(beta*b-0.5*beta^2)]=1:
        # the marginal hazard/event count is held fixed across beta (a real biomarker
        # re-ranks patients, it does not change the observed event count) -> power is
        # not spuriously inflated at larger beta.
        lin = lp + beta * b - 0.5 * beta ** 2
        u = rng.uniform(size=n)
        Tsim = -np.log(u) / (h0 * np.exp(lin))
        ev = (Tsim <= Ctime).astype(int)
        tt = np.minimum(Tsim, Ctime)
        if ev.sum() < 5:
            return None
        sub = pd.DataFrame({"lp": lp, "b": b, "_t": tt, "_e": ev})
        try:
            m0 = CoxPHFitter().fit(sub[["lp", "_t", "_e"]], "_t", "_e")      # unpenalized -> valid LR
            m1 = CoxPHFitter().fit(sub[["lp", "b", "_t", "_e"]], "_t", "_e")
            lr = max(0.0, 2.0 * (m1.log_likelihood_ - m0.log_likelihood_))
            p = float(chi2.sf(lr, 1))
        except Exception:
            return None
        oof_dc = _oof_dc(b, tt, ev, seed + 13 * int(beta * 1000)) if want_oof else np.nan
        return p, oof_dc, int(ev.sum())

    rows = []
    for beta in betas:
        rng = np.random.default_rng(seed + int(beta * 1000))
        ps, dcs, evs = [], [], []
        for i in range(n_rep):
            r = one_rep(beta, rng, want_oof=(i < n_oof))
            if r is None:
                continue
            ps.append(r[0]); evs.append(r[2])
            if not np.isnan(r[1]):
                dcs.append(r[1])
        if ps:
            rows.append({
                "beta_logHR_perSD": beta, "HR_perSD": float(np.exp(beta)),
                "power_LRtest_a05": float(np.mean(np.array(ps) < 0.05)),
                "mean_oof_delta_c": float(np.mean(dcs)) if dcs else None,
                "mean_events": float(np.mean(evs)), "n_valid_reps": len(ps),
                "n_oof_reps": len(dcs), "_oof_delta_c_reps": [float(x) for x in dcs],
            })
            print(f"[I1] beta={beta} power={rows[-1]['power_LRtest_a05']:.2f} "
                  f"oofdC={rows[-1]['mean_oof_delta_c']}", flush=True)
    # MDE = smallest beta with power >= 0.8
    mde = next((r for r in rows if r["power_LRtest_a05"] >= 0.8), None)
    # observed FM ΔC from the primary run (NOT hard-coded): power at that OOF-scale effect
    obs_dc = None
    try:
        fr = json.loads((FS.OUT / "fusion_results.json").read_text())
        obs_dc = fr["primary_confirmatory"][emb_name]["full_patientCV"]["delta_c"]
    except Exception:
        obs_dc = None
    have = [r for r in rows if r.get("mean_oof_delta_c") is not None]
    nearest = (min(have, key=lambda r: abs(r["mean_oof_delta_c"] - obs_dc))
               if (have and obs_dc is not None) else None)
    # PU5: MDE under the STUDY'S ACTUAL decision rule (clustered-bootstrap ΔC CI excludes 0),
    # STRICTER than the nested-LR test above. The gate fires when the ΔC bootstrap lower bound > 0.
    # Threshold = the OBSERVED lower-CI offset (delta_c - ci_lo), which equals the true gate under
    # a percentile CI (no symmetry assumption). Report BOTH the ~50%-detection point (expected ΔC
    # reaches threshold) and the honest 80%-POWER point (>=80% of simulated ΔC clear it).
    gate_thr = boot_se = gate50 = gate80 = None
    try:
        ci = fr["primary_confirmatory"][emb_name]["full_patientCV"]["delta_ci"]
        dc0 = fr["primary_confirmatory"][emb_name]["full_patientCV"]["delta_c"]
        boot_se = (ci[1] - ci[0]) / (2 * 1.96)          # symmetric-normal reference only
        gate_thr = float(dc0 - ci[0])                    # observed lower-CI offset (the real gate)
        gate50 = next((r for r in have if r["mean_oof_delta_c"] >= gate_thr), None)
        gate80 = next((r for r in have if r.get("_oof_delta_c_reps")
                       and np.mean(np.asarray(r["_oof_delta_c_reps"]) >= gate_thr) >= 0.8), None)
    except Exception:
        pass

    def _pt(r):
        return None if r is None else {"HR_perSD": r.get("HR_perSD"),
                                       "mean_oof_delta_c": r.get("mean_oof_delta_c")}
    return {
        "endpoint": "A/failure", "embedding": emb_name, "n_eyes": n,
        "n_events_real": n_events_real, "h0_exp_baseline": h0, "n_rep": n_rep,
        "curve": rows,
        "MDE_80pct_power": mde,
        "MDE_under_study_gate": {
            "gate_threshold_delta_c": gate_thr, "boot_SE_of_delta_c_ref": boot_se,
            "point_50pct_detection": _pt(gate50),   # expected ΔC just reaches the gate threshold
            "MDE_80pct_power": _pt(gate80),          # >=80% of simulated ΔC clear the threshold
            "note": ("Gate threshold = the observed lower-CI offset (~%.3f); a ΔC must exceed it for "
                     "the bootstrap CI to exclude 0 -- a HIGHER bar than the nested-LR MDE. "
                     "point_50pct_detection is where the EXPECTED ΔC reaches threshold (~50%% power, "
                     "NOT an MDE); MDE_80pct_power is the honest 80%%-power effect. Both are OPTIMISTIC "
                     "floors: the bootstrap SE is anti-conservative (holds OOF risk fixed), so a "
                     "refit-aware gate needs an even larger true effect."
                     % (gate_thr if gate_thr else float('nan'))),
        },
        "observed_FM_delta_c": obs_dc,
        "power_at_observed_FM_delta_c": (nearest["power_LRtest_a05"] if nearest else None),
        "note": ("Semi-synthetic: real clinical elastic-net linear predictor (frozen) + real "
                 "censoring times; an iid N(0,1) biomarker of effect beta injected; "
                 "detector = nested-Cox partial-LR test (Vickers 2018). MDE is the "
                 "smallest true effect detectable at 80% power, reported as HR-per-SD. "
                 "CAVEATS: the injected marker is IDEALISED (iid, orthogonal to site/clinical), "
                 "so the MDE is a FLOOR -- a real embedding collinear with site (AUROC 0.8-0.98) "
                 "and ECD needs a LARGER true effect to be detected. mean_oof_delta_c is a "
                 "patient-grouped OUT-OF-FOLD ΔC on the SAME scale as the observed FM +0.042 "
                 "(not apparent). The injected term is mean-corrected (-0.5*beta^2) so event "
                 "count is held fixed across beta; exponential baseline matches count not shape. "
                 "Interprets the negative per Riley 2019."),
    }


# --------------------------------------------------------------------------- #
# I2  External published-model benchmarks
# --------------------------------------------------------------------------- #
def external_benchmarks(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin_full, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    scols = site_cols(df)
    # (a) O'Brien 2021 CPTS RSF: surgeon + eye-bank + intraop-complication +
    #     preservation + diagnosis. Surgeon/eye-bank not separately in this extract;
    #     SITE is the available operator/eye-bank proxy (CPTS RSF ranked them top-2).
    # donor_diab retained in O'Brien's FINAL RSF -> add it for strict source fidelity.
    rsf_cov = scols + ["op_complication", "presv_8to14", "presv_days", "dx_pace", "donor_diab"]
    rsf_cov = [c for c in rsf_cov if c in df.columns or c.startswith("site_")]
    r_rsf, ye, yt = oof_generic(d, rsf_cov, emb_cols, "rsf", None, ns, nr, seed)
    # (b) Terry 2018 covariate-explicit clinical+ECD Cox
    terry_cov = ["donor_diab", "op_complication", "dx_pace", "donor_age",
                 "donor_ecd", "donor_diam", "lens_phakic", "recip_diab",
                 "recip_iop", "recip_age", "fecd_grade", "presv_8to14"]
    terry_cov = [c for c in terry_cov if c in df.columns]
    r_terry, _, _ = oof_generic(d, terry_cov, emb_cols, "coxnet", None, ns, nr, seed, tune=True)
    g = d.reset_index(drop=True)["PtID"].astype(str).to_numpy()
    out = {
        "OBrien2021_RSF_proxy": {
            "covariates": "site(proxy for surgeon+eye-bank)+op_complication+preservation+diagnosis+donor_diab",
            "harrell_c": cindex(ye, yt, r_rsf), "ipcw_c": cindex_ipcw(ye, yt, r_rsf),
            "published_c": 0.71, "published_ref": "O'Brien JAMA Ophthalmol 2021 (PMC7758826)",
            "note": "surgeon+eye-bank absent in extract; site is the proxy. Top-2 published "
                    "predictors are operator/site = same nuisance class as the FM fingerprint. "
                    "Published 0.71 is an OOB (bootstrap) Harrell C without a CI; ours is a "
                    "stricter patient-grouped-CV C on fewer eyes/events -> not a like-for-like target.",
        },
        "TerryInformed_clinical_ECD_Cox": {
            "covariates": terry_cov, "harrell_c": cindex(ye, yt, r_terry),
            "ipcw_c": cindex_ipcw(ye, yt, r_terry),
            "published_c": None, "published_ref": "Terry Ophthalmology 2018 (PMC6196643)",
            "note": "Terry 2018 reported no discrimination C. Our covariate set is the study's "
                    "clinical+ECD block (Terry TESTED all these candidates); labeled 'Terry-informed' "
                    "rather than a literal recreation of Terry's parsimonious reported model.",
        },
    }
    # FM added value OVER each external model (does imaging beat the published model?)
    for name, cov in [("vs_OBrien_RSF_proxy", rsf_cov), ("vs_Terry_Cox", terry_cov)]:
        model = "rsf" if "OBrien" in name else "coxnet"
        tune = model == "coxnet"
        res = _incremental(d, cov, emb_cols, tf_pca(8), model, ns, nr, nb, seed, tune=tune)
        out[f"FM_added_value_{name}"] = {
            "delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
            "p_delta_le0": res.get("p_delta_le0"),
            "c_external": res.get("c_clinical"), "c_external_plus_FM": res.get("c_fusion"),
        }
    c_clin_p = _primary(emb_name, "full_patientCV", "c_clinical", default=cindex(ye, yt, r_terry))
    c_fus_p = _primary(emb_name, "full_patientCV", "c_fusion")
    ne_p = _primary(emb_name, "full_patientCV", "n_events")
    neye_p = _primary(emb_name, "full_patientCV", "n_eyes")
    out["study_clinical_ecd_c_for_reconciliation"] = c_clin_p
    out["study_fusion_c_for_reconciliation"] = c_fus_p
    _cc = ("%.3f" % c_clin_p) if isinstance(c_clin_p, (int, float)) else "n/a"
    _cf = ("%.3f" % c_fus_p) if isinstance(c_fus_p, (int, float)) else "n/a"
    _ne = ("%d" % int(ne_p)) if isinstance(ne_p, (int, float)) else "~69"
    _neye = ("%d" % int(neye_p)) if isinstance(neye_p, (int, float)) else "~931"
    out["_reconciliation_note"] = (
        "The public CPTS extract lacks the O'Brien-RSF top-2 predictors (surgeon, "
        "eye-bank identity); site is only a partial proxy (surgeon ~nested in site, "
        f"eye-bank cross-cuts sites). The {_cc}-vs-0.71 gap reflects (i) missing "
        f"operator/eye-bank covariates, (ii) fewer eyes/events ({_neye}/{_ne} vs 1330/81), and "
        "(iii) a STRICTER estimator (patient-grouped CV vs O'Brien's optimistic OOB "
        "bootstrap, reported without a CI) -- not cohort underperformance. The field "
        "ceiling is only ~0.70-0.71 (O'Brien RSF 0.71; Ang Front Med 2022 RSF 0.701, Cox "
        f"0.58-0.69; both with donor ECD non-significant), so our patient-CV fusion C={_cf} "
        "is COMPARABLE to the published OOB ceiling despite a stricter estimator -- but that "
        "ceiling is nuisance/operator-driven, and the FM 'improvement' re-supplies exactly "
        "that nuisance. The FM adds no value over the strongest baseline reachable here; any "
        "'win' over the weaker site-free Terry-informed Cox is the FM re-supplying site/ECD the "
        "baseline omits (see interpretation guard). No published model derives graft-survival "
        "discrimination from donor endothelial IMAGING (closest prior art: a 44-eye case-control "
        "rejection classifier, TVST 2023, acc 0.80-0.85 -- not a survival C).")
    return out


# --------------------------------------------------------------------------- #
# I3  Embedding-compression sensitivity
# --------------------------------------------------------------------------- #
def compression_robustness(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    arms = {}
    ks = [4, 8] if smoke else [4, 8, 16, 32, 64]
    for k in ks:
        res = _incremental(d, clin, emb_cols, tf_pca(k), "coxnet", ns, nr, nb, seed, tune=True)
        arms[f"pca_{k}"] = {"delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
                            "p_delta_le0": res.get("p_delta_le0"), "c_fusion": res.get("c_fusion")}
        print(f"[I3] pca_{k} dC={res.get('delta_c'):+.4f} CI={res.get('delta_ci')}", flush=True)
    if not smoke:
        for label, tf in [("full_embedding_elasticnet", tf_full()),
                          ("supervised_pls_8", tf_pls(8))]:
            print(f"[I3] starting {label} arm (slow: full-dim elastic-net) ...", flush=True)
            res = _incremental(d, clin, emb_cols, tf, "coxnet", ns, nr, nb, seed, tune=True,
                               tag=f"I3:{label}")
            arms[label] = {"delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
                           "p_delta_le0": res.get("p_delta_le0"), "c_fusion": res.get("c_fusion")}
            print(f"[I3] {label} dC={res.get('delta_c'):+.4f} CI={res.get('delta_ci')}", flush=True)
    arms["_clinical_baseline_c"] = _incremental(d, clin, emb_cols, tf_pca(8), "coxnet",
                                                ns, nr, nb, seed, tune=True).get("c_clinical")
    return {"endpoint": "A/failure", "embedding": emb_name, "arms": arms,
            "note": "If ΔC stays flat/≤0 as compression is relaxed (more PCs / full-dim / "
                    "supervised PLS), the negative is not a PCA-8 compression artifact."}


# --------------------------------------------------------------------------- #
# I4  Site-preserving negative controls
# --------------------------------------------------------------------------- #
def site_preserving_controls(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    clin_nosite = [c for c in clin if not c.startswith("site_")]
    scols = site_cols(df)
    out = {}
    # real FM over clin-no-site (so the site block can compete on equal footing)
    out["FM_pca8_over_clin_nosite"] = _pick(_incremental(d, clin_nosite, emb_cols, tf_pca(8),
                                                          "coxnet", ns, nr, nb, seed, tune=True))
    # JL random projection of the embedding (retains info incl. site) over clin-no-site
    out["JL_randproj8_over_clin_nosite"] = _pick(_incremental(d, clin_nosite, emb_cols, tf_randproj(8),
                                                              "coxnet", ns, nr, nb, seed, tune=True))
    # site-one-hot-only block over clin-no-site (pure device/operator fingerprint)
    r_site, ye, yt = oof_generic(d, clin_nosite + scols, None, "coxnet", None, ns, nr, seed, tune=True)
    r_base, _, _ = oof_generic(d, clin_nosite, None, "coxnet", None, ns, nr, seed, tune=True)
    g = d.reset_index(drop=True)["PtID"].astype(str).to_numpy()
    res = clustered_bootstrap_ci(g, ye, yt, r_site, r_base, n_boot=nb, seed=seed)
    out["site_onehot_only_over_clin_nosite"] = {"delta_c": res.get("delta_c"),
                                                "delta_ci": res.get("delta_ci"),
                                                "p_delta_le0": res.get("p_delta_le0")}
    return {"endpoint": "A/failure", "embedding": emb_name, "controls": out,
            "note": "If JL-projection and/or site-only reproduce the FM's ΔC, the weak "
                    "'fusion beats noise' signal is a device/site artifact, not biology."}


def _pick(res):
    return {"delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
            "p_delta_le0": res.get("p_delta_le0"), "c_clinical": res.get("c_clinical"),
            "c_fusion": res.get("c_fusion")}


# --------------------------------------------------------------------------- #
# I5  Harmonization (site-conditional centering) test
# --------------------------------------------------------------------------- #
def harmonization_test(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    clin_nosite = [c for c in clin if not c.startswith("site_")]
    out = {}
    # patient-CV: raw PCA vs harmonized PCA (both over full clinical incl. site)
    out["patientCV_raw_pca8"] = _pick(_incremental(d, clin, emb_cols, tf_pca(8), "coxnet",
                                                    ns, nr, nb, seed, tune=True))
    out["patientCV_harmonized_pca8"] = _pick(_incremental(d, clin, emb_cols, tf_harmonize(8), "coxnet",
                                                           ns, nr, nb, seed, tune=True))
    # ComBat (location+SCALE) and CORAL (covariance) remove higher-order device axes that
    # additive-only centering leaves behind. If ΔC only collapses once these are removed,
    # the residual signal was a multiplicative/orientation fingerprint, not biology.
    out["patientCV_combat_pca8"] = _pick(_incremental(d, clin, emb_cols, tf_combat(8), "coxnet",
                                                      ns, nr, nb, seed, tune=True, tag="I5:combat"))
    out["patientCV_coral_pca8"] = _pick(_incremental(d, clin, emb_cols, tf_coral(8), "coxnet",
                                                     ns, nr, nb, seed, tune=True, tag="I5:coral"))
    # INLP removes the entire linearly-site-predictive subspace (strongest device ablation).
    out["patientCV_inlp_pca8"] = _pick(_incremental(d, clin, emb_cols, tf_inlp(8), "coxnet",
                                                    ns, nr, nb, seed, tune=True, tag="I5:inlp"))
    # leave-site-out (site dropped from clinical so it can't leak): raw vs harmonized
    out["siteCV_raw_pca8"] = _pick(_incremental(d, clin_nosite, emb_cols, tf_pca(8), "coxnet",
                                                ns, nr, nb, seed, group_col="site", tune=True))
    out["siteCV_harmonized_pca8"] = _pick(_incremental(d, clin_nosite, emb_cols, tf_harmonize(8), "coxnet",
                                                        ns, nr, nb, seed, group_col="site", tune=True))
    out["siteCV_combat_pca8"] = _pick(_incremental(d, clin_nosite, emb_cols, tf_combat(8), "coxnet",
                                                   ns, nr, nb, seed, group_col="site", tune=True,
                                                   tag="I5:combat_site"))
    return {"endpoint": "A/failure", "embedding": emb_name, "arms": out,
            "note": "COMPLEMENTARY (not nested/ordered) device-axis ablations: tf_harmonize removes "
                    "the additive site LOCATION; ComBat (patientCV_combat) the per-site SCALE; CORAL "
                    "(patientCV_coral) the per-site COVARIANCE/orientation; INLP (patientCV_inlp) the "
                    "linearly-site-mean-PREDICTIVE subspace (rank-capped to leave >=50% of the "
                    "subspace, so it is a PARTIAL linear guarding, not a full ablation). Each targets "
                    "a different moment, so none is 'stronger' than the others. IMPORTANT SYMMETRY: "
                    "because site AND any site-CORRELATED biology are removed together, ΔC COLLAPSING "
                    "under these cannot by itself prove the signal 'was a device artifact' -- it shows "
                    "the incremental signal is not site-INDEPENDENT. The strong device reading rests on "
                    "the PRIOR (embedding->site AUROC 0.80-0.98), not on collapse alone. ΔC PERSISTING "
                    "is likewise NOT proof of biology (residual nonlinear structure may remain). "
                    "Caveat: in the leave-site-out arm every test site is unseen, so its embedding is "
                    "only globally centered (fallback) -> that arm harmonizes the test side weakly."}


# --------------------------------------------------------------------------- #
# I6  Reviewer-standard incremental statistics
# --------------------------------------------------------------------------- #
def incremental_stats(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234,
                      horizons=(365, 1095), smoke=False):
    from lifelines import CoxPHFitter
    from scipy.stats import chi2
    if smoke:
        nr = 1; nb = 200
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    num_clin = [c for c in clin if not c.startswith("site_")]
    out = {"endpoint": "A/failure", "embedding": emb_name}

    # (1) nested-Cox partial-likelihood-ratio test (added value of the embedding over
    #     the study's clinical risk score). reduced = Cox(clinical_lp); full = + k PCs.
    #     UNPENALIZED (penalizer would make 2*dLL not chi2_df -> auditor-confirmed
    #     fake-clean negative). Adjusting via the frozen clinical elastic-net lp (which
    #     already embeds site) keeps the fit low-dim (1 vs 1+k) so it converges where a
    #     40-strata site Cox does not; the PCs must still beat the site-inclusive score.
    kpc = 8
    Xe = StandardScaler().fit_transform(d[emb_cols].to_numpy(float))
    pcs = PCA(n_components=kpc, random_state=seed).fit_transform(Xe)
    lp_full, _ = _clin_lp(d, d, clin, seed)  # in-sample clinical risk score
    b0 = pd.DataFrame({"lp": lp_full, "_event": d["_event"].to_numpy(),
                       "_time": d["_time"].to_numpy()})
    b1 = b0.join(pd.DataFrame({f"pc{j}": pcs[:, j] for j in range(kpc)}))
    try:
        m0 = CoxPHFitter(penalizer=0.0).fit(b0, "_time", "_event")
        m1 = CoxPHFitter(penalizer=0.0).fit(b1, "_time", "_event")
        lr = max(0.0, 2.0 * (m1.log_likelihood_ - m0.log_likelihood_))
        out["nested_LR_test"] = {"lr_stat": float(lr), "df": kpc,
                                 "p_value": float(chi2.sf(lr, kpc)),
                                 "adjustment": "clinical elastic-net lp (embeds site)",
                                 "note": "in-sample UNPENALIZED nested partial-LR test of k=8 embedding "
                                         "PCs over the clinical risk score (Vickers 2018). IN-SAMPLE: a "
                                         "SIGNIFICANT p here is EXPECTED (8 extra PCs overfit + carry the "
                                         "site fingerprint) and does NOT establish generalizable added "
                                         "value; the OUT-OF-FOLD paired ΔC (CI incl 0), OOF Uno's-C, and "
                                         "OOF IDI/NRI are the arbiters. A NON-significant p would itself "
                                         "harden the negative."}
    except Exception as e:
        out["nested_LR_test"] = {"error": str(e)}

    # (2) paired Uno's IPCW-C (clinical vs fusion), OOF
    r_clin, ye, yt = oof_risk(d, clin, endpoint="failure", model="coxnet",
                              n_splits=ns, n_repeats=nr, seed0=seed, tune=True)
    r_fus, _, _ = oof_risk(d, clin, endpoint="failure", model="coxnet", n_splits=ns,
                           n_repeats=nr, seed0=seed, emb_cols=emb_cols, n_pca=kpc,
                           emb_mode="pca", tune=True)
    out["uno_ipcw_c"] = {"clinical": cindex_ipcw(ye, yt, r_clin),
                         "fusion": cindex_ipcw(ye, yt, r_fus),
                         "harrell_clinical": cindex(ye, yt, r_clin),
                         "harrell_fusion": cindex(ye, yt, r_fus)}
    # (2b) paired Uno IPCW-C delta WITH a patient-clustered bootstrap CI (the
    #      censoring-adjusted analogue of the primary Harrell ΔC; both auditors flagged
    #      that the point estimates above lacked a CI). This is the reviewer-preferred
    #      discrimination test at 92.6% censoring.
    g6 = d["PtID"].astype(str).to_numpy()
    out["uno_ipcw_c_delta"] = _ipcw_delta_ci(g6, ye, yt, r_fus, r_clin, n_boot=nb, seed=seed)
    # (2c) IPCW time-dependent (cumulative/dynamic) AUC at the horizons -- censoring-aware
    #      discrimination, replacing the complete-case-at-horizon recoding for this purpose.
    out["time_dependent_auc_ipcw"] = _td_auc(ye, yt, r_fus, r_clin, list(horizons))

    # (3)+(4)+(5): OOF predicted risk at horizons for calibration / IDI-NRI / DCA.
    risk_h = _oof_survival_risk(d, clin, emb_cols, kpc, ns, nr, seed, horizons)
    out["_survival_risk_coverage"] = risk_h.get("_coverage")
    out["_stats_caveat"] = ("Calibration/IDI/NRI/DCA use a complete-case-at-horizon binary "
                            "recoding (eyes censored before the horizon are excluded, no IPCW); "
                            "absolute values are approximate but the paired clinical-vs-fusion "
                            "contrast is fair. Both arms now use a MATCHED CoxPH penalizer (0.05), "
                            "so the calibration-slope contrast is no longer a shrinkage artifact "
                            "(previously clinical 0.0 / fusion 0.05, which flattered fusion). "
                            "IDI/NRI now carry patient-clustered bootstrap CIs. The censoring-adjusted "
                            "discrimination ARBITERS are uno_ipcw_c_delta (paired Uno IPCW-C ΔC with "
                            "bootstrap CI) and time_dependent_auc_ipcw; calibration slope remains "
                            "regularization-sensitive and is supporting, not confirmatory.")
    out["calibration"] = {}
    out["idi_nri"] = {}
    out["decision_curve"] = {}
    for h in horizons:
        pc = risk_h["clinical"][h]; pf = risk_h["fusion"][h]
        ev_by = (ye & (yt <= h))          # had event by horizon
        atrisk = (yt >= h) | ev_by        # observed status defined by horizon
        out["calibration"][str(h)] = _calibration(pc, pf, ev_by, atrisk)
        out["idi_nri"][str(h)] = _idi_nri(pc, pf, ev_by, atrisk, groups=g6, n_boot=nb, seed=seed)
        out["decision_curve"][str(h)] = _dca(pc, pf, ev_by, atrisk)
    # PU3: paired IPCW Brier score at the horizons (censoring-aware absolute predictive
    #      accuracy) reusing the OOF survival F(t) already computed -- no new model fits.
    try:
        from sksurv.metrics import brier_score as _bs
        finite = np.ones(len(d), bool)
        for h in horizons:
            finite &= np.isfinite(risk_h["clinical"][h]) & np.isfinite(risk_h["fusion"][h])
        # horizons must lie within the FINITE test subset's follow-up support
        tmax = float(yt[finite].max()) if finite.any() else 0.0
        hs = [h for h in horizons if h < tmax]
        if hs and finite.sum() > 30:
            surv_all = Surv.from_arrays(ye, yt)
            surv_f = Surv.from_arrays(ye[finite], yt[finite])
            brier = {}
            for arm in ("clinical", "fusion"):
                est = np.clip(np.column_stack([1.0 - risk_h[arm][h][finite] for h in hs]), 0.0, 1.0)
                tb, bs = _bs(surv_all, surv_f, est, hs)
                brier[arm] = {str(int(t)): float(b) for t, b in zip(tb, bs)}
            out["ipcw_brier"] = {
                "clinical": brier["clinical"], "fusion": brier["fusion"],
                "delta_fus_minus_clin": {str(int(h)): float(brier["fusion"][str(int(h))]
                                         - brier["clinical"][str(int(h))]) for h in hs},
                "n_scored": int(finite.sum()),
                "note": ("IPCW Brier (lower=better), clinical vs fusion, on OOF survival curves. A "
                         "delta >= 0 (fusion not lower) is CONSISTENT WITH the FM not improving "
                         "absolute predictive accuracy. This point estimate has no CI; a small "
                         "negative delta (fusion nominally lower) is likewise NOT evidence of "
                         "improvement without one -- read alongside the CI-bearing uno_ipcw_c_delta.")}
        else:
            out["ipcw_brier"] = {"note": "insufficient finite OOF coverage for Brier"}
    except Exception as e:
        out["ipcw_brier"] = {"error": str(e)[:140]}
    return out


def _oof_survival_risk(d, clin, emb_cols, kpc, ns, nr, seed, horizons):
    """OOF cumulative-incidence risk F(t)=1-S(t) at horizons for clinical & fusion,
    fit IN-FOLD only. Both arms use the frozen clinical elastic-net lp (embeds site)
    as the adjustment; fusion adds k in-fold PCs. Lifelines Cox on lp[+PCs] is low-dim
    (1 or 1+k covariates) so it converges (unlike a 40-strata site Cox)."""
    from lifelines import CoxPHFitter
    groups = d["PtID"].astype(str).to_numpy()
    n = len(d)
    risk = {"clinical": {h: np.full(n, np.nan) for h in horizons},
            "fusion": {h: np.full(n, np.nan) for h in horizons}}
    cnt = {"clinical": np.zeros(n), "fusion": np.zeros(n)}
    accum = {"clinical": {h: np.zeros(n) for h in horizons},
             "fusion": {h: np.zeros(n) for h in horizons}}
    fail = {"fold_fit_errors": 0}
    for rep in range(nr):
        s = seed + rep * 101
        for tr_mask, te_mask in grouped_folds(groups, ns, s):
            tr = d[tr_mask]; te = d[te_mask]
            if tr["_event"].sum() < 5:
                continue
            try:
                lp_tr, lp_te = _clin_lp(tr, te, clin, s)
            except Exception:
                fail["fold_fit_errors"] += 1
                continue
            sc = StandardScaler().fit(tr[emb_cols].to_numpy(float))
            p = PCA(n_components=min(kpc, tr_mask.sum() - 1), random_state=s).fit(
                sc.transform(tr[emb_cols].to_numpy(float)))
            ztr = p.transform(sc.transform(tr[emb_cols].to_numpy(float)))
            zte = p.transform(sc.transform(te[emb_cols].to_numpy(float)))
            idx = np.where(te_mask)[0]
            for arm, add in [("clinical", False), ("fusion", True)]:
                Xtr = pd.DataFrame({"lp": lp_tr}); Xte = pd.DataFrame({"lp": lp_te})
                if add:
                    for j in range(ztr.shape[1]):
                        Xtr[f"pc{j}"] = ztr[:, j]; Xte[f"pc{j}"] = zte[:, j]
                Xtr["_event"] = tr["_event"].to_numpy(); Xtr["_time"] = tr["_time"].to_numpy()
                try:
                    # MATCHED penalizer across arms (was 0.0 clinical / 0.05 fusion, which
                    # shrank only fusion and made its calibration slope read spuriously
                    # better -> a regularization artifact, not embedding information).
                    cph = CoxPHFitter(penalizer=0.05).fit(Xtr, "_time", "_event")
                    sf = cph.predict_survival_function(Xte, times=list(horizons))
                    for h in horizons:
                        accum[arm][h][idx] += (1.0 - sf.loc[h].to_numpy())
                    cnt[arm][idx] += 1
                except Exception:
                    fail["fold_fit_errors"] += 1
                    continue
    for arm in ("clinical", "fusion"):
        v = cnt[arm] > 0
        for h in horizons:
            risk[arm][h][v] = accum[arm][h][v] / cnt[arm][v]
    risk["_coverage"] = {"n_eyes_scored_clinical": int((cnt["clinical"] > 0).sum()),
                         "n_eyes_scored_fusion": int((cnt["fusion"] > 0).sum()),
                         "n_total": int(n), "fold_fit_errors": int(fail["fold_fit_errors"])}
    return risk


def _calibration(pc, pf, ev_by, atrisk):
    m = atrisk & np.isfinite(pc) & np.isfinite(pf)
    if m.sum() < 30:
        return {"n": int(m.sum()), "note": "too few at-risk"}
    y = ev_by[m].astype(float)
    out = {}
    for name, p in [("clinical", pc[m]), ("fusion", pf[m])]:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        # calibration slope: logistic regression of event on logit(pred); slope=1 ideal
        from sklearn.linear_model import LogisticRegression
        lo = np.log(p / (1 - p)).reshape(-1, 1)
        try:
            lr = LogisticRegression(penalty=None, max_iter=1000).fit(lo, y)
            slope = float(lr.coef_[0][0])
        except Exception:
            slope = None
        # ICI: mean|pred - loess-smoothed observed| (decile approximation)
        order = np.argsort(p); yb = y[order]; pb = p[order]
        bins = np.array_split(np.arange(len(pb)), 10)
        ici = float(np.mean([abs(pb[b].mean() - yb[b].mean()) for b in bins if len(b)]))
        out[name] = {"calibration_slope": slope, "ICI_decile": ici,
                     "observed_event_rate": float(y.mean()), "mean_predicted": float(p.mean())}
    return out


def _idi_nri(pc, pf, ev_by, atrisk, groups=None, n_boot=0, seed=0):
    m = atrisk & np.isfinite(pc) & np.isfinite(pf)
    if m.sum() < 30:
        return {"n": int(m.sum())}
    y = ev_by[m].astype(bool); a = pc[m]; b = pf[m]
    if y.sum() < 3 or (~y).sum() < 3:
        return {"n": int(m.sum()), "note": "too few events/nonevents"}

    def _stat(yy, aa, bb):
        e, ne = yy, ~yy
        if e.sum() < 1 or ne.sum() < 1:
            return np.nan, np.nan
        # survival IDI (Pencina/Uno): mean risk change in events minus in nonevents
        idi = (bb[e].mean() - aa[e].mean()) - (bb[ne].mean() - aa[ne].mean())
        # continuous NRI: P(up|event)-P(down|event) + P(down|nonevent)-P(up|nonevent)
        nri = ((np.mean(bb[e] > aa[e]) - np.mean(bb[e] < aa[e]))
               + (np.mean(bb[ne] < aa[ne]) - np.mean(bb[ne] > aa[ne])))
        return idi, nri

    idi, nri = _stat(y, a, b)
    res = {"IDI": float(idi), "continuous_NRI": float(nri),
           "n_events": int(y.sum()), "n": int(m.sum())}
    if groups is not None and n_boot:  # patient-clustered bootstrap CI
        g = np.asarray(groups)[m]; uniq = np.unique(g)
        by = {u: np.where(g == u)[0] for u in uniq}
        rng = np.random.default_rng(seed); idis, nris = [], []
        for _ in range(int(n_boot)):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by[u] for u in pick])
            ii, nn = _stat(y[idx], a[idx], b[idx])
            if np.isfinite(ii):
                idis.append(ii); nris.append(nn)
        if len(idis) >= 50:
            res["IDI_ci"] = [float(np.percentile(idis, 2.5)), float(np.percentile(idis, 97.5))]
            res["NRI_ci"] = [float(np.percentile(nris, 2.5)), float(np.percentile(nris, 97.5))]
    return res


def _dca(pc, pf, ev_by, atrisk):
    m = atrisk & np.isfinite(pc) & np.isfinite(pf)
    if m.sum() < 30:
        return {"n": int(m.sum())}
    y = ev_by[m].astype(float); N = len(y); prev = y.mean()
    ts = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    curve = {}
    for name, p in [("clinical", pc[m]), ("fusion", pf[m]), ("treat_all", None)]:
        nb = {}
        for t in ts:
            if name == "treat_all":
                nb[str(t)] = float(prev - (1 - prev) * (t / (1 - t)))
            else:
                flag = p >= t
                tp = np.mean(flag & (y == 1)); fp = np.mean(flag & (y == 0))
                nb[str(t)] = float(tp - fp * (t / (1 - t)))
        curve[name] = nb
    curve["prevalence"] = float(prev)
    return curve


def _ipcw_delta_ci(groups, ye, yt, risk_fus, risk_clin, tau=None, n_boot=1000, seed=0):
    """Patient-clustered bootstrap of the paired Uno IPCW-C delta (fusion - clinical).
    Under 92.6% censoring, Harrell's C is upward-biased and Uno's IPCW-C is the
    reviewer-preferred discrimination metric; this supplies the CI the point
    estimates lacked. Same anti-conservative caveat as clustered_bootstrap_ci
    (holds the OOF risk vectors fixed -> Var(C|preds) only)."""
    from sksurv.metrics import concordance_index_ipcw as _cix
    ok = np.isfinite(risk_fus) & np.isfinite(risk_clin)
    ye = ye[ok].astype(bool); yt = yt[ok].astype(float)
    rf = np.asarray(risk_fus)[ok]; rc = np.asarray(risk_clin)[ok]
    g = np.asarray(groups)[ok]
    if ye.sum() < 5:
        return {"note": "too few events for IPCW-C delta"}
    surv = Surv.from_arrays(ye, yt)
    if tau is None:
        tau = float(np.percentile(yt[ye], 90))

    def _c(s, r, tau_local):
        try:
            return float(_cix(s, s, r, tau=tau_local)[0])
        except Exception:
            return np.nan
    c_f = _c(surv, rf, tau); c_c = _c(surv, rc, tau); obs = c_f - c_c
    uniq = np.unique(g); by = {u: np.where(g == u)[0] for u in uniq}
    rng = np.random.default_rng(seed); deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[u] for u in pick])
        s = Surv.from_arrays(ye[idx], yt[idx])
        # per-resample tau: never exceed this resample's largest event time (else
        # concordance_index_ipcw raises and the resample is silently dropped, biasing
        # the CI toward long-follow-up resamples)
        ev_t = yt[idx][ye[idx]]
        if not len(ev_t):
            continue
        tau_r = min(tau, float(ev_t.max()))
        cf = _c(s, rf[idx], tau_r); cc = _c(s, rc[idx], tau_r)
        if np.isfinite(cf) and np.isfinite(cc):
            deltas.append(cf - cc)
    deltas = np.asarray(deltas, float)
    if len(deltas) < 50:
        return {"ipcw_c_clinical": c_c, "ipcw_c_fusion": c_f, "delta_ipcw_c": float(obs),
                "note": "insufficient valid bootstrap resamples for CI"}
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"ipcw_c_clinical": c_c, "ipcw_c_fusion": c_f, "delta_ipcw_c": float(obs),
            "delta_ci": [float(lo), float(hi)], "p_delta_le0": float(np.mean(deltas <= 0)),
            "tau_days": float(tau), "n_boot_valid": int(len(deltas))}


def _td_auc(ye, yt, risk_fus, risk_clin, horizons):
    """Uno IPCW time-dependent cumulative/dynamic AUC (censoring-aware) at each
    horizon, clinical vs fusion, on a shared finite-risk mask (paired). Replaces
    I6's earlier censoring-naive complete-case-at-horizon recoding for discrimination."""
    ok = np.isfinite(risk_fus) & np.isfinite(risk_clin)
    yeo = ye[ok].astype(bool); yto = yt[ok].astype(float)
    surv = Surv.from_arrays(yeo, yto)
    times = [int(h) for h in horizons if (yto[yeo] > 0).any() and (yto[yeo] >= h).any() and h < yto.max()]
    res = {"horizons_used": times}
    if not times:
        return {"note": "no valid horizon for time-dependent AUC"}
    for name, r in [("clinical", np.asarray(risk_clin)[ok]), ("fusion", np.asarray(risk_fus)[ok])]:
        try:
            auc, mean_auc = cumulative_dynamic_auc(surv, surv, r, times)
            res[name] = {"auc_at_times": [float(a) for a in np.atleast_1d(auc)],
                         "mean_auc": float(mean_auc)}
        except Exception as e:
            res[name] = {"error": str(e)[:140]}
    if all("mean_auc" in res.get(k, {}) for k in ("clinical", "fusion")):
        res["delta_mean_auc_fus_minus_clin"] = float(
            res["fusion"]["mean_auc"] - res["clinical"]["mean_auc"])
    return res


# --------------------------------------------------------------------------- #
# I7  Cause-specific endothelial endpoint (genuine competing risks)
# --------------------------------------------------------------------------- #
def cause_specific(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    cause_path = IN / "cpts_fail_cause.parquet"
    if not cause_path.exists():
        return {"error": f"missing {cause_path}; run build_cause.py first"}
    cause = pd.read_parquet(cause_path)
    cause["PtID"] = cause["PtID"].astype(str); cause["Eye"] = cause["Eye"].astype(str).str.upper()
    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.merge(cause[["PtID", "Eye", "fail_cause"]], on=["PtID", "Eye"], how="left")

    results = {}
    # (a) cause-specific ENDOTHELIAL endpoint: event = endothelial-decomp failure;
    #     all other failures treated as competing (censored at their failure time).
    de = d.copy()
    is_fail = de["_event"] == 1
    de["_event"] = ((is_fail) & (de["fail_cause"] == "endo")).astype(int)
    # competing failures: keep their observed time but as censoring (event=0) -> cause-specific hazard
    results["endothelial_cause_specific"] = _cause_arm(de, clin, emb_cols, ns, nr, nb, seed)

    # (b) chronic (non-primary-donor-failure) endpoint: drop day-1 donor-QC events
    dc = d.copy()
    dc["_event"] = ((dc["_event"] == 1) & (dc["fail_cause"] != "primary")).astype(int)
    results["nonprimary_failure_cause_specific"] = _cause_arm(dc, clin, emb_cols, ns, nr, nb, seed)

    results["_cause_counts"] = d.loc[d["_event"] == 1, "fail_cause"].value_counts(dropna=False).to_dict()
    results["note"] = ("Cause-specific hazards (competing failures censored). Recipient death "
                       "is NOT ascertainable from this CPTS release at all: CPTSEyeFinalStatus."
                       "EyeFinStatReas has four levels and none is a death or vital-status "
                       "level, and no other released table carries recipient vital status "
                       "(EBDonor's Death* fields describe the DONOR). A death competing-risk "
                       "therefore cannot be estimated here, rather than being estimated as "
                       "zero; see dataset_summary.json death_ascertainment. Failure-cause is "
                       "the real competing structure. "
                       "Fine-Gray subdistribution not run (no in-env implementation); "
                       "cause-specific is the appropriate etiologic model. Severely power-limited "
                       "(endothelial n_events~14) -> exploratory.")
    return results


def _cause_arm(d, clin, emb_cols, ns, nr, nb, seed):
    n_ev = int(d["_event"].sum())
    if n_ev < 8:
        res = _incremental(d, clin, emb_cols, tf_pca(8), "coxnet", ns, max(1, nr // 2), nb, seed, tune=False)
    else:
        res = _incremental(d, clin, emb_cols, tf_pca(8), "coxnet", ns, nr, nb, seed, tune=True)
    return {"n_events": n_ev, "delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
            "p_delta_le0": res.get("p_delta_le0"), "c_clinical": res.get("c_clinical"),
            "c_fusion": res.get("c_fusion")}


# --------------------------------------------------------------------------- #
# GATE  Re-adjudicate the two pre-registered backstop legs the post-run audit
#       flagged as internally invalid AS REPORTED. Neither changes the verdict
#       (the gate already FAILS on the three ΔC-CI legs), but both, done correctly,
#       remove the only two legs that "passed positive", so the NEGATIVE is clean:
#   PU2  the within-fold ΔC "significance" treated 25 (5rep x 5fold) ΔC as iid, but
#        the 5 repeats reuse the SAME eyes -> pseudo-replication; the honest SE
#        clusters by repeat (n=nr).
#   PU1  the base conditional-permutation null used an UNTUNED single-repeat coxnet,
#        so its null centered near -0.11 and perm_p tested "the embedding is not pure
#        noise given clinical", NOT "the embedding adds incremental discrimination".
#        Recompute obs+null with the SAME tuned single-repeat estimator (coherent).
# --------------------------------------------------------------------------- #
def _wf_delta_by_rep(d, clin, emb_cols, model, ns, nr, seed, group_col, n_pca=8, tune=True):
    """Per-(rep,fold) within-fold ΔC (fusion - clinical); all impute/scale/PCA/α-tuning
    fit inside the training fold; folds grouped by group_col. Returns the iid-over-folds
    SE (anti-conservative; what the base gate used) AND the repeat-clustered SE (less
    anti-conservative). NOTE: even the repeat-clustered SE is a CV-repartition-variance
    quantity -- it does NOT capture the sampling variability of which ~69 events occurred
    (that is the primary clustered-bootstrap CI's job); it uses a t(nr-1) quantile."""
    from scipy.stats import t as _t
    d = d.reset_index(drop=True)
    groups = d[group_col].astype(str).to_numpy()
    ev = d["_event"].to_numpy().astype(bool); tt = d["_time"].to_numpy().astype(float)
    per_rep = []
    for rep in range(nr):
        seed_r = seed + rep * 101
        fold_deltas = []
        for tr_mask, te_mask in grouped_folds(groups, ns, seed_r):
            tr = d[tr_mask]; te = d[te_mask]
            if tr["_event"].sum() < 3:
                continue
            Xc_tr, Xc_te = build_block(tr, te, clin)
            gtr = tr[group_col].astype(str).to_numpy() if tune else None
            ytr = Surv.from_arrays(tr["_event"].to_numpy().astype(bool),
                                   tr["_time"].to_numpy().astype(float))
            r_clin = fit_predict_risk(Xc_tr, ytr, Xc_te, model, seed_r, tune=tune, groups_tr=gtr)
            Etr, Ete = FS.reduce_emb(tr, te, emb_cols, n_pca, seed_r, mode="pca")
            r_fus = fit_predict_risk(np.hstack([Xc_tr, Etr]), ytr, np.hstack([Xc_te, Ete]),
                                     model, seed_r, tune=tune, groups_tr=gtr)
            idx = np.where(te_mask)[0]
            cc = cindex(ev[idx], tt[idx], r_clin); cf = cindex(ev[idx], tt[idx], r_fus)
            if not (np.isnan(cc) or np.isnan(cf)):
                fold_deltas.append(float(cf - cc))
        if fold_deltas:
            per_rep.append(fold_deltas)
    allf = [x for fr in per_rep for x in fr]
    repm = [float(np.mean(fr)) for fr in per_rep]

    def _sig(mean, se, dof):
        crit = float(_t.ppf(0.975, dof)) if dof >= 1 else 1.96  # t(dof); ~1.96 as dof->inf
        return {"mean": float(mean), "se": float(se), "t_crit": crit,
                "lower_ci": float(mean - crit * se),
                "sig_positive": bool((mean - crit * se) > 0)}
    out = {"n_folds": len(allf), "n_repeats": len(repm),
           "mean_delta_c": (float(np.mean(allf)) if allf else None)}
    if len(allf) >= 2:
        out["iid_over_folds_SE"] = _sig(np.mean(allf), np.std(allf, ddof=1) / np.sqrt(len(allf)),
                                        len(allf) - 1)
    if len(repm) >= 2:
        out["repeat_clustered_SE"] = _sig(np.mean(repm), np.std(repm, ddof=1) / np.sqrt(len(repm)),
                                          len(repm) - 1)
    return out


def gate_readjudication(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, seed=1234, smoke=False, n_perm=100):
    if smoke:
        nr = 2; n_perm = 15
    dA, clinA, _, embA = make_design(df, "A", "failure", emb_name)
    clinA_ns = [c for c in clinA if not c.startswith("site_")]
    dF, clinF, _, embF = make_design(df, "A", "failure", emb_name, within_fecd=True)
    out = {"note": ("Re-adjudicates the ONLY two pre-registered legs that 'passed positive' "
                    "in the base run. The verdict is unchanged (the gate already FAILS on the "
                    "three ΔC-CI legs); this shows those two legs are not trustworthy evidence "
                    "for a positive either, so the NEGATIVE is clean.")}
    out["PU2_within_fold_delta_c_SE"] = {
        "patientCV": _wf_delta_by_rep(dA, clinA, embA, "coxnet", ns, nr, seed, "PtID"),
        "siteCV_nosite": _wf_delta_by_rep(dA, clinA_ns, embA, "coxnet", ns, nr, seed, "site"),
        "within_fecd_patientCV": _wf_delta_by_rep(dF, clinF, embF, "coxnet", ns, nr, seed, "PtID"),
        "interpretation": ("The base gate declared the leave-site-out leg 'sig positive' using the "
                           "iid-over-25-folds SE, which is anti-conservative because the 5 repeats "
                           "reuse the SAME eyes (pseudo-replication). The repeat-clustered SE (t(nr-1) "
                           "quantile) is LESS anti-conservative and the honest within-fold test; "
                           "it still reflects only CV-repartition variance, not event-sampling variance "
                           "(the primary bootstrap CI covers that). A borderline sig_positive under the "
                           "repeat-clustered SE would still be adjudicated against the primary CI."),
    }

    def _coherent_perm(d, clin, emb_cols, group_col):
        r_clin, e0, t0 = oof_risk(d, clin, "failure", "coxnet", ns, 1, seed,
                                  group_col=group_col, tune=True)
        c_clin = cindex(e0, t0, r_clin)
        r_fus, _, _ = oof_risk(d, clin, "failure", "coxnet", ns, 1, seed, emb_cols=emb_cols,
                               n_pca=8, emb_mode="pca", group_col=group_col, tune=True)
        obs = cindex(e0, t0, r_fus) - c_clin
        null = []
        for p in range(n_perm):
            rfp, ep, tp = oof_risk(d, clin, "failure", "coxnet", ns, 1, seed, emb_cols=emb_cols,
                                   n_pca=8, emb_mode="pca", emb_perm_seed=seed + 7919 * (p + 1),
                                   group_col=group_col, tune=True)
            v = cindex(ep, tp, rfp) - c_clin
            if not np.isnan(v):
                null.append(v)
        res = {"obs_tuned_delta_c": (float(obs) if not np.isnan(obs) else None),
               "n_perm_valid": len(null)}
        if null and not np.isnan(obs):
            null = np.asarray(null)
            res["null_mean"] = float(np.mean(null))
            res["null_p95"] = float(np.percentile(null, 95))
            res["perm_p"] = float((np.sum(null >= obs) + 1) / (len(null) + 1))
        return res
    out["PU1_coherent_permutation_null"] = {
        "patientCV": _coherent_perm(dA, clinA, embA, "PtID"),
        "within_fecd_patientCV": _coherent_perm(dF, clinF, embF, "PtID"),
        "interpretation": ("obs and null now use the SAME tuned single-repeat estimator (coherent), "
                           "so the tuned null centers near 0 (not -0.11, the base's untuned value) and "
                           "perm_p tests INCREMENTAL DISCRIMINATION, not merely 'embedding != noise'. "
                           "The base run's perm_p (Holm 0.0149) is estimand-mismatched and is demoted "
                           "to a not-pure-noise diagnostic. CAVEAT: this coherent perm is single-repeat "
                           "with n_perm~100 (p-resolution ~0.01; single-repeat CV-fold noise widens the "
                           "null), so a non-significant coherent perm_p CORROBORATES the negative but "
                           "does not by itself establish it -- the confirmatory arbiter is the primary "
                           "patient-CV ΔC CI."),
    }
    return out


# --------------------------------------------------------------------------- #
# I8  Priority-Lasso / IPF-Lasso incremental-block test (Boulesteix/Klau)
#     The clinical elastic-net LP is FORCED IN unpenalized (penalty_factor 0); the
#     PCA-8 embedding block is penalized (penalty_factor 1). The embedding can only
#     ADD to -- never compete away -- the clinical signal, which is the correct
#     "does the high-dim block add value over the clinical block" estimand (I3's
#     equal-penalty concatenation lets the embedding absorb clinical signal).
# --------------------------------------------------------------------------- #
def _priority_oof(d, clin, emb_cols, ns, nr, seed, group_col="PtID", n_pca=8, alpha_frac=0.5):
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    d = d.reset_index(drop=True)
    groups = d[group_col].astype(str).to_numpy()
    n = len(d)
    racc = np.zeros(n); fcnt = np.zeros(n); bacc = np.zeros(n); bcnt = np.zeros(n)
    for rep in range(nr):
        seed_r = seed + rep * 101
        for tr_mask, te_mask in grouped_folds(groups, ns, seed_r):
            tr = d[tr_mask]; te = d[te_mask]
            if tr["_event"].sum() < 3:
                continue
            lp_tr, lp_te = _clin_lp(tr, te, clin, seed_r)  # study's own clinical elastic-net LP
            Etr, Ete = FS.reduce_emb(tr, te, emb_cols, n_pca, seed_r, mode="pca")
            Xtr = np.column_stack([lp_tr, Etr]); Xte = np.column_stack([lp_te, Ete])
            sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
            ytr = Surv.from_arrays(tr["_event"].to_numpy().astype(bool), tr["_time"].to_numpy(float))
            pf = np.array([0.0] + [1.0] * Etr.shape[1])  # clinical LP forced in (pf=0)
            idx = np.where(te_mask)[0]
            try:
                est = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50,
                                             penalty_factor=pf, max_iter=100000,
                                             normalize=False).fit(Xtr, ytr)
                a = est.alphas_[min(len(est.alphas_) - 1, int(alpha_frac * (len(est.alphas_) - 1)))]
                rf = np.asarray(est.predict(Xte, alpha=a), float)
                m = np.isfinite(rf); racc[idx[m]] += rf[m]; fcnt[idx[m]] += 1
            except Exception:
                pass
            mb = np.isfinite(lp_te); bacc[idx[mb]] += lp_te[mb]; bcnt[idx[mb]] += 1
    r_fus = np.full(n, np.nan); r_base = np.full(n, np.nan)
    vf = fcnt > 0; vb = bcnt > 0
    r_fus[vf] = racc[vf] / fcnt[vf]; r_base[vb] = bacc[vb] / bcnt[vb]
    return r_fus, r_base


def priority_lasso(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    if smoke:
        nr = 1; nb = 200
    out = {"note": ("Priority/IPF-Lasso: clinical LP forced in unpenalized, PCA-8 embedding "
                    "penalized -> the block-priority incremental estimand. Baseline = clinical "
                    "LP alone. Sensitivity swept over 3 penalty-path positions; a ΔC that stays "
                    "flat/<=0 across all three cements that the embedding adds nothing when the "
                    "clinical block keeps strict priority. CAVEATS: the clinical LP is a fixed-"
                    "mid-alpha (untuned) elastic net, so it may be a slightly WEAKER comparator "
                    "than the primary's inner-CV-tuned baseline -> a positive ΔC could be the "
                    "penalized embedding re-supplying under-weighted clinical/ECD signal (same "
                    "mechanism the guard flags for I2), not biology. The 3 path positions are not "
                    "inner-CV-tuned optima, so any positive at a single position is provisional "
                    "and re-adjudicated per the interpretation guard.")}
    for label, gc, use_site in [("patientCV", "PtID", True), ("siteCV_nosite", "site", False)]:
        d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
        if not use_site:
            clin = [c for c in clin if not c.startswith("site_")]
        ye = d["_event"].to_numpy().astype(bool); yt = d["_time"].to_numpy().astype(float)
        g = d.reset_index(drop=True)[gc].astype(str).to_numpy()
        arms = {}
        for af, aname in [(0.25, "low_penalty"), (0.5, "mid_penalty"), (0.75, "high_penalty")]:
            r_fus, r_base = _priority_oof(d, clin, emb_cols, ns, nr, seed, group_col=gc, alpha_frac=af)
            msk = np.isfinite(r_fus) & np.isfinite(r_base)
            if msk.sum() < 20 or ye[msk].sum() < 5:
                arms[aname] = {"error": "insufficient finite OOF risk"}; continue
            res = clustered_bootstrap_ci(g[msk], ye[msk], yt[msk], r_fus[msk], r_base[msk],
                                         n_boot=nb, seed=seed)
            arms[aname] = {"delta_c": res.get("delta_c"), "delta_ci": res.get("delta_ci"),
                           "p_delta_le0": res.get("p_delta_le0"),
                           "c_clinical_lp": float(cindex(ye[msk], yt[msk], r_base[msk])),
                           "c_priority_fusion": float(cindex(ye[msk], yt[msk], r_fus[msk]))}
        out[label] = arms
    return out


# --------------------------------------------------------------------------- #
# I10  Device-confound sensitivity: attribute the +0.042 ΔC to between-site
#      (device fingerprint) vs within-site (potentially biological) variation.
# --------------------------------------------------------------------------- #
def _within_site_permute(d, emb_cols, rng):
    d2 = d.reset_index(drop=True).copy()
    emb = d2[emb_cols].to_numpy()
    sites = d2["site"].astype(str).to_numpy()
    perm = np.arange(len(d2))
    for s in np.unique(sites):
        idx = np.where(sites == s)[0]
        perm[idx] = idx[rng.permutation(len(idx))]
    d2[emb_cols] = emb[perm]
    return d2


def device_sensitivity(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False, n_perm=100):
    if smoke:
        n_perm = 20; nr = 1
    d, clin, _, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    clin_ns = [c for c in clin if not c.startswith("site_")]
    ye = d["_event"].to_numpy().astype(bool); yt = d["_time"].to_numpy().astype(float)
    out = {"note": ("Attributes the incremental ΔC to between-site (device) vs within-site "
                    "(potentially biological) variation via within-site permutation, a clean "
                    "site-mediation decomposition, and an embedding-only device-loading R^2. "
                    "The within-site test uses an UNTUNED single-repeat PCA-8 coxnet matched to "
                    "the base conditional-permutation estimator (so its null centers below 0).")}
    # clinical OOF risk is invariant to embedding permutation -> compute once
    r_clin, _, _ = oof_generic(d, clin, None, "coxnet", None, ns, 1, seed, tune=False)
    c_clin = cindex(ye, yt, r_clin)
    r_fus, _, _ = oof_generic(d, clin, emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=False)
    obs = cindex(ye, yt, r_fus) - c_clin
    ws_null, gl_null = [], []
    rng = np.random.default_rng(seed)
    for p in range(n_perm):
        d_ws = _within_site_permute(d, emb_cols, rng)
        rf_ws, _, _ = oof_generic(d_ws, clin, emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=False)
        v = cindex(ye, yt, rf_ws) - c_clin
        if not np.isnan(v):
            ws_null.append(v)
        d_gl = d.copy(); gi = rng.permutation(len(d))
        d_gl[emb_cols] = d[emb_cols].to_numpy()[gi]
        rf_gl, _, _ = oof_generic(d_gl, clin, emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=False)
        v2 = cindex(ye, yt, rf_gl) - c_clin
        if not np.isnan(v2):
            gl_null.append(v2)

    def _summ(null):
        null = np.asarray(null)
        if not len(null):
            return {"n": 0}
        return {"n": int(len(null)), "mean": float(np.mean(null)), "p95": float(np.percentile(null, 95)),
                "p_obs_ge": float((np.sum(null >= obs) + 1) / (len(null) + 1))}
    # counts of eyes at sites too small to permute within (bias disclosure)
    _sc = d["site"].astype(str).value_counts()
    n_small = int(d["site"].astype(str).map(lambda s: _sc.get(s, 0) < 5).sum())
    out["within_site_permutation"] = {
        "obs_delta_c_untuned_1rep": float(obs), "c_clinical": float(c_clin),
        "within_site_null": _summ(ws_null), "global_null": _summ(gl_null),
        "interpretation": ("obs is the UNTUNED single-repeat analogue of the +0.042 tuned headline "
                           "(smaller). If the within-site null approx equals obs (obs NOT above it) "
                           "while the global null sits below both, the ΔC is between-site (device). "
                           "If obs exceeds BOTH nulls, some within-site signal remains. Bias caveat: "
                           "%d eyes are at sites with <5 eyes and admit little within-site "
                           "permutation -> their pairing persists in the within-site null, nudging "
                           "it toward obs (mild bias toward the device conclusion)." % n_small),
    }
    # CLEAN site-mediation: within-fold ΔC holding the CV scheme FIXED (patient-grouped),
    # WITH vs WITHOUT site in the clinical baseline (untuned, matched estimator). This isolates
    # the effect of removing site from a grouping change (the base full_siteCV also switches to
    # leave-site-out CV, so it is a different estimand -- reported below only as a reference).
    wfd_with = _wf_delta_by_rep(d, clin, emb_cols, "coxnet", ns, nr, seed, "PtID", tune=False)
    wfd_without = _wf_delta_by_rep(d, clin_ns, emb_cols, "coxnet", ns, nr, seed, "PtID", tune=False)
    m_with = wfd_with.get("mean_delta_c"); m_wo = wfd_without.get("mean_delta_c")
    out["site_mediated_decomposition"] = {
        "patientCV_within_fold_delta_c_with_site": m_with,
        "patientCV_within_fold_delta_c_without_site": m_wo,
        "site_mediated_component": (None if (m_with is None or m_wo is None) else float(m_wo - m_with)),
        "base_run_leave_site_out_reference": _primary(emb_name, "full_siteCV", "within_fold_delta_c_mean"),
        "interpretation": ("Both arms are PATIENT-grouped CV (scheme held fixed); the only change is "
                           "removing site from the clinical baseline. With site in the baseline the FM "
                           "adds less (site-orthogonal component); without site it re-supplies site "
                           "(larger ΔC). The gap is the clean site-mediated / device-recovered "
                           "component. base_run_leave_site_out_reference is a DIFFERENT estimand "
                           "(unseen-site CV) shown only for context, not subtracted."),
    }
    # device-loading: R^2 of site one-hot predicting the EMBEDDING-ONLY OOF risk (NOT the fusion
    # risk, which contains site as a clinical covariate and would inflate R^2 by construction).
    r_emb, _, _ = oof_generic(d, [], emb_cols, "coxnet", tf_pca(8), ns, 1, seed, tune=False)
    scols = [c for c in d.columns if c.startswith("site_")]
    from sklearn.linear_model import LinearRegression
    m = np.isfinite(r_emb)
    r2 = adjr2 = None
    if scols and m.sum() > len(scols) + 2:
        Xs = d.loc[m, scols].to_numpy(float); yv = r_emb[m]
        r2 = float(LinearRegression().fit(Xs, yv).score(Xs, yv))
        nn = int(m.sum()); pp = len(scols)
        adjr2 = float(1 - (1 - r2) * (nn - 1) / max(1, nn - pp - 1))
    out["device_loading_site_R2_of_embedding_risk"] = {
        "r2": r2, "adjusted_r2": adjr2, "n_site_dummies": len(scols),
        "embedding_to_site_auroc_ref": _confound_auroc(emb_name),
        "interpretation": ("Share of the EMBEDDING-ONLY OOF risk score (no clinical covariates) "
                           "linearly explained by site membership -> a genuine embedding device "
                           "loading. Uses adjusted R^2 (~%d site dummies inflate in-sample R^2)."
                           % len(scols))}
    return out


def _confound_auroc(emb_name):
    try:
        fr = json.loads((FS.OUT / "fusion_results.json").read_text())
        v = fr.get("confound_probes", {}).get(f"A/{emb_name}")
        if isinstance(v, dict):
            return v.get("site_recovery_macro_auroc")
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# PU6  Join-attrition / representativeness: is the Design-A donor-image inner join
#      (1330 -> ~931 eyes) informative (MNAR), which would bias the whole analysis?
# --------------------------------------------------------------------------- #
def join_attrition(df, emb_name=PRIMARY_EMB, seed=1234, smoke=False):
    from scipy.stats import ttest_ind, chi2_contingency
    from sklearn.linear_model import LogisticRegression
    dA, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    imaged_keys = set(zip(dA["PtID"].astype(str), dA["Eye"].astype(str).str.upper()))
    full = df.reset_index(drop=True).copy()
    full["_imaged"] = [(str(p), str(e).upper()) in imaged_keys
                       for p, e in zip(full["PtID"], full["Eye"])]
    im = full[full["_imaged"]]; no = full[~full["_imaged"]]
    covs = [c for c in ["donor_age", "donor_ecd", "donor_diab", "presv_days", "op_complication",
                        "dx_pace", "dx_fecd", "fecd_grade", "recip_age", "recip_diab"] if c in full.columns]
    tbl = {}
    for c in covs:
        a = pd.to_numeric(im[c], errors="coerce").dropna(); b = pd.to_numeric(no[c], errors="coerce").dropna()
        if len(a) > 2 and len(b) > 2:
            sd = np.sqrt((a.var() + b.var()) / 2) or np.nan
            p = float(ttest_ind(a, b, equal_var=False).pvalue)
            tbl[c] = {"imaged_mean": float(a.mean()), "nonimaged_mean": float(b.mean()),
                      "std_diff": (float((a.mean() - b.mean()) / sd) if sd and not np.isnan(sd) else None),
                      "p": p}
    # crude event rate (event column in the full clinical frame)
    ev_col = "event" if "event" in full.columns else None
    ev_tbl = None
    if ev_col:
        er_im = float(pd.to_numeric(im[ev_col], errors="coerce").mean())
        er_no = float(pd.to_numeric(no[ev_col], errors="coerce").mean())
        ct = pd.crosstab(full["_imaged"], pd.to_numeric(full[ev_col], errors="coerce").fillna(0) > 0)
        chip = float(chi2_contingency(ct)[1]) if ct.shape == (2, 2) else None
        ev_tbl = {"event_rate_imaged": er_im, "event_rate_nonimaged": er_no, "chi2_p": chip}
    # informativeness test: does OUTCOME predict image-availability given clinical covariates?
    # (a significant event coefficient => image availability is outcome-informative => MNAR concern)
    info = None
    if ev_col:
        feat = covs + [ev_col]
        X = full[feat].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median())
        yb = full["_imaged"].astype(int).to_numpy()
        try:
            Xs = StandardScaler().fit_transform(X.to_numpy(float))
            lr = LogisticRegression(max_iter=2000).fit(Xs, yb)
            coefs = dict(zip(feat, lr.coef_[0].tolist()))
            info = {"event_coef_std": float(coefs.get(ev_col)),
                    "pseudo_note": ("magnitude of the standardized event coefficient in a logistic "
                                    "model of image-availability ~ clinical + event; near 0 => "
                                    "image availability is not outcome-informative given clinical "
                                    "(MAR-consistent).")}
        except Exception as e:
            info = {"error": str(e)[:120]}
    return {"n_full": int(len(full)), "n_imaged": int(len(im)), "n_nonimaged": int(len(no)),
            "covariate_balance": tbl, "event_rate": ev_tbl, "outcome_informativeness": info,
            "note": ("Compares donor-imaged (analyzed) vs non-imaged (dropped) eyes. Small "
                     "standardized differences + a near-zero event coefficient => the join is "
                     "approximately MAR (not MNAR), so the ~30% attrition does not obviously "
                     "bias the incremental-value estimate. Disclosed as a representativeness check.")}


# --------------------------------------------------------------------------- #
# I11  Matched-protocol arm against the external anchor (O'Brien 2021).
#
# The study's headline fusion concordance (C = 0.696) is a PATIENT-GROUPED
# cross-validated, pooled out-of-fold Harrell C with a patient-clustered CI. The
# external anchor it is read against -- O'Brien 2021 JAMA Ophthalmol, CPTS random
# survival forest, C = 0.71 -- is a DIFFERENT ESTIMAND produced by a different
# protocol, reported without a CI and never evaluated under patient-grouped CV.
# Comparing 0.696 with 0.71 therefore compares two quantities, not two
# performances.
#
# This module measures that protocol difference instead of assuming it. It
# re-evaluates OUR data and OUR features under the anchor's design, as closely
# as that design can be reconstructed from the paper, and reports the two C
# values side by side, each with a CI computed at the unit its own protocol
# assumes, plus the paired delta with a CI.
#
# It does NOT revise the study's reported result. C = 0.696 stands: it is READ
# from fusion_results.json for the reproduction check and is never rewritten.
# Write this module's output to its own JSON (--out), not to fusion_results.json.
# --------------------------------------------------------------------------- #

# Every element of the anchor's protocol, each tagged STATED (a verbatim sentence
# in the paper supports it), INFERRED (we reconstructed it; the basis is given),
# or NOT_STATED (the paper does not determine it -- itself a finding about the
# literature). An INFERRED element must never be presented as their stated design.
OBRIEN_2021_PROTOCOL = {
    "citation": ("O'Brien RC, Ishwaran H, Szczotka-Flynn LB, Lass JH; Cornea Preservation "
                 "Time Study Group. Random Survival Forests Analysis of Intraoperative "
                 "Complications as Predictors of Descemet Stripping Automated Endothelial "
                 "Keratoplasty Graft Failure in the Cornea Preservation Time Study. "
                 "JAMA Ophthalmol. 2021;139(2):191-197. PMCID PMC7758826."),
    "reported_c": 0.71,
    "reported_c_ci": None,
    # The anchor's own cohort, taken from its stated sentences (see the
    # unit_of_analysis and event_count_and_window elements for the verbatim quotes).
    # Used for the like-for-like size comparison, which is reported symmetrically:
    # a smaller cohort of ours is only a strength if the matched number holds up,
    # and a larger one cuts the other way.
    "cohort": {"n_eyes": 1330, "n_patients": 1090, "n_events": 81,
               "event_window": "first 4 years after DSAEK", "source": "STATED"},
    "elements": {
        "reported_metric": {
            "value": "Harrell C statistic, single point value, no confidence interval",
            "source": "STATED",
            "quote": ("The Harrell C statistic for the final RSF model predicting graft "
                      "failure was 0.71."),
        },
        "c_estimation_scheme": {
            "value": "out-of-bag ensemble prediction from randomForestSRC (reconstructed)",
            "source": "INFERRED",
            "quote": None,
            "basis": ("The paper states no cross-validation, no train/test split and no "
                      "resampling scheme for the C statistic, and the strings 'out-of-bag' "
                      "and 'OOB' do not appear anywhere in the article. The only stated "
                      "software is randomForestSRC in R 3.6.3, whose survival object reports "
                      "its performance as an OOB error rate equal to 1 - OOB Harrell C. We "
                      "therefore reconstruct the 0.71 as an OOB Harrell C. This is OUR "
                      "inference from the named software's default reporting, NOT their "
                      "stated design; an apparent (in-bag) C is not excluded by the text."),
        },
        "confidence_interval_for_c": {
            "value": "none reported for the C statistic",
            "source": "STATED",
            "quote": ("Confidence intervals were constructed by subsampling the data 50 000 "
                      "times and growing RSF on each subsample of size 400 to obtain 50 000 "
                      "subsampling estimates. These estimates were used to construct the 99% "
                      "[...] CIs."),
            "basis": ("The 50 000-fold subsampling CIs are attached to the direct adjusted "
                      "survival / RMST estimates, not to the C statistic; no interval of any "
                      "kind accompanies the 0.71."),
        },
        "unit_of_analysis": {
            "value": "eye; 1330 eyes from 1090 participants, eyes treated as independent",
            "source": "STATED",
            "quote": ("This study included 1090 participants (663 women [60.8%]; median age, "
                      "70 years [range, 42-90 years]), representing 1330 eyes."),
        },
        "patient_grouping_in_validation": {
            "value": "none",
            "source": "INFERRED",
            "quote": None,
            "basis": ("The paper describes no grouping, clustering, or random effect for the "
                      "240 bilateral participants; it addresses the bilateral overlap only "
                      "descriptively ('of the 240 patients who underwent bilateral surgery, "
                      "only 1 experienced graft failure in both eyes'). Absence of a stated "
                      "adjustment is our inference of no grouping, not their statement of it."),
        },
        "event_definition": {
            "value": ("regraft for any reason, OR a cloudy/equivocally cloudy cornea on "
                      "postoperative day 1 not clearing within 8 weeks, OR an initially clear "
                      "cornea that became and remained cloudy for 90 days"),
            "source": "STATED",
            "quote": ("Graft failure was defined as the occurrence of 1 of the following: "
                      "(1) regrafting for any reason, (2) a cloudy or equivocally cloudy "
                      "cornea on the first postoperative day that did not clear within 8 "
                      "weeks, or (3) a cornea that was initially clear postoperatively but "
                      "became and remained cloudy for 90 days (late failures)."),
        },
        "event_count_and_window": {
            "value": "81 graft failures among 1330 eyes in the first 4 years",
            "source": "STATED",
            "quote": ("Among the 1330 eyes that underwent surgery, 81 experienced graft "
                      "failure in the first 4 years after DSAEK; of the 240 patients who "
                      "underwent bilateral surgery, only 1 experienced graft failure in "
                      "both eyes"),
        },
        "analysis_time_horizon": {
            "value": "47 months (1434 days) -- stated for the RMST, not for the C statistic",
            "source": "STATED",
            "quote": ("For this reason and in accordance with the secondary post hoc nature "
                      "of this analysis, we chose 47 months instead of 3 years as the time "
                      "horizon for RMST."),
            "basis": ("The 47-month horizon is stated for the RMST. Whether the C statistic "
                      "used the same administrative truncation is NOT stated; the matched arm "
                      "therefore reports the truncated and untruncated variants separately."),
        },
        "variable_selection": {
            "value": ("variable hunting on VIMP over 50 candidate variables, run on the full "
                      "data set, with preservation time forced into the model"),
            "source": "STATED",
            "quote": ("Because the effective sample size for this analysis was the number of "
                      "graft failures (as events provide more information than censored "
                      "observations) and we considered 50 total donor, recipient, eye bank, "
                      "and intraoperative predictors, we used variable hunting based on VIMP "
                      "to select the final RSF model, requiring PT to be included."),
            "basis": ("Selection was performed on the same data the 0.71 is reported on, so "
                      "the 0.71 additionally carries variable-selection optimism. The matched "
                      "arm of OUR model does NOT add that optimism, so if anything our matched "
                      "C is conservative relative to theirs."),
        },
        "final_model_covariates": {
            "value": ("5 predictors; the top three named are surgeon, eye bank, and DSAEK "
                      "intraoperative complication, with preservation time forced in"),
            "source": "STATED",
            "quote": ("In the final model, a DSAEK intraoperative complication was ranked the "
                      "third most predictive factor of graft failure, after surgeon and eye "
                      "bank, in the final RSF model with 5 predictors."),
            "basis": ("CORRECTION, recorded rather than overwritten: an earlier version of "
                      "this module asserted that surgeon identity and eye-bank identity are "
                      "absent from the CPTS public release. That is wrong. "
                      "CPTSPtRosterEye carries de-identified SurgeonID (70 levels, 1406/1423 "
                      "eye rows populated) and TissReqEBID (23 levels), and their structure "
                      "matches the described one: surgeon is near-nested in clinical site (at "
                      "most 2 sites per surgeon) while eye bank cross-cuts it (up to 8 sites "
                      "per eye bank, up to 3 eye banks per site). Both are now assembled into "
                      "the analysis table and the reconstruction is attempted with them, "
                      "instead of the anchor being declared unreconstructible on this ground. "
                      "What still blocks a true reproduction is different and narrower: the "
                      "paper names only 3 of its 5 final predictors, never lists the 50 "
                      "candidate variables, and selected on the same data it reports on."),
        },
        "software": {
            "value": "R 3.6.3, randomForestSRC; data prepared in SAS 9.4",
            "source": "STATED",
            "quote": ("The data were prepared using SAS, version 9.4 (SAS Institute Inc) and "
                      "analyzed using R, version 3.6.3 (R Foundation for Statistical "
                      "Computing) with the randomForestSRC package."),
        },
        "forest_hyperparameters": {
            "value": ("not reported; reconstructed as the randomForestSRC survival defaults "
                      "ntree=1000, nodesize=15, mtry=ceil(sqrt(p)), logrank splitting"),
            "source": "NOT_STATED",
            "quote": None,
            "basis": ("No tree count, mtry, nodesize, or splitting rule appears in the paper "
                      "or its supplement listing. We use the named package's survival "
                      "defaults. randomForestSRC also defaults to sampling WITHOUT replacement "
                      "at 0.632n, which scikit-survival cannot express; the classic bootstrap "
                      "used here leaves the same ~36.8% out-of-bag fraction in expectation."),
        },
    },
}

# Mirrors the covariate list used by I2's O'Brien RSF proxy (site stands in for the
# surgeon and eye-bank identities). Kept as a separate constant so I2's published
# numbers are not perturbed by this module.
OBRIEN_RSF_PROXY_COV_BASE = ["op_complication", "presv_8to14", "presv_days",
                             "dx_pace", "donor_diab"]

# The anchor's own three NAMED final predictors, plus the preservation time it forces
# in. Only constructible once surgeon_id and eyebank_id are present in the assembled
# table; the reconstruction reports its own unavailability rather than skipping when
# they are not.
OBRIEN_NAMED_TOP3 = ["surgeon_id", "eyebank_id", "op_complication"]

# randomForestSRC survival defaults, used for the matched arm.
RFSRC_DEFAULT_NTREE = 1000
RFSRC_DEFAULT_NODESIZE = 15
# 47 months, the anchor's stated analysis horizon.
OBRIEN_TAU_DAYS = 1434.0
# Threads for the matched-arm forests. Deliberately small: this is a retrofit arm
# on a shared box, not a throughput job.
MATCHED_N_JOBS = 2


def _matched_rsf(X, ye, yt, seed, n_estimators=RFSRC_DEFAULT_NTREE,
                 min_samples_leaf=RFSRC_DEFAULT_NODESIZE, n_jobs=MATCHED_N_JOBS):
    """Fit one randomForestSRC-shaped survival forest on the WHOLE cohort and return
    (estimator, out-of-bag risk vector). No folds, no grouping, no held-out set:
    that absence IS the protocol element being matched."""
    from sksurv.ensemble import RandomSurvivalForest
    est = RandomSurvivalForest(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        max_features="sqrt", bootstrap=True, oob_score=True,
        n_jobs=n_jobs, random_state=seed)
    est.fit(X, Surv.from_arrays(ye, yt))
    oob = getattr(est, "oob_prediction_", None)
    if oob is None:
        raise RuntimeError("matched arm: scikit-survival returned no oob_prediction_; the "
                           "out-of-bag protocol element cannot be reconstructed")
    return est, np.asarray(oob, dtype=float)


def _oob_predictions_manual(est, X):
    """Recompute the OOB ensemble prediction from the fitted trees, the way
    randomForestSRC does. Used (a) as an independent check that our reading of
    scikit-survival's oob_prediction_ is right and (b) to build OOB permutation
    VIMP, which must be evaluated on out-of-bag rows to mirror rfsrc's VIMP."""
    from sklearn.ensemble._forest import _get_n_samples_bootstrap
    from sksurv.ensemble.forest import _generate_unsampled_indices
    Xf = np.asarray(X, dtype=np.float32)
    n = Xf.shape[0]
    nb = _get_n_samples_bootstrap(n, est.max_samples)
    acc = np.zeros(n); cnt = np.zeros(n)
    for tree in est.estimators_:
        idx = _generate_unsampled_indices(tree.random_state, n, nb)
        if len(idx) == 0:
            continue
        acc[idx] += tree.predict(Xf[idx, :], check_input=False)
        cnt[idx] += 1
    out = np.full(n, np.nan)
    ok = cnt > 0
    out[ok] = acc[ok] / cnt[ok]
    return out


def _oob_vimp(est, X, ye, yt, cols, seed, n_repeats=1):
    """randomForestSRC-style permutation VIMP: the drop in OOB Harrell C when one
    predictor is permuted, evaluated on out-of-bag rows only."""
    Xf = np.asarray(X, dtype=np.float32)
    base = _oob_predictions_manual(est, Xf)
    c0 = cindex(ye, yt, base)
    rng = np.random.RandomState(seed)
    vimp = {}
    for j, name in enumerate(cols):
        drops = []
        for _ in range(n_repeats):
            Xp = Xf.copy()
            Xp[:, j] = Xp[rng.permutation(Xf.shape[0]), j]
            cj = cindex(ye, yt, _oob_predictions_manual(est, Xp))
            if not np.isnan(cj):
                drops.append(c0 - cj)
        vimp[name] = float(np.mean(drops)) if drops else None
    return c0, vimp


def _whole_cohort_design_matrix(d, clin_cols, emb_cols, n_pca, seed):
    """Build the fusion design matrix with EVERY transform fit on the whole cohort.

    This is deliberately leak-permissive. It is the anchor's protocol: a single
    model built on all the data, with no fold isolation. It is NOT how the study's
    own reported result is computed (there every transform is fit inside the
    training fold), and it must never be quoted as the study's estimate."""
    Xc, _ = build_block(d, d, clin_cols)          # impute + scale on the whole cohort
    blocks = [Xc]
    if emb_cols and n_pca > 0:
        Etr, _ = FS.reduce_emb(d, d, emb_cols, n_pca, seed, mode="pca")
        blocks.append(Etr)
    return np.hstack(blocks)


def _dataset_provenance():
    """Read the build's own record of which defect fixes are in the assembled table.

    The arm compares itself against the headline C recorded in fusion_results.json.
    That headline was computed on a particular build of the survival table, so once
    the table is rebuilt with a data fix the recorded value is stale BY CONSTRUCTION
    and a numeric agreement check would be testing the wrong thing. The arm therefore
    reads the build record and declares the mismatch instead of silently passing or
    silently failing."""
    p = IN / "dataset_summary.json"
    if not p.exists():
        return {"dataset_summary_found": False, "defect_fixes_applied": [],
                "recorded_headline_predates_defect_fixes": False,
                "note": f"no dataset_summary.json at {p}; the build's provenance is unknown"}
    try:
        s = json.loads(p.read_text())
    except Exception as e:
        return {"dataset_summary_found": True, "dataset_summary_parse_error": str(e),
                "defect_fixes_applied": [],
                "recorded_headline_predates_defect_fixes": False}
    fixes = s.get("defect_fixes_applied") or []
    ident = {"fixes": sorted(fixes), "n_eyes": s.get("n_eyes"), "n_events": s.get("n_events"),
             "eye_years": (s.get("followup_totals") or {}).get(
                 "total_eye_years_visit_censoring")}
    return {
        "dataset_summary_found": True,
        "defect_fixes_applied": fixes,
        "recorded_headline_predates_defect_fixes": bool(fixes),
        "build_key": hashlib.sha256(
            json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12],
        "n_eyes": s.get("n_eyes"), "n_events": s.get("n_events"),
        "total_eye_years_visit_censoring": (s.get("followup_totals") or {}).get(
            "total_eye_years_visit_censoring"),
        "op_complication_n_eyes": (s.get("op_complication_audit") or {}).get(
            "n_eyes_with_complication"),
        "note": ("When defect_fixes_applied is non-empty the assembled table is NOT the "
                 "build fusion_results.json was computed on, so the recorded headline C is "
                 "a pre-fix number. The arm then pairs itself against the per-build "
                 "reference it wrote on its own last full run of the SAME build_key, so the "
                 "fixture-integrity guard stays live instead of being skipped."),
    }


# Per-build reference for the smoke fixture.
#
# DO NOT SIMPLIFY THIS AWAY. It looks like indirection that could be replaced by reading
# fusion_results.json directly. It cannot. Here is the failure it exists to prevent.
#
# fusion_results.json holds the headline C of ONE build of the survival table. The smoke
# fixture uses that value as its integrity guard: if the arm recomputes the study protocol
# and lands far from it, the arm is scoring the wrong cohort, the wrong features or a
# swapped outcome. That guard is what catches a scrambled outcome and a tampered headline.
#
# The moment the survival table is rebuilt (as it was for the decode fixes), the recorded
# headline is stale BY CONSTRUCTION and no longer a valid reference. The tempting move is
# to skip the check when the build declares fixes. That is exactly wrong: it silently
# disables the only live integrity guard on precisely the data that has just changed, so a
# scrambled outcome on a rebuilt table would sail through as a pass. Verified: with the
# guard skipped, the scrambled-outcome fixture passed everything.
#
# So the guard is RE-POINTED, never skipped. Every FULL run records its own study-protocol
# C under a hash of its build identity (fix list + n_eyes + n_events + exposure), and a
# smoke run checks itself against the reference for its OWN build. A missing reference is a
# FAILURE, not a pass, because "no reference" and "matches the reference" must never look
# the same to a test. Smoke runs never write: a 1-repeat estimate must not become the
# reference a 5-repeat run is judged against.
#
# Fault cases F6, F18 and F19 hold this in place: scrambled outcome on a rebuilt table,
# tampered reference, and missing reference all fail the same named check.
REFERENCE_FILE = "matched_protocol_reference.json"


def _reference_path():
    return OUT / REFERENCE_FILE


def _read_reference(build_key):
    p = _reference_path()
    if not build_key or not p.exists():
        return None
    try:
        return (json.loads(p.read_text()) or {}).get(build_key)
    except Exception:
        return None


def _write_reference(build_key, payload):
    """Merge (never overwrite) so diagnostic runs on other builds keep their entries."""
    if not build_key:
        return
    p = _reference_path()
    cur = {}
    if p.exists():
        try:
            cur = json.loads(p.read_text()) or {}
        except Exception:
            cur = {}
    cur[build_key] = payload
    tmp = str(p) + ".tmp"
    pathlib.Path(tmp).write_text(json.dumps(cur, indent=2, default=str))
    os.replace(tmp, p)


def _truncate_at(ye, yt, tau):
    """Administrative truncation: eyes still at risk at tau are censored there."""
    if tau is None:
        return ye, yt
    return (ye & (yt <= tau)), np.minimum(yt, float(tau))


def _c_block(groups, ye, yt, risk, nb, seed, unit, label):
    r = clustered_bootstrap_ci(groups, ye, yt, risk, n_boot=nb, seed=seed)
    return {"arm": label, "harrell_c": r.get("c"), "ci95": r.get("c_ci"),
            "ci_unit": unit, "n_scored": int(np.isfinite(risk).sum())}


def _delta_block(groups, ye, yt, risk_a, risk_b, nb, seed, unit, label):
    r = clustered_bootstrap_ci(groups, ye, yt, risk_a, risk_b, n_boot=nb, seed=seed)
    return {"contrast": label, "delta_c": r.get("delta_c"), "delta_ci95": r.get("delta_ci"),
            "p_delta_le0": r.get("p_delta_le0"), "ci_unit": unit}


def _anchor_cohort(df, tau=None):
    """The FULL assembled CPTS cohort (no donor-image inner join) with _event/_time
    set, i.e. the cohort the anchor actually analysed (1330 eyes / 1090 patients)."""
    d = df.reset_index(drop=True).copy()
    d["_event"] = d["event"].astype(int)
    d["_time"] = d["time_days"].astype(float)
    d = d[d["_time"] > 0].reset_index(drop=True)
    ye = d["_event"].to_numpy().astype(bool)
    yt = d["_time"].to_numpy(dtype=float)
    ye, yt = _truncate_at(ye, yt, tau)
    d["_event"] = ye.astype(int); d["_time"] = yt
    return d


def _cohort_comparison(df, d, matched_block):
    """Like-for-like cohort sizing against the anchor, reported in both directions.

    For a survival endpoint the EVENT count carries the information, not the head
    count, so events are reported alongside n and the event ratio is the one to
    read. Whether a smaller cohort is a data-efficiency strength is decided by an
    explicit criterion (does the anchor's reported C fall inside the matched arm's
    interval?), not asserted."""
    anchor = OBRIEN_2021_PROTOCOL["cohort"]
    ours = {"n_eyes": int(len(d)), "n_patients": int(d["PtID"].nunique()),
            "n_events": int(d["_event"].sum())}
    full = {"n_eyes": int(len(df)), "n_patients": int(df["PtID"].nunique()),
            "n_events": int(pd.to_numeric(df["event"], errors="coerce").fillna(0).sum())}

    def _ratio(a, b):
        return None if not b else round(float(a) / float(b), 3)

    ratios = {k: _ratio(ours[k], anchor[k]) for k in ("n_eyes", "n_patients", "n_events")}

    def _dir(a, b):
        return "smaller" if a < b else ("larger" if a > b else "equal")
    direction = {k: _dir(ours[k], anchor[k]) for k in ("n_eyes", "n_patients", "n_events")}

    # Case mix: the reduction from the full cohort to the matched cohort is the
    # donor-image inner join, and imaged eyes are NOT a random subsample. Quantify
    # it here rather than asserting the cohorts are otherwise alike.
    imaged_keys = set(zip(d["PtID"].astype(str), d["Eye"].astype(str).str.upper()))
    fu = df.reset_index(drop=True)
    is_im = np.array([(str(p), str(e).upper()) in imaged_keys
                      for p, e in zip(fu["PtID"], fu["Eye"])])
    ev = pd.to_numeric(fu["event"], errors="coerce").fillna(0).to_numpy(dtype=float)
    case_mix = {
        "event_rate_matched_cohort": (float(ev[is_im].mean()) if is_im.any() else None),
        "event_rate_excluded_eyes": (float(ev[~is_im].mean()) if (~is_im).any() else None),
        "note": ("The matched cohort is the donor-imaged subset of the same CPTS release the "
                 "anchor analysed, not an independent or randomly drawn sample. If its event "
                 "rate differs from that of the excluded eyes, the two cohorts differ in case "
                 "mix as well as in size, and any size-based reading is weakened accordingly."),
    }

    c_m = matched_block.get("harrell_c")
    ci_m = matched_block.get("ci95")
    pub = OBRIEN_2021_PROTOCOL["reported_c"]
    comparable = (isinstance(ci_m, list) and len(ci_m) == 2
                  and all(np.isfinite(ci_m)) and ci_m[0] <= pub <= ci_m[1])

    if direction["n_events"] == "smaller" and comparable:
        # A templated conclusion the case mix does not support is worse than no
        # conclusion, so the data-efficiency reading NEVER ships bare. The three
        # qualifiers below travel with it in the same string and must not be split off:
        # (1) whether the containment is driven by the point estimate or by a wider
        # interval, computed here rather than asserted; (2) the event-rate contrast
        # between the analysed and excluded eyes, which decides whether "fewer events"
        # even means an easier problem; (3) the standing prohibition on reading our
        # study-protocol C against the anchor's number as a win.
        er_in = case_mix.get("event_rate_matched_cohort")
        er_out = case_mix.get("event_rate_excluded_eyes")
        rep = "" if not (isinstance(er_in, float) and isinstance(er_out, float)) else (
            " The matched cohort is NOT a random subsample: its event rate is %.1f%% "
            "against %.1f%% in the excluded eyes, so it differs in case mix as well as "
            "in size and the data-efficiency reading is weakened accordingly."
            % (100 * er_in, 100 * er_out))
        width = (None if not (isinstance(ci_m, list) and len(ci_m) == 2
                              and all(np.isfinite(ci_m))) else float(ci_m[1] - ci_m[0]))
        wid = "" if width is None else (
            " Containment is reported with the interval width (%.3f) so a rise in the "
            "point estimate is not confused with a widened interval." % width)
        reading = ("Our matched cohort is smaller on every axis and the matched concordance "
                   "contains the anchor's reported value in its interval. This is an "
                   "observation about two numbers, NOT a demonstration that our model is "
                   "better." + wid + rep +
                   " The study's own patient-grouped C is an UNMATCHED comparison against the "
                   "anchor and must never be reported as beating it, here or in the README or "
                   "the manuscript: the anchor is an out-of-bag value with no interval, from a "
                   "model whose covariate set cannot be rebuilt.")
    elif direction["n_events"] == "smaller" and not comparable:
        reading = ("Our matched cohort is smaller on every axis AND the matched concordance "
                   "does not contain the anchor's reported value. The data-efficiency reading "
                   "therefore does NOT apply: this is a smaller cohort with a lower matched "
                   "number, which must be reported as such and not dressed up as efficiency.")
    elif direction["n_events"] == "larger":
        reading = ("Our matched cohort carries MORE events than the anchor's, so any "
                   "favourable comparison is helped by sample size and must be discounted "
                   "accordingly, not claimed as efficiency.")
    else:
        reading = ("Event counts are equal, so the comparison turns on case mix and protocol "
                   "rather than on sample size.")

    return {
        "anchor_cohort_stated": anchor,
        "our_matched_arm_cohort": ours,
        "our_full_assembled_cohort": full,
        "ratio_ours_over_anchor": ratios,
        "direction_vs_anchor": direction,
        "case_mix": case_mix,
        "anchor_c_inside_matched_ci": bool(comparable),
        "containment_qualifiers": {
            "matched_ci_width": (None if not (isinstance(ci_m, list) and len(ci_m) == 2
                                              and all(np.isfinite(ci_m)))
                                 else float(ci_m[1] - ci_m[0])),
            "matched_point_estimate": c_m,
            "cohort_is_random_subsample": False,
            "event_rate_matched_vs_excluded": [case_mix.get("event_rate_matched_cohort"),
                                               case_mix.get("event_rate_excluded_eyes")],
            "anchor_comparison_status": "UNMATCHED",
            "must_not_be_reported_as": ("our study-protocol C beating the anchor's 0.71, in "
                                        "the artifact, the README or the manuscript"),
        },
        "reading": reading,
        "does_not_establish": (
            "Size alone. A smaller cohort can also be an easier one, and this comparison is "
            "not adjusted for severity or case mix beyond the event-rate figures above. No "
            "sample-size or learning curve was run, so nothing here is a designed "
            "data-efficiency experiment; it is an observation about two cohort sizes."),
    }


def matched_protocol(df, emb_name=PRIMARY_EMB, ns=5, nr=_NR, nb=1000, seed=1234, smoke=False):
    """Evaluate OUR data and OUR features under the anchor's reconstructed design.

    Returns the study's patient-CV C and the matched C side by side, each with a CI
    at the unit its own protocol assumes, the paired delta with a CI, a one-change-
    at-a-time decomposition of that delta, and an independent reconstruction check
    that asks whether the anchor's own 0.71 is even reachable on this extract."""
    ntree = 200 if smoke else RFSRC_DEFAULT_NTREE
    ntree_ladder = 100 if smoke else 300      # pipeline-convention RSF for the CV rungs
    if smoke:
        nr = 1; nb = 200

    d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
    d = d.reset_index(drop=True)
    d["_eyeid"] = ["eye%06d" % i for i in range(len(d))]   # ungrouped-CV group key
    ye = d["_event"].to_numpy().astype(bool)
    yt = d["_time"].to_numpy(dtype=float)
    g_pt = d["PtID"].astype(str).to_numpy()
    g_eye = d["_eyeid"].to_numpy()

    out = {
        "anchor_protocol": OBRIEN_2021_PROTOCOL,
        "dataset_provenance": _dataset_provenance(),
        "cohort": {"design": "A", "endpoint": "failure", "embedding": emb_name,
                   "n_eyes": int(len(d)), "n_patients": int(d["PtID"].nunique()),
                   "n_events": int(ye.sum()),
                   "max_followup_days": float(yt.max()),
                   "n_events_after_tau": int(((ye) & (yt > OBRIEN_TAU_DAYS)).sum())},
        "settings": {"n_splits": ns, "n_repeats": nr, "n_boot": nb, "seed": seed,
                     "matched_ntree": ntree, "ladder_ntree": ntree_ladder,
                     "matched_nodesize": RFSRC_DEFAULT_NODESIZE,
                     "tau_days": OBRIEN_TAU_DAYS, "smoke": smoke},
    }

    # ---- L1: the study's own protocol, recomputed here so the delta is PAIRED --- #
    # (tuned elastic-net Cox, patient-grouped repeated CV, in-fold transforms) ----- #
    r_L1, _, _ = oof_generic(d, clin, emb_cols, "coxnet", tf_pca(8), ns, nr, seed,
                             group_col="PtID", tune=True)
    c_L1 = cindex(ye, yt, r_L1)
    recorded = _primary(emb_name, "full_patientCV", "c_fusion")
    out["L1_study_protocol_patientCV_coxnet"] = _c_block(
        g_pt, ye, yt, r_L1, nb, seed, "patient-clustered bootstrap",
        "our data, our features, OUR protocol (patient-grouped CV, in-fold transforms)")
    out["L1_study_protocol_patientCV_coxnet"]["recorded_headline_c"] = recorded
    out["L1_study_protocol_patientCV_coxnet"]["reproduction_abs_diff"] = (
        None if recorded is None or c_L1 is None or np.isnan(c_L1)
        else abs(float(c_L1) - float(recorded)))
    out["L1_study_protocol_patientCV_coxnet"]["recorded_headline_predates_defect_fixes"] = bool(
        out["dataset_provenance"].get("recorded_headline_predates_defect_fixes"))
    print(f"[I11] L1 patientCV coxnet C={c_L1:.4f} (recorded {recorded})", flush=True)

    # ---- L2: swap ONLY the estimator (coxnet -> RSF), still patient-grouped CV -- #
    r_L2, _, _ = oof_generic(d, clin, emb_cols, "rsf", tf_pca(8), ns, nr, seed,
                             group_col="PtID")
    out["L2_rsf_patientCV"] = _c_block(g_pt, ye, yt, r_L2, nb, seed,
                                       "patient-clustered bootstrap",
                                       "RSF, patient-grouped CV, in-fold transforms")
    print(f"[I11] L2 rsf patientCV C={cindex(ye, yt, r_L2):.4f}", flush=True)

    # ---- L3: drop ONLY the patient grouping (eye-level K-fold) ------------------ #
    r_L3, _, _ = oof_generic(d, clin, emb_cols, "rsf", tf_pca(8), ns, nr, seed,
                             group_col="_eyeid")
    out["L3_rsf_eyelevelCV"] = _c_block(g_eye, ye, yt, r_L3, nb, seed,
                                        "eye-level bootstrap",
                                        "RSF, UNGROUPED eye-level CV, in-fold transforms")
    print(f"[I11] L3 rsf eyeCV C={cindex(ye, yt, r_L3):.4f}", flush=True)

    # ---- L4: drop cross-validation entirely -> OOB, transforms on whole cohort -- #
    X_whole = _whole_cohort_design_matrix(d, clin, emb_cols, 8, seed)
    _, r_L4b = _matched_rsf(X_whole, ye, yt, seed, n_estimators=ntree_ladder)
    out["L4b_rsf_oob_ladderNtree"] = _c_block(
        g_eye, ye, yt, r_L4b, nb, seed, "eye-level bootstrap",
        f"RSF OOB, whole-cohort transforms, ntree={ntree_ladder} (ladder-consistent rung)")

    est_L4, r_L4 = _matched_rsf(X_whole, ye, yt, seed, n_estimators=ntree)
    out["L4_rsf_oob_rfsrcNtree"] = _c_block(
        g_eye, ye, yt, r_L4, nb, seed, "eye-level bootstrap",
        f"RSF OOB, whole-cohort transforms, ntree={ntree} (randomForestSRC default), "
        "no truncation")
    print(f"[I11] L4 rsf OOB C={cindex(ye, yt, r_L4):.4f}", flush=True)

    # independent re-derivation of the OOB predictions (guards our reading of the API)
    r_L4_manual = _oob_predictions_manual(est_L4, X_whole)
    both = np.isfinite(r_L4) & np.isfinite(r_L4_manual)
    out["oob_reimplementation_check"] = {
        "max_abs_diff": (float(np.max(np.abs(r_L4[both] - r_L4_manual[both])))
                         if both.any() else None),
        "n_compared": int(both.sum()),
        "note": ("scikit-survival's oob_prediction_ vs a from-scratch per-tree OOB "
                 "ensemble average. They must agree, otherwise the arm is not actually "
                 "computing an out-of-bag quantity."),
    }

    # ---- L5 = THE MATCHED ARM: L4 + the anchor's 47-month analysis horizon ------ #
    ye_t, yt_t = _truncate_at(ye, yt, OBRIEN_TAU_DAYS)
    X_whole_t = _whole_cohort_design_matrix(d, clin, emb_cols, 8, seed)
    _, r_L5 = _matched_rsf(X_whole_t, ye_t, yt_t, seed, n_estimators=ntree)
    out["L5_MATCHED_protocol"] = _c_block(
        g_eye, ye_t, yt_t, r_L5, nb, seed, "eye-level bootstrap",
        "MATCHED ARM: our data, our features, the anchor's reconstructed design "
        "(RSF, out-of-bag, no patient grouping, whole-cohort transforms, 47-month horizon)")
    # the same matched estimate re-costed at the patient unit, because eyes are NOT
    # independent in this cohort whatever the anchor's protocol assumes
    out["L5_MATCHED_protocol"]["ci95_patient_clustered_sensitivity"] = clustered_bootstrap_ci(
        g_pt, ye_t, yt_t, r_L5, n_boot=nb, seed=seed).get("c_ci")
    print(f"[I11] L5 MATCHED C={cindex(ye_t, yt_t, r_L5):.4f}", flush=True)

    # ---- headline delta and its one-change-at-a-time decomposition -------------- #
    out["HEADLINE_delta_matched_minus_ours"] = _delta_block(
        g_pt, ye_t, yt_t, r_L5, r_L1, nb, seed, "patient-clustered bootstrap",
        "MATCHED (L5) minus OUR PROTOCOL (L1), same eyes, same features")
    out["HEADLINE_delta_matched_minus_ours"]["ci95_eye_level_sensitivity"] = clustered_bootstrap_ci(
        g_eye, ye_t, yt_t, r_L5, r_L1, n_boot=nb, seed=seed).get("delta_ci")

    out["delta_decomposition"] = {
        "step1_estimator_coxnet_to_rsf": _delta_block(
            g_pt, ye, yt, r_L2, r_L1, nb, seed, "patient-clustered bootstrap",
            "L2 - L1: swap the estimator only"),
        "step2_drop_patient_grouping": _delta_block(
            g_pt, ye, yt, r_L3, r_L2, nb, seed, "patient-clustered bootstrap",
            "L3 - L2: drop patient grouping from the CV only"),
        "step3_cv_to_oob_and_wholecohort_transforms": _delta_block(
            g_pt, ye, yt, r_L4b, r_L3, nb, seed, "patient-clustered bootstrap",
            "L4b - L3: replace CV with out-of-bag and fit transforms on the whole cohort"),
        "step4_ntree_ladder_to_rfsrc_default": _delta_block(
            g_pt, ye, yt, r_L4, r_L4b, nb, seed, "patient-clustered bootstrap",
            f"L4 - L4b: raise ntree {ntree_ladder} -> {ntree}"),
        "step5_apply_47month_horizon": _delta_block(
            g_pt, ye_t, yt_t, r_L5, r_L4, nb, seed, "patient-clustered bootstrap",
            "L5 - L4: apply the anchor's 47-month administrative horizon"),
        "note": ("Each rung changes exactly one protocol element. The steps are scored on "
                 "the same eyes and paired on a shared finite mask, so they are additive up "
                 "to the concordance's own nonlinearity, not exactly additive."),
    }

    # ---- like-for-like cohort sizing against the anchor, both directions ------- #
    out["cohort_comparison"] = _cohort_comparison(df, d, out["L5_MATCHED_protocol"])
    print("[I11] cohort ratio ours/anchor: %s" % out["cohort_comparison"]["ratio_ours_over_anchor"],
          flush=True)

    # ---- reconstruction check: is the anchor's OWN 0.71 reachable here? --------- #
    # Their model, not ours: their covariate class (site standing in for the missing
    # surgeon and eye-bank identities) on their cohort (all 1330 eyes) under their
    # reconstructed protocol. If this lands far from 0.71 the protocol reconstruction
    # is UNVALIDATED and the anchor must stay unmatched.
    recon = {}
    try:
        scols = site_cols(df)
        cov = [c for c in (scols + OBRIEN_RSF_PROXY_COV_BASE) if c in df.columns or c.startswith("site_")]
        dA = _anchor_cohort(df, tau=OBRIEN_TAU_DAYS)
        ye_a = dA["_event"].to_numpy().astype(bool)
        yt_a = dA["_time"].to_numpy(dtype=float)
        g_pt_a = dA["PtID"].astype(str).to_numpy()
        g_eye_a = np.array(["eye%06d" % i for i in range(len(dA))])
        Xa, _ = build_block(dA, dA, cov)
        est_a, r_a = _matched_rsf(Xa, ye_a, yt_a, seed, n_estimators=ntree)
        recon["proxy_covariates_oob"] = _c_block(
            g_eye_a, ye_a, yt_a, r_a, nb, seed, "eye-level bootstrap",
            "anchor's covariate class (site proxy) + anchor's protocol (OOB) on all 1330 eyes")
        recon["proxy_covariates_oob"]["n_eyes"] = int(len(dA))
        recon["proxy_covariates_oob"]["n_events"] = int(ye_a.sum())
        recon["proxy_covariates_oob"]["published_c"] = OBRIEN_2021_PROTOCOL["reported_c"]
        cr = recon["proxy_covariates_oob"]["harrell_c"]
        recon["proxy_covariates_oob"]["gap_to_published"] = (
            None if cr is None or np.isnan(cr) else float(cr) - OBRIEN_2021_PROTOCOL["reported_c"])
        print(f"[I11] recon O'Brien-proxy OOB C={cr}", flush=True)

        # the same covariates under OUR protocol -> the protocol tax on THEIR model
        dA2 = dA.copy()
        r_a_cv, _, _ = oof_generic(dA2, cov, None, "rsf", None, ns, nr, seed, group_col="PtID")
        recon["proxy_covariates_patientCV"] = _c_block(
            g_pt_a, ye_a, yt_a, r_a_cv, nb, seed, "patient-clustered bootstrap",
            "anchor's covariate class under OUR protocol (patient-grouped CV)")
        recon["protocol_tax_on_anchor_model"] = _delta_block(
            g_pt_a, ye_a, yt_a, r_a, r_a_cv, nb, seed, "patient-clustered bootstrap",
            "anchor model: OOB minus patient-grouped CV")

        # their variable-selection step, reconstructed: OOB permutation VIMP over the
        # whole clinical pool, keep the top 4 with preservation time forced in.
        if not smoke:
            pool = [c for c in (CLIN_BASE + [ECD_A] + scols) if c in dA.columns]
            Xp, _ = build_block(dA, dA, pool)
            est_p, _ = _matched_rsf(Xp, ye_a, yt_a, seed, n_estimators=ntree_ladder)
            c_pool, vimp = _oob_vimp(est_p, Xp, ye_a, yt_a, pool, seed)
            ranked = sorted([(v, k) for k, v in vimp.items() if v is not None], reverse=True)
            keep = [k for _, k in ranked[:4]]
            for req in ("presv_days",):
                if req in pool and req not in keep:
                    keep.append(req)
            Xk, _ = build_block(dA, dA, keep)
            _, r_k = _matched_rsf(Xk, ye_a, yt_a, seed, n_estimators=ntree)
            recon["variable_hunting_analogue_oob"] = _c_block(
                g_eye_a, ye_a, yt_a, r_k, nb, seed, "eye-level bootstrap",
                "top-4 OOB-VIMP predictors + forced preservation time, selected on the FULL "
                "data then scored on it (the anchor's own selection procedure, reconstructed)")
            recon["variable_hunting_analogue_oob"]["selected"] = keep
            recon["variable_hunting_analogue_oob"]["full_pool_oob_c"] = c_pool
            recon["variable_hunting_analogue_oob"]["vimp_top10"] = [
                {"feature": k, "oob_vimp": v} for v, k in ranked[:10]]

        # The anchor's THREE NAMED final predictors, using the real de-identified
        # surgeon and eye-bank identifiers rather than clinical site as a stand-in.
        # This is the closest reachable approach to their published model, and it is
        # the test of whether the 0.71 is reachable on this extract at all.
        ident_missing = [c for c in ("surgeon_id", "eyebank_id") if c not in dA.columns]
        if ident_missing:
            recon["named_top3_with_identities_oob"] = {
                "constructed": False,
                "unavailable_reason": (
                    "the assembled survival table does not carry %s; rebuild it with the "
                    "current build_dataset.py, which sources SurgeonID and TissReqEBID from "
                    "CPTSPtRosterEye" % ", ".join(ident_missing)),
            }
        else:
            dI = dA.copy()
            # one-hot the two identity variables; codes are nominal, not ordered
            ident_blocks = []
            ident_cols = []
            for c in ("surgeon_id", "eyebank_id"):
                dd = pd.get_dummies(dI[c].astype("string").fillna("MISSING"),
                                    prefix=c, dtype=float)
                ident_blocks.append(dd)
                ident_cols += list(dd.columns)
            dI = pd.concat([dI.reset_index(drop=True)]
                           + [b.reset_index(drop=True) for b in ident_blocks], axis=1)
            named = ident_cols + ["op_complication", "presv_days"]
            named = [c for c in named if c in dI.columns]
            Xn, _ = build_block(dI, dI, named)
            _, r_n = _matched_rsf(Xn, ye_a, yt_a, seed, n_estimators=ntree)
            recon["named_top3_with_identities_oob"] = _c_block(
                g_eye_a, ye_a, yt_a, r_n, nb, seed, "eye-level bootstrap",
                "the anchor's three NAMED final predictors (surgeon identity, eye-bank "
                "identity, intraoperative complication) plus its forced preservation time, "
                "under the anchor's reconstructed protocol, on all eyes")
            recon["named_top3_with_identities_oob"].update({
                "constructed": True,
                "n_eyes": int(len(dI)), "n_events": int(ye_a.sum()),
                "n_surgeon_levels": int(dI["surgeon_id"].nunique()),
                "n_eyebank_levels": int(dI["eyebank_id"].nunique()),
                "published_c": OBRIEN_2021_PROTOCOL["reported_c"],
                "gap_to_published": None,
                "is_not": ("NOT a reproduction of the anchor's model. Their final model has 5 "
                           "predictors and names only 3; the remaining 2 are unnamed, their "
                           "50-variable candidate pool is unlisted, and their variable "
                           "selection ran on the same data the 0.71 is reported on. This is "
                           "their three named predictors, nothing more."),
            })
            crn = recon["named_top3_with_identities_oob"]["harrell_c"]
            if crn is not None and np.isfinite(crn):
                recon["named_top3_with_identities_oob"]["gap_to_published"] = (
                    float(crn) - OBRIEN_2021_PROTOCOL["reported_c"])
            print(f"[I11] recon NAMED-top3 (real surgeon+eyebank) OOB C={crn}", flush=True)
    except Exception as e:
        import traceback
        recon["error"] = str(e)
        recon["trace"] = traceback.format_exc()[-1200:]
    out["anchor_reconstruction"] = recon

    # ---- constructibility verdict, computed from the recorded element sources --- #
    els = OBRIEN_2021_PROTOCOL["elements"]
    stated = sorted(k for k, v in els.items() if v["source"] == "STATED")
    inferred = sorted(k for k, v in els.items() if v["source"] == "INFERRED")
    not_stated = sorted(k for k, v in els.items() if v["source"] == "NOT_STATED")
    recon_c = (recon.get("proxy_covariates_oob") or {}).get("harrell_c")
    recon_close = (recon_c is not None and not np.isnan(recon_c)
                   and abs(float(recon_c) - OBRIEN_2021_PROTOCOL["reported_c"]) <= 0.05)
    out["constructibility"] = {
        "elements_stated": stated,
        "elements_inferred": inferred,
        "elements_not_stated": not_stated,
        "n_stated": len(stated), "n_inferred": len(inferred), "n_not_stated": len(not_stated),
        "our_model_under_their_protocol_constructible": True,
        "their_model_reconstructible": False,
        "their_model_blocker": ("the anchor names only 3 of the 5 predictors in its final "
                                "model, never lists the 50 candidate variables its variable "
                                "hunting searched, and performed that selection on the same "
                                "data the 0.71 is reported on, so the selected model cannot be "
                                "rebuilt and the reported value carries selection optimism "
                                "that our arm does not add"),
        "superseded_blocker_claim": (
            "An earlier version of this module gave the blocker as 'surgeon identity and "
            "eye-bank identity are absent from the CPTS public release'. That claim is FALSE "
            "and is withdrawn: CPTSPtRosterEye carries de-identified SurgeonID (70 levels) and "
            "TissReqEBID (23 levels). The anchor's three NAMED predictors are all constructible "
            "on this release and are now built (anchor_reconstruction."
            "named_top3_with_identities_oob). The corrected blocker above is narrower."),
        "anchor_value_reconstruction_within_0_05": bool(recon_close),
        "verdict": (
            "The matched-protocol arm IS constructible for OUR model: the anchor's estimator "
            "(randomForestSRC survival forest) and its reconstructed evaluation scheme "
            "(out-of-bag Harrell C, eyes independent, whole-cohort model build, 47-month "
            "horizon) are all implementable on our data and our features, so 'our number "
            "under their design' is a real, computable quantity. What is still NOT "
            "constructible is a reproduction of the anchor's 0.71 itself, but for a narrower "
            "reason than previously recorded: their two remaining final predictors are unnamed "
            "and their candidate pool is unlisted, not because the identity variables are "
            "missing. The delta reported here remains a PROTOCOL delta measured on our own "
            "model; it is not a head-to-head against O'Brien's model, and the 0.71 remains an "
            "UNMATCHED external anchor."),
    }

    # Record this build's own study-protocol C so a later smoke run on the SAME build has
    # something current to pair against. Smoke runs never write: a 1-repeat estimate must
    # not become the reference a 5-repeat run is judged by.
    bk = out["dataset_provenance"].get("build_key")
    if not smoke and bk:
        _write_reference(bk, {
            "build_key": bk,
            "defect_fixes_applied": out["dataset_provenance"].get("defect_fixes_applied"),
            "n_eyes": out["cohort"]["n_eyes"], "n_events": out["cohort"]["n_events"],
            "L1_study_protocol_patientCV_c": (None if c_L1 is None or np.isnan(c_L1)
                                              else float(c_L1)),
            "L5_matched_c": out["L5_MATCHED_protocol"].get("harrell_c"),
            "embedding": emb_name, "seed": seed,
            "settings": {"n_splits": ns, "n_repeats": nr, "matched_ntree": ntree},
            "purpose": ("fixture reference for the smoke checks on THIS build of the survival "
                        "table. Not a reported result and not a substitute for the recorded "
                        "headline in fusion_results.json."),
        })
        out["reference_written"] = {"build_key": bk, "path": str(_reference_path())}

    out["interpretation"] = (
        "Read the two C values as different estimands, not as better and worse. The study's "
        "0.696 is patient-grouped, cross-validated and leakage-controlled. The matched value "
        "is what the SAME model on the SAME eyes scores once the anchor's design is imposed: "
        "no patient grouping, no fold isolation, out-of-bag scoring of a whole-cohort fit. "
        "The delta between them is the size of the protocol difference that '0.696 vs 0.71' "
        "silently absorbed. Nothing here revises the study's reported result.")
    return out


# --------------------------------------------------------------------------- #
# Smoke checks for the matched-protocol arm.
#
# Each check names the condition that fails. Missing or empty inputs are FAILURES,
# never skips: this must not exit 0 on absent data.
# --------------------------------------------------------------------------- #
def _chk(results, name, ok, condition):
    results.append({"name": name, "ok": bool(ok), "condition": condition})
    print("[CHECK] %-42s %s%s" % (name, "PASS" if ok else "FAIL",
                                  "" if ok else "  <- " + condition), flush=True)
    return bool(ok)


def selfcheck_matched_protocol(emb_name=PRIMARY_EMB, seed=1234):
    """Preflight the inputs, run the matched-protocol arm in smoke mode, then verify
    its output. Returns (exit_code, results). Any failure -> nonzero exit code."""
    results = []

    surv_path = IN / "cpts_eye_survival.parquet"
    _chk(results, "input_survival_table_exists", surv_path.exists(),
         f"assembled survival table not found at {surv_path}; the matched arm has no cohort "
         f"to evaluate (set CPTS_INPUT_DIR or run build_dataset.py)")
    df = None
    if surv_path.exists():
        try:
            df = load_survival()
        except Exception as e:
            _chk(results, "input_survival_table_loads", False,
                 f"assembled survival table at {surv_path} failed to load: {e}")
            df = None
    if df is not None:
        _chk(results, "input_survival_table_loads", True, "")
        need = ["PtID", "Eye", "event", "time_days", "site"]
        miss = [c for c in need if c not in df.columns]
        _chk(results, "input_survival_columns_present", not miss,
             f"assembled survival table is missing required columns {miss}; the matched arm "
             f"cannot build an eye-level survival outcome")
        _chk(results, "input_survival_table_nonempty", len(df) > 0,
             "assembled survival table has zero rows; the matched arm would score an empty "
             "cohort and must not report a concordance")
        _chk(results, "input_survival_has_events", int(pd.to_numeric(df.get("event"), errors="coerce").fillna(0).sum()) >= 5,
             "assembled survival table has fewer than 5 graft-failure events; a concordance "
             "index is not estimable and the matched arm must not emit one")

        # ---- decode regression: op_complication must not be constant -------------
        # This is the defect that hid here. The ten OperComplic* items are checkboxes
        # coded "1"/missing, they were tested for the string "yes", and the resulting
        # covariate was identically 0 for all 1330 eyes while sitting inside the
        # clinical baseline looking like a real predictor. Nothing raised, nothing
        # was missing, and the summary reported a plausible number. A constant
        # covariate is therefore checked for by name.
        opc = pd.to_numeric(df.get("op_complication"), errors="coerce") if (
            "op_complication" in df.columns) else None
        _chk(results, "op_complication_present", opc is not None,
             "assembled survival table has no op_complication column at all; the anchor's "
             "own third-ranked predictor would be absent from the clinical baseline")
        if opc is not None:
            nuniq = int(opc.dropna().nunique())
            npos = int((opc == 1).sum())
            _chk(results, "op_complication_not_constant", nuniq >= 2 and npos > 0,
                 f"op_complication takes {nuniq} distinct value(s) with {npos} positives across "
                 f"{len(opc)} eyes; a constant intraoperative-complication indicator carries no "
                 f"information, is silently ignored by every model, and is the signature of the "
                 f"CPTS checkbox items ('1'/missing) being decoded with a Yes/No test")

        # ---- no modeled covariate may be constant --------------------------------
        # Generalisation of the above: the same 1/missing trap governs 192 columns in
        # this release, so the check is not limited to the one site already known.
        modeled = [c for c in (CLIN_BASE + [ECD_A]) if c in df.columns]
        const = []
        for c in modeled:
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(v) == 0 or int(v.nunique()) < 2:
                const.append(c)
        _chk(results, "no_modeled_covariate_is_constant", not const,
             f"modeled covariates {const} are constant or entirely missing in the assembled "
             f"table; a constant column cannot contribute to any model and usually means a "
             f"decode against the wrong value vocabulary")

        # ---- censoring must be visit-based ---------------------------------------
        need_cens = {"last_visit_day", "time_days"} <= set(df.columns)
        _chk(results, "censoring_provenance_column_present", need_cens,
             "assembled survival table has no last_visit_day column, so it is impossible to "
             "verify that censored eyes are censored at their last OBSERVED VISIT rather than "
             "at an administrative form date; rebuild with the current build_dataset.py")
        if need_cens:
            ev0 = pd.to_numeric(df["event"], errors="coerce").fillna(0) == 0
            t = pd.to_numeric(df["time_days"], errors="coerce")
            lv = pd.to_numeric(df["last_visit_day"], errors="coerce")
            bad = ev0 & t.notna() & lv.notna() & (t > lv + 1e-9)
            worst = float((t - lv)[bad].max()) if int(bad.sum()) else 0.0
            _chk(results, "censoring_is_visit_based", int(bad.sum()) == 0,
                 f"{int(bad.sum())} censored eyes carry a follow-up time past their last "
                 f"observed visit (worst overshoot {worst:.0f} days); exposure is being "
                 f"credited for a period in which no graft failure could have been observed, "
                 f"which inflates total follow-up and biases any rate downwards")
            orphan = int((ev0 & lv.isna()).sum())
            _chk(results, "every_censored_eye_has_a_visit", orphan == 0,
                 f"{orphan} censored eyes have no observed visit day at all, so visit-based "
                 f"censoring has no time to censor them at")

        # ---- death competing risk must not silently report zero ------------------
        summ_path = IN / "dataset_summary.json"
        summ = {}
        if summ_path.exists():
            try:
                summ = json.loads(summ_path.read_text())
            except Exception:
                summ = {}
        da = summ.get("death_ascertainment")
        dead_branch = ("cr_status" in df.columns
                       and int(pd.to_numeric(df["cr_status"], errors="coerce")
                               .fillna(0).eq(2).sum()) == 0)
        _chk(results, "death_branch_is_not_dead_code",
             isinstance(da, dict) and ("recipient_death_ascertainable" in da) and not dead_branch,
             "the build emits a competing-risk death channel that never fires (cr_status "
             "never takes the death level) and/or dataset_summary.json carries no "
             "death_ascertainment statement; a zero death count from an unreachable branch is "
             "an artifact of the code, not a property of the cohort, and must not be reported "
             "as if it were a finding")
        if isinstance(da, dict) and da.get("recipient_death_ascertainable") is False:
            _chk(results, "death_unascertainability_states_its_basis",
                 bool((da.get("basis") or "").strip())
                 and bool(da.get("eyefinstatreas_levels")),
                 "dataset_summary.json declares recipient death unascertainable without "
                 "recording the basis or the exit-reason levels it was checked against; an "
                 "absence claim must carry the evidence for the absence")

    fn = FS.EMB_SPECS[emb_name][0]
    emb_path = FS.FM / fn
    _chk(results, "input_embedding_parquet_exists", emb_path.exists(),
         f"embedding parquet not found at {emb_path}; the matched arm cannot use OUR features "
         f"(set CPTS_FM_DIR)")
    if emb_path.exists() and df is not None:
        try:
            e, ecols = FS.load_embedding(emb_name, "EB")
            _chk(results, "input_embedding_has_EB_visit_rows", len(e) > 0,
                 f"embedding parquet {emb_path} contains no donor eye-bank (EB) visit rows; "
                 f"the Design-A matched cohort would be empty")
            _chk(results, "input_embedding_has_feature_columns", len(ecols) > 0,
                 f"embedding parquet {emb_path} exposes no {emb_name} feature columns; the "
                 f"matched arm would silently degrade to a clinical-only model")
        except Exception as ex:
            _chk(results, "input_embedding_has_EB_visit_rows", False,
                 f"embedding parquet {emb_path} failed to load: {ex}")

    if any(not r["ok"] for r in results) or df is None:
        print("[CHECK] preflight failed; not running the matched-protocol arm", flush=True)
        return 1, results

    res = matched_protocol(df, emb_name=emb_name, smoke=True, seed=seed)

    coh = res.get("cohort", {})
    _chk(results, "matched_cohort_nonempty", coh.get("n_eyes", 0) > 0 and coh.get("n_events", 0) >= 5,
         f"matched cohort has n_eyes={coh.get('n_eyes')} n_events={coh.get('n_events')}; "
         f"below the minimum needed to estimate a concordance")

    l5 = res.get("L5_MATCHED_protocol", {})
    c5 = l5.get("harrell_c")
    _chk(results, "matched_arm_emits_finite_c",
         isinstance(c5, float) and np.isfinite(c5) and 0.0 < c5 < 1.0,
         f"matched arm returned harrell_c={c5}; it must be a finite concordance in (0,1)")

    ci5 = l5.get("ci95")
    _chk(results, "matched_arm_ci_valid",
         isinstance(ci5, list) and len(ci5) == 2 and all(np.isfinite(ci5))
         and ci5[0] <= ci5[1] and (c5 is None or ci5[0] <= c5 <= ci5[1]),
         f"matched arm CI {ci5} is absent, malformed, inverted, or does not contain its own "
         f"point estimate {c5}")

    _chk(results, "every_c_declares_its_ci_unit",
         all(isinstance(v, dict) and v.get("ci_unit") in ("patient-clustered bootstrap",
                                                          "eye-level bootstrap")
             for k, v in res.items() if k.startswith(("L1_", "L2_", "L3_", "L4", "L5_"))),
         "at least one reported concordance does not declare the resampling unit of its CI; "
         "a patient-clustered and an eye-level interval are not interchangeable here")

    hd = res.get("HEADLINE_delta_matched_minus_ours", {})
    dci = hd.get("delta_ci95"); dpt = hd.get("delta_c")
    _chk(results, "headline_delta_has_valid_ci",
         isinstance(dci, list) and len(dci) == 2 and all(np.isfinite(dci))
         and dci[0] <= dci[1] and dpt is not None and dci[0] <= dpt <= dci[1],
         f"headline protocol delta {dpt} with CI {dci} is absent, malformed, inverted, or "
         f"does not contain its own point estimate")

    oobc = res.get("oob_reimplementation_check", {})
    mad = oobc.get("max_abs_diff")
    _chk(results, "oob_predictions_are_really_oob",
         mad is not None and np.isfinite(mad) and mad < 1e-6,
         f"the from-scratch per-tree out-of-bag ensemble disagrees with the library's "
         f"oob_prediction_ (max abs diff {mad}); the matched arm would not be an out-of-bag "
         f"quantity at all")

    l1 = res.get("L1_study_protocol_patientCV_coxnet", {})
    rec = l1.get("recorded_headline_c")
    if rec is None:
        _chk(results, "recorded_headline_readable", False,
             f"could not read the recorded headline fusion C from "
             f"{OUT / 'fusion_results.json'}; the matched arm cannot verify that it is "
             f"comparing against the study's actual reported result")
    else:
        _chk(results, "recorded_headline_readable", True, "")
        prov = res.get("dataset_provenance", {})
        stale = bool(prov.get("recorded_headline_predates_defect_fixes"))
        diff = l1.get("reproduction_abs_diff")
        c_l1 = l1.get("harrell_c")
        # smoke mode uses 1 repeat, so the tolerance is wide on purpose; the point is to
        # catch a WRONG cohort, a wrong feature set or a swapped outcome, not CV jitter.
        TOL = 0.06
        if stale:
            # The table has been rebuilt with a data fix, so fusion_results.json's headline
            # is a PRE-FIX number and cannot be the reference. The guard is NOT skipped:
            # it is re-pointed at the reference this arm wrote on its own last full run of
            # this exact build. A missing reference is a FAILURE, not a pass.
            _chk(results, "our_protocol_arm_declares_stale_headline",
                 bool(l1.get("recorded_headline_predates_defect_fixes"))
                 and bool(prov.get("defect_fixes_applied")),
                 f"the assembled table records defect fixes "
                 f"{prov.get('defect_fixes_applied')} but the arm did not flag the recorded "
                 f"headline {rec} as predating them; a post-fix arm silently compared against "
                 f"a pre-fix headline reads as agreement when it is not one")
            ref = _read_reference(prov.get("build_key"))
            ref_c = (ref or {}).get("L1_study_protocol_patientCV_c")
            rdiff = (None if ref_c is None or c_l1 is None or not np.isfinite(c_l1)
                     else abs(float(c_l1) - float(ref_c)))
            _chk(results, "our_protocol_arm_reproduces_this_builds_reference",
                 rdiff is not None and rdiff <= TOL,
                 f"no usable per-build reference for build_key "
                 f"{prov.get('build_key')} at {_reference_path()} (reference C={ref_c}), or "
                 f"the arm's recomputed study-protocol C={c_l1} differs from it by {rdiff} "
                 f"(> {TOL}); on a rebuilt survival table this is the only live guard that "
                 f"the arm is scoring the intended cohort, features and outcome, so it must "
                 f"not be skipped. Run the full arm once on this build to record a reference")
        else:
            _chk(results, "our_protocol_arm_reproduces_headline",
                 diff is not None and diff <= TOL,
                 f"the arm's own recomputation of the study protocol gives C off the recorded "
                 f"headline {rec} by {diff}; the matched comparison would not be paired against "
                 f"the study's actual result")

    prov = res.get("dataset_provenance", {})
    _chk(results, "arm_records_dataset_provenance",
         isinstance(prov, dict) and prov.get("dataset_summary_found") is True
         and "defect_fixes_applied" in prov,
         "the arm emitted no dataset provenance, so its numbers cannot be attributed to a "
         "particular build of the survival table and a pre-fix and a post-fix run would be "
         "indistinguishable in the output")

    cc = res.get("cohort_comparison", {})
    _chk(results, "cohort_comparison_reports_events",
         isinstance(cc.get("our_matched_arm_cohort"), dict)
         and isinstance(cc.get("anchor_cohort_stated"), dict)
         and cc["our_matched_arm_cohort"].get("n_events") is not None
         and cc["anchor_cohort_stated"].get("n_events") is not None
         and (cc.get("ratio_ours_over_anchor") or {}).get("n_events") is not None,
         "the cohort comparison does not report an event count and event ratio for both "
         "cohorts; for a survival endpoint the event count is the information-bearing size "
         "and a head-count-only comparison overstates any data-efficiency reading")
    # The data-efficiency reading is the one conclusion in this module that a reader can
    # lift out of context, so it is only allowed to exist with its qualifiers attached.
    if cc.get("anchor_c_inside_matched_ci"):
        rd_txt = (cc.get("reading") or "")
        q = cc.get("containment_qualifiers") or {}
        missing = []
        if "NOT a random subsample" not in rd_txt:
            missing.append("case-mix / not-a-random-subsample qualifier")
        if "UNMATCHED" not in rd_txt:
            missing.append("unmatched-anchor prohibition")
        if "interval width" not in rd_txt:
            missing.append("point-estimate vs interval-width attribution")
        if q.get("anchor_comparison_status") != "UNMATCHED":
            missing.append("containment_qualifiers.anchor_comparison_status")
        _chk(results, "containment_reading_carries_its_caveats", not missing,
             f"the matched arm reports that the anchor's value falls inside its interval but "
             f"the reading omits {missing}; a bare data-efficiency conclusion can be quoted "
             f"without the case mix that undercuts it, and the study-protocol C against the "
             f"anchor is an unmatched comparison that must never read as a win")

    _chk(results, "cohort_comparison_states_direction_and_limits",
         (cc.get("direction_vs_anchor") or {}).get("n_events") in ("smaller", "larger", "equal")
         and bool(cc.get("reading")) and bool(cc.get("does_not_establish")),
         "the cohort comparison does not state which way the size difference runs, or omits "
         "what the comparison does not establish; a size comparison must be reported "
         "symmetrically and with its limits")

    ce = res.get("constructibility", {})
    _chk(results, "constructibility_verdict_present",
         isinstance(ce.get("our_model_under_their_protocol_constructible"), bool)
         and bool(ce.get("verdict")),
         "the arm did not emit a constructibility verdict; an arm that cannot say whether it "
         "was constructible must not be reported as a matched comparison")

    els = OBRIEN_2021_PROTOCOL.get("elements", {})
    bad_src = [k for k, v in els.items()
               if v.get("source") not in ("STATED", "INFERRED", "NOT_STATED")]
    _chk(results, "protocol_elements_have_a_source_tag", not bad_src,
         f"protocol elements {bad_src} are not tagged STATED / INFERRED / NOT_STATED; an "
         f"inference must never be presentable as the anchor's stated design")
    unquoted = [k for k, v in els.items()
                if v.get("source") == "STATED" and not (v.get("quote") or "").strip()]
    _chk(results, "stated_elements_carry_a_verbatim_quote", not unquoted,
         f"protocol elements {unquoted} claim STATED without a verbatim quote from the paper")
    unbased = [k for k, v in els.items()
               if v.get("source") in ("INFERRED", "NOT_STATED") and not (v.get("basis") or "").strip()]
    _chk(results, "inferred_elements_carry_a_basis", not unbased,
         f"protocol elements {unbased} are INFERRED or NOT_STATED without recording the basis "
         f"for the inference")

    failed = [r["name"] for r in results if not r["ok"]]
    print("[CHECK] %d/%d passed%s" % (len(results) - len(failed), len(results),
                                      "" if not failed else "; FAILED: " + ",".join(failed)),
          flush=True)
    return (1 if failed else 0), results


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selfcheck", action="store_true",
                    help="run the named smoke checks for the I11 matched-protocol arm and "
                         "exit nonzero on any failure (missing data is a failure, not a skip)")
    ap.add_argument("--only", default="", help="comma list e.g. I1,I3")
    ap.add_argument("--emb", default=PRIMARY_EMB)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(OUT / "postrun_analyses.json"))
    args = ap.parse_args()

    if args.selfcheck:
        # Runs BEFORE load_survival() so a missing input is reported as a named check
        # failure with a nonzero exit, not as an uncaught traceback.
        code, _ = selfcheck_matched_protocol(emb_name=args.emb, seed=args.seed)
        sys.exit(code)

    t0 = time.time()
    df = load_survival()
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    reg = {
        "I1": lambda: power_mde(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I2": lambda: external_benchmarks(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I3": lambda: compression_robustness(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I4": lambda: site_preserving_controls(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I5": lambda: harmonization_test(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I6": lambda: incremental_stats(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I7": lambda: cause_specific(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I8": lambda: priority_lasso(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I10": lambda: device_sensitivity(df, args.emb, smoke=args.smoke, seed=args.seed),
        "I11": lambda: matched_protocol(df, args.emb, smoke=args.smoke, seed=args.seed),
        "GATE": lambda: gate_readjudication(df, args.emb, smoke=args.smoke, seed=args.seed),
        "PU6": lambda: join_attrition(df, args.emb, smoke=args.smoke, seed=args.seed),
    }
    guard = ("INTERPRETATION GUARD: I2-I5 and I7 use the pipeline's clustered-bootstrap CI, "
             "which is anti-conservative (holds OOF risk vectors fixed -> Var(C|preds) only). "
             "They do NOT re-run the refit-aware conditional-permutation null or within-fold "
             "leave-site-out backstops from run_primary. Therefore only FLAT or <=0 delta_c "
             "findings are trustworthy at face value (they harden the NEGATIVE); any POSITIVE "
             "delta_c here is PROVISIONAL and must be re-adjudicated against the pre-registered "
             "gate before being believed. Positive branches most likely reflect: FM recovering "
             "site/ECD omitted by a weaker external baseline (I2), the site fingerprint "
             "resurfacing at high compression (I3), residual multiplicative site structure after "
             "additive-only harmonization (I5), or noise at ~14 events (I7). Likewise I6's nested-LR "
             "test is IN-SAMPLE: a significant p is expected from overfitting 8 PCs (+site) and is NOT "
             "generalizable value -- the OOF ΔC / Uno's-C / IDI / NRI are the arbiters. GATE re-adjudicates "
             "the two base-run backstop legs the audit flagged (PU1 coherent tuned permutation null; PU2 "
             "repeat-clustered within-fold SE) -- both are diagnostics that HARDEN the negative, not new "
             "gate passes. I8 (priority/IPF-Lasso block-priority incremental test), I10 (device-vs-biology "
             "attribution) and PU6 (join-attrition MAR/MNAR check) are hardening analyses; a flat/<=0 result "
             "cements the negative and a positive is re-adjudicated per this guard. I11 is a different "
             "kind of module: it does NOT estimate incremental imaging value at all, so the "
             "positive/negative reading above does not apply to it. Its delta is a PROTOCOL delta "
             "between two estimators of discrimination on the same model and the same eyes, reported "
             "so the study's patient-grouped C is not silently read against an out-of-bag external "
             "number. Its CIs come from the same clustered bootstrap and are anti-conservative in the "
             "same way. The confirmatory "
             "verdict remains the pre-registered patient-CV ΔC=+0.042 CI[-0.026,0.102] (gate FAIL).")
    payload = {"meta": {"smoke": args.smoke, "emb": args.emb, "seed": args.seed,
                        "interpretation_guard": guard}, "results": {}}
    def _flush(final=False):
        payload["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        payload["meta"]["complete"] = final
        tmp = str(args.out) + ".tmp"
        pathlib.Path(tmp).write_text(json.dumps(payload, indent=2, default=str))
        os.replace(tmp, args.out)  # atomic; partial results survive a later crash

    for key, fn in reg.items():
        if only and key not in only:
            continue
        st = time.time()
        try:
            payload["results"][key] = fn()
            print(f"[{key}] done ({time.time()-st:.1f}s)", flush=True)
        except Exception as e:
            import traceback
            payload["results"][key] = {"error": str(e), "trace": traceback.format_exc()[-1500:]}
            print(f"[{key}] ERROR {e}", flush=True)
        _flush(final=False)  # checkpoint after every module so a mid-run kill keeps progress
    _flush(final=True)
    print(f"\nWROTE {args.out} ({payload['meta']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
