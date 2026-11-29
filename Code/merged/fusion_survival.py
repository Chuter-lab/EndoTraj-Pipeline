"""Leakage-safe fusion survival analysis for CPTS graft failure / rejection.

Question: does a frozen specular-microscopy endothelial foundation-model (FM)
embedding add incremental prognostic value OVER a well-tuned clinical model
(including the reading-center endothelial cell density, ECD) for time-to-graft
failure after DSAEK in the Cornera Preservation Time Study?

Everything that can leak is fit INSIDE the training fold only (imputation,
scaling, PCA, penalty selection). Cross-validation groups by PtID so a patient
who contributed both eyes never straddles the train/test split. Out-of-fold
(OOF) risk scores are pooled to a single cohort-level metric; confidence
intervals come from a PATIENT-clustered bootstrap. Model comparisons (fusion vs
clinical, fusion vs clinical+ECD, FM vs random-projection control) are PAIRED on
the same folds and bootstrapped jointly.

Designs
  A : donor eye-bank ("EB") specular embedding + baseline clinical covariates,
      follow-up from surgery (t0=surgery). Primary, best-powered (69 events).
  B : 6-month landmark. Among grafts surviving >=180d WITH an M6 recipient image,
      use the M6 embedding + M6 ECD, follow-up restarted at day 180. Exploratory,
      underpowered (~21 residual events) -- reported with that caveat.

Endpoints
  failure   : all-cause graft failure (event, time_days). Includes day-1 primary
              donor failures (a real CPTS category), which create a tie mass at
              t=1 that Cox handles. A late-only sensitivity (drop failures <=90d)
              is also run.
  rejection : first graft rejection episode (rej_event, rej_time_days).

Confound probes (the sister FECD-SpecularScreen-FM study found specular FM
embeddings can encode a DEVICE/site signature rather than biology):
  - site-recovery: can the embedding predict clinical SITE? (grouped CV AUROC)
  - ecd-recovery : how much of the embedding is just ECD? (OOF R^2 predicting ECD)
  - random-projection control: an FM-dimensioned Gaussian random projection of the
    same images' *raw pixels is not available*, so we use a random Gaussian
    feature block of matched width as a "no-information image" negative control,
    plus a within-fold SHUFFLED-embedding control (breaks image<->outcome link).
"""
import argparse
import os
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
# Paths are set by environment variable: CPTSF_IN holds the eye-level tables written by
# build_dataset.py and build_cause.py, CPTSF_FM the per-visit embedding parquets, and
# CPTSF_OUT receives results. Defaults are folders under the repository root.
IN = pathlib.Path(os.environ.get("CPTSF_IN", str(REPO / "Input")))
FM = pathlib.Path(os.environ.get("CPTSF_FM", str(REPO / "Input" / "fm")))
OUT = pathlib.Path(os.environ.get("CPTSF_OUT", str(REPO / "Output")))
OUT.mkdir(parents=True, exist_ok=True)

# Clinical covariates known at/before surgery (Design A baseline block).
# rc_m6_cd is EXCLUDED from Design A (post-baseline); added only in Design B.
CLIN_BASE = [
    "donor_age", "donor_ecd", "donor_diab", "presv_8to14", "presv_days",
    "donor_diam", "op_complication", "dx_pace", "fecd_grade", "lens_phakic",
    "recip_diab", "recip_iop", "recip_age",
]
# ECD is the clinical-standard IMAGE-DERIVED scalar; kept separate so we can test
# whether the deep embedding beats the simple scalar.
ECD_A = "rc_donor_cd"
ECD_B = "rc_m6_cd"

EMB_SPECS = {
    "Virchow2": ("fm_pervisit_Virchow2_features_v10.parquet", "Virchow2_raw", 1280),
    "Contrastive": ("fm_pervisit_Contrastive_features_v10.parquet", "Contrastive_raw", 384),
    "Virchow2AdvInv": ("fm_pervisit_Virchow2AdvInv_features_v10.parquet", "Virchow2AdvInv_raw", 1280),
    # In-domain SSL arm for the 2026-08-24 merged study: the frozen EndoTraj MAE
    # (ViT-B/16, mean-pooled, 768-d) extracted with the study's own load_encoder and
    # _default_transform -- the transform the graft-failure head actually saw, NOT the
    # ECDFrameDataset px_per_cell rescale (that is ECD-specific; cells/mm^2 is
    # magnification-dependent). Lets the same folds, baseline ladder, bootstrap and
    # permutation nulls score in-domain SSL against frozen out-of-domain pathology FMs.
    "EndoTrajMAE": ("fm_pervisit_EndoTrajMAE_features_v10.parquet", "EndoTrajMAE_raw", 768),
}

LIMITATIONS = (
    "Clustered-bootstrap CIs hold the OOF risk vectors fixed (capture Var(C|preds) "
    "but not risk-refit variance) -> anti-conservative; the conditional permutation "
    "null (patient-CV) and the refit-clean within-fold siteCV delta are the "
    "refit-aware backstops. Deaths are folded into independent censoring (a "
    "competing-risk sensitivity is deferred; cr_status is emitted for it). Absolute "
    "C-indices are regularized estimates (events-per-variable < 1 at ~69 events); the "
    "paired ΔC, not the absolute C, is the inferential target."
)


def load_survival():
    df = pd.read_parquet(IN / "cpts_eye_survival.parquet")
    df["PtID"] = df["PtID"].astype(str)
    df["Eye"] = df["Eye"].astype(str).str.upper()
    # Cause of graft failure, for the cause-specific endpoints added 2026-08-24.
    # Kept as a plain column: it is NEVER in CLIN_BASE, so it cannot leak into features.
    # NAME MUST NOT BE "fail_cause": postrun_analyses I7 merges this same table itself
    # and then indexes df["fail_cause"]. Adding a column of that name here made pandas
    # suffix both to _x/_y and broke I7 with a KeyError, silently, while the postrun
    # still reported complete. Use a private name instead.
    _c = pd.read_parquet(IN / "cpts_fail_cause.parquet")[["PtID", "Eye", "fail_cause"]].copy()
    _c = _c.rename(columns={"fail_cause": "_ep_fail_cause"})
    _c["PtID"] = _c["PtID"].astype(str)
    _c["Eye"] = _c["Eye"].astype(str).str.upper()
    df = df.merge(_c.drop_duplicates(["PtID", "Eye"]), on=["PtID", "Eye"], how="left")
    # Site one-hot (deterministic; site is a known categorical, not outcome-derived,
    # so encoding on the full frame is not a leak). Site is the available proxy for
    # the surgeon/eye-bank identity that the published CPTS RSF (C=0.71) ranked as
    # its top-2 predictors -- it belongs in the clinical baseline so it is not
    # sandbagged, and it lets us run leave-one-SITE-out generalization.
    df["site"] = df["site"].astype(str)
    dummies = pd.get_dummies(df["site"], prefix="site").astype(float)
    df = pd.concat([df, dummies], axis=1)
    df.attrs["site_cols"] = list(dummies.columns)
    return df


def site_cols(df):
    return [c for c in df.columns if c.startswith("site_")]


def load_embedding(name, visit):
    fn, prefix, dim = EMB_SPECS[name]
    f = pd.read_parquet(FM / fn)
    f["PtID"] = f["PtID"].astype(str)
    f["Eye"] = f["Eye"].astype(str).str.upper()
    f = f[f["visit"] == visit].copy()
    cols = [f"{prefix}{i}" for i in range(dim)]
    cols = [c for c in cols if c in f.columns]
    # one row per eye at this visit (visits are unique per eye already)
    f = f.drop_duplicates(["PtID", "Eye"])
    keep = ["PtID", "Eye"] + cols
    return f[keep], cols


def make_design(df, design, endpoint, emb_name, within_fecd=False, late_landmark=0):
    """Return (data frame with clinical+embedding, clin_cols, ecd_col, emb_cols).

    clin_cols include the site dummies (surgeon/eye-bank proxy) so the clinical
    baseline is a fair, published-strength comparator (target C~0.71), not a
    strawman. within_fecd restricts to confirmed-FECD eyes (dx_fecd==1) for the
    primary subgroup so the claim cannot ride on the 11 PBK/ABK events.
    """
    scols = site_cols(df)
    if design == "A":
        visit, ecd_col = "EB", ECD_A
        clin = CLIN_BASE + [ECD_A] + scols
        t0 = 0.0
    elif design == "B":
        visit, ecd_col = "M6", ECD_B
        clin = CLIN_BASE + [ECD_B] + scols
        t0 = 180.0
    else:
        raise ValueError(design)

    emb, emb_cols = load_embedding(emb_name, visit)
    d = df.merge(emb, on=["PtID", "Eye"], how="inner")
    if within_fecd:
        d = d[d["dx_fecd"] == 1].copy()  # confirmed FECD only (not "not-PBK")

    if endpoint == "failure":
        d["_event"] = d["event"].astype(int)
        d["_time"] = d["time_days"].astype(float)
    elif endpoint == "rejection":
        d["_event"] = d["rej_event"].astype(int)
        d["_time"] = d["rej_time_days"].astype(float)
    elif endpoint in ("endothelial", "primary"):
        # CAUSE-SPECIFIC (added 2026-08-24 for the merged study). An eye counts as an
        # event only if it failed AND the adjudicated cause matches; failures from other
        # causes are CENSORED at their own failure day. This is cause-specific survival
        # treating competing causes as independent censoring -- the same simplification
        # this script already makes for deaths (see LIMITATIONS). A competing-risk
        # formulation would be the stricter treatment and is NOT done here.
        _target = {"endothelial": "endo", "primary": "primary"}[endpoint]
        _cause = d["_ep_fail_cause"].astype("string").fillna("")
        d["_event"] = ((d["event"].astype(int) == 1) & (_cause == _target)).astype(int)
        d["_time"] = d["time_days"].astype(float)
    else:
        raise ValueError(endpoint)

    if design == "B":
        # landmark: keep eyes still at risk at day 180, restart clock
        d = d[d["_time"] >= t0].copy()
        d["_time"] = d["_time"] - t0
    if late_landmark and endpoint == "failure":
        # progressive-failure landmark: exclude the day-1 primary-donor-failure
        # tie mass (a donor-QC/surgical event, not long-term prognosis); keep eyes
        # at risk past `late_landmark` days and restart the clock there. Isolates
        # the biological question the imaging is meant to answer.
        d = d[d["_time"] > late_landmark].copy()
        d["_time"] = d["_time"] - late_landmark
    d = d[d["_time"] > 0].copy()
    d = d.dropna(subset=["_time"]).reset_index(drop=True)
    return d, clin, ecd_col, emb_cols


def grouped_folds(groups, n_splits, seed):
    """Repeatable grouped K-fold: assign each unique group to a fold by a seeded
    shuffle (so repeats differ), then yield boolean test masks. Guarantees a
    patient's eyes are never split across train/test."""
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(pd.unique(groups)))
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        yield fold != k, fold == k


def build_block(train_df, test_df, cols, scale=True, impute=True):
    """Fit imputer+scaler on TRAIN only, transform both. Returns (Xtr, Xte)."""
    Xtr = train_df[cols].to_numpy(dtype=float)
    Xte = test_df[cols].to_numpy(dtype=float)
    if impute:
        imp = SimpleImputer(strategy="median").fit(Xtr)
        Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    return Xtr, Xte


def reduce_emb(train_df, test_df, emb_cols, n_pca, seed, mode="pca"):
    """Fit PCA (or random projection / shuffle control) on TRAIN embeddings only."""
    Xtr = train_df[emb_cols].to_numpy(dtype=float)
    Xte = test_df[emb_cols].to_numpy(dtype=float)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if mode == "pca":
        k = min(n_pca, Xtr.shape[1], max(1, Xtr.shape[0] - 1))
        p = PCA(n_components=k, random_state=seed).fit(Xtr)
        return p.transform(Xtr), p.transform(Xte)
    if mode == "random":
        # NO-INFORMATION image control: pure Gaussian noise columns, independent
        # of the image (and of everything). fusion_vs_random therefore asks "does
        # adding the real n_pca-PC embedding (default 8) beat adding n_pca
        # uninformative columns?".
        # A random *projection* of the embedding is NOT used here: by
        # Johnson-Lindenstrauss it retains the embedding's information (including
        # the site signature), so it is not a negative control.
        rng = np.random.RandomState(seed)
        return rng.randn(Xtr.shape[0], n_pca), rng.randn(Xte.shape[0], n_pca)
    raise ValueError(mode)


_FOLD_FAIL = {"coxnet": 0, "rsf": 0}


def _inner_best_alpha(Xtr, ytr, alphas, groups_tr, seed):
    """Pick the elastic-net Cox alpha by inner 3-fold grouped CV C-index (so the
    clinical baseline is properly tuned, not sandbagged by a fixed mid-path alpha)."""
    grid = alphas[::max(1, len(alphas) // 10)]
    ev, tm = ytr["event"], ytr["time"]
    best_a, best_c = alphas[len(alphas) // 2], -1.0
    if groups_tr is None or len(np.unique(groups_tr)) < 3:
        return best_a
    for a in grid:
        cs = []
        for itr, ite in grouped_folds(groups_tr, 3, seed):
            if ev[itr].sum() < 3 or ev[ite].sum() < 2:
                continue
            try:
                e = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a],
                                           max_iter=100000, normalize=False)
                e.fit(Xtr[itr], ytr[itr])
                r = e.predict(Xtr[ite])
                cs.append(concordance_index_censored(ev[ite], tm[ite], r)[0])
            except Exception:
                continue
        if cs and np.mean(cs) > best_c:
            best_c, best_a = np.mean(cs), a
    return best_a


def fit_predict_risk(Xtr, ytr, Xte, model, seed, tune=False, groups_tr=None):
    """Fit a survival model on TRAIN, return risk for TEST (higher=worse).
    On a hard fit failure returns all-NaN (so those eyes drop symmetrically from
    BOTH arms rather than being silently pinned to 0.5)."""
    if model == "coxnet":
        try:
            est = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01,
                                         n_alphas=50, max_iter=100000, normalize=False)
            est.fit(Xtr, ytr)
            alphas = est.alphas_
            a = (_inner_best_alpha(Xtr, ytr, alphas, groups_tr, seed) if tune
                 else alphas[len(alphas) // 2])
            risk = est.predict(Xte, alpha=a)
        except Exception:
            _FOLD_FAIL["coxnet"] += 1
            risk = np.full(Xte.shape[0], np.nan)
    elif model == "rsf":
        try:
            est = RandomSurvivalForest(n_estimators=300, min_samples_leaf=15,
                                       max_features="sqrt", n_jobs=4, random_state=seed)
            est.fit(Xtr, ytr)
            risk = est.predict(Xte)
        except Exception:
            _FOLD_FAIL["rsf"] += 1
            risk = np.full(Xte.shape[0], np.nan)
    else:
        raise ValueError(model)
    return np.asarray(risk, dtype=float)


def oof_risk(d, feat_cols, endpoint, model, n_splits, n_repeats, seed0,
             emb_cols=None, n_pca=0, emb_mode="pca", group_col="PtID",
             perm_seed=None, emb_perm_seed=None, tune=False, collect_folds=False):
    """Return pooled OOF risk (repeat-averaged, NaN-safe) aligned to d's rows.

    group_col: "PtID" (patient-grouped) or "site" (leave-sites-out).
    perm_seed: permute (event,time) across eyes -> GLOBAL null (breaks all links).
    emb_perm_seed: permute only the EMBEDDING rows across eyes -> CONDITIONAL null
        (breaks image<->outcome while keeping clinical<->outcome intact). This is
        the correct null for testing INCREMENTAL image value.
    tune: inner-CV alpha selection for coxnet (un-sandbags the clinical baseline).
    collect_folds: also return per-(rep,fold) (test_idx, risk) for within-fold C.
    """
    groups = d[group_col].astype(str).to_numpy()
    y_event = d["_event"].to_numpy().astype(bool)
    y_time = d["_time"].to_numpy().astype(float)
    d = d.reset_index(drop=True)
    if perm_seed is not None:
        rng = np.random.RandomState(perm_seed)
        perm = rng.permutation(len(d))
        y_event, y_time = y_event[perm], y_time[perm]
        d = d.copy(); d["_event"] = y_event.astype(int); d["_time"] = y_time
    emb_perm = None
    if emb_perm_seed is not None and emb_cols:
        emb_perm = np.random.RandomState(emb_perm_seed).permutation(len(d))
    n = len(d)
    risk_acc = np.zeros(n)
    cnt = np.zeros(n)
    fold_recs = []
    for rep in range(n_repeats):
        seed = seed0 + rep * 101
        for tr_mask, te_mask in grouped_folds(groups, n_splits, seed):
            tr = d[tr_mask]; te = d[te_mask]
            if tr["_event"].sum() < 3:
                continue
            blocks_tr, blocks_te = [], []
            if feat_cols:
                Xtr, Xte = build_block(tr, te, feat_cols)
                blocks_tr.append(Xtr); blocks_te.append(Xte)
            if emb_cols and n_pca > 0:
                if emb_perm is not None:
                    # conditional null: attach each eye's embedding to a DIFFERENT
                    # eye (row-shuffled), consistently for train and test.
                    demb = d.copy()
                    demb[emb_cols] = d[emb_cols].to_numpy()[emb_perm]
                    Etr, Ete = reduce_emb(demb[tr_mask], demb[te_mask], emb_cols,
                                          n_pca, seed, mode=emb_mode)
                else:
                    Etr, Ete = reduce_emb(tr, te, emb_cols, n_pca, seed, mode=emb_mode)
                blocks_tr.append(Etr); blocks_te.append(Ete)
            Xtr = np.hstack(blocks_tr); Xte = np.hstack(blocks_te)
            ytr = Surv.from_arrays(tr["_event"].to_numpy().astype(bool),
                                   tr["_time"].to_numpy().astype(float))
            gtr = tr[group_col].astype(str).to_numpy() if tune else None
            risk = fit_predict_risk(Xtr, ytr, Xte, model, seed, tune=tune, groups_tr=gtr)
            idx = np.where(te_mask)[0]
            fin = np.isfinite(risk)
            risk_acc[idx[fin]] += risk[fin]
            cnt[idx[fin]] += 1
            if collect_folds:
                fold_recs.append((idx.copy(), risk.copy()))
    valid = cnt > 0
    out = np.full(n, np.nan)
    out[valid] = risk_acc[valid] / cnt[valid]
    if collect_folds:
        return out, y_event, y_time, fold_recs
    return out, y_event, y_time


def cindex(y_event, y_time, risk, mask=None):
    if mask is not None:
        y_event, y_time, risk = y_event[mask], y_time[mask], risk[mask]
    ok = ~np.isnan(risk)
    if ok.sum() < 5 or y_event[ok].sum() < 2:
        return np.nan
    c = concordance_index_censored(y_event[ok], y_time[ok], risk[ok])[0]
    return float(c)


def cindex_ipcw(y_event, y_time, risk, tau=None):
    """Uno's IPCW concordance -- less sensitive to heavy censoring (Harrell's C is biased
    up under high censoring). Uses the cohort survival as the censoring reference."""
    ok = ~np.isnan(risk)
    ye, yt, r = y_event[ok], y_time[ok], risk[ok]
    if ye.sum() < 3:
        return np.nan
    surv = Surv.from_arrays(ye, yt)
    if tau is None:
        tau = float(np.percentile(yt[ye], 90))
    try:
        c = concordance_index_ipcw(surv, surv, r, tau=tau)[0]
        return float(c)
    except Exception:
        return np.nan


def clustered_bootstrap_ci(groups, y_event, y_time, risk_a, risk_b=None,
                           n_boot=1000, seed=0):
    """Patient-clustered bootstrap. Returns dict with C(a), and if risk_b given,
    the paired delta C(a)-C(b) with CI and one-sided P(delta<=0).

    NOTE (disclosed limitation): the OOF risk vectors are held fixed across
    resamples, so these CIs capture Var(C | predictions) but NOT the variance of
    re-estimating the risk scores; they are anti-conservative. The conditional
    permutation null (patient-CV) is the refit-aware significance backstop; the
    siteCV leg is additionally gated on the refit-clean within-fold delta.
    """
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(pd.unique(groups)))
    by_group = {g: np.where(groups == g)[0] for g in uniq}
    # shared finite mask so the PAIRED delta scores BOTH arms on the SAME eyes
    # (a fit-failure NaN in one arm must not silently shift the comparison set).
    pair_ok = (np.isfinite(risk_a) & np.isfinite(risk_b)) if risk_b is not None else None
    ca_boot, cb_boot, d_boot = [], [], []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_group[g] for g in samp])
        ye, yt = y_event[idx], y_time[idx]
        if ye.sum() < 2:
            continue
        ca = cindex(ye, yt, risk_a[idx])
        if not np.isnan(ca):
            ca_boot.append(ca)
        if risk_b is not None:
            m = pair_ok[idx]
            if ye[m].sum() < 2:
                continue
            ca_p = cindex(ye[m], yt[m], risk_a[idx][m])
            cb_p = cindex(ye[m], yt[m], risk_b[idx][m])
            if not (np.isnan(ca_p) or np.isnan(cb_p)):
                cb_boot.append(cb_p)
                d_boot.append(ca_p - cb_p)
    res = {}
    res["c"] = cindex(y_event, y_time, risk_a)
    if ca_boot:
        res["c_ci"] = [float(np.percentile(ca_boot, 2.5)), float(np.percentile(ca_boot, 97.5))]
    if risk_b is not None and d_boot:
        d_boot = np.array(d_boot)
        pm = np.isfinite(risk_a) & np.isfinite(risk_b)
        res["delta_c"] = float(cindex(y_event[pm], y_time[pm], risk_a[pm])
                               - cindex(y_event[pm], y_time[pm], risk_b[pm]))
        res["delta_ci"] = [float(np.percentile(d_boot, 2.5)), float(np.percentile(d_boot, 97.5))]
        # one-sided bootstrap p that fusion does NOT beat comparator
        res["p_delta_le0"] = float(np.mean(d_boot <= 0))
    return res


def time_dependent_metrics(y_event, y_time, risk, horizons_days=(365, 1095)):
    """tAUC at horizons, computed on OOF risk. Uses the full cohort as the IPCW
    reference (approximate; reported as secondary). IBS is intentionally omitted:
    the Cox/RSF OOF output is a scalar risk score, not a full survival function,
    so a proper integrated Brier score is not defined on it here."""
    ok = ~np.isnan(risk)
    ye, yt, r = y_event[ok], y_time[ok], risk[ok]
    surv = Surv.from_arrays(ye, yt)
    out = {}
    try:
        tmax = np.percentile(yt[ye], 90)
        hz = [h for h in horizons_days if yt.min() < h < tmax]
        if hz:
            auc, mean_auc = cumulative_dynamic_auc(surv, surv, r, hz)
            out["tauc"] = {int(h): float(a) for h, a in zip(hz, auc)}
            out["tauc_mean"] = float(mean_auc)
    except Exception as e:
        out["tauc_err"] = str(e)
    return out


def site_recovery_probe(d, emb_cols, n_splits=5, seed=0):
    """Can the embedding predict clinical SITE? Multiclass grouped-CV macro-AUROC
    proxy via one-vs-rest on the top sites. High => device/site confound present."""
    if "site" not in d.columns:
        return {}
    top = d["site"].value_counts()
    top_sites = top[top >= 30].index.tolist()
    if len(top_sites) < 2:
        return {"note": "too few large sites"}
    sub = d[d["site"].isin(top_sites)].reset_index(drop=True)
    groups = sub["PtID"].to_numpy()
    y = sub["site"].astype(str).to_numpy()
    X = sub[emb_cols].to_numpy(dtype=float)
    aucs = []
    from sklearn.metrics import roc_auc_score
    for tr_mask, te_mask in grouped_folds(groups, n_splits, seed):
        sc = StandardScaler().fit(X[tr_mask])
        p = PCA(n_components=min(50, tr_mask.sum() - 1), random_state=seed).fit(sc.transform(X[tr_mask]))
        Xtr = p.transform(sc.transform(X[tr_mask]))
        Xte = p.transform(sc.transform(X[te_mask]))
        clf = LogisticRegression(max_iter=2000, C=0.5, multi_class="ovr")
        try:
            clf.fit(Xtr, y[tr_mask])
            proba = clf.predict_proba(Xte)
            classes = clf.classes_
            yte = y[te_mask]
            present = [c for c in classes if (yte == c).sum() > 0 and (yte != c).sum() > 0]
            for c in present:
                j = list(classes).index(c)
                aucs.append(roc_auc_score((yte == c).astype(int), proba[:, j]))
        except Exception:
            continue
    return {"site_recovery_macro_auroc": float(np.mean(aucs)) if aucs else None,
            "n_sites_probed": len(top_sites)}


def ecd_recovery_probe(d, emb_cols, ecd_col, n_splits=5, seed=0):
    """OOF R^2 predicting ECD from the embedding (grouped CV). High => the
    embedding largely recovers the ECD scalar already in the clinical model."""
    sub = d.dropna(subset=[ecd_col]).reset_index(drop=True)
    if len(sub) < 50:
        return {}
    groups = sub["PtID"].to_numpy()
    y = sub[ecd_col].to_numpy(dtype=float)
    X = sub[emb_cols].to_numpy(dtype=float)
    pred = np.full(len(sub), np.nan)
    for tr_mask, te_mask in grouped_folds(groups, n_splits, seed):
        sc = StandardScaler().fit(X[tr_mask])
        p = PCA(n_components=min(50, tr_mask.sum() - 1), random_state=seed).fit(sc.transform(X[tr_mask]))
        Xtr = p.transform(sc.transform(X[tr_mask]))
        Xte = p.transform(sc.transform(X[te_mask]))
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                   n_jobs=4, random_state=seed).fit(Xtr, y[tr_mask])
        pred[te_mask] = rf.predict(Xte)
    ok = ~np.isnan(pred)
    ss_res = np.sum((y[ok] - pred[ok]) ** 2)
    ss_tot = np.sum((y[ok] - y[ok].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"ecd_recovery_oof_r2": float(r2), "n": int(ok.sum())}


def run_cell(df, design, endpoint, emb_name, model, n_pca, n_splits, n_repeats,
             n_boot, seed0, smoke=False):
    d, clin, ecd_col, emb_cols = make_design(df, design, endpoint, emb_name)
    n_events = int(d["_event"].sum())
    clin_noecd = [c for c in clin if c != ecd_col]
    groups = d["PtID"].to_numpy()

    common = dict(endpoint=endpoint, model=model, n_splits=n_splits,
                  n_repeats=(1 if smoke else n_repeats), seed0=seed0)

    # --- OOF risk for each feature set (same folds/seeds -> paired) ---
    r_clin_noecd, ye, yt = oof_risk(d, clin_noecd, **common)
    r_clin_ecd, _, _ = oof_risk(d, clin, **common)
    r_img, _, _ = oof_risk(d, [], emb_cols=emb_cols, n_pca=n_pca, emb_mode="pca", **common)
    r_fusion, _, _ = oof_risk(d, clin, emb_cols=emb_cols, n_pca=n_pca, emb_mode="pca", **common)
    r_rand, _, _ = oof_risk(d, clin, emb_cols=emb_cols, n_pca=n_pca, emb_mode="random", **common)

    nb = 200 if smoke else n_boot
    res = {
        "design": design, "endpoint": endpoint, "embedding": emb_name,
        "model": model, "n_pca": n_pca, "n_eyes": int(len(d)),
        "n_patients": int(d["PtID"].nunique()), "n_events": n_events,
    }
    res["clinical_ecd"] = clustered_bootstrap_ci(groups, ye, yt, r_clin_ecd, n_boot=nb, seed=seed0)
    res["clinical_noecd"] = clustered_bootstrap_ci(groups, ye, yt, r_clin_noecd, n_boot=nb, seed=seed0)
    res["image_only"] = clustered_bootstrap_ci(groups, ye, yt, r_img, n_boot=nb, seed=seed0)
    # KEY comparisons (paired):
    res["fusion_vs_clinical_ecd"] = clustered_bootstrap_ci(
        groups, ye, yt, r_fusion, r_clin_ecd, n_boot=nb, seed=seed0)
    res["fusion_vs_clinical_noecd"] = clustered_bootstrap_ci(
        groups, ye, yt, r_fusion, r_clin_noecd, n_boot=nb, seed=seed0)
    res["fusion_vs_random_control"] = clustered_bootstrap_ci(
        groups, ye, yt, r_fusion, r_rand, n_boot=nb, seed=seed0)
    res["tdep_fusion"] = time_dependent_metrics(ye, yt, r_fusion)
    res["tdep_clinical_ecd"] = time_dependent_metrics(ye, yt, r_clin_ecd)

    # late-only sensitivity (drop failures <=90d) for the failure endpoint
    if endpoint == "failure":
        late = ~((ye) & (yt <= 90))
        res["fusion_vs_clinical_ecd_lateonly"] = clustered_bootstrap_ci(
            groups[late], ye[late], yt[late], r_fusion[late], r_clin_ecd[late],
            n_boot=nb, seed=seed0)

    return res, d, emb_cols, ecd_col


def run_primary(df, emb_name, n_pca, n_splits, n_repeats, n_boot, seed0,
                n_perm=150, model="coxnet", smoke=False):
    """Pre-registered CONFIRMATORY analysis (Design A / all-cause failure).

    Claim of incremental imaging value is made ONLY if, for the primary
    contrast [clinical+ECD+dx+site] + embedding vs [clinical+ECD+dx+site], the
    paired ΔC 95% CI excludes 0 under patient-grouped CV, survives the conditional
    permutation null (Holm p<0.05) and the leave-sites-out CV (where the refit-clean
    within-fold ΔC must be significantly positive), and holds within FECD.
    The embedding->site recovery AUROC is reported ALONGSIDE the numeric gate as a
    qualitative kill-shot: there is no defensible pre-registered AUROC cutoff, so it
    is not a mechanical gate term, but a numeric PASS accompanied by a high
    embedding->site AUROC must be read as a device/site fingerprint, not biology.
    Otherwise the honest verdict is negative/below-SOTA (imaging adds no detectable
    value over clinical+ECD; clinical ceiling ~0.71)."""
    nrep = 1 if smoke else n_repeats
    nb = 200 if smoke else n_boot
    nperm = 10 if smoke else n_perm
    out = {"embedding": emb_name, "model": model, "n_pca": n_pca}

    def one(d, clin, emb_cols, group_col):
        common = dict(endpoint="failure", model=model, n_splits=n_splits,
                      n_repeats=nrep, seed0=seed0, group_col=group_col)
        groups = d[group_col].astype(str).to_numpy()
        ev_all = d["_event"].to_numpy().astype(bool)
        tt_all = d["_time"].to_numpy().astype(float)
        # observed OOF: coxnet alpha TUNED by inner CV so the clinical baseline is
        # not sandbagged; collect per-fold records for within-fold scoring.
        r_clin, ye, yt, fclin = oof_risk(d, clin, tune=True, collect_folds=True, **common)
        r_fus, _, _, ffus = oof_risk(d, clin, emb_cols=emb_cols, n_pca=n_pca,
                                     emb_mode="pca", tune=True, collect_folds=True, **common)
        res = clustered_bootstrap_ci(groups, ye, yt, r_fus, r_clin, n_boot=nb, seed=seed0)
        res["c_clinical"] = cindex(ye, yt, r_clin)
        res["c_fusion"] = cindex(ye, yt, r_fus)
        res["ipcw_c_clinical"] = cindex_ipcw(ye, yt, r_clin)
        res["ipcw_c_fusion"] = cindex_ipcw(ye, yt, r_fus)
        res["n_events"] = int(ye.sum())
        res["n_eyes"] = int(len(d))
        # within-fold ΔC (average of per-fold C differences) -- avoids the
        # cross-fold pooling that can manufacture concordance from between-site
        # risk-level shifts; this is the trustworthy statistic for site-CV.
        dfolds = []
        for (idxc, rc), (idxf, rf) in zip(fclin, ffus):
            cc = cindex(ev_all[idxc], tt_all[idxc], rc)
            cf = cindex(ev_all[idxf], tt_all[idxf], rf)
            if not (np.isnan(cc) or np.isnan(cf)):
                dfolds.append(cf - cc)
        if dfolds:
            res["within_fold_delta_c_mean"] = float(np.mean(dfolds))
            res["within_fold_delta_c_sd"] = float(np.std(dfolds))
            res["within_fold_n"] = len(dfolds)
        # CONDITIONAL permutation null (patient-CV): break ONLY the image<->outcome
        # link (shuffle embedding rows), holding clinical<->outcome fixed. This is
        # the correct null for INCREMENTAL image value. obs+null share one
        # single-repeat untuned procedure so the test is self-consistent; the
        # reported ΔC/CI above keep the tuned multi-repeat estimate.
        if group_col == "PtID" and nperm > 0:
            pc = dict(common); pc["n_repeats"] = 1
            rc0, e0, t0 = oof_risk(d, clin, **pc)
            cclin0 = cindex(e0, t0, rc0)
            rf0, _, _ = oof_risk(d, clin, emb_cols=emb_cols, n_pca=n_pca,
                                 emb_mode="pca", **pc)
            obs = cindex(e0, t0, rf0) - cclin0
            res["delta_c_perm_obs"] = float(obs) if not np.isnan(obs) else None
            null = []
            for p in range(nperm):
                ps = seed0 + 7919 * (p + 1)
                rfp, ep, tp = oof_risk(d, clin, emb_cols=emb_cols, n_pca=n_pca,
                                       emb_mode="pca", emb_perm_seed=ps, **pc)
                null.append(cindex(ep, tp, rfp) - cclin0)
            null = np.array([x for x in null if not np.isnan(x)])
            if len(null) and not np.isnan(obs):
                res["perm_p"] = float((np.sum(null >= obs) + 1) / (len(null) + 1))
                res["perm_null_mean"] = float(np.mean(null))
                # one-sided a=0.05 quantile of the conditional null (NOT an
                # achieved-power / minimum-detectable-effect estimate)
                res["perm_null_crit95"] = float(np.percentile(null, 95))
        return res

    for within_fecd, sub in [(False, "full"), (True, "within_fecd")]:
        d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name,
                                                  within_fecd=within_fecd)
        # patient-CV: sites are SEEN in training, so site belongs in the clinical
        # baseline (surgeon/eye-bank proxy -> fair, non-sandbagged comparator).
        out[f"{sub}_patientCV"] = one(d, clin, emb_cols, "PtID")
        if not within_fecd:
            # leave-SITES-out: clinical site dummies cannot generalize to an unseen
            # site (all-zero in train); keeping them handicaps clinical exactly
            # where the embedding's site-fingerprint fires -> spurious "fusion win".
            # Drop site from BOTH arms so the comparison isolates cross-site-
            # generalizable embedding content. Trust within_fold_delta_c here.
            clin_nosite = [c for c in clin if not c.startswith("site_")]
            out[f"{sub}_siteCV"] = one(d, clin_nosite, emb_cols, "site")
            out[f"{sub}_siteCV_withsite"] = one(d, clin, emb_cols, "site")
    # progressive-failure landmark (>90d): excludes the day-1 primary-donor-failure
    # tie mass so the endpoint reflects long-term endothelial prognosis, not
    # donor/surgical QC. Underpowered -> reported with that caveat.
    d90, clin90, _, emb90 = make_design(df, "A", "failure", emb_name, late_landmark=90)
    out["late90_patientCV"] = one(d90, clin90, emb90, "PtID")
    return out


def _ci_excludes_zero_positive(ci):
    return ci is not None and len(ci) == 2 and ci[0] > 0


def compute_decision(primary, primary_emb, probes, alpha=0.05):
    """Enforce the pre-registered gate IN CODE (not just prose). Emit PASS/FAIL +
    the specific criteria, with Holm adjustment of perm_p across the 3 embeddings."""
    embs = [e for e in primary if "error" not in primary[e]]
    # Holm across embeddings on the patient-CV conditional-null perm_p. A missing
    # perm_p (fold/PCA failure, nperm=0) is treated as p=1.0 so the correction
    # denominator stays at the pre-registered number of embeddings rather than
    # shrinking to the count that happened to yield a p -- the stricter, honest
    # multiplicity (a shrunk m would make the primary easier to pass).
    pvals = {}
    for e in embs:
        p = primary[e].get("full_patientCV", {}).get("perm_p")
        pvals[e] = 1.0 if p is None else p
    holm = {}
    if pvals:
        order = sorted(pvals, key=lambda e: pvals[e])
        m = len(order)
        running = 0.0
        for i, e in enumerate(order):
            adj = min(1.0, pvals[e] * (m - i))
            running = max(running, adj)  # enforce monotonicity
            holm[e] = running
    pe = primary.get(primary_emb, {})
    pcv = pe.get("full_patientCV", {})
    scv = pe.get("full_siteCV", {})
    wfe = pe.get("within_fecd_patientCV", {})
    site_rec = None
    for k, v in (probes or {}).items():
        if primary_emb in k and isinstance(v, dict) and v.get("site_recovery_macro_auroc") is not None:
            site_rec = v["site_recovery_macro_auroc"]

    def _wf_sig_positive(block):
        """The leave-site-out ΔC must be significantly positive on the refit-CLEAN
        within-fold statistic (per-fold ΔC, no cross-fold risk-scale pooling), not
        merely positive in sign. Gate on mean - 1.96*SE(folds) > 0. The pooled
        cross-fold CI is NOT trusted for siteCV (it can manufacture concordance from
        between-site risk-level shifts -- exactly a device confound's signature)."""
        m = block.get("within_fold_delta_c_mean")
        sd = block.get("within_fold_delta_c_sd")
        n = block.get("within_fold_n")
        if m is None or sd is None or not n or n < 2:
            return False
        se = sd / (n ** 0.5)
        return (m - 1.96 * se) > 0

    crit = {
        "primary_embedding": primary_emb,
        "patientCV_delta_c": pcv.get("delta_c"),
        "patientCV_CI_excludes_0": _ci_excludes_zero_positive(pcv.get("delta_ci")),
        "patientCV_perm_p_holm": holm.get(primary_emb),
        "patientCV_perm_p_holm_lt_alpha": (holm.get(primary_emb) is not None and holm[primary_emb] < alpha),
        "siteCV_within_fold_delta_c_mean": scv.get("within_fold_delta_c_mean"),
        "siteCV_CI_excludes_0": _ci_excludes_zero_positive(scv.get("delta_ci")),
        "siteCV_within_fold_positive": (scv.get("within_fold_delta_c_mean") is not None
                                        and scv.get("within_fold_delta_c_mean", 0) > 0),
        "siteCV_within_fold_sig_positive": _wf_sig_positive(scv),
        "within_fecd_CI_excludes_0": _ci_excludes_zero_positive(wfe.get("delta_ci")),
        "embedding_to_site_AUROC": site_rec,
    }
    # Gate the leave-site-out leg on the refit-clean within-fold SIGNIFICANCE (not the
    # distrusted pooled CI and not a bare sign): the binding siteCV criterion is
    # siteCV_within_fold_sig_positive. The pooled CI is kept as an additional AND so
    # the gate can only get HARDER, never easier.
    passed = bool(
        crit["patientCV_CI_excludes_0"]
        and crit["patientCV_perm_p_holm_lt_alpha"]
        and crit["siteCV_CI_excludes_0"]
        and crit["siteCV_within_fold_sig_positive"]
        and crit["within_fecd_CI_excludes_0"]
    )
    verdict = ("incremental-imaging-value-SUPPORTED" if passed
               else "NEGATIVE / below-SOTA (imaging adds no detectable value over clinical+ECD)")
    if passed and site_rec is not None:
        # Surface the confound number next to any PASS so it cannot be read as clean
        # biology without confronting the device/site signal (chance = 0.5).
        verdict += (" -- READ WITH CAUTION: embedding->site AUROC=%.3f (chance 0.5); "
                    "interpret any numeric PASS against this device/site signal." % site_rec)
    return {"passed": passed, "verdict": verdict, "criteria": crit,
            "holm_perm_p": holm, "alpha": alpha,
            "device_confound_auroc_observed": site_rec,
            "note": ("A site-CV win with a high embedding->site AUROC must be read as a "
                     "device/site-fingerprint confound, not biology. embedding->site AUROC "
                     "is reported alongside the gate but is NOT a mechanical gate term -- no "
                     "defensible pre-registered cutoff exists, so it is a reader alert only.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1-fold quick smoke")
    ap.add_argument("--designs", default="A,B")
    ap.add_argument("--endpoints", default="failure,rejection")
    ap.add_argument("--embeddings", default="Virchow2,Contrastive,Virchow2AdvInv")
    ap.add_argument("--models", default="coxnet,rsf")
    ap.add_argument("--n_pca", type=int, default=8)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--primary_emb", default="Virchow2AdvInv",
                    help="pre-specified PRIMARY embedding for the confirmatory claim "
                         "(device-cohort-invariant by design -> fairest biology test)")
    ap.add_argument("--primary_only", action="store_true",
                    help="run only the pre-registered confirmatory Design A analysis")
    ap.add_argument("--out", default=str(OUT / "fusion_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    df = load_survival()
    designs = args.designs.split(",")
    endpoints = args.endpoints.split(",")
    embeddings = args.embeddings.split(",")
    models = args.models.split(",")

    # ---- PRE-REGISTERED CONFIRMATORY primary analysis (Design A / failure) ----
    primary = {}
    for emb_name in embeddings:
        try:
            primary[emb_name] = run_primary(
                df, emb_name, args.n_pca, args.n_splits, args.n_repeats,
                args.n_boot, args.seed, n_perm=args.n_perm, smoke=args.smoke)
            p = primary[emb_name]["full_patientCV"]
            ps = primary[emb_name].get("full_siteCV", {})
            print(f"[PRIMARY {emb_name}] patientCV C_clin={p['c_clinical']:.3f} "
                  f"C_fus={p['c_fusion']:.3f} dC={p.get('delta_c', float('nan')):+.3f} "
                  f"dCI={p.get('delta_ci')} perm_p={p.get('perm_p')} || "
                  f"siteCV dC={ps.get('delta_c', float('nan')):+.3f} dCI={ps.get('delta_ci')}",
                  flush=True)
        except Exception as e:
            import traceback
            print(f"[PRIMARY {emb_name}] ERROR {e}", flush=True)
            traceback.print_exc()
            primary[emb_name] = {"error": str(e)}

    # Design-A confound probes (needed for the decision gate)
    probes = {}
    for emb_name in embeddings:
        try:
            d, clin, ecd_col, emb_cols = make_design(df, "A", "failure", emb_name)
            probes[f"A/{emb_name}"] = {
                **site_recovery_probe(d, emb_cols, seed=args.seed),
                **ecd_recovery_probe(d, emb_cols, ecd_col, seed=args.seed),
            }
            print(f"[probe A/{emb_name}] {probes[f'A/{emb_name}']}", flush=True)
        except Exception as e:
            probes[f"A/{emb_name}"] = {"error": str(e)}

    decision = compute_decision(primary, args.primary_emb, probes)
    print(f"\n[DECISION] passed={decision['passed']} -> {decision['verdict']}", flush=True)
    print(f"[DECISION] criteria={json.dumps(decision['criteria'])}", flush=True)
    print(f"[FOLD_FAILURES] {_FOLD_FAIL}", flush=True)

    all_res = []
    if args.primary_only:
        payload = {"meta": {"smoke": args.smoke, "primary_only": True,
                            "elapsed_sec": round(time.time() - t0, 1), "seed": args.seed,
                            "n_pca": args.n_pca, "n_perm": (10 if args.smoke else args.n_perm),
                            "primary_emb": args.primary_emb, "fold_failures": dict(_FOLD_FAIL),
                            "limitations": LIMITATIONS},
                   "primary_confirmatory": primary, "confound_probes": probes,
                   "decision": decision}
        pathlib.Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"\nWROTE {args.out}  ({payload['meta']['elapsed_sec']}s)", flush=True)
        return
    for design in designs:
        for endpoint in endpoints:
            for emb_name in embeddings:
                for model in models:
                    tag = f"{design}/{endpoint}/{emb_name}/{model}"
                    try:
                        res, d, emb_cols, ecd_col = run_cell(
                            df, design, endpoint, emb_name, model, args.n_pca,
                            args.n_splits, args.n_repeats, args.n_boot, args.seed,
                            smoke=args.smoke)
                        all_res.append(res)
                        ce = res["clinical_ecd"].get("c")
                        fu = res["fusion_vs_clinical_ecd"].get("c")
                        dc = res["fusion_vs_clinical_ecd"].get("delta_c")
                        pv = res["fusion_vs_clinical_ecd"].get("p_delta_le0")
                        print(f"[{tag}] n_ev={res['n_events']} "
                              f"C_clin+ecd={ce:.3f} C_fusion={fu:.3f} "
                              f"dC={dc:+.3f} p(dC<=0)={pv:.3f}", flush=True)
                    except Exception as e:
                        import traceback
                        print(f"[{tag}] ERROR: {e}", flush=True)
                        traceback.print_exc()
                        all_res.append({"design": design, "endpoint": endpoint,
                                        "embedding": emb_name, "model": model,
                                        "error": str(e)})
        # confound probes once per design (embedding-level, model-agnostic)
        for emb_name in embeddings:
            try:
                d, clin, ecd_col, emb_cols = make_design(df, design, "failure", emb_name)
                probes[f"{design}/{emb_name}"] = {
                    **site_recovery_probe(d, emb_cols, seed=args.seed),
                    **ecd_recovery_probe(d, emb_cols, ecd_col, seed=args.seed),
                }
                print(f"[probe {design}/{emb_name}] {probes[f'{design}/{emb_name}']}", flush=True)
            except Exception as e:
                probes[f"{design}/{emb_name}"] = {"error": str(e)}

    payload = {
        "meta": {
            "smoke": args.smoke, "n_pca": args.n_pca, "n_splits": args.n_splits,
            "n_repeats": (1 if args.smoke else args.n_repeats),
            "n_boot": (200 if args.smoke else args.n_boot),
            "seed": args.seed, "elapsed_sec": round(time.time() - t0, 1),
            "designs": designs, "endpoints": endpoints, "embeddings": embeddings,
            "models": models, "limitations": LIMITATIONS,
        },
        "primary_confirmatory": primary,
        "cells": all_res,
        "confound_probes": probes,
    }
    outp = pathlib.Path(args.out)
    outp.write_text(json.dumps(payload, indent=2))
    print(f"\nWROTE {outp}  ({payload['meta']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
