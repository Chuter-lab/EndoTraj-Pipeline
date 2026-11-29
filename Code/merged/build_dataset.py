"""Assemble the eye-level graft-failure survival analysis table for CPTS-Fusion-Survival.

Builds a leakage-safe time-to-graft-failure dataset from the raw Cornea Preservation
Time Study (CPTS, NCT01537393) public-release tables, joined to per-visit specular
foundation-model embeddings.

Endpoints
  - Primary: time to graft failure (regraft or failure criteria met), from surgery.
  - Secondary: time to first graft rejection episode.

Two pre-specified leakage-safe image designs are supported downstream:
  - Design A (baseline / donor pre-op): donor eye-bank ("EB") specular embedding,
    all covariates known at/before surgery. Follow-up starts at t=0 (surgery).
  - Design B (6-month landmark): among grafts surviving >=6 months, the 6-month
    ("M6") recipient specular embedding + 6-month reading-center endothelial cell
    density, follow-up re-started at the 6-month landmark.

Outputs a single tidy eye-level parquet with clinical covariates + outcome, and
keeps the FM embeddings in their per-visit parquets (joined at modeling time).
"""
import argparse
import json
import os
import pathlib
import sys
import numpy as np
import pandas as pd

# Filesystem roots are configurable so a fresh clone needs no editing and holds
# no machine-specific path. Point CPTS_RAW_DIR at a local copy of the CPTS
# public-release tables (pipe-delimited .txt files); the assembled eye-level
# analysis table is written under CPTS_INPUT_DIR. Both default to gitignored
# repository-relative folders.
_REPO = pathlib.Path(__file__).resolve().parents[2]
RAW = pathlib.Path(os.environ.get("CPTS_RAW_DIR", os.environ.get("CPTS_TABLES", str(_REPO / "Input" / "cpts_tables"))))
OUT = pathlib.Path(os.environ.get("CPTS_INPUT_DIR", os.environ.get("CPTSF_IN", str(_REPO / "Input"))))
OUT.mkdir(parents=True, exist_ok=True)


def rd(name):
    """Read a pipe-delimited CPTS release table."""
    return pd.read_csv(RAW / f"{name}.txt", sep="|", dtype=str, keep_default_na=True,
                       na_values=["", "NA", "NULL", "."], encoding="latin-1")


def num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
# CPTS uses TWO codings for binary items and they are NOT interchangeable.
#
#   radio items      "Was X done?"            -> literal "Yes" / "No"
#   checkbox items   "check all that apply"   -> "1" when checked, MISSING when not
#
# A `.eq("yes")` test applied to a checkbox column is False for every row, which
# produces an identically-zero covariate that carries no information and that no
# model can use. It fails silently: nothing raises, the column is present, and the
# summary reports a plausible-looking 0. 192 columns in this release use the
# checkbox coding (the build records the full census under `decode_audit`), so the
# two decodes are routed through named helpers rather than written inline.
# --------------------------------------------------------------------------- #
CHECKBOX_TRUE = ("1", "1.0", "yes", "y", "true", "t")


def checked(col):
    """Decode a CPTS check-all-that-apply item. Unchecked is MISSING, not "No"."""
    return col.astype(str).str.strip().str.lower().isin(CHECKBOX_TRUE)


def yes_no(col):
    """Decode a CPTS radio Yes/No item to 1.0/0.0. Anything else stays missing."""
    s = col.astype(str).str.strip().str.lower()
    return pd.Series(np.where(s.eq("yes"), 1.0, np.where(s.eq("no"), 0.0, np.nan)),
                     index=col.index, dtype=float)


def checkbox_census(raw_dir):
    """Census every column in the release whose observed vocabulary is exactly {"1"}.

    Recorded in dataset_summary.json so the extent of the checkbox coding is a
    measured fact in the artifact rather than a claim in a comment. Any future
    covariate built from one of these columns must use `checked`, not a Yes-test.
    """
    census = {}
    for path in sorted(pathlib.Path(raw_dir).glob("*.txt")):
        t = pd.read_csv(path, sep="|", dtype=str, keep_default_na=True,
                        na_values=["", "NA", "NULL", "."], encoding="latin-1")
        hits = []
        for c in t.columns:
            vals = set(t[c].dropna().astype(str).str.strip().unique())
            if vals == {"1"}:
                hits.append(c)
        if hits:
            census[path.stem] = hits
    return census


def build():
    # ---- roster / eye universe -------------------------------------------------
    roster_eye = rd("CPTSPtRosterEye")          # PtID, Eye, TrtGroup, SubTrtGroup, SurgDaysFromPreservation
    pt_roster = rd("PtRoster")                   # PtID, AgeAsOfEnrollDt
    surgery = rd("CPTSSurgery")                  # PtID, FormEye, DonorDiam, OperComplic*, SurgeryDaysFromEnroll
    donor = rd("EBDonor")                        # PtID, FormEye, donor endo density, HxDiab, birth/death days
    baseline = rd("CPTSBaselineEyeEligOcuExam")  # PtID, FormEye, Diagnosis, FECDGrade, LensStatus, HxDiab, IOP
    gfail = rd("CPTSGraftFailure")               # PtID, FormEye, FailureCritMet, GraftFailDaysFromSurg
    finstat = rd("CPTSEyeFinalStatus")           # PtID, FormEye, EyeFinStatDaysFromSurg, EyeFinStatReas
    fup = rd("CPTSFollowUp")                     # PtID, FormEye, VisitDaysFromSurg, GraftReject, GraftFailCritMet
    postop = rd("CPTSPostOperative")             # PtID, FormEye, VisitDaysFromSurg, GraftReject, GraftFailCritMet
    rcimg = rd("RCImageSet")                     # PtID, Eye, ImgVisit, CalcFinalQuality, CalcFinalCD

    # Census of the checkbox coding across the WHOLE release, recorded in the summary.
    checkbox_columns = checkbox_census(RAW)

    # canonical eye key: PtID (str), Eye in {OD, OS}
    def eyekey(df, eyecol):
        df = df.copy()
        df["PtID"] = df["PtID"].astype(str)
        df["Eye"] = df[eyecol].astype(str).str.strip().str.upper()
        return df

    roster_eye = eyekey(roster_eye, "Eye")
    surgery = eyekey(surgery, "FormEye")
    donor = eyekey(donor, "FormEye")
    baseline = eyekey(baseline, "FormEye")
    gfail = eyekey(gfail, "FormEye")
    finstat = eyekey(finstat, "FormEye")
    fup = eyekey(fup, "FormEye")
    postop = eyekey(postop, "FormEye")
    rcimg = eyekey(rcimg, "Eye")
    pt_roster = pt_roster.copy(); pt_roster["PtID"] = pt_roster["PtID"].astype(str)

    # universe = eyes that had surgery (one graft per operated eye)
    eyes = surgery[["PtID", "Eye"]].drop_duplicates().reset_index(drop=True)

    # ---- OUTCOME: time to graft failure ---------------------------------------
    # Failure day: prefer explicit graft-failure form; fall back to regraft final status.
    gf = gfail.copy()
    gf["fail_day"] = num(gf["GraftFailDaysFromSurg"])
    # some failures record only the repeat-graft day
    if "RepGraftDaysFromSurg" in gf.columns:
        gf["fail_day"] = gf["fail_day"].fillna(num(gf["RepGraftDaysFromSurg"]))
    gf = gf.dropna(subset=["fail_day"]).sort_values("fail_day").drop_duplicates(["PtID", "Eye"])
    gf_map = gf.set_index(["PtID", "Eye"])["fail_day"]

    # regraft from final status (EyeFinStatReas contains "Regraft")
    fs = finstat.copy()
    fs["fin_day"] = num(fs["EyeFinStatDaysFromSurg"])
    fs["is_regraft"] = fs["EyeFinStatReas"].astype(str).str.contains("regraft", case=False, na=False)
    regraft = fs[fs["is_regraft"]].dropna(subset=["fin_day"]).sort_values("fin_day").drop_duplicates(["PtID", "Eye"])
    regraft_map = regraft.set_index(["PtID", "Eye"])["fin_day"]

    # ---- CENSORING: last day the eye was actually SEEN -------------------------
    # Censoring time must be the last OBSERVED VISIT. The earlier build also folded
    # in CPTSEyeFinalStatus.EyeFinStatDaysFromSurg, which is the day the administrative
    # exit form was completed, not a day the eye was examined. For the eyes that left
    # at the 36-month visit without consenting to the extension that form date sits
    # long after the last real examination, so exposure was credited for time in which
    # no failure could have been observed. Both totals are recorded in the summary so
    # the size of the correction stays visible.
    def maxday(df, col):
        d = df.copy(); d["d"] = num(d[col])
        return d.dropna(subset=["d"]).groupby(["PtID", "Eye"])["d"].max()
    last_visit = pd.concat([
        maxday(fup, "VisitDaysFromSurg"),
        maxday(postop, "VisitDaysFromSurg"),
    ]).groupby(level=[0, 1]).max()
    # retained ONLY to quantify the change, never used to censor
    last_visit_or_admin = pd.concat([
        last_visit, maxday(fs, "fin_day"),
    ]).groupby(level=[0, 1]).max()

    # ---- SECONDARY: first graft rejection episode -----------------------------
    # GraftReject's vocabulary in this release is exactly {"No", "Definite",
    # "Possible/Probable"}. The earlier test listed "probable" and "possible" as
    # separate tokens; neither string ever occurs, because the release codes the
    # equivocal grade as the single compound token "Possible/Probable". That test
    # therefore selected DEFINITE episodes only, whatever it looked like it did, and
    # the 53 episodes previously reported were an accident of a decode that never
    # matched, not an endpoint definition anyone chose.
    #
    # The endpoint is the one the original token list was reaching for: any recorded
    # rejection episode, definite or equivocal (88 eyes). Definite-only is retained
    # under its own name as a declared sensitivity so the previously reported number
    # stays computable and visible rather than being quietly replaced.
    REJ_DEFINITE = ("definite",)
    REJ_ANY = ("definite", "possible/probable")

    def reject_days(df, levels):
        d = df.copy()
        d["rej"] = d["GraftReject"].astype(str).str.strip().str.lower().isin(levels)
        d["d"] = num(d["VisitDaysFromSurg"])
        return d[d["rej"]].dropna(subset=["d"])[["PtID", "Eye", "d"]]

    def first_reject(levels):
        r = pd.concat([reject_days(fup, levels), reject_days(postop, levels)])
        return r.sort_values("d").drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])["d"]
    first_rej = first_reject(REJ_ANY)              # the endpoint
    first_rej_definite = first_reject(REJ_DEFINITE)  # declared sensitivity

    rej_vocab = sorted(set(
        pd.concat([fup["GraftReject"], postop["GraftReject"]])
        .dropna().astype(str).str.strip().str.lower().unique()))

    # ---- assemble outcome per eye ---------------------------------------------
    recs = []
    for _, r in eyes.iterrows():
        k = (r["PtID"], r["Eye"])
        fail_day = gf_map.get(k, np.nan)
        if np.isnan(fail_day):
            fail_day = regraft_map.get(k, np.nan)
        lf = last_visit.get(k, np.nan)
        lf_admin = last_visit_or_admin.get(k, np.nan)
        if not np.isnan(fail_day):
            event, t = 1, float(fail_day)
        elif not np.isnan(lf):
            event, t = 0, float(lf)
        else:
            event, t = 0, np.nan
        # the same eye censored the old way, carried only so the correction is auditable
        t_admin = float(fail_day) if not np.isnan(fail_day) else (
            float(lf_admin) if not np.isnan(lf_admin) else np.nan)

        def _secondary(first_map):
            rd_ = first_map.get(k, np.nan)
            if not np.isnan(rd_):
                return 1, float(rd_)
            if not np.isnan(lf):
                return 0, float(lf)
            return 0, np.nan
        rej_event, rej_t = _secondary(first_rej)
        rej_def_event, rej_def_t = _secondary(first_rej_definite)
        recs.append(dict(PtID=k[0], Eye=k[1], event=event, time_days=t,
                         last_visit_day=(np.nan if np.isnan(lf) else float(lf)),
                         time_days_admin_censoring=t_admin,
                         rej_event=rej_event, rej_time_days=rej_t,
                         rej_definite_event=rej_def_event,
                         rej_definite_time_days=rej_def_t))
    df = pd.DataFrame(recs)
    # guard: non-positive / missing times cannot enter survival models
    df.loc[df["time_days"].le(0), "time_days"] = np.nan

    # Named guard for the censoring change: dropping the administrative form date can
    # only be safe if every censored eye actually has a visit to be censored at.
    orphan = df.loc[df["event"].eq(0) & df["last_visit_day"].isna(), ["PtID", "Eye"]]
    if len(orphan):
        raise RuntimeError(
            "visit-based censoring left %d censored eyes with no observed visit day at all "
            "(first: %s); the failing condition is that CPTSFollowUp and CPTSPostOperative "
            "hold no VisitDaysFromSurg row for these eyes, so switching off the "
            "CPTSEyeFinalStatus form date would drop them from the risk set instead of "
            "shortening them" % (len(orphan), orphan.head(3).to_dict("records")))

    # ---- COVARIATES ------------------------------------------------------------
    # donor
    d = donor.drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])
    donor_age = (num(d["DeathDaysFromEnroll"]) - num(d["BirthDaysFromEnroll"])) / 365.25
    df = df.merge(donor_age.rename("donor_age").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(num(d["EndoCellDensity"]).rename("donor_ecd").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(d["HxDiab"].map({"Yes": 1, "No": 0}).rename("donor_diab").reset_index(), on=["PtID", "Eye"], how="left")

    # preservation group / continuous preservation time
    re = roster_eye.drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])
    presv_group = re["TrtGroup"].astype(str).str.contains("8-14", na=False).astype(float)  # 1 = 8-14d, 0 = <=7d
    df = df.merge(presv_group.rename("presv_8to14").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(num(re["SurgDaysFromPreservation"]).rename("presv_days").reset_index(), on=["PtID", "Eye"], how="left")

    # surgery
    sg = surgery.drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])
    df = df.merge(num(sg["DonorDiam"]).rename("donor_diam").reset_index(), on=["PtID", "Eye"], how="left")

    # Intraoperative complication: the ten OperComplic* items are CHECKBOXES, coded
    # "1"/missing. Testing them for "yes" made this covariate identically zero for
    # every eye, so the models never saw the variable that the CPTS complications
    # paper itself ranks third among its predictors of graft failure.
    opcols = [c for c in sg.columns if c.startswith("OperComplic")]
    op_any = sg[opcols].apply(checked).any(axis=1).astype(float)
    if op_any.sum() == 0:
        raise RuntimeError(
            "op_complication decoded to 0 for all %d eyes across %d OperComplic* columns. "
            "The failing condition is that no OperComplic* cell matched the checkbox-true "
            "vocabulary %r, which makes the intraoperative-complication covariate constant "
            "and unusable. Observed vocabulary across those columns: %r"
            % (len(sg), len(opcols), list(CHECKBOX_TRUE),
               sorted({v for c in opcols
                       for v in sg[c].dropna().astype(str).str.strip().unique()})))
    df = df.merge(op_any.rename("op_complication").reset_index(), on=["PtID", "Eye"], how="left")

    # recipient baseline
    bl = baseline.drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])
    dx = bl["Diagnosis"].astype(str).str.strip()
    # exact-label match: "FECD" vs "PBK (without FECD)" / "ABK (without FECD)".
    # NB: substring "FECD" appears inside the PBK/ABK labels, so match the whole token.
    is_fecd = dx.str.upper().eq("FECD")
    is_pace = dx.str.contains(r"^(PBK|ABK)", case=False, na=False)  # pseudophakic/aphakic corneal edema
    df = df.merge(is_fecd.astype(float).rename("dx_fecd").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(is_pace.astype(float).rename("dx_pace").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(num(bl["FECDGrade"]).rename("fecd_grade").reset_index(), on=["PtID", "Eye"], how="left")
    # exact token, not substring: "Aphakic" CONTAINS "phakic", so a case-insensitive
    # contains() counted the aphakic eyes as phakic. Vocabulary here is Phakic /
    # Aphakic / "PC IOL, {capsule supported, sulcus supported, sutured}".
    lens = bl["LensStatus"].astype(str).str.strip().str.lower()
    df = df.merge(lens.eq("phakic").astype(float).rename("lens_phakic").reset_index(),
                  on=["PtID", "Eye"], how="left")
    df = df.merge(bl["HxDiab"].map({"Yes": 1, "No": 0}).rename("recip_diab").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(num(bl["IOP"]).rename("recip_iop").reset_index(), on=["PtID", "Eye"], how="left")

    # recipient age
    df = df.merge(num(pt_roster.drop_duplicates("PtID").set_index("PtID")["AgeAsOfEnrollDt"]).rename("recip_age").reset_index(),
                  on="PtID", how="left")

    # reading-center per-visit endothelial cell density (CalcFinalCD) from RCImageSet.
    # ImgVisit codes: "Pre-Operative" (donor), "6 Month Follow-Up" (graft), etc.
    rc = rcimg.copy()
    rc["ImgVisit"] = rc["ImgVisit"].astype(str).str.strip()
    rc["cd"] = num(rc["CalcFinalCD"])
    rc = rc[rc["CalcFinalQuality"].astype(str).str.strip().eq("Analyzable")]
    def rc_cd(label):
        s = rc[rc["ImgVisit"] == label].dropna(subset=["cd"]).sort_values("cd")
        return s.drop_duplicates(["PtID", "Eye"]).set_index(["PtID", "Eye"])["cd"]
    df = df.merge(rc_cd("Pre-Operative").rename("rc_donor_cd").reset_index(), on=["PtID", "Eye"], how="left")
    df = df.merge(rc_cd("6 Month Follow-Up").rename("rc_m6_cd").reset_index(), on=["PtID", "Eye"], how="left")

    # site (for leave-site-out validation and site-confounding checks)
    df = df.merge(pt_roster.drop_duplicates("PtID").set_index("PtID")["SiteID"].rename("site").reset_index(),
                  on="PtID", how="left")

    # Operator and tissue-source identity. Carried as plain identity columns, NOT added
    # to the modelling covariate list: they exist so that an external reconstruction
    # that names surgeon and eye bank as its own top predictors can be attempted on
    # this release instead of being declared impossible.
    for src, dst in (("SurgeonID", "surgeon_id"), ("TissReqEBID", "eyebank_id")):
        if src in re.columns:
            df = df.merge(re[src].astype("string").rename(dst).reset_index(),
                          on=["PtID", "Eye"], how="left")

    # ---- competing risk: recipient death is NOT ascertainable in this release ----
    # The previous build searched CPTSEyeFinalStatus.EyeFinStatReas for "death|died|
    # deceased". That column carries exactly four levels and none of them is a death or
    # vital-status level, so the branch could never fire: `death_day` was 100% missing,
    # `cr_status` could never take the value 2, and the `n_deaths: 0` written into
    # dataset_summary.json was an artifact of unreachable code rather than a count of
    # anything. No other released table holds recipient vital status; EBDonor's Death*
    # fields are the DONOR's death and are already consumed above for donor age.
    # The branch is removed and the absence is stated, so nothing silently reports zero.
    finstat_levels = sorted(
        finstat["EyeFinStatReas"].dropna().astype(str).str.strip().unique().tolist())
    death_ascertainment = {
        "recipient_death_ascertainable": False,
        "n_deaths": None,
        "basis": ("CPTSEyeFinalStatus.EyeFinStatReas is the only eye-level exit-reason field "
                  "in the release and its complete level set is listed below; none of the "
                  "levels encodes death or vital status. A column-name and value-level scan "
                  "for death / died / deceased / mortality / vital / expired / alive across "
                  "every released table returns hits only in EBDonor (DeathCause, "
                  "DeathDaysFromEnroll, DeathTimeHr, DeathTimeMin, DeathTimeDeterm), which "
                  "describe the cornea DONOR, not the recipient."),
        "eyefinstatreas_levels": finstat_levels,
        "consequence": ("Recipient death is absorbed into administrative censoring by "
                        "necessity, not by design choice, and a death-as-competing-risk "
                        "sensitivity analysis CANNOT be run on this release at all. Any "
                        "statement that deaths were folded into independent censoring should "
                        "instead say that vital status was never observed."),
        "removed_columns": ["death_day", "cr_status"],
    }

    # ---- summaries -------------------------------------------------------------
    ev = df["event"].eq(1)
    op1 = df["op_complication"].eq(1)
    fu_visit = float(df["time_days"].sum()) / 365.25
    fu_admin = float(df["time_days_admin_censoring"].sum()) / 365.25
    shrunk = (df["time_days_admin_censoring"] - df["time_days"]).fillna(0.0)

    summ = dict(
        n_eyes=int(len(df)),
        n_patients=int(df["PtID"].nunique()),
        n_with_time=int(df["time_days"].notna().sum()),
        n_events=int(df.loc[df["time_days"].notna(), "event"].sum()),
        n_rej_events=int(df.loc[df["rej_time_days"].notna(), "rej_event"].sum()),
        n_pace=int(df["dx_pace"].sum()),
        n_fecd=int(df["dx_fecd"].sum()),
        median_fu_days=float(df.loc[df["event"] == 0, "time_days"].median()),
        n_sites=int(df["site"].nunique()),
        covariate_missing={c: int(df[c].isna().sum()) for c in
                           ["donor_age", "donor_ecd", "donor_diab", "presv_8to14", "presv_days",
                            "donor_diam", "op_complication", "dx_fecd", "dx_pace", "fecd_grade", "lens_phakic",
                            "recip_diab", "recip_iop", "recip_age", "rc_donor_cd", "rc_m6_cd", "site"]},
        # ---- decode / censoring / ascertainment corrections ---------------------
        # Nothing above is rewritten. Everything below is added beside it.
        defect_fixes_applied=[
            "op_complication: OperComplic* checkbox items decoded as 1/missing instead of "
            "being tested for the string 'yes'; the covariate was identically 0 before",
            "recipient-death competing-risk branch removed as unreachable; the release "
            "cannot ascertain recipient vital status (see death_ascertainment)",
            "censoring switched from max(visit day, administrative final-status form date) "
            "to last observed visit day (see followup_totals)",
            "lens_phakic matched on the exact token 'Phakic' instead of a substring that "
            "also matched 'Aphakic'",
            "rejection endpoint switched to any recorded episode (Definite or "
            "Possible/Probable, 88 eyes); the previously reported 53 was a decode defect, "
            "not a definition, and is retained as rej_definite_event (see rejection_decode)",
        ],
        op_complication_audit={
            "n_eyes_with_complication": int(op1.sum()),
            "n_events_with_complication": int((op1 & ev).sum()),
            "n_events_without_complication": int((~op1 & ev).sum()),
            "failure_rate_with_complication": (float((op1 & ev).sum()) / int(op1.sum())
                                               if int(op1.sum()) else None),
            "failure_rate_without_complication": (float((~op1 & ev).sum()) / int((~op1).sum())
                                                  if int((~op1).sum()) else None),
            "n_opercomplic_columns": len(opcols),
            "prior_build_value": ("identically 0 for every eye; the covariate was present in "
                                  "the clinical baseline and carried no information"),
        },
        followup_totals={
            "total_eye_years_visit_censoring": round(fu_visit, 1),
            "total_eye_years_admin_censoring_prior_build": round(fu_admin, 1),
            "difference_eye_years": round(fu_admin - fu_visit, 1),
            "n_eyes_shortened": int((shrunk > 0).sum()),
            "median_days_removed_per_shortened_eye": (float(shrunk[shrunk > 0].median())
                                                      if (shrunk > 0).any() else None),
            "mean_days_removed_per_shortened_eye": (float(shrunk[shrunk > 0].mean())
                                                    if (shrunk > 0).any() else None),
            "note": ("The prior total credited exposure between an eye's last examination and "
                     "the day its administrative exit form was completed, during which no "
                     "failure could have been observed. Event count is unchanged: only "
                     "censored eyes move."),
        },
        rejection_decode={
            "graftreject_vocabulary": rej_vocab,
            "endpoint": "rej_event: any recorded rejection episode (Definite or Possible/Probable)",
            "n_rej_events_endpoint_any": int(
                df.loc[df["rej_time_days"].notna(), "rej_event"].sum()),
            "sensitivity": "rej_definite_event: Definite only",
            "n_rej_events_definite_only": int(
                df.loc[df["rej_definite_time_days"].notna(), "rej_definite_event"].sum()),
            "previously_reported": 53,
            "note": ("The previously reported 53 rejection episodes were a DECODE DEFECT, not "
                     "an endpoint definition. The old token list ('yes', '1', 'definite', "
                     "'probable', 'possible') never matched the release's compound token "
                     "'Possible/Probable', so it selected Definite episodes only even though "
                     "it was written to include the equivocal grade. The endpoint is now the "
                     "intended any-rejection definition (88 eyes); definite-only (53) is "
                     "retained as a named sensitivity. Both are reported; 53 is not deleted "
                     "and its status as a defect rather than a choice is stated."),
        },
        death_ascertainment=death_ascertainment,
        decode_audit={
            "checkbox_columns_by_table": checkbox_columns,
            "n_checkbox_columns_total": sum(len(v) for v in checkbox_columns.values()),
            "n_tables_with_checkbox_columns": len(checkbox_columns),
            "checkbox_columns_consumed_by_this_build": opcols,
            "note": ("Every column listed here is coded '1' when checked and MISSING when not, "
                     "with no explicit negative level. A Yes/No test against any of them is "
                     "silently false for every row. This build consumes only the OperComplic* "
                     "group; the rest are unused and are recorded so that a future covariate "
                     "built from one of them uses `checked()` rather than a Yes-test."),
        },
        identity_columns={
            "surgeon_id_present": "surgeon_id" in df.columns,
            "eyebank_id_present": "eyebank_id" in df.columns,
            "n_surgeons": (int(df["surgeon_id"].nunique()) if "surgeon_id" in df.columns else None),
            "n_eyebanks": (int(df["eyebank_id"].nunique()) if "eyebank_id" in df.columns else None),
            "n_eyes_missing_surgeon_id": (int(df["surgeon_id"].isna().sum())
                                          if "surgeon_id" in df.columns else None),
            "note": ("Carried for external-reconstruction work only. NOT part of the study's "
                     "modelling covariate list."),
        },
    )
    OUT.joinpath("cpts_eye_survival.parquet").unlink(missing_ok=True)
    df.to_parquet(OUT / "cpts_eye_survival.parquet", index=False)
    df.to_csv(OUT / "cpts_eye_survival.csv", index=False)
    with open(OUT / "dataset_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))
    print("\nDIAGNOSIS distribution:")
    print(dx.value_counts().head(10).to_string())
    print("\nTrtGroup distribution:")
    print(re["TrtGroup"].value_counts().to_string())
    print("\nEvent x diagnosis:")
    print(df.assign(_e=df["event"]).groupby("dx_fecd")["_e"].agg(["count", "sum"]).to_string())
    return df


if __name__ == "__main__":
    build()
