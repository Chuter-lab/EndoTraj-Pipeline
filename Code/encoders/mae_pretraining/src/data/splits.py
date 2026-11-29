"""Patient-level train/val/test splits with test patients held out of SSL.

Splitting is by ``pt_id`` (not by frame and not by eye) so no patient's frames
straddle the train/test boundary. Strata = whether the patient has any graft
failure, so the 83 failure events are spread across splits rather than clumping.
Per the corpus decision, only the TEST patients are excluded
from the SSL pretraining corpus; train/val label patients stay in SSL. The external specular set
frames have no patient and are SSL-only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_splits(
    manifest: pd.DataFrame, seed: int = 0, val_frac: float = 0.15, test_frac: float = 0.15
) -> pd.DataFrame:
    manifest = manifest.copy()
    manifest["split"] = pd.NA          # train | val | test (CPTS only)
    manifest["in_ssl"] = False

    cpts = manifest["dataset"] == "cpts"
    pts = manifest.loc[cpts, ["pt_id", "graft_failed"]].copy()
    has_failure = pts.groupby("pt_id")["graft_failed"].any()

    rng = np.random.default_rng(seed)
    split_of: dict[str, str] = {}
    for stratum_value in (True, False):
        ids = has_failure.index[has_failure == stratum_value].to_numpy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        for pid in ids[:n_test]:
            split_of[pid] = "test"
        for pid in ids[n_test:n_test + n_val]:
            split_of[pid] = "val"
        for pid in ids[n_test + n_val:]:
            split_of[pid] = "train"

    manifest.loc[cpts, "split"] = manifest.loc[cpts, "pt_id"].map(split_of)
    # in_ssl: the external specular set always; CPTS unless the patient is in the test split.
    manifest.loc[manifest["dataset"] == "external_specular", "in_ssl"] = True
    manifest.loc[cpts, "in_ssl"] = manifest.loc[cpts, "split"] != "test"
    return manifest


def assign_cv_folds(manifest: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Assign each CPTS patient to one of ``k`` folds, round-robin WITHIN the
    failure/no-failure stratum so the 83 events spread ~evenly (~16-17/fold). Adds a
    ``cv_fold`` column (CPTS only; the external specular set is patient-less and SSL-only). Patient-
    level, so no patient straddles folds. Pair with ``materialize_fold`` per fold."""
    manifest = manifest.copy()
    manifest["cv_fold"] = pd.NA
    cpts = manifest["dataset"] == "cpts"
    has_failure = manifest.loc[cpts, ["pt_id", "graft_failed"]].groupby("pt_id")["graft_failed"].any()
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    for stratum_value in (True, False):
        ids = has_failure.index[has_failure == stratum_value].to_numpy()
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            fold_of[pid] = i % int(k)            # round-robin -> balanced fold sizes + event counts
    manifest.loc[cpts, "cv_fold"] = manifest.loc[cpts, "pt_id"].map(fold_of)
    return manifest


def materialize_fold(manifest: pd.DataFrame, fold: int, k: int) -> pd.DataFrame:
    """Turn a ``cv_fold``-annotated manifest into a concrete train/val/test split for
    one CV fold: test = fold; val = the next fold (cyclic); train = the rest. Only the
    test fold is held out of SSL (the rotating analogue of the single-split rule), so
    the encoder never sees that fold's eyes during pretraining."""
    if "cv_fold" not in manifest.columns:
        raise ValueError("manifest has no 'cv_fold' column - run assign_cv_folds first.")
    manifest = manifest.copy()
    cpts = manifest["dataset"] == "cpts"
    cv = manifest["cv_fold"]
    val_fold = (int(fold) + 1) % int(k)
    split = pd.Series(pd.NA, index=manifest.index, dtype=object)
    split[cpts & (cv == fold)] = "test"
    split[cpts & (cv == val_fold)] = "val"
    split[cpts & ~cv.isin([fold, val_fold])] = "train"
    manifest["split"] = split
    manifest["in_ssl"] = False
    manifest.loc[manifest["dataset"] == "external_specular", "in_ssl"] = True
    manifest.loc[cpts, "in_ssl"] = cv[cpts] != fold      # only the test fold leaves SSL
    return manifest
