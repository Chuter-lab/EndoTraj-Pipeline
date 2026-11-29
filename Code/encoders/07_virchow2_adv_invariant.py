# v10: consumes upstream-cleaned PNGs (tissue crop + bright-text inpaint); study-side prep via image_preproc_clean_v10
"""07: Virchow2 LoRA + gradient-reversal cohort-invariant fine-tune.

Frozen Virchow2 backbone + LoRA adapters (r=16) on the last 4 transformer
blocks + 3-layer cohort discriminator + GRL. Trains for 5 epochs.

GATE: this step ONLY runs if the cleaned (regime B) cohort-classifier
AUROC from script 02 is at or above GATE_AUROC_THRESHOLD. If the
preprocessing step already drove the cohort AUROC below the threshold,
the LoRA + GRL fine-tune has nothing left to remove, and running it
risks erasing real Fuchs-dystrophy / age-distribution signal. The
gate is a runtime check, not a config flag, so the gate decision is
deterministic given the audit-loop convergence state.

NO SMOKE TEST. Saves LoRA adapter weights and re-extracts the
adversarial-cohort-invariant features into the manuscript pipeline's
parquet format. If the gate skips, writes a skip-decision JSON so the
manuscript can still cite the gate.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(os.environ.get("CORNEALPINN_ROOT", "."))  # root of the working tree described in Code/encoders/README.md
RERUN_DIR = REPO_ROOT / "Code/scripts/dt/v9_image_bias_rerun"
SRC_DIR = RERUN_DIR / "src"
DERIVED_DIR = REPO_ROOT / "Input" / "derived"
OUT_DIR = RERUN_DIR / "Output"
# v10: weights + per-cohort feature parquets live under a v10-suffixed dir
V10_OUT_DIR = OUT_DIR / "virchow2_lora_grl_v10"
WEIGHTS_DIR = V10_OUT_DIR
LOGS_DIR = RERUN_DIR / "logs"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(REPO_ROOT / "Code"))

INPUT_SIZE = 224
BATCH_SIZE = 8  # halved from 16 to ensure safe fit under shared VRAM (shared GPU)

# Gate threshold on the cleaned (regime B) cohort-classifier AUROC.
# If regime B AUROC >= GATE_AUROC_THRESHOLD then there is still a
# learned-feature shortcut left for LoRA + GRL to remove; run step 7.
# If regime B AUROC < GATE_AUROC_THRESHOLD then preprocessing already
# did the job and step 7 risks erasing real biology; skip.
#
# Default 0.85 lines up with the "Cleaned Virchow2 AUROC still 0.85+
# after step 2" condition from the v9 step-7-cost-benefit table. The
# threshold is overridable on the CLI for sensitivity-analysis purposes.
GATE_AUROC_THRESHOLD_DEFAULT = 0.85
EPOCHS = 5
LR_LORA = 1e-4
LR_DISC = 1e-3
GRL_LAMBDA = 1.0
LORA_RANK = 16
LORA_LAST_K_BLOCKS = 4


class GradientReversalLayer:
    """Minimal autograd-aware GRL via torch.autograd.Function."""

    @staticmethod
    def make():
        import torch
        class _GRL(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, lambda_):
                ctx.lambda_ = lambda_
                return x.view_as(x)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output.neg() * ctx.lambda_, None
        return _GRL


def _build_lora_virchow2():
    """Return (model, lora_params, discriminator)."""
    import torch
    import torch.nn as nn
    from scripts.dt.sprint2v2_31_per_visit_features import build_virchow2_frozen

    model, _ = build_virchow2_frozen()
    # Freeze everything by default.
    for p in model.parameters():
        p.requires_grad = False

    # Add LoRA adapters on the last K blocks. The Virchow2 implementation
    # exposes a `blocks` ModuleList; we attach a parallel low-rank pair to
    # each block's qkv linear layer.
    lora_params = []
    if hasattr(model, "blocks"):
        target_blocks = list(model.blocks)[-LORA_LAST_K_BLOCKS:]
        for blk in target_blocks:
            qkv = getattr(blk.attn, "qkv", None)
            if qkv is None:
                continue
            in_features = qkv.in_features
            out_features = qkv.out_features
            lora_a = nn.Linear(in_features, LORA_RANK, bias=False)
            lora_b = nn.Linear(LORA_RANK, out_features, bias=False)
            nn.init.kaiming_uniform_(lora_a.weight, a=5 ** 0.5)
            nn.init.zeros_(lora_b.weight)
            blk.attn.lora_a = lora_a
            blk.attn.lora_b = lora_b
            lora_params.extend(list(lora_a.parameters()))
            lora_params.extend(list(lora_b.parameters()))
            # Hook to add lora output to qkv output.
            original_forward = qkv.forward

            def new_forward(x, _orig=original_forward, _a=lora_a, _b=lora_b):
                return _orig(x) + _b(_a(x))
            qkv.forward = new_forward

    discriminator = nn.Sequential(
        nn.Linear(1280, 256), nn.ReLU(),
        nn.Linear(256, 64),   nn.ReLU(),
        nn.Linear(64, 2),
    )
    return model, lora_params, discriminator


def _load_or_build_image_table(cohort: str) -> pd.DataFrame:
    p = DERIVED_DIR / f"per_visit_image_table_{cohort}_v10cleaned.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"v10 cleaned image table missing at {p}; build it before running 07"
        )
    return pd.read_csv(p)


def _build_train_loader(limit: int | None = None):
    """Build a DataLoader over cleaned CPTS+CDS images with cohort labels."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from image_preproc_clean_v10 import clean  # type: ignore

    cpts_tbl = _load_or_build_image_table("cpts")
    cds_tbl = _load_or_build_image_table("cds")
    if limit is not None:
        cpts_tbl = cpts_tbl.head(limit).copy()
        cds_tbl = cds_tbl.head(limit).copy()
    cpts_tbl["cohort"] = 0
    cds_tbl["cohort"] = 1
    df = pd.concat([cpts_tbl, cds_tbl], ignore_index=True)

    class _DS(Dataset):
        def __init__(self, df):
            self.df = df.reset_index(drop=True)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            row = self.df.iloc[i]
            arr, _ = clean(row["image_path"], out_size=INPUT_SIZE)
            return arr, int(row["cohort"])

    def _collate(batch):
        xs = np.stack([b[0] for b in batch], axis=0)
        ys = np.array([b[1] for b in batch], dtype=np.int64)
        return torch.from_numpy(xs), torch.from_numpy(ys)

    return DataLoader(_DS(df), batch_size=BATCH_SIZE, shuffle=True,
                      num_workers=4, pin_memory=True, collate_fn=_collate)


def _train(model, lora_params, discriminator, loader, logger):
    import torch
    import torch.nn as nn
    from torch.optim import AdamW

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("requires CUDA")
    model = model.to(device).train()
    discriminator = discriminator.to(device).train()

    opt_lora = AdamW(lora_params, lr=LR_LORA)
    opt_disc = AdamW(discriminator.parameters(), lr=LR_DISC)
    grl = GradientReversalLayer.make()
    ce = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        for i, (x, y_cohort) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y_cohort = y_cohort.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                emb = model.forward_features(x)
                if emb.ndim == 3:
                    emb = emb[:, 0, :]
                reversed_emb = grl.apply(emb, GRL_LAMBDA)
                logits = discriminator(reversed_emb)
                loss = ce(logits, y_cohort)
            opt_lora.zero_grad(set_to_none=True)
            opt_disc.zero_grad(set_to_none=True)
            loss.backward()
            opt_lora.step()
            opt_disc.step()
            if i % 50 == 0:
                logger(f"epoch {epoch} batch {i}: cohort-loss {float(loss.item()):.4f}")


def _extract_with_lora(model, paths, logger):
    """Forward pass with LoRA adapters now installed."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from image_preproc_clean_v10 import clean  # type: ignore

    class _DS(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            arr, _ = clean(self.paths[i], out_size=INPUT_SIZE)
            return arr

    def _coll(batch):
        return torch.from_numpy(np.stack(batch, axis=0))

    loader = DataLoader(_DS(paths), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=4, pin_memory=True, collate_fn=_coll)
    device = next(model.parameters()).device
    feats = []
    model.eval()
    with torch.no_grad():
        for i, x in enumerate(loader):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                emb = model.forward_features(x)
                if emb.ndim == 3:
                    emb = emb[:, 0, :]
            feats.append(emb.float().cpu().numpy())
            if i % 50 == 0:
                logger(f"  extract batch {i}/{len(loader)}")
    return np.concatenate(feats, axis=0)


def _read_regime_b_auroc(force: bool) -> tuple[float | None, dict]:
    """Read the cleaned (regime B) cohort-classifier AUROC produced by
    script 02. Returns (auroc, full_results_dict). Falls back to None
    if the file is missing or malformed; the gate then triggers the
    explicit-blocker path (or proceeds if --force is set).

    Kept for backward compatibility; the gate is now driven by
    _read_regime_bc_max which considers max(B, C). See the 2026-06-14 review.
    """
    src = OUT_DIR / "cohort_classifier_v10.json"
    if not src.exists():
        return None, {}
    try:
        data = json.loads(src.read_text())
    except Exception:
        return None, {}
    # Prefer the Contrastive backbone GBM AUROC (the v9 mechanism panel
    # reports the contrastive variant at 0.9901). Fall back to Virchow2.
    for backbone in ("Contrastive", "Virchow2"):
        try:
            auroc = float(data[backbone]["B"]["gbm"]["auc"])
            return auroc, data
        except (KeyError, TypeError, ValueError):
            continue
    return None, data


def _read_regime_bc_max(force: bool):
    """Read regimes B and C cohort-classifier AUROC for the gate.

    Returns (regime_b_auroc, regime_c_auroc, max_bc, full_results).
    The gate is driven by max(B, C) so the harder bar controls (2026-06-14 review).
    """
    src = OUT_DIR / "cohort_classifier_v10.json"
    if not src.exists():
        return None, None, None, {}
    try:
        data = json.loads(src.read_text())
    except Exception:
        return None, None, None, {}
    auroc_b = None
    auroc_c = None
    for backbone in ("Contrastive", "Virchow2"):
        if backbone not in data:
            continue
        try:
            auroc_b = float(data[backbone]["B"]["gbm"]["auc"])
        except (KeyError, TypeError, ValueError):
            auroc_b = None
        try:
            auroc_c = float(data[backbone]["C"]["gbm"]["auc"])
        except (KeyError, TypeError, ValueError):
            auroc_c = None
        if auroc_b is not None or auroc_c is not None:
            break
    candidates = [v for v in (auroc_b, auroc_c) if v is not None]
    max_bc = max(candidates) if candidates else None
    return auroc_b, auroc_c, max_bc, data


def _write_gate_decision(decision, regime_b_auroc, threshold, full_results,
                          regime_c_auroc=None, max_bc_auroc=None):
    """Persist the gate decision JSON.

    The gate metric is max(B, C) per the 2026-06-14 review so the harder bar controls. We record B, C, and the max
    explicitly so a reviewer can recompute the decision.
    """
    payload = {
        "script": "07_virchow2_adv_invariant.py",
        "decision": decision,   # one of: "run", "skip_low_auroc", "skip_no_input", "force_run"
        "gate_input_metric": "max(B,C)",
        "gate_threshold": threshold,
        "regime_b_auroc": regime_b_auroc,
        "regime_c_auroc": regime_c_auroc,
        "max_bc_auroc": max_bc_auroc,
        "decided": "fire" if decision in ("run", "force_run") else "skip",
        "rationale": {
            "run": ("max(regime B, regime C) cohort-classifier AUROC is at or "
                    "above the gate threshold so a learned-feature shortcut "
                    "remains under the harder bar; LoRA + GRL fine-tune is "
                    "expected to materially reduce it"),
            "skip_low_auroc": ("preprocessing already drove max(regime B, "
                                "regime C) AUROC below the gate threshold; "
                                "LoRA + GRL has nothing left to remove and "
                                "risks erasing real biology"),
            "skip_no_input": ("script 02 results not found at "
                               "Output/cohort_classifier_v10.json; cannot make "
                               "an informed gate decision and the --force flag "
                               "was not set"),
            "force_run": ("operator passed --force; gate threshold ignored"),
        }[decision],
        "hostname": socket.gethostname(),
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "source_results_excerpt": {
            k: {
                "B_gbm_auc": v.get("B", {}).get("gbm", {}).get("auc"),
                "C_gbm_auc": v.get("C", {}).get("gbm", {}).get("auc"),
            }
            for k, v in full_results.items()
        },
    }
    V10_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V10_OUT_DIR / "07_gate_decision.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote gate decision: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=["cpts", "cds"])
    parser.add_argument(
        "--gate_auroc_threshold", type=float,
        default=GATE_AUROC_THRESHOLD_DEFAULT,
        help=("only run if max(regime B, regime C) cohort-classifier AUROC "
              "is at or above this threshold (default 0.85). The harder bar "
              "between B and C controls."),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="bypass the gate; run regardless of max(B, C) AUROC",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="evaluate the gate and write the decision JSON, do not train",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="cap rows per cohort for smoke runs; default no cap",
    )
    args = parser.parse_args()

    # --- GATE CHECK ---
    # Per the 2026-06-14 review: use max(regime B, regime C)
    # so the harder bar controls (whichever leaves more learned-feature
    # shortcut remaining).
    regime_b_auroc, regime_c_auroc, max_bc, full = _read_regime_bc_max(
        force=args.force
    )
    if args.force:
        _write_gate_decision("force_run", regime_b_auroc,
                             args.gate_auroc_threshold, full,
                             regime_c_auroc=regime_c_auroc,
                             max_bc_auroc=max_bc)
    elif max_bc is None:
        _write_gate_decision("skip_no_input", regime_b_auroc,
                             args.gate_auroc_threshold, full,
                             regime_c_auroc=regime_c_auroc,
                             max_bc_auroc=max_bc)
        print("GATE: skipping (script 02 results not found). "
              "Run scripts 01 and 02 first, or pass --force.")
        return
    elif max_bc < args.gate_auroc_threshold:
        _write_gate_decision("skip_low_auroc", regime_b_auroc,
                             args.gate_auroc_threshold, full,
                             regime_c_auroc=regime_c_auroc,
                             max_bc_auroc=max_bc)
        print(
            f"GATE: skipping. max(B, C) AUROC = {max_bc:.4f} < "
            f"threshold {args.gate_auroc_threshold:.2f} "
            f"(B={regime_b_auroc}, C={regime_c_auroc}). Preprocessing "
            "already drove the cohort signal below threshold; LoRA + GRL "
            "has nothing left to remove and risks erasing real biology."
        )
        return
    else:
        _write_gate_decision("run", regime_b_auroc,
                             args.gate_auroc_threshold, full,
                             regime_c_auroc=regime_c_auroc,
                             max_bc_auroc=max_bc)
        print(
            f"GATE: proceeding. max(B, C) AUROC = {max_bc:.4f} >= "
            f"threshold {args.gate_auroc_threshold:.2f} "
            f"(B={regime_b_auroc}, C={regime_c_auroc}); learned-feature "
            "shortcut remains under the harder bar and LoRA + GRL is "
            "expected to materially reduce it."
        )
    if args.dry_run:
        print("--dry_run: gate decision written; not training.")
        return

    ts = time.strftime("%Y%m%d_%H%M%S")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"07_virchow2_adv_invariant_{ts}.log"

    def _log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    _log("building model + adapter...")
    model, lora_params, disc = _build_lora_virchow2()
    _log(f"trainable lora params: {sum(p.numel() for p in lora_params)}")

    _log("building loader...")
    loader = _build_train_loader(limit=args.limit)

    _log("starting adversarial training...")
    _train(model, lora_params, disc, loader, _log)

    _log("saving LoRA weights...")
    import torch
    weights = {
        f"lora_param_{i}": p.detach().cpu()
        for i, p in enumerate(lora_params)
    }
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = WEIGHTS_DIR / "virchow2_adv_invariant_weights.pt"
    torch.save(weights, weights_path)
    _log(f"wrote {weights_path}")

    for cohort in args.cohorts:
        tbl = _load_or_build_image_table(cohort)
        if args.limit is not None:
            tbl = tbl.head(args.limit).copy()
        feats = _extract_with_lora(model, tbl["image_path"].tolist(), _log)
        cols = [f"Virchow2AdvInv_raw{i}" for i in range(feats.shape[1])]
        out_df = pd.concat(
            [tbl.reset_index(drop=True), pd.DataFrame(feats, columns=cols)],
            axis=1,
        )
        out_path = DERIVED_DIR / (
            "fm_pervisit_Virchow2AdvInv_features_v10.parquet"
            if cohort == "cpts"
            else "fm_pervisit_Virchow2AdvInv_CDS_features_v10.parquet"
        )
        out_df.to_parquet(out_path, engine="pyarrow", index=False)
        _log(f"wrote {out_path}")

    provenance = {
        "script": "07_virchow2_adv_invariant.py",
        "hostname": socket.gethostname(),
        "timestamp": ts,
        "epochs": EPOCHS,
        "lora_rank": LORA_RANK,
        "lora_last_k_blocks": LORA_LAST_K_BLOCKS,
        "grl_lambda": GRL_LAMBDA,
        "weights": str(weights_path),
    }
    V10_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (V10_OUT_DIR / "07_virchow2_adv_invariant.provenance.json").write_text(
        json.dumps(provenance, indent=2)
    )


if __name__ == "__main__":
    main()
