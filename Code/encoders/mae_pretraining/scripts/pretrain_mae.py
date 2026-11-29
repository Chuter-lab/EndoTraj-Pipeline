#!/usr/bin/env python3
"""Stage-1: MAE ViT-B/16 self-supervised pretraining on the SSL corpus.

The SSL corpus is the manifest rows with in_ssl == True (test patients already
held out). Frame-level only; no time-delta token here.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/
from src.data.datasets import FrameDataset  # noqa: E402
from src.data.manifest import load_manifest  # noqa: E402
from src.models.mae import build_mae  # noqa: E402
from src.utils.config import load_config, to_plain  # noqa: E402
from src.utils.run_metadata import write_run_metadata  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def lr_at(step, warmup, total, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "Code" / "configs" / "pretrain_mae_vitb16.yaml"))
    ap.add_argument("--manifest", default=str(REPO / "Input" / "derived" / "manifest.csv"))
    ap.add_argument("--out", default=None, help="checkpoint dir (default: <scratch>/ckpt/<run_name>)")
    ap.add_argument("--resume", action="store_true", help="resume from mae_last.pt in the out dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Pick precision by GPU capability: bf16 only where natively supported (Ampere+),
    # otherwise fp16 (Volta/Turing). Never silently run emulated bf16.
    want = cfg.train.precision
    # NATIVE bf16 only (compute capability >= 8.0 = Ampere+). torch.cuda.is_bf16_supported()
    # defaults to including_emulation=True and returns True on Volta/Turing,
    # which would silently run emulated bf16 - gate on the hardware major version instead.
    bf16_ok = device == "cuda" and torch.cuda.get_device_properties(0).major >= 8
    use_bf16 = want == "bf16" and bf16_ok
    use_fp16 = device == "cuda" and not use_bf16 and want in ("bf16", "fp16")
    if want == "bf16" and not bf16_ok and device == "cuda":
        print("bf16 not supported on this GPU; using fp16 instead.", flush=True)
    if device == "cuda" and cfg.train.get("flash_attention"):
        torch.backends.cuda.enable_flash_sdp(True)

    out = Path(args.out) if args.out else Path(cfg.data.scratch_root) / "ckpt" / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    ds = FrameDataset(manifest, cfg.data.scratch_root, int(cfg.data.image_size), train=True, ssl_only=True)
    if len(ds) == 0:
        raise SystemExit("SSL corpus is empty - run build_manifest.py and build_splits.py first.")
    dl = DataLoader(ds, batch_size=int(cfg.train.batch_size), shuffle=True, drop_last=True,
                    num_workers=int(cfg.data.get("num_workers", 8)), pin_memory=(device == "cuda"))

    model = build_mae(cfg.model.get("backbone", "vit_base_patch16_224"),
                      img_size=int(cfg.data.image_size),
                      grad_checkpointing=bool(cfg.train.get("grad_checkpointing"))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.base_lr),
                            weight_decay=float(cfg.train.weight_decay), betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    epochs = int(cfg.train.epochs)
    max_steps = cfg.train.get("max_steps")  # smoke mode caps total steps
    total = epochs * len(dl) if max_steps is None else int(max_steps)
    warmup = int(cfg.train.get("warmup_epochs", 0)) * len(dl)

    start_epoch, step, best = 0, 0, float("inf")
    resume_path = out / "mae_last.pt"
    if args.resume and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "scaler" in ck:                       # restore fp16 loss-scale state so a resume
            scaler.load_state_dict(ck["scaler"])  # doesn't re-warm the scale (no-op for bf16)
        start_epoch, step, best = ck.get("epoch", -1) + 1, ck.get("step", 0), ck.get("best", float("inf"))
        print(f"resumed from {resume_path}: epoch={start_epoch} step={step} best={best:.4f}", flush=True)

    write_run_metadata(out, dict(cfg), {"ssl_frames": len(ds), "total_steps": total, "resumed": start_epoch > 0})
    print(f"pretrain start: {cfg.run_name} device={device} ssl_frames={len(ds)} total_steps={total} "
          f"start_epoch={start_epoch} ckpt={out}", flush=True)

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        run = 0.0
        for imgs in dl:
            lr = lr_at(step, warmup, total, float(cfg.train.base_lr))
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                loss, _, _ = model(imgs, float(cfg.model.mask_ratio))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.4f} lr {lr:.2e} "
                      f"({(time.time()-t0)/60:.1f} min)", flush=True)
            if max_steps is not None and step >= max_steps:
                break
        avg = run / max(1, min(len(dl), step))
        is_best = avg < best
        if is_best:
            best = avg  # update before saving so a resumed run restores the true best
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "config": to_plain(cfg), "epoch": epoch, "step": step, "best": best}
        torch.save(ckpt, out / "mae_last.pt")
        if is_best:
            torch.save({k: ckpt[k] for k in ("model", "config", "epoch", "step", "best")}, out / "mae_best.pt")
        print(f"== epoch {epoch} done avg_loss {avg:.4f} best {best:.4f}", flush=True)
        if max_steps is not None and step >= max_steps:
            break

    print(f"DONE best_loss={best:.4f} ckpt={out/'mae_best.pt'}")


if __name__ == "__main__":
    main()
