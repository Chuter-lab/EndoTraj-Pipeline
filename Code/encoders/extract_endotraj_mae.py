"""Extract the EndoTrajMAE per-visit embedding table from cleaned specular images.

The frozen in-domain ViT-B/16 masked autoencoder is applied with the study's inference
transform (greyscale to three channels, resize the short side to 224, centre crop 224, scale
to [0, 1], no normalization) and its patch tokens are mean-pooled to 768 values.

    python extract_endotraj_mae.py --table per_visit_image_table_cpts_v10cleaned.csv \\
        --image-root "/path/to/cleaned/CPTS Public Dataset" \\
        --checkpoint mae_best.pt --out fm_pervisit_EndoTrajMAE_features_v10.parquet

--table is the same per-visit image table that 01_extract_features_clean.py reads (columns
PtID, Eye, visit, month, image_path); each image_path is re-rooted at --image-root from its
"CPTS Public Dataset/" component onward. The checkpoint is not distributed (README).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mae_pretraining"))
from src.models.mae import build_mae  # noqa: E402

MARK = "CPTS Public Dataset/"
DIM = 768


def reroot(path, root):
    i = path.find(MARK)
    if i < 0:
        raise ValueError("image path has no %r component: %s" % (MARK, path))
    return os.path.join(root, path[i + len(MARK):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    tbl = pd.read_csv(a.table)
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    backbone = state.get("config", {}).get("model", {}).get("backbone", "vit_base_patch16_224")
    model = build_mae(backbone, img_size=224, pool="mean")
    model.load_state_dict(state["model"])
    model = model.to(a.device).eval()
    tf = transforms.Compose([transforms.Grayscale(num_output_channels=3), transforms.Resize(224),
                             transforms.CenterCrop(224), transforms.ToTensor()])
    paths = [reroot(p, a.image_root) for p in tbl["image_path"]]
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), a.batch_size):
            x = torch.stack([tf(Image.open(p).convert("L")) for p in paths[i:i + a.batch_size]])
            feats.append(model.encode_features(x.to(a.device)).float().cpu().numpy())
            print("%d / %d" % (min(i + a.batch_size, len(paths)), len(paths)), flush=True)
    feats = np.concatenate(feats)
    assert feats.shape == (len(tbl), DIM), feats.shape
    out = tbl[["PtID", "Eye", "visit", "month", "image_path"]].reset_index(drop=True)
    out = pd.concat([out, pd.DataFrame(feats, columns=["EndoTrajMAE_raw%d" % k for k in range(DIM)])], axis=1)
    out.to_parquet(a.out, index=False)
    print("wrote %s (%d rows)" % (a.out, len(out)))


if __name__ == "__main__":
    main()
