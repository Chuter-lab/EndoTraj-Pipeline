# Image representations

`Code/merged/fusion_survival.py` reads four per-visit embedding tables from `CPTSF_FM`.
This folder holds the scripts that produced them, the upstream image-cleaning step, and the
in-domain encoder's pretraining code and model definition (`mae_pretraining/`).

| Embedding table | Width | Produced by |
|---|---|---|
| `fm_pervisit_Virchow2_features_v10.parquet` | 1280 | `01_extract_features_clean.py --backbone Virchow2 --cohort cpts` |
| `fm_pervisit_Contrastive_features_v10.parquet` | 384 | `01_extract_features_clean.py --backbone Contrastive --cohort cpts` |
| `fm_pervisit_Virchow2AdvInv_features_v10.parquet` | 1280 | `07_virchow2_adv_invariant.py` |
| `fm_pervisit_EndoTrajMAE_features_v10.parquet` | 768 | `extract_endotraj_mae.py` (reconstructed and verified, see below) |

All four tables carry 6,689 cleaned CPTS images and are joined to the eye-level table by
participant and eye. The md5 checksums of the tables the analysis read are

    ac2bb43e4e3c2573f3d29d72b88bd8b1  fm_pervisit_Virchow2_features_v10.parquet
    95a0fa31334b9594c47e5755c0d6fcbe  fm_pervisit_Contrastive_features_v10.parquet
    8492258074ebc2533b0df408048e4f8c  fm_pervisit_Virchow2AdvInv_features_v10.parquet
    bf8a5a649cf94cdb1c3815c626f64b79  fm_pervisit_EndoTrajMAE_features_v10.parquet

The tables are derived from trial imagery and are not redistributed.

## The arm labelled Contrastive is the frozen public DINOv2 ViT-S/14

The name is historical. The features are the 384-d class token of the public DINOv2 ViT-S/14
(timm `vit_small_patch14_dinov2.lvd142m`, LVD-142M weights) at 224 px, with the weights
unchanged. `build_contrastive_dinov2s_frozen()` in `sprint2v2_30_contrastive_invariant.py`
loads the checkpoint of an earlier contrastive run and returns only its backbone. That run
froze the backbone and trained only a projection head and a cohort discriminator, both of
which are discarded, and every backbone tensor in its checkpoint equals the public DINOv2-S
weights (maximum absolute difference 0). The backbone is created with `pretrained=True`, so
without the checkpoint the script still holds the public weights, and its warning about a
random-init backbone is wrong in that case. The paper calls this arm DINOv2-S.

## Virchow2 and Virchow2AdvInv

Virchow2 is the Paige pathology foundation model (ViT-H/14, 1280-d class token), used frozen.
It is a gated model on the Hugging Face hub (`paige-ai/Virchow2`, CC-BY-NC-ND-4.0), so a user
needs their own approved access to it. Its weights are not redistributed here.

Virchow2AdvInv is the same frozen Virchow2 with a rank-16 LoRA adapter on the `qkv`
projection of the last four blocks (327,680 trainable parameters), trained for five epochs
against a gradient-reversed cohort discriminator on 6,689 CPTS and 2,959 Cornea Donor Study
(SMAS) cleaned specular images. The cohort label was the only target. The features are the
1280-d class token with the adapter installed. `07_virchow2_adv_invariant.py` trains the
adapter and extracts the features. The trained adapter is not released, so a rerun of `07`
trains a new adapter, and because GPU training is not bit-reproducible its features will
not match the published table exactly.

`07` trains only if a cohort-classifier result,
`Code/scripts/dt/v9_image_bias_rerun/Output/cohort_classifier_v10.json` under
`CORNEALPINN_ROOT`, reports a cohort AUROC at or above 0.85 (the gate takes the larger of two
cleaning regimes' AUROCs; the original run read 0.984). That file was written by an earlier
step of the image-cleaning study ("script 02" in `07`'s messages) that is not in this
repository. Pass `--force` to train without it. `07` also needs the Cornea Donor Study
specular images (the SMAS public specular image set, distributed by the Case Western Reserve
University reading center like the CPTS images) and a cleaned image table for them,
`Input/derived/per_visit_image_table_cds_v10cleaned.csv`.

## EndoTrajMAE

EndoTrajMAE is a ViT-B/16 masked autoencoder pretrained on specular frames (Methods,
Section 2.5), frozen and mean-pooled to 768-d, with features taken through the study's own
encoder loader and inference transform. Its pretrained weights are held back pending written
permission from the providers of the external specular set used in pretraining, and are not
in this repository; the checkpoint used has md5 `f5031c78dc8ecf5191226b7c2c20e53e` and was
pretrained on 6,481 frames.

The pretraining code is in `mae_pretraining/`. There `scripts/build_manifest.py` and
`scripts/build_splits.py` assemble the frame manifest and its patient-level splits (the test
patients are held out of pretraining), `scripts/pretrain_mae.py` trains the encoder from
`configs/pretrain_mae_vitb16.yaml`, and `src/` holds the dataset, model and helper modules
they import. The checkpoint's own run record matches that configuration (ViT-B/16, mask ratio
0.75, 800 epochs, base learning rate 1.5e-4, seed 0, 6,481 frames). Pass `--config` and
`--manifest` to `pretrain_mae.py` explicitly; its defaults name the folder layout of the
working tree it came from. This code was not rerun for this release, and its email
notifications were removed.

The script that originally wrote `fm_pervisit_EndoTrajMAE_features_v10.parquet` did not
survive. `extract_endotraj_mae.py` reconstructs it from the study's encoder loader and
inference transform (greyscale to three channels, resize to 224, centre crop, no
normalization, patch tokens mean-pooled), with the model definition in
`mae_pretraining/src/models/mae.py`. It was verified on the lab GPU server with the checkpoint
above and the cleaned images the analysis used. Over all 6,689 rows of the published table it
reproduces every embedding to a largest absolute difference of 6.7e-6 (cosine similarity at
least 0.9999999), which is GPU floating-point variation. Every downstream analysis of this arm
is in `Code/merged/` and runs from the embedding table.

## Running the two extraction scripts

The scripts were written inside a larger working tree and import their helpers by package
path. To run them, create a root folder, place the files at these paths under it, and set
`CORNEALPINN_ROOT` to that folder (the variable keeps the working tree's historical name).

    Code/scripts/dt/sprint2v2_30_contrastive_invariant.py
    Code/scripts/dt/sprint2v2_31_per_visit_features.py
    Code/scripts/dt/v9_image_bias_rerun/scripts/01_extract_features_clean.py
    Code/scripts/dt/v9_image_bias_rerun/scripts/07_virchow2_adv_invariant.py
    Code/scripts/dt/v9_image_bias_rerun/src/image_preproc_clean_v10.py

Both scripts read `Input/derived/per_visit_image_table_{cpts,cds}_v10cleaned.csv` under that
root, one row per cleaned image with its participant, eye, visit and image path, and write
their parquets to `Input/derived/`. `sprint2v2_31_per_visit_features.py` reads the CPTS image
tree from `CPTS_IMAGE_ROOT`. Both extraction scripts need a CUDA GPU.

The images are cleaned before extraction. `image_preproc_clean_v10.py` applies the study-side
preprocessing to images that were first cropped to the tissue region (the instrument's black
interface and annotation panels removed) and had small bright burnt-in text inpainted.
The upstream cleaning step is `clean_dataset.py` (recipe `specular`, which applies
`tissue_crop` and then `inpaint_bright`), taken from the lab's image-cleaning repository at
the commit made the evening before the June 2026 extraction runs. It is run as

    python clean_dataset.py --variant specular --name cpts \
        --in-glob "/path/to/CPTS Public Dataset/*/*/*.jpg" --out-root cleaned_out

It writes lossless PNGs under `cleaned_out/cleaned/cpts/`, keeping each image's sub-path. It
needs `opencv-python-headless` for the inpaint step (without it that step is skipped with a
warning). Neither the cleaned images nor the two image tables are redistributed, and the
builder of the image tables is not in this repository. The image tables map one-to-one onto the
public release's file names (`<participant>/<visit>/<participant>_<visit>_<eye>.jpg`).

The release check regenerated the DINOv2-S features of the 931 donor images from the public
images, with that cleaning recipe, `image_preproc_clean_v10.py` and the public DINOv2-S weights,
on CPU in single precision (the original ran on GPU in bfloat16). For 716 images the regenerated
feature agrees with the published table, meaning a cosine similarity of 0.99 or better (median
over all 931 images 0.99993). Of the other 215, 66 agree when the cleaning step's earlier crop
(a luminance bounding box instead of the tissue crop) is used, 4 agree with no upstream
cleaning, and 145 agree with none of these. The published table was therefore built from a
cleaned image set that mixed versions of the cleaning step, and it cannot be regenerated exactly
from the public images with the code available.

## What was changed in these copies

Only machine-specific values. No analysis logic was changed.

- The working-tree root, previously a home-directory path, is read from `CORNEALPINN_ROOT`
  (default the working directory). Every other path is derived from it as before, including
  the contrastive checkpoint and the Cornea Donor Study image tree.
- The CPTS image tree in `sprint2v2_31_per_visit_features.py` is read from `CPTS_IMAGE_ROOT`.
- `sprint2v2_30_contrastive_invariant.py` and `sprint2v2_31_per_visit_features.py` gain
  `import os` for those two lines.
- Docstrings, comments and one error message no longer name private storage paths or machines,
  and one comment word was reworded.
