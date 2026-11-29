# Provenance

Study EndoTraj, Front. Med. 2026;13:1993740, doi 10.3389/fmed.2026.1993740.

This repository is a curated copy, not a byte-identical cut of any one commit, so it carries a
transform manifest instead of a source commit pin. The manifest below records what was
changed and the sha256 of every file as shipped.

The code was curated from the three sources below, each read on 2026-11-27 from a clean clone
level with its remote.

| Source | Commit | Taken from it |
|---|---|---|
| `Chuter-lab/EndoTraj` (analysis repository, branch main) | `5b00ab52022aa0c7c9c34298ba23b8799629af5d` | `Code/merged/*.py` except `withsite_control.py` |
| `Chuter-lab/EndoTraj-Pipeline` (previous methods repository, branch main) | `146591d2c9dcaaa7b460f5a05390c952a0a93b35` | `Code/merged/merge_parts.py`, `Code/encoders/*.py` except `clean_dataset.py` and `extract_endotraj_mae.py`, and `Code/encoders/mae_pretraining/` (from its `Code/standalone_superseded/`) |
| `Chuter-lab/Data-Cleaning` (upstream image cleaning) | `8606247b22eb4c46af0e26b1013acb1b3af27e66` | `Code/encoders/clean_dataset.py` (its `Code/clean_dataset.py`) |

Not carried over from the previous methods repository are `Code/standalone_superseded/`
(scripts of an earlier study design whose numbers are not in this paper), its old README, its
requirements file and its provenance notes. Not carried over from the analysis repository is
`withsite_control.py`, a diagnostic that writes no reported number and reads a file no step
here produces.

In the runs that produced the published numbers, the scripts in `Code/merged/` imported
`fusion_survival.py` and `postrun_analyses.py` from the analysis server's working copy of the
code, of which the analysis repository's `Code/merged/` holds copies. The release check
(README) reruns the scripts shipped here.

Files written for this release are `README.md`, `PROVENANCE.md`, `LICENSE`, `CITATION.cff`,
`.gitignore`, `requirements.txt`, `requirements.lock.txt`, `requirements-encoders.txt`,
`Code/run_all.sh`, `Code/encoders/README.md`, `Code/encoders/extract_endotraj_mae.py` (a
reconstruction of the lost in-domain extraction script, verified against the published table)
and `docs/number_to_script.md`. `Code/encoders/mae_pretraining/` is the in-domain encoder's
pretraining code, taken from `Code/standalone_superseded/` of the previous methods repository
(scripts `pretrain_mae.py`, `build_manifest.py`, `build_splits.py`, the modules they import and
the pretraining config). In it, the two email notification calls were removed (the start notice
became a printed line), two default working folders were changed to `Input/mae_scratch`, the
model's two layer-count arguments were renamed to `n_blocks` and `decoder_n_blocks` (the
checkpoint loads by tensor name, so this changes no computation, and the extractor gives
identical output before and after), and dashes and two words in comments and log messages were
reworded.

The external specular image set used in encoder pretraining is not named anywhere in this
repository. Its earlier name was replaced by `external_specular` throughout, in
`mae_pretraining/src/data/manifest.py` (the folder name under `scratch_root`, the
frame-identifier prefix, the `dataset` label, a function and a local variable name, the layout
in the module docstring and a log message), `mae_pretraining/src/data/splits.py` (the
`dataset` label the split filters test, and two docstrings and a comment),
`mae_pretraining/configs/pretrain_mae_vitb16.yaml` (a documentation-only key, its example path
and a comment) and `clean_dataset.py` (the key of a recipe the specular cleaning does not use,
which is also a `--variant` choice, and its comment). The label is produced in `manifest.py`
and tested in `splits.py` with the same string, so the change alters no computation; the
analysis in `Code/merged/` and `extract_endotraj_mae.py` do not use these files' labels. A
manifest built before this change is not compatible; rebuild it with `build_manifest.py`.

## Changes to the analysis code

Every change is to a path, a comment, a docstring or a printed or recorded text string. No
computation was changed.

- Each script's `sys.path.insert` of a private source folder now inserts the script's own
  folder, where `fusion_survival.py` and `postrun_analyses.py` sit.
- Hard-coded result paths under a private scratch folder now write to `CPTSF_OUT`, under the
  same file names.
- The CPTS table folder is read from `CPTS_TABLES` (default `Input/cpts_tables`), and
  `build_dataset.py` and `build_cause.py` read `CPTS_RAW_DIR` or `CPTS_TABLES` and write to
  `CPTS_INPUT_DIR`, else `CPTSF_IN` (default `Input`).
- The defaults of `CPTSF_IN` and `CPTSF_FM` in `fusion_survival.py`, and of `CPTSF_OUT` in
  `merge_parts.py`, are folders under the repository root instead of private paths.
- Comments, docstrings and text strings no longer name private machines or storage, and a few
  words in them were reworded. One quoted sentence from a cited article in
  `postrun_analyses.py` (module I11) is shortened with an elision mark.
- In `Code/encoders/clean_dataset.py`, five docstring and comment passages were reworded
  (dashes, one banned word, a reference to a planning document and the words "user-approved"
  and "the audit flagged"), and the external set's name was replaced as described above.
- In the other files of `Code/encoders/`, this release removed the names of machines (two
  error messages and several comments), private repositories (comments and docstrings), a
  planning document (one error message, which now points at `Code/encoders/README.md`) and an
  internal review code (comments), and reworded one adjective in a docstring. The path parameterisation recorded in that README under "What was changed in
  these copies" was made earlier, in the previous methods repository.

## TRANSFORM MANIFEST

Source repo: Chuter-lab/EndoTraj

Transform applied: analysis scripts from Chuter-lab/EndoTraj and encoder scripts from the previous Chuter-lab/EndoTraj-Pipeline had private paths replaced by environment variables and repository-relative defaults, machine names and storage paths removed from comments and strings, and an unused diagnostic and the superseded study's scripts dropped, and the external pretraining set's name replaced by a neutral label, with no computation changed.

Tree digest (sha256): 817870607c4f06abf4d49e392d7f7d4e8755665d80cb8707b4ccaed7285e38ef

Per-file sha256 of every shipped file except this one (PROVENANCE.md cannot record its own
hash), as printed by `git ls-files -z | grep -zv '^PROVENANCE.md$' | LC_ALL=C sort -z | xargs -0 sha256sum`.
The tree digest is the sha256 of these lines.

    bac6e2a4bc732f90581904aed4920cfcc5a67cb763fa2f8dab3c600eb97eb906  .gitignore
    362a156d6abe28c72057fb2c3773154986b9c3e6c62f69353c01e827d5485ff3  CITATION.cff
    22e2432ceb3471cb972a6667e03c0a00d8c099dec93f323cd5b0f4310c4f779b  Code/encoders/01_extract_features_clean.py
    df9d322cb9b7ed4e0642388aee87118502167fe6538e81628cc45580f96c4dec  Code/encoders/07_virchow2_adv_invariant.py
    c35b6921fbc10c4d2424386f407933308ccbeb11cffc7264bd7f087b4335e050  Code/encoders/README.md
    c253ad1f18c60e715288997fa21bf8845754a6dbd7afd8f7dcf051fc1959f248  Code/encoders/clean_dataset.py
    20b5bd2a6bf5b6c736eff3bc0021c7b57b719cbda039f485d4006223bd4c94ff  Code/encoders/extract_endotraj_mae.py
    e31ff52b23408e9c3379b304583c90696d11c02caa4b6a6faf00a3bfea8f3b5d  Code/encoders/image_preproc_clean_v10.py
    0f1b9d4a17556c35d39b3c8a308551468a037906a7ea1426c6682b950d1df4ea  Code/encoders/mae_pretraining/configs/pretrain_mae_vitb16.yaml
    15ab15a69c61d848713ca8d74b03dbf15c7ef11d15285d8fd817ef1cf62da643  Code/encoders/mae_pretraining/scripts/build_manifest.py
    1b26b7a11f395e65f68ef7594b44fb8cb32493f2be7917f37770ee80beb46f00  Code/encoders/mae_pretraining/scripts/build_splits.py
    5421b452457a3bad82aea9a486ff9c22c1db1fa0f8b9d167e828b9e246e0ffa2  Code/encoders/mae_pretraining/scripts/pretrain_mae.py
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  Code/encoders/mae_pretraining/src/__init__.py
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  Code/encoders/mae_pretraining/src/data/__init__.py
    bbbc5584cffe7069df6909566701aae9d05998a7d855ac7be316972890dd157c  Code/encoders/mae_pretraining/src/data/calibration.py
    ec13a126f35599111eea64709607daadbc13f40f7e01a7764c62b1b40baa7d9f  Code/encoders/mae_pretraining/src/data/cpts_tables.py
    1c4c9ace7794594ea68c8e2d034269389851244f8fd4fe7ab7c336ac71cc849b  Code/encoders/mae_pretraining/src/data/datasets.py
    969cec71bbe5e3052c77026704577c810a5332aa05eff8b7936aab369c6bd60e  Code/encoders/mae_pretraining/src/data/manifest.py
    c7a03ce882fc96cc13c3253316ab07c8137cd53d7598eaecaa6dbcf339977910  Code/encoders/mae_pretraining/src/data/splits.py
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  Code/encoders/mae_pretraining/src/models/__init__.py
    bb29393f87a95c4bef975b233c8062810be7bb32bfb9a0f56d24180d61c0b43c  Code/encoders/mae_pretraining/src/models/mae.py
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  Code/encoders/mae_pretraining/src/utils/__init__.py
    cfe531bc7dac3b35997723597b48cc5cc746ae81ea1f5658089c658ce2a6f1f9  Code/encoders/mae_pretraining/src/utils/config.py
    fe5275f4892762bf0074429ba6804f22cd4d87ea62d30b8a6269c124eb5e3c52  Code/encoders/mae_pretraining/src/utils/run_metadata.py
    1c160cac4940b4d19e0629408ba4b3b4254dc453270e3962e4da74d993a99299  Code/encoders/mae_pretraining/src/utils/seed.py
    ebc9545784b01d72d9f2ad40fa79d2c151163d66893a32ab1f9b31ea88e31d33  Code/encoders/sprint2v2_30_contrastive_invariant.py
    5455005a9a9fa3542bee390ed5e3bc8e9869d2273c9e57a6ae8239ffc80298cd  Code/encoders/sprint2v2_31_per_visit_features.py
    ae84b06c34a4024f37c8aaf6d42bef0debc42d9a3a0aaaff6fa84222eb320238  Code/merged/attackA.py
    e609f021f52215b6a73f93f73eceef9b3a15d230c69d81b0f699eb1953fe952c  Code/merged/attackA2.py
    2e61c3ac54c003cbf8c02ff5e9d03aebccf693a849cb924eae0ca7aaac459241  Code/merged/bank_probe.py
    21b6cc89962722191355df3eefe2d461ce7c5de07ee2d98e544013ffff4e7165  Code/merged/build_cause.py
    ea3ac902204850d7b7ddc9de2f23e58ae9186f600a6ece9a5c257f6eeba5090c  Code/merged/build_dataset.py
    b560b10a4af453bef6d699029d30fbac12467ec2bb26e28c56b14b5e764abb55  Code/merged/decoupled_sweeps.py
    c90a03d23b69ca8aa15d2f9837cb4a6655891785e398847ac8ff25c8a1845cdf  Code/merged/ecd_reliability.py
    61ff17e5ad104767a9ee26bbbc5446e45bdf4515b19b165ef517295f6142f5c6  Code/merged/ecd_reliability_strata.py
    8be2858397bc41f49216a32a81fdd2187d810ff2b6d65d80dc0b0ef85a76e37e  Code/merged/ecd_removal.py
    14c6e433e463f4992b8802c308744a481b7825996e869716b7269c27b44e332a  Code/merged/fusion_survival.py
    0e075a2bd200cbd9a7cce82bf1a91b99a550f3d6c881c76240437b7a750ae6a7  Code/merged/lbo_other_arms.py
    0df1fcb454b954b71673e45e0384f0399e1ec71bfae425d0bb4403f0f0b92405  Code/merged/lbo_sweep.py
    57c74f16a398cc15bb38631dd360ed284d5b685f71812ef5a8049140b4d8b394  Code/merged/leak_recompute.py
    c6f521d0ed8ad61173ceaeaa0b1caea0169681324a69dcc69da85931cfd1d0e1  Code/merged/lso_seed_sweep.py
    01b1488fd0eaa9bebc1ba518510f27a158536eb71c8af0b5d4b3f76a0e5ec9a4  Code/merged/merge_parts.py
    a5a0964a221ad12257119d9825a8d7994d58d3084cb37ea8031e4e11631bf2ad  Code/merged/morphology_arm.py
    3c1e067c1c7881ccacd3ce38dcd68eecd74d6ab8c4a68a0113b7cd05dcaf30e6  Code/merged/morphology_arm2.py
    5e59c3b48f8bd6a6e783867dc517d7d8988b706fc09a793fecbaaa6f90b81546  Code/merged/postrun_analyses.py
    51bd5033c18dc7518157f68c6e558d0bbd61c8da7f86374af8d936f5cd20ab10  Code/merged/postrun_v3.py
    d1cd9f7eb0d9f013081ab256fe125db959a29989c184ff0d2f2df1535a4ca4ec  Code/merged/within_fold_gate.py
    b5ec8be74463be480e700629e3deef39198ba405871e616d0e4743fa2cfc3fc9  Code/run_all.sh
    47aeb50a7cd68f526cf17d17f84eddb40e0201b58d425d73914ff10e7fffcaff  LICENSE
    96caba5c2a48256282228f1100f156be5bfca8052f8347ff7f8e1ccec1fb9dd4  README.md
    c73440b30d8298b36d52b8a60db4a205e0d367f5618512d379175f079a293660  docs/number_to_script.md
    316eeef9205069a1b7699ba723751c4bda51bd3f28299cc0d08ab4f7fea858dc  requirements-encoders.txt
    7879d61d95317c94ff938ca5102c1d4e5711198c63d05bd829e7c5ac03b181b9  requirements.lock.txt
    af9c1b8979103d1123bf4bc7c5b6f852882c2f9f12a71e46c6c2b846d1f42195  requirements.txt
