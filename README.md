# EndoTraj-Pipeline

Analysis code for

> Chuter B, Joe C, Jablonski MM, Gensheimer WG. Donor endothelial grading and specular images
> did not measurably improve graft-failure prediction over a clinical reference in the Cornea
> Preservation Time Study. *Front. Med.* 2026;13:1993740.
> [doi:10.3389/fmed.2026.1993740](https://doi.org/10.3389/fmed.2026.1993740)

Version 1.0.0 of this code is archived at Zenodo:
[doi:10.5281/zenodo.24651487](https://doi.org/10.5281/zenodo.24651487).

The study asks whether the eye bank's recorded morphology grading of a donor cornea, or a
learned representation of the donor specular image, adds prognostic information about
endothelial keratoplasty graft failure beyond a clinical reference model that already holds
two measured donor endothelial cell densities. Five arms (the eleven recorded grades and four
frozen image representations) are appended to the same clinical reference and scored on
identical folds against one decision rule.

This repository holds the code that computed the paper's numbers from the trial data, for
its tables, figures, supplementary tables and results text, with the exceptions listed under
"Where each reported number comes from" below. It holds no data.

## Result

On 931 eyes with 69 all-cause graft failures, the clinical reference reaches a concordance of
0.686 under patient-grouped cross-validation. The grading did not improve on it in any of six
validation strata, and no image representation improved on it under the paper's decision
rule. Two in-domain intervals exclude zero at the default fold seed (leave-site-out and
leave-eye-bank-out), and neither held up under the sensitivity checks of the paper's Section
3.7. For the reading center's six-month endothelial cell density on 770 eyes, three of the
four image representations improved on the clinical reference (Virchow2 and the in-domain
encoder each ΔR2 +0.028, for Virchow2 95% CI +0.004 to +0.053) and the grading made it worse.
The eye bank's repeat count of the same cornea agreed with its first count at r = 0.73.

## Data

Nothing derived from the trial is in this repository. The analysis uses the public release of
the Cornea Preservation Time Study (CPTS, ClinicalTrials.gov NCT01537393).

- Protocol tables, from the Jaeb Center for Health Research,
  <https://public.jaeb.org/cpts/stdy/203>
- Specular microscopy image set, from the Case Western Reserve University reading center,
  <https://case.edu/medicine/ophthalmology/research/clinical-research/cornea-preservation-time-study-cpts-public-specular-microscopy-image-set>

The scripts read the release's pipe-delimited tables (the folder named
`Data Tables - Text Files`) through the environment variable `CPTS_TABLES`.

### What is not released, and what that means for a rerun

- **No data of any kind.** No images, no embedding tables, no per-eye predictions, no
  intermediate tables and no model weights.
- **EndoTrajMAE weights.** The in-domain encoder was pretrained partly on an external specular
  image set. Its weights are pending written permission from that set's providers and are not
  released. The script that extracted the in-domain table is reconstructed in
  `Code/encoders/extract_endotraj_mae.py` and verified to reproduce that table (see
  `Code/encoders/README.md`).
- **Virchow2.** Virchow2 is a gated model (`paige-ai/Virchow2` on the Hugging Face hub,
  CC-BY-NC-ND-4.0). A user needs their own approved access to it.
- **The Virchow2AdvInv adapter** is not released. `Code/encoders/07_virchow2_adv_invariant.py`
  trains a new one, with the limits set out in `Code/encoders/README.md`.

What this means for a rerun. From the public release tables alone, `build_dataset.py`,
`build_cause.py` and the two `ecd_reliability` scripts reproduce the eye-level tables, Table
8, the reading counts of Section 2.4, Supplementary Table S8 and the release rows of
Supplementary Table S1. Everything else needs the embedding tables as well, including the
arms that use no image. The 931-eye analysis cohort is the set of eyes with a donor image,
formed by joining the eye-level table to an embedding table, and the grading arm, the
reference concordance and the sweeps build that cohort from the in-domain table. The
DINOv2-S and Virchow2 tables can be regenerated from cleaned images with the scripts in
`Code/encoders/`, and the in-domain table only by someone holding its weights. The
image-cleaning step is `Code/encoders/clean_dataset.py`, but the published tables were built
from a cleaned image set that mixed versions of that step (see `Code/encoders/README.md`).

## Layout

    Code/merged/      the analyses behind the reported numbers
    Code/encoders/    the image-cleaning step, the scripts that produced the four
                      embedding tables and the in-domain encoder's pretraining code
                      (mae_pretraining/), with their own README
    Code/run_all.sh   the order in which the analyses run, with their exact arguments
    docs/number_to_script.md   each reported number, the script that writes it and where
    requirements.txt           pinned analysis environment (Python 3.9)
    requirements-encoders.txt  packages for the GPU extraction scripts
    PROVENANCE.md     where this code came from and how it was changed for release

### Code/merged

| Script | Writes | Role |
|---|---|---|
| `build_dataset.py` | `cpts_eye_survival.parquet` (and a `.csv` copy), `dataset_summary.json`, all in `CPTSF_IN` | eye-level table from the release (1,330 eyes) with covariates, endpoints, site and eye bank |
| `build_cause.py` | `cpts_fail_cause.parquet` (in `CPTSF_IN`) | adjudicated failure cause per failed eye |
| `fusion_survival.py` | `fusion_results.json` | the main analysis: four image arms, two designs, all-cause failure and rejection, six strata, elastic-net Cox and random survival forest, cluster bootstrap, site and cell-density probes |
| `postrun_analyses.py` | one file per module (module I11 also writes `matched_protocol_reference.json`) | reduction ladder, harmonization, incremental statistics (Uno C, IPCW AUC, IDI, calibration), cause-specific endpoints, block-priority lasso, device attribution, matched-protocol anchor, detectable effect |
| `merge_parts.py` | `postrun_analyses.json` | merges the per-module files and refuses an incomplete merge |
| `postrun_v3.py` | `postrun_v3.json`, `postrun_v3_mae.json` | site fingerprinting of the risk axis, linear guard, within-site strata, refit-aware bootstrap, random projection, inverse-probability weighting |
| `morphology_arm.py`, `morphology_arm2.py` | `morphology_arm.json` | the eleven recorded grades as the fifth arm; the first script writes three strata and the second adds the other three to the same file |
| `decoupled_sweeps.py` | `decoupled_sweeps.json` | twenty-seed leave-site-out and leave-eye-bank-out sweeps against a random projection, fold and bootstrap seeds decoupled |
| `lso_seed_sweep.py` | `lso_seed_sweep.json` | the same leave-site-out sweep with the two seeds shared; no reported number, kept because Supplementary Table S3 notes how its counts differ |
| `lbo_sweep.py`, `lbo_other_arms.py` | `lbo_sweep.json`, `lbo_other_arms.json` | leave-eye-bank-out stratum |
| `within_fold_gate.py` | `within_fold_gate.json` | within-fold increments with fold-to-fold standard errors |
| `ecd_removal.py` | `ecd_removal.json` | removing donor cell density from the reference |
| `leak_recompute.py` | `leak_fraction.json` | the share of held-out eyes whose eye bank stays in training |
| `bank_probe.py` | `bank_probe.json` | eye bank recovery from each embedding; no reported number |
| `attackA.py`, `attackA2.py` | `attackA.json` | grade distributions and entropy, and six-month cell density for all five arms; the second script adds to the first one's file |
| `ecd_reliability.py`, `ecd_reliability_strata.py` | `ecd_reliability.json`, `ecd_reliability_strata.json` | agreement between repeated cell-density readings on the 1,330-eye release |

The figures are produced from these scripts' outputs. The figure-drawing code is not part of
this release.

## Environment

    python3.9 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt

`requirements.txt` pins the packages the analysis imports, and `requirements.lock.txt` is the
full `pip freeze` of the environment the release check below ran in (Python 3.9.21).

## Running it

    export CPTS_TABLES="/path/to/CPTS/Protocol/Data Tables - Text Files"
    export CPTSF_FM=/path/to/embedding_tables        # the four fm_pervisit_*_v10.parquet
    export CPTSF_IN=$PWD/Input                        # eye-level tables are written here
    export CPTSF_OUT=$PWD/Output                      # every result JSON is written here
    bash Code/run_all.sh

`run_all.sh` requires `CPTS_TABLES` and `CPTSF_FM`, and writes each step's log to
`$CPTSF_OUT/logs/`. `CPTSF_IN` and `CPTSF_OUT` default to `Input/` and `Output/` under the
repository root, which `.gitignore` keeps out of commits. A script run on its own reads the
same variables, with defaults under the repository root (`Input/`, `Input/fm/`, `Output/`,
`Input/cpts_tables/`), except that `ecd_reliability_strata.py` writes to the path given as its
argument (else the current folder). Set them explicitly.

`run_all.sh` sets the linear-algebra thread count per step, as the original run had it
(`THREADS_MAIN`, default 32, for every step except the post-run steps, which run at 4); see
Release check below. Run sequentially this takes several days of CPU. The comment at the top of
`run_all.sh` gives the order the steps depend on. `postrun_analyses.py` and `postrun_v3.py` read
the main run's `fusion_results.json` (and take their repeat count from it, falling back to 5
without warning if it cannot be read), `postrun_v3.py` also reads the merged
`postrun_analyses.json`, and `morphology_arm2.py`, `attackA2.py` and `merge_parts.py` each need
an earlier step's file. Within those constraints the steps can run in parallel. The two main-run
configurations at twenty repeats dominate.

Some steps record a failed arm or stratum as an `"error"` entry and carry on, and the grading
and sweep scripts print `CONTROL FAILED` and skip a stratum whose positive control (its clinical
reference concordance against the published value) fails. `run_all.sh` ends by refusing success
if any output holds an `"error"` entry or any step's log reports a failed control.

`postrun_analyses.py` and `postrun_v3.py` default their output to the same file name for
every embedding. Pass `--out` as `run_all.sh` does, or a second embedding overwrites the
first.

## Where each reported number comes from

`docs/number_to_script.md` lists every number reported in the article, 943 in all across
Tables 1 to 8, Figures 1 to 3, Supplementary Tables S1 to S9, Supplementary Figures S1 and
S2 and the results text, with the script that computes it, the output file and the key
inside that file. The table below summarizes it.

| Reported | Script | Output |
|---|---|---|
| Table 1, Table 2 (image arms), Table 4, Table 5, Figures 2 and 3 and the counts in the Figure 1 schematic, Supplementary Table S5, Supplementary Table S7, rejection and Design B results | `fusion_survival.py` | `fusion_results.json` |
| Table 1 and Table 2 grading rows | `morphology_arm.py`, `morphology_arm2.py` | `morphology_arm.json` |
| Table 2 leave-eye-bank-out column (image arms) | `lbo_sweep.py`, `lbo_other_arms.py` | `lbo_sweep.json`, `lbo_other_arms.json` |
| Table 3 (six-month cell density) | `attackA.py`, `attackA2.py` | `attackA.json` |
| Supplementary Table S4 and the grade distributions in Section 3.2 | `attackA.py` | `attackA.json` |
| Table 6, Table 7, Uno C and IPCW AUC (Section 3.6), detectable effect (Section 2.7.3), block-priority lasso, matched-protocol anchor, selection (Section 4.9) | `postrun_analyses.py` (merged by `merge_parts.py`) | `postrun_analyses.json`, `postrun_*_mae.json` |
| Refit-aware interval, centering and ComBat, within-site checks, risk-axis site loading, inverse-probability weighting, Supplementary Table S6 | `postrun_v3.py`, `postrun_analyses.py` | `postrun_v3*.json`, `postrun_analyses.json` |
| Seed sweeps (14 and 16 of 20, 10 and 19 of 20), Supplementary Table S3, Supplementary Figure S1 | `decoupled_sweeps.py` | `decoupled_sweeps.json` |
| Supplementary Table S2 (within-fold increments, block-priority increments, conditional permutation p) | `within_fold_gate.py`, `postrun_analyses.py`, `fusion_survival.py --endpoints primary` | `within_fold_gate.json`, `postrun_analyses.json`, `postrun_I8_mae.json`, `fusion_results_primary20.json` |
| Removing donor cell density (Section 3.3) | `ecd_removal.py` | `ecd_removal.json` |
| Share of held-out eyes whose bank is in training (70.2%) | `leak_recompute.py` | `leak_fraction.json` |
| Supplementary Table S9 and the primary-donor-failure values (Section 4.3) | `fusion_survival.py --endpoints primary` | `fusion_results_primary20.json`, `fusion_results_primary5.json` |
| Environment check (Section 2.9) | `fusion_survival.py --primary_only --n_repeats 5` | `fusion_results_env5.json` |
| Table 8, Section 2.4 reading counts, Supplementary Table S8 | `ecd_reliability_strata.py`, `ecd_reliability.py` | `ecd_reliability_strata.json`, `ecd_reliability.json` |
| Supplementary Table S1 | `build_dataset.py`, `ecd_reliability_strata.py`, `fusion_survival.py` | `dataset_summary.json` and the two above |

A handful of reported values are arithmetic done in the text on these outputs rather than
written by a script. They are the exact McNemar p-values of Sections 3.7.2 and 3.7.4 (from the
pass and fail counts in `decoupled_sweeps.json`), the in-domain combination p of 0.037 in
the note to Supplementary Table S6, the attenuation factor and the corrected hazard ratio of
Section 4.9, the interval-width ratios of Section 3.2, the probe ratios of Section 3.10, and
percentages and medians formed from counts in the outputs. The pretraining-corpus counts of
Section 2.5 come from the encoder pretraining code in `Code/encoders/mae_pretraining/`, which
was not rerun for this release, and the adapter training-set counts of Section 2.5 (6,689 and
2,959 images) are read by `Code/encoders/07_virchow2_adv_invariant.py` at run time.
`docs/number_to_script.md` lists each one.

## Release check

The release check reran this repository from a fresh clone, in the pinned environment of
`requirements.lock.txt` (Python 3.9.21), on the lab analysis server, with every path set
explicitly. It read the public CPTS release tables and the four embedding tables the analysis
used (their md5 checksums are in `Code/encoders/README.md`), and compared every numeric value
of every output with the output behind the published numbers.

- **Eye-level tables.** `build_dataset.py` and `build_cause.py`, run on the public release
  tables, reproduced the two eye-level tables the analysis read. Every value of
  `cpts_eye_survival.parquet` (1,330 eyes, 29 columns) and of `cpts_fail_cause.parquet` (83
  failed eyes, once rows are ordered by participant and eye) is identical.
  `dataset_summary.json` matches in every field except a census of checkbox-coded columns,
  which counts every table in the folder it is given; the folder used here holds three tables
  more than the one used originally.
- **Every analysis output.** Every numeric value of every output file, from the embedding
  tables onward and from the cell-density reading scripts, was compared bit for bit with the
  output behind the published numbers. Of 5,776 values in 23 output files, 5,695 are identical
  and 7 differ only in their last binary digit. The other 74 are described under "Known
  reference artefacts and machine precision" below. They are 25 last-bit differences that
  depend on the machine, one reference value produced by an earlier run order, and 48 numeric
  reference values that no surviving script writes. The table below gives the count per file.
- **The values that differ in their last digit.** These 7 values differ by at most 2.2e-16,
  and none changes a printed digit. They are random-forest R² values (six from the
  cell-density recovery probe in `fusion_survival.py` and one from the hard-site recovery in
  `postrun_v3.py` module N16). Those forests are fixed at four worker threads and add their
  trees' predictions in the order the threads finish, so their last bit varies from run to
  run. The release check treats them as reproduced exactly.
- **Runs with no deposited reference.** The environment check of Section 2.9 reproduced its
  printed values (reference concordance 0.6880; increments +0.0104, +0.0219, +0.0247), and the
  lower-repeat primary-donor-failure values of Section 4.3 reproduced theirs (-0.007 and
  +0.052).

| Output file | Numeric values compared | Bit-exact | Differing |
|---|---|---|---|
| `fusion_results.json` | 1732 | 1729 | 3 |
| `fusion_results_primary20.json` | 660 | 657 | 3 |
| `postrun_analyses.json` | 960 | 960 | 0 |
| `postrun_I4_mae.json` | 16 | 16 | 0 |
| `postrun_I5_mae.json` | 48 | 48 | 0 |
| `postrun_I6_mae.json` | 105 | 105 | 0 |
| `postrun_I8_mae.json` | 36 | 36 | 0 |
| `postrun_I10_mae.json` | 18 | 18 | 0 |
| `postrun_v3.json` | 58 | 57 | 1 |
| `postrun_v3_mae.json` | 62 | 61 | 1 |
| `decoupled_sweeps.json` | 480 | 480 | 0 |
| `lso_seed_sweep.json` | 280 | 280 | 0 |
| `lbo_sweep.json` | 560 | 560 | 0 |
| `lbo_other_arms.json` | 18 | 18 | 0 |
| `morphology_arm.json` | 36 | 36 | 0 |
| `ecd_removal.json` | 17 | 17 | 0 |
| `bank_probe.json` | 48 | 48 | 0 |
| `within_fold_gate.json` | 132 | 84 | 48 |
| `leak_fraction.json` | 6 | 6 | 0 |
| `attackA.json` | 105 | 105 | 0 |
| `matched_protocol_reference.json` | 8 | 8 | 0 |
| `ecd_reliability.json` | 26 | 26 | 0 |
| `ecd_reliability_strata.json` | 365 | 340 | 25 |
| all files | 5776 | 5695 | 81 |

The table counts the numeric values (numbers, not booleans or text) present in each reference
file, excluding its `meta` block of run settings and timings. In `postrun_v3.json` four
further values, the two N11 components that the reference records as null in `components` and
leaves out of `p_values_used`, are numeric in both places in the rerun; they belong to the
run-order artefact described next.

### Known reference artefacts and machine precision

Three parts of the reference outputs are not reproduced bit for bit by the shipped code. None
changes a published number.

- The 25 Pearson correlations of `ecd_reliability_strata.py` (Table 8, Supplementary Table S8
  and Section 3.14), computed by `numpy.corrcoef`, differ from the reference by at most
  1.4e-15. Two runs on the release-check machine are byte-identical; the reference was
  computed on a different machine, and a run on a third machine differs from both in the same
  last bits. Every printed value agrees.
- `postrun_v3.json` (adversarially-invariant arm), module N11, combined p-value. The reference
  holds 0.222, computed when that file was written before the merged `postrun_analyses.json`
  existed, so two of its components were missing (they are recorded as null). Run in the order
  of `Code/run_all.sh` the components are present and it gives 0.031. The combined p-value the
  paper reports (0.029, Supplementary Table S6) comes from the in-domain arm's file,
  `postrun_v3_mae.json`, and reproduces exactly.
- `within_fold_gate.json` in the reference also holds six t-distribution fields per leg
  (`t_crit_iid`, `t_crit_repeat`, `iid_lower_t`, `repeat_clustered_lower_t`, `iid_met_t`,
  `repeat_clustered_met_t`) written by a version of `within_fold_gate.py` that no longer
  exists. Over the 12 legs these are 48 numeric values (the two `*_met_t` fields are booleans
  and not counted). The shipped script writes the other nine fields of each leg, which
  reproduce exactly and are the ones Supplementary Table S2 reports.

### Thread count

The original analysis ran with no cap on linear-algebra threads, so its BLAS used all 32
logical CPUs of the analysis server, and the summation order of a threaded reduction depends
on the thread count. Run on 4 pinned cores instead, the main analysis reproduced 1,700 of the
1,732 values of `fusion_results.json` and moved five printed values by one to three units in
their last digit (the moved increments stay inside their published intervals). Every step
except the post-run steps was therefore rerun with `OPENBLAS_NUM_THREADS=32` on the full
machine. `postrun_analyses.py` and `postrun_v3.py` set their own thread count to 4 when the
variables are unset, and were rerun that way. `Code/run_all.sh` sets the thread variables per
step accordingly (`THREADS_MAIN`, default 32, and 4 for the post-run steps); on a machine with
a different core count or BLAS build the last bits can differ.

### Images to embeddings

The four embedding tables are inputs to the checks above. For the
in-domain arm, `Code/encoders/extract_endotraj_mae.py` regenerated all 6,689 rows of its
table from the cleaned images with the original checkpoint, to a largest absolute difference
of 6.7e-6. For the DINOv2-S arm the check regenerated the 931 donor-image features from the
public images; 716 agree with the published table and 215 do not, because the published
table was built from images cleaned with a mixture of versions of the cleaning step
(`Code/encoders/README.md`). Run on those regenerated features, the DINOv2-S arm's increments
are not the published values but lie within the published intervals in each of the five
strata that run covers. Under patient-grouped cross-validation the regenerated run gives
ΔC +0.035 (95% CI -0.013 to +0.085) against the published +0.014 (95% CI -0.029 to +0.058).

## Release gates

**Data in the commit.** The commit was made from a clean clone with the CPTS tables, the rebuilt
eye-level tables, the embedding tables and every result file present under `Input/` and
`Output/`, as they sit in a real run. `git add -A --dry-run`, run on the tree before its first
commit, printed the 55 lines below, and the 63 staged data and result files were all ignored.

    add '.gitignore'
    add 'CITATION.cff'
    add 'Code/encoders/01_extract_features_clean.py'
    add 'Code/encoders/07_virchow2_adv_invariant.py'
    add 'Code/encoders/README.md'
    add 'Code/encoders/clean_dataset.py'
    add 'Code/encoders/extract_endotraj_mae.py'
    add 'Code/encoders/image_preproc_clean_v10.py'
    add 'Code/encoders/mae_pretraining/configs/pretrain_mae_vitb16.yaml'
    add 'Code/encoders/mae_pretraining/scripts/build_manifest.py'
    add 'Code/encoders/mae_pretraining/scripts/build_splits.py'
    add 'Code/encoders/mae_pretraining/scripts/pretrain_mae.py'
    add 'Code/encoders/mae_pretraining/src/__init__.py'
    add 'Code/encoders/mae_pretraining/src/data/__init__.py'
    add 'Code/encoders/mae_pretraining/src/data/calibration.py'
    add 'Code/encoders/mae_pretraining/src/data/cpts_tables.py'
    add 'Code/encoders/mae_pretraining/src/data/datasets.py'
    add 'Code/encoders/mae_pretraining/src/data/manifest.py'
    add 'Code/encoders/mae_pretraining/src/data/splits.py'
    add 'Code/encoders/mae_pretraining/src/models/__init__.py'
    add 'Code/encoders/mae_pretraining/src/models/mae.py'
    add 'Code/encoders/mae_pretraining/src/utils/__init__.py'
    add 'Code/encoders/mae_pretraining/src/utils/config.py'
    add 'Code/encoders/mae_pretraining/src/utils/run_metadata.py'
    add 'Code/encoders/mae_pretraining/src/utils/seed.py'
    add 'Code/encoders/sprint2v2_30_contrastive_invariant.py'
    add 'Code/encoders/sprint2v2_31_per_visit_features.py'
    add 'Code/merged/attackA.py'
    add 'Code/merged/attackA2.py'
    add 'Code/merged/bank_probe.py'
    add 'Code/merged/build_cause.py'
    add 'Code/merged/build_dataset.py'
    add 'Code/merged/decoupled_sweeps.py'
    add 'Code/merged/ecd_reliability.py'
    add 'Code/merged/ecd_reliability_strata.py'
    add 'Code/merged/ecd_removal.py'
    add 'Code/merged/fusion_survival.py'
    add 'Code/merged/lbo_other_arms.py'
    add 'Code/merged/lbo_sweep.py'
    add 'Code/merged/leak_recompute.py'
    add 'Code/merged/lso_seed_sweep.py'
    add 'Code/merged/merge_parts.py'
    add 'Code/merged/morphology_arm.py'
    add 'Code/merged/morphology_arm2.py'
    add 'Code/merged/postrun_analyses.py'
    add 'Code/merged/postrun_v3.py'
    add 'Code/merged/within_fold_gate.py'
    add 'Code/run_all.sh'
    add 'LICENSE'
    add 'PROVENANCE.md'
    add 'README.md'
    add 'docs/number_to_script.md'
    add 'requirements-encoders.txt'
    add 'requirements.lock.txt'
    add 'requirements.txt'

No data, image, weight, credential or result file is in the list.

**Disjoint outputs.** Four configurations of `fusion_survival.py` (main, primary-donor endpoint
at 20 and at 5 repeats, environment check) and two embeddings for each post-run script change
the analysed arm, endpoint or cohort. Every result path in `Code/merged/` is either a fixed file
name or the `--out` argument, and `run_all.sh` gives each configuration its own `--out`. Three
steps deliberately extend an earlier step's file (`morphology_arm2.py` adds strata to
`morphology_arm.json`, `attackA2.py` adds to `attackA.json`) or assemble one (`merge_parts.py`
writes `postrun_analyses.json` from the module files), and `run_all.sh` orders each after the
step it depends on. Module I11 of `postrun_analyses.py` also writes
`matched_protocol_reference.json`. The release check ran each configuration as its own job, each
writing only its own file.

**Closure under import.** The lab's closure checker (`methods_closure.py`, selftest 13 of 13)
checked the 55 intra-repository imports of the 43 Python files and found none unresolved. It
lists as third-party the first-imported names numpy, pandas, PIL, sklearn, sksurv, timm, torch,
torchvision and yaml; these, and the other third-party packages the code imports (scipy,
lifelines, cv2, h5py, matplotlib), are in the requirements files. Separately, every import
executed at module load in every file under `Code/merged/` was resolved with the pinned
interpreter (Python 3.9.21), each file's own folder first on the path as each script arranges
for itself, and all 187 resolved; with `fusion_survival.py` removed the same check reported 29
unresolved, so it can fail. The imports in `Code/encoders/` that reach outside the folder sit
inside functions that the extraction paths do not call.

**Text and identity scan.** The tree and the commit were scanned for credentials, tokens,
email addresses, machine names, absolute paths and patient-level rows, and for wording the
lab's style check rejects. The only commit author is a GitHub noreply address.

## Related repositories

This is the public methods repository of a four-repository study. The other three are private
working repositories.

- `Chuter-lab/EndoTraj`, the analysis repository where this code was developed and run
- `Chuter-lab/EndoTraj-manuscript`, the manuscript and its submission package
- `Chuter-lab/EndoTraj-FigTable`, the figure and table generation that reads this code's outputs

## License and citation

MIT, see `LICENSE`. Please cite the article above; `CITATION.cff` carries the metadata.

## Attribution

Lead developer: Dr. Benton Chuter, MD, MS
