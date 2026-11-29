#!/usr/bin/env bash
# Reproduce every analysis output behind the paper's numbers, in dependency order.
#
# Set these before running (see README.md):
#   CPTS_TABLES  folder of pipe-delimited CPTS release tables ("Data Tables - Text Files")
#   CPTSF_FM     folder holding the four fm_pervisit_*_features_v10.parquet embedding tables
#   CPTSF_IN     where the eye-level tables are written and read (default Input/)
#   CPTSF_OUT    where every result JSON is written (default Output/)
#   PY           python interpreter of the pinned environment (default python3)
#
# Order matters. postrun_analyses.py and postrun_v3.py read the main run's
# fusion_results.json (and take their CV repeat count from it, falling back to 5 without
# warning if it cannot be read). morphology_arm2.py adds strata to the morphology_arm.json
# written by morphology_arm.py, attackA2.py adds to the attackA.json written by attackA.py,
# merge_parts.py assembles the twelve module files, and postrun_v3.py reads the merged
# postrun_analyses.json (its combined p-value, module N11, silently drops the components it
# cannot find). Apart from those, the configurations write distinct files. Run in this order
# the script takes several days of CPU; respecting the dependencies above, the steps can be
# run in parallel (the release check ran one cluster job per step).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-python3}"
: "${CPTS_TABLES:?set CPTS_TABLES to the CPTS release table folder}"
: "${CPTSF_FM:?set CPTSF_FM to the embedding table folder}"
export CPTSF_IN="${CPTSF_IN:-$ROOT/Input}"
export CPTSF_OUT="${CPTSF_OUT:-$ROOT/Output}"
export CPTS_INPUT_DIR="$CPTSF_IN"
export CPTS_TABLES CPTSF_FM
mkdir -p "$CPTSF_IN" "$CPTSF_OUT/parts" "$CPTSF_OUT/logs"
cd "$HERE/merged"
# run <log-name> <command...>: run one step and keep its output in $CPTSF_OUT/logs/
run() { local n="$1"; shift; "$@" 2>&1 | tee "$CPTSF_OUT/logs/$n.log"; }
# Thread counts as in the original run: the scripts that import fusion_survival.py first ran
# with no cap (all logical CPUs of a 32-thread server); postrun_analyses.py and postrun_v3.py
# set 4 themselves when the variables are unset. Exact last bits depend on matching these.
THREADS_MAIN="${THREADS_MAIN:-32}"
tm() { OPENBLAS_NUM_THREADS=$THREADS_MAIN OMP_NUM_THREADS=$THREADS_MAIN MKL_NUM_THREADS=$THREADS_MAIN "$@"; }
tp() { OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$@"; }
EMB4=Virchow2,Contrastive,Virchow2AdvInv,EndoTrajMAE

# 1. Eye-level tables from the public release
run build_dataset tm "$PY" build_dataset.py
run build_cause tm "$PY" build_cause.py

# 2. Main analysis (all arms, both designs, all-cause failure and rejection, 20 CV repeats)
run fusion_survival tm "$PY" fusion_survival.py --embeddings "$EMB4" --n_repeats 20
#    Primary-donor-failure endpoint, its own output file
run fusion_primary20 tm "$PY" fusion_survival.py --designs A --endpoints primary --embeddings "$EMB4" --n_repeats 20 \
    --out "$CPTSF_OUT/fusion_results_primary20.json"
#    The same two analyses at five CV repeats: the environment check of Methods 2.9 and the
#    lower-repeat primary-donor-failure values quoted in Discussion 4.3
run fusion_env5 tm "$PY" fusion_survival.py --primary_only --embeddings Virchow2,Contrastive,Virchow2AdvInv --n_repeats 5 \
    --out "$CPTSF_OUT/fusion_results_env5.json"
run fusion_primary5 tm "$PY" fusion_survival.py --designs A --endpoints primary --embeddings EndoTrajMAE --n_repeats 5 \
    --out "$CPTSF_OUT/fusion_results_primary5.json"

# 3. Post-run modules, adversarially-invariant arm, one process per module, then the merge
for M in I1 I2 I3 I4 I5 I6 I7 I8 I10 I11 GATE PU6; do
  run postrun_analyses_$M tp "$PY" postrun_analyses.py --emb Virchow2AdvInv --only "$M" --out "$CPTSF_OUT/parts/$M.json"
done
run merge_parts tp "$PY" merge_parts.py
#    The same modules the paper reports for the in-domain arm
for M in I4 I5 I6 I8 I10; do
  run postrun_analyses_mae_$M tp "$PY" postrun_analyses.py --emb EndoTrajMAE --only "$M" --out "$CPTSF_OUT/postrun_${M}_mae.json"
done
#    After the merge: postrun_v3.py reads postrun_analyses.json
run postrun_v3 tp "$PY" postrun_v3.py --emb Virchow2AdvInv --out "$CPTSF_OUT/postrun_v3.json"
run postrun_v3_mae tp "$PY" postrun_v3.py --emb EndoTrajMAE --out "$CPTSF_OUT/postrun_v3_mae.json"

# 4. Seed sweeps, eye-bank hold-out, grading arm and the other analyses on the embedding tables
run lso_seed_sweep tm "$PY" lso_seed_sweep.py
run decoupled_sweeps tm "$PY" decoupled_sweeps.py
run lbo_sweep tm "$PY" lbo_sweep.py
run lbo_other_arms tm "$PY" lbo_other_arms.py
run morphology_arm tm "$PY" morphology_arm.py
run morphology_arm2 tm "$PY" morphology_arm2.py          # after morphology_arm.py
run ecd_removal tm "$PY" ecd_removal.py
run bank_probe tm "$PY" bank_probe.py
run within_fold_gate tm "$PY" within_fold_gate.py
run leak_recompute tm "$PY" leak_recompute.py
run attackA tm "$PY" attackA.py
run attackA2 tm "$PY" attackA2.py                 # after attackA.py

# 5. Endothelial cell-density reading agreement (release tables only)
run ecd_reliability tm "$PY" ecd_reliability.py
run ecd_reliability_strata tm "$PY" ecd_reliability_strata.py "$CPTSF_OUT/ecd_reliability_strata.json"

# 6. Several steps record a failed stratum or arm as an "error" entry and carry on, so a run
#    can finish while missing results. Refuse to report success if any output holds one.
if grep -l '"error"' "$CPTSF_OUT"/*.json "$CPTSF_OUT"/parts/*.json 2>/dev/null; then
  echo "the files above hold an \"error\" entry; inspect them before using any output" >&2
  exit 1
fi
#    A stratum whose positive control fails, or whose grouping column is absent, is skipped
#    and recorded nowhere, so check the logs too.
if grep -l -E 'CONTROL FAILED|absent, skipped' "$CPTSF_OUT"/logs/*.log; then
  echo "the logs above report a failed control or a skipped stratum" >&2
  exit 1
fi
echo "all steps finished with no recorded error"
