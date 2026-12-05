#!/bin/bash
# Stage 2 finish, part B: reduce, analyse, and make figures.  Run this only
# after a human has reviewed all four items printed by stage2_finish_A.sh.
set -u

Z=${STAGE2_Z:-$CBOTTLE_DATA}
VENV_ACTIVATE=${STAGE2_VENV_ACTIVATE:-$CBOTTLE_VENV/bin/activate}
APP_PYTHON=${STAGE2_PYTHON:-python}
TIMEOUT_BIN=${STAGE2_TIMEOUT:-timeout}
CODE=${STAGE2_ANALYSIS_CODE_DIR:-$Z/sst_patch_code/ana_g4r8b}
OUT=$Z/sst_patch_runs/main_v2_stage2_reduce
ANALYSIS=$Z/sst_patch_runs/main_v2_stage2_analysis
FIGURES=$Z/sst_patch_runs/main_v2_stage2_figures
EVIDENCE=$Z/sst_patch_runs/main_v2_stage2_evidence
GEOMETRY=$Z/sst_patch_inputs/hpx_geometry.npz
OCEAN_MASK_HPX=$Z/sst_patch_inputs/hpx_ocean_mask.npz
OCEAN_MASK_1DEG=$Z/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc
REDUCE_BUDGET=6664s
LOG_DIR=$EVIDENCE/finish_B_logs

fail_step() {
    step=$1
    detail=$2
    code=${3:-1}
    printf 'ERROR: %s failed: %s\n' "$step" "$detail" >&2
    exit "$code"
}

if [ ! -r "$VENV_ACTIVATE" ]; then
    fail_step activation "venv activation file is not readable: $VENV_ACTIVATE" 2
fi
# shellcheck disable=SC1090
source "$VENV_ACTIVATE"
activate_rc=$?
if [ "$activate_rc" -ne 0 ]; then
    fail_step activation "source returned exit $activate_rc" "$activate_rc"
fi

cd "$CODE"
cd_rc=$?
if [ "$cd_rc" -ne 0 ]; then
    fail_step setup "could not enter analysis code directory $CODE" "$cd_rc"
fi
mkdir -p "$LOG_DIR"
mkdir_rc=$?
if [ "$mkdir_rc" -ne 0 ]; then
    fail_step setup "could not create evidence log directory $LOG_DIR" "$mkdir_rc"
fi

if [ ! -f "$OCEAN_MASK_1DEG" ]; then
    fail_step reduce "required --ocean-mask-1deg file is missing: $OCEAN_MASK_1DEG"
fi

REDUCE_LOG=$LOG_DIR/reduce.txt
ANALYSIS_LOG=$LOG_DIR/analysis.txt
FIGURES_LOG=$LOG_DIR/figures.txt

printf '== reduce (budget %s, approximately 1.85 h)\n' "$REDUCE_BUDGET"
"$TIMEOUT_BIN" "$REDUCE_BUDGET" "$APP_PYTHON" reduce_runs.py \
  --run-dir         "$Z/sst_patch_runs/main_v2" \
  --geometry        "$GEOMETRY" \
  --ocean-mask-hpx  "$OCEAN_MASK_HPX" \
  --ocean-mask-1deg "$OCEAN_MASK_1DEG" \
  --out-dir         "$OUT" >"$REDUCE_LOG" 2>&1
reduce_rc=$?
cat "$REDUCE_LOG"
cat_rc=$?
if [ "$cat_rc" -ne 0 ]; then
    fail_step reduce "could not display log $REDUCE_LOG" "$cat_rc"
fi
if [ "$reduce_rc" -eq 124 ]; then
    fail_step reduce "exceeded the $REDUCE_BUDGET budget" "$reduce_rc"
fi
if [ "$reduce_rc" -ne 0 ]; then
    fail_step reduce "reduce_runs.py returned exit $reduce_rc" "$reduce_rc"
fi
if ! grep -Fq 'zero-perturbation check: pass' "$REDUCE_LOG"; then
    fail_step reduce "output lacks required 'zero-perturbation check: pass'"
fi
if grep -Fq 'season not computed' "$REDUCE_LOG"; then
    fail_step reduce "output contains 'season not computed'; investigate manually"
fi

printf '== analysis\n'
"$APP_PYTHON" barsugli_analysis.py \
  --reduce-dir "$OUT" \
  --out-dir "$ANALYSIS" >"$ANALYSIS_LOG" 2>&1
analysis_rc=$?
cat "$ANALYSIS_LOG"
cat_rc=$?
if [ "$cat_rc" -ne 0 ]; then
    fail_step analysis "could not display log $ANALYSIS_LOG" "$cat_rc"
fi
if [ "$analysis_rc" -ne 0 ]; then
    fail_step analysis "barsugli_analysis.py returned exit $analysis_rc" "$analysis_rc"
fi
if grep -Fq 'season not computed' "$ANALYSIS_LOG"; then
    fail_step analysis "output contains 'season not computed'; investigate manually"
fi

printf '== figures\n'
"$APP_PYTHON" make_figures.py \
  --reduce-dir "$OUT" \
  --analysis-dir "$ANALYSIS" \
  --geometry "$GEOMETRY" \
  --mask-nc "$OCEAN_MASK_1DEG" \
  --out-dir "$FIGURES" >"$FIGURES_LOG" 2>&1
figures_rc=$?
cat "$FIGURES_LOG"
cat_rc=$?
if [ "$cat_rc" -ne 0 ]; then
    fail_step figures "could not display log $FIGURES_LOG" "$cat_rc"
fi
if [ "$figures_rc" -ne 0 ]; then
    fail_step figures "make_figures.py returned exit $figures_rc" "$figures_rc"
fi
if grep -Fq 'season not computed' "$FIGURES_LOG"; then
    fail_step figures "output contains 'season not computed'; investigate manually"
fi

printf 'finish B complete: reduce=%s analysis=%s figures=%s\n' "$OUT" "$ANALYSIS" "$FIGURES"
