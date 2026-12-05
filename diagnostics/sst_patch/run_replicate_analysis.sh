#!/bin/bash
set -Eeuo pipefail
PY=$CBOTTLE_VENV/bin/python
ROOT=$CBOTTLE_DATA
RED=$ROOT/sst_patch_code/ana_g4r8b; [ -d "$RED" ] || RED=$ROOT/sst_patch_code_ana_g4r8b
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$ROOT/rep1_v2_analysis_$STAMP
[ ! -e "$OUT" ] || { echo "refusing: $OUT exists"; exit 2; }
mkdir -p "$OUT"
echo "=== rep1_v2 analysis $STAMP RED=$RED OUT=$OUT"
echo "=== step 0 status"
( cd $ROOT/sst_patch_code/v17 && "$PY" launch_workers.py --config $ROOT/_queue_rep1/configs/rep1_v2.json --status ) || { echo "!!! rep1_v2 --status rc=$?"; exit 1; }
echo "--- step 0 ok"
echo "=== step 1 reduce $(date -u +%FT%TZ)"
[ ! -e "$OUT/reduce" ] || { echo "refusing: reduce dir exists"; exit 2; }
"$PY" "$RED/reduce_runs.py" --run-dir $ROOT/sst_patch_runs/rep1_v2 \
  --geometry $ROOT/sst_patch_inputs/hpx_geometry.npz \
  --ocean-mask-hpx $ROOT/sst_patch_inputs/hpx_ocean_mask.npz \
  --ocean-mask-1deg $ROOT/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc \
  --out-dir "$OUT/reduce" || { echo "!!! reduce rc=$?"; exit 1; }
echo "--- step 1 ok $(date -u +%FT%TZ)"
echo "=== step 2 analysis $(date -u +%FT%TZ)"
[ ! -e "$OUT/analysis" ] || { echo "refusing: analysis dir exists"; exit 2; }
"$PY" "$RED/barsugli_analysis.py" --reduce-dir "$OUT/reduce" --out-dir "$OUT/analysis" --no-smooth || { echo "!!! analysis rc=$?"; exit 1; }
echo "--- step 2 ok $(date -u +%FT%TZ)"
ls "$OUT/analysis" | head -20
echo "=== DONE $(date -u +%FT%TZ)"
