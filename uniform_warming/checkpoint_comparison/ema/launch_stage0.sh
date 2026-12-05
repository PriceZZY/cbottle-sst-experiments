#!/usr/bin/env bash
# EMA stage 0 on env-cess (after the 5b smoke has released the GPU):  ssh env-cess 'bash -s' < launch_stage0.sh
# Two short runs of the unchanged 10/19 run_pair.py (first 16 times, --check): root_shipped (calendar flag False, as on HF)
# and root_legacy (flag True; every other zip member byte-identical), then the diurnal-phase diagnostic on both.
set -euo pipefail
W=$CBOTTLE_WORK/aimip_p4_20261019
E=$CBOTTLE_WORK/ema_20261028
PY=$CBOTTLE_PYTHON
test "$(sha256sum "$W/code/run_pair.py" | cut -d' ' -f1)" = 5ab1ee32c05d4f6515de05e690bc42e613f31c758a5c856f2023065e55c774a9
for cfg in shipped legacy; do test ! -e "$E/runs/stage0_$cfg"; done
test ! -e "$E/diag/diurnal_stage0.json"
mkdir -p "$E/runs" "$E/logs"
free=$("$PY" -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))" 2>/dev/null)
test "$free" -ge 40 || { echo "GPU free ${free} GiB < 40: another job is on the card"; exit 7; }
cd "$W/code"
nohup setsid bash -c '
  set -u; rc=0
  for cfg in shipped legacy; do
    echo "stage0_$cfg start $(date -u +%FT%TZ)" >> "$2/logs/ema.timeline"
    PYTHONPATH="$1/src/cBottle/src" "$3" run_pair.py --model public --public-root "$2/root_$cfg" \
      --times "$1/code/times_432.csv" --out "$2/runs/stage0_$cfg" --limit 16 --check > "$2/logs/stage0_$cfg.log" 2>&1 || rc=$?
    echo "stage0_$cfg rc=$rc $(date -u +%FT%TZ)" >> "$2/logs/ema.timeline"
    [ $rc -eq 0 ] || exit $rc
  done
  cd "$2/code" && CUDA_VISIBLE_DEVICES="" PYTHONPATH="$1/src/cBottle/src" "$3" diurnal_phase.py "$2/runs/stage0_shipped" "$2/runs/stage0_legacy" \
    --limit 16 --ref "$1/ref/oceanonly_response_maps_tas.nc" --out "$2/diag/diurnal_stage0.json" > "$2/logs/diurnal_stage0.log" 2>&1 || rc=$?
  echo "stage0_diag rc=$rc $(date -u +%FT%TZ)" >> "$2/logs/ema.timeline"
' _ "$W" "$E" "$PY" < /dev/null > /dev/null 2>&1 &
echo "launched $!"
