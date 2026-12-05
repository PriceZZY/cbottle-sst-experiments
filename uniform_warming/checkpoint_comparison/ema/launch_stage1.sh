#!/usr/bin/env bash
# EMA stage 1 on env-cess, after the preregistration is frozen and the GPU is free:  ssh env-cess 'bash -s' < launch_stage1.sh
# 1) 432-time paired run of the unchanged 10/19 run_pair.py on root_shipped (HF files as shipped, calendar flag False);
# 2) analysis reproduction (analyze.py on the 10/19 public run must give main_432.json's land mean within 1e-6 K);
# 3) analyze.py on both runs; paired_ema.py (primary decision); diurnal_phase.py on both full runs;
# 4) reverse diagnostic: raw public weights with only the calendar flag set to False, first 16 times, diurnal_phase.
set -euo pipefail
W=$CBOTTLE_WORK/aimip_p4_20261019
E=$CBOTTLE_WORK/ema_20261028
PY=$CBOTTLE_PYTHON
test "$(sha256sum "$W/code/run_pair.py" | cut -d' ' -f1)" = 5ab1ee32c05d4f6515de05e690bc42e613f31c758a5c856f2023065e55c774a9
test "$(sha256sum "$W/code/analyze.py" | cut -d' ' -f1)" = 5904871c0e3e09238a33877a978604277124ab8c353b458a02f5a106b6bb4f72
for s in 000512000:2f094ad198625fec597ddcb8a8444b8ed118e38ab435ad5689da59af86457268 002048000:50f69ee240abffaa04fcc83153db091b192748c9489777fdad873362dc3694a9 009856000:2c1efa81b05e3a69cbece7a1a1e3c578125359744c04d10df44ae9cb87e0a1f4; do
  test "$(sha256sum "$E/root_shipped/cBottle-3d/training-state-${s%%:*}.checkpoint" | cut -d' ' -f1)" = "${s##*:}"   # follows the symlink
done
for d in "$E/runs/ema_shipped_432" "$E/runs/rawfixed_16" "$E/root_raw_fixed" "$E/analysis"; do test ! -e "$d"; done
free=$("$PY" -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))" 2>/dev/null)
test "$free" -ge 40 || { echo "GPU free ${free} GiB < 40: another job is on the card"; exit 7; }
mkdir -p "$E/analysis" "$E/logs"
cd "$W/code"
nohup setsid bash -c '
  set -u; W=$1; E=$2; PY=$3; rc=0
  step() { local name=$1; shift; echo "$name start $(date -u +%FT%TZ)" >> "$E/logs/ema.timeline"; "$@" > "$E/logs/$name.log" 2>&1 || rc=$?; echo "$name rc=$rc $(date -u +%FT%TZ)" >> "$E/logs/ema.timeline"; [ $rc -eq 0 ] || exit $rc; }
  export PYTHONPATH="$W/src/cBottle/src"
  step stage1_run "$PY" run_pair.py --model public --public-root "$E/root_shipped" --times "$W/code/times_432.csv" --out "$E/runs/ema_shipped_432" --check
  step stage1_repro "$PY" analyze.py "$W/runs/public_ai2_432" --ref "$W/ref/oceanonly_response_maps_tas.nc" --out "$E/analysis/repro_public_1019.json"
  step stage1_repro_check "$PY" -I -c "import json,sys; a=json.load(open(sys.argv[1]))[\"runs\"][\"public_ai2_432\"][\"mean\"][\"land\"]; b=json.load(open(sys.argv[2]))[\"runs\"][\"public_ai2_432\"][\"mean\"][\"land\"]; print(a, b, abs(a-b)); sys.exit(0 if abs(a-b) < 1e-6 else 5)" "$E/analysis/repro_public_1019.json" "$W/analysis/main_432.json"
  step stage1_analyze "$PY" analyze.py "$W/runs/public_ai2_432" "$E/runs/ema_shipped_432" --ref "$W/ref/oceanonly_response_maps_tas.nc" --out "$E/analysis/main_ema.json"
  step stage1_paired "$PY" "$E/code/paired_ema.py" --pair primary "$W/runs/public_ai2_432" "$E/runs/ema_shipped_432" --primary primary --ref "$W/ref/oceanonly_response_maps_tas.nc" --out "$E/analysis/paired_ema.json"
  step stage1_diurnal "$PY" "$E/code/diurnal_phase.py" "$W/runs/public_ai2_432" "$E/runs/ema_shipped_432" --ref "$W/ref/oceanonly_response_maps_tas.nc" --out "$E/diag/diurnal_stage1.json"
  step rawfixed_root "$PY" -I "$E/code/make_raw_fixed_root.py" $CBOTTLE_ARCHIVE/cbottle-1.2/cBottle-3d "$E/root_raw_fixed"
  step rawfixed_run "$PY" run_pair.py --model public --public-root "$E/root_raw_fixed" --times "$W/code/times_432.csv" --out "$E/runs/rawfixed_16" --limit 16 --check
  step rawfixed_diurnal "$PY" "$E/code/diurnal_phase.py" "$E/runs/rawfixed_16" --limit 16 --ref "$W/ref/oceanonly_response_maps_tas.nc" --out "$E/diag/diurnal_rawfixed.json"
  echo "STAGE1_DONE $(date -u +%FT%TZ)" >> "$E/logs/ema.timeline"
' _ "$W" "$E" "$PY" < /dev/null > /dev/null 2>&1 &
echo "launched $!"
