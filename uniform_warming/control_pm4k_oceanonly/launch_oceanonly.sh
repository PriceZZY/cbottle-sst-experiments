#!/usr/bin/env bash
set -euo pipefail
FREE=$(df -B1 --output=avail /root | tail -1 | tr -d ' ')
NEEDG=90
if [ "$FREE" -lt $((NEEDG*1000*1000*1000)) ]; then
  echo "ABORT: free $((FREE/1000/1000/1000)) GB < ${NEEDG} G"; exit 1
fi
echo "disk assert OK: $((FREE/1000/1000/1000)) GB free (>= ${NEEDG} G)"
cd $CBOTTLE_WORK
EARTH2STUDIO_CACHE=$CBOTTLE_WORK/cache nohup $CBOTTLE_PYTHON scripts/run_amip.py \
  --outdir $CBOTTLE_WORK/runs/amip_oceanonly_p4K \
  --sst-file $CBOTTLE_WORK/sst/sst_oceanonly_p4K.nc \
  --gate-shift 4.0 --canonical-seeds 42 --seeds 42 --batch 4 \
  --expect-sst-sha256 0065d512744c7aa9e46b48df861c2a259612795addf907e91d85141c4b97ecdc \
  > $CBOTTLE_WORK/runs/amip_oceanonly_p4K.launch.log 2>&1 &
echo "launched run_amip pid $!"
