#!/bin/bash
phase3=$CBOTTLE_WORK
[ "$phase3" = $CBOTTLE_WORK ] && [ -d "$phase3/runs" ] || exit 1
nohup bash "$phase3/scripts/run_pm4k.sh" \
  >> "$phase3/logs/pm4k_chain.log" 2>&1 &
chain_pid=$!
sleep 1
kill -0 "$chain_pid" 2>/dev/null || {
  echo "FATAL: pm4k chain exited immediately" >&2
  exit 1
}
echo "pm4k chain pid=$chain_pid"
