#!/bin/bash
# Acceptance helper: launch with the G3r10+ launcher, then start the watchdog
# bound to the new launch, wait for its first heartbeat, then start the guard
# (the documented order).  Everything goes to $EVID/<TAG>_launch.txt.
# usage: EVID=<dir> [HB_WAIT=s] [GUARD_FIRST=1] [PRE_WATCH_HOOK=...] acc_launch_v4.sh CODE CONFIG GPUS TAG INTERVAL STALE GUARD_INTERVAL
set -u
CODE=$1; CFG=$2; GPUS=$3; TAG=$4; INT=$5; STALE=$6; GINT=$7
E=${EVID:?}
ACTIVATE=${ACC_VENV_ACTIVATE-$CBOTTLE_VENV/bin/activate}
[ -z "$ACTIVATE" ] || source "$ACTIVATE" || exit 2
PYTHON_BIN=${PYTHON_BIN:-python}
PYTHON3_BIN=${PYTHON3_BIN:-python3}
SETSID_BIN=${SETSID_BIN-setsid}
O=$($PYTHON3_BIN -c "import json,sys;print(json.load(open(sys.argv[1]))['out_root'])" "$CFG")
export TMPDIR=$O/_tmp
F=$E/${TAG}_launch.txt
echo "cmd: (cd $CODE) python launch_workers.py --config $CFG --gpus $GPUS   [$(date -u +%FT%TZ)]" > $F
cd "$CODE" || exit 2
$PYTHON_BIN launch_workers.py --config "$CFG" --gpus "$GPUS" >> $F 2>&1; rc=$?
echo "exit_code=$rc" >> $F
[ $rc -eq 0 ] || { cat $F; exit $rc; }
STAMP=$(grep -o "watch_run.py --launch [0-9TZ]*" $F | awk '{print $3}')
[ -n "$STAMP" ] || { echo "no launch stamp found" >> $F; cat $F; exit 3; }
mkdir -p "$TMPDIR"
if [ -n "${PRE_WATCH_HOOK:-}" ]; then echo "fault-injection hook (before the watchdog): $PRE_WATCH_HOOK" >> $F; ( cd "$O" && eval "$PRE_WATCH_HOOK" ) >> $F 2>&1; echo "hook exit_code=$? at $(date -u +%FT%TZ)" >> $F; fi
SNAP="$O/configs/config_${STAMP}.json"
HB="$O/logs/watchdog_heartbeat_${STAMP}.json"
LAUNCH_RECORD="$O/logs/launch_${STAMP}.json"
start_logged_layer() {
  layer=$1; pid_file=$2; output_file=$3; shift 3
  rm -f "$pid_file"
  $SETSID_BIN nohup "$PYTHON3_BIN" - "$layer" "$pid_file" "$F" "$output_file" "$@" <<'PY' >/dev/null 2>&1 &
import fcntl
import os
import subprocess
import sys
from datetime import datetime, timezone

layer, pid_file, capture_file, output_file, *command = sys.argv[1:]
with open(output_file, "ab", buffering=0) as output:
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                             stdout=output, stderr=subprocess.STDOUT)
with open(pid_file, "w") as stream:
    stream.write(f"{child.pid}\n")
rc = child.wait()
with open(capture_file, "a") as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stream.write(f"{layer} pid {child.pid} exit_code={rc} at {now}\n")
    stream.flush()
PY
  logger_pid=$!
  for _wait in $(seq 1 100); do
    [ -s "$pid_file" ] && break
    kill -0 "$logger_pid" 2>/dev/null || break
    sleep 0.1
  done
  [ -s "$pid_file" ] || return 1
  LAYER_PID=$(cat "$pid_file")
}
start_guard() {
  GPID_FILE="$O/logs/guard_${STAMP}.pid"
  start_logged_layer guard "$GPID_FILE" "$O/logs/guard_stdout_${STAMP}.log" \
    "$PYTHON_BIN" "$CODE/watch_run.py" --guard --config "$SNAP" \
    --launch "$STAMP" --stale "$STALE" --guard-interval "$GINT" || return 1
  GPID=$LAYER_PID
  echo "guard pid $GPID started $(date -u +%FT%TZ); cmd: TMPDIR=$TMPDIR setsid $PYTHON_BIN $CODE/watch_run.py --guard --config $SNAP --launch $STAMP --stale $STALE --guard-interval $GINT >> $O/logs/guard_stdout_${STAMP}.log; exit code will be appended" >> $F
}
start_watchdog() {
  WPID_FILE="$O/logs/watchdog_${STAMP}.pid"
  start_logged_layer watchdog "$WPID_FILE" "$O/logs/watchdog_stdout_${STAMP}.log" \
    "$PYTHON_BIN" "$CODE/watch_run.py" --config "$SNAP" --launch "$STAMP" \
    --interval "$INT" || return 1
  WPID=$LAYER_PID
  echo "watchdog pid $WPID started $(date -u +%FT%TZ); cmd: TMPDIR=$TMPDIR setsid $PYTHON_BIN $CODE/watch_run.py --config $SNAP --launch $STAMP --interval $INT >> $O/logs/watchdog_stdout_${STAMP}.log; exit code will be appended" >> $F
}
pid_running() {
  "$PYTHON3_BIN" - "$1" "$CODE" <<'PY'
import sys

try:
    pid = int(sys.argv[1])
except (TypeError, ValueError, OverflowError):
    print("unknown")
    raise SystemExit(2)
sys.path.insert(0, sys.argv[2])
from last_resort_supervisor import probe_pid

state = probe_pid(pid)
print(state)
raise SystemExit({"alive": 0, "exited": 1, "unknown": 2}[state])
PY
}
worker_matches() {
  "$PYTHON3_BIN" - "$1" "$O" "$STAMP" "$CODE" <<'PY'
import sys

pid, out_root, stamp = int(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, sys.argv[4])
from last_resort_supervisor import cmdline_names_worker, pid_cmdline

try:
    argv = pid_cmdline(pid)
except OSError:
    raise SystemExit(1)
raise SystemExit(0 if cmdline_names_worker(argv, out_root, stamp) else 1)
PY
}
launch_pids() {
  python3 - "$LAUNCH_RECORD" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    doc = json.load(open(path))
except Exception as exc:
    print(f"cannot read launch record {path}: {type(exc).__name__}: {exc}",
          file=sys.stderr)
    raise SystemExit(1)
workers = doc.get("workers") if isinstance(doc, dict) else None
if not isinstance(workers, list):
    print(f"launch record {path}: workers is not a list", file=sys.stderr)
    raise SystemExit(1)
bad = not workers
try:
    pid_max = int(open("/proc/sys/kernel/pid_max").read())
except (OSError, ValueError):
    pid_max = 4194304
for i, worker in enumerate(workers):
    pid = worker.get("pid") if isinstance(worker, dict) else None
    if (isinstance(pid, int) and not isinstance(pid, bool)
            and 1 < pid <= pid_max):
        print(pid)
    else:
        bad = True
        print(f"launch record {path}: workers[{i}] has unusable pid {pid!r}",
              file=sys.stderr)
raise SystemExit(1 if bad else 0)
PY
}
cleanup_after_watchdog_failure() {
  echo "watchdog readiness failed: no live watchdog with a first heartbeat; guard will not be started" >> "$F"
  echo "cmd: read worker pids from $LAUNCH_RECORD" >> "$F"
  PIDS=$(launch_pids 2>> "$F"); pid_rc=$?
  echo "launch record pid read exit_code=$pid_rc; pids=${PIDS:-<none>}" >> "$F"
  cleanup_ok=1
  [ $pid_rc -eq 0 ] && [ -n "$PIDS" ] || cleanup_ok=0
  TERM_PIDS=""
  for pid in $PIDS; do
    state=$(pid_running "$pid"); state_rc=$?
    if [ $state_rc -eq 1 ]; then
      echo "pid $pid already exited before cleanup; confirmed_exited=true" >> "$F"
    elif [ $state_rc -eq 2 ]; then
      echo "pid $pid liveness unknown before cleanup; not treated as exited" >> "$F"
      cleanup_ok=0
    elif worker_matches "$pid"; then
      echo "pid $pid argv verified; cmd: kill -TERM $pid" >> "$F"
      kill -TERM "$pid" 2>> "$F" && TERM_PIDS="$TERM_PIDS $pid"
    else
      echo "pid $pid is live but exact argv verification failed; not signalled" >> "$F"
    fi
  done
  for second in $(seq 1 ${HELPER_TERM_WAIT_S:-60}); do
    alive=0
    for pid in $TERM_PIDS; do
      state=$(pid_running "$pid"); [ $? -eq 0 ] && alive=1
    done
    [ $alive -eq 0 ] && break
    sleep 1
  done
  echo "SIGTERM wait completed after ${second:-0}s" >> "$F"
  for pid in $TERM_PIDS; do
    state=$(pid_running "$pid"); state_rc=$?
    if [ $state_rc -eq 0 ]; then
      if worker_matches "$pid"; then
        echo "pid $pid still running and argv reverified; cmd: kill -KILL $pid" >> "$F"
        kill -KILL "$pid" 2>> "$F"
      else
        echo "pid $pid still running but argv no longer matches; SIGKILL withheld" >> "$F"
      fi
    elif [ $state_rc -eq 2 ]; then
      echo "pid $pid state unknown before SIGKILL; SIGKILL withheld" >> "$F"
    fi
  done
  for second in $(seq 1 ${HELPER_KILL_WAIT_S:-10}); do
    alive=0
    for pid in $TERM_PIDS; do
      state=$(pid_running "$pid"); [ $? -eq 0 ] && alive=1
    done
    [ $alive -eq 0 ] && break
    sleep 1
  done
  echo "SIGKILL confirmation wait completed after ${second:-0}s" >> "$F"
  for pid in $PIDS; do
    state=$(pid_running "$pid"); state_rc=$?
    if [ $state_rc -eq 0 ]; then
      echo "pid $pid final confirmation: confirmed_exited=false" >> "$F"
      cleanup_ok=0
    elif [ $state_rc -eq 1 ]; then
      echo "pid $pid final confirmation: confirmed_exited=true" >> "$F"
    else
      echo "pid $pid final confirmation: confirmed_exited=unknown" >> "$F"
      cleanup_ok=0
    fi
  done
  echo "watchdog-start cleanup complete: all_recorded_workers_exited=$cleanup_ok; exiting nonzero" >> "$F"
  cat "$F"
  return 4
}
wait_for_watchdog() {
  i=0
  for i in $(seq 1 ${HB_WAIT:-180}); do
    [ -s "$HB" ] && break
    kill -0 "$WPID" 2>/dev/null || break
    sleep 1
  done
  echo "heartbeat after ${i}s: $(cat $HB 2>&1)" >> $F
  [ -s "$HB" ] && kill -0 "$WPID" 2>/dev/null
}
start_supervisor() {
  SPID_FILE="$O/logs/supervisor_${STAMP}.pid"
  start_logged_layer supervisor "$SPID_FILE" \
    "$O/logs/supervisor_stdout_${STAMP}.log" "$PYTHON_BIN" \
    "$CODE/last_resort_supervisor.py" --out-root "$O" --launch "$STAMP" \
    --interval 30 --grace 180 || return 1
  SPID=$LAYER_PID
  echo "supervisor pid $SPID started $(date -u +%FT%TZ); cmd: setsid $PYTHON_BIN $CODE/last_resort_supervisor.py --out-root $O --launch $STAMP --interval 30 --grace 180 >> $O/logs/supervisor_stdout_${STAMP}.log; exit code will be appended" >> "$F"
}
if [ "${GUARD_FIRST:-0}" = 1 ]; then
  # G3r11 check: the guard starts BEFORE the watchdog (the run may hold
  # terminal records of earlier launches); the watchdog follows 20 s later
  echo "order: guard first, watchdog 20 s later (GUARD_FIRST=1)" >> $F
  start_guard || { echo "guard start failed" >> "$F"; exit 5; }
  sleep 20
  echo "guard output before the watchdog exists:" >> $F; cat "$O/logs/guard_stdout_${STAMP}.log" >> $F
  start_watchdog || { echo "watchdog start failed" >> "$F"; exit 5; }
  wait_for_watchdog || { cleanup_after_watchdog_failure; exit $?; }
  start_supervisor || { echo "supervisor start failed" >> "$F"; exit 5; }
else
  echo "order: watchdog first, guard after its first heartbeat (documented order)" >> $F
  start_watchdog || { echo "watchdog start failed" >> "$F"; exit 5; }
  wait_for_watchdog || { cleanup_after_watchdog_failure; exit $?; }
  start_guard || { echo "guard start failed" >> "$F"; exit 5; }
  start_supervisor || { echo "supervisor start failed" >> "$F"; exit 5; }
fi
sleep 5
ps -o pid,stat,etime,args -p "$WPID,$GPID,$SPID" | cut -c1-220 >> $F
echo "STAMP=$STAMP WPID=$WPID GPID=$GPID SPID=$SPID" >> $F
cat $F
