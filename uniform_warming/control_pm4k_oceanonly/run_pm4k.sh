#!/bin/bash
# cBottle Phase 3 — +-4K chain driver v2 (frozen protocol, scripts/pm4k_protocol.md)
#
#   p4K full run (official-comparison priority)  ->  m4K full run
#
# v2 (2026-07-23, post-preflight-audit) hardening:
# * B-1 fix: an existing .done is honored ONLY after run_amip.py
#   --preflight-only --expect-existing 1728 authenticates the directory
#   against the live SST/code hashes and the immutable run_config.json;
#   a second read-only preflight gates every actual start. Expected SST
#   SHA-256 values are pinned in sst/sst_pinned_sha256.env and passed to
#   run_amip.py as --expect-sst-sha256 (fail-closed inside the driver).
# * M-3 fix: the page-cache guard is supervised by CHILD PID, not by flag
#   files; a checked foreground sync+drop_caches probe must pass before each
#   experiment; guard death kills the run; EXIT/INT/TERM/HUP traps kill and
#   wait for both PIDs; a stale .FAILED is archived (never lets a new
#   attempt run unguarded, never terminates the new attempt's guard).
# * M-4 fix: disk guard uses exact bytes on the actual output filesystem,
#   validated ^[0-9]+$, fail-closed on any df/parse error. Start thresholds:
#   p4K needs (remaining p4K bytes + 290 GB for the m4K leg); m4K needs
#   (remaining m4K bytes + 33 GB slack).
# * .done remains the sole success criterion (plus rc==0); p4K failure
#   aborts before m4K (explicit || exit barrier preserved).
#
# Usage:
#   nohup bash $CBOTTLE_WORK/scripts/run_pm4k.sh \
#       >> $CBOTTLE_WORK/logs/pm4k_chain.log 2>&1 &

set -u
PY=$CBOTTLE_PYTHON
BASE=$CBOTTLE_WORK
SCRIPTS=$BASE/scripts
RUNS=$BASE/runs
SSTDIR=$BASE/sst
LOGS=$BASE/logs
BATCH=4
EST_RUN_BYTES=258000000000      # per-experiment output estimate (~257.1 GB)
SLACK_BYTES=33000000000         # >10% of one experiment
M4K_HEADROOM_BYTES=290000000000 # m4K leg reservation when starting p4K
PIN_FILE=$SSTDIR/sst_pinned_sha256.env

mkdir -p "$LOGS" || exit 1

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# --- pinned SST hashes (fail closed) ---------------------------------------
if [ ! -f "$PIN_FILE" ]; then
  echo "[$(ts)] [chain] FATAL: pinned-hash file $PIN_FILE missing"
  exit 1
fi
SST_SHA_P4K=""
SST_SHA_M4K=""
. "$PIN_FILE"
for v in "$SST_SHA_P4K" "$SST_SHA_M4K"; do
  case "$v" in
    *[!0-9a-f]*|"")
      echo "[$(ts)] [chain] FATAL: invalid pinned sha256 in $PIN_FILE"
      exit 1 ;;
  esac
  if [ "${#v}" -ne 64 ]; then
    echo "[$(ts)] [chain] FATAL: pinned sha256 length != 64 in $PIN_FILE"
    exit 1
  fi
done

# --- child supervision (M-3) -----------------------------------------------
CHILD_PID=""
GUARD_PID=""

cleanup() {
  local p
  for p in "$CHILD_PID" "$GUARD_PID"; do
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      kill "$p" 2>/dev/null
    fi
  done
  for p in "$CHILD_PID" "$GUARD_PID"; do
    if [ -n "$p" ]; then
      wait "$p" 2>/dev/null
    fi
  done
  CHILD_PID=""
  GUARD_PID=""
}
trap cleanup EXIT
trap 'echo "[$(ts)] [chain] signal received — terminating children"; cleanup; exit 130' INT TERM HUP

free_bytes() { # $1 = dir on the output filesystem; exact bytes, fail closed
  local out val
  out=$(df -B1 --output=avail "$1") || return 1
  val=$(printf '%s\n' "$out" | awk 'NR == 2 {print $1}')
  case "$val" in
    ''|*[!0-9]*) return 1 ;;
  esac
  printf '%s\n' "$val"
}

existing_bytes() { # $1 = run dir: bytes of canonical npz already present
  local sum
  sum=$(find "$1" -maxdepth 1 -type f -name 'm??_*_seed*.npz' \
        -printf '%s\n' 2>/dev/null | awk '{s += $1} END {printf "%d", s}')
  case "$sum" in
    ''|*[!0-9]*) sum=0 ;;
  esac
  printf '%s\n' "$sum"
}

cache_probe() { # M-3: checked foreground sync + drop_caches probe
  sync || return 1
  [ -w /proc/sys/vm/drop_caches ] || return 1
  printf '1\n' > /proc/sys/vm/drop_caches || return 1
  return 0
}

guard_loop() { # $1 = supervised python PID; loop ONLY while it is alive
  while kill -0 "$1" 2>/dev/null; do
    sync || exit 1
    printf '1\n' > /proc/sys/vm/drop_caches || exit 1
    local i=0
    while [ "$i" -lt 18 ] && kill -0 "$1" 2>/dev/null; do
      sleep 10
      i=$((i + 1))
    done
  done
  exit 0
}

preflight() { # $1 dir, $2 sst, $3 shift, $4 pinned sha, $5 expect-existing ("" = none)
  if [ -n "$5" ]; then
    "$PY" "$SCRIPTS/run_amip.py" --preflight-only \
        --outdir "$1" --sst-file "$2" --gate-shift "$3" --batch "$BATCH" \
        --expect-sst-sha256 "$4" --expect-existing "$5"
  else
    "$PY" "$SCRIPTS/run_amip.py" --preflight-only \
        --outdir "$1" --sst-file "$2" --gate-shift "$3" --batch "$BATCH" \
        --expect-sst-sha256 "$4"
  fi
}

run_exp() { # $1 name, $2 sst file, $3 gate shift, $4 pinned sha, $5 extra headroom bytes
  local name=$1 sst=$2 shift_k=$3 pin_sha=$4 extra_bytes=$5
  local dir="$RUNS/$name"
  local rc avail existing remaining req actual_sha

  if [ ! -f "$sst" ]; then
    echo "[$(ts)] [chain] FATAL: $sst missing (run make_perturbed_sst.py)"
    return 1
  fi
  actual_sha=$(sha256sum "$sst" | awk '{print $1}') || {
    echo "[$(ts)] [chain] FATAL: cannot hash $sst"
    return 1
  }
  if [ "$actual_sha" != "$pin_sha" ]; then
    echo "[$(ts)] [chain] FATAL: $sst sha256 $actual_sha != pinned $pin_sha"
    return 1
  fi

  # concurrency: no other AMIP driver may be alive
  if pgrep -af '[r]un_amip\.py'; then
    echo "[$(ts)] [chain] FATAL: another run_amip.py process is running"
    return 1
  fi
  if [ -e "$dir/.lock" ]; then
    echo "[$(ts)] [chain] FATAL: $dir/.lock exists"
    return 1
  fi

  # B-1: an existing .done is only honored after full read-only
  # authentication of config + all 1728 sample metas
  if [ -f "$dir/.done" ]; then
    echo "[$(ts)] [chain] $name has .done — authenticating before skip"
    if preflight "$dir" "$sst" "$shift_k" "$pin_sha" 1728; then
      echo "[$(ts)] [chain] $name already complete (authenticated .done) — skipping"
      return 0
    fi
    echo "[$(ts)] [chain] FATAL: $name .done failed authentication — refusing to skip"
    return 1
  fi

  # M-3: archive a stale .FAILED (concurrency checked above); the v2 guard
  # is PID-scoped so this cannot terminate the new attempt's guard
  if [ -f "$dir/.FAILED" ]; then
    echo "[$(ts)] [chain] archiving stale $dir/.FAILED:"
    cat "$dir/.FAILED"
    mv -- "$dir/.FAILED" "$dir/.FAILED.archived-$(date -u +%Y%m%dT%H%M%SZ)" || {
      echo "[$(ts)] [chain] FATAL: cannot archive stale .FAILED"
      return 1
    }
  fi

  mkdir -p "$dir" || return 1

  # M-4: exact-byte fail-closed disk guard on the actual output filesystem
  avail=$(free_bytes "$dir") || {
    echo "[$(ts)] [chain] FATAL: cannot measure free bytes for $dir"
    return 1
  }
  existing=$(existing_bytes "$dir")
  remaining=$((EST_RUN_BYTES - existing))
  [ "$remaining" -lt 0 ] && remaining=0
  req=$((remaining + extra_bytes))
  if [ "$avail" -lt "$req" ]; then
    echo "[$(ts)] [chain] FATAL: $avail free bytes < $req required for $name (remaining=$remaining extra=$extra_bytes)"
    return 1
  fi

  # M-3: the cache workaround must be proven functional before generation
  cache_probe || {
    echo "[$(ts)] [chain] FATAL: sync/drop_caches probe failed — WSL2 page-cache guard unavailable"
    return 1
  }

  # B-1: read-only configuration preflight gates every start
  preflight "$dir" "$sst" "$shift_k" "$pin_sha" "" || {
    rc=$?
    echo "[$(ts)] [chain] FATAL: $name preflight failed (rc=$rc) — not starting"
    return 1
  }

  echo "[$(ts)] [chain] starting $name (sst=$sst sha256=$actual_sha gate-shift=$shift_k batch=$BATCH free_bytes=$avail existing_bytes=$existing)"
  if [ -f "$dir/run_config.json" ]; then
    echo "[$(ts)] [chain] $name run_config.json:"
    cat "$dir/run_config.json"
    echo
  fi

  "$PY" "$SCRIPTS/run_amip.py" \
      --outdir "$dir" --sst-file "$sst" --gate-shift "$shift_k" \
      --batch "$BATCH" --expect-sst-sha256 "$pin_sha" \
      >> "$LOGS/$name.log" 2>&1 &
  CHILD_PID=$!
  guard_loop "$CHILD_PID" &
  GUARD_PID=$!
  echo "[$(ts)] [chain] $name python_pid=$CHILD_PID guard_pid=$GUARD_PID"

  local guard_failed=0 grc=0
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    if ! kill -0 "$GUARD_PID" 2>/dev/null; then
      wait "$GUARD_PID" 2>/dev/null
      grc=$?
      GUARD_PID=""
      if kill -0 "$CHILD_PID" 2>/dev/null; then
        echo "[$(ts)] [chain] FATAL: page-cache guard died (rc=$grc) while $name running — terminating run_amip.py"
        kill "$CHILD_PID" 2>/dev/null
        guard_failed=1
      fi
      break
    fi
    sleep 10
  done
  wait "$CHILD_PID" 2>/dev/null
  rc=$?
  CHILD_PID=""
  if [ -n "$GUARD_PID" ] && kill -0 "$GUARD_PID" 2>/dev/null; then
    kill "$GUARD_PID" 2>/dev/null
  fi
  if [ -n "$GUARD_PID" ]; then
    wait "$GUARD_PID" 2>/dev/null
    GUARD_PID=""
  fi

  if [ "$guard_failed" -eq 1 ]; then
    echo "[$(ts)] [chain] $name ABORTED: guard failure propagated (python rc=$rc)"
    return 1
  fi
  if [ "$rc" -eq 0 ] && [ -f "$dir/.done" ]; then
    echo "[$(ts)] [chain] $name COMPLETE (.done verified, rc=$rc)"
    return 0
  fi
  echo "[$(ts)] [chain] $name FAILED or incomplete (rc=$rc, done=$([ -f "$dir/.done" ] && echo yes || echo no))"
  if [ -f "$dir/.FAILED" ]; then
    echo "[$(ts)] [chain] .FAILED contents:"
    cat "$dir/.FAILED"
  fi
  return 1
}

echo "[$(ts)] [chain] pm4k chain v2 start (p4K -> m4K)"
if pgrep -af '[r]un_amip\.py'; then
  echo "[$(ts)] [chain] FATAL: a run_amip.py process is already running"
  exit 1
fi
# single-instance guard: flock (pgrep self-exclusion is fork-fragile — a
# command-substitution subshell carries an identical /proc/cmdline copy)
CHAIN_LOCK=$LOGS/pm4k_chain.lock
exec 9>"$CHAIN_LOCK" || {
  echo "[$(ts)] [chain] FATAL: cannot open $CHAIN_LOCK"
  exit 1
}
flock -n 9 || {
  echo "[$(ts)] [chain] FATAL: another run_pm4k.sh instance holds $CHAIN_LOCK"
  exit 1
}
printf '%s\n' "$$" >&9
run_exp amip_p4K "$SSTDIR/sst_p4K.nc" 4.0 "$SST_SHA_P4K" "$M4K_HEADROOM_BYTES" || {
  echo "[$(ts)] [chain] aborting before m4K"
  exit 1
}
run_exp amip_m4K "$SSTDIR/sst_m4K.nc" -4.0 "$SST_SHA_M4K" "$SLACK_BYTES" || exit 1
echo "[$(ts)] [chain] pm4k chain COMPLETE: both experiments .done"
