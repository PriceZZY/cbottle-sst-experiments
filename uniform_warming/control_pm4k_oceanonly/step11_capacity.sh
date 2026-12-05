#!/bin/bash
phase3=$CBOTTLE_WORK
[ "$phase3" = $CBOTTLE_WORK ] && [ -d "$phase3/runs" ] || exit 1
if pgrep -af '[r]un_(amip|pm4k)'; then
  echo "FATAL: competing AMIP/pm4k process" >&2
  exit 1
fi
sync || exit 1
[ -w /proc/sys/vm/drop_caches ] || {
  echo "FATAL: drop_caches is not writable" >&2
  exit 1
}
printf '1\n' > /proc/sys/vm/drop_caches || exit 1
df_result=$(df -B1 --output=avail "$phase3/runs") || exit 1
avail_bytes=$(printf '%s\n' "$df_result" | awk 'NR == 2 {print $1}')
case "$avail_bytes" in
  ''|*[!0-9]*) echo "FATAL: invalid available-byte value: $avail_bytes" >&2; exit 1 ;;
esac
[ "$avail_bytes" -ge 550000000000 ] || {
  echo "FATAL: $avail_bytes available bytes < 550000000000" >&2
  exit 1
}
mkdir -p "$phase3/logs" || exit 1
[ -w "$phase3/logs" ] || {
  echo "FATAL: log directory is not writable" >&2
  exit 1
}
printf 'preflight available bytes=%s\n' "$avail_bytes"
echo "STEP11 OK"
