#!/usr/bin/env bash
# run_queued_experiment.sh — Q2 queue driver: run_band_experiment.sh (SP1r3)
# parameterized over ONE input package directory.
#
#   bash run_queued_experiment.sh <package_dir>            # steps 0..10
#   bash run_queued_experiment.sh <pkg> --from-step N      # resume at N
#   bash run_queued_experiment.sh <pkg> --only-step N      # run exactly step N
#
# Steps 0..9 carry the SP1r3 driver's logic unchanged in kind — OS-level read
# protection of the frozen trees + negative-control probe (0), exclusive new
# root under $ROOT only (1), deploy + DELIVERY_SHA256 verification (2),
# regeneration of every dSST condition on the machine that runs it +
# value-level gate and expected.sha256 manifest collection constraint (3),
# per-key config equality with the stage-2 final
# config (4), input audit (5), smoke + 2/2 bitwise control acceptance (6),
# full run (7), the 192/192 hard gate before ANY reduction (8), frozen
# ana_g4r8b reduce + analysis (9) — and step 10 writes THIS experiment's
# readings table + the item-by-item comparison against the frozen predictions
# (docs/PREDICTIONS_queue_frozen.md) instead of the band verdict.
#
# What differs from run_band_experiment.sh, exhaustively (every deviation is
# a parameterization the Q2 card sanctions, none weakens a gate):
#   * STAGE supplies the shared code trees (v18_band/, analysis/, tools/,
#     DELIVERY_SHA256.txt, main_v2_stage2_sensitivity_barsugli.csv) and a
#     queue/ subdirectory holding the packages; <package_dir> must resolve
#     under $STAGE/queue with an E*_v1 basename;
#   * the new root pointer is per package ($STAGE/NEW_ROOT_<pkg>.txt) so a
#     finished experiment does not block the next one in the queue;
#   * step 0 additionally hash-checks the package's shipped extras/ against
#     expected.sha256 (delivery integrity, before any GPU time);
#   * conditions/configs come from the package: spec.json (conditions +
#     layout csv + allow-list), config_smoke.json / config_full.json;
#   * step 4 tolerates exactly ONE inputs key differing from the stage-2
#     final config — inputs.layout_csv, when (and only when) the spec ships
#     its own layout csv inside the package (E2). Its sha256 enters the
#     experiment identity via INPUT_KEYS, so step 6/8 pass it to
#     verify_control_units via --allow-identity-diff; the dSST content stays
#     bitwise-compared in every unit's dsst_sha256, which is the stronger
#     guarantee. Any other allow-list entry in the spec is refused at step 0;
#   * step 8 prints which conditions the 192/192 gate covers (E2/E3: the
#     unif_p2/unif_m2 controls only — their new conditions are not in
#     stage 2); the card requires this in the hard-gate log;
#   * step 10 runs analysis/queue_readings.py (exit != 0 aborts).
#
# Usage env (server defaults; the local mock walkthrough overrides them):
#   SP1R3_ROOT / SP1R3_STAGE / SP1R3_PY / SP1R3_SMOKE_GPUS /
#   SP1R3_FULL_GPUS / SP1R3_SMOKE_TIMEOUT_S / SP1R3_FULL_TIMEOUT_S
set -Eeuo pipefail

# ---- fixed server paths ------------------------------------------------------
ROOT="${SP1R3_ROOT:-$CBOTTLE_DATA}"
STAGE="${SP1R3_STAGE:-$ROOT/_staging_queue}"
PY="${SP1R3_PY:-$CBOTTLE_VENV/bin/python}"
SERVER_ROOT_PREFIX="$CBOTTLE_DATA/"   # template rebase base
SMOKE_GPUS="${SP1R3_SMOKE_GPUS:-0}"                    # idle A100 for the smoke
FULL_GPUS="${SP1R3_FULL_GPUS:-0,1,2,3,4,5,6,7}"        # 8-GPU full run
SMOKE_TIMEOUT_S="${SP1R3_SMOKE_TIMEOUT_S:-5400}"       # smoke = 1 unit per
                                                       # condition (E3: ~1 h)
FULL_TIMEOUT_S="${SP1R3_FULL_TIMEOUT_S:-61200}"        # full (see pkg README)
SMOKE_POLL_S="${SP1R3_SMOKE_POLL_S:-30}"
FULL_POLL_S="${SP1R3_FULL_POLL_S:-120}"
STAGE2_RUN="$ROOT/sst_patch_runs/main_v2"              # frozen, read-only
STAGE2_CONFIG="$STAGE2_RUN/configs/config_20260920T155240Z.json"
STEP_NAME="startup"
NEW=""

die() { printf '!!! ABORT (step %s): %s\n' "$STEP_NAME" "$1" >&2; exit 1; }
utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
uts() { date -u +%Y%m%dT%H%M%SZ; }
banner()  { STEP_NUM="$1"; STEP_NAME="$2"; printf '\n=== STEP %s %s %s\n' "$1" "$2" "$(utc)"; }
ok_banner() { printf '=== STEP %s OK\n' "$1"; }
trap 'rc=$?; printf "!!! FAILED: step %s, driver line %s, rc=%s\n" "$STEP_NAME" "$LINENO" "$rc" >&2; exit "$rc"' ERR

# ---- the package argument ----------------------------------------------------
if [ "${1:-}" = "" ] || [ "${1:-}" = "--" ]; then
    printf 'usage: %s <package_dir> [--from-step N | --only-step N]\n' "$0" >&2
    exit 2
fi
PKG_ARG="$1"; shift
PKG="$("$PY" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$PKG_ARG")"
PKG_QUEUE="$STAGE/queue"
PKG_QUEUE="$("$PY" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$PKG_QUEUE")"
case "$PKG" in
    "$PKG_QUEUE"/*) : ;;
    *) printf 'package dir %s does not resolve under %s\n' "$PKG" "$PKG_QUEUE" >&2; exit 2 ;;
esac
PKG_BASE="$(basename "$PKG")"
case "$PKG_BASE" in
    E?_*) : ;;
    *) printf 'package basename %s does not match E*_v1 naming\n' "$PKG_BASE" >&2; exit 2 ;;
esac
NEW_POINTER="$STAGE/NEW_ROOT_$PKG_BASE.txt"
# the ONLY identity difference a package may ask the control gate to tolerate
# (E2's own layout csv; see the header). Anything else is refused at step 0.
readonly ALLOWABLE_IDENTITY_DIFFS="input_sha256.layout_csv"

# ---- $NEW bookkeeping --------------------------------------------------------
fresh_new() {   # step 1 (or --only-step 1): create and record a new root
    [ ! -e "$NEW_POINTER" ] || die "refusing: $NEW_POINTER already exists
(a previous attempt owns $ROOT/${PKG_BASE}_*; archive/rename it and the
pointer file by hand before starting a fresh run, or resume with --from-step)"
    NEW="$ROOT/${PKG_BASE}_$(uts)"
    mkdir "$NEW"      # NO -p: parent must exist, name must be free
    printf '%s\n' "$NEW" > "$NEW_POINTER"
}
read_back_new() {   # every step >= 2 (incl. --from-step / --only-step resume)
    STEP_NAME="resume-new-root"
    [ -f "$NEW_POINTER" ] || die "cannot resume: $NEW_POINTER not found"
    NEW="$(head -n 1 "$NEW_POINTER")"
    [ -d "$NEW" ] || die "recorded NEW root does not exist: $NEW"
    resolve_frozen
    local fr rp_new rp_fr
    rp_new="$(python_realpath "$NEW")"
    while IFS= read -r fr; do
        [ -n "$fr" ] || continue
        rp_fr="$(python_realpath "$fr")"
        case "$rp_new" in
            "$rp_fr"|"$rp_fr"/*) die "recorded NEW root resolves inside a frozen tree: $NEW -> $rp_new (frozen: $fr)" ;;
        esac
    done <<< "$FROZEN_ROOTS"
    case "$(python_realpath "$NEW")" in
        "$(python_realpath "$ROOT")"/*) : ;;
        *) die "recorded NEW root escapes ROOT: $NEW" ;;
    esac
    # re-export what step 1 exported in the original process (resume safety)
    export PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$NEW/_tmp"
    export MPLCONFIGDIR="$NEW/_mpl"
    [ -d "$TMPDIR" ] && [ -d "$MPLCONFIGDIR" ] || die "scratch dirs missing under $NEW"
}
python_realpath() { "$PY" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1"; }

require_empty() {  # a step-9 target must be untouched before the frozen code runs
    [ -d "$1" ] || die "expected directory is missing: $1"
    local listing
    listing="$(ls -A "$1")" || die "cannot list $1"   # a failed ls must not read as "empty"
    [ -z "$listing" ] || die "refusing: $1 is not empty (the frozen publisher would replace it)"
}

# ---- frozen trees (chmod is the protection; the probe proves it) -------------
FROZEN_ROOTS=""
resolve_frozen() {
    local d v17 red
    [ -n "$FROZEN_ROOTS" ] && return 0
    local v17s="" reds=""
    for d in "$ROOT/sst_patch_code/v17" "$ROOT/sst_patch"; do
        [ -d "$d" ] && v17s="$v17s
$d"
    done
    [ -n "$v17s" ] || die "cannot find the frozen v17 code dir (tried \$ROOT/sst_patch_code/v17 and \$ROOT/sst_patch)"
    for d in "$ROOT/sst_patch_code/ana_g4r8b" "$ROOT/sst_patch_code_ana_g4r8b"; do
        [ -d "$d" ] && reds="$reds
$d"
    done
    [ -n "$reds" ] || die "cannot find the frozen ana_g4r8b dir (tried \$ROOT/sst_patch_code/ana_g4r8b and \$ROOT/sst_patch_code_ana_g4r8b)"
    v17="$(printf '%s' "$v17s" | sed '/^$/d' | head -n 1)"
    red="$(printf '%s' "$reds" | sed '/^$/d' | head -n 1)"
    RED="$red"
    FROZEN_ROOTS="$(ls -d "$ROOT"/sst_patch_runs/main_v2* 2>/dev/null || true)"
    [ -n "$FROZEN_ROOTS" ] || die "no \$ROOT/sst_patch_runs/main_v2* run directory found"
    FROZEN_ROOTS="$FROZEN_ROOTS
$ROOT/sst_patch_inputs$v17s$reds"
    # NO dedupe: protecting the same tree twice changes nothing; a missed root would.
    FROZEN_ROOTS="$(printf '%s\n' "$FROZEN_ROOTS" | sed '/^$/d')"
    case "$FROZEN_ROOTS" in *"$(printf '\t')"*) die "a frozen root path contains a TAB; refusing" ;; esac
}

reprotect_frozen() {
    local d msg
    resolve_frozen
    while IFS= read -r d; do [ -n "$d" ] && chmod -R a-w "$d"; done <<< "$FROZEN_ROOTS"
    set +E
    while IFS= read -r d; do
        [ -n "$d" ] || continue
        if msg="$(touch "$d/.guard_probe" 2>&1)"; then
            rm -f "$d/.guard_probe"; set -E
            die "NEGATIVE CONTROL FAILED on resume: could create $d/.guard_probe"
        fi
    done <<< "$FROZEN_ROOTS"
    set -E
    echo "   frozen trees re-protected and re-probed ($(printf '%s\n' "$FROZEN_ROOTS" | sed '/^$/d' | wc -l | tr -d ' ') roots)"
}
RED=""

# spec helpers (validated once at step 0, re-read where needed)
spec_layout_csv() {   # absolute path of the layout csv the spec declares
    "$PY" - "$PKG" "$ROOT" <<'PYEOF'
import json, os, sys
pkg, root = sys.argv[1], sys.argv[2]
spec = json.load(open(os.path.join(pkg, "spec.json")))
name = spec.get("layout_csv") or "barsugli2006_fig3_layout.csv"
cand = os.path.join(pkg, name)
print(cand if os.path.exists(cand)
      else os.path.join(root, "sst_patch_inputs", name))
PYEOF
}
spec_allow_identity_diff() {   # comma-joined, validated subset
    "$PY" - "$PKG" <<'PYEOF'
import json, os, sys
spec = json.load(open(os.path.join(sys.argv[1], "spec.json")))
print(",".join(spec.get("allow_identity_diff") or []))
PYEOF
}

# ===================================================================== steps ==
step_0() {
    banner 0 "protect-frozen-trees"
    local p d msg
    for p in "$STAGE/run_queued_experiment.sh" "$STAGE/DELIVERY_SHA256.txt" \
             "$STAGE/main_v2_stage2_sensitivity_barsugli.csv" \
             "$STAGE/v18_band/make_extra_conditions.py" \
             "$STAGE/v18_band/acc_launch_v4.sh" \
             "$STAGE/analysis/queue_readings.py" \
             "$STAGE/tools/verify_control_units.py" \
             "$PY" \
             "$STAGE2_RUN/experiment_identity.json" "$STAGE2_CONFIG" \
             "$ROOT/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc" \
             "$ROOT/sst_patch_inputs/barsugli2006_fig3_layout.csv" \
             "$ROOT/sst_patch_inputs/hpx_geometry.npz" \
             "$ROOT/sst_patch_inputs/hpx_ocean_mask.npz" \
             "$PKG/spec.json" "$PKG/expected.sha256" \
             "$PKG/config_smoke.json" "$PKG/config_full.json" \
             "$PKG/extras"; do
        [ -e "$p" ] || die "preflight: missing $p"
    done
    echo "driver sha256: $(hash_file "$STAGE/run_queued_experiment.sh")"
    # the spec's allow-list must be a subset of the one tolerable entry
    local allow bad_allow
    allow="$(spec_allow_identity_diff)"
    bad_allow="$("$PY" - "$allow" <<'PYEOF'
import sys
ok = {"input_sha256.layout_csv", ""}
bad = [t for t in sys.argv[1].split(",") if t not in ok]
print(",".join(bad))
PYEOF
)"
    [ -z "$bad_allow" ] || die "spec allow_identity_diff has entries outside {$ALLOWABLE_IDENTITY_DIFFS}: $bad_allow"
    # delivery integrity: the shipped extras must already match expected.sha256
    "$PY" - "$PKG" <<'PYEOF'
import hashlib, os, sys
pkg = sys.argv[1]
want = {}
with open(os.path.join(pkg, "expected.sha256")) as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            h, fn = line.split(None, 1)
            want[fn.strip()] = h
bad = []
for fn, h in sorted(want.items()):
    p = os.path.join(pkg, "extras", fn)
    if not os.path.exists(p):
        bad.append(f"{fn}: missing from extras/")
    elif hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
        bad.append(f"{fn}: sha256 != expected.sha256 (delivery corrupted)")
if bad:
    for b in bad:
        print("BAD " + b)
    sys.exit(f"package extras check FAILED: {len(bad)} of {len(want)} files bad")
print(f"package extras ok: {len(want)} files match expected.sha256 "
      f"(step 3 re-derives them on this machine)")
PYEOF
    resolve_frozen
    echo "frozen roots (server may use either naming):"
    while IFS= read -r d; do echo "   $d"; done <<< "$FROZEN_ROOTS"
    while IFS= read -r d; do
        chmod -R a-w "$d"
        ls -ld "$d" | sed 's/^/   chmod a-w -> /'
    done <<< "$FROZEN_ROOTS"
    # negative control: writing into ANY frozen root must now be impossible.
    set +E
    while IFS= read -r d; do
        if msg="$(touch "$d/.guard_probe" 2>&1)"; then
            rm -f "$d/.guard_probe"
            set -E
            die "NEGATIVE CONTROL FAILED: could create $d/.guard_probe — the OS-level protection is not in effect; nothing was run"
        fi
        echo "   probe refused: $d/.guard_probe (${msg#touch: })"
    done <<< "$FROZEN_ROOTS"
    set -E
    ok_banner 0
}

hash_file() { "$PY" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

step_1() {
    banner 1 "new-root"
    fresh_new
    mkdir "$NEW/code" "$NEW/inputs" "$NEW/runs" "$NEW/reduce" "$NEW/analysis" \
          "$NEW/_tmp" "$NEW/_mpl" "$NEW/logs"
    # NOTE: $NEW/readings is deliberately NOT created here — the step-10 tool
    # refuses an existing --out-dir, so it makes its own; every write stays
    # under $NEW either way.
    export PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$NEW/_tmp"
    export MPLCONFIGDIR="$NEW/_mpl"
    echo "NEW=$NEW (recorded in $NEW_POINTER)"
    echo "   PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE TMPDIR=$TMPDIR MPLCONFIGDIR=$MPLCONFIGDIR"
    ok_banner 1
}

step_2() {
    banner 2 "deploy-and-verify"
    cp -R "$STAGE/v18_band" "$NEW/code/"
    cp -R "$STAGE/analysis" "$NEW/code/"
    cp -R "$STAGE/tools" "$NEW/code/"
    "$PY" - "$STAGE" "$NEW" <<'PYEOF'
import hashlib, os, sys
stage, new = sys.argv[1], sys.argv[2]
man = {}
with open(os.path.join(stage, "DELIVERY_SHA256.txt")) as f:
    for ln, line in enumerate(f, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        h, rel = line.split(None, 1)
        rel = rel.strip()
        if not rel.startswith(("v18_band/", "analysis/", "tools/")):
            sys.exit(f"BAD DELIVERY_SHA256.txt line {ln}: {line!r}")
        if rel in man:
            sys.exit(f"BAD DELIVERY_SHA256.txt line {ln}: duplicate entry {rel}")
        man[rel] = h
have, base = {}, os.path.join(new, "code")
for d, dirs, files in os.walk(base):
    dirs[:] = [x for x in dirs if x != "__pycache__"]
    for fn in files:
        p = os.path.join(d, fn)
        have[os.path.relpath(p, base)] = hashlib.sha256(
            open(p, "rb").read()).hexdigest()
missing = sorted(set(man) - set(have))
extra = sorted(set(have) - set(man))
differ = sorted(r for r in set(man) & set(have) if man[r] != have[r])
for r in missing:
    print(f"MISSING {r}")
for r in extra:
    print(f"EXTRA   {r}")
for r in differ:
    print(f"DIFFER  {r} (manifest {man[r][:16]}... vs deployed {have[r][:16]}...)")
if missing or extra or differ:
    sys.exit(f"deploy check FAILED: {len(missing)} missing, {len(extra)} extra, "
             f"{len(differ)} differing — the deployed tree does not match the delivery")
print(f"deploy check ok: {len(man)} files match DELIVERY_SHA256.txt exactly")
PYEOF
    ok_banner 2
}

step_3() {
    banner 3 "extras-from-package-spec"
    local layout pkg_layout staged_layout
    layout="$(spec_layout_csv)"
    [ -f "$layout" ] || die "spec layout csv does not exist: $layout"
    "$PY" "$NEW/code/v18_band/make_extra_conditions.py" \
          --spec "$PKG/spec.json" \
          --mask "$ROOT/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc" \
          --layout-csv "$layout" \
          --out-dir "$NEW/inputs/extras"
    # a PACKAGE-LOCAL layout csv (E2) is staged under $NEW/inputs so the run
    # reads its copy, not the staging tree; its integrity is pinned
    # transitively -- the extras are re-derived from it above and must pass
    # the value-level comparison below, so a tampered layout cannot pass.
    pkg_layout="$PKG/$(basename "$layout")"
    if [ "$layout" = "$pkg_layout" ]; then
        staged_layout="$NEW/inputs/$(basename "$layout")"
        [ ! -e "$staged_layout" ] || die "refusing: $staged_layout already exists"
        cp "$layout" "$staged_layout"
        echo "   staged package layout csv -> $staged_layout"
    fi
    # BEGIN STEP3_VALUE_COMPARE (also independently runnable; see report)
    "$PY" - "$PKG" "$NEW/inputs/extras" <<'PYEOF'
import hashlib
import json
import os
import sys

import numpy as np
from netCDF4 import Dataset

pkg, outdir = sys.argv[1], sys.argv[2]
delivered = os.path.join(pkg, "extras")
summary_name = "regen_vs_delivered.json"

def entries(path):
    # The summary is this comparator's archive output, not an input condition.
    return {name for name in os.listdir(path) if name != summary_name}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

want = {}
with open(os.path.join(pkg, "expected.sha256")) as f:
    for line_no, line in enumerate(f, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(None, 1)
        if len(fields) != 2:
            print(f"FAILED expected.sha256 line {line_no}: malformed manifest entry")
            sys.exit(1)
        digest, name = fields
        want[name.strip()] = digest

manifest_names = set(want)
delivered_nc = {name for name in os.listdir(delivered)
                if name.endswith(".nc") and os.path.isfile(os.path.join(delivered, name))}
regen_nc = {name for name in os.listdir(outdir)
            if name.endswith(".nc") and os.path.isfile(os.path.join(outdir, name))}

failures = []
if not manifest_names:
    failures.append("expected.sha256: empty manifest")

# The manifest is the contract for the condition-file collection.  Report
# each side of each set difference by name so a missing manifest line cannot
# be hidden by comparing only the two directories.
for name in sorted(manifest_names - delivered_nc):
    failures.append(f"{name}: missing from delivered extras (listed in expected.sha256)")
for name in sorted(manifest_names - regen_nc):
    failures.append(f"{name}: missing from regenerated extras (listed in expected.sha256)")
for name in sorted((delivered_nc | regen_nc) - manifest_names):
    sides = []
    if name in delivered_nc:
        sides.append("delivered extras")
    if name in regen_nc:
        sides.append("regenerated extras")
    failures.append(f"{name}: missing from expected.sha256 (present in "
                    f"{' and '.join(sides)})")

# --from-step 3 must still authenticate the delivered package, even though
# step 0 is skipped on resume.
hash_checked = 0
hash_ok = 0
for name in sorted(manifest_names & delivered_nc):
    hash_checked += 1
    got = sha256(os.path.join(delivered, name))
    if got != want[name]:
        failures.append(f"{name}: delivered sha256 differs from expected.sha256 "
                        f"(expected {want[name][:16]}..., got {got[:16]}...)")
    else:
        hash_ok += 1

def same_value(left, right):
    try:
        return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))
    except TypeError:  # numpy scalar/string attributes on older numpy builds
        return left == right

def attrs_equal(left, right, where):
    la, ra = set(left.ncattrs()), set(right.ncattrs())
    if la != ra:
        return False, f"{where}: attribute names differ ({sorted(la)} vs {sorted(ra)})"
    for name in sorted(la):
        if not same_value(left.getncattr(name), right.getncattr(name)):
            return False, f"{where}: attribute {name!r} differs"
    return True, ""

def compare_netcdf(name, delivered_path, regen_path):
    """Return (record, failures); all six gates are explicit below."""
    failures = []
    record = {"filename": name, "sha256_delivered": sha256(delivered_path),
              "sha256_regenerated": sha256(regen_path)}
    try:
        with Dataset(delivered_path, "r") as d, Dataset(regen_path, "r") as r:
            d.set_auto_mask(False)
            r.set_auto_mask(False)

            # (b) NetCDF format, dimensions, variables, dtype/shape, attrs.
            if d.data_model != r.data_model or d.file_format != r.file_format:
                failures.append(f"{name}: NetCDF format differs "
                                f"({d.data_model}/{d.file_format} vs "
                                f"{r.data_model}/{r.file_format})")
            if list(d.dimensions) != list(r.dimensions):
                failures.append(f"{name}: dimension names/order differ")
            else:
                for dim in d.dimensions:
                    dd, rr = d.dimensions[dim], r.dimensions[dim]
                    if (len(dd), dd.isunlimited()) != (len(rr), rr.isunlimited()):
                        failures.append(f"{name}: dimension {dim!r} differs")
            if list(d.variables) != list(r.variables):
                failures.append(f"{name}: variable names/order differ")
            else:
                for var in d.variables:
                    dv, rv = d.variables[var], r.variables[var]
                    if (dv.dimensions != rv.dimensions or dv.dtype != rv.dtype or
                            dv.shape != rv.shape):
                        failures.append(f"{name}: variable {var!r} dtype/shape/dims differ")
                    ok, why = attrs_equal(dv, rv, f"{name}: variable {var!r}")
                    if not ok:
                        failures.append(why)
            ok, why = attrs_equal(d, r, f"{name}: global")
            if not ok:
                failures.append(why)

            for coord in ("lat", "lon"):  # (c) coordinate payloads byte-for-byte.
                if coord not in d.variables or coord not in r.variables:
                    failures.append(f"{name}: missing {coord!r} variable")
                elif np.asarray(d.variables[coord][:]).tobytes(order="C") != \
                        np.asarray(r.variables[coord][:]).tobytes(order="C"):
                    failures.append(f"{name}: {coord} bytes differ")

            if "dsst" not in d.variables or "dsst" not in r.variables:
                failures.append(f"{name}: missing 'dsst' variable")
            else:
                da = np.asarray(d.variables["dsst"][:])
                ra = np.asarray(r.variables["dsst"][:])
                if da.shape != ra.shape:
                    failures.append(f"{name}: dsst shape differs")
                else:
                    # (d) nonzero footprint must be element-for-element equal.
                    if not np.array_equal(da != 0, ra != 0):
                        failures.append(f"{name}: dsst nonzero footprint differs")
                    # (e) maximum absolute value equality at 1e-12 K.
                    dmax = float(np.max(np.abs(da)))
                    rmax = float(np.max(np.abs(ra)))
                    record["max_abs_value_delivered_K"] = dmax
                    record["max_abs_value_regenerated_K"] = rmax
                    if not np.isclose(dmax, rmax, rtol=0.0, atol=1e-12):
                        failures.append(f"{name}: dsst max|value| differs "
                                        f"({dmax:.17g} vs {rmax:.17g} K; tol 1e-12 K)")
                    # (f) every dsst value must agree within 1e-9 K.
                    delta = np.abs(da.astype(np.float64) - ra.astype(np.float64))
                    max_delta = float(np.max(delta))
                    record["max_abs_delta_K"] = max_delta
                    if not np.isfinite(max_delta) or max_delta > 1e-9:
                        failures.append(f"{name}: dsst |delta| max {max_delta:.17g} K "
                                        f"exceeds 1e-9 K")
    except Exception as exc:
        failures.append(f"{name}: NetCDF comparison error: {exc}")
    return record, failures

delivered_names = entries(delivered)
regen_names = entries(outdir)
missing = sorted(delivered_names - regen_names)
extra = sorted(regen_names - delivered_names)
for name in missing:
    if not name.endswith(".nc"):
        failures.append(f"{name}: FAILED file collection (missing from regenerated extras)")
for name in extra:
    if not name.endswith(".nc"):
        failures.append(f"{name}: FAILED file collection (extra in regenerated extras)")

records = []
for name in sorted(delivered_names & regen_names):
    if name == "extra_manifest.json":
        # Its absolute paths and embedded per-file byte hashes are necessarily
        # machine-specific; the NetCDF files carry the six value-level gates.
        try:
            json.load(open(os.path.join(delivered, name)))
            json.load(open(os.path.join(outdir, name)))
        except Exception as exc:
            failures.append(f"{name}: manifest JSON is unreadable: {exc}")
        continue
    if name not in manifest_names:
        if not name.endswith(".nc"):
            failures.append(f"{name}: FAILED unexpected non-NetCDF extras entry")
        continue
    if not name.startswith("dsst_") or not name.endswith(".nc"):
        failures.append(f"{name}: FAILED unexpected non-NetCDF extras entry")
        continue
    record, file_failures = compare_netcdf(
        name, os.path.join(delivered, name), os.path.join(outdir, name))
    records.append(record)
    failures.extend(file_failures)

print(f"delivered expected.sha256 hashes: {hash_ok}/{hash_checked} OK")
if failures:
    for failure in failures:
        print(f"FAILED {failure}")
    sys.exit(f"value-level extras comparison FAILED: {len(failures)} issue(s)")

for record in records:
    print(f"{record['filename']}: max|Δ|={record['max_abs_delta_K']:.17g} K "
          f"delivered_sha256={record['sha256_delivered']} "
          f"regenerated_sha256={record['sha256_regenerated']}")
summary = {
    "status": "PASS",
    "delivered_extras": delivered,
    "regenerated_extras": outdir,
    "file_set": {"delivered": sorted(delivered_names), "regenerated": sorted(regen_names)},
    "tolerances": {"max_abs_value_K": 1e-12, "max_abs_delta_K": 1e-9},
    "files": records,
    "manifest_sha256_delivered": sha256(os.path.join(delivered, "extra_manifest.json")),
    "manifest_sha256_regenerated": sha256(os.path.join(outdir, "extra_manifest.json")),
}
with open(os.path.join(outdir, summary_name), "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
    f.write("\n")
print(f"extras value-level comparison PASS: {len(records)} NetCDF files; "
      f"manifest entries = {len(manifest_names)} = delivered = regenerated; "
      f"summary={os.path.join(outdir, summary_name)}")
PYEOF
    ok_banner 3
}

step_4() {
    banner 4 "configs"
    "$PY" - "$STAGE" "$NEW" "$ROOT" "$SERVER_ROOT_PREFIX" "$PKG" <<'PYEOF'
import json, os, sys
stage, new, root, prefix, pkg = sys.argv[1:6]

def rebase(p):   # the package templates carry the server prefix; on the
    return p.replace(prefix, root + os.sep, 1) if p.startswith(prefix) else p  # real server this is the identity

def rp(p):
    return os.path.realpath(p)

spec = json.load(open(os.path.join(pkg, "spec.json")))
extras = [c["cond_id"] for c in spec["conditions"]]
spec_layout = spec.get("layout_csv") or "barsugli2006_fig3_layout.csv"
pkg_layout = os.path.join(pkg, spec_layout)
s2 = json.load(open(os.path.join(root, "sst_patch_runs", "main_v2", "configs",
                                 "config_20260920T155240Z.json")))
COMMON = ("seed_base", "time_seed", "block_size", "variables", "sampler",
          "base_state", "modality")
for name, months, n_blocks in (("smoke", [1], 1), ("full", list(range(1, 13)), 8)):
    cfg = json.load(open(os.path.join(pkg, f"config_{name}.json")))
    cfg["run_name"] = os.path.basename(pkg) + "_" + name
    cfg["out_root"] = os.path.join(new, "runs", name)
    cfg["conditions"] = dict(cfg["conditions"])
    cfg["conditions"]["extra_manifest"] = os.path.join(new, "inputs",
                                                       "extras",
                                                       "extra_manifest.json")
    cfg["inputs"] = {k: rebase(v) for k, v in cfg["inputs"].items()}
    cfg["conditions"]["patch_manifest"] = rebase(cfg["conditions"]["patch_manifest"])
    # the ONE tolerated inputs difference: a package-local layout csv (E2),
    # staged under $NEW/inputs by step 3 -- the config reads the run's own
    # copy, exactly like extra_manifest reads the step-3 product
    if os.path.exists(pkg_layout):
        cfg["inputs"]["layout_csv"] = os.path.join(new, "inputs",
                                                  spec_layout)
    problems = []
    if not rp(cfg["out_root"]).startswith(rp(new) + os.sep):     # the card's own assertion
        problems.append(f"out_root {cfg['out_root']!r} resolves outside $NEW ({rp(cfg['out_root'])})")
    if cfg["conditions"]["extra_manifest"] != os.path.join(new, "inputs", "extras", "extra_manifest.json"):
        problems.append("extra_manifest does not point at the step-3 product")
    for k in COMMON:
        if cfg[k] != s2[k]:
            problems.append(f"key {k!r} differs from the stage-2 final config")
    for k, v in s2["inputs"].items():
        # the ONE tolerated inputs difference: the package layout csv (E2),
        # rewritten above to the step-3 staging copy under $NEW/inputs
        if k == "layout_csv" and os.path.exists(pkg_layout):
            if cfg["inputs"][k] != os.path.join(new, "inputs", spec_layout):
                problems.append(f"inputs.layout_csv {cfg['inputs'][k]!r} is not "
                                f"the staged copy {os.path.join(new, 'inputs', spec_layout)!r}")
            continue
        if cfg["inputs"][k] != rebase(v):
            problems.append(f"inputs.{k} differs from the stage-2 final config")
    if cfg["months"] != months or cfg["n_blocks"] != n_blocks:
        problems.append(f"months/n_blocks are not {months}/{n_blocks}")
    if name == "full" and (cfg["months"] != s2["months"]
                           or cfg["n_blocks"] != s2["n_blocks"]):
        problems.append("full run must share months/n_blocks with stage 2")
    if cfg["conditions"]["patch_ids"] != []:
        problems.append("patch_ids must be []")
    if cfg["conditions"]["extra_ids"] != extras:
        problems.append("extra_ids are not the package spec order")
    for c in ("zero", "unif_p2", "unif_m2"):        # every package carries the controls
        if c not in cfg["conditions"]["extra_ids"]:
            problems.append(f"control condition {c!r} missing from extra_ids")
    for k, v in cfg["inputs"].items():
        if not os.path.exists(v):
            problems.append(f"inputs.{k} does not exist: {v}")
    if problems:
        for p in problems:
            print("  !! " + p)
        sys.exit(f"config generation FAILED for {name}")
    dest = os.path.join(new, "runs", name + ".json")
    if os.path.exists(dest):
        sys.exit(f"refusing to overwrite existing {dest}")
    with open(dest, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    n_units = len(extras) * len(months) * n_blocks
    print(f"   wrote {dest} (out_root {cfg['out_root']}, realpath under $NEW; "
          f"{len(extras)} conditions x {len(months)} months x {n_blocks} blocks "
          f"= {n_units} units)")
PYEOF
    ok_banner 4
}

step_5() {
    banner 5 "audit-inputs"
    local name
    for name in smoke full; do
        echo "--- input audit: $name"
        "$PY" "$NEW/code/v18_band/launch_workers.py" \
              --config "$NEW/runs/$name.json" --audit-inputs-only
    done
    ok_banner 5
}

launch_one() {   # $1 cfg path, $2 gpus, $3 tag — the ONE launch path (helper)
    EVID="$NEW/logs" ACC_VENV_ACTIVATE="" PYTHON_BIN="$PY" PYTHON3_BIN="$PY" \
        bash "$NEW/code/v18_band/acc_launch_v4.sh" \
             "$NEW/code/v18_band" "$1" "$2" "$3" 120 600 30
    # the helper = launch -> watchdog -> guard -> last-resort supervisor,
    # everything it starts is bound to this config's out_root under $NEW
}

poll_status() {  # $1 cfg, $2 timeout s, $3 poll interval s
    local cfg="$1" timeout="$2" interval="$3" waited=0 out
    while :; do
        if out="$("$PY" "$NEW/code/v18_band/launch_workers.py" \
                       --config "$cfg" --status 2>&1)"; then
            printf '%s\n' "$out" | tail -n 4 | sed 's/^/   /'
            return 0
        fi
        printf '   waiting (%ss/%ss): %s\n' "$waited" "$timeout" \
               "$(printf '%s\n' "$out" | tail -n 1)"
        if [ "$waited" -ge "$timeout" ]; then
            printf '%s\n' "$out"
            die "timed out after ${timeout}s waiting for run completion ($cfg); full status output above"
        fi
        sleep "$interval"
        waited=$((waited + interval))
    done
}

verify_args() {   # spec allow-list -> repeated --allow-identity-diff flags
    local allow t
    allow="$(spec_allow_identity_diff)"
    for t in ${allow//,/ }; do
        [ -n "$t" ] && printf ' --allow-identity-diff %s' "$t"
    done
}

step_6() {
    banner 6 "smoke"
    launch_one "$NEW/runs/smoke.json" "$SMOKE_GPUS" "smoke_$(uts)"
    poll_status "$NEW/runs/smoke.json" "$SMOKE_TIMEOUT_S" "$SMOKE_POLL_S"
    # shellcheck disable=SC2046
    "$PY" "$NEW/code/tools/verify_control_units.py" \
          --new-run "$NEW/runs/smoke" --stage2-run "$STAGE2_RUN" \
          --code-dir "$NEW/code/v18_band" --months 1 --blocks 0 \
          --allow-identity-diff months $(verify_args)
    ok_banner 6
}

step_7() {
    banner 7 "full-run"
    launch_one "$NEW/runs/full.json" "$FULL_GPUS" "full_$(uts)"
    poll_status "$NEW/runs/full.json" "$FULL_TIMEOUT_S" "$FULL_POLL_S"
    ok_banner 7
}

step_8() {
    banner 8 "HARD-GATE-192"
    local gate
    if gate="$("$PY" "$NEW/code/tools/verify_control_units.py" \
                     --new-run "$NEW/runs/full" --stage2-run "$STAGE2_RUN" \
                     --code-dir "$NEW/code/v18_band" $(verify_args) 2>&1)"; then
        printf '%s\n' "$gate"
    else
        printf '%s\n' "$gate"
        die "STEP 8 HARD GATE FAILED — the run does NOT reproduce stage 2 bitwise; reduce/analysis/readings are unreachable in this script"
    fi
    case "$gate" in
        *"192/192 units bitwise-identical"*) : ;;
        *) die "hard gate did not report 192/192 units bitwise-identical" ;;
    esac
    echo "gate coverage: the 192/192 comparison covers the unif_p2/unif_m2"
    echo "   controls only (2 arms x 12 months x 8 blocks); this package's new"
    echo "   conditions are not part of the stage-2 run and are accepted via"
    echo "   the step-5 input audit (per-file sha256 + recipe re-derivation)"
    echo "   plus every unit's recorded dsst_sha256."
    ok_banner 8
}

step_9() {
    banner 9 "reduce-analysis"
    resolve_frozen     # --only-step 9 must work without step 0 having run
    require_empty "$NEW/reduce"
    require_empty "$NEW/analysis"
    "$PY" "$RED/reduce_runs.py" \
          --run-dir "$NEW/runs/full" \
          --geometry "$ROOT/sst_patch_inputs/hpx_geometry.npz" \
          --ocean-mask-hpx "$ROOT/sst_patch_inputs/hpx_ocean_mask.npz" \
          --ocean-mask-1deg "$ROOT/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc" \
          --out-dir "$NEW/reduce"
    "$PY" "$RED/barsugli_analysis.py" \
          --reduce-dir "$NEW/reduce" --out-dir "$NEW/analysis" --no-smooth
    ok_banner 9
}

step_10() {
    banner 10 "readings-vs-predictions"
    [ ! -e "$NEW/readings" ] || die "refusing: $NEW/readings already exists (the frozen comparison would be destroyed)"
    "$PY" "$NEW/code/analysis/queue_readings.py" \
          --new-csv "$NEW/analysis/sensitivity_barsugli.csv" \
          --stage2-csv "$STAGE/main_v2_stage2_sensitivity_barsugli.csv" \
          --pkg "$PKG" \
          --out-dir "$NEW/readings"
    echo "readings + prediction comparison above; tables in $NEW/readings (exit 0 = complete, 2 = refusal)"
    ok_banner 10
}

# ================================================================== dispatch ==
is_uint() { case "$1" in ''|*[!0-9]*) return 1 ;; esac; return 0; }
FROM_STEP=0
ONLY_STEP=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --from-step) FROM_STEP="$2"; shift 2 ;;
        --only-step) ONLY_STEP="$2"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
if ! is_uint "$FROM_STEP" || [ "$FROM_STEP" -gt 10 ]; then
    printf 'bad --from-step (0..10): %s\n' "$FROM_STEP" >&2; exit 2
fi
if [ -n "$ONLY_STEP" ] && { ! is_uint "$ONLY_STEP" || [ "$ONLY_STEP" -gt 10 ]; }; then
    printf 'bad --only-step (0..10): %s\n' "$ONLY_STEP" >&2; exit 2
fi

printf 'run_queued_experiment.sh Q2 — ROOT=%s STAGE=%s PY=%s\n' "$ROOT" "$STAGE" "$PY"
printf 'package: %s (pointer %s)\n' "$PKG" "$NEW_POINTER"
if [ -n "$ONLY_STEP" ]; then
    printf 'mode: --only-step %s\n' "$ONLY_STEP"
else
    printf 'mode: --from-step %s\n' "$FROM_STEP"
fi

run_step() {
    case "$1" in
        0) step_0 ;;
        1) step_1 ;;
        2) read_back_new; step_2 ;;
        3) read_back_new; step_3 ;;
        4) read_back_new; step_4 ;;
        5) read_back_new; step_5 ;;
        6) read_back_new; step_6 ;;
        7) read_back_new; step_7 ;;
        8) read_back_new; step_8 ;;
        # no entry into 9/10 without the 192/192 hard gate of THIS run having
        # just passed - resume paths re-run step 8 unconditionally.
        9) read_back_new; reprotect_frozen; step_8; step_9 ;;
        10) read_back_new; reprotect_frozen; step_8; step_10 ;;
        *) die "no such step: $1" ;;
    esac
}

if [ -n "$ONLY_STEP" ]; then
    run_step "$ONLY_STEP"
else
    n="$FROM_STEP"
    while [ "$n" -le 10 ]; do
        run_step "$n"
        n=$((n + 1))
    done
fi
printf '\n=== DONE %s (NEW=%s)\n' "$(utc)" "$NEW"
