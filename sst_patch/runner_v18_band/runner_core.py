"""Pure-numpy core of the SST-patch ensemble runner (INTERFACE v2).

Runs on both the local machine (Python 3.14, numpy 2.5) and salamander
(Python 3.12, numpy 1.26.4): no numpy-2-only APIs, no torch / xarray /
earth2studio.  run_worker.py is the adapter that owns the real model;
everything it needs besides the model lives here.

v2 (2026-09-19, after design audit R6): sha256-stratified 6-hour time table
instead of the golden ratio, per-sample seeds, experiment identity, an
append-only run manifest, a pre-launch input audit, and exact 1-deg cell
areas.  Interface: sst_patch/INTERFACE.md v2.

v2.1 (2026-09-19, after code audit R7): finite-safe metadata comparisons
(NaN / inf never pass), manifest-vs-layout-csv geometry checks, recomputed
ocean_mean_dsst_K for patches and extras, a unified warm/cold pair check
over all selected conditions, HEALPix geometry / ocean-mask gates (nside 64
NEST, mask regenerated from the frozen 1-deg mask, optional earth2grid
comparison), dtype/shape-strict unit validation (no truncating compares),
and unit quarantine helpers.

v2.2 (2026-09-19, after confirm audit R7b): explicit required-key lists for
patch-manifest / extra / condition records (missing key or null required
value is an error; the patch manifest's top-level mask sha256 must exist,
be 64 hex and match the frozen mask file), a strictly integer scalar nside
(no int() truncation of 64.9), key-set-aware condition-record comparison
plus duplicate cond_id detection on both manifest sides, config bytes read
once (load_config_bytes), dtype/format/history-membership checks on the
unit's config_sha256, and the --status completeness helpers (progress-log
unit writers, condition-audit parsing / coverage / cross-worker comparison
rules, per-launch and per-worker env-log requirements).

v2.3 (2026-09-19, after final audit R7c): run completeness no longer
shrinks with the progress logs — every valid unit must be attributable to
a (launch, worker) via that launch's progress done-lines
(attribute_units); the condition audit gets a full line schema (required
keys, types, finiteness, base/zero exactly-zero and nonzero-perturbation
encoded-change semantics, unique (identity, cond, worker) keys) and the
cross-worker rules compare ALL lines of a group pairwise; env logs are
required per (launch, worker that wrote units in that launch) and are
parsed for identity + config-snapshot binding; the manifest itself is
checked (condition-record keys, units_expected, config_history snapshot
existence + sha256).  launch_stamps / manifest_problems /
collect-unit-writers helpers shared by --status and watch_run.py.
"""
from __future__ import annotations

import calendar
import csv
import glob
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone

import numpy as np

import make_extra_conditions as mec
import patchlib as pl

ALLOWED_PREFIX = "$CBOTTLE_DATA/"
N_HPX = 49152                    # HEALPix nside 64 (12 * 64^2), NEST order
COND_ID_RE = r"^[A-Za-z0-9_]{1,40}$"
SHA256_RE = r"[0-9a-f]{64}"

CARRIER_YEAR = 2001              # fixed by INTERFACE §2; not a config key
TIME_ALGO = "strat4x6h-sha256-v1"
SEED_ALGO = "seed_base_plus_10000m_10b_k_v1"
SAMPLING_PATH = "per_sample_latents_v1"
R_EARTH_KM = 6371.0
HPX_CELL_AREA_KM2 = 4.0 * np.pi * R_EARTH_KM ** 2 / N_HPX
INPUT_KEYS = ("ocean_mask_nc", "layout_csv", "geometry", "hpx_ocean_mask")

UNIT_KEYS = ("fields", "variables", "times", "sample_index", "hour_bin", "seeds",
             "cond_id", "month", "block", "identity_sha256", "config_sha256",
             "dsst_sha256", "base_window_sha256", "wall_s")

# R7b #1: the required-key contract of every record class.  A missing key is
# never the same as a null value, and a key whose value must carry data may
# not be null.  (basin / region / members / pair_id are nullable per kind.)
PATCH_RECORD_KEYS = ("filename", "sha256", "patch_id", "amp", "lat_c", "lon_c",
                     "dlat_full", "dlon_full", "ocean_mean_dsst_K")
EXTRA_RECORD_KEYS = ("cond_id", "kind", "amp", "pair_id", "patch_id", "members",
                     "region", "mask_sha256", "filename", "sha256",
                     "ocean_mean_dsst_K")
EXTRA_RECORD_NON_NULL = ("cond_id", "kind", "amp", "mask_sha256", "filename",
                         "sha256", "ocean_mean_dsst_K")
COND_RECORD_KEYS = ("cond_id", "kind", "pair_id", "dsst_file", "dsst_sha256",
                    "patch_id", "members", "amp", "lat_c", "lon_c", "dlat_full",
                    "dlon_full", "basin", "region", "mask_sha256",
                    "ocean_mean_dsst_K")
_COND_NON_NULL = {
    "base": ("cond_id", "kind", "dsst_sha256"),
    "patch": ("cond_id", "kind", "pair_id", "dsst_file", "dsst_sha256",
              "patch_id", "amp", "lat_c", "lon_c", "dlat_full", "dlon_full",
              "mask_sha256", "ocean_mean_dsst_K"),
    "zero": ("cond_id", "kind", "amp", "dsst_file", "dsst_sha256",
             "mask_sha256", "ocean_mean_dsst_K"),
    "uniform": ("cond_id", "kind", "pair_id", "amp", "dsst_file", "dsst_sha256",
                "region", "mask_sha256", "ocean_mean_dsst_K"),
    "patch_amp": ("cond_id", "kind", "pair_id", "amp", "dsst_file",
                  "dsst_sha256", "patch_id", "mask_sha256", "ocean_mean_dsst_K"),
    "patch_sum": ("cond_id", "kind", "pair_id", "amp", "dsst_file",
                  "dsst_sha256", "members", "mask_sha256", "ocean_mean_dsst_K"),
}

# R7b #6 / INTERFACE (client's wording): the cross-worker comparison rules of
# one (identity, cond) group of condition-audit lines.
AUDIT_INTEGRAL_REL_TOL = 1e-6
AUDIT_INTEGRAL_ABS_TOL = 1e-9        # exact zeros on both sides must pass

# Base-window order: Y-1 Dec, Y Jan..Dec, Y+1 Jan.
_CLIM_WINDOW_MONTHS = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1]


# --------------------------------------------------------------- hashes / time
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp():
    """Filename-safe UTC stamp for per-launch log names."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ------------------------------------------------------------------ output root
def check_out_root(path, prefix=ALLOWED_PREFIX):
    """path must resolve strictly below prefix (realpath: no '..', no symlink
    escape, no sibling directories, not the prefix itself)."""
    rp = os.path.realpath(os.fspath(path))
    pp = os.path.realpath(os.fspath(prefix))
    if rp == pp or not rp.startswith(pp + os.sep):
        raise ValueError(
            f"path {path!r} resolves to {rp!r}, which is not strictly below {pp!r}")
    return rp


# ------------------------------------------------------------------ time table
def month_days(year, month):
    return calendar.monthrange(year, month)[1]


def bin_candidates(year, month, k):
    """All whole hours 2001-MM-DDTHH:00:00 with day 1..D and hour in bin k
    (hours 6k..6k+5): 6*D candidates."""
    if not 0 <= k <= 3:
        raise ValueError(f"hour bin {k} outside 0..3")
    out = []
    for day in range(1, month_days(year, month) + 1):
        for hour in range(6 * k, 6 * k + 6):
            out.append(f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00:00")
    return out


def _bin_rank(time_seed, month, k, iso):
    return sha256_bytes(f"{time_seed}|{month:02d}|{k}|{iso}".encode("utf-8"))


def time_table(time_seed, months, n_blocks):
    """{month: [[iso_k0, iso_k1, iso_k2, iso_k3] per block]} (INTERFACE §2).
    The candidates of (month, bin k) are ordered by
    sha256(f"{time_seed}|{m:02d}|{k}|{iso}") ascending; block b takes the
    b-th candidate of each bin.  Pure hashlib (no numpy RNG), so the table is
    identical on any Python / numpy; appending blocks never changes earlier
    times."""
    tbl = {}
    for m in months:
        ranked = [sorted(bin_candidates(CARRIER_YEAR, m, k),
                         key=lambda iso: _bin_rank(time_seed, m, k, iso))
                  for k in range(4)]
        for k in range(4):
            if n_blocks > len(ranked[k]):
                raise ValueError(
                    f"time_table: month {m} bin {k} has only {len(ranked[k])} "
                    f"candidates; n_blocks must be <= {len(ranked[k])}")
        tbl[m] = [[ranked[k][b] for k in range(4)] for b in range(n_blocks)]
    return tbl


def time_table_doc(time_seed, months, n_blocks):
    """The JSON-ready form written to time_table.json (INTERFACE §2)."""
    tbl = time_table(time_seed, months, n_blocks)
    return {"time_seed": int(time_seed), "algorithm": TIME_ALGO,
            "times": {f"{m:02d}": tbl[m] for m in sorted(tbl)}}


def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def write_time_table(path, time_seed, months, n_blocks):
    if os.path.exists(path):
        raise ValueError(f"refusing to overwrite existing {path}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _atomic_write_json(path, time_table_doc(time_seed, months, n_blocks))


def verify_time_table_file(path, time_seed, months, n_blocks):
    """(ok, reason): the file must equal the table recomputed from
    (time_seed, months, n_blocks) exactly."""
    if not os.path.exists(path):
        return False, f"missing: {path}"
    try:
        with open(path, "r") as f:
            stored = json.load(f)
    except Exception as e:
        return False, f"cannot read {path}: {e}"
    if stored != time_table_doc(time_seed, months, n_blocks):
        return False, f"{path} differs from the table recomputed from (time_seed, months, n_blocks)"
    return True, "ok"


def time_table_problems(out_root, cfg):
    """Read-only half of update_time_table (R7 #4): None when time_table.json
    is absent (first launch) or a block-prefix of the recomputed table; an
    error string when an already-written time would change.  Writes nothing,
    so the launcher can run every read-only gate before committing."""
    path = os.path.join(out_root, "time_table.json")
    if not os.path.exists(path):
        return None
    want = time_table_doc(cfg["time_seed"], cfg["months"], cfg["n_blocks"])
    try:
        with open(path, "r") as f:
            stored = json.load(f)
    except Exception as e:
        return f"refusing: {path} is not readable JSON ({e})"
    if stored.get("algorithm") != TIME_ALGO:
        return f"refusing: {path} algorithm {stored.get('algorithm')!r} != {TIME_ALGO!r}"
    if stored.get("time_seed") != cfg["time_seed"]:
        return (f"refusing: {path} was written for time_seed "
                f"{stored.get('time_seed')}, this config has {cfg['time_seed']}")
    if not isinstance(stored.get("times"), dict) or not stored["times"]:
        return f"refusing: {path} has no 'times' object to verify against"
    for mm, blocks in stored["times"].items():
        if mm not in want["times"]:
            return f"refusing: {path} has month {mm}, which this config does not"
        if blocks != want["times"][mm][:len(blocks)]:
            return (f"refusing: {path} differs from the recomputed table in month "
                    f"{mm} (already-written times must never change)")
    return None


def update_time_table(out_root, cfg):
    """Commit half (R7 #4): write time_table.json on the first launch; later
    launches extend it in place (prefix-verified; any already-written time
    changing refuses).  Only call after time_table_problems returned None.
    Returns an error string or None."""
    err = time_table_problems(out_root, cfg)
    if err is not None:
        return err
    path = os.path.join(out_root, "time_table.json")
    want = time_table_doc(cfg["time_seed"], cfg["months"], cfg["n_blocks"])
    if not os.path.exists(path):
        os.makedirs(out_root, exist_ok=True)
        _atomic_write_json(path, want)
        return None
    with open(path, "r") as f:
        stored = json.load(f)
    if stored != want:
        _atomic_write_json(path, want)      # prefix-verified growth
    return None


# ------------------------------------------------------------ samples and seeds
def unit_seeds(seed_base, month, block, block_size=4):
    """seed_k = seed_base + 10000*month + 10*block + k (INTERFACE §2),
    independent of the condition; unique for month 1..12, block 0..167."""
    return (int(seed_base) + 10000 * int(month) + 10 * int(block)
            + np.arange(int(block_size), dtype="int64"))


def build_units(cfg, cond_ids, ttable=None):
    """All units sorted by (block, month, condition order).  A unit is one
    batch of the block's 4 times in bin order k = 0..3."""
    bs = cfg["block_size"]
    if ttable is None:
        ttable = time_table(cfg["time_seed"], cfg["months"], cfg["n_blocks"])
    units = []
    for block in range(cfg["n_blocks"]):
        for month in cfg["months"]:
            for cond_id in cond_ids:
                isos = list(ttable[month][block])
                units.append({
                    "cond_id": cond_id, "month": month, "block": block,
                    "seeds": unit_seeds(cfg["seed_base"], month, block, bs),
                    "times": [datetime.fromisoformat(s) for s in isos],
                    "times_iso": isos,
                    "sample_index": np.arange(block * bs, (block + 1) * bs,
                                              dtype="int64"),
                    "hour_bin": np.arange(bs, dtype="int64")})
    return units


def partition(units, worker, n_workers):
    if not 0 <= worker < n_workers:
        raise ValueError(f"worker {worker} out of range 0..{n_workers - 1}")
    return list(units[worker::n_workers])


# ------------------------------------------------------------ SST window / base
def _ym_index(time_values):
    """(years, months) arrays from a datetime64 time axis."""
    mi = np.asarray(time_values).astype("datetime64[M]").astype("int64")
    return mi // 12 + 1970, mi % 12 + 1


def _lookup_month(time_values, year, month, y, m):
    hits = np.nonzero((y == year) & (m == month))[0]
    if hits.size != 1:
        raise ValueError(
            f"SST time axis: expected exactly one {year:04d}-{month:02d} entry, "
            f"found {hits.size}")
    return int(hits[0])


def window_indices(time_values, year):
    """14 indices: Y-1 Dec, Y Jan..Dec, Y+1 Jan (each asserted by year/month)."""
    y, m = _ym_index(time_values)
    targets = [(year - 1, 12)] + [(year, mm) for mm in range(1, 13)] + [(year + 1, 1)]
    return np.array([_lookup_month(time_values, yy, mm, y, m) for yy, mm in targets],
                    dtype="int64")


def climatology(tosbcs, time_values, y0, y1):
    """(12, ...) float64; month m is the mean over years y0..y1 (count asserted)."""
    y, m = _ym_index(time_values)
    out = np.empty((12,) + tosbcs.shape[1:], dtype="float64")
    for mm in range(1, 13):
        idx = np.nonzero((y >= y0) & (y <= y1) & (m == mm))[0]
        if idx.size != y1 - y0 + 1:
            raise ValueError(
                f"climatology month {mm}: found {idx.size} of {y1 - y0 + 1} "
                f"years in [{y0}, {y1}]")
        out[mm - 1] = tosbcs[idx].astype("float64").mean(axis=0)
    return out


def base_window(cfg, tosbcs, time_values):
    """(14, 180, 360) float32 base-state SST window in carrier order
    (Dec, Jan..Dec, Jan).  climatology: calendar months [12, 1..12, 1] of the
    y0..y1 mean.  actual: the SST source year's own window values (Y-1 Dec,
    Y Jan..Dec, Y+1 Jan) — they are written onto the 2001 carrier window, so
    sample times always stay in 2001 (INTERFACE §2, §4)."""
    bs = cfg["base_state"]
    if bs["kind"] == "actual":
        w = tosbcs[window_indices(time_values, bs["sst_year"])]
    else:
        y0, y1 = bs["clim_years"]
        w = climatology(tosbcs, time_values, y0, y1)[[m - 1 for m in _CLIM_WINDOW_MONTHS]]
    return np.ascontiguousarray(w, dtype="float32")


def window_sha256(arr):
    """sha256 of the float32 window bytes, C order (INTERFACE §3)."""
    return sha256_bytes(np.ascontiguousarray(arr, dtype="float32").tobytes(order="C"))


# ------------------------------------------------------------------ interpolation
def interp_linear(window_times, window_values, times):
    """Linear interpolation of window_values (along axis 0) at times, float64
    arithmetic, same semantics as xarray.interp(method='linear').  Query times
    outside [first, last] window time raise."""
    wt = np.asarray(window_times).astype("datetime64[ns]").astype("int64")
    t = np.asarray(times).astype("datetime64[ns]").astype("int64")
    v = np.asarray(window_values, dtype="float64")
    if wt.size < 2 or np.any(np.diff(wt) <= 0):
        raise ValueError("window_times must be strictly increasing (>= 2 entries)")
    if t.size == 0:
        return np.empty((0,) + v.shape[1:], dtype="float64")
    if t.min() < wt[0] or t.max() > wt[-1]:
        raise ValueError(f"query time outside window [{wt[0]}, {wt[-1]}]")
    i = np.clip(np.searchsorted(wt, t, side="right") - 1, 0, wt.size - 2)
    w = ((t - wt[i]) / (wt[i + 1] - wt[i])).reshape((t.size,) + (1,) * (v.ndim - 1))
    return v[i] * (1.0 - w) + v[i + 1] * w


# ------------------------------------------------------------------- 1-deg areas
def cell_areas_km2(lat, lon):
    """Exact PCMDI cell areas R^2 * dlam * (sin(phi_top) - sin(phi_bot)) in
    km^2; sums to 4*pi*R^2 over the whole grid."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    dlam = float(np.deg2rad(lon[1] - lon[0]))
    a = R_EARTH_KM ** 2 * dlam * (np.sin(np.deg2rad(lat + 0.5))
                                  - np.sin(np.deg2rad(lat - 0.5)))
    return np.repeat(a[:, None], lon.size, axis=1)


def integral_1deg_K_km2(field, lat=None, lon=None):
    """Sum of field * exact cell area over ALL cells (K km^2)."""
    if lat is None or lon is None:
        lat, lon = pl.canonical_grid()
    return float(np.sum(np.asarray(field, dtype="float64")
                        * cell_areas_km2(lat, lon)))


# ------------------------------------------------------------------- dSST files
def read_dsst(path, expected_sha256):
    """Read + fully verify a dSST file (sha256, PCMDI 1-deg grid, shape,
    finite); return the (180, 360) float64 field."""
    got = sha256_file(path)
    if got != expected_sha256:
        raise ValueError(f"{path}: sha256 mismatch (file {got}, expected {expected_sha256})")
    field, lat, lon = pl.read_patch_nc(path)
    clat, clon = pl.canonical_grid()
    if field.shape != (pl.NLAT, pl.NLON) or not np.array_equal(lat, clat) \
            or not np.array_equal(lon, clon):
        raise ValueError(f"{path}: not on the PCMDI 1-deg grid (lat -89.5..89.5 x 180, "
                         "lon 0.5..359.5 x 360, exactly)")
    if not np.isfinite(field).all():
        raise ValueError(f"{path}: non-finite dsst values")
    return field.astype("float64")


def _base_record():
    return {"cond_id": "base", "kind": "base", "pair_id": None,
            "dsst_file": None, "dsst_sha256": "", "patch_id": None,
            "members": None, "amp": None, "lat_c": None, "lon_c": None,
            "dlat_full": None, "dlon_full": None, "basin": None, "region": None,
            "mask_sha256": None, "ocean_mean_dsst_K": None}


def condition_record_problems(tag, rec):
    """R7b #1: the required-key contract of one condition record (the records
    run_manifest.json stores and load_conditions builds).  Every key of
    COND_RECORD_KEYS must be present, and the per-kind non-nullable keys must
    carry a value (null is an error, not a value that silently compares)."""
    problems = []
    for k in COND_RECORD_KEYS:
        if k not in rec:
            problems.append(f"{tag}: condition record is missing key {k!r}")
    kind = rec.get("kind")
    for k in _COND_NON_NULL.get(str(kind), ("cond_id", "kind")):
        if rec.get(k) is None:
            problems.append(f"{tag}: condition record key {k!r} must not be "
                            f"null (kind {kind!r})")
    return problems


def duplicate_cond_ids(records):
    """Sorted cond_ids that appear more than once (R7b #3: a dict comparison
    would silently collapse them)."""
    ids = [c.get("cond_id") for c in records if isinstance(c, dict)]
    return sorted({i for i in ids if ids.count(i) > 1})


def _patch_manifest(cc):
    mpath = os.path.abspath(cc["patch_manifest"])
    with open(mpath, "r") as f:
        man = json.load(f)
    files = man.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{mpath}: manifest has no 'files' list")
    by_patch, order = {}, []
    for r in files:
        pid = r.get("patch_id")
        if pid not in by_patch:
            by_patch[pid] = []
            order.append(pid)
        by_patch[pid].append(r)
    return mpath, man, by_patch, order


def _select_patches(mpath, by_patch, order, patch_ids):
    if patch_ids is None:
        return list(order)
    missing = [p for p in patch_ids if p not in by_patch]
    if missing:
        raise ValueError(f"{mpath}: no files for patch id(s) {missing}")
    wanted = set(patch_ids)
    return [p for p in order if p in wanted]     # keep manifest order


def _selected_extras(cc):
    """Selected extra-manifest records (manifest order), with '_dir' set to
    the manifest's directory."""
    epath = cc.get("extra_manifest")
    if not epath:
        return []
    epath = os.path.abspath(epath)
    with open(epath, "r") as f:
        eman = json.load(f)
    recs = eman.get("conditions")
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"{epath}: no 'conditions' list")
    for r in recs:
        if not re.match(COND_ID_RE, str(r.get("cond_id", ""))) \
                or r.get("cond_id") == "base":
            raise ValueError(f"{epath}: bad cond_id {r.get('cond_id')!r}")
    edir = os.path.dirname(epath)
    if cc.get("extra_ids") is None:
        return [dict(r, _dir=edir) for r in recs]
    by = {r["cond_id"]: r for r in recs}
    missing = [i for i in cc["extra_ids"] if i not in by]
    if missing:
        raise ValueError(f"{epath}: no record(s) for extra id(s) {missing}")
    wanted = set(cc["extra_ids"])
    return [dict(r, _dir=edir) for r in recs if r["cond_id"] in wanted]


def load_conditions(cfg):
    """Ordered condition records (INTERFACE §4): base, then manifest patches
    in manifest order (warm before cold per patch), then extras in
    extra-manifest order.  Every dSST file is opened and sha256-checked."""
    cc = cfg["conditions"]
    mpath, man, by_patch, order = _patch_manifest(cc)
    selected = _select_patches(mpath, by_patch, order, cc.get("patch_ids"))

    basins = {}
    with open(cfg["inputs"]["layout_csv"], newline="") as f:
        for row in csv.DictReader(f):
            if row.get("id") and row.get("basin"):
                basins[row["id"]] = row["basin"]
    mask_sha = (man.get("mask") or {}).get("sha256")

    conds = [_base_record()]
    for pid in selected:
        recs = by_patch[pid]
        warm = [r for r in recs if float(r.get("amp", 0.0)) > 0]
        cold = [r for r in recs if float(r.get("amp", 0.0)) < 0]
        if not warm or not cold or len(warm) > 1 or len(cold) > 1:
            raise ValueError(f"patch {pid}: need exactly one warm and one cold file "
                             f"in {mpath} (got {len(warm)} warm / {len(cold)} cold)")
        for r in (warm[0], cold[0]):
            amp = float(r["amp"])
            cond_id = f"{pid}_{'w' if amp > 0 else 'c'}"
            conds.append({
                "cond_id": cond_id, "kind": "patch",
                "pair_id": f"{pid}_a{abs(amp):g}",
                "dsst_file": os.path.join(os.path.dirname(mpath), r["filename"]),
                "dsst_sha256": r["sha256"], "patch_id": pid, "members": None,
                "amp": amp, "lat_c": r.get("lat_c"), "lon_c": r.get("lon_c"),
                "dlat_full": r.get("dlat_full"), "dlon_full": r.get("dlon_full"),
                "basin": basins.get(pid), "region": None,
                "mask_sha256": mask_sha,
                "ocean_mean_dsst_K": r.get("ocean_mean_dsst_K")})
    for e in _selected_extras(cc):
        conds.append({
            "cond_id": e["cond_id"], "kind": e["kind"],
            "pair_id": e.get("pair_id"),
            "dsst_file": os.path.join(e["_dir"], e["filename"]),
            "dsst_sha256": e["sha256"], "patch_id": e.get("patch_id"),
            "members": e.get("members"), "amp": float(e["amp"]),
            "lat_c": None, "lon_c": None, "dlat_full": None, "dlon_full": None,
            "basin": None, "region": e.get("region"),
            "mask_sha256": e.get("mask_sha256"),
            "ocean_mean_dsst_K": e.get("ocean_mean_dsst_K")})
    ids = [c["cond_id"] for c in conds]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate cond_id(s): {dup}")
    for c in conds:
        probs = condition_record_problems(f"condition {c['cond_id']!r}", c)
        if probs:
            raise ValueError("; ".join(probs))
    for c in conds[1:]:  # base has no file
        read_dsst(c["dsst_file"], c["dsst_sha256"])
    return conds


# ------------------------------------------------------------ experiment identity
def identity_payload(cfg, facts):
    """The INTERFACE §4 experiment identity dict.  `facts` holds everything
    the environment provides: checkpoints ([{name, bytes, sha256}]),
    amip_midmonth_sst_sha256, versions ({python, torch, earth2studio,
    cbottle, numpy, xarray}; cbottle null when not resolvable), input_sha256
    ({ocean_mask_nc, geometry, hpx_ocean_mask}), code_sha256
    ({runner_core.py, run_worker.py}) and base_window_sha256.  n_blocks and
    the condition list are excluded (they may grow append-only)."""
    versions = facts["versions"]
    return {
        "amip_midmonth_sst_sha256": str(facts["amip_midmonth_sst_sha256"]),
        "base_state": dict(cfg["base_state"]),
        "base_window_sha256": str(facts["base_window_sha256"]),
        "block_size": int(cfg["block_size"]),
        "carrier_year": CARRIER_YEAR,
        "checkpoints": [{"bytes": int(r["bytes"]), "name": str(r["name"]),
                         "sha256": str(r["sha256"])} for r in facts["checkpoints"]],
        "code_sha256": {str(k): str(v) for k, v in facts["code_sha256"].items()},
        "input_sha256": {k: str(facts["input_sha256"][k]) for k in INPUT_KEYS},
        "modality": str(cfg["modality"]),
        "months": [int(m) for m in cfg["months"]],
        "sampling_path": SAMPLING_PATH,
        "seed_algorithm": SEED_ALGO,
        "seed_base": int(cfg["seed_base"]),
        "sigma_max": float(cfg["sampler"]["sigma_max"]),
        "sampler_steps": int(cfg["sampler"]["sampler_steps"]),
        "time_algorithm": TIME_ALGO,
        "time_seed": int(cfg["time_seed"]),
        "variables": [str(v) for v in cfg["variables"]],
        "versions": {k: (str(versions[k]) if versions.get(k) is not None else None)
                     for k in ("python", "torch", "earth2studio", "cbottle",
                               "numpy", "xarray")},
    }


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def payload_sha256(payload):
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def identity_diff(a, b, prefix=""):
    """Dotted paths of every field that differs between two payloads."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(prefix + k)
            else:
                out.extend(identity_diff(a[k], b[k], prefix + k + "."))
    elif a != b:
        out.append(prefix.rstrip("."))
    return out


def read_identity(out_root):
    path = os.path.join(out_root, "experiment_identity.json")
    if not os.path.exists(path):
        raise ValueError(f"{path} not found: run launch_workers.py first")
    with open(path, "r") as f:
        return json.load(f)


def identity_file_problems(stored):
    """Self-consistency of a stored identity file."""
    if not isinstance(stored, dict) or "payload" not in stored \
            or "identity_sha256" not in stored:
        return ["experiment_identity.json: not a {'identity_sha256', 'payload'} object"]
    if payload_sha256(stored["payload"]) != stored["identity_sha256"]:
        return ["experiment_identity.json: identity_sha256 does not match its own payload"]
    return []


def write_identity(out_root, payload):
    path = os.path.join(out_root, "experiment_identity.json")
    if os.path.exists(path):
        raise ValueError(f"refusing to overwrite existing {path}")
    os.makedirs(out_root, exist_ok=True)
    _atomic_write_json(path, {"identity_sha256": payload_sha256(payload),
                              "payload": payload})


# ------------------------------------------------------------------- unit files
def unit_path(out_root, cond_id, month, block):
    return os.path.join(out_root, "units", cond_id,
                        f"m{month:02d}", f"b{block:03d}.npz")


def write_unit(path, arrays, worker):
    """Atomic unit write: <path>.tmp.w<worker> -> flush -> fsync -> os.replace.
    Refuses to overwrite an existing complete file."""
    if os.path.exists(path):
        raise ValueError(f"refusing to overwrite existing unit file {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.w{worker}"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)   # file object: np.savez must not append .npz
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_unit(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def unit_identity(path):
    """The unit file's stored identity_sha256, or None when the file cannot
    be read or carries no such key (R7 #5: only a readable identity that
    names a *different* experiment makes a file untouchable)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "identity_sha256" not in z.files:
                return None
            ident = str(z["identity_sha256"])
            return ident or None
    except Exception:
        return None


def quarantine_unit(out_root, path, utc):
    """R7 #5: move an invalid unit file aside, keeping its bytes, to
    <out_root>/units_quarantine/<path relative to out_root>.<utc>."""
    rel = os.path.relpath(path, os.fspath(out_root))
    dest = os.path.join(out_root, "units_quarantine", rel + "." + utc)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(path, dest)
    return dest


def validate_unit(path, expected):
    """(ok, reason).  R7 #5: every INTERFACE §3 key is judged for dtype and
    shape first — seeds / sample_index / hour_bin int64 (block_size,),
    month / block int64 0-d (compared without any float truncation),
    wall_s float64 0-d finite and >= 0, string keys of dtype <U, fields
    float32 (block_size, n_var, N_HPX) finite — then by value: identity,
    cond_id, times from the time table, variables, dsst / base-window
    hashes.  R7b #5: config_sha256 is judged too — a 0-d 64-hex string that
    names a snapshot registered in expected['config_history_sha256'] (any
    launch of this run, not necessarily the current one)."""
    if not os.path.exists(path):
        return False, f"missing: {path}"
    try:
        d = read_unit(path)
    except Exception as e:
        return False, f"cannot read: {e}"
    missing = [k for k in UNIT_KEYS if k not in d]
    if missing:
        return False, f"missing keys: {missing}"
    bs = int(expected["block_size"])
    f = d["fields"]
    want_shape = (bs, len(expected["variables"]), N_HPX)
    if f.dtype != np.float32:
        return False, f"fields dtype {f.dtype} != float32"
    if f.shape != want_shape:
        return False, f"fields shape {f.shape} != {want_shape}"
    if not np.isfinite(f).all():
        return False, "non-finite field values"
    for key, shape in (("variables", (len(expected["variables"]),)), ("times", (bs,))):
        a = d[key]
        if a.dtype.kind != "U" or a.shape != shape:
            return False, (f"{key} must be a <U array of shape {shape}, "
                           f"got {a.dtype} {a.shape}")
    if [str(v) for v in d["variables"]] != list(expected["variables"]):
        return False, "variables mismatch"
    if [str(x) for x in d["times"]] != \
            [t.strftime("%Y-%m-%dT%H:%M:%S") for t in expected["times"]]:
        return False, "times mismatch"
    for key in ("sample_index", "hour_bin", "seeds"):
        a = d[key]
        if a.dtype != np.dtype("int64") or a.shape != (bs,):
            return False, f"{key} dtype/shape {a.dtype}/{a.shape} != int64/({bs},)"
        if not np.array_equal(a, np.asarray(expected[key], dtype="int64")):
            return False, f"{key} mismatch: {a.tolist()} != {list(expected[key])}"
    for key in ("cond_id", "identity_sha256", "dsst_sha256", "base_window_sha256"):
        a = d[key]
        if a.dtype.kind != "U" or a.shape != ():
            return False, (f"{key} must be a 0-d <U string, got {a.dtype} {a.shape}")
        if str(a) != str(expected[key]):
            return False, f"{key} mismatch: {str(a)!r} != {str(expected[key])!r}"
    cs = d["config_sha256"]
    if cs.dtype.kind != "U" or cs.shape != ():
        return False, (f"config_sha256 must be a 0-d <U string, "
                       f"got {cs.dtype} {cs.shape}")
    if not re.fullmatch(SHA256_RE, str(cs)):
        return False, f"config_sha256 {str(cs)!r} is not 64 hexadecimal characters"
    hist = expected.get("config_history_sha256")
    if hist is None:
        return False, ("expected['config_history_sha256'] (the snapshot hashes "
                       "registered in config_history) is required")
    if str(cs) not in hist:
        return False, (f"config_sha256 {str(cs)[:16]}... is not any snapshot "
                       f"registered in config_history")
    for key in ("month", "block"):
        a = d[key]
        if a.dtype != np.dtype("int64") or a.shape != ():
            return False, f"{key} dtype/shape {a.dtype}/{a.shape} != int64 0-d"
        if int(a) != int(expected[key]):    # both int64 here: no truncation
            return False, f"{key} mismatch: {int(a)} != {int(expected[key])}"
    w = d["wall_s"]
    if w.dtype != np.dtype("float64") or w.shape != ():
        return False, f"wall_s dtype/shape {w.dtype}/{w.shape} != float64 0-d"
    if not np.isfinite(w) or float(w) < 0.0:
        return False, f"wall_s {float(w)!r} is not finite and >= 0"
    return True, "ok"


# ------------------------------------------------------------------- run manifest
def build_manifest_core(cfg, cfg_sha256, conds, identity_sha256):
    """The v2 run_manifest content without config_history (INTERFACE §4)."""
    return {"run_name": cfg["run_name"], "identity_sha256": identity_sha256,
            "conditions": conds, "months": list(cfg["months"]),
            "n_blocks": int(cfg["n_blocks"]), "block_size": int(cfg["block_size"]),
            "variables": list(cfg["variables"]),
            "units_expected": len(conds) * len(cfg["months"]) * cfg["n_blocks"]}


def condition_record_diff(a, b):
    """Differing / missing keys of two condition records.  R7b #3: a missing
    key is NOT a null — the symmetric difference is reported first, then the
    keys present on both sides whose values differ."""
    out = sorted(set(a) ^ set(b))
    out += sorted(k for k in set(a) & set(b) if a[k] != b[k])
    return out


def manifest_append_ok(stored, new):
    """(problems, merged): a new launch may only raise n_blocks and add
    conditions; every other field and every existing condition record must be
    identical (INTERFACE §4).  R7b #3: duplicate cond_ids are refused on both
    sides before any per-record comparison (a dict would collapse them)."""
    problems = []
    for side, records in (("stored manifest", stored.get("conditions", [])),
                          ("new manifest", new.get("conditions", []))):
        dup = duplicate_cond_ids(records)
        if dup:
            problems.append(f"{side} has duplicate cond_id(s) {dup}")
    for k in ("run_name", "identity_sha256", "months", "block_size", "variables"):
        if stored.get(k) != new.get(k):
            problems.append(f"{k} changed: {stored.get(k)!r} -> {new.get(k)!r}")
    if new.get("n_blocks", 0) < stored.get("n_blocks", 0):
        problems.append(f"n_blocks may only grow: {stored.get('n_blocks')} -> {new.get('n_blocks')}")
    old_by = {c["cond_id"]: c for c in stored.get("conditions", [])}
    for c in new["conditions"]:
        if c["cond_id"] in old_by:
            dd = condition_record_diff(old_by[c["cond_id"]], c)
            if dd:
                problems.append(f"condition record {c['cond_id']} changed "
                                f"(fields: {', '.join(dd)})")
    dropped = sorted(set(old_by) - {c["cond_id"] for c in new["conditions"]})
    if dropped:
        problems.append(f"conditions may only be added; dropped: {dropped}")
    merged = dict(new)
    merged["conditions"] = list(stored.get("conditions", [])) + \
        [c for c in new["conditions"] if c["cond_id"] not in old_by]
    merged["units_expected"] = (len(merged["conditions"]) * len(new["months"])
                                * new["n_blocks"])
    return problems, merged


# ------------------------------------------------------------------- input audit
def _read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _layout_patches(path):
    return {p.id: p for p in pl.layout_from_csv(path, amp=None)}


def _check_field_grid(field, lat, lon):
    clat, clon = pl.canonical_grid()
    if field.shape != (pl.NLAT, pl.NLON) or not np.array_equal(lat, clat) \
            or not np.array_equal(lon, clon):
        raise ValueError("not on the PCMDI 1-deg grid "
                         "(lat -89.5..89.5 x 180, lon 0.5..359.5 x 360, exactly)")
    if not np.isfinite(field).all():
        raise ValueError("non-finite dsst values")


def _num(value):
    """(finite?, float or None): a metadata number must parse and be finite
    (R7 #1: NaN and inf are errors, never values that silently compare)."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False, None
    return bool(np.isfinite(x)), x


def _manifest_geometry_problems(tag, rec, patch):
    """R7 #1: the manifest record's centre / widths must match the layout
    csv row (lon compared modulo 360 deg) to 1e-9, and must be present and
    finite."""
    problems = []
    for key, want, cyclic in (("lat_c", patch.lat_c, False),
                              ("lon_c", patch.lon_c, True),
                              ("dlat_full", patch.dlat_full, False),
                              ("dlon_full", patch.dlon_full, False)):
        got = rec.get(key)
        if got is None:
            problems.append(f"{tag}: manifest record is missing {key}")
            continue
        ok, x = _num(got)
        okw, w = _num(want)
        if not ok or not okw:
            problems.append(f"{tag}: manifest {key} {got!r} / layout csv {want!r} "
                            f"is not a finite number")
            continue
        d = abs(((x - w + 180.0) % 360.0) - 180.0) if cyclic else abs(x - w)
        if not d <= 1e-9:
            problems.append(f"{tag}: manifest {key} {x!r} != layout csv {w!r} "
                            f"(diff {d:.3e} > 1e-9)")
    return problems


def _audit_patch_manifest(cfg, lat, lon, mask, mask_ok, patches_by_id):
    """R7 #1 audit for the selected patch-manifest files.  Returns
    (problems, summaries); each summary feeds the unified pair check."""
    cc = cfg["conditions"]
    problems = []
    summaries = []
    mpath = cc["patch_manifest"]
    try:
        _, man, by_patch, order = _patch_manifest(cc)
        selected = order if cc.get("patch_ids") is None else \
            _select_patches(mpath, by_patch, order, cc.get("patch_ids"))
    except Exception as e:
        return [f"patch manifest {mpath!r}: {e}"], []
    mman = man.get("mask")
    mask_sha = None
    if not isinstance(mman, dict):
        problems.append(f"{mpath}: manifest needs a top-level 'mask' object "
                        f"carrying the frozen mask's sha256")
    else:
        mask_sha = mman.get("sha256")
        # R7b #1: the patch mask hash is required metadata, not optional —
        # present, 64 hex, and equal to the frozen mask file.
        if mask_sha is None:
            problems.append(f"{mpath}: manifest mask.sha256 is missing")
        elif not re.fullmatch(SHA256_RE, str(mask_sha)):
            problems.append(f"{mpath}: manifest mask sha256 {mask_sha!r} is not "
                            f"64 hexadecimal characters")
        elif mask_ok and mask_sha != sha256_file(cfg["inputs"]["ocean_mask_nc"]):
            problems.append(f"{mpath}: manifest mask sha256 != the configured ocean "
                            f"mask file (the mask changed since build_patches)")
        if mask_ok and mman.get("n_ocean_cells") is not None \
                and int(mman["n_ocean_cells"]) != int((mask == 1.0).sum()):
            problems.append(f"{mpath}: manifest n_ocean_cells {mman['n_ocean_cells']} "
                            f"!= {int((mask == 1.0).sum())} cells in the configured mask")
    for pid in selected:
        try:
            recs = by_patch[pid]
            warm = [r for r in recs if float(r.get("amp", 0.0)) > 0]
            cold = [r for r in recs if float(r.get("amp", 0.0)) < 0]
            if not warm or not cold or len(warm) > 1 or len(cold) > 1:
                problems.append(f"patch {pid}: need exactly one warm and one cold file")
                continue
            fields = {}
            for r in (warm[0], cold[0]):
                fn = r.get("filename") or "<?>"
                tag = f"patch {pid} ({fn})"
                for key in PATCH_RECORD_KEYS:
                    if key not in r:
                        problems.append(f"{tag}: manifest record is missing key "
                                        f"{key}")
                    elif r[key] is None:
                        problems.append(f"{tag}: manifest record key {key} must "
                                        f"not be null")
                ok_amp, amp = _num(r.get("amp"))
                if not ok_amp:
                    problems.append(f"{tag}: amp {r.get('amp')!r} is not a finite number")
                    continue
                p = patches_by_id.get(pid)
                if p is None:
                    problems.append(f"{tag}: no row for this patch id in the layout csv")
                else:
                    problems += _manifest_geometry_problems(tag, r, p)
                fpath = os.path.join(os.path.dirname(os.path.abspath(mpath)), fn)
                try:
                    got = sha256_file(fpath)
                    if got != r.get("sha256"):
                        problems.append(f"{tag}: sha256 mismatch (file {got}, "
                                        f"manifest {r.get('sha256')})")
                    field, flat, flon = pl.read_patch_nc(fpath)
                    _check_field_grid(field, flat, flon)
                except Exception as e:
                    problems.append(f"{tag}: {e}")
                    continue
                fields[amp] = field
                summaries.append({"source": "patch",
                                  "cond_id": f"{pid}_{'w' if amp > 0 else 'c'}",
                                  "pair_id": f"{pid}_a{abs(amp):g}", "kind": "patch",
                                  "patch_id": pid, "members": None, "region": None,
                                  "mask_sha256": mask_sha, "amp": amp, "field": field})
                if not mask_ok or p is None:
                    continue
                land_bad = int(np.count_nonzero(field[mask == 0.0]))
                if land_bad:
                    problems.append(f"{tag}: {land_bad} land cells are not exactly 0")
                want = pl.patch_field(pl.Patch(p.id, p.lat_c, p.lon_c, p.dlat_full,
                                               p.dlon_full, amp), lat, lon, mask)
                md = float(np.max(np.abs(field - want)))
                if not md <= 1e-12:
                    problems.append(f"{tag}: max|file - recomputed from layout csv| "
                                    f"= {md:.3e} > 1e-12")
                mean = pl.patch_stats(field, lat, mask)[0]
                okm, mv = _num(r.get("ocean_mean_dsst_K"))
                if not okm:
                    problems.append(f"{tag}: ocean_mean_dsst_K "
                                    f"{r.get('ocean_mean_dsst_K')!r} is missing or not "
                                    f"a finite number")
                elif not abs(mean - mv) <= 1e-12:
                    problems.append(f"{tag}: ocean_mean_dsst_K manifest "
                                    f"{r['ocean_mean_dsst_K']} != recomputed {mean:.12g}")
                integ = integral_1deg_K_km2(field, lat, lon)
                if integ == 0.0 or (integ > 0.0) != (amp > 0.0):
                    problems.append(f"{tag}: 1-deg integral {integ:.6e} K km^2 does not "
                                    f"share the sign of amp {amp:+g} K")
            if len(fields) == 2:
                w = fields[max(fields)]
                c = fields[min(fields)]
                if not np.array_equal(c, -w):
                    n_bad = int(np.count_nonzero(c != -w))
                    problems.append(f"patch {pid}: cold != -warm at {n_bad} cells")
        except Exception as e:            # a malformed record reports, not crashes
            problems.append(f"patch {pid}: {e!r}")
    return problems, summaries


def _audit_extra_manifest(cfg, lat, lon, mask, mask_ok, patches_by_id):
    """R7 #1 audit for the selected extra conditions.  Returns (problems,
    summaries for the unified pair check)."""
    cc = cfg["conditions"]
    problems = []
    summaries = []
    epath = cc.get("extra_manifest")
    if not epath:
        return [], []
    try:
        recs = _selected_extras(cc)
    except Exception as e:
        return [f"extra manifest {epath!r}: {e}"], []
    mask_sha = sha256_file(cfg["inputs"]["ocean_mask_nc"]) if mask_ok else None
    for r in recs:
        fn = r.get("filename") or "<?>"
        tag = f"extra {r.get('cond_id')} ({fn})"
        for key in EXTRA_RECORD_KEYS:
            if key not in r:
                problems.append(f"{tag}: manifest record is missing key {key}")
            elif key in EXTRA_RECORD_NON_NULL and r[key] is None:
                problems.append(f"{tag}: manifest record key {key} must not be null")
        if r.get("kind") == "patch_amp" and not r.get("patch_id"):
            problems.append(f"{tag}: kind patch_amp needs patch_id")
        if r.get("kind") == "patch_sum" and not r.get("members"):
            problems.append(f"{tag}: kind patch_sum needs members")
        if r.get("kind") == "uniform" and not r.get("region"):
            problems.append(f"{tag}: kind uniform needs region")
        ok_amp, amp = _num(r.get("amp"))
        fpath = os.path.join(r["_dir"], fn)
        field = None
        try:
            got = sha256_file(fpath)
            if got != r.get("sha256"):
                problems.append(f"{tag}: sha256 mismatch (file {got}, "
                                f"manifest {r.get('sha256')})")
            field, flat, flon = pl.read_patch_nc(fpath)
            _check_field_grid(field, flat, flon)
        except Exception as e:
            problems.append(f"{tag}: {e}")
            field = None
        if field is not None:
            if mask_sha is not None and r.get("mask_sha256") != mask_sha:
                problems.append(f"{tag}: mask_sha256 != the current ocean mask file")
            if mask_ok and patches_by_id:
                try:
                    want = mec.build_field({"kind": r.get("kind"), "amp": r.get("amp"),
                                            "patch_id": r.get("patch_id"),
                                            "members": r.get("members"),
                                            "region": r.get("region")},
                                           lat, lon, mask, patches_by_id)
                    if not np.array_equal(field, want):
                        problems.append(f"{tag}: file does not match its recipe recomputed "
                                        f"from the manifest record (max|diff| = "
                                        f"{float(np.max(np.abs(field - want))):.3e})")
                except Exception as e:
                    problems.append(f"{tag}: cannot recompute from the record ({e})")
            if mask_ok:
                mean = pl.patch_stats(field, lat, mask)[0]
                okm, mv = _num(r.get("ocean_mean_dsst_K"))
                if not okm:
                    problems.append(f"{tag}: ocean_mean_dsst_K "
                                    f"{r.get('ocean_mean_dsst_K')!r} is missing or "
                                    f"not a finite number")
                elif not abs(mean - mv) <= 1e-12:
                    problems.append(f"{tag}: ocean_mean_dsst_K manifest "
                                    f"{r.get('ocean_mean_dsst_K')} != recomputed "
                                    f"{mean:.12g}")
        summaries.append({"source": "extra", "cond_id": r.get("cond_id"),
                          "pair_id": r.get("pair_id"), "kind": r.get("kind"),
                          "patch_id": r.get("patch_id"), "members": r.get("members"),
                          "region": r.get("region"), "mask_sha256": r.get("mask_sha256"),
                          "amp": amp if ok_amp else None, "field": field})
    return problems, summaries


def pair_check_problems(conds):
    """R7 #1 unified warm/cold pair check over ALL selected conditions
    (patches and extras together): every pair_id has exactly two arms, amps
    are nonzero opposites, kind / patch_id / members / region / mask_sha256
    agree across the arms, and the two fields are exact negatives."""
    problems = []
    by_pair = {}
    for c in conds:
        if c.get("pair_id"):
            by_pair.setdefault(c["pair_id"], []).append(c)
    for pid, group in sorted(by_pair.items()):
        arms = ", ".join(str(c["cond_id"]) for c in group)
        if len(group) != 2:
            problems.append(f"pair_id {pid!r}: needs exactly 2 arms among the "
                            f"selected conditions, got {len(group)} ({arms})")
            continue
        a, b = group
        oka, xa = _num(a.get("amp"))
        okb, xb = _num(b.get("amp"))
        if not (oka and okb) or xa == 0.0 or xa != -xb:
            problems.append(f"pair_id {pid!r}: amps {[a.get('amp'), b.get('amp')]} "
                            f"are not nonzero opposites")
        for key in ("kind", "patch_id", "members", "region", "mask_sha256"):
            if a.get(key) != b.get(key):
                problems.append(f"pair_id {pid!r}: {key} differs between "
                                f"{a['cond_id']} ({a.get(key)!r}) and "
                                f"{b['cond_id']} ({b.get(key)!r})")
        fa, fb = a.get("field"), b.get("field")
        if fa is not None and fb is not None and not np.array_equal(fb, -fa):
            problems.append(f"pair_id {pid!r}: the field of {b['cond_id']} is not "
                            f"the exact negative of {a['cond_id']}'s at "
                            f"{int(np.count_nonzero(fb != -fa))} cells")
    return problems


def pair_collision_problems(patch_summaries, extra_summaries):
    """R7 #1: a pair_id may not be used by both a patch and an extra."""
    pp = {c["pair_id"] for c in patch_summaries if c.get("pair_id")}
    ep = {c["pair_id"] for c in extra_summaries if c.get("pair_id")}
    return [f"pair_id {pid!r} is used by both patch and extra conditions"
            for pid in sorted(pp & ep)]


def _check_geometry(z):
    """R7 #2 HEALPix geometry gate: float64 (49152,) finite coordinates in
    range, nside 64, NEST pixel order."""
    for name in ("lat", "lon", "nside", "pixel_order"):
        if name not in z:
            raise ValueError(f"missing array {name!r}")
    lat, lon = z["lat"], z["lon"]
    for name, arr in (("lat", lat), ("lon", lon)):
        if arr.dtype != np.float64 or arr.shape != (N_HPX,):
            raise ValueError(f"{name} must be float64 ({N_HPX},), "
                             f"got {arr.dtype} {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite {name} pixel centres")
    if float(lat.min()) < -90.0 or float(lat.max()) > 90.0:
        raise ValueError(f"lat outside [-90, 90]: [{float(lat.min())}, "
                         f"{float(lat.max())}]")
    if float(lon.min()) < 0.0 or float(lon.max()) >= 360.0:
        raise ValueError(f"lon outside [0, 360): [{float(lon.min())}, "
                         f"{float(lon.max())}]")
    ns = z["nside"]
    # R7b #2: strictly an integer scalar equal to 64 — no int() truncation,
    # so nside 64.9 (or a float 64.0, or a non-scalar) is rejected.
    if ns.shape != () or ns.dtype.kind not in "iu":
        raise ValueError(f"nside must be an integer scalar equal to 64, got "
                         f"dtype {ns.dtype} shape {ns.shape}")
    if int(ns) != 64:
        raise ValueError(f"nside must be the integer scalar 64, got {int(ns)!r}")
    po_arr = np.asarray(z["pixel_order"])
    po = str(po_arr.reshape(-1)[0]) if po_arr.size == 1 else str(po_arr)
    if po != "NEST":
        raise ValueError(f"pixel_order must be 'NEST', got {po!r}")


def hpx_ocean_from_1deg(lat, lon, mask):
    """R7 #2: regenerate the HEALPix ocean mask from the frozen 1-degree
    mask — the 1-deg cell containing each pixel centre (the auditor's
    mapping)."""
    ilat = np.clip(np.floor(np.asarray(lat, dtype="float64") + 90.0)
                   .astype(np.int64), 0, 179)
    ilon = np.floor(np.mod(np.asarray(lon, dtype="float64"), 360.0)).astype(np.int64)
    return np.asarray(mask)[ilat, ilon] == 1.0


def _check_hpx_mask(z):
    oc = z["ocean"]
    if oc.shape != (N_HPX,) or oc.dtype != np.bool_:
        raise ValueError(f"'ocean' must be bool ({N_HPX},), got {oc.dtype} {oc.shape}")


def compare_geometry_earth2grid(lat, lon):
    """(ok, reason) of comparing the geometry coordinates value for value
    with earth2grid.healpix.Grid(6, pixel_order=NEST) (R7 #2).  ok is None
    with a 'not done' reason when earth2grid is not importable (local
    machines); the audit then records the skip instead of pretending the
    check ran."""
    try:
        import earth2grid
    except ImportError:
        return None, "not done (no earth2grid)"
    try:
        g = earth2grid.healpix.Grid(6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
        glat = np.asarray(g.lat, dtype="float64")
        glon = np.asarray(g.lon, dtype="float64")
    except Exception as e:
        return False, f"earth2grid comparison failed: {e!r}"
    for name, a, b in (("lat", lat, glat), ("lon", lon, glon)):
        a64 = np.asarray(a, dtype="float64")
        if a64.shape != b.shape:
            return False, f"{name} shape {a64.shape} != earth2grid {b.shape}"
        if not np.array_equal(a64, b):
            i = int(np.argmax(a64 != b))
            return False, f"{name} differs from earth2grid (first differing pixel {i})"
    return True, "ok"


def _audit_hpx_inputs(cfg, lat, lon, mask, mask_ok):
    """R7 #2: geometry gates + mask regeneration + optional earth2grid
    comparison.  Returns (problems, notes)."""
    problems, notes = [], []
    gpath = cfg["inputs"]["geometry"]
    hlat, hlon = None, None
    try:
        with np.load(gpath, allow_pickle=False) as z:
            _check_geometry(z)
            hlat = np.asarray(z["lat"], dtype="float64")
            hlon = np.asarray(z["lon"], dtype="float64")
    except Exception as e:
        problems.append(f"geometry {gpath!r}: {e}")
    if hlat is not None:
        ok, reason = compare_geometry_earth2grid(hlat, hlon)
        if ok is False:
            problems.append(f"geometry {gpath!r}: {reason}")
        elif ok is None:
            notes.append(f"geometry vs earth2grid: {reason}")
    mpath = cfg["inputs"]["hpx_ocean_mask"]
    ocean = None
    try:
        with np.load(mpath, allow_pickle=False) as z:
            _check_hpx_mask(z)
            ocean = np.asarray(z["ocean"])
    except Exception as e:
        problems.append(f"hpx_ocean_mask {mpath!r}: {e}")
    if ocean is not None and hlat is not None and mask_ok:
        expected = hpx_ocean_from_1deg(hlat, hlon, mask)
        if not np.array_equal(ocean, expected):
            n = int(np.count_nonzero(ocean != expected))
            problems.append(f"hpx_ocean_mask {mpath!r}: disagrees with the mask "
                            f"regenerated from the frozen 1-deg mask at {n} pixels")
    return problems, notes


def audit_inputs(cfg):
    """Pre-launch gate (audit #8 + R7 #1/#2): re-derive every selected input
    file from the layout csv and the frozen mask, check the manifest
    metadata against the csv, recompute ocean_mean_dsst_K on both sides,
    run the unified warm/cold pair check over all selected conditions, and
    gate the HEALPix geometry / ocean mask.  Returns (problems, notes): an
    empty problems list passes; notes carry skipped server-only checks
    (earth2grid absent locally).  Pure numpy + hashlib, runs anywhere."""
    problems, notes = [], []
    inputs = cfg["inputs"]
    mask = lat = lon = None
    mask_ok = False
    try:
        lat, lon, mask = pl.read_mask(inputs["ocean_mask_nc"])
        mask_ok = True
    except Exception as e:
        problems.append(f"ocean mask {inputs['ocean_mask_nc']!r}: {e}")
    try:
        patches_by_id = _layout_patches(inputs["layout_csv"])
    except Exception as e:
        problems.append(f"layout csv {inputs['layout_csv']!r}: {e}")
        patches_by_id = {}
    pprobs, patch_summaries = _audit_patch_manifest(cfg, lat, lon, mask, mask_ok,
                                                    patches_by_id)
    eprobs, extra_summaries = _audit_extra_manifest(cfg, lat, lon, mask, mask_ok,
                                                    patches_by_id)
    problems += pprobs + eprobs
    problems += pair_collision_problems(patch_summaries, extra_summaries)
    problems += pair_check_problems(patch_summaries + extra_summaries)
    hprobs, hnotes = _audit_hpx_inputs(cfg, lat, lon, mask, mask_ok)
    problems += hprobs
    notes += hnotes
    return problems, notes


# ----------------------------------------------------- run completeness (R7c #5)
AUDIT_LINE_KEYS = ("cond_id", "dsst_sha256", "integral_1deg_K_km2",
                   "integral_hpx_K_km2", "max_abs_hpx_K", "argmax_lat",
                   "argmax_lon", "n_pix_changed",
                   "encoded_condition_max_abs_diff",
                   "encoded_condition_n_changed", "worker",
                   "identity_sha256", "audit_times", "utc")
AUDIT_ZERO_KINDS = ("base", "zero")    # every difference metric must be 0


def _read_progress_done(out_root):
    """Parsed non-event progress records (unit 'done' lines) of every
    logs/progress_w*.jsonl; torn lines and event records are skipped."""
    out = []
    for pf in sorted(glob.glob(os.path.join(out_root, "logs",
                                            "progress_w*.jsonl"))):
        try:
            with open(pf, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue                 # torn progress line
                    if not isinstance(rec, dict) or rec.get("event") \
                            or "cond_id" not in rec:
                        continue                 # events (quarantine, ...)
                    out.append(rec)
        except OSError:
            continue
    return out


def progress_unit_writers(out_root):
    """{(cond_id, worker)} pairs that finished units, derived from the
    progress logs (the 'which workers should have env logs / audit lines'
    source the interface defines)."""
    out = set()
    for rec in _read_progress_done(out_root):
        w = rec.get("worker")
        if isinstance(w, int) and not isinstance(w, bool) and w >= 0:
            out.add((str(rec["cond_id"]), w))
    return out


def attribute_units(out_root, valid_sigs, registered_stamps):
    """R7c #5 unit attribution: each valid unit must be traceable to a
    (launch, worker) pair through that launch's progress done-lines — the
    coverage requirement can no longer shrink to nothing when the progress
    logs disappear.  `registered_stamps` are the launch stamps derived from
    config_history.  Returns (problems, launch_workers, cond_workers):
    the (launch, worker) pairs and (cond, worker) pairs whose env logs and
    audit lines a complete run must show."""
    problems = []
    launch_workers = set()
    cond_workers = set()
    attributed = set()
    bad_launches = set()
    for rec in _read_progress_done(out_root):
        w = rec.get("worker")
        launch = rec.get("launch_utc")
        sig = (str(rec.get("cond_id")), rec.get("month"), rec.get("block"))
        if launch not in registered_stamps:
            key = (launch, w)
            if key not in bad_launches:
                bad_launches.add(key)
                problems.append(
                    f"progress done record (worker {w}, cond {sig[0]!r}) names "
                    f"launch {launch!r}, which is not registered in "
                    "config_history; its units cannot be attributed")
            continue
        if not isinstance(w, int) or isinstance(w, bool) \
                or not all(isinstance(v, int) and not isinstance(v, bool)
                           for v in (sig[1], sig[2])):
            continue
        launch_workers.add((launch, w))
        cond_workers.add((sig[0], w))
        attributed.add((sig[0], sig[1], sig[2]))
    for cid, month, block in sorted(valid_sigs):
        if (cid, month, block) not in attributed:
            problems.append(
                f"valid unit {cid}/m{month:02d}/b{block:03d} has no "
                "progress-log attribution (progress log missing or does not "
                "contain this unit)")
    return problems, launch_workers, cond_workers


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


AUDIT_FLOAT_KEYS = ("integral_1deg_K_km2", "integral_hpx_K_km2",
                    "max_abs_hpx_K", "argmax_lat", "argmax_lon",
                    "encoded_condition_max_abs_diff")
AUDIT_COUNT_KEYS = ("n_pix_changed", "encoded_condition_n_changed")


def condition_audit_problems(out_root, identity_sha256, conds_by_id, required):
    """R7c #5 completeness of condition_audit.jsonl: every line parses and
    carries every required key with a sane type and finite values; base /
    zero lines are exactly 0 everywhere while a nonzero perturbation must
    show a finite encoded change > 0; (identity, cond, worker) keys are
    unique; every (cond_id, worker) pair in `required` has a line; and ALL
    worker lines of one (identity, cond) group satisfy the cross-worker
    comparison rules pairwise — not just the first two."""
    path = os.path.join(out_root, "condition_audit.jsonl")
    if not os.path.exists(path):
        return ["condition_audit.jsonl missing"]
    problems = []
    with open(path, "rb") as f:
        raw = f.read()
    if raw and not raw.endswith(b"\n"):
        problems.append("condition_audit.jsonl: trailing fragment "
                        "(file does not end with a complete record)")
    lines = []
    for i, line in enumerate(raw.decode("utf-8", "replace").split("\n")):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not an object")
        except Exception as e:
            problems.append(f"condition_audit.jsonl line {i + 1} is not valid "
                            f"JSON ({e})")
            continue
        cid = rec.get("cond_id")
        tag = f"condition_audit line {i + 1} ({cid})"
        for key in AUDIT_LINE_KEYS:
            if key not in rec:
                problems.append(f"{tag}: missing required key {key!r}")
        for key in AUDIT_FLOAT_KEYS:
            ok, _x = _num(rec.get(key))
            if not ok:
                problems.append(f"{tag}: {key} {rec.get(key)!r} is not a "
                                "finite number")
        for key in AUDIT_COUNT_KEYS:
            if not _is_int(rec.get(key)) or rec.get(key) < 0:
                problems.append(f"{tag}: {key} {rec.get(key)!r} is not a "
                                "nonnegative integer")
        if not _is_int(rec.get("worker")) or rec.get("worker") < 0:
            problems.append(f"{tag}: worker {rec.get('worker')!r} is not a "
                            "nonnegative integer")
        at = rec.get("audit_times")
        if not isinstance(at, list) or len(at) != 4 \
                or not all(isinstance(t, str) and t for t in at):
            problems.append(f"{tag}: audit_times must be a list of 4 ISO time "
                            f"strings, got {at!r}")
        if not isinstance(rec.get("utc"), str) or not rec.get("utc"):
            problems.append(f"{tag}: utc must be a nonempty string")
        for key, lo, hi in (("argmax_lat", -90.0, 90.0),
                            ("argmax_lon", 0.0, 360.0)):
            ok, x = _num(rec.get(key))
            if ok and not lo <= x <= hi:
                problems.append(f"{tag}: {key} {x!r} outside [{lo:g}, {hi:g}]")
        if identity_sha256 is not None \
                and rec.get("identity_sha256") != identity_sha256:
            problems.append(f"{tag}: identity_sha256 is not this run's")
        if cid not in conds_by_id:
            problems.append(f"condition_audit line {i + 1}: unknown cond_id "
                            f"{cid!r}")
        else:
            if conds_by_id[cid].get("dsst_sha256") is not None \
                    and rec.get("dsst_sha256") != conds_by_id[cid]["dsst_sha256"]:
                problems.append(f"{tag}: dsst_sha256 "
                                "does not match the manifest condition record")
            kind = conds_by_id[cid].get("kind")
            if kind in AUDIT_ZERO_KINDS:
                for key, zero in (("integral_1deg_K_km2", 0.0),
                                  ("integral_hpx_K_km2", 0.0),
                                  ("max_abs_hpx_K", 0.0), ("n_pix_changed", 0),
                                  ("encoded_condition_max_abs_diff", 0.0),
                                  ("encoded_condition_n_changed", 0)):
                    if rec.get(key) != zero:
                        problems.append(
                            f"{tag}: kind {kind!r} must have {key} exactly 0, "
                            f"got {rec.get(key)!r}")
            else:
                okc, xc = _num(rec.get("encoded_condition_max_abs_diff"))
                n = rec.get("encoded_condition_n_changed")
                if okc and _is_int(n) \
                        and not (xc > 0.0 and n > 0):
                    problems.append(
                        f"{tag}: a nonzero perturbation (kind {kind!r}) must "
                        "have a finite encoded change > 0, got max abs diff "
                        f"{rec.get('encoded_condition_max_abs_diff')!r}, "
                        f"n changed {n!r}")
        lines.append(rec)
    seen = {}
    for i, r in enumerate(lines):
        key = (r.get("identity_sha256"), r.get("cond_id"), r.get("worker"))
        if key in seen:
            problems.append(
                f"condition audit: ({key[1]}, worker {key[2]}) has more than "
                f"one line for identity {str(key[0])[:16]}... (first at line "
                f"{seen[key] + 1})")
        else:
            seen[key] = i
    have = {(r.get("cond_id"), r.get("worker")) for r in lines}
    for cid, w in sorted(required, key=lambda x: (str(x[0]), x[1])):
        if (cid, w) not in have:
            problems.append(f"condition audit: no line for ({cid}, worker {w}), "
                            "which has valid units")
    by_ic = {}
    for r in lines:
        by_ic.setdefault((r.get("identity_sha256"), r.get("cond_id")), []).append(r)
    for (_ident, cid), group in sorted(by_ic.items(), key=lambda kv: (str(kv[0][1]),
                                                                     str(kv[0][0]))):
        if len(group) < 2:
            continue
        for ai in range(len(group)):
            for bi in range(ai + 1, len(group)):
                a, b = group[ai], group[bi]
                for key in ("integral_1deg_K_km2", "integral_hpx_K_km2"):
                    oka, xa = _num(a.get(key))
                    okb, xb = _num(b.get(key))
                    if not (oka and okb and _audit_integral_close(xa, xb)):
                        problems.append(
                            f"condition audit {cid}: {key} differs between "
                            f"workers {a.get('worker')} and {b.get('worker')} "
                            f"({xa!r} vs {xb!r}; tolerance "
                            f"{AUDIT_INTEGRAL_REL_TOL:g} relative)")
                for key in ("max_abs_hpx_K", "n_pix_changed"):
                    if a.get(key) != b.get(key):
                        problems.append(
                            f"condition audit {cid}: {key} differs between "
                            f"workers {a.get('worker')} ({a.get(key)!r}) and "
                            f"{b.get('worker')} ({b.get(key)!r}); must be equal")
                if a.get("audit_times") == b.get("audit_times"):
                    for key in ("encoded_condition_max_abs_diff",
                                "encoded_condition_n_changed"):
                        if a.get(key) != b.get(key):
                            problems.append(
                                f"condition audit {cid}: {key} differs between "
                                f"workers {a.get('worker')} and "
                                f"{b.get('worker')} ({a.get(key)!r} vs "
                                f"{b.get(key)!r}) at the same audit_times")
    return problems


def _audit_integral_close(a, b):
    return abs(a - b) <= AUDIT_INTEGRAL_REL_TOL * max(abs(a), abs(b)) \
        + AUDIT_INTEGRAL_ABS_TOL


def launch_stamps(config_history):
    """({stamp: config_history entry}, problems): launch stamps derived from
    each entry's config_snapshot name (config_<stamp>.json)."""
    out = {}
    problems = []
    for e in config_history:
        snap = os.path.basename(str(e.get("config_snapshot") or ""))
        m = re.fullmatch(r"config_(.+)\.json", snap)
        if m is None:
            problems.append(f"config_history entry (utc {e.get('utc')!r}): cannot "
                            f"derive the launch stamp from config_snapshot "
                            f"{snap!r}")
        else:
            out[m.group(1)] = e
    return out, problems


def env_log_problems(out_root, config_history, launch_workers,
                     identity_sha256):
    """R7c #5: for every launch of config_history and every worker that
    actually wrote units in THAT launch (per the attribution), the env log
    logs/env_<stamp>_w<k>.json must exist, parse as JSON, and carry this
    run's identity_sha256 and the launch's registered config snapshot
    sha256."""
    problems = []
    stamps, stamp_problems = launch_stamps(config_history)
    problems += stamp_problems
    for stamp, w in sorted(launch_workers, key=lambda x: (str(x[0]), x[1])):
        p = os.path.join(out_root, "logs", f"env_{stamp}_w{w}.json")
        if not os.path.exists(p):
            problems.append(f"env log missing for launch {stamp} worker {w} "
                            f"(it wrote units in that launch): {p}")
            continue
        try:
            with open(p, "r") as f:
                info = json.load(f)
            if not isinstance(info, dict):
                raise ValueError("not an object")
        except Exception as e:
            problems.append(f"env log for launch {stamp} worker {w} is not "
                            f"readable JSON ({e})")
            continue
        if identity_sha256 is not None \
                and info.get("identity_sha256") != identity_sha256:
            problems.append(f"env log for launch {stamp} worker {w}: "
                            f"identity_sha256 "
                            f"{str(info.get('identity_sha256'))[:16]!r}... is "
                            f"not this run's {identity_sha256[:16]!r}...")
        want = stamps.get(stamp, {}).get("config_sha256")
        if info.get("config_sha256") != want:
            problems.append(f"env log for launch {stamp} worker {w}: "
                            f"config_sha256 "
                            f"{str(info.get('config_sha256'))[:16]!r}... is not "
                            f"the launch's registered snapshot sha "
                            f"{str(want)[:16]!r}...")
    return problems


def manifest_problems(out_root, man):
    """R7c #5: the run manifest's own completeness — every condition record
    carries the required keys (cond_ids unique and non-empty),
    units_expected == len(conditions) x len(months) x n_blocks, and every
    config_history snapshot exists under configs/ with the recorded sha256."""
    problems = []
    conds = man.get("conditions")
    months = man.get("months")
    n_blocks = man.get("n_blocks")
    if not isinstance(conds, list) or not conds \
            or duplicate_cond_ids(conds):
        problems.append(f"run_manifest.json: conditions list is empty or has "
                        f"duplicate cond_id(s) {duplicate_cond_ids(conds)}")
    else:
        for c in conds:
            problems += condition_record_problems(
                f"run_manifest condition {c.get('cond_id')!r}", c)
    if not isinstance(man.get("config_history"), list) \
            or not man.get("config_history"):
        problems.append("run_manifest.json: config_history is empty")
    if isinstance(conds, list) and conds and isinstance(months, list) and months \
            and isinstance(n_blocks, int) and not isinstance(n_blocks, bool):
        want = len(conds) * len(months) * n_blocks
        if man.get("units_expected") != want:
            problems.append(f"run_manifest.json: units_expected "
                            f"{man.get('units_expected')!r} != {len(conds)} "
                            f"conditions x {len(months)} months x {n_blocks} "
                            f"blocks = {want}")
    for e in (man.get("config_history") or []):
        if not isinstance(e, dict):
            problems.append("run_manifest.json: config_history entry is not "
                            "an object")
            continue
        snap = str(e.get("config_snapshot") or "")
        p = os.path.join(out_root, "configs", snap)
        if not os.path.exists(p):
            problems.append(f"config_history snapshot {snap!r} is missing "
                            f"({p})")
        elif sha256_file(p) != e.get("config_sha256"):
            problems.append(f"config_history snapshot {snap!r} sha256 "
                            f"{sha256_file(p)[:16]!r}... does not match the "
                            f"registered {str(e.get('config_sha256'))[:16]!r}...")
    return problems


# --------------------------------------------------------------------- nvidia-smi
def parse_nvidia_smi(text):
    """Parse `nvidia-smi --query-gpu=index,memory.used,utilization.gpu
    --format=csv,noheader,nounits` output -> [(index, mem_MiB, util_pct)]."""
    out = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"nvidia-smi line not index,mem,util: {line!r}")
        out.append((int(parts[0]), int(parts[1]), float(parts[2])))
    return out


# ------------------------------------------------------------------------ config
_TOP_KEYS = ("run_name", "out_root", "modality", "base_state", "months",
             "n_blocks", "block_size", "seed_base", "time_seed", "variables",
             "inputs", "conditions", "sampler")


def _fail(msg):
    raise ValueError(f"config: {msg}")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _check_keys(obj, allowed, required, where):
    if not isinstance(obj, dict):
        _fail(f"{where} must be an object")
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        _fail(f"unknown key(s) in {where}: {unknown}")
    missing = sorted(set(required) - set(obj))
    if missing:
        _fail(f"missing key(s) in {where}: {missing}")


def _find_placeholder(obj, where="$"):
    if isinstance(obj, str):
        return where if obj == "TO_FILL_ON_SERVER" else None
    if isinstance(obj, dict):
        for k, v in obj.items():
            r = _find_placeholder(v, f"{where}.{k}")
            if r:
                return r
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            r = _find_placeholder(v, f"{where}[{i}]")
            if r:
                return r
    return None


def load_config(path):
    """Read + validate the v2 run config JSON; unknown keys and the
    TO_FILL_ON_SERVER placeholder are hard errors.  Returns the dict.
    R7b #3 callers that need hash / snapshot consistency must read the bytes
    once and use load_config_bytes on the same buffer."""
    with open(path, "rb") as f:
        return load_config_bytes(f.read())


def load_config_bytes(data):
    """load_config on an already-read byte buffer: the same bytes are what
    gets parsed, hashed and snapshotted, so a mid-precheck edit of the
    original file cannot desynchronize them (R7b #3)."""
    cfg = json.loads(data.decode("utf-8"))
    if not isinstance(cfg, dict):
        _fail("top level must be an object")
    ph = _find_placeholder(cfg)
    if ph:
        _fail(f"placeholder TO_FILL_ON_SERVER at {ph}")
    _check_keys(cfg, _TOP_KEYS, _TOP_KEYS, "top level")
    if not (isinstance(cfg["run_name"], str) and cfg["run_name"]):
        _fail("run_name must be a nonempty string")
    if not (isinstance(cfg["out_root"], str) and cfg["out_root"]):
        _fail("out_root must be a nonempty string")
    if cfg["modality"] not in ("ERA5", "ICON"):
        _fail("modality must be 'ERA5' or 'ICON'")

    bs = cfg["base_state"]
    if "carrier_year" in bs:
        _fail("base_state.carrier_year is not a config key: the carrier year is "
              "fixed to 2001 (INTERFACE.md §2); remove the key")
    _check_keys(bs, ("kind", "clim_years", "sst_year"), ("kind",), "base_state")
    if bs["kind"] == "climatology":
        if "sst_year" in bs:
            _fail("base_state.sst_year is not allowed with kind='climatology'")
        _check_keys(bs, ("kind", "clim_years"), ("kind", "clim_years"), "base_state")
        cy = bs["clim_years"]
        if not isinstance(cy, list) or len(cy) != 2 or not all(_is_int(y) for y in cy):
            _fail("base_state.clim_years must be [y0, y1] (ints)")
        if not 1870 <= cy[0] <= cy[1] <= 2022:
            _fail("base_state.clim_years must satisfy 1870 <= y0 <= y1 <= 2022 "
                  "(tosbcs coverage)")
    elif bs["kind"] == "actual":
        if "clim_years" in bs:
            _fail("base_state.clim_years is not allowed with kind='actual'")
        _check_keys(bs, ("kind", "sst_year"), ("kind", "sst_year"), "base_state")
        if not _is_int(bs["sst_year"]) or not 1941 <= bs["sst_year"] <= 2021:
            _fail("base_state.sst_year must be an int in [1941, 2021] (the SST "
                  "window needs Y-1 Dec and Y+1 Jan)")
    else:
        _fail("base_state.kind must be 'climatology' or 'actual'")

    mo = cfg["months"]
    if not isinstance(mo, list) or not mo or not all(_is_int(m) and 1 <= m <= 12 for m in mo):
        _fail("months must be a nonempty list of ints 1..12")
    if len(set(mo)) != len(mo):
        _fail("months must not repeat")
    if not _is_int(cfg["n_blocks"]) or not 1 <= cfg["n_blocks"] <= 168:
        _fail("n_blocks must be an int in [1, 168] (each block takes one candidate "
              "per 6-hour bin; February of the 2001 carrier has 168)")
    if not _is_int(cfg["block_size"]) or cfg["block_size"] != 4:
        _fail("block_size must be exactly 4 (one sample in each 6-hour bin)")
    for key in ("seed_base", "time_seed"):
        if not _is_int(cfg[key]) or cfg[key] < 0:
            _fail(f"{key} must be an int >= 0")
    vs = cfg["variables"]
    if not isinstance(vs, list) or not vs or not all(isinstance(v, str) and v for v in vs):
        _fail("variables must be a nonempty list of variable names")
    if len(set(vs)) != len(vs):
        _fail("variables must not repeat")

    inputs = cfg["inputs"]
    _check_keys(inputs, INPUT_KEYS, INPUT_KEYS, "inputs")
    for k in INPUT_KEYS:
        if not (isinstance(inputs[k], str) and inputs[k]):
            _fail(f"inputs.{k} must be a path string")

    cc = cfg["conditions"]
    _check_keys(cc, ("patch_manifest", "patch_ids", "extra_manifest", "extra_ids"),
                ("patch_manifest",), "conditions")
    if not (isinstance(cc["patch_manifest"], str) and cc["patch_manifest"]):
        _fail("conditions.patch_manifest must be a path string")
    pids = cc.get("patch_ids")
    if pids is not None:
        # v18_band (work card diag_unifband §C): an EMPTY list is now the
        # explicit "run no patch conditions, extras only" selection (null
        # keeps meaning "every patch of the manifest").  Everything
        # downstream of load_config already handled an empty selection:
        # _select_patches returns [], so load_conditions / audit_inputs /
        # run_checks.snapshot_cond_ids see base + extras only.
        if not isinstance(pids, list) \
                or not all(isinstance(p, str) and p for p in pids):
            _fail("conditions.patch_ids must be null, an empty list (no patch "
                  "conditions) or a nonempty list of patch ids")
        if len(set(pids)) != len(pids):
            _fail("conditions.patch_ids must not repeat")
    if cc.get("extra_manifest") is not None \
            and not isinstance(cc["extra_manifest"], str):
        _fail("conditions.extra_manifest must be null or a path string")
    eids = cc.get("extra_ids")
    if eids is not None:
        if not isinstance(eids, list) or not eids \
                or not all(isinstance(i, str) and i for i in eids):
            _fail("conditions.extra_ids must be null or a nonempty list of cond ids")
        if len(set(eids)) != len(eids):
            _fail("conditions.extra_ids must not repeat")
        if not cc.get("extra_manifest"):
            _fail("conditions.extra_ids requires conditions.extra_manifest")

    sa = cfg["sampler"]
    _check_keys(sa, ("sampler_steps", "sigma_max"), ("sampler_steps", "sigma_max"), "sampler")
    if not _is_int(sa["sampler_steps"]) or sa["sampler_steps"] < 1:
        _fail("sampler.sampler_steps must be an int >= 1")
    if not isinstance(sa["sigma_max"], (int, float)) or isinstance(sa["sigma_max"], bool) \
            or not sa["sigma_max"] > 0:
        _fail("sampler.sigma_max must be a positive number")
    return cfg
