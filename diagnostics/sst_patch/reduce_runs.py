#!/usr/bin/env python3
"""Reduce a cBottle SST-patch run into the tables / fields of INTERFACE.md v2 s7.

Fail-closed (audit R6 #2): the reducer independently regenerates everything
the units claim to be -- the expected (cond_id, month, block) keys from
run_manifest.json, the stratified time table from the identity time_seed
(INTERFACE v2 s2), the per-sample seeds from seed_base -- and checks every
unit against it.  Any mismatch aborts with the unit named.  Monthly SE is
computed from block means (blocks are the independent units, audit R6 #3);
seasons are weighted by 2001 calendar days (audit R6 #5); rtnet_rel is derived
per sample before any statistics (audit R6 #13).  --allow-incomplete pairs by
sample-key intersection and marks every output file name _EXPLORATORY.

Audit R8 rework:
  #1  the identity payload digest is recomputed canonically
      (json.dumps(payload, sort_keys=True, separators=(",", ":")) -> sha256)
      and must equal the stored identity_sha256 and the manifest value; the
      payload's immutable fields (months / variables / block_size /
      carrier_year) are compared with the manifest; the actual geometry, 1-deg
      ocean mask, HEALPix mask and every dSST file are hashed against the
      frozen values before any statistic; the geometry must be float64
      (49152,) finite in range at nside 64 NEST; the HEALPix mask must be
      bool and equal, value by value, to the mask re-derived from the frozen
      1-deg mask; dSST files must be on the canonical 1-deg grid, finite and
      exactly zero on land.
  #3  the whole output set is written to <out>.staging_<utc>, self-checked,
      described by MANIFEST.json (batch id = condition set, n_blocks, code
      sha256, input digest, upstream batch, per-file sha256) and only then
      published by an atomic rename -- a failed or repeated run can never
      leave a consumable mixture of new and old products.
  #7  the zero-perturbation check accumulates the max |zero - base| over
      every sample, variable and pixel (cancelling sample errors cannot pass)
      and its status (pass / fail / not checked) goes into the log, the
      MANIFEST and from there into every figure caption.
  #8  per-block warm-minus-cold sst response fields on the single-arm
      |dSST| >= 1 K footprint are written from the hash-verified dSST files
      (sst_following_blocks/<pair>.npz) so the analysis can regress and
      bootstrap without re-deriving the perturbation.
 #12  the condition audit is checked for finiteness of every numeric field,
      worker consistency of dsst_sha256 / both integrals (1e-6 rel) /
      max_abs_hpx_K / n_pix_changed (exact), encoded-field equality only
      between lines sharing audit_times (old-format lines without
      audit_times are recorded as not compared), and the 1-deg integral is
      recomputed from the dSST file; the log names exactly what was checked.
 #15  stage timings and peak RSS (resource.getrusage) go into the log.

R8c rework:
  #1  the zero-perturbation maximum is located with np.unravel_index on the
      flattened |zero - base| array and EVERY kind == 'zero' condition is
      compared under its real name (per-condition counts in the log);
  #4  the batch id binds the units actually read (key + file sha256 each),
      the missing keys and the complete condition records;
  #8  the condition audit's zero / non-zero positivity rules are enforced on
      every worker line, not just the first (equality still only between
      lines sharing audit_times);
  #9  patch_amp conditions whose records left the geometry columns null get
      them in conditions.csv from the standard patch of the same patch_id.

G4r4 rework (real-machine data):
  * the geometry metadata rule accepts what the interface left free and the
    runner actually froze: nside must be a 0-dim integer equal to 64;
    pixel_order a unicode string of shape () or (1,) whose unique value is
    exactly "NEST" (the real hpx_geometry.npz stores the shape-(1,) array
    ['NEST']; byte strings, other shapes and other values are rejected);
  * a run over a subset of months (e.g. an acceptance run over January and
    July with no complete season) records `seasons_missing_months` in the
    log and the batch MANIFEST and notes that those seasons are not
    computed, instead of pushing the failure downstream into the analysis.

Streams month by month (one month of base units plus at most two condition
units resident); numpy 1.26 compatible.

Usage:
  reduce_runs.py --run-dir R --geometry G --ocean-mask-hpx M --out-dir O
                 [--ocean-mask-1deg M1] [--allow-incomplete]
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import math
import os
import resource
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patchlib as pl  # noqa: E402  (dSST NetCDF reader for the 1-deg integral)

NPIX = 49152
R_EARTH_KM = 6371.0
CARRIER_YEAR = 2001
BLOCK_SIZE = 4                      # fixed by INTERFACE v2 s2
TIME_ALGORITHM = "strat4x6h-sha256-v1"
MAX_BLOCKS = 168                    # 6 x 28 candidate hours per bin (February)
SEASONS = (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)),
           ("SON", (9, 10, 11)), ("ANN", tuple(range(1, 13))))
SEASON_ORDER = [s for s, _ in SEASONS]
DERIVED_VARS = {"rtnet_rel": ("rsut", "rlut")}   # -(rsut + rlut), per sample
UNIT_KEYS = ("fields", "variables", "times", "sample_index", "hour_bin", "seeds",
             "cond_id", "month", "block", "identity_sha256", "config_sha256",
             "dsst_sha256", "base_window_sha256", "wall_s")
MANIFEST_KEYS = ("run_name", "identity_sha256", "config_history", "conditions",
                 "months", "n_blocks", "block_size", "variables", "units_expected")
COND_RECORD_KEYS = ("cond_id", "kind", "pair_id", "dsst_file", "dsst_sha256",
                    "patch_id", "members", "amp", "lat_c", "lon_c", "dlat_full",
                    "dlon_full", "basin", "region", "mask_sha256",
                    "ocean_mean_dsst_K")
# s6 fields (worker per s6/s8); identity_sha256 / audit_times are the s8
# additions and are optional so that pre-R8 smoke lines still parse.
AUDIT_KEYS = ("cond_id", "dsst_sha256", "integral_1deg_K_km2",
              "integral_hpx_K_km2", "max_abs_hpx_K", "argmax_lat", "argmax_lon",
              "n_pix_changed", "encoded_condition_max_abs_diff",
              "encoded_condition_n_changed", "utc", "worker")
AUDIT_NUMERIC_KEYS = ("integral_1deg_K_km2", "integral_hpx_K_km2", "max_abs_hpx_K",
                      "argmax_lat", "argmax_lon", "n_pix_changed",
                      "encoded_condition_max_abs_diff",
                      "encoded_condition_n_changed")
AUDIT_ENCODED_KEYS = ("encoded_condition_max_abs_diff",
                      "encoded_condition_n_changed")
AUDIT_WORKER_KEYS = ("integral_1deg_K_km2", "integral_hpx_K_km2", "max_abs_hpx_K",
                     "n_pix_changed")          # dsst_sha256 handled separately
SSTF_KINDS = ("patch", "patch_amp", "patch_sum")
CODE_SHA256 = hashlib.sha256(
    open(os.path.abspath(__file__), "rb").read()).hexdigest()

CONDITIONS_COLS = ["cond_id", "kind", "pair_id", "patch_id", "members", "amp",
                   "lat_c", "lon_c", "dlat_full", "dlon_full", "basin", "region",
                   "dsst_sha256", "mask_sha256", "ocean_mean_dsst_K",
                   "integral_1deg_K_km2", "integral_hpx_K_km2"]
PAIRED_MONTHLY_COLS = ["cond_id", "month", "var", "region", "n_blocks", "mean",
                       "se", "sd_sample"]
PAIRED_SEASONAL_COLS = ["cond_id", "season", "var", "region", "n_months",
                        "n_blocks_total", "mean", "se"]
PAIRED_BLOCKS_COLS = ["cond_id", "month", "block", "var", "region", "value"]
WC_MONTHLY_COLS = ["pair_id", "month", "var", "region", "n_blocks", "mean",
                   "se", "sd_sample"]
WC_SEASONAL_COLS = ["pair_id", "season", "var", "region", "n_months",
                    "n_blocks_total", "mean", "se"]
WC_BLOCKS_COLS = ["pair_id", "month", "block", "var", "region", "value"]
SAMPLES_COLS = ["cond_id", "month", "block", "k", "s", "time", "seed", "var",
                "region", "value"]


class ReduceError(Exception):
    """Fatal integrity / completeness problem; the message names the unit."""


# ------------------------------------------------------------------ helpers

def fnum(x):
    """CSV-friendly float (shortest round-trip; nan/inf as text)."""
    if x is None:
        return ""
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return repr(x)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj):
    """The one canonical encoding of audit R8 #1 (INTERFACE v2 s4)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def utc_compact():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ru_maxrss_mb():
    """Peak resident set size in MiB (darwin reports bytes, linux KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1048576.0 if sys.platform == "darwin" else 1024.0), 1)


def cell_indices(lat, lon, nlat, nlon):
    """Containing 1-deg cell of pixel centres (INTERFACE v2 s5 rule)."""
    ilat = np.clip(np.floor(np.asarray(lat, dtype="float64") + 90.0),
                   0, nlat - 1).astype(np.int64)
    ilon = np.clip(np.floor(np.mod(np.asarray(lon, dtype="float64"), 360.0)),
                   0, nlon - 1).astype(np.int64)
    return ilat, ilon


def mask_at_pixels(mask, lat, lon):
    """1-deg ocean mask sampled at pixel centres, as the frozen bool rule."""
    ilat, ilon = cell_indices(lat, lon, mask.shape[0], mask.shape[1])
    return mask[ilat, ilon] == 1.0


def field_at_pixels(field, lat, lon):
    """1-deg field sampled at pixel centres by the containing cell."""
    ilat, ilon = cell_indices(lat, lon, field.shape[0], field.shape[1])
    return field[ilat, ilon]


def unit_path(run_dir, cond_id, month, block):
    return os.path.join(run_dir, "units", cond_id,
                        f"m{month:02d}", f"b{block:03d}.npz")


def area_integral_of_field(field, lat, r_km=R_EARTH_KM):
    """Sum_j dsst_j * dA_j with exact 1-deg spherical-rectangle areas."""
    dlam = math.radians(1.0)
    s_top = np.sin(np.deg2rad(np.asarray(lat, dtype="float64") + 0.5))
    s_bot = np.sin(np.deg2rad(np.asarray(lat, dtype="float64") - 0.5))
    da = (r_km ** 2) * dlam * (s_top - s_bot)
    return float((np.asarray(field, dtype="float64") * da[:, None]).sum())


def seasons_missing_months(months):
    """{season: its calendar months absent from `months`} for every season
    that is therefore not computable (G4r4: a run over a subset of months --
    e.g. an acceptance run over January and July -- must say which seasons
    have no data instead of failing downstream)."""
    out = {}
    for season, needed in SEASONS:
        missing = [m for m in needed if m not in months]
        if missing:
            out[season] = missing
    return out


def missing_seasons_note(missing):
    """One-line note for logs / stdout (English plus the card's tag; figure
    text uses an ASCII-only variant in make_figures.py)."""
    parts = [f"{s} misses month(s) " + ",".join(str(m) for m in ms)
             for s, ms in sorted(missing.items())]
    return ("missing month(s), season not computed (缺月，季节未计算): "
            + "; ".join(parts))


# ------------------------------------------------- s2: time table and seeds

def month_days(month, year=CARRIER_YEAR):
    return calendar.monthrange(year, month)[1]


def bin_times(time_seed, month, k, year=CARRIER_YEAR):
    """Bin-k candidate hours of `month` ordered by sha256 (INTERFACE v2 s2)."""
    cands = [f"{year:04d}-{month:02d}-{day:02d}T{h:02d}:00:00"
             for day in range(1, month_days(month, year) + 1)
             for h in range(6 * k, 6 * k + 6)]
    keyed = sorted((sha256_bytes(f"{time_seed}|{month:02d}|{k}|{iso}".encode()), iso)
                   for iso in cands)
    return [iso for _dg, iso in keyed]


def build_time_table(time_seed, months, n_blocks, year=CARRIER_YEAR):
    """times["MM"][block] = [iso_k0, iso_k1, iso_k2, iso_k3]."""
    table = {}
    for m in months:
        bins = [bin_times(time_seed, m, k, year) for k in range(BLOCK_SIZE)]
        if n_blocks > len(bins[0]):
            raise ReduceError(
                f"n_blocks {n_blocks} exceeds the {len(bins[0])} candidate "
                f"hours per bin of month {m}")
        table[f"{m:02d}"] = [[bins[k][b] for k in range(BLOCK_SIZE)]
                             for b in range(n_blocks)]
    return table


def sample_seeds(seed_base, month, block, block_size=BLOCK_SIZE):
    """seed_k = seed_base + 10000*month + 10*block + k (INTERFACE v2 s2)."""
    return np.array([seed_base + 10000 * month + 10 * block + k
                     for k in range(block_size)], dtype=np.int64)


# ------------------------------------------------------------- block stats

def block_monthly_stats(block_means):
    """(n, mean, se) of an (n_blocks, ...) array of block means.

    mean = mean of block means; se = sd(block means, ddof=1)/sqrt(n); se is
    NaN when n < 2 (blocks are the independent units, INTERFACE v2 s7)."""
    values = np.asarray(block_means, dtype="float64")
    n = values.shape[0]
    mean = values.mean(axis=0)
    if n < 2:
        se = np.full(values.shape[1:], np.nan)
    else:
        se = values.std(axis=0, ddof=1) / math.sqrt(n)
    return n, mean, se


def sd_of_samples(samples):
    """Per-sample sd (information only) over axis 0 of an (n_samples, ...) array."""
    values = np.asarray(samples, dtype="float64")
    if values.shape[0] < 2:
        return np.full(values.shape[1:], np.nan)
    return values.std(axis=0, ddof=1)


def season_weight(months_needed):
    """Calendar-day weights w_m = D_m / sum(D) of the 2001 carrier year."""
    days = [month_days(m) for m in months_needed]
    return np.array([d / float(sum(days)) for d in days], dtype="float64")


def season_combine(means, ses, months_needed):
    """Seasonal mean sum(w_m mean_m) and SE sqrt(sum(w_m^2 se_m^2))."""
    w = season_weight(months_needed)
    mean = np.tensordot(w, np.stack(means, axis=0), axes=1)
    se = np.sqrt(np.tensordot(np.square(w), np.stack(np.square(ses), axis=0),
                              axes=1))
    return mean, se


# ------------------------------------------------------------- s4-s6 input

def _as_int(value, what):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ReduceError(f"experiment_identity.json: {what} is not an integer: "
                          f"{value!r}")


def load_identity(run_dir, man):
    """Strict v2 identity: {"identity_sha256", "payload"}; the payload digest
    is recomputed canonically and everything frozen is cross-checked (R8 #1)."""
    path = os.path.join(run_dir, "experiment_identity.json")
    if not os.path.exists(path):
        raise ReduceError(f"missing {path} (mandatory, INTERFACE v2 s4)")
    with open(path) as f:
        content = json.load(f)
    if not (isinstance(content, dict) and "payload" in content
            and "identity_sha256" in content):
        raise ReduceError(
            f"{path}: expected the v2 structure {{'identity_sha256', 'payload'}} "
            f"(INTERFACE v2 s4); a flat payload object is not accepted")
    payload = content["payload"]
    stored = str(content["identity_sha256"])
    if stored != man["identity_sha256"]:
        raise ReduceError(
            f"{path}: identity_sha256 {stored} != run_manifest.json "
            f"{man['identity_sha256']}")
    digest = sha256_bytes(canonical_json_bytes(payload))
    if digest != stored:
        raise ReduceError(
            f"{path}: sha256 of the canonical payload (sorted keys, "
            f"separators (',',':')) is {digest}, not the stored "
            f"identity_sha256 {stored} -- the payload does not match the "
            f"frozen identity (audit R8 #1)")
    for field, want, fmt in (("months", man["months"], lambda v: sorted(int(m)
                                                                       for m in v)),
                             ("variables", man["variables"],
                              lambda v: [str(x) for x in v]),
                             ("block_size", man["block_size"], int)):
        if field not in payload:
            raise ReduceError(f"{path}: payload is missing the immutable field "
                              f"{field!r}")
        try:
            got = fmt(payload[field])
        except (TypeError, ValueError):
            raise ReduceError(f"{path}: payload {field} is malformed: "
                              f"{payload[field]!r}")
        if got != want:
            raise ReduceError(f"{path}: payload {field} {got!r} != manifest "
                              f"{want!r} (immutable field, audit R8 #1)")
    if "carrier_year" in payload and int(payload["carrier_year"]) != CARRIER_YEAR:
        raise ReduceError(f"{path}: carrier_year {payload['carrier_year']} != "
                          f"{CARRIER_YEAR} (fixed by INTERFACE v2 s2)")
    ident = {"identity_sha256": stored,
             "time_seed": _as_int(payload["time_seed"], "time_seed"),
             "seed_base": _as_int(payload["seed_base"], "seed_base")}
    if ident["time_seed"] < 0 or ident["seed_base"] < 0:
        raise ReduceError("experiment_identity.json: time_seed/seed_base must "
                          "be non-negative integers")
    ident["input_sha256"] = payload.get("input_sha256") or {}
    if not isinstance(ident["input_sha256"], dict):
        raise ReduceError(f"{path}: payload input_sha256 must be an object")
    ident["inputs"] = payload.get("inputs") or {}
    if not isinstance(ident["inputs"], dict):
        raise ReduceError(f"{path}: payload inputs must be an object")
    base_state = payload.get("base_state") or {}
    ident["base_window_sha256"] = payload.get("base_window_sha256") \
        or (base_state.get("base_window_sha256") if isinstance(base_state, dict)
            else None)
    for key in ("modality", "model", "sampling_path", "time_algorithm",
                "seed_algorithm", "carrier_year", "base_state", "sampler_steps"):
        ident[key] = payload.get(key)
    ckpts = payload.get("checkpoints")
    if isinstance(ckpts, dict):
        ident["checkpoints"] = sorted(str(k) for k in ckpts)
    elif isinstance(ckpts, list):
        ident["checkpoints"] = sorted(str(c.get("name"))
                                      for c in ckpts if isinstance(c, dict))
    else:
        ident["checkpoints"] = []
    return ident


def load_manifest(run_dir):
    path = os.path.join(run_dir, "run_manifest.json")
    if not os.path.exists(path):
        raise ReduceError(f"missing {path}")
    with open(path) as f:
        raw = json.load(f)
    absent = [k for k in MANIFEST_KEYS if k not in raw]
    if absent:
        raise ReduceError(f"run_manifest.json (v2) missing keys {absent}")
    man = {"run_name": str(raw["run_name"]),
           "identity_sha256": str(raw["identity_sha256"]),
           "months": sorted(int(m) for m in raw["months"]),
           "n_blocks": int(raw["n_blocks"]),
           "block_size": int(raw["block_size"]),
           "variables": [str(v) for v in raw["variables"]],
           "units_expected": int(raw["units_expected"]),
           "conds": {}, "cond_order": []}
    if not 1 <= man["n_blocks"] <= MAX_BLOCKS:
        raise ReduceError(f"run_manifest.json: n_blocks {man['n_blocks']} outside "
                          f"1..{MAX_BLOCKS}")
    if man["block_size"] != BLOCK_SIZE:
        raise ReduceError(f"run_manifest.json: block_size {man['block_size']} != "
                          f"{BLOCK_SIZE} (fixed by INTERFACE v2 s2)")
    if not man["months"] or any(not 1 <= m <= 12 for m in man["months"]) \
            or len(set(man["months"])) != len(man["months"]):
        raise ReduceError(f"run_manifest.json: bad months {raw['months']}")
    if not man["variables"] or len(set(man["variables"])) != len(man["variables"]):
        raise ReduceError("run_manifest.json: empty or duplicate variables")
    for rec in raw["conditions"]:
        cid = str(rec["cond_id"])
        if cid in man["conds"]:
            raise ReduceError(f"run_manifest.json: duplicate condition record "
                              f"for cond_id {cid!r}")
        missing = [k for k in COND_RECORD_KEYS if k not in rec]
        if missing:
            raise ReduceError(f"condition record {cid}: missing keys {missing}")
        man["conds"][cid] = rec
        man["cond_order"].append(cid)
    if "base" not in man["conds"]:
        raise ReduceError("run_manifest.json has no 'base' condition")
    if str(man["conds"]["base"].get("kind")) != "base":
        raise ReduceError("run_manifest.json: cond_id 'base' must have kind 'base'")
    want_units = len(man["cond_order"]) * len(man["months"]) * man["n_blocks"]
    if man["units_expected"] != want_units:
        raise ReduceError(f"run_manifest.json: units_expected "
                          f"{man['units_expected']} != {want_units} implied by "
                          f"{len(man['cond_order'])} conditions x "
                          f"{len(man['months'])} months x {man['n_blocks']} blocks")
    return man


def load_time_table(run_dir, ident, months, n_blocks):
    path = os.path.join(run_dir, "time_table.json")
    if not os.path.exists(path):
        raise ReduceError(f"missing {path} (mandatory, INTERFACE v2 s2)")
    with open(path) as f:
        raw = json.load(f)
    for key in ("time_seed", "algorithm", "times"):
        if key not in raw:
            raise ReduceError(f"{path}: missing key {key!r}")
    if str(raw["algorithm"]) != TIME_ALGORITHM:
        raise ReduceError(f"{path}: algorithm {raw['algorithm']!r} != "
                          f"{TIME_ALGORITHM!r}")
    if _as_int(raw["time_seed"], f"{path}: time_seed") != ident["time_seed"]:
        raise ReduceError(f"{path}: time_seed {raw['time_seed']} != identity "
                          f"time_seed {ident['time_seed']}")
    expected = build_time_table(ident["time_seed"], months, n_blocks)
    got = raw["times"]
    if set(got) != set(expected):
        raise ReduceError(f"{path}: times keys {sorted(got)} != manifest months "
                          f"{sorted(expected)}")
    for mm, blocks in expected.items():
        if len(got[mm]) != len(blocks):
            raise ReduceError(f"{path}: month {mm}: {len(got[mm])} blocks != "
                              f"n_blocks {len(blocks)}")
        for b, row in enumerate(blocks):
            if got[mm][b] != row:
                bad = [k for k in range(BLOCK_SIZE) if got[mm][b][k] != row[k]]
                raise ReduceError(
                    f"{path}: month {mm} block {b:03d}: time bin(s) k={bad} "
                    f"{[got[mm][b][k] for k in bad]} != recomputed "
                    f"{[row[k] for k in bad]}")
    return expected


def load_condition_audit(run_dir, man, integrals_1deg):
    """Full s6/s8 consistency check (audit R8 #12).  `integrals_1deg` maps
    cond_id -> the integral recomputed here from the (hash-verified) dSST
    file; 0.0 for base.  Returns (audit, summary) where audit[cid] carries
    the first record's values and summary names exactly what was checked."""
    path = os.path.join(run_dir, "condition_audit.jsonl")
    if not os.path.exists(path):
        raise ReduceError(f"missing {path} (mandatory, INTERFACE v2 s6)")
    recs = {}
    seen_line_keys = {}
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ReduceError(f"{path}:{i}: not valid JSON ({e})")
            missing = [k for k in AUDIT_KEYS if k not in rec]
            if missing:
                raise ReduceError(f"{path}:{i}: record of {rec.get('cond_id')} "
                                  f"missing keys {missing}")
            cid = str(rec["cond_id"])
            for key in AUDIT_NUMERIC_KEYS:
                v = rec[key]
                if isinstance(v, bool) or not isinstance(v, (int, float)) \
                        or not math.isfinite(float(v)):
                    raise ReduceError(f"{path}:{i}: cond_id {cid}: {key} is not "
                                      f"a finite number: {v!r} (audit R8 #12)")
            if "identity_sha256" in rec \
                    and str(rec["identity_sha256"]) != man["identity_sha256"]:
                raise ReduceError(f"{path}:{i}: cond_id {cid}: identity_sha256 "
                                  f"{rec['identity_sha256']} != manifest "
                                  f"{man['identity_sha256']}")
            line_key = (cid, str(rec.get("worker")))
            if line_key in seen_line_keys:
                raise ReduceError(
                    f"{path}:{i}: duplicate audit line for (cond_id {cid!r}, "
                    f"worker {rec.get('worker')!r}) -- INTERFACE v2 s8 allows "
                    f"one line per (identity, condition, worker); first "
                    f"occurrence at line {seen_line_keys[line_key]}")
            seen_line_keys[line_key] = i
            recs.setdefault(cid, []).append(rec)
    audit = {}
    n_diff_times = n_old = n_same_time_groups = 0
    for cid, group in recs.items():
        if cid not in man["conds"]:
            raise ReduceError(f"{path}: audit record for unknown cond_id {cid!r}")
        rec_sha = {str(r["dsst_sha256"]) for r in group}
        want = str(man["conds"][cid]["dsst_sha256"])
        if rec_sha != {want}:
            raise ReduceError(f"{path}: cond_id {cid}: dsst_sha256 "
                              f"{sorted(rec_sha)} != condition record {want}")
        first = group[0]
        for key in AUDIT_WORKER_KEYS:
            tol = 1e-6 if "integral" in key else 0.0
            for r in group[1:]:
                a, b = float(first[key]), float(r[key])
                scale = max(abs(a), abs(b), 1e-30)
                if abs(a - b) / scale > tol:
                    how = "1e-6 relative" if tol else "exactly"
                    raise ReduceError(
                        f"{path}: cond_id {cid}: {key} disagrees across "
                        f"{len(group)} worker records (must agree {how}): "
                        f"{a!r} vs {b!r} (audit R8 #12)")
        # encoded fields: only lines sharing audit_times are comparable (s8)
        by_times = {}
        for r in group:
            times = r.get("audit_times")
            if times is None:
                n_old += 1
            else:
                by_times.setdefault(json.dumps(times, sort_keys=True),
                                    []).append(r)
        for same in by_times.values():
            n_same_time_groups += 1
            for key in AUDIT_ENCODED_KEYS:
                for r in same[1:]:
                    if r[key] != same[0][key]:
                        raise ReduceError(
                            f"{path}: cond_id {cid}: {key} differs between "
                            f"workers with identical audit_times "
                            f"{same[0].get('audit_times')}: {same[0][key]!r} "
                            f"vs {r[key]!r} (audit R8 #12 / s8)")
        n_diff_times += max(0, len(by_times) - 1)
        recomputed = integrals_1deg.get(cid)
        if recomputed is not None:
            a = float(first["integral_1deg_K_km2"])
            scale = max(abs(a), abs(recomputed), 1e-30)
            if abs(a - recomputed) / scale > 1e-6:
                raise ReduceError(
                    f"{path}: cond_id {cid}: integral_1deg_K_km2 {a!r} != "
                    f"{recomputed!r} recomputed from the dSST file "
                    f"(1e-6 relative; audit R8 #12)")
        is_null_cond = man["conds"][cid]["kind"] in ("base", "zero")
        # R8c #8: the zero / non-zero rule binds EVERY worker line (each
        # worker must actually have received the perturbation); only the
        # cross-worker EQUALITY comparison follows the audit_times rule above
        for r in group:
            for key in ("max_abs_hpx_K", "n_pix_changed",
                        "encoded_condition_max_abs_diff",
                        "encoded_condition_n_changed"):
                v = float(r[key])
                if is_null_cond and v != 0.0:
                    raise ReduceError(
                        f"{path}: cond_id {cid} worker {r.get('worker')!r}: "
                        f"{key} = {v} must be 0 for kind "
                        f"{man['conds'][cid]['kind']!r} (INTERFACE v2 s8)")
                if not is_null_cond and v <= 0.0:
                    raise ReduceError(
                        f"{path}: cond_id {cid} worker {r.get('worker')!r}: "
                        f"{key} = {v} must be > 0 for a non-zero perturbation "
                        f"(INTERFACE v2 s8)")
        audit[cid] = {"integral_hpx_K_km2": float(first["integral_hpx_K_km2"]),
                      "integral_1deg_K_km2": float(first["integral_1deg_K_km2"]),
                      "max_abs_hpx_K": float(first["max_abs_hpx_K"]),
                      "n_pix_changed": int(first["n_pix_changed"]),
                      "n_workers": len(group),
                      "has_audit_times": all("audit_times" in r for r in group)}
    for cid in man["conds"]:
        if cid != "base" and cid not in audit:
            raise ReduceError(f"{path}: no audit record for cond_id {cid!r}")
    summary = {
        "conditions": len(audit),
        "records": sum(a["n_workers"] for a in audit.values()),
        "numeric_finiteness_checked": list(AUDIT_NUMERIC_KEYS),
        "worker_consistency": {
            "dsst_sha256": "equal across workers and vs the condition record",
            "integral_1deg_K_km2": "1e-6 relative across workers",
            "integral_hpx_K_km2": "1e-6 relative across workers",
            "max_abs_hpx_K": "exact equality across workers",
            "n_pix_changed": "exact equality across workers"},
        "integral_1deg_recomputed_from_dsst_files": True,
        "encoded_fields": {
            "rule": "equal required only between lines with identical "
                    "audit_times (INTERFACE v2 s8)",
            "same_audit_times_groups_compared": n_same_time_groups,
            "different_audit_times_not_compared": n_diff_times,
            "old_format_lines_without_audit_times_not_compared": n_old},
        "per_worker_validity": "zero / non-zero positivity and null rules "
                               "enforced on EVERY worker line (R8c #8)",
        "duplicate_line_check": "one line per (cond_id, worker)",
    }
    return audit, summary


def build_pairs(man):
    """(pair_id, warm, cold) groups from pair_id; singles = pair_id null."""
    by_pid = {}
    singles = []
    for cid in man["cond_order"]:
        if cid == "base":
            continue
        pid = man["conds"][cid].get("pair_id")
        if pid in (None, ""):
            singles.append(cid)
        else:
            by_pid.setdefault(str(pid), []).append(cid)
    pairs = []
    for pid, group in sorted(by_pid.items()):
        warm = [c for c in group if float(man["conds"][c]["amp"]) > 0.0]
        cold = [c for c in group if float(man["conds"][c]["amp"]) < 0.0]
        if len(group) != 2 or len(warm) != 1 or len(cold) != 1:
            raise ReduceError(
                f"pair_id {pid!r}: a pair needs exactly one warm (amp>0) and one "
                f"cold (amp<0) condition; got {group} "
                f"(amp {[man['conds'][c]['amp'] for c in group]})")
        pairs.append((pid, warm[0], cold[0]))
    return pairs, singles


def scan_units(run_dir, man):
    """Expected vs on-disk unit keys -> (expected, missing, unexpected)."""
    months, n_blocks = man["months"], man["n_blocks"]
    expected = {(cid, m, b) for cid in man["cond_order"]
                for m in months for b in range(n_blocks)}
    missing = sorted(k for k in expected
                     if not os.path.exists(unit_path(run_dir, *k)))
    unexpected = []
    units_root = os.path.join(run_dir, "units")
    for dirpath, _dirnames, filenames in os.walk(units_root):
        for fn in filenames:
            if not fn.endswith(".npz"):
                continue                        # .tmp.w<worker> etc. are ignored
            rel = os.path.relpath(os.path.join(dirpath, fn), units_root)
            parts = rel.split(os.sep)
            key_ok = (len(parts) == 3 and parts[0] in man["conds"]
                      and len(parts[1]) == 3 and parts[1][:1] == "m"
                      and parts[1][1:].isdigit()
                      and len(parts[2]) == 8 and parts[2][:1] == "b"
                      and parts[2][1:4].isdigit() and parts[2][4:] == ".npz")
            if key_ok:
                key = (parts[0], int(parts[1][1:]), int(parts[2][1:4]))
                key_ok = key in expected and key[0] in man["conds"] \
                    and key[1] in months
            if not key_ok:
                unexpected.append(rel)
    return sorted(expected), missing, sorted(unexpected)


# ---------------------------------------------------- frozen input binding

def _check_geometry_meta(geom, path):
    """nside / pixel_order rule of INTERFACE v2 s5 (G4r4).

    The interface fixes the values (`nside` = 64, `pixel_order` = 'NEST')
    but not the storage shape, and the runner froze a shape-(1,) array
    `['NEST']` plus a 0-dim int64 `nside` into the real geometry files.
    Accepted: `nside` a 0-dim integer array equal to 64; `pixel_order` a
    unicode string array of shape () or (1,) whose unique value is exactly
    "NEST".  Rejected: any other shape, multiple values, any other string,
    byte strings (b'NEST'), non-integer or non-scalar nside."""
    if "nside" not in geom:
        raise ReduceError(f"{path}: nside missing != 64 (INTERFACE v2 s5)")
    nside = geom["nside"]
    if nside.ndim != 0 or nside.dtype.kind not in "iu":
        raise ReduceError(
            f"{path}: nside must be a 0-dim integer scalar equal to 64 "
            f"(INTERFACE v2 s5), got dtype {nside.dtype}, shape "
            f"{nside.shape}, value {nside.tolist()!r}")
    if int(nside) != 64:
        raise ReduceError(f"{path}: nside {int(nside)} != 64 "
                          f"(INTERFACE v2 s5)")
    if "pixel_order" not in geom:
        raise ReduceError(f"{path}: pixel_order missing != NEST "
                          f"(INTERFACE v2 s5)")
    po = geom["pixel_order"]
    if po.dtype.kind != "U":
        raise ReduceError(
            f"{path}: pixel_order must be a unicode string array whose only "
            f"value is NEST (INTERFACE v2 s5), got dtype {po.dtype} "
            f"{po.tolist()!r} -- byte strings are not accepted")
    if po.shape not in ((), (1,)):
        raise ReduceError(
            f"{path}: pixel_order must be 0-dim or shape (1,) with the "
            f"single value NEST (INTERFACE v2 s5), got shape {po.shape} "
            f"{po.tolist()!r}")
    if po.item() != "NEST":
        raise ReduceError(f"{path}: pixel_order {po.tolist()!r} != NEST "
                          f"(INTERFACE v2 s5)")


def load_frozen_inputs(run_dir, geometry_path, ocean_mask_path,
                       ocean_mask_1deg, ident):
    """Hash-verify and structurally validate geometry, the frozen 1-deg mask
    and the HEALPix mask, and re-derive the HEALPix mask from the 1-deg one
    (audit R8 #1).  Returns (lat, lon, mask1, ocean, provenance)."""
    def want_sha(what, key, path):
        frozen = ident["input_sha256"].get(key)
        if frozen is None:
            raise ReduceError(f"experiment_identity.json payload input_sha256 "
                              f"has no {key!r} entry; cannot bind the {what} "
                              f"file {path!r} to the frozen identity "
                              f"(audit R8 #1)")
        got = sha256_file(path)
        if got != str(frozen):
            raise ReduceError(f"{what} file {path!r}: sha256 {got} != frozen "
                              f"identity input_sha256.{key} {frozen} "
                              f"(audit R8 #1)")
        return got

    # geometry
    geom = np.load(geometry_path, allow_pickle=False)
    lat, lon = geom["lat"], geom["lon"]
    for name, arr in (("lat", lat), ("lon", lon)):
        if arr.dtype != np.float64:
            raise ReduceError(f"{geometry_path}: {name} dtype {arr.dtype} != "
                              f"float64 (audit R8 #1)")
    if lat.shape != (NPIX,) or lon.shape != (NPIX,):
        raise ReduceError(f"{geometry_path}: geometry lat/lon must be ({NPIX},), "
                          f"got {lat.shape} / {lon.shape}")
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ReduceError(f"{geometry_path}: lat/lon contain non-finite values")
    if lat.min() < -90.0 or lat.max() > 90.0:
        raise ReduceError(f"{geometry_path}: lat outside [-90, 90] "
                          f"([{lat.min()}, {lat.max()}])")
    if lon.min() < 0.0 or lon.max() >= 360.0:
        raise ReduceError(f"{geometry_path}: lon outside [0, 360) "
                          f"([{lon.min()}, {lon.max()}])")
    _check_geometry_meta(geom, geometry_path)
    geom_sha = want_sha("geometry", "geometry", geometry_path)

    # frozen 1-deg ocean mask: CLI arg, then the identity payload inputs,
    # then <run-dir>/ocean_mask_1deg.nc; unobtainable -> error (R8 #1)
    candidates = [ocean_mask_1deg, ident["inputs"].get("ocean_mask_nc"),
                  os.path.join(run_dir, "ocean_mask_1deg.nc")]
    mask1_path = next((c for c in candidates if c and os.path.exists(c)),
                      None)
    if not mask1_path:
        tried = ", ".join(repr(c) for c in candidates if c)
        raise ReduceError(
            "the frozen 1-deg ocean mask is required to re-derive the "
            "HEALPix mask (audit R8 #1): pass --ocean-mask-1deg or store "
            f"its path in the identity payload inputs; tried {tried}")
    mask1_sha = want_sha("1-deg ocean mask", "ocean_mask_nc", mask1_path)
    lat1, lon1, mask1 = pl.read_mask(mask1_path, "ocean_mask")

    # HEALPix ocean mask: strict bool, hash-bound, re-derived equality
    z = np.load(ocean_mask_path, allow_pickle=False)
    ocean = z["ocean"]
    if ocean.dtype != np.bool_:
        raise ReduceError(f"{ocean_mask_path}: 'ocean' dtype {ocean.dtype} != "
                          f"bool (audit R8 #1)")
    if ocean.shape != (NPIX,):
        raise ReduceError(f"{ocean_mask_path}: 'ocean' must be ({NPIX},), got "
                          f"{ocean.shape}")
    mask_sha = want_sha("HEALPix ocean mask", "hpx_ocean_mask", ocean_mask_path)
    expected_ocean = mask_at_pixels(mask1, lat, lon)
    if not np.array_equal(ocean, expected_ocean):
        n_bad = int((ocean != expected_ocean).sum())
        raise ReduceError(f"{ocean_mask_path}: disagrees with the mask "
                          f"re-derived from the frozen 1-deg mask at {n_bad} "
                          f"of {NPIX} pixels (audit R8 #1)")
    prov = {"geometry": {"path": os.path.abspath(geometry_path),
                         "sha256": geom_sha},
            "ocean_mask_1deg": {"path": os.path.abspath(mask1_path),
                                "sha256": mask1_sha},
            "ocean_mask_hpx": {"path": os.path.abspath(ocean_mask_path),
                               "sha256": mask_sha}}
    return lat.astype("float64"), lon.astype("float64"), mask1, ocean, prov


def verify_dsst_files(man, mask1):
    """Hash-verify every dSST file against its condition record and check the
    canonical grid, finiteness and exact zeros on land (audit R8 #1 / s1).
    Returns {cond_id: (field, lat, lon)} for the verified files."""
    clat, clon = pl.canonical_grid()
    land = mask1 != 1.0
    fields = {}
    for cid in man["cond_order"]:
        rec = man["conds"][cid]
        path = rec.get("dsst_file")
        if not path:
            if cid != "base":
                raise ReduceError(f"condition {cid}: no dsst_file in the "
                                  f"condition record")
            continue
        if not os.path.exists(path):
            raise ReduceError(f"condition {cid}: dSST file {path!r} not found "
                              f"(needed for hash verification, audit R8 #1)")
        got = sha256_file(path)
        if got != str(rec["dsst_sha256"]):
            raise ReduceError(f"condition {cid}: dSST file {path!r} sha256 "
                              f"{got} != condition record dsst_sha256 "
                              f"{rec['dsst_sha256']} (audit R8 #1: the file "
                              f"changed after the run was frozen)")
        field, lat, lon = pl.read_patch_nc(path)
        if not (np.array_equal(lat, clat) and np.array_equal(lon, clon)):
            raise ReduceError(f"condition {cid}: dSST file {path!r} is not on "
                              f"the canonical PCMDI 1-deg grid (INTERFACE v2 "
                              f"s1, audit R8 #1)")
        if not np.isfinite(field).all():
            raise ReduceError(f"condition {cid}: dSST file {path!r} contains "
                              f"non-finite values (audit R8 #1)")
        if field.dtype != np.float64:
            raise ReduceError(f"condition {cid}: dSST file {path!r} dsst dtype "
                              f"{field.dtype} != float64 (INTERFACE v2 s1)")
        if not (field[land] == 0.0).all():
            n_bad = int((field[land] != 0.0).sum())
            raise ReduceError(f"condition {cid}: dSST file {path!r} is nonzero "
                              f"on {n_bad} land cells of the frozen ocean mask "
                              f"(INTERFACE v2 s1, audit R8 #1)")
        fields[cid] = (field, lat, lon)
    return fields


def sst_following_precompute(man, pairs, dsst_fields, lat, lon):
    """Footprint and x = dSST_w - dSST_c per patch-kind pair, from the
    hash-verified dSST files mapped by the containing cell (audit R8 #8)."""
    targets = {}
    for pid, cid_w, cid_c in pairs:
        kind = str(man["conds"][cid_w]["kind"])
        if kind not in SSTF_KINDS:
            continue
        if cid_w not in dsst_fields or cid_c not in dsst_fields:
            continue
        warm = field_at_pixels(dsst_fields[cid_w][0], lat, lon)
        cold = field_at_pixels(dsst_fields[cid_c][0], lat, lon)
        foot = np.abs(warm) >= 1.0            # single-arm footprint (R8 #8)
        if int(foot.sum()) < 3:
            continue
        x = (warm - cold)[foot].astype("float64")
        targets[pid] = {"foot": foot, "x": x,
                        "sha_w": str(man["conds"][cid_w]["dsst_sha256"]),
                        "sha_c": str(man["conds"][cid_c]["dsst_sha256"])}
    return targets


# ------------------------------------------------------------ unit loading

def load_unit(path, cond_id, month, block, man, ident, time_table, counters,
              state):
    """Load and fully validate one unit against the independently regenerated
    expectations (audit R6 #2)."""
    rec = man["conds"][cond_id]
    with np.load(path, allow_pickle=False) as z:
        absent = [k for k in UNIT_KEYS if k not in z.files]
        if absent:
            raise ReduceError(f"{path}: unit file missing keys {absent}")
        fields = z["fields"]
        variables = [str(v) for v in z["variables"].tolist()]
        times = [str(t) for t in z["times"].tolist()]
        sample_index = z["sample_index"]
        hour_bin = z["hour_bin"]
        seeds = z["seeds"]
        u_cond = str(z["cond_id"])
        u_month, u_block = int(z["month"]), int(z["block"])
        identity_sha = str(z["identity_sha256"])
        dsst_sha = str(z["dsst_sha256"])
        base_window = str(z["base_window_sha256"])
    bs, n_var = man["block_size"], len(man["variables"])
    want_times = time_table[f"{month:02d}"][block]
    want_seeds = sample_seeds(ident["seed_base"], month, block, bs)
    problems = []
    if fields.dtype != np.float32:
        problems.append(f"fields dtype {fields.dtype} != float32")
    if fields.shape != (bs, n_var, NPIX):
        problems.append(f"fields shape {fields.shape} != {(bs, n_var, NPIX)}")
    else:
        counters["finite"] += 1
        if not np.isfinite(fields).all():
            problems.append("fields contain non-finite values")
    if variables != man["variables"]:
        problems.append(f"variables {variables} != manifest {man['variables']}")
    if (u_cond, u_month, u_block) != (cond_id, month, block):
        problems.append(f"unit identity {(u_cond, u_month, u_block)} != path "
                        f"{(cond_id, month, block)}")
    if identity_sha != man["identity_sha256"]:
        problems.append(f"identity_sha256 {identity_sha} != manifest "
                        f"{man['identity_sha256']}")
    if identity_sha != ident["identity_sha256"]:
        problems.append(f"identity_sha256 {identity_sha} != identity file "
                        f"{ident['identity_sha256']}")
    if dsst_sha != str(rec["dsst_sha256"]):
        problems.append(f"dsst_sha256 {dsst_sha} != condition record "
                        f"{rec['dsst_sha256']}")
    if not np.array_equal(seeds, want_seeds):
        problems.append(f"seeds {seeds.tolist()} != seed formula "
                        f"{want_seeds.tolist()}")
    if times != want_times:
        bad = [k for k in range(bs) if times[k] != want_times[k]]
        problems.append(f"times {[times[k] for k in bad]} at k={bad} != time "
                        f"table {[want_times[k] for k in bad]}")
    if not np.array_equal(hour_bin, np.arange(bs, dtype=np.int64)):
        problems.append(f"hour_bin {hour_bin.tolist()} != {list(range(bs))}")
    if not np.array_equal(sample_index,
                          np.arange(block * bs, (block + 1) * bs, dtype=np.int64)):
        problems.append(f"sample_index {sample_index.tolist()} != "
                        f"{block * bs}..{(block + 1) * bs - 1}")
    if state["base_window"] is None:
        state["base_window"] = base_window        # adopted from the first unit
    elif base_window != state["base_window"]:
        problems.append(f"base_window_sha256 {base_window} != "
                        f"{state['base_window']} from earlier units")
    if ident.get("base_window_sha256") not in (None, base_window):
        problems.append(f"base_window_sha256 {base_window} != identity file "
                        f"{ident['base_window_sha256']}")
    if problems:
        raise ReduceError(f"{path} ({cond_id} m{month:02d} b{block:03d}): "
                          + "; ".join(problems))
    for k in ("unit_keys", "variables", "identity", "dsst_sha256", "seeds",
              "times", "hour_bin", "sample_index", "base_window"):
        counters[k] += 1
    # R8c #4: the content digest of every unit actually read becomes part of
    # the batch identity (a plan whose units were filled in re-batches)
    state.setdefault("units_read", {})[
        f"{cond_id}|m{month:02d}|b{block:03d}"] = sha256_file(path)
    return {"fields": fields, "times": times, "seeds": seeds}


def extend_variables(fields, variables):
    """Append derived per-sample variables -> (fields, variables out)."""
    out_vars = list(variables)
    out = fields
    for name, deps in DERIVED_VARS.items():
        if name in variables or any(d not in variables for d in deps):
            continue
        idx = [variables.index(d) for d in deps]
        out = np.concatenate([out, -(out[:, idx[0]] + out[:, idx[1]])[:, None]],
                             axis=1)
        out_vars.append(name)
    return out, out_vars


def output_variables(variables):
    _, out = extend_variables(np.zeros((1, len(variables), 1)), variables)
    return out


def region_means(x, masks, region_names):
    """(block_size, n_var, n_region) regional pixel means (equal-area pixels)."""
    return np.stack([x[:, :, masks[r]].mean(axis=2) for r in region_names], axis=2)


class CsvSink:
    def __init__(self, path, cols):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(cols)
        self.n = 0

    def row(self, *vals):
        self.w.writerow(vals)
        self.n += 1

    def close(self):
        self.f.close()


class MonthAcc:
    """Block means of one (condition or pair, month): regional scalars + fields."""

    def __init__(self):
        self.blocks = []                  # (n_var_out, n_reg) block means of d/e
        self.fields = []                  # (n_var_out, NPIX) block means
        self.samples_reg = []             # (bs, n_var_out, n_reg) per-sample d/e

    def add(self, reg_block_mean, field_block_mean, reg_samples):
        self.blocks.append(reg_block_mean)
        self.fields.append(field_block_mean)
        self.samples_reg.append(reg_samples)

    def stats(self):
        n, mean, se = block_monthly_stats(self.blocks)
        sd = sd_of_samples(np.concatenate(self.samples_reg, axis=0))
        return n, mean, se, sd


# --------------------------------------------------- batch output plumbing

def write_batch_manifest(staging_dir, meta, files):
    """MANIFEST.json inside the staging dir (written last, before publish)."""
    entries = {}
    for root, _dirs, names in os.walk(staging_dir):
        for fn in names:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, staging_dir)
            if rel == "MANIFEST.json":
                continue
            entries[rel.replace(os.sep, "/")] = {
                "sha256": sha256_file(full), "bytes": os.path.getsize(full)}
    missing = [f for f in files if f.replace(os.sep, "/") not in entries]
    if missing:
        raise ReduceError(f"staging self-check failed: planned outputs missing "
                          f"from {staging_dir}: {missing[:5]}")
    manifest = dict(meta)
    manifest["files"] = entries
    manifest["complete"] = True
    with open(os.path.join(staging_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def publish_staging(staging_dir, final_dir):
    """Atomically publish the staging directory as final_dir (audit R8 #3)."""
    replaced = None
    if os.path.exists(final_dir):
        replaced = final_dir + ".replaced_" + utc_compact()
        os.rename(final_dir, replaced)
    try:
        os.rename(staging_dir, final_dir)
    except OSError:
        if replaced is not None:
            os.rename(replaced, final_dir)     # roll back to the old products
        raise
    if replaced is not None:
        shutil.rmtree(replaced, ignore_errors=True)


# ------------------------------------------------------------------ reducer

def reduce_run(run_dir, geometry_path, ocean_mask_path, out_dir,
               allow_incomplete=False, ocean_mask_1deg=None):
    """Produce the INTERFACE v2 s7 outputs; returns the reduce_log dict."""
    t0 = time.time()
    timings = {"total_s": None}

    def mark(name, t_stage=[time.time()]):
        timings[name + "_s"] = round(time.time() - t_stage[0], 2)
        t_stage[0] = time.time()

    for label, path in (("geometry", geometry_path),
                        ("ocean mask", ocean_mask_path)):
        if not path or not os.path.exists(path):
            raise ReduceError(f"missing {label} file {path!r} (mandatory)")
    man = load_manifest(run_dir)
    ident = load_identity(run_dir, man)
    time_table = load_time_table(run_dir, ident, man["months"], man["n_blocks"])
    lat, lon, mask1, ocean, input_prov = load_frozen_inputs(
        run_dir, geometry_path, ocean_mask_path, ocean_mask_1deg, ident)
    dsst_fields = verify_dsst_files(man, mask1)
    mark("input_verification")
    masks = {"glob": np.ones(NPIX, bool), "ntx": lat > 30.0,
             "trop": np.abs(lat) <= 30.0, "stx": lat < -30.0,
             "ocn": ocean, "lnd": ~ocean}
    region_names = list(masks)

    integrals_1deg = {"base": 0.0}
    for cid, (field, flat, _flon) in dsst_fields.items():
        integrals_1deg[cid] = area_integral_of_field(field, flat)
    audit, audit_summary = load_condition_audit(run_dir, man, integrals_1deg)
    pairs, singles = build_pairs(man)
    sstf_targets = sst_following_precompute(man, pairs, dsst_fields, lat, lon)
    expected, missing, unexpected = scan_units(run_dir, man)
    if unexpected:
        raise ReduceError("unit files present that the manifest does not expect "
                          "(duplicate / mis-keyed units): "
                          + ", ".join(unexpected[:10])
                          + ("" if len(unexpected) <= 10 else
                         f" ... and {len(unexpected) - 10} more"))
    if missing and not allow_incomplete:
        shown = ", ".join(f"{c} m{m:02d} b{b:03d}" for c, m, b in missing[:20])
        more = "" if len(missing) <= 20 else f" ... and {len(missing) - 20} more"
        raise ReduceError(f"{len(missing)} of {len(expected)} units missing "
                          f"(re-run with --allow-incomplete to pair by sample-key "
                          f"intersection only): {shown}{more}")
    exploratory = bool(allow_incomplete and missing)
    suffix = "_EXPLORATORY" if exploratory else ""
    mark("prescan")

    staging = out_dir + ".staging_" + utc_compact()
    if os.path.exists(staging):
        shutil.rmtree(staging)
    try:
        log, planned, state = _reduce_into_staging(
            run_dir, staging, man, ident, time_table, audit, audit_summary,
            pairs, singles, sstf_targets, lat, lon, masks, region_names,
            integrals_1deg, input_prov, expected, missing, unexpected,
            exploratory, allow_incomplete, suffix, t0, timings,
            n_dsst_files=len(dsst_fields))
        mark("units_and_outputs")
        timings["total_s"] = round(time.time() - t0, 2)
        batch_meta = {
            "stage": "reduce",
            "tool": "sst_patch/reduce_runs.py",
            "code_sha256": CODE_SHA256,
            "created_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "conditions": [[cid, str(man["conds"][cid]["kind"]),
                            str(man["conds"][cid]["dsst_sha256"])]
                           for cid in man["cond_order"]],
            # R8c #4: the COMPLETE condition records (incl. dsst_file), the
            # unit keys actually read with a content digest each, and the
            # missing keys all enter the batch identity -- filling in units
            # of the same plan re-batches the output
            "conditions_full": {cid: man["conds"][cid]
                                for cid in man["cond_order"]},
            "units_read": sorted(state["units_read"]),
            "units_sha256": dict(state["units_read"]),
            "units_missing": [f"{c} m{m:02d} b{b:03d}"
                              for c, m, b in missing],
            "n_blocks": man["n_blocks"],
            "months": man["months"],
            "seasons_missing_months": log["seasons_missing_months"],
            "exploratory": exploratory,
            "input_digest": {k: v["sha256"] for k, v in input_prov.items()},
            "upstream": {"stage": "run",
                         "batch_id": ident["identity_sha256"]},
            "zero_check": log["zero_check"],
        }
        batch_meta["input_digest"]["identity_sha256"] = ident["identity_sha256"]
        batch_meta["batch_id"] = sha256_bytes(canonical_json_bytes(
            {k: batch_meta[k] for k in ("stage", "conditions_full",
                                        "n_blocks", "months", "code_sha256",
                                        "input_digest", "upstream",
                                        "exploratory", "units_read",
                                        "units_sha256", "units_missing")}))
        # the log (with its batch id) is written once, before the manifest
        # hashes it, so consumers can verify every published file
        log["batch_id"] = batch_meta["batch_id"]
        log_name = f"reduce_log{suffix}.json"
        log_path = os.path.join(staging, log_name)
        planned.append(log_name)
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        write_batch_manifest(staging, batch_meta, planned)
        publish_staging(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return log


def _reduce_into_staging(run_dir, staging, man, ident, time_table,
                         audit, audit_summary, pairs, singles, sstf_targets,
                         lat, lon, masks, region_names,
                         integrals_1deg, input_prov, expected, missing,
                         unexpected, exploratory, allow_incomplete, suffix,
                         t0, timings, n_dsst_files=0):
    """Write every product into the staging directory (audit R8 #3)."""

    def out_path(fname):
        root, ext = os.path.splitext(fname)
        return os.path.join(staging, root + suffix + ext)

    months, n_blocks, bs = man["months"], man["n_blocks"], man["block_size"]
    out_variables = output_variables(man["variables"])
    n_var_out = len(out_variables)

    for sub in ("fields", "fields_wc", "sst_following_blocks"):
        os.makedirs(os.path.join(staging, sub), exist_ok=True)
    scratch = os.path.join(staging, ".scratch_fields")
    os.makedirs(scratch)
    planned_files = []

    counters = {k: 0 for k in ("unit_keys", "finite", "variables", "identity",
                               "dsst_sha256", "seeds", "times", "hour_bin",
                               "sample_index", "base_window")}
    state = {"base_window": ident.get("base_window_sha256"),
             # R8c #4: every unit actually read, keyed "cid|mMM|bbb", with
             # its file sha256 -- feeds the batch identity below
             "units_read": {}}
    monthly_paired = {}                # cond_id -> month -> (n, mean, se)
    monthly_wc = {}                    # pair_id  -> month -> (n, mean, se)
    base_monthly = {}                  # month -> (mean, sd_sample) fields only
    used_paired, used_wc = {}, {}
    # R8c #1: follow kind == "zero", not the literal cond_id; record every
    # zero condition's real name and whether it was actually compared
    zero_cond_ids = sorted(cid for cid in man["cond_order"]
                           if str(man["conds"][cid].get("kind")) == "zero")
    zero_check = {"has_zero_condition": bool(zero_cond_ids),
                  "zero_cond_ids": zero_cond_ids,
                  "conditions_checked": [],
                  "per_condition": {},
                  "status": "not_checked", "max_abs_diff": None, "where": None,
                  "n_block_pairs": 0,
                  "scope": "max |zero - base| over every sample, variable "
                           "and pixel of every complete (zero, base) block "
                           "of every kind == 'zero' condition (audit R8 #7, "
                           "R8c #1)"}

    sink_samples = CsvSink(out_path("samples.csv"), SAMPLES_COLS)
    sink_pm = CsvSink(out_path("paired_monthly.csv"), PAIRED_MONTHLY_COLS)
    sink_pb = CsvSink(out_path("paired_blocks.csv"), PAIRED_BLOCKS_COLS)
    sink_wm = CsvSink(out_path("wc_monthly.csv"), WC_MONTHLY_COLS)
    sink_wb = CsvSink(out_path("wc_blocks.csv"), WC_BLOCKS_COLS)
    planned_files += [f"samples{suffix}.csv", f"paired_monthly{suffix}.csv",
                      f"paired_blocks{suffix}.csv", f"wc_monthly{suffix}.csv",
                      f"wc_blocks{suffix}.csv"]

    def write_samples(cid, month, block, u, x_reg):
        for k in range(bs):
            for iv, var in enumerate(out_variables):
                for ir, reg in enumerate(region_names):
                    sink_samples.row(cid, month, block, k, block * bs + k,
                                     u["times"][k], int(u["seeds"][k]), var, reg,
                                     fnum(x_reg[k, iv, ir]))

    def write_block_rows(sink, key, month, block, value):
        for iv, var in enumerate(out_variables):
            for ir, reg in enumerate(region_names):
                sink.row(key, month, block, var, reg, fnum(value[iv, ir]))

    def finish_id(key, month, acc, sink, monthly, tag):
        n, mean, se, sd = acc.stats()
        for iv, var in enumerate(out_variables):
            for ir, reg in enumerate(region_names):
                sink.row(key, month, var, reg, n, fnum(mean[iv, ir]),
                         fnum(se[iv, ir]), fnum(sd[iv, ir]))
        monthly.setdefault(key, {})[month] = (n, mean, se)
        _n, fmean, fse = block_monthly_stats(acc.fields)
        np.savez(os.path.join(scratch, f"{tag}_m{month:02d}.npz"),
                 mean=fmean.astype(np.float32), se=fse.astype(np.float32),
                 n_blocks=np.int64(n))

    def track_zero(cond_id, month, block, d):
        """Accumulate max |zero - base| over samples/vars/pixels (R8 #7).

        R8c #1: the maximum is taken on the flattened array and located with
        np.unravel_index, so the recorded (sample, variable, pixel) IS the
        argmax position -- the old divmod chain decoded the flat index as
        sample*alpha+var and could read 0 where the true max was, or index
        out of bounds."""
        absv = np.abs(d)
        k, iv, pix = (int(v) for v in np.unravel_index(int(np.argmax(absv)),
                                                       absv.shape))
        val = float(absv[k, iv, pix])
        zero_check["n_block_pairs"] += 1
        per = zero_check["per_condition"].setdefault(
            cond_id, {"n_block_pairs": 0, "max_abs_diff": 0.0})
        per["n_block_pairs"] += 1
        per["max_abs_diff"] = max(per["max_abs_diff"], val)
        if zero_check["max_abs_diff"] is None or val > zero_check["max_abs_diff"]:
            zero_check["max_abs_diff"] = val
            zero_check["where"] = {"cond_id": cond_id, "month": month,
                                   "block": block, "k": k,
                                   "var": out_variables[iv], "pixel": pix}

    def cond_block(cid, month, block, base_x):
        """Validated condition unit of one block: (u, x, x_reg, d) or None."""
        path = unit_path(run_dir, cid, month, block)
        if not os.path.exists(path):
            return None
        u = load_unit(path, cid, month, block, man, ident, time_table,
                      counters, state)
        x = u["fields"].astype("float64")
        x, _ = extend_variables(x, man["variables"])
        x_reg = region_means(x, masks, region_names)
        write_samples(cid, month, block, u, x_reg)
        d = None if base_x is None else x - base_x
        return u, x, x_reg, d

    iv_sst = out_variables.index("sst") if "sst" in out_variables else None
    sstf_acc = {pid: [] for pid in sstf_targets if iv_sst is not None}

    for month in months:
        base_x, base_reg = {}, {}
        base_samples = []
        for block in range(n_blocks):
            path = unit_path(run_dir, "base", month, block)
            if not os.path.exists(path):
                continue
            u = load_unit(path, "base", month, block, man, ident, time_table,
                          counters, state)
            x = u["fields"].astype("float64")
            x, _ = extend_variables(x, man["variables"])
            base_x[block] = x
            base_reg[block] = region_means(x, masks, region_names)
            write_samples("base", month, block, u, base_reg[block])
            base_samples.append(base_reg[block])
        if base_x:
            base_samples_all = np.concatenate(
                [base_x[b] for b in sorted(base_x)], axis=0)
            base_monthly[month] = (
                base_samples_all.mean(axis=0), sd_of_samples(base_samples_all))
            np.savez(os.path.join(scratch, f"base_m{month:02d}.npz"),
                     mean=base_monthly[month][0].astype(np.float32),
                     sd_sample=base_monthly[month][1].astype(np.float32),
                     n_samples=np.int64(base_samples_all.shape[0]))

        def add_single(cid):
            acc = MonthAcc()
            for block in range(n_blocks):
                got = cond_block(cid, month, block, base_x.get(block))
                if got is None or got[3] is None:
                    continue
                _u, _x, x_reg, d = got
                if str(man["conds"][cid].get("kind")) == "zero":
                    track_zero(cid, month, block, d)
                dreg = x_reg - base_reg[block]
                acc.add(dreg.mean(axis=0), d.mean(axis=0), dreg)
                write_block_rows(sink_pb, cid, month, block, dreg.mean(axis=0))
                used_paired.setdefault(cid, {}).setdefault(month, 0)
                used_paired[cid][month] += 1
            if acc.blocks:
                finish_id(cid, month, acc, sink_pm, monthly_paired, cid)

        for cid in singles:
            add_single(cid)

        for pid, cid_w, cid_c in pairs:
            accw, accs = MonthAcc(), {cid_w: MonthAcc(), cid_c: MonthAcc()}
            for block in range(n_blocks):
                gw = cond_block(cid_w, month, block, base_x.get(block))
                gc = cond_block(cid_c, month, block, base_x.get(block))
                for cid, got in ((cid_w, gw), (cid_c, gc)):
                    if got is not None and got[3] is not None:
                        _u, _x, x_reg, d = got
                        dreg = x_reg - base_reg[block]
                        accs[cid].add(dreg.mean(axis=0), d.mean(axis=0), dreg)
                        write_block_rows(sink_pb, cid, month, block,
                                         dreg.mean(axis=0))
                        used_paired.setdefault(cid, {}).setdefault(month, 0)
                        used_paired[cid][month] += 1
                if gw is not None and gc is not None:
                    e = gw[1] - gc[1]
                    ereg = gw[2] - gc[2]
                    accw.add(ereg.mean(axis=0), e.mean(axis=0), ereg)
                    write_block_rows(sink_wb, pid, month, block,
                                     ereg.mean(axis=0))
                    used_wc.setdefault(pid, {}).setdefault(month, 0)
                    used_wc[pid][month] += 1
                    if pid in sstf_acc:
                        tgt = sstf_targets[pid]
                        sstf_acc[pid].append(
                            (month, block, e.mean(axis=0)[iv_sst][tgt["foot"]]))
            for cid in (cid_w, cid_c):
                if accs[cid].blocks:
                    finish_id(cid, month, accs[cid], sink_pm, monthly_paired, cid)
            if accw.blocks:
                finish_id(pid, month, accw, sink_wm, monthly_wc, f"wc_{pid}")
        print(f"month {month:02d}: {len(base_x)} base blocks, "
              f"{len(singles)} single + {len(pairs)} paired conditions")

    for sink in (sink_samples, sink_pm, sink_pb, sink_wm, sink_wb):
        sink.close()

    miss_seasons = seasons_missing_months(months)
    if miss_seasons:
        print("NOTE: " + missing_seasons_note(miss_seasons))

    if zero_check["has_zero_condition"]:
        zero_check["conditions_checked"] = sorted(
            c for c, v in zero_check["per_condition"].items()
            if v["n_block_pairs"])
        unchecked = [c for c in zero_check["zero_cond_ids"]
                     if c not in set(zero_check["conditions_checked"])]
        if zero_check["n_block_pairs"] > 0:
            zero_check["status"] = "pass" if zero_check["max_abs_diff"] == 0.0 \
                else "fail"
            if unchecked:
                zero_check["note"] = ("no complete (zero, base) block pair "
                                      "for: " + ", ".join(unchecked))
        else:
            zero_check["note"] = ("zero condition(s) present but no complete "
                                  "(zero, base) block pair was read: "
                                  + ", ".join(unchecked))
    else:
        zero_check["note"] = "no kind == 'zero' condition in the run manifest"

    # ---- conditions.csv (integrals from the hash-verified files / audit)
    # R8c #9: a patch_amp condition whose record left the geometry columns
    # null gets them from the standard kind='patch' record of the SAME
    # patch_id (its centre is that patch's centre); patch_sum pairs have no
    # single centre and stay empty
    std_geom = {}
    for cid in man["cond_order"]:
        rec = man["conds"][cid]
        if str(rec["kind"]) == "patch" and rec.get("patch_id") \
                and rec.get("lat_c") is not None:
            std_geom.setdefault(str(rec["patch_id"]), rec)
    with open(out_path("conditions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CONDITIONS_COLS)
        for cid in man["cond_order"]:
            rec = man["conds"][cid]
            if str(rec["kind"]) == "patch_amp" and rec.get("lat_c") is None \
                    and str(rec.get("patch_id") or "") in std_geom:
                rec = dict(rec)
                src = std_geom[str(rec["patch_id"])]
                for key in ("lat_c", "lon_c", "dlat_full", "dlon_full",
                            "basin"):
                    if rec.get(key) is None:
                        rec[key] = src.get(key)
            integral = integrals_1deg.get(cid, 0.0)
            hpx = 0.0 if cid == "base" else audit[cid]["integral_hpx_K_km2"]
            members = rec.get("members")
            w.writerow([
                cid, rec["kind"], rec.get("pair_id") or "",
                rec.get("patch_id") or "",
                "|".join(str(m) for m in members) if members else "",
                fnum(rec.get("amp")), fnum(rec.get("lat_c")),
                fnum(rec.get("lon_c")), fnum(rec.get("dlat_full")),
                fnum(rec.get("dlon_full")), rec.get("basin") or "",
                rec.get("region") or "", rec["dsst_sha256"],
                rec.get("mask_sha256") or "", fnum(rec.get("ocean_mean_dsst_K")),
                fnum(integral), fnum(hpx)])
    planned_files.append(f"conditions{suffix}.csv")

    # ---- seasonal tables
    def write_seasonal(monthly, fname, cols):
        with open(out_path(fname), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for key in sorted(monthly):
                md = monthly[key]
                for season, needed in SEASONS:
                    if not all(m in md for m in needed):
                        continue
                    mean, se = season_combine([md[m][1] for m in needed],
                                              [md[m][2] for m in needed], needed)
                    n_tot = sum(md[m][0] for m in needed)
                    for iv, var in enumerate(out_variables):
                        for ir, reg in enumerate(region_names):
                            w.writerow([key, season, var, reg, len(needed),
                                        n_tot, fnum(mean[iv, ir]),
                                        fnum(se[iv, ir])])
        planned_files.append(f"{os.path.splitext(fname)[0]}{suffix}.csv")

    write_seasonal(monthly_paired, "paired_seasonal.csv", PAIRED_SEASONAL_COLS)
    write_seasonal(monthly_wc, "wc_seasonal.csv", WC_SEASONAL_COLS)

    # ---- fields npz
    seasons_arr = np.array(SEASON_ORDER, dtype="<U3")
    variables_arr = np.array(out_variables, dtype="<U16")
    fields_files = []

    def combine_fields(tag, out_file, se_key="se"):
        out = np.full((len(SEASONS), n_var_out, NPIX), np.nan)
        extra = np.full_like(out, np.nan)
        for si, (_s, needed) in enumerate(SEASONS):
            per_month = {}
            for m in needed:
                p = os.path.join(scratch, f"{tag}_m{m:02d}.npz")
                if os.path.exists(p):
                    with np.load(p) as z:
                        per_month[m] = (z["mean"].astype("float64"),
                                        z[se_key].astype("float64"),
                                        int(z["n_samples"]) if "n_samples" in z
                                        else 0)
            if not all(m in per_month for m in needed):
                continue
            if se_key == "sd_sample":        # base: pooled per-sample sd
                ns = np.array([per_month[m][2] for m in needed], dtype="float64")
                mean_pw = np.tensordot(ns, np.stack([per_month[m][0]
                                                     for m in needed]), 1) / ns.sum()
                ss = np.tensordot(ns - 1.0,
                                  np.stack([np.square(per_month[m][1])
                                            for m in needed]), 1) + np.tensordot(
                                    ns, np.stack([np.square(per_month[m][0])
                                                  for m in needed]), 1)
                n_tot = float(ns.sum())
                out[si] = np.tensordot(season_weight(needed),
                                       np.stack([per_month[m][0]
                                                 for m in needed]), 1)
                extra[si] = np.sqrt(np.maximum(
                    (ss - n_tot * np.square(mean_pw)) / (n_tot - 1.0), 0.0))
            else:
                out[si], extra[si] = season_combine(
                    [per_month[m][0] for m in needed],
                    [per_month[m][1] for m in needed], needed)
        np.savez(out_file, seasons=seasons_arr, variables=variables_arr,
                 mean=out.astype(np.float32), **{se_key: extra.astype(np.float32)})
        fields_files.append(os.path.relpath(out_file, staging))

    combine_fields("base", out_path("fields_base.npz"), se_key="sd_sample")
    for cid in monthly_paired:
        combine_fields(cid, out_path(os.path.join("fields", f"{cid}.npz")))
    for pid in monthly_wc:
        combine_fields(f"wc_{pid}", out_path(os.path.join("fields_wc",
                                                          f"{pid}.npz")))

    # ---- per-block sst footprint fields for the SST-following diagnostic
    for pid, vals in sstf_acc.items():
        if not vals:
            continue
        tgt = sstf_targets[pid]
        months_seen = sorted({m for m, _b, _v in vals})
        n_bmax = max(Counter(m for m, _b, _v in vals).values())
        blocks = np.full((len(months_seen), n_bmax), -1, dtype=np.int64)
        e_arr = np.full((len(months_seen), n_bmax, tgt["x"].size), np.nan,
                        dtype=np.float32)
        for month, block, v in vals:
            im = months_seen.index(month)
            jb = int(np.argmax(blocks[im] == -1))
            blocks[im, jb] = block
            e_arr[im, jb] = v.astype(np.float32)
        out_file = out_path(os.path.join("sst_following_blocks", f"{pid}.npz"))
        np.savez(out_file,
                 months=np.array(months_seen, dtype=np.int64),
                 blocks=blocks, e_sst_foot=e_arr, x_foot=tgt["x"],
                 foot_mask=tgt["foot"], n_pix=np.int64(tgt["foot"].sum()),
                 dsst_sha256_w=tgt["sha_w"], dsst_sha256_c=tgt["sha_c"],
                 exploratory=np.bool_(exploratory))
        fields_files.append(os.path.relpath(out_file, staging))
    planned_files += fields_files
    shutil.rmtree(scratch, ignore_errors=True)

    checks = {name: {"units_checked": n} for name, n in counters.items()}
    checks["time_table_matches_recomputed"] = {
        "time_seed": ident["time_seed"], "algorithm": TIME_ALGORITHM,
        "months": months, "n_blocks": n_blocks}
    checks["identity_payload_digest_recomputed"] = {
        "identity_sha256": ident["identity_sha256"],
        "rule": "sha256 of json.dumps(payload, sort_keys=True, "
                "separators=(',', ':')) (audit R8 #1)"}
    checks["payload_immutable_fields_match_manifest"] = {
        "fields": ["months", "variables", "block_size", "carrier_year"]}
    checks["input_files_hash_verified"] = {
        k: v["sha256"] for k, v in input_prov.items()}
    checks["hpx_mask_rederived_from_1deg"] = {"pixels": NPIX, "rule":
                                              "containing 1-deg cell (s5)"}
    checks["dsst_files_hash_verified"] = {
        "files": n_dsst_files,
        "checks": ["sha256 vs condition record", "canonical 1-deg grid",
                   "finite", "float64", "exactly zero on land"]}
    checks["seeds_match_formula"] = {
        "formula": "seed_k = seed_base + 10000*month + 10*block + k"}
    checks["condition_audit_consistent"] = audit_summary
    checks["no_duplicate_keys"] = {"duplicate_cond_records": [],
                                   "unexpected_unit_files": unexpected}
    nan_se = sorted({f"{key} m{m:02d}" for key, md in
                     list(monthly_paired.items()) + list(monthly_wc.items())
                     for m, (n, _mn, _se) in md.items() if n < 2})
    log = {
        "tool": "sst_patch/reduce_runs.py",
        "interface": "INTERFACE.md v2 s7 + s8 reading side",
        "code_sha256": CODE_SHA256,
        "run_dir": os.path.abspath(run_dir),
        "geometry": input_prov["geometry"]["path"],
        "geometry_sha256": input_prov["geometry"]["sha256"],
        "ocean_mask_hpx": input_prov["ocean_mask_hpx"]["path"],
        "ocean_mask_hpx_sha256": input_prov["ocean_mask_hpx"]["sha256"],
        "ocean_mask_1deg": input_prov["ocean_mask_1deg"]["path"],
        "ocean_mask_1deg_sha256": input_prov["ocean_mask_1deg"]["sha256"],
        "run_name": man["run_name"],
        "identity": {k: ident[k] for k in
                     ("identity_sha256", "modality", "model", "checkpoints",
                      "carrier_year", "base_state", "sampler_steps", "time_seed",
                      "seed_base", "sampling_path")},
        "months": months, "n_blocks": n_blocks, "block_size": bs,
        "variables": out_variables,
        "derived_variables": [v for v in out_variables
                              if v not in man["variables"]],
        "regions": region_names, "seasons": SEASON_ORDER,
        "seasons_missing_months": miss_seasons,
        "season_weights": "calendar days of the carrier year 2001 "
                          "(w_m = D_m / sum D)",
        "units_expected": len(expected),
        "units_expected_manifest": man["units_expected"],
        "units_found": len(expected) - len(missing),
        "units_missing": [f"{c} m{m:02d} b{b:03d}" for c, m, b in missing],
        "unexpected_unit_files": unexpected,
        "allow_incomplete": bool(allow_incomplete),
        "exploratory": exploratory,
        "output_suffix": suffix,
        "zero_check": zero_check,
        "sst_following_blocks": {
            "pairs": sorted(sstf_acc),
            "footprint_rule": "pixels with |dSST of the warm arm| >= 1 K "
                              "(single arm), containing-cell mapping of the "
                              "hash-verified dSST files (audit R8 #8)"},
        "blocks_used_paired": {k: {str(m): n for m, n in v.items()}
                               for k, v in used_paired.items()},
        "blocks_used_wc": {k: {str(m): n for m, n in v.items()}
                           for k, v in used_wc.items()},
        "units_read": sorted(state["units_read"]),
        "n_units_read": len(state["units_read"]),
        "months_with_single_block_se_nan": nan_se,
        "note_single_block_se": ("monthly se = NaN where n_blocks < 2 (sd of one "
                                 "block is undefined); listed in "
                                 "months_with_single_block_se_nan"),
        **({"note_missing_seasons": missing_seasons_note(miss_seasons)}
           if miss_seasons else {}),
        "checks": checks,
        "timings_s": timings,
        "peak_rss_mb": ru_maxrss_mb(),
        "seconds": round(time.time() - t0, 2),
    }
    return log, planned_files, state


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--geometry", required=True, help="hpx_geometry.npz")
    ap.add_argument("--ocean-mask-hpx", required=True,
                    help="hpx_ocean_mask.npz (mandatory in INTERFACE v2 s5)")
    ap.add_argument("--ocean-mask-1deg", default=None,
                    help="frozen 1-deg ocean mask NetCDF (the HEALPix mask is "
                         "re-derived from it; default: identity payload "
                         "inputs, else <run-dir>/ocean_mask_1deg.nc)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="pair by sample-key intersection when units are "
                         "missing; outputs are then marked _EXPLORATORY "
                         "(default: error on any missing unit)")
    args = ap.parse_args(argv)
    try:
        log = reduce_run(args.run_dir, args.geometry, args.ocean_mask_hpx,
                         args.out_dir, args.allow_incomplete,
                         args.ocean_mask_1deg)
    except ReduceError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"reduced {log['units_found']}/{log['units_expected']} units -> "
          f"{args.out_dir} in {log['seconds']} s"
          + (" [EXPLORATORY]" if log["exploratory"] else "")
          + f"; zero-perturbation check: {log['zero_check']['status']}")
    if log.get("note_missing_seasons"):
        print("NOTE: " + log["note_missing_seasons"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
