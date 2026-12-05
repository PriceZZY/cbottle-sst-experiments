#!/usr/bin/env python3
"""Barsugli et al. (2006) sensitivity analysis on reduce_runs.py v2 outputs.

Order of operations (audit R6 #11): the sensitivity tables, warm/cold split,
noise report and all check quantities are written unconditionally first;
smoothing is an optional later step whose failure affects nothing before it.

All internal computation is in physical units (t850 K, tpf mm day-1 after a
single conversion at read time, radiation W m-2; integrals K km2).  The 10^-9
scaling of the paper's figures exists only in explicitly labelled display
columns (`*_1e9`) and in the figures -- it never feeds back into any
computation (audit R6 #13, R8 #16: noise_rows reads the physical S/SE).

R8 rework implemented here:
  #2  the exploratory state and the reduce batch are determined ONCE from
      reduce_log.json / MANIFEST.json; every input file is then addressed by
      its exact (suffixed) name -- there is no per-file fallback, so a stale
      formal table left in the directory can never be read by mistake.  The
      state propagates to every output file name (_EXPLORATORY), NPZ, the
      analysis log and every figure.
  #3  the whole output set is written to <out>.staging_<utc>, self-checked,
      described by MANIFEST.json (batch id, upstream reduce batch, code
      sha256, parameters, per-file sha256) and published by an atomic rename.
  #4  amplitude dependence and additivity are computed per month on the
      COMMON blocks, then combined with calendar-day weights; the amplitude
      ratio is the ratio of the two seasonal sensitivities, its SE from a
      common-block bootstrap (shared draw indices).
  #5  smoothing works on S/SE divided by a fixed reference scale (median |S|
      of the panel, logged); the lambda search is dimensionless.
  #6  the split-half selection is month-stratified and synchronised across
      patches; each half of each month needs >= 2 blocks, the number of valid
      splits is recorded, and < 5 valid splits (or all fits failed) skips
      smoothing with the reason logged, together with per-lambda valid score
      counts and errors.
  #8  the SST-following diagnostic regresses the warm-minus-cold sst response
      on the prescribed warm-minus-cold dSST over the single-arm |dSST| >= 1 K
      footprint (both taken from the reducer's hash-verified dSST reads,
      sst_following_blocks/*.npz), through the origin, with a block-bootstrap
      SE and a spatial R^2.
  #9  formal (non-exploratory) mode rejects ragged block keys outright;
      exploratory mode uses per-month common key sets for the point estimate
      AND the bootstrap alike -- no truncation by array length, no clipping.
      G4r5: the warm/cold pattern correlation takes that literally -- its
      joint sample is the per-month intersection over ALL participating
      patches and BOTH their arms (whole-group common keys); a month with
      fewer than 2 common blocks does not participate (recorded in the log
      and the table); formal mode keeps the reducer-table point estimate and
      asserts its sample IS the common sample, so complete-data results stay
      bitwise identical to the pre-G4r5 output.
  #10 SEs are classified (finite positive / zero / not estimable); SNR is NaN
      when the SE is not estimable, never infinity.
  #11 the "main" statistics (fig9 selection, warm/cold correlation) use only
      the standard kind='patch', |amp|=2 pairs; the other kinds get their own
      tables and the used pair_id list is written out.
  #15 stage timings + peak RSS in the log; block tables are indexed; the
      bootstrap runs season by season and releases its replicates.

G4r4 rework (real-machine data): a run over a subset of months (e.g. the
acceptance run over January and July) has no complete season; seasons
without data are then skipped everywhere with the note "missing month(s),
season not computed" recorded in analysis_log.json and the batch MANIFEST
(the uniform-response table is written header-only with the note instead of
raising AnalysisError; a season that IS computed but lacks its ocn/lnd rows
remains an error).

G4r5 rework (exploratory warm/cold correlation, closes audit R8 #9 for the
correlation): the joint sample of one correlation group is the whole-group
common per-month block-key set -- the intersection over every participating
patch and both its arms.  Point estimate and bootstrap interval are computed
on exactly that sample with one synchronized DrawCache draw set; a month
whose intersection holds fewer than 2 blocks does not participate (the
seasonal weights renormalise over the participating months), the drop is
recorded in analysis_log.json and the table carries months_used /
common_blocks_per_month / n_common_blocks / pair_ids.  The other
cross-condition joint statistics (amplitude dependence, additivity,
smoothing) already draw on the common keys of exactly the conditions they
need; bootstrap_se.csv is per-condition and rightly uses each condition's
own keys.

R8c rework:
  #2  after a month is dropped from a correlation group, each arm's data
      rows are selected per KEPT month (the old full-season index shifted
      every read onto another month's rows when the first or middle month
      was dropped);
  #3  any participating month with fewer than 2 common blocks marks the
      derived uncertainties 'not estimable' (warm/cold interval, amplitude
      ratio/diff SEs, every bootstrap SE) -- point estimates stay as
      descriptive values, the reason and the affected rows / patches /
      groups go to analysis_log.json, and an SE_state column carries the
      state into every table;
  #4  the sst_following npz is hash-verified against the reduce batch
      MANIFEST like every other input;
  #5  the smoothing bootstrap reports successes, failures and reasons
      (n_boot_reps counts SUCCESSES); too few valid replicates is
      'uncertainty_nonestimable', never 'ok';
  #6  the smoothed npz address is recorded in the analysis log and batch
      (the file name is unsuffixed; consumers resolve it from the manifest,
      never by building a suffixed name);
  #9  a patch_amp pair whose conditions.csv row left the geometry columns
      empty gets its centre through patch_id from the standard +/-2 K twin.


Library usable as `import barsugli_analysis`; CLI:
  barsugli_analysis.py --reduce-dir D --out-dir O [--geometry G]
      [--bootstrap-B 1000] [--bootstrap-seed 20260919]
      [--smooth-boot-n 200] [--no-smooth]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import resource
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
from scipy.interpolate import RBFInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reduce_runs as rr  # noqa: E402

TPF_CONV = 86400.0            # kg m-2 s-1 -> mm day-1, applied once at read
# G4r6: every variable that can reach a figure has a display unit (never an
# empty "[]"); sic is a dimensionless fraction (unit "1"), the geopotential /
# wind fields stay "model units" until their native units are verified.
UNIT_DISPLAY = {"t850": "K", "t2m": "K", "tpf": "mm day-1", "sst": "K",
                "rsut": "W m-2", "rlut": "W m-2", "rsds": "W m-2",
                "rtnet_rel": "W m-2", "z500": "model units",
                "z200": "model units", "u200": "model units", "msl": "Pa",
                "tcwv": "kg m-2", "sic": "1"}
MAIN_SEASONS = ("DJF", "JJA", "ANN")
SMOOTH_VARS = ("t850", "tpf")
MIN_PATCHES_SMOOTH = 10        # audit R6 #11: skip below this point count
MAX_DIST_DEG = 20.0            # display range limit (not "no extrapolation")
SPLITS = 20                    # split-half repetitions for the lambda choice
MIN_VALID_SPLITS = 5           # audit R8 #6: fewer -> smoothing is skipped
MIN_HALF_BLOCKS = 2            # each half of each month needs >= 2 blocks
MAIN_AMP_K = 2.0               # the standard patch amplitude of the main set
CODE_SHA256 = hashlib.sha256(
    open(os.path.abspath(__file__), "rb").read()).hexdigest()
SE_STATE_ESTIMABLE, SE_STATE_ZERO, SE_STATE_NONEST = (
    "estimable", "zero", "nonestimable")
PAIR_KIND_LABEL = {"patch": "+/-2 K patch", "patch_amp": "+/-1 K patch",
                   "patch_sum": "two-patch sum", "uniform": "uniform ocean"}

SENS_COLS = ["pair_id", "pair_kind", "patch_id", "members", "lat_c", "lon_c",
             "basin", "region_text", "season", "var", "region", "n_months",
             "n_blocks_total", "blocks_per_month", "mean_wc", "se_wc",
             "SE_state", "I_w", "I_c",
             "denom", "S", "SE", "S_over_SE", "S_hpx", "SE_hpx",
             "S_hpx_rel_diff", "unit_display", "S_1e9", "SE_1e9", "S_hpx_1e9"]
WC_COLS = ["pair_id", "cond_id", "arm", "pair_kind", "patch_id", "lat_c",
           "lon_c", "basin", "season", "var", "region", "n_blocks_total",
           "I_arm", "S_arm", "SE_arm", "SE_state", "S_over_SE",
           "unit_display", "S_arm_1e9", "SE_arm_1e9"]
CORR_COLS = ["season", "var", "region", "n_patches", "r", "boot_lo95",
             "boot_hi95", "rms_S_w", "rms_S_c", "ratio_cold_warm",
             "months_used", "common_blocks_per_month", "n_common_blocks",
             "pair_ids", "SE_state"]
CORRX_COLS = ["pair_kind"] + CORR_COLS
NOISE_COLS = ["pair_id", "season", "var", "S", "SE", "SE_state", "SNR",
              "n_blocks_per_month", "n_blocks_needed_snr3"]
ZERO_COLS = ["status", "max_abs_diff", "cond_id", "month", "block", "k",
             "var", "pixel", "n_block_pairs", "note"]
UNIF_COLS = ["pair_id", "scope", "cond_id", "amp", "season", "var", "region",
             "resp_per_K", "se", "n_blocks_total"]
AMP_COLS = ["patch_id", "pair_a2", "pair_a1", "season", "var", "region",
            "S_a2", "S_a1", "ratio", "ratio_se", "diff", "diff_se",
            "n_blocks", "S_a2_1e9", "S_a1_1e9", "diff_1e9", "SE_state"]
ADD_COLS = ["pair_id", "members", "season", "var", "region", "mean", "se",
            "n_blocks", "blocks_per_month"]
SSTF_COLS = ["pair_id", "season", "n_pix", "mean_dsst_K", "mean_e_sst_K",
             "slope", "se_boot", "r_space", "n_months", "n_blocks_total",
             "intercept", "SE_state"]
BOOT_COLS = ["quantity", "id", "season", "var", "region", "S", "se_analytic",
             "se_boot", "ratio_boot_over_analytic", "SE_state"]
MAINPAIR_COLS = ["pair_id", "kind", "patch_id", "lat_c", "lon_c"]

SMOOTH_NOTE = ("smoothed: thin-plate RBF on the sphere embedding; lambda "
               "dimensionless after dividing S and SE by a fixed reference "
               "scale; lambda from a month-stratified split-half predictive "
               "check across blocks; a visualisation approximation, not a "
               "claim that only robust features remain")
SSTF_INTERCEPT_NOTE = (
    "regression through the origin: the intercept is fixed at 0 by "
    "construction (e_sst is a warm-minus-cold paired difference, which is 0 "
    "for zero forcing); it is not estimated")
# R8c #3: any participating month with fewer than 2 common blocks makes the
# spread of a block-resampling statistic uninformative (resampling can only
# repeat the same block); the point estimates stay as descriptive values
NONEST_REASON = (
    "a participating month has fewer than 2 common blocks: resampling can "
    "only repeat that block, so the bootstrap spread of the statistic is "
    "not estimable (R8c #3); the point estimate is kept as a descriptive "
    "value")


class AnalysisError(Exception):
    """Fatal input problem (missing mandatory quantity)."""


# ------------------------------------------------------------------ helpers

def read_table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    if x is None:
        return ""
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return repr(x)


def num(row, key):
    v = row.get(key, "")
    if v in ("", None):
        return float("nan")
    return float(v)


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def read_converted(path, value_keys):
    """Read a reduce csv and convert tpf to mm day-1 exactly once: every value
    column is multiplied by 86400 on tpf rows (means and SEs together)."""
    out = []
    for row in read_table(path):
        conv = TPF_CONV if row.get("var") == "tpf" else 1.0
        for key in value_keys:
            if row.get(key) not in ("", None):
                row[key] = repr(float(row[key]) * conv)
        out.append(row)
    return out


def unit_display(var):
    return f"1e-9 {UNIT_DISPLAY.get(var, var)} (K km^2)^-1"


def pearson_r(x, y):
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0.0 or np.ptp(y[ok]) == 0.0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def se_state_of(se, n_per_month):
    """'estimable' / 'zero' / 'nonestimable' (audit R8 #10)."""
    if not math.isfinite(se):
        return SE_STATE_NONEST
    if any(n < 2 for n in n_per_month):
        return SE_STATE_NONEST
    return SE_STATE_ZERO if se == 0.0 else SE_STATE_ESTIMABLE


def snr_of(s, se, state):
    """|S|/SE, but NaN whenever the SE is not estimable (audit R8 #10)."""
    if state == SE_STATE_NONEST:
        return float("nan")
    if state == SE_STATE_ZERO:
        return 0.0 if s == 0.0 else float("inf")
    return abs(s) / se


def caption_info(reduce_log):
    """Figure/table caption facts from the identity payload (audit R8 #13:
    model name + label + checkpoint name; the run name is never used)."""
    ident = reduce_log.get("identity", {})
    model = ident.get("model")
    if not model:
        ckpts = ident.get("checkpoints") or []
        model = os.path.dirname(ckpts[0]) if ckpts else None
    base = ident.get("base_state") or {}
    if isinstance(base, dict):
        base_txt = str(base.get("kind", "base state"))
        if base.get("clim_years"):
            base_txt += f" {base['clim_years'][0]}-{base['clim_years'][-1]}"
        elif base.get("sst_year"):
            base_txt += f" {base['sst_year']}"
    else:
        base_txt = str(base)
    ckpt = ident.get("checkpoints") or []
    ckpt_txt = os.path.basename(ckpt[-1]) if ckpt else "checkpoint?"
    return {"model": str(model or "model?"),
            "modality": str(ident.get("modality") or "label?"),
            "checkpoint": ckpt_txt,
            "base": base_txt,
            "year": str(ident.get("carrier_year", "?"))}


def ru_maxrss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1048576.0 if sys.platform == "darwin" else 1024.0), 1)


def utc_compact():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_batch_manifest(directory, stage):
    """Fail-closed load of a published batch MANIFEST (audit R8 #3)."""
    path = os.path.join(directory, "MANIFEST.json")
    if not os.path.exists(path):
        raise AnalysisError(
            f"{directory}: no MANIFEST.json -- the output is incomplete, "
            f"mixed or pre-R8; re-run {stage} before consuming it")
    with open(path) as f:
        man = json.load(f)
    if man.get("stage") != stage or not man.get("complete"):
        raise AnalysisError(f"{path}: not a complete '{stage}' manifest")
    return man


def verify_batch_files(directory, manifest, relnames, what):
    for rel in relnames:
        entry = manifest.get("files", {}).get(rel)
        full = os.path.join(directory, rel.replace("/", os.sep))
        if entry is None or not os.path.exists(full):
            raise AnalysisError(f"{what}: {full} is not listed in the batch "
                                f"MANIFEST or is missing")
        got = rr.sha256_file(full)
        if got != entry["sha256"]:
            raise AnalysisError(f"{what}: {full} sha256 {got} != batch "
                                f"MANIFEST {entry['sha256']}")


# ------------------------------------------------- common-key block algebra

class DrawCache:
    """Deterministic block-bootstrap draws, keyed by the exact per-month key
    sets (audit R8 #9): the same key sets always share the same indices, so
    joint quantities use one synchronized resample."""

    def __init__(self, B, seed):
        self.B, self.seed, self._cache = B, seed, {}

    def draws(self, keys_per_month):
        key = tuple(tuple(sorted(k)) for k in keys_per_month)
        if key not in self._cache:
            h = hashlib.sha256()
            h.update(str(self.seed).encode("utf-8"))
            h.update(repr(key).encode("utf-8"))
            rng = np.random.default_rng(int(h.hexdigest()[:16], 16))
            self._cache[key] = [rng.integers(0, len(k), size=(self.B, len(k)))
                                for k in keys_per_month]
        return self._cache[key]


def seasonal_from_monthly(means, ses, months):
    """Day-weighted seasonal mean/SE from per-month (mean, se) pairs."""
    return rr.season_combine(means, ses, months)


def monthly_stats(values):
    """(mean, se) of one month's common-block values; se NaN when n < 2."""
    a = np.asarray(values, dtype="float64")
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size < 2:
        return float(a[0]), float("nan")
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size))


def season_block_stats(arr_list, months):
    """(seasonal mean, seasonal SE, n_per_month) from a list over months of
    1-D common-block value arrays (audit R8 #4)."""
    ms = [monthly_stats(a) for a in arr_list]
    n_per = [int(a.size) for a in arr_list]
    if any(m is None for m, _s in ms):
        return float("nan"), float("nan"), n_per
    mean, se = seasonal_from_monthly([m for m, _s in ms], [s for _m, s in ms],
                                     months)
    return float(mean), float(se), n_per


def boot_seasonal(arr_list, months, draws):
    """(B,) seasonal values for bootstrap index arrays `draws` (one (B, n)
    positional array per month, aligned with arr_list)."""
    w = rr.season_weight(months)
    out = np.zeros(draws[0].shape[0])
    for a, d, wm in zip(arr_list, draws, w):
        vals = np.asarray(a, dtype="float64")[d]          # (B, n)
        out += wm * vals.mean(axis=1)
    return out


# ------------------------------------------------------- reduce-dir loading

class ReduceData:
    """Everything the analysis needs from one reduce output directory."""

    def __init__(self, reduce_dir):
        self.dir = reduce_dir
        self.batch = load_batch_manifest(reduce_dir, "reduce")
        self._read_files = []            # (relname) verified against the batch
        log_name = "reduce_log.json"
        if not os.path.exists(os.path.join(reduce_dir, log_name)):
            alt = "reduce_log_EXPLORATORY.json"
            if os.path.exists(os.path.join(reduce_dir, alt)):
                log_name = alt
            else:
                raise AnalysisError(f"no reduce_log*.json in {reduce_dir}")
        self._verify(log_name)
        with open(os.path.join(reduce_dir, log_name)) as f:
            self.log = json.load(f)
        # one determination of the exploratory state for the WHOLE run (R8 #2)
        self.exploratory = bool(self.log.get("exploratory"))
        self.suffix = "_EXPLORATORY" if self.exploratory else ""
        if self.log.get("output_suffix", "") != self.suffix:
            raise AnalysisError(
                f"{os.path.join(reduce_dir, log_name)}: output_suffix "
                f"{self.log.get('output_suffix')!r} contradicts exploratory="
                f"{self.exploratory}")
        self.variables = list(self.log["variables"])
        self.var_idx = {v: i for i, v in enumerate(self.variables)}
        self.regions = list(self.log["regions"])
        self.reg_idx = {r: i for i, r in enumerate(self.regions)}
        self.months = [int(m) for m in self.log["months"]]
        self.seasons = list(self.log["seasons"])
        self.seasons_missing_months = rr.seasons_missing_months(self.months)
        self.conds = read_table(self.f("conditions.csv"))
        self.by_cid = {c["cond_id"]: c for c in self.conds}
        self.paired_seasonal = read_converted(self.f("paired_seasonal.csv"),
                                              ("mean", "se", "sd_sample"))
        self.wc_seasonal = read_converted(self.f("wc_seasonal.csv"),
                                          ("mean", "se", "sd_sample"))
        self.wc_monthly = read_converted(self.f("wc_monthly.csv"),
                                         ("mean", "se", "sd_sample"))
        self.paired_blocks = read_converted(self.f("paired_blocks.csv"),
                                            ("value",))
        self.wc_blocks = read_converted(self.f("wc_blocks.csv"), ("value",))
        self._idx_seasonal = {}
        self.pairs = {}                      # pair_id -> warm/cold/kind/...
        for cid, c in self.by_cid.items():
            pid = c.get("pair_id") or ""
            if not pid or cid == "base":
                continue
            self.pairs.setdefault(pid, {})[
                "warm" if num(c, "amp") > 0 else "cold"] = cid
        for pid, d in self.pairs.items():
            if set(d) != {"warm", "cold"}:
                raise AnalysisError(
                    f"pair_id {pid}: needs exactly one warm and one cold "
                    f"condition in conditions.csv, got {sorted(d)}")
            w = self.by_cid[d["warm"]]
            d.update(kind=w["kind"], patch_id=w.get("patch_id") or "",
                     members=w.get("members") or "", lat_c=w.get("lat_c") or "",
                     lon_c=w.get("lon_c") or "", basin=w.get("basin") or "",
                     region_text=w.get("region") or "",
                     amp_w=num(w, "amp"))
        # R8c #9: a +/-1 K (patch_amp) pair whose conditions.csv row left the
        # geometry columns empty sits on the SAME patch as its standard +/-2 K
        # twin -- resolve centre (and basin) through patch_id so tables and
        # figures stop reporting it as having no single patch centre
        std_geom = {d["patch_id"]: d for d in self.pairs.values()
                    if d["kind"] == "patch" and d.get("lat_c")}
        for pid, d in self.pairs.items():
            if d["kind"] == "patch_amp" and not d.get("lat_c") \
                    and d.get("patch_id") in std_geom:
                src = std_geom[d["patch_id"]]
                for key in ("lat_c", "lon_c", "basin"):
                    if not d.get(key):
                        d[key] = src[key]
        self.main_pair_ids = sorted(
            pid for pid, d in self.pairs.items()
            if d["kind"] == "patch" and abs(d["amp_w"]) == MAIN_AMP_K)
        self._blocks_wc = None
        self._blocks_paired = None
        self._season_keys = {}
        if not self.exploratory:
            self._require_uniform_keys()

    # ---- batch-verified, no-fallback file access (audit R8 #2/#3)
    def _verify(self, relname):
        verify_batch_files(self.dir, self.batch, [relname], self.dir)
        self._read_files.append(relname)

    def f(self, name):
        """Exact (suffixed) path of a reduce output; NEVER falls back to the
        other variant (audit R8 #2: a leftover formal table must not be
        read by an exploratory run or vice versa)."""
        root, ext = os.path.splitext(name)
        want = root + self.suffix + ext
        full = os.path.join(self.dir, want)
        if os.path.exists(full):
            self._verify(want)
            return full
        other = root + ("_EXPLORATORY" if not self.suffix else "") + ext
        other_full = os.path.join(self.dir, other)
        raise AnalysisError(
            f"{self.dir}: expected the reduce output {want!r} "
            f"(exploratory={self.exploratory} per reduce_log) but it is "
            f"missing"
            + (f"; a stale {other!r} exists and is NOT used"
               if os.path.exists(other_full) else ""))

    def field_file(self, sub, stem):
        return self.f(os.path.join(sub, f"{stem}.npz"))

    def seasonal(self, table, key, key_value, season, var, region):
        if id(table) not in self._idx_seasonal:
            self._idx_seasonal[id(table)] = {}
        idx = self._idx_seasonal[id(table)]
        want = (key_value, season, var, region)
        if want not in idx:
            idx[want] = next((r for r in table
                              if r[key] == key_value and r["season"] == season
                              and r["var"] == var and r["region"] == region),
                             None)
        return idx[want]

    # ---- block tables, indexed by key sets (audit R8 #15)
    def _block_arrays(self, rows, id_col):
        """id -> {'months': [...], 'keys': {month: sorted keys},
        'arr': (n_months, n_max, n_var, n_reg)} -- arr columns follow
        self.variables / self.regions order, rows follow the month's sorted
        key list, so resampling keys line up across conditions."""
        order = {}
        for r in rows:
            order.setdefault(r[id_col], {}).setdefault(
                int(r["month"]), {})[int(r["block"])] = True
        out = {}
        for key, months in order.items():
            mlist = sorted(months)
            keys = {m: sorted(months[m]) for m in mlist}
            n_max = max(len(k) for k in keys.values())
            arr = np.full((len(mlist), n_max, len(self.variables),
                           len(self.regions)), np.nan)
            pos = {}
            for r in rows:
                if r[id_col] != key:
                    continue
                im = mlist.index(int(r["month"]))
                if im not in pos:
                    pos[im] = {b: j for j, b in enumerate(keys[mlist[im]])}
                arr[im, pos[im][int(r["block"])],
                    self.var_idx[r["var"]], self.reg_idx[r["region"]]] = \
                    num(r, "value")
            out[key] = {"months": mlist, "keys": keys, "arr": arr}
        return out

    def blocks_wc(self):
        if self._blocks_wc is None:
            self._blocks_wc = self._block_arrays(self.wc_blocks, "pair_id")
        return self._blocks_wc

    def blocks_paired(self):
        if self._blocks_paired is None:
            self._blocks_paired = self._block_arrays(self.paired_blocks,
                                                     "cond_id")
        return self._blocks_paired

    def _require_uniform_keys(self):
        """Formal mode: ragged block keys anywhere -> refuse (audit R8 #9)."""
        all_blocks = dict(self.blocks_wc())
        all_blocks.update(self.blocks_paired())
        for month in self.months:
            ref = None
            ref_id = None
            for key, b in all_blocks.items():
                got = tuple(b["keys"].get(month, ()))
                if ref is None:
                    ref, ref_id = got, key
                elif got != ref:
                    raise AnalysisError(
                        f"formal (non-exploratory) reduce output has ragged "
                        f"block keys: {key!r} month {month} keys {got} != "
                        f"{ref_id!r} keys {ref} -- re-reduce with "
                        f"--allow-incomplete for exploratory joint inference")
        want = tuple(range(int(self.log["n_blocks"])))
        for month in self.months:
            for key, b in all_blocks.items():
                if tuple(b["keys"].get(month, ())) != want:
                    raise AnalysisError(
                        f"formal (non-exploratory) reduce output: {key!r} "
                        f"month {month} does not carry all n_blocks="
                        f"{self.log['n_blocks']} block keys")

    def season_months(self, season):
        needed = dict(rr.SEASONS)[season]
        return [m for m in needed if m in self.months]

    def season_keys(self, blocks_entry, season):
        """Per-month key lists of one blocks entry for a season (cached);
        None when a month of the season is missing (no season then)."""
        ck = (id(blocks_entry), season)
        if ck not in self._season_keys:
            months = dict(rr.SEASONS)[season]
            if not all(m in blocks_entry["months"] for m in months):
                self._season_keys[ck] = None
            else:
                self._season_keys[ck] = [sorted(blocks_entry["keys"][m])
                                         for m in months]
        return self._season_keys[ck]

    def common_keys(self, entries, season):
        """Per-month intersection of the key sets of several blocks entries;
        None when a month is missing somewhere.  Formal mode: the caller has
        already guaranteed identical key sets (audit R8 #9)."""
        per = []
        for e in entries:
            k = self.season_keys(e, season)
            if k is None:
                return None
            per.append(k)
        months = dict(rr.SEASONS)[season]
        return [sorted(set.intersection(*[set(e[i]) for e in per]))
                for i in range(len(months))]

    def integral(self, cid, which="integral_1deg_K_km2"):
        return num(self.by_cid[cid], which)


def positions_of(entry_keys_list, wanted_keys_list):
    """Map per-month wanted keys to positional indices in an entry whose
    per-month key lists are entry_keys_list (same month order)."""
    return [np.array([ek.index(k) for k in wk], dtype=np.int64)
            for ek, wk in zip(entry_keys_list, wanted_keys_list)]


def select_months(entry, season):
    """Row indices of a blocks entry for the months of `season` (in season
    order), or None when a month is missing."""
    months = dict(rr.SEASONS)[season]
    if not all(m in entry["months"] for m in months):
        return None
    return [entry["months"].index(m) for m in months]

# ------------------------------------------------------- sensitivity tables

def sensitivity_rows(data):
    rows = []
    for pid, d in sorted(data.pairs.items()):
        iw, ic = data.integral(d["warm"]), data.integral(d["cold"])
        iwh = data.integral(d["warm"], "integral_hpx_K_km2")
        ich = data.integral(d["cold"], "integral_hpx_K_km2")
        denom, denom_h = iw - ic, iwh - ich
        if not (math.isfinite(denom) and denom != 0.0
                and math.isfinite(denom_h) and denom_h != 0.0):
            continue
        entry = data.blocks_wc().get(pid)
        for r in data.wc_seasonal:
            if r["pair_id"] != pid:
                continue
            mean, se = num(r, "mean"), num(r, "se")
            S, SE = mean / denom, se / abs(denom)
            Sh = mean / denom_h
            n_per = [len(entry["keys"].get(m, ()))
                     for m in dict(rr.SEASONS).get(r["season"], [])] \
                if entry is not None else []
            state = se_state_of(SE, n_per if n_per else [0])
            rows.append({
                "pair_id": pid,
                "pair_kind": PAIR_KIND_LABEL.get(d["kind"], d["kind"]),
                "patch_id": d["patch_id"], "members": d["members"],
                "lat_c": d["lat_c"], "lon_c": d["lon_c"], "basin": d["basin"],
                "region_text": d["region_text"], "season": r["season"],
                "var": r["var"], "region": r["region"],
                "n_months": r["n_months"], "n_blocks_total": r["n_blocks_total"],
                "blocks_per_month": "|".join(str(n) for n in n_per),
                "mean_wc": fnum(mean), "se_wc": fnum(se), "SE_state": state,
                "I_w": fnum(iw), "I_c": fnum(ic), "denom": fnum(denom),
                "S": fnum(S), "SE": fnum(SE),
                "S_over_SE": fnum(snr_of(S, SE, state)),
                "S_hpx": fnum(Sh), "SE_hpx": fnum(se / abs(denom_h)),
                "S_hpx_rel_diff": fnum((Sh - S) / abs(S) if S != 0
                                       else float("nan")),
                "unit_display": unit_display(r["var"]),
                "S_1e9": fnum(S * 1e9), "SE_1e9": fnum(SE * 1e9),
                "S_hpx_1e9": fnum(Sh * 1e9)})
    return rows


def warm_cold_rows(data):
    rows = []
    for pid, d in sorted(data.pairs.items()):
        if d["kind"] == "uniform":
            continue                    # uniform arms live in uniform_response
        for arm in ("warm", "cold"):
            cid = d[arm]
            I = data.integral(cid)
            if not math.isfinite(I) or I == 0.0:
                continue
            entry = data.blocks_paired().get(cid)
            for r in data.paired_seasonal:
                if r["cond_id"] != cid:
                    continue
                mean, se = num(r, "mean"), num(r, "se")
                S, SE = mean / I, se / abs(I)
                n_per = [len(entry["keys"].get(m, ()))
                         for m in dict(rr.SEASONS).get(r["season"], [])] \
                    if entry is not None else []
                state = se_state_of(SE, n_per if n_per else [0])
                rows.append({
                    "pair_id": pid, "cond_id": cid, "arm": arm,
                    "pair_kind": PAIR_KIND_LABEL.get(d["kind"], d["kind"]),
                    "patch_id": d["patch_id"], "lat_c": d["lat_c"],
                    "lon_c": d["lon_c"], "basin": d["basin"],
                    "season": r["season"], "var": r["var"],
                    "region": r["region"],
                    "n_blocks_total": r["n_blocks_total"],
                    "I_arm": fnum(I), "S_arm": fnum(S), "SE_arm": fnum(SE),
                    "SE_state": state,
                    "S_over_SE": fnum(snr_of(S, SE, state)),
                    "unit_display": unit_display(r["var"]),
                    "S_arm_1e9": fnum(S * 1e9), "SE_arm_1e9": fnum(SE * 1e9)})
    return rows


# --------------------------------------------------------- check quantities

def zero_check_rows(data):
    """Design s9-1: report the reducer's per-sample zero-perturbation check
    (max |zero - base| over every sample, variable and pixel, audit R8 #7)."""
    zc = data.log.get("zero_check", {})
    where = zc.get("where") or {}
    return [{"status": zc.get("status", "unknown"),
             "max_abs_diff": fnum(zc.get("max_abs_diff")),
             "cond_id": where.get("cond_id", ""),
             "month": where.get("month", ""), "block": where.get("block", ""),
             "k": where.get("k", ""), "var": where.get("var", ""),
             "pixel": where.get("pixel", ""),
             "n_block_pairs": zc.get("n_block_pairs", 0),
             "note": zc.get("note", zc.get("scope", ""))}], zc


def uniform_response_rows(data):
    """Design s9-3: ocean/land t2m and precipitation response per K of the
    uniform +/-2 K pair.  Returns (rows, skipped_notes).  A season with no
    wc_seasonal rows (months missing -- e.g. an acceptance run over January
    and July only) is skipped with a note (G4r4: every season missing ->
    header-only table plus the note in the log, never an abort); within a
    season that IS computed, missing ocn/lnd rows remain an error, not a
    skip."""
    rows = []
    skipped = []
    for pid, d in sorted(data.pairs.items()):
        if d["kind"] != "uniform":
            continue
        aw, ac = num(data.by_cid[d["warm"]], "amp"), \
            num(data.by_cid[d["cold"]], "amp")
        seasons = sorted({r["season"] for r in data.wc_seasonal
                          if r["pair_id"] == pid})
        if not seasons:
            skipped.append(
                f"uniform pair {pid}: no complete season, table written "
                f"header-only -- "
                + rr.missing_seasons_note(data.seasons_missing_months))
            continue
        for season in seasons:
            for var in ("t2m", "tpf"):
                for region in ("ocn", "lnd"):
                    r = data.seasonal(data.wc_seasonal, "pair_id", pid, season,
                                      var, region)
                    if r is None:
                        raise AnalysisError(
                            f"uniform pair {pid}: no wc_seasonal row for "
                            f"{season} {var} {region} -- the ocn/lnd response "
                            f"cannot be skipped silently (reduce with the "
                            f"ocean mask)")
                    e, se = num(r, "mean"), num(r, "se")
                    rows.append({"pair_id": pid, "scope": "wc",
                                 "cond_id": f"{d['warm']}-{d['cold']}",
                                 "amp": fnum(aw - ac), "season": season,
                                 "var": var, "region": region,
                                 "resp_per_K": fnum(e / (aw - ac)),
                                 "se": fnum(se / abs(aw - ac)),
                                 "n_blocks_total": r["n_blocks_total"]})
                    for cid, amp in ((d["warm"], aw), (d["cold"], ac)):
                        pr = data.seasonal(data.paired_seasonal, "cond_id", cid,
                                           season, var, region)
                        if pr is None:
                            raise AnalysisError(
                                f"uniform condition {cid}: no paired_seasonal "
                                f"row for {season} {var} {region}")
                        rows.append({"pair_id": pid, "scope": "arm",
                                     "cond_id": cid, "amp": fnum(amp),
                                     "season": season, "var": var,
                                     "region": region,
                                     "resp_per_K": fnum(num(pr, "mean") / amp),
                                     "se": fnum(num(pr, "se") / abs(amp)),
                                     "n_blocks_total": pr["n_blocks_total"]})
    return rows, skipped


def amplitude_rows(data, draws_cache):
    """Design s9-4a (audit R8 #4): S(+/-2 K) vs S(+/-1 K) of the same patch,
    each the calendar-weighted seasonal sensitivity over the months' COMMON
    blocks; the ratio is the ratio of the two seasonal sensitivities and its
    SE comes from a common-block bootstrap with shared draw indices.  R8c #3:
    with fewer than 2 common blocks in any month the SE columns are 'not
    estimable' (NaN) and the patch id is collected in
    amplitude_rows.nonest_patches for the log; point estimates stay."""
    by_patch = {}
    nonest_patches = set()
    for pid, d in data.pairs.items():
        if d["kind"] in ("patch", "patch_amp") and d["patch_id"]:
            by_patch.setdefault(d["patch_id"], {})[d["kind"]] = pid
    rows = []
    for patch, kinds in sorted(by_patch.items()):
        if "patch" not in kinds or "patch_amp" not in kinds:
            continue
        p2, p1 = kinds["patch"], kinds["patch_amp"]
        b2, b1 = data.blocks_wc().get(p2), data.blocks_wc().get(p1)
        if b2 is None or b1 is None:
            continue
        d2 = (data.integral(data.pairs[p2]["warm"])
              - data.integral(data.pairs[p2]["cold"]))
        d1 = (data.integral(data.pairs[p1]["warm"])
              - data.integral(data.pairs[p1]["cold"]))
        if not (math.isfinite(d2) and d2 != 0 and math.isfinite(d1) and d1 != 0):
            continue
        for season in data.seasons:
            keys = data.common_keys([b2, b1], season)
            if keys is None or any(len(k) == 0 for k in keys):
                continue                     # missing month -> no season (R8 #4)
            months = dict(rr.SEASONS)[season]
            im2, im1 = select_months(b2, season), select_months(b1, season)
            own2 = [sorted(b2["keys"][m]) for m in months]
            own1 = [sorted(b1["keys"][m]) for m in months]
            pos2 = positions_of(own2, keys)
            pos1 = positions_of(own1, keys)
            for iv, var in enumerate(data.variables):
                for ir, region in enumerate(data.regions):
                    a2_list = [b2["arr"][im2[j], :, iv, ir][pos2[j]]
                               for j in range(len(months))]
                    a1_list = [b1["arr"][im1[j], :, iv, ir][pos1[j]]
                               for j in range(len(months))]
                    S2, SE2, _st2, _n2 = _sens_from_lists(a2_list, months, d2)
                    S1, SE1, _st1, _n1 = _sens_from_lists(a1_list, months, d1)
                    dcs = draws_cache.draws(keys)
                    b2_boot = boot_seasonal(a2_list, months, dcs) / d2
                    b1_boot = boot_seasonal(a1_list, months, dcs) / d1
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        ok = np.isfinite(b1_boot) & (b1_boot != 0.0)
                        ratio_boot = np.where(ok, np.divide(b2_boot, b1_boot,
                                                            out=np.full_like(
                                                                b2_boot,
                                                                np.nan)),
                                              np.nan)
                        ratio_se = float(np.nanstd(ratio_boot, ddof=1)) \
                            if int(np.isfinite(ratio_boot).sum()) > 1 \
                            else float("nan")
                        diff_boot = b2_boot - b1_boot
                        diff_se = float(np.nanstd(diff_boot, ddof=1)) \
                            if int(np.isfinite(diff_boot).sum()) > 1 \
                            else float("nan")
                    # R8c #3: < 2 common blocks in any month -> the bootstrap
                    # can only repeat blocks; the SEs are not estimable
                    n_per = [int(a.size) for a in a2_list]
                    if any(n < 2 for n in n_per):
                        ratio_se = diff_se = float("nan")
                        nonest_patches.add(patch)
                    state = se_state_of(ratio_se, n_per)
                    ratio = S2 / S1 if S1 != 0 else float("nan")
                    rows.append({
                        "patch_id": patch, "pair_a2": p2, "pair_a1": p1,
                        "season": season, "var": var, "region": region,
                        "S_a2": fnum(S2), "S_a1": fnum(S1),
                        "ratio": fnum(ratio), "ratio_se": fnum(ratio_se),
                        "diff": fnum(S2 - S1), "diff_se": fnum(diff_se),
                        "n_blocks": sum(int(a.size) for a in a2_list),
                        "S_a2_1e9": fnum(S2 * 1e9), "S_a1_1e9": fnum(S1 * 1e9),
                        "diff_1e9": fnum((S2 - S1) * 1e9),
                        "SE_state": state})
    return rows, sorted(nonest_patches)


def _sens_from_lists(arr_list, months, denom):
    """(S, SE, SE_state, n_per_month) from per-month common-block arrays."""
    mean, se, n_per = season_block_stats(arr_list, months)
    state = se_state_of(se, n_per)
    return mean / denom, se / abs(denom), state, n_per


def additivity_rows(data):
    """Design s9-4b (audit R8 #4): e_sum - e_A - e_B per month on the common
    blocks, then calendar-day weighted seasonal mean and SE (monthly SEs
    propagated with squared day weights)."""
    rows = []
    pair_of_member = {d["patch_id"]: pid for pid, d in data.pairs.items()
                      if d["kind"] == "patch" and d["patch_id"]}
    for pid, d in sorted(data.pairs.items()):
        if d["kind"] != "patch_sum":
            continue
        members = [m for m in d["members"].split("|") if m]
        member_pairs = [pair_of_member.get(m) for m in members]
        if len(members) != 2 or any(mp is None for mp in member_pairs):
            continue
        entries = [data.blocks_wc().get(pid),
                   data.blocks_wc().get(member_pairs[0]),
                   data.blocks_wc().get(member_pairs[1])]
        if any(e is None for e in entries):
            continue
        for season in data.seasons:
            keys = data.common_keys(entries, season)
            if keys is None or any(len(k) == 0 for k in keys):
                continue                     # missing month -> no season (R8 #4)
            months = dict(rr.SEASONS)[season]
            ims = [select_months(e, season) for e in entries]
            month_keys = [[sorted(e["keys"][m]) for m in months] for e in entries]
            poss = [positions_of(mk, keys) for mk in month_keys]
            for iv, var in enumerate(data.variables):
                for ir, region in enumerate(data.regions):
                    per_month = []
                    for j in range(len(months)):
                        cols = [entries[k]["arr"][ims[k][j], :, iv, ir]
                                [poss[k][j]] for k in range(3)]
                        per_month.append(cols[0] - cols[1] - cols[2])
                    mean, se, n_per = season_block_stats(per_month, months)
                    rows.append({"pair_id": pid, "members": d["members"],
                                 "season": season, "var": var, "region": region,
                                 "mean": fnum(mean), "se": fnum(se),
                                 "n_blocks": sum(int(a.size)
                                                 for a in per_month),
                                 "blocks_per_month": "|".join(str(n)
                                                              for n in n_per)})
    return rows


def sst_following_rows(data, B, seed):
    """Design s9-6 (audit R8 #8): through-origin regression of the
    warm-minus-cold sst response on the prescribed warm-minus-cold dSST over
    the single-arm |dSST| >= 1 K footprint.  x and the footprint come from
    the reducer's hash-verified dSST reads (sst_following_blocks/*.npz); the
    intercept is fixed at 0 (a paired difference vanishes with zero forcing);
    the SE is a block bootstrap on the common per-month block keys; R^2 is
    spatial (1 - SS_res/SS_tot about the y mean)."""
    rows = []
    for pid, d in sorted(data.pairs.items()):
        if d["kind"] not in ("patch", "patch_amp", "patch_sum"):
            continue
        entry = f"sst_following_blocks/{pid}{data.suffix}.npz"
        blocks_path = os.path.join(data.dir, entry)
        if entry not in data.batch.get("files", {}) \
                or not os.path.exists(blocks_path):
            continue
        data._verify(entry)       # R8c #4: sha256 vs the reduce batch MANIFEST
        fields_path = data.field_file("fields_wc", pid)
        if not os.path.exists(fields_path):
            continue
        with np.load(blocks_path) as zb:
            months_seen = [int(m) for m in zb["months"].tolist()]
            blocks = zb["blocks"]
            e_foot = zb["e_sst_foot"].astype("float64")
            x = zb["x_foot"].astype("float64")
            foot = zb["foot_mask"]
        sxx = float(np.square(x).sum())
        if sxx <= 0.0:
            continue
        with np.load(fields_path) as zf:
            seasons_arr = [str(s) for s in zf["seasons"].tolist()]
            variables = [str(v) for v in zf["variables"].tolist()]
            if "sst" not in variables:
                continue
            iv = variables.index("sst")
            for si, season in enumerate(seasons_arr):
                months = dict(rr.SEASONS)[season]
                if not all(m in months_seen for m in months):
                    continue
                y = zf["mean"][si, iv].astype("float64")[foot]
                if not np.isfinite(y).all():
                    continue
                slope = float(np.dot(x, y) / sxx)
                w = rr.season_weight(months)
                per_month, keys = [], []
                for m in months:
                    im = months_seen.index(m)
                    row = sorted(j for j, b in enumerate(blocks[im].tolist())
                                 if b >= 0
                                 and np.isfinite(e_foot[im, j]).all())
                    if not row:
                        per_month, keys = [], []
                        break
                    keys.append(sorted(int(blocks[im, j]) for j in row))
                    per_month.append(np.array(
                        [float(np.dot(x, e_foot[im, j])) / sxx for j in row]))
                if not per_month:
                    continue
                # exact identity: the seasonal field regression equals the
                # day-weighted mean of the monthly mean block slopes
                slope_from_blocks = float(np.dot(
                    w, [c.mean() for c in per_month]))
                if abs(slope_from_blocks - slope) \
                        > 1e-6 * max(abs(slope), 1e-30):
                    raise AnalysisError(
                        f"sst_following {pid} {season}: per-block seasonal "
                        f"slope {slope_from_blocks!r} != field regression "
                        f"{slope!r}")
                se_boot, state = float("nan"), SE_STATE_NONEST
                if all(c.size >= 2 for c in per_month):
                    dc = DrawCache(B, seed)
                    dcs = dc.draws(keys)
                    boots = np.zeros(dcs[0].shape[0])
                    for c_m, d_m, wm in zip(per_month, dcs, w):
                        boots += wm * c_m[d_m].mean(axis=1)
                    se_boot = float(boots.std(ddof=1)) if boots.size > 1 \
                        else float("nan")
                    state = se_state_of(se_boot, [c.size for c in per_month])
                resid = y - slope * x
                sstot = float(np.square(y - y.mean()).sum())
                r_space = float(1.0 - np.square(resid).sum() / sstot) \
                    if sstot > 0 else float("nan")
                rows.append({
                    "pair_id": pid, "season": season,
                    "n_pix": int(foot.sum()),
                    "mean_dsst_K": fnum(float(x.mean())),
                    "mean_e_sst_K": fnum(float(y.mean())),
                    "slope": fnum(slope), "se_boot": fnum(se_boot),
                    "r_space": fnum(r_space), "n_months": len(months),
                    "n_blocks_total": sum(int(c.size) for c in per_month),
                    "intercept": fnum(0.0),
                    "SE_state": state})
    return rows


# ------------------------------------------------------------- noise report

def noise_rows(data, sens):
    """SNR report on physical columns only (audit R8 #16: display scaling
    never feeds back); SNR is NaN where the SE is not estimable (R8 #10)."""
    n_m_map = {}
    for r in data.wc_monthly:
        n_m_map.setdefault((r["pair_id"], r["var"]), {})[int(r["month"])] = \
            int(r["n_blocks"])
    by_key = {(r["pair_id"], r["season"], r["var"], r["region"]): r
              for r in sens}
    rows = []
    for (pid, season, var, region), r in sorted(by_key.items()):
        if region != "glob" or var not in ("t850", "tpf"):
            continue
        months = data.season_months(season)
        ns = [n_m_map.get((pid, var), {}).get(m, float("nan")) for m in months]
        n_m = float(np.nanmin(ns)) if np.isfinite(ns).any() else float("nan")
        S, SE = float(r["S"]), float(r["SE"])
        state = r["SE_state"]
        if math.isfinite(S) and S != 0.0 and state == SE_STATE_ESTIMABLE \
                and math.isfinite(n_m):
            need = int(math.ceil(n_m * (SE / (abs(S) / 3.0)) ** 2))
        elif state == SE_STATE_ZERO:
            need = 0
        else:
            need = None
        rows.append({"pair_id": pid, "season": season, "var": var,
                     "S": r["S"], "SE": r["SE"], "SE_state": state,
                     "SNR": r["S_over_SE"],
                     "n_blocks_per_month": fnum(n_m),
                     "n_blocks_needed_snr3": need if need is not None
                     else "nan"})
    return rows

# ---------------------------------------------------------- block bootstrap

def bootstrap(data, B, seed, seasons=None):
    """Per-condition block bootstrap SEs, season by season (audit R8
    #9/#15).

    For every season the replicates of all pairs / arms are computed from
    DrawCache indices keyed by the exact per-month key sets -- identical key
    sets share the same resample -- and released again before the next
    season.  These are per-condition quantities over each condition's own
    keys; the cross-condition joint statistics (warm/cold correlation,
    amplitude dependence) draw on their own whole-group common-key samples
    instead (G4r5).  Returns rows for bootstrap_se.csv."""
    cache = DrawCache(B, seed)
    rows = []
    seasons = list(seasons) if seasons is not None else list(data.seasons)
    for season in seasons:
        needed = dict(rr.SEASONS)[season]
        for pid in sorted(data.blocks_wc()):
            entry = data.blocks_wc()[pid]
            keys = data.season_keys(entry, season)
            if keys is None or any(len(k) == 0 for k in keys):
                continue
            denom = None
            if pid in data.pairs:
                denom = (data.integral(data.pairs[pid]["warm"])
                         - data.integral(data.pairs[pid]["cold"]))
            if denom is None or denom == 0.0 or not math.isfinite(denom):
                continue
            im = select_months(entry, season)
            w = rr.season_weight(needed)
            dcs = cache.draws(keys)
            rep = np.empty((B, len(data.variables), len(data.regions)))
            for iv in range(len(data.variables)):
                for ir in range(len(data.regions)):
                    arr_list = [entry["arr"][im[j], :, iv, ir]
                                for j in range(len(needed))]
                    rep[:, iv, ir] = boot_seasonal(arr_list, needed, dcs) \
                        / denom
            for iv, var in enumerate(data.variables):
                for ir, region in enumerate(data.regions):
                    r = data.seasonal(data.wc_seasonal, "pair_id", pid, season,
                                      var, region)
                    if r is None:
                        continue
                    S = num(r, "mean") / denom
                    se_a = num(r, "se") / abs(denom)
                    n_per = [len(k) for k in keys]
                    state = se_state_of(se_a, n_per)
                    # R8c #3: a month with < 2 blocks makes the resampling
                    # spread meaningless (it would read ~0); NaN instead
                    se_b = float(rep[:, iv, ir].std(ddof=1)) \
                        if B > 1 and state != SE_STATE_NONEST \
                        else float("nan")
                    rows.append(_boot_row("S_wc", pid, season, var, region, S,
                                          se_a, se_b, state))
        for cid in sorted(data.blocks_paired()):
            entry = data.blocks_paired()[cid]
            keys = data.season_keys(entry, season)
            if keys is None or any(len(k) == 0 for k in keys):
                continue
            I = None
            if cid in data.by_cid and cid not in ("base", "zero"):
                I = data.integral(cid)
            if I is None or I == 0.0 or not math.isfinite(I):
                continue
            im = select_months(entry, season)
            w = rr.season_weight(needed)
            dcs = cache.draws(keys)
            rep = np.empty((B, len(data.variables), len(data.regions)))
            for iv in range(len(data.variables)):
                for ir in range(len(data.regions)):
                    arr_list = [entry["arr"][im[j], :, iv, ir]
                                for j in range(len(needed))]
                    rep[:, iv, ir] = boot_seasonal(arr_list, needed, dcs) / I
            for iv, var in enumerate(data.variables):
                for ir, region in enumerate(data.regions):
                    r = data.seasonal(data.paired_seasonal, "cond_id", cid,
                                      season, var, region)
                    if r is None:
                        continue
                    S = num(r, "mean") / I
                    se_a = num(r, "se") / abs(I)
                    state = se_state_of(se_a, [len(k) for k in keys])
                    se_b = float(rep[:, iv, ir].std(ddof=1)) \
                        if B > 1 and state != SE_STATE_NONEST \
                        else float("nan")
                    rows.append(_boot_row("S_arm", cid, season, var, region, S,
                                          se_a, se_b, state))
    return rows


def _boot_row(quantity, ident, season, var, region, S, se_a, se_b, state):
    return {"quantity": quantity, "id": ident, "season": season, "var": var,
            "region": region, "S": fnum(S), "se_analytic": fnum(se_a),
            "se_boot": fnum(se_b), "SE_state": state,
            "ratio_boot_over_analytic": fnum(se_b / se_a)
            if math.isfinite(se_a) and se_a > 0 else "nan"}


def correlation_rows(data, draws_cache, B, pair_ids=None, kinds=None):
    """Pattern correlation of S_w vs S_c across patches on the whole-group
    COMMON block sample (audit R8 #9, G4r5).

    The joint sample of one (season, kind) group is the per-month
    intersection of the block-key sets of ALL participating conditions --
    every participating patch and BOTH its arms.  The point estimate AND the
    bootstrap interval use exactly that sample, resampled by one
    synchronized DrawCache draw set.  In exploratory mode a month whose
    intersection holds fewer than 2 blocks does not participate (the
    calendar-day weights renormalise over the participating months; the drop
    is recorded), and a group left with no month is skipped with a note.  In
    formal mode the point estimate stays the reducer's seasonal table value
    and the code asserts the common sample IS every arm's own sample, so
    complete-data results are bitwise the pre-G4r5 numbers.  pair_ids/kinds
    select the pair set: the main statistics use the standard kind='patch',
    |amp|=2 pairs (R8 #11), the extras their own table.  Returns (rows,
    info) with info for analysis_log.json."""
    rows = []
    nonest_groups = set()
    info = {"method": "joint sample = per-month intersection of the block "
                      "keys of all participating patches and both their "
                      "arms; point estimate and bootstrap on that same "
                      "sample (one synchronized draw set); a month with < 2 "
                      "common blocks does not participate (exploratory "
                      "only); formal mode keeps the reducer-table point "
                      "estimate (bitwise pre-G4r5)",
            "exploratory": data.exploratory,
            "groups": {}}
    if pair_ids is None:
        pair_ids = data.main_pair_ids
    for season in data.seasons:
        needed = dict(rr.SEASONS)[season]
        groups = {}
        for pid in pair_ids:
            d = data.pairs.get(pid)
            if d is None or (kinds is not None and d["kind"] not in kinds):
                continue
            ok = True
            for arm in ("warm", "cold"):
                cid = d[arm]
                entry = data.blocks_paired().get(cid)
                if entry is None or data.season_keys(entry, season) is None:
                    ok = False            # a season month absent -> no season
                    break
                I = data.integral(cid)
                if not (math.isfinite(I) and I != 0.0):
                    ok = False
                    break
            if ok:
                groups.setdefault(d["kind"], []).append(pid)
        for kind, pids in sorted(groups.items()):
            gkey = f"{season}/{kind}"
            cids = [data.pairs[p][arm] for p in pids
                    for arm in ("warm", "cold")]
            entries = [data.blocks_paired()[cid] for cid in cids]
            common = data.common_keys(entries, season)
            ginfo = {"pair_ids": list(pids), "n_conditions": len(cids),
                     "common_blocks_per_month": {str(m): len(common[j])
                                                 for j, m in
                                                 enumerate(needed)}}
            info["groups"][gkey] = ginfo
            if len(pids) < 3:
                ginfo["skipped"] = (f"only {len(pids)} participating "
                                    f"patch(es) (< 3): no correlation")
                continue
            if data.exploratory:
                keep = [j for j in range(len(needed)) if len(common[j]) >= 2]
                dropped = {str(needed[j]): len(common[j])
                           for j in range(len(needed)) if len(common[j]) < 2}
                if dropped:
                    ginfo["months_not_participating"] = dropped
                if not keep:
                    ginfo["skipped"] = ("no month of the season has >= 2 "
                                        "common blocks across the "
                                        f"{len(cids)} participating "
                                        f"conditions -- correlation skipped")
                    continue
            else:
                # formal mode: the common sample must BE each arm's own
                # sample, otherwise complete-data results could move (R8 #9,
                # G4r5; _require_uniform_keys has checked this already)
                keep = list(range(len(needed)))
                for cid, e in zip(cids, entries):
                    if data.season_keys(e, season) != common:
                        raise AnalysisError(
                            f"formal warm/cold correlation {season} {kind}: "
                            f"the whole-group common block-key sample differs "
                            f"from condition {cid!r}'s own keys -- formal "
                            f"outputs must stay bitwise identical to the "
                            f"reducer tables")
            months_used = [needed[j] for j in keep]
            keys_used = [common[j] for j in keep]
            ginfo["months_used"] = list(months_used)
            # R8c #3: a kept month with < 2 common blocks (formal mode keeps
            # every month) cannot support a resampling interval
            n_per = [len(k) for k in keys_used]
            state = (SE_STATE_NONEST if any(n < 2 for n in n_per)
                     else SE_STATE_ESTIMABLE)
            if state == SE_STATE_NONEST:
                ginfo["uncertainty_state"] = SE_STATE_NONEST
                ginfo["uncertainty_reason"] = NONEST_REASON
                nonest_groups.add(gkey)
            w = rr.season_weight(months_used)
            dcs = draws_cache.draws(keys_used)
            sel = {}                     # cid -> (month rows, key positions)
            for cid, e in zip(cids, entries):
                # R8c #2: rows of the KEPT months only -- select_months(e,
                # season) indexes the full season, and a dropped first /
                # middle month then shifted every read onto the wrong
                # month's rows
                im = [e["months"].index(m) for m in months_used]
                own = [sorted(e["keys"][m]) for m in months_used]
                sel[cid] = (im, positions_of(own, keys_used))
            for iv, var in enumerate(data.variables):
                for ir, region in enumerate(data.regions):
                    pt_w, pt_c = [], []
                    sw = np.empty((len(pids), B))
                    sc = np.empty((len(pids), B))
                    for ip, p in enumerate(pids):
                        for j, arm in enumerate(("warm", "cold")):
                            cid = data.pairs[p][arm]
                            e = data.blocks_paired()[cid]
                            I = data.integral(cid)
                            im, pos = sel[cid]
                            arr_list = [e["arr"][im[jj], :, iv, ir][pos[jj]]
                                        for jj in range(len(months_used))]
                            if data.exploratory:
                                # monthly means over the common blocks, then
                                # day-weighted over the participating months
                                pt = float(np.dot(
                                    w, [monthly_stats(a)[0]
                                        for a in arr_list])) / I
                            else:
                                # bitwise the pre-G4r5 point estimate
                                rt = data.seasonal(data.paired_seasonal,
                                                   "cond_id", cid, season,
                                                   var, region)
                                pt = num(rt, "mean") / I if rt is not None \
                                    else float("nan")
                            (pt_w if j == 0 else pt_c).append(pt)
                            (sw if j == 0 else sc)[ip] = \
                                boot_seasonal(arr_list, months_used, dcs) / I
                    pt_w, pt_c = np.array(pt_w), np.array(pt_c)
                    if not (np.isfinite(pt_w).all() and np.isfinite(pt_c).all()):
                        continue
                    reps_r = _corr_from_arrays(sw, sc)
                    if state == SE_STATE_NONEST:
                        lo = hi = float("nan")     # R8c #3, no zero-width CI
                    elif reps_r is not None and len(reps_r) > 1:
                        lo, hi = float(np.percentile(reps_r, 2.5)), \
                            float(np.percentile(reps_r, 97.5))
                    else:
                        lo = hi = float("nan")
                    rms_w = float(np.sqrt(np.mean(pt_w ** 2)))
                    rms_c = float(np.sqrt(np.mean(pt_c ** 2)))
                    rows.append({"pair_kind": PAIR_KIND_LABEL.get(kind, kind),
                                 "season": season, "var": var, "region": region,
                                 "n_patches": len(pids),
                                 "r": fnum(pearson_r(pt_w, pt_c)),
                                 "boot_lo95": fnum(lo), "boot_hi95": fnum(hi),
                                 "rms_S_w": fnum(rms_w), "rms_S_c": fnum(rms_c),
                                 "ratio_cold_warm": fnum(rms_c / rms_w
                                                         if rms_w > 0
                                                         else float("nan")),
                                 "months_used": "|".join(str(m)
                                                         for m in months_used),
                                 "common_blocks_per_month": "|".join(
                                     str(len(k)) for k in keys_used),
                                 "n_common_blocks": sum(len(k)
                                                        for k in keys_used),
                                 "pair_ids": ";".join(pids),
                                 "SE_state": state})
    return rows, info, sorted(nonest_groups)


def _corr_from_arrays(sw, sc):
    """Per-replicate pattern correlation from (n_patches, B) replicate
    matrices drawn on one synchronized common-key sample (audit R8 #9)."""
    ok = np.isfinite(sw).all(axis=0) & np.isfinite(sc).all(axis=0)
    x, y = sw[:, ok], sc[:, ok]
    if x.shape[1] < 2 or x.shape[0] < 3:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        xz = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
        yz = (y - y.mean(axis=0)) / y.std(axis=0, ddof=1)
        r = (xz * yz).sum(axis=0) / (x.shape[0] - 1)
    return r[np.isfinite(r)]


# --------------------------------------------------------------- smoothing

def unit_xyz(lat_deg, lon_deg):
    la, lo = np.deg2rad(np.asarray(lat_deg, dtype="float64")), \
        np.deg2rad(np.asarray(lon_deg, dtype="float64"))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def great_circle_deg(u, v):
    """Pairwise great-circle distance (deg) between unit vectors u (n,3), v (m,3)."""
    return np.degrees(np.arccos(np.clip(u @ v.T, -1.0, 1.0)))


class Smoother:
    """Thin-plate RBF on the sphere embedding (visualisation approximation).

    Audit R8 #5: S and SE are divided by a fixed reference `scale` (the
    median |S| of the panel, recorded); the smoothing weight of point i is
    the dimensionless lam * (SE_i/scale)^2 / mean((SE_i/scale)^2), so the
    fitted SHAPE (divided by the same scale) is invariant under a common
    rescaling of S and SE.

    sens_fn(month_keys_or_None) -> (S, SE) arrays over the n points, where
    month_keys is a list over the season's months of block-key lists."""

    LAMBDA_GRID = np.logspace(-3.0, 3.0, 25)

    def __init__(self, lat_c, lon_c, sens_fn, scale=None):
        self.xyz = unit_xyz(lat_c, lon_c)
        self.sens_fn = sens_fn
        self.n = self.xyz.shape[0]
        self.skip_reason = None
        self.scale = scale

    def prepare(self):
        self.S, self.SE = (np.asarray(a, dtype="float64")
                           for a in self.sens_fn(None))
        if self.n < MIN_PATCHES_SMOOTH:
            self.skip_reason = f"only {self.n} points (< {MIN_PATCHES_SMOOTH})"
            return False
        dist = great_circle_deg(self.xyz, self.xyz)
        np.fill_diagonal(dist, np.inf)
        if float(dist.min()) < 1e-6:
            self.skip_reason = "duplicate patch centres: the RBF system " \
                               "would be singular"
            return False
        bad_s = int(np.sum(~np.isfinite(self.S)))
        bad_se = int(np.sum(~np.isfinite(self.SE)))
        if bad_s or bad_se:
            self.skip_reason = (f"non-finite smoothing input: {bad_s} S and "
                                f"{bad_se} SE value(s)")
            return False
        if not np.any(self.SE > 0.0):
            self.skip_reason = ("all smoothing SE values are zero -- weights "
                                "cannot be normalized")
            return False
        if self.scale is None:
            absS = np.abs(self.S[np.isfinite(self.S)])
            self.scale = float(np.median(absS)) if absS.size else 0.0
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            self.skip_reason = (f"reference scale {self.scale!r} not positive "
                                f"-- cannot make the fit dimensionless")
            return False
        if np.linalg.matrix_rank(np.column_stack(
                [np.ones(self.n), self.xyz])) < 4:
            self.skip_reason = ("patch centres are coplanar: the polynomial "
                                "part of the thin-plate system is "
                                "rank-deficient")
            return False
        try:
            lam = float(self.LAMBDA_GRID[len(self.LAMBDA_GRID) // 2])
            self._predict(lam, self.xyz)
        except Exception as e:                    # noqa: BLE001 (reported)
            self.skip_reason = f"RBF fit failed: {e}"
            return False
        return True

    def _fit(self, lam, S=None, SE=None):
        S = self.S if S is None else S
        SE = self.SE if SE is None else SE
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            s = np.asarray(S, dtype="float64") / self.scale
            w = np.square(np.asarray(SE, dtype="float64") / self.scale)
        if not np.isfinite(s).all():
            raise ValueError("non-finite S values in smoothing fit")
        if not np.isfinite(w).all():
            raise ValueError("non-finite SE weights in smoothing fit")
        w_mean = float(w.mean())
        if not (math.isfinite(w_mean) and w_mean > 0.0):
            raise ValueError("all smoothing SE weights are zero -- cannot "
                             "normalize weights")
        smoothing = float(lam) * w / w_mean
        if not np.isfinite(smoothing).all():
            raise ValueError("non-finite normalized smoothing weights")
        return RBFInterpolator(self.xyz, s, kernel="thin_plate_spline",
                               smoothing=smoothing)

    def _predict(self, lam, where, S=None, SE=None):
        """Fit and evaluate once; a numerical fit failure is still a failure."""
        where = np.asarray(where, dtype="float64")
        pred = np.asarray(self._fit(lam, S, SE)(where), dtype="float64")
        if pred.shape != (where.shape[0],):
            raise ValueError(f"RBF prediction shape {pred.shape}, expected "
                             f"{(where.shape[0],)}")
        with np.errstate(over="ignore", invalid="ignore"):
            pred = pred * self.scale
        if not np.isfinite(pred).all():
            raise FloatingPointError("RBF prediction contains non-finite "
                                     "values")
        return pred

    @staticmethod
    def _selection_score(observed, predicted, se):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            residual = (observed - predicted) / se
        if not np.isfinite(residual).all():
            raise FloatingPointError("selection residual contains non-finite "
                                     "values")
        with np.errstate(over="ignore", invalid="ignore"):
            loss = np.square(residual)
        if not np.isfinite(loss).all():
            raise FloatingPointError("selection loss contains non-finite "
                                     "values")
        score = float(np.mean(loss))
        if not math.isfinite(score):
            raise FloatingPointError("selection score is non-finite")
        return score

    def choose_lambda(self, months, keys, splits=SPLITS):
        """Month-stratified, cross-condition synchronised split-half check
        (audit R8 #6).  Every month must give each half >= 2 blocks; splits
        that do not qualify are counted as invalid.  Returns (lam, info)."""
        n_valid = 0
        n_invalid = 0
        n_failed_scores = 0
        fail_reasons = {}
        errors = {float(lam): [0.0, 0] for lam in self.LAMBDA_GRID}
        n_h = [len(k) for k in keys]
        eligible = all(n >= 2 * MIN_HALF_BLOCKS for n in n_h)
        if not eligible:
            return None, {"n_valid_splits": 0, "n_invalid_splits": 0,
                          "reason": (f"month(s) with fewer than "
                                     f"{2 * MIN_HALF_BLOCKS} common blocks "
                                     f"({n_h}) cannot be split into two "
                                     f"halves of >= {MIN_HALF_BLOCKS}")}
        rng = np.random.default_rng(20260919)
        for _rep in range(splits):
            parts, ok = _stratified_split(rng, keys)
            if not ok:
                n_invalid += 1
                continue
            half_a, half_b = parts
            Sa, SEa = (np.asarray(a, dtype="float64")
                        for a in self.sens_fn(half_a))
            Sb, SEb = (np.asarray(a, dtype="float64")
                        for a in self.sens_fn(half_b))
            if not (np.isfinite(Sa).all() and np.isfinite(Sb).all()
                    and np.isfinite(SEa).all() and (SEa > 0).all()
                    and np.isfinite(SEb).all() and (SEb > 0).all()):
                n_invalid += 1
                reason = "non-finite S/SE or non-positive SE in split"
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
                continue
            scored = False
            for lam in self.LAMBDA_GRID:
                try:
                    pred = self._predict(float(lam), self.xyz, Sa, SEa)
                    score = self._selection_score(Sb, pred, SEb)
                    if not math.isfinite(score):
                        raise FloatingPointError("selection score is "
                                                 "non-finite")
                    total = errors[float(lam)][0] + score
                    if not math.isfinite(total):
                        raise FloatingPointError("accumulated selection score "
                                                 "would become non-finite")
                    errors[float(lam)][0] = total
                    errors[float(lam)][1] += 1
                    scored = True
                except Exception as e:             # noqa: BLE001 (logged)
                    n_failed_scores += 1
                    reason = f"{type(e).__name__}: {e}"
                    fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
            if scored:
                n_valid += 1
            else:
                n_invalid += 1
        info = {"n_valid_splits": n_valid, "n_invalid_splits": n_invalid,
                "n_failed_scores": n_failed_scores,
                "score_fail_reasons": fail_reasons,
                "lambda_errors": {repr(float(k)): {"mean_error":
                                                   (v[0] / v[1] if v[1] else
                                                    None),
                                                   "n_valid_scores": v[1]}
                                  for k, v in errors.items()}}
        if n_valid < MIN_VALID_SPLITS:
            info["reason"] = (f"only {n_valid} valid split(s) (< "
                              f"{MIN_VALID_SPLITS}); {n_invalid} invalid")
            return None, info
        if all(v[1] == 0 for v in errors.values()):
            info["reason"] = "all candidate lambda fits failed"
            return None, info
        lam = min((k for k, v in errors.items() if v[1] > 0),
                  key=lambda k: errors[k][0] / errors[k][1])
        return float(lam), info

    def chi2_over_n(self, lam):
        pred = self._predict(lam, self.xyz)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            resid = (self.S - pred) / self.SE
        if not np.isfinite(resid).all():
            raise FloatingPointError("chi-square residual contains non-finite "
                                     "values")
        with np.errstate(over="ignore", invalid="ignore"):
            loss = np.square(resid)
        if not np.isfinite(loss).all():
            raise FloatingPointError("chi-square loss contains non-finite "
                                     "values")
        score = float(np.sum(loss)) / self.n
        if not math.isfinite(score):
            raise FloatingPointError("chi-square score is non-finite")
        return score

    def evaluate(self, lam, grid_lat, grid_lon):
        gLA, gLO = np.meshgrid(grid_lat, grid_lon, indexing="ij")
        gz = unit_xyz(gLA.ravel(), gLO.ravel())
        vals = self._predict(lam, gz).reshape(len(grid_lat), len(grid_lon))
        far = great_circle_deg(gz, self.xyz).min(axis=1) > MAX_DIST_DEG
        vals[far.reshape(vals.shape)] = np.nan
        return vals

    def bootstrap_spread(self, lam, grid_lat, grid_lon, key_lists):
        """Streaming sd across bootstrap replicates at fixed lambda.

        R8c #5: returns (spread, info) with the SUCCESS and failure counts
        and the failure reasons; the grid is always 2-D
        (len(grid_lat), len(grid_lon)) -- all-NaN when fewer than 2
        replicates succeeded, never a collapsed or silently partial result.
        """
        gLA, gLO = np.meshgrid(grid_lat, grid_lon, indexing="ij")
        gz = unit_xyz(gLA.ravel(), gLO.ravel())
        s1 = np.zeros(gz.shape[0])
        s2 = np.zeros(gz.shape[0])
        count = 0
        n_attempt = 0
        fails = {}

        def _fail(reason):
            fails[reason] = fails.get(reason, 0) + 1

        for keys in key_lists:
            n_attempt += 1
            S, SE = (np.asarray(a, dtype="float64") for a in
                     self.sens_fn(keys))
            if not (np.isfinite(S).all() and np.isfinite(SE).all()):
                _fail("non-finite S/SE in the replicate")
                continue
            try:
                v = self._predict(lam, gz, S, SE)
                with np.errstate(over="ignore", invalid="ignore"):
                    v2 = np.square(v)
                if not np.isfinite(v2).all():
                    raise FloatingPointError("squared RBF prediction contains "
                                             "non-finite values")
                with np.errstate(over="ignore", invalid="ignore"):
                    next_s1 = s1 + v
                    next_s2 = s2 + v2
                if not (np.isfinite(next_s1).all()
                        and np.isfinite(next_s2).all()):
                    raise FloatingPointError("smoothing bootstrap accumulator "
                                             "would become non-finite")
            except Exception as e:                # noqa: BLE001 (counted)
                _fail(f"RBF fit failed: {type(e).__name__}: {e}")
                continue
            s1, s2 = next_s1, next_s2
            count += 1
        if count < 2:
            spread = np.full((len(grid_lat), len(grid_lon)), np.nan)
        else:
            # Algebraically identical to s2 - s1**2/count, but avoids an
            # avoidable overflow in squaring the unnormalised sum.
            with np.errstate(over="ignore", invalid="ignore"):
                var = (s2 - count * np.square(s1 / count)) / (count - 1)
            spread = np.sqrt(np.maximum(var, 0.0)).reshape(len(grid_lat),
                                                           len(grid_lon))
        info = {"n_attempted": n_attempt, "n_ok": count,
                "n_failed": n_attempt - count, "fail_reasons": fails,
                "state": (SE_STATE_ESTIMABLE if count >= 2
                          else SE_STATE_NONEST),
                "grid_shape": list(spread.shape)}
        return spread, info


def _stratified_split(rng, keys):
    """Permutation of each month's keys split in halves (audit R8 #6); the
    permutation is shared by every condition (the caller passes the common
    keys).  Returns ((half_a, half_b), ok)."""
    half_a, half_b = [], []
    for k in keys:
        perm = rng.permutation(len(k))
        h = len(k) // 2
        ka = [k[i] for i in perm[:h]]
        kb = [k[i] for i in perm[h:]]
        if len(ka) < MIN_HALF_BLOCKS or len(kb) < MIN_HALF_BLOCKS:
            return None, False
        half_a.append(ka)
        half_b.append(kb)
    return (half_a, half_b), True


# ---------------------------------------------------------------- smoothing

def smoothing_targets(data):
    """(var, season, patch points, months) targets.  Only the MAIN selection
    (kind='patch', |amp|=2, audit R8 #11): the +/-1 K pairs sit on the same
    centres and would make the RBF system singular (duplicated points add no
    spatial information)."""
    targets = []
    for var in SMOOTH_VARS:
        if var not in data.variables:
            continue
        for season in MAIN_SEASONS:
            months = data.season_months(season)
            if len(months) != len(dict(rr.SEASONS)[season]):
                continue
            points = []
            for pid in data.main_pair_ids:
                d = data.pairs[pid]
                if not d["lat_c"]:
                    continue
                if pid not in data.blocks_wc():
                    continue
                if data.seasonal(data.wc_seasonal, "pair_id", pid, season, var,
                                 "glob") is None:
                    continue
                points.append((pid, float(d["lat_c"]), float(d["lon_c"])))
            targets.append((var, season, points, months))
    return targets


def _smooth_boot_status(boot_info):
    """'ok' only when enough bootstrap replicates SUCCEEDED (R8c #5); with
    too few valid replicates the field is still written but the entry never
    claims an ok uncertainty."""
    if boot_info.get("n_ok", 0) >= 2:
        return "ok"
    return "uncertainty_nonestimable"


def smooth_all(data, od, draws_cache, B, smooth_boot_n):
    log = {}
    smooth_dir = os.path.join(od, "smoothed")
    os.makedirs(smooth_dir, exist_ok=True)
    grid_lat = -44.75 + 0.5 * np.arange(180, dtype="float64")
    grid_lon = 0.25 + 0.5 * np.arange(720, dtype="float64")
    ir_glob = data.reg_idx["glob"]
    for var, season, points, months in smoothing_targets(data):
        key = f"{var}_{season}"
        if len(points) < MIN_PATCHES_SMOOTH:
            log[key] = {"status": "skipped",
                        "reason": f"only {len(points)} patches (< "
                                  f"{MIN_PATCHES_SMOOTH})"}
            continue
        iv = data.var_idx[var]
        w = rr.season_weight(months)
        entries = {pid: data.blocks_wc()[pid] for pid, _la, _lo in points}
        denoms = {pid: (data.integral(data.pairs[pid]["warm"])
                        - data.integral(data.pairs[pid]["cold"]))
                  for pid, _la, _lo in points}
        common = data.common_keys(list(entries.values()), season)
        if common is None or any(len(k) == 0 for k in common):
            log[key] = {"status": "skipped",
                        "reason": "a month of the season has no common blocks"}
            continue

        def sens_fn(month_keys, points=points, entries=entries, denoms=denoms,
                    iv=iv, months=months, w=w, ir_glob=ir_glob,
                    common=common, season=season):
            S = np.full(len(points), np.nan)
            SE = np.full(len(points), np.nan)
            keys = month_keys if month_keys is not None else common
            for ip, (pid, _la, _lo) in enumerate(points):
                e = entries[pid]
                im = select_months(e, season)
                arr_list = [e["arr"][im[j], :, iv, ir_glob][
                    _pos_of(sorted(e["keys"][m]), keys[j])]
                    for j, m in enumerate(months)]
                S[ip], SE[ip], _st, _n = _sens_from_lists(arr_list, months,
                                                          denoms[pid])
            return S, SE

        lat_c = np.array([p[1] for p in points])
        lon_c = np.array([p[2] for p in points])
        sm = Smoother(lat_c, lon_c, sens_fn)
        if not sm.prepare():
            log[key] = {"status": "skipped", "reason": sm.skip_reason}
            continue
        lam, lam_info = sm.choose_lambda(months, common)
        if lam is None:
            log[key] = {"status": "skipped", "reason": lam_info.get("reason"),
                        "split_half": lam_info}
            continue
        try:
            chi2n = sm.chi2_over_n(lam)
            vals = sm.evaluate(lam, grid_lat, grid_lon)
        except Exception as e:                    # noqa: BLE001 (reported)
            log[key] = {"status": "skipped",
                        "reason": ("final smoothing fit failed: "
                                   f"{type(e).__name__}: {e}"),
                        "split_half": lam_info}
            continue
        dcs = draws_cache.draws(common)
        step = max(1, B // max(1, smooth_boot_n))
        key_lists = []
        for bidx in range(0, min(B, dcs[0].shape[0]), step):
            key_lists.append([[common[j][i] for i in dcs[j][bidx]]
                              for j in range(len(months))])
        spread, boot_info = sm.bootstrap_spread(lam, grid_lat, grid_lon,
                                                key_lists)
        status = _smooth_boot_status(boot_info)
        rel = f"smoothed/{var}_{season}_glob.npz"   # R8c #6: consumers read
        # this name from the analysis batch MANIFEST / this log entry, never
        # by building a suffixed name themselves
        np.savez(os.path.join(od, rel),
                 lat=grid_lat, lon=grid_lon,
                 S_1e9=(vals * 1e9).astype(np.float32),
                 boot_sd_1e9=(spread * 1e9).astype(np.float32),
                 lam=lam, chi2_over_n=chi2n, n=sm.n,
                 scale=float(sm.scale), lat_c=lat_c, lon_c=lon_c,
                 exploratory=np.bool_(data.exploratory),
                 months=np.array(months, dtype=np.int64),
                 common_blocks_per_month=np.array([len(k) for k in common],
                                                  dtype=np.int64),
                 boot_state=np.array(boot_info["state"], dtype="<U16"),
                 note=np.array(SMOOTH_NOTE))
        log[key] = {"status": status, "lam": lam, "scale": float(sm.scale),
                    "chi2_over_n": chi2n, "n": sm.n,
                    "file": rel,
                    "n_boot_reps": boot_info["n_ok"], "boot": boot_info,
                    "common_blocks_per_month": [len(k) for k in common],
                    "months": list(months),
                    **({"uncertainty_reason":
                        "fewer than 2 valid smoothing bootstrap replicates "
                        f"({boot_info['n_ok']} of {boot_info['n_attempted']}"
                        f" succeeded); {boot_info['fail_reasons']}"}
                       if status != "ok" else {}),
                    "split_half": lam_info,
                    "note": SMOOTH_NOTE}
    return log


def _pos_of(own_keys, wanted_keys):
    return np.array([own_keys.index(k) for k in wanted_keys], dtype=np.int64)

# ------------------------------------------------------------------- CLI

def main_pair_rows(data):
    """The standard kind='patch', |amp|=2 pairs actually entering the main
    statistics (audit R8 #11); written out so figures and readers share one
    explicit list."""
    rows = []
    for pid in data.main_pair_ids:
        d = data.pairs[pid]
        rows.append({"pair_id": pid, "kind": d["kind"],
                     "patch_id": d["patch_id"], "lat_c": d["lat_c"],
                     "lon_c": d["lon_c"]})
    return rows


def _write_analysis_outputs(data, od, args, t0, timings):
    """Write every analysis product into the staging dir (audit R8 #3)."""
    suffix = data.suffix

    def out_path(name):
        root, ext = os.path.splitext(name)
        return os.path.join(od, root + suffix + ext)

    planned = []

    def out_csv(name, cols, rows):
        write_csv(out_path(name), cols, rows)
        planned.append(f"{os.path.splitext(name)[0]}{suffix}.csv")

    draws_cache = DrawCache(args.bootstrap_B, args.bootstrap_seed)

    t_stage = time.time()

    # ---- 1. unconditional tables (audit R6 #11)
    sens = sensitivity_rows(data)
    out_csv("sensitivity_barsugli.csv", SENS_COLS, sens)
    wcr = warm_cold_rows(data)
    out_csv("sensitivity_warm_cold.csv", WC_COLS, wcr)
    out_csv("noise_report.csv", NOISE_COLS, noise_rows(data, sens))
    out_csv("main_pair_ids.csv", MAINPAIR_COLS, main_pair_rows(data))
    timings["tables_s"] = round(time.time() - t_stage, 2)
    t_stage = time.time()

    # ---- 2. check quantities (design s9)
    zero_rows, zero_status = zero_check_rows(data)
    out_csv("zero_check.csv", ZERO_COLS, zero_rows)
    uni_rows, uni_skipped = uniform_response_rows(data)
    out_csv("uniform_response.csv", UNIF_COLS, uni_rows)
    amp_rows, amp_nonest = amplitude_rows(data, draws_cache)
    out_csv("amplitude_dependence.csv", AMP_COLS, amp_rows)
    out_csv("additivity.csv", ADD_COLS, additivity_rows(data))
    sstf_rows = sst_following_rows(data, args.bootstrap_B,
                                   args.bootstrap_seed)
    out_csv("sst_following.csv", SSTF_COLS, sstf_rows)
    timings["checks_s"] = round(time.time() - t_stage, 2)
    t_stage = time.time()

    # ---- 3. block bootstrap, season by season (audit R8 #9/#15)
    boot_rows = bootstrap(data, args.bootstrap_B, args.bootstrap_seed)
    out_csv("bootstrap_se.csv", BOOT_COLS, boot_rows)
    corr_rows, corr_info, corr_nonest = correlation_rows(
        data, draws_cache, args.bootstrap_B, pair_ids=data.main_pair_ids)
    out_csv("warm_cold_correlation.csv", CORR_COLS, corr_rows)
    corr_xinfo = None
    corr_xnonest = []
    extra_pids = [p for p in sorted(data.pairs) if p not in
                  set(data.main_pair_ids)]
    if extra_pids:
        corr_xrows, corr_xinfo, corr_xnonest = correlation_rows(
            data, draws_cache, args.bootstrap_B, pair_ids=extra_pids)
        out_csv("warm_cold_correlation_extras.csv", CORRX_COLS, corr_xrows)
    timings["bootstrap_s"] = round(time.time() - t_stage, 2)
    t_stage = time.time()

    # ---- 4. smoothing (optional; failures never touch the tables above)
    smoothing_log = {} if args.no_smooth else smooth_all(
        data, od, draws_cache, args.bootstrap_B, args.smooth_boot_n)
    timings["smoothing_s"] = round(time.time() - t_stage, 2)

    log = {"tool": "sst_patch/barsugli_analysis.py",
           "code_sha256": CODE_SHA256,
           "reduce_dir": os.path.abspath(data.dir),
           "upstream_batch_id": data.batch.get("batch_id"),
           "identity": data.log.get("identity"),
           "exploratory": data.exploratory,
           "output_suffix": suffix,
           "zero_check": zero_status,
           "uncertainty_nonestimable": {
               "reason": NONEST_REASON,
               "amplitude_patches": amp_nonest,
               "correlation_groups": corr_nonest + corr_xnonest,
               "bootstrap_rows": sum(
                   1 for r in boot_rows
                   if r["SE_state"] == SE_STATE_NONEST),
               "sst_following_rows": sum(
                   1 for r in sstf_rows if r["SE_state"] == SE_STATE_NONEST),
           },
           "n_sensitivity_rows": len(sens), "n_pairs": len(data.pairs),
           "pairs": {pid: d["kind"] for pid, d in sorted(data.pairs.items())},
           "main_pairs": list(data.main_pair_ids),
           "main_pairs_rule": f"kind == 'patch' and |amp| == {MAIN_AMP_K:g} K "
                              "(audit R8 #11); all other kinds go to the "
                              "extras tables / figures",
           "warm_cold_correlation": {"main": corr_info, "extras": corr_xinfo},
           "sst_following_intercept": SSTF_INTERCEPT_NOTE,
           "seasons_missing_months": data.seasons_missing_months,
           **({"note_missing_seasons":
               rr.missing_seasons_note(data.seasons_missing_months)}
              if data.seasons_missing_months else {}),
           **({"uniform_response_skipped": uni_skipped}
              if uni_skipped else {}),
           "uniform_pairs": [pid for pid, d in data.pairs.items()
                             if d["kind"] == "uniform"],
           "bootstrap": {"B": args.bootstrap_B,
                         "seed": args.bootstrap_seed,
                         "method": "blocks resampled within each month on "
                                   "the common per-month key sets; the same "
                                   "indices for every condition sharing "
                                   "those keys (audit R8 #9)"},
           "smoothing": smoothing_log,
           "caption": caption_info(data.log),
           "timings_s": timings,
           "peak_rss_mb": ru_maxrss_mb(),
           "seconds": round(time.time() - t0, 2)}
    log_name = f"analysis_log{suffix}.json"
    with open(os.path.join(od, log_name), "w") as f:
        json.dump(log, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    planned.append(log_name)
    for root, _dirs, names in os.walk(os.path.join(od, "smoothed")):
        for fn in names:
            planned.append(os.path.relpath(os.path.join(root, fn), od)
                           .replace(os.sep, "/"))
    return log, planned, zero_status


def run_analysis(reduce_dir, out_dir, args):
    t0 = time.time()
    timings = {}
    data = ReduceData(reduce_dir)
    staging = out_dir + ".staging_" + utc_compact()
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    try:
        log, planned, zero_status = _write_analysis_outputs(
            data, staging, args, t0, timings)
        batch = {
            "stage": "analysis",
            "tool": "sst_patch/barsugli_analysis.py",
            "code_sha256": CODE_SHA256,
            "created_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "upstream": {"stage": "reduce",
                         "batch_id": data.batch.get("batch_id")},
            "parameters": {"bootstrap_B": args.bootstrap_B,
                           "bootstrap_seed": args.bootstrap_seed,
                           "smooth_boot_n": args.smooth_boot_n,
                           "no_smooth": bool(args.no_smooth)},
            "exploratory": data.exploratory,
            "conditions": data.batch.get("conditions"),
            "n_blocks": data.batch.get("n_blocks"),
            "seasons_missing_months": data.seasons_missing_months,
        }
        batch["batch_id"] = rr.sha256_bytes(rr.canonical_json_bytes(
            {k: batch[k] for k in ("stage", "code_sha256", "upstream",
                                   "parameters", "exploratory")}))
        rr.write_batch_manifest(staging, batch, planned)
        rr.publish_staging(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return log


def main(argv=None):
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reduce-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--geometry", default=None,
                    help="(unused input kept for CLI compatibility; the "
                         "footprint comes from sst_following_blocks)")
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=20260919)
    ap.add_argument("--smooth-boot-n", type=int, default=200)
    ap.add_argument("--no-smooth", action="store_true")
    args = ap.parse_args(argv)
    if not args.no_smooth and args.bootstrap_B < 2:
        raise AnalysisError("--bootstrap-B must be >= 2")

    log = run_analysis(args.reduce_dir, args.out_dir, args)
    zc = log.get("zero_check", {})
    if zc.get("has_zero_condition") and zc.get("status") == "fail":
        print("WARNING: zero-perturbation check FAILED: max |zero - base| = "
              f"{zc.get('max_abs_diff')!r} at {zc.get('where')!r}")
    print(f"analysis -> {args.out_dir} in {log['seconds']} s "
          f"({log['n_sensitivity_rows']} sensitivity rows, "
          f"{log['n_pairs']} pairs, {len(log['main_pairs'])} main)"
          + (" [EXPLORATORY]" if log["exploratory"] else ""))
    if log.get("note_missing_seasons"):
        print("NOTE: " + log["note_missing_seasons"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
