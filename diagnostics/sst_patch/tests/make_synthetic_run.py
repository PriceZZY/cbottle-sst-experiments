#!/usr/bin/env python3
"""Build a small synthetic run directory that follows sst_patch/INTERFACE.md v2
exactly, for self-testing reduce_runs / barsugli_analysis / make_figures.

Writes everything the v2 reducer expects: experiment_identity.json in the real
v2 shape {"identity_sha256", "payload"} whose payload binds the geometry /
masks / layout by input_sha256 (audit R8 #1/#14 -- the structure matches
tests/fixtures/smoke_v2_meta), run_manifest.json v2
(pair_id condition records), time_table.json (strat4x6h-sha256-v1, built with
the reducer's own code), condition_audit.jsonl in the s6/s8 shape (worker +
identity_sha256 + audit_times; one condition gets a second worker line to
exercise the multi-worker consistency check), hpx_ocean_mask.npz and
per-sample-seeded unit files (seeds, hour_bin, identity_sha256).  Cached runs
from the _ensure* helpers are bound to this file's sha256 and the build
arguments (build_info.json); either change rebuilds from scratch (R8 #14).

Geometry: 49152 Fibonacci-sphere points -- approximately equal-area, NOT true
HEALPix nside 64 (fine: all statistics are plain pixel means and the truth is
normalised on the same pixels).

Conditions: base; zero; n_patches patch pairs (+/-2 K); a patch_amp pair
(+/-1 K) on the first patch; a patch_sum pair (first + middle patch, +/-2 K
each); a uniform +/-2 K pair over the synthetic ocean.

Fields = climatology(lat, lon, month) + response + noise, stored float32.
  * shared noise (per sample, seeded by seed_k only): identical across
    conditions for the same (month, block, k), cancels exactly in paired
    differences (common random numbers);
  * block noise (one draw shared by the 4 samples of a block,
    condition-dependent): survives pairing and is perfectly correlated within
    a block -- the component that makes block-level SE necessary (R6 #3);
  * cond noise (per sample, condition-dependent): independent within a block.
  base and zero carry no condition-dependent noise (identical inputs + common
  random numbers -> bitwise-identical fields; the zero check must find 0).

Responses (known truth, written to synthetic_truth.json):
  * patch family (kinds patch / patch_amp / patch_sum): for variable v (not
    sst) the global pixel mean of the response is
        g_v = [ sum_m sign_v S_true_v(m) I2_m (a/2) (1 + C (a/2)^2) + int_v ]
              * 1e-9 / conv_v
    with a the signed amplitude in K, I2_m the +2 K area integral of member m,
    cubic C = 0.12 (amplitude dependence: S_a2 = S (1+C), S_a1 = S (1+C/4)),
    and int_v an explicit interaction term only for patch_sum (the additivity
    residual).  sign_v = -1 for rsut/rlut so that rtnet_rel = -(rsut + rlut)
    has sensitivity S_true_rsut + S_true_rlut.  The spatial shape is a fixed
    pattern phi_v with unit pixel mean.
  * sst: response = ALPHA_FOLLOW * dsst_hpx (the 1-deg dSST field mapped to
    pixels by the containing cell) -- the SST-following regression recovers
    ALPHA_FOLLOW.
  * uniform: t2m = amp * (g_ocn on ocean pixels, g_lnd on land), tpf =
    amp * u_tpf * phi, sst = ALPHA_FOLLOW * amp on ocean; other vars 0.

Usage:
  make_synthetic_run.py --out-dir RUN [--n-patches 12] [--months all|1,2,...]
      [--n-blocks 3] [--seed-base 1000] [--time-seed 20260919]
      [--shared-noise-amp 0.5] [--block-noise-amp 0.0] [--cond-noise-amp 0.0]
      [--modality synthetic-era5]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import zlib
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SST_PATCH = os.path.dirname(HERE)
sys.path.insert(0, SST_PATCH)
import build_patches as bp  # noqa: E402
import patchlib as pl  # noqa: E402
import reduce_runs as rr  # noqa: E402
from make_hpx_mask import ocean_at_pixels  # noqa: E402

NPIX = rr.NPIX
BLOCK_SIZE = rr.BLOCK_SIZE
VARS = ("t850", "tpf", "t2m", "rsut", "rlut", "sst")
TPF_CONV = 86400.0
SIGMA = {"t850": 0.5, "tpf": 2.0e-5, "t2m": 0.7, "rsut": 1.5, "rlut": 1.5,
         "sst": 0.4}                     # K, kg m-2 s-1, K, W m-2, W m-2, K
S_SCALE = {"t850": 8.0, "tpf": 2.5, "t2m": 6.0, "rsut": 4.0, "rlut": 3.0,
           "sst": 0.0}   # sst responds as ALPHA_FOLLOW * dsst, not S * I * phi
PHI_COEFFS = {"t850": (0.5, 0.2), "tpf": (-0.6, 0.3), "t2m": (0.4, 0.1),
              "rsut": (0.3, -0.2), "rlut": (-0.4, 0.15)}
UNIFORM_G = {"g_ocn": 0.40, "g_lnd": 0.10, "u_tpf_mm_day_per_K": 0.15}
ALPHA_FOLLOW = 0.75
CUBIC_C = 0.12            # amplitude dependence: S_a2 = S(1+C), S_a1 = S(1+C/4)
EPS_INTERACT = 0.06       # explicit patch_sum interaction (additivity residual)
ALL_VARS_OUT = list(VARS) + ["rtnet_rel"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def fibonacci_geometry(n=NPIX):
    i = np.arange(n, dtype="float64")
    z = 1.0 - 2.0 * (i + 0.5) / n
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(math.pi * (3.0 - math.sqrt(5.0)) * i) % 360.0
    return lat, lon


def synthetic_land_mask(lat1, lon1):
    """Ocean everywhere except |lat| in [40, 55] and a blob (30-40S, 150-170E)."""
    m = np.ones((lat1.size, lon1.size))
    m[np.ix_((np.abs(lat1) >= 40.0) & (np.abs(lat1) <= 55.0),
             np.ones(lon1.size, bool))] = 0.0
    m[np.ix_((lat1 >= -40.0) & (lat1 <= -30.0),
             (lon1 >= 150.0) & (lon1 <= 170.0))] = 0.0
    return m


def field_at_pixels(field, lat, lon):
    """1-deg field sampled at pixel centres by the containing cell (the
    INTERFACE v2 s5 mapping rule, same as the ocean mask)."""
    ilat = np.clip(np.floor(np.asarray(lat, dtype="float64") + 90.0),
                   0, field.shape[0] - 1).astype(int)
    ilon = np.clip(np.floor(np.mod(np.asarray(lon, dtype="float64"), 360.0)),
                   0, field.shape[1] - 1).astype(int)
    return field[ilat, ilon]


def climatology(var, hlat, hlon, month):
    la, lo = np.deg2rad(hlat), np.deg2rad(hlon)
    seasonal = 2.0 * math.pi * month / 12.0
    if var == "t850":
        return 285.0 - 25.0 * np.sin(la) ** 2 + 3.0 * np.cos(la) * np.cos(lo + seasonal)
    if var == "t2m":
        return 288.0 - 27.0 * np.sin(la) ** 2 + 4.0 * np.cos(la) * np.cos(lo + seasonal + 1.0)
    if var == "tpf":
        return 1.0e-5 * (4.0 + 3.0 * np.cos(la) * np.cos(lo - seasonal))
    if var == "rsut":
        return 120.0 - 40.0 * np.cos(la) ** 2 + 5.0 * np.cos(lo - seasonal)
    if var == "rlut":
        return 230.0 - 60.0 * np.cos(la) ** 2 - 5.0 * np.cos(lo + seasonal)
    if var == "sst":
        return 292.0 - 12.0 * np.cos(la) ** 2 + 2.0 * np.cos(lo - seasonal)
    raise ValueError(var)


def phi_pattern(var, hlat, hlon):
    """Known spatial pattern with unit pixel mean on this geometry."""
    a, b = PHI_COEFFS.get(var, (0.2, 0.1))
    la, lo = np.deg2rad(hlat), np.deg2rad(hlon)
    p = 1.0 + a * np.cos(2.0 * la) + b * np.cos(lo - la)
    return p / p.mean()


def s_true_value(var, lat_c, lon_c):
    """Signed truth sensitivity in 1e-9 display units, in the analysis
    convention S = response / integral: rsut and rlut respond with -S (so
    rtnet_rel = -(rsut + rlut) responds with +(A_rsut + A_rlut))."""
    if var == "rtnet_rel":
        return -(s_true_value("rsut", lat_c, lon_c)
                 + s_true_value("rlut", lat_c, lon_c))
    shape = math.cos(math.radians(lon_c - 120.0)) * \
        (1.0 + 0.5 * math.cos(2.0 * math.radians(lat_c)))
    a = S_SCALE[var] * shape
    return -a if var in ("rsut", "rlut") else a


def parse_months(text):
    if text.strip() == "all":
        return list(range(1, 13))
    return sorted(int(t) for t in text.split(",") if t.strip())


# ------------------------------------------------------------------ records

def _cond(cond_id, kind, pair_id, dsst_file, dsst_sha256, amp, geom=None,
          members=None, mask_sha=None, ocean_mean=None, region=None):
    return {"cond_id": cond_id, "kind": kind, "pair_id": pair_id,
            "dsst_file": dsst_file, "dsst_sha256": dsst_sha256 or "",
            "patch_id": None if geom is None else geom["id"],
            "members": members, "amp": amp,
            "lat_c": None if geom is None else geom["lat_c"],
            "lon_c": None if geom is None else geom["lon_c"],
            "dlat_full": None if geom is None else geom["dlat"],
            "dlon_full": None if geom is None else geom["dlon"],
            "basin": None if geom is None else geom["basin"],
            "region": region, "mask_sha256": mask_sha,
            "ocean_mean_dsst_K": ocean_mean}


def _geomkw(g, amp):
    return dict(lat_c=g["lat_c"], lon_c=g["lon_c"],
                dlat_full=g["dlat"], dlon_full=g["dlon"], amp=amp)


def _audit_record(cond, field, integral_1deg, pix_area_km2, hlat, hlon):
    if field is None:
        hpx = np.zeros(NPIX)
    else:
        hpx = field_at_pixels(field, hlat, hlon)
    imax = int(np.argmax(np.abs(hpx)))
    return {"cond_id": cond["cond_id"], "dsst_sha256": cond["dsst_sha256"],
            "integral_1deg_K_km2": 0.0 if integral_1deg is None else integral_1deg,
            "integral_hpx_K_km2": float(hpx.sum() * pix_area_km2),
            "max_abs_hpx_K": float(np.abs(hpx).max()),
            "argmax_lat": float(hlat[imax]), "argmax_lon": float(hlon[imax]),
            "n_pix_changed": int((np.abs(hpx) > 0).sum()),
            "encoded_condition_max_abs_diff": float(np.abs(hpx).max()),
            "encoded_condition_n_changed": int((np.abs(hpx) > 0).sum()),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


# ----------------------------------------------------------------- builder

def build_run(out_dir, layout_csv=None, n_patches=12, months=None, n_blocks=3,
              seed_base=1000, time_seed=20260919, shared_noise_amp=0.5,
              block_noise_amp=0.0, cond_noise_amp=0.0, modality="synthetic-era5",
              year=rr.CARRIER_YEAR):
    if n_patches < 2:
        raise SystemExit("--n-patches must be >= 2 (need a patch_sum pair)")
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} already exists; remove it first")
    months = list(range(1, 13)) if months is None else months
    if not 1 <= n_blocks <= rr.MAX_BLOCKS:
        raise SystemExit(f"--n-blocks must be 1..{rr.MAX_BLOCKS}")
    layout_csv = layout_csv or os.path.join(SST_PATCH, "barsugli2006_fig3_layout.csv")
    os.makedirs(out_dir)
    t_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- synthetic grids, geometry, masks
    lat1, lon1 = pl.canonical_grid()
    mask1 = synthetic_land_mask(lat1, lon1)
    mask_nc = os.path.join(out_dir, "ocean_mask_1deg.nc")
    with pl.netcdf_file(mask_nc, "w") as f:
        f.createDimension("lat", lat1.size)
        f.createDimension("lon", lon1.size)
        v = f.createVariable("lat", "d", ("lat",))
        v[:] = lat1
        v.units = "degrees_north"
        v = f.createVariable("lon", "d", ("lon",))
        v[:] = lon1
        v.units = "degrees_east"
        v = f.createVariable("ocean_mask", "d", ("lat", "lon"))
        v[:] = mask1
    hlat, hlon = fibonacci_geometry()
    geometry_path = os.path.join(out_dir, "hpx_geometry.npz")
    np.savez(geometry_path, lat=hlat, lon=hlon, nside=np.int64(64),
             pixel_order=np.array("NEST"),
             note=np.array("synthetic Fibonacci sphere, not true HEALPix"))
    ocn_hpx = ocean_at_pixels(mask1, hlat, hlon)
    mask_hpx_path = os.path.join(out_dir, "hpx_ocean_mask.npz")
    np.savez(mask_hpx_path, ocean=ocn_hpx)
    mask_sha = sha256_file(mask_nc)

    # ---- dSST files
    with open(layout_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    idx = np.unique(np.round(np.linspace(0, len(rows) - 1, n_patches)).astype(int))
    subset = [rows[i] for i in idx]
    geom = {r["id"]: dict(id=r["id"], lat_c=float(r["lat_c"]),
                          lon_c=float(r["lon_c"]), dlat=float(r["dlat_full"]),
                          dlon=float(r["dlon_full"]), basin=r["basin"])
            for r in subset}
    dsst_dir = os.path.join(out_dir, "dsst")
    _layout_subset_path = _write_subset_csv(out_dir, subset)
    bp.build(("csv", _layout_subset_path), [2.0, -2.0],
             mask_nc, "ocean_mask", os.path.join(dsst_dir, "a2"))
    bp.build(("csv", _write_subset_csv(out_dir, [subset[0]])), [1.0, -1.0],
             mask_nc, "ocean_mask", os.path.join(dsst_dir, "a1"))
    with open(os.path.join(dsst_dir, "a2", "manifest.json")) as f:
        man_a2 = json.load(f)
    with open(os.path.join(dsst_dir, "a1", "manifest.json")) as f:
        man_a1 = json.load(f)

    def patch_rec(manifest, pid, amp):
        return next(r for r in manifest["files"]
                    if r["patch_id"] == pid and float(r["amp"]) == amp)

    pid_a, pid_b = subset[0]["id"], subset[len(subset) // 2]["id"]
    pid_amp = subset[0]["id"]
    extra = {}
    for tag, field in (
            ("sum_w", pl.patch_field(pl.Patch(pid_a, **_geomkw(geom[pid_a], 2.0)), lat1, lon1, mask1)
             + pl.patch_field(pl.Patch(pid_b, **_geomkw(geom[pid_b], 2.0)), lat1, lon1, mask1)),
            ("sum_c", pl.patch_field(pl.Patch(pid_a, **_geomkw(geom[pid_a], -2.0)), lat1, lon1, mask1)
             + pl.patch_field(pl.Patch(pid_b, **_geomkw(geom[pid_b], -2.0)), lat1, lon1, mask1)),
            ("unif_w", np.where(mask1 == 1.0, 2.0, 0.0)),
            ("unif_c", np.where(mask1 == 1.0, -2.0, 0.0)),
            ("zero", np.zeros_like(mask1))):
        path = os.path.join(dsst_dir, f"dsst_{tag}.nc")
        pl.write_patch_nc(path, field, lat1, lon1)
        extra[tag] = {"path": path, "sha256": sha256_file(path), "field": field}

    # ---- condition records (INTERFACE v2 s1 / s4)
    conds = [_cond("base", "base", None, None, "", None)]
    for r in subset:
        pid = r["id"]
        for amp in (2.0, -2.0):
            rec = patch_rec(man_a2, pid, amp)
            conds.append(_cond(f"{pid}_{'w' if amp > 0 else 'c'}", "patch",
                               f"{pid}_a2",
                               os.path.join(dsst_dir, "a2", rec["filename"]),
                               rec["sha256"], amp, geom=geom[pid],
                               mask_sha=mask_sha,
                               ocean_mean=rec["ocean_mean_dsst_K"]))
    for amp in (1.0, -1.0):
        rec = patch_rec(man_a1, pid_amp, amp)
        conds.append(_cond(f"{pid_amp}_a1_{'w' if amp > 0 else 'c'}",
                           "patch_amp", f"{pid_amp}_a1",
                           os.path.join(dsst_dir, "a1", rec["filename"]),
                           rec["sha256"], amp, geom=geom[pid_amp],
                           mask_sha=mask_sha,
                           ocean_mean=rec["ocean_mean_dsst_K"]))
    for tag, amp in (("sum_w", 2.0), ("sum_c", -2.0)):
        info = extra[tag]
        mean, _u, _w, _m = pl.patch_stats(info["field"], lat1, mask1)
        conds.append(_cond(f"{pid_a}_{pid_b}_a2_{'w' if amp > 0 else 'c'}",
                           "patch_sum", f"{pid_a}_{pid_b}_a2", info["path"],
                           info["sha256"], amp, members=[pid_a, pid_b],
                           mask_sha=mask_sha, ocean_mean=mean))
    for tag, amp in (("unif_w", 2.0), ("unif_c", -2.0)):
        info = extra[tag]
        mean, _u, _w, _m = pl.patch_stats(info["field"], lat1, mask1)
        conds.append(_cond(f"UNIF_a2_{'w' if amp > 0 else 'c'}", "uniform",
                           "UNIF_a2", info["path"], info["sha256"], amp,
                           mask_sha=mask_sha, ocean_mean=mean,
                           region="global ocean"))
    conds.append(_cond("zero", "zero", None, extra["zero"]["path"],
                       extra["zero"]["sha256"], 0.0, mask_sha=mask_sha,
                       ocean_mean=0.0))

    # ---- responses (known truth)
    phi = {v: phi_pattern(v, hlat, hlon) for v in VARS}
    area1 = {pid: rr.area_integral_of_field(
        pl.patch_field(pl.Patch(pid, **_geomkw(geom[pid], 2.0)), lat1, lon1, mask1),
        lat1) for pid in geom}
    resp = {"base": np.zeros((len(VARS), NPIX)),
            "zero": np.zeros((len(VARS), NPIX))}
    resp_glob = {"base": {v: 0.0 for v in VARS},
                 "zero": {v: 0.0 for v in VARS}}
    for c in conds:
        cid = c["cond_id"]
        if cid in resp:
            continue
        r = np.zeros((len(VARS), NPIX))
        resp_glob[cid] = {v: 0.0 for v in VARS}
        if c["kind"] in ("patch", "patch_amp", "patch_sum"):
            members = [c["patch_id"]] if c["kind"] != "patch_sum" else c["members"]
            a_half = float(c["amp"]) / 2.0
            for iv, v in enumerate(VARS):
                if v == "sst":
                    continue
                st = {m: s_true_value(v, geom[m]["lat_c"], geom[m]["lon_c"])
                      for m in members}
                g = sum(st[m] * area1[m] * a_half * (1.0 + CUBIC_C * a_half ** 2)
                        for m in members)
                if c["kind"] == "patch_sum":
                    ia, ib = area1[members[0]], area1[members[1]]
                    st_sum = sum(st.values()) / len(st)
                    g += EPS_INTERACT * st_sum * a_half * 2.0 * ia * ib / (ia + ib)
                g *= 1e-9 / (TPF_CONV if v == "tpf" else 1.0)
                r[iv] = g * phi[v]
                resp_glob[cid][v] = g
        elif c["kind"] == "uniform":
            amp = float(c["amp"])
            r[VARS.index("t2m")] = amp * np.where(ocn_hpx, UNIFORM_G["g_ocn"],
                                                  UNIFORM_G["g_lnd"])
            resp_glob[cid]["t2m"] = float(r[VARS.index("t2m")].mean())
            r[VARS.index("tpf")] = amp * (UNIFORM_G["u_tpf_mm_day_per_K"]
                                          / TPF_CONV) * phi["tpf"]
            resp_glob[cid]["tpf"] = float(r[VARS.index("tpf")].mean())
        field, _la, _lo = pl.read_patch_nc(c["dsst_file"])
        r[VARS.index("sst")] = ALPHA_FOLLOW * field_at_pixels(field, hlat, hlon)
        resp_glob[cid]["sst"] = float(r[VARS.index("sst")].mean())
        resp[cid] = r

    # ---- experiment identity, manifest, time table, condition audit
    window = (np.linspace(-1.5, 1.5, len(months))[:, None, None] + 290.0
              + 8.0 * np.cos(np.deg2rad(lat1))[:, None] * np.ones((1, 1, 360)))
    base_window_sha = hashlib.sha256(
        window.astype(np.float32).tobytes(order="C")).hexdigest()
    payload = {
        "checkpoints": [
            {"name": "cBottle-3d/training-state-000512000.checkpoint",
             "bytes": 1000, "sha256": "0" * 64},
            {"name": "cBottle-3d/training-state-002048000.checkpoint",
             "bytes": 2000, "sha256": "1" * 64},
            {"name": "cBottle-3d/training-state-009856000.checkpoint",
             "bytes": 3000, "sha256": "2" * 64}],
        "versions": {"python": "3.synthetic", "torch": "synthetic",
                     "earth2studio": "synthetic", "cbottle": "synthetic",
                     "numpy": np.__version__, "xarray": "synthetic"},
        "model": "cBottle-3D-synthetic",
        "modality": modality,
        "sampler_steps": 28,
        "sigma_max": 80.0,
        "block_size": BLOCK_SIZE,
        "carrier_year": year,
        "months": months,
        "variables": list(VARS),
        "base_state": {"kind": "climatology", "clim_years": [1971, 2020],
                       "base_window_sha256": base_window_sha},
        "input_sha256": {
            "ocean_mask_nc": mask_sha,
            "geometry": sha256_file(geometry_path),
            "hpx_ocean_mask": sha256_file(mask_hpx_path),
            "layout_csv": sha256_file(_layout_subset_path)},
        "inputs": {"ocean_mask_nc": os.path.abspath(mask_nc)},
        "code_sha256": {"runner_core.py": "4" * 64, "run_worker.py": "5" * 64},
        "time_algorithm": rr.TIME_ALGORITHM,
        "time_seed": int(time_seed),
        "seed_algorithm": "per_sample_latents_v1",
        "seed_base": int(seed_base),
        "sampling_path": "per_sample_latents_v1",
    }
    identity_sha = rr.sha256_bytes(canonical_json(payload))
    with open(os.path.join(out_dir, "experiment_identity.json"), "w") as f:
        json.dump({"identity_sha256": identity_sha, "payload": payload},
                  f, indent=2, sort_keys=True)
        f.write("\n")
    config = {"run_name": os.path.basename(out_dir), "n_blocks": n_blocks,
              "cond_ids": [c["cond_id"] for c in conds]}
    config_sha = rr.sha256_bytes(canonical_json(config))
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as f:
        json.dump({"run_name": config["run_name"],
                   "identity_sha256": identity_sha,
                   "config_history": [{"utc": t_start,
                                       "config_sha256": config_sha,
                                       "n_blocks": n_blocks,
                                       "cond_ids": config["cond_ids"]}],
                   "conditions": conds, "months": months, "n_blocks": n_blocks,
                   "block_size": BLOCK_SIZE, "variables": list(VARS),
                   "units_expected": len(conds) * len(months) * n_blocks},
                  f, indent=2, sort_keys=True)
        f.write("\n")
    table = rr.build_time_table(time_seed, months, n_blocks, year)
    with open(os.path.join(out_dir, "time_table.json"), "w") as f:
        json.dump({"time_seed": int(time_seed), "algorithm": rr.TIME_ALGORITHM,
                   "times": table}, f, indent=1, sort_keys=True)
        f.write("\n")
    pix_area_km2 = 4.0 * math.pi * rr.R_EARTH_KM ** 2 / NPIX
    audit_times = table[f"{min(months):02d}"][0]     # s8: block 0, earliest month
    with open(os.path.join(out_dir, "condition_audit.jsonl"), "w") as f:
        for c in conds:
            if c["cond_id"] == "base":
                rec = _audit_record(c, None, None, pix_area_km2, hlat, hlon)
            else:
                field, _la, _lo = pl.read_patch_nc(c["dsst_file"])
                rec = _audit_record(c, field, rr.area_integral_of_field(field, lat1),
                                    pix_area_km2, hlat, hlon)
            rec["worker"] = 0
            rec["identity_sha256"] = identity_sha
            rec["audit_times"] = list(audit_times)
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            if c is conds[2]:                # a second worker, same condition
                rec2 = dict(rec)
                rec2["worker"] = 1
                rec2["utc"] = "2026-09-19T00:00:01Z"
                f.write(json.dumps(rec2, sort_keys=True) + "\n")

    # ---- units
    wall_rng = np.random.default_rng(seed_base)
    shared_cache = {}
    sigma_all = np.array([SIGMA[v] for v in VARS])

    def shared_noise(seed):
        if seed not in shared_cache:
            rng = np.random.default_rng(seed)
            shared_cache[seed] = (rng.standard_normal((len(VARS), NPIX))
                                  * shared_noise_amp * sigma_all[:, None]
                                  ).astype(np.float32)
        return shared_cache[seed]

    for month in months:
        clim = np.stack([climatology(v, hlat, hlon, month) for v in VARS])
        for block in range(n_blocks):
            seeds = rr.sample_seeds(seed_base, month, block)
            times = table[f"{month:02d}"][block]
            for c in conds:
                cid = c["cond_id"]
                noise = np.stack([shared_noise(int(s)) for s in seeds])
                if cid not in ("base", "zero"):
                    if block_noise_amp > 0.0:
                        rng = np.random.default_rng(
                            [int(seeds[0]), zlib.crc32(cid.encode("utf-8"))])
                        noise = noise + (rng.standard_normal((len(VARS), NPIX))
                                         * block_noise_amp * sigma_all[:, None])
                    if cond_noise_amp > 0.0:
                        cn = []
                        for s in seeds:
                            rng = np.random.default_rng(
                                [int(s), zlib.crc32(cid.encode("utf-8"))])
                            cn.append(rng.standard_normal((len(VARS), NPIX))
                                      * cond_noise_amp * sigma_all[:, None])
                        noise = noise + np.stack(cn)
                fields = (clim[None] + noise + resp[cid][None]).astype(np.float32)
                path = rr.unit_path(out_dir, cid, month, block)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez(path, fields=fields,
                         variables=np.array(VARS, dtype="<U16"),
                         times=np.array(times, dtype="<U19"),
                         sample_index=np.arange(block * BLOCK_SIZE,
                                                (block + 1) * BLOCK_SIZE,
                                                dtype=np.int64),
                         hour_bin=np.arange(BLOCK_SIZE, dtype=np.int64),
                         seeds=seeds.astype(np.int64),
                         cond_id=np.array(cid, dtype="<U64"),
                         month=np.int64(month), block=np.int64(block),
                         identity_sha256=np.array(identity_sha, dtype="<U64"),
                         config_sha256=np.array(config_sha, dtype="<U64"),
                         dsst_sha256=np.array(c["dsst_sha256"], dtype="<U64"),
                         base_window_sha256=np.array(base_window_sha, dtype="<U64"),
                         wall_s=np.float64(wall_rng.uniform(1.0, 10.0)))

    # ---- truth
    truth = {
        "interface": "INTERFACE.md v2",
        "variables": list(VARS), "months": months, "block_size": BLOCK_SIZE,
        "n_blocks": n_blocks, "seed_base": seed_base, "time_seed": time_seed,
        "year": year, "modality": modality,
        "noise": {"shared_amp": shared_noise_amp, "block_amp": block_noise_amp,
                  "cond_amp": cond_noise_amp, "sigma": dict(SIGMA)},
        "cubic_C": CUBIC_C, "eps_interact": EPS_INTERACT,
        "alpha_follow": ALPHA_FOLLOW,
        "uniform": dict(UNIFORM_G, pair_id="UNIF_a2",
                        cond_ids=["UNIF_a2_w", "UNIF_a2_c"]),
        "S_true": {r["id"]: {v: s_true_value(v, float(r["lat_c"]),
                                             float(r["lon_c"]))
                             for v in ALL_VARS_OUT} for r in subset},
        "S_eff": {"a2": {r["id"]: {v: s_true_value(v, float(r["lat_c"]),
                                                   float(r["lon_c"]))
                                   * (1.0 + CUBIC_C) for v in ALL_VARS_OUT}
                         for r in subset},
                  "a1": {pid_amp: {v: s_true_value(v, geom[pid_amp]["lat_c"],
                                                   geom[pid_amp]["lon_c"])
                                   * (1.0 + CUBIC_C / 4.0) for v in ALL_VARS_OUT}}},
        "area_integral_1deg_K_km2": area1,
        "resp_glob_native": resp_glob,
        "additivity_pair": {"pair_id": f"{pid_a}_{pid_b}_a2",
                            "members": [pid_a, pid_b]},
        "amp_pair": {"pair_id": f"{pid_amp}_a1", "patch_id": pid_amp},
        "geometry": {"kind": "fibonacci_sphere", "n": NPIX,
                     "note": "synthetic, approximately equal-area, not HEALPix"},
        "identity_sha256": identity_sha,
        "base_window_sha256": base_window_sha,
    }
    with open(os.path.join(out_dir, "synthetic_truth.json"), "w") as f:
        json.dump(truth, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"synthetic run -> {out_dir}: {len(conds)} conditions x {len(months)} "
          f"months x {n_blocks} blocks = "
          f"{len(conds) * len(months) * n_blocks} units")
    return out_dir


def _write_subset_csv(out_dir, subset):
    path = os.path.join(out_dir, "_layout_subset_%d.csv" % len(subset))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "lat_c", "lon_c", "dlat_full", "dlon_full"])
        for r in subset:
            w.writerow([r["id"], r["lat_c"], r["lon_c"],
                        r["dlat_full"], r["dlon_full"]])
    return path


def _code_sha256():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def _ensure(cache, name, **kw):
    """Build (or reuse) a cached run, bound to this file's sha256 + args
    (audit R8 #14: a changed builder or changed arguments rebuild)."""
    path = os.path.join(cache, name)
    info = {"code_sha256": _code_sha256(),
            "args": {k: v for k, v in sorted(kw.items())}}
    info_path = os.path.join(path, "build_info.json")
    fresh = os.path.exists(os.path.join(path, "run_manifest.json"))
    if fresh:
        try:
            with open(info_path) as f:
                fresh = json.load(f) == info
        except (OSError, json.JSONDecodeError):
            fresh = False
    if not fresh:
        if os.path.exists(path):
            shutil.rmtree(path)
        build_run(path, **kw)
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2, sort_keys=True)
            f.write("\n")
    return path


def ensure_main_run(cache):
    """Standard run: 12 patches, all months, 3 blocks, per-sample cond noise.

    3 blocks per month means every month has fewer than 4 blocks, so the
    split-half smoothing selection is *correctly skipped* here (audit R8 #6);
    successful smoothing is exercised by ensure_smooth_run."""
    return _ensure(cache, "main_run", n_patches=12, months=list(range(1, 13)),
                   n_blocks=3, shared_noise_amp=0.5, block_noise_amp=0.0,
                   cond_noise_amp=0.05, seed_base=1000)


def ensure_zero_noise_run(cache):
    """Small noise-free run (DJF) for exact S / additivity / amp recovery."""
    return _ensure(cache, "zero_noise_run", n_patches=4, months=[12, 1, 2],
                   n_blocks=2, shared_noise_amp=0.0, block_noise_amp=0.0,
                   cond_noise_amp=0.0, seed_base=6000)


def ensure_blocky_run(cache):
    """Small run with block-correlated condition noise (block SE test)."""
    return _ensure(cache, "blocky_run", n_patches=2, months=[1, 2], n_blocks=4,
                   shared_noise_amp=0.5, block_noise_amp=0.4, cond_noise_amp=0.0,
                   seed_base=7000)


def ensure_djf_run(cache):
    """DJF run for missing-unit / tamper / exploratory tests."""
    return _ensure(cache, "djf_run", n_patches=3, months=[12, 1, 2], n_blocks=2,
                   shared_noise_amp=0.5, block_noise_amp=0.0, cond_noise_amp=0.05,
                   seed_base=8000)


def ensure_smooth_run(cache):
    """DJF run with 4 blocks per month and 10 patches: the smallest run whose
    split-half smoothing is eligible (each half of each month has >= 2 blocks,
    audit R8 #6)."""
    return _ensure(cache, "smooth_run", n_patches=10, months=[12, 1, 2],
                   n_blocks=4, shared_noise_amp=0.5, block_noise_amp=0.0,
                   cond_noise_amp=0.05, seed_base=9500)


def ensure_tiny_run(cache, modality):
    """Minimal run used for the caption / manifest-label test."""
    return _ensure(cache, f"tiny_{modality}", n_patches=2, months=[12, 1, 2],
                   n_blocks=2, shared_noise_amp=0.5, block_noise_amp=0.0,
                   cond_noise_amp=0.1, seed_base=11000, modality=modality)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layout", default=None)
    ap.add_argument("--n-patches", type=int, default=12)
    ap.add_argument("--months", default="all", help="'all' or 1,2,...,12")
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--time-seed", type=int, default=20260919)
    ap.add_argument("--shared-noise-amp", type=float, default=0.5)
    ap.add_argument("--block-noise-amp", type=float, default=0.0)
    ap.add_argument("--cond-noise-amp", type=float, default=0.0)
    ap.add_argument("--modality", default="synthetic-era5")
    ap.add_argument("--year", type=int, default=rr.CARRIER_YEAR)
    args = ap.parse_args(argv)
    build_run(args.out_dir, layout_csv=args.layout, n_patches=args.n_patches,
              months=parse_months(args.months), n_blocks=args.n_blocks,
              seed_base=args.seed_base, time_seed=args.time_seed,
              shared_noise_amp=args.shared_noise_amp,
              block_noise_amp=args.block_noise_amp,
              cond_noise_amp=args.cond_noise_amp, modality=args.modality,
              year=args.year)
    return 0


if __name__ == "__main__":
    sys.exit(main())
