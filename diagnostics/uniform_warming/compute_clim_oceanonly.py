#!/usr/bin/env python
"""cBottle Phase 3 — climatology from 1728 self-produced npz snapshots.

Computes, per ensemble member (m01/seed42 .. m04/seed45) and for the equal-weight
4-member mean, the 1979-01..2014-12 annual climatology (days_in_month weighted,
proleptic_gregorian) of the AIMIP variables that are actually present in our
samples, plus DJF/MAM/JJA/SON seasonal climatologies for pr.

MATCHES Phase 2 (scripts/cbottle_clim_tas_pr.py) on:
  * period 1979-01..2014-12, 432 months, days_in_month weighting, float64 accum
  * DJF cross-year edge rule: DJF = Dec(y-1)+Jan(y)+Feb(y); drop incomplete
    head (Jan/Feb 1979) and tail (Dec 2014); MAM/JJA/SON keep all years
  * pooled seasonal mean (all matching months across all years, day-weighted)
DIFFERS from Phase 2: our npz are ALREADY on the 0.25 deg regular lat/lon grid
(721x1440), so there is NO HEALPix regrid step; climatology is computed directly.

VARIABLE COVERAGE (verified against npz meta 'source_map' / 'unmappable'):
  present  : tas ts pr prw clivi psl rlut rsds rsut uas vas  (11 surface)
             ta ua va zg  x levels [1000,850,700,500,300,200,50,10]  (32)
  ABSENT   : huss, ps  (no cBottle vocab channel)   hus (no q on levels)
  -> of AIMIP-18 we can produce 15 variables; huss/ps/hus cannot be produced.

M-8 TEMPORAL SEMANTICS (carried into every output + self-check):
  Official AIMIP archive fields are MONTHLY MEANS
  (cell_methods='time: mean (interval: 1 month; weighted by calendar days)').
  OUR samples are 'single_native_midmonth_solar_conditioned_snapshot'
  (npz meta temporal_semantics; monthly_mean_verified=false).
  => radiation (rsds/rsut/rlut) and diurnally-varying fields differ
     SYSTEMATICALLY between snapshot and daily/monthly mean. Their comparison
     against the archive is REFERENCE ONLY. tas/ts/psl/prw/clivi/zg/ta/ua/va are
     slow fields, weakly affected -> the calibration main battleground.
  Each output NetCDF carries temporal_semantics, monthly_mean_verified and a
  per-variable snapshot_vs_monthlymean caveat attribute.

Output: $CBOTTLE_WORK/clim/ourrun_<member|ens4mean>_<var>[_<lev>]_clim.nc
Only touches $CBOTTLE_WORK/. Never reads/writes any other project dir.
"""
import os
import sys
import json
import glob
import time
import calendar
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr

RUNS = os.environ.get("CLIM_RUNS", "$CBOTTLE_WORK/runs/amip_p4K")
OUTDIR = os.environ.get("CLIM_OUTDIR", "$CBOTTLE_WORK/clim_p4K")
RUNTAG = os.environ.get("CLIM_RUNTAG", "p4K")
LOGDIR = "$CBOTTLE_WORK/logs"

# CLIM_MEMBERS env parameterizes the member set (default = 4-member p4K/m4K/base
# ensemble). For the ocean-only single-member probe, set e.g.
#   CLIM_MEMBERS="m01:seed42"  -> single member, ens4mean block is skipped.
_MEMBERS_ENV = os.environ.get("CLIM_MEMBERS", "").strip()
if _MEMBERS_ENV:
    MEMBERS = [tuple(p.split(":")) for p in _MEMBERS_ENV.split(",")]
    for _m, _s in MEMBERS:
        assert _m.startswith("m") and _s.startswith("seed"), \
            f"bad CLIM_MEMBERS entry {_m}:{_s} (want m01:seed42)"
else:
    MEMBERS = [("m01", "seed42"), ("m02", "seed43"),
               ("m03", "seed44"), ("m04", "seed45")]

SURFACE_VARS = ["tas", "ts", "pr", "prw", "clivi", "psl",
                "rlut", "rsds", "rsut", "uas", "vas"]
LEVELED_BASES = ["ta", "ua", "va", "zg"]
LEVELS = [1000, 850, 700, 500, 300, 200, 50, 10]
LEVELED_KEYS = [f"{b}{lev}" for b in LEVELED_BASES for lev in LEVELS]
ANNUAL_KEYS = SURFACE_VARS + LEVELED_KEYS   # 43

SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5),
                 "JJA": (6, 7, 8), "SON": (9, 10, 11)}
MONTH2SEASON = {m: s for s, mm in SEASON_MONTHS.items() for m in mm}

UNITS = {
    "tas": "K",
    "ts": "K (SST proxy, ocean-only contract; land values NOT skin temperature)",
    "pr": "kg m-2 s-1", "prw": "kg m-2", "clivi": "kg m-2", "psl": "Pa",
    "rlut": "W m-2", "rsds": "W m-2", "rsut": "W m-2",
    "uas": "m s-1", "vas": "m s-1",
    "ta": "K", "ua": "m s-1", "va": "m s-1", "zg": "m",
}

# M-8 per-variable snapshot-vs-monthly-mean caveat classification
CAVEAT = {
    "rsds": "STRONG: solar-conditioned single snapshot vs archive monthly mean; "
            "diurnal/insolation aliasing -> archive comparison REFERENCE ONLY",
    "rsut": "STRONG: solar-conditioned single snapshot vs archive monthly mean; "
            "diurnal/insolation aliasing -> archive comparison REFERENCE ONLY",
    "rlut": "STRONG: outgoing longwave single snapshot vs archive monthly mean; "
            "diurnal aliasing -> archive comparison REFERENCE ONLY",
    "pr": "MODERATE: instantaneous precip-rate snapshot vs monthly-mean rate; "
          "diurnal cycle present, 432-snapshot climatology averages noise but "
          "residual diurnal bias possible",
    "tas": "LOW: near-surface T has a diurnal cycle but midmonth node times "
           "alternate (12:00/00:00) so aliasing largely averages out; slow field",
    "ts": "LOW: SST proxy, negligible diurnal cycle; slow field",
    "uas": "MODERATE: surface wind has a diurnal component; slow-ish field",
    "vas": "MODERATE: surface wind has a diurnal component; slow-ish field",
    "psl": "LOW: sea-level pressure, slow field; calibration main battleground",
    "prw": "LOW: column water vapour, slow field; calibration main battleground",
    "clivi": "LOW: column ice water, slow field",
    "ta": "LOW: free-atmosphere temperature, negligible diurnal cycle; slow field",
    "ua": "LOW: free-atmosphere wind, negligible diurnal cycle; slow field",
    "va": "LOW: free-atmosphere wind, negligible diurnal cycle; slow field",
    "zg": "LOW: geopotential height, slow field; calibration main battleground",
}

LAT = None  # set from first file (721,) 90..-90
LON = None  # (1440,) 0..359.75
_COSW = None  # cos(lat) weight column


def _base_of(key):
    for b in LEVELED_BASES:
        if key.startswith(b) and key[len(b):].isdigit():
            return b, int(key[len(b):])
    return key, None


def coslat_mean(arr2d):
    num = np.sum(arr2d * _COSW[:, None])
    den = np.sum(np.ones_like(arr2d) * _COSW[:, None])
    return float(num / den)


def coslat_std(arr2d):
    m = coslat_mean(arr2d)
    num = np.sum(((arr2d - m) ** 2) * _COSW[:, None])
    den = np.sum(np.ones_like(arr2d) * _COSW[:, None])
    return float(np.sqrt(num / den))


def _set_grid(lat, lon):
    global LAT, LON, _COSW
    LAT = np.asarray(lat, dtype="float64")
    LON = np.asarray(lon, dtype="float64")
    w = np.cos(np.deg2rad(LAT))
    _COSW = np.clip(w, 0.0, None)


def compute_member(member, seed):
    """Stream one member's 432 npz, return climatology fields + meta + qa.

    Returns dict: {field_id: 2d float64 array}, plus 'meta' and 'wsums'.
    field_id in ANNUAL_KEYS + ['pr_DJF','pr_MAM','pr_JJA','pr_SON'].
    """
    files = sorted(glob.glob(f"{RUNS}/{member}_*_{seed}.npz"))
    assert len(files) == 432, f"{member}: expected 432 files, got {len(files)}"

    # accumulators (float64)
    acc = None
    wsum_annual = 0.0
    acc_pr_season = {s: None for s in SEASON_MONTHS}
    wsum_pr_season = {s: 0.0 for s in SEASON_MONTHS}
    meta_captured = None
    seen_ym = set()

    prog = os.path.join(LOGDIR, f"clim_prog_{RUNTAG}_{member}.txt")
    t0 = time.time()

    for i, fp in enumerate(files):
        base = os.path.basename(fp)
        ym = base.split("_")[1]            # 'm01_197901_seed42.npz' -> '197901'
        assert ym not in seen_ym, f"duplicate month {ym} in {member}"
        seen_ym.add(ym)
        year, month = int(ym[:4]), int(ym[4:6])
        days = float(calendar.monthrange(year, month)[1])  # proleptic gregorian

        with np.load(fp, allow_pickle=True) as z:
            if acc is None:
                _set_grid(z["lat"], z["lon"])
                acc = {k: np.zeros((LAT.size, LON.size), dtype="float64")
                       for k in ANNUAL_KEYS}
                for s in SEASON_MONTHS:
                    acc_pr_season[s] = np.zeros((LAT.size, LON.size), dtype="float64")
            if meta_captured is None:
                meta_captured = json.loads(str(z["meta"]))
            for k in ANNUAL_KEYS:
                acc[k] += z[k].astype("float64") * days
            prf = z["pr"].astype("float64")

        wsum_annual += days

        # seasonal pr with DJF edge rule
        s = MONTH2SEASON[month]
        drop = False
        if s == "DJF":
            if (year == 1979 and month in (1, 2)) or (year == 2014 and month == 12):
                drop = True
        if not drop:
            acc_pr_season[s] += prf * days
            wsum_pr_season[s] += days

        if (i + 1) % 24 == 0 or (i + 1) == len(files):
            with open(prog, "w") as fh:
                fh.write(f"{member} {i+1}/{len(files)} {time.time()-t0:.0f}s\n")

    out = {k: acc[k] / wsum_annual for k in ANNUAL_KEYS}
    for s in SEASON_MONTHS:
        out[f"pr_{s}"] = acc_pr_season[s] / wsum_pr_season[s]

    result = {
        "member": member, "seed": seed,
        "wsum_annual": wsum_annual,
        "wsum_pr_season": wsum_pr_season,
        "temporal_semantics": meta_captured.get("temporal_semantics"),
        "monthly_mean_verified": meta_captured.get("monthly_mean_verified"),
        "calendar": meta_captured.get("calendar"),
        "lat": LAT, "lon": LON,
        "fields": out,
    }
    return result


def _da(field, name, units, member_label, level=None):
    coords = {
        "lat": ("lat", LAT, {"units": "degrees_north", "standard_name": "latitude"}),
        "lon": ("lon", LON, {"units": "degrees_east", "standard_name": "longitude"}),
    }
    da = xr.DataArray(field.astype("float64"), dims=("lat", "lon"),
                      coords=coords, name=name)
    da.attrs["units"] = units
    da.attrs["member"] = member_label
    da.attrs["global_coslat_mean"] = coslat_mean(field)
    da.attrs["snapshot_vs_monthlymean"] = CAVEAT.get(_base_of(name)[0], "unspecified")
    if level is not None:
        da = da.assign_coords(plev=level * 100.0)
        da["plev"].attrs = {"units": "Pa", "standard_name": "air_pressure",
                            "long_name": "pressure level"}
        da.attrs["level_hPa"] = level
    return da


def _common_attrs(res, member_label):
    return {
        "title": "cBottle Phase 3 self-run climatology (1979-2014)",
        "climatology_period": "1979-01..2014-12, days_in_month weighted "
                              "(proleptic_gregorian)",
        "temporal_semantics": res["temporal_semantics"],
        "monthly_mean_verified": str(res["monthly_mean_verified"]),
        "temporal_caveat": "SAMPLES ARE SNAPSHOTS, NOT MONTHLY MEANS. Archive AIMIP "
                           "fields are monthly means; radiation (rsds/rsut/rlut) and "
                           "diurnal fields differ systematically -> reference only. "
                           "See per-variable snapshot_vs_monthlymean attribute.",
        "member": member_label,
        "grid": "0.25deg regular lat/lon 721x1440 (lat 90..-90, lon 0..359.75); "
                "no regrid (samples already on this grid)",
        "source": f"compute_clim_p4K.py over {RUNS}",
        "history": "compute_clim.py (Phase 3)",
    }


def write_member_files(res, member_label, file_prefix):
    fields = res["fields"]
    written = []
    # surface non-pr
    for v in SURFACE_VARS:
        if v == "pr":
            continue
        da = _da(fields[v], v, UNITS[v], member_label)
        da.attrs["cell_methods"] = "time: mean (annual, days_in_month weighted)"
        ds = xr.Dataset({v: da})
        ds.attrs = _common_attrs(res, member_label)
        p = f"{OUTDIR}/{file_prefix}_{v}_clim.nc"
        ds.to_netcdf(p, encoding={v: {"zlib": True, "complevel": 4}})
        written.append(p)
    # pr (annual + 4 seasons in one file)
    pr_vars = {}
    da = _da(fields["pr"], "pr", UNITS["pr"], member_label)
    da.attrs["cell_methods"] = "time: mean (annual, days_in_month weighted)"
    pr_vars["pr"] = da
    for s in SEASON_MONTHS:
        d2 = _da(fields[f"pr_{s}"], f"pr_{s}", UNITS["pr"], member_label)
        d2.attrs["cell_methods"] = (f"time: mean over {s} months (days_in_month "
                                    f"weighted; DJF drops incomplete 1979 head / "
                                    f"2014 tail)")
        pr_vars[f"pr_{s}"] = d2
    ds = xr.Dataset(pr_vars)
    ds.attrs = _common_attrs(res, member_label)
    p = f"{OUTDIR}/{file_prefix}_pr_clim.nc"
    ds.to_netcdf(p, encoding={k: {"zlib": True, "complevel": 4} for k in pr_vars})
    written.append(p)
    # leveled
    for key in LEVELED_KEYS:
        b, lev = _base_of(key)
        da = _da(fields[key], b, UNITS[b], member_label, level=lev)
        da.attrs["cell_methods"] = "time: mean (annual, days_in_month weighted)"
        ds = xr.Dataset({b: da})
        ds.attrs = _common_attrs(res, member_label)
        p = f"{OUTDIR}/{file_prefix}_{b}_{lev}_clim.nc"
        ds.to_netcdf(p, encoding={b: {"zlib": True, "complevel": 4}})
        written.append(p)
    return written


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    t_start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] START compute_clim", flush=True)

    # ---- per-member (parallel) ----
    results = {}
    with ProcessPoolExecutor(max_workers=min(4, len(MEMBERS))) as ex:
        futs = {ex.submit(compute_member, m, s): m for m, s in MEMBERS}
        for fut in as_completed(futs):
            m = futs[fut]
            res = fut.result()
            results[m] = res
            print(f"[{time.strftime('%H:%M:%S')}] member {m} done "
                  f"(wsum_annual={res['wsum_annual']:.0f})", flush=True)

    # set grid globally from any member
    any_res = results[MEMBERS[0][0]]
    _set_grid(any_res["lat"], any_res["lon"])

    # ---- write per-member files ----
    all_field_ids = ANNUAL_KEYS + [f"pr_{s}" for s in SEASON_MONTHS]
    for m, s in MEMBERS:
        res = results[m]
        label = f"{m} (seed {s.replace('seed','')})"
        write_member_files(res, label, f"ourrun_{RUNTAG}_{m}")
        print(f"[{time.strftime('%H:%M:%S')}] wrote member files {m}", flush=True)

    # ---- ens<N>mean (equal weight) ----
    # ens_fields is always built (used by the self-check as the reference field);
    # for a single member it equals that member. The ens NetCDF files are only
    # WRITTEN when there is more than one member (a 1-member "ensemble mean" would
    # just duplicate m01 and is meaningless for the ocean-only probe).
    ens_fields = {}
    for fid in all_field_ids:
        stack = np.stack([results[m]["fields"][fid] for m, _ in MEMBERS], axis=0)
        ens_fields[fid] = stack.mean(axis=0)
    if len(MEMBERS) > 1:
        ens_res = {
            "fields": ens_fields,
            "temporal_semantics": any_res["temporal_semantics"],
            "monthly_mean_verified": any_res["monthly_mean_verified"],
            "lat": LAT, "lon": LON,
        }
        mnames = ",".join(m for m, _ in MEMBERS)
        write_member_files(
            ens_res, f"ens{len(MEMBERS)}mean (equal-weight mean of {mnames})",
            f"ourrun_{RUNTAG}_ens{len(MEMBERS)}mean")
        print(f"[{time.strftime('%H:%M:%S')}] wrote ens{len(MEMBERS)}mean files",
              flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] single member "
              f"({MEMBERS[0][0]}/{MEMBERS[0][1]}): skipping ensemble-mean files",
              flush=True)

    # ---- self-check ----
    selfcheck = {"per_field": {}, "problems": [], "notes": []}
    for fid in all_field_ids:
        ens = ens_fields[fid]
        member_arrs = [results[m]["fields"][fid] for m, _ in MEMBERS]
        finite_all = all(bool(np.all(np.isfinite(a))) for a in member_arrs) \
            and bool(np.all(np.isfinite(ens)))
        ens_std = coslat_std(ens)
        # inter-member rms relative to field spatial std
        inter_rms = float(np.mean([
            np.sqrt(np.sum(((a - ens) ** 2) * _COSW[:, None]) /
                    np.sum(np.ones_like(a) * _COSW[:, None]))
            for a in member_arrs]))
        member_gmeans = [coslat_mean(a) for a in member_arrs]
        entry = {
            "ens_coslat_mean": coslat_mean(ens),
            "ens_min": float(np.min(ens)), "ens_max": float(np.max(ens)),
            "ens_coslat_std": ens_std,
            "finite_all_members_and_ens": finite_all,
            "member_coslat_means": member_gmeans,
            "member_gmean_spread_std": float(np.std(member_gmeans)),
            "intermember_rms_over_fieldstd": (inter_rms / ens_std)
            if ens_std > 0 else None,
            "snapshot_caveat": CAVEAT.get(_base_of(fid.split("_")[0])[0]
                                          if not fid.startswith("pr_") else "pr",
                                          "unspecified"),
        }
        selfcheck["per_field"][fid] = entry
        if not finite_all:
            selfcheck["problems"].append(f"{fid}: non-finite values present")

    # targeted checks
    tas_mean = selfcheck["per_field"]["tas"]["ens_coslat_mean"]
    if not (275.0 <= tas_mean <= 290.0):
        selfcheck["problems"].append(
            f"tas ens coslat mean {tas_mean:.3f}K outside 275-290K")
    else:
        selfcheck["notes"].append(f"tas ens coslat mean {tas_mean:.3f}K in 275-290K OK")

    # inter-member spread should be << field for slow fields (exclude radiation snapshots)
    RAD = {"rsds", "rsut", "rlut"}
    big_spread = []
    for fid, e in selfcheck["per_field"].items():
        b = _base_of(fid.split("_")[0])[0] if not fid.startswith("pr_") else "pr"
        r = e["intermember_rms_over_fieldstd"]
        if r is not None and r > 0.5 and b not in RAD:
            big_spread.append((fid, round(r, 3)))
    if big_spread:
        selfcheck["notes"].append(
            "inter-member rms/fieldstd > 0.5 for (non-radiation): " + str(big_spread))
    selfcheck["notes"].append(
        "M-8: radiation rsds/rsut/rlut are solar-conditioned SNAPSHOTS, not monthly "
        "means; archive comparison REFERENCE ONLY. Slow fields "
        "(tas/ts/psl/prw/zg/ta/ua/va) are the calibration main battleground.")
    selfcheck["absent_aimip_vars"] = {
        "huss": "no cBottle near-surface specific-humidity channel",
        "ps": "no cBottle surface-pressure channel (only psl)",
        "hus": "no cBottle specific-humidity on pressure levels",
    }
    selfcheck["produced_vars"] = {
        "surface": SURFACE_VARS,
        "leveled": {b: LEVELS for b in LEVELED_BASES},
        "pr_seasons": list(SEASON_MONTHS.keys()),
    }
    selfcheck["elapsed_sec"] = round(time.time() - t_start, 1)
    selfcheck["n_files_read"] = len(MEMBERS) * 432
    selfcheck["members"] = [f"{m}:{s}" for m, s in MEMBERS]
    selfcheck["ok"] = (len(selfcheck["problems"]) == 0)

    with open(f"{OUTDIR}/selfcheck.json", "w") as f:
        json.dump(selfcheck, f, indent=2)
    print("SELFCHECK_OK" if selfcheck["ok"] else "SELFCHECK_PROBLEMS", flush=True)
    print(json.dumps({"ok": selfcheck["ok"], "problems": selfcheck["problems"],
                      "tas_mean": tas_mean, "elapsed": selfcheck["elapsed_sec"]},
                     indent=2), flush=True)
    # sentinel
    with open(f"{OUTDIR}/.clim_done", "w") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                f"ok={selfcheck['ok']} nfiles={len(glob.glob(OUTDIR + '/*.nc'))}\n")
    print(f"[{time.strftime('%H:%M:%S')}] ALL DONE nc_files="
          f"{len(glob.glob(OUTDIR + '/*.nc'))}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        with open(f"{OUTDIR}/.clim_failed", "w") as f:
            f.write(traceback.format_exc())
        sys.exit(1)
