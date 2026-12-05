#!/usr/bin/env python
"""Line 1: cBottle-1.3 AIMIP members vs ERA5, ENSO seen vs unseen (implements PREREG_enso.md r2).

Regridding is AIMIP's HEALPix conservative remap; `healpix_conservative_weights` is copied from
ai2cm/AIMIP evaluations/notebooks/aimip_data_utils.py @ 1d667b2 (Apache-2.0), minus the lru_cache.
Run with `venv_hp/bin/python -I` (healpy). --s0-only stops after the AIMIP reproduction check.
--synthetic {null,degraded} replaces the data with planted-signal fields to check the machinery.
"""
import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import platform
import sys

import numpy as np

MEMBERS = (1, 2, 3, 4, 5)
VARS = ("tas", "psl")
Y0, Y1 = 1979, 2024
NM = (Y1 - Y0 + 1) * 12                       # 552 months, 1979-01 .. 2024-12
NDRAW = 2000
A1 = {"name": "A1", "unit": "calendar", "pool": list(range(1979, 2015)), "test": list(range(2015, 2025)),
      "npick": 10, "seed": 20261024, "anomalies": False,
      "cells": {"tas_global": ("tas", "global"), "psl_global": ("psl", "global")},
      "primary": ("tas_global", "psl_global")}
A2 = {"name": "A2", "unit": "enso", "pool": list(range(1979, 2014)), "test": list(range(2015, 2024)),
      "npick": 9, "seed": 20261025, "anomalies": True,
      "cells": {"C1": ("tas", "land"), "C2": ("psl", "global"), "S1": ("tas", "global"), "S2": ("psl", "land")},
      "primary": ("C1", "C2")}
EVENTS_SEEN, EVENTS_UNSEEN = (1982, 1997), (2015, 2023)
S0_TOL = 0.01
CB_FILE = "{v}_Amon_cBottle-1-3_aimip_r1i1p{p}f1_gn_197810-202412.nc"
ERA_FILE = "native6_ERA5_an_v1_Amon_{v}_1978-2024.nc"
# (lat0, lat1, lon0, lon1), lon in 0..360, cell centres inclusive
TAS_BOXES = {"north_america_north": (45, 65, 230, 290), "us_south": (25, 35, 250, 280),
             "southern_africa": (-35, -15, 10, 40), "australia": (-40, -10, 110, 155),
             "south_america_north": (-15, 10, 280, 325)}
PSL_BOXES = {"north_pacific": (35, 60, 170, 230)}
NINO34_BOX = (-5, 5, 190, 240)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fetch_log(path):
    out = {}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[1]] = parts[0]
    return out


def parse_index(path):
    """NINO34_INDEX from AIMIP's enso_index.py, read with ast (never imported)."""
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "NINO34_INDEX":
            vals = ast.literal_eval(node.value)
            t = np.array([np.datetime64(dt.datetime(*k), "ns") for k, _ in vals])
            return t, np.array([v for _, v in vals], "f8"), {k: v for k, v in vals}
    raise RuntimeError("NINO34_INDEX not found")


def interp_index(it, iv, t):
    tf, itf = t.astype("datetime64[ns]").astype("f8"), it.astype("f8")
    assert tf.min() >= itf.min() and tf.max() <= itf.max(), "index does not cover data times"
    return np.interp(tf, itf, iv)


def select_months(times, values):
    """Rows for 1979-01..2024-12 in order; asserts a contiguous, complete monthly series."""
    ym = np.array([(int(str(t)[:4]), int(str(t)[5:7])) for t in times])
    key = (ym[:, 0] - Y0) * 12 + ym[:, 1] - 1
    sel = np.where((key >= 0) & (key < NM))[0]
    assert np.array_equal(key[sel], np.arange(NM)), "months not contiguous/complete"
    return values[sel], times[sel]


def healpix_conservative_weights(nside, lat_edges, lon_edges, supersampling=32):
    """Copied from AIMIP aimip_data_utils.py @ 1d667b2 (see module docstring)."""
    import healpy as hp
    import scipy.sparse
    lat_edges, lon_edges = np.asarray(lat_edges), np.asarray(lon_edges)
    n_lat, n_lon = len(lat_edges) - 1, len(lon_edges) - 1
    nside_fine = nside * supersampling
    fine = np.arange(hp.nside2npix(nside_fine))
    parent = hp.nest2ring(nside, fine // supersampling ** 2)
    lon, lat = hp.pix2ang(nside_fine, fine, nest=True, lonlat=True)
    del fine
    lon = (lon - lon_edges[0]) % 360 + lon_edges[0]
    i_lat = np.searchsorted(lat_edges, lat, side='right') - 1
    i_lon = np.minimum(np.searchsorted(lon_edges, lon, side='right') - 1, n_lon - 1)
    on_lat = np.isclose(lat, lat_edges[np.clip(i_lat, 0, n_lat)], rtol=0, atol=1e-9)
    on_lon = np.isclose(lon, lon_edges[np.clip(i_lon, 0, n_lon)], rtol=0, atol=1e-9)
    weight = np.where(on_lat, 0.5, 1.0) * np.where(on_lon, 0.5, 1.0)
    rows, cols, vals = [], [], []
    for d_lat, d_lon in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        use = (on_lat if d_lat else True) & (on_lon if d_lon else True)
        j_lat, j_lon = i_lat - d_lat, (i_lon - d_lon) % n_lon
        keep = use & (j_lat >= 0) & (j_lat < n_lat)
        rows.append(j_lat[keep] * n_lon + j_lon[keep])
        cols.append(parent[keep])
        vals.append(weight[keep])
    counts = scipy.sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_lat * n_lon, hp.nside2npix(nside)),
    ).tocsr()
    return counts


def remap(counts, vals):
    """AIMIP's regrid_healpix_conservative arithmetic for a (time, npix) array -> (time, nlat*nlon)."""
    valid = np.isfinite(vals)
    num = (counts @ np.where(valid, vals, 0).T).T
    den = (counts @ valid.T.astype(np.float64)).T
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def anomalies(y):
    """Remove 1979-2024 monthly climatology, then a linear trend (least squares)."""
    p = y.shape[1]
    clim = y.reshape(NM // 12, 12, p).mean(0)
    d = y - np.tile(clim, (NM // 12, 1))
    tc = np.arange(NM, dtype="f8") - (NM - 1) / 2.0
    slope = tc @ d / (tc @ tc)
    return d - np.outer(tc, slope)      # mean of d is exactly 0 after deseasonalising


def wstats(w, m):
    ww = (w * m).ravel()
    return ww / ww.sum()


def wrms(diff, wn):
    sel = wn > 0                         # polar cells outside the domain may be NaN after remapping
    return float(np.sqrt(np.sum(wn[sel] * diff[sel] ** 2)))


def wcorr(a, b, wn):
    sel = wn > 0
    a, b, w = a[sel], b[sel], wn[sel]
    a, b = a - np.sum(w * a), b - np.sum(w * b)
    return float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))


def unit_rows(unit, y):
    base = (y - Y0) * 12
    return base + np.arange(12) if unit == "calendar" else base + 6 + np.arange(12)   # Jan-Dec / Jul-Jun


class UnitStats:
    """Per-unit (year) sufficient statistics so any set of units gives OLS slopes fast."""

    def __init__(self, x, a, rows):
        rows = np.stack(rows)                                          # (K, 12)
        xs = x[rows]
        self.n = rows.shape[1]
        self.sx, self.sxx = xs.sum(1), (xs ** 2).sum(1)
        self.sy = a[rows].sum(1)                                       # (K, P)
        self.sxy = np.einsum("km,kmp->kp", xs, a[rows])

    def slope(self, idx):
        n = self.n * len(idx)
        sx, sxx = self.sx[idx].sum(), self.sxx[idx].sum()
        sy, sxy = self.sy[idx].sum(0), self.sxy[idx].sum(0)
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)

    def xvar(self, idx):
        n = self.n * len(idx)
        sx, sxx = self.sx[idx].sum(), self.sxx[idx].sum()
        return (sxx - sx * sx / n) / n


def cell_errors(stats_m, stats_e, idx, wn):
    be = stats_e.slope(idx)
    return np.array([wrms(s.slope(idx) - be, wn) for s in stats_m])


def run_analysis(spec, fields, x_m, x_e, wn):
    unit = spec["unit"]
    rng = np.random.default_rng(spec["seed"])
    k, n = len(spec["pool"]), spec["npick"]
    draws = np.stack([np.sort(rng.choice(k, n, replace=False)) for _ in range(NDRAW)])
    windows = np.stack([np.arange(s, s + n) for s in range(k - n + 1)])
    full, tidx = np.arange(k), np.arange(len(spec["test"]))
    stats = {}
    for v in VARS:
        for grp in ("pool", "test"):
            rows = [unit_rows(unit, y) for y in spec[grp]]
            stats[(v, grp)] = ([UnitStats(x_m, fields[(p, v)], rows) for p in MEMBERS],
                               UnitStats(x_e, fields[("era", v)], rows))
    cells, draws_out = {}, {}
    p4 = MEMBERS.index(4)
    for cell, (v, dom) in spec["cells"].items():
        smp, sep = stats[(v, "pool")]
        smt, set_ = stats[(v, "test")]
        e_t = cell_errors(smt, set_, tidx, wn[dom])
        rnd = np.array([cell_errors(smp, sep, d, wn[dom]) for d in draws])            # (NDRAW, 5)
        win = np.array([cell_errors(smp, sep, d, wn[dom]) for d in windows])           # (27, 5)
        e_full = cell_errors(smp, sep, full, wn[dom])
        med_t, med_r, med_w = float(np.median(e_t)), np.median(rnd, 1), np.median(win, 1)
        t_cons, t_rand = float(med_w.max()), float(np.percentile(med_r, 95))
        a_c, a_r = med_t > t_cons, med_t > t_rand
        cells[cell] = {
            "var": v, "domain": dom,
            "E_test_members": e_t.tolist(), "E_test_median": med_t,
            "threshold_consecutive_max": t_cons, "threshold_random_q95": t_rand,
            "above_consecutive": bool(a_c), "above_random": bool(a_r),
            "verdict": "above" if a_c and a_r else "not_above" if not (a_c or a_r) else "sensitive",
            "rank_among_windows": int(np.sum(med_w < med_t)), "n_windows": int(len(med_w)),
            "windows_median": med_w.tolist(), "window_start_years": [spec["pool"][w[0]] for w in windows],
            "random_q50": float(np.percentile(med_r, 50)), "percentile_in_random": float(np.mean(med_r < med_t) * 100),
            "pool_full_median": float(np.median(e_full)), "pool_full_members": e_full.tolist(),
            "p4_E_test": float(e_t[p4]), "p4_percentile_in_random": float(np.mean(rnd[:, p4] < e_t[p4]) * 100),
            "p4_above_max_window": bool(e_t[p4] > win[:, p4].max()),
        }
        draws_out[cell] = med_r
    se_pool, se_test = stats[("tas", "pool")][1], stats[("tas", "test")][1]
    xv_t = se_test.xvar(tidx)
    xv_r = np.array([se_pool.xvar(d) for d in draws])
    xv_w = np.array([se_pool.xvar(d) for d in windows])
    prim = [cells[c]["verdict"] for c in spec["primary"]]
    overall = ("both_above" if prim == ["above", "above"] else
               "both_not_above" if prim == ["not_above", "not_above"] else "no_overall")
    return {"cells": cells, "overall": overall,
            "index_variance": {"test": float(xv_t), "percentile_in_random": float(np.mean(xv_r < xv_t) * 100),
                               "rank_among_windows": int(np.sum(xv_w < xv_t)), "windows": xv_w.tolist()},
            "first_draws": [[spec["pool"][i] for i in d] for d in draws[:5]]}, draws_out, draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--cache", required=True, help="AIMIP enso_coeff_rmse_1deg.nc")
    ap.add_argument("--fetch-log", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s0-only", action="store_true")
    ap.add_argument("--synthetic", choices=["null", "degraded"], default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    import xarray as xr
    checks, res = {}, {}

    era_tas = xr.open_dataset(os.path.join(args.data, ERA_FILE.format(v="tas")))
    lat, lon = era_tas.lat.values.astype("f8"), era_tas.lon.values.astype("f8")
    assert len(lat) == 180 and len(lon) == 360 and lat[0] == -89.5 and lon[0] == 0.5
    lat2, lon2 = np.repeat(lat[:, None], 360, 1), np.repeat(lon[None, :], 180, 0)
    w = np.cos(np.deg2rad(lat2))
    ref = xr.open_dataset(args.ref)
    om = np.roll(ref.ocean_mask.values.astype("i8"), -180, axis=1)
    assert np.allclose(np.roll(ref.lon.values, -180) % 360, lon) and np.allclose(ref.lat.values, lat)
    land = (om == 0) & (lat2 >= -60)
    glob = np.abs(lat2) <= 87.5
    wn = {"land": wstats(w, land), "global": wstats(w, glob)}
    frac = float(land[lat2 >= -60].mean())
    checks["mask_values"] = sorted(int(v) for v in np.unique(om))
    checks["land_frac_north_of_60S"] = frac
    checks["mask_ok"] = checks["mask_values"] == [0, 1] and 0.20 <= frac <= 0.40
    it, iv, idict = parse_index(args.index)

    if args.synthetic:
        data, x_m, x_e = synthetic(args.synthetic, lat2, it, iv, era_tas)
        checks["synthetic"] = args.synthetic
    else:
        data, x_m, x_e = load_real(args, xr, era_tas, it, iv, checks)

    # ---- S0: AIMIP E3 method, raw fields, per member against the cache ------------------
    if not args.synthetic:
        cache = xr.open_dataset(args.cache)
        s0, ok = {}, True
        for v in VARS:
            for per, rows in (("training", np.arange(0, 432)), ("test", np.arange(432, NM))):
                def coef(raw, x):
                    xc = x[rows] - x[rows].mean()
                    return (xc[:, None] * raw[rows]).mean(0) / (xc ** 2).mean()
                be = coef(data["raw"][("era", v)], x_e)
                mem = {}
                for p in MEMBERS:
                    ours = wrms(coef(data["raw"][(p, v)], x_m) - be, wn["global"])
                    theirs = float(cache[v].sel(experiment_submission="cBottle1.3", time_period=per, realization=p))
                    mem[f"p{p}"] = {"ours": ours, "aimip": theirs, "rel_diff": ours / theirs - 1}
                    ok &= abs(ours / theirs - 1) <= S0_TOL
                s0[f"{v}_{per}"] = {"members": mem, "median_ours": float(np.median([m["ours"] for m in mem.values()])),
                                    "median_aimip": float(np.median([m["aimip"] for m in mem.values()]))}
        checks["s0_pass"] = bool(ok)
        res["s0"] = s0
        if args.s0_only or not ok:
            res["checks"] = checks
            res["manifest"] = manifest(args, t_start, xr)
            json.dump(res, open(os.path.join(args.out, "s0.json" if args.s0_only else "results.json"), "w"), indent=1)
            print("checks:", json.dumps(checks))
            print("S0_ONLY_DONE" if args.s0_only else "STOPPED_S0_FAILED")
            return

    # ---- A1 (AIMIP metric, raw values) and A2 (anomaly metric) -----------------------------
    anom = {key: anomalies(raw) for key, raw in data["raw"].items()}
    checks["finite_in_domain"] = bool(all(np.isfinite(a[:, (land | glob).ravel()]).all() for a in anom.values()))
    res["A1"], draws_a1, idx_a1 = run_analysis(A1, data["raw"], x_m, x_e, wn)
    res["A2"], draws_a2, idx_a2 = run_analysis(A2, anom, x_m, x_e, wn)
    if not args.synthetic:   # A1 on the full test decade / full pool is exactly S0's computation
        checks["a1_matches_s0"] = bool(
            abs(res["A1"]["cells"]["tas_global"]["E_test_median"] - res["s0"]["tas_test"]["median_ours"]) < 1e-9 and
            abs(res["A1"]["cells"]["psl_global"]["E_test_median"] - res["s0"]["psl_test"]["median_ours"]) < 1e-6 and
            abs(res["A1"]["cells"]["tas_global"]["pool_full_median"] - res["s0"]["tas_training"]["median_ours"]) < 1e-9)

    # ---- events -----------------------------------------------------------------------------
    def rows_season(y, season):
        b = (y - Y0) * 12
        return {"DJF": [b + 11, b + 12, b + 13], "SON": [b + 8, b + 9, b + 10], "MAM": [b + 14, b + 15, b + 16]}[season]

    bg = sorted(yy - 1 for (yy, mm, _), val in idict.items()
                if mm == 1 and val >= 0.7 and 1980 <= yy <= 2014 and yy - 1 not in EVENTS_SEEN)
    events = {}
    for y in list(EVENTS_SEEN) + list(EVENTS_UNSEEN) + bg:
        ev = {"group": "seen" if y in EVENTS_SEEN else "unseen" if y in EVENTS_UNSEEN else "background",
              "aimip_index_jan": idict.get((y + 1, 1, 1))}
        for season in ("DJF", "SON", "MAM"):
            r = rows_season(y, season)
            for v, dom in (("tas", "land"), ("psl", "global")):
                era = anom[("era", v)][r].mean(0)
                mem = np.stack([anom[(p, v)][r].mean(0) for p in MEMBERS])
                ens = mem.mean(0)
                ev[f"{season}_{v}_{dom}_r"] = wcorr(ens, era, wn[dom])
                ev[f"{season}_{v}_{dom}_rmse"] = wrms(ens - era, wn[dom])
                if season == "DJF":
                    ev[f"DJF_{v}_{dom}_r_members"] = [wcorr(m, era, wn[dom]) for m in mem]
                    for name, (a0, a1, o0, o1) in (TAS_BOXES if v == "tas" else PSL_BOXES).items():
                        bm = (lat2 >= a0) & (lat2 <= a1) & (lon2 >= o0) & (lon2 <= o1)
                        if v == "tas":
                            bm &= (om == 0)
                        bw = wstats(w, bm)
                        sel = bw > 0
                        ev[f"box_{name}"] = {"era5": float(np.sum(bw[sel] * era[sel])),
                                             "model": float(np.sum(bw[sel] * ens[sel]))}
                    np.save(os.path.join(args.out, f"map_DJF{y}_{v}_era5.npy"), era.reshape(180, 360))
                    np.save(os.path.join(args.out, f"map_DJF{y}_{v}_model.npy"), ens.reshape(180, 360))
        if "nino34_ts" in data:
            ev["nino34_era5_ts_DJF"] = float(np.mean(data["nino34_ts"][rows_season(y, "DJF")]))
        events[str(y)] = ev
    cls = {}
    for v, dom in (("tas", "land"), ("psl", "global")):
        key = f"DJF_{v}_{dom}_r"
        seen = [events[str(y)][key] for y in EVENTS_SEEN]
        unseen = [events[str(y)][key] for y in EVENTS_UNSEEN]
        cls[f"{v}_{dom}"] = ("unseen_worse" if max(unseen) < min(seen) else
                             "no_sign_of_worse" if min(unseen) >= min(seen) else "mixed")
    res["events"], res["events_classification"], res["background_years"] = events, cls, bg

    res["checks"] = checks
    res["manifest"] = manifest(args, t_start, xr)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    for spec, dr, idx in ((A1, draws_a1, idx_a1), (A2, draws_a2, idx_a2)):
        with open(os.path.join(args.out, f"random_draws_{spec['name']}.csv"), "w") as f:
            f.write("draw,years," + ",".join(f"{c}_median" for c in spec["cells"]) + "\n")
            for i, d in enumerate(idx):
                f.write(f"{i},{' '.join(str(spec['pool'][j]) for j in d)}," +
                        ",".join(f"{dr[c][i]:.8g}" for c in spec["cells"]) + "\n")
    make_figures(args.out, res, (draws_a1, draws_a2), lat, lon, om)
    print("checks:", json.dumps(checks))
    print("DONE", args.out)


def manifest(args, t_start, xr):
    m = {"utc_start": t_start, "utc_end": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "code_sha256": sha256(os.path.abspath(__file__)), "prereg_sha256": sha256(args.prereg),
         "index_file_sha256": sha256(args.index), "ref_sha256": sha256(args.ref), "cache_sha256": sha256(args.cache),
         "python": platform.python_version(), "numpy": np.__version__, "xarray": xr.__version__,
         "synthetic": args.synthetic, "s0_only": args.s0_only, "ndraw": NDRAW,
         "seeds": {"A1": A1["seed"], "A2": A2["seed"]}}
    try:
        import healpy
        m["healpy"] = healpy.__version__
    except ImportError:
        pass
    return m


def load_real(args, xr, era_tas, it, iv, checks):
    import healpy as hp
    want = parse_fetch_log(args.fetch_log)
    names = [CB_FILE.format(v=v, p=p) for v in VARS for p in MEMBERS] + \
            [ERA_FILE.format(v=v) for v in ("tas", "psl", "ts")]
    got = {n: sha256(os.path.join(args.data, n)) for n in names}
    checks["sha256_all_match"] = all(want.get(n) == got[n] for n in names)

    def edges(bnds):                       # as AIMIP's regrid_healpix_conservative
        b = np.sort(bnds, axis=-1)
        b = b[np.argsort(b[:, 0])]
        assert np.allclose(b[1:, 0], b[:-1, 1]), "target cells must be contiguous"
        return tuple(np.append(b[:, 0], b[-1, 1]))
    lat_e, lon_e = edges(era_tas.lat_bnds.values), edges(era_tas.lon_bnds.values)
    assert np.isclose(lon_e[-1] - lon_e[0], 360)
    counts = healpix_conservative_weights(64, lat_e, lon_e)
    data = {"raw": {}}
    n_times, times_m = {}, None
    for v in VARS:
        for p in MEMBERS:
            ds = xr.open_dataset(os.path.join(args.data, CB_FILE.format(v=v, p=p)))
            ring = hp.ang2pix(64, ds.longitude.values, ds.latitude.values, lonlat=True)
            assert np.array_equal(ring, np.arange(ds.sizes["i"])), "HEALPix cells are not in ring order"
            n_times[f"cb_{v}_p{p}"] = int(ds.sizes["time"])
            vals, tsel = select_months(ds.time.values, ds[v].values.astype("f8"))
            times_m = tsel if times_m is None else times_m
            assert np.array_equal(tsel, times_m)
            data["raw"][(p, v)] = remap(counts, vals)
    checks["ring_order_ok"] = True
    nan_cells = np.isnan(data["raw"][(1, "tas")]).any(0).reshape(180, 360)
    lat_c = era_tas.lat.values
    checks["remap_nan_cells_total"] = int(nan_cells.sum())
    checks["remap_nan_cells_min_abs_lat"] = float(np.abs(lat_c[np.where(nan_cells)[0]]).min()) if nan_cells.any() else None
    checks["remap_nan_cells_within_87p5"] = int(nan_cells[np.abs(lat_c) <= 87.5].sum())
    times_e = None
    for v in ("tas", "psl", "ts"):
        ds = xr.open_dataset(os.path.join(args.data, ERA_FILE.format(v=v)))
        n_times[f"era_{v}"] = int(ds.sizes["time"])
        vals, tsel = select_months(ds.time.values, ds[v].values.astype("f8"))
        times_e = tsel if times_e is None else times_e
        vals = vals.reshape(NM, -1)
        if v == "ts":
            lat = ds.lat.values
            lon = ds.lon.values
            a0, a1, o0, o1 = NINO34_BOX
            la2 = np.repeat(lat[:, None], len(lon), 1).ravel()
            lo2 = np.repeat(lon[None, :], len(lat), 0).ravel()
            bm = (la2 >= a0) & (la2 <= a1) & (lo2 >= o0) & (lo2 <= o1)
            bw = np.cos(np.deg2rad(la2[bm]))
            series = vals[:, bm] @ bw / bw.sum()
            data["nino34_ts"] = series - np.tile(series.reshape(-1, 12).mean(0), NM // 12)
        else:
            data["raw"][("era", v)] = vals
    checks["n_times"] = n_times
    checks["n_times_ok"] = all(n == 555 for k, n in n_times.items() if k.startswith("cb_")) and \
        all(n == 564 for k, n in n_times.items() if k.startswith("era_"))
    return data, interp_index(it, iv, times_m), interp_index(it, iv, times_e)


def synthetic(kind, lat2, it, iv, era_tas):
    """Planted signal: beta_true * x + noise; 'degraded' perturbs the model beta in test years only."""
    rng = np.random.default_rng(7)
    _, tsel = select_months(era_tas.time.values, np.zeros(era_tas.sizes["time"]))
    x = interp_index(it, iv, tsel)
    p = lat2.size
    lat_r = np.deg2rad(lat2.ravel())
    test_rows = np.arange((2015 - Y0) * 12, NM)
    data = {"raw": {}}
    for v, scale, noise in (("tas", 0.5, 0.8), ("psl", 60.0, 150.0)):
        beta = scale * np.cos(3 * lat_r) * np.sin(np.arange(p) % 360 / 57.3)
        data["raw"][("era", v)] = np.outer(x, beta) + noise * rng.standard_normal((NM, p))
        for m in MEMBERS:
            y = np.outer(x, beta + 0.2 * scale * rng.standard_normal(p)) + 0.3 * noise * rng.standard_normal((NM, p))
            if kind == "degraded":
                y[test_rows] += np.outer(x[test_rows], 1.5 * scale * np.cos(2 * lat_r))
            data["raw"][(m, v)] = y
    return data, x, x


def make_figures(out, res, draws, lat, lon, om):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("A1", "tas_global", "A1 (AIMIP metric) tas, global, K/K", draws[0]),
              ("A1", "psl_global", "A1 (AIMIP metric) psl, global, Pa/K", draws[0]),
              ("A2", "C1", "A2 (anomalies) tas, land, K/K", draws[1]),
              ("A2", "C2", "A2 (anomalies) psl, global, Pa/K", draws[1])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for ax, (a, c, title, dr) in zip(axes.ravel(), panels):
        d = res[a]["cells"][c]
        ax.hist(dr[c], bins=40, color="0.78", label="seen: 2000 random sets of years")
        for x in d["windows_median"]:
            ax.axvline(x, color="tab:blue", lw=0.6, alpha=0.6)
        ax.axvline(d["threshold_random_q95"], color="k", ls="--", label="95th pct of random sets")
        ax.axvline(d["threshold_consecutive_max"], color="tab:blue", ls="--", lw=1.5, label="max of consecutive windows")
        ax.axvline(d["pool_full_median"], color="tab:green", lw=2, label="whole seen period")
        ax.axvline(d["E_test_median"], color="tab:red", lw=2.5, label="unseen test period")
        ax.set_title(f"{title}: {d['verdict']}", fontsize=10)
        ax.set_xlabel("RMS error of ENSO regression vs ERA5 (median of 5 members)", fontsize=8)
    axes[0, 0].plot([], [], color="tab:blue", lw=0.6, label="consecutive windows (seen)")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(os.path.join(out, "fig1_seen_vs_unseen_regression.png"), dpi=150)
    plt.close(fig)
    evs = [str(y) for y in EVENTS_SEEN + EVENTS_UNSEEN]
    lat2 = np.repeat(lat[:, None], len(lon), 1)
    for v, unit, lim, scale in (("tas", "K", 3.0, 1.0), ("psl", "hPa", 8.0, 0.01)):
        dom = "land" if v == "tas" else "global"
        ylo, yhi = (-60, 90) if v == "tas" else (-87.5, 87.5)       # same domain as the r values
        fig, axes = plt.subplots(2, 4, figsize=(16, 4.6), constrained_layout=True)
        for j, y in enumerate(evs):
            for i, src in enumerate(("era5", "model")):
                f = np.load(os.path.join(out, f"map_DJF{y}_{v}_{src}.npy")) * scale
                f = np.where((om == 0) & (lat2 >= -60), f, np.nan) if v == "tas" else \
                    np.where(np.abs(lat2) <= 87.5, f, np.nan)
                ax = axes[i, j]
                im = ax.pcolormesh(lon, lat, f, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
                ax.contour(lon, lat, om, levels=[0.5], colors="k", linewidths=0.3)
                ax.set_ylim(ylo, yhi)
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                grp = "seen" if int(y) in EVENTS_SEEN else "unseen"
                r = res["events"][y][f"DJF_{v}_{dom}_r"]
                ax.set_title(f"DJF {y}/{(int(y) + 1) % 100:02d} ({grp}) ERA5" if src == "era5"
                             else f"cBottle 5-member mean, r={r:.2f}", fontsize=9)
        fig.colorbar(im, ax=axes, shrink=0.8, label=f"{v} anomaly ({unit})")
        fig.savefig(os.path.join(out, f"fig2_events_DJF_{v}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
