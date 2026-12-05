"""Analysis for PREREG_fk2011.md: responses, Q1-Q5 with day-block bootstrap intervals, S1-S7, map fields.

usage: analyze_fk_final.py RUN_DIR OUT_JSON OUT_NPZ
Only change from the frozen analyze_fk.py (audit R1, 2026-11-20): Q3 is now computed as registered - each time is
regridded to the 1-degree latitude-longitude grid and the four centres are read bilinearly from it. The frozen script
interpolated directly from HEALPix to the four points; that value is kept as extra_Q3_pna_direct_from_healpix_m.
Outputs are in HEALPix level 6, NEST order (as returned by cBottle's sampler; same convention as our earlier runs).
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import earth2grid

G = 9.80665
LEVELS = [1000, 850, 700, 500, 300, 200, 50, 10]
ARMS = ["tpo", "tio", "tip"]
NB, BOOT_SEED = 4000, 2011
PNA_PTS = [(20.0, 200.0, +1), (45.0, 195.0, -1), (55.0, 245.0, +1), (30.0, 275.0, -1)]


def main():
    run, out_json, out_npz = sys.argv[1:4]
    files = sorted(glob.glob(os.path.join(run, "batch_*.npz")))
    if not files:
        sys.exit("no batch files")
    data = {a: [] for a in ["ctrl"] + ARMS}
    stamps, seeds, chans = [], [], None
    for f in files:
        z = np.load(f)
        c = [str(x) for x in z["channels"]]
        if chans is None:
            chans = c
        elif c != chans:
            sys.exit(f"{f}: channel list differs")
        for a in data:
            data[a].append(z[a].astype("f8"))
        stamps.append(z["timestamp"])
        seeds.append(z["seeds"])
    for a in data:
        data[a] = np.concatenate(data[a])               # (N, C, npix)
    seeds = np.concatenate(seeds)
    N = data["ctrl"].shape[0]
    if len(np.unique(seeds)) != N:
        sys.exit("duplicate seeds")
    ci = {c: i for i, c in enumerate(chans)}
    for a in data:                                       # geopotential -> geopotential height (m)
        for lev in LEVELS:
            data[a][:, ci[f"Z{lev}"]] /= G

    grid = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    plat = np.asarray(grid.lat, dtype="f8")
    plon = np.mod(np.asarray(grid.lon, dtype="f8"), 360.0)
    cap = plat >= 60.0
    band = (plat >= 55.0) & (plat <= 65.0)
    tpo_box = (plat >= -15) & (plat <= 15) & (plon >= 172) & (plon <= 285)
    tio_box = (plat >= -30) & (plat <= 30) & (plon >= 40) & (plon <= 120)

    lat1 = np.arange(-89.5, 90.0, 1.0)
    lon1 = np.arange(0.0, 360.0, 1.0)
    reg = earth2grid.get_regridder(grid, earth2grid.latlon.LatLonGrid(lat=list(lat1), lon=list(lon1))).to(torch.float64)
    plats = sorted({p[0] for p in PNA_PTS})
    plons = sorted({p[1] for p in PNA_PTS})
    reg_pts = earth2grid.get_regridder(grid, earth2grid.latlon.LatLonGrid(lat=plats, lon=plons)).to(torch.float64)

    def rg(x):
        return reg(torch.from_numpy(np.ascontiguousarray(x))).numpy()

    def pna_direct(dz500):                               # frozen method: HEALPix -> the four points directly
        p = reg_pts(torch.from_numpy(np.ascontiguousarray(dz500))).numpy()      # (N, nlat, nlon)
        return sum(s * p[:, plats.index(la), plons.index(lo)] for la, lo, s in PNA_PTS) / 4.0

    def bilinear(g, la, lo):                             # g: (n, 180, 360) on lat1 x lon1 (1-degree, lat at half degrees)
        fi = la - lat1[0]; i0 = int(np.floor(fi)); wi = fi - i0
        fj = lo - lon1[0]; j0 = int(np.floor(fj)) % 360; wj = fj - np.floor(fj); j1 = (j0 + 1) % 360
        return ((1 - wi) * (1 - wj) * g[:, i0, j0] + (1 - wi) * wj * g[:, i0, j1]
                + wi * (1 - wj) * g[:, i0 + 1, j0] + wi * wj * g[:, i0 + 1, j1])

    def pna(dz500):                                      # registered method: 1-degree regrid, then bilinear at the centres
        out = np.zeros(dz500.shape[0])
        for k0 in range(0, dz500.shape[0], 64):
            g = rg(dz500[k0:k0 + 64])
            for la, lo, s in PNA_PTS:
                out[k0:k0 + 64] += s * bilinear(g, la, lo) / 4.0
        return out

    day = np.arange(N) // 8
    ndays = int(day.max()) + 1
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, ndays, size=(NB, ndays))

    def summarize(v):                                    # v: per-time values (N,)
        dm = np.array([v[day == d].mean() for d in range(ndays)])
        bs = dm[boot_idx].mean(axis=1)
        return {"mean": float(v.mean()), "lo95": float(np.percentile(bs, 2.5)), "hi95": float(np.percentile(bs, 97.5))}

    res = {"n_times": int(N), "n_days": ndays, "n_boot": NB, "boot_seed": BOOT_SEED, "files": len(files),
           "Q1_pcap_Z850_m": {}, "Q2_pcap_Z_m_by_level": {}, "Q3_pna_Z500_m": {}, "Q4_U10_55_65N_ms": {},
           "Q5_olr_box_Wm2": {}, "extra_U50_55_65N_ms": {}, "extra_pcap_slp_hPa": {},
           "extra_Q3_pna_direct_from_healpix_m": {}}
    maps = {"lat1": lat1, "lon1": lon1, "levels": np.array(LEVELS)}
    ctrl = data["ctrl"]
    for lev in LEVELS:
        maps[f"ctrl_Z{lev}"] = rg(ctrl[:, ci[f"Z{lev}"]].mean(0))
    maps["ctrl_slp_hPa"] = rg(ctrl[:, ci["pres_msl"]].mean(0)) / 100.0
    for a in ARMS:
        d = data[a] - ctrl
        res["Q1_pcap_Z850_m"][a] = summarize(d[:, ci["Z850"]][:, cap].mean(1))
        res["Q2_pcap_Z_m_by_level"][a] = {str(lev): summarize(d[:, ci[f"Z{lev}"]][:, cap].mean(1)) for lev in LEVELS}
        res["Q3_pna_Z500_m"][a] = summarize(pna(d[:, ci["Z500"]]))
        res["extra_Q3_pna_direct_from_healpix_m"][a] = summarize(pna_direct(d[:, ci["Z500"]]))
        res["Q4_U10_55_65N_ms"][a] = summarize(d[:, ci["U10"]][:, band].mean(1))
        res["extra_U50_55_65N_ms"][a] = summarize(d[:, ci["U50"]][:, band].mean(1))
        res["extra_pcap_slp_hPa"][a] = summarize(d[:, ci["pres_msl"]][:, cap].mean(1) / 100.0)
        res["Q5_olr_box_Wm2"][a] = {"TPO_box": summarize(d[:, ci["rlut"]][:, tpo_box].mean(1)),
                                    "TIO_box": summarize(d[:, ci["rlut"]][:, tio_box].mean(1))}
        dm = d.mean(0)
        zl = np.stack([rg(dm[ci[f"Z{lev}"]]) for lev in LEVELS])           # (nlev, nlat, nlon)
        maps[f"{a}_dZ200_wave"] = zl[LEVELS.index(200)] - zl[LEVELS.index(200)].mean(axis=1, keepdims=True)
        maps[f"{a}_dZ500"] = zl[LEVELS.index(500)]
        maps[f"{a}_dZ_zonal"] = zl.mean(axis=2)                              # (nlev, nlat)
        maps[f"{a}_dU_zonal"] = np.stack([rg(dm[ci[f"U{lev}"]]).mean(axis=1) for lev in (850, 200, 50, 10)])
        maps[f"{a}_dslp_hPa"] = rg(dm[ci["pres_msl"]]) / 100.0
        maps[f"{a}_dolr"] = rg(dm[ci["rlut"]])
        maps[f"{a}_dpr_mmday"] = rg(dm[ci["pr"]]) * 86400.0

    q1, q3, q4 = res["Q1_pcap_Z850_m"], res["Q3_pna_Z500_m"], res["Q4_U10_55_65N_ms"]
    crit = {
        "S1_pcapZ850_TPO_pos": q1["tpo"]["lo95"] > 0,
        "S2_pcapZ850_TIO_neg": q1["tio"]["hi95"] < 0,
        # Amendment 1: F&K Fig. 8 gives TPO about +17, TIO about -22.5, TIP about -6 m (cancellation)
        "S3_pcapZ850_TIP_cancellation": (q1["tio"]["mean"] < q1["tip"]["mean"] < q1["tpo"]["mean"]
                                         and abs(q1["tip"]["mean"]) < min(abs(q1["tpo"]["mean"]), abs(q1["tio"]["mean"]))),
        "S4_PNA_TPO_pos": q3["tpo"]["lo95"] > 0,
        "S5_PNA_TIO_neg": q3["tio"]["hi95"] < 0,
        "S6_U10_TPO_neg": q4["tpo"]["hi95"] < 0,
        "S7_U10_TIO_pos": q4["tio"]["lo95"] > 0,
    }
    res["fk_fig8_pcapZ850_m_approx"] = {"tpo": 17.0, "tio": -22.5, "tip": -6.0,
                                        "note": "read off F&K (2011) Fig. 8, about +-1 m (Amendment 1)"}
    res["criteria"] = {k: bool(v) for k, v in crit.items()}
    res["n_met_of_7"] = int(sum(crit.values()))
    res["ctrl_sanity"] = {"pcap_Z500_m": float(ctrl[:, ci["Z500"]][:, cap].mean()),
                          "global_tas_K": float(ctrl[:, ci["tas"]].mean()),
                          "slp_aleutian_min_hPa": float(np.nanmin(maps["ctrl_slp_hPa"][(lat1 >= 40) & (lat1 <= 60)][:, 160:220])),
                          "slp_icelandic_min_hPa": float(np.nanmin(maps["ctrl_slp_hPa"][(lat1 >= 55) & (lat1 <= 70)][:, 310:350]))}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=1)
    np.savez(out_npz, **maps)
    print(json.dumps({"n_times": N, "criteria": res["criteria"], "n_met_of_7": res["n_met_of_7"],
                      "Q1": {a: round(q1[a]["mean"], 2) for a in ARMS},
                      "Q3": {a: round(q3[a]["mean"], 2) for a in ARMS},
                      "Q4": {a: round(q4[a]["mean"], 3) for a in ARMS},
                      "ctrl_sanity": res["ctrl_sanity"]}, indent=1))


if __name__ == "__main__":
    main()
