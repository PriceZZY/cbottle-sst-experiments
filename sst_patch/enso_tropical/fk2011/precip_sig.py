"""Tropical precipitation response with pointwise significance, for Chris's 2026-11-21 request
("similar to FK11 figure 2 but showing precipitation response instead of OLR").

usage: precip_sig.py RUN_DIR REF_MAPS_NPZ OUT_NPZ OUT_JSON

No new sampling. Reads the batch files of the 2026-11-20 main run (public cBottle, 472 Jan-Feb 2001 times = 59 days x 8
three-hourly times; each time has the control and the three perturbed SST conditions sampled with the same noise).
For each experiment (tpo, tio, tip) and for the sum tpo + tio:
  per-time precipitation difference (perturbed - control), mm/day
  -> mean within each of the 59 days (same day blocks as analyze_fk_final.py)
  -> regridded to the same 1-degree grid as analyze_fk_final.py
  -> one-sample, two-sided Student t test across the 59 daily means (pointwise).
Self-check: for tpo/tio/tip the mean over days must equal the map *_dpr_mmday saved by analyze_fk_final.py.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import earth2grid
from scipy import stats

ARMS = ["tpo", "tio", "tip"]
LATMAX = 36.0                      # F&K (2011) Fig. 2 panels span about 36S-36N (measured from the PDF)


def main():
    run, ref_npz, out_npz, out_json = sys.argv[1:5]
    files = sorted(glob.glob(os.path.join(run, "batch_*.npz")))
    if len(files) != 59:
        sys.exit(f"expected 59 batch files, found {len(files)}")
    pr = {a: [] for a in ["ctrl"] + ARMS}
    ts, chans = [], None
    for f in files:
        z = np.load(f)
        c = [str(x) for x in z["channels"]]
        if chans is None:
            chans = c
        elif c != chans:
            sys.exit(f"{f}: channel list differs")
        k = c.index("pr")
        for a in pr:
            pr[a].append(z[a][:, k, :].astype("f8"))
        ts.append(z["timestamp"])
    ts = np.concatenate(ts)
    for a in pr:
        pr[a] = np.concatenate(pr[a]) * 86400.0          # kg m-2 s-1 -> mm/day
    N = ts.size
    day = np.arange(N) // 8
    ndays = int(day.max()) + 1
    if N != 472 or ndays != 59:
        sys.exit(f"unexpected N={N}, ndays={ndays}")
    if not np.array_equal(((ts - ts[0]) // 86400).astype(int), day):
        sys.exit("samples are not 8 consecutive three-hourly times per day, in order")
    if not (np.all(np.diff(ts) == 10800.0) and np.unique(ts).size == N):
        sys.exit("timestamps are not strictly three-hourly and unique")

    grid = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    lat1 = np.arange(-89.5, 90.0, 1.0)
    lon1 = np.arange(0.0, 360.0, 1.0)
    reg = earth2grid.get_regridder(grid, earth2grid.latlon.LatLonGrid(lat=list(lat1), lon=list(lon1))).to(torch.float64)

    def rg(x):
        return reg(torch.from_numpy(np.ascontiguousarray(x))).numpy()

    diffs = {a: pr[a] - pr["ctrl"] for a in ARMS}
    diffs["sum"] = diffs["tpo"] + diffs["tio"]
    del pr
    ref = np.load(ref_npz)
    LAT, LON = np.meshgrid(lat1, lon1, indexing="ij")
    w = np.cos(np.deg2rad(LAT))
    boxes = {"TPO_box": (LAT >= -15) & (LAT <= 15) & (LON >= 172) & (LON <= 285),
             "TIO_box": (LAT >= -30) & (LAT <= 30) & (LON >= 40) & (LON <= 120)}
    trop = np.abs(LAT) <= LATMAX
    tcrit = float(stats.t.ppf(0.975, ndays - 1))
    maps = {"lat1": lat1, "lon1": lon1}
    res = {"n_times": int(N), "n_days": ndays, "t_crit_95": tcrit, "first_time_utc_s": float(ts[0]),
           "last_time_utc_s": float(ts[-1]), "selfcheck_max_abs_diff_mmday": {}, "box_mean_mmday": {},
           "frac_area_significant_within_36deg": {}, "significant_extremes_within_36deg": {}}
    for a, x in diffs.items():
        dm = np.stack([x[day == i].mean(axis=0) for i in range(ndays)])    # (59, npix)
        g = rg(dm)                                                         # (59, 180, 360)
        mean = g.mean(axis=0)
        sd = g.std(axis=0, ddof=1)
        t = mean / (sd / np.sqrt(ndays))
        p = 2.0 * stats.t.sf(np.abs(t), ndays - 1)
        maps[f"{a}_dpr_mean"] = mean
        maps[f"{a}_t"] = t
        maps[f"{a}_p"] = p
        if a in ARMS:
            res["selfcheck_max_abs_diff_mmday"][a] = float(np.abs(mean - ref[f"{a}_dpr_mmday"]).max())
        res["box_mean_mmday"][a] = {}
        for bn, b in boxes.items():
            v = (g[:, b] * w[b]).sum(axis=1) / w[b].sum()                   # (59,) daily box means
            mu, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(ndays))
            res["box_mean_mmday"][a][bn] = {"mean": mu, "lo95": mu - tcrit * se, "hi95": mu + tcrit * se}
        sig = trop & (p < 0.05)
        res["frac_area_significant_within_36deg"][a] = float(w[sig].sum() / w[trop].sum())
        ms = np.where(sig, mean, np.nan)
        i, j = np.nanargmax(ms), np.nanargmin(ms)
        res["significant_extremes_within_36deg"][a] = {
            "max": [float(ms.flat[i]), float(LAT.flat[i]), float(LON.flat[i])],
            "min": [float(ms.flat[j]), float(LAT.flat[j]), float(LON.flat[j])]}
    worst = max(res["selfcheck_max_abs_diff_mmday"].values())
    if not worst < 1e-8:
        sys.exit(f"self-check failed: mean differs from saved map by {worst}")
    np.savez(out_npz, **maps)
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
