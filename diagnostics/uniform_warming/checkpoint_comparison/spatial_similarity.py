"""Spatial similarity of the land response maps of the three checkpoint configurations (post hoc, descriptive).

Planned on 13 November 2026, after a reader of the land response maps remarked that the three configurations show
the same pattern with a different scaling. The point estimates on the 432-pair mean maps were computed and seen before this
script was written (pattern_stats.py); this script adds intervals. There is no decision rule: the quantities are reported.

Quantities, all on the 1-degree grid and land mask of the reference file, with cosine-latitude weights, for the mean response
map of a configuration (mean over the 432 pairs of (warm - ctrl) near-surface air temperature, divided by 4 K):
  land mean; spatial standard deviation over land; land-area fraction with a negative response;
  for each pair of configurations: centred pattern correlation over land, land-area fraction where the first is larger,
  difference of the land means; the same means and differences for Northern Hemisphere land and tropical land (30S-30N).
Intervals: 2.5 and 97.5 percentiles over 2,000 resamples; the mean maps are recomputed for every resample, with the same
resampled pairs for all configurations. Two schemes: pairs resampled (seed 20261110); whole calendar years resampled
(36 years of 12 monthly dates, seed 20261111).
What this cannot say: a correlation of mean maps does not show that two maps differ only by a shift or a factor; an area
fraction of the mean map is not a fraction of land with a significant response.

    python spatial_similarity.py --ref REF_NC --out OUT.json [--extract OUT.npz] p4=RUN_DIR public=RUN_DIR ema=RUN_DIR
"""
import argparse, glob, hashlib, json, os
import numpy as np, torch, xarray as xr, earth2grid

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True); ap.add_argument("--extract", default=None)
ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("runs", nargs="+")
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

ref = xr.open_dataset(a.ref)[["ocean_mask"]].load()
lat, lon = ref.lat.values.astype("f8"), ref.lon.values.astype("f8")
assert lat[0] == -89.5 and lon[0] == -179.5 and len(lat) == 180 and len(lon) == 360
land = ref.ocean_mask.values == 0
LAT = np.broadcast_to(lat[:, None], land.shape)[land]
w_all = np.cos(np.deg2rad(LAT))
REG = {"all land": np.ones_like(w_all, bool), "Northern Hemisphere land": LAT > 0, "tropical land (30S-30N)": np.abs(LAT) <= 30}
W = {k: np.where(m, w_all, 0.0) / w_all[m].sum() for k, m in REG.items()}
w = W["all land"]
reg = earth2grid.get_regridder(earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST),
                               earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))).to(torch.float64)

D, T, info = {}, {}, {"runs": {}}
for spec in a.runs:
    name, d = spec.split("=", 1)
    rows, ts, seeds = [], [], []
    for f in sorted(glob.glob(os.path.join(d, "batch_*.npz"))):
        z = np.load(f); i = list(z["channels"]).index("tas")
        diff = torch.as_tensor(z["warm"][:, i].astype("f8") - z["ctrl"][:, i].astype("f8"))
        g = np.stack([reg(x).numpy() for x in diff])                       # (8, 180, 360)
        rows.append(g[:, land] / 4.0); ts.append(z["timestamp"]); seeds.append(z["seeds"])
    D[name] = np.concatenate(rows); T[name] = (np.concatenate(ts), np.concatenate(seeds))
    info["runs"][name] = {"dir": d, "n_pairs": int(D[name].shape[0]), "manifest_sha256": sha(os.path.join(d, "manifest.json"))}
names = list(D)
n = D[names[0]].shape[0]
assert n == 432 and all(D[k].shape == (432, int(land.sum())) for k in names)
t0 = T[names[0]][0]
assert all(np.array_equal(T[k][0], t0) for k in names), "the configurations do not share the dates"
info["same_seeds_in_all_runs"] = bool(all(np.array_equal(T[k][1], T[names[0]][1]) for k in names))
years = t0.astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
assert np.array_equal(years, np.repeat(np.arange(1979, 2015), 12)), "dates are not 12 per year in order"
PAIRS = [("public", "p4"), ("public", "ema"), ("ema", "p4")]


def stats(M):
    """M[name]: (R, n_land) mean maps of R resamples -> dict of arrays of length R"""
    o = {}
    mean = {k: {r: M[k] @ W[r] for r in W} for k in M}
    for k in M:
        X = M[k] - mean[k]["all land"][:, None]
        o[f"{k} | spatial sd over land"] = np.sqrt((X ** 2) @ w)
        o[f"{k} | land-area fraction with negative response"] = (M[k] < 0) @ w
        for r in W:
            o[f"{k} | mean, {r}"] = mean[k][r]
    for x, y in PAIRS:
        X, Y = M[x] - mean[x]["all land"][:, None], M[y] - mean[y]["all land"][:, None]
        o[f"{x} and {y} | pattern correlation over land"] = ((X * Y) @ w) / np.sqrt(((X ** 2) @ w) * ((Y ** 2) @ w))
        o[f"{x} minus {y} | land-area fraction where positive"] = (M[x] > M[y]) @ w
        o[f"{x} minus {y} | spatial sd of the difference over land"] = np.sqrt(((X - Y) ** 2) @ w)
        for r in W:
            o[f"{x} minus {y} | mean, {r}"] = mean[x][r] - mean[y][r]
    return o


point = {k: float(v[0]) for k, v in stats({k: D[k].mean(0, keepdims=True) for k in names}).items()}
idx = {"pairs": np.random.default_rng(20261110).integers(0, n, size=(a.nboot, n))}
rb = np.random.default_rng(20261111).integers(0, 36, size=(a.nboot, 36))
idx["years"] = (rb[:, :, None] * 12 + np.arange(12)).reshape(a.nboot, n)
res = {"units": "K per K of prescribed ocean warming (fractions and correlations have no unit)", "n_boot": a.nboot,
       "seeds": {"pairs": 20261110, "years": 20261111}, "n_land_cells": int(land.sum()), "ref_sha256": sha(a.ref), **info, "point": point}
for scheme, ix in idx.items():
    acc = {k: [] for k in point}
    for c in range(0, a.nboot, 250):                                       # 250 resamples at a time
        C = np.zeros((min(250, a.nboot - c), n)); rows = np.arange(C.shape[0])[:, None]
        np.add.at(C, (np.broadcast_to(rows, ix[c:c + 250].shape), ix[c:c + 250]), 1.0)
        s = stats({k: (C @ D[k]) / n for k in names})
        for k in acc: acc[k].append(s[k])
    res[scheme] = {k: [float(np.percentile(np.concatenate(v), 2.5)), float(np.percentile(np.concatenate(v), 97.5))] for k, v in acc.items()}
json.dump(res, open(a.out, "w"), indent=1)
if a.extract:                                                              # per-pair land values, for an independent recomputation
    np.savez_compressed(a.extract, lat_of_land_cell=LAT.astype("f4"), timestamp=t0, **{f"{k}__pair_land_K_per_K": D[k].astype("f4") for k in names})
for k, v in point.items(): print(f"{k:70s} {v:+.4f}  pairs ({res['pairs'][k][0]:+.4f}, {res['pairs'][k][1]:+.4f})  years ({res['years'][k][0]:+.4f}, {res['years'][k][1]:+.4f})")
