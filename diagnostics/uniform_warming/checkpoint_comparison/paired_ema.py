"""Paired EMA-minus-raw land response for the public cBottle-3d run, on the archive's 1-degree grid and mask.

Usage (env-cess, cbottle env):
  python paired_ema.py --pair NAME RUN_BASE RUN_OTHER [--pair ...] --primary NAME --ref REF_NC --out OUT.json
Per time t: r_t = cos(lat)-weighted land mean of the tas response (warm - ctrl), regridded HEALPix -> 1 deg
(earth2grid bilinear), land = ocean_mask == 0 -- the same convention as analyze.py and paired_pcmdi.py.
D = mean over t of (r_t[OTHER] - r_t[BASE]); 95% interval from 2,000 paired resamples of times (seed 20261028).
Timestamps and seeds must match between the two runs of a pair. Positive control per pair: the control arms must not be
bitwise identical (the weights really differ).
Decision (PREREG_ema, primary pair only; BASE = the 10/19 raw public run, OTHER = EMA with the stage-0 calendar flag):
  |D| <= 0.30 K -> close to raw; else L_OTHER <= 0 -> land no longer warms; otherwise -> still warms, differs by > 0.30 K.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import xarray as xr
import earth2grid

TOL_K = 0.30


def load_run(d):
    files = sorted(glob.glob(os.path.join(d, "batch_*.npz")))
    ctrl, warm, ts, seeds = [], [], [], []
    for f in files:
        z = np.load(f)
        i = list(z["channels"]).index("tas")
        ctrl.append(z["ctrl"][:, i]); warm.append(z["warm"][:, i])
        ts.append(z["timestamp"]); seeds.append(z["seeds"])
    return np.concatenate(ctrl), np.concatenate(warm), np.concatenate(ts), np.concatenate(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "RUN_BASE", "RUN_OTHER"), required=True)
    ap.add_argument("--primary", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000)
    args = ap.parse_args()
    if args.primary not in [p[0] for p in args.pair]:
        raise SystemExit("primary pair not given")

    ref = xr.open_dataset(args.ref)[["ocean_mask"]].load()
    lat, lon = ref.lat.values.astype("f8"), ref.lon.values.astype("f8")
    assert lat[0] == -89.5 and lon[0] == -179.5 and len(lat) == 180 and len(lon) == 360
    src = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    dst = earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))
    reg = earth2grid.get_regridder(src, dst).to(torch.float64)
    w = np.cos(np.deg2rad(lat))[:, None] * (ref.ocean_mask.values == 0)

    def land_series(ctrl, warm):
        resp = reg(torch.as_tensor(np.asarray(warm - ctrl, dtype="f8"))).numpy()   # (N, 180, 360)
        return (resp * w).sum(axis=(-2, -1)) / w.sum()

    rng = np.random.default_rng(20261028)
    out = {"tolerance_K": TOL_K, "primary": args.primary, "pairs": {}}
    for name, run_b, run_o in args.pair:
        cb, wb, tb, sb = load_run(run_b)
        co, wo, to, so = load_run(run_o)
        if not (np.array_equal(tb, to) and np.array_equal(sb, so)):
            raise SystemExit(f"{name}: timestamps or seeds differ between the two runs")
        if cb.shape != co.shape or np.array_equal(cb, co):
            raise SystemExit(f"{name}: control arms are bitwise identical or differ in shape (positive control failed)")
        rb, ro = land_series(cb, wb), land_series(co, wo)
        mb = reg(torch.as_tensor(np.asarray((wb - cb).mean(0), dtype="f8"))).numpy()   # mean response maps, 1 deg
        mo = reg(torch.as_tensor(np.asarray((wo - co).mean(0), dtype="f8"))).numpy()
        ab, ao = (mb * w).sum() / w.sum(), (mo * w).sum() / w.sum()
        corr = float(((mb - ab) * (mo - ao) * w).sum() / np.sqrt(((mb - ab) ** 2 * w).sum() * ((mo - ao) ** 2 * w).sum()))
        dt = ro - rb
        idx = rng.integers(0, len(dt), size=(args.nboot, len(dt)))
        bm = dt[idx].mean(1)
        res = {"run_base": run_b, "run_other": run_o, "n": int(len(dt)),
               "land_base": float(rb.mean()), "land_other": float(ro.mean()),
               "D": float(dt.mean()), "D_boot95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
               "D_sd_per_time": float(dt.std(ddof=1)),
               "ctrl_max_abs_diff_K": float(np.abs(co - cb).max()),
               "pattern_corr_land_other_vs_base": corr}
        if name == args.primary:
            if abs(res["D"]) <= TOL_K:
                res["decision"] = "close to raw (|D| <= 0.30 K)"
            elif res["land_other"] <= 0:
                res["decision"] = "land no longer warms (L_EMA <= 0)"
            else:
                res["decision"] = "still warms, differs from raw by more than 0.30 K"
        out["pairs"][name] = res
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
