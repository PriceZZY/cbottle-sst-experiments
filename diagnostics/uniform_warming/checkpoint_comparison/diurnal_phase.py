"""Diurnal-phase diagnostic: does a run's land tas follow true local solar time?

Usage (env-cess, cbottle env): python diurnal_phase.py RUN_DIR [RUN_DIR ...] --ref REF_NC --out OUT.json
Each RUN_DIR holds batch_*.npz from run_pair.py (control arm 'ctrl', HEALPix level 6 NEST, timestamps in seconds).
Control-arm tas is regridded to 1 degree exactly as analyze.py does; anomalies are taken against each cell's mean over
all samples; land = ocean_mask == 0 within 60S-60N, cos(lat) weights. Anomalies are composited on three clocks:
  true   = UTC hour + lon/15     (correct local solar time)
  mirror = UTC hour - lon/15     (the clock of the legacy calendar formula)
  triple = UTC hour + 3*lon/15   (where a legacy-trained model run with the fixed formula would put local time)
A run whose calendar setting matches the one its weights were trained with should show its sharpest composite, with an
afternoon maximum, on the 'true' clock. Reported per clock: first-harmonic amplitude (K) and phase (hour of maximum),
and the 3-hour-bin composite. Descriptive only.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import xarray as xr
import earth2grid


def load_ctrl(d):
    files = sorted(glob.glob(os.path.join(d, "batch_*.npz")))
    ctrl, ts = [], []
    for f in files:
        z = np.load(f)
        i = list(z["channels"]).index("tas")
        ctrl.append(z["ctrl"][:, i]); ts.append(z["timestamp"])
    return np.concatenate(ctrl), np.concatenate(ts).astype("f8"), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N samples (0 = all)")
    args = ap.parse_args()
    ref = xr.open_dataset(args.ref)[["ocean_mask"]].load()
    lat, lon = ref.lat.values.astype("f8"), ref.lon.values.astype("f8")
    assert lat[0] == -89.5 and lon[0] == -179.5 and len(lat) == 180 and len(lon) == 360
    src = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    dst = earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))
    reg = earth2grid.get_regridder(src, dst).to(torch.float64)
    land = (ref.ocean_mask.values == 0) & (np.abs(lat)[:, None] <= 60)
    w = (np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))))[land]
    lon_land = (np.ones((len(lat), 1)) * lon[None, :])[land]
    out = {"n_land_cells": int(land.sum()), "runs": {}}
    for d in args.runs:
        ctrl, ts, nfiles = load_ctrl(d)
        if args.limit:
            ctrl, ts = ctrl[:args.limit], ts[:args.limit]
        ll = reg(torch.as_tensor(ctrl.astype("f8"))).numpy()[:, land]       # (N, cells)
        anom = ll - ll.mean(0, keepdims=True)
        hour = (ts % 86400) / 3600.0
        res = {"n_samples": int(len(ts)), "n_batches": nfiles,
               "utc_hours": sorted(set(np.round(hour, 3).tolist()))}
        for name, k in (("true", 1.0), ("mirror", -1.0), ("triple", 3.0)):
            clock = (hour[:, None] + k * lon_land[None, :] / 15.0) % 24.0     # (N, cells)
            ww = np.broadcast_to(w, clock.shape)
            ang = 2 * np.pi * clock / 24.0
            a = (anom * ww * np.cos(ang)).sum() / ww.sum() * 2
            b = (anom * ww * np.sin(ang)).sum() / ww.sum() * 2
            amp, peak = float(np.hypot(a, b)), float((np.degrees(np.arctan2(b, a)) / 15.0) % 24.0)
            bins = np.floor(clock / 3.0).astype(int)
            comp = [float((anom * ww)[bins == j].sum() / ww[bins == j].sum()) for j in range(8)]
            res[name] = {"harmonic_amp_K": amp, "harmonic_peak_hour": peak, "composite_3h_K": comp}
        out["runs"][os.path.basename(os.path.normpath(d))] = res
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
