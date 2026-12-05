"""Land / ocean / box means of the paired +offset response, on the archive's 1-degree grid and mask.

Usage (env-cess, cbottle env): python analyze.py RUN_DIR [RUN_DIR ...] --ref REF_NC --out OUT.json
Each RUN_DIR holds batch_*.npz from run_pair.py (HEALPix level 6, NEST order).
Response per time = warm - ctrl of 'tas'; regridded HEALPix -> 1 deg (earth2grid bilinear);
means use cos(lat) weights and the archive file's binary ocean_mask (land = ocean_mask == 0),
the same convention that gives archive land -0.968906 K.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import xarray as xr
import earth2grid

BOXES = {"siberia": (50, 70, 60, 140), "canada": (50, 70, -120, -60)}
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def load_run(d):
    files = sorted(glob.glob(os.path.join(d, "batch_*.npz")))
    ctrl, warm, ts = [], [], []
    for f in files:
        z = np.load(f)
        ch = list(z["channels"])
        i = ch.index("tas")
        ctrl.append(z["ctrl"][:, i]); warm.append(z["warm"][:, i]); ts.append(z["timestamp"])
    return np.concatenate(ctrl), np.concatenate(warm), np.concatenate(ts), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000)
    args = ap.parse_args()

    ref = xr.open_dataset(args.ref)[["tas_resp_archive_p4", "tas_resp_oceanonly_m01", "ocean_mask"]].load()
    lat, lon = ref.lat.values.astype("f8"), ref.lon.values.astype("f8")
    assert lat[0] == -89.5 and lon[0] == -179.5 and len(lat) == 180 and len(lon) == 360

    src = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    dst = earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))
    reg = earth2grid.get_regridder(src, dst).to(torch.float64)

    def to_ll(x):
        return reg(torch.as_tensor(np.asarray(x, dtype="f8"))).numpy()

    # Self-test of orientation: an analytic field must survive the regrid.
    hlat, hlon = np.deg2rad(np.asarray(src.lat, "f8")), np.deg2rad(np.asarray(src.lon, "f8"))
    test = to_ll(np.sin(hlon) * np.cos(hlat) + 0.5 * np.sin(hlat))
    LA, LO = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    regrid_selftest_maxerr = float(np.abs(test - (np.sin(LO) * np.cos(LA) + 0.5 * np.sin(LA))).max())

    w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    om = ref.ocean_mask.values
    masks = {"global": np.ones_like(om, bool), "ocean": om == 1, "land": om == 0}
    for k, (a0, a1, o0, o1) in BOXES.items():
        masks[k] = ((lat[:, None] >= a0) & (lat[:, None] <= a1) & (lon[None, :] >= o0) & (lon[None, :] <= o1))

    def wmean(f, m):
        f = np.asarray(f)
        return float((f * w2 * m).sum(axis=(-2, -1)) / (w2 * m).sum()) if f.ndim == 2 else \
            ((f * w2 * m).sum(axis=(-2, -1)) / (w2 * m).sum())

    def wcorr(a, b, m):
        am, bm = wmean(a, m), wmean(b, m)
        return wmean((a - am) * (b - bm), m) / np.sqrt(wmean((a - am) ** 2, m) * wmean((b - bm) ** 2, m))

    arc = ref.tas_resp_archive_p4.values.astype("f8")
    pub_m01 = ref.tas_resp_oceanonly_m01.values.astype("f8")
    result = {"regrid_selftest_maxerr": regrid_selftest_maxerr,
              "archive": {k: wmean(arc, m) for k, m in masks.items()},
              "public_oceanonly_m01_phase3": {k: wmean(pub_m01, m) for k, m in masks.items()},
              "runs": {}}
    rng = np.random.default_rng(20261019)
    for d in args.runs:
        ctrl, warm, ts, nfiles = load_run(d)
        resp = to_ll(warm - ctrl)               # (N, 180, 360)
        ctrl_ll_mean = to_ll(ctrl.mean(0))
        per = {k: wmean(resp, m) for k, m in masks.items()}   # each (N,)
        mean_map = resp.mean(0)
        boot = {}
        for k in ("land", "ocean", "global", "siberia", "canada"):
            idx = rng.integers(0, len(ts), size=(args.nboot, len(ts)))
            bm = per[k][idx].mean(1)
            boot[k] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
        months = np.array([np.datetime64(int(t), "s").astype("datetime64[M]").astype(int) % 12 + 1 for t in ts]) \
            if np.issubdtype(np.asarray(ts).dtype, np.number) else None
        seas = {}
        if months is not None:
            for s, mm in SEASONS.items():
                sel = np.isin(months, mm)
                seas[s] = {"n": int(sel.sum()), "land": float(per["land"][sel].mean())}
        result["runs"][os.path.basename(os.path.normpath(d))] = {
            "n_samples": int(len(ts)), "n_batches": nfiles,
            "mean": {k: float(v.mean()) for k, v in per.items()},
            "boot95": boot,
            "seasonal_land": seas,
            "pattern_corr_land_vs_archive": float(wcorr(mean_map, arc, masks["land"])),
            "pattern_corr_global_vs_archive": float(wcorr(mean_map, arc, masks["global"])),
            "rms_land_vs_archive": float(np.sqrt(wmean((mean_map - arc) ** 2, masks["land"]))),
            "ctrl_tas_global_mean_K": wmean(ctrl_ll_mean, masks["global"]),
        }
    result["rms_land_public_m01_vs_archive"] = float(np.sqrt(wmean((pub_m01 - arc) ** 2, masks["land"])))
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
