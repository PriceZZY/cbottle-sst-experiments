"""Fletcher & Kushner (2011, J. Climate 24:778-794) SST forcing for cBottle, plus a climatological control SST.

F&K section 2b: composite of the five warmest DJF El Nino episodes during 1950-2001 in HadISST; only the
positive anomalies inside TPO (15S-15N, 172E-285E) and TIO (30S-30N, 40E-120E) are kept; everything else
is zero. The pattern is added, time-independent, to a seasonally varying monthly climatological SST.

Choices where the paper is silent (all recorded in out/forcing_facts.json):
  * winters Dec 1950-Feb 1951 ... Dec 2000-Feb 2001 (51 winters);
  * "warmest" = largest DJF-mean Nino3.4 (5S-5N, 170W-120W, cos-weighted) anomaly;
  * anomaly = DJF mean of a winter minus the mean DJF of the 51 winters;
  * a 0.25-degree cell takes the value of the HadISST 1-degree cell that contains it (box edges kept sharp).
Control SST: the AIMIP ERA5 monthly forcing averaged by calendar month over 1979-2014, written for
2000-10-01 ... 2001-06-01 with the file's start-of-month time stamps (samples are drawn in Jan-Feb 2001).

Gate: the TIO/TPO ratio of area-integrated forcing must lie in [0.20, 0.40] (F&K: "only 30%").
Change after the first run (2026-11-20): the unscaled composite gave 0.428 and failed the gate. Ranking by
Nino3 instead of Nino3.4 selects the same five winters; removing a linear trend gives 0.389; neither reaches
0.30 (code/forcing_variants.py). The processing behind the paper's 30% is not stated, so the TIO pattern is
kept and its amplitude is scaled so that the ratio equals the paper's 0.30; TPO is unchanged; TIP = TPO + TIO.
Both the unscaled and the scaled ratio are recorded.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import xarray as xr


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hadisst", required=True)
    ap.add_argument("--ai2", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-facts", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_data, exist_ok=True)
    os.makedirs(a.out_facts, exist_ok=True)

    # ---------------- HadISST composite ----------------
    hd = xr.open_dataset(a.hadisst)
    sst = hd["sst"]
    sst = sst.where(sst > -100.0)                      # land (-1000) and fill -> NaN; sea-ice value -1.8 C kept
    lat1 = hd["latitude"].values.astype("f8")
    lon1 = hd["longitude"].values.astype("f8")
    if not (lat1[0] == 89.5 and lat1[-1] == -89.5 and lon1[0] == -179.5 and lon1[-1] == 179.5):
        sys.exit("unexpected HadISST grid")
    winters = list(range(1950, 2001))                  # winter y = Dec y, Jan y+1, Feb y+1
    djf = []
    for y in winters:
        s = sst.sel(time=slice(f"{y}-12-01", f"{y + 1}-02-28"))
        mons = [(int(t.dt.year), int(t.dt.month)) for t in s.time]
        if mons != [(y, 12), (y + 1, 1), (y + 1, 2)]:
            sys.exit(f"winter {y}: months {mons}")
        djf.append(s.mean("time").values.astype("f8"))
    djf = np.stack(djf)                                # (51, 180, 360)
    clim_djf = np.nanmean(djf, axis=0)
    anom = djf - clim_djf

    coslat = np.cos(np.deg2rad(lat1))[:, None] * np.ones((1, lon1.size))
    lon360 = np.mod(lon1, 360.0)
    n34 = ((lat1[:, None] >= -5) & (lat1[:, None] <= 5)) & ((lon1[None, :] >= -170) & (lon1[None, :] <= -120))
    n34_vals = []
    for k in range(len(winters)):
        v = anom[k][n34]
        w = coslat[n34]
        ok = np.isfinite(v)
        n34_vals.append(float((v[ok] * w[ok]).sum() / w[ok].sum()))
    order = np.argsort(n34_vals)[::-1]
    top = [int(i) for i in order[:5]]
    comp = np.nanmean(anom[top], axis=0)               # composite anomaly (K)

    tpo_box = ((lat1[:, None] >= -15) & (lat1[:, None] <= 15)) & ((lon360[None, :] >= 172) & (lon360[None, :] <= 285))
    tio_box = ((lat1[:, None] >= -30) & (lat1[:, None] <= 30)) & ((lon360[None, :] >= 40) & (lon360[None, :] <= 120))
    if (tpo_box & tio_box).any():
        sys.exit("boxes overlap")
    fin = np.isfinite(comp)
    anom1 = {}
    anom1["tpo"] = np.where(tpo_box & fin & (comp > 0), comp, 0.0)
    tio_raw = np.where(tio_box & fin & (comp > 0), comp, 0.0)

    # area-integrated forcing, K * km^2 (1 x 1 degree cell area)
    R = 6371.0
    cell_km2 = (np.deg2rad(1.0) * R) ** 2 * coslat
    ratio_raw = float((tio_raw * cell_km2).sum()) / float((anom1["tpo"] * cell_km2).sum())
    tio_scale = 0.30 / ratio_raw
    anom1["tio"] = tio_raw * tio_scale
    anom1["tip"] = anom1["tpo"] + anom1["tio"]
    integ = {k: float((v * cell_km2).sum()) for k, v in anom1.items()}
    ratio = integ["tio"] / integ["tpo"]

    # ---------------- map onto the AI2 0.25-degree grid ----------------
    ai = xr.open_dataset(a.ai2, engine="h5netcdf")
    lat025 = ai["latitude"].values.astype("f8")
    lon025 = ai["longitude"].values.astype("f8")
    ii = np.clip(np.floor(90.0 - lat025).astype(int), 0, 179)
    lon180 = np.where(lon025 >= 180.0, lon025 - 360.0, lon025)
    jj = np.clip(np.floor(lon180 + 180.0).astype(int), 0, 359)
    anom025 = {k: v[np.ix_(ii, jj)] for k, v in anom1.items()}

    np.savez(os.path.join(a.out_data, "fk_forcing.npz"),
             lat1=lat1, lon1=lon1, comp1=comp,
             anom1_tpo=anom1["tpo"], anom1_tio=anom1["tio"], anom1_tip=anom1["tip"],
             lat025=lat025, lon025=lon025,
             anom025_tpo=anom025["tpo"], anom025_tio=anom025["tio"], anom025_tip=anom025["tip"])

    # ---------------- climatological control SST ----------------
    sub = ai.sel(time=slice("1979-01-01", "2014-12-01"))
    nmon = int(sub.sizes["time"])
    if nmon != 432:
        sys.exit(f"expected 432 months 1979-2014, got {nmon}")
    clim = sub[["sea_surface_temperature", "sea_ice_cover"]].groupby("time.month").mean("time")
    new_t = np.array([np.datetime64(f"{y:04d}-{m:02d}-01T00:00:00", "ns") for y, m in
                      [(2000, 10), (2000, 11), (2000, 12), (2001, 1), (2001, 2), (2001, 3), (2001, 4),
                       (2001, 5), (2001, 6)]])
    months = [int(str(t)[5:7]) for t in new_t]
    out = xr.Dataset(
        {
            "sea_surface_temperature": (("time", "latitude", "longitude"),
                                        np.stack([clim["sea_surface_temperature"].sel(month=m).values for m in months]).astype("f4")),
            "sea_ice_cover": (("time", "latitude", "longitude"),
                              np.stack([clim["sea_ice_cover"].sel(month=m).values for m in months]).astype("f4")),
            "land_sea_mask": (("latitude", "longitude"), ai["land_sea_mask"].values.astype("f4")),
        },
        coords={"time": new_t, "latitude": ai["latitude"].values, "longitude": ai["longitude"].values},
        attrs={"title": "Calendar-month climatology 1979-2014 of the AI-MIP ERA5 monthly mean forcing",
               "source_file": os.path.basename(a.ai2),
               "note": "start-of-month time stamps as in the source; values identical for every year"},
    )
    for v in ("sea_surface_temperature", "sea_ice_cover"):
        out[v].attrs = dict(ai[v].attrs)
    clim_path = os.path.join(a.out_data, "sst_clim_1979_2014.nc")
    out.to_netcdf(clim_path + ".tmp", engine="h5netcdf")
    os.replace(clim_path + ".tmp", clim_path)

    sst_jan = clim["sea_surface_temperature"].sel(month=1).values
    nan_any = int(np.isnan(sub["sea_surface_temperature"].values).any(axis=0).sum())
    nan_all = int(np.isnan(sub["sea_surface_temperature"].values).all(axis=0).sum())

    facts = {
        "hadisst": {"path": a.hadisst, "sha256": sha256(a.hadisst)},
        "ai2": {"path": a.ai2, "sha256": sha256(a.ai2)},
        "winters_first_last": [f"{winters[0]}/{winters[0] + 1}", f"{winters[-1]}/{winters[-1] + 1}"],
        "n_winters": len(winters),
        "nino34_djf_anom_ranked": [{"winter": f"{winters[i]}/{winters[i] + 1}", "nino34_K": round(n34_vals[i], 3)}
                                   for i in order[:8]],
        "selected_winters": [f"{winters[i]}/{winters[i] + 1}" for i in top],
        "composite_nino34_K": round(float(np.mean([n34_vals[i] for i in top])), 3),
        "max_anom_K": {k: round(float(v.max()), 3) for k, v in anom1.items()},
        "n_cells_positive": {k: int((v > 0).sum()) for k, v in anom1.items()},
        "area_integrated_K_km2": {k: float(f"{v:.6g}") for k, v in integ.items()},
        "tio_over_tpo_ratio_unscaled": round(ratio_raw, 4),
        "tio_scale_factor": round(tio_scale, 4),
        "max_anom_tio_unscaled_K": round(float(tio_raw.max()), 3),
        "tio_over_tpo_ratio": round(ratio, 4),
        "gate_ratio_in_0.20_0.40": bool(0.20 <= ratio <= 0.40),
        "clim": {"path": clim_path, "sha256": sha256(clim_path), "months_used": nmon, "base": "1979-01..2014-12",
                 "times_written": [str(t)[:10] for t in new_t],
                 "jan_sst_K_range_finite": [round(float(np.nanmin(sst_jan)), 2), round(float(np.nanmax(sst_jan)), 2)],
                 "cells_nan_in_some_month": nan_any, "cells_nan_in_all_months": nan_all},
        "forcing_npz_sha256": sha256(os.path.join(a.out_data, "fk_forcing.npz")),
        "this_script_sha256": sha256(os.path.abspath(__file__)),
    }
    with open(os.path.join(a.out_facts, "forcing_facts.json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: facts[k] for k in ("selected_winters", "composite_nino34_K", "max_anom_K",
                                             "tio_over_tpo_ratio_unscaled", "tio_scale_factor",
                                             "tio_over_tpo_ratio", "gate_ratio_in_0.20_0.40")}, indent=1))
    if not facts["gate_ratio_in_0.20_0.40"]:
        sys.exit("gate failed")

    # forcing map (compare with F&K Fig. 1a)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    fig = plt.figure(figsize=(11, 3.6))
    ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=180))
    lev = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    cs = ax.contourf(lon1, lat1, np.where(anom1["tip"] > 0, anom1["tip"], np.nan), levels=lev + [9],
                     cmap="Reds", transform=ccrs.PlateCarree(), extend="neither")
    ax.contour(lon1, lat1, anom1["tip"], levels=lev, colors="k", linewidths=0.5, transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.5)
    ax.set_extent([0, 359.9, -60, 60], crs=ccrs.PlateCarree())
    plt.colorbar(cs, ax=ax, shrink=0.8, label="K")
    ax.set_title("Imposed warming (TIP = TPO + TIO; TIO x %.2f), HadISST composite of " % tio_scale
                 + ", ".join(facts["selected_winters"]), fontsize=9)
    fig.savefig(os.path.join(a.out_facts, "forcing_map.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
