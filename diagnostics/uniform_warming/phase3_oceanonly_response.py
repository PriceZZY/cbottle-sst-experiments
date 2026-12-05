#!/usr/bin/env python3
"""Phase 3 ocean-only +4K response — the mechanism-conviction experiment (v3).

Core question (task card): the whole-field +4K experiment perturbs EVERY grid
cell's SST-proxy by +4 K, including the land cells (where cBottle's ts is a
fill/proxy, not a real skin temperature). The "convention hypothesis" says the
land air-temperature warming in the whole-field run (~+2.1 K over land) is mostly
the model *parroting* the +4 K it was fed at those land SST-proxy cells, not
genuine sea->land heat transport.

The ocean-only run perturbs ONLY the ocean cells (mask = oceanonly_mask_1deg.nc),
leaving land SST-proxy cells at baseline. So:
  * ocean-only global tas response ~ 0.8-1 K  => convention hypothesis CONVICTED
    (most of the whole-field 2.1 K was land cells reading back their own +4 K)
  * ocean-only global tas response ~ 2 K      => hypothesis DEATH PENALTY
    (the warming is genuine transmission; not parroting)

Design (same as v1/v2): same-member self-difference on the 1 deg common grid.
  resp_oo   = oceanonly(m01,seed42) - baseline(m01,seed42)
  resp_full = p4K(m01,seed42)       - baseline(m01,seed42)
All climate fields regridded 0.25->1 deg via phase2lib.latlon_to_1deg (Phase 2
rule). tas is the headline field; a compact multi-field gmean table gives context.

Land/ocean decomposition uses the binary ocean_mask (1=ocean, 0=land) from
oceanonly_mask_1deg.nc (the SAME mask that defined the ocean-only perturbation
domain), rolled from 0..360 to the phase2lib -180..180 longitude convention.

Outputs (phase3_ourrun/response_p4K/):
  oceanonly_response_numbers.json     -- THE NUMBER + decomposition + boxes
  oceanonly_response_table.csv        -- multi-field oo vs full-field gmeans
  oceanonly_response_maps_tas.nc      -- tas resp maps (oo, full m01, archive, cmip6)
Figure (figs/phase3_response/):
  tas_response_quad.png               -- self full-field | ocean-only | archive | CMIP6
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
import xarray as xr

P2 = "$CBOTTLE_DATA/phase2"
sys.path.insert(0, os.path.join(P2, "scripts"))
import phase2lib as p2l  # noqa: E402

OUR_BASE = os.path.join(P2, "phase3_ourrun")                       # baseline clim
OUR_P4K = os.path.join(P2, "phase3_ourrun", "p4K")                 # whole-field p4K
OUR_OO = os.path.join(P2, "phase3_ourrun", "oceanonly_p4K")        # ocean-only p4K
OUTD = os.path.join(P2, "phase3_ourrun", "response_p4K")
FIGD = os.path.join(P2, "figs", "phase3_response")
MASK_NC = os.path.join(OUR_OO, "oceanonly_mask_1deg.nc")
V1_MAPS = os.path.join(OUTD, "response_maps_tas_pr.nc")   # v1: archive/cmip6 tas maps
os.makedirs(OUTD, exist_ok=True)
os.makedirs(FIGD, exist_ok=True)

MEM = "m01"
SEED = 42

# fields for the compact context table (tas is the headline)
TABLE_FIELDS = [
    ("tas", None), ("ts", None), ("prw", None), ("pr", None), ("psl", None),
    ("ta", 1000), ("ta", 500), ("zg", 500),
]

# reference numbers from the task card / v1 (for the comparison table)
REF = {
    "ourrun_fullfield_4seedmean": 2.129,   # tas +2.129 K (4-seed mean == seed42)
    "archive": 0.833,                       # NVIDIA archive tas response
    "cmip6_mmm": 4.499,                     # CMIP6 MMM tas response
    "seed_spread": 0.0008,
}

BOXES = {
    "Siberia_50-70N_60-140E": (50, 70, 60, 140),
    "Canada_50-70N_120-60W": (50, 70, -120, -60),
}


def our_clim_path(kind, base, lev):
    """kind in {base, p4K, oo}."""
    suff = base if lev is None else f"{base}_{lev}"
    if kind == "base":
        return os.path.join(OUR_BASE, f"ourrun_{MEM}_{suff}_clim.nc")
    if kind == "p4K":
        return os.path.join(OUR_P4K, f"ourrun_p4K_{MEM}_{suff}_clim.nc")
    if kind == "oo":
        return os.path.join(OUR_OO, f"ourrun_oceanonly_p4K_{MEM}_{suff}_clim.nc")
    raise ValueError(kind)


def load_1deg(kind, base, lev):
    with xr.open_dataset(our_clim_path(kind, base, lev)) as ds:
        da = ds[base].sortby("lat").load()
    da.name = base
    out, qa = p2l.latlon_to_1deg(da, var=base)
    return out, qa["method"]


def load_mask():
    """ocean_mask (1=ocean,0=land) on the phase2lib -180..180 1 deg grid."""
    with xr.open_dataset(MASK_NC) as ds:
        om = ds["ocean_mask"].load()
        lf = ds["land_frac"].load()
    # roll 0..360 -> -180..180 to match phase2lib LON_1DEG (-179.5..179.5)
    def to_pm180(da):
        lon = ((da["lon"] + 180) % 360) - 180
        da = da.assign_coords(lon=lon).sortby("lon").sortby("lat")
        return da
    om = to_pm180(om)
    lf = to_pm180(lf)
    # align to the response grid exactly (both are 1 deg centered grids)
    tgt = p2l.TARGET_GRID
    om = om.reindex(lat=tgt["lat"], lon=tgt["lon"], method="nearest")
    lf = lf.reindex(lat=tgt["lat"], lon=tgt["lon"], method="nearest")
    # coordinate sanity
    assert np.allclose(om["lat"].values, tgt["lat"].values)
    assert np.allclose(om["lon"].values, tgt["lon"].values)
    return om.astype("int8"), lf.astype("float64")


def masked_coslat_mean(da, mask_bool):
    w = np.cos(np.deg2rad(da["lat"].astype("float64")))
    return float(da.astype("float64").where(mask_bool).weighted(w).mean(("lat", "lon")))


def box_mean(da, la0, la1, lo0, lo1):
    return float(p2l.coslat_mean(da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))))


def _finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ---------------------------------------------------------------- pre-scan
errors = []
for base, lev in TABLE_FIELDS:
    for kind in ("base", "p4K", "oo"):
        f = our_clim_path(kind, base, lev)
        if not os.path.exists(f):
            errors.append("missing " + f)
if not os.path.exists(MASK_NC):
    errors.append("missing mask " + MASK_NC)
if not os.path.exists(V1_MAPS):
    errors.append("missing v1 maps " + V1_MAPS)
if errors:
    print("PRESCAN FAIL:")
    for e in errors:
        print("  ", e)
    sys.exit(2)
print(f"prescan OK: {len(TABLE_FIELDS)} fields x base/p4K/oo present; mask + v1 maps present",
      flush=True)

t0 = time.time()
mask_ocean_i8, land_frac = load_mask()
ocean = mask_ocean_i8 == 1
land = mask_ocean_i8 == 0
n_ocean = int(ocean.sum())
n_land = int(land.sum())
# cos-lat area fractions
_w = np.cos(np.deg2rad(mask_ocean_i8["lat"].astype("float64")))
_wb = _w.broadcast_like(mask_ocean_i8.astype("float64"))
area_ocean_frac = float(_wb.where(ocean).sum() / _wb.sum())
area_land_frac = float(_wb.where(land).sum() / _wb.sum())
print(f"mask: {n_ocean} ocean / {n_land} land cells; "
      f"cos-lat area ocean {area_ocean_frac:.4f} / land {area_land_frac:.4f}",
      flush=True)

# ---------------------------------------------------------------- per-field responses
rows = []
tas_maps = {}
for base, lev in TABLE_FIELDS:
    fkey = base if lev is None else f"{base}_{lev}"
    b1, meth = load_1deg("base", base, lev)
    p1, _ = load_1deg("p4K", base, lev)
    o1, _ = load_1deg("oo", base, lev)
    resp_full = p1 - b1
    resp_oo = o1 - b1

    g_full = float(p2l.coslat_mean(resp_full))
    g_oo = float(p2l.coslat_mean(resp_oo))
    full_land = masked_coslat_mean(resp_full, land)
    full_ocean = masked_coslat_mean(resp_full, ocean)
    oo_land = masked_coslat_mean(resp_oo, land)
    oo_ocean = masked_coslat_mean(resp_oo, ocean)
    parrot = full_land - oo_land           # parroting contribution to land response
    parrot_frac = (parrot / full_land) if full_land != 0 else float("nan")

    with xr.open_dataset(our_clim_path("base", base, lev)) as _d:
        units = (_d[base].attrs.get("units") or "").split(" (")[0].strip()

    rows.append({
        "field": fkey, "base_var": base,
        "lev_hPa": lev if lev is not None else "", "units": units,
        "regrid_method": meth,
        "full_gmean": g_full, "oo_gmean": g_oo,
        "oo_over_full": (g_oo / g_full) if g_full != 0 else float("nan"),
        "full_land": full_land, "full_ocean": full_ocean,
        "oo_land": oo_land, "oo_ocean": oo_ocean,
        "parrot_land_contrib": parrot,
        "parrot_land_frac": parrot_frac,
    })
    if base == "tas" and lev is None:
        tas_maps["oo"] = resp_oo.copy()
        tas_maps["full_m01"] = resp_full.copy()
    print(f"[{time.time()-t0:6.1f}s] {fkey:9s} full={g_full:+.4f} oo={g_oo:+.4f} "
          f"| full_land={full_land:+.3f} oo_land={oo_land:+.3f} "
          f"parrot={parrot:+.3f} ({parrot_frac*100:.0f}%)", flush=True)

# ---------------------------------------------------------------- tas boxes
tas_row = next(r for r in rows if r["field"] == "tas")
resp_oo_tas = tas_maps["oo"]
resp_full_tas = tas_maps["full_m01"]
box_vals = {}
for name, bx in BOXES.items():
    box_vals[name] = {
        "box_lat_lon": bx,
        "oo": box_mean(resp_oo_tas, *bx),
        "full_m01": box_mean(resp_full_tas, *bx),
    }
neg_frac_oo = float(np.mean(np.asarray(resp_oo_tas.values) < 0))

# ---------------------------------------------------------------- archive + cmip6 tas maps
with xr.open_dataset(V1_MAPS) as ds:
    tas_archive = ds["tas_resp_off_p4"].load()
    tas_cmip6 = ds["tas_resp_cmip6"].load()
    tas_full_mean = ds["tas_resp_our_mean"].load()   # 4-seed mean (reference)
g_archive = float(p2l.coslat_mean(tas_archive))
g_cmip6 = float(p2l.coslat_mean(tas_cmip6))
g_full_mean = float(p2l.coslat_mean(tas_full_mean))
archive_land = masked_coslat_mean(tas_archive, land)
archive_ocean = masked_coslat_mean(tas_archive, ocean)
cmip6_land = masked_coslat_mean(tas_cmip6, land)
cmip6_ocean = masked_coslat_mean(tas_cmip6, ocean)
archive_box = {name: box_mean(tas_archive, *bx) for name, bx in BOXES.items()}
cmip6_box = {name: box_mean(tas_cmip6, *bx) for name, bx in BOXES.items()}

# ---------------------------------------------------------------- numbers.json
THE_NUMBER = tas_row["oo_gmean"]
numbers = {
    "status": "PRELIMINARY (pending Codex falsification audit)",
    "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    "script": os.path.abspath(__file__),
    "design": ("ocean-only response = oceanonly(m01,seed42) - baseline(m01,seed42); "
               "same-seed self-difference on the phase2lib 1 deg common grid; "
               "land/ocean split by the binary ocean_mask that defined the "
               "ocean-only perturbation domain"),
    "THE_NUMBER_tas_oo_global_mean_K": THE_NUMBER,
    "reference_gmeans_K": {
        "ourrun_fullfield_m01": tas_row["full_gmean"],
        "ourrun_fullfield_4seedmean": g_full_mean,
        "ocean_only_m01": THE_NUMBER,
        "archive_p4": g_archive,
        "cmip6_mmm": g_cmip6,
        "seed_spread_ref": REF["seed_spread"],
    },
    "land_ocean_decomposition_tas_K": {
        "fullfield_land_mean": tas_row["full_land"],
        "fullfield_ocean_mean": tas_row["full_ocean"],
        "oceanonly_land_mean": tas_row["oo_land"],
        "oceanonly_ocean_mean": tas_row["oo_ocean"],
        "parrot_land_contribution": tas_row["parrot_land_contrib"],
        "parrot_land_fraction": tas_row["parrot_land_frac"],
        "note": ("parrot_land_contribution = fullfield_land_mean - oceanonly_land_mean; "
                 "the part of the whole-field land warming that vanishes when land "
                 "SST-proxy cells are NOT perturbed (= readback / parroting)"),
    },
    "tas_boxes_K": {
        name: {"box_lat_lon": box_vals[name]["box_lat_lon"],
               "ocean_only": box_vals[name]["oo"],
               "fullfield_m01": box_vals[name]["full_m01"],
               "archive_p4": archive_box[name],
               "cmip6_mmm": cmip6_box[name]}
        for name in BOXES
    },
    "tas_archive_cmip6_land_ocean_K": {
        "archive_land": archive_land, "archive_ocean": archive_ocean,
        "cmip6_land": cmip6_land, "cmip6_ocean": cmip6_ocean,
    },
    "tas_oo_negative_area_fraction": neg_frac_oo,
    "mask": {
        "n_ocean_cells": n_ocean, "n_land_cells": n_land,
        "coslat_area_ocean_frac": area_ocean_frac,
        "coslat_area_land_frac": area_land_frac,
        "source": MASK_NC,
    },
    "regrid": "phase2lib.latlon_to_1deg (Phase 2 rule: conservative pr/rad, bilinear otherwise)",
}
with open(os.path.join(OUTD, "oceanonly_response_numbers.json"), "w") as fh:
    json.dump({k: _finite(v) if isinstance(v, float) else v
               for k, v in numbers.items()}, fh, indent=2)
print("wrote oceanonly_response_numbers.json", flush=True)

# ---------------------------------------------------------------- table csv
csv_path = os.path.join(OUTD, "oceanonly_response_table.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({k: _finite(v) for k, v in r.items()})
print("wrote", csv_path, flush=True)

# ---------------------------------------------------------------- maps nc
ds_out = xr.Dataset({
    "tas_resp_oceanonly_m01": resp_oo_tas,
    "tas_resp_fullfield_m01": resp_full_tas,
    "tas_resp_fullfield_4seedmean": tas_full_mean,
    "tas_resp_archive_p4": tas_archive,
    "tas_resp_cmip6_mmm": tas_cmip6,
    "ocean_mask": mask_ocean_i8,
})
ds_out.attrs["title"] = "Phase 3 ocean-only +4K tas response maps (1 deg), PRELIMINARY"
ds_out.attrs["note"] = ("oceanonly = oo(m01)-base(m01); fullfield = p4K(m01)-base(m01); "
                        "archive/cmip6 carried from v1 response_maps_tas_pr.nc; "
                        "ocean_mask 1=ocean 0=land")
ds_out.to_netcdf(os.path.join(OUTD, "oceanonly_response_maps_tas.nc"))
print("wrote oceanonly_response_maps_tas.nc", flush=True)

# ---------------------------------------------------------------- quad figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402

PC = ccrs.PlateCarree()
panels = [
    (resp_full_tas, f"self-produced whole-field (m01, seed42)\nglobal {tas_row['full_gmean']:+.2f} K  "
                    f"(land {tas_row['full_land']:+.2f} / ocean {tas_row['full_ocean']:+.2f})"),
    (resp_oo_tas, f"OCEAN-ONLY (m01, seed42)\nglobal {THE_NUMBER:+.2f} K  "
                  f"(land {tas_row['oo_land']:+.2f} / ocean {tas_row['oo_ocean']:+.2f})"),
    (tas_archive, f"NVIDIA archive (aimip-p4k p4)\nglobal {g_archive:+.2f} K"),
    (tas_cmip6, f"CMIP6 MMM (amip-p4K)\nglobal {g_cmip6:+.2f} K"),
]
# shared 0-centered symmetric colorbar across all four panels
allv = np.concatenate([np.asarray(p[0].values, "float64").ravel() for p in panels])
allv = allv[np.isfinite(allv)]
lo, hi = np.percentile(allv, [1, 99])
M = float(np.ceil(max(abs(lo), abs(hi))))
vmin, vmax = -M, M


def add_boxes(ax):
    for (la0, la1, lo0, lo1) in BOXES.values():
        ax.add_patch(mpatches.Rectangle(
            (lo0, la0), lo1 - lo0, la1 - la0, transform=PC,
            fill=False, edgecolor="k", linewidth=1.1, linestyle="--"))


fig, axes = plt.subplots(2, 2, figsize=(15, 8.6),
                         subplot_kw={"projection": ccrs.Robinson()})
for ax, (da, label) in zip(axes.ravel(), panels):
    im = ax.pcolormesh(da.lon, da.lat, da.values, transform=PC,
                       cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="auto")
    ax.coastlines(linewidth=0.5)
    ax.set_global()
    ax.set_title(label, fontsize=10)
    add_boxes(ax)
r1 = box_vals["Siberia_50-70N_60-140E"]
r2 = box_vals["Canada_50-70N_120-60W"]
fig.suptitle(
    "tas response to +4 K SST: conditioning-intervention quad | "
    "1979-2014 climatology, 1 deg common grid, shared 0-centered scale\n"
    f"dashed boxes Siberia/Canada (50-70N) | ocean-only box means "
    f"Siberia {r1['oo']:+.2f} K / Canada {r2['oo']:+.2f} K  "
    f"(archive {archive_box['Siberia_50-70N_60-140E']:+.2f} / "
    f"{archive_box['Canada_50-70N_120-60W']:+.2f})",
    fontsize=11)
cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.045,
                  pad=0.05, extend="both", shrink=0.5)
cb.set_label("tas response [K]")
quad_path = os.path.join(FIGD, "tas_response_quad.png")
fig.savefig(quad_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote", quad_path, flush=True)

print(f"\nTHE NUMBER (ocean-only tas global mean): {THE_NUMBER:+.4f} K", flush=True)
print(f"land/ocean tas: fullfield_land={tas_row['full_land']:+.4f} "
      f"oceanonly_land={tas_row['oo_land']:+.4f} oceanonly_ocean={tas_row['oo_ocean']:+.4f}",
      flush=True)
print(f"parrot land contribution {tas_row['parrot_land_contrib']:+.4f} K "
      f"({tas_row['parrot_land_frac']*100:.1f}% of full-field land response)", flush=True)
print(f"boxes ocean-only: Siberia {r1['oo']:+.4f} K  Canada {r2['oo']:+.4f} K", flush=True)
print("DONE in %.1fs" % (time.time() - t0), flush=True)
