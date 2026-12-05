"""cBottle Phase 3 ocean-only +4K probe — build oceanonly_mask_1deg.nc.

Conservative (area-weighted, first-order) regrid of the AIMIP-1 forcing
land_sea_mask (ERA5 0.25 deg land FRACTION, 1=land / 0=ocean) onto the
tosbcs 1 deg target grid, then threshold land_frac < 0.5 => ocean cell.

Source mask provenance (public):
  AIMIP Phase 1 Forcing Dataset, Zenodo concept DOI 10.5281/zenodo.16782372
  (extended record 17065758), file
  ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc, variable land_sea_mask.
  The single 2-D land_sea_mask variable was extracted by HTTP byte-range read
  (no 4.6 GB full download) into sst/aimip_land_sea_mask_0p25.nc.

Regrid method (both grids are regular rectilinear lat/lon, so the conservative
remap is SEPARABLE):
  * latitude weights use spherical area = differences of sin(lat) over the
    overlap of target and source latitude bands;
  * longitude weights use degree-length overlap with periodic (mod 360)
    wrapping;
  * each target cell value = area-weighted mean of the source land_frac over
    the source cells it overlaps (partition of unity: rows of both weight
    matrices sum to 1, so a constant field is preserved and total land AREA is
    conserved).
Source cell edges: point-registered ERA5 grid -> edges at midpoints between
nodes, poles clamped to +-90 (half-width polar cells). Target cell edges are
read from the base tosbcs lat_bnds/lon_bnds (exact, -90..90 / 0..360).

Threshold: land_frac < 0.5 => ocean (perturbed); land_frac >= 0.5 => land
(pinned). Sensitivity counts at 0.3 and 0.7 are recorded.

Fail-closed: source mask SHA pinned; base grid SHA pinned; conservation and
partition-of-unity asserted before writing; output written to a temp file and
os.replace'd only after full verification.
"""
from __future__ import annotations
import datetime, hashlib, json, os, sys
import numpy as np
import netCDF4

MASK_SRC = "$CBOTTLE_WORK/sst/aimip_land_sea_mask_0p25.nc"
MASK_SRC_SHA256 = (
    "8ff8a187970b94f567949705aa889d41f5a234c5d1a74e2ffd2ab3505379aba6")
BASE = "$CBOTTLE_WORK/cache/cbottle/amip_midmonth_sst.nc"
BASE_SHA256 = (
    "388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9")
OUT = "$CBOTTLE_WORK/sst/oceanonly_mask_1deg.nc"
REPORT = "$CBOTTLE_WORK/sst/make_oceanonly_mask_report.json"
OCEAN_THRESHOLD = 0.5          # land_frac < 0.5 => ocean
SENS_THRESHOLDS = (0.3, 0.5, 0.7)
ZENODO_CONCEPT_DOI = "10.5281/zenodo.16782372"
ZENODO_RECORD = "17065758"
SRC_FILE_NAME = "ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc"
CONS_TOL = 1e-9                # relative land-area conservation tolerance
POU_TOL = 1e-12               # partition-of-unity tolerance


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def edges_from_centers(c: np.ndarray) -> np.ndarray:
    """n+1 cell edges from monotonic centers (interior=midpoints, ends
    extrapolated by half a cell)."""
    c = np.asarray(c, float)
    e = np.empty(c.size + 1)
    e[1:-1] = 0.5 * (c[:-1] + c[1:])
    e[0] = c[0] - 0.5 * (c[1] - c[0])
    e[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
    return e


def lat_weight(t_edges: np.ndarray, s_edges: np.ndarray) -> np.ndarray:
    """[nt, ns] normalized latitude weights, spherical (sin) area overlap."""
    st = np.sin(np.deg2rad(t_edges))
    ss = np.sin(np.deg2rad(s_edges))
    tlo = np.minimum(st[:-1], st[1:])[:, None]
    thi = np.maximum(st[:-1], st[1:])[:, None]
    slo = np.minimum(ss[:-1], ss[1:])[None, :]
    shi = np.maximum(ss[:-1], ss[1:])[None, :]
    ov = np.clip(np.minimum(thi, shi) - np.maximum(tlo, slo), 0.0, None)
    rs = ov.sum(axis=1, keepdims=True)
    if not np.all(rs > 0):
        die("lat weight: a target band has zero source coverage")
    return ov / rs


def lon_weight(t_edges: np.ndarray, s_edges: np.ndarray) -> np.ndarray:
    """[nt, ns] normalized longitude weights, periodic degree overlap."""
    nt, ns = t_edges.size - 1, s_edges.size - 1
    W = np.zeros((nt, ns))
    tl = t_edges[:-1][:, None]
    tr = t_edges[1:][:, None]
    for shift in (-360.0, 0.0, 360.0):
        sl = (s_edges[:-1] + shift)[None, :]
        sr = (s_edges[1:] + shift)[None, :]
        W += np.clip(np.minimum(tr, sr) - np.maximum(tl, sl), 0.0, None)
    rs = W.sum(axis=1, keepdims=True)
    if not np.all(rs > 0):
        die("lon weight: a target cell has zero source coverage")
    return W / rs


def main() -> None:
    # --- pin inputs ---
    s = sha256(MASK_SRC)
    if s != MASK_SRC_SHA256:
        die(f"mask source sha256 {s} != pinned {MASK_SRC_SHA256}")
    s = sha256(BASE)
    if s != BASE_SHA256:
        die(f"base sha256 {s} != pinned {BASE_SHA256}")

    # --- source (0.25 deg ERA5, point-registered) ---
    src = netCDF4.Dataset(MASK_SRC)
    slat = np.asarray(src.variables["latitude"][:], float)
    slon = np.asarray(src.variables["longitude"][:], float)
    lsm = np.asarray(src.variables["land_sea_mask"][:], float)  # [721,1440]
    src.close()
    if lsm.min() < -1e-6 or lsm.max() > 1 + 1e-6:
        die(f"land_sea_mask out of [0,1]: {lsm.min()},{lsm.max()}")
    # order source ascending in lat for clean edge math
    if slat[0] > slat[-1]:
        order = np.argsort(slat)
        slat = slat[order]
        lsm = lsm[order, :]
    s_lat_e = np.clip(edges_from_centers(slat), -90.0, 90.0)
    s_lon_e = edges_from_centers(slon)

    # --- target (1 deg tosbcs grid; edges from base bounds, exact) ---
    base = netCDF4.Dataset(BASE)
    tlat = np.asarray(base.variables["lat"][:], float)
    tlon = np.asarray(base.variables["lon"][:], float)
    lat_bnds = np.asarray(base.variables["lat_bnds"][:], float)
    lon_bnds = np.asarray(base.variables["lon_bnds"][:], float)
    base.close()
    t_lat_e = np.concatenate([lat_bnds[:, 0], lat_bnds[-1, 1:2]])
    t_lon_e = np.concatenate([lon_bnds[:, 0], lon_bnds[-1, 1:2]])
    if not (np.isclose(t_lat_e[0], -90) and np.isclose(t_lat_e[-1], 90)):
        die(f"target lat edges not -90..90: {t_lat_e[0]},{t_lat_e[-1]}")
    if not (np.isclose(t_lon_e[0], 0) and np.isclose(t_lon_e[-1], 360)):
        die(f"target lon edges not 0..360: {t_lon_e[0]},{t_lon_e[-1]}")

    # --- separable conservative weights ---
    Wlat = lat_weight(t_lat_e, s_lat_e)   # [180,721]
    Wlon = lon_weight(t_lon_e, s_lon_e)   # [360,1440]
    pou_lat = float(np.abs(Wlat.sum(1) - 1).max())
    pou_lon = float(np.abs(Wlon.sum(1) - 1).max())
    if pou_lat > POU_TOL or pou_lon > POU_TOL:
        die(f"partition of unity violated: lat {pou_lat}, lon {pou_lon}")

    land_frac = Wlat @ lsm @ Wlon.T       # [180,360], area-weighted mean
    if land_frac.min() < -1e-9 or land_frac.max() > 1 + 1e-9:
        die(f"regridded land_frac out of [0,1]: "
            f"{land_frac.min()},{land_frac.max()}")
    land_frac = np.clip(land_frac, 0.0, 1.0)

    # --- conservation: total land AREA preserved ---
    def cell_area(lat_e, lon_e):
        dsin = np.abs(np.sin(np.deg2rad(lat_e[1:]))
                      - np.sin(np.deg2rad(lat_e[:-1])))
        dlon = np.abs(lon_e[1:] - lon_e[:-1])
        return np.outer(dsin, dlon)       # [nlat, nlon], units sr*deg
    a_src = cell_area(s_lat_e, s_lon_e)
    a_tgt = cell_area(t_lat_e, t_lon_e)
    land_area_src = float((lsm * a_src).sum())
    land_area_tgt = float((land_frac * a_tgt).sum())
    rel_err = abs(land_area_tgt - land_area_src) / land_area_src
    if rel_err > CONS_TOL:
        die(f"land-area conservation rel err {rel_err:.3e} > {CONS_TOL:g}")

    # --- threshold + sensitivity ---
    n_total = land_frac.size
    ocean_mask = land_frac < OCEAN_THRESHOLD    # True=ocean(perturb)
    n_ocean = int(ocean_mask.sum())
    n_land = int((~ocean_mask).sum())
    w = np.cos(np.deg2rad(tlat))[:, None] * np.ones((1, tlon.size))
    ocean_area_frac = float((ocean_mask * w).sum() / w.sum())
    sens = {}
    for thr in SENS_THRESHOLDS:
        om = land_frac < thr
        sens[f"{thr}"] = {
            "n_ocean": int(om.sum()),
            "n_land": int((~om).sum()),
            "ocean_pct": round(100.0 * om.mean(), 3),
            "ocean_area_pct": round(100.0 * float((om * w).sum() / w.sum()), 3),
        }

    # --- write output (temp -> verify -> replace) ---
    tmp = OUT + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    nc = netCDF4.Dataset(tmp, "w", format="NETCDF4")
    nc.createDimension("lat", tlat.size)
    nc.createDimension("lon", tlon.size)
    nc.createDimension("bnds", 2)
    vlat = nc.createVariable("lat", "f8", ("lat",))
    vlon = nc.createVariable("lon", "f8", ("lon",))
    vlb = nc.createVariable("lat_bnds", "f8", ("lat", "bnds"))
    vob = nc.createVariable("lon_bnds", "f8", ("lon", "bnds"))
    vlf = nc.createVariable("land_frac", "f8", ("lat", "lon"),
                            zlib=True, complevel=4)
    vom = nc.createVariable("ocean_mask", "i1", ("lat", "lon"),
                            zlib=True, complevel=4)
    vlat[:] = tlat
    vlon[:] = tlon
    vlb[:] = lat_bnds
    vob[:] = lon_bnds
    vlf[:] = land_frac
    vom[:] = ocean_mask.astype(np.int8)
    vlat.units = "degrees_north"
    vlon.units = "degrees_east"
    vlf.long_name = ("land fraction conservatively regridded from AIMIP-1 "
                     "ERA5 0.25deg land_sea_mask onto the tosbcs 1deg grid")
    vlf.valid_range = np.array([0.0, 1.0])
    vom.long_name = ("ocean cell mask: 1 where land_frac < threshold "
                     "(perturbed +4K), 0 where land (pinned)")
    vom.threshold_land_frac = np.float64(OCEAN_THRESHOLD)
    vom.convention = "1=ocean(perturb), 0=land(pin)"
    # provenance globals
    nc.title = "cBottle ocean-only +4K probe land/ocean mask (1 deg)"
    nc.mask_source = (f"AIMIP-1 forcing {SRC_FILE_NAME} var land_sea_mask "
                      f"(Zenodo concept {ZENODO_CONCEPT_DOI}, "
                      f"record {ZENODO_RECORD})")
    nc.mask_source_file = MASK_SRC
    nc.mask_source_sha256 = MASK_SRC_SHA256
    nc.base_grid_file = os.path.basename(BASE)
    nc.base_grid_sha256 = BASE_SHA256
    nc.regrid_method = ("first-order conservative (separable spherical "
                        "area-weighted mean); source point-registered ERA5 "
                        "0.25deg, poles clamped; target edges from tosbcs "
                        "lat_bnds/lon_bnds")
    nc.ocean_threshold_land_frac = np.float64(OCEAN_THRESHOLD)
    nc.ocean_convention = "ocean = land_frac < threshold"
    nc.n_ocean_cells = np.int64(n_ocean)
    nc.n_land_cells = np.int64(n_land)
    nc.land_area_conservation_rel_err = np.float64(rel_err)
    nc.partition_of_unity_max_dev = np.float64(max(pou_lat, pou_lon))
    nc.created_utc = utcnow()
    nc.generator_script = "$CBOTTLE_WORK/scripts/make_oceanonly_mask.py"
    nc.close()

    # --- verify temp then install ---
    chk = netCDF4.Dataset(tmp)
    om2 = np.asarray(chk.variables["ocean_mask"][:]).astype(bool)
    lf2 = np.asarray(chk.variables["land_frac"][:])
    chk.close()
    if not np.array_equal(om2, ocean_mask):
        die("written ocean_mask differs from computed")
    if not np.allclose(lf2, land_frac, atol=0, rtol=0):
        die("written land_frac differs from computed")
    os.replace(tmp, OUT)
    out_sha = sha256(OUT)

    report = {
        "created_utc": utcnow(),
        "mask_source": nc_title_source(),
        "mask_source_file": MASK_SRC,
        "mask_source_sha256": MASK_SRC_SHA256,
        "base_grid_file": BASE, "base_grid_sha256": BASE_SHA256,
        "output_file": OUT, "output_sha256": out_sha,
        "regrid_method": "first_order_conservative_separable",
        "target_grid": {"nlat": int(tlat.size), "nlon": int(tlon.size),
                        "n_total_cells": int(n_total)},
        "ocean_threshold_land_frac": OCEAN_THRESHOLD,
        "n_ocean_cells": n_ocean, "n_land_cells": n_land,
        "ocean_pct_unweighted": round(100.0 * n_ocean / n_total, 3),
        "ocean_pct_area_weighted": round(100.0 * ocean_area_frac, 3),
        "land_area_conservation": {
            "land_area_src_sr_deg": land_area_src,
            "land_area_tgt_sr_deg": land_area_tgt,
            "rel_err": rel_err, "tol": CONS_TOL, "PASS": rel_err <= CONS_TOL},
        "partition_of_unity": {"lat_max_dev": pou_lat, "lon_max_dev": pou_lon,
                               "tol": POU_TOL},
        "sensitivity_thresholds": sens,
        "global_land_frac_cos_weighted_target": round(
            float((land_frac * w).sum() / w.sum()), 6),
    }
    tmp_r = REPORT + ".tmp"
    with open(tmp_r, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    os.replace(tmp_r, REPORT)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"\nWROTE {OUT} sha256 {out_sha}")


def nc_title_source() -> str:
    return (f"AIMIP-1 forcing {SRC_FILE_NAME} var land_sea_mask "
            f"(Zenodo concept {ZENODO_CONCEPT_DOI}, record {ZENODO_RECORD})")


if __name__ == "__main__":
    main()
