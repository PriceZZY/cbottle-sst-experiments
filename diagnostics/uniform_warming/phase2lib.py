#!/usr/bin/env python
"""phase2lib -- shared pipeline library for cBottle Phase 2 production runs.

All production scripts (18 variables x {A, B, p4K}) import this module instead
of re-implementing the pilot logic. It consolidates the frozen spec and the
seven pilot-era fixes:

  1. climatology()      -- 1979-01..2014-12 slice asserted to 432 months,
                           days_in_month (calendar-aware) weighted means,
                           annual + optional DJF/MAM/JJA/SON (DJF cross-year,
                           incomplete head/tail seasons dropped).
  2. healpix_to_1deg()  -- HEALPix RING nside=64 spherical bilinear -> 1x1 deg
                           grid centers, with QA (native equal-area mean vs
                           1deg cos-lat mean).
  3. latlon_to_1deg()   -- xarray-regrid conservative (pr/rlut/rsds/rsut) or
                           linear (all other vars); after regridding, all-NaN
                           polar latitude rows are detected and filled with the
                           nearest valid latitude row; filled cell count and
                           rows are returned in the QA dict.
  4. invariant_check()  -- negative-value audit for non-negative variables
                           (pr, clivi, prw, hus, huss). cBottle-side negatives
                           are source-inherited: counted + deepest value
                           recorded, never clipped, never an error. CMIP6-side
                           negatives are a FAIL.
  5. qa_gate()          -- tolerance gates PASS on `diff <= tol` (inclusive
                           boundary; fixes the pilot's reversed `>=`-fails
                           boundary bug). Also fails on any interior NaN.
  6. save_clim()        -- writes BOTH native and 1deg files; the 1deg file's
                           global attrs carry `native_gmean_<field>` so the
                           audit chain from 1deg products back to native means
                           is closed (fixes the pilot audit-chain gap).
  7. render_pair()      -- two-panel comparison figure implementing the frozen
                           figure rules (shared vmin/vmax/colorbar within a
                           figure; cross-version shared range is computed by
                           the caller via shared_range() over the union of all
                           versions and passed in; magenta set_under for
                           non-negative vars with vmin=0; negative cell counts
                           in the figure footnote; caller-supplied title must
                           contain variable/units/period/experiment/members).

Documented deviations (frozen)
------------------------------
* HEALPix -> lat/lon regridding uses healpy.get_interp_val spherical BILINEAR
  interpolation (RING ordering, nside=64) instead of a conservative
  (area-weighted) scheme. Reason: no maintained conservative HEALPix->lat/lon
  remapping tool is available in this environment, and the HEALPix grid is
  equal-area, so bilinear interpolation preserves global means to well within
  the QA tolerances (pilot-verified: tas |d| << 0.1 K, pr rel diff << 3%).
  Every 1deg product records this in its `regrid_method` global attribute.
  Consequence: bilinear is a convex combination, so it cannot create new
  negative values, but it does carry through small source-inherited negatives
  in non-negative variables (e.g. cBottle pr); these are counted by
  invariant_check() and displayed magenta by render_pair(), never clipped.
* shared_range() reads the spec's "round the 2-98 percentile" as: round
  outward to integers when the display-unit range is O(1) or larger (pr in
  mm/day, tas in K, ...); for small-magnitude fields (e.g. huss in kg/kg)
  integer rounding would collapse the range, so it rounds outward at 2
  significant figures instead.

Frozen spec constants live at module top (period, grids, variable classes,
QA tolerances). Display rules: pr is converted to mm/day by the caller
(scale 86400, exactly once -- use display_transform()); winds use RdBu_r
centered on 0; other variables use a perceptually uniform colormap.
"""
import json
import os

import numpy as np
import xarray as xr

BASE = "$CBOTTLE_DATA/phase2"
os.environ.setdefault("CARTOPY_DATA_DIR", BASE + "/.cartopy")
os.environ.setdefault("MPLCONFIGDIR", BASE + "/.mplconfig")

import healpy as hp            # noqa: E402
import xarray_regrid           # noqa: F401,E402  (registers .regrid accessor)

# ----------------------------------------------------------------------------
# Frozen spec constants
# ----------------------------------------------------------------------------
CLIM_START = "1979-01"
CLIM_END = "2014-12"
EXPECTED_MONTHS = 432
CLIM_PERIOD_STR = "1979-01..2014-12, days_in_month weighted"

NSIDE = 64
NPIX = hp.nside2npix(NSIDE)            # 49152

LAT_1DEG = np.arange(-89.5, 90.0, 1.0)     # 180 centers
LON_1DEG = np.arange(-179.5, 180.0, 1.0)   # 360 centers
LON2D, LAT2D = np.meshgrid(LON_1DEG, LAT_1DEG)
TARGET_GRID = xr.Dataset(coords={"lat": LAT_1DEG, "lon": LON_1DEG})

SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5),
                 "JJA": (6, 7, 8), "SON": (9, 10, 11)}

# regrid method classes (CMIP6 lat/lon side)
CONSERVATIVE_VARS = {"pr", "rlut", "rsds", "rsut"}
# non-negative (invariant-checked) variables
NONNEG_VARS = {"pr", "clivi", "prw", "hus", "huss"}
# winds: diverging colormap centered on 0
WIND_VARS = {"uas", "vas", "ua", "va"}
# absolute-tolerance (Kelvin) QA class; everything else gates on relative diff
K_ABS_VARS = {"tas", "ts", "ta"}
QA_TOL_ABS_K = 0.1     # |d| <= 0.1 K passes
QA_TOL_REL = 0.03      # rel diff <= 3% passes

HEALPIX_REGRID_METHOD = (
    "healpy.get_interp_val spherical bilinear from HEALPix nside=64 RING "
    "to 1x1 deg grid centers (lon -179.5..179.5, lat -89.5..89.5); "
    "documented deviation: bilinear instead of conservative (no conservative "
    "HEALPix tool available; equal-area source keeps global means within QA "
    "tolerance)"
)


def base_var(name):
    """'pr_DJF' -> 'pr'."""
    return name.split("_")[0]


# ----------------------------------------------------------------------------
# 1. climatology
# ----------------------------------------------------------------------------
def _month_weighted_mean(da):
    """days_in_month-weighted time mean, computed in float64 (pilot-identical)."""
    da64 = da.astype("float64")
    w = da.time.dt.days_in_month.astype("float64")
    return (da64 * w).sum("time") / w.sum("time")


def climatology(ds, var, seasons=False, period=(CLIM_START, CLIM_END),
                expected_months=EXPECTED_MONTHS):
    """Compute weighted climatologies for `ds[var]`.

    - Slices `period` (inclusive), asserts `expected_months` months (432).
    - Annual mean always; if `seasons`, adds DJF/MAM/JJA/SON. DJF spans years
      (Dec(y-1)+Jan(y)+Feb(y)); the incomplete head (Jan/Feb of first year)
      and tail (Dec of last year) months are dropped.
    - Weights are each dataset's own calendar days_in_month.
    - Works for 1D-pixel (HEALPix), lat/lon, and pressure-level variables
      (extra dims are carried through).

    Returns dict {var: DataArray, [f"{var}_DJF": ..., ...]}.
    """
    da = ds[var].sel(time=slice(period[0], period[1]))
    n = da.sizes["time"]
    assert n == expected_months, (
        f"{var}: expected {expected_months} months in {period[0]}..{period[1]}, got {n}")

    fields = {var: _month_weighted_mean(da)}
    if seasons:
        month = da.time.dt.month
        year = da.time.dt.year
        y0, y1 = int(year.min()), int(year.max())
        for sname, months in SEASON_MONTHS.items():
            mask = month.isin(list(months))
            if sname == "DJF":
                head = (year == y0) & month.isin([1, 2])
                tail = (year == y1) & (month == 12)
                mask = mask & ~head & ~tail
            sel = da.where(mask, drop=True)
            fields[f"{var}_{sname}"] = _month_weighted_mean(sel)
    return fields


# ----------------------------------------------------------------------------
# global-mean helpers
# ----------------------------------------------------------------------------
def coslat_mean(da):
    """cos(lat)-weighted mean over (lat, lon). Scalar -> float; extra dims kept."""
    w = np.cos(np.deg2rad(da["lat"].astype("float64")))
    r = da.astype("float64").weighted(w).mean(("lat", "lon"))
    return float(r) if r.ndim == 0 else r


def healpix_mean(da, pix_dim=None):
    """Equal-area (plain) mean over the HEALPix pixel dim. Scalar -> float."""
    if pix_dim is None:
        pix_dim = _find_pix_dim(da)
    r = da.astype("float64").mean(pix_dim)
    return float(r) if r.ndim == 0 else r


def _find_pix_dim(da):
    for d in da.dims:
        if da.sizes[d] == NPIX:
            return d
    raise ValueError(f"no dim of size {NPIX} (HEALPix nside={NSIDE}) in dims {da.dims}")


def _scalar_or_list(x):
    """float for scalars; list of floats for per-level results (JSON-safe)."""
    if isinstance(x, float):
        return x
    arr = np.asarray(getattr(x, "values", x), dtype="float64")
    return float(arr) if arr.ndim == 0 else [float(v) for v in arr.ravel()]


def make_1deg_da(arr2d, name, attrs=None):
    """Wrap a (180, 360) array (or (..., 180, 360)) as a 1deg DataArray."""
    arr = np.asarray(arr2d, dtype="float64")
    lead = arr.shape[:-2]
    dims = tuple(f"dim_{i}" for i in range(len(lead))) + ("lat", "lon")
    da = xr.DataArray(
        arr, dims=dims,
        coords={
            "lat": ("lat", LAT_1DEG,
                    {"units": "degrees_north", "standard_name": "latitude"}),
            "lon": ("lon", LON_1DEG,
                    {"units": "degrees_east", "standard_name": "longitude"}),
        },
        name=name, attrs=dict(attrs or {}))
    da.attrs.pop("grid_mapping", None)   # no crs variable in 1deg files
    return da


# ----------------------------------------------------------------------------
# 2. HEALPix -> 1deg
# ----------------------------------------------------------------------------
def healpix_to_1deg(da, name=None, attrs=None):
    """Spherical bilinear interpolation, RING nside=64 -> 1deg grid centers.

    `da`: DataArray (or 1D array) whose pixel dim has size NPIX; extra leading
    dims (e.g. plev) are looped over. Returns (da_1deg, qa) where qa holds the
    native equal-area mean vs the 1deg cos-lat mean (per level if multi-dim).
    """
    if not isinstance(da, xr.DataArray):
        da = xr.DataArray(np.asarray(da), dims=("pix",))
    pix_dim = _find_pix_dim(da)
    da_t = da.transpose(*[d for d in da.dims if d != pix_dim], pix_dim)
    arr = np.asarray(da_t.values, dtype="float64")
    lead_shape = arr.shape[:-1]
    flat = arr.reshape(-1, NPIX)
    out = np.empty((flat.shape[0], LAT_1DEG.size, LON_1DEG.size), dtype="float64")
    for k in range(flat.shape[0]):
        m = np.ascontiguousarray(flat[k])
        vals = hp.get_interp_val(m, LON2D.ravel() % 360.0, LAT2D.ravel(),
                                 nest=False, lonlat=True)
        out[k] = vals.reshape(LAT_1DEG.size, LON_1DEG.size)
    out = out.reshape(lead_shape + (LAT_1DEG.size, LON_1DEG.size))

    out_da = make_1deg_da(out, name or da.name, attrs if attrs is not None else da.attrs)
    # re-attach leading coords (e.g. plev)
    lead_dims = [d for d in da_t.dims if d != pix_dim]
    rename = dict(zip([f"dim_{i}" for i in range(len(lead_dims))], lead_dims))
    out_da = out_da.rename(rename)
    for d in lead_dims:
        if d in da.coords:
            out_da = out_da.assign_coords({d: da[d]})

    native_gmean = _scalar_or_list(healpix_mean(da, pix_dim))
    deg_gmean = _scalar_or_list(coslat_mean(out_da))
    qa = _regrid_qa(native_gmean, deg_gmean, method="healpix_bilinear",
                    n_polar_filled=0, filled_lat_rows=[],
                    n_interior_nan=int(np.isnan(out).sum()))
    return out_da, qa


# ----------------------------------------------------------------------------
# 3. lat/lon -> 1deg (CMIP6 side)
# ----------------------------------------------------------------------------
def _to_180(da):
    return da.assign_coords(lon=(((da.lon + 180.0) % 360.0) - 180.0)).sortby("lon")


def _pad_lon(da):
    left = da.isel(lon=-1).assign_coords(lon=float(da.lon[-1]) - 360.0)
    right = da.isel(lon=0).assign_coords(lon=float(da.lon[0]) + 360.0)
    return xr.concat([left, da, right], dim="lon")


def _fill_polar_nan(da):
    """Fill all-NaN latitude rows at the poles with the nearest valid lat row.

    Returns (filled_da, n_filled_cells, filled_lat_values, n_interior_nan).
    Only contiguous all-NaN rows at the south/north edges are filled; any NaN
    remaining afterwards is interior and reported (a QA FAIL downstream).
    """
    arr = np.asarray(da.values, dtype="float64").copy()
    lat_ax = da.dims.index("lat")
    a = np.moveaxis(arr, lat_ax, 0)
    nlat = a.shape[0]
    row_all_nan = np.array([np.isnan(a[i]).all() for i in range(nlat)])
    valid = np.where(~row_all_nan)[0]
    if valid.size == 0:
        return da, 0, [], int(np.isnan(arr).sum())
    lo, hi = int(valid[0]), int(valid[-1])
    n_filled = 0
    filled_lats = []
    lat_vals = np.asarray(da["lat"].values, dtype="float64")
    for i in range(0, lo):
        n_filled += int(np.isnan(a[i]).sum())
        a[i] = a[lo]
        filled_lats.append(float(lat_vals[i]))
    for i in range(hi + 1, nlat):
        n_filled += int(np.isnan(a[i]).sum())
        a[i] = a[hi]
        filled_lats.append(float(lat_vals[i]))
    arr = np.moveaxis(a, 0, lat_ax)
    n_interior = int(np.isnan(arr).sum())
    out = da.copy(data=arr)
    return out, n_filled, filled_lats, n_interior


def latlon_to_1deg(da, var=None, method=None):
    """Regrid a lat/lon DataArray to the 1deg target grid.

    method: auto-selected from `var` -- 'conservative' for pr/rlut/rsds/rsut
    (flux conservation), 'linear' (bilinear) for state variables. Longitudes
    are normalized to -180..180 and wrap-padded before regridding. All-NaN
    polar rows produced by the regrid (target rows outside the source lat
    coverage) are filled with the nearest valid latitude row; the fill count
    and rows go into the QA dict. Requires coords named 'lat'/'lon' (rename
    latitude/longitude upstream). Extra dims (plev) are carried through.

    Returns (da_1deg, qa).
    """
    var = var or da.name
    if method is None:
        method = "conservative" if base_var(var) in CONSERVATIVE_VARS else "linear"
    native_gmean = _scalar_or_list(coslat_mean(da))

    d = _pad_lon(_to_180(da))
    if method == "linear":
        out = d.regrid.linear(TARGET_GRID)
    else:
        out = d.regrid.conservative(TARGET_GRID, latitude_coord="lat")
    out, n_filled, filled_lats, n_interior = _fill_polar_nan(out)
    out.attrs = dict(da.attrs)
    out.attrs.pop("grid_mapping", None)

    deg_gmean = _scalar_or_list(coslat_mean(out))
    qa = _regrid_qa(native_gmean, deg_gmean,
                    method=f"xarray-regrid {method} (wrap-padded, lon -180..180)",
                    n_polar_filled=n_filled, filled_lat_rows=filled_lats,
                    n_interior_nan=n_interior)
    return out, qa


def _regrid_qa(native_gmean, deg_gmean, method, n_polar_filled,
               filled_lat_rows, n_interior_nan):
    ng = np.asarray(native_gmean, dtype="float64")
    dg = np.asarray(deg_gmean, dtype="float64")
    abs_diff = np.abs(dg - ng)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_diff = np.where(np.abs(ng) > 0, abs_diff / np.abs(ng), np.inf)
    return {
        "native_gmean": native_gmean,
        "deg_gmean": deg_gmean,
        "abs_diff": _scalar_or_list(abs_diff if abs_diff.ndim else float(abs_diff)),
        "rel_diff": _scalar_or_list(rel_diff if rel_diff.ndim else float(rel_diff)),
        "method": method,
        "n_polar_filled": n_polar_filled,
        "filled_lat_rows": filled_lat_rows,
        "n_interior_nan": n_interior_nan,
    }


# ----------------------------------------------------------------------------
# 4. invariant check (non-negative variables)
# ----------------------------------------------------------------------------
# CMIP6-side spectral/mask-edge tolerance (packaging fix round 2026-07-22):
# values >= SPECTRAL_NEG_TOL that sit ADJACENT to a masked (NaN) cell of the
# same field are float noise from the mask-aware regrid ratio around
# spectral-transform source values, not a data defect.
SPECTRAL_NEG_TOL = -1e-13


def _nan_adjacent_mask(a):
    """Boolean mask: cells with >= 1 NaN in their 8-neighborhood over the
    last two dims (lat, lon). Longitude wraps around; latitude edges are
    clamped (no wrap over the poles). Leading dims are carried through."""
    nan = np.isnan(a)
    adj = np.zeros(nan.shape, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            sh = np.roll(nan, -dj, axis=-1)      # sh[..., j] = nan[..., j+dj]
            if di == 0:
                out = sh
            else:
                out = np.zeros(nan.shape, dtype=bool)
                if di == 1:
                    out[..., :-1, :] = sh[..., 1:, :]   # out[i] = sh[i+1]
                else:
                    out[..., 1:, :] = sh[..., :-1, :]   # out[i] = sh[i-1]
            adj |= out
    return adj


def invariant_check(da, var, side):
    """Negative-value audit for non-negative variables (pr/clivi/prw/hus/huss).

    side='cbottle': source-inherited negatives are counted (n_neg) with the
    deepest (most negative) value recorded; never clipped, never an error.
    side='cmip6' : negative values => status FAIL, EXCEPT the frozen-spec
    relaxation (packaging fix round 2026-07-22): a negative is TOLERATED when
    BOTH (a) value >= SPECTRAL_NEG_TOL (-1e-13) and (b) the cell is adjacent
    (8-neighborhood, lon wrap) to a masked (NaN) cell of the same field --
    i.e. mask-edge float noise in the mask-aware plev products; fields with
    no NaN cells get no tolerance. Tolerated negatives are still counted
    (n_neg / n_neg_tolerated / deepest) and never clipped; only hard
    negatives (n_neg_hard > 0) set status FAIL.
    Variables outside NONNEG_VARS return applies=False.
    """
    assert side in ("cbottle", "cmip6"), side
    if base_var(var) not in NONNEG_VARS:
        return {"applies": False, "var": var, "side": side, "status": "OK"}
    a = np.asarray(getattr(da, "values", da), dtype="float64")
    neg = a < 0  # NaN compares False
    n_neg = int(neg.sum())
    deepest = float(a[neg].min()) if n_neg else None
    rec = {"applies": True, "var": var, "side": side,
           "n_neg": n_neg, "deepest": deepest}
    if side == "cbottle" or n_neg == 0:
        rec["status"] = "OK"
        return rec
    # cmip6 side with negatives present: spectral/mask-edge tolerance
    if a.ndim >= 2 and np.isnan(a).any():
        tolerated = neg & (a >= SPECTRAL_NEG_TOL) & _nan_adjacent_mask(a)
    else:
        tolerated = np.zeros(neg.shape, dtype=bool)
    n_tol = int(tolerated.sum())
    n_hard = n_neg - n_tol
    rec.update(n_neg_tolerated=n_tol, n_neg_hard=n_hard,
               spectral_neg_tol=SPECTRAL_NEG_TOL,
               status="FAIL" if n_hard > 0 else "OK")
    if n_tol:
        rec["tolerance_note"] = (
            "negatives >= %g adjacent to masked (NaN) cells tolerated as "
            "mask-edge/spectral float noise (counted, never clipped)"
            % SPECTRAL_NEG_TOL)
    return rec


# ----------------------------------------------------------------------------
# 5. QA gate (inclusive tolerance boundary)
# ----------------------------------------------------------------------------
def qa_gate(qa, var, kind=None, tol=None):
    """Gate a regrid QA entry. PASS iff diff <= tol (inclusive boundary --
    fixes the pilot bug where `>=` flagged the boundary as a failure) AND no
    interior NaN remains after polar fill.

    kind: 'abs' (Kelvin-class: tas/ts/ta, tol 0.1 K) or 'rel' (everything
    else, tol 3%); auto-selected from `var` unless overridden. For per-level
    QA entries (lists), every level must pass.
    """
    if kind is None:
        kind = "abs" if base_var(var) in K_ABS_VARS else "rel"
    if tol is None:
        tol = QA_TOL_ABS_K if kind == "abs" else QA_TOL_REL
    diff = qa["abs_diff"] if kind == "abs" else qa["rel_diff"]
    diffs = np.atleast_1d(np.asarray(diff, dtype="float64"))
    passed = bool(np.all(diffs <= tol))          # <= : boundary passes
    if qa.get("n_interior_nan", 0) > 0:
        passed = False
    return {"pass": passed, "var": var, "kind": kind, "tol": tol,
            "max_diff": float(np.max(diffs)),
            "n_interior_nan": int(qa.get("n_interior_nan", 0))}


# ----------------------------------------------------------------------------
# 6. save (native + 1deg, audit chain closed)
# ----------------------------------------------------------------------------
def save_clim(native_fields, onedeg_fields, native_path, onedeg_path,
              src_ds=None, regrid_method=None, history="phase2lib",
              climatology_period=CLIM_PERIOD_STR):
    """Save native and 1deg climatology datasets.

    - `native_fields` / `onedeg_fields`: dict name -> DataArray.
    - `src_ds` (optional): source dataset; its global attrs are copied and,
      for cBottle, its crs variable and latitude/longitude/height coords are
      carried into the native file.
    - The 1deg file's GLOBAL attrs get `native_gmean_<field>` (float, or JSON
      list for per-level fields): the native-grid global mean (equal-area for
      HEALPix, cos-lat weighted for lat/lon), closing the audit chain from
      1deg products back to native means.

    Returns {field: native_gmean}.
    """
    # ---- native ----
    native = xr.Dataset({k: v for k, v in native_fields.items()})
    if src_ds is not None:
        native.attrs = dict(src_ds.attrs)
        if "crs" in src_ds:
            native["crs"] = src_ds["crs"]
        for c in ("latitude", "longitude", "height"):
            if c in src_ds.coords:
                native = native.assign_coords({c: src_ds[c]})
    native.attrs["climatology_period"] = climatology_period
    native.attrs["history"] = history
    native.to_netcdf(native_path)

    # ---- native global means (audit chain) ----
    gmeans = {}
    for name, fda in native_fields.items():
        try:
            _find_pix_dim(fda)
            gmeans[name] = _scalar_or_list(healpix_mean(fda))
        except ValueError:
            gmeans[name] = _scalar_or_list(coslat_mean(fda))

    # ---- 1deg ----
    onedeg = xr.Dataset({k: v for k, v in onedeg_fields.items()})
    if src_ds is not None:
        onedeg.attrs = dict(src_ds.attrs)
    onedeg.attrs["climatology_period"] = climatology_period
    onedeg.attrs["regrid_method"] = regrid_method or HEALPIX_REGRID_METHOD
    onedeg.attrs["history"] = history
    onedeg.attrs["native_gmean_note"] = (
        "native_gmean_<field>: global mean on the native grid "
        "(equal-area mean for HEALPix, cos-lat weighted for lat/lon), "
        "recorded for the audit chain")
    for name, gm in gmeans.items():
        onedeg.attrs[f"native_gmean_{name}"] = (
            gm if isinstance(gm, float) else json.dumps(gm))
    onedeg.to_netcdf(onedeg_path)
    return gmeans


# ----------------------------------------------------------------------------
# 7. rendering
# ----------------------------------------------------------------------------
def display_transform(var):
    """(scale, display_units) -- applied by the caller EXACTLY ONCE.
    pr: kg m-2 s-1 -> mm/day (x86400). tas/ts stay in K."""
    if base_var(var) == "pr":
        return 86400.0, "mm/day"
    return 1.0, None   # caller keeps source units


def cmap_for_var(var):
    """Winds: diverging RdBu_r centered on 0; everything else perceptually
    uniform (viridis); non-negative vars additionally get magenta set_under
    inside render_pair when vmin == 0."""
    return "RdBu_r" if base_var(var) in WIND_VARS else "viridis"


def _round_out(lo, hi):
    """Round a (lo, hi) range outward. Integer floor/ceil when the range is
    O(1)+ in display units; otherwise 2-significant-figure outward rounding
    (documented deviation in module docstring)."""
    if hi - lo >= 2.0:
        return float(np.floor(lo)), float(np.ceil(hi))
    span = max(abs(lo), abs(hi), 1e-300)
    step = 10.0 ** (np.floor(np.log10(span)) - 1)
    return float(np.floor(lo / step) * step), float(np.ceil(hi / step) * step)


def shared_range(fields, var, pcts=(2, 98)):
    """Frozen figure rule: one numeric range per (variable, season) across all
    versions (A/B/p4K). Pool ALL versions' fields (display units), take the
    2-98 percentile of the union, round outward. Non-negative vars are pinned
    to vmin=0; winds get a symmetric range about 0. Callers compute this ONCE
    over every field that will share the range, then pass vmin/vmax to every
    render_pair call for that variable/season."""
    vals = np.concatenate([
        np.asarray(getattr(f, "values", f), dtype="float64").ravel() for f in fields])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, list(pcts))
    b = base_var(var)
    if b in NONNEG_VARS:
        return 0.0, _round_out(0.0, float(hi))[1]
    if b in WIND_VARS:
        m = _round_out(0.0, float(max(abs(lo), abs(hi))))[1]
        return -m, m
    lo2, hi2 = _round_out(float(lo), float(hi))
    return lo2, hi2


def _fill_polar_nan_pair(num_da, den_da):
    """Polar fill for the mask-aware regrid pair (numerator, denominator).

    Rows outside the source latitude coverage are NaN in the regridded
    DENOMINATOR (the regridded valid-indicator field): inside coverage the
    indicator regrids to a finite value in [0, 1] even where the source is
    fully masked, so all-NaN edge rows of the denominator identify exactly
    the outside-coverage rows. Both numerator and denominator are filled
    from the nearest covered row (copying the row's mask state as well),
    matching the production polar-fill convention.

    Returns (num_filled, den_filled, n_filled_cells, filled_lat_values,
    n_coverage_holes) where n_coverage_holes counts NaN denominator cells
    remaining OFF the filled edge rows (unexpected; a QA FAIL downstream).
    """
    num = np.asarray(num_da.values, dtype="float64").copy()
    den = np.asarray(den_da.values, dtype="float64").copy()
    lat_ax = num_da.dims.index("lat")
    n_mv = np.moveaxis(num, lat_ax, 0)
    d_mv = np.moveaxis(den, lat_ax, 0)
    nlat = d_mv.shape[0]
    row_all_nan = np.array([np.isnan(d_mv[i]).all() for i in range(nlat)])
    valid = np.where(~row_all_nan)[0]
    if valid.size == 0:
        return num_da, den_da, 0, [], int(np.isnan(den).sum())
    lo, hi = int(valid[0]), int(valid[-1])
    n_filled = 0
    filled_lats = []
    lat_vals = np.asarray(num_da["lat"].values, dtype="float64")
    for i in list(range(0, lo)) + list(range(hi + 1, nlat)):
        n_filled += int(d_mv[i].size)
        src = lo if i < lo else hi
        n_mv[i] = n_mv[src]
        d_mv[i] = d_mv[src]
        filled_lats.append(float(lat_vals[i]))
    num = np.moveaxis(n_mv, 0, lat_ax)
    den = np.moveaxis(d_mv, 0, lat_ax)
    n_holes = int(np.isnan(den).sum())
    return (num_da.copy(data=num), den_da.copy(data=den),
            n_filled, filled_lats, n_holes)


# ----------------------------------------------------------------------------
# 8. NaN-aware climatology + mask-aware regrid (plev below-ground fix,
#    2026-07-22). ADDITIVE: the frozen functions above are untouched; all
#    non-plev production products keep depending on them unchanged.
# ----------------------------------------------------------------------------
MIN_VALID_FRAC = 0.8
MASK_CONVENTION = "nan-aware, min_valid_frac=0.8"
MIN_VALID_REGRID_WEIGHT = 0.5


def _month_weighted_mean_nanaware(da, min_valid_frac=MIN_VALID_FRAC):
    """days_in_month-weighted time mean counting ONLY valid (non-NaN) months.

    Fixes plev-belowground-zero-bias: the frozen _month_weighted_mean divides
    by the FULL month-weight sum, so source-masked (below-ground NaN) months
    are counted as 0. Here numerator AND denominator run over valid months
    only:
        mean = sum_valid(value * days_in_month) / sum_valid(days_in_month)
    A cell whose valid-month COUNT fraction (n_valid / n_months, unweighted
    month count per the fix spec) is < min_valid_frac is masked NaN.

    Returns (mean, valid_frac) where valid_frac is the per-cell valid-month
    count fraction in [0, 1] (before thresholding).
    """
    da64 = da.astype("float64")
    w = da64.time.dt.days_in_month.astype("float64")
    valid = da64.notnull()
    num = (da64 * w).sum("time", skipna=True)
    wvalid = w.where(valid).sum("time")            # valid-month day weights
    valid_frac = valid.sum("time").astype("float64") / da64.sizes["time"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = num / wvalid
    mean = mean.where(valid_frac >= min_valid_frac)
    return mean, valid_frac


def climatology_nanaware(ds, var, seasons=False, period=(CLIM_START, CLIM_END),
                         expected_months=EXPECTED_MONTHS,
                         min_valid_frac=MIN_VALID_FRAC):
    """NaN-aware twin of climatology(): same period slice / 432-month assert /
    calendar day weighting / season handling, but masked (NaN) months are
    excluded from numerator and denominator, and cells with valid-month
    fraction < min_valid_frac are NaN.

    Returns (fields, valid_fracs): two dicts keyed like climatology()'s
    output; valid_fracs[name] is the per-cell valid-month count fraction of
    the months entering that field.
    """
    da = ds[var].sel(time=slice(period[0], period[1]))
    n = da.sizes["time"]
    assert n == expected_months, (
        f"{var}: expected {expected_months} months in {period[0]}..{period[1]}, got {n}")

    fields, fracs = {}, {}
    fields[var], fracs[var] = _month_weighted_mean_nanaware(da, min_valid_frac)
    if seasons:
        month = da.time.dt.month
        year = da.time.dt.year
        y0, y1 = int(year.min()), int(year.max())
        for sname, months in SEASON_MONTHS.items():
            mask = month.isin(list(months))
            if sname == "DJF":
                head = (year == y0) & month.isin([1, 2])
                tail = (year == y1) & (month == 12)
                mask = mask & ~head & ~tail
            sel = da.where(mask, drop=True)
            fields[f"{var}_{sname}"], fracs[f"{var}_{sname}"] = (
                _month_weighted_mean_nanaware(sel, min_valid_frac))
    return fields, fracs


# NOTE on global means: coslat_mean() is already NaN-aware by construction --
# xarray's weighted mean defaults to skipna=True for float data and zeroes
# the weights of NaN cells, so masked products get valid-cell cos-lat means
# through the SAME frozen function (verified by the fix-A self-test).


def latlon_to_1deg_nanaware(da, var=None, method=None,
                            min_wt=MIN_VALID_REGRID_WEIGHT):
    """Mask-aware twin of latlon_to_1deg() for NaN-masked native fields.

    Plain linear/conservative regridding would spread every source NaN into
    a ring of NaN target cells and would let the production polar fill copy
    genuinely-masked (below-ground) edge rows. Instead:

      num = regrid(value with NaN->0)     den = regrid(valid indicator 1/0)
      out = num / den    where den >= min_wt, else NaN

    i.e. the interpolation weights are renormalized over valid source cells
    (a convex combination of valid values -- cannot create new negatives),
    and target cells drawing less than `min_wt` of their weight from valid
    sources are masked NaN (assumption: 0.5 majority-coverage threshold).
    Rows outside the source latitude coverage are polar-filled from the
    nearest covered row BEFORE the ratio (see _fill_polar_nan_pair);
    genuinely masked rows inside coverage are NOT polar-filled.

    QA dict: native/deg gmeans are NaN-aware cos-lat means; n_interior_nan
    counts only unexpected coverage holes (masked cells are expected and
    reported separately as n_masked_native / n_masked_1deg), so the frozen
    qa_gate() applies unchanged.

    Returns (da_1deg, qa).
    """
    var = var or da.name
    if method is None:
        method = "conservative" if base_var(var) in CONSERVATIVE_VARS else "linear"
    native_gmean = _scalar_or_list(coslat_mean(da))   # NaN-aware (see NOTE)
    n_masked_native = int(np.isnan(np.asarray(da.values, dtype="float64")).sum())

    num_src = _pad_lon(_to_180(da.fillna(0.0)))
    val_src = _pad_lon(_to_180(da.notnull().astype("float64")))
    if method == "linear":
        num_r = num_src.regrid.linear(TARGET_GRID)
        den_r = val_src.regrid.linear(TARGET_GRID)
    else:
        num_r = num_src.regrid.conservative(TARGET_GRID, latitude_coord="lat")
        den_r = val_src.regrid.conservative(TARGET_GRID, latitude_coord="lat")

    num_r, den_r, n_filled, filled_lats, n_holes = _fill_polar_nan_pair(
        num_r, den_r)

    num_a = np.asarray(num_r.values, dtype="float64")
    den_a = np.asarray(den_r.values, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = num_a / den_a
    ratio[~(den_a >= min_wt)] = np.nan       # den NaN (holes) also -> NaN
    out = num_r.copy(data=ratio)
    out.name = da.name
    out.attrs = dict(da.attrs)
    out.attrs.pop("grid_mapping", None)

    deg_gmean = _scalar_or_list(coslat_mean(out))     # NaN-aware
    qa = _regrid_qa(
        native_gmean, deg_gmean,
        method=(f"xarray-regrid {method} (wrap-padded, lon -180..180), "
                "mask-aware: regrid(value*valid)/regrid(valid), target cells "
                f"with regridded valid weight < {min_wt} masked NaN"),
        n_polar_filled=n_filled, filled_lat_rows=filled_lats,
        n_interior_nan=n_holes)
    qa["mask_convention"] = MASK_CONVENTION
    qa["min_valid_regrid_weight"] = min_wt
    qa["n_masked_native"] = n_masked_native
    qa["n_masked_1deg"] = int(np.isnan(ratio).sum())
    return out, qa


def render_pair(fname, left, right, left_label, right_label, suptitle,
                vmin, vmax, units, var=None, cmap=None, neg_counts=None,
                extend=None, dpi=150, figsize=(14, 5.4),
                cbar_locator=None, cbar_formatter=None):
    """Two-panel (left|right) map figure on a shared colorbar.

    Frozen rules implemented here:
      - both panels share cmap/vmin/vmax and ONE colorbar;
      - cross-version consistency: vmin/vmax must come from shared_range()
        computed over ALL versions of this variable/season (caller's job);
      - non-negative vars with vmin=0: cmap.set_under('magenta') so
        source-inherited negatives are visible; extend defaults to 'max';
      - `neg_counts` ({label: count or text}) is printed as a footnote
        (negative cell counts per member, source-inherited, never clipped);
      - `suptitle` MUST contain variable/units/period/experiment/members
        (asserted non-empty here; content is the caller's responsibility).

    `left`/`right` are 2D (lat, lon) DataArrays ALREADY in display units.
    Returns {label: cos-lat global mean} for the log.
    """
    assert suptitle, "suptitle required: variable/units/period/experiment/members"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    b = base_var(var or (left.name or ""))
    if cmap is None:
        cmap = cmap_for_var(b)
    cmap_obj = plt.get_cmap(cmap).copy()
    if b in NONNEG_VARS and vmin == 0:
        cmap_obj.set_under("magenta")
        if extend is None:
            extend = "max"
    if extend is None:
        extend = "neither"

    proj = ccrs.Robinson()
    pc = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 2, figsize=figsize,
                             subplot_kw={"projection": proj})
    for ax, da, label in [(axes[0], left, left_label),
                          (axes[1], right, right_label)]:
        im = ax.pcolormesh(da.lon, da.lat, da.values, transform=pc,
                           cmap=cmap_obj, vmin=vmin, vmax=vmax, shading="auto")
        ax.coastlines(linewidth=0.5)
        ax.set_global()
        ax.set_title(label, fontsize=10)
    fig.suptitle(suptitle, fontsize=12)
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05,
                        pad=0.06, extend=extend, shrink=0.6)
    cbar.set_label(units)
    # fix-round [D]/[E] (additive, default None = unchanged): callers may
    # pass a tick locator/formatter to avoid tick-label overlap on
    # small-value colorbars (e.g. hus in kg/kg); applied before rendering
    # the ticks. Re-applied by patch_phase2lib_cbar_e.py after the 19:50
    # edit reverted the original fix-D patch.
    if cbar_locator is not None:
        cbar.locator = cbar_locator
    if cbar_formatter is not None:
        cbar.formatter = cbar_formatter
    if cbar_locator is not None or cbar_formatter is not None:
        cbar.update_ticks()
    if neg_counts:
        txt = ("negative cells (source-inherited, shown magenta): "
               + "; ".join(f"{k}: {v}" for k, v in neg_counts.items()))
        fig.text(0.5, 0.005, txt, ha="center", fontsize=8)
    fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return {left_label: _scalar_or_list(coslat_mean(left)),
            right_label: _scalar_or_list(coslat_mean(right))}
