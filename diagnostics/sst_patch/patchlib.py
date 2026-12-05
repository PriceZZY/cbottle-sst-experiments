"""GFMIP-style SST patch construction for cBottle Green's-function experiments.

Pure numpy / scipy. NetCDF (classic v3) I/O goes through scipy.io.netcdf_file,
so neither xarray nor netCDF4 is needed to build or test. The target grid is
the PCMDI AMIP 1-degree grid the cBottle sampler pins its SST fields to:
lat = -89.5 .. 89.5 (180), lon = 0.5 .. 359.5 (360); land cells exactly 0.0.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np
from scipy.io import netcdf_file

NLAT, NLON = 180, 360
_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
COUNT_RULES = ("round_half_up", "floor", "ceil", "bankers")


def canonical_grid():
    """PCMDI AMIP 1-deg cell-center coordinates (float64)."""
    return (-89.5 + np.arange(NLAT, dtype="float64"),
            0.5 + np.arange(NLON, dtype="float64"))


def area_weights(lat):
    """Area weight of each row: a_i = R^2 * dphi * dlam * cos(radians(lat_i)).

    The constant R^2 * dphi * dlam is dropped (every GFMIP formula only uses
    ratios a_i / a_tot, so it cancels). This is the standard PCMDI-style
    approximation; it deviates from the exact spherical-rectangle area
    R^2*dlam*(sin(phi+d/2) - sin(phi-d/2)) by < 1e-4 relative.
    """
    return np.cos(np.deg2rad(np.asarray(lat, dtype="float64")))


@dataclass(frozen=True)
class Patch:
    """One patch: separable cos^2 bump (GFMIP eq. 1), full widths in degrees."""

    id: str
    lat_c: float          # center latitude, degrees N
    lon_c: float          # center longitude, degrees E (any representation)
    dlat_full: float      # delta phi_p, full width in degrees
    dlon_full: float      # delta theta_p, full width in degrees
    amp: float = None     # A_p in K; > 0 warming, < 0 cooling

    def __post_init__(self):
        if not self.id or set(self.id) - _ID_CHARS:
            raise ValueError(f"bad patch id {self.id!r}")
        for name in ("lat_c", "lon_c", "dlat_full", "dlon_full"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{self.id}: {name} is not finite")
        if not -90.0 <= self.lat_c <= 90.0:
            raise ValueError(f"{self.id}: lat_c outside [-90, 90]")
        if self.dlat_full <= 0.0 or self.dlon_full <= 0.0:
            raise ValueError(f"{self.id}: full widths must be positive")
        if self.amp is not None and self.amp == 0.0:
            raise ValueError(f"{self.id}: amp must be nonzero")


def lon_diff(lon, lon_c):
    """Longitude difference lon - lon_c folded into [-180, 180).

    (The protocol says (-180, 180]; aliasing +180 to -180 is indistinguishable
    downstream because only |diff| enters eq. 1.)
    """
    return (np.asarray(lon, dtype="float64") - lon_c + 180.0) % 360.0 - 180.0


def patch_field(patch, lat, lon, ocean_mask):
    """GFMIP eq. (1) on the (lat, lon) grid; land cells are exact 0.0.

    dSST_i = A * cos^2(pi/2 * dphi_i/(dlat/2)) * cos^2(pi/2 * dth_i/(dlon/2))
    where |dphi_i| < dlat/2 and |dth_i| < dlon/2 (strict), else 0.
    """
    if patch.amp is None:
        raise ValueError(f"{patch.id}: amp not set")
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    dphi = lat - patch.lat_c
    dth = lon_diff(lon, patch.lon_c)
    in_lat = np.abs(dphi) < patch.dlat_full / 2.0
    in_lon = np.abs(dth) < patch.dlon_full / 2.0
    fy = np.cos(0.5 * np.pi * dphi / (patch.dlat_full / 2.0)) ** 2
    fx = np.cos(0.5 * np.pi * dth / (patch.dlon_full / 2.0)) ** 2
    support = in_lat[:, None] & in_lon[None, :]
    field = patch.amp * (fy[:, None] * fx[None, :]) * support
    return np.where(ocean_mask == 1.0, field, 0.0)


def ring_count(abs_lat, rule="round_half_up"):
    """Number of patches on a cos-spaced latitude ring (GFMIP Table 1).

    Ring spacing is 40/cos(phi) degrees, so one full circuit takes 9*cos(phi)
    steps -- never an integer. The protocol's stated total of 109 pins the
    rounding rule (see README_patchlib.md): rounding to nearest reproduces it
    (floor gives 101, ceil 111). Round-half-up is chosen over Python's
    banker's rounding because the 60-deg ring sits exactly on the 4.5 tie in
    exact arithmetic (9*cos(60) = 4.5): in double precision cos(60 deg) lands
    just above 0.5 here so both agree, but half-up is tie-safe on any libm.
    """
    x = 9.0 * np.cos(np.deg2rad(abs_lat))
    if rule == "round_half_up":
        return int(np.floor(x + 0.5))
    if rule == "floor":
        return int(np.floor(x))
    if rule == "ceil":
        return int(np.ceil(x))
    if rule == "bankers":
        return int(round(x))
    raise ValueError(f"unknown count rule {rule!r}")


def layout_gfmip(amp=None, count_rule="round_half_up"):
    """GFMIP Table 1 layout: 109 patches under the default count rule.

    dlat = 20 deg everywhere; dlon = 80 deg for |lat| <= 30, else 80/cos(lat).
    Rings at |lat| in {0, 20, 40, 60, 80} start at 180 deg W; rings at
    |lat| in {10, 30, 50, 70} start at 160 deg W (half a spacing offset).
    """
    patches = []
    n = 0
    for lat10 in range(0, 90, 10):
        for sign in ([1.0] if lat10 == 0 else [1.0, -1.0]):
            start = 200.0 if lat10 % 20 == 10 else 180.0  # 160 deg W : 180 deg W
            if lat10 <= 30:
                dlon, spacing, count = 80.0, 40.0, 9
            else:
                dlon = 80.0 / np.cos(np.deg2rad(lat10))
                spacing = 40.0 / np.cos(np.deg2rad(lat10))
                count = ring_count(lat10, count_rule)
            for k in range(count):
                n += 1
                patches.append(Patch(f"g{n:03d}", sign * lat10,
                                     (start + k * spacing) % 360.0, 20.0, dlon, amp))
    return patches


def layout_from_csv(path, amp=None):
    """Arbitrary layout from a CSV with header id,lat_c,lon_c,dlat_full,dlon_full."""
    out = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = {"id", "lat_c", "lon_c", "dlat_full", "dlon_full"}
        missing = cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"layout csv {path} missing columns: {sorted(missing)}")
        for row in reader:
            out.append(Patch(row["id"], float(row["lat_c"]), float(row["lon_c"]),
                             float(row["dlat_full"]), float(row["dlon_full"]), amp))
    if not out:
        raise ValueError(f"layout csv {path} contains no patches")
    return out


# ---------------------------------------------------------------- NetCDF I/O

def read_mask(path, var="ocean_mask"):
    """Read ocean mask + coordinates, fail-closed on the canonical grid.

    Mirrors the sampler's checks (posttrain_eval_call.py:275-288): exact grid
    match and binary values with both classes present -- no silent regridding.
    """
    with netcdf_file(path, "r", mmap=False) as f:
        missing = [v for v in (var, "lat", "lon") if v not in f.variables]
        if missing:
            raise ValueError(f"{path}: missing variables {missing}")
        lat = f.variables["lat"][:].astype("float64")
        lon = f.variables["lon"][:].astype("float64")
        mask = f.variables[var][:].astype("float64")
    clat, clon = canonical_grid()
    if lat.shape != (NLAT,) or lon.shape != (NLON,) or mask.shape != (NLAT, NLON) \
            or not np.array_equal(lat, clat) or not np.array_equal(lon, clon):
        raise ValueError(f"{path}: not on the PCMDI 1-deg grid "
                         "(lat -89.5..89.5 x180, lon 0.5..359.5 x360, exactly)")
    if not np.all((mask == 0.0) | (mask == 1.0)) or not ((mask == 1.0).any()
                                                         and (mask == 0.0).any()):
        raise ValueError(f"{path}: {var} must be binary 0/1 with both values present")
    return lat, lon, mask


def write_patch_nc(path, field, lat, lon, attrs=None):
    """Write dsst(lat, lon) float64 + coordinate variables, NetCDF3 classic.

    lat/lon are copied verbatim from the mask file (the sampler compares
    coordinates exactly). No timestamps are written, so identical inputs give
    byte-identical files.
    """
    with netcdf_file(path, "w") as f:
        f.createDimension("lat", lat.size)
        f.createDimension("lon", lon.size)
        v = f.createVariable("lat", "d", ("lat",))
        v[:] = lat
        v.units = "degrees_north"
        v = f.createVariable("lon", "d", ("lon",))
        v[:] = lon
        v.units = "degrees_east"
        v = f.createVariable("dsst", "d", ("lat", "lon"))
        v[:] = np.asarray(field, dtype="float64")
        for key, val in (attrs or {}).items():
            setattr(v, key, val)


def read_patch_nc(path):
    """Read back a patch file: (dsst, lat, lon), all float64."""
    with netcdf_file(path, "r", mmap=False) as f:
        if "dsst" not in f.variables:
            raise ValueError(f"{path}: no variable 'dsst'")
        field = f.variables["dsst"][:].astype("float64")
        lat = f.variables["lat"][:].astype("float64")
        lon = f.variables["lon"][:].astype("float64")
    return field, lat, lon


def patch_stats(field, lat, mask):
    """(area-weighted ocean mean, unweighted ocean rms, area-weighted ocean
    rms, max |field|) in K.

    The mean is GFMIP's <dSST_p>: sum(a_i dSST_i) / a_tot with a = cos(lat)
    and a_tot = sum of a over ALL ocean cells (the perturbation is zero
    outside the footprint anyway; GFMIP averages over the ice-free ocean --
    we have no sea-ice mask, so the ocean mask stands in). The unweighted rms
    matches the sampler's recorded pattern_ocean_rms definition.
    """
    w = area_weights(lat)[:, None]
    oc = mask == 1.0
    a_tot = float(np.broadcast_to(w, field.shape)[oc].sum())
    mean = float((w * field)[oc].sum() / a_tot)
    rms_uw = float(np.sqrt(np.mean(field[oc] ** 2)))
    rms_aw = float(np.sqrt((w * field ** 2)[oc].sum() / a_tot))
    return mean, rms_uw, rms_aw, float(np.abs(field[oc]).max())
