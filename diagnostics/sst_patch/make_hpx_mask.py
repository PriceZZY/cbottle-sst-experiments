#!/usr/bin/env python3
"""Build the HEALPix ocean mask of INTERFACE.md v2 section 5 from a 1-deg mask.

Each HEALPix pixel centre is assigned the ocean value of the 1-deg cell that
contains it: lat index floor(lat + 90), lon index floor(lon mod 360), both
clipped to the grid.  The mask is mandatory for the reducer (it provides the
ocn/lnd regions) and its sha256 is part of the experiment identity.  The
geometry is validated before use (audit R8 #1: nside 64, NEST, float64,
(49152,), finite, in range -- a garbage coordinate file must not silently
produce a "valid" mask).  Output: npz with a single key `ocean` (bool, NEST
order).

G4r5: the nside / pixel_order metadata rule is the reducer's, verbatim --
make_hpx_mask.py calls reduce_runs._check_geometry_meta instead of keeping a
second copy of the rule (the shape-(1,) ['NEST'] pixel_order the runner froze
was rejected here while the reducer accepted it).  Accepted: `nside` a 0-dim
integer scalar equal to 64; `pixel_order` a unicode string array of shape ()
or (1,) whose unique value is exactly "NEST".

Usage:
  make_hpx_mask.py --mask-nc M.nc --geometry G.npz --out hpx_ocean_mask.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patchlib as pl  # noqa: E402
import reduce_runs as rr  # noqa: E402

NPIX = 49152


def ocean_at_pixels(mask, lat, lon):
    """Nearest-cell lookup of a 1-deg mask at arbitrary pixel centres."""
    ilat = np.clip(np.floor(np.asarray(lat, dtype="float64") + 90.0),
                   0, mask.shape[0] - 1).astype(int)
    ilon = np.clip(np.floor(np.mod(np.asarray(lon, dtype="float64"), 360.0)),
                   0, mask.shape[1] - 1).astype(int)
    return mask[ilat, ilon] == 1.0


def validate_geometry(geometry_path, npix=NPIX):
    """Fail closed on a structurally wrong geometry file (audit R8 #1).

    Coordinate dtype/shape/range here; the nside / pixel_order metadata rule
    is reduce_runs._check_geometry_meta (G4r5: one rule, not two)."""
    geom = np.load(geometry_path, allow_pickle=False)
    problems = []
    for name in ("lat", "lon"):
        if name not in geom:
            problems.append(f"missing key {name!r}")
            continue
        arr = geom[name]
        if arr.dtype != np.float64:
            problems.append(f"{name} dtype {arr.dtype} != float64")
        if arr.shape != (npix,):
            problems.append(f"{name} shape {arr.shape} != ({npix},)")
    if problems:
        raise SystemExit(f"{geometry_path}: " + "; ".join(problems))
    lat, lon = geom["lat"], geom["lon"]
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise SystemExit(f"{geometry_path}: lat/lon contain non-finite values")
    if lat.min() < -90.0 or lat.max() > 90.0:
        raise SystemExit(f"{geometry_path}: lat outside [-90, 90] "
                         f"([{lat.min()}, {lat.max()}])")
    if lon.min() < 0.0 or lon.max() >= 360.0:
        raise SystemExit(f"{geometry_path}: lon outside [0, 360) "
                         f"([{lon.min()}, {lon.max()}])")
    try:
        rr._check_geometry_meta(geom, geometry_path)
    except rr.ReduceError as e:
        raise SystemExit(str(e))
    return lat.astype("float64"), lon.astype("float64")


def build_mask(mask_nc, mask_var, geometry_path, out_path):
    _lat1, _lon1, mask = pl.read_mask(mask_nc, mask_var)   # validates 1-deg grid
    lat, lon = validate_geometry(geometry_path)
    ocean = ocean_at_pixels(mask, lat, lon)
    np.savez(out_path, ocean=ocean)
    return ocean


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mask-nc", required=True,
                    help="1-deg ocean mask NetCDF3 on the PCMDI grid")
    ap.add_argument("--mask-var", default="ocean_mask")
    ap.add_argument("--geometry", required=True, help="hpx_geometry.npz")
    ap.add_argument("--out", required=True, help="output npz path")
    args = ap.parse_args(argv)
    ocean = build_mask(args.mask_nc, args.mask_var, args.geometry, args.out)
    frac = float(ocean.mean())
    print(f"{args.out}: {ocean.sum()} of {ocean.size} pixels ocean "
          f"({100.0 * frac:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
