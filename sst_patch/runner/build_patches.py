#!/usr/bin/env python3
"""Write one dSST NetCDF per (patch, amplitude) plus a manifest.

The files target the cBottle posttrain sampler's --pattern-nc contract
(posttrain_eval_call.py:296-310): variable dsst(lat, lon) float64 on the
PCMDI 1-deg grid, land exactly 0.0, all finite, amplitude baked into the
file, sha256 recorded. Existing files are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import replace

import numpy as np

import patchlib as pl

CSV_COLS = ["filename", "sha256", "patch_id", "lat_c", "lon_c", "dlat_full",
            "dlon_full", "amp", "ocean_mean_dsst_K", "ocean_rms_unweighted_K",
            "ocean_rms_areaweighted_K", "max_abs_K"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_amps(text):
    try:
        amps = [float(t) for t in text.split(",")]
    except ValueError:
        raise SystemExit(f"--amps: cannot parse {text!r}")
    if not amps or any(not np.isfinite(a) or a == 0.0 for a in amps) \
            or len(set(amps)) != len(amps):
        raise SystemExit(f"--amps: need nonzero, finite, unique values, got {text!r}")
    return amps


def parse_layout(text):
    if text == "gfmip":
        return ("gfmip", None)
    if text.startswith("csv:"):
        return ("csv", text[4:])
    raise SystemExit(f"--layout: expected 'gfmip' or 'csv:<path>', got {text!r}")


def build(layout, amps, mask_path, mask_var, out_dir, count_rule="round_half_up"):
    """Create out_dir contents; returns the manifest dict. Refuses to
    overwrite any target file (checks all targets before writing anything)."""
    kind, csv_path = layout
    lat, lon, mask = pl.read_mask(mask_path, mask_var)
    patches = (pl.layout_gfmip(amp=None, count_rule=count_rule) if kind == "gfmip"
               else pl.layout_from_csv(csv_path, amp=None))
    jobs = [(replace(p, amp=a), f"dsst_{p.id}_A{a:+g}K.nc")
            for p in patches for a in amps]
    names = [fn for _, fn in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate output filenames (patch ids collide?)")
    targets = [os.path.join(out_dir, fn) for fn in names]
    targets += [os.path.join(out_dir, "manifest.json"),
                os.path.join(out_dir, "manifest.csv")]
    clash = [t for t in targets if os.path.exists(t)]
    if clash:
        raise SystemExit("refusing to overwrite existing files: "
                         + ", ".join(os.path.basename(c) for c in clash))
    os.makedirs(out_dir, exist_ok=True)

    oc = mask == 1.0
    records = []
    for patch, fn in jobs:
        field = pl.patch_field(patch, lat, lon, mask)
        # Fail-closed invariants the sampler checks downstream.
        if not np.all(field[~oc] == 0.0) or not np.isfinite(field).all():
            raise SystemExit(f"{fn}: land not exactly zero or non-finite values")
        path = os.path.join(out_dir, fn)
        pl.write_patch_nc(path, field, lat, lon, attrs={
            "patch_id": patch.id,
            "lat_c": np.float64(patch.lat_c), "lon_c": np.float64(patch.lon_c),
            "dlat_full_deg": np.float64(patch.dlat_full),
            "dlon_full_deg": np.float64(patch.dlon_full),
            "amp_K": np.float64(patch.amp),
            "formula": "GFMIP eq.1: A*cos^2(pi/2*dphi/(dlat/2))*cos^2(pi/2*dth/(dlon/2)), ocean only",
        })
        mean, rms_uw, rms_aw, mx = pl.patch_stats(field, lat, mask)
        records.append({
            "filename": fn, "sha256": sha256_file(path),
            "patch_id": patch.id, "lat_c": patch.lat_c, "lon_c": patch.lon_c,
            "dlat_full": patch.dlat_full, "dlon_full": patch.dlon_full,
            "amp": patch.amp, "ocean_mean_dsst_K": mean,
            "ocean_mean_denominator": "a_tot = sum of cos(lat) over all ocean cells",
            "ocean_rms_unweighted_K": rms_uw, "ocean_rms_areaweighted_K": rms_aw,
            "max_abs_K": mx})

    manifest = {
        "tool": "sst_patch/build_patches.py",
        "layout": {"kind": kind, "csv": csv_path, "count_rule": count_rule,
                   "n_patches": len(patches)},
        "amps": list(amps),
        "grid": {"lat": "PCMDI 1-deg centers -89.5..89.5 (180)",
                 "lon": "PCMDI 1-deg centers 0.5..359.5 (360)"},
        "area_weights": "a_i = cos(radians(lat_i)); a_tot = sum over ocean cells"
                        " (constant R^2*dphi*dlam dropped)",
        "mask": {"path": os.path.abspath(mask_path), "var": mask_var,
                 "sha256": sha256_file(mask_path), "n_ocean_cells": int(oc.sum())},
        "files": records,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layout", required=True, help="gfmip | csv:<path>")
    ap.add_argument("--amps", default="2,-2",
                    help="comma-separated nonzero amplitudes in K (default 2,-2)")
    ap.add_argument("--mask", required=True, help="ocean mask NetCDF (PCMDI 1-deg grid)")
    ap.add_argument("--mask-var", default="ocean_mask")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--count-rule", default="round_half_up", choices=pl.COUNT_RULES,
                    help="GFMIP ring-count rounding; only round_half_up "
                         "reproduces the protocol's 109 patches")
    args = ap.parse_args(argv)
    manifest = build(parse_layout(args.layout), parse_amps(args.amps),
                     args.mask, args.mask_var, args.out_dir, args.count_rule)
    print(f"wrote {len(manifest['files'])} patch files + manifest.json/csv "
          f"to {args.out_dir}")
    for r in manifest["files"]:
        print(f"  {r['filename']}  amp={r['amp']:+g}K  "
              f"<dSST>={r['ocean_mean_dsst_K']:+.4f}K  "
              f"rms_uw={r['ocean_rms_unweighted_K']:.4f}K  "
              f"max={r['max_abs_K']:.4f}K")


if __name__ == "__main__":
    main()
