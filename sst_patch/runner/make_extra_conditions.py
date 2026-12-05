#!/usr/bin/env python3
"""Write the extra dSST conditions (zero / uniform / patch_amp / patch_sum)
plus extra_manifest.json (INTERFACE §1).

Conditions are described by a spec JSON (a list, or {"conditions": [...]}),
one entry per condition: {"cond_id", "kind", "amp", "pair_id",
"patch_id"?, "members"?, "region"?}.  Files use the same NetCDF3 contract as
build_patches.py output; existing files are never overwritten.  build_field()
is imported by runner_core.audit_inputs, so the audit re-derives every file
with exactly the constructor that wrote it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

import patchlib as pl

KINDS = ("zero", "uniform", "patch_amp", "patch_sum")
SPEC_KEYS = {"cond_id", "kind", "amp", "pair_id", "patch_id", "members", "region"}
COND_ID_RE = r"^[A-Za-z0-9_]{1,40}$"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recipe_text(spec):
    """Human-readable construction recipe recorded in the manifest."""
    amp = float(spec["amp"])
    if spec["kind"] == "zero":
        return "zero: dsst = 0 everywhere (amp must be 0)"
    if spec["kind"] == "uniform":
        return ("uniform: dsst = amp * ocean_mask, region %r, amp %+g K"
                % (spec.get("region"), amp))
    if spec["kind"] == "patch_amp":
        return ("patch_amp: patchlib.patch_field(patch %r of the layout csv, "
                "amp %+g K, frozen ocean mask)" % (spec.get("patch_id"), amp))
    return ("patch_sum: sum of patchlib.patch_field(patch m, amp %+g K) for "
            "members %s (supports checked disjoint)" % (amp, spec.get("members")))


def build_field(spec, lat, lon, mask, patches):
    """The (180, 360) float64 dSST field of one spec
    ({kind, amp, patch_id?, members?, region?}).  Pure; raises on any
    inconsistent spec.  `patches` maps patch id -> patchlib.Patch (amp None)
    from the layout csv."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    mask = np.asarray(mask, dtype="float64")
    kind = spec.get("kind")
    amp = float(spec.get("amp"))
    if not np.isfinite(amp):
        raise ValueError("amp must be finite")

    def need_amp():
        if amp == 0.0:
            raise ValueError("%s: amp must be nonzero (use kind 'zero' instead)"
                             % kind)

    if kind == "zero":
        if amp != 0.0:
            raise ValueError("zero: amp must be exactly 0, got %+g K" % amp)
        field = np.zeros((pl.NLAT, pl.NLON), dtype="float64")
    elif kind == "uniform":
        need_amp()
        if spec.get("region") != "global_ocean":
            raise ValueError("uniform: region %r is not supported (only "
                             "'global_ocean')" % spec.get("region"))
        field = amp * mask
    elif kind == "patch_amp":
        need_amp()
        pid = spec.get("patch_id")
        if pid not in patches:
            raise ValueError("patch_amp: patch id %r not in the layout csv" % pid)
        p = patches[pid]
        field = pl.patch_field(pl.Patch(p.id, p.lat_c, p.lon_c, p.dlat_full,
                                        p.dlon_full, amp), lat, lon, mask)
    elif kind == "patch_sum":
        need_amp()
        members = spec.get("members")
        if not isinstance(members, list) or len(members) < 2:
            raise ValueError("patch_sum: members must be a list of >= 2 patch ids")
        fields = []
        for pid in members:
            if pid not in patches:
                raise ValueError("patch_sum: member %r not in the layout csv" % pid)
            p = patches[pid]
            fields.append(pl.patch_field(pl.Patch(p.id, p.lat_c, p.lon_c,
                                                  p.dlat_full, p.dlon_full, amp),
                                         lat, lon, mask))
        # the additivity check this condition feeds needs disjoint supports
        for i in range(len(fields)):
            for j in range(i + 1, len(fields)):
                both = (fields[i] != 0.0) & (fields[j] != 0.0)
                if both.any():
                    raise ValueError(
                        "patch_sum: supports of members %r and %r overlap at %d "
                        "cells; this check wants non-overlapping superposition"
                        % (members[i], members[j], int(both.sum())))
        field = np.sum(fields, axis=0)
    else:
        raise ValueError("unknown kind %r (expected one of %s)" % (kind, KINDS))

    field = np.asarray(field, dtype="float64")
    if not np.isfinite(field).all():
        raise ValueError("non-finite dsst values")
    if not np.all(field[mask == 0.0] == 0.0):
        raise ValueError("land cells are not exactly 0")
    return field


def validate_specs(specs):
    """Spec-list level rules: ids, keys, and warm/cold pair structure."""
    if not isinstance(specs, list) or not specs:
        raise ValueError("spec must be a nonempty list of conditions")
    seen = set()
    for i, s in enumerate(specs):
        where = "spec[%d]" % i
        if not isinstance(s, dict):
            raise ValueError("%s must be an object" % where)
        unknown = sorted(set(s) - SPEC_KEYS)
        if unknown:
            raise ValueError("%s: unknown key(s) %s" % (where, unknown))
        for key in ("cond_id", "kind", "amp"):
            if key not in s:
                raise ValueError("%s: missing key %r" % (where, key))
        if not re.match(COND_ID_RE, str(s["cond_id"])):
            raise ValueError("%s: cond_id %r must match %s"
                             % (where, s["cond_id"], COND_ID_RE))
        if s["cond_id"] in seen:
            raise ValueError("duplicate cond_id %r" % s["cond_id"])
        seen.add(s["cond_id"])
        if s["kind"] not in KINDS:
            raise ValueError("%s: kind %r must be one of %s" % (where, s["kind"], KINDS))
        if s["kind"] == "zero" and s.get("pair_id") is not None:
            raise ValueError("%s: zero must have pair_id null" % where)
    pairs = {}
    for s in specs:
        pid = s.get("pair_id")
        if pid is not None:
            pairs.setdefault(pid, []).append(s)
    for pid, group in sorted(pairs.items()):
        amps = [float(g["amp"]) for g in group]
        if len(group) != 2 or amps[0] != -amps[1] or amps[0] == 0.0:
            raise ValueError("pair_id %r: need exactly two conditions with "
                             "opposite nonzero amps, got %s" % (pid, amps))
    return specs


def build_conditions(specs, mask_path, layout_csv, out_dir, mask_var="ocean_mask"):
    """Create out_dir contents; returns the manifest dict.  Refuses to
    overwrite any target file (checked before writing anything)."""
    validate_specs(specs)
    lat, lon, mask = pl.read_mask(mask_path, mask_var)
    patches = {p.id: p for p in pl.layout_from_csv(layout_csv, amp=None)}
    names = ["dsst_%s.nc" % s["cond_id"] for s in specs]
    targets = [os.path.join(out_dir, n) for n in names]
    targets.append(os.path.join(out_dir, "extra_manifest.json"))
    clash = [t for t in targets if os.path.exists(t)]
    if clash:
        raise ValueError("refusing to overwrite existing files: "
                         + ", ".join(os.path.basename(c) for c in clash))
    os.makedirs(out_dir, exist_ok=True)

    oc = mask == 1.0
    records = []
    for s, path in zip(specs, targets[:-1]):
        field = build_field(s, lat, lon, mask, patches)
        pl.write_patch_nc(path, field, lat, lon, attrs={
            "cond_id": s["cond_id"], "kind": s["kind"],
            "amp_K": np.float64(s["amp"]),
            "pair_id": s.get("pair_id") or "",
            "formula": recipe_text(s)})
        records.append({
            "cond_id": s["cond_id"], "kind": s["kind"], "amp": float(s["amp"]),
            "pair_id": s.get("pair_id"), "patch_id": s.get("patch_id"),
            "members": s.get("members"), "region": s.get("region"),
            "mask_sha256": _sha256_file(mask_path), "filename": os.path.basename(path),
            "sha256": _sha256_file(path),
            "ocean_mean_dsst_K": pl.patch_stats(field, lat, mask)[0],
            "recipe": recipe_text(s)})
    manifest = {
        "tool": "sst_patch/make_extra_conditions.py",
        "mask": {"path": os.path.abspath(mask_path), "var": mask_var,
                 "sha256": _sha256_file(mask_path), "n_ocean_cells": int(oc.sum())},
        "layout_csv": os.path.abspath(layout_csv),
        "grid": {"lat": "PCMDI 1-deg centers -89.5..89.5 (180)",
                 "lon": "PCMDI 1-deg centers 0.5..359.5 (360)"},
        "conditions": records}
    with open(os.path.join(out_dir, "extra_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, help="spec JSON (list of conditions)")
    ap.add_argument("--mask", required=True, help="ocean mask NetCDF (PCMDI 1-deg)")
    ap.add_argument("--layout-csv", required=True,
                    help="layout csv with the patch geometries (patch_amp/patch_sum)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mask-var", default="ocean_mask")
    args = ap.parse_args(argv)
    try:
        with open(args.spec, "r") as f:
            raw = json.load(f)
        specs = raw["conditions"] if isinstance(raw, dict) else raw
        man = build_conditions(specs, args.mask, args.layout_csv,
                               args.out_dir, args.mask_var)
    except (ValueError, OSError, KeyError) as e:
        print(f"ERROR: {e}")
        return 2
    print(f"wrote {len(man['conditions'])} condition files + extra_manifest.json "
          f"to {args.out_dir}")
    for r in man["conditions"]:
        print(f"  {r['filename']:<28s} kind={r['kind']:<9s} amp={r['amp']:+g}K "
              f"<dSST>={r['ocean_mean_dsst_K']:+.4f}K sha256={r['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
