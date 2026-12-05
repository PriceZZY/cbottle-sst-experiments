"""cBottle Phase 3 ocean-only +4K probe — build sst_oceanonly_p4K.nc.

Adds +4.0 K to tosbcs ONLY at ocean grid cells (land_frac < 0.5 per
oceanonly_mask_1deg.nc); land cells are pinned BIT-IDENTICALLY at all 1836
time steps. Everything else follows the frozen make_perturbed_sst.py contract
(v2.0-mirror-final): whole-file copy + netCDF4 r+ raw rewrite of tosbcs only;
pinned base SHA-256; fail-closed temp->verify->os.replace; RAW structural
manifest bit-comparison for every non-tosbcs byte; allowlisted new globals.

DIFFERENCE from make_perturbed_sst.py (the audited diff):
  * perturbation is DOMAIN-SPLIT by an external land/ocean mask instead of
    uniform: ocean cells += 4.0, land cells unchanged;
  * conservation self-check is DOMAIN-SPLIT:
      - ocean cells: elementwise |(out-base) - 4.0| <= TOL at ALL time steps;
      - land  cells: RAW stored bytes bit-identical at ALL time steps;
  * new global attrs record mask identity: mask_source, mask_source_sha256,
    mask_file, mask_file_sha256, mask_threshold, ocean_convention,
    perturbation_domain, n_perturbed, n_pinned;
  * freezing_point_policy = "none_ocean_only" (no floor; +4K warming only,
    freezing never in play). run_amip.py accepts this policy in its no-floor
    set. floor_applied = 0 as always.

Only ONE file is produced (the +4K ocean-only probe). Single-seed run
justified separately (seed spread measured 0.0008 K across 4 seeds).
"""
from __future__ import annotations
import datetime, hashlib, json, os, shutil, sys
import numpy as np
import netCDF4

BASE = "$CBOTTLE_WORK/cache/cbottle/amip_midmonth_sst.nc"
BASE_SHA256_EXPECTED = (
    "388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9")
MASK = "$CBOTTLE_WORK/sst/oceanonly_mask_1deg.nc"
MASK_SHA256_EXPECTED = (
    "f1a83502e694b26e13d06a9103c99a8763ccb1d872525342d79b5120eebe4aef")
MASK_SOURCE_SHA256 = (
    "8ff8a187970b94f567949705aa889d41f5a234c5d1a74e2ffd2ab3505379aba6")
MASK_SOURCE_DESC = ("AIMIP-1 forcing ERA5-0.25deg-monthly-mean-forcing-"
                    "1978-2024.nc var land_sea_mask "
                    "(Zenodo concept 10.5281/zenodo.16782372 record 17065758)")
OUT = "$CBOTTLE_WORK/sst/sst_oceanonly_p4K.nc"
REPORT = "$CBOTTLE_WORK/sst/make_oceanonly_sst_report.json"
VAR = "tosbcs"
DELTA = 4.0
OCEAN_THRESHOLD = 0.5
TOL = 1e-4
N_VALID_EXPECTED = 1836 * 180 * 360    # file has zero masked points
GENERATOR_VERSION = "1.0-oceanonly-p4K"
FREEZING_POINT_POLICY = "none_ocean_only"
ADJUDICATION = ("ocean-only +4.0 K provenance probe: perturbation restricted "
                "to ocean cells (land_frac < 0.5, conservative regrid of "
                "AIMIP-1 ERA5 land_sea_mask); land cells pinned. No "
                "freezing-point floor (warming only). See "
                "scripts/oceanonly_protocol.md")
OCEAN_CONVENTION = "ocean = land_frac < 0.5 (oceanonly_mask_1deg.nc ocean_mask==1)"

NEW_GLOBAL_ATTRS = (
    "perturbation",
    "perturbation_delta_K",
    "perturbation_domain",
    "base_file",
    "base_file_sha256",
    "perturbation_created_utc",
    "perturbation_script",
    "freezing_point_policy",
    "freezing_point_floor_applied",
    "freezing_point_floor_K",
    "adjudication",
    "generator_sha256",
    "generator_version",
    "mask_source",
    "mask_source_sha256",
    "mask_file",
    "mask_file_sha256",
    "mask_threshold",
    "ocean_convention",
    "n_perturbed",
    "n_pinned",
)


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


def raw_manifest(path: str):
    nc = netCDF4.Dataset(path)
    try:
        struct = {
            "groups": sorted(nc.groups),
            "dims": {d: (len(nc.dimensions[d]), nc.dimensions[d].isunlimited())
                     for d in nc.dimensions},
            "global_attrs": {k: np.asarray(nc.getncattr(k)) for k in nc.ncattrs()},
            "vars": {},
        }
        raw = {}
        for name, v in nc.variables.items():
            v.set_auto_maskandscale(False)
            filters = v.filters()
            struct["vars"][name] = {
                "dtype": str(v.dtype), "dims": tuple(v.dimensions),
                "filters": repr(sorted(filters.items())) if filters else "None",
                "chunking": repr(v.chunking()), "endian": v.endian(),
                "attrs": {k: np.asarray(v.getncattr(k)) for k in v.ncattrs()},
            }
            raw[name] = np.asarray(v[:])
        return struct, raw
    finally:
        nc.close()


def vals_equal(x, y) -> bool:
    a, b = np.asarray(x), np.asarray(y)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def raw_bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return (a.dtype == b.dtype and a.shape == b.shape
            and a.tobytes() == b.tobytes())


def attr_val_equal(got, exp) -> bool:
    """Finding 7: robust value compare for a written global attr vs expected
    (strings by ==, numerics by scalar value; round-trip is exact here)."""
    if isinstance(exp, str):
        return isinstance(got, str) and got == exp
    try:
        return bool(np.asarray(got).item() == np.asarray(exp).item())
    except Exception:  # noqa: BLE001
        return False


def attrs_equal(a: dict, b: dict) -> list:
    errs = []
    if set(a) != set(b):
        return [f"attr keys differ: {sorted(a)} vs {sorted(b)}"]
    for k in a:
        if not vals_equal(a[k], b[k]):
            errs.append(f"attr {k!r} differs")
    return errs


def compare_structural(bs, br, os_, orr) -> list:
    errs = []
    if bs["groups"] or os_["groups"]:
        errs.append(f"groups present: {bs['groups']} vs {os_['groups']}")
    if bs["dims"] != os_["dims"]:
        errs.append(f"dims differ: {bs['dims']} vs {os_['dims']}")
    if set(bs["vars"]) != set(os_["vars"]):
        errs.append("variable set differs")
        return errs
    for name in bs["vars"]:
        bv, ov = bs["vars"][name], os_["vars"][name]
        for fld in ("dtype", "dims", "filters", "chunking", "endian"):
            if bv[fld] != ov[fld]:
                errs.append(f"var {name!r} {fld} differs: {bv[fld]} vs {ov[fld]}")
        errs += [f"var {name!r}: {e}" for e in attrs_equal(bv["attrs"], ov["attrs"])]
        if name != VAR and not raw_bytes_equal(br[name], orr[name]):
            errs.append(f"aux var {name!r} raw values not bit-identical")
    bga, oga = bs["global_attrs"], os_["global_attrs"]
    for k in bga:
        if k not in oga:
            errs.append(f"base global attr {k!r} missing")
        elif not vals_equal(bga[k], oga[k]):
            errs.append(f"base global attr {k!r} modified")
    extra = set(oga) - set(bga)
    if extra != set(NEW_GLOBAL_ATTRS):
        errs.append(f"new global attrs {sorted(extra)} != allowlist "
                    f"{sorted(NEW_GLOBAL_ATTRS)}")
    return errs


def fill_value_of(struct):
    a = struct["vars"][VAR]["attrs"]
    if "_FillValue" not in a:
        die(f"{VAR} has no _FillValue")
    return np.float32(a["_FillValue"])


def load_mask():
    s = sha256(MASK)
    if s != MASK_SHA256_EXPECTED:
        die(f"mask sha256 {s} != pinned {MASK_SHA256_EXPECTED}")
    nc = netCDF4.Dataset(MASK)
    try:
        om = np.asarray(nc.variables["ocean_mask"][:]).astype(bool)
        lf = np.asarray(nc.variables["land_frac"][:], float)
        thr = float(nc.getncattr("ocean_threshold_land_frac"))
        msrc_sha = str(nc.getncattr("mask_source_sha256"))
        base_grid_sha = str(nc.getncattr("base_grid_sha256"))
        om_dims = tuple(nc.variables["ocean_mask"].dimensions)
        mlat = np.asarray(nc.variables["lat"][:], float)
        mlon = np.asarray(nc.variables["lon"][:], float)
        mlatb = np.asarray(nc.variables["lat_bnds"][:], float)
        mlonb = np.asarray(nc.variables["lon_bnds"][:], float)
    finally:
        nc.close()
    if om_dims != ("lat", "lon"):
        die(f"ocean_mask dims {om_dims} != ('lat','lon')")
    if om.shape != (180, 360):
        die(f"ocean_mask shape {om.shape} != (180,360)")
    if thr != OCEAN_THRESHOLD:
        die(f"mask threshold {thr} != {OCEAN_THRESHOLD}")
    if msrc_sha != MASK_SOURCE_SHA256:
        die(f"mask source sha {msrc_sha} != pinned {MASK_SOURCE_SHA256}")
    if base_grid_sha != BASE_SHA256_EXPECTED:
        die(f"mask base_grid_sha256 {base_grid_sha} != pinned base "
            f"{BASE_SHA256_EXPECTED}")
    # re-derive mask from land_frac to confirm ocean_mask == (land_frac<thr)
    if not np.array_equal(om, lf < OCEAN_THRESHOLD):
        die("ocean_mask inconsistent with land_frac<threshold")
    # Finding 6: authenticate that the mask grid is BIT-IDENTICAL to the base
    # tosbcs grid at APPLICATION time (not merely correct-by-construction), so
    # a lat/lon-flipped or foreign-grid mask can never silently perturb the
    # wrong geographic cells even if it passed the count/consistency checks.
    b = netCDF4.Dataset(BASE)
    try:
        blat = np.asarray(b.variables["lat"][:], float)
        blon = np.asarray(b.variables["lon"][:], float)
        blatb = np.asarray(b.variables["lat_bnds"][:], float)
        blonb = np.asarray(b.variables["lon_bnds"][:], float)
    finally:
        b.close()
    for nm, a, bb in (("lat", mlat, blat), ("lon", mlon, blon),
                      ("lat_bnds", mlatb, blatb), ("lon_bnds", mlonb, blonb)):
        if a.shape != bb.shape or not np.array_equal(a, bb):
            die(f"mask {nm} not identical to base tosbcs grid")
    return om


def main() -> None:
    if os.path.exists(REPORT):
        os.replace(REPORT, REPORT + ".stale")
    base_sha = sha256(BASE)
    if base_sha != BASE_SHA256_EXPECTED:
        die(f"base sha256 {base_sha} != pinned {BASE_SHA256_EXPECTED}")
    gen_sha = sha256(os.path.realpath(__file__))
    mask_sha = sha256(MASK)
    ocean2d = load_mask()               # [180,360] bool, True=ocean(perturb)
    n_perturbed = int(ocean2d.sum())
    n_pinned = int((~ocean2d).sum())
    print(f"base sha {base_sha} (pinned OK)")
    print(f"mask sha {mask_sha} (pinned OK) ocean={n_perturbed} land={n_pinned}")

    base_struct, base_raw = raw_manifest(BASE)
    fv = fill_value_of(base_struct)

    # --- build temp ---
    tmp = OUT + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    shutil.copyfile(BASE, tmp)
    nc = netCDF4.Dataset(tmp, "r+")
    try:
        collisions = set(nc.ncattrs()) & set(NEW_GLOBAL_ATTRS)
        if collisions:
            die(f"base already has provenance attrs {sorted(collisions)}")
        v = nc.variables[VAR]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[:])                    # [1836,180,360] f32
        valid = raw != fv                         # zero fill => all True
        n_masked = int((~valid).sum())
        # cells to perturb: valid AND ocean (broadcast 2D over time)
        touch = valid & ocean2d[None, :, :]
        if not np.isfinite(raw[valid]).all():
            die(f"base {VAR} has non-finite valid values")
        new = raw.copy()
        new[touch] = (raw[touch].astype(np.float64) + DELTA).astype(np.float32)
        if not np.isfinite(new[valid]).all():
            die(f"perturbed {VAR} has non-finite values")
        v[:] = new
        added = {
            "perturbation":
                f"+{DELTA:.1f} K added to '{VAR}' at OCEAN cells only "
                f"(land_frac<{OCEAN_THRESHOLD}); land cells and any masked "
                f"cells untouched; applies at all {raw.shape[0]} time steps; "
                "NO freezing-point floor",
            "perturbation_delta_K": np.float64(DELTA),
            "perturbation_domain": "ocean_only",
            "base_file": os.path.basename(BASE),
            "base_file_sha256": base_sha,
            "perturbation_created_utc": utcnow(),
            "perturbation_script":
                "$CBOTTLE_WORK/scripts/make_oceanonly_sst.py",
            "freezing_point_policy": FREEZING_POINT_POLICY,
            "freezing_point_floor_applied": np.int32(0),
            "freezing_point_floor_K": "none",
            "adjudication": ADJUDICATION,
            "generator_sha256": gen_sha,
            "generator_version": GENERATOR_VERSION,
            "mask_source": MASK_SOURCE_DESC,
            "mask_source_sha256": MASK_SOURCE_SHA256,
            "mask_file": os.path.basename(MASK),
            "mask_file_sha256": mask_sha,
            "mask_threshold": np.float64(OCEAN_THRESHOLD),
            "ocean_convention": OCEAN_CONVENTION,
            "n_perturbed": np.int64(n_perturbed),
            "n_pinned": np.int64(n_pinned),
        }
        if set(added) != set(NEW_GLOBAL_ATTRS):
            die(f"added attrs {sorted(added)} != allowlist "
                f"{sorted(NEW_GLOBAL_ATTRS)}")
        for k, val in added.items():
            nc.setncattr(k, val)
    finally:
        nc.close()

    # --- verify temp (domain-split) ---
    out_struct, out_raw = raw_manifest(tmp)
    errs = compare_structural(base_struct, base_raw, out_struct, out_raw)
    # Finding 7: verify the WRITTEN provenance attr VALUES, not only names.
    n_attr_verified = 0
    chk = netCDF4.Dataset(tmp)
    try:
        for k, exp in added.items():
            got = chk.getncattr(k) if k in chk.ncattrs() else None
            if not attr_val_equal(got, exp):
                errs.append(f"written attr {k!r} value {got!r} != {exp!r}")
            else:
                n_attr_verified += 1
    finally:
        chk.close()
    b, p = base_raw[VAR], out_raw[VAR]
    valid = b != fv
    n_valid = int(valid.sum())
    if n_valid != N_VALID_EXPECTED:
        errs.append(f"n_valid {n_valid} != {N_VALID_EXPECTED}")
    ocean3d = np.broadcast_to(ocean2d[None, :, :], b.shape) & valid
    land_all = np.broadcast_to(~ocean2d[None, :, :], b.shape)       # all land cells
    # ocean domain: exact +DELTA
    dev = np.abs((p[ocean3d].astype(np.float64)
                  - b[ocean3d].astype(np.float64)) - DELTA)
    max_dev = float(dev.max()) if dev.size else float("nan")
    if not np.isfinite(dev).all():
        errs.append("ocean deviation not finite")
    if not bool(np.all(dev <= TOL)):
        errs.append(f"ocean max|diff-{DELTA:+g}| = {max_dev:.3e} > {TOL:g}")
    n_ocean_pts = int(ocean3d.sum())
    if n_ocean_pts != n_perturbed * b.shape[0]:
        errs.append(f"ocean point count {n_ocean_pts} != "
                    f"{n_perturbed}*{b.shape[0]}")
    # land domain: RAW bytes bit-identical (across all time steps)
    if not raw_bytes_equal(b[land_all], p[land_all]):
        errs.append("land cells not bit-identical (raw)")
    n_land_pts = int(land_all.sum())
    if n_land_pts != n_pinned * b.shape[0]:
        errs.append(f"land point count {n_land_pts} != {n_pinned}*{b.shape[0]}")
    # any masked cells (none expected) must also be untouched
    if n_masked and not raw_bytes_equal(b[~valid], p[~valid]):
        errs.append("masked cells not bit-identical")
    if errs:
        for e in errs:
            print(f"VERIFY FAIL: {e}", file=sys.stderr)
        sys.exit(1)
    os.replace(tmp, OUT)
    out_sha = sha256(OUT)

    report = {
        "created_utc": utcnow(),
        "base_file": BASE, "base_sha256": base_sha,
        "mask_file": MASK, "mask_sha256": mask_sha,
        "mask_source_sha256": MASK_SOURCE_SHA256,
        "output_file": OUT, "output_sha256": out_sha,
        "generator_sha256": gen_sha, "generator_version": GENERATOR_VERSION,
        "perturbation_delta_K": DELTA, "perturbation_domain": "ocean_only",
        "freezing_point_policy": FREEZING_POINT_POLICY,
        "freezing_point_floor_applied": False,
        "ocean_threshold_land_frac": OCEAN_THRESHOLD,
        "n_perturbed_cells_2d": n_perturbed, "n_pinned_cells_2d": n_pinned,
        "n_time_steps": int(b.shape[0]),
        "n_ocean_points_all_time": n_ocean_pts,
        "n_land_points_all_time": n_land_pts,
        "n_valid_points": n_valid, "n_masked_points": n_masked,
        "domain_split_check": {
            "ocean_max_abs_deviation_from_delta": max_dev,
            "ocean_conservation": "PASS",
            "land_bit_identical": "PASS"},
        "structural_manifest_check": "PASS",
        "provenance_value_check": {
            "PASS": True, "n_attrs_verified": n_attr_verified,
            "n_attrs_expected": len(NEW_GLOBAL_ATTRS)},
        "mask_grid_authenticated_against_base": True,
    }
    tmp_r = REPORT + ".tmp"
    with open(tmp_r, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp_r, REPORT)
    stale = REPORT + ".stale"
    if os.path.exists(stale):
        os.remove(stale)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"\nWROTE+VERIFIED {OUT} sha256 {out_sha}")
    print(f"  ocean conservation PASS (max dev {max_dev:.2e}), "
          f"land bit-identical PASS")


if __name__ == "__main__":
    main()
