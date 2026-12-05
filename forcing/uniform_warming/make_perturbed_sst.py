"""cBottle Phase 3 — build sst_p4K.nc / sst_m4K.nc (uniform +-4.0 K tosbcs).

v2 (2026-07-23, post-preflight-audit). Implements audit fixes M-2 and m-2 and
installs the FINAL freezing-point adjudication:

    RULING: mirror — amip_m4K uses the pure, uniform -4.0 K mirror with NO
    271.35 K floor. Points below 271.35 K and outside the training range are
    COUNTED AND RECORDED, never altered. (Codex preflight audit 2026-07-23,
    scripts/pm4k_protocol.md section 2.)

Frozen-protocol contract (scripts/pm4k_protocol.md):
* Perturb ONLY the values of the SST variable ``tosbcs`` (degC in-file);
  every other byte of the file — dimensions, time axis, bounds variables,
  variable attributes, encodings — is preserved by copying the base file and
  rewriting the tosbcs data in place with netCDF4 r+ (no xarray round-trip).
  The ONLY other change is ADDED global attributes recording provenance and
  the final freezing-point policy (allowlisted in NEW_GLOBAL_ATTRS).
* m-2 fix: the tosbcs rewrite is done in RAW mode (auto mask/scale disabled)
  and only valid (non-fill) indices are modified, so masked-point *bytes* are
  preserved even for a hypothetical future base whose mask uses non-canonical
  raw storage. RECON FACT: this base file has ZERO masked/fill points.
* M-2 fixes (fail-closed generation):
  - the frozen base SHA-256 is PINNED and asserted before anything is built;
  - provenance-attribute name collisions with the base are rejected;
  - each output is fully verified as a TEMPORARY file BEFORE os.replace
    installs it at the canonical path (a failed rerun can no longer leave a
    bad canonical file);
  - all arrays (base, output, difference) must be finite; the +-4.0 check is
    an elementwise ``all(|diff - delta| <= TOL)`` (NaN cannot pass);
  - the structural check compares a RAW manifest of the whole file
    (dimensions, groups, variable dtypes/dims/filters/chunking/endianness,
    all attributes, raw values) for everything except tosbcs values and the
    explicit allowlist of new global attributes;
  - the JSON report is serialized with allow_nan=False and written atomically
    AFTER both outputs verify; a pre-existing report is moved aside first so
    a failed rerun cannot present a stale PASS report.

Usage:  python make_perturbed_sst.py
Exit codes: 0 = both files built and verified; 1 = any failure (fail closed).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import sys

import netCDF4
import numpy as np

BASE = "$CBOTTLE_WORK/cache/cbottle/amip_midmonth_sst.nc"
# M-2: the frozen base is pinned; a different base file must never silently
# produce internally-consistent +-4 K files.
BASE_SHA256_EXPECTED = (
    "388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9")
OUT_DIR = "$CBOTTLE_WORK/sst"
OUT = {+4.0: os.path.join(OUT_DIR, "sst_p4K.nc"),
       -4.0: os.path.join(OUT_DIR, "sst_m4K.nc")}
VAR = "tosbcs"
FREEZE_K = 271.35          # seawater freezing point used in the ruling stats
DEGC_TO_K = 273.15
WINDOW = (1979, 2014)      # experiment window for the per-month statistics
TOL = 1e-4                 # float32 representation tolerance for the +-4 check
N_VALID_EXPECTED = 1836 * 180 * 360  # 118,972,800 (file has zero masked pts)
STATS_CSV = "$CBOTTLE_WORK/scripts/pm4k_subfreeze_stats.csv"
STATS_MD = "$CBOTTLE_WORK/scripts/pm4k_sst_stats.md"
REPORT = "$CBOTTLE_WORK/sst/make_perturbed_sst_report.json"

GENERATOR_VERSION = "2.0-mirror-final"
RULING = ("RULING: mirror (Codex preflight audit 2026-07-23): pure uniform "
          "perturbation, NO 271.35 K freezing-point floor; sub-freezing and "
          "out-of-training-range points are counted and recorded, never "
          "altered (scripts/pm4k_protocol.md section 2)")
FREEZING_POINT_POLICY = "none_pure_mirror"
SUBFREEZE_CONVENTION = (
    "counting convention: fraction of ALL 180x360 unweighted grid points "
    "(incl. PCMDI pseudo-land SST; the file has zero masked points; no area "
    "weighting) with tosbcs+273.15 < 271.35 K, per calendar month "
    "1979-01..2014-12; per-month table in scripts/pm4k_subfreeze_stats.csv; "
    "points below 271.35 K are counted, never altered")

# M-2: exact allowlist of global attributes this script may ADD. Anything
# else that differs from the base is a verification failure.
NEW_GLOBAL_ATTRS = (
    "perturbation",
    "perturbation_delta_K",
    "base_file",
    "base_file_sha256",
    "perturbation_created_utc",
    "perturbation_script",
    "freezing_point_policy",
    "freezing_point_floor_applied",
    "freezing_point_floor_K",
    "adjudication",
    "subfreeze_statistic_convention",
    "generator_sha256",
    "generator_version",
)


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def raw_manifest(path: str) -> tuple[dict, dict]:
    """M-2: full RAW structural manifest + raw values of every variable.

    auto mask/scale is DISABLED so comparisons are on stored bytes, not
    decoded views (m-2).
    """
    nc = netCDF4.Dataset(path)
    try:
        struct: dict = {
            "groups": sorted(nc.groups),
            "dims": {d: (len(nc.dimensions[d]), nc.dimensions[d].isunlimited())
                     for d in nc.dimensions},
            "global_attrs": {k: np.asarray(nc.getncattr(k))
                             for k in nc.ncattrs()},
            "vars": {},
        }
        raw: dict = {}
        for name, v in nc.variables.items():
            v.set_auto_maskandscale(False)
            filters = v.filters()
            struct["vars"][name] = {
                "dtype": str(v.dtype),
                "dims": tuple(v.dimensions),
                "filters": repr(sorted(filters.items())) if filters else "None",
                "chunking": repr(v.chunking()),
                "endian": v.endian(),
                "attrs": {k: np.asarray(v.getncattr(k)) for k in v.ncattrs()},
            }
            raw[name] = np.asarray(v[:])
        return struct, raw
    finally:
        nc.close()


def vals_equal(x, y) -> bool:
    """Exact equality with NaN==NaN (identical bytes must compare equal)."""
    a, b = np.asarray(x), np.asarray(y)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":  # float/complex: NaN-aware exact compare
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def raw_bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """m-2: raw VALUE arrays are compared on exact stored bytes."""
    return (a.dtype == b.dtype and a.shape == b.shape
            and a.tobytes() == b.tobytes())


def attrs_equal(a: dict, b: dict) -> list[str]:
    errs = []
    if set(a) != set(b):
        errs.append(f"attr keys differ: {sorted(a)} vs {sorted(b)}")
        return errs
    for k in a:
        if not vals_equal(a[k], b[k]):
            errs.append(f"attr {k!r} differs")
    return errs


def compare_structural(base_struct: dict, base_raw: dict,
                       out_struct: dict, out_raw: dict) -> list[str]:
    """M-2: everything except tosbcs values and allowlisted new globals must
    be bit-identical."""
    errs: list[str] = []
    if base_struct["groups"] or out_struct["groups"]:
        errs.append(f"groups differ/present: {base_struct['groups']} vs "
                    f"{out_struct['groups']}")
    if base_struct["dims"] != out_struct["dims"]:
        errs.append(f"dimensions differ: {base_struct['dims']} vs "
                    f"{out_struct['dims']}")
    if set(base_struct["vars"]) != set(out_struct["vars"]):
        errs.append(f"variable set differs: {sorted(base_struct['vars'])} vs "
                    f"{sorted(out_struct['vars'])}")
        return errs
    for name in base_struct["vars"]:
        bv, ov = base_struct["vars"][name], out_struct["vars"][name]
        for fld in ("dtype", "dims", "filters", "chunking", "endian"):
            if bv[fld] != ov[fld]:
                errs.append(f"var {name!r} {fld} differs: "
                            f"{bv[fld]} vs {ov[fld]}")
        errs += [f"var {name!r}: {e}"
                 for e in attrs_equal(bv["attrs"], ov["attrs"])]
        if name != VAR and not raw_bytes_equal(base_raw[name],
                                               out_raw[name]):
            errs.append(f"auxiliary variable {name!r} raw values not "
                        "bit-identical")
    # global attrs: all base attrs unchanged; extras exactly the allowlist
    bga, oga = base_struct["global_attrs"], out_struct["global_attrs"]
    for k in bga:
        if k not in oga:
            errs.append(f"base global attr {k!r} missing in output")
        elif not vals_equal(bga[k], oga[k]):
            errs.append(f"base global attr {k!r} modified")
    extra = set(oga) - set(bga)
    if extra != set(NEW_GLOBAL_ATTRS):
        errs.append(f"new global attrs {sorted(extra)} != allowlist "
                    f"{sorted(NEW_GLOBAL_ATTRS)}")
    return errs


def fill_value_of(struct: dict) -> np.float32:
    attrs = struct["vars"][VAR]["attrs"]
    if "_FillValue" not in attrs:
        die(f"{VAR} has no _FillValue attribute")
    return np.float32(attrs["_FillValue"])


def valid_mask(struct: dict, raw_tos: np.ndarray) -> np.ndarray:
    return raw_tos != fill_value_of(struct)


def make_one(delta: float, base_sha: str, gen_sha: str,
             base_struct: dict) -> str:
    """Build OUT[delta] as a temporary file (verified before install)."""
    out = OUT[delta]
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    shutil.copyfile(BASE, tmp)
    nc = netCDF4.Dataset(tmp, "r+")
    try:
        # M-2: reject provenance-name collisions with the base file
        collisions = set(nc.ncattrs()) & set(NEW_GLOBAL_ATTRS)
        if collisions:
            die(f"base file already has provenance attrs {sorted(collisions)}")
        v = nc.variables[VAR]
        v.set_auto_maskandscale(False)  # m-2: raw read/write
        raw = np.asarray(v[:])
        valid = valid_mask(base_struct, raw)
        n_masked = int((~valid).sum())
        if not np.isfinite(raw[valid]).all():
            die(f"base {VAR} has non-finite valid values")
        new = raw.copy()
        # perturb in float64, store back as float32; ONLY valid indices are
        # written (m-2); masked bytes are untouched by construction
        new[valid] = (raw[valid].astype(np.float64)
                      + delta).astype(np.float32)
        if not np.isfinite(new[valid]).all():
            die(f"perturbed {VAR} has non-finite values")
        v[:] = new
        nc.setncattr("perturbation",
                     f"uniform {delta:+.1f} K added to variable '{VAR}' at "
                     f"every valid (unmasked) grid point; masked points "
                     f"untouched (base file has {n_masked} masked points); "
                     "NO freezing-point truncation — final adjudicated "
                     "policy, see 'adjudication' attribute and "
                     "scripts/pm4k_protocol.md section 2")
        nc.setncattr("perturbation_delta_K", np.float64(delta))
        nc.setncattr("base_file", os.path.basename(BASE))
        nc.setncattr("base_file_sha256", base_sha)
        nc.setncattr("perturbation_created_utc", utcnow())
        nc.setncattr("perturbation_script",
                     "$CBOTTLE_WORK/scripts/make_perturbed_sst.py")
        nc.setncattr("freezing_point_policy", FREEZING_POINT_POLICY)
        nc.setncattr("freezing_point_floor_applied", np.int32(0))
        nc.setncattr("freezing_point_floor_K", "none")
        nc.setncattr("adjudication", RULING)
        nc.setncattr("subfreeze_statistic_convention", SUBFREEZE_CONVENTION)
        nc.setncattr("generator_sha256", gen_sha)
        nc.setncattr("generator_version", GENERATOR_VERSION)
    finally:
        nc.close()
    return tmp


def verify_file(path: str, delta: float, base_struct: dict,
                base_raw: dict) -> dict:
    """M-2: full fail-closed verification of ONE file (tmp or canonical)."""
    out_struct, out_raw = raw_manifest(path)
    errs = compare_structural(base_struct, base_raw, out_struct, out_raw)
    b_tos, p_tos = base_raw[VAR], out_raw[VAR]
    valid = valid_mask(base_struct, b_tos)
    n_valid, n_masked = int(valid.sum()), int((~valid).sum())
    if n_valid != N_VALID_EXPECTED:
        errs.append(f"n_valid {n_valid} != expected {N_VALID_EXPECTED}")
    if n_masked and not raw_bytes_equal(b_tos[~valid], p_tos[~valid]):
        errs.append("masked grid points not bit-identical (raw)")
    if not np.isfinite(b_tos[valid]).all():
        errs.append("base tosbcs valid values not finite")
    if not np.isfinite(p_tos[valid]).all():
        errs.append("output tosbcs valid values not finite")
    dev = np.abs((p_tos[valid].astype(np.float64)
                  - b_tos[valid].astype(np.float64)) - delta)
    if not np.isfinite(dev).all():
        errs.append("deviation array not finite")
    max_dev = float(dev.max()) if dev.size else float("nan")
    if not bool(np.all(dev <= TOL)):  # elementwise; NaN cannot pass
        errs.append(f"max |diff-({delta:+g})| = {max_dev:.3e} > {TOL:g}")
    if errs:
        for e in errs:
            print(f"VERIFY FAIL [{delta:+g}K] {path}: {e}", file=sys.stderr)
        sys.exit(1)
    return {"n_valid_points": n_valid, "n_masked_points": n_masked,
            "max_abs_deviation_from_delta": max_dev}


def month_labels_and_index(path: str):
    nc = netCDF4.Dataset(path)
    try:
        t = nc.variables["time"]
        import cftime
        dts = cftime.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    finally:
        nc.close()
    idx, labels = [], []
    for i, d in enumerate(dts):
        if WINDOW[0] <= d.year <= WINDOW[1]:
            idx.append(i)
            labels.append(f"{d.year}{d.month:02d}")
    return idx, labels


def subfreeze_stats(base_struct: dict, base_raw: dict) -> dict:
    """Per-month fraction of grid points below FREEZE_K (ruling convention).

    See SUBFREEZE_CONVENTION: unweighted share of ALL 180x360 points (zero
    masked points in this file; land carries PCMDI pseudo-SST).
    """
    b_tos = base_raw[VAR]
    if int((~valid_mask(base_struct, b_tos)).sum()) != 0:
        die("subfreeze stats assume zero masked points; base file changed")
    idx, labels = month_labels_and_index(BASE)
    assert len(idx) == 432, f"expected 432 window months, got {len(idx)}"
    arr = b_tos.astype(np.float64)[idx] + DEGC_TO_K
    base_frac = (arr < FREEZE_K).mean(axis=(1, 2))
    m4k_frac = ((arr - 4.0) < FREEZE_K).mean(axis=(1, 2))
    p4k_frac = ((arr + 4.0) < FREEZE_K).mean(axis=(1, 2))

    with open(STATS_CSV, "w") as f:
        f.write("yyyymm,frac_below_271.35K_base,frac_below_271.35K_m4K,"
                "frac_below_271.35K_p4K\n")
        for i, ym in enumerate(labels):
            f.write(f"{ym},{base_frac[i]:.6f},{m4k_frac[i]:.6f},"
                    f"{p4k_frac[i]:.6f}\n")

    lines = []
    lines.append("### 每月低于 271.35 K 的格点比例（裁决后终版：纯镜像 −4K 文件）")
    lines.append("")
    lines.append(f"- {RULING}")
    lines.append(f"- 统计口径：{SUBFREEZE_CONVENTION}")
    lines.append(f"- 基线（未扰动）：mean {base_frac.mean():.4f}, "
                 f"min {base_frac.min():.4f}, max {base_frac.max():.4f} —— "
                 "基线本身就有低于冰点的值（AMIP tosbcs 在海冰下按构造可低至 "
                 "254.2 K）。")
    lines.append(f"- −4K：mean {m4k_frac.mean():.4f}, "
                 f"min {m4k_frac.min():.4f}, max {m4k_frac.max():.4f}")
    lines.append(f"- +4K（参考）：mean {p4k_frac.mean():.4f}, "
                 f"min {p4k_frac.min():.4f}, max {p4k_frac.max():.4f}")
    lines.append("")
    lines.append("−4K 逐月比例（行=年，列=月，单位 %）：")
    lines.append("")
    header = "| 年 | " + " | ".join(f"{m:02d}" for m in range(1, 13)) + " |"
    lines.append(header)
    lines.append("|---" * 13 + "|")
    for y in range(WINDOW[0], WINDOW[1] + 1):
        row = [f"| {y} "]
        for m in range(1, 13):
            i = labels.index(f"{y}{m:02d}")
            row.append(f"| {m4k_frac[i]*100:.1f} ")
        lines.append("".join(row) + "|")
    lines.append("")
    with open(STATS_MD, "w") as f:
        f.write("\n".join(lines))
    return {
        "convention": SUBFREEZE_CONVENTION,
        "n_window_months": 432,
        "base_frac": {"mean": float(base_frac.mean()),
                      "min": float(base_frac.min()),
                      "max": float(base_frac.max())},
        "m4K_frac": {"mean": float(m4k_frac.mean()),
                     "min": float(m4k_frac.min()),
                     "max": float(m4k_frac.max())},
        "p4K_frac": {"mean": float(p4k_frac.mean()),
                     "min": float(p4k_frac.min()),
                     "max": float(p4k_frac.max())},
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # M-2: a stale PASS report must not survive a failed rerun
    if os.path.exists(REPORT):
        os.replace(REPORT, REPORT + ".stale")
    base_sha = sha256(BASE)
    if base_sha != BASE_SHA256_EXPECTED:
        die(f"base sha256 {base_sha} != pinned {BASE_SHA256_EXPECTED}")
    gen_sha = sha256(os.path.realpath(__file__))
    print(f"base: {BASE}\nbase sha256: {base_sha} (pinned OK)")
    print(f"generator sha256: {gen_sha} version {GENERATOR_VERSION}")
    base_struct, base_raw = raw_manifest(BASE)
    report: dict = {"base_file": BASE, "base_sha256": base_sha,
                    "created_utc": utcnow(),
                    "generator_sha256": gen_sha,
                    "generator_version": GENERATOR_VERSION,
                    "adjudication": RULING,
                    "freezing_point_policy": FREEZING_POINT_POLICY}
    for delta in (+4.0, -4.0):
        out = OUT[delta]
        tmp = make_one(delta, base_sha, gen_sha, base_struct)
        # M-2: verify the TEMPORARY file before it replaces the canonical one
        metrics = verify_file(tmp, delta, base_struct, base_raw)
        os.replace(tmp, out)
        final_sha = sha256(out)
        report[f"{delta:+g}K"] = {
            "file": out,
            "sha256": final_sha,
            "perturbation_delta_K": delta,
            "freezing_point_policy": FREEZING_POINT_POLICY,
            "freezing_point_floor_applied": False,
            "freezing_point_floor_K": None,
            **metrics,
            "conservation_check": "PASS",
        }
        print(f"wrote+verified {out}: conservation PASS "
              f"(max dev {metrics['max_abs_deviation_from_delta']:.2e}, "
              f"sha256 {final_sha})")
    report["subfreeze_stats"] = subfreeze_stats(base_struct, base_raw)
    print(f"stats: {STATS_CSV} + {STATS_MD}")
    # M-2: atomic report write, NaN forbidden
    tmp_r = REPORT + ".tmp"
    with open(tmp_r, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_r, REPORT)
    stale = REPORT + ".stale"
    if os.path.exists(stale):
        os.remove(stale)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
