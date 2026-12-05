#!/usr/bin/env python3
"""Synthetic-data self-test for patchlib + build_patches (tests 1-3 of the
work card). Run:  python3 sst_patch/tests/test_patchlib.py
Prints one PASS line per check; exits nonzero on any failure.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sst_patch/
import build_patches as bp  # noqa: E402
import patchlib as pl  # noqa: E402

FAILURES = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


def write_mask(path, mask, lat, lon, var="ocean_mask"):
    with netcdf_file(str(path), "w") as f:
        f.createDimension("lat", lat.size)
        f.createDimension("lon", lon.size)
        v = f.createVariable("lat", "d", ("lat",))
        v[:] = lat
        v = f.createVariable("lon", "d", ("lon",))
        v[:] = lon
        v = f.createVariable(var, "d", ("lat", "lon"))
        v[:] = mask


def land_mask(lat, lon):
    """All-ocean except a rectangular continent 30-45 N, 280-320 E."""
    m = np.ones((lat.size, lon.size))
    m[np.ix_((lat >= 30) & (lat <= 45), (lon >= 280) & (lon <= 320))] = 0.0
    return m


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_shape():
    lat, lon = pl.canonical_grid()
    ocean = np.ones((180, 360))
    p = pl.Patch("t1", -0.5, 100.5, 20.0, 80.0, 2.0)  # center on a grid point
    f = pl.patch_field(p, lat, lon, ocean)
    i, j = 89, 100  # lat -0.5, lon 100.5
    check("1 peak == A exactly", f[i, j] == 2.0, f"{f[i, j]!r}")
    # Half-amplitude distance: quarter of the full width along each axis
    # (cos^2(pi/4) = 1/2); dlat/4 = 5 deg, dlon/4 = 20 deg on the grid.
    check("1 half-amplitude in lat ~ A/2", abs(f[i + 5, j] - 1.0) < 1e-12, f"{f[i + 5, j]!r}")
    check("1 half-amplitude in lon ~ A/2", abs(f[i, j - 20] - 1.0) < 1e-12, f"{f[i, j - 20]!r}")
    check("1 symmetric in lon", f[i, j - 1] == f[i, j + 1])
    # Support boundary: |dphi| == dlat/2 or |dth| == dlon/2 is OUTSIDE (strict).
    check("1 zero at |dphi| == dlat/2", np.all(f[i + 10, :] == 0.0))
    check("1 zero at |dth| == dlon/2", np.all(f[:, j - 40] == 0.0))
    check("1 zero far outside support", np.all(f[:60, :] == 0.0))

    # Dateline: a patch centered at 350 E equals its no-wrap twin at 170 E
    # rolled by 180 columns; the center at -180.5 gives identical bytes to 179.5.
    pw = pl.patch_field(pl.Patch("t1w", 10.5, 350.0, 20.0, 80.0, 2.0), lat, lon, ocean)
    pr = pl.patch_field(pl.Patch("t1r", 10.5, 170.0, 20.0, 80.0, 2.0), lat, lon, ocean)
    check("1 dateline patch == rolled twin", np.array_equal(np.roll(pr, 180, axis=1), pw))
    pa = pl.patch_field(pl.Patch("t1a", 10.5, 179.5, 20.0, 80.0, 2.0), lat, lon, ocean)
    pb = pl.patch_field(pl.Patch("t1b", 10.5, -180.5, 20.0, 80.0, 2.0), lat, lon, ocean)
    check("1 branch-cut centers identical", np.array_equal(pa, pb))
    check("1 dateline support spans the seam", pw[105, 0] > 0.0 and pw[105, 29] > 0.0
          and np.all(pw[:, 30] == 0.0), f"lon 0.5: {pw[105, 0]:.3f}")

    # Land: exact 0.0 everywhere on the continent, also under a patch.
    mask = land_mask(lat, lon)
    fl = pl.patch_field(pl.Patch("t1l", 37.5, 300.5, 20.0, 80.0, 3.0), lat, lon, mask)
    check("1 land exactly 0.0", np.all(fl[mask == 0.0] == 0.0))
    rows = (lat >= 28.5) & (lat <= 29.5)  # ocean rows just south of the continent
    check("1 ocean next to land perturbed", fl[rows, 300].max() > 0.0)
    check("1 field finite", np.isfinite(fl).all())


def test_layout():
    lay = pl.layout_gfmip(amp=2.0)
    check("2 gfmip count == 109", len(lay) == 109, f"got {len(lay)}")
    counts = {rule: len(pl.layout_gfmip(amp=2.0, count_rule=rule))
              for rule in ("floor", "bankers", "round_half_up", "ceil")}
    tie = 9.0 * np.cos(np.deg2rad(60.0))  # 4.5 in exact arithmetic; fp puts it just above
    check("2 count rules floor/round/ceil = 101/109/111",
          counts["floor"] == 101 and counts["round_half_up"] == 109 and counts["ceil"] == 111,
          str(counts) + f"; 9cos(60) = {tie!r}")
    check("2 bankers matches half-up on this libm (tie lands above 4.5)",
          counts["bankers"] == counts["round_half_up"])
    ring = {p: [q.lon_c for q in lay if q.lat_c == p] for p in (0.0, 10.0, 60.0, 80.0)}
    check("2 ring phi=0 lons", np.allclose(sorted(ring[0.0]),
          sorted([(180.0 + 40 * k) % 360 for k in range(9)])))
    check("2 ring phi=10 lons", np.allclose(sorted(ring[10.0]),
          sorted([(200.0 + 40 * k) % 360 for k in range(9)])))
    sp60 = 40.0 / np.cos(np.deg2rad(60.0))
    check("2 ring phi=60 lons", np.allclose(sorted(ring[60.0]),
          sorted([(180.0 + k * sp60) % 360 for k in range(5)])))
    spacing80 = 40.0 / np.cos(np.deg2rad(80.0))
    check("2 ring phi=80 lons", np.allclose(sorted(ring[80.0]),
          sorted([(180.0 + k * spacing80) % 360 for k in range(2)])), str(sorted(ring[80.0])))
    check("2 widths at 40N", lay and all(
        abs(q.dlat_full - 20.0) < 1e-12 and abs(q.dlon_full - 80.0 / np.cos(np.deg2rad(40.0))) < 1e-12
        for q in lay if q.lat_c == 40.0))
    check("2 widths near equator", all(q.dlon_full == 80.0 for q in lay if abs(q.lat_c) <= 30.0))
    check("2 amps assigned", all(q.amp == 2.0 for q in lay))

    tmp = tempfile.mkdtemp(prefix="_tmp_layout_", dir=HERE)
    try:
        csv_path = Path(tmp) / "layout.csv"
        csv_path.write_text("id,lat_c,lon_c,dlat_full,dlon_full\n"
                            "bar1,10.25,190.5,20,80\nbar2,-40.0,0.0,30,120\n")
        csv_lay = pl.layout_from_csv(csv_path, amp=-2.0)
        check("2 csv layout roundtrip",
              [(p.id, p.lat_c, p.lon_c, p.dlat_full, p.dlon_full, p.amp) for p in csv_lay]
              == [("bar1", 10.25, 190.5, 20.0, 80.0, -2.0),
                  ("bar2", -40.0, 0.0, 30.0, 120.0, -2.0)])
    finally:
        shutil.rmtree(tmp)


def test_build():
    lat, lon = pl.canonical_grid()
    mask = land_mask(lat, lon)
    layout = [("b01", -0.5, 100.5, 20.0, 80.0),   # open ocean
              ("b02", 10.5, 350.0, 20.0, 80.0),   # dateline
              ("b03", 37.5, 300.5, 20.0, 80.0)]   # straddles the continent
    tmp = tempfile.mkdtemp(prefix="_tmp_build_", dir=HERE)
    tmp2 = tempfile.mkdtemp(prefix="_tmp_build2_", dir=HERE)
    try:
        mask_path = Path(tmp) / "mask.nc"
        write_mask(mask_path, mask, lat, lon)
        csv_path = Path(tmp) / "layout.csv"
        csv_path.write_text("id,lat_c,lon_c,dlat_full,dlon_full\n"
                            + "\n".join(f"{i},{a},{b},{c},{d}" for i, a, b, c, d in layout) + "\n")
        m = bp.build(("csv", str(csv_path)), [2.0], str(mask_path), "ocean_mask",
                     str(Path(tmp) / "out"))

        out = Path(tmp) / "out"
        recs = m["files"]
        check("3 manifest counts", len(recs) == 3
              and len(list(out.glob("dsst_*.nc"))) == 3
              and len((out / "manifest.csv").read_text().splitlines()) == 4)
        # Roundtrip: byte-value identity with a freshly computed field.
        p = pl.Patch("b01", -0.5, 100.5, 20.0, 80.0, 2.0)
        field = pl.patch_field(p, lat, lon, mask)
        back, blat, blon = pl.read_patch_nc(out / "dsst_b01_A+2K.nc")
        check("3 netcdf roundtrip exact", np.array_equal(back, field))
        check("3 coords == mask coords exactly",
              np.array_equal(blat, lat) and np.array_equal(blon, lon))
        # The sampler's own checks (posttrain_eval_call.py:303-306).
        with netcdf_file(str(out / "dsst_b01_A+2K.nc"), "r", mmap=False) as f:
            check("3 sampler contract (dsst, float64, shape, land 0, finite)",
                  "dsst" in f.variables
                  and f.variables["dsst"].typecode() == "d"
                  and f.variables["dsst"][:].shape == (180, 360)
                  and np.all(back[mask == 0.0] == 0.0)
                  and np.isfinite(back).all())
        # Manifest stats recomputed by hand.
        mean, rms_uw, rms_aw, mx = pl.patch_stats(field, lat, mask)
        r0 = next(r for r in recs if r["patch_id"] == "b01")
        check("3 manifest stats match recomputation",
              r0["sha256"] == sha(out / "dsst_b01_A+2K.nc")
              and r0["ocean_mean_dsst_K"] == mean
              and r0["ocean_rms_unweighted_K"] == rms_uw
              and r0["max_abs_K"] == mx)
        w = np.broadcast_to(pl.area_weights(lat)[:, None], field.shape)
        manual = float((w * field)[mask == 1.0].sum() / w[mask == 1.0].sum())
        check("3 <dSST> denominator is all-ocean a_tot", mean == manual,
              f"{mean:.6f} == {manual:.6f}")

        # Determinism: same inputs into a fresh dir -> identical sha256 per file.
        bp.build(("csv", str(csv_path)), [2.0], str(mask_path), "ocean_mask", str(tmp2))
        shas1 = {r["filename"]: r["sha256"] for r in recs}
        shas2 = {r["filename"]: r["sha256"] for r in json.loads(
            (Path(tmp2) / "manifest.json").read_text())["files"]}
        check("3 rebuild gives identical sha256", shas1 == shas2, str(shas1))

        # Refusal to overwrite.
        try:
            bp.build(("csv", str(csv_path)), [2.0], str(mask_path), "ocean_mask",
                     str(Path(tmp) / "out"))
            check("3 refuses to overwrite existing files", False)
        except SystemExit as e:
            check("3 refuses to overwrite existing files", "refusing" in str(e), str(e)[:60])
    finally:
        shutil.rmtree(tmp)
        shutil.rmtree(tmp2)


def main():
    test_shape()
    test_layout()
    test_build()
    print(f"\n{'ALL PASS' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
