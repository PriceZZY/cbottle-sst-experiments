#!/usr/bin/env python3
"""Synthetic-data self-test for runner_core v2 (time table, seeds, units,
window / base state, integrals, unit files, identity, run manifest, config).
Run:  python3 sst_patch/tests/test_runner_core.py
Prints one PASS line per check; exits nonzero on any failure.
"""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sst_patch/
import runner_core as rc  # noqa: E402

FAILURES = []
TOTAL = 0


def check(name, cond, info=""):
    global TOTAL
    TOTAL += 1
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


def raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
        return None
    except Exception as e:
        return e


def synth_time_axis(y0=1940, y1=2022):
    """PCMDI-style mid-month datetimes: month_start + half the month."""
    out = []
    y, m = y0, 1
    while (y, m) <= (y1, 12):
        start = datetime(y, m, 1)
        nxt = datetime(y + 1, 1, 1) if m == 12 else datetime(y, m + 1, 1)
        mid = start + timedelta(days=(nxt - start).days / 2.0)
        out.append(np.datetime64(mid, "ns"))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return np.array(out)


# ------------------------------------------------------------------ 1 time table
def test_time_table():
    ts, months, nb = 20260920, [1, 2], 6
    t6 = rc.time_table(ts, months, nb)
    check("1 deterministic", t6 == rc.time_table(ts, months, nb))
    check("1 keys are the configured months", sorted(t6) == [1, 2])
    ok_bins = ok_month = ok_hour = ok_whole = True
    for m, blocks in t6.items():
        for b, isos in enumerate(blocks):
            if len(isos) != 4:
                ok_bins = False
            for k, iso in enumerate(isos):
                t = datetime.fromisoformat(iso)
                if t.hour // 6 != k:                       # one sample per 6-h bin
                    ok_bins = False
                if t.month != m or t.year != rc.CARRIER_YEAR:
                    ok_month = False
                if t.minute or t.second or t.microsecond:   # whole hours
                    ok_whole = False
    check("1 each block: 4 times, one per 6-hour bin (k-th in bin k)", ok_bins)
    check("1 all times inside their carrier-year month", ok_month)
    check("1 whole hours only", ok_whole)
    check("1 prefix stable: n_blocks 4 table is the 8-table prefix",
          rc.time_table(ts, months, 4) == {m: rc.time_table(ts, months, 8)[m][:4]
                                           for m in months})
    flat = [iso for blocks in t6.values() for blk in blocks for iso in blk]
    check("1 no duplicate times within a month",
          len(flat) == len(set(flat)), f"{len(flat)} times")
    check("1 n_blocks 168 works in February",
          len(rc.time_table(ts, [2], 168)[2]) == 168)
    e = raises(rc.time_table, ts, [2], 169)
    check("1 n_blocks 169 in February raises", isinstance(e, ValueError), repr(e))
    # hand-computed first candidate of (month 1, bin 0): min sha256 over the
    # 186 candidates, exactly the interface formula
    cands = rc.bin_candidates(rc.CARRIER_YEAR, 1, 0)
    want = min(cands, key=lambda iso: rc._bin_rank(ts, 1, 0, iso))
    check("1 first block of month 1 bin 0 matches the hand-sorted minimum",
          t6[1][0][0] == want, f"{t6[1][0][0]} == {want}")
    doc = rc.time_table_doc(ts, months, nb)
    check("1 doc shape: algorithm, time_seed, 'MM' keys",
          doc["algorithm"] == rc.TIME_ALGO and doc["time_seed"] == ts
          and sorted(doc["times"]) == ["01", "02"]
          and doc["times"]["01"] == t6[1])


# ----------------------------------------------------------------------- 2 seeds
def test_seeds():
    s = rc.unit_seeds(20260919, 3, 7)
    check("2 formula seed_k = base + 10000*m + 10*b + k",
          s.tolist() == [20260919 + 30000 + 70 + k for k in range(4)], str(s.tolist()))
    check("2 the 4 samples of a unit have distinct seeds", len(set(s.tolist())) == 4)
    seeds = [int(x) for m in range(1, 13) for b in range(168)
             for x in rc.unit_seeds(20260919, m, b)]
    check("2 12 months x 168 blocks x 4: no collisions", len(set(seeds)) == len(seeds),
          f"{len(seeds)} seeds")
    check("2 independent of condition (no cond argument)",
          "cond" not in rc.unit_seeds.__code__.co_varnames[:rc.unit_seeds.__code__.co_argcount])


# ----------------------------------------------------------- 3 build_units / partition
def test_units_partition():
    cfg = {"months": [1, 2], "n_blocks": 3, "block_size": 4, "seed_base": 100,
           "time_seed": 42, "base_state": {"kind": "climatology",
                                           "clim_years": [2000, 2001]}}
    cond_ids = ["base", "p_w", "p_c"]
    units = rc.build_units(cfg, cond_ids)
    check("3 unit count 3 cond x 2 months x 3 blocks", len(units) == 18)
    keys = [(u["block"], u["month"], cond_ids.index(u["cond_id"])) for u in units]
    check("3 sorted by (block, month, condition order)", keys == sorted(keys))
    sig = [(u["cond_id"], u["month"], u["block"]) for u in units]
    for w in range(1, 9):
        parts = [rc.partition(units, k, w) for k in range(w)]
        union_sig = [(u["cond_id"], u["month"], u["block"])
                     for p in parts for u in p]
        sets = [frozenset((u["cond_id"], u["month"], u["block"]) for u in p)
                for p in parts]
        ok = sorted(union_sig) == sorted(sig) and len(union_sig) == len(units)
        ok = ok and all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:])
        check(f"3 partition W={w}: union == all, pairwise disjoint", ok)
    tbl = rc.time_table(42, [1, 2], 3)
    u_b1 = next(u for u in units if u["block"] == 1 and u["month"] == 1
                and u["cond_id"] == "base")
    check("3 block times come from the time table in bin order",
          u_b1["times_iso"] == tbl[1][1]
          and [t.isoformat() for t in u_b1["times"]] == tbl[1][1])
    check("3 sample_index = block*4 + k and hour_bin = k",
          u_b1["sample_index"].tolist() == [4, 5, 6, 7]
          and u_b1["hour_bin"].tolist() == [0, 1, 2, 3])
    check("3 seeds follow unit_seeds",
          all(np.array_equal(u["seeds"], rc.unit_seeds(100, u["month"], u["block"]))
              for u in units))


# ------------------------------------------------- 4 window indices / base window
def test_window_base():
    tv = synth_time_axis()
    idx = rc.window_indices(tv, 2001)
    want = [(2000, 12)] + [(2001, m) for m in range(1, 13)] + [(2002, 1)]
    got = [(int(tv[i].astype("datetime64[M]").astype("int64") // 12 + 1970),
            int(tv[i].astype("datetime64[M]").astype("int64") % 12 + 1)) for i in idx]
    check("4 window_indices(2001) -> [Y-1 Dec, Y Jan..Dec, Y+1 Jan] x 14",
          idx.shape == (14,) and got == want, str(got[:3]) + "..." + str(got[-2:]))
    e40 = raises(rc.window_indices, tv, 1940)
    e22 = raises(rc.window_indices, tv, 2022)
    check("4 year 1940 raises", isinstance(e40, ValueError), repr(e40))
    check("4 year 2022 raises", isinstance(e22, ValueError), repr(e22))

    # actual base state: values from the source year, carrier slots stay 2001
    vals = np.arange(tv.size, dtype="float32")[:, None, None] \
        * np.ones((1, 4, 6), dtype="float32")
    cfg = {"base_state": {"kind": "actual", "sst_year": 1997}}
    w = rc.base_window(cfg, vals, tv)
    check("4 actual: window == source-year values in window order",
          np.array_equal(w, vals[rc.window_indices(tv, 1997)].astype("float32")))
    check("4 actual: window shape/dtype", w.shape == (14, 4, 6)
          and w.dtype == np.float32)
    # climatology: calendar months [12, 1..12, 1] of the y0..y1 mean
    cfg = {"base_state": {"kind": "climatology", "clim_years": [1990, 1999]}}
    years = np.repeat(np.arange(1940, 1940 + tv.size // 12), 12)
    vals2 = (years * 100.0)[:, None, None] * np.ones((1, 4, 6))
    w2 = rc.base_window(cfg, vals2, tv)
    mean_year = 1994.5
    want2 = np.stack([(mean_year * 100.0) * np.ones((4, 6))] * 14)
    check("4 climatology: window == mean-year values for all 14 slices",
          np.allclose(w2, want2.astype("float32")))


# ------------------------------------------------------------------ 5 climatology
def test_climatology():
    tv = synth_time_axis()
    spatial = np.arange(24, dtype="float64").reshape(4, 6)
    years = np.repeat(np.arange(1940, 1940 + tv.size // 12), 12)
    months = np.tile(np.arange(1, 13), tv.size // 12)
    vals = (years + months / 100.0)[:, None, None] + spatial[None]
    clim = rc.climatology(vals, tv, 1971, 2020)
    mean_years = np.arange(1971, 2021).mean()
    worst = 0.0
    for m in range(1, 13):
        want = mean_years + m / 100.0 + spatial
        worst = max(worst, float(np.abs(clim[m - 1] - want).max()))
    check("5 climatology == analytic mean(years) + month/100 + spatial",
          clim.shape == (12, 4, 6) and worst <= 1e-9, f"max dev {worst:.2e}")
    short_tv = tv[(tv >= np.datetime64("1971-01-01", "M"))
                  & (tv <= np.datetime64("1972-12-31", "M"))]
    e = raises(rc.climatology, vals, short_tv, 1970, 1971)
    check("5 missing year in range raises", isinstance(e, ValueError), repr(e))


# ------------------------------------------------------------------ 6 interp_linear
def test_interp_linear():
    wt = np.array(["2001-01-01T00", "2001-01-02T00", "2001-01-03T00"],
                  dtype="datetime64[ns]")
    wv = np.array([0.0, 10.0, 30.0])
    ts = [datetime(2001, 1, 1, 12), datetime(2001, 1, 2, 6)]
    out = rc.interp_linear(wt, wv, ts)
    check("6 hand-computed 1-D", out.shape == (2,) and
          np.allclose(out, [5.0, 15.0]), str(out))
    wv2 = np.stack([wv, wv * 10.0], axis=1)
    out2 = rc.interp_linear(wt, wv2, ts)
    check("6 2-D window", out2.shape == (2, 2) and
          np.allclose(out2, [[5.0, 50.0], [15.0, 150.0]]), str(out2))
    edge = rc.interp_linear(wt, wv, [datetime(2001, 1, 1), datetime(2001, 1, 3)])
    check("6 endpoints allowed", np.array_equal(edge, [0.0, 30.0]), str(edge))
    check("6 before window raises",
          raises(rc.interp_linear, wt, wv, [datetime(2000, 12, 31, 23)]) is not None)
    check("6 after window raises",
          raises(rc.interp_linear, wt, wv, [datetime(2001, 1, 3, 1)]) is not None)
    out32 = rc.interp_linear(wt, np.array([0.0, 10.0, 30.0], "float32"), ts)
    check("6 float64 output", out32.dtype == np.float64)


# -------------------------------------------------------------------- 7 integrals
def test_integrals():
    lat, lon = rc.pl.canonical_grid()
    areas = rc.cell_areas_km2(lat, lon)
    check("7 exact cell areas sum to 4*pi*R^2 over the whole grid",
          abs(areas.sum() - 4 * np.pi * rc.R_EARTH_KM ** 2)
          <= 1e-6 * 4 * np.pi * rc.R_EARTH_KM ** 2,
          f"sum {areas.sum():.6e} vs {4 * np.pi * rc.R_EARTH_KM ** 2:.6e} km^2")
    mask = np.zeros((180, 360))
    mask[60:120, :] = 1.0                      # tropics-wide ocean
    onek = 1.0 * mask
    integ = rc.integral_1deg_K_km2(onek, lat, lon)
    frac = areas[mask == 1.0].sum() / areas.sum()
    check("7 all-ocean 1 K field -> 4*pi*R^2 * ocean area fraction",
          abs(integ - 4 * np.pi * rc.R_EARTH_KM ** 2 * frac) <= 1e-6 * abs(integ),
          f"{integ:.6e} K km^2 (fraction {frac:.4f})")
    check("7 negative field -> exactly negated integral",
          rc.integral_1deg_K_km2(-onek, lat, lon) == -integ)


# ------------------------------------------------------------------- 8 check_out_root
def test_check_out_root():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_outr_"))
    try:
        prefix = tmp / "prefix"
        sibling = tmp / "prefix2"
        outside = tmp / "outside"
        for d in (prefix, sibling, outside):
            d.mkdir()
        (prefix / "run").mkdir(parents=True)
        real = os.path.realpath(prefix)
        check("8 accepts path below prefix",
              rc.check_out_root(str(prefix / "run" / "x"), str(prefix))
              == os.path.realpath(prefix / "run" / "x"))
        check("8 rejects prefix itself",
              raises(rc.check_out_root, str(prefix), str(prefix)) is not None)
        check("8 rejects sibling directory",
              raises(rc.check_out_root, str(sibling / "x"), str(prefix)) is not None)
        check("8 rejects .. escape",
              raises(rc.check_out_root, str(prefix / ".." / "prefix2" / "x"),
                     str(prefix)) is not None)
        link = prefix / "evil"
        os.symlink(str(outside), str(link))
        check("8 rejects symlink escape",
              raises(rc.check_out_root, str(link / "x"), str(prefix)) is not None)
        check("8 default prefix is the <user> root",
              rc.ALLOWED_PREFIX == "$CBOTTLE_DATA/"
              and raises(rc.check_out_root, "$CBOTTLE_DATA2/x") is not None
              and rc.check_out_root("$CBOTTLE_DATA/sst_patch_runs/a")
              == "$CBOTTLE_DATA/sst_patch_runs/a")
    finally:
        shutil.rmtree(tmp)


# --------------------------------------------------------------------- 9 unit files
def test_unit_files():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_unit_", dir=HERE))
    try:
        path = str(tmp / "units" / "base" / "m01" / "b000.npz")
        fields = np.arange(4 * 3 * rc.N_HPX, dtype="float64").reshape(
            4, 3, rc.N_HPX).astype("float32") / rc.N_HPX
        arrays = {
            "fields": fields,
            "variables": np.array(["t850", "tpf", "sst"], dtype="<U16"),
            "times": np.array(["2001-01-02T03:00:00", "2001-01-17T09:00:00",
                               "2001-01-22T15:00:00", "2001-01-28T21:00:00"],
                              dtype="<U19"),
            "sample_index": np.array([0, 1, 2, 3], dtype="int64"),
            "hour_bin": np.array([0, 1, 2, 3], dtype="int64"),
            "seeds": np.array([11, 12, 13, 14], dtype="int64"),
            "cond_id": np.array("base", dtype="<U64"),
            "month": np.int64(1), "block": np.int64(0),
            "identity_sha256": np.array("a" * 64, dtype="<U64"),
            "config_sha256": np.array("c" * 64, dtype="<U64"),
            "dsst_sha256": np.array("", dtype="<U64"),
            "base_window_sha256": np.array("b" * 64, dtype="<U64"),
            "wall_s": np.float64(1.5)}
        rc.write_unit(path, arrays, worker=3)
        back = rc.read_unit(path)
        check("9 write -> read bitwise identical",
              all(np.array_equal(back[k], arrays[k]) for k in arrays)
              and set(back) == set(arrays))
        expected = {"cond_id": "base", "month": 1, "block": 0,
                    "seeds": [11, 12, 13, 14],
                    "times": [datetime(2001, 1, 2, 3), datetime(2001, 1, 17, 9),
                              datetime(2001, 1, 22, 15), datetime(2001, 1, 28, 21)],
                    "sample_index": [0, 1, 2, 3], "hour_bin": [0, 1, 2, 3],
                    "identity_sha256": "a" * 64, "dsst_sha256": "",
                    "base_window_sha256": "b" * 64,
                    "variables": ["t850", "tpf", "sst"], "block_size": 4,
                    "config_history_sha256": {"c" * 64, "d" * 64}}
        ok, reason = rc.validate_unit(path, expected)
        check("9 validate ok (config_sha256 'c'*64 in history)", ok, reason)
        check("9 wrong identity -> invalid",
              rc.validate_unit(path, dict(expected, identity_sha256="9" * 64))[0]
              is False)
        check("9 wrong seeds -> invalid",
              rc.validate_unit(path, dict(expected, seeds=[11, 12, 13, 99]))[0] is False)
        check("9 wrong hour_bin -> invalid",
              rc.validate_unit(path, dict(expected, hour_bin=[0, 1, 2, 0]))[0] is False)
        # R7b #5: config_sha256 is judged — dtype/format/membership; it may be
        # any registered snapshot (not necessarily this launch's).
        check("9 config_sha256 of another registered snapshot -> valid",
              rc.validate_unit(path, expected)[0]
              and arrays["config_sha256"] != np.array("d" * 64, dtype="<U64")
              and "d" * 64 in expected["config_history_sha256"])
        ok, reason = rc.validate_unit(path, dict(expected, config_history_sha256=None))
        check("9 expected without config_history_sha256 -> invalid",
              not ok and "config_history_sha256" in reason, reason)
        for i, (name, mutate) in enumerate([
                ("float array [NaN, Inf]", lambda a: a.update(
                    config_sha256=np.array([np.nan, np.inf], dtype="float64"))),
                ("not hexadecimal", lambda a: a.update(
                    config_sha256=np.array("z" * 64, dtype="<U64"))),
                ("wrong length", lambda a: a.update(
                    config_sha256=np.array("c" * 63, dtype="<U64"))),
                ("unregistered snapshot", lambda a: a.update(
                    config_sha256=np.array("e" * 64, dtype="<U64"))),
                ("1-element shape", lambda a: a.update(
                    config_sha256=np.array(["c" * 64], dtype="<U64")))]):
            a = dict(arrays)
            mutate(a)
            p = str(tmp / "units" / "badcs" / f"m{i:02d}" / "b000.npz")
            rc.write_unit(p, a, 0)
            ok, reason = rc.validate_unit(p, expected)
            check(f"9 config_sha256 {name} -> invalid",
                  not ok and "config_sha256" in reason, reason)
        # crashed write: only the tmp file exists
        tmpfile = str(tmp / "units" / "base" / "m02" / "b001.npz.tmp.w1")
        os.makedirs(os.path.dirname(tmpfile), exist_ok=True)
        with open(tmpfile, "wb") as f:
            f.write(b"PK\x03\x04partial")
        final = str(tmp / "units" / "base" / "m02" / "b001.npz")
        check("9 crashed write: final missing",
              not os.path.exists(final)
              and rc.validate_unit(final, expected)[0] is False)
        trunc = str(tmp / "units" / "base" / "m03" / "b000.npz")
        os.makedirs(os.path.dirname(trunc), exist_ok=True)
        with open(path, "rb") as f:
            blob = f.read()
        with open(trunc, "wb") as f:
            f.write(blob[:len(blob) // 2])
        check("9 truncated file -> invalid",
              rc.validate_unit(trunc, expected)[0] is False)
        junk = str(tmp / "units" / "base" / "m04" / "b000.npz")
        os.makedirs(os.path.dirname(junk), exist_ok=True)
        with open(junk, "wb") as f:
            f.write(b"not a zip at all")
        check("9 garbage file -> invalid",
              rc.validate_unit(junk, expected)[0] is False)
        check("9 refuse overwrite",
              raises(rc.write_unit, path, arrays, 0) is not None)
        check("9 tmp-only path not valid",
              rc.validate_unit(tmpfile.replace(".tmp.w1", ""), expected)[0] is False)

        # R7 #5: dtype/shape-strict validation — the audit's counterexamples
        # (float seeds, month = 1.9, block = 0.9, NaN wall_s) must be invalid,
        # never rescued by int() truncation or NaN-tolerant compares.
        bad_cases = [
            ("float seeds", lambda a: a.update(
                seeds=np.array([11.0, 12.0, 13.0, 14.0], dtype="float64"))),
            ("month 1.9 (float)", lambda a: a.update(month=np.float64(1.9))),
            ("month 1.0 (float, would truncate equal)",
             lambda a: a.update(month=np.float64(1.0))),
            ("block 0.9 (float)", lambda a: a.update(block=np.float64(0.9))),
            ("block shape (1,)", lambda a: a.update(
                block=np.array([0], dtype="int64"))),
            ("NaN wall_s", lambda a: a.update(wall_s=np.float64("nan"))),
            ("inf wall_s", lambda a: a.update(wall_s=np.float64("inf"))),
            ("negative wall_s", lambda a: a.update(wall_s=np.float64(-0.5))),
            ("float32 wall_s", lambda a: a.update(wall_s=np.float32(1.5))),
            ("int variables", lambda a: a.update(
                variables=np.array([1, 2, 3], dtype="int64"))),
            ("cond_id float", lambda a: a.update(
                cond_id=np.float64(1.0))),
            ("seeds shape (4, 1)", lambda a: a.update(
                seeds=np.array([[11], [12], [13], [14]], dtype="int64"))),
        ]
        for i, (name, mutate) in enumerate(bad_cases):
            a = dict(arrays)
            mutate(a)
            p = str(tmp / "units" / "bad" / f"m{i:02d}" / "b000.npz")
            rc.write_unit(p, a, 0)
            ok, reason = rc.validate_unit(p, expected)
            check(f"9 {name} -> invalid, reason names the key",
                  not ok and any(k in reason for k in
                                 ("seeds", "month", "block", "wall_s",
                                  "variables", "cond_id", "dtype", "shape")),
                  reason)
        # quarantine keeps the bytes and lands under units_quarantine/
        src = str(tmp / "units" / "bad" / "m00" / "b000.npz")
        dest = rc.quarantine_unit(str(tmp), src, "20260919T000000Z")
        check("9 quarantine moves the file under units_quarantine/<rel>.<utc>",
              dest == os.path.join(str(tmp), "units_quarantine", "units", "bad",
                                   "m00", "b000.npz.20260919T000000Z")
              and not os.path.exists(src)
              and open(dest, "rb").read()[:4] == b"PK\x03\x04")
        check("9 unit_identity reads the stored identity, None for garbage",
              rc.unit_identity(path) == "a" * 64
              and rc.unit_identity(junk) is None)
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------------------------------ 10 nvidia-smi
def test_parse_smi():
    text = "0, 325, 0\n1, 512, 2\n2, 40960, 97\n"
    check("10 sample parse", rc.parse_nvidia_smi(text)
          == [(0, 325, 0.0), (1, 512, 2.0), (2, 40960, 97.0)])
    check("10 extra spaces / blank lines",
          rc.parse_nvidia_smi(" 3,  1234 , 5 \n\n") == [(3, 1234, 5.0)])
    check("10 bad line raises", raises(rc.parse_nvidia_smi, "0, 1").__class__
          is ValueError)


# ------------------------------------------------------------------- 11 load_config
def valid_cfg_dict():
    return {
        "run_name": "t", "out_root": "/x/y/z", "modality": "ERA5",
        "base_state": {"kind": "climatology", "clim_years": [1971, 2020]},
        "months": [1, 2], "n_blocks": 2, "block_size": 4, "seed_base": 7,
        "time_seed": 8,
        "variables": ["t850", "tpf"],
        "inputs": {"ocean_mask_nc": "/x/mask.nc", "layout_csv": "/x/layout.csv",
                   "geometry": "/x/geom.npz", "hpx_ocean_mask": "/x/hpx.npz"},
        "conditions": {"patch_manifest": "/x/manifest.json", "patch_ids": None,
                       "extra_manifest": None, "extra_ids": None},
        "sampler": {"sampler_steps": 18, "sigma_max": 200.0}}


def write_cfg(tmp, cfg, name="cfg.json"):
    p = Path(tmp) / name
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return str(p)


def test_load_config():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_cfg_", dir=HERE))
    try:
        cfg = rc.load_config(write_cfg(tmp, valid_cfg_dict()))
        check("11 valid config loads", cfg["n_blocks"] == 2)
        c = valid_cfg_dict(); c["surprise"] = 1
        e = raises(rc.load_config, write_cfg(tmp, c, "unknown_top.json"))
        check("11 unknown top-level key",
              isinstance(e, ValueError) and "top level" in str(e) and "surprise" in str(e),
              str(e))
        c = valid_cfg_dict(); c["base_state"]["carrier_year"] = 2001
        e = raises(rc.load_config, write_cfg(tmp, c, "carrier.json"))
        check("11 carrier_year key refused with the fixed-2001 message",
              isinstance(e, ValueError) and "carrier_year" in str(e)
              and "2001" in str(e), str(e))
        for name, mutate in [
                ("block_size_3", lambda c: c.update(block_size=3)),
                ("nblocks_169", lambda c: c.update(n_blocks=169)),
                ("nblocks_0", lambda c: c.update(n_blocks=0)),
                ("no_time_seed", lambda c: c.pop("time_seed")),
                ("actual_1940", lambda c: c.update(
                    base_state={"kind": "actual", "sst_year": 1940})),
                ("actual_2022", lambda c: c.update(
                    base_state={"kind": "actual", "sst_year": 2022})),
                ("clim_bad_order", lambda c: c.update(
                    base_state={"kind": "climatology", "clim_years": [2020, 1971]})),
                ("inputs_missing_geometry", lambda c: c["inputs"].pop("geometry")),
                ("extra_ids_no_manifest", lambda c: c["conditions"].update(
                    extra_ids=["zero"])),
                ("months_dup", lambda c: c.update(months=[1, 1])),
                ("vars_dup", lambda c: c.update(variables=["a", "a"])),
                ("missing_sampler", lambda c: c.pop("sampler"))]:
            c = valid_cfg_dict()
            mutate(c)
            e = raises(rc.load_config, write_cfg(tmp, c, f"{name}.json"))
            check(f"11 {name} rejected", isinstance(e, ValueError), str(e))
        c = valid_cfg_dict(); c.update(
            base_state={"kind": "actual", "sst_year": 1997})
        check("11 boundary actual sst_year 1997 loads",
              rc.load_config(write_cfg(tmp, c, "actual_ok.json"))
              ["base_state"]["sst_year"] == 1997)
        # every shipped v2 config must load as-is
        shipped = ["smoke.json", "main.json", "diag_icon.json",
                   "diag_actual_1997.json", "diag_actual_1999.json"]
        for name in shipped:
            p = HERE.parent / "configs" / name
            e = raises(rc.load_config, str(p))
            check(f"11 configs/{name} loads", e is None, repr(e))
        spec = json.loads((HERE.parent / "configs" / "extras_spec_v1.json").read_text())
        check("11 extras_spec_v1.json: 9 conditions, ids unique, kinds valid",
              len(spec) == 9
              and len({s["cond_id"] for s in spec}) == 9
              and all(s["kind"] in ("zero", "uniform", "patch_amp", "patch_sum")
                      for s in spec))
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------------------------------- 12 identity
def fake_facts():
    return {"checkpoints": [{"name": "c1", "bytes": 10, "sha256": "1" * 64},
                            {"name": "c2", "bytes": 20, "sha256": "2" * 64},
                            {"name": "c3", "bytes": 30, "sha256": "3" * 64}],
            "amip_midmonth_sst_sha256": "4" * 64,
            "versions": {"python": "3.12", "torch": "2.10", "earth2studio": "0.14.0a0",
                         "cbottle": None, "numpy": "1.26.4", "xarray": "2026.2.0"},
            "input_sha256": {k: f"{i}" + "0" * 63 for i, k in enumerate(rc.INPUT_KEYS)},
            "code_sha256": {"runner_core.py": "5" * 64, "run_worker.py": "6" * 64},
            "base_window_sha256": "7" * 64}


def test_identity():
    cfg = valid_cfg_dict()
    facts = fake_facts()
    payload = rc.identity_payload(cfg, facts)
    sha = rc.payload_sha256(payload)
    check("12 sha stable under key reordering",
          sha == rc.sha256_bytes(rc.canonical_json(dict(reversed(list(payload.items()))))
                                 .encode()))
    check("12 payload has all INTERFACE §4 fields",
          set(payload) == {"amip_midmonth_sst_sha256", "base_state",
                           "base_window_sha256", "block_size", "carrier_year",
                           "checkpoints", "code_sha256", "input_sha256",
                           "modality", "months", "sampling_path", "seed_algorithm",
                           "seed_base", "sigma_max", "sampler_steps",
                           "time_algorithm", "time_seed", "variables", "versions"})
    check("12 n_blocks and conditions excluded",
          "n_blocks" not in payload and "conditions" not in payload)
    check("12 changing n_blocks leaves the identity unchanged",
          rc.identity_payload(dict(cfg, n_blocks=99), facts) == payload)
    for mutate, want_field in [
            (lambda f: f["checkpoints"][0].update(sha256="9" * 64), "checkpoints"),
            (lambda f: f["versions"].update(torch="2.11"), "versions.torch"),
            (lambda f: f.update(base_window_sha256="8" * 64), "base_window_sha256"),
            (lambda f: f["code_sha256"].update({"run_worker.py": "0" * 64}),
             "code_sha256.run_worker.py"),
            (lambda f: f["input_sha256"].update({"geometry": "0" * 64}),
             "input_sha256.geometry")]:
        f2 = json.loads(json.dumps(facts))
        mutate(f2)
        diff = rc.identity_diff(payload, rc.identity_payload(cfg, f2))
        check(f"12 {want_field} change -> identity_diff names it",
              want_field in diff, str(diff))
    diff = rc.identity_diff(payload, rc.identity_payload(
        dict(cfg, modality="ICON"), facts))
    check("12 modality change -> diff names 'modality'", diff == ["modality"], str(diff))
    check("12 identical payloads -> empty diff",
          rc.identity_diff(payload, rc.identity_payload(cfg, fake_facts())) == [])

    tmp = Path(tempfile.mkdtemp(prefix="_tmp_ident_", dir=HERE))
    try:
        out_root = str(tmp)
        rc.write_identity(out_root, payload)
        stored = rc.read_identity(out_root)
        check("12 write/read roundtrip, self-consistent",
              stored["identity_sha256"] == sha
              and rc.identity_file_problems(stored) == [])
        check("12 worker gate: matching payload -> no problems",
              rw_identity_problems_stub(out_root, payload) == [])
        bad = json.loads(json.dumps(payload))
        bad["versions"]["numpy"] = "2.5.2"
        probs = rw_identity_problems_stub(out_root, bad)
        check("12 worker gate: mismatch -> problem naming versions.numpy",
              any("versions.numpy" in p for p in probs), str(probs))
        corrupt = dict(stored, identity_sha256="0" * 64)
        check("12 corrupted identity file detected",
              rc.identity_file_problems(corrupt) != [])
        check("12 refuse to overwrite identity file",
              raises(rc.write_identity, out_root, payload) is not None)
    finally:
        shutil.rmtree(tmp)


def rw_identity_problems_stub(out_root, payload):
    """The worker-side check (run_worker.identity_problems) driven directly."""
    import run_worker as rw
    return rw.identity_problems(out_root, payload)


# ------------------------------------------------------------- 13 run manifest
def fake_conds():
    return [{"cond_id": "base", "kind": "base", "amp": None},
            {"cond_id": "p_w", "kind": "patch", "amp": 2.0},
            {"cond_id": "p_c", "kind": "patch", "amp": -2.0}]


def test_manifest_rules():
    cfg = valid_cfg_dict()
    conds = fake_conds()
    stored = rc.build_manifest_core(cfg, "f" * 64, conds, "a" * 64)
    # grow blocks
    problems, merged = rc.manifest_append_ok(
        stored, rc.build_manifest_core(dict(cfg, n_blocks=8), "e" * 64, conds, "a" * 64))
    check("13 grow n_blocks ok (config bytes may change)",
          problems == [] and merged["n_blocks"] == 8, str(problems))
    # add a condition
    conds2 = conds + [{"cond_id": "zero", "kind": "zero", "amp": 0.0}]
    problems, merged = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, conds2, "a" * 64))
    check("13 add condition ok", problems == [] and
          [c["cond_id"] for c in merged["conditions"]] == ["base", "p_w", "p_c", "zero"]
          and merged["units_expected"] == 4 * 2 * 2, str(problems))
    # shrink blocks
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(dict(cfg, n_blocks=1), "e" * 64, conds, "a" * 64))
    check("13 shrink n_blocks refused", any("n_blocks" in p for p in problems),
          str(problems))
    # drop a condition
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, conds[:2], "a" * 64))
    check("13 drop condition refused", any("dropped" in p for p in problems),
          str(problems))
    # change an existing record
    changed = json.loads(json.dumps(conds))
    changed[1]["amp"] = 1.0
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, changed, "a" * 64))
    check("13 changed condition record refused, field named",
          any("p_w" in p and "amp" in p for p in problems), str(problems))
    # identity change
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, conds, "b" * 64))
    check("13 identity change refused", any("identity_sha256" in p for p in problems),
          str(problems))
    # R7b #3: a conflicting duplicate cond_id in the stored manifest (the dict
    # comparison used to collapse it) — refused on both sides
    dup_stored = json.loads(json.dumps(stored))
    dup_stored["conditions"].insert(0, dict(dup_stored["conditions"][0], amp=1.0))
    problems, _ = rc.manifest_append_ok(
        dup_stored, rc.build_manifest_core(cfg, "e" * 64, conds, "a" * 64))
    check("13 duplicate cond_id in stored manifest -> refused, named",
          any("duplicate" in p and "base" in p for p in problems), str(problems))
    dup_new = conds + [dict(conds[1], cond_id="p_w")]
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, dup_new, "a" * 64))
    check("13 duplicate cond_id in the new condition list -> refused",
          any("duplicate" in p for p in problems), str(problems))
    # R7b #3: deleting a key whose original value is null is a change
    # (missing key != null)
    keyed = json.loads(json.dumps(conds))
    del keyed[0]["amp"]              # base's amp is None
    problems, _ = rc.manifest_append_ok(
        stored, rc.build_manifest_core(cfg, "e" * 64, keyed, "a" * 64))
    check("13 deleted null-valued key 'amp' -> refused, key named",
          any("base" in p and "amp" in p for p in problems), str(problems))
    check("13 condition_record_diff: missing key != null value",
          rc.condition_record_diff({"cond_id": "base", "amp": None},
                                   {"cond_id": "base"}) == ["amp"])

    # R7b #1: the condition-record required-key contract
    full = rc._base_record()
    check("13 condition_record_problems: the base record is complete",
          rc.condition_record_problems("t", full) == [])
    dropped = dict(full)
    del dropped["pair_id"]
    check("13 condition_record_problems: missing key named",
          rc.condition_record_problems("t", dropped)
          == ["t: condition record is missing key 'pair_id'"])
    nulled = dict(full, dsst_sha256=None)
    check("13 condition_record_problems: null non-nullable key named",
          any("dsst_sha256" in p and "null" in p
              for p in rc.condition_record_problems("t", nulled)))
    patch_rec = {"cond_id": "p_w", "kind": "patch", "pair_id": "p_a2",
                 "dsst_file": "/x.nc", "dsst_sha256": "1" * 64, "patch_id": "p",
                 "members": None, "amp": 2.0, "lat_c": None, "lon_c": 0.0,
                 "dlat_full": 1.0, "dlon_full": 1.0, "basin": None,
                 "region": None, "mask_sha256": "2" * 64,
                 "ocean_mean_dsst_K": 1.0}
    check("13 condition_record_problems: patch with null lat_c named",
          rc.condition_record_problems("t", patch_rec)
          == ["t: condition record key 'lat_c' must not be null (kind 'patch')"])


# ------------------------------------------------------------- 14 time table file
def test_time_table_file():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_tt_", dir=HERE))
    try:
        out_root = str(tmp)
        cfg = dict(valid_cfg_dict(), months=[1, 2], n_blocks=2)
        err = rc.update_time_table(out_root, cfg)
        path = os.path.join(out_root, "time_table.json")
        check("14 first launch writes time_table.json",
              err is None and os.path.exists(path))
        ok, reason = rc.verify_time_table_file(path, cfg["time_seed"],
                                               cfg["months"], 2)
        check("14 worker verify: exact match ok", ok, reason)
        doc = json.loads(Path(path).read_text())
        doc["times"]["01"][0][0] = "2001-01-31T05:00:00"
        Path(path).write_text(json.dumps(doc))
        ok, reason = rc.verify_time_table_file(path, cfg["time_seed"],
                                               cfg["months"], 2)
        check("14 tampered time -> worker verify refuses", not ok, reason)
        # restore the correct table, then grow
        Path(path).write_text(json.dumps(rc.time_table_doc(cfg["time_seed"],
                                                           cfg["months"], 2)))
        cfg4 = dict(cfg, n_blocks=4)
        err = rc.update_time_table(out_root, cfg4)
        ok2, _ = rc.verify_time_table_file(path, cfg["time_seed"], cfg["months"], 4)
        check("14 growth extends the table (prefix kept)",
              err is None and ok2 and len(json.loads(Path(path).read_text())
                                          ["times"]["01"]) == 4, str(err))
        # rewriting history refuses
        doc = json.loads(Path(path).read_text())
        doc["times"]["01"][1][2] = "2001-01-02T14:00:00"
        Path(path).write_text(json.dumps(doc))
        err = rc.update_time_table(out_root, cfg4)
        check("14 changed already-written time -> launcher refuses",
              err is not None and "differs" in err, str(err))
        check("14 time_seed change refused",
              rc.update_time_table(out_root, dict(cfg4, time_seed=99)) is not None)
        # R7 #4: the read-only half judges growth without writing anything
        Path(path).write_text(json.dumps(rc.time_table_doc(cfg["time_seed"],
                                                           cfg["months"], 2)))
        err = rc.time_table_problems(out_root, cfg4)
        check("14 time_table_problems: prefix-verified growth ok, file NOT "
              "extended yet", err is None
              and len(json.loads(Path(path).read_text())["times"]["01"]) == 2,
              str(err))
        check("14 time_table_problems: missing file is fine (first launch)",
              rc.time_table_problems(str(tmp / "nowhere"), cfg) is None)
        doc = json.loads(Path(path).read_text())
        doc["times"]["01"][0][0] = "2001-01-01T05:00:00"
        Path(path).write_text(json.dumps(doc))
        err = rc.time_table_problems(out_root, cfg)
        check("14 time_table_problems: rewritten time refused, no write",
              err is not None and "differs" in err
              and json.loads(Path(path).read_text())["times"]["01"][0][0]
              == "2001-01-01T05:00:00", str(err))
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------- 15 R7b#5/R7c#5: status completeness
def test_status_helpers():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_stat_", dir=HERE))
    try:
        out_root = str(tmp)
        ident = "a" * 64
        conds_by_id = {"base": {"kind": "base", "dsst_sha256": ""},
                       "zero": {"kind": "zero", "dsst_sha256": "3" * 64},
                       "p_w": {"kind": "patch", "dsst_sha256": "1" * 64}}
        logs = Path(out_root, "logs")
        logs.mkdir(parents=True)
        (logs / "progress_w0.jsonl").write_text(
            json.dumps({"cond_id": "base", "month": 1, "block": 0, "worker": 0,
                        "launch_utc": "S0", "wall_s": 1.0, "utc": "x"}) + "\n"
            + json.dumps({"event": "quarantine", "cond_id": "p_w",
                          "worker": 0}) + "\n"
            + json.dumps({"cond_id": "p_w", "month": 1, "block": 0,
                          "worker": 0, "launch_utc": "S0",
                          "wall_s": 1.0, "utc": "x"}) + "\n"
            + json.dumps({"cond_id": "p_w", "month": 1, "block": 1,
                          "worker": 1, "launch_utc": "S9",
                          "wall_s": 1.0, "utc": "x"}) + "\n")
        writers = rc.progress_unit_writers(out_root)
        check("15 progress_unit_writers: done lines only (events skipped)",
              writers == {("base", 0), ("p_w", 0), ("p_w", 1)}, str(writers))

        def audit_line(cond, worker, **over):
            zeroed = conds_by_id.get(cond, {}).get("kind") in ("base", "zero")
            rec = {"cond_id": cond, "identity_sha256": ident,
                   "dsst_sha256": conds_by_id.get(cond, {}).get("dsst_sha256",
                                                                "2" * 64),
                   "audit_times": ["2001-01-01T00:00:00"] * 4,
                   "integral_1deg_K_km2": 0.0 if zeroed else 1.0e8,
                   "integral_hpx_K_km2": 0.0 if zeroed else 1.0e8,
                   "max_abs_hpx_K": 0.0 if zeroed else 2.0,
                   "argmax_lat": 0.0, "argmax_lon": 0.0,
                   "n_pix_changed": 0 if zeroed else 100,
                   "encoded_condition_max_abs_diff": 0.0 if zeroed else 0.5,
                   "encoded_condition_n_changed": 0 if zeroed else 10,
                   "worker": worker, "utc": "x"}
            rec.update(over)
            return rec

        def write_audit(records, fragment=""):
            Path(out_root, "condition_audit.jsonl").write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
                + fragment)

        def audit_probs(required=None):
            return rc.condition_audit_problems(
                out_root, ident, conds_by_id,
                writers if required is None else required)

        check("15 missing audit file -> named",
              audit_probs() == ["condition_audit.jsonl missing"])
        write_audit([audit_line("p_w", 0), audit_line("p_w", 1),
                     audit_line("base", 0)])
        check("15 consistent cross-worker lines -> no problems",
              audit_probs() == [])
        write_audit([audit_line("base", 0, identity_sha256="b" * 64)])
        check("15 line of a foreign identity -> named",
              any("identity_sha256" in p for p in audit_probs()))
        write_audit([audit_line("p_w", 0, dsst_sha256="9" * 64)])
        check("15 line whose dsst hash differs from the manifest -> named",
              any("dsst_sha256" in p for p in audit_probs()))
        write_audit([audit_line("ghost", 0)])
        check("15 line of an unknown cond_id -> named",
              any("unknown cond_id" in p for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0)])
        check("15 (cond, worker) with units but no audit line -> named",
              any("no line for (base, worker 0)" in p for p in audit_probs()))
        write_audit([audit_line("base", 0)], fragment='{"cond_id": "p_w"')
        check("15 trailing fragment (no final newline) -> named",
              any("trailing fragment" in p for p in audit_probs()))
        Path(out_root, "condition_audit.jsonl").write_text("not json\n")
        check("15 invalid JSON line -> named",
              any("line 1 is not valid JSON" in p
                  for p in audit_probs(set())))

        # R7c #5: per-line schema — required keys, types, finiteness, and
        # the base/zero vs nonzero-perturbation semantics
        write_audit([audit_line("p_w", 0, max_abs_hpx_K=None)])
        check("15 R7c#5 deleted / null metric (max_abs_hpx_K) -> named",
              any("max_abs_hpx_K" in p and ("not a finite number" in p
                                            or "missing required key" in p)
                  for p in audit_probs(set())), str(audit_probs(set()))[:140])
        d = audit_line("p_w", 0)
        del d["n_pix_changed"]
        write_audit([d])
        check("15 R7c#5 missing required key n_pix_changed -> named",
              any("missing required key 'n_pix_changed'" in p
                  for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, integral_1deg_K_km2=float("nan"))])
        check("15 R7c#5 NaN integral -> named (finiteness judged)",
              any("integral_1deg_K_km2" in p and "not a finite number" in p
                  for p in audit_probs(set())),
              str(audit_probs(set()))[:140])
        write_audit([audit_line("p_w", 0, encoded_condition_max_abs_diff=float(
            "nan"))])
        check("15 R7c#5 NaN encoded diff -> named",
              any("encoded_condition_max_abs_diff" in p
                  and "not a finite number" in p for p in audit_probs(set())))
        write_audit([dict(audit_line("p_w", 0), worker="0")])
        check("15 R7c#5 non-integer worker -> named",
              any("worker" in p and "nonnegative integer" in p
                  for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, n_pix_changed=100.0)])
        check("15 R7c#5 float n_pix_changed -> named",
              any("n_pix_changed" in p and "nonnegative integer" in p
                  for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, argmax_lat=123.0)])
        check("15 R7c#5 argmax_lat outside [-90, 90] -> named",
              any("argmax_lat" in p and "outside" in p for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, audit_times=["2001-01-01T00:00:00"])])
        check("15 R7c#5 audit_times of wrong length -> named",
              any("audit_times" in p and "4 ISO" in p for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, utc="")])
        check("15 R7c#5 empty utc -> named",
              any("utc" in p and "nonempty" in p for p in audit_probs(set())))
        write_audit([audit_line("p_w", 0, encoded_condition_max_abs_diff=0.0,
                                encoded_condition_n_changed=0)])
        check("15 R7c#5 nonzero perturbation with zero encoded change -> named",
              any("nonzero perturbation" in p and "encoded change" in p
                  for p in audit_probs(set())))
        write_audit([audit_line("base", 0, integral_1deg_K_km2=1.0)])
        check("15 R7c#5 base line with a nonzero integral -> named",
              any("kind 'base'" in p and "exactly 0" in p
                  for p in audit_probs(set())))
        write_audit([audit_line("zero", 0)])
        check("15 R7c#5 zero-kind line all zeros -> accepted",
              audit_probs(set()) == [])
        write_audit([audit_line("p_w", 0), audit_line("p_w", 0)])
        check("15 R7c#5 duplicate (identity, cond, worker) lines -> named",
              any("more than one line" in p for p in audit_probs(set())))

        # the cross-worker comparison rules (INTERFACE wording)
        for name, over, expect in [
                ("integral differs beyond 1e-6 relative",
                 dict(integral_1deg_K_km2=1.0e8 * 1.001), "integral_1deg"),
                ("hpx integral differs beyond 1e-6 relative",
                 dict(integral_hpx_K_km2=1.0e8 * 1.001), "integral_hpx"),
                ("max_abs_hpx_K differs",
                 dict(max_abs_hpx_K=2.5), "max_abs_hpx_K"),
                ("n_pix_changed differs",
                 dict(n_pix_changed=101), "n_pix_changed"),
                ("encoded diff differs at the same audit_times",
                 dict(encoded_condition_max_abs_diff=0.6),
                 "encoded_condition_max_abs_diff")]:
            write_audit([audit_line("p_w", 0), audit_line("p_w", 1, **over)])
            probs = audit_probs(set())
            check(f"15 comparison rule: {name} -> named",
                  any(expect in p and "worker" in p for p in probs),
                  str(probs)[:140])
        write_audit([audit_line("p_w", 0),
                     audit_line("p_w", 1, integral_1deg_K_km2=1.0e8 * (1 + 1e-7))])
        check("15 integrals within 1e-6 relative -> accepted",
              audit_probs(set()) == [])
        write_audit([audit_line("zero", 0), audit_line("zero", 1)])
        check("15 base/zero exact zeros on both workers -> accepted",
              audit_probs(set()) == [])
        write_audit([audit_line("p_w", 0),
                     audit_line("p_w", 1,
                                audit_times=["2001-01-02T00:00:00"] * 4,
                                encoded_condition_max_abs_diff=0.9,
                                encoded_condition_n_changed=99)])
        check("15 different audit_times -> encoded fields not compared",
              audit_probs(set()) == [])
        # R7c #5 counterexample: a THIRD worker's bad line used to escape
        # (only group[0] vs group[1] was compared) — now every pair is judged
        write_audit([audit_line("p_w", 0), audit_line("p_w", 1),
                     audit_line("p_w", 2, integral_1deg_K_km2=1.0e8 * 1.001)])
        probs = audit_probs(set())
        integral_pairs = [p for p in probs if "integral_1deg_K_km2 differs" in p]
        check("15 R7c#5 third worker with a wrong integral -> caught against "
              "BOTH other workers",
              len(integral_pairs) == 2
              and any("workers 0 and 2" in p for p in integral_pairs)
              and any("workers 1 and 2" in p for p in integral_pairs),
              str(probs)[:200])
        write_audit([audit_line("p_w", 0), audit_line("p_w", 1),
                     audit_line("p_w", 2, max_abs_hpx_K=2.5)])
        check("15 R7c#5 third worker with a differing max_abs_hpx_K -> caught",
              any("max_abs_hpx_K differs between workers" in p
                  and "2" in p for p in audit_probs(set())),
              str(audit_probs(set()))[:160])

        # R7c #5: unit attribution — coverage can no longer shrink away
        probs, by_launch, cond_workers = rc.attribute_units(
            out_root, [("base", 1, 0), ("p_w", 1, 0), ("p_w", 1, 1)],
            {"S0", "S9"})
        check("15 R7c#5 attribution: registered done lines attribute their "
              "units, (launch, worker) and (cond, worker) reported",
              probs == [] and by_launch == {("S0", 0), ("S9", 1)}
              and cond_workers == {("base", 0), ("p_w", 0), ("p_w", 1)},
              f"{probs} {by_launch} {cond_workers}")
        probs, _bl, _cw = rc.attribute_units(
            out_root, [("base", 1, 0), ("p_w", 1, 0), ("p_w", 1, 1)], {"S0"})
        check("15 R7c#5 valid unit with no attribution (progress log missing "
              "or silent) -> named",
              any("p_w/m01/b001 has no progress-log attribution" in p
                  for p in probs), str(probs))
        probs, _bl, _cw = rc.attribute_units(out_root, [], {"S0"})
        check("15 R7c#5 done line naming an unregistered launch -> named, "
              "not attributed",
              any("launch 'S9'" in p and "not registered" in p
                  for p in probs) and ("S9", 1) not in _bl, str(probs))

        # R7c #5: env logs per (launch, unit-writing worker), parsed and
        # bound to the launch's identity + snapshot sha
        hist = [{"utc": "t0", "config_snapshot": "config_S0.json",
                 "config_sha256": "1" * 64},
                {"utc": "t9", "config_snapshot": "config_S9.json",
                 "config_sha256": "9" * 64}]
        probs = rc.env_log_problems(out_root, hist, {("S0", 0), ("S9", 1)},
                                    ident)
        check("15 R7c#5 env log missing for a (launch, worker) that wrote "
              "units -> named per pair",
              any("env log missing for launch S0 worker 0" in p for p in probs)
              and any("env log missing for launch S9 worker 1" in p
                      for p in probs), str(probs))
        (logs / "env_S0_w0.json").write_text(
            json.dumps({"identity_sha256": ident, "config_sha256": "1" * 64})
            + "\n")
        check("15 R7c#5 present + identity/snapshot-bound env log -> accepted",
              rc.env_log_problems(out_root, hist, {("S0", 0)}, ident) == [])
        probs = rc.env_log_problems(out_root, hist, {("S0", 0)}, "b" * 64)
        check("15 R7c#5 env log identity mismatch -> named",
              any("identity_sha256" in p for p in probs), str(probs))
        (logs / "env_S0_w0.json").write_text(
            json.dumps({"identity_sha256": ident, "config_sha256": "2" * 64})
            + "\n")
        probs = rc.env_log_problems(out_root, hist, {("S0", 0)}, ident)
        check("15 R7c#5 env log config snapshot sha mismatch -> named",
              any("config_sha256" in p and "registered snapshot" in p
                  for p in probs), str(probs))
        (logs / "env_S0_w0.json").write_text("not json\n")
        probs = rc.env_log_problems(out_root, hist, {("S0", 0)}, ident)
        check("15 R7c#5 unparsable env log -> named",
              any("not readable JSON" in p for p in probs), str(probs))
        probs = rc.env_log_problems(out_root, hist + [{"utc": "t1",
                                                       "config_snapshot":
                                                       "weird.name"}],
                                    {("S0", 0)}, ident)
        check("15 config_history entry without a derivable stamp -> named",
              any("cannot derive the launch stamp" in p for p in probs),
              str(probs))
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------- 15b R7c#5: manifest completeness
def test_manifest_problems():
    tmp = Path(tempfile.mkdtemp(prefix="_tmp_manp_", dir=HERE))
    try:
        out_root = str(tmp)
        snap = Path(out_root, "configs", "config_S0.json")
        snap.parent.mkdir(parents=True)
        snap.write_text('{"ok": true}\n')
        snap_sha = rc.sha256_file(str(snap))
        full = rc._base_record()
        man = {"conditions": [full,
                              dict(full, cond_id="p_w", kind="patch",
                                   pair_id="p_a2", dsst_file="/x.nc",
                                   dsst_sha256="1" * 64, patch_id="p",
                                   amp=2.0, lat_c=0.0, lon_c=1.0,
                                   dlat_full=2.0, dlon_full=3.0,
                                   mask_sha256="2" * 64,
                                   ocean_mean_dsst_K=1.0)],
               "months": [1, 2], "n_blocks": 3,
               "units_expected": 2 * 2 * 3,
               "config_history": [{"utc": "t0", "config_snapshot":
                                   "config_S0.json", "config_sha256":
                                   snap_sha}]}
        check("15b complete manifest -> no problems",
              rc.manifest_problems(out_root, man) == [],
              str(rc.manifest_problems(out_root, man)))
        bad = json.loads(json.dumps(man))
        bad["units_expected"] = 99
        check("15b wrong units_expected -> named with the recomputed value",
              any("units_expected" in p and "12" in p
                  for p in rc.manifest_problems(out_root, bad)),
              str(rc.manifest_problems(out_root, bad)))
        bad = json.loads(json.dumps(man))
        del bad["conditions"][0]["pair_id"]
        check("15b condition record missing a required key -> named",
              any("missing key 'pair_id'" in p
                  for p in rc.manifest_problems(out_root, bad)),
              str(rc.manifest_problems(out_root, bad))[:160])
        bad = json.loads(json.dumps(man))
        bad["conditions"].append(dict(bad["conditions"][0]))
        check("15b duplicate cond_id in the manifest -> named",
              any("duplicate cond_id" in p
                  for p in rc.manifest_problems(out_root, bad)))
        bad = json.loads(json.dumps(man))
        bad["config_history"][0]["config_sha256"] = "9" * 64
        check("15b snapshot sha256 mismatch -> named",
              any("config_S0.json" in p and "does not match" in p
                  for p in rc.manifest_problems(out_root, bad)),
              str(rc.manifest_problems(out_root, bad)))
        bad = json.loads(json.dumps(man))
        bad["config_history"][0]["config_snapshot"] = "config_GONE.json"
        check("15b missing snapshot file -> named",
              any("config_GONE.json" in p and "missing" in p
                  for p in rc.manifest_problems(out_root, bad)))
        bad = json.loads(json.dumps(man))
        bad["config_history"] = []
        check("15b empty config_history -> named",
              any("config_history is empty" in p
                  for p in rc.manifest_problems(out_root, bad)))
    finally:
        shutil.rmtree(tmp)


def main():
    test_time_table()
    test_seeds()
    test_units_partition()
    test_window_base()
    test_climatology()
    test_interp_linear()
    test_integrals()
    test_check_out_root()
    test_unit_files()
    test_parse_smi()
    test_load_config()
    test_identity()
    test_manifest_rules()
    test_time_table_file()
    test_status_helpers()
    test_manifest_problems()
    print(f"\n{TOTAL - len(FAILURES)} PASS, {len(FAILURES)} FAIL"
          + (f"  (FAILURES: {', '.join(FAILURES)})" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
