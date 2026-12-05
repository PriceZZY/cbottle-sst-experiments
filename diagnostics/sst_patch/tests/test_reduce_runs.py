#!/usr/bin/env python3
"""Reduce-side self-tests after the R8 rework (INTERFACE v2 + s8 reading).

Tests 0 (output layout), 1 (key checks / tamper), 2 (block SE vs Monte
Carlo), 3 (calendar-day season weights), 4 (per-sample rtnet_rel), 10
(exploratory mode) -- plus the R8 audit counterexamples as regressions:
identity payload tampered but digest kept (#1), geometry 999 / RING /
non-bool mask / mask disagreeing with the 1-deg freeze (#1), dSST file
changed after the run (#1), zero-perturbation errors cancelling per sample
(#7), audit NaN integrals / worker disagreements / duplicate lines /
same-audit_times encoded mismatch (#12), staging + atomic publish (#3),
and the real v2 metadata fixtures of tests/fixtures/smoke_v2_meta (#14).

G4r4: geometry metadata shapes the runner actually froze (1c: pixel_order
0-dim or shape (1,) 'NEST', nside 0-dim integer; other shapes / values /
bytes rejected), the real acceptance-run v4 metadata + real geometry /
masks of tests/fixtures/acc_v4_meta and real_inputs (14b: every
reading-side check passes, two workers per condition with shared
audit_times), and runs over a subset of months recording
seasons_missing_months instead of failing downstream (3 / 15 in the
analysis tests).

G4r5 (14c): make_hpx_mask shares the reducer's geometry-metadata rule and
rebuilds the frozen HEALPix mask from the real geometry + 1-deg nc exactly.

Run:  python3 sst_patch/tests/test_reduce_runs.py
Synthetic data is cached under $SST_PATCH_TEST_CACHE or sst_patch/tests/_cache
(kept across runs; bound to the builder's sha256 and arguments, rebuilt when
either changes).  Prints one PASS line per check; exits nonzero on failure.
"""
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SST_PATCH = os.path.dirname(HERE)
sys.path.insert(0, SST_PATCH)
sys.path.insert(0, HERE)
import make_synthetic_run as msr  # noqa: E402
import reduce_runs as rr  # noqa: E402

CACHE = os.environ.get("SST_PATCH_TEST_CACHE", os.path.join(HERE, "_cache"))
FIXTURES = os.path.join(HERE, "fixtures", "smoke_v2_meta")
ACC_FIXTURES = os.path.join(HERE, "fixtures", "acc_v4_meta")
REAL_INPUTS = os.path.join(HERE, "fixtures", "real_inputs")
FAILURES = []
PASS_COUNT = [0]


def last_message(msg, width):
    """Last diagnostic line for assertion context, safe for silent failures."""
    lines = msg.strip().splitlines()
    return (lines[-1] if lines else "<no stderr>")[:width]


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)
    else:
        PASS_COUNT[0] += 1


def read_csv(path):
    import csv
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find(rows, **kw):
    out = [r for r in rows if all(r.get(k) == str(v) for k, v in kw.items())]
    if len(out) != 1:
        raise AssertionError(f"expected 1 row for {kw}, got {len(out)}")
    return out[0]


def run_cli(args):
    import subprocess
    return subprocess.run(
        [sys.executable, os.path.join(SST_PATCH, "reduce_runs.py")] + args,
        capture_output=True, text=True)


def geom_and_mask(run):
    return (os.path.join(run, "hpx_geometry.npz"),
            os.path.join(run, "hpx_ocean_mask.npz"))


def reduce_run(run, out, allow_incomplete=False, fresh=True, extra=()):
    """Reduce with cache binding: a stale out dir from older code (no
    MANIFEST or a different code sha256) is rebuilt (audit R8 #14)."""
    man = os.path.join(out, "MANIFEST.json")
    stale = True
    if os.path.exists(man):
        try:
            stale = json.load(open(man)).get("code_sha256") != rr.CODE_SHA256
        except (OSError, json.JSONDecodeError):
            stale = True
    if fresh or stale:
        if os.path.exists(out):
            shutil.rmtree(out)
        geom, mask = geom_and_mask(run)
        return rr.reduce_run(run, geom, mask, out, allow_incomplete, *extra)
    return json.load(open(next(
        (p for p in (os.path.join(out, "reduce_log.json"),
                     os.path.join(out, "reduce_log_EXPLORATORY.json"))
         if os.path.exists(p)), os.path.join(out, "reduce_log.json"))))


def rewrite_npz(path, **changes):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data.update(changes)
    np.savez(path, **data)


def unit_npz(run_dir, cid, month, block):
    return rr.unit_path(run_dir, cid, month, block)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def restore_file(path, content):
    with open(path, "wb") as f:
        f.write(content)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


# --------------------------------------------------------------- test 0

def test_0_layout(red, run):
    files = ["conditions.csv", "samples.csv", "paired_monthly.csv",
             "paired_seasonal.csv", "wc_monthly.csv", "wc_seasonal.csv",
             "paired_blocks.csv", "wc_blocks.csv", "fields_base.npz",
             "reduce_log.json", "MANIFEST.json"]
    ok = all(os.path.exists(os.path.join(red, f)) for f in files)
    ok = ok and os.path.isdir(os.path.join(red, "fields")) \
        and os.path.isdir(os.path.join(red, "fields_wc")) \
        and os.path.isdir(os.path.join(red, "sst_following_blocks")) \
        and not os.path.exists(os.path.join(red, "fields", "base.npz")) \
        and not os.path.exists(red + ".staging") \
        and not [d for d in os.listdir(os.path.dirname(red))
                 if d.startswith(os.path.basename(red) + ".staging_")]
    check("0 output files (v2 s7 + MANIFEST + sst_following_blocks), no "
          "leftover staging dir", ok)

    import csv as _csv
    cols = {
        "conditions.csv": rr.CONDITIONS_COLS,
        "samples.csv": rr.SAMPLES_COLS,
        "paired_monthly.csv": rr.PAIRED_MONTHLY_COLS,
        "paired_seasonal.csv": rr.PAIRED_SEASONAL_COLS,
        "paired_blocks.csv": rr.PAIRED_BLOCKS_COLS,
        "wc_monthly.csv": rr.WC_MONTHLY_COLS,
        "wc_seasonal.csv": rr.WC_SEASONAL_COLS,
        "wc_blocks.csv": rr.WC_BLOCKS_COLS}
    ok = True
    for fname, expect in cols.items():
        with open(os.path.join(red, fname), newline="") as f:
            got = next(_csv.reader(f))
        if got != expect:
            ok = False
            print(f"    {fname}: {got} != {expect}")
    check("0 csv column names verbatim (incl. pair_id keyed wc files)", ok)

    man = json.load(open(os.path.join(run, "run_manifest.json")))
    n_var = len(man["variables"]) + 1          # + rtnet_rel
    with np.load(os.path.join(red, "fields", "zero.npz")) as z:
        ok_f = (sorted(z.files) == ["mean", "se", "seasons", "variables"]
                and z["mean"].dtype == np.float32
                and z["mean"].shape == (5, n_var, 49152)
                and z["seasons"].tolist() == rr.SEASON_ORDER
                and z["variables"].tolist() == list(man["variables"])
                + ["rtnet_rel"])
    with np.load(os.path.join(red, "fields_base.npz")) as z:
        ok_f = ok_f and sorted(z.files) == ["mean", "sd_sample", "seasons",
                                            "variables"]
    with np.load(os.path.join(red, "fields_wc", "IP01_a2.npz")) as z:
        ok_f = ok_f and sorted(z.files) == ["mean", "se", "seasons", "variables"]
    with np.load(os.path.join(red, "sst_following_blocks", "IP01_a2.npz")) as z:
        ok_f = ok_f and sorted(z.files) == [
            "blocks", "dsst_sha256_c", "dsst_sha256_w", "e_sst_foot",
            "exploratory", "foot_mask", "months", "n_pix", "x_foot"] \
            and z["blocks"].shape[0] == 3 and bool(z["exploratory"]) is False
    check("0 fields / sst_following_blocks npz keys/dtypes/shapes", ok_f)

    log = json.load(open(os.path.join(red, "reduce_log.json")))
    batch = json.load(open(os.path.join(red, "MANIFEST.json")))
    ok = (log["units_found"] == log["units_expected"] == 84
          and log["units_missing"] == [] and log["exploratory"] is False
          and set(log["regions"]) == {"glob", "ntx", "trop", "stx", "ocn", "lnd"}
          and log["identity"]["modality"] == "synthetic-era5"
          and log["derived_variables"] == ["rtnet_rel"]
          and log["zero_check"]["status"] == "pass"
          and log["zero_check"]["max_abs_diff"] == 0.0
          and log["zero_check"]["n_block_pairs"] == 6
          and log["checks"]["time_table_matches_recomputed"]["time_seed"]
          == json.load(open(os.path.join(run, "synthetic_truth.json")))["time_seed"]
          and "peak_rss_mb" in log and "timings_s" in log)
    check("0 reduce_log.json: units, regions, identity, zero check, "
          "resources", ok,
          f"found/expected {log['units_found']}/{log['units_expected']}, "
          f"zero {log['zero_check']['status']}")
    ok = (batch["complete"] is True and batch["stage"] == "reduce"
          and batch["code_sha256"] == rr.CODE_SHA256
          and batch["zero_check"]["status"] == "pass"
          and batch["upstream"]["batch_id"] == log["identity"]["identity_sha256"]
          and batch["files"]
          and all("sha256" in v and "bytes" in v
                  for v in batch["files"].values())
          and batch["files"]["reduce_log.json"]["sha256"]
          == rr.sha256_file(os.path.join(red, "reduce_log.json")))
    check("0 MANIFEST.json: complete batch, upstream = identity, per-file "
          "sha256 (log hash matches)", ok, f"{len(batch['files'])} files")

    samples = read_csv(os.path.join(red, "samples.csv"))
    s0 = find(samples, cond_id="IP01_w", month=1, block=0, k=2, var="t850",
              region="glob")
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    tt = json.load(open(os.path.join(run, "time_table.json")))
    want_seed = truth["seed_base"] + 10000 * 1 + 10 * 0 + 2
    ok = (s0["s"] == "2" and s0["seed"] == str(want_seed)
          and s0["time"] == tt["times"]["01"][0][2]
          and s0["value"] != "")
    check("0 samples.csv row (s, seed formula, time-table time)", ok,
          f"seed {s0['seed']} time {s0['time']}")

    blocks = read_csv(os.path.join(red, "wc_blocks.csv"))
    b0 = find(blocks, pair_id="IP01_a2", month=1, block=1, var="t850",
              region="glob")
    pm = read_csv(os.path.join(red, "paired_monthly.csv"))
    dw = find(pm, cond_id="IP01_w", month=1, var="t850", region="glob")
    check("0 paired/wc blocks carry the block keys (mean of 2 blocks)",
          b0["value"] != "" and dw["n_blocks"] == "2",
          f"wc block value {b0['value'][:12]}")


# --------------------------------------------------------------- test 1

def test_1_keys(cache):
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    red = os.path.join(cache, "reduce_tamper")
    cid, month, block = "IP01_w", 1, 0
    victim = unit_npz(run, cid, month, block)
    original = read_bytes(victim)
    times = json.load(open(os.path.join(run, "time_table.json")))["times"]["01"][0]

    cases = {
        "seeds": {"seeds": np.array([999, 999, 999, 999], dtype=np.int64)},
        "times": {"times": np.array([times[0], "2001-01-06T11:00:01",
                                     times[2], times[3]], dtype="<U19")},
        "hour_bin": {"hour_bin": np.array([0, 1, 2, 0], dtype=np.int64)},
        "identity": {"identity_sha256": np.array("0" * 64, dtype="<U64")},
        "variables": {"variables": np.array(["t850", "t2m", "tpf", "rsut",
                                             "rlut", "sst"], dtype="<U16")},
        "unit-identity-month": {"month": np.int64(12)},
        "dsst": {"dsst_sha256": np.array("f" * 64, dtype="<U64")},
        "base_window": {"base_window_sha256": np.array("deadbeef", dtype="<U64")},
    }
    ok_all = True
    try:
        for name, change in cases.items():
            rewrite_npz(victim, **change)
            p = run_cli(["--run-dir", run, "--geometry", geom,
                         "--ocean-mask-hpx", mask, "--out-dir", red])
            msg = p.stderr + p.stdout
            named = cid in msg and ("m01" in msg or "month 1" in msg)
            good = p.returncode != 0 and named
            ok_all = ok_all and good
            check(f"1 tampered {name} -> nonzero exit, unit named", good,
                  f"rc={p.returncode}; {last_message(msg, 110)}")
            restore_file(victim, original)
        # stray mis-keyed unit file -> unexpected, named
        stray = os.path.join(run, "units", "base", "m01", "b1.npz")
        with open(stray, "wb") as f:
            f.write(original)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red])
        msg = p.stderr + p.stdout
        check("1 mis-keyed stray unit file -> error naming it",
              p.returncode != 0 and "b1.npz" in msg,
              f"rc={p.returncode}; {last_message(msg, 100)}")
        os.remove(stray)
        # duplicate condition record in the manifest
        man_path = os.path.join(run, "run_manifest.json")
        man_orig = read_bytes(man_path)
        man = json.loads(man_orig)
        dup = [c for c in man["conditions"] if c["cond_id"] == cid][0]
        man["conditions"].append(dup)
        write_json(man_path, man)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red])
        msg = p.stderr + p.stdout
        check("1 duplicate cond record in manifest -> error naming cond_id",
              p.returncode != 0 and "duplicate" in msg.lower() and cid in msg,
              f"rc={p.returncode}; {last_message(msg, 100)}")
        restore_file(man_path, man_orig)
        # tampered time_table.json vs recomputation
        tt_path = os.path.join(run, "time_table.json")
        tt_orig = read_bytes(tt_path)
        tt = json.loads(tt_orig)
        tt["times"]["01"][0][0] = "2001-01-24T05:00:00"
        write_json(tt_path, tt)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red])
        msg = p.stderr + p.stdout
        check("1 time_table.json deviating from time_seed recomputation -> error",
              p.returncode != 0 and "01" in msg and ("block 000" in msg
                                                     or "b000" in msg),
              f"rc={p.returncode}; {last_message(msg, 100)}")
        restore_file(tt_path, tt_orig)
    finally:
        restore_file(victim, original)
        for path, content in ((os.path.join(run, "run_manifest.json"), man_orig),
                              (os.path.join(run, "time_table.json"), tt_orig)):
            if os.path.exists(path) and content is not None:
                restore_file(path, content)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red])
    check("1 restored run reduces cleanly", p.returncode == 0,
          f"rc={p.returncode}")


# ------------------------------------------------- test 1b: R8 #1 binding

def test_1b_identity_binding(cache):
    """The audit's in-memory counterexamples as regressions: a payload
    edited without updating identity_sha256, a 999 / RING geometry, a
    non-bool mask, a mask disagreeing with the 1-deg freeze, a dSST file
    changed after the run, a missing 1-deg mask."""
    import tempfile
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    ident_path = os.path.join(run, "experiment_identity.json")
    ident_orig = read_bytes(ident_path)
    geom_orig = read_bytes(geom)
    mask_orig = read_bytes(mask)
    try:
        # (a) payload modality changed, stored identity_sha256 kept
        ident = json.loads(ident_orig)
        ident["payload"]["modality"] = "ICON"
        write_json(ident_path, ident)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b payload modality edited, digest kept -> payload rejected",
              p.returncode != 0 and "does not match the frozen identity" in msg
              and "canonical" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(ident_path, ident_orig)
        # (b) payload months disagreeing with the manifest (manifest digest
        # updated too, so the payload digest itself is consistent)
        ident = json.loads(ident_orig)
        ident["payload"]["months"] = [1, 2, 3]
        new_sha = rr.sha256_bytes(rr.canonical_json_bytes(ident["payload"]))
        ident["identity_sha256"] = new_sha
        write_json(ident_path, ident)
        man_path = os.path.join(run, "run_manifest.json")
        man_orig = read_bytes(man_path)
        man = json.loads(man_orig)
        man["identity_sha256"] = new_sha
        write_json(man_path, man)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b payload months != manifest months -> rejected (digest "
              "alone is not enough)",
              p.returncode != 0 and "months" in msg and "immutable" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(man_path, man_orig)
        restore_file(ident_path, ident_orig)
        # (c) geometry lat/lon all 999
        z = np.load(geom)
        bad = {k: z[k] for k in z.files}
        bad["lat"] = np.full(49152, 999.0)
        bad["lon"] = np.full(49152, 999.0)
        np.savez(geom, **bad)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b geometry lat/lon = 999 -> rejected (range check)",
              p.returncode != 0 and "lat outside" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(geom, geom_orig)
        # (d) geometry marked RING
        z = np.load(geom)
        bad = {k: z[k] for k in z.files}
        bad["pixel_order"] = np.array("RING")
        np.savez(geom, **bad)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b geometry pixel_order RING -> rejected",
              p.returncode != 0 and "NEST" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(geom, geom_orig)
        # (e) geometry file bytes changed (hash no longer frozen)
        z = np.load(geom)
        bad = {k: z[k] for k in z.files}
        bad["note"] = np.array("tampered")
        np.savez(geom, **bad)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b geometry sha256 != payload input_sha256.geometry -> "
              "rejected", p.returncode != 0 and "frozen identity" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(geom, geom_orig)
        # (f) non-bool HEALPix mask (float ocean field)
        ocean = np.load(mask)["ocean"]
        np.savez(mask, ocean=ocean.astype(np.float64))
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b non-bool HEALPix ocean mask -> rejected",
              p.returncode != 0 and "bool" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(mask, mask_orig)
        # (g) bool mask that disagrees with the re-derived 1-deg mask; its
        # sha256 is also frozen into a re-digested identity (hashing a wrong
        # mask only freezes the error -- the re-derivation must catch it)
        ocean = np.load(mask)["ocean"].copy()
        flip = np.nonzero(~ocean)[0][:500]
        ocean[flip] = True
        np.savez(mask, ocean=ocean)
        ident = json.loads(ident_orig)
        ident["payload"]["input_sha256"]["hpx_ocean_mask"] = \
            rr.sha256_file(mask)
        new_sha = rr.sha256_bytes(rr.canonical_json_bytes(ident["payload"]))
        ident["identity_sha256"] = new_sha
        write_json(ident_path, ident)
        man_path = os.path.join(run, "run_manifest.json")
        man_orig = read_bytes(man_path)
        man = json.loads(man_orig)
        man["identity_sha256"] = new_sha
        write_json(man_path, man)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b HEALPix mask != mask re-derived from the frozen 1-deg "
              "mask -> rejected even with a matching frozen hash",
              p.returncode != 0 and "re-derived" in msg and "500" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        restore_file(man_path, man_orig)
        restore_file(ident_path, ident_orig)
        restore_file(mask, mask_orig)
        # (h) dSST file modified after the run
        man = json.load(open(os.path.join(run, "run_manifest.json")))
        dsst_path = next(c["dsst_file"] for c in man["conditions"]
                         if c.get("dsst_file"))
        dsst_orig = read_bytes(dsst_path)
        with open(dsst_path, "ab") as f:
            f.write(b" ")            # any byte change alters the sha256
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b dSST file changed after the run -> rejected by hash",
              p.returncode != 0 and "sha256" in msg and "condition record"
              in msg, f"rc={p.returncode}; "
                      f"{last_message(msg, 90)}")
        restore_file(dsst_path, dsst_orig)
        # (i) 1-deg mask unresolvable (renamed away and no CLI arg)
        mask1 = os.path.join(run, "ocean_mask_1deg.nc")
        mask1_tmp = mask1 + ".hidden"
        os.rename(mask1, mask1_tmp)
        # payload inputs points at the original path, so it is gone too
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask,
                     "--out-dir", os.path.join(cache, "reduce_bind")])
        msg = p.stderr
        check("1b frozen 1-deg mask unobtainable -> error (mask cannot be "
              "re-derived)", p.returncode != 0 and "1-deg ocean mask" in msg,
              f"rc={p.returncode}; {last_message(msg, 90)}")
        os.rename(mask1_tmp, mask1)
    finally:
        restore_file(ident_path, ident_orig)
        restore_file(geom, geom_orig)
        restore_file(mask, mask_orig)
    p = run_cli(["--run-dir", run, "--geometry", geom,
                 "--ocean-mask-hpx", mask,
                 "--out-dir", os.path.join(cache, "reduce_bind")])
    check("1b restored run reduces cleanly", p.returncode == 0,
          f"rc={p.returncode}")


# ------------------------------------------- test 1c: G4r4 geometry metadata

def test_1c_geometry_meta():
    """The interface fixes the values, not the storage shape; the real
    geometry froze pixel_order as the shape-(1,) array ['NEST'] and nside as
    a 0-dim int64.  Accepted: exactly those; rejected: other shapes,
    multiple values, other strings, byte strings, non-integer nside."""
    def probe(geom):
        try:
            rr._check_geometry_meta(geom, "geometry.npz")
            return ""
        except rr.ReduceError as e:
            return str(e)

    nest = np.array("NEST")
    accepted = [
        {"nside": np.int64(64), "pixel_order": nest},
        {"nside": np.array(64, dtype=np.int32), "pixel_order": nest},
        {"nside": np.int64(64), "pixel_order": np.array(["NEST"])},
        {"nside": np.int64(64),
         "pixel_order": np.array(["NEST"], dtype="<U8")}]
    ok = all(probe(g) == "" for g in accepted)
    check("1c pixel_order 0-dim / shape (1,) 'NEST' + nside 0-dim int 64 "
          "accepted (the real runner's freeze included)", ok)
    rejections = [
        ("pixel_order shape (2,)", {"nside": np.int64(64),
                                    "pixel_order": np.array(["NEST", "NEST"])},
         "shape (2,)"),
        ("pixel_order shape (1,1)", {"nside": np.int64(64),
                                     "pixel_order": np.array([["NEST"]])},
         "shape (1, 1)"),
        ("pixel_order 'RING'", {"nside": np.int64(64),
                                "pixel_order": np.array(["RING"])}, "!= NEST"),
        ("pixel_order b'NEST' (bytes)", {"nside": np.int64(64),
                                         "pixel_order": np.array([b"NEST"])},
         "byte strings"),
        ("pixel_order numeric", {"nside": np.int64(64),
                                 "pixel_order": np.array([0])}, "unicode"),
        ("pixel_order missing", {"nside": np.int64(64)}, "pixel_order missing"),
        ("nside 32", {"nside": np.int32(32), "pixel_order": nest}, "!= 64"),
        ("nside float scalar", {"nside": np.float64(64.0),
                                "pixel_order": nest}, "0-dim integer"),
        ("nside shape (1,)", {"nside": np.array([64], dtype=np.int64),
                              "pixel_order": nest}, "0-dim integer"),
        ("nside missing", {"pixel_order": nest}, "nside missing"),
    ]
    for name, geom, want in rejections:
        msg = probe(geom)
        check(f"1c {name} -> rejected naming the reason",
              msg != "" and want in msg, msg[:90])


# ------------------------------------------------- test 3b: R8 #3 batches

def test_3b_batches(cache):
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    out = os.path.join(cache, "reduce_batch")
    if os.path.exists(out):
        shutil.rmtree(out)
    # (a) a failing reduce leaves nothing consumable behind
    victim = unit_npz(run, "IP01_w", 1, 0)
    original = read_bytes(victim)
    rewrite_npz(victim, identity_sha256=np.array("0" * 64, dtype="<U64"))
    p = run_cli(["--run-dir", run, "--geometry", geom, "--ocean-mask-hpx",
                 mask, "--out-dir", out])
    leftovers = sorted(d for d in os.listdir(os.path.dirname(out))
                       if d.startswith(os.path.basename(out)))
    check("3b failed reduce publishes nothing (no out dir, no staging "
          "leftovers)", p.returncode != 0 and not os.path.exists(out)
          and leftovers == [], f"rc={p.returncode}, leftovers={leftovers}")
    restore_file(victim, original)
    # (b) re-reducing over an existing output replaces it wholesale
    reduce_run(run, out)
    stale = os.path.join(out, "stale_leftover.csv")
    with open(stale, "w") as f:
        f.write("old product\n")
    reduce_run(run, out)
    batch1 = json.load(open(os.path.join(out, "MANIFEST.json")))
    check("3b whole-directory publish removes stale products",
          not os.path.exists(stale)
          and "stale_leftover.csv" not in batch1["files"])
    # (c) the batch id is deterministic and binds the condition set +
    # n_blocks + code + inputs
    reduce_run(run, out)
    batch2 = json.load(open(os.path.join(out, "MANIFEST.json")))
    check("3b batch id deterministic across identical reruns",
          batch1["batch_id"] == batch2["batch_id"])


# ------------------------------------------------- test 7: R8 #7 zero check

def test_7_zero(cache):
    """The +1/-1/+1/-1 sample error cancels in means but not in the
    per-sample max: the reduce-side zero check must fail and name the key."""
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    red = os.path.join(cache, "reduce_zero_persample")
    if os.path.exists(red):
        shutil.rmtree(red)
    reduce_run(run, red)
    log = json.load(open(os.path.join(red, "reduce_log.json")))
    check("7 clean run: zero check pass, status in MANIFEST too",
          log["zero_check"]["status"] == "pass"
          and json.load(open(os.path.join(red, "MANIFEST.json")))
          ["zero_check"]["status"] == "pass",
          f"max = {log['zero_check']['max_abs_diff']}, "
          f"{log['zero_check']['n_block_pairs']} block pairs")

    victim = unit_npz(run, "zero", 1, 0)
    original = read_bytes(victim)
    with np.load(victim, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    fields = data["fields"].copy()
    iv = data["variables"].tolist().index("t850")
    for k in range(4):                      # +0.01, -0.01, +0.01, -0.01
        fields[k, iv, 12345] += 0.01 if k % 2 == 0 else -0.01
    rewrite_npz(victim, fields=fields)
    try:
        red2 = os.path.join(cache, "reduce_zero_persample_bad")
        if os.path.exists(red2):
            shutil.rmtree(red2)
        reduce_run(run, red2)
        log2 = json.load(open(os.path.join(red2, "reduce_log.json")))
        zc = log2["zero_check"]
        monthly = read_csv(os.path.join(red2, "paired_monthly.csv"))
        r = find(monthly, cond_id="zero", month=1, var="t850", region="glob")
        check("7 cancelling +0.01/-0.01 sample errors: monthly mean ~0 but "
              "per-sample check FAILS naming the key",
              zc["status"] == "fail" and abs(zc["max_abs_diff"] - 0.01) < 1e-4
              and zc["where"]["k"] in (0, 2) and zc["where"]["var"] == "t850"
              and zc["where"]["pixel"] == 12345
              and zc["where"]["month"] == 1 and zc["where"]["block"] == 0
              and abs(float(r["mean"])) < 1e-9,
              f"max = {zc['max_abs_diff']:.6f} at {zc['where']}, monthly "
              f"mean {r['mean'][:10]}")
    finally:
        restore_file(victim, original)

    # no zero condition at all -> 'not checked'
    man_path = os.path.join(run, "run_manifest.json")
    man_orig = read_bytes(man_path)
    man = json.loads(man_orig)
    man["conditions"] = [c for c in man["conditions"]
                         if c["cond_id"] != "zero"]
    man["units_expected"] -= len(man["months"]) * man["n_blocks"]
    write_json(man_path, man)
    audit_path = os.path.join(run, "condition_audit.jsonl")
    audit_orig = read_bytes(audit_path)
    with open(audit_path, "w") as f:
        for line in audit_orig.decode().splitlines():
            if line.strip() and json.loads(line)["cond_id"] != "zero":
                f.write(line + "\n")
    moved = []
    for m in man["months"]:
        for b in range(man["n_blocks"]):
            f = unit_npz(run, "zero", m, b)
            if os.path.exists(f):
                b2 = f + ".bak_z"
                shutil.move(f, b2)
                moved.append((f, b2))
    red3 = os.path.join(cache, "reduce_zero_absent")
    if os.path.exists(red3):
        shutil.rmtree(red3)
    p = run_cli(["--run-dir", run, "--geometry", geom, "--ocean-mask-hpx",
                 mask, "--out-dir", red3])
    ok = p.returncode == 0
    if ok:
        zc = json.load(open(os.path.join(red3, "reduce_log.json")))["zero_check"]
        ok = zc["status"] == "not_checked" and "no kind == 'zero'" in \
            zc.get("note", "")
    check("7 run without a zero condition -> status 'not checked' with note",
          ok, f"rc={p.returncode}")
    restore_file(man_path, man_orig)
    restore_file(audit_path, audit_orig)
    for f, b in moved:
        shutil.move(b, f)


# ---------------------------------------------- test 12: R8 #12 audit checks

def test_12_condition_audit(cache):
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    audit_path = os.path.join(run, "condition_audit.jsonl")
    audit_orig = read_bytes(audit_path)
    out = os.path.join(cache, "reduce_audit_tamper")
    try:
        def lines():
            return [json.loads(l) for l in audit_orig.decode().splitlines()
                    if l.strip()]

        def write_lines(recs):
            with open(audit_path, "w") as f:
                for r in recs:
                    f.write(json.dumps(r, sort_keys=True) + "\n")

        def attempt(tag, want, where=None):
            p = run_cli(["--run-dir", run, "--geometry", geom,
                         "--ocean-mask-hpx", mask, "--out-dir", out])
            msg = p.stderr + p.stdout
            hit = p.returncode != 0 and all(w in msg for w in want)
            check(f"12 {tag}", hit,
                  f"rc={p.returncode}; "
                  f"{last_message(msg, 100)}")
            return p

        # (a) NaN integral slips through -> must be rejected
        recs = lines()
        recs[0]["integral_hpx_K_km2"] = float("nan")
        write_lines(recs)
        attempt("NaN integral_hpx -> error naming the field and condition",
                ["not a finite number", "integral_hpx_K_km2"])
        # (b) max_abs_hpx_K disagreeing across workers (exact equality rule)
        recs = lines()
        cid0 = recs[0]["cond_id"]
        dup = [r for r in recs if r["cond_id"] == cid0]
        if len(dup) > 1:
            dup[1]["max_abs_hpx_K"] += 1e-9
        else:
            recs.append(dict(recs[0], worker=(recs[0]["worker"] + 1) % 4,
                             max_abs_hpx_K=recs[0]["max_abs_hpx_K"] + 1e-9))
        write_lines(recs)
        attempt("max_abs_hpx_K differs across workers -> error",
                ["max_abs_hpx_K", "exactly"])
        # (c) n_pix_changed disagreeing
        recs = lines()
        recs.append(dict(recs[0], worker=(recs[0]["worker"] + 2) % 4,
                         n_pix_changed=recs[0]["n_pix_changed"] + 1))
        write_lines(recs)
        attempt("n_pix_changed differs across workers -> error",
                ["n_pix_changed"])
        # (d) duplicate line for the same (cond, worker)
        recs = lines()
        recs.append(dict(recs[0]))
        write_lines(recs)
        attempt("duplicate (cond_id, worker) audit line -> error",
                ["duplicate audit line"])
        # (e) encoded fields differing under identical audit_times
        recs = lines()
        recs.append(dict(recs[0], worker=(recs[0]["worker"] + 3) % 4,
                         encoded_condition_n_changed=recs[0]
                         ["encoded_condition_n_changed"] + 7))
        write_lines(recs)
        attempt("encoded fields differ with identical audit_times -> error",
                ["identical audit_times", "encoded_condition_n_changed"])
        # (f) encoded fields differing under DIFFERENT audit_times:
        # recorded, not compared, reduce succeeds.  R8c #8: the extra line
        # itself must still be VALID, so it is a copy of a NON-ZERO
        # condition's line (a base/zero line with a positive encoded change
        # is rejected per line now)
        recs = lines()
        src = next(r for r in recs
                   if r["cond_id"].startswith("IP") and r["cond_id"]
                   .endswith("_w"))
        recs.append(dict(src, worker=(src["worker"] + 3) % 4,
                         audit_times=["2001-01-01T00:00:00"] * 4,
                         encoded_condition_n_changed=src
                         ["encoded_condition_n_changed"] + 7))
        write_lines(recs)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", out])
        check("12 encoded fields differ with different audit_times -> "
              "accepted (recorded, not compared; every line still valid)",
              p.returncode == 0,
              f"rc={p.returncode}; "
              f"{last_message(p.stderr + p.stdout, 90)}")
        ok = p.returncode == 0
        if ok:
            summ = json.load(open(os.path.join(
                out, "reduce_log.json")))["checks"][
                "condition_audit_consistent"]["encoded_fields"]
            ok = summ["different_audit_times_not_compared"] >= 1
        check("12 different-audit_times lines counted as not compared in "
              "the log", ok)
        # (g) old-format lines (no audit_times) -> not compared, logged
        recs = lines()
        for r in recs:
            r.pop("audit_times", None)
            r.pop("identity_sha256", None)
        write_lines(recs)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", out])
        ok = p.returncode == 0
        if ok:
            summ = json.load(open(os.path.join(
                out, "reduce_log.json")))["checks"][
                "condition_audit_consistent"]["encoded_fields"]
            ok = summ["old_format_lines_without_audit_times_not_compared"] \
                == len(recs)
        check("12 old-format lines (no audit_times) accepted and counted as "
              "'not compared'", ok, f"rc={p.returncode}")
        # (h) 1-deg integral disagreeing with the recomputed one (a patch
        # condition, not base, whose recomputed value is trivially 0)
        recs = lines()
        for r in recs:
            if r["cond_id"] != "base":
                r["integral_1deg_K_km2"] *= 1.01
                break
        write_lines(recs)
        attempt("integral_1deg_K_km2 != recomputed dSST integral -> error",
                ["recomputed from the dSST file"])
        # (i) a nonzero perturbation with zero encoded change
        recs = lines()
        for r in recs:
            if r["cond_id"].startswith("IP"):
                r["encoded_condition_n_changed"] = 0
                break
        write_lines(recs)
        attempt("non-zero perturbation with encoded_n_changed = 0 -> error",
                ["must be", "non-zero perturbation"])
    finally:
        restore_file(audit_path, audit_orig)
    p = run_cli(["--run-dir", run, "--geometry", geom, "--ocean-mask-hpx",
                 mask, "--out-dir", out])
    check("12 restored audit reduces cleanly", p.returncode == 0)


# ------------------------------------------- test 14: fixture structure

def test_14_fixtures():
    """Real v2 metadata (smoke run) as fixed samples (audit R8 #14)."""
    man = rr.load_manifest(FIXTURES)
    ok = (man["run_name"] == "smoke_v2" and man["n_blocks"] == 2
          and len(man["cond_order"]) == 14 and man["months"] ==
          list(range(1, 13)) and man["units_expected"] == 336)
    check("14 fixture run_manifest.json parses (14 conds x 12 months x 2)",
          ok)
    ident = rr.load_identity(FIXTURES, man)
    check("14 fixture identity: canonical payload digest matches the stored "
          "identity_sha256 and the manifest",
          ident["identity_sha256"] ==
          "5c191341dd40d6522561befeb752668ee8e62f1a5fffe91100ada4e9e09dfb86"
          and ident["time_seed"] == 20260920
          and ident["seed_base"] == 20260919
          and ident["input_sha256"]["ocean_mask_nc"] ==
          "d86db9377814f703808d040868caa9aeafe5a509d4bc35198e95c5cbe3bd7b2c",
          f"model {ident.get('model')}, checkpoints {len(ident['checkpoints'])}")
    tt = json.load(open(os.path.join(FIXTURES, "time_table.json")))
    table = rr.load_time_table(FIXTURES, ident, man["months"], man["n_blocks"])
    check("14 fixture time_table.json equals the recomputation from "
          "time_seed 20260920", table == tt["times"])

    audit, summary = rr.load_condition_audit(FIXTURES, man, {})
    ok = (len(audit) == 14 and summary["records"] == 28
          and summary["encoded_fields"]
          ["old_format_lines_without_audit_times_not_compared"] == 28
          and summary["encoded_fields"]
          ["different_audit_times_not_compared"] == 0)
    check("14 fixture condition_audit.jsonl: 28 old-format worker lines "
          "parse, are consistent, and are recorded as 'not compared'",
          ok, f"{summary['records']} records, "
              f"{summary['encoded_fields']['old_format_lines_without_audit_times_not_compared']}"
              f" old-format")

    # tampering the fixture payload (digest kept) must be rejected
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "smoke_v2_meta")
        shutil.copytree(FIXTURES, work)
        path = os.path.join(work, "experiment_identity.json")
        ident_bad = json.load(open(path))
        ident_bad["payload"]["modality"] = "ICON"     # digest not updated
        write_json(path, ident_bad)
        try:
            rr.load_identity(work, man)
            bad = False
        except rr.ReduceError as e:
            bad = "frozen identity" in str(e)
        check("14 fixture payload edited (digest kept) -> load_identity "
              "rejects", bad)


# ------------------------------------- test 14b: G4r4 real acc_v4 + inputs

def test_14b_acc_v4_fixtures():
    """Real acceptance-run v4 metadata (months 1 and 7 only) plus the real
    geometry / ocean masks: every reading-side check passes, the cross-worker
    comparison rules execute (one condition -> two workers sharing
    audit_times), and the real shape-(1,) ['NEST'] pixel_order is accepted
    (G4r4).  Tampered copies of the real geometry are rejected before the
    frozen-hash check."""
    geom = os.path.join(REAL_INPUTS, "hpx_geometry.npz")
    mask = os.path.join(REAL_INPUTS, "hpx_ocean_mask.npz")
    mask1 = os.path.join(REAL_INPUTS, "oceanonly_mask_1deg_nc3.nc")

    man = rr.load_manifest(ACC_FIXTURES)
    ok = (man["run_name"] == "acc_v4" and man["months"] == [1, 7]
          and man["n_blocks"] == 2 and len(man["cond_order"]) == 10
          and man["units_expected"] == 40
          and "unif_p2" in man["conds"]
          and man["conds"]["base"]["kind"] == "base")
    check("14b acc_v4 run_manifest.json parses (10 conds x 2 months x 2 "
          "blocks = 40 units)", ok)

    ident = rr.load_identity(ACC_FIXTURES, man)
    ok = (ident["identity_sha256"] ==
          "2f6ac33e28f92e9180b78a57d8ad121415f8fc143803cc6859d6da424520fdc1"
          and ident["time_seed"] == 20260920
          and ident["seed_base"] == 20260919
          and ident["modality"] == "ERA5"
          and ident["input_sha256"]["geometry"] == rr.sha256_file(geom)
          and ident["input_sha256"]["hpx_ocean_mask"] == rr.sha256_file(mask)
          and ident["input_sha256"]["ocean_mask_nc"] == rr.sha256_file(mask1))
    check("14b acc_v4 identity: canonical payload digest matches, immutable "
          "fields match, input_sha256 == the real files",
          ok, f"model {ident.get('model')}, {len(ident['checkpoints'])} "
              f"checkpoints")

    tt = json.load(open(os.path.join(ACC_FIXTURES, "time_table.json")))
    table = rr.load_time_table(ACC_FIXTURES, ident, man["months"],
                               man["n_blocks"])
    check("14b acc_v4 time_table.json equals the recomputation from "
          "time_seed 20260920 (months 01 and 07)", table == tt["times"])

    audit, summary = rr.load_condition_audit(ACC_FIXTURES, man, {})
    ok = (len(audit) == 10 and summary["records"] == 20
          and all(a["n_workers"] == 2 for a in audit.values())
          and all(a["has_audit_times"] for a in audit.values())
          and summary["encoded_fields"]
          ["same_audit_times_groups_compared"] == 10
          and summary["encoded_fields"]
          ["different_audit_times_not_compared"] == 0
          and summary["encoded_fields"]
          ["old_format_lines_without_audit_times_not_compared"] == 0)
    check("14b acc_v4 condition_audit.jsonl: every condition on two workers "
          "with identical audit_times -> worker rules (integrals 1e-6, "
          "max_abs/n_pix exact, encoded equal) execute and pass", ok,
          f"{summary['records']} records over {len(audit)} conditions")

    lat, lon, m1, ocean, prov = rr.load_frozen_inputs(
        ACC_FIXTURES, geom, mask, mask1, ident)
    import patchlib as pl
    lat1, _lon1, m1_full = pl.read_mask(mask1, "ocean_mask")
    w = np.cos(np.deg2rad(lat1))          # cell areas on the 1-deg grid
    area_frac = float(((m1_full == 1.0).sum(axis=1) * w).sum()
                      / (w.sum() * m1_full.shape[1]))
    ok = (prov["geometry"]["sha256"] == ident["input_sha256"]["geometry"]
          and prov["ocean_mask_1deg"]["sha256"]
          == ident["input_sha256"]["ocean_mask_nc"]
          and prov["ocean_mask_hpx"]["sha256"]
          == ident["input_sha256"]["hpx_ocean_mask"]
          and lat.shape == (rr.NPIX,) and np.isfinite(lat).all()
          and int(ocean.sum()) > 0
          and abs(float(ocean.mean()) - area_frac) < 0.005)
    check("14b real geometry + HEALPix mask + frozen 1-deg nc3 pass "
          "load_frozen_inputs (shape-(1,) pixel_order accepted, mask equals "
          "the re-derived one; pixel ocean fraction = the AREA fraction of "
          "the freeze, not the cell fraction)", ok,
          f"ocean {int(ocean.sum())}/{rr.NPIX} pixels "
          f"({float(ocean.mean()):.4f}) vs area fraction {area_frac:.4f} "
          f"(cell fraction {float((m1_full == 1.0).mean()):.4f})")

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        g = os.path.join(tmp, "hpx_geometry.npz")
        cases = [
            ("pixel_order shape (2,)", {"pixel_order":
                                        np.array(["NEST", "NEST"])},
             "shape (2,)"),
            ("pixel_order 'RING'", {"pixel_order": np.array(["RING"])},
             "!= NEST"),
            ("pixel_order b'NEST' (bytes)", {"pixel_order":
                                             np.array([b"NEST"])},
             "byte strings"),
            ("nside float scalar", {"nside": np.float64(64.0)},
             "0-dim integer"),
            ("nside shape (1,)", {"nside": np.array([64], dtype=np.int64)},
             "0-dim integer"),
        ]
        for name, change, want in cases:
            shutil.copy(geom, g)
            rewrite_npz(g, **change)
            try:
                rr.load_frozen_inputs(ACC_FIXTURES, g, mask, mask1, ident)
                msg = ""
            except rr.ReduceError as e:
                msg = str(e)
            check(f"14b real geometry with {name} -> rejected (before the "
                  f"frozen-hash check)", want in msg, msg[:90])


# ------------------------------------- test 14c: G4r5 mask from real geometry

def test_14c_hpx_mask_build():
    """make_hpx_mask shares the reducer's geometry-metadata rule (G4r5: its
    own str()-based check rejected the real shape-(1,) ['NEST'] pixel_order
    while the reducer accepted it) and rebuilding the mask from the frozen
    real inputs reproduces the frozen HEALPix mask exactly."""
    import tempfile
    import make_hpx_mask as mhm
    geom = os.path.join(REAL_INPUTS, "hpx_geometry.npz")
    mask1 = os.path.join(REAL_INPUTS, "oceanonly_mask_1deg_nc3.nc")
    ref = np.load(os.path.join(REAL_INPUTS, "hpx_ocean_mask.npz"))["ocean"]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "hpx_ocean_mask.npz")
        ocean = mhm.build_mask(mask1, "ocean_mask", geom, out)
        saved = np.load(out)["ocean"]
        check("14c mask built from the REAL geometry fixture (0-dim int64 "
              "nside, shape-(1,) ['NEST']) equals the frozen "
              "hpx_ocean_mask.npz pixel-for-pixel",
              ocean.dtype == np.bool_ and ocean.shape == (mhm.NPIX,)
              and np.array_equal(ocean, ref) and np.array_equal(saved, ref),
              f"{int(ocean.sum())}/{ocean.size} ocean pixels")
        # the 0-dim pixel_order storage is accepted too (the interface fixes
        # the values, not the shape)
        g0 = os.path.join(tmp, "g0.npz")
        shutil.copy(geom, g0)
        rewrite_npz(g0, pixel_order=np.array("NEST"))
        lat, lon = mhm.validate_geometry(g0)
        check("14c make_hpx_mask accepts the 0-dim 'NEST' storage variant",
              lat.shape == (mhm.NPIX,) and lon.shape == (mhm.NPIX,))
        cases = [
            ("pixel_order shape (2,)", {"pixel_order":
                                        np.array(["NEST", "NEST"])},
             "shape (2,)"),
            ("pixel_order 'RING'", {"pixel_order": np.array(["RING"])},
             "!= NEST"),
            ("pixel_order b'NEST' (bytes)", {"pixel_order":
                                             np.array([b"NEST"])},
             "byte strings"),
            ("nside float scalar", {"nside": np.float64(64.0)},
             "0-dim integer"),
            ("nside shape (1,)", {"nside": np.array([64], dtype=np.int64)},
             "0-dim integer"),
            ("nside 32", {"nside": np.int64(32)}, "!= 64"),
        ]
        for name, change, want in cases:
            g = os.path.join(tmp, "g.npz")
            shutil.copy(geom, g)
            rewrite_npz(g, **change)
            try:
                mhm.validate_geometry(g)
                msg = ""
            except SystemExit as e:
                msg = str(e)
            check(f"14c make_hpx_mask rejects {name} with the reducer's "
                  f"message (one rule, not two)", want in msg, msg[:90])


# --------------------------------------------------------------- test 2

def test_2_block_se():
    """Block SE: with within-block correlation, SE from block means matches
    the Monte-Carlo sd of the monthly mean (< 10%); the '4 independent
    samples' SE is far too small.  Blocks are the independent units (R6 #3)."""
    rng = np.random.default_rng(42)
    n_blocks, bs, n_draws = 4, 4, 2000
    sigma_blk, sigma_samp = 1.0, 1.0     # block-correlated + per-sample noise
    means = np.empty(n_draws)
    se_blocks = np.empty(n_draws)
    se_naive = np.empty(n_draws)
    for d in range(n_draws):
        blk = rng.normal(size=n_blocks)[:, None] * sigma_blk
        blk = np.repeat(blk, bs, axis=1)                    # shared in block
        samp = rng.normal(size=(n_blocks, bs)) * sigma_samp
        x = blk + samp                                       # (n_blocks, 4)
        means[d] = x.mean()
        _n, _m, se = rr.block_monthly_stats(x.mean(axis=1)[:, None])
        se_blocks[d] = float(se[0])
        se_naive[d] = x.std(ddof=1) / math.sqrt(n_blocks * bs)
    mc = means.std(ddof=1)
    ratio_block = se_blocks.mean() / mc
    ratio_naive = se_naive.mean() / mc
    check("2 block SE vs 2000-draw MC sd (< 10%)", abs(ratio_block - 1) < 0.10,
          f"E[block SE]/MC = {ratio_block:.3f}, MC sd = {mc:.4f}")
    check("2 '4 independent samples' SE clearly too small under block "
          "correlation", ratio_naive < 0.8,
          f"E[naive SE]/MC = {ratio_naive:.3f} (theory ~ 1/2 for "
          "block-only noise)")


def test_2b_block_se_run(cache):
    """End-to-end: reduce SE on the block-noise run matches the known sigma."""
    run = msr.ensure_blocky_run(cache)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    red = os.path.join(cache, "reduce_blocky")
    reduce_run(run, red)
    pm = read_csv(os.path.join(red, "paired_monthly.csv"))
    sigma = dict(truth["noise"]["sigma"])
    sigma["rtnet_rel"] = math.sqrt(sigma["rsut"] ** 2 + sigma["rlut"] ** 2)
    ratios = []
    for r in pm:
        if r["region"] != "glob" or r["cond_id"] == "zero":
            continue          # zero carries no condition noise by design
        sig = truth["noise"]["block_amp"] * sigma[r["var"]] / math.sqrt(49152.0)
        ratios.append(float(r["se"]) * math.sqrt(int(r["n_blocks"])) / sig)
    mean_ratio = float(np.mean(ratios))
    # E[sd of B blocks]/sigma = c4(B) ~ 0.9213 for B=4
    check("2b blocky run: monthly SE matches sigma c4(4) sqrt(2)/sqrt(npix)",
          0.80 <= mean_ratio <= 1.05,
          f"mean se*sqrt(B)/sigma = {mean_ratio:.3f} over {len(ratios)} rows "
          f"(E ~ 0.92 for B=4)")


# --------------------------------------------------------------- test 3

def test_3_season_weights(cache):
    w = rr.season_weight([12, 1, 2])
    hand = np.array([31 / 90, 31 / 90, 28 / 90])
    check("3 DJF calendar-day weights = 31/90, 31/90, 28/90",
          np.allclose(w, hand), f"{w.round(6).tolist()}")

    red = os.path.join(cache, "reduce_djf_clean")
    run = msr.ensure_djf_run(cache)
    reduce_run(run, red)
    wm = read_csv(os.path.join(red, "wc_monthly.csv"))
    ws = read_csv(os.path.join(red, "wc_seasonal.csv"))
    mon = [find(wm, pair_id="IP01_a2", month=m, var="t850", region="glob")
           for m in (12, 1, 2)]
    means = np.array([float(r["mean"]) for r in mon])
    ses = np.array([float(r["se"]) for r in mon])
    r = find(ws, pair_id="IP01_a2", season="DJF", var="t850", region="glob")
    exp_mean = float(np.dot(hand, means))
    exp_se = float(np.sqrt(np.dot(hand ** 2, ses ** 2)))
    ok = (abs(float(r["mean"]) - exp_mean) <= 1e-12 * max(abs(exp_mean), 1e-30)
          and abs(float(r["se"]) - exp_se) <= 1e-12 * max(abs(exp_se), 1e-30)
          and r["n_months"] == "3"
          and r["n_blocks_total"] == str(sum(int(m["n_blocks"]) for m in mon)))
    check("3 wc seasonal = day-weighted mean, se = sqrt(sum w^2 se^2)", ok,
          f"mean {r['mean'][:10]} vs {exp_mean:.6g}")

    # missing months -> season absent everywhere (the old all-NaN fields_wc
    # bug stays fixed): partial-season run reduces but writes no DJF rows
    part = os.path.join(cache, "partial_run")
    if not os.path.exists(os.path.join(part, "run_manifest.json")):
        msr.build_run(part, n_patches=3, months=[1, 2], n_blocks=2,
                      shared_noise_amp=0.5, cond_noise_amp=0.05, seed_base=9000)
    pred = os.path.join(cache, "reduce_partial")
    reduce_run(part, pred)
    ws5 = read_csv(os.path.join(pred, "wc_seasonal.csv"))
    with np.load(os.path.join(pred, "fields_wc", "IP01_a2.npz")) as z:
        allnan = bool(np.all(np.isnan(z["mean"])))
    check("3 months 1,2 only -> no seasonal rows, fields all NaN",
          len(ws5) == 0 and allnan,
          f"{len(ws5)} rows; fields all-NaN={allnan}")


# --------------------------------------------------------------- test 4

def test_4_rtnet_rel():
    """rtnet_rel is derived per sample: its SE differs from combining the two
    channel SEs (correlated channels) and matches the Monte-Carlo truth."""
    rng = np.random.default_rng(7)
    n_blocks, bs = 6, 4
    rho, s1, s2 = 0.8, 1.0, 1.0
    n_draws = 2000
    se_derived = np.empty(n_draws)
    se_naive = np.empty(n_draws)
    means = np.empty(n_draws)
    for d in range(n_draws):
        z = rng.normal(size=(n_blocks, bs))
        w = rng.normal(size=(n_blocks, bs))
        rsut = s1 * z
        rlut = rho * s2 * z + math.sqrt(1 - rho ** 2) * s2 * w
        x = np.stack([rsut.reshape(-1), rlut.reshape(-1)],
                     axis=1)[:, :, None]           # (B*4 samples, 2 vars, 1)
        out, varnames = rr.extend_variables(x, ["rsut", "rlut"])
        assert varnames[-1] == "rtnet_rel"
        rtnet = out[:, -1, 0].reshape(n_blocks, bs)   # per sample, per block
        _n, _m, se = rr.block_monthly_stats(rtnet.mean(axis=1)[:, None])
        se_derived[d] = float(se[0])
        _n1, _m1, se1 = rr.block_monthly_stats(rsut.mean(axis=1)[:, None])
        _n2, _m2, se2 = rr.block_monthly_stats(rlut.mean(axis=1)[:, None])
        se_naive[d] = math.sqrt(float(se1[0]) ** 2 + float(se2[0]) ** 2)
        means[d] = rtnet.mean()
    mc = means.std(ddof=1)
    check("4 rtnet_rel per-sample SE matches MC (< 10%)",
          abs(se_derived.mean() / mc - 1) < 0.10,
          f"E[SE_derived]/MC = {se_derived.mean() / mc:.3f}")
    check("4 naive sqrt(se_rsut^2 + se_rlut^2) underestimates (correlated)",
          se_naive.mean() / se_derived.mean() < 0.9,
          f"naive/derived = {se_naive.mean() / se_derived.mean():.3f} "
          f"(theory sqrt(2/(2+2rho)) = "
          f"{math.sqrt(2 / (2 + 2 * rho)):.3f} for rho=0.8)")


def test_4b_rtnet_truth(cache):
    """On the noise-free run the derived rtnet_rel sensitivity equals the sum
    of the rsut and rlut sensitivities (region glob)."""
    run = msr.ensure_zero_noise_run(cache)
    red = os.path.join(cache, "reduce_zero_noise")
    reduce_run(run, red)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    pid = next(iter(truth["S_true"]))
    ws = read_csv(os.path.join(red, "wc_seasonal.csv"))
    got = {}
    for v in ("rsut", "rlut", "rtnet_rel"):
        r = find(ws, pair_id=f"{pid}_a2", season="DJF", var=v, region="glob")
        got[v] = float(r["mean"])
    conds = read_csv(os.path.join(red, "conditions.csv"))
    I = {c["cond_id"]: float(c["integral_1deg_K_km2"]) for c in conds}
    denom = I[f"{pid}_w"] - I[f"{pid}_c"]
    s_rtnet = got["rtnet_rel"] / denom
    exp = truth["S_eff"]["a2"][pid]["rtnet_rel"]
    check("4b rtnet_rel S = S_rsut + S_rlut truth (noise-free run)",
          abs(s_rtnet * 1e9 - exp) / abs(exp) < 1e-6,
          f"S_rtnet_rel = {s_rtnet * 1e9:.6f}e-9 vs truth {exp:.6f}")


# -------------------------------------------------------------- test 10

def test_10_exploratory(cache):
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    red = os.path.join(cache, "reduce_exploratory")
    if os.path.exists(red):
        shutil.rmtree(red)
    victims = [unit_npz(run, "IP01_w", 1, 0), unit_npz(run, "IP01_c", 1, 0),
               unit_npz(run, "zero", 2, 1)]
    backups = []
    for v in victims:
        b = v + ".bak_x"
        shutil.move(v, b)
        backups.append((v, b))
    try:
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red])
        msg = p.stderr + p.stdout
        named = all(t in msg for t in ("IP01_w m01 b000", "IP01_c m01 b000",
                                       "zero m02 b001"))
        check("10 missing units: default errors and names every one",
              p.returncode != 0 and named,
              f"rc={p.returncode}; {last_message(msg, 120)}")
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir", red,
                     "--allow-incomplete"])
        check("10 --allow-incomplete exits 0", p.returncode == 0,
              f"rc={p.returncode}")
        files = sorted(os.listdir(red))
        suffixed = [f for f in files if f.endswith(".csv")
                    or f.endswith(".json") or f.endswith(".npz")]
        ok_names = all(f.endswith("_EXPLORATORY.csv")
                       or f.endswith("_EXPLORATORY.json")
                       or f.endswith("_EXPLORATORY.npz")
                       or f in ("fields", "fields_wc", "MANIFEST.json",
                                "sst_following_blocks")
                       for f in suffixed)
        n_out = len([f for f in suffixed if "_EXPLORATORY" in f])
        check("10 every output file name carries _EXPLORATORY (MANIFEST "
              "excepted)", ok_names and n_out >= 10,
              f"{n_out} suffixed files of {len(suffixed)} top-level entries")
        log = json.load(open(os.path.join(red,
                                          "reduce_log_EXPLORATORY.json")))
        pm = read_csv(os.path.join(red, "paired_monthly_EXPLORATORY.csv"))
        r1 = find(pm, cond_id="IP01_w", month=1, var="t850", region="glob")
        r2 = find(pm, cond_id="zero", month=2, var="t850", region="glob")
        ok = (log["exploratory"] is True
              and len(log["units_missing"]) == 3
              and log["blocks_used_paired"]["IP01_w"]["1"] == 1
              and log["blocks_used_paired"]["IP01_c"]["1"] == 1
              and log["blocks_used_paired"]["zero"]["2"] == 1
              and log["blocks_used_wc"]["IP01_a2"]["1"] == 1
              and r1["n_blocks"] == "1" and r1["se"] == "nan"
              and r2["n_blocks"] == "1")
        check("10 log records per-condition/month pair counts; se NaN at 1 "
              "block", ok,
              f"IP01_w m1 paired={log['blocks_used_paired']['IP01_w']['1']}, "
              f"IP01_a2 wc m1={log['blocks_used_wc']['IP01_a2']['1']} "
              f"(both arms keep block 1)")
    finally:
        for v, b in backups:
            shutil.move(b, v)
    p = run_cli(["--run-dir", run, "--geometry", geom,
                 "--ocean-mask-hpx", mask, "--out-dir", red])
    check("10 restored run reduces cleanly", p.returncode == 0)


# ----------------------------- R8c rework regressions (G4r7: card #1/#4/#8)

R8C_ZERO_POSITIONS = ((0, 1, 7), (3, 5, 49151), (2, 0, 0))


def test_18_r8c_zero_check(cache):
    """R8c #1: the zero check must report the TRUE flat argmax (sample,
    variable, pixel) -- read via unravel_index, not the old divmod chain that
    misdecoded the flat index -- and must track every kind == 'zero'
    condition by its real name instead of cid == 'zero'."""
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    variables = list(json.load(open(os.path.join(run, "run_manifest.json")))
                     ["variables"])
    victim = unit_npz(run, "zero", 1, 0)
    original = read_bytes(victim)
    try:
        for k, iv, pix in R8C_ZERO_POSITIONS:
            with np.load(victim, allow_pickle=False) as z:
                fields = z["fields"].copy()
            fields[k, iv, pix] += 1.0
            rewrite_npz(victim, fields=fields)
            red = os.path.join(cache, f"reduce_r8c_zero_{k}_{iv}_{pix}")
            if os.path.exists(red):
                shutil.rmtree(red)
            p = run_cli(["--run-dir", run, "--geometry", geom,
                         "--ocean-mask-hpx", mask, "--out-dir", red])
            ok, info = p.returncode == 0, f"rc={p.returncode}"
            if ok:
                zc = json.load(open(os.path.join(red, "reduce_log.json"))
                               )["zero_check"]
                # float32 storage: +1 K on an O(1e-5) field moves the last
                # bits, so the recovered max is 1 K to float32 precision
                ok = (zc["status"] == "fail"
                      and abs(zc["max_abs_diff"] - 1.0) < 1e-6
                      and zc["where"]["k"] == k
                      and zc["where"]["var"] == variables[iv]
                      and zc["where"]["pixel"] == pix
                      and zc["where"]["month"] == 1
                      and zc["where"]["block"] == 0)
                info = (f"max {zc['max_abs_diff']}, where {zc['where']}")
            else:
                info = (p.stderr.strip().splitlines() or [""])[-1][:110]
            check(f"18 nonzero d[{k},{iv},{pix}] = 1 K -> FAIL reporting the "
                  f"true position (sample {k}, var {variables[iv]}, pixel "
                  f"{pix})", ok, info)
            restore_file(victim, original)

        # ---- a RENAMED zero condition (kind zero, cond_id zero_b): the
        # check must follow kind, not the literal cid, and name it
        man_path = os.path.join(run, "run_manifest.json")
        audit_path = os.path.join(run, "condition_audit.jsonl")
        man_orig = read_bytes(man_path)
        audit_orig = read_bytes(audit_path)
        try:
            man = json.loads(man_orig)
            zb = dict(next(c for c in man["conditions"]
                           if c["cond_id"] == "zero"))
            zb["cond_id"] = "zero_b"
            man["conditions"].append(zb)
            man["units_expected"] += len(man["months"]) * man["n_blocks"]
            write_json(man_path, man)
            recs = [json.loads(l) for l in audit_orig.decode().splitlines()
                    if l.strip()]
            for r in [x for x in recs if x["cond_id"] == "zero"]:
                zb_line = dict(r)
                zb_line["cond_id"] = "zero_b"
                recs.append(zb_line)
            with open(audit_path, "w") as f:
                for r in recs:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
            for m in man["months"]:
                for b in range(man["n_blocks"]):
                    dst = unit_npz(run, "zero_b", m, b)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(unit_npz(run, "zero", m, b), dst)
                    rewrite_npz(dst, cond_id=np.array("zero_b", dtype="<U64"))
            red = os.path.join(cache, "reduce_r8c_zero_renamed")
            if os.path.exists(red):
                shutil.rmtree(red)
            p = run_cli(["--run-dir", run, "--geometry", geom,
                         "--ocean-mask-hpx", mask, "--out-dir", red])
            ok, info = p.returncode == 0, f"rc={p.returncode}"
            if ok:
                zc = json.load(open(os.path.join(red, "reduce_log.json"))
                               )["zero_check"]
                ok = (zc["status"] == "pass"
                      and sorted(zc.get("conditions_checked", []))
                      == ["zero", "zero_b"])
                info = (f"status {zc['status']}, checked "
                        f"{zc.get('conditions_checked')}")
            check("18 renamed zero condition (kind zero) is checked under its "
                  "real name too (clean run: pass, both names recorded)", ok,
                  info)
            zbv = unit_npz(run, "zero_b", 2, 1)
            with np.load(zbv, allow_pickle=False) as z:
                fields = z["fields"].copy()
            fields[1, 2, 24680] += 0.5
            rewrite_npz(zbv, fields=fields)
            red = os.path.join(cache, "reduce_r8c_zero_renamed_bad")
            if os.path.exists(red):
                shutil.rmtree(red)
            p = run_cli(["--run-dir", run, "--geometry", geom,
                         "--ocean-mask-hpx", mask, "--out-dir", red])
            ok, info = p.returncode == 0, f"rc={p.returncode}"
            if ok:
                zc = json.load(open(os.path.join(red, "reduce_log.json"))
                               )["zero_check"]
                ok = (zc["status"] == "fail"
                      and abs(zc["max_abs_diff"] - 0.5) < 1e-12
                      and zc["where"]["cond_id"] == "zero_b"
                      and zc["where"]["k"] == 1
                      and zc["where"]["var"] == variables[2]
                      and zc["where"]["pixel"] == 24680)
                info = f"max {zc['max_abs_diff']}, where {zc['where']}"
            check("18 the error living ONLY in zero_b -> FAIL naming zero_b "
                  "at the true position", ok, info)
        finally:
            restore_file(man_path, man_orig)
            restore_file(audit_path, audit_orig)
            shutil.rmtree(os.path.join(run, "units", "zero_b"),
                          ignore_errors=True)
        p = run_cli(["--run-dir", run, "--geometry", geom,
                     "--ocean-mask-hpx", mask, "--out-dir",
                     os.path.join(cache, "reduce_r8c_restored")])
        check("18 restored run reduces cleanly again", p.returncode == 0,
              f"rc={p.returncode}")
    finally:
        restore_file(victim, original)


def test_19_r8c_batch_identity(cache):
    """R8c #4: the reduce batch id binds the units actually READ (with a
    content digest each), the missing keys and the full condition records --
    so filling in units of the same plan (still exploratory) changes it."""
    run = msr.ensure_djf_run(cache)
    geom, mask = geom_and_mask(run)
    man = json.load(open(os.path.join(run, "run_manifest.json")))
    cids = [c["cond_id"] for c in man["conditions"] if c["kind"] == "patch"]
    a, b = cids[0], cids[1]
    month, block = man["months"][0], 0
    originals = {}

    def red(tag):
        out = os.path.join(cache, tag)
        if os.path.exists(out):
            shutil.rmtree(out)
        rr.reduce_run(run, geom, mask, out, allow_incomplete=True)
        return json.load(open(os.path.join(out, "MANIFEST.json")))

    try:
        for cid in (a, b):
            originals[cid] = read_bytes(unit_npz(run, cid, month, block))
            os.remove(unit_npz(run, cid, month, block))
        man2 = red("reduce_r8c_batch_2missing")     # a and b missing
        restore_file(unit_npz(run, a, month, block), originals[a])
        man1 = red("reduce_r8c_batch_1missing")     # b filled back in
        ok = (isinstance(man1.get("units_read"), list) and man1["units_read"]
              and isinstance(man1.get("units_sha256"), dict)
              and isinstance(man1.get("units_missing"), list)
              and isinstance(man1.get("conditions_full"), dict)
              and set(man1["conditions_full"])
              == {c["cond_id"] for c in man["conditions"]})
        check("19 batch MANIFEST carries units_read / units_sha256 / "
              "units_missing / the full condition records", ok,
              f"{len(man1.get('units_read', []))} read, "
              f"{len(man1.get('units_missing', []))} missing, "
              f"{len(man1.get('conditions_full', {}))} of "
              f"{len(man['conditions'])} conds")
        key_a = f"{a}|m{month:02d}|b{block:03d}"
        key_b = f"{b}|m{month:02d}|b{block:03d}"
        ok = (man1.get("units_missing") == [f"{b} m{month:02d} b{block:03d}"]
              and key_b not in man1.get("units_read", [])
              and key_a in man1.get("units_read", [])
              and man1.get("units_sha256", {}).get(key_a)
              == rr.sha256_file(unit_npz(run, a, month, block)))
        check("19 units_sha256 equals the actual unit file digest; the "
              "filled-in unit is read, the other still missing", ok,
              f"missing {man1.get('units_missing')}")
        check("19 same plan, one unit filled in -> batch id CHANGES",
              man1["batch_id"] != man2["batch_id"],
              f"{man1.get('batch_id', '?')[:16]}... vs "
              f"{man2.get('batch_id', '?')[:16]}...")
    finally:
        for cid, content in originals.items():
            restore_file(unit_npz(run, cid, month, block), content)


def test_12c_r8c_audit_per_row():
    """R8c #8: the zero / non-zero encoded-change rule holds on EVERY worker
    line.  The real old-format smoke fixture has two workers per condition
    and no audit_times; editing the second worker of IP13_w to zero encoded
    changes must be rejected even though cross-worker equality is not
    compared."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "smoke_v2_meta")
        shutil.copytree(FIXTURES, work)
        path = os.path.join(work, "condition_audit.jsonl")
        recs = [json.loads(l) for l in open(path) if l.strip()]
        first_worker = next(r["worker"] for r in recs
                            if r["cond_id"] == "IP13_w")
        edited = 0
        for r in recs:
            if r["cond_id"] == "IP13_w" and r["worker"] != first_worker:
                r["encoded_condition_max_abs_diff"] = 0.0
                r["encoded_condition_n_changed"] = 0
                edited += 1
        assert edited == 1, "fixture shape changed"
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        man = rr.load_manifest(work)
        try:
            rr.load_condition_audit(work, man, {})
            ok, msg = False, "accepted (bug: only the first worker checked)"
        except rr.ReduceError as e:
            ok = ("encoded_condition_max_abs_diff" in str(e)
                  and "must be" in str(e))
            msg = str(e)[:120]
        check("12c real old-format fixture: second worker of IP13_w with both "
              "encoded-change fields 0 -> rejected", ok, msg)
    audit, summary = rr.load_condition_audit(FIXTURES, rr.load_manifest(FIXTURES), {})
    check("12c pristine fixture still accepted (14 conditions, 28 lines)",
          len(audit) == 14 and summary["records"] == 28,
          f"{len(audit)} conds, {summary['records']} lines")


# ----------------------------------------------------------------- main

def main():
    os.makedirs(CACHE, exist_ok=True)
    run = msr.ensure_djf_run(CACHE)
    red = os.path.join(CACHE, "reduce_djf_clean")
    reduce_run(run, red)
    test_0_layout(red, run)
    test_1_keys(CACHE)
    test_1b_identity_binding(CACHE)
    test_1c_geometry_meta()
    test_3b_batches(CACHE)
    test_7_zero(CACHE)
    test_12_condition_audit(CACHE)
    test_14_fixtures()
    test_14b_acc_v4_fixtures()
    test_14c_hpx_mask_build()
    test_2_block_se()
    test_2b_block_se_run(CACHE)
    test_3_season_weights(CACHE)
    test_4_rtnet_rel()
    test_4b_rtnet_truth(CACHE)
    test_10_exploratory(CACHE)
    test_18_r8c_zero_check(CACHE)
    test_19_r8c_batch_identity(CACHE)
    test_12c_r8c_audit_per_row()
    print(f"\n{PASS_COUNT[0]} PASS, {len(FAILURES)} FAIL"
          + ("  (FAILURES: " + ", ".join(FAILURES) + ")" if FAILURES else ""))
    print(f"(synthetic data cached in {CACHE}; remove to regenerate)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
