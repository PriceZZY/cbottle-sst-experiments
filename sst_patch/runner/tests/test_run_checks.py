#!/usr/bin/env python3
"""Local self-test for run_checks.py — the R7d rework's shared integrity
checks (launch records, history / snapshot association, env-log launch
binding, unit-to-launch config_sha256 attribution, the condition-audit type
gate, byte-level zero/base comparison, latent-record schema and the
during-run evidence gaps).  Every R7d counterexample named for these rules
has a regression here, driven directly against the module (the watchdog
drives the same functions end to end in test_watch_run.py).  Run:
python3 sst_patch/tests/test_run_checks.py
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))        # sst_patch/
sys.path.insert(0, str(HERE))               # the mock test module
import launch_workers as lw                 # noqa: E402
import run_checks as rck                    # noqa: E402
import runner_core as rc                    # noqa: E402
import test_run_worker_mock as twm          # noqa: E402
import test_watch_run as twr                # noqa: E402
import watch_run as watch                   # noqa: E402

FAILURES = []
TOTAL = 0


def check(name, cond, info=""):
    global TOTAL
    TOTAL += 1
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


def simulated_proc(fn, *args):
    """Run a fixture as on Linux when all placeholder pids are gone."""
    saved = (rck.have_proc, rck.proc_start_time)
    rck.have_proc = lambda: True
    rck.proc_start_time = lambda pid: None
    try:
        return fn(*args)
    finally:
        rck.have_proc, rck.proc_start_time = saved


def fixture(root, name):
    """One complete mock run (16 units, zero condition, launch record) via
    test_watch_run.make_run; returns the usual tuple plus the manifest."""
    cfg, cfg_path, out_root, stamp, snap, units = twr.make_run(root, name)
    with open(lw.manifest_path(out_root)) as f:
        man = json.load(f)
    return cfg, cfg_path, out_root, stamp, snap, units, man


def add_second_launch(root, out_root, cfg_path, cfg, stamp2, same_config=True):
    """Register a second launch of the run: a new snapshot (same bytes when
    same_config, else n_blocks grown to 3), a manifest entry and a launch
    record.  Returns (snap2, sha2, conds)."""
    if same_config:
        cfg2_path = cfg_path
    else:
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["n_blocks"] = 3
        cfg2_path = str(Path(root) / "cfg_nb3.json")
        Path(cfg2_path).write_text(json.dumps(cfg2, indent=2) + "\n")
    snap2, sha2 = lw.write_config_snapshot(out_root, cfg2_path, stamp2)
    cfg2 = rc.load_config(cfg2_path)
    conds = rc.load_conditions(cfg2)
    with open(lw.manifest_path(out_root)) as f:
        identity_sha = json.load(f)["identity_sha256"]
    err = lw.commit_manifest(out_root, cfg2, sha2, conds, identity_sha,
                             rc.utc_now(), os.path.basename(snap2))
    assert err is None, err
    # R7e #2: distinct real (exited) pids, not the placeholder 0
    dead = [subprocess.Popen(["/bin/sleep", "0.05"]) for _ in range(3)]
    for p in dead:
        p.wait()
    rck.write_launch_record(out_root, stamp2, rck.make_launch_record(
        out_root, stamp2, os.path.basename(snap2), sha2, cfg2, conds,
        [(w, w, dead[w].pid, None) for w in range(3)], 2))
    return str(snap2), sha2, conds


# ------------------------------------------------------------- launch records
def test_launch_record(root):
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "lrec")
    doc, probs = rck.read_launch_record(out_root, stamp)
    check("1 launch record: readable, latest stamp resolves, expected "
          "workers with pid + (platform) starttime, digests per worker",
          probs == [] and rck.latest_launch_stamp(out_root) == stamp
          and doc["launch_no"] == 1 and doc["launch_utc"] == stamp
          and doc["n_workers"] == 3
          and [w["k"] for w in doc["workers"]] == [0, 1, 2]
          and all(isinstance(w["pid"], int)
                  and (w["proc_start_time"] is None
                       or isinstance(w["proc_start_time"], int))
                  for w in doc["workers"])
          and [a["n_units"] for a in doc["assignment"]]
          == [len(rc.partition(units, k, 3)) for k in range(3)],
          str(doc)[:150])
    assign, aproblems = rck.launch_assignment(out_root, doc)
    check("1 assignment recomputed from the snapshot matches the recorded "
          "digests; the structural checks pass",
          not aproblems and not rck.launch_record_problems(out_root, stamp, doc)
          and not rck.existing_launch_record_problems(out_root, man)
          and assign[0] == {(u["cond_id"], u["month"], u["block"])
                            for u in rc.partition(units, 0, 3)},
          str(aproblems))
    e = None
    try:
        rck.write_launch_record(out_root, stamp, doc)
    except ValueError as ex:
        e = ex
    check("1 a launch record is never overwritten (like snapshots)",
          e is not None and "refusing to overwrite" in str(e))
    check("1 commit_name_problems refuses a stamp whose launch record "
          "already exists (read-only, before any write)",
          any("launch record" in p for p in
              lw.commit_name_problems(out_root, 3, stamp)))
    # malformed records are named, never raised (R7d #3)
    p = rck.launch_record_path(out_root, stamp)
    keep = Path(p).read_text()
    for name, broken in (
            ("workers=[]", dict(doc, workers=[], assignment=[])),
            ("pid not an integer", dict(doc, workers=[{"k": 0, "gpu": 0,
                                                       "pid": "x"}])),
            ("wrong schema", dict(doc, schema="other")),
            ("duplicate k", dict(doc, workers=doc["workers"]
                                 + [doc["workers"][0]])),
            ("missing keys", {"launch_utc": stamp})):
        Path(p).write_text(json.dumps(broken, indent=2, sort_keys=True))
        probs = rck.launch_record_problems(out_root, stamp, broken)
        check(f"1 malformed launch record ({name}) -> named problems, no "
              "exception", bool(probs), str(probs)[:120])
    # a tampered assignment digest disagrees with the snapshot's partition
    tampered = dict(doc, assignment=[dict(a, n_units=a["n_units"] + 1)
                                     for a in doc["assignment"]])
    Path(p).write_text(json.dumps(tampered, indent=2, sort_keys=True))
    _assign, aproblems = rck.launch_assignment(out_root, tampered)
    check("1 assignment digest not matching the snapshot partition -> named",
          any("!= the partition recomputed from the snapshot" in q
              for q in aproblems), str(aproblems)[:140])
    Path(p).write_text(keep)


def test_g3r15_launch_file_rules(root):
    """Strictly distinguish successful launch records from failed-launch
    diagnostics, and give each malformed failed record a named problem."""
    d = Path(root) / "g3r15_names" / "logs"
    d.mkdir(parents=True)
    good = "20260919T120000Z"
    (d / f"launch_{good}.json").write_text("{}\n")
    (d / "launch_failed_20260919T130000Z.json").write_text("{}\n")
    (d / "launch_foo.json").write_text("{}\n")
    (d / f"launch_{good}.json.tmp").write_text("{}\n")
    run_root = str(d.parent)
    check("G3r15 launch record names use an exact UTC stamp: launch_failed, "
          "launch_foo and .json.tmp are excluded; latest is the real launch",
          rck.list_launch_stamps(run_root) == [good]
          and rck.latest_launch_stamp(run_root) == good,
          repr(rck.list_launch_stamps(run_root)))

    _cfg, _cp, out_root, _stamp, _snap, _units, _man = fixture(
        root, "g3r15_failed_schema")
    failed_stamp = "20260919T110000Z"
    fp = twr.add_failed_launch_history(out_root, failed_stamp, True)
    cases = [
        ("not JSON", "{broken\n", "is not readable JSON"),
        ("array", "[1, 2]\n", "is not a JSON object"),
        ("missing reason",
         json.dumps({"stamp": failed_stamp, "workers": []}) + "\n",
         "missing key 'reason'"),
        ("stamp mismatch",
         json.dumps({"stamp": "20260919T105959Z", "reason": "boom",
                     "workers": []}) + "\n",
         "!= the file name's stamp"),
    ]
    for label, content, expected in cases:
        fp.write_text(content)
        probs = lw.collect_run_state(out_root)["incomplete"]
        check(f"G3r15 malformed launch_failed ({label}) -> named failed-"
              "launch problem",
              any("failed launch record" in p and expected in p
                  for p in probs), str(probs)[-300:])


def test_proc_start_time_and_tmp(root):
    st = rck.proc_start_time(os.getpid())
    check("2 proc_start_time: an int from /proc (Linux) or None without it",
          st is None or (isinstance(st, int) and st >= 0), repr(st))
    check("2 proc_start_time of a non-pid -> None",
          rck.proc_start_time(None) is None and rck.proc_start_time(-3) is None)
    d = Path(root) / "tmprun"
    d.mkdir()
    tmp, prob = rck.ensure_run_tmp(str(d))
    check("2 ensure_run_tmp creates and verifies <out_root>/_tmp",
          tmp == str(d / "_tmp") and os.path.isdir(tmp) and prob is None)
    os.chmod(d, 0o500)
    try:
        tmp2, prob2 = rck.ensure_run_tmp(str(d / "nope"))
        check("2 an unwritable out_root -> (None, named problem), no crash",
              tmp2 is None and prob2 and "cannot be created" in prob2,
              str(prob2)[:100])
    finally:
        os.chmod(d, 0o700)


# --------------------------------------------------- history association (#5)
def test_history_problems(root):
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "hist")
    check("3 clean single-launch history: no problems",
          rck.history_problems(out_root, man) == [])
    mp = Path(lw.manifest_path(out_root))
    keep = mp.read_text()
    man = json.loads(keep)
    man["config_history"][0]["n_blocks"] = 8          # the R7d counterexample
    man["config_history"][0]["cond_ids"] = ["base"]
    mp.write_text(json.dumps(man, indent=2, sort_keys=True))
    probs = rck.history_problems(out_root, man)
    check("3 R7d#5 counterexample: history entry rewritten to n_blocks=8 / "
          "cond_ids=['base'] -> judged inconsistent (snapshot n_blocks and "
          "condition set named)",
          any("snapshot n_blocks 2 != the entry's n_blocks 8" in p
              for p in probs)
          and any("the snapshot selects" in p and "base" in p
                  for p in probs), str(probs)[:200])
    man = json.loads(keep)
    man["config_history"][0]["config_snapshot"] = "config_ghost.json"
    mp.write_text(json.dumps(man, indent=2, sort_keys=True))
    probs = rck.history_problems(out_root, man)
    check("3 a history entry whose snapshot is missing -> named",
          any("snapshot is missing" in p for p in probs), str(probs)[:140])
    # growth violations need two entries: shrink the second
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "hist2")
    stamp2 = "20260919T130000Z"
    add_second_launch(root, out_root, cfg_path, cfg, stamp2,
                      same_config=False)          # n_blocks 2 -> 3, new conds
    mp = Path(lw.manifest_path(out_root))
    keep = mp.read_text()
    man = json.loads(keep)
    man["config_history"][1]["n_blocks"] = 1
    man["config_history"][1]["cond_ids"] = ["base"]
    mp.write_text(json.dumps(man, indent=2, sort_keys=True))
    probs = rck.history_problems(out_root, man)
    check("3 second entry shrinking blocks / dropping conditions -> both "
          "growth rules named",
          any("n_blocks may only grow over launches" in p for p in probs)
          and any("disappeared since the previous launch" in p
                  for p in probs), str(probs)[:220])
    mp.write_text(keep)
    man = json.loads(keep)
    man["n_blocks"] = 99
    probs = rck.history_problems(out_root, man)
    check("3 last entry disagreeing with the current manifest -> named",
          any("!= the current manifest's" in p for p in probs),
          str(probs)[:140])


def test_env_launch_binding(root):
    """R7d #5 counterexample: worker 2's env record carries the FIRST
    launch's number while living under the second launch's file name."""
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "envbind")
    stamp2 = "20260919T130000Z"
    snap2, sha2, _conds = add_second_launch(root, out_root, cfg_path, cfg,
                                            stamp2, same_config=True)
    with open(lw.manifest_path(out_root)) as f:
        man = json.load(f)                 # reload: launch 2 is registered now
    # worker 2 re-sampled one unit under launch 2 (a done line of stamp2)
    prog = Path(out_root, "logs", "progress_w2.jsonl")
    prog.write_text(prog.read_text() + json.dumps(
        {"cond_id": "base", "month": 4, "block": 0, "worker": 2,
         "launch_utc": stamp2, "wall_s": 0.1, "utc": rc.utc_now()}) + "\n")
    # the correct env log for launch 2, then the tamper: internal launch_utc
    # rewritten to the FIRST launch (the R7d #5 counterexample)
    envp = Path(out_root, "logs", f"env_{stamp2}_w2.json")
    info = {"launch_utc": stamp, "identity_sha256": man["identity_sha256"],
            "config_sha256": sha2}
    envp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    writers = {(stamp, 2), (stamp2, 2)}
    probs = rck.env_log_problems(out_root, man["config_history"], writers,
                                 man["identity_sha256"])
    check("4 env log whose internal launch_utc names ANOTHER launch -> "
          "named (R7d #5)",
          any("internal launch_utc" in p and f"does not match the launch "
              "its file name claims" in p for p in probs),
          str(probs)[:200])
    envp.unlink()
    probs = rck.env_log_problems(out_root, man["config_history"], writers,
                                 man["identity_sha256"])
    check("4 env log missing for an attributed (launch, worker) -> named "
          "with the rc wording (compat)",
          any(f"env log missing for launch {stamp2} worker 2" in p
              for p in probs), str(probs)[:160])
    info2 = dict(info, identity_sha256="f" * 64, config_sha256="e" * 64)
    envp.write_text(json.dumps(info2, indent=2, sort_keys=True) + "\n")
    probs = rck.env_log_problems(out_root, man["config_history"], writers,
                                 man["identity_sha256"])
    check("4 identity / snapshot-sha binding still judged (shared rules "
          "kept)",
          any("identity_sha256" in p and "not this run's" in p
              for p in probs)
          and any("is not the launch's registered snapshot sha" in p
                  for p in probs), str(probs)[:220])


def test_unit_config_attribution(root):
    """R7d #5: a unit's config_sha256 must belong to the launch the progress
    log attributes it to."""
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "attr")
    valid_sigs = [(u["cond_id"], u["month"], u["block"]) for u in units]
    check("5 clean attribution: every unit's config_sha256 equals its "
          "launch's snapshot sha",
          rck.unit_config_attribution_problems(
              out_root, valid_sigs, man["config_history"]) == [])
    # a second launch with a DIFFERENT snapshot (n_blocks growth) claims one
    # of launch 1's units — that unit still carries launch 1's sha
    stamp2 = "20260919T130000Z"
    _snap2, sha2, _conds = add_second_launch(root, out_root, cfg_path, cfg,
                                             stamp2, same_config=False)
    prog = Path(out_root, "logs", "progress_w2.jsonl")
    prog.write_text(prog.read_text() + json.dumps(
        {"cond_id": "base", "month": 4, "block": 0, "worker": 2,
         "launch_utc": stamp2, "wall_s": 0.1, "utc": rc.utc_now()}) + "\n")
    with open(lw.manifest_path(out_root)) as f:
        man2 = json.load(f)
    probs = rck.unit_config_attribution_problems(
        out_root, valid_sigs, man2["config_history"])
    check("5 unit attributed to launch 2 while carrying launch 1's snapshot "
          "sha -> named per unit and per launch",
          len(probs) == 1 and "base/m04/b000" in probs[0]
          and f"launch {stamp2}" in probs[0]
          and "whose snapshot hashes to" in probs[0], str(probs)[:220])


# ------------------------------------------------------- audit type gate (#3)
def test_audit_gate(root):
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "gate")
    conds_by_id = {c["cond_id"]: c for c in man["conditions"]}
    raw = (Path(out_root) / "condition_audit.jsonl").read_bytes()
    lines = [json.loads(s) for s in raw.decode().splitlines() if s.strip()]
    clean = rck.condition_audit_problems(raw, man["identity_sha256"],
                                         conds_by_id, set(),
                                         os.path.join(out_root, "_tmp"))
    check("6 clean audit through the gate: no problems", clean == [],
          str(clean)[:160])
    # R7d #3: worker=[] / cond_id=[] must be NAMED, not a TypeError
    bad = dict(lines[0], worker=[], cond_id=[])
    raw_bad = raw + json.dumps(bad, sort_keys=True).encode() + b"\n"
    try:
        probs = rck.condition_audit_problems(raw_bad, man["identity_sha256"],
                                             conds_by_id, set(),
                                             os.path.join(out_root, "_tmp"))
        ok = any("malformed" in p and "worker []" in p for p in probs)
    except TypeError as e:
        ok, probs = False, [f"TypeError: {e}"]
    check("6 audit line with worker=[] / cond_id=[] -> named problem, no "
          "uncontrolled TypeError (R7d #3)", ok, str(probs)[:180])
    # the frozen checker still runs behind the gate: a deleted required key
    del lines[1]["max_abs_hpx_K"]
    raw_key = "".join(json.dumps(l, sort_keys=True) + "\n"
                      for l in lines).encode()
    probs = rck.condition_audit_problems(raw_key, man["identity_sha256"],
                                         conds_by_id, set(),
                                         os.path.join(out_root, "_tmp"))
    check("6 a required audit key deleted behind the gate -> still named by "
          "the frozen checker",
          any("missing required key 'max_abs_hpx_K'" in p for p in probs),
          str(probs)[:160])


# ------------------------------------------------------ zero/base bytes (#12)
def test_zero_base_bytes(root):
    a = np.array([0.0, 1.5, -0.0], dtype="float32")
    b = np.array([0.0, 1.5, 0.0], dtype="float32")
    check("7 bitwise_equal: +0.0 != -0.0 where np.array_equal says equal",
          np.array_equal(a, b) and not rck.bitwise_equal(a, b))
    check("7 bitwise_equal: dtype / shape differences reject",
          not rck.bitwise_equal(a, a.astype("float64"))
          and not rck.bitwise_equal(a, a[:2]))
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "zbytes")
    zp = rc.unit_path(out_root, "zero", 4, 0)
    bp = rc.unit_path(out_root, "base", 4, 0)
    zd = rc.read_unit(zp)
    bd = rc.read_unit(bp)
    zf0, bf0 = zd["fields"].copy(), bd["fields"].copy()
    zf0[0, 0, 0] = np.float32(-0.0)        # the zero side gets -0.0 ...
    bf0[0, 0, 0] = np.float32(0.0)        # ... where the base side has +0.0
    zd["fields"], bd["fields"] = zf0, bf0
    os.remove(zp)
    rc.write_unit(zp, zd, 0)
    os.remove(bp)
    rc.write_unit(bp, bd, 0)
    probs, compared, waiting = rck.zero_base_byte_problems(
        out_root, ["zero"], man["months"], man["n_blocks"])
    zf = rc.read_unit(zp)["fields"]
    base_f = rc.read_unit(bp)["fields"]
    check("7 zero_base_byte_problems compares every expected pair and names "
          "the ±0 difference (numerically equal, byte-different)",
          compared == 4 and waiting == 0
          and len(probs) == 1 and "zero/m04/b000" in probs[0]
          and "not bitwise identical" in probs[0]
          and np.array_equal(zf, base_f) is True,
          str(probs)[:160])


# ---------------------------------------------------- latent records (#7)
def test_latent_records(root):
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "lat")
    conds_by_id = {c["cond_id"]: c for c in man["conditions"]}
    check("8 clean fixture: three records (one per worker), all first-unit "
          "bound and cross-worker consistent",
          rck.latent_capture_problems(
              out_root, cfg["seed_base"], 4, conds_by_id) == [])

    def with_edit(name, edit):
        cfg, cfg_path, out_root, stamp, snap, units, man = fixture(
            root, name)
        prog = Path(out_root, "logs", "progress_w1.jsonl")
        kept = [json.loads(s) for s in prog.read_text().splitlines()
                if s.strip()]
        for r in kept:
            if r.get("event") == "latent_capture":
                edit(r)
        prog.write_text("".join(json.dumps(r) + "\n" for r in kept))
        return rck.latent_capture_problems(out_root, cfg["seed_base"], 4,
                                           {c["cond_id"]: c
                                            for c in man["conditions"]})

    probs = with_edit("latshape",
                      lambda r: r.__setitem__("latent_shape",
                                              [r["latent_shape"][0]]))
    check("8 R7d#7 shape=[4] (batch dim only) -> rejected by the full-shape "
          "rule", any("is not the full shape" in p for p in probs),
          str(probs)[:180])
    probs = with_edit("latdtype", lambda r: r.__setitem__("latent_dtype",
                                                          "float16"))
    check("8 R7d#7 a dtype the other records disagree with -> rejected "
          "(cross-record dtype consistency)",
          any("disagree on the latent dtype" in p for p in probs),
          str(probs)[:160])
    probs = with_edit("latcond", lambda r: r.__setitem__("cond_id", "ghost"))
    check("8 R7d#7 a condition that does not exist -> rejected",
          any("unknown cond_id" in p for p in probs), str(probs)[:160])
    probs = with_edit("lathash",
                      lambda r: r["latent_per_sample_sha256"].reverse())
    check("8 R7d#7 another set of well-formed hashes for the same seeds -> "
          "rejected by the cross-worker equality",
          any("same seeds produced different latent hashes" in p
              for p in probs), str(probs)[:200])
    probs = with_edit("latmissing", lambda r: r.__setitem__("seeds", [1, 2,
                                                                      3, 4]))
    check("8 seeds not the unit's -> rejected",
          any("recorded seeds" in p and "!= the unit's seeds" in p
              for p in probs), str(probs)[:160])
    # a malformed record (non-int month / non-str cond) is named, not raised
    probs = with_edit("latbad", lambda r: (r.__setitem__("month", []),
                                           r.__setitem__("cond_id", [])))
    check("8 malformed latent record fields -> named problems, no exception",
          any("unit key" in p and "malformed" in p for p in probs),
          str(probs)[:160])
    # the record must be the (launch, worker)'s FIRST sampled unit
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "latorder")
    prog = Path(out_root, "logs", "progress_w1.jsonl")
    kept = [json.loads(s) for s in prog.read_text().splitlines() if s.strip()]
    cap = next(r for r in kept if r.get("event") == "latent_capture")
    kept = [r for r in kept if r is not cap] + [cap]
    prog.write_text("".join(json.dumps(r) + "\n" for r in kept))
    probs = rck.latent_capture_problems(
        out_root, cfg["seed_base"], 4, {c["cond_id"]: c
                                        for c in man["conditions"]})
    check("8 a capture record that is not the first unit of its (launch, "
          "worker) -> named",
          any("is not the first unit this launch sampled" in p
              for p in probs), str(probs)[:200])


# ------------------------------------------------- evidence gaps (#4)
def test_evidence_gaps(root):
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "gaps")
    doc, _p = rck.read_launch_record(out_root, stamp)
    gaps, info = rck.evidence_gaps(out_root, doc, man)
    check("9 clean completed run: no evidence gaps (units attributed, audit "
          "lines and env logs in place)",
          gaps == [] and info["new_units"] == 16 and info["done"] == 16,
          str(gaps)[:160])
    ap = Path(out_root, "condition_audit.jsonl")
    keep_audit = ap.read_bytes()
    lines = [json.loads(s) for s in keep_audit.decode().splitlines()
             if s.strip()]
    keep = [r for r in lines
            if not (r["cond_id"] == "tp1_c" and r["worker"] == 1)]
    ap.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n"
                           for r in keep).encode())
    gaps, _info = rck.evidence_gaps(out_root, doc, man)
    check("9 audit line lost for a (cond, worker) with completed units -> "
          "gap named",
          any("(cond tp1_c, worker 1)" in g for g in gaps), str(gaps)[:160])
    ap.write_bytes(keep_audit)
    envp = Path(out_root, "logs", f"env_{stamp}_w1.json")
    keep_env = envp.read_bytes()
    envp.unlink()
    gaps, _info = rck.evidence_gaps(out_root, doc, man)
    check("9 env log lost for a worker that completed units -> gap named",
          any(f"env log missing for launch {stamp} worker 1" in g
              for g in gaps), str(gaps)[:160])
    envp.write_bytes(keep_env)
    prog = Path(out_root, "logs", "progress_w2.jsonl")
    keep_prog = prog.read_bytes()
    prog.unlink()
    gaps, _info = rck.evidence_gaps(out_root, doc, man)
    check("9 progress attribution lost for on-disk units newer than the "
          "launch record -> gaps name the units",
          sum("was completed by this launch" in g for g in gaps) == 5
          and all("no done line" in g for g in gaps), str(gaps)[:200])
    prog.write_bytes(keep_prog)
    # a done line outside the recorded assignment
    prog.write_text(prog.read_text() + json.dumps(
        {"cond_id": "base", "month": 7, "block": 1, "worker": 2,
         "launch_utc": stamp, "wall_s": 0.1, "utc": rc.utc_now()}) + "\n")
    gaps, _info = rck.evidence_gaps(out_root, doc, man)
    check("9 a done line naming a unit outside the worker's recorded "
          "assignment -> gap named",
          any("outside the assignment recorded for it" in g for g in gaps),
          str(gaps)[:180])
    prog.write_bytes(keep_prog)
    # snapshot_cond_ids mirrors the selection; progress_writers filters
    cids, cprob = rck.snapshot_cond_ids(cfg)
    check("9 snapshot_cond_ids mirrors load_conditions' order (without "
          "opening dSST files)",
          cprob is None and cids == [c["cond_id"] for c in
                                     rc.load_conditions(cfg)],
          str(cids))
    check("9 progress_writers filters by launch",
          rck.progress_writers(out_root) == {(stamp, 0), (stamp, 1),
                                             (stamp, 2)}
          and rck.progress_writers(out_root, launch=stamp)
          == {(stamp, 0), (stamp, 1), (stamp, 2)}
          and rck.progress_writers(out_root, launch="nope") == set())


def test_existing_records_and_watch_rejects(root):
    """--status judges launch records that exist; the watchdog refuses to
    watch a run without any (clear error, exit 1, nothing signalled)."""
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root, "norec")
    with open(lw.manifest_path(out_root)) as f:
        man = json.load(f)
    p = rck.launch_record_path(out_root, stamp)
    keep = Path(p).read_text()
    doc = json.loads(keep)
    doc["config_snapshot"] = "config_ghost.json"
    Path(p).write_text(json.dumps(doc, indent=2, sort_keys=True))
    probs = rck.existing_launch_record_problems(out_root, man)
    check("10 a launch record naming a missing snapshot -> named by --status",
          any("config snapshot 'config_ghost.json' is missing" in q
              for q in probs), str(probs)[:150])
    doc = json.loads(keep)
    doc["launch_utc"] = "19990101T000000Z"
    ghost = rck.launch_record_path(out_root, "19990101T000000Z")
    Path(ghost).write_text(json.dumps(doc, indent=2, sort_keys=True))
    probs = rck.existing_launch_record_problems(out_root, man)
    check("10 a launch record whose stamp is not registered in "
          "config_history -> named",
          any("not registered in config_history" in q for q in probs),
          str(probs)[:150])
    os.remove(ghost)
    Path(p).write_text(keep)
    # watchdog without any launch record (R7e #3): clear refusal AND a
    # degraded command-line stop-loss record (this machine cannot enumerate
    # processes — ps is forbidden, no /proc — so nothing was signalled and
    # the record says the identification failed)
    os.remove(p)
    rc_, out = twr.run_quiet(cfg, max_cycles=2)
    rec = twr.stop_record(out_root)
    check("10 watchdog without a launch record -> clear error, exit 1 and a "
          "degraded stop-loss record (identification via command line; "
          "nothing signalled here: this sandbox forbids ps and has no /proc)",
          rc_ == 1 and rec is not None
          and rec["identification"] == "command line (no usable launch "
          "record)"
          and rec["launch"] is None and rec["pids_sigtermed"] == []
          and any("cannot bind to a launch" in r for r in rec["reasons"]),
          str(rec.get("reasons"))[:160] if rec else "no stop record")


# --------------------------------------------- R7e rework regressions (11 and on)
FIXTURES = HERE / "fixtures_r7e"
# the REAL acceptance-run B launch record (L5) and the REAL stage-1 capture
REAL_RECORD = json.loads(
    (FIXTURES / "acc_v7b_launch_20260919T170911Z.json").read_text())
REAL_LATENT_LINE = json.loads(
    (FIXTURES / "main_v2_progress_w0_line1.jsonl").read_text().strip())
# the mock model's latent spec (6 noise channels, float64): what the mock
# fixtures' records legitimately carry instead of the cBottle-3D spec
MOCK_LATENT_SPEC = ("float64", (6, rc.N_HPX))
R7E_SEED_BASE = 20260919          # the fixture line's seeds 20270919..22
R7E_LAUNCH = "20260919T120502Z"   # the fixture line's launch_utc


def _r7e(fn, root):
    """Run one R7e regression so that a piece the not-yet-applied fix has
    not added yet surfaces as a FAIL line instead of killing the suite."""
    try:
        fn(root)
    except Exception as e:
        check(f"11 {fn.__name__} (driver)", False,
              f"{type(e).__name__}: {e}")


def test_r7e_record_rules(root):
    """R7e #2: the expected-worker list is a CONTROL list — the k sets must
    be exactly 0..n_workers-1, pids distinct integers > 1, start times
    integer-or-null structurally.  Judged on the REAL acceptance-run
    record."""
    d = Path(root) / "r7e_rec"
    d.mkdir()
    stamp = REAL_RECORD["launch_utc"]

    def probs(doc):
        return rck.launch_record_problems(str(d), stamp, doc)

    check("11 real record copy: no k-set / pid / starttime rule fires "
          "(only the locally missing snapshot is named)",
          not any("k set" in p or "pid" in p or "proc_start_time" in p
                  for p in probs(REAL_RECORD)),
          str(probs(REAL_RECORD))[:160])
    doc = json.loads(json.dumps(REAL_RECORD))
    del doc["workers"][3]
    check("11 worker 3 deleted from the real record -> the expected-worker "
          "k-set rule names the missing index (R7e: the monitoring set "
          "shrank to 0..2 with no problem)",
          any("expected-worker k set" in p and "3" in p
              for p in probs(doc)), str(probs(doc))[:200])
    doc = json.loads(json.dumps(REAL_RECORD))
    doc["workers"][2]["pid"] = doc["workers"][1]["pid"]
    check("11 duplicate pid in the real record -> named (R7e: duplicates "
          "were accepted)",
          any("duplicate pid" in p for p in probs(doc)),
          str(probs(doc))[:200])
    doc = json.loads(json.dumps(REAL_RECORD))
    doc["workers"][2]["pid"] = 0
    check("11 pid 0 in the real record -> named (pid must be an integer "
          "> 1; os.kill(0, ...) would signal a whole process group)",
          any("pid" in p and "integer > 1" in p for p in probs(doc)),
          str(probs(doc))[:200])
    doc = json.loads(json.dumps(REAL_RECORD))
    doc["workers"][0]["proc_start_time"] = None
    saved_have_proc = rck.have_proc
    rck.have_proc = lambda: True
    try:
        null_probs = probs(doc)
    finally:
        rck.have_proc = saved_have_proc
    check("11 null proc_start_time is structurally allowed on a /proc host "
          "(a live worker is rejected later by verify_worker)",
          not any("proc_start_time" in p for p in null_probs),
          str(null_probs)[:180])
    doc = json.loads(json.dumps(REAL_RECORD))
    del doc["assignment"][2]
    check("11 assignment k set must also be exactly 0..n-1 -> named",
          any("assignment k set" in p for p in probs(doc)),
          str(probs(doc))[:200])

    # R7f #1: every JSON type at every record depth must produce problems,
    # never escape from structural validation.
    samples = []

    def visit(value, path=()):
        samples.append(path)
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, path + (key,))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, path + (i,))

    def replace(value, path, replacement):
        edited = json.loads(json.dumps(value))
        if not path:
            return replacement
        parent = edited
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = replacement
        return edited

    visit(REAL_RECORD)
    escaped = []
    for path in samples:
        for replacement in (None, True, 7, "bad", [], {}):
            try:
                probs(replace(REAL_RECORD, path, replacement))
            except Exception as e:
                escaped.append((path, type(e).__name__, str(e)))
    check("R7f launch-record structure validation accepts every JSON type "
          "at every tested depth without raising",
          not escaped, str(escaped[:3]))

    doc = json.loads(json.dumps(REAL_RECORD))
    doc["workers"][0]["pid"] = 2147483648
    got = probs(doc)
    check("R7g pid above target pid_max is a named structural problem",
          any("pid_max" in p and "workers[0].pid" in p for p in got),
          str(got)[:220])
    doc = json.loads(json.dumps(REAL_RECORD))
    doc["epoch"] = 10 ** 400
    got = probs(doc)
    check("R7g huge JSON epoch is rejected without float overflow",
          any("epoch" in p and "finite" in p for p in got), str(got)[:180])
    doc = json.loads(json.dumps(REAL_RECORD))
    doc["n_workers"] = 10 ** 9
    got = probs(doc)
    check("R7g huge n_workers is bounded before any range allocation",
          any("n_workers" in p and "4096" in p for p in got),
          str(got)[:180])


def test_r7e_verify_worker_starttime(root):
    """R7e #2: on a /proc host an unreadable CURRENT start time — or a
    record without one — makes a LIVE worker 'mismatch' (control lost),
    never 'match'."""
    stamp = "20260919T120000Z"
    snap = f"/run/configs/config_{stamp}.json"
    saved = (rck.have_proc, rck.proc_start_time)
    saved_cmd = watch.pid_cmdline
    rck.have_proc = lambda: True
    watch.pid_cmdline = lambda pid: (
        f"python run_worker.py --config {snap} --launch-utc {stamp}")
    me = os.getpid()
    try:
        rck.proc_start_time = lambda pid: None
        got = watch.verify_worker(me, snap, 1468642288)
        check("12 /proc host, recorded starttime, current read fails -> "
              "mismatch (R7e: verify_worker still said match)",
              got == "mismatch", got)
        rck.proc_start_time = lambda pid: 1468642288
        got = watch.verify_worker(me, snap, 1468642288)
        check("12 equal starttimes + matching command line -> match",
              got == "match", got)
        rck.proc_start_time = lambda pid: 999
        got = watch.verify_worker(me, snap, 1468642288)
        check("12 changed starttime -> mismatch", got == "mismatch", got)
        rck.proc_start_time = lambda pid: 1468642288
        got = watch.verify_worker(me, snap, None)
        check("12 /proc host, record without a starttime, worker alive -> "
              "mismatch (unverifiable = control lost)",
              got == "mismatch", got)
        rck.have_proc = lambda: False
        got = watch.verify_worker(me, snap, None)
        check("12 platform without /proc: the command line alone governs "
              "(None starttime accepted there)",
              got == "match", got)
    finally:
        rck.have_proc, rck.proc_start_time = saved
        watch.pid_cmdline = saved_cmd


def test_r7e_stop_pid0(root):
    """R7e #2: the stop path over a record containing pid 0 — both exit
    booleans false, pid 0 never confirmed exited, os.kill never called with
    0 or 1."""
    cfg, _cp, out_root, stamp, snap, units = twr.make_run(root, "r7epid0")
    doc, _p = rck.read_launch_record(out_root, stamp)
    procs, restore = twr.live_workers(out_root, snap, stamp, n=3)
    try:
        states = watch.launch_worker_states(out_root, doc)
        states[2]["pid"] = 0            # a placeholder pid in the record
        kill_log = []
        real_kill = os.kill

        def recording_kill(pid, sig):
            kill_log.append((pid, sig))
            return real_kill(pid, sig)

        os.kill = recording_kill
        try:
            rc_ = watch.stop_run(out_root, doc, states,
                                 ["R7e #2: pid 0 in the stop path"], [])
        finally:
            os.kill = real_kill
        rec = twr.stop_record(out_root)
        check("13 pid 0 in the stop path -> exit 1, that worker NOT "
              "confirmed exited, expected_workers_all_exited false (R7e: "
              "both booleans were true)",
              rc_ == 1 and rec is not None
              and rec["workers"]["2"]["confirmed_exited"] is False
              and rec["expected_workers_all_exited"] is False,
              str(rec["workers"])[:160] if rec else "no stop record")
        check("13 signalled_pids_all_exited is false too (invalid pid = no "
              "complete signal coverage) and os.kill was never called with "
              "pid 0 or 1",
              rec is not None
              and rec["signalled_pids_all_exited"] is False
              and kill_log and all(p > 1 for p, _s in kill_log),
              str(kill_log))
    finally:
        restore()
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()


def _mini_progress_run(root, name, by_worker):
    """A run directory whose logs/progress_w<k>.jsonl carry exactly the
    given records (the R7e #7 checker-level fixtures)."""
    d = Path(root) / name
    (d / "logs").mkdir(parents=True, exist_ok=True)
    for w, recs in by_worker.items():
        (d / "logs" / f"progress_w{w}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs))
    return str(d)


def test_r7e_latent_spec(root):
    """R7e #7: every latent_capture record must equal the cBottle-3D latent
    spec item by item — dtype float32, full shape [block_size, 45, 1,
    49152] — not merely agree with the other records."""
    real = dict(REAL_LATENT_LINE)
    conds = {"base": {}}
    saved = getattr(rck, "LATENT_SPEC", None)
    rck.LATENT_SPEC = rck.CBOTTLE3D_LATENT_SPEC     # the production default
    try:
        one = _mini_progress_run(root, "lat_spec1",
                                 {0: [dict(real, latent_shape=[4, 1])]})
        probs = rck.latent_capture_problems(one, R7E_SEED_BASE, 4, conds)
        check("14 single record with shape [4,1] -> rejected by the model "
              "spec (R7e: the checker returned [])",
              any("model spec" in p for p in probs), str(probs)[:200])
        one = _mini_progress_run(root, "lat_spec2",
                                 {0: [dict(real, latent_dtype="float64")]})
        probs = rck.latent_capture_problems(one, R7E_SEED_BASE, 4, conds)
        check("14 single record with dtype float64 -> rejected by the model "
              "spec", any("model spec" in p and "float32" in p
                          for p in probs), str(probs)[:200])
        shape3 = {w: [dict(real, latent_shape=[4, 1])] for w in (0, 1, 2)}
        run3 = _mini_progress_run(root, "lat_spec3", shape3)
        probs = rck.latent_capture_problems(run3, R7E_SEED_BASE, 4, conds)
        check("14 three records consistently [4,1] (the R7e counterexample: "
              "cross-record consensus cannot catch it) -> rejected",
              any("model spec" in p for p in probs), str(probs)[:200])
        dtype3 = {w: [dict(real, latent_dtype="float64")] for w in (0, 1, 2)}
        run4 = _mini_progress_run(root, "lat_spec4", dtype3)
        probs = rck.latent_capture_problems(run4, R7E_SEED_BASE, 4, conds)
        check("14 three records consistently float64 -> rejected",
              any("model spec" in p for p in probs), str(probs)[:200])
        run_ok = _mini_progress_run(root, "lat_specOK", {0: [real]})
        probs = rck.latent_capture_problems(run_ok, R7E_SEED_BASE, 4, conds)
        check("14 the REAL stage-1 capture record (float32 [4,45,1,49152], "
              "seeds 20270919..22) passes the spec",
              probs == [], str(probs)[:200])
        probs = rck.latent_capture_problems(
            run_ok, R7E_SEED_BASE, 4, conds,
            required={(R7E_LAUNCH, 0)})
        check("14 ... also with the (launch, worker) presence requirement",
              probs == [], str(probs)[:200])
        probs = rck.latent_capture_problems(run3, R7E_SEED_BASE, 4, conds,
                                            spec=None)
        check("14 spec=None keeps the consensus-only mode for non-cBottle "
              "test models (the documented switch)",
              probs == [], str(probs)[:200])
        probs = rck.latent_capture_problems(
            run3, R7E_SEED_BASE, 4, conds, spec=rck.CBOTTLE3D_LATENT_SPEC)
        check("14 the spec can also be passed explicitly",
              any("model spec" in p for p in probs), str(probs)[:160])
    finally:
        if saved is not None or hasattr(rck, "LATENT_SPEC"):
            rck.LATENT_SPEC = saved


def test_status_identity_latent_mode(root):
    """G3r13: --status selects the cBottle-3D spec from the stored
    checkpoint identity; mock identities retain consensus-only checking."""
    original_fake_facts = twm.fake_facts

    def cbottle_facts():
        facts = original_fake_facts()
        facts["checkpoints"][0]["name"] = \
            "cBottle-3d/training-state-mock.checkpoint"
        return facts

    twm.fake_facts = cbottle_facts
    try:
        _cfg, _cp, cb_out, _stamp, _snap, _units, _man = fixture(
            root, "status_cbottle_latent")
    finally:
        twm.fake_facts = original_fake_facts
    cb = lw.collect_run_state(cb_out)
    cb_buf = io.StringIO()
    with contextlib.redirect_stdout(cb_buf):
        cb_rc = lw.print_status(cb_out)
    cb_text = cb_buf.getvalue()
    check("17 cBottle identity + consistently wrong mock latent records "
          "([4,6,49152] / float64) -> --status applies the cBottle model "
          "spec and judges the run incomplete",
          cb_rc == 1 and not cb["run_complete"]
          and cb.get("latent_validation_mode") == "cBottle-3D model spec"
          and any("model spec" in p for p in cb["incomplete"]),
          str(cb["incomplete"])[-300:])
    check("17 --status prints the cBottle-3D latent validation mode",
          "latent validation mode: cBottle-3D model spec" in cb_text,
          cb_text[-300:])

    _cfg, _cp, mock_out, _stamp, _snap, _units, _man = fixture(
        root, "status_mock_latent")
    saved = (rck.have_proc, rck.proc_start_time)
    rck.have_proc = lambda: True
    rck.proc_start_time = lambda pid: None
    try:
        mock = lw.collect_run_state(mock_out)
        mock_buf = io.StringIO()
        with contextlib.redirect_stdout(mock_buf):
            mock_rc = lw.print_status(mock_out)
    finally:
        rck.have_proc, rck.proc_start_time = saved
    check("17 mock identity keeps latent consensus mode; on a simulated "
          "/proc host, completed/exited workers with null recorded start "
          "times do not make --status incomplete",
          mock_rc == 0 and mock["run_complete"]
          and mock.get("latent_validation_mode") == "cross-record consensus",
          str(mock["incomplete"])[-300:])
    check("17 --status prints the cross-record consensus latent mode",
          "latent validation mode: cross-record consensus"
          in mock_buf.getvalue(), mock_buf.getvalue()[-300:])


def test_r7e_run_files(root):
    """R7e #4: the launch's required files are judged EVERY cycle — the
    snapshot's existence + recorded sha (hash cached by mtime/size),
    time_table.json per the snapshot via the frozen runner_core checker,
    and the assignment recomputed from the snapshot."""
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root,
                                                               "r7efiles")
    doc, _p = rck.read_launch_record(out_root, stamp)
    check("15 clean fixture: run_file_problems is empty",
          rck.run_file_problems(out_root, doc, {}) == [], "")
    # the hash is cached by (mtime, size): an unchanged file is not re-hashed
    calls = {"n": 0}
    real_sha = rc.sha256_file
    snap_abs = os.path.abspath(str(snap))

    def counting(path):
        if os.path.abspath(str(path)) == snap_abs:
            calls["n"] += 1
        return real_sha(path)

    rc.sha256_file = counting
    try:
        c2 = {}
        rck.run_file_problems(out_root, doc, c2)
        rck.run_file_problems(out_root, doc, c2)
        n_after_two = calls["n"]
        os.utime(snap, (time.time() + 5, time.time() + 5))  # new mtime only
        rck.run_file_problems(out_root, doc, c2)
    finally:
        rc.sha256_file = real_sha
    check("15 the snapshot sha is cached by (mtime, size): two checks hash "
          "once; a touched file re-hashes",
          n_after_two == 1 and calls["n"] == 2, str(calls))
    # the snapshot vanishes mid-run
    held = str(snap) + ".held"
    os.replace(snap, held)
    probs = rck.run_file_problems(out_root, doc, {})
    check("15 snapshot removed mid-run -> named, and so is the "
          "now-uncomputable assignment (R7e: two clean cycles, zero "
          "problems)",
          any("snapshot" in p and "missing" in p for p in probs)
          and any("assignment" in p for p in probs), str(probs)[:220])
    os.replace(held, snap)
    # the snapshot's bytes change under the record's sha
    keep_snap = Path(snap).read_bytes()
    with open(snap, "ab") as f:
        f.write(b" ")
    probs = rck.run_file_problems(out_root, doc, {})
    check("15 snapshot bytes changed -> sha mismatch named",
          any("config_sha256" in p for p in probs), str(probs)[:200])
    Path(snap).write_bytes(keep_snap)
    # time_table.json
    ttp = Path(out_root) / "time_table.json"
    tt_bytes = ttp.read_bytes()
    ttp.unlink()
    probs = rck.run_file_problems(out_root, doc, {})
    check("15 time_table.json removed mid-run -> named (R7e: never read "
          "during the cycle)",
          any("time_table.json" in p for p in probs), str(probs)[:200])
    ttp.write_bytes(tt_bytes)
    tampered = json.loads(tt_bytes)
    k0 = next(iter(tampered["times"]))
    tampered["times"][k0][0] = "2001-01-01T23:00:00Z"
    ttp.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
    probs = rck.run_file_problems(out_root, doc, {})
    check("15 a rewritten time_table.json -> named through the frozen "
          "runner_core checker",
          any("time_table.json" in p for p in probs), str(probs)[:220])
    ttp.write_bytes(tt_bytes)
    # assignment problems propagate
    doc_t = json.loads(json.dumps(doc))
    doc_t["assignment"][0]["n_units"] += 1
    probs = rck.run_file_problems(out_root, doc_t, {})
    check("15 assignment problems are propagated (digest mismatch named; "
          "R7e: the caller discarded them)",
          any("partition recomputed" in p for p in probs),
          str(probs)[:200])


def test_r7e_history_evidence(root):
    """R7e #4: during the run, on-disk units need their evidence for EVERY
    launch — a historical launch's env log, and the progress attribution of
    a unit validated earlier."""
    cfg, cfg_path, out_root, stamp, snap, units, man = fixture(root,
                                                               "r7ehist")
    stamp2 = "20260919T140000Z"
    add_second_launch(root, out_root, cfg_path, cfg, stamp2, same_config=True)
    with open(lw.manifest_path(out_root)) as f:
        man2 = json.load(f)
    doc2, _p = rck.read_launch_record(out_root, stamp2)
    gaps, _i = rck.evidence_gaps(out_root, doc2, man2)
    check("16 watching launch 2: launch 1's complete evidence raises no gap",
          gaps == [], str(gaps)[:160])
    envp = Path(out_root, "logs", f"env_{stamp}_w1.json")
    keep = envp.read_bytes()
    envp.unlink()
    gaps, _i = rck.evidence_gaps(out_root, doc2, man2)
    check("16 the HISTORICAL launch's env log deleted -> gap while watching "
          "launch 2 (R7e: history was checked only at the final pass)",
          any(f"env log missing for launch {stamp} worker 1" in g
              for g in gaps), str(gaps)[:220])
    envp.write_bytes(keep)
    prog = Path(out_root, "logs", "progress_w2.jsonl")
    keep_p = prog.read_bytes()
    prog.unlink()
    part2 = rc.partition(units, 2, 3)
    p0 = rc.unit_path(out_root, part2[0]["cond_id"], part2[0]["month"],
                      part2[0]["block"])
    validated = {p0: (os.path.getmtime(p0), True)}
    gaps, _i = rck.evidence_gaps(out_root, doc2, man2, validated=validated)
    check("16 a unit validated earlier whose done line vanished -> gap "
          "'lost its progress-log attribution'",
          any("lost its progress-log attribution" in g for g in gaps),
          str(gaps)[:240])
    gaps, _i = rck.evidence_gaps(out_root, doc2, man2)
    check("16 without the validated-unit set the old rules alone do not "
          "name it (the watchdog passes its validated set in)",
          not any("lost its progress-log attribution" in g for g in gaps),
          str(gaps)[:160])
    prog.write_bytes(keep_p)


def main():
    root = tempfile.mkdtemp(prefix="_tmp_rchecks_", dir=HERE)
    restore_e2g = twm.install_fake_earth2grid(twm.HPX_LAT, twm.HPX_LON)
    # R7e #7: the mock model's latent spec is active while the mock fixtures
    # run (the cBottle-3D spec itself is exercised by test_r7e_latent_spec)
    had_spec = hasattr(rck, "LATENT_SPEC")
    saved_spec = getattr(rck, "LATENT_SPEC", None)
    rck.LATENT_SPEC = MOCK_LATENT_SPEC
    try:
        simulated_proc(test_launch_record, root)
        simulated_proc(test_g3r15_launch_file_rules, root)
        test_proc_start_time_and_tmp(root)
        test_history_problems(root)
        test_env_launch_binding(root)
        test_unit_config_attribution(root)
        test_audit_gate(root)
        test_zero_base_bytes(root)
        test_latent_records(root)
        test_evidence_gaps(root)
        test_existing_records_and_watch_rejects(root)
        _r7e(test_r7e_record_rules, root)
        _r7e(test_r7e_verify_worker_starttime, root)
        _r7e(test_r7e_stop_pid0, root)
        _r7e(test_r7e_latent_spec, root)
        _r7e(test_status_identity_latent_mode, root)
        _r7e(test_r7e_run_files, root)
        _r7e(test_r7e_history_evidence, root)
    finally:
        if had_spec:
            rck.LATENT_SPEC = saved_spec
        else:
            delattr(rck, "LATENT_SPEC")
        restore_e2g()
        shutil.rmtree(root)
    print(f"\n{TOTAL - len(FAILURES)} PASS, {len(FAILURES)} FAIL"
          + (f"  (FAILURES: {', '.join(FAILURES)})" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
