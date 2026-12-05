#!/usr/bin/env python3
"""Local self-test for the run watchdog (watch_run.py + run_checks.py).

Covers the R7c/G3r8/G3r9 regressions and, since the R7d rework, the
launch-bound watchdog: current-launch-only completion / ERROR judgements
(two-phase append, restart after a historical failure), PID control with
/proc starttime identity and pre-signal re-verification, controlled
stop-loss on the watchdog's OWN failures, the guard mode over the watchdog
heartbeat, the during-run missing-evidence rule with its two-cycle retry,
history / snapshot tampering, latent-record tampering and the byte-level
(+0.0 != -0.0) zero/base comparison.  Pure local: temp dirs, real
subprocesses posing as workers (a `python -c time.sleep` stand-in whose
command line names run_worker.py and the run's config snapshot), fake worker
logs and the real mock-model unit machinery from test_run_worker_mock.  The
one piece this machine cannot provide is a process-table lookup the sandbox
allows (ps is blocked, and there is no /proc on macOS), so the tests stub
watch_run.pid_cmdline with a dict of controlled command lines — the
classification logic, the signals and the liveness of every fake process
are real.  Run natively with ``python3 sst_patch/tests/test_watch_run.py``;
add ``--simulate-linux`` to run the complete suite with Linux /proc identity
semantics on a host without /proc.
"""
import argparse
import contextlib
import io
import json
import os
import signal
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
import last_resort_supervisor as lrs        # noqa: E402
import patchlib as pl                       # noqa: E402
import run_checks as rck                    # noqa: E402
import runner_core as rc                    # noqa: E402
import watch_run as watch                   # noqa: E402
import run_worker as rw                     # noqa: E402
import test_run_worker_mock as twm          # noqa: E402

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


def install_simulated_linux():
    """Make the complete suite exercise Linux /proc identity semantics.

    A live pid gets a stable, cached fake start time; a pid that has exited
    gets None, just as proc_start_time does on Linux.  watch_run currently
    looks these helpers up on run_checks, but also replace direct module
    bindings if it ever imports them by name.
    """
    cache = {}

    def pid_alive(pid):
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def fake_start_time(pid):
        if not pid_alive(pid):
            return None
        return cache.setdefault(pid, 1000000 + len(cache))

    saved_rck = (rck.have_proc, rck.proc_start_time)
    saved_watch = {name: getattr(watch, name) for name in
                   ("have_proc", "proc_start_time") if hasattr(watch, name)}
    rck.have_proc = lambda: True
    rck.proc_start_time = fake_start_time
    for name, replacement in (("have_proc", rck.have_proc),
                              ("proc_start_time", fake_start_time)):
        if name in saved_watch:
            setattr(watch, name, replacement)

    def restore():
        rck.have_proc, rck.proc_start_time = saved_rck
        for name, original in saved_watch.items():
            setattr(watch, name, original)
    return restore


# ------------------------------------------------------------------ fixture
def make_run(root, name="watchout", run_workers=True, n_workers=3):
    """A complete mock run the watchdog can watch: launcher files (config
    snapshot, identity, run manifest, LAUNCH RECORD with the expected
    worker list), one launch stamp, workers driven through prepare_and_run
    (16 units including a ZERO condition so the zero/base rule is
    exercised), per-launch worker logs with the normal completion line, and
    pid files (placeholder pids; the scenarios overwrite them — in the
    record too, via rewrite_launch_pids).  run_workers=False stops after
    the launcher files: the G3r8 startup state — workers still loading, no
    units, no progress and no condition_audit.jsonl yet."""
    adir = Path(root) / name
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = twm.build_fixture(str(adir))
    # a zero extra condition: all-zero dSST, kind 'zero'
    lat3, lon3, mask = pl.read_mask(cfg["inputs"]["ocean_mask_nc"])
    edir = adir / "extras"
    edir.mkdir()
    zf = edir / "dsst_zero.nc"
    pl.write_patch_nc(str(zf), np.zeros((180, 360)), lat3, lon3)
    (edir / "extra_manifest.json").write_text(json.dumps(
        {"tool": "watch-test", "conditions": [
            {"cond_id": "zero", "kind": "zero", "amp": 0.0, "pair_id": None,
             "patch_id": None, "members": None, "region": None,
             "mask_sha256": rc.sha256_file(cfg["inputs"]["ocean_mask_nc"]),
             "filename": "dsst_zero.nc", "sha256": rc.sha256_file(str(zf)),
             "ocean_mean_dsst_K": 0.0, "recipe": "zero"}]}, indent=2))
    cfg["conditions"]["extra_manifest"] = str(edir / "extra_manifest.json")
    cfg["conditions"]["extra_ids"] = ["zero"]
    cfg_path = adir / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    cfg = rc.load_config(str(cfg_path))

    out_root = cfg["out_root"]
    stamp = "20260919T120000Z"
    snap, snap_sha = lw.write_config_snapshot(out_root, str(cfg_path), stamp)
    model = twm.fresh_model()
    twm.rw.set_model_attrs(model, cfg)
    facts = twm.fake_facts()
    facts["base_window_sha256"] = rw.make_state(model, cfg, snap_sha)[
        "base_window_sha256"]
    payload = rc.identity_payload(cfg, facts)
    identity_sha = rc.payload_sha256(payload)
    err = rc.update_time_table(out_root, cfg)
    assert err is None, err
    rc.write_identity(out_root, payload)
    conds = rc.load_conditions(cfg)
    lw.commit_manifest(out_root, cfg, snap_sha, conds, identity_sha,
                       "2026-09-19T12:00:00Z", os.path.basename(snap))

    # R7d #1: the launch record the watchdog binds to.  R7e #2: placeholder
    # pid 0 is a record problem where start-time identity applies — use
    # distinct real (already exited) pids; scenarios that need live ones
    # call rewrite_launch_pids
    dead = []
    for _ in range(n_workers):
        p = subprocess.Popen(["/bin/sleep", "0.05"])
        p.wait()
        dead.append(p.pid)
    os.makedirs(Path(out_root, "logs"), exist_ok=True)
    for w in range(n_workers):
        Path(out_root, "logs", f"worker_{w}.pid").write_text(f"{dead[w]}\n")
    rck.write_launch_record(out_root, stamp, rck.make_launch_record(
        out_root, stamp, os.path.basename(snap), snap_sha, cfg, conds,
        [(w, w, dead[w], None) for w in range(n_workers)], 1))

    units = rc.build_units(cfg, [c["cond_id"] for c in conds])
    if not run_workers:
        return cfg, str(cfg_path), out_root, stamp, str(snap), units
    # three workers: the unit stride then gives every condition audit lines
    # from THREE workers, so the cross-worker rules (and their pairwise
    # extension) are actually exercised
    for w in range(n_workers):
        part = rc.partition(units, w, n_workers)
        m = twm.fresh_model()
        twm.rw.set_model_attrs(m, cfg)
        twm.rw.prepare_and_run(m, cfg, snap_sha, part, out_root, w, stamp,
                               facts_fn=lambda c, b: dict(twm.fake_facts(),
                                                          base_window_sha256=b),
                               sample_fn=twm.mock_sample_block,
                               latents_fn=twm.mock_latents, conds=conds,
                               n_total=len(units))
        Path(lw.worker_log_path(out_root, w, stamp)).write_text(
            f"[w{w}] start\n[w{w}] all {len(part)} units complete "
            f"(0 skipped, {len(part)} run)\n")
        Path(out_root, "logs", f"worker_{w}.pid").write_text(f"{dead[w]}\n")
    return cfg, str(cfg_path), out_root, stamp, str(snap), units


def add_failed_launch_history(out_root, stamp="20260919T110000Z",
                              confirmed_exited=True):
    """Add the persistent artifacts left by a failed launch which happened
    before make_run's successful launch: its snapshot + config_history entry
    and launch_failed record, but deliberately no env / worker log."""
    mp = Path(lw.manifest_path(out_root))
    man = json.loads(mp.read_text())
    successful = man["config_history"][0]
    failed_snapshot = f"config_{stamp}.json"
    shutil.copyfile(Path(out_root, "configs",
                         successful["config_snapshot"]),
                    Path(out_root, "configs", failed_snapshot))
    failed_entry = dict(successful,
                        utc="2026-09-19T11:00:00Z",
                        config_snapshot=failed_snapshot)
    man["config_history"].insert(0, failed_entry)
    mp.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    lw.write_launch_failed(
        out_root, stamp, "RuntimeError: partial spawn",
        [{"k": 0, "gpu": 4, "pid": 43210, "returncode": -15,
          "confirmed_exited": confirmed_exited}], False)
    return Path(out_root, "logs", f"launch_failed_{stamp}.json")


def rewrite_launch_pids(out_root, stamp, pids):
    """Point the launch record's expected workers at real pids (the test
    stand-in for what the launcher records at spawn), including the process
    start identity when the platform can provide it."""
    p = rck.launch_record_path(out_root, stamp)
    doc = json.loads(Path(p).read_text())
    have = {w["k"]: w for w in doc["workers"]}
    for k, pid in pids.items():
        have[k]["pid"] = pid
        have[k]["proc_start_time"] = rck.proc_start_time(pid)
    Path(p).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def fake_worker_proc(cmdline_tail):
    """A real subprocess posing as a worker whose command line names
    run_worker.py and the run's config snapshot (what the stubbed
    pid_cmdline reports for it — this sandbox forbids ps and macOS has no
    /proc; see the module docstring)."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)",
         "run_worker.py", cmdline_tail])
    time.sleep(0.3)          # let it start (and land in the process table)
    return proc


def worker_cmd(snap, stamp):
    return (f"{sys.executable} -c ... run_worker.py --config {snap} "
            f"--launch-utc {stamp}")


def stub_cmdlines(mapping):
    """Replace watch_run.pid_cmdline with a dict lookup; returns a restore
    function."""
    saved = watch.pid_cmdline

    def fake(pid):
        return mapping.get(pid)

    watch.pid_cmdline = fake

    def restore():
        watch.pid_cmdline = saved
    return restore


def run_quiet(cfg, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc_ = watch.run_watch(cfg, **kw)
    return rc_, buf.getvalue()


def run_guard_quiet(cfg, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc_ = watch.run_guard(cfg, **kw)
    return rc_, buf.getvalue()


def watchdog_lines(out_root):
    return [json.loads(s) for s in
            (Path(out_root) / "logs" / "watchdog.jsonl").read_text()
            .splitlines() if s.strip()]


def stop_record(out_root):
    recs = sorted(Path(out_root, "logs").glob("watchdog_stop_*.json"))
    return json.loads(recs[-1].read_text()) if recs else None


def guard_stop_record(out_root):
    recs = sorted(Path(out_root, "logs").glob("guard_stop_*.json"))
    return json.loads(recs[-1].read_text()) if recs else None


def done_record(out_root):
    recs = sorted(Path(out_root, "logs").glob("watchdog_done_*.json"))
    return json.loads(recs[-1].read_text()) if recs else None


def live_workers(out_root, snap, stamp, n=3):
    """n real subprocesses posing as this run's running workers (pid files,
    the launch record rewritten to their pids, and start-only logs — no
    completion line); returns (procs, restore)."""
    procs, cmds, pids = [], {}, {}
    for w in range(n):
        p = fake_worker_proc(snap)
        procs.append(p)
        cmds[p.pid] = worker_cmd(snap, stamp)
        pids[w] = p.pid
        Path(out_root, "logs", f"worker_{w}.pid").write_text(f"{p.pid}\n")
        Path(lw.worker_log_path(out_root, w, stamp)).write_text(f"[w{w}] start\n")
    rewrite_launch_pids(out_root, stamp, pids)
    return procs, stub_cmdlines(cmds)


def release_workers(procs, restore):
    restore()
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait()


def strip_completion_lines(out_root, stamp, workers=(0, 1, 2)):
    """Rewrite each worker log to its start line only, so the workers count
    as still running even though their outputs are on disk."""
    for w in workers:
        Path(lw.worker_log_path(out_root, w, stamp)).write_text(f"[w{w}] start\n")


def write_fake_heartbeat(out_root, stamp, epoch, pid, cycle=1):
    Path(out_root, "logs",
         f"watchdog_heartbeat_{stamp}.json").write_text(json.dumps({
             "utc": rc.utc_now(), "epoch": epoch, "cycle": cycle, "pid": pid,
             "launch": stamp,
             "tmp": os.path.join(out_root, "_tmp")}) + "\n")


# -------------------------------------------------------------------- tests
def test_normal_end(root):
    """Every worker finished normally and the run is complete -> done record,
    exit 0 (exercised through main() as well)."""
    cfg, cfg_path, out_root, stamp, snap, units = make_run(root, "normal")
    st = lw.collect_run_state(out_root)
    check("1 fixture is a complete run (16/16 units, run complete)",
          st["total_valid"] == 16 and st["run_complete"]
          and not st["incomplete"], str(st["incomplete"])[:200])
    rc_, out = run_quiet(cfg, max_cycles=1)
    done = done_record(out_root)
    lines = watchdog_lines(out_root)
    check("1 normal end -> exit 0 with a watchdog_done record",
          rc_ == 0 and done is not None and done["run_complete"] is True
          and done["expected_workers_all_exited"] is True
          and done["cycles"] == 1 and done["launch"] == stamp, str(done))
    check("1 status line per interval in watchdog.jsonl with the launch, the "
          "scratch dir, the worker states, valid-unit count, zero pairs and "
          "problem count",
          len(lines) == 1 and lines[0]["launch"] == stamp
          and lines[0]["tmp"] == os.path.join(out_root, "_tmp")
          and lines[0]["workers"]["0"]["completed"] is True
          and lines[0]["valid_units"] == 16 and lines[0]["problems"] == 0
          and lines[0]["zero_pairs_checked"] >= 1
          and lines[0]["utc"], str(lines[-1])[:160])
    check("1 heartbeat written every cycle with the pid, cycle and scratch "
          "path (the guard's lifeline)",
          json.loads(Path(out_root, "logs",
                          f"watchdog_heartbeat_{stamp}.json").read_text())
          ["tmp"] == os.path.join(out_root, "_tmp"))
    check("1 the watchdog created and used <out_root>/_tmp (R7d #10)",
          os.path.isdir(os.path.join(out_root, "_tmp")))
    check("1 no stop record on the normal path",
          stop_record(out_root) is None)
    # the CLI entry (config -> out_root -> check_out_root -> run_watch);
    # sleep past the one-second stamp resolution so this is a SECOND done
    # record, not an overwrite of the first
    time.sleep(1.2)
    saved_cor = rc.check_out_root
    rc.check_out_root = lambda p, prefix=None: os.path.realpath(os.fspath(p))
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc2 = watch.main(["--config", snap, "--launch", stamp,
                              "--interval", "5"])
    finally:
        rc.check_out_root = saved_cor
    check("1 main(canonical --config, --launch, --interval) exits 0 on the "
          "complete run",
          rc2 == 0 and len(list(Path(out_root, "logs")
                                .glob("watchdog_done_*.json"))) == 2,
          buf.getvalue().strip().splitlines()[-1][:100])


def test_failed_launch_then_success(root):
    """G3r15: a fully reaped failed launch is retained as history but is
    neither a launch record nor a reason to reject the later complete run.
    With no explicit --launch, the watchdog binds the real launch and writes
    done.  An unconfirmed child in that failed launch remains a blocker."""
    cfg, _cp, out_root, stamp, _snap, _units = make_run(
        root, "failed_then_success")
    failed_stamp = "20260919T110000Z"
    add_failed_launch_history(out_root, failed_stamp, confirmed_exited=True)
    st = lw.collect_run_state(out_root)
    status_buf = io.StringIO()
    with contextlib.redirect_stdout(status_buf):
        status_rc = lw.print_status(out_root)
    status_text = status_buf.getvalue()
    rc_, out = run_quiet(cfg, max_cycles=1)  # deliberately no --launch
    done = done_record(out_root)
    check("G3r15 failed launch (all workers confirmed exited) followed by a "
          "normal complete launch -> --status is complete; retained failed "
          "snapshot/history need no env log",
          st["run_complete"] and status_rc == 0 and not st["incomplete"],
          str(st["incomplete"])[:260])
    check("G3r15 --status lists the failed launch stamp, reason and 1/1 "
          "confirmed exited",
          f"failed launch {failed_stamp}:" in status_text
          and "RuntimeError: partial spawn" in status_text
          and "confirmed exited 1/1" in status_text,
          status_text[-400:])
    check("G3r15 watchdog without --launch ignores launch_failed, binds the "
          "real latest launch and writes done rather than stop-loss",
          rc_ == 0 and done is not None and done["launch"] == stamp
          and stop_record(out_root) is None,
          out[-300:])

    _cfg2, _cp2, out2, _stamp2, _snap2, _units2 = make_run(
        root, "failed_worker_unconfirmed")
    add_failed_launch_history(out2, failed_stamp, confirmed_exited=False)
    st2 = lw.collect_run_state(out2)
    check("G3r15 failed-launch worker with confirmed_exited=false -> run "
          "incomplete and the failed stamp + worker are named",
          not st2["run_complete"]
          and any(f"failed launch {failed_stamp} worker 0" in p
                  and "not confirmed exited" in p
                  for p in st2["incomplete"]),
          str(st2["incomplete"])[:300])


def test_abnormal_exit(root):
    """Worker 1 exited without a completion line -> stop: the other fake
    worker (alive, verifiably ours) is SIGTERM'd and dies, a complete stop
    record is written, exit code 1."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "abnormal")
    w0 = fake_worker_proc(snap)
    Path(out_root, "logs", "worker_0.pid").write_text(f"{w0.pid}\n")
    # worker 1: an already-exited pid and a log WITHOUT the completion line
    gone = subprocess.Popen(["/bin/sleep", "0.1"])
    gone.wait()
    gone2 = subprocess.Popen(["/bin/sleep", "0.1"])
    gone2.wait()
    Path(out_root, "logs", "worker_1.pid").write_text(f"{gone.pid}\n")
    wl1 = Path(lw.worker_log_path(out_root, 1, stamp))
    wl1.write_text("[w1] start\n[w1] skip  base m04 b000\n")
    rewrite_launch_pids(out_root, stamp, {0: w0.pid, 1: gone.pid,
                                          2: gone2.pid})
    restore = stub_cmdlines({w0.pid: worker_cmd(snap, stamp)})
    try:
        rc_, out = run_quiet(cfg, max_cycles=3)
    finally:
        restore()
    rec = stop_record(out_root)
    check("2 worker exited without completing -> nonzero exit + stop record",
          rc_ == 1 and rec is not None
          and any("worker 1" in r and "exited without" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])
    check("2 the live verified worker was SIGTERM'd and is gone",
          rec["pids_sigtermed"] == [w0.pid]
          and rec["workers"]["0"]["signalled"] is True
          and w0.poll() is not None
          and not lw.pid_alive(w0.pid), f"poll={w0.poll()}")
    check("2 stop record content: reasons / evidence / per-worker final "
          "states / the two distinct exit booleans (R7d #2)",
          set(rec) >= {"utc", "reasons", "evidence", "workers",
                       "pids_sigtermed", "pids_sigkilled",
                       "signalled_pids_all_exited",
                       "expected_workers_all_exited",
                       "mismatched_pids_not_signalled"}
          and rec["signalled_pids_all_exited"] is True
          and rec["expected_workers_all_exited"] is True
          and rec["workers"]["1"]["completed"] is False, str(rec["workers"]))
    if w0.poll() is None:
        w0.kill()
        w0.wait()


def test_log_error(root):
    """A worker log containing ERROR (or Traceback) stops the run."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "logerr")
    wl1 = Path(lw.worker_log_path(out_root, 1, stamp))
    wl1.write_text(wl1.read_text() + "Traceback (most recent call last):\n"
                   "ERROR: simulated crash\n")
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("3 ERROR / Traceback in a worker log -> stop, the line named",
          rc_ == 1 and rec is not None
          and any("worker 1 log" in r and "ERROR" in r for r in rec["reasons"]),
          str(rec["reasons"])[:200])


def test_zero_ne_base(root):
    """A completed zero unit that is not bitwise the base unit stops the run
    (the unit itself stays VALID, so only this rule catches it)."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "zerobad")
    zp = rc.unit_path(out_root, "zero", 4, 0)
    d = rc.read_unit(zp)
    d["fields"] = d["fields"] + np.float32(0.001)
    os.remove(zp)
    rc.write_unit(zp, d, 0)
    st = lw.collect_run_state(out_root)
    check("4 fixture: the tampered zero unit still counts as VALID (16/16) "
          "— only the zero/base rules catch it (the final byte-level pass "
          "now names it too)",
          st["total_valid"] == 16 and st["units_complete"]
          and any("not bitwise identical" in r for r in st["incomplete"]),
          str(st["incomplete"])[:140])
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("4 zero unit != base unit -> stop, the pair named",
          rc_ == 1 and rec is not None
          and any("zero/m04/b000" in r and "not bitwise identical" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])


def test_pid_mismatch_is_control_loss(root):
    """R7d #2 (reworked semantics): a pid of the launch record that cannot be
    verified (foreign command line / pid reuse) is CONTROL LOST — the run is
    stopped, the OTHER verified workers are SIGTERM'd, the failing pid is
    never signalled, and the record distinguishes 'signalled pids exited'
    from 'all expected workers confirmed exited'."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "pidmismatch")
    outsider = subprocess.Popen(["/bin/sleep", "120"])    # plain sleep: not ours
    w0 = fake_worker_proc(snap)
    gone2 = subprocess.Popen(["/bin/sleep", "0.1"])
    gone2.wait()
    Path(out_root, "logs", "worker_1.pid").write_text(f"{outsider.pid}\n")
    Path(out_root, "logs", "worker_0.pid").write_text(f"{w0.pid}\n")
    rewrite_launch_pids(out_root, stamp, {0: w0.pid, 1: outsider.pid,
                                          2: gone2.pid})
    restore = stub_cmdlines({
        w0.pid: worker_cmd(snap, stamp),
        outsider.pid: "/bin/sleep 120"})
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=2)
    finally:
        restore()
    rec = stop_record(out_root)
    check("5 record pid failing identity -> CONTROL LOSS stop with both "
          "booleans distinguished (R7d #2)",
          rc_ == 1 and rec is not None
          and any("fails the launch-record identity check" in r
                  and "control lost" in r for r in rec["reasons"])
          and rec["signalled_pids_all_exited"] is True
          and rec["expected_workers_all_exited"] is False
          and rec["mismatched_pids_not_signalled"] == {"1": outsider.pid},
          str(rec["reasons"])[:220])
    check("5 the verified worker was stopped; the mismatched pid was never "
          "signalled and survived",
          rec["pids_sigtermed"] == [w0.pid]
          and outsider.pid not in rec["pids_sigtermed"]
          and outsider.poll() is None and w0.poll() is not None,
          f"outsider={outsider.poll()} w0={w0.poll()}")
    for p in (outsider, w0):
        if p.poll() is None:
            p.kill()
            p.wait()


def test_missing_latent_record(root):
    """A (launch, worker) that sampled units but lost its latent_capture
    record (or carries an invalid one) stops the run."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "nolatent")
    prog = Path(out_root, "logs", "progress_w1.jsonl")
    kept = [json.loads(s) for s in prog.read_text().splitlines() if s.strip()]
    lines = [r for r in kept if r.get("event") != "latent_capture"]
    prog.write_text("".join(json.dumps(r) + "\n" for r in lines))
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("6 launch worker with units but no latent_capture record -> stop, "
          "named per (launch, worker)",
          rc_ == 1 and rec is not None
          and any(f"launch {stamp} worker 1" in r and "no latent_capture" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])
    # an INVALID record (wrong seeds) is caught too
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "badlatent")
    prog = Path(out_root, "logs", "progress_w1.jsonl")
    kept = [json.loads(s) for s in prog.read_text().splitlines() if s.strip()]
    for r in kept:
        if r.get("event") == "latent_capture":
            r["seeds"] = [int(s) + 1 for s in r["seeds"]]
    prog.write_text("".join(json.dumps(r) + "\n" for r in kept))
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("6 latent_capture record with wrong seeds -> stop, named",
          rc_ == 1 and rec is not None
          and any("latent_capture" in r and "seeds" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])


def test_unit_and_audit_problems(root):
    """A unit that fails validation and an inconsistent condition audit each
    stop the run (reusing the --status checker)."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "badunit")
    Path(rc.unit_path(out_root, "base", 7, 1)).write_bytes(b"junk")
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("7 unit failing validation -> stop, the unit named",
          rc_ == 1 and rec is not None
          and any("base/m07/b001" in r and "failed validation" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "badaudit")
    ap = Path(out_root, "condition_audit.jsonl")
    lines = [json.loads(s) for s in ap.read_text().splitlines() if s.strip()]
    tgt = next(l for l in lines if l["cond_id"] == "tp1_w" and l["worker"] == 1)
    tgt["integral_1deg_K_km2"] = tgt["integral_1deg_K_km2"] * 1.001
    ap.write_text("".join(json.dumps(l, sort_keys=True) + "\n" for l in lines))
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("7 inconsistent condition audit (cross-worker integral) -> stop "
          "via the reused --status checker",
          rc_ == 1 and rec is not None
          and any("integral_1deg_K_km2 differs between workers" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])


def test_all_completed_but_incomplete(root):
    """All workers finished normally but the run is NOT complete -> stop with
    the completeness problems as reasons."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "incomp")
    os.remove(rc.unit_path(out_root, "tp1_c", 7, 1))
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("8 all workers complete but a unit missing -> stop with the final "
          "completeness problems",
          rc_ == 1 and rec is not None
          and any("final run-completeness check failed" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])


def test_startup_no_audit(root):
    """G3r8 (1): the watchdog starts before ANY worker has written an audit
    line — the 2026-09-19 11:44Z state: four workers alive and still loading,
    zero units, no condition_audit.jsonl — and runs several cycles WITHOUT
    stopping (the old code stopped on 'condition_audit.jsonl missing')."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(
        root, "startup", run_workers=False, n_workers=4)
    procs, restore = live_workers(out_root, snap, stamp, n=4)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3)
    finally:
        release_workers(procs, restore)
    lines = watchdog_lines(out_root)
    check("9 no audit file yet + workers alive -> 3 clean cycles, no stop "
          "(the G3r8 startup false positive is gone)",
          rc_ is None and stop_record(out_root) is None and len(lines) == 3
          and all(l["problems"] == 0 and l["valid_units"] == 0
                  for l in lines), str(lines[-1])[:160])
    check("9 every status line records 'audit: not yet written' (jsonl field "
          "+ stdout) with all four workers matching",
          all(l["audit"] == "not yet written" for l in lines)
          and all(l["workers"][str(w)]["pid_state"] == "match"
                  for l in lines for w in range(4))
          and "audit not yet written" in out,
          out.strip().splitlines()[-1][:120])


def _harvest_audit_and_reset(root, name):
    """A full fixture whose audit file, units, progress logs and env logs are
    then removed and whose workers are alive with start-only logs: the
    loading-period state (nothing completed yet, audit lines about to appear
    as the first conditions get injected).  Returns the harvested per-worker
    audit lines for the grow scenarios."""
    cfg, cfg_path, out_root, stamp, snap, units = make_run(root, name)
    ap = Path(out_root, "condition_audit.jsonl")
    by_worker = {}
    for s in ap.read_text().splitlines():
        if s.strip():
            rec = json.loads(s)
            by_worker.setdefault(rec["worker"], []).append(s + "\n")
    n = [len(by_worker.get(w, [])) for w in (0, 1, 2)]
    ap.unlink()
    shutil.rmtree(Path(out_root, "units"))
    for p in Path(out_root, "logs").glob("progress_w*.jsonl"):
        p.unlink()
    for p in Path(out_root, "logs").glob("env_*.json"):
        p.unlink()
    return cfg, cfg_path, out_root, stamp, snap, n, by_worker


def test_audit_appears(root):
    """G3r8 (2), reworked for R7d #4: with NO units completed yet (the
    loading period), audit lines appear cycle by cycle, consistent with each
    other -> no stop, and the status line tracks the growing line count."""
    cfg, _cp, out_root, stamp, snap, n, by_worker = \
        _harvest_audit_and_reset(root, "appears")
    ap = Path(out_root, "condition_audit.jsonl")
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    step = {"w": 0}

    def grow(sec):
        if step["w"] <= 2:
            with open(ap, "a") as f:
                f.writelines(by_worker.get(step["w"], []))
            step["w"] += 1
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=5, sleep_fn=grow)
    finally:
        release_workers(procs, restore)
    lines = watchdog_lines(out_root)

    def nlines(status):
        return None if status == "not yet written" else int(status.split()[0])
    seq = [nlines(l["audit"]) for l in lines]
    check("10 loading period: consistent audit lines appearing one worker "
          "per cycle -> no stop, the audit status grows (pairwise rules "
          "still run)",
          rc_ is None and stop_record(out_root) is None and len(lines) == 5
          and seq == [None, n[0], n[0] + n[1], sum(n), sum(n)]
          and all(l["problems"] == 0 for l in lines), str(seq))


def test_audit_inconsistent_appears(root):
    """G3r8 (3): a line INCONSISTENT with the existing ones appears mid-run
    -> stop, the field and the differing workers named."""
    cfg, _cp, out_root, stamp, snap, n, by_worker = \
        _harvest_audit_and_reset(root, "appearsbad")
    # rebuild mutable records from the harvested text (the file itself is
    # already gone)
    parsed = {w: [json.loads(s) for s in lines]
              for w, lines in by_worker.items()}
    ap = Path(out_root, "condition_audit.jsonl")
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    step = {"w": 0}

    def grow_bad(sec):
        if step["w"] <= 2:
            group = parsed[step["w"]]
            if step["w"] == 2:      # worker 2's tp1_w line disagrees
                tgt = next(r for r in group if r["cond_id"] == "tp1_w")
                tgt["integral_1deg_K_km2"] = tgt["integral_1deg_K_km2"] * 1.001
            with open(ap, "a") as f:
                for r in group:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
            step["w"] += 1
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=6,
                             sleep_fn=grow_bad)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    check("11 an inconsistent audit line appearing mid-run -> stop, the "
          "cross-worker difference named (no coverage needed to catch it)",
          rc_ == 1 and rec is not None
          and any("integral_1deg_K_km2 differs between workers" in r
                  and "tp1_w" in r for r in rec["reasons"]),
          str(rec["reasons"])[:220])


def test_final_coverage(root):
    """G3r8 (4): coverage stays a FINAL-integrity requirement — every worker
    finished normally, the existing audit lines are consistent, but one
    (cond, worker) row is missing -> the run is judged incomplete at the end
    (stop, exit 1).  (With R7d #4 the same loss also stops the run from
    cycle 2 when units are already complete — see test 22.)"""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "nocover")
    ap = Path(out_root, "condition_audit.jsonl")
    lines = [json.loads(s) for s in ap.read_text().splitlines() if s.strip()]
    keep = [r for r in lines
            if not (r["cond_id"] == "tp1_c" and r["worker"] == 1)]
    ap.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("12 all workers complete + one (cond, worker) audit line missing -> "
          "final completeness check still stops the run (coverage kept)",
          rc_ == 1 and rec is not None
          and any("final run-completeness check failed" in r
                  for r in rec["reasons"])
          and any("no line for (tp1_c, worker 1)" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:240])


def test_zero_before_base(root):
    """G3r9 (1): the zero unit for a (month, block) lands BEFORE the base
    unit (they belong to different workers).  The old code recorded the
    pair as checked while the base was still absent, so it was never
    compared; now the first cycle compares nothing, records nothing and
    reports the pair as waiting, and the cycle after the base appears
    compares it (equal -> no stop, never re-compared while unchanged)."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "zerowait")
    # hold ALL four base units out of the tree, then let only m04/b000 land:
    # cycle 1 then has zero units on disk and no base to compare them with
    held = {}
    for m in (4, 7):
        for b in (0, 1):
            bp = rc.unit_path(out_root, "base", m, b)
            held[(m, b)] = os.path.join(out_root, f"held_base_{m:02d}_{b:03d}")
            os.replace(bp, held[(m, b)])
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    step = {"done": False}

    def put_base(sec):
        if not step["done"]:
            step["done"] = True
            os.replace(held[(4, 0)], rc.unit_path(out_root, "base", 4, 0))
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3, sleep_fn=put_base)
    finally:
        release_workers(procs, restore)
    lines = watchdog_lines(out_root)
    check("13 zero units present, no base yet -> cycle 1 compares nothing, "
          "records nothing, all four pairs waiting (jsonl + stdout)",
          rc_ is None and stop_record(out_root) is None and len(lines) == 3
          and lines[0]["zero_pairs_checked"] == 0
          and lines[0]["zero_pairs_checked_total"] == 0
          and lines[0]["zero_pairs_waiting"] == 4
          and "zero pairs 0 (total 0, waiting 4)" in out,
          str(lines[0])[:200])
    check("13 base m04/b000 appears -> that cycle compares exactly its pair "
          "(equal: no stop) and no later cycle re-compares it",
          lines[1]["zero_pairs_checked"] == 1
          and lines[1]["zero_pairs_checked_total"] == 1
          and lines[1]["zero_pairs_waiting"] == 3
          and lines[2]["zero_pairs_checked"] == 0
          and lines[2]["zero_pairs_checked_total"] == 1
          and lines[2]["zero_pairs_waiting"] == 3
          and all(l["problems"] == 0 for l in lines), str(lines[-1])[:200])


def test_zero_before_base_diff(root):
    """G3r9 (2): the same race with a zero unit that DIFFERS from base —
    nothing stops while the base is absent, and the first cycle after it
    appears stops the run and names the pair (the old code never compared
    such a pair at all)."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "zerobadwait")
    zp = rc.unit_path(out_root, "zero", 4, 0)
    d = rc.read_unit(zp)
    d["fields"] = d["fields"] + np.float32(0.001)
    os.remove(zp)
    rc.write_unit(zp, d, 0)
    bp = rc.unit_path(out_root, "base", 4, 0)
    held = os.path.join(out_root, "held_base_m04_b000.npz")
    os.replace(bp, held)
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    step = {"done": False}

    def put_base(sec):
        if not step["done"]:
            step["done"] = True
            os.replace(held, bp)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3, sleep_fn=put_base)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)
    check("14 zero != base with the zero written first -> no stop while the "
          "base is absent; the first cycle after it appears stops the run "
          "and names the pair",
          rc_ == 1 and rec is not None
          and any("zero/m04/b000" in r and "not bitwise identical" in r
                  for r in rec["reasons"])
          and len(lines) == 2 and lines[0]["problems"] == 0
          and lines[0]["zero_pairs_waiting"] == 1
          and lines[1]["zero_pairs_checked"] == 1,
          str(rec["reasons"])[:220] if rec else "no stop record")


def test_zero_pair_recheck_on_rewrite(root):
    """G3r9 (3): the checked key carries BOTH mtimes — rewriting either side
    re-opens the pair (compared again, the total grows); a rewrite that
    makes them differ then stops the run."""
    cfg, _cfg_path, out_root, stamp, snap, units = make_run(root, "zerorecheck")
    zp = rc.unit_path(out_root, "zero", 4, 0)
    bp = rc.unit_path(out_root, "base", 4, 0)
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    step = {"n": 0}

    def bump(path):
        os.utime(path, times=(time.time() + 10, time.time() + 10))

    def rewrite(sec):
        step["n"] += 1
        if step["n"] == 1:            # base rewritten, same bytes, new mtime
            d = rc.read_unit(bp)
            os.remove(bp)
            rc.write_unit(bp, d, 0)
            bump(bp)
        elif step["n"] == 2:          # zero side rewritten to differ
            d = rc.read_unit(zp)
            d["fields"] = d["fields"] + np.float32(0.001)
            os.remove(zp)
            rc.write_unit(zp, d, 0)
            bump(zp)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=4,
                             sleep_fn=rewrite)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)
    check("15 rewriting the base (same bytes) re-compares the pair (total "
          "grows); rewriting the zero to differ re-checks and stops",
          len(lines) == 3
          and lines[0]["zero_pairs_checked"] == 4
          and lines[0]["zero_pairs_checked_total"] == 4
          and lines[1]["zero_pairs_checked"] == 1
          and lines[1]["zero_pairs_checked_total"] == 5
          and rc_ == 1 and rec is not None
          and any("zero/m04/b000" in r and "not bitwise identical" in r
                  for r in rec["reasons"]),
          str(rec["reasons"])[:220] if rec else "no stop record")


# ------------------------------------------- R7d rework regressions (16 and on)
def _drive_worker(cfg, snap_sha, part, out_root, w, stamp, conds, n_total):
    m = twm.fresh_model()
    twm.rw.set_model_attrs(m, cfg)
    twm.rw.prepare_and_run(m, cfg, snap_sha, part, out_root, w, stamp,
                           facts_fn=lambda c, b: dict(twm.fake_facts(),
                                                      base_window_sha256=b),
                           sample_fn=twm.mock_sample_block,
                           latents_fn=twm.mock_latents, conds=conds,
                           n_total=n_total)
    Path(lw.worker_log_path(out_root, w, stamp)).write_text(
        f"[w{w}] start\n[w{w}] all {len(part)} units complete "
        f"(0 skipped, {len(part)} run)\n")


def test_two_phase_append(root):
    """R7d #1 (blocking): phase 1 completes -> old logs retained -> blocks
    appended in the SAME run under a NEW launch -> the watchdog binds to the
    new launch (old completion lines do not count) and finishes normally."""
    cfg, _cp, out_root, stamp1, snap1, units = make_run(root, "phase1")
    rc_, out = run_quiet(cfg, max_cycles=1)
    check("16 phase 1: watchdog completes the first launch (done record)",
          rc_ == 0 and done_record(out_root) is not None, out[-120:])

    # phase 2: n_blocks 2 -> 3 in the same run, new snapshot / manifest entry
    adir = Path(root) / "phase1"
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["n_blocks"] = 3
    cfg2_path = adir / "cfg_p2.json"
    cfg2_path.write_text(json.dumps(cfg2, indent=2) + "\n")
    cfg2 = rc.load_config(str(cfg2_path))
    time.sleep(1.1)                       # a distinct launch stamp
    stamp2 = rc.utc_stamp()
    snap2, sha2 = lw.write_config_snapshot(out_root, str(cfg2_path), stamp2)
    err = rc.update_time_table(out_root, cfg2)
    assert err is None, err
    conds = rc.load_conditions(cfg2)
    with open(lw.manifest_path(out_root)) as f:
        identity_sha = json.load(f)["identity_sha256"]
    err = lw.commit_manifest(out_root, cfg2, sha2, conds, identity_sha,
                             rc.utc_now(), os.path.basename(snap2))
    assert err is None, err
    units2 = rc.build_units(cfg2, [c["cond_id"] for c in conds])
    # the launch record is written BEFORE the workers produce units (as with
    # the real launcher, whose workers load for minutes first)
    dead = [subprocess.Popen(["/bin/sleep", "0.05"]) for _ in range(3)]
    for p in dead:
        p.wait()
    rck.write_launch_record(out_root, stamp2, rck.make_launch_record(
        out_root, stamp2, os.path.basename(snap2), sha2, cfg2, conds,
        [(w, w, dead[w].pid, None) for w in range(3)], 2))

    # the R7d #1 counterexample in the positive: the OLD logs all say
    # 'complete', the new launch's workers are still running -> no premature
    # final check, no stop
    strip_completion_lines(out_root, stamp2)     # (no such logs yet: no-op)
    procs, restore = live_workers(out_root, snap2, stamp2)
    try:
        rc_, out = run_quiet(cfg2, interval=0.01, max_cycles=2)
    finally:
        release_workers(procs, restore)
    lines = watchdog_lines(out_root)[-2:]      # phase 1 added one line
    check("16 old launch's completion lines do NOT satisfy the new launch: "
          "workers run on, no stop, no final check",
          rc_ is None and stop_record(out_root) is None and len(lines) == 2
          and all(not l["workers"][str(w)]["completed"] for l in lines
                  for w in range(3)), str(lines[-1]["workers"])[:120])

    for w in range(3):
        _drive_worker(cfg2, sha2, rc.partition(units2, w, 3), out_root, w,
                      stamp2, conds, len(units2))
    rc_, out = run_quiet(cfg2, max_cycles=1)
    st = lw.collect_run_state(out_root)
    check("16 phase 2 finishes normally under the new launch: 24/24 valid, "
          "run complete, done record names launch 2",
          rc_ == 0 and st["total_valid"] == 24 and st["run_complete"]
          and done_record(out_root)["launch"] == stamp2, out[-160:])
    check("16 history preserved: both launch records, both snapshots, the "
          "old worker logs still on disk",
          rck.latest_launch_stamp(out_root) == stamp2
          and Path(out_root, "logs", f"launch_{stamp1}.json").exists()
          and Path(snap1).exists() and Path(snap2).exists()
          and Path(lw.worker_log_path(out_root, 0, stamp1)).exists())


def test_restart_after_historical_failure(root):
    """R7d #1: a launch that FAILED (its log carries ERROR) does not poison
    the next launch of the same run — the watchdog bound to the new launch
    finishes normally although the historical log still says ERROR."""
    cfg, _cp, out_root, stamp1, snap1, units = make_run(root, "restart")
    wl1 = Path(lw.worker_log_path(out_root, 1, stamp1))
    wl1.write_text(wl1.read_text() + "ERROR: historical failure\n")
    Path(out_root, "logs",
         f"watchdog_stop_{stamp1}.json").write_text(json.dumps(
             {"utc": "2026-09-19T12:00:10Z", "reasons": ["history"]}) + "\n")

    # relaunch the SAME config: new stamp + record, all units valid -> the
    # workers skip everything, write env logs of the new launch and their
    # completion lines for the recorded N
    time.sleep(1.1)
    stamp2 = rc.utc_stamp()
    snap2, sha2 = lw.write_config_snapshot(out_root, snap1, stamp2)
    conds = rc.load_conditions(cfg)
    with open(lw.manifest_path(out_root)) as f:
        identity_sha = json.load(f)["identity_sha256"]
    err = lw.commit_manifest(out_root, cfg, sha2, conds, identity_sha,
                             rc.utc_now(), os.path.basename(snap2))
    assert err is None, err
    units = rc.build_units(cfg, [c["cond_id"] for c in conds])
    dead = [subprocess.Popen(["/bin/sleep", "0.05"]) for _ in range(3)]
    for p in dead:
        p.wait()
    rck.write_launch_record(out_root, stamp2, rck.make_launch_record(
        out_root, stamp2, os.path.basename(snap2), sha2, cfg, conds,
        [(w, w, dead[w].pid, None) for w in range(3)], 2))
    for w in range(3):
        _drive_worker(cfg, sha2, rc.partition(units, w, 3), out_root, w,
                      stamp2, conds, len(units))
    rc_, out = run_quiet(cfg, max_cycles=1)
    check("17 historical ERROR log + old stop record do not affect the new "
          "launch: normal completion, exit 0, no new stop record",
          rc_ == 0 and done_record(out_root) is not None
          and len(list(Path(out_root, "logs")
                       .glob("watchdog_stop_*.json"))) == 1,
          out[-160:])


def test_pid_lost(root):
    """R7d #2: an expected worker whose pid is simply GONE before finishing
    (pid file lost or process dead, no completion line) is control loss ->
    stop; and the pid-file / record disagreement is recorded as evidence."""
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "pidlost")
    gone = subprocess.Popen(["/bin/sleep", "0.1"])
    gone.wait()
    Path(out_root, "logs", "worker_2.pid").unlink()      # pid file lost
    wl2 = Path(lw.worker_log_path(out_root, 2, stamp))
    wl2.write_text("[w2] start\n")
    rewrite_launch_pids(out_root, stamp, {2: gone.pid})
    w0 = fake_worker_proc(snap)
    rewrite_launch_pids(out_root, stamp, {0: w0.pid})
    Path(out_root, "logs", "worker_0.pid").write_text(f"{w0.pid}\n")
    restore = stub_cmdlines({w0.pid: worker_cmd(snap, stamp)})
    try:
        rc_, out = run_quiet(cfg, max_cycles=2)
    finally:
        restore()
        if w0.poll() is None:
            w0.kill()
            w0.wait()
    rec = stop_record(out_root)
    check("18 expected worker gone without completing -> stop (control "
          "loss), the OTHER verified worker stopped, both booleans true",
          rc_ == 1 and rec is not None
          and any("worker 2" in r and "exited without" in r
                  for r in rec["reasons"])
          and rec["pids_sigtermed"] == [w0.pid]
          and rec["signalled_pids_all_exited"] is True
          and rec["expected_workers_all_exited"] is True,
          str(rec["reasons"])[:200])


def test_presignal_recheck(root):
    """R7d #2: identity is re-verified IMMEDIATELY before every signal — a
    victim whose command line changes between the check and the stop is NOT
    signalled and is named in the record."""
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "recheck")
    w0 = fake_worker_proc(snap)
    gone = subprocess.Popen(["/bin/sleep", "0.1"])
    gone.wait()
    gone2 = subprocess.Popen(["/bin/sleep", "0.1"])
    gone2.wait()
    rewrite_launch_pids(out_root, stamp, {0: w0.pid, 1: gone.pid,
                                          2: gone2.pid})
    wl1 = Path(lw.worker_log_path(out_root, 1, stamp))
    wl1.write_text("[w1] start\n")          # w1 dead + incomplete -> stop
    Path(out_root, "logs", "worker_0.pid").write_text(f"{w0.pid}\n")
    Path(out_root, "logs", "worker_1.pid").write_text(f"{gone.pid}\n")
    calls = {"n": 0}

    def flipping_cmdline(pid):
        calls["n"] += 1
        # call 1 = the interval check (verifies); from call 2 on (the stop
        # path's pre-SIGTERM re-verification) the pid answers as a foreign
        # process — a pid-reuse flip between check and signal
        if calls["n"] <= 1:
            return worker_cmd(snap, stamp)
        return "/usr/sbin/teald --something-else"

    saved = watch.pid_cmdline
    watch.pid_cmdline = flipping_cmdline
    try:
        rc_, out = run_quiet(cfg, max_cycles=2)
    finally:
        watch.pid_cmdline = saved
    rec = stop_record(out_root)
    check("19 a victim whose identity no longer verifies right before the "
          "signal is NOT signalled and is named in the record",
          rc_ == 1 and rec is not None
          and rec["pids_sigtermed"] == []
          and len(rec["identity_recheck_failures"]) == 1
          and "worker 0" in rec["identity_recheck_failures"][0]
          and w0.poll() is None,
          str(rec["identity_recheck_failures"])[:160])
    if w0.poll() is None:
        w0.kill()
        w0.wait()


def test_watchdog_self_failure(root):
    """R7d #3 (blocking): a failure of the watchdog ITSELF — an exception
    inside a check, or an unwritable heartbeat — becomes a named problem and
    a controlled stop instead of a silent death that leaves workers
    unsupervised."""
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "selffail")
    saved = rck.condition_audit_problems

    def crashing_checker(*a, **k):
        raise RuntimeError("simulated checker crash")

    rck.condition_audit_problems = crashing_checker
    try:
        rc_, out = run_quiet(cfg, max_cycles=3)
    finally:
        rck.condition_audit_problems = saved
    rec = stop_record(out_root)
    check("20 an exception inside a check -> controlled stop, the exception "
          "named as the reason, exit 1",
          rc_ == 1 and rec is not None
          and any("watchdog check failed in cycle 1" in r
                  and "RuntimeError" in r for r in rec["reasons"]),
          str(rec["reasons"])[:200])

    cfg, _cp, out_root, stamp, snap, units = make_run(root, "hbfail")

    def crashing_heartbeat(*a, **k):
        raise OSError("disk full")

    saved_hb = watch.write_heartbeat
    watch.write_heartbeat = crashing_heartbeat
    try:
        rc_, out = run_quiet(cfg, max_cycles=3)
    finally:
        watch.write_heartbeat = saved_hb
    rec = stop_record(out_root)
    check("20 an unwritable heartbeat -> controlled stop before any check "
          "runs, exit 1",
          rc_ == 1 and rec is not None
          and any("could not write its heartbeat" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])


def test_guard_mode(root):
    """R7d #3: the guard watches the watchdog heartbeat.  Fresh heartbeat +
    live watchdog -> idles.  Stale heartbeat, or a dead watchdog with no
    done/stop record -> stops the launch's verified workers and writes a
    guard_stop record.  A done record after the last heartbeat -> stands
    down with exit 0."""
    def scene(name):
        cfg, _cp, out_root, stamp, snap, units = make_run(root, name)
        strip_completion_lines(out_root, stamp)
        procs, restore = live_workers(out_root, snap, stamp)
        return cfg, out_root, stamp, procs, restore

    # (a) fresh heartbeat + live watchdog pid -> no action
    cfg, out_root, stamp, procs, restore = scene("guardok")
    wd = fake_worker_proc(snap := str(Path(out_root, "configs",
                                           f"config_{stamp}.json")))
    write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=3)
    finally:
        restore()
        if wd.poll() is None:
            wd.kill()
            wd.wait()
    check("21 guard: fresh heartbeat + live watchdog -> 3 idle cycles, no "
          "guard_stop record",
          rc_ is None and guard_stop_record(out_root) is None
          and all(p.poll() is None for p in procs), out.strip()[-120:])

    # (b) stale heartbeat -> stop the launch's verified workers
    cfg, out_root, stamp, procs, restore = scene("guardstale")
    wd = subprocess.Popen(["/bin/sleep", "0.1"])
    wd.wait()                                   # the watchdog is long gone
    write_fake_heartbeat(out_root, stamp, time.time() - 10000, wd.pid)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01)
    finally:
        restore()
    rec = guard_stop_record(out_root)
    check("21 guard: stale heartbeat -> guard_stop record, verified workers "
          "stopped, exit 1",
          rc_ == 1 and rec is not None and rec["kind"] == "guard_stop"
          and any("stale" in r for r in rec["reasons"])
          and rec["pids_sigtermed"]
          and all(p.poll() is not None for p in procs),
          str(rec["reasons"])[:160])

    # (c) dead watchdog pid, no terminal record after the heartbeat -> stop
    cfg, out_root, stamp, procs, restore = scene("guarddead")
    wd = subprocess.Popen(["/bin/sleep", "0.1"])
    wd.wait()
    write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01)
    finally:
        restore()
    rec = guard_stop_record(out_root)
    check("21 guard: watchdog process gone with no done/stop record -> stop",
          rc_ == 1 and rec is not None
          and any("exited with no done/stop record" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:160])

    # (d) a done record newer than the heartbeat -> stand down, exit 0
    # (a real done record always carries its launch — G3r11 binds on it)
    cfg, out_root, stamp, procs, restore = scene("guarddone")
    wd = subprocess.Popen(["/bin/sleep", "0.1"])
    wd.wait()
    write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    Path(out_root, "logs",
         f"watchdog_done_{rc.utc_stamp()}.json").write_text(
             json.dumps({"utc": rc.utc_now(), "launch": stamp}) + "\n")
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01)
    finally:
        release_workers(procs, restore)
    check("21 guard: done record after the last heartbeat -> stands down "
          "with exit 0, workers untouched",
          rc_ == 0 and guard_stop_record(out_root) is None, out.strip()[-120:])


def test_guard_launch_binding(root):
    """G3r11: the guard judges ONLY this launch's records.  A done/stop of
    an earlier launch of the same run (newest mtime, this launch's
    heartbeat not yet written) must not stand the guard down; the guard may
    start before the watchdog (a startup grace waits --stale s from the
    guard's own start for the first heartbeat); after the heartbeat the old
    rules apply over the LAUNCH-BOUND terminal set; a heartbeat naming
    another launch is a named problem and a stop."""
    def scene(name):
        cfg, _cp, out_root, stamp, snap, units = make_run(root, name)
        strip_completion_lines(out_root, stamp)
        procs, restore = live_workers(out_root, snap, stamp)
        return cfg, out_root, stamp, procs, restore

    def touch_future(path):
        os.utime(path, times=(time.time() + 10, time.time() + 10))

    old = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() - 7200))

    # (a) history's done (newest mtime) + no heartbeat of this launch yet:
    # wait for the first heartbeat, run a normal cycle, then stand down on
    # THIS launch's done only
    cfg, out_root, stamp, procs, restore = scene("gbind")
    hist = Path(out_root, "logs", f"watchdog_done_{old}.json")
    hist.write_text(json.dumps({"utc": old, "launch": old,
                                "run_complete": True}) + "\n")
    touch_future(hist)
    wd = subprocess.Popen(["/bin/sleep", "60"])
    step = {"n": 0}

    def watchdog_starts(sec):
        step["n"] += 1
        if step["n"] == 1:
            write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
        elif step["n"] == 2:
            Path(out_root, "logs",
                 f"watchdog_done_{rc.utc_stamp()}.json").write_text(
                     json.dumps({"utc": rc.utc_now(), "launch": stamp,
                                 "run_complete": True}) + "\n")
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=6, sleep_fn=watchdog_starts)
        alive = all(p.poll() is None for p in procs)
    finally:
        release_workers(procs, restore)
        if wd.poll() is None:
            wd.kill()
            wd.wait()
    pos = [out.find(m) for m in ("waiting for the first heartbeat",
                                 "heartbeat fresh", "standing down")]
    check("27 an earlier launch's done (newest mtime) with this launch's "
          "heartbeat not yet written: the guard waits for the first "
          "heartbeat, cycles normally, and stands down only on THIS "
          "launch's done",
          rc_ == 0 and guard_stop_record(out_root) is None
          and all(i >= 0 for i in pos) and pos == sorted(pos)
          and alive
          and out.count("terminal record ignored") == 1,
          out.strip().splitlines()[-1][:120] if out.strip() else "(no output)")

    # (b) nothing in the run yet: the grace replaces the instant stop; the
    # watchdog's first heartbeat lands within it
    cfg, out_root, stamp, procs, restore = scene("ggrace")
    wd = subprocess.Popen(["/bin/sleep", "60"])
    step = {"n": 0}

    def late_watchdog(sec):
        step["n"] += 1
        if step["n"] == 2:
            write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=4, sleep_fn=late_watchdog)
        alive = all(p.poll() is None for p in procs)
    finally:
        release_workers(procs, restore)
        if wd.poll() is None:
            wd.kill()
            wd.wait()
    check("27 guard started first, run with no heartbeat and no terminal "
          "record: it waits (no stop-loss); the first heartbeat within the "
          "grace -> normal cycles, workers untouched",
          rc_ is None and guard_stop_record(out_root) is None
          and out.count("waiting for the first heartbeat") >= 2
          and "heartbeat fresh" in out
          and alive,
          out.strip().splitlines()[-1][:120] if out.strip() else "(no output)")

    # (c) the grace expires with no heartbeat ever written -> stop-loss
    cfg, out_root, stamp, procs, restore = scene("gnobeat")
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=0.5, interval=0.05,
                                   sleep_fn=lambda s: time.sleep(0.1))
    finally:
        release_workers(procs, restore)
    rec = guard_stop_record(out_root)
    check("27 no first heartbeat within --stale s of the guard start -> "
          "stop-loss, the reason says the watchdog never wrote a heartbeat",
          rc_ == 1 and rec is not None
          and any("never wrote a heartbeat" in r for r in rec["reasons"])
          and "waiting for the first heartbeat" in out
          and all(p.poll() is not None for p in procs),
          str(rec["reasons"])[:180] if rec else "no guard_stop record")

    # (d) ANOTHER launch's stop record, mtime newer than the heartbeat, the
    # watchdog dead: still 'exited without a terminal record of this launch'
    cfg, out_root, stamp, procs, restore = scene("gotherstop")
    wd = subprocess.Popen(["/bin/sleep", "0.1"])
    wd.wait()
    write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    sp = Path(out_root, "logs", f"watchdog_stop_{rc.utc_stamp()}.json")
    sp.write_text(json.dumps({"utc": rc.utc_now(), "launch": old,
                              "reasons": ["ops rerun of an old launch"]})
                  + "\n")
    touch_future(sp)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=5)
    finally:
        release_workers(procs, restore)
    rec = guard_stop_record(out_root)
    check("27 a stop record of another launch (mtime newer than this "
          "launch's heartbeat) is not this watchdog's terminal record: "
          "dead watchdog -> stop, no stand-down",
          rc_ == 1 and rec is not None
          and any("exited with no done/stop record" in r
                  for r in rec["reasons"])
          and "standing down" not in out
          and all(p.poll() is not None for p in procs),
          str(rec["reasons"])[:180] if rec else "no guard_stop record")

    # (e) a launch-less done and an unreadable stop count for nothing
    cfg, out_root, stamp, procs, restore = scene("gnolaunch")
    wd = subprocess.Popen(["/bin/sleep", "0.1"])
    wd.wait()
    write_fake_heartbeat(out_root, stamp, time.time(), wd.pid)
    nolaunch = Path(out_root, "logs", f"watchdog_done_{rc.utc_stamp()}.json")
    nolaunch.write_text(json.dumps({"utc": rc.utc_now()}) + "\n")
    bad = Path(out_root, "logs", f"watchdog_stop_{rc.utc_stamp()}.json")
    bad.write_text("{not json\n")
    for q in (nolaunch, bad):
        touch_future(q)
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=5)
    finally:
        release_workers(procs, restore)
    rec = guard_stop_record(out_root)
    check("27 done record without a launch field and unreadable stop record "
          "are named once each and count for nothing: dead watchdog -> stop, "
          "no stand-down",
          rc_ == 1 and rec is not None
          and any("exited with no done/stop record" in r
                  for r in rec["reasons"])
          and "standing down" not in out
          and nolaunch.name in out and bad.name in out
          and out.count("terminal record ignored") == 2,
          str(rec["reasons"])[:180] if rec else "no guard_stop record")

    # (f) heartbeat naming another launch -> named problem and stop
    cfg, out_root, stamp, procs, restore = scene("gwrongbeat")
    wd = subprocess.Popen(["/bin/sleep", "60"])
    Path(out_root, "logs",
         f"watchdog_heartbeat_{stamp}.json").write_text(json.dumps({
             "utc": rc.utc_now(), "epoch": time.time(), "cycle": 1,
             "pid": wd.pid, "launch": "19990101T000000Z",
             "tmp": os.path.join(out_root, "_tmp")}) + "\n")
    try:
        rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600, interval=0.01,
                                   max_cycles=3)
    finally:
        release_workers(procs, restore)
        if wd.poll() is None:
            wd.kill()
            wd.wait()
    rec = guard_stop_record(out_root)
    check("27 heartbeat whose launch field is not the guarded launch -> "
          "named problem and stop-loss (wrong heartbeat file)",
          rc_ == 1 and rec is not None
          and any("names launch" in r and "19990101T000000Z" in r
                  for r in rec["reasons"])
          and all(p.poll() is not None for p in procs),
          str(rec["reasons"])[:180] if rec else "no guard_stop record")


def test_during_run_missing_evidence(root):
    """R7d #4: once THIS launch has completed units, the evidence must be
    there — a missing audit line / env log / progress attribution is a stop
    condition after ONE cycle of grace (the bounded retry), not something
    that waits for the end of the run."""
    # (a) audit line missing: cycle 1 records the gap but does not stop,
    # cycle 2 stops naming the (cond, worker) pair
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "evaudit")
    ap = Path(out_root, "condition_audit.jsonl")
    lines = [json.loads(s) for s in ap.read_text().splitlines() if s.strip()]
    keep = [r for r in lines
            if not (r["cond_id"] == "tp1_c" and r["worker"] == 1)]
    ap.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines_j = watchdog_lines(out_root)
    check("22 audit line lost while units are complete -> cycle 1 only "
          "records the pending gap, cycle 2 stops naming (cond, worker)",
          rc_ == 1 and rec is not None and len(lines_j) == 2
          and lines_j[0]["problems"] == 0
          and lines_j[0]["pending_evidence_gaps"] >= 1
          and any("(cond tp1_c, worker 1)" in r for r in rec["reasons"]),
          str(rec["reasons"])[:220])

    # (b) env log of a worker that completed units in this launch
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "evenv")
    Path(out_root, "logs", f"env_{stamp}_w1.json").unlink()
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    check("22 env log lost (the worker only warns when it cannot write one) "
          "-> stopped from cycle 2, the launch-worker pair named",
          rc_ == 1 and rec is not None
          and any(f"env log missing for launch {stamp} worker 1" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])

    # (c) progress attribution lost: the units are on disk, new since the
    # launch record, but no done lines name them
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "evprog")
    Path(out_root, "logs", "progress_w2.jsonl").unlink()
    strip_completion_lines(out_root, stamp)
    procs, restore = live_workers(out_root, snap, stamp)
    try:
        rc_, out = run_quiet(cfg, interval=0.01, max_cycles=3)
    finally:
        release_workers(procs, restore)
    rec = stop_record(out_root)
    check("22 progress log lost while its units are complete -> stopped from "
          "cycle 2, the units named",
          rc_ == 1 and rec is not None
          and any("was completed by this launch" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:220])


def test_history_tamper_end_to_end(root):
    """R7d #5 end to end: a tampered config_history entry (n_blocks raised /
    conditions dropped) makes the FINAL acceptance fail even though every
    unit is valid."""
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "histtamp")
    mp = Path(lw.manifest_path(out_root))
    man = json.loads(mp.read_text())
    man["config_history"][0]["n_blocks"] = 8
    man["config_history"][0]["cond_ids"] = ["base"]
    mp.write_text(json.dumps(man, indent=2, sort_keys=True))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("23 tampered history entry -> final acceptance fails, the entry / "
          "snapshot disagreement named (n_blocks and condition set)",
          rc_ == 1 and rec is not None
          and any("final run-completeness check failed" in r
                  for r in rec["reasons"])
          and any("n_blocks" in r and "config_history[0]" in r
                  for r in rec["reasons"])
          and any("the snapshot selects" in r for r in rec["reasons"]),
          str(rec["reasons"])[:260])


def test_latent_tamper(root):
    """R7d #7: the four auditor counterexamples — a record whose shape is
    only the batch dim, a disagreeing dtype string, a cond_id that does not
    exist, and another set of well-formed hashes — each stop the run, as
    does a capture record that is not the launch's first sampled unit."""
    def prog_edit(out_root, worker, edit):
        prog = Path(out_root, "logs", f"progress_w{worker}.jsonl")
        kept = [json.loads(s) for s in prog.read_text().splitlines()
                if s.strip()]
        for r in kept:
            if r.get("event") == "latent_capture":
                edit(r)
        prog.write_text("".join(json.dumps(r) + "\n" for r in kept))

    cfg, _cp, out_root, stamp, snap, units = make_run(root, "latshape")
    prog_edit(out_root, 1, lambda r: r.__setitem__("latent_shape",
                                                   [r["latent_shape"][0]]))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("24 latent record with shape=[4] (batch dim only) -> stop, the "
          "full-shape rule named",
          rc_ == 1 and rec is not None
          and any("is not the full shape" in r for r in rec["reasons"]),
          str(rec["reasons"])[:200])

    cfg, _cp, out_root, stamp, snap, units = make_run(root, "latdtype")
    prog_edit(out_root, 1, lambda r: r.__setitem__("latent_dtype", "float32"))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("24 latent record with a dtype the other records disagree with -> "
          "stop, the disagreement named",
          rc_ == 1 and rec is not None
          and any("disagree on the latent dtype" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])

    cfg, _cp, out_root, stamp, snap, units = make_run(root, "latcond")
    prog_edit(out_root, 1, lambda r: r.__setitem__("cond_id", "ghost"))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("24 latent record naming a condition that does not exist -> stop",
          rc_ == 1 and rec is not None
          and any("unknown cond_id" in r for r in rec["reasons"]),
          str(rec["reasons"])[:200])

    cfg, _cp, out_root, stamp, snap, units = make_run(root, "lathash")
    prog_edit(out_root, 1, lambda r: r["latent_per_sample_sha256"].reverse())
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("24 well-formed per-sample hashes that belong to other samples -> "
          "stop, the cross-worker hash rule named",
          rc_ == 1 and rec is not None
          and any("same seeds produced different latent hashes" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])

    # the capture record must be the launch's FIRST sampled unit: move it
    # after the later done lines of the same worker
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "latorder")
    prog = Path(out_root, "logs", "progress_w1.jsonl")
    kept = [json.loads(s) for s in prog.read_text().splitlines() if s.strip()]
    cap = next(r for r in kept if r.get("event") == "latent_capture")
    kept = [r for r in kept if r is not cap] + [cap]
    prog.write_text("".join(json.dumps(r) + "\n" for r in kept))
    rc_, out = run_quiet(cfg, max_cycles=1)
    rec = stop_record(out_root)
    check("24 latent_capture record that is not the first unit of its "
          "(launch, worker) -> stop, the order rule named",
          rc_ == 1 and rec is not None
          and any("first" in r and "latent_capture" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])


def test_zero_plusminus_zero(root):
    """R7d #12: a zero/base pair differing only in +0.0 vs -0.0 —
    numerically equal (np.array_equal says yes), byte-level different — is
    rejected by the byte comparison."""
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "zeropm")
    zp = rc.unit_path(out_root, "zero", 4, 0)
    bp = rc.unit_path(out_root, "base", 4, 0)
    zd = rc.read_unit(zp)
    bd = rc.read_unit(bp)
    f = bd["fields"]
    f[0, 0, 0] = np.float32(0.0)          # +0.0 on the base side
    bd["fields"] = f
    g = f.copy()
    g[0, 0, 0] = np.float32(-0.0)         # -0.0 on the zero side
    zd["fields"] = g
    os.remove(bp)
    rc.write_unit(bp, bd, 0)
    os.remove(zp)
    rc.write_unit(zp, zd, 0)
    zf = rc.read_unit(zp)["fields"]
    bf = rc.read_unit(bp)["fields"]
    check("25 fixture: +0.0 / -0.0 pair is numerically equal (what "
          "np.array_equal would have accepted) but not bitwise equal",
          np.array_equal(zf, bf) and not rck.bitwise_equal(zf, bf),
          f"array_equal={np.array_equal(zf, bf)}")
    rc_, out = run_quiet(cfg, max_cycles=2)
    rec = stop_record(out_root)
    check("25 the watchdog's byte-level comparison stops the run on the "
          "±0 byte difference and names the pair",
          rc_ == 1 and rec is not None
          and any("zero/m04/b000" in r and "not bitwise identical" in r
                  for r in rec["reasons"]), str(rec["reasons"])[:200])


def test_launch_flag(root):
    """--launch selects the record to bind to; an unknown stamp refuses to
    watch (exit 1) without touching anything."""
    cfg, cfg_path, out_root, stamp, snap, units = make_run(root, "launchflag")
    rc_, out = run_quiet(cfg, launch=stamp, max_cycles=1)
    check("26 --launch <stamp> watches that launch (complete run -> exit 0)",
          rc_ == 0 and done_record(out_root) is not None
          and done_record(out_root)["launch"] == stamp, out[-120:])
    # R7e #3: an unknown stamp no longer merely refuses — the watchdog runs
    # the degraded command-line stop-loss (no process carries that stamp's
    # markers, so nothing is signalled; this sandbox cannot even enumerate
    # the table, which the record names)
    rc_, out = run_quiet(cfg, launch="19990101T000000Z", max_cycles=1)
    rec = stop_record(out_root)
    check("26 --launch with an unknown stamp -> clear error, exit 1 and a "
          "degraded stop record naming the missing record (nothing "
          "signalled)",
          rc_ == 1 and rec is not None
          and any("not found" in r for r in rec["reasons"])
          and rec["pids_sigtermed"] == []
          and rec["expected_workers_all_exited"] is False
          and rec["identified_workers_all_exited"] is False
          and rec["identification"] == "command line (no usable launch "
          "record)",
          str(rec.get("reasons"))[:160] if rec else "no stop record")


# ------------------------------------------- R7e rework regressions (28 and on)
def marked_worker(out_root, stamp):
    """A real subprocess whose argv carries the R7e #3 command-line markers:
    run_worker.py, this launch's snapshot as --config, and --launch-utc
    <stamp> (everything spawn_workers puts in the argv)."""
    snap = os.path.abspath(os.path.join(out_root, "configs",
                                        f"config_{stamp}.json"))
    argv = [sys.executable, "-c", "import time; time.sleep(120)",
            "run_worker.py", "--config", snap, "--launch-utc", stamp]
    proc = subprocess.Popen(argv)
    time.sleep(0.3)          # land in the process table
    return proc


def unmarked_worker():
    """A real subprocess WITHOUT any marker: it must never be signalled."""
    proc = subprocess.Popen(["/bin/sleep", "120"])
    time.sleep(0.3)
    return proc


def stub_process_table(procs):
    """Point watch_run's process-table reads at the REAL argv of the given
    live subprocesses (this sandbox forbids ps and macOS has no /proc — see
    the module docstring; the argv, the liveness and every signal stay
    real)."""
    cmds = {p.pid: " ".join(p.args) for p in procs if p.poll() is None}
    saved = (watch.enumerate_cmdlines, watch.pid_cmdline)
    watch.enumerate_cmdlines = lambda: dict(cmds)
    watch.pid_cmdline = lambda pid: cmds.get(pid)

    def restore():
        watch.enumerate_cmdlines, watch.pid_cmdline = saved
    return restore


def sweep(procs):
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait()


def _r7e(fn, root):
    """Run one R7e regression so that a piece the not-yet-applied fix has
    not added yet surfaces as a FAIL line instead of killing the suite."""
    try:
        fn(root)
    except Exception as e:
        check(f"28 {fn.__name__} (driver)", False,
              f"{type(e).__name__}: {e}")


def test_r7e_degraded_stop(root):
    """R7e #3: when the watchdog starts and the launch record is unusable
    (missing / unreadable / a JSON array / a worker short), it does NOT just
    exit — it identifies this launch's workers by command line, stops them
    with pre-signal re-verification and writes a stop record; a process
    without the markers is never signalled."""
    def scene(name, break_record, n_workers, expect):
        cfg, _cp, out_root, stamp, snap, units = make_run(
            root, name, run_workers=False, n_workers=n_workers)
        break_record(out_root, stamp)
        procs = [marked_worker(out_root, stamp) for _ in range(n_workers)]
        plain = unmarked_worker()
        restore = stub_process_table(procs + [plain])
        try:
            rc_, out = run_quiet(cfg, launch=stamp, max_cycles=2)
            rec = stop_record(out_root)
            plain_alive = plain.poll() is None
            marked_dead = all(p.poll() is not None for p in procs)
        finally:
            restore()
            sweep(procs + [plain])
        check(f"28 {name}: degraded stop-loss -> exit 1, a watchdog_stop "
              "record bound to the stamp, identification via command line",
              rc_ == 1 and rec is not None
              and rec["kind"] == "watchdog_stop"
              and rec["launch"] == stamp
              and rec["identification"] == "command line (no usable launch "
              "record)",
              str(rec.get("identification")) if rec else "no stop record")
        check(f"28 {name}: the record's specific problem is a reason "
              f"({expect!r})",
              rec is not None
              and any(expect in r for r in rec["reasons"]),
              str(rec.get("reasons"))[:200] if rec else "")
        check(f"28 {name}: exactly the marked processes were signalled and "
              "confirmed exited; the unmarked one never signalled and "
              "untouched",
              rec is not None
              and sorted(rec["pids_sigtermed"])
              == sorted(p.pid for p in procs)
              and rec["signalled_pids_all_exited"] is True
              and rec["expected_workers_all_exited"] is False
              and rec["identified_workers_all_exited"] is True
              and marked_dead and plain_alive,
              f"plain_alive={plain_alive}")

    def remove_record(out_root, stamp):
        os.remove(rck.launch_record_path(out_root, stamp))

    def garbage_record(out_root, stamp):
        Path(rck.launch_record_path(out_root, stamp)).write_text("{not json\n")

    def array_record(out_root, stamp):
        Path(rck.launch_record_path(out_root, stamp)).write_text("[1, 2, 3]\n")

    def short_record(out_root, stamp):
        p = rck.launch_record_path(out_root, stamp)
        doc = json.loads(Path(p).read_text())
        del doc["workers"][3]
        Path(p).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")

    scene("degmissing", remove_record, 2, "not found")
    scene("deggarbage", garbage_record, 2, "not readable JSON")
    scene("degarray", array_record, 2, "not a JSON object")
    scene("degshort", short_record, 4, "expected-worker k set")

    def assignment_k_list(out_root, stamp):
        p = Path(rck.launch_record_path(out_root, stamp))
        doc = json.loads(p.read_text())
        doc["assignment"][0]["k"] = []
        p.write_text(json.dumps(doc) + "\n")

    def workers_integer(out_root, stamp):
        p = Path(rck.launch_record_path(out_root, stamp))
        doc = json.loads(p.read_text())
        doc["workers"] = 123
        p.write_text(json.dumps(doc) + "\n")

    scene("r7f_assignment_k_list", assignment_k_list, 2,
          "assignment[0]")
    scene("r7f_workers_integer", workers_integer, 2,
          "workers must be a nonempty list")

    # no --launch and no record at all: every run_worker.py whose --config
    # lies under <out_root>/configs/ is this run's (only one launch of an
    # out_root can run at a time); launch is null in the record
    cfg, _cp, out_root, stamp, snap, units = make_run(root, "degnolaunch",
                                                      run_workers=False)
    for q in Path(out_root, "logs").glob("launch_*.json"):
        q.unlink()
    procs = [marked_worker(out_root, stamp) for _ in range(2)]
    plain = unmarked_worker()
    restore = stub_process_table(procs + [plain])
    try:
        rc_, out = run_quiet(cfg, max_cycles=2)          # no --launch
        rec = stop_record(out_root)
        plain_alive = plain.poll() is None
        marked_dead = all(p.poll() is not None for p in procs)
    finally:
        restore()
        sweep(procs + [plain])
    check("28 no --launch and no record in the run: the run_worker.py "
          "processes with a --config under <out_root>/configs/ are "
          "identified and stopped; launch is null; the unmarked one "
          "untouched",
          rc_ == 1 and rec is not None and rec["launch"] is None
          and sorted(rec["pids_sigtermed"]) == sorted(p.pid for p in procs)
          and marked_dead and plain_alive,
          str(rec.get("pids_sigtermed")) if rec else "no stop record")


def test_r7f_startup_and_argv(root):
    """R7f: exact argv matching, conservative degraded claims, and a guard
    that can perform command-line cleanup without a watchdog or usable
    record."""
    out_root = os.path.abspath(os.path.join(root, "argv target"))
    stamp = "20260919T120000Z"
    snap = os.path.join(out_root, "configs", f"config_{stamp}.json")
    true_argv = [sys.executable, "/code/run_worker.py", "--config", snap,
                 "--worker", "0", "--launch-utc", stamp]
    wrong_stamp = list(true_argv)
    wrong_stamp[-1] = "20990101T000000Z"
    backup = list(true_argv)
    backup[backup.index("--config") + 1] = snap + ".backup"
    archive = list(true_argv)
    archive[archive.index("--config") + 1] = "/archive" + snap
    other = list(true_argv)
    other_stamp = "20990101T000000Z"
    other[other.index("--config") + 1] = os.path.join(
        out_root, "configs", f"config_{other_stamp}.json")
    other[other.index("--launch-utc") + 1] = other_stamp
    for name, argv, expected in (
            ("correct config + wrong launch stamp", wrong_stamp, False),
            ("config path with .backup suffix", backup, False),
            ("/archive prefix before target path", archive, False),
            ("another run's worker", other, False),
            ("this launch's real worker", true_argv, True)):
        check(f"R7f argv: {name} -> {expected}",
              watch._cmdline_names_worker(argv, out_root, stamp) is expected)
    for name, extra in (
            ("duplicate config", ["--config", "/another/config.json"]),
            ("duplicate launch", ["--launch-utc", "20990101T000000Z"]),
            ("both identity options duplicated",
             ["--config", "/another/config.json",
              "--launch-utc", "20990101T000000Z"]),
            ("equals config override", ["--config=/another/config.json"]),
            ("equals launch override",
             ["--launch-utc=20990101T000000Z"]),
            ("abbreviated config override", ["--conf", "/another/config.json"]),
            ("abbreviated launch override", ["--launch", "20990101T000000Z"]),
            ("mixed abbreviated/equals overrides",
             ["--conf=/another/config.json", "--launch",
              "20990101T000000Z"])):
        check(f"R7h argv: {name} is ambiguous and rejected by both signal "
              "paths",
              watch._cmdline_names_worker(
                  true_argv + extra, out_root, stamp) is False
              and lrs.cmdline_names_worker(
                  true_argv + extra, out_root, stamp) is False)
    actual = argparse.ArgumentParser(add_help=False)
    actual.add_argument("--config", required=True)
    actual.add_argument("--worker")
    actual.add_argument("--n-workers")
    actual.add_argument("--dry-run", action="store_true")
    actual.add_argument("--write-geometry")
    actual.add_argument("--launch-utc")
    actual.add_argument("--verify-latents", action="store_true")
    actual.add_argument("--save-npz")
    effective = []
    for extra in (["--config=/another/config.json"],
                  ["--launch-utc=20990101T000000Z"],
                  ["--conf", "/another/config.json"],
                  ["--launch", "20990101T000000Z"],
                  ["--conf=/another/config.json", "--launch",
                   "20990101T000000Z"]):
        parsed = actual.parse_args(true_argv[2:] + extra)
        effective.append((parsed.config, parsed.launch_utc))
    check("R7h argv: Python argparse actually applies all equals, unique-prefix, "
          "and mixed overrides used by the negative identity cases",
          all(config != snap or launch != stamp
              for config, launch in effective), repr(effective))
    launcher_argv = [sys.executable, str(HERE.parent / "run_worker.py"),
                     "--config", snap, "--worker", "0", "--n-workers",
                     "4", "--launch-utc", stamp]
    check("R7h argv: launcher's standard worker argv matches both signal paths",
          watch._cmdline_names_worker(launcher_argv, out_root, stamp)
          and lrs.cmdline_names_worker(launcher_argv, out_root, stamp))

    def guard_scene(name, break_record, missing_config=False):
        cfg, _cp, out, launch, snapshot, _units = make_run(
            root, name, run_workers=False, n_workers=2)
        break_record(out, launch)
        procs = [marked_worker(out, launch) for _ in range(2)]
        plain = unmarked_worker()
        restore = stub_process_table(procs + [plain])
        try:
            if missing_config:
                rc_, text = None, ""
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_ = watch.main(["--guard", "--config", snapshot,
                                      "--launch", launch, "--stale", "0"])
                text = buf.getvalue()
            else:
                rc_, text = run_guard_quiet(
                    cfg, launch=launch, stale=0, interval=0.01)
            rec = guard_stop_record(out)
            marked_dead = all(p.poll() is not None for p in procs)
            plain_alive = plain.poll() is None
        finally:
            restore()
            sweep(procs + [plain])
        check(f"R7f guard independent degraded cleanup: {name}",
              rc_ == 1 and rec is not None
              and sorted(rec["pids_sigtermed"])
              == sorted(p.pid for p in procs)
              and marked_dead and plain_alive
              and rec["expected_workers_all_exited"] is False
              and rec["identified_workers_all_exited"] is True,
              str(rec)[:260] if rec else text[-260:])

    def no_record(out, launch):
        Path(rck.launch_record_path(out, launch)).unlink()

    def bad_assignment(out, launch):
        p = Path(rck.launch_record_path(out, launch))
        doc = json.loads(p.read_text())
        doc["assignment"][0]["k"] = []
        p.write_text(json.dumps(doc) + "\n")

    def bad_workers(out, launch):
        p = Path(rck.launch_record_path(out, launch))
        doc = json.loads(p.read_text())
        doc["workers"] = 123
        p.write_text(json.dumps(doc) + "\n")

    def missing_snapshot(out, launch):
        Path(out, "configs", f"config_{launch}.json").unlink()

    guard_scene("r7f_guard_no_record", no_record)
    guard_scene("r7f_guard_bad_assignment", bad_assignment)
    guard_scene("r7f_guard_bad_workers", bad_workers)
    guard_scene("r7f_guard_missing_snapshot", missing_snapshot,
                missing_config=True)

    # Watchdog config-read failure uses the path itself to recover out_root
    # and stamp, then performs the same stop-loss before returning nonzero.
    cfg, _cp, out, launch, snapshot, _units = make_run(
        root, "r7f_watch_missing_snapshot", run_workers=False, n_workers=2)
    Path(snapshot).unlink()
    procs = [marked_worker(out, launch) for _ in range(2)]
    plain = unmarked_worker()
    restore = stub_process_table(procs + [plain])
    saved_check = rc.check_out_root
    rc.check_out_root = lambda p, prefix=None: os.path.realpath(os.fspath(p))
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = watch.main(["--config", snapshot, "--launch", launch])
        rec = stop_record(out)
        marked_dead = all(p.poll() is not None for p in procs)
        plain_alive = plain.poll() is None
    finally:
        rc.check_out_root = saved_check
        restore()
        sweep(procs + [plain])
    check("R7f watchdog missing --config snapshot still performs degraded "
          "cleanup and writes conservative exit fields",
          rc_ == 1 and rec is not None and marked_dead and plain_alive
          and rec["expected_workers_all_exited"] is False
          and rec["identified_workers_all_exited"] is True,
          str(rec)[:260] if rec else buf.getvalue()[-260:])


def _two_launch_scene(root, name):
    """The test_two_phase_append shape stopped before phase 2 runs: phase 1
    complete, a registered second launch, its workers alive with start-only
    logs.  Returns (cfg2, out_root, stamp1, stamp2, snap2)."""
    cfg, _cp, out_root, stamp1, snap1, units = make_run(root, name + "p1")
    rc_, out = run_quiet(cfg, max_cycles=1)
    assert rc_ == 0
    adir = Path(root) / (name + "p1")
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["n_blocks"] = 3
    cfg2_path = adir / "cfg_p2.json"
    cfg2_path.write_text(json.dumps(cfg2, indent=2) + "\n")
    cfg2 = rc.load_config(str(cfg2_path))
    time.sleep(1.1)                       # a distinct launch stamp
    stamp2 = rc.utc_stamp()
    snap2, sha2 = lw.write_config_snapshot(out_root, str(cfg2_path), stamp2)
    err = rc.update_time_table(out_root, cfg2)
    assert err is None, err
    conds = rc.load_conditions(cfg2)
    with open(lw.manifest_path(out_root)) as f:
        identity_sha = json.load(f)["identity_sha256"]
    err = lw.commit_manifest(out_root, cfg2, sha2, conds, identity_sha,
                             rc.utc_now(), os.path.basename(snap2))
    assert err is None, err
    dead = [subprocess.Popen(["/bin/sleep", "0.05"]) for _ in range(3)]
    for p in dead:
        p.wait()
    rck.write_launch_record(out_root, stamp2, rck.make_launch_record(
        out_root, stamp2, os.path.basename(snap2), sha2, cfg2, conds,
        [(w, w, dead[w].pid, None) for w in range(3)], 2))
    return cfg2, out_root, stamp1, str(snap2)


def test_r7e_run_files_during_run(root):
    """R7e #4: each required file that disappears becomes a named problem
    within two cycles — the snapshot and time table are checked every cycle
    (deleted here MID-run, after cycle 1; a deletion before the watchdog
    binds is additionally caught by the launch-record check at startup),
    the historical evidence through the two-cycle retry."""
    # (a) THIS launch's snapshot vanishes after cycle 1 -> cycle 2 stops,
    # the snapshot (and the uncomputable assignment) named
    cfg2, out_root, stamp1, snap2 = _two_launch_scene(root, "r7esnap")
    procs, restore = live_workers(out_root, snap2,
                                  rck.latest_launch_stamp(out_root))
    held = snap2 + ".held"
    step = {"n": 0}

    def take_snapshot(sec):
        step["n"] += 1
        if step["n"] == 1:
            os.replace(snap2, held)
    try:
        rc_, out = run_quiet(cfg2, interval=0.01, max_cycles=3,
                             sleep_fn=take_snapshot)
    finally:
        if os.path.exists(held):
            os.replace(held, snap2)
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)[-2:]
    check("29 current snapshot deleted mid-run -> cycle 1 clean, cycle 2 "
          "stops naming the snapshot and the uncomputable assignment",
          rc_ == 1 and rec is not None and len(lines) == 2
          and lines[0]["problems"] == 0
          and any("snapshot" in r and "missing" in r for r in rec["reasons"])
          and any("assignment" in r for r in rec["reasons"]),
          str(rec.get("reasons"))[:220] if rec else "no stop record")

    # (b) time_table.json vanishes after cycle 1 -> cycle 2 stops, named
    cfg2, out_root, stamp1, snap2 = _two_launch_scene(root, "r7ett")
    ttp = Path(out_root) / "time_table.json"
    tt_bytes = ttp.read_bytes()
    procs, restore = live_workers(out_root, snap2,
                                  rck.latest_launch_stamp(out_root))
    step = {"n": 0}

    def take_table(sec):
        step["n"] += 1
        if step["n"] == 1:
            ttp.unlink()
    try:
        rc_, out = run_quiet(cfg2, interval=0.01, max_cycles=3,
                             sleep_fn=take_table)
    finally:
        if not ttp.exists():
            ttp.write_bytes(tt_bytes)
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)[-2:]
    check("29 time_table.json deleted mid-run -> cycle 1 clean, cycle 2 "
          "stops naming it (R7e: the cycle never read the table)",
          rc_ == 1 and rec is not None and len(lines) == 2
          and lines[0]["problems"] == 0
          and any("time_table.json" in r for r in rec["reasons"]),
          str(rec.get("reasons"))[:200] if rec else "no stop record")

    # (c) a HISTORICAL launch's env log vanishes -> gap, stop from cycle 2
    cfg2, out_root, stamp1, snap2 = _two_launch_scene(root, "r7eenv")
    stamp2 = rck.latest_launch_stamp(out_root)
    envp = Path(out_root, "logs", f"env_{stamp1}_w1.json")
    keep = envp.read_bytes()
    envp.unlink()
    procs, restore = live_workers(out_root, snap2, stamp2)
    try:
        rc_, out = run_quiet(cfg2, interval=0.01, max_cycles=3)
    finally:
        envp.write_bytes(keep)
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)[-2:]
    check("29 the HISTORICAL launch's env log deleted -> cycle 1 records "
          "the pending gap, cycle 2 stops naming the (launch, worker)",
          rc_ == 1 and rec is not None and len(lines) == 2
          and lines[0]["problems"] == 0
          and lines[0]["pending_evidence_gaps"] >= 1
          and any(f"env log missing for launch {stamp1} worker 1" in r
                  for r in rec["reasons"]),
          str(rec.get("reasons"))[:220] if rec else "no stop record")

    # (d) a HISTORICAL progress log vanishes -> its validated units lose
    # their attribution -> gap, stop from cycle 2
    cfg2, out_root, stamp1, snap2 = _two_launch_scene(root, "r7eprog")
    stamp2 = rck.latest_launch_stamp(out_root)
    prog = Path(out_root, "logs", "progress_w1.jsonl")
    keep = prog.read_bytes()
    prog.unlink()
    procs, restore = live_workers(out_root, snap2, stamp2)
    try:
        rc_, out = run_quiet(cfg2, interval=0.01, max_cycles=3)
    finally:
        prog.write_bytes(keep)
        release_workers(procs, restore)
    rec = stop_record(out_root)
    lines = watchdog_lines(out_root)[-2:]
    check("29 the HISTORICAL progress log deleted -> its already-validated "
          "units are named as having lost their progress-log attribution "
          "(stop from cycle 2)",
          rc_ == 1 and rec is not None and len(lines) == 2
          and any("lost its progress-log attribution" in r
                  for r in rec["reasons"]),
          str(rec.get("reasons"))[:240] if rec else "no stop record")


def test_r7e_guard_heartbeat(root):
    """R7e #13: the guard validates every heartbeat field (a missing
    epoch / pid or a NaN epoch is a stop reason, not a forever-fresh
    heartbeat) and remembers HAVING SEEN the heartbeat — once seen, its
    disappearance stops the run even inside the startup grace."""
    def scene(name, hb, then=None, cycles=6):
        cfg, _cp, out_root, stamp, snap, units = make_run(root, name)
        strip_completion_lines(out_root, stamp)
        procs, restore = live_workers(out_root, snap, stamp)
        wd = subprocess.Popen(["/bin/sleep", "60"])   # a live watchdog pid
        hb = dict(hb, launch=stamp)
        Path(out_root, "logs",
             f"watchdog_heartbeat_{stamp}.json").write_text(
                 json.dumps(hb) + "\n")
        step = {"n": 0}

        def tick(sec):
            step["n"] += 1
            if then is not None:
                then(step, out_root, stamp)
        try:
            rc_, out = run_guard_quiet(cfg, launch=stamp, stale=600,
                                       interval=0.01, max_cycles=cycles,
                                       sleep_fn=tick)
            rec = guard_stop_record(out_root)
        finally:
            restore()
            release_workers(procs, restore)
            if wd.poll() is None:
                wd.kill()
                wd.wait()
        return rc_, out, rec

    rc_, out, rec = scene("hbnoepoch", {"utc": rc.utc_now(),
                                        "pid": os.getpid(), "cycle": 1})
    check("30 heartbeat without epoch -> stop-loss, the field named (R7e: "
          "the guard printed 'heartbeat fresh' forever)",
          rc_ == 1 and rec is not None
          and any("epoch" in r and "missing or not a finite" in r
                  for r in rec["reasons"])
          and "guard: STOPPED the run" in out,
          str(rec.get("reasons"))[:200] if rec else "no guard_stop record")

    rc_, out, rec = scene("hbnopid", {"utc": rc.utc_now(),
                                      "epoch": time.time(), "cycle": 1})
    check("30 heartbeat without pid -> stop-loss, the field named",
          rc_ == 1 and rec is not None
          and any("pid" in r and "integer > 1" in r for r in rec["reasons"]),
          str(rec.get("reasons"))[:200] if rec else "no guard_stop record")

    rc_, out, rec = scene("hbnan", {"utc": rc.utc_now(),
                                    "epoch": float("nan"),
                                    "pid": os.getpid(), "cycle": 1})
    check("30 heartbeat with a NaN epoch -> stop-loss (R7e: NaN never went "
          "stale)",
          rc_ == 1 and rec is not None
          and any("epoch" in r and "not a finite" in r
                  for r in rec["reasons"]),
          str(rec.get("reasons"))[:200] if rec else "no guard_stop record")

    def delete_after_first(step, out_root, stamp):
        if step["n"] == 1:            # the heartbeat was seen in cycle 1
            os.remove(os.path.join(out_root, "logs",
                                   f"watchdog_heartbeat_{stamp}.json"))

    rc_, out, rec = scene("hbvanish", {"utc": rc.utc_now(),
                                       "epoch": time.time(),
                                       "pid": os.getpid(), "cycle": 1},
                          then=delete_after_first)
    check("30 heartbeat seen once then deleted (inside the startup grace) "
          "-> immediate stop-loss naming the disappearance (R7e: the guard "
          "went back to 'waiting for the first heartbeat')",
          rc_ == 1 and rec is not None
          and any("vanished" in r for r in rec["reasons"]),
          str(rec.get("reasons"))[:200] if rec else "no guard_stop record")


def test_r7g_pid_queries_and_path_binding(root):
    """R7g: one bad query is isolated and snapshot content cannot redirect."""
    cfg, _cp, out_root, stamp, snap, _units = make_run(
        root, "r7g_pid_isolation", run_workers=False, n_workers=3)
    doc, _problems = rck.read_launch_record(out_root, stamp)
    original = watch.verify_worker
    for exc in (PermissionError("denied"), ProcessLookupError("gone"),
                OSError("generic query failure")):
        calls = {doc["workers"][0]["pid"]: exc}

        def isolated(pid, snapshot, start_time):
            if pid in calls:
                raise calls[pid]
            return "match"

        watch.verify_worker = isolated
        try:
            states = watch.launch_worker_states(out_root, doc)
        finally:
            watch.verify_worker = original
        check(f"R7g {type(exc).__name__} for one pid is isolated",
              len(states) == 3 and states[0]["pid_state"] == "unknown"
              and states[1]["pid_state"] == "match"
              and states[2]["pid_state"] == "match", str(states)[:240])

    procs = [marked_worker(out_root, stamp) for _ in range(2)]
    restore_table = stub_process_table(procs)
    saved_states = watch.launch_worker_states
    watch.launch_worker_states = lambda *_a, **_k: (_ for _ in ()).throw(
        OSError("injected state-table failure"))
    try:
        result = watch.stop_from_launch_record(
            out_root, stamp, doc, ["state-table regression"], [])
        rec = stop_record(out_root)
        dead = all(p.poll() is not None for p in procs)
    finally:
        watch.launch_worker_states = saved_states
        restore_table()
        sweep(procs)
    check("R7g state-table failure enters degraded cleanup, never an empty "
          "stop table",
          result == 1 and rec is not None and dead
          and len(rec["workers"]) == 2
          and any("state construction failed" in reason
                  for reason in rec["reasons"]), str(rec)[:260])

    helper = Path(HERE.parent, "acc_launch_v4.sh").read_text()
    check("R7g helper imports the supervisor tri-state and strict argv rules",
          "from last_resort_supervisor import probe_pid" in helper
          and "cmdline_names_worker, pid_cmdline" in helper
          and "SIGKILL confirmation wait" in helper)

    cfg_bad, _cp, bad_root, bad_stamp, _snapshot, _units = make_run(
        root, "r7g_bad_pid_cleanup", run_workers=False, n_workers=2)
    record_path = Path(rck.launch_record_path(bad_root, bad_stamp))
    bad_doc = json.loads(record_path.read_text())
    bad_doc["workers"][0]["pid"] = 2147483648
    record_path.write_text(json.dumps(bad_doc) + "\n")
    procs = [marked_worker(bad_root, bad_stamp) for _ in range(2)]
    restore_table = stub_process_table(procs)
    try:
        result, _text = run_quiet(cfg_bad, launch=bad_stamp, max_cycles=1)
        rec = stop_record(bad_root)
        dead = all(p.poll() is not None for p in procs)
    finally:
        restore_table()
        sweep(procs)
    check("R7g one out-of-range record pid cannot prevent cleanup of other "
          "strictly identified workers",
          result == 1 and rec is not None and dead
          and len(rec["pids_sigtermed"]) == 2
          and any("pid_max" in reason for reason in rec["reasons"]),
          str(rec)[:260])

    def redirect_scene(name, guard):
        cfg, _cp, m_root, launch, snapshot, _units = make_run(
            root, name, run_workers=False, n_workers=2)
        g_root = os.path.abspath(os.path.join(root, name + "_other"))
        Path(g_root, "configs").mkdir(parents=True)
        damaged = json.loads(Path(snapshot).read_text())
        damaged["out_root"] = g_root
        Path(snapshot).write_text(json.dumps(damaged) + "\n")
        m_workers = [marked_worker(m_root, launch) for _ in range(2)]
        g_workers = [marked_worker(g_root, launch) for _ in range(2)]
        restore_table = stub_process_table(m_workers + g_workers)
        saved_check = rc.check_out_root
        rc.check_out_root = lambda p, prefix=None: os.path.realpath(p)
        try:
            argv = ["--config", snapshot, "--launch", launch]
            if guard:
                argv.insert(0, "--guard")
            result = watch.main(argv)
            rec = (guard_stop_record(m_root) if guard
                   else stop_record(m_root))
            m_dead = all(p.poll() is not None for p in m_workers)
            g_alive = all(p.poll() is None for p in g_workers)
        finally:
            rc.check_out_root = saved_check
            restore_table()
            sweep(m_workers + g_workers)
        check(f"R7g {'guard' if guard else 'watchdog'} path binding wins "
              "over mismatched config out_root",
              result == 1 and rec is not None and m_dead and g_alive
              and any("path-locked out_root" in reason
                      for reason in rec["reasons"]),
              str(rec)[:260] if rec else "no stop record")

    redirect_scene("r7g_redirect_watch", False)
    redirect_scene("r7g_redirect_guard", True)

    huge = {"epoch": 10 ** 400, "pid": os.getpid(), "cycle": 1}
    got = watch.heartbeat_problems(huge, stamp, "huge.json")
    check("R7g huge heartbeat epoch is rejected without OverflowError",
          any("epoch" in problem for problem in got), str(got))


def test_r7g_last_resort_supervisor(root):
    """R7g independent supervisor decisions and strict decoy handling."""
    stamp = "20260919T230801Z"

    def run_dir(name):
        out = os.path.abspath(os.path.join(root, name))
        Path(out, "logs").mkdir(parents=True)
        Path(out, "configs").mkdir(parents=True)
        return out

    def proc(argv):
        p = subprocess.Popen([sys.executable, "-c",
                              "import time; time.sleep(120)"] + argv)
        time.sleep(0.1)
        return p

    def table_for(processes):
        return {p.pid: list(p.args) for p in processes if p.poll() is None}

    # Worker, no monitor, stale from the launch stamp: cleanup and nonzero.
    out = run_dir("r7g_supervisor_cleanup")
    worker = proc(["run_worker.py", "--config",
                   lrs.canonical_snapshot(out, stamp), "--launch-utc", stamp])
    saved_enum = lrs.enumerate_cmdlines
    lrs.enumerate_cmdlines = lambda: table_for([worker])
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        stopped = worker.poll() is not None
        records = list(Path(out, "logs").glob("supervisor_stop_*.json"))
        cleanup_record = (json.loads(records[0].read_text())
                          if len(records) == 1 else {})
    finally:
        lrs.enumerate_cmdlines = saved_enum
        sweep([worker])
    check("R7g supervisor: worker without monitor is cleaned up and exit 1 "
          "means every identified worker confirmed exit",
          result == 1 and stopped and len(records) == 1
          and cleanup_record.get("manual_intervention_required") is False
          and cleanup_record.get("all_workers_confirmed_exited") is True
          and all(item.get("state") == "exited" for item in
                  cleanup_record.get("workers", {}).values()),
          f"result={result}, record={cleanup_record!r}")

    # A strict monitor keeps the worker untouched.
    out = run_dir("r7g_supervisor_monitor")
    worker = proc(["run_worker.py", "--config",
                   lrs.canonical_snapshot(out, stamp), "--launch-utc", stamp])
    monitor = proc(["watch_run.py", "--config",
                    lrs.canonical_snapshot(out, stamp), "--launch", stamp])
    lrs.enumerate_cmdlines = lambda: table_for([worker, monitor])
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        untouched = worker.poll() is None
    finally:
        lrs.enumerate_cmdlines = saved_enum
        sweep([worker, monitor])
    check("R7g supervisor: live monitor leaves worker untouched",
          result is None and untouched)

    # Every monitor CLI form accepted by watch_run.main protects workers.
    monitor_forms = (
        ["--config", lrs.canonical_snapshot(out, stamp)],
        [f"--config={lrs.canonical_snapshot(out, stamp)}"],
        ["--conf", lrs.canonical_snapshot(out, stamp)],
        ["--config", lrs.canonical_snapshot(out, stamp), "--launch", stamp],
        [f"--config={lrs.canonical_snapshot(out, stamp)}",
         f"--launch={stamp}", "--guard"],
    )
    for index, monitor_args in enumerate(monitor_forms):
        form_out = run_dir(f"r7h_supervisor_monitor_form_{index}")
        form_snap = lrs.canonical_snapshot(form_out, stamp)
        monitor_args = [arg.replace(lrs.canonical_snapshot(out, stamp),
                                    form_snap) for arg in monitor_args]
        worker = proc(["run_worker.py", "--config", form_snap,
                       "--launch-utc", stamp])
        monitor = proc(["watch_run.py"] + monitor_args)
        lrs.enumerate_cmdlines = lambda w=worker, m=monitor: table_for([w, m])
        try:
            result = lrs.run(form_out, stamp, grace=0, max_cycles=1)
            untouched = worker.poll() is None
        finally:
            lrs.enumerate_cmdlines = saved_enum
            sweep([worker, monitor])
        check(f"R7h supervisor: supported monitor CLI form {index + 1} "
              "prevents cleanup", result is None and untouched,
              repr(monitor_args))

    out = run_dir("r7g_supervisor_empty")
    lrs.enumerate_cmdlines = lambda: {}
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
    finally:
        lrs.enumerate_cmdlines = saved_enum
    check("R7g supervisor: no worker exits normally", result == 0)

    # All three duplicate identity forms are decoys, not cleanup targets.
    out = run_dir("r7g_supervisor_decoys")
    snap = lrs.canonical_snapshot(out, stamp)
    extras = (["--config", "/other/config.json"],
              ["--launch-utc", "20990101T000000Z"],
              ["--config", "/other/config.json", "--launch-utc",
               "20990101T000000Z"],
              ["--config=/other/config.json"],
              ["--launch-utc=20990101T000000Z"],
              ["--conf", "/other/config.json"],
              ["--launch", "20990101T000000Z"],
              ["--conf=/other/config.json", "--launch",
               "20990101T000000Z"])
    decoys = [proc(["run_worker.py", "--config", snap, "--launch-utc",
                    stamp] + list(extra)) for extra in extras]
    lrs.enumerate_cmdlines = lambda: table_for(decoys)
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        alive = all(p.poll() is None for p in decoys)
    finally:
        lrs.enumerate_cmdlines = saved_enum
        sweep(decoys)
    check("R7h supervisor: space, equals, abbreviation, and mixed duplicate "
          "identity decoys are untouched",
          result == 0 and alive)

    # A failed terminal record is evidence, not permission to skip a scan.
    out = run_dir("r7h_supervisor_failed_terminal")
    snap = lrs.canonical_snapshot(out, stamp)
    worker = proc(["run_worker.py", "--config", snap,
                   "--launch-utc", stamp])
    Path(out, "logs", "watchdog_stop_oldname.json").write_text(json.dumps({
        "launch": stamp, "expected_workers_all_exited": False}) + "\n")
    calls = []
    lrs.enumerate_cmdlines = lambda: (calls.append(True)
                                      or table_for([worker]))
    try:
        result = lrs.run(out, stamp, grace=999999, max_cycles=1)
        stopped = worker.poll() is not None
        records = list(Path(out, "logs").glob("supervisor_stop_*.json"))
        cleanup_record = (json.loads(records[0].read_text())
                          if len(records) == 1 else {})
    finally:
        lrs.enumerate_cmdlines = saved_enum
        sweep([worker])
    check("R7h supervisor: failed terminal record still scans and cleans a "
          "strictly identified live worker; confirmed cleanup returns 1",
          result == 1 and len(calls) >= 1 and stopped
          and cleanup_record.get("manual_intervention_required") is False
          and cleanup_record.get("all_workers_confirmed_exited") is True
          and all(item.get("state") == "exited" for item in
                  cleanup_record.get("workers", {}).values()),
          f"result={result}, queries={len(calls)}, stopped={stopped}, "
          f"record={cleanup_record!r}")

    out = run_dir("r7h_supervisor_unconfirmed_terminal")
    Path(out, "logs", "watchdog_stop_misleading_name.json").write_text(
        json.dumps({"launch": stamp,
                    "expected_workers_all_exited": False}) + "\n")
    lrs.enumerate_cmdlines = lambda: {}
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        records = list(Path(out, "logs").glob("supervisor_stop_*.json"))
        record = json.loads(records[-1].read_text()) if records else {}
    finally:
        lrs.enumerate_cmdlines = saved_enum
    check("R7h supervisor: an unconfirmed terminal record with no identifiable "
          "worker requires manual takeover instead of silent success",
          result == 2 and record.get("manual_intervention_required") is True,
          repr(record))

    # A done filename is never proof: its content must positively establish
    # both run completion and exit of every expected worker.
    done_cases = (
        ("missing_fields", {"launch": stamp}, 2, True),
        ("explicit_false", {"launch": stamp, "run_complete": False,
                            "expected_workers_all_exited": False}, 2, True),
        ("normal", {"launch": stamp, "run_complete": True,
                    "expected_workers_all_exited": True}, 0, False),
    )
    for name, document, expected_result, expected_manual in done_cases:
        out = run_dir(f"r7i_supervisor_done_{name}")
        Path(out, "logs", f"watchdog_done_{name}.json").write_text(
            json.dumps(document) + "\n")
        lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
        try:
            result = lrs.run(out, stamp, grace=0, max_cycles=1)
            records = list(Path(out, "logs").glob("supervisor_stop_*.json"))
            record = json.loads(records[-1].read_text()) if records else {}
        finally:
            lrs.enumerate_cmdlines = saved_enum
        check(f"R7i supervisor: {name} watchdog done content has the expected "
              "stand-down decision",
              result == expected_result
              and (record.get("manual_intervention_required") is True)
              == expected_manual,
              f"result={result}, record={record!r}")

    # G3r22: a terminal-record filename whose content cannot be interpreted
    # as an object has unknown launch ownership.  It is therefore an
    # out-root-wide unresolved state, including when a valid record for this
    # launch is also present.
    unreadable_cases = (
        ("C1 truncated", "watchdog_done_truncated.json", b'{"launch":',
         False, "JSONDecodeError"),
        ("C2 array", "watchdog_done_array.json", b"[]\n",
         False, "not a JSON object (list)"),
        ("C3 empty", "watchdog_done_empty.json", b"",
         False, "JSONDecodeError"),
        ("C4 bad plus good", "watchdog_done_truncated.json",
         b'{"launch":', True, "JSONDecodeError"),
    )
    for name, filename, content, add_good, expected_reason in unreadable_cases:
        out = run_dir("g3r22_" + name.lower().replace(" ", "_"))
        bad_path = Path(out, "logs", filename)
        bad_path.write_bytes(content)
        if add_good:
            Path(out, "logs", "watchdog_done_good.json").write_text(
                json.dumps({"launch": stamp, "run_complete": True,
                            "expected_workers_all_exited": True}) + "\n")
        lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                result = lrs.run(out, stamp, grace=0, max_cycles=1)
            generated = list(Path(out, "logs").glob(
                "supervisor_stop_*.json"))
            record = (json.loads(generated[-1].read_text())
                      if generated else {})
        finally:
            lrs.enumerate_cmdlines = saved_enum
        unreadable = record.get("unreadable_records", [])
        check(f"G3r22 supervisor: {name} is named and requires manual "
              "takeover",
              result == 2
              and record.get("manual_intervention_required") is True
              and record.get("all_workers_confirmed_exited") is False
              and any(item.get("path") == str(bad_path)
                      and expected_reason in item.get("reason", "")
                      for item in unreadable)
              and str(bad_path) in captured.getvalue()
              and expected_reason in captured.getvalue(),
              f"result={result}, stdout={captured.getvalue()!r}, "
              f"record={record!r}")

    out = run_dir("g3r22_c5_good_only")
    Path(out, "logs", "watchdog_done_good.json").write_text(json.dumps({
        "launch": stamp, "run_complete": True,
        "expected_workers_all_exited": True}) + "\n")
    lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        generated = list(Path(out, "logs").glob("supervisor_stop_*.json"))
    finally:
        lrs.enumerate_cmdlines = saved_enum
    check("G3r22 supervisor: C5 one valid done record still stands down",
          result == 0 and not generated,
          f"result={result}, generated={generated!r}")

    # Each terminal kind has its own positive fields, and an explicit
    # negative/manual/unknown fact cannot be overridden by another true.
    contradictory_cases = (
        ("stop_conflicting_exit_fields", "watchdog_stop_conflict.json", {
            "launch": stamp, "expected_workers_all_exited": False,
            "all_workers_confirmed_exited": True},
         "expected_workers_all_exited is false"),
        ("supervisor_manual_conflict", "supervisor_stop_conflict.json", {
            "launch": stamp, "all_workers_confirmed_exited": True,
            "manual_intervention_required": True},
         "manual_intervention_required is true"),
        ("done_unknown_worker", "watchdog_done_unknown.json", {
            "launch": stamp, "run_complete": True,
            "expected_workers_all_exited": True,
            "workers": {"0": "unknown"}},
         "worker 0 state 'unknown' is not an explicit exit state"),
    )
    for name, filename, document, expected_reason in contradictory_cases:
        out = run_dir(f"r7j_supervisor_{name}")
        Path(out, "logs", filename).write_text(json.dumps(document) + "\n")
        lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
        try:
            result = lrs.run(out, stamp, grace=0, max_cycles=1)
            generated = [p for p in Path(out, "logs").glob(
                "supervisor_stop_*.json") if p.name != filename]
            record = (json.loads(generated[-1].read_text())
                      if generated else {})
        finally:
            lrs.enumerate_cmdlines = saved_enum
        check(f"R7j supervisor: {name} is rejected and names its record",
              result == 2
              and record.get("manual_intervention_required") is True
              and filename in record.get("reason", "")
              and expected_reason in record.get("reason", ""),
              f"result={result}, record={record!r}")

    # A valid record cannot erase a separate unresolved record for the same
    # launch.  Missing/false done confirmations are included alongside the
    # three R7j contradictions.
    cross_record_cases = contradictory_cases + (
        ("done_missing_fields", "watchdog_done_missing.json", {
            "launch": stamp}, "run_complete is not true"),
        ("done_false_fields", "watchdog_done_false.json", {
            "launch": stamp, "run_complete": False,
            "expected_workers_all_exited": False},
         "run_complete is not true"),
    )
    for name, filename, document, expected_reason in cross_record_cases:
        out = run_dir(f"g3r21_supervisor_cross_record_{name}")
        Path(out, "logs", filename).write_text(json.dumps(document) + "\n")
        Path(out, "logs", "watchdog_done_good.json").write_text(json.dumps({
            "launch": stamp, "run_complete": True,
            "expected_workers_all_exited": True}) + "\n")
        lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
        try:
            result = lrs.run(out, stamp, grace=0, max_cycles=1)
            generated = [p for p in Path(out, "logs").glob(
                "supervisor_stop_*.json") if p.name != filename]
            record = (json.loads(generated[-1].read_text())
                      if generated else {})
        finally:
            lrs.enumerate_cmdlines = saved_enum
        check(f"G3r21 supervisor: {name} remains unresolved beside a good "
              "done record",
              result == 2
              and record.get("manual_intervention_required") is True
              and record.get("all_workers_confirmed_exited") is False
              and filename in record.get("reason", "")
              and expected_reason in record.get("reason", ""),
              f"result={result}, record={record!r}")

    for state in ("match", "mismatch"):
        out = run_dir(f"g3r21_supervisor_worker_state_{state}")
        filename = f"watchdog_done_{state}.json"
        Path(out, "logs", filename).write_text(json.dumps({
            "launch": stamp, "run_complete": True,
            "expected_workers_all_exited": True,
            "workers": {"0": state}}) + "\n")
        lrs.enumerate_cmdlines = lambda: lrs.ProcessTable()
        try:
            result = lrs.run(out, stamp, grace=0, max_cycles=1)
            generated = [p for p in Path(out, "logs").glob(
                "supervisor_stop_*.json")]
            record = (json.loads(generated[-1].read_text())
                      if generated else {})
        finally:
            lrs.enumerate_cmdlines = saved_enum
        expected_reason = (f"worker 0 state '{state}' is not an explicit "
                           "exit state")
        check(f"G3r21 supervisor: worker state {state} is not an exit "
              "confirmation",
              result == 2
              and record.get("manual_intervention_required") is True
              and record.get("all_workers_confirmed_exited") is False
              and expected_reason in record.get("reason", ""),
              f"result={result}, record={record!r}")

    # Exercise both cleanup entries with each unconfirmed outcome.  The
    # process table is complete and the argv is a strict worker match; only
    # the cleanup confirmation itself is fault-injected.
    saved_probe = lrs.probe_pid
    real_kill = lrs.os.kill
    cleanup_failures = (
        ("terminal", "unknown"), ("terminal", "term_denied"),
        ("terminal", "query_failed"),
        ("grace", "unknown"), ("grace", "term_denied"),
        ("grace", "query_failed"),
    )
    for entry, failure in cleanup_failures:
        out = run_dir(f"r7j_cleanup_{entry}_{failure}")
        snap = lrs.canonical_snapshot(out, stamp)
        fake_pid = 4242
        argv = [sys.executable, "run_worker.py", "--config", snap,
                "--launch-utc", stamp]
        if entry == "terminal":
            Path(out, "logs", "watchdog_done_existing.json").write_text(
                json.dumps({"launch": stamp, "run_complete": True,
                            "expected_workers_all_exited": True}) + "\n")
        if failure == "query_failed":
            query_calls = []
            probe_calls = []

            def query_table(argv=argv):
                query_calls.append(True)
                errors = ([] if len(query_calls) == 1 else
                          ["pid 4242 cmdline confirmation failed"])
                return lrs.ProcessTable({fake_pid: argv},
                                        query_errors=errors)

            def probe_then_exit(pid):
                probe_calls.append(True)
                return "alive" if len(probe_calls) < 3 else "exited"

            lrs.enumerate_cmdlines = query_table
            lrs.probe_pid = probe_then_exit
        else:
            lrs.enumerate_cmdlines = lambda argv=argv: lrs.ProcessTable(
                {fake_pid: argv})
            lrs.probe_pid = ((lambda pid: "unknown")
                             if failure == "unknown"
                             else (lambda pid: "alive"))
        if failure == "term_denied":
            def deny_term(pid, sig):
                if sig == signal.SIGTERM:
                    raise PermissionError("TERM denied")
            lrs.os.kill = deny_term
        else:
            lrs.os.kill = real_kill
        try:
            result = lrs.run(out, stamp, grace=0, max_cycles=1)
            generated = list(Path(out, "logs").glob(
                "supervisor_stop_*.json"))
            record = (json.loads(generated[-1].read_text())
                      if generated else {})
        finally:
            lrs.enumerate_cmdlines = saved_enum
            lrs.probe_pid = saved_probe
            lrs.os.kill = real_kill
        expected_state = ("unknown" if failure == "unknown" else
                          "exited" if failure == "query_failed" else
                          "alive")
        check(f"R7j supervisor: {entry} cleanup with {failure} enters "
              "manual takeover and returns 2",
              result == 2
              and record.get("manual_intervention_required") is True
              and record.get("all_workers_confirmed_exited") is False
              and record.get("workers", {}).get(str(fake_pid), {}).get(
                  "state") == expected_state
              and record.get("cleanup_errors"),
              f"result={result}, record={record!r}")

    # Keep the real probe_pid implementation and fail only its os.kill(pid,
    # 0) system-call boundary.  The post-TERM scene has three unknown probes;
    # the post-KILL scene reaches SIGKILL and fails its confirmation probe.
    # In both, the final probe says exited, which must not clear the earlier
    # confirmation-query failure.
    for entry in ("terminal", "grace"):
        for phase in ("post_TERM", "post_KILL"):
            out = run_dir(f"g3r21_cleanup_{entry}_{phase}")
            snap = lrs.canonical_snapshot(out, stamp)
            worker = proc([])
            fake_pid = worker.pid
            argv = [sys.executable, "run_worker.py", "--config", snap,
                    "--launch-utc", stamp]
            if entry == "terminal":
                Path(out, "logs", "watchdog_done_existing.json").write_text(
                    json.dumps({"launch": stamp, "run_complete": True,
                                "expected_workers_all_exited": True}) + "\n")
            zero_calls = []
            sent_signals = []

            def injected_kill(pid, sig, target=fake_pid, phase=phase):
                if pid != target:
                    return real_kill(pid, sig)
                if sig != 0:
                    sent_signals.append(sig)
                    return None
                zero_calls.append(True)
                call = len(zero_calls)
                if phase == "post_TERM":
                    if call <= 3:
                        return None
                    if call <= 6:
                        raise PermissionError(
                            "injected confirmation denial after TERM")
                    raise ProcessLookupError("injected final exited")
                if call <= 5:
                    return None
                if call == 6:
                    raise PermissionError(
                        "injected confirmation denial after SIGKILL")
                raise ProcessLookupError("injected final exited")

            saved_term_wait = lrs.TERM_WAIT_S
            saved_kill_confirm = lrs.KILL_CONFIRM_S
            lrs.enumerate_cmdlines = lambda: lrs.ProcessTable(
                {fake_pid: argv})
            lrs.os.kill = injected_kill
            if phase == "post_KILL":
                lrs.TERM_WAIT_S = 0
            lrs.KILL_CONFIRM_S = 1
            try:
                result = lrs.run(out, stamp, grace=0, max_cycles=1)
                generated = list(Path(out, "logs").glob(
                    "supervisor_stop_*.json"))
                record = (json.loads(generated[-1].read_text())
                          if generated else {})
            finally:
                lrs.enumerate_cmdlines = saved_enum
                lrs.os.kill = real_kill
                lrs.TERM_WAIT_S = saved_term_wait
                lrs.KILL_CONFIRM_S = saved_kill_confirm
                sweep([worker])
            expected_phase = ("after SIGTERM" if phase == "post_TERM"
                              else "after SIGKILL")
            final_state = record.get("workers", {}).get(
                str(fake_pid), {}).get("state")
            check(f"G3r21 supervisor: {entry} cleanup preserves a "
                  f"{phase} query failure after final exited",
                  result == 2
                  and record.get("manual_intervention_required") is True
                  and record.get("all_workers_confirmed_exited") is False
                  and final_state == "exited"
                  and any(expected_phase in error for error in
                          record.get("cleanup_errors", []))
                  and signal.SIGTERM in sent_signals
                  and ((phase == "post_TERM"
                        and signal.SIGKILL not in sent_signals)
                       or (phase == "post_KILL"
                           and signal.SIGKILL in sent_signals)),
                  f"result={result}, probes={len(zero_calls)}, "
                  f"signals={sent_signals}, record={record!r}")

    # A local /proc read failure makes the whole negative conclusion unknown.
    out = run_dir("r7h_supervisor_partial_query")
    incomplete = lrs.ProcessTable(query_errors=[
        "pid 1234 cmdline query failed (PermissionError: denied)"])
    lrs.enumerate_cmdlines = lambda: incomplete
    try:
        result = lrs.run(out, stamp, grace=0, max_cycles=1)
        records = list(Path(out, "logs").glob("supervisor_stop_*.json"))
        record = json.loads(records[-1].read_text()) if records else {}
    finally:
        lrs.enumerate_cmdlines = saved_enum
    check("R7h supervisor: partial per-PID query failure is unknown, requests "
          "manual takeover, and exits nonzero",
          result == 2 and record.get("manual_intervention_required") is True
          and record.get("query_errors"), repr(record))

    # Fresh heartbeat remains inside grace even with no monitor.
    out = run_dir("r7g_supervisor_fresh")
    worker = proc(["run_worker.py", "--config",
                   lrs.canonical_snapshot(out, stamp), "--launch-utc", stamp])
    Path(out, "logs", f"watchdog_heartbeat_{stamp}.json").write_text("{}\n")
    lrs.enumerate_cmdlines = lambda: table_for([worker])
    try:
        result = lrs.run(out, stamp, grace=180, max_cycles=1)
        alive = worker.poll() is None
    finally:
        lrs.enumerate_cmdlines = saved_enum
        sweep([worker])
    check("R7g supervisor: fresh heartbeat inside grace leaves worker",
          result is None and alive)

    real_kill = lrs.os.kill
    for exc in (PermissionError("denied"),
                OverflowError("pid outside platform range")):
        lrs.os.kill = lambda pid, sig, exc=exc: (_ for _ in ()).throw(exc)
        try:
            state = lrs.probe_pid(1234)
        finally:
            lrs.os.kill = real_kill
        check(f"R7g tri-state probe: {type(exc).__name__} is unknown",
              state == "unknown", state)


def test_r7h_helper_branches(root):
    """Execute the helper's TERM/KILL, mismatch, and unknown branches."""
    helper = str(HERE.parent / "acc_launch_v4.sh")
    stamp = "20260919T230801Z"

    def scene(name):
        work = Path(root, f"helper_{name}")
        code = work / "code"
        evid = work / "evidence"
        out = work / "out"
        code.mkdir(parents=True)
        evid.mkdir()
        (out / "logs").mkdir(parents=True)
        (out / "configs").mkdir()
        cfg = work / "config.json"
        cfg.write_text(json.dumps({"out_root": str(out)}) + "\n")
        (code / "watch_run.py").write_text('''\
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("HELPER_SCENE") != "normal":
    time.sleep(0.2)
    raise SystemExit(9)
config = Path(sys.argv[sys.argv.index("--config") + 1])
launch = sys.argv[sys.argv.index("--launch") + 1]
if "--guard" in sys.argv:
    time.sleep(0.2)
    raise SystemExit(7)
heartbeat = config.parent.parent / "logs" / f"watchdog_heartbeat_{launch}.json"
heartbeat.write_text(json.dumps({"launch": launch}) + "\\n")
time.sleep(3)
raise SystemExit(6)
''')
        (code / "launch_workers.py").write_text(f'''\
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
out = Path(cfg["out_root"])
stamp = {stamp!r}
snap = out / "configs" / f"config_{{stamp}}.json"
snap.write_text(json.dumps(cfg) + "\\n")
mode = os.environ["HELPER_SCENE"]
body = ("import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(120)" if mode == "term_kill" else
        "import time; time.sleep(120)")
p = subprocess.Popen([sys.executable, "-c", body, "run_worker.py",
                      "--config", str(snap), "--launch-utc", stamp],
                     start_new_session=True)
(out / "worker.pid").write_text(str(p.pid) + "\\n")
record = {{"launch": stamp, "workers": [{{"pid": p.pid}}]}}
(out / "logs" / f"launch_{{stamp}}.json").write_text(
    json.dumps(record) + "\\n")
print(f"start monitor: watch_run.py --launch {{stamp}}", flush=True)
''')
        (code / "last_resort_supervisor.py").write_text('''\
import os

def probe_pid(pid):
    if os.environ.get("HELPER_SCENE") == "unknown":
        return "unknown"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "exited"
    except OSError:
        return "unknown"
    return "alive"

def pid_cmdline(pid):
    return ["run_worker.py"]

def cmdline_names_worker(argv, out_root, stamp):
    return os.environ.get("HELPER_SCENE") != "mismatch"

if __name__ == "__main__":
    import time
    time.sleep(0.2)
    raise SystemExit(8)
''')
        env = dict(os.environ, EVID=str(evid), ACC_VENV_ACTIVATE="",
                   PYTHON_BIN=sys.executable, PYTHON3_BIN=sys.executable,
                   SETSID_BIN="",
                   HELPER_SCENE=name, HB_WAIT="2", HELPER_TERM_WAIT_S="1",
                   HELPER_KILL_WAIT_S="3")
        result = subprocess.run(
            ["bash", helper, str(code), str(cfg), "0", name, "1", "2", "1"],
            capture_output=True, text=True, env=env, timeout=20)
        capture = evid / f"{name}_launch.txt"
        text = capture.read_text() if capture.exists() else (
            result.stdout + result.stderr)
        pid_path = out / "worker.pid"
        pid = int(pid_path.read_text()) if pid_path.exists() else None
        return result, text, pid

    result, text, pid = scene("normal")
    try:
        alive = pid is not None and lrs.probe_pid(pid) == "alive"
    finally:
        if pid is not None and lrs.probe_pid(pid) == "alive":
            os.kill(pid, signal.SIGKILL)
    check("R7h helper normal path really starts watchdog -> guard -> supervisor "
          "and logs every pid, command, and eventual exit code",
          result.returncode == 0 and alive
          and text.index("watchdog pid") < text.index("guard pid")
          < text.index("supervisor pid")
          and "watchdog pid " in text and " exit_code=6 " in text
          and "guard pid " in text and " exit_code=7 " in text
          and "supervisor pid " in text and " exit_code=8 " in text
          and "cmd: TMPDIR=" in text
          and "last_resort_supervisor.py --out-root" in text,
          f"rc={result.returncode}, worker_alive={alive}; {text[-900:]}")

    result, text, pid = scene("term_kill")
    check("R7h helper executes TERM-survivor -> reverify -> SIGKILL -> "
          "confirmed-exited branches",
          result.returncode == 4
          and "cmd: kill -TERM" in text
          and "cmd: kill -KILL" in text
          and "final confirmation: confirmed_exited=true" in text,
          f"rc={result.returncode}; {text[-500:]}")

    result, text, pid = scene("mismatch")
    try:
        alive = pid is not None and lrs.probe_pid(pid) == "alive"
    finally:
        if pid is not None and lrs.probe_pid(pid) == "alive":
            os.kill(pid, signal.SIGKILL)
    check("R7h helper executes identity-mismatch branch without signalling",
          result.returncode == 4 and alive
          and "exact argv verification failed; not signalled" in text
          and "cmd: kill -TERM" not in text,
          f"rc={result.returncode}, alive={alive}; {text[-400:]}")

    result, text, pid = scene("unknown")
    try:
        alive = pid is not None and lrs.probe_pid(pid) == "alive"
    finally:
        if pid is not None and lrs.probe_pid(pid) == "alive":
            os.kill(pid, signal.SIGKILL)
    check("R7h helper executes unknown-probe branch without treating it as "
          "exit or signalling",
          result.returncode == 4 and alive
          and "liveness unknown before cleanup; not treated as exited" in text
          and "confirmed_exited=unknown" in text,
          f"rc={result.returncode}, alive={alive}; {text[-400:]}")


def main(simulate_linux=False):
    root = tempfile.mkdtemp(prefix="_tmp_watch_", dir=HERE)
    restore_e2g = twm.install_fake_earth2grid(twm.HPX_LAT, twm.HPX_LON)
    restore_linux = install_simulated_linux() if simulate_linux else lambda: None
    # R7e #7: the mock model's latent spec is active for these fixtures
    # (the cBottle-3D spec itself is exercised in test_run_checks)
    had_spec = hasattr(rck, "LATENT_SPEC")
    saved_spec = getattr(rck, "LATENT_SPEC", None)
    rck.LATENT_SPEC = ("float64", (6, rc.N_HPX))
    try:
        simulated_proc(test_normal_end, root)
        simulated_proc(test_failed_launch_then_success, root)
        test_abnormal_exit(root)
        test_log_error(root)
        test_zero_ne_base(root)
        test_pid_mismatch_is_control_loss(root)
        test_missing_latent_record(root)
        test_unit_and_audit_problems(root)
        test_all_completed_but_incomplete(root)
        test_startup_no_audit(root)
        test_audit_appears(root)
        test_audit_inconsistent_appears(root)
        test_final_coverage(root)
        test_zero_before_base(root)
        test_zero_before_base_diff(root)
        test_zero_pair_recheck_on_rewrite(root)
        test_two_phase_append(root)
        test_restart_after_historical_failure(root)
        test_pid_lost(root)
        test_presignal_recheck(root)
        test_watchdog_self_failure(root)
        test_guard_mode(root)
        test_guard_launch_binding(root)
        test_during_run_missing_evidence(root)
        test_history_tamper_end_to_end(root)
        test_latent_tamper(root)
        test_zero_plusminus_zero(root)
        test_launch_flag(root)
        _r7e(test_r7e_degraded_stop, root)
        _r7e(test_r7f_startup_and_argv, root)
        _r7e(test_r7e_run_files_during_run, root)
        _r7e(test_r7e_guard_heartbeat, root)
        _r7e(test_r7g_pid_queries_and_path_binding, root)
        _r7e(test_r7g_last_resort_supervisor, root)
        _r7e(test_r7h_helper_branches, root)
    finally:
        if had_spec:
            rck.LATENT_SPEC = saved_spec
        else:
            delattr(rck, "LATENT_SPEC")
        restore_linux()
        restore_e2g()
        shutil.rmtree(root)
    print(f"\n{TOTAL - len(FAILURES)} PASS, {len(FAILURES)} FAIL"
          + (f"  (FAILURES: {', '.join(FAILURES)})" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main(simulate_linux="--simulate-linux" in sys.argv[1:]))
