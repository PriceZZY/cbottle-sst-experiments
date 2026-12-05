#!/usr/bin/env python3
"""Watchdog for one SST-patch run, bound to ONE launch (R7d rework, cards
cBottle-G3r10/r11; v2.5; R7e rework, card cBottle-G3r12: a monitoring start
with an unusable launch record runs the DEGRADED command-line stop-loss
instead of a bare exit, the launch's required files (snapshot /
time_table.json / assignment) are checked every cycle, the historical
evidence of on-disk units is checked during the run, latent records are
judged against the model spec, and the guard validates every heartbeat
field and remembers having seen one).

Started by the operator on the server with start_new_session (independent
of any ssh session), right after a launch:

    setsid python sst_patch/watch_run.py --config <config> --interval 120 &

The launcher writes logs/launch_<stamp>.json per launch (expected workers
with pid + /proc starttime, the config snapshot binding, per-worker unit
assignment digests).  The canonical --config path locks the launch stamp;
an explicit --launch must equal it.  The watchdog then judges ONLY that
launch (R7d #1):

  - completion / ERROR / Traceback are read from THIS launch's
    logs/worker_<k>_<stamp>.log files — historical logs are retained but no
    longer trigger anything, so a finished or failed earlier launch cannot
    stop the current one;
  - a worker counts as normally finished only when its current-launch log
    carries the 'all N units complete' line for the recorded N AND its pid
    (from the launch record) has exited;
  - every expected worker is identified by the record: alive, command line
    naming run_worker.py + this launch's snapshot, and (on Linux) the
    /proc starttime still equal to the recorded one.  A missing or
    identity-failing pid is CONTROL LOST (R7d #2): the remaining verified
    workers of this launch are stopped, the failing pid is never signalled,
    and the stop record says so.

Per interval it also checks (incrementally, mtime-keyed): newly completed
zero units bitwise (byte-level, +0.0 != -0.0, R7d #12) against the same
(month, block) base unit; every latent_capture record of the run (full
schema, first-sampled-unit binding, cross-worker hash equality — R7d #7);
the condition audit's EXISTING lines through run_checks' type gate (R7d
#3/#4 — a malformed worker=[] line is a named problem); new or changed unit
files; and the during-run evidence rule (R7d #4): once this launch has
completed units, each needs a progress attribution, its (cond, worker) an
audit line and its worker a bound env log — a gap seen in two consecutive
cycles is a stop condition (the unit file is written just before its done
line, so one cycle of grace covers the race; nothing waits for the end of
the run).

The watchdog writes logs/watchdog_heartbeat_<stamp>.json every cycle (utc,
epoch, cycle, pid, scratch path) and logs/watchdog.jsonl per interval.  Any
failure of its own — scratch directory unusable, heartbeat or status line
unwritable, an exception inside a check — becomes a named problem and a
CONTROLLED stop over the launch record's worker list (R7d #3); the process
never dies silently and leaves workers unsupervised.  A separate guard
process covers the watchdog itself:

    setsid python sst_patch/watch_run.py --guard --config <config> \
        --launch <stamp> --stale 600 &

It does exactly one thing: when the heartbeat of that launch has not been
updated for --stale seconds, or the watchdog process has exited without a
done / stop record OF THAT LAUNCH after its last heartbeat, it stops the
launch's verified workers and writes logs/guard_stop_<utc>.json.  Terminal
records are launch-bound (G3r11): only a done / stop record that is
readable JSON and names this launch counts, so a finished earlier phase of
the same run neither stands the guard down nor ends its watch (such records
are named once in the output).  The guard may also start BEFORE the
watchdog: while this launch's heartbeat file does not exist it waits up to
--stale s from its own start for the first heartbeat, and stops the run
when none ever came.  Both the watchdog and the guard create and verify
<out_root>/_tmp at startup and use it for every tempfile (dir= given
explicitly); the path used is recorded in the heartbeat / status lines
(R7d #10).

Stop-loss: SIGTERM to every live pid whose identity re-verifies IMMEDIATELY
BEFORE the signal (never to one that fails), up to 60 s, SIGKILL to the
survivors (re-verified again), then logs/watchdog_stop_<utc>.json with two
distinct booleans — signalled_pids_all_exited (every pid we signalled is
gone) and expected_workers_all_exited (every worker the launch record
expected is confirmed exited) — and exit code 1.  When the expected worker
set is unavailable, the latter remains false and
identified_workers_all_exited reports only the exact-argv-identified set.
When a usable record exists and every expected worker has finished
normally, the full run-completeness check runs
(launch_workers.collect_run_state, which includes run_checks: history /
snapshot cross-checks, env-log launch binding, unit-to-launch
config_sha256 attribution, latent records and a fresh full byte-level
zero/base pass — R7d #5/#7/#12); pass writes logs/watchdog_done_<utc>.json
and exits 0, fail stops the run with the completeness problems as reasons.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time

import launch_workers as lw
import last_resort_supervisor as lrs
import run_checks as rck
import runner_core as rc

LOG_ERROR_PATTERNS = ("ERROR", "Traceback")
TERM_WAIT_S = 60.0
KILL_CONFIRM_S = 10.0
EVIDENCE_RETRY_CYCLES = 2          # R7d #4: the same gap in 2 consecutive
                                   # cycles is a problem; one cycle of grace
                                   # covers the unit-file-vs-done-line race
COMPLETE_N_RE = re.compile(r"all (\d+) units complete")


def write_json_atomically(path, document, *, indent=None):
    """Publish one JSON document only after its complete temporary exists."""
    tmp = path + ".tmp." + str(os.getpid())
    with open(tmp, "w") as f:
        json.dump(document, f, indent=indent, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------- pid guard
def _proc_state(pid):
    """The state letter from /proc/<pid>/stat ('Z' for a zombie), or None
    where /proc does not exist (macOS)."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    rparen = data.rfind(b")")          # comm may contain spaces
    if rparen < 0:
        return None
    return data[rparen + 2:rparen + 3].decode("ascii", "replace")


def pid_running(pid):
    """Alive AND not a zombie: an exited-but-not-yet-reaped child still
    answers os.kill(pid, 0), which would make a just-exited worker look
    alive (a /proc state of Z, or waitpid on our own children, settles it)."""
    state = lrs.probe_pid(pid)
    if state == "unknown":
        raise OSError(f"cannot determine whether pid {pid!r} is running")
    return state == "alive"


def pid_cmdline(pid):
    """The argv of a pid, or None when the process is gone or
    nothing works: /proc/<pid>/cmdline first (the Linux server), then
    `ps -p <pid> -o command=`."""
    if _pid_int(pid) is None:
        return None
    proc = f"/proc/{pid}/cmdline"
    if os.path.exists(proc):
        try:
            with open(proc, "rb") as f:
                raw = f.read()
        except OSError:
            return None
        if not raw:
            return None
        return [part.decode("utf-8", "replace")
                for part in raw.rstrip(b"\x00").split(b"\x00")]
    try:
        r = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                           capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return _argv(r.stdout.strip())


def _pid_int(v):
    """The pid as an integer > 1, or None (R7e #2): pid 0 and 1 are never
    valid worker pids — os.kill(0, ...) would signal a whole process group —
    and an invalid pid means 'cannot verify', never alive, never exited."""
    if lrs.valid_pid(v):
        return v
    return None


def enumerate_cmdlines():
    """{pid: argv} over the whole process table — /proc/<pid>/cmdline
    on Linux, `ps -eo pid= -o args=` elsewhere (R7e #3's degraded
    identification source; raises OSError where the platform forbids both,
    which the degraded stop names instead of crashing)."""
    out = {}
    if os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/cmdline", "rb") as f:
                    raw = f.read()
            except OSError:
                continue
            if raw:
                out[int(name)] = [part.decode("utf-8", "replace")
                                  for part in raw.rstrip(b"\x00").split(
                                      b"\x00")]
        return out
    r = subprocess.run(["ps", "-e", "-o", "pid=", "-o", "args="],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise OSError(f"ps -e -o pid= -o args= failed (rc={r.returncode}): "
                      f"{r.stderr.strip()[:120]}")
    for line in r.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            argv = _argv(parts[1])
            if argv is not None:
                out[int(parts[0])] = argv
    return out


def _argv(cmd):
    """Normalize a Linux argv list or a test/ps command string."""
    if isinstance(cmd, (list, tuple)) and all(isinstance(a, str) for a in cmd):
        return list(cmd)
    if isinstance(cmd, str):
        try:
            return shlex.split(cmd)
        except ValueError:
            return None
    return None


def _cmdline_names_worker(cmd, out_root, stamp):
    """Whether a command line identifies a worker of THIS run (R7e #3):
    run_worker.py plus, when the launch stamp is known, THIS launch's
    snapshot (--config <out_root>/configs/config_<stamp>.json) AND
    --launch-utc <stamp> — the three markers spawn_workers writes into
    every worker's argv; without a stamp, any run_worker.py whose --config
    lies under <out_root>/configs/ (the launcher refuses overlapping
    launches, so only one launch of an out_root can be running)."""
    values = lrs.parse_cli_options(
        cmd, "run_worker.py", lrs.WORKER_OPTIONS,
        unique_options=("--config", "--launch-utc"))
    if values is None:
        return False
    config = values.get("--config")
    bound_launch = values.get("--launch-utc")
    if config is None or bound_launch is None:
        return False
    if stamp is None:
        stamp = bound_launch
        if not re.fullmatch(r"\d{8}T\d{6}Z", stamp):
            return False
    snap = lrs.canonical_snapshot(out_root, stamp)
    return (os.path.abspath(config) == snap and bound_launch == stamp)


def identify_run_workers(out_root, stamp=None):
    """(targets, problems) — this run's workers identified by COMMAND LINE
    (R7e #3): {pid: command line}.  The rule of _cmdline_names_worker; the
    identification is re-run immediately before every signal, and a process
    whose re-check fails is never signalled."""
    try:
        cmds = enumerate_cmdlines()
    except Exception as e:
        return {}, [f"cannot enumerate the process table for the command-line "
                    f"identification ({type(e).__name__}: {e})"]
    return {pid: cmd for pid, cmd in cmds.items()
            if _cmdline_names_worker(cmd, out_root, stamp)}, []


def verify_worker(pid, snapshot_path, start_time):
    """('dead' | 'match' | 'mismatch') for one EXPECTED worker of the launch
    record (R7d #2): the pid must be alive, its command line must name
    run_worker.py and THIS launch's own snapshot, and — where /proc exists —
    the process start time must still equal the recorded one, so a reused
    pid cannot pass as the worker.  R7e #2: on a /proc host an identity that
    CANNOT be verified — the current start time unreadable, or the record
    carrying none while the process lives — is a mismatch (control lost),
    never a match."""
    if _pid_int(pid) is None:
        return "unknown"
    try:
        running = pid_running(pid)
    except Exception:
        return "unknown"
    if not running:
        return "dead"
    cmd = pid_cmdline(pid)
    base = os.path.basename(snapshot_path or "")
    match = re.fullmatch(r"config_(\d{8}T\d{6}Z)\.json", base)
    stamp = match.group(1) if match else None
    out_root = os.path.dirname(os.path.dirname(os.path.abspath(
        snapshot_path or "")))
    if not snapshot_path or stamp is None \
            or not _cmdline_names_worker(cmd, out_root, stamp):
        return "mismatch"
    st = rck.proc_start_time(pid)
    if rck.have_proc():
        if st is None or start_time is None or st != start_time:
            return "mismatch"
    elif start_time is not None and st is not None and st != start_time:
        return "mismatch"
    return "match"


def worker_log_completed_n(path):
    """The N of the log's 'all N units complete' line, or None."""
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                m = COMPLETE_N_RE.search(line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return None


def launch_worker_states(out_root, doc):
    """{worker k: state} over the launch record's EXPECTED workers (R7d
    #1/#2): pid, recorded /proc starttime, the identity verdict, the
    per-launch log, and whether that log carries the normal completion line
    for the recorded unit count."""
    if not isinstance(doc, dict):        # named by the record checks (R7e #3)
        return {}
    launch = doc.get("launch_utc")
    snap = os.path.abspath(os.path.join(out_root, "configs",
                                        str(doc.get("config_snapshot") or "")))
    n_by_k = {a.get("k"): a.get("n_units")
              for a in doc.get("assignment") or [] if isinstance(a, dict)}
    states = {}
    for w in doc.get("workers") or []:
        if not isinstance(w, dict) or not isinstance(w.get("k"), int) \
                or isinstance(w.get("k"), bool):
            continue                  # named by launch_record_problems
        k = w["k"]
        pid = w.get("pid")
        st_time = w.get("proc_start_time")
        log = lw.worker_log_path(out_root, k, launch)
        n_units = n_by_k.get(k)
        n_done = worker_log_completed_n(log)
        query_error = None
        try:
            pid_state = verify_worker(pid, snap, st_time)
        except Exception as exc:
            pid_state = "unknown"
            query_error = f"{type(exc).__name__}: {exc}"
        states[k] = {"pid": pid, "gpu": w.get("gpu"),
                     "start_time": st_time, "pid_state": pid_state,
                     "query_error": query_error,
                     "log": log, "n_units": n_units, "completed_n": n_done,
                     "completed": n_done is not None and n_done == n_units,
                     "completion_mismatch": n_done is not None
                     and n_done != n_units}
    return states


def log_error_lines(path, limit=3):
    """Up to `limit` lines of a worker log that contain an error marker."""
    hits = []
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                s = line.rstrip("\n")
                if any(pat in s for pat in LOG_ERROR_PATTERNS):
                    hits.append(s)
                    if len(hits) >= limit:
                        break
    except OSError:
        pass
    return hits


# ------------------------------------------------------- zero / base equivalence
def zero_base_problems(out_root, zero_conds, months, n_blocks, checked):
    """Newly completed zero units must be bitwise identical (byte level,
    R7d #12) to the same (month, block) base unit.  A pair enters `checked`
    — a set of (zero path, zero mtime, base path, base mtime) keys — only
    after BOTH units exist, both were read and the comparison completed, so
    a zero unit that lands before its base is re-examined every cycle until
    the base appears, and a rewrite of either side re-opens the pair
    (G3r9).  Returns (problems, evidence, pairs compared this call, zero
    units whose base has not appeared yet)."""
    problems, evidence, n_pairs, n_waiting = [], [], 0, 0
    for zc in zero_conds:
        for m in months:
            for b in range(n_blocks):
                zp = rc.unit_path(out_root, zc, m, b)
                if not os.path.exists(zp):
                    continue
                bp = rc.unit_path(out_root, "base", m, b)
                if not os.path.exists(bp):
                    n_waiting += 1   # not yet comparable: next cycle again
                    continue         # the final completeness check names it
                key = (zp, os.path.getmtime(zp), bp, os.path.getmtime(bp))
                if key in checked:
                    continue
                try:
                    zf = rc.read_unit(zp)["fields"]
                    bf = rc.read_unit(bp)["fields"]
                except Exception as e:
                    problems.append(f"zero/base pair m{m:02d}/b{b:03d} cannot "
                                    f"be read ({e})")
                    continue         # not recorded: retried next cycle
                checked.add(key)
                n_pairs += 1
                if not rck.bitwise_equal(zf, bf):
                    problems.append(
                        f"zero unit {zc}/m{m:02d}/b{b:03d} is not bitwise "
                        f"identical to the base unit m{m:02d}/b{b:03d} "
                        f"(shape {zf.shape} vs {bf.shape}, dtype {zf.dtype} "
                        f"vs {bf.dtype})")
                    evidence.append(f"zero/base mismatch at {zp}")
    return problems, evidence, n_pairs, n_waiting


# -------------------------------------------------------------- unit validation
def _expected_for(man, payload, u, hist_shas):
    return {"cond_id": u["cond_id"], "month": u["month"], "block": u["block"],
            "seeds": u["seeds"], "times": u["times"],
            "sample_index": u["sample_index"], "hour_bin": u["hour_bin"],
            "identity_sha256": man.get("identity_sha256"),
            "dsst_sha256": {c.get("cond_id"): c.get("dsst_sha256")
                            for c in man.get("conditions", [])}
            .get(u["cond_id"], ""),
            "base_window_sha256": payload.get("base_window_sha256"),
            "variables": list(man.get("variables", [])),
            "block_size": int(man.get("block_size", 4)),
            "config_history_sha256": hist_shas}


def unit_validation_problems(out_root, units, man, payload, validated):
    """Validate every unit whose file is new or changed since the last pass
    (mtime keyed); a unit that fails validation is a stop condition."""
    problems = []
    hist = lw.config_history_sha256_set(man)
    for u in units:
        p = rc.unit_path(out_root, u["cond_id"], u["month"], u["block"])
        if not os.path.exists(p):
            continue
        mt = os.path.getmtime(p)
        if validated.get(p) == (mt, True):
            continue
        ok, reason = rc.validate_unit(p, _expected_for(man, payload, u, hist))
        validated[p] = (mt, ok)
        if not ok:
            problems.append(f"unit {u['cond_id']}/m{u['month']:02d}/"
                            f"b{u['block']:03d} failed validation: {reason}")
    return problems


# --------------------------------------------------- during-run audit check
def _audit_readable_lines(raw):
    """(clean_bytes, n_lines, dropped_tail): the part of the audit file the
    reading side accepts this cycle — every non-empty line except a damaged
    LAST one (run_worker.read_condition_audit's rule: the trailing line is
    judged by JSON parseability, not by the file's last byte, because a
    worker may be mid-append).  A damaged line anywhere else is kept so the
    reused checker names it."""
    lines = raw.decode("utf-8", "replace").split("\n")
    last = max((i for i, l in enumerate(lines) if l.strip()), default=None)
    keep, dropped = [], False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if i == last:
            try:
                json.loads(line)
            except Exception:
                dropped = True
                continue          # torn tail: repaired at the next worker start
        keep.append(line)
    return "".join(l + "\n" for l in keep).encode("utf-8"), len(keep), dropped


def condition_audit_running_problems(out_root, identity_sha256, conds_by_id,
                                     tmp_dir):
    """The DURING-RUN condition-audit check: coverage is NOT required while
    the run is going (a worker writes its first line for a condition only
    when it first injects it), but every line that exists is judged — through
    run_checks' type gate (R7d #3) by the frozen runner_core schema /
    cross-worker rules over a one-read scratch snapshot in the run's own
    _tmp directory.  Returns (problems, status)."""
    path = os.path.join(out_root, "condition_audit.jsonl")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return [], "not yet written"
    except OSError as e:
        return [f"condition_audit.jsonl unreadable ({e})"], "unreadable"
    clean, n_lines, dropped = _audit_readable_lines(raw)
    problems = rck.condition_audit_problems(clean, identity_sha256,
                                            conds_by_id, set(), tmp_dir)
    status = f"{n_lines} line" + ("s" if n_lines != 1 else "")
    if dropped:
        status += " (damaged trailing line skipped)"
    return problems, status


# --------------------------------------------------------------- interval check
def check_interval(out_root, cfg, launch, doc, checked_zero, validated,
                   pending_gaps, tmp_dir, file_cache=None):
    """One watchdog interval, bound to the launch `doc` describes (R7d #1):
    returns the per-worker states, the stop-worthy problems, evidence,
    bookkeeping counts, what the audit check saw and whether every expected
    worker has finished normally AND exited.  `file_cache` carries the
    (mtime, size)-keyed hashes of the R7e #4 required-file checks across
    cycles."""
    problems, evidence = [], []
    audit_status = "not checked"
    man = payload = None
    mp = lw.manifest_path(out_root)
    try:
        with open(mp, "r") as f:
            man = json.load(f)
    except Exception as e:
        problems.append(f"run_manifest.json unreadable ({e}) — cannot watch "
                        "this run")
    if man is not None:
        idp = os.path.join(out_root, "experiment_identity.json")
        try:
            with open(idp, "r") as f:
                stored = json.load(f)
            if rc.identity_file_problems(stored):
                problems.append("experiment_identity.json is not self-consistent")
            else:
                payload = stored.get("payload") or {}
        except Exception as e:
            problems.append(f"experiment_identity.json unreadable ({e})")

    # R7e #4: the launch's required files, EVERY cycle — the snapshot
    # (existence + the recorded sha, hash cached by mtime/size),
    # time_table.json per the snapshot (frozen runner_core checker) and the
    # assignment recomputed from it, problems propagated.
    if file_cache is None:
        file_cache = {}
    problems += rck.run_file_problems(out_root, doc, file_cache)

    workers = launch_worker_states(out_root, doc)
    for k, st in sorted(workers.items()):
        if st["pid_state"] == "dead" and not st["completed"]:
            problems.append(
                f"worker {k} (pid {st['pid']}) of launch {launch} exited "
                f"without a normal completion line in "
                f"{os.path.basename(st['log'])}")
        if st["pid_state"] == "mismatch":
            problems.append(
                f"worker {k} (pid {st['pid']}) of launch {launch} fails the "
                "launch-record identity check (pid not found, reused, or its "
                "command line no longer names this launch's run_worker.py + "
                "snapshot) — control lost")
            evidence.append(
                f"worker {k}: pid {st['pid']} cannot be verified against "
                "launch record launch_"
                f"{launch}.json; it will never be signalled")
        if st["pid_state"] == "unknown":
            detail = (f" ({st['query_error']})" if st.get("query_error")
                      else "")
            problems.append(
                f"worker {k} (pid {st['pid']}) of launch {launch}: "
                f"liveness or identity cannot be determined{detail}")
            evidence.append(
                f"worker {k}: pid {st['pid']} is indeterminate and will "
                "not be treated as exited")
        if st["completion_mismatch"]:
            problems.append(
                f"worker {k} of launch {launch}: its completion line says "
                f"{st['completed_n']} units, the launch record assigned "
                f"{st['n_units']}")
        pf = lw.read_pid(os.path.join(out_root, "logs", f"worker_{k}.pid"))
        if pf is not None and pf != st["pid"]:
            evidence.append(
                f"worker {k}: logs/worker_{k}.pid names {pf}, the launch "
                f"record names {st['pid']} (the slot was rewritten by a "
                "later launch?)")
        for line in log_error_lines(st["log"]):
            problems.append(f"worker {k} log {os.path.basename(st['log'])}: "
                            f"{line[:120]}")
            evidence.append(f"{st['log']}: {line}")

    zero_pairs = 0
    zero_waiting = 0
    n_valid = sum(1 for v in validated.values() if v[1])
    if man is not None and payload is not None and not problems:
        months = [m for m in man.get("months", [])
                  if isinstance(m, int) and not isinstance(m, bool)]
        n_blocks = man.get("n_blocks")
        conds = [c for c in man.get("conditions", []) if isinstance(c, dict)]
        zb, ze, zero_pairs, zero_waiting = zero_base_problems(
            out_root, [c["cond_id"] for c in conds if c.get("kind") == "zero"
                       and c.get("cond_id") != "base"],
            months, n_blocks if isinstance(n_blocks, int) else 0, checked_zero)
        problems += zb
        evidence += ze
        conds_by_id = {c.get("cond_id"): c for c in conds}
        problems += rck.latent_capture_problems(
            out_root, payload.get("seed_base"), int(man.get("block_size", 4)),
            conds_by_id, required=rck.progress_writers(out_root, launch))
        audit_problems, audit_status = condition_audit_running_problems(
            out_root, man.get("identity_sha256"), conds_by_id, tmp_dir)
        problems += audit_problems
        if months and isinstance(n_blocks, int) and conds:
            cfg_shaped = {"time_seed": payload["time_seed"],
                          "seed_base": payload["seed_base"], "months": months,
                          "n_blocks": n_blocks,
                          "block_size": int(man.get("block_size", 4))}
            units = rc.build_units(cfg_shaped, [c["cond_id"] for c in conds])
            problems += unit_validation_problems(out_root, units, man, payload,
                                                 validated)
        n_valid = sum(1 for v in validated.values() if v[1])
        # R7d #4: the during-run evidence rule with the bounded retry — a gap
        # must persist into the NEXT cycle before it stops the run.  R7e #4:
        # the validated-unit map goes in, so a unit that validated OK and
        # then lost its attribution counts as missing evidence, and every
        # launch's writers (not only this one's) need their env logs.
        gaps, _info = rck.evidence_gaps(out_root, doc, man,
                                        validated=validated)
        for g in list(pending_gaps):
            if g not in gaps:
                del pending_gaps[g]      # recovered: the clock restarts
        for g in gaps:
            pending_gaps[g] = pending_gaps.get(g, 0) + 1
            if pending_gaps[g] >= EVIDENCE_RETRY_CYCLES:
                problems.append(f"{g} (missing for "
                                f"{pending_gaps[g]} consecutive cycles)")
    all_completed = bool(workers) and all(
        st["completed"] and st["pid_state"] == "dead"
        for st in workers.values())
    return {"problems": problems, "evidence": evidence, "workers": workers,
            "all_completed": all_completed, "zero_pairs": zero_pairs,
            "zero_pairs_waiting": zero_waiting,
            "zero_pairs_total": len(checked_zero),
            "n_valid": n_valid, "audit": audit_status,
            "pending_gaps": len(pending_gaps), "launch": launch,
            "tmp": tmp_dir}


# ------------------------------------------------------------------ loss stop
def stop_run(out_root, doc, workers, reasons, evidence, kind="watchdog_stop",
             extra=None):
    """Controlled loss containment over the CURRENT launch's expected
    workers (R7d #2/#3).  Identity is re-verified IMMEDIATELY before every
    SIGTERM and every SIGKILL (record pid + command line + /proc starttime);
    a pid that fails the re-check is never signalled and is named in the
    record.  R7e #2: only pids > 1 are ever signalable or confirmable — a
    worker whose pid is missing / 0 / 1 is 'cannot verify': it is never
    confirmed exited, and while one exists NEITHER exit boolean may claim
    success.  The record distinguishes signalled_pids_all_exited (every pid
    we signalled is gone) from expected_workers_all_exited (every worker
    the launch record expected is confirmed exited — an alive, unidentified
    pid cannot be confirmed).  Returns exit code 1."""
    utc = rc.utc_now()
    who = "guard" if kind == "guard_stop" else "watchdog"
    doc = doc if isinstance(doc, dict) else {}
    launch = doc.get("launch_utc")
    snap = os.path.abspath(os.path.join(
        out_root, "configs", str(doc.get("config_snapshot") or "")))

    query_failures = []

    def state(pid):
        try:
            return "alive" if pid_running(pid) else "exited"
        except Exception as exc:
            query_failures.append(
                f"cannot determine pid {pid!r} state "
                f"({type(exc).__name__}: {exc})")
            return "unknown"

    def verified(k):
        st = workers.get(k) or {}
        try:
            return verify_worker(st.get("pid"), snap, st.get("start_time")) \
                == "match"
        except Exception as exc:
            query_failures.append(
                f"cannot verify worker {k} pid {st.get('pid')!r} "
                f"({type(exc).__name__}: {exc})")
            return False

    sigtermed, sigkilled, recheck_failures = [], [], []
    for k, st in sorted(workers.items()):
        pid = _pid_int(st.get("pid"))
        if pid is None:
            continue
        if not verified(k):
            if st.get("pid_state") == "match":
                recheck_failures.append(
                    f"worker {k} (pid {pid}): identity no longer verified "
                    "immediately before SIGTERM; not signalled")
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            sigtermed.append((k, pid))
        except OSError:
            pass
    deadline = time.time() + TERM_WAIT_S
    while time.time() < deadline and any(state(pid) == "alive"
                                         for _k, pid in sigtermed):
        time.sleep(0.5)
    for k, pid in sigtermed:
        if state(pid) != "alive":
            continue
        if not verified(k):
            recheck_failures.append(
                f"worker {k} (pid {pid}): identity no longer verified "
                "immediately before SIGKILL; not signalled")
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            sigkilled.append((k, pid))
        except OSError:
            pass
    confirm = time.time() + KILL_CONFIRM_S
    while time.time() < confirm and any(state(pid) == "alive"
                                        for _k, pid in sigtermed):
        time.sleep(0.2)
    invalid_pids = sorted(k for k, st in workers.items()
                          if _pid_int(st.get("pid")) is None)
    signalled_all_exited = (all(state(pid) == "exited"
                                for _k, pid in sigtermed)
                            and not invalid_pids)
    final = {}
    expected_exited = {}
    for k, st in sorted(workers.items()):
        pid = st.get("pid")
        # an invalid pid is 'cannot verify': never confirmed exited (R7e #2)
        final_state = state(pid) if _pid_int(pid) is not None else "unknown"
        exited = final_state == "exited"
        expected_exited[str(k)] = exited
        final[str(k)] = {"pid": pid,
                         "pid_state": "none" if pid is None
                         else verify_worker(pid, snap, st.get("start_time")),
                         "completed": st.get("completed", False),
                         "signalled": any(k == vk for vk, _p in sigtermed),
                         "sigkilled": any(k == vk for vk, _p in sigkilled),
                         "confirmed_exited": exited,
                         "liveness": final_state}
    record = {"utc": utc, "kind": kind, "launch": launch,
              "reasons": list(reasons), "evidence": list(evidence),
              "workers": final,
              "pids_sigtermed": [pid for _k, pid in sigtermed],
              "pids_sigkilled": [pid for _k, pid in sigkilled],
              "signalled_pids_all_exited": signalled_all_exited,
              "expected_workers_all_exited": bool(final)
              and all(expected_exited.values()),
              "all_pids_exited": signalled_all_exited,
              "identity_recheck_failures": recheck_failures,
              "pid_query_failures": sorted(set(query_failures)),
              "invalid_pids_not_confirmable": invalid_pids,
              "mismatched_pids_not_signalled": {
                  str(k): st.get("pid") for k, st in sorted(workers.items())
                  if st.get("pid_state") == "mismatch"}}
    if extra:
        record.update(extra)
    path = os.path.join(out_root, "logs", f"{kind}_{rc.utc_stamp()}.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_json_atomically(path, record, indent=2)
    except OSError as e:
        print(f"{who}: could not write the stop record ({path}: {e})",
              flush=True)
    print(f"{who}: STOPPED the run ({len(record['reasons'])} reason(s)); "
          f"record {path}", flush=True)
    for r in record["reasons"][:10]:
        print(f"  reason: {r}", flush=True)
    if not signalled_all_exited:
        print("  WARNING: some signalled pids did not confirm exit "
              "(or an expected worker's pid is invalid / unverifiable)",
              flush=True)
    if not record["expected_workers_all_exited"]:
        print("  WARNING: not every expected worker is confirmed exited "
              "(an unidentified pid may remain)", flush=True)
    return 1


# --------------------------------------------------- degraded loss stop (R7e #3)
def degraded_stop_run(out_root, stamp, reasons, kind, doc=None):
    """Stop-loss for a monitoring start with NO USABLE launch record (R7e
    #3: missing / unreadable / not a JSON object / structurally rejected):
    identify this run's workers by COMMAND LINE (run_worker.py + the launch
    markers — or, without a stamp, a --config under <out_root>/configs/),
    add whatever entries the unusable record still verifies the same way,
    re-verify IMMEDIATELY before every signal, SIGTERM -> bounded wait ->
    SIGKILL, write the stop record and return exit code 1.  A process that
    fails the re-check — or never carried the markers — is never
    signalled."""
    who = "guard" if kind == "guard_stop" else "watchdog"
    utc = rc.utc_now()
    runtime_problems = []

    def running(pid):
        try:
            return pid_running(pid)
        except Exception as e:
            runtime_problems.append(f"cannot check pid {pid} liveness "
                                    f"({type(e).__name__}: {e})")
            return True

    def targets_now():
        targets, probs = identify_run_workers(out_root, stamp)
        if isinstance(doc, dict):
            raw_workers = doc.get("workers")
            workers = raw_workers if isinstance(raw_workers, list) else []
            for w in workers:
                if not isinstance(w, dict):
                    continue
                pid = _pid_int(w.get("pid"))
                if pid is None or pid in targets:
                    continue
                cmd = pid_cmdline(pid)
                if _cmdline_names_worker(cmd, out_root, stamp):
                    targets[pid] = cmd
        return targets, probs

    try:
        targets, ident_problems = targets_now()
    except Exception as e:
        targets = {}
        ident_problems = [f"command-line identification failed "
                          f"({type(e).__name__}: {e})"]
    sigtermed, sigkilled = [], []
    for pid in sorted(targets):
        if pid <= 1:
            continue
        try:
            fresh, _p = targets_now()      # re-verify right before SIGTERM
        except Exception as e:
            ident_problems.append(f"cannot re-verify pid {pid} before "
                                  f"SIGTERM ({type(e).__name__}: {e})")
            continue
        if pid not in fresh:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            sigtermed.append(pid)
        except OSError:
            pass
    deadline = time.time() + TERM_WAIT_S
    while time.time() < deadline and any(running(p) for p in sigtermed):
        time.sleep(0.5)
    for pid in sigtermed:
        if not running(pid):
            continue
        try:
            fresh, _p = targets_now()      # re-verify right before SIGKILL
        except Exception as e:
            ident_problems.append(f"cannot re-verify pid {pid} before "
                                  f"SIGKILL ({type(e).__name__}: {e})")
            continue
        if pid not in fresh:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            sigkilled.append(pid)
        except OSError:
            pass
    confirm = time.time() + KILL_CONFIRM_S
    while time.time() < confirm and any(running(p) for p in sigtermed):
        time.sleep(0.2)
    final = {}
    for pid in sorted(set(targets) | set(sigtermed)):
        final[str(pid)] = {"cmdline": str(targets.get(pid, ""))[:200],
                           "signalled": pid in sigtermed,
                           "sigkilled": pid in sigkilled,
                           "confirmed_exited": pid > 1
                           and not running(pid)}
    record = {"utc": utc, "kind": kind, "launch": stamp,
              "reasons": ([str(r) for r in reasons]
                          if isinstance(reasons, (list, tuple)) else
                          [str(reasons)]) + ident_problems + runtime_problems,
              "identification": "command line (no usable launch record)",
              "workers": final,
              "pids_sigtermed": sigtermed,
              "pids_sigkilled": sigkilled,
              "signalled_pids_all_exited": bool(sigtermed)
              and not any(running(p) for p in sigtermed),
              "identified_workers_all_exited": bool(final)
              and all(v["confirmed_exited"] for v in final.values()),
              "expected_workers_all_exited": False,
              "all_pids_exited": not any(running(p)
                                         for p in sigtermed)}
    path = os.path.join(out_root, "logs", f"{kind}_{rc.utc_stamp()}.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_json_atomically(path, record, indent=2)
    except OSError as e:
        print(f"{who}: could not write the degraded stop record ({path}: "
              f"{e})", flush=True)
    print(f"{who}: STOPPED the run via the degraded command-line stop-loss "
          f"({len(record['reasons'])} reason(s), {len(sigtermed)} worker(s) "
          f"signalled); record {path}", flush=True)
    for r in record["reasons"][:10]:
        print(f"  reason: {r}", flush=True)
    return 1


def stop_from_launch_record(out_root, launch, doc, reasons, evidence,
                            kind="watchdog_stop"):
    """Build states or fall back to argv cleanup; never stop with {}."""
    try:
        workers = launch_worker_states(out_root, doc)
    except Exception as exc:
        fallback_reasons = list(reasons) + [
            f"worker-state construction failed ({type(exc).__name__}: "
            f"{exc}); using degraded command-line cleanup"]
        return degraded_stop_run(out_root, launch, fallback_reasons, kind,
                                 doc=doc)
    if not workers:
        fallback_reasons = list(reasons) + [
            "worker-state construction returned no workers; using degraded "
            "command-line cleanup"]
        return degraded_stop_run(out_root, launch, fallback_reasons, kind,
                                 doc=doc)
    return stop_run(out_root, doc, workers, reasons, evidence, kind=kind)


# ------------------------------------------------------------------ heartbeat
def heartbeat_path(out_root, launch):
    return os.path.join(out_root, "logs",
                        f"watchdog_heartbeat_{launch}.json")


def write_heartbeat(out_root, launch, cycle, tmp_dir):
    """The guard's lifeline (R7d #3): written every cycle, atomically, with
    the scratch path actually in use (R7d #10)."""
    p = heartbeat_path(out_root, launch)
    tmp = os.path.join(tmp_dir, f"heartbeat_{launch}.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"utc": rc.utc_now(), "epoch": time.time(), "cycle": cycle,
                   "pid": os.getpid(), "launch": launch, "tmp": tmp_dir},
                  f, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)


# ------------------------------------------------------------------ main loop
def append_status(out_root, line):
    path = os.path.join(out_root, "logs", "watchdog.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")


def _bind_launch(out_root, launch, who, kind):
    """The launch record to bind to (R7d #1).  R7e #3: when there is none —
    or it is unreadable / not a JSON object — the caller no longer just
    exits: this returns the exit code of the DEGRADED command-line stop-loss
    instead, so a monitoring start can never leave this run's workers
    unsupervised.  Returns (launch, doc) when the record is a readable
    object (its structure is judged by the caller)."""
    if launch is None:
        launch = rck.latest_launch_stamp(out_root)
    if launch is None:
        return degraded_stop_run(
            out_root, None,
            [f"{who}: no logs/launch_<stamp>.json in this run and no "
             "--launch given; cannot bind to a launch. Launch through "
             "launch_workers.py (which writes the record) or pass "
             "--launch."], kind)
    doc, probs = rck.read_launch_record(out_root, launch)
    if doc is None:
        return degraded_stop_run(out_root, launch,
                                 [f"{who}: {p}" for p in probs], kind)
    return launch, doc


def run_watch(cfg, interval=120.0, launch=None, max_cycles=None,
              sleep_fn=time.sleep):
    """The watchdog loop over ONE launch (see the module docstring).
    Returns 0 (run complete, done record written), 1 (stopped) or None
    (max_cycles reached without a verdict — test hook)."""
    out_root = cfg["out_root"]
    doc = None
    try:
        got = _bind_launch(out_root, launch, "watchdog", "watchdog_stop")
    except Exception as e:
        return degraded_stop_run(
            out_root, launch,
            [f"watchdog startup failed while binding the launch "
             f"({type(e).__name__}: {e})"], "watchdog_stop")
    if not isinstance(got, tuple):
        return got                     # the degraded stop-loss already ran
    launch, doc = got
    try:
        probs = rck.launch_record_problems(out_root, launch, doc)
    except Exception as e:
        return degraded_stop_run(
            out_root, launch,
            [f"watchdog startup failed while validating the launch record "
             f"({type(e).__name__}: {e})"], "watchdog_stop", doc=doc)
    if probs:
        # R7e #3: a structurally rejected record degrades to the
        # command-line stop-loss too — the record's verifiable entries
        # UNION the command-line-identified workers
        return degraded_stop_run(out_root, launch, probs, "watchdog_stop",
                                 doc=doc)
    tmp_dir, tprob = rck.ensure_run_tmp(out_root)     # R7d #10 + #3
    if tmp_dir is None:
        return stop_from_launch_record(
            out_root, launch, doc,
            [f"watchdog cannot create and verify its scratch directory "
             f"<out_root>/_tmp ({tprob})"], [])
    print(f"watchdog: watching launch {launch} "
          f"(record {rck.launch_record_path(out_root, launch)}), scratch "
          f"{tmp_dir}", flush=True)
    checked_zero, validated, pending_gaps = set(), {}, {}
    file_cache = {}                       # R7e #4: (mtime, size)-keyed hashes
    cycle = 0
    while True:
        cycle += 1
        try:
            write_heartbeat(out_root, launch, cycle, tmp_dir)
        except Exception as e:                        # R7d #3
            return stop_from_launch_record(
                out_root, launch, doc,
                [f"watchdog could not write its heartbeat "
                 f"({heartbeat_path(out_root, launch)}): {e!r}"], [])
        try:
            r = check_interval(out_root, cfg, launch, doc, checked_zero,
                               validated, pending_gaps, tmp_dir,
                               file_cache=file_cache)
        except Exception as e:                        # R7d #3: any check
            return stop_from_launch_record(
                out_root, launch, doc,
                [f"watchdog check failed in cycle {cycle} "
                 f"({type(e).__name__}: {e!r})"], [])
        try:
            append_status(out_root, {
                "utc": rc.utc_now(), "cycle": cycle, "launch": launch,
                "tmp": tmp_dir,
                "workers": {str(k): {"pid": st["pid"],
                                     "pid_state": st["pid_state"],
                                     "completed": st["completed"]}
                            for k, st in r["workers"].items()},
                "valid_units": r["n_valid"], "zero_pairs_checked":
                    r["zero_pairs"],
                "zero_pairs_checked_total": r["zero_pairs_total"],
                "zero_pairs_waiting": r["zero_pairs_waiting"],
                "audit": r["audit"], "pending_evidence_gaps":
                    r["pending_gaps"],
                "problems": len(r["problems"])})
            print(f"watchdog cycle {cycle} [launch {launch}, tmp {tmp_dir}]: "
                  "workers "
                  + ", ".join(f"w{k}={st['pid_state']}"
                              + ("/done" if st["completed"] else "")
                              for k, st in sorted(r["workers"].items()))
                  + f"; valid units {r['n_valid']}; zero pairs "
                  f"{r['zero_pairs']} (total {r['zero_pairs_total']}, "
                  f"waiting {r['zero_pairs_waiting']}); audit "
                  f"{r['audit']}; evidence gaps {r['pending_gaps']}; "
                  f"problems {len(r['problems'])}",
                  flush=True)
        except Exception as e:                        # R7d #3
            return stop_run(out_root, doc, r["workers"],
                            [f"watchdog could not write its status line "
                             f"({e!r})"], [])
        if r["problems"]:
            return stop_run(out_root, doc, r["workers"], r["problems"],
                            r["evidence"])
        if r["all_completed"]:
            checked_zero.clear()   # R7d #12: final acceptance re-compares all
            st = lw.collect_run_state(out_root, latent_spec=rck.LATENT_SPEC)
            if st["run_complete"]:   # run_checks + the byte-level zero pass;
                path = os.path.join(out_root, "logs",
                                    f"watchdog_done_{rc.utc_stamp()}.json")
                write_json_atomically(
                    path,
                    {"utc": rc.utc_now(), "cycles": cycle,
                     "launch": launch, "tmp": tmp_dir,
                     "workers": {str(k): v["pid_state"]
                                 for k, v in r["workers"].items()},
                     "valid_units": r["n_valid"],
                     "run_complete": True,
                     "expected_workers_all_exited": True},
                    indent=2)
                print(f"watchdog: run complete after {cycle} cycle(s) "
                      f"(launch {launch}); record {path}", flush=True)
                return 0
            return stop_run(out_root, doc, r["workers"],
                            ["final run-completeness check failed:"]
                            + st["incomplete"], r["evidence"])
        if max_cycles is not None and cycle >= max_cycles:
            return None
        sleep_fn(interval)


# ------------------------------------------------------------------ guard mode
def terminal_records_by_launch(out_root, launch):
    """(bound, ignored) over the run's watchdog_done_* / watchdog_stop_*
    records (G3r11): only a readable JSON object whose launch field EQUALS
    this launch's stamp is a terminal record of this launch.  Another
    launch's record (a finished earlier phase of the same run), an
    unreadable one, or one without a launch field is mere history — the
    guard names each once and never stands down on it.  The caller adds the
    mtime-vs-heartbeat condition; there is no unfiltered branch anymore."""
    bound, ignored = [], []
    for pat in ("watchdog_done_*.json", "watchdog_stop_*.json"):
        for q in glob.glob(os.path.join(out_root, "logs", pat)):
            base = os.path.basename(q)
            try:
                with open(q, "r") as f:
                    doc = json.load(f)
            except Exception as e:
                ignored.append(f"{base}: unreadable ({e})")
                continue
            if not isinstance(doc, dict):
                ignored.append(f"{base}: not a JSON object")
            elif doc.get("launch") == launch:
                bound.append(q)
            elif doc.get("launch") is None:
                ignored.append(f"{base}: no launch field")
            else:
                ignored.append(f"{base}: launch {doc.get('launch')!r} is "
                               f"not this launch's {launch!r}")
    return bound, ignored


def heartbeat_problems(hb, launch, name):
    """R7e #13: the field rules of one heartbeat object — epoch must be a
    finite real (not bool / NaN / inf), pid an integer > 1, cycle an integer
    >= 1; launch equality is judged by the caller.  Any missing or invalid
    field is a NAMED problem: the guard stops the run on it instead of
    reading a half-valid heartbeat as fresh forever."""
    probs = []
    epoch = hb.get("epoch")
    finite_epoch = (isinstance(epoch, (int, float))
                    and not isinstance(epoch, bool)
                    and -sys.float_info.max <= epoch <= sys.float_info.max
                    and math.isfinite(float(epoch)))
    if not finite_epoch:
        probs.append(f"watchdog heartbeat {name}: epoch {epoch!r} is missing "
                     "or not a finite real number")
    pid = hb.get("pid")
    if _pid_int(pid) is None:
        probs.append(f"watchdog heartbeat {name}: pid {pid!r} is not an "
                     "integer > 1")
    cycle = hb.get("cycle")
    if not isinstance(cycle, int) or isinstance(cycle, bool) or cycle < 1:
        probs.append(f"watchdog heartbeat {name}: cycle {cycle!r} is not an "
                     "integer >= 1")
    return probs


def guard_reasons(out_root, launch, stale):
    """Why the guard must stop the run (R7d #3, reworked G3r11 + R7e #13):
    the watchdog heartbeat of this launch is unreadable, names another
    launch, or has an invalid field, or is stale, or the watchdog process
    exited without a done / stop record OF THIS LAUNCH after its last
    heartbeat.  A heartbeat file that does not exist is NOT judged here —
    the startup grace in run_guard owns waiting for the first one (a
    heartbeat that was SEEN and then vanished is handled there too)."""
    p = heartbeat_path(out_root, launch)
    name = os.path.basename(p)
    try:
        with open(p, "r") as f:
            hb = json.load(f)
    except FileNotFoundError:
        return [f"watchdog heartbeat {name} vanished between "
                "two guard cycles"]
    except Exception as e:
        return [f"watchdog heartbeat {name} unreadable ({e})"]
    if not isinstance(hb, dict):
        return [f"watchdog heartbeat {name} is not a JSON "
                "object"]
    if hb.get("launch") != launch:
        return [f"watchdog heartbeat {name} names launch "
                f"{hb.get('launch')!r}, not the guarded launch {launch!r} "
                "(wrong heartbeat file)"]
    reasons = heartbeat_problems(hb, launch, name)
    epoch = hb.get("epoch")
    if (isinstance(epoch, (int, float)) and not isinstance(epoch, bool)
            and -sys.float_info.max <= epoch <= sys.float_info.max
            and math.isfinite(float(epoch))):
        age = time.time() - epoch
        if age > stale:
            reasons.append(f"watchdog heartbeat is {age:.0f} s stale "
                           f"(limit {stale:g} s)")
    wpid = _pid_int(hb.get("pid"))
    if wpid is not None and not pid_running(wpid):
        try:
            hb_mt = os.path.getmtime(p)
        except OSError:
            hb_mt = 0.0
        bound, _ignored = terminal_records_by_launch(out_root, launch)
        if not any(os.path.getmtime(q) >= hb_mt - 1.0 for q in bound):
            reasons.append(f"watchdog process {wpid} has exited with no "
                           "done/stop record of this launch after its last "
                           "heartbeat")
    return reasons


def run_guard(cfg, launch=None, stale=600.0, interval=30.0, max_cycles=None,
              sleep_fn=time.sleep):
    """Guard mode (R7d #3, reworked G3r11, hardened R7e #3/#13): exactly one
    job — notice the watchdog of ONE launch disappearing (heartbeat stale,
    invalid, or gone after having been seen, or the process gone with no
    terminal record OF THIS LAUNCH after its last heartbeat) and stop that
    launch's verified workers.  The guard may start before the watchdog:
    while this launch's heartbeat file does not exist it waits up to --stale
    s from its own start for the first heartbeat — but once a heartbeat HAS
    been seen, its disappearance is an immediate stop reason (the grace
    applies only to a heartbeat that never came).  The logic is deliberately
    short and touches only the heartbeat file, the terminal records, the
    launch record and the stop path."""
    out_root = cfg["out_root"]
    doc = None
    try:
        got = _bind_launch(out_root, launch, "guard", "guard_stop")
    except Exception as e:
        return degraded_stop_run(
            out_root, launch,
            [f"guard startup failed while binding the launch "
             f"({type(e).__name__}: {e})"], "guard_stop")
    if not isinstance(got, tuple):
        return got                     # the degraded stop-loss already ran
    launch, doc = got
    try:
        probs = rck.launch_record_problems(out_root, launch, doc)
    except Exception as e:
        return degraded_stop_run(
            out_root, launch,
            [f"guard startup failed while validating the launch record "
             f"({type(e).__name__}: {e})"], "guard_stop", doc=doc)
    if probs:
        # R7e #3: an unusable record degrades to the command-line stop-loss
        return degraded_stop_run(out_root, launch,
                                 [f"guard: {p}" for p in probs],
                                 "guard_stop", doc=doc)
    tmp_dir, tprob = rck.ensure_run_tmp(out_root)      # R7d #10
    if tmp_dir is None:
        print(f"guard: cannot create and verify {out_root}/_tmp ({tprob})",
              flush=True)
        return stop_from_launch_record(
            out_root, launch, doc,
            [f"guard could not create and verify <out_root>/_tmp ({tprob})"],
            [], kind="guard_stop")
    print(f"guard: launch {launch}, heartbeat {heartbeat_path(out_root, launch)}, "
          f"staleness limit {stale:g} s, scratch {tmp_dir}", flush=True)
    guard_started = time.time()
    grace_until = guard_started + stale  # G3r11: watchdog may come later
    seen_heartbeat, last_hb_mt = False, None   # R7e #13
    noted = set()
    cycle = 0
    while True:
        cycle += 1
        try:
            hb_mt = os.path.getmtime(heartbeat_path(out_root, launch))
        except OSError:
            hb_mt = None
        if hb_mt is not None:
            seen_heartbeat, last_hb_mt = True, hb_mt
        bound, ignored = terminal_records_by_launch(out_root, launch)
        for ign in ignored:
            if ign not in noted:         # named once, never acted on
                noted.add(ign)
                print(f"guard: terminal record ignored, not of this launch: "
                      f"{ign}", flush=True)
        if not seen_heartbeat:
            recent = [q for q in bound
                      if os.path.getmtime(q) >= guard_started - 1.0]
            if recent:
                print(f"guard: watchdog terminal record {recent[-1]} before "
                      "the first heartbeat — standing down", flush=True)
                return 0
        if seen_heartbeat:
            # a terminal record newer than the last SEEN heartbeat stands
            # the guard down even if the file has vanished since
            bound = [q for q in bound
                     if os.path.getmtime(q) >= (last_hb_mt or 0.0) - 1.0]
            if bound:
                print(f"guard: watchdog terminal record {bound[-1]} — "
                      "standing down", flush=True)
                return 0
        if hb_mt is not None:
            reasons = guard_reasons(out_root, launch, stale)
            if reasons:
                return stop_from_launch_record(
                    out_root, launch, doc,
                    [f"guard: {r}" for r in reasons], [], kind="guard_stop")
            print(f"guard cycle {cycle}: watchdog heartbeat fresh", flush=True)
        elif seen_heartbeat:
            # R7e #13: the heartbeat existed and is GONE — no grace
            return stop_from_launch_record(
                out_root, launch, doc,
                ["guard: watchdog heartbeat "
                 f"{os.path.basename(heartbeat_path(out_root, launch))} "
                 "vanished between two guard cycles after having been seen "
                 "(the startup grace applies only before the first "
                 "heartbeat)"], [], kind="guard_stop")
        elif time.time() < grace_until:
            print(f"guard cycle {cycle}: waiting for the first heartbeat "
                  f"({grace_until - time.time():.0f} s of the {stale:g} s "
                  "grace left)", flush=True)
        else:
            return stop_from_launch_record(
                out_root, launch, doc,
                ["guard: watchdog never wrote a heartbeat "
                 f"within {stale:g} s of the guard start "
                 f"({heartbeat_path(out_root, launch)} does not exist)"], [],
                kind="guard_stop")
        if max_cycles is not None and cycle >= max_cycles:
            return None
        sleep_fn(interval)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Watchdog for one SST-patch run (stop-loss on any worker "
                    "or integrity problem; exit 0 only when the run is "
                    "complete)")
    ap.add_argument("--config", required=True,
                    help="canonical <out_root>/configs/config_<launch>.json")
    ap.add_argument("--interval", type=float, default=120.0,
                    help="seconds between checks (default 120)")
    ap.add_argument("--launch", default=None,
                    help="launch stamp to watch (must equal the canonical "
                         "config snapshot stamp when supplied); only that "
                         "launch's worker logs are judged")
    ap.add_argument("--guard", action="store_true",
                    help="guard mode (R7d #3, G3r11): watch the watchdog's "
                         "heartbeat and stop the launch's workers if it goes "
                         "stale or the watchdog dies without a done/stop "
                         "record of this launch; waits up to --stale s for "
                         "the first heartbeat (may start before the "
                         "watchdog)")
    ap.add_argument("--stale", type=float, default=600.0,
                    help="guard mode: heartbeat staleness limit in seconds "
                         "(default 600)")
    ap.add_argument("--guard-interval", type=float, default=30.0,
                    help="guard mode: seconds between heartbeat checks "
                         "(default 30)")
    args = ap.parse_args(argv)
    config_path = os.path.abspath(args.config)
    path_out_root = os.path.dirname(os.path.dirname(config_path))
    name_match = re.fullmatch(r"config_(\d{8}T\d{6}Z)\.json",
                              os.path.basename(config_path))
    kind = "guard_stop" if args.guard else "watchdog_stop"
    who = "guard" if args.guard else "watchdog"
    if (name_match is None
            or os.path.basename(os.path.dirname(config_path)) != "configs"):
        print(f"ERROR: {who} --config must be a canonical "
              "<out_root>/configs/config_<YYYYMMDDTHHMMSSZ>.json path",
              flush=True)
        return 2
    locked_launch = name_match.group(1)
    fallback_launch = locked_launch
    if args.launch is not None and args.launch != locked_launch:
        return degraded_stop_run(
            path_out_root, locked_launch,
            [f"{who} startup binding mismatch: --launch {args.launch!r} "
             f"does not equal the canonical snapshot stamp "
             f"{locked_launch!r}"], kind)
    try:
        with open(config_path, "rb") as f:
            cfg = rc.load_config_bytes(f.read())
        rc.check_out_root(cfg["out_root"])
    except Exception as e:
        return degraded_stop_run(
            path_out_root, fallback_launch,
            [f"{who} startup could not read or validate --config "
             f"{config_path} ({type(e).__name__}: {e})"], kind)
    if os.path.realpath(cfg["out_root"]) != os.path.realpath(path_out_root):
        return degraded_stop_run(
            path_out_root, locked_launch,
            [f"{who} startup config out_root {cfg['out_root']!r} does not "
             f"match the path-locked out_root {path_out_root!r}; cleanup "
             "remains bound to the canonical snapshot path"], kind)
    try:
        if args.guard:
            return run_guard(cfg, launch=locked_launch, stale=args.stale,
                             interval=args.guard_interval)
        return run_watch(cfg, interval=args.interval, launch=locked_launch)
    except Exception as e:
        return degraded_stop_run(
            path_out_root, fallback_launch,
            [f"{who} startup failed ({type(e).__name__}: {e})"], kind)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}", flush=True)
        sys.exit(1)
