#!/usr/bin/env python3
"""Launch one worker per GPU, with guard rails (v2.1, after code audit R7;
v2.2 after confirm audit R7b; v2.3 after final audit R7c; v2.4 after the
R7e rework: the spawn -> launch-record window is a protected block — any
failure inside it stops and reaps the workers this launcher started,
writes logs/launch_failed_<stamp>.json and exits nonzero WITHOUT leaving a
launch record, and the launch lock is released only after the cleanup).

R7 #4 order of operations: take an exclusive per-out_root launch lock
(<out_root>/.launch.lock, O_CREAT | O_EXCL; --break-stale-lock removes a
leftover one after printing its contents), then run EVERY read-only check —
output prefix, config validity, input audit (also available as
--audit-inputs-only), dSST sha256s via runner_core.load_conditions,
time_table.json prefix-only, experiment_identity.json recompute-and-compare,
run_manifest.json append rules, GPU idleness (nvidia-smi), live workers over
ALL logs/worker_*.pid files — and only commit writes (time table, identity,
config snapshot, manifest) after all of them pass.  A refused launch
therefore leaves an existing run byte-identical.  tmp leftovers are cleaned
only after every old worker is confirmed dead.  Workers are spawned on the
immutable config snapshot <out_root>/configs/config_<launch_utc>.json, not
on the original config path.

R7b #3/#4 additions: the config bytes are read once and the same buffer is
parsed, hashed and snapshotted; the launch stamp is drawn and checked (an
already-existing snapshot, env-log or worker-log name refuses) BEFORE any
persistent write.  --status separates 'units complete' from 'run complete'
and exits nonzero when the run is not complete.

R7c #5/#8: run completeness is computed by collect_run_state() — every
valid unit attributed to a (launch, worker) via the progress logs, the full
condition-audit line schema + pairwise cross-worker rules, env logs bound
per (launch, unit-writing worker) with identity + snapshot sha checks, and
the manifest itself (condition keys, units_expected, snapshot hashes);
worker stdout/stderr go to per-launch, never-overwritten
logs/worker_<k>_<launch_utc>.log files, which --status reads per launch.

CLI: --config C --gpus 4,5,6,7 [--force-busy] [--break-stale-lock]
     | --status | --audit-inputs-only
The pure decision logic lives in small functions so the local test can drive
it with fake nvidia-smi text and temp dirs (no subprocesses).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

import runner_core as rc
import run_checks as rck
import run_worker as rw

SMI_CMD = ("nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
           "--format=csv,noheader,nounits")
MEM_LIMIT_MIB = 1024
UTIL_LIMIT_PCT = 5.0
LOCK_NAME = ".launch.lock"
CLEANUP_TERM_WAIT_S = 60.0     # R7e #3: SIGTERM wait before the SIGKILL

# R7e #3: the trusted child list of the launch in progress — every Popen
# this launcher started, appended by spawn_workers (or a test stand-in) as
# [(k, gpu, Popen)].  Cleared when the protected spawn->record window opens
# and drained by stop_spawned_workers; a failed launch cleans these up
# BEFORE the launch lock is released.
SPAWNED_WORKERS = []


class LaunchWindowFailure(Exception):
    """A SIGINT / SIGTERM that arrived inside the spawn->record window
    (R7e #3): raised by the temporary handler so the protected block cleans
    the already-started workers up instead of dying."""


def _launch_signal_abort(signum, _frame):
    raise LaunchWindowFailure(
        f"signal {signal.Signals(signum).name} arrived during the launch "
        "window (spawn -> launch record)")


def stop_spawned_workers(children=None, term_wait=CLEANUP_TERM_WAIT_S):
    """Stop the launcher's own worker children — SIGTERM, wait up to
    term_wait s, SIGKILL the survivors, wait again — and collect every
    child's returncode.  Returns [{k, gpu, pid, returncode,
    confirmed_exited}] and clears the trusted list (unless an explicit
    `children` list is given)."""
    kids = list(SPAWNED_WORKERS if children is None else children)
    if children is None:
        SPAWNED_WORKERS.clear()
    for _k, _g, proc in kids:
        if proc.poll() is None:
            try:
                os.kill(proc.pid, signal.SIGTERM)
            except OSError:
                pass
    deadline = time.time() + term_wait
    while time.time() < deadline:
        if all(e[2].poll() is not None for e in kids):
            break
        time.sleep(0.1)
    for _k, _g, proc in kids:
        if proc.poll() is None:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
    for _k, _g, proc in kids:          # reap so the returncodes settle
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
    return [{"k": k, "gpu": g, "pid": proc.pid,
             "returncode": proc.returncode,
             "confirmed_exited": proc.poll() is not None}
            for k, g, proc in kids]


def write_launch_failed(out_root, stamp, reason, entries, record_written):
    """logs/launch_failed_<stamp>.json (R7e #3, best effort): why the launch
    failed, whether the launch record had already landed, and what happened
    to every spawned worker."""
    path = os.path.join(out_root, "logs", f"launch_failed_{stamp}.json")
    doc = {"utc": rc.utc_now(), "stamp": stamp, "reason": reason,
           "launch_record_written": bool(record_written),
           "workers": entries}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
        return path
    except OSError as e:
        print(f"ERROR: could not write {path} ({e})", flush=True)
        return None


def _failed_launch(out_root, launch_utc, exc, record_written):
    """The R7e #3 cleanup of a failed launch: stop every worker this
    launcher started, write the launch_failed record (a failed launch
    leaves NO launch record; a leftover record .tmp is removed), report and
    fail.  Runs while the launch lock is still held — it is released only
    after this returns."""
    entries = stop_spawned_workers()
    reason = f"{type(exc).__name__}: {exc}"
    if not record_written:
        tmp = rck.launch_record_path(out_root, launch_utc) + ".tmp"
        try:
            os.remove(tmp)
        except OSError:
            pass
    path = write_launch_failed(out_root, launch_utc, reason, entries,
                               record_written)
    print(f"ERROR: launch {launch_utc} failed ({reason}); "
          f"{len(entries)} spawned worker(s) cleaned up"
          + (f"; launch_failed record {path}" if path
             else "; could not write the launch_failed record"), flush=True)
    for e in entries:
        print(f"  worker {e['k']} (gpu {e['gpu']}, pid {e['pid']}): "
              f"returncode {e['returncode']}, confirmed exited "
              f"{e['confirmed_exited']}", flush=True)
    return 1


class LaunchLock:
    """Exclusive launch lock on one out_root: the file is created with
    O_CREAT | O_EXCL, carries pid / utc / command line, and is removed on
    release.  A crash can leave it behind; --break-stale-lock is the
    explicit way out."""

    def __init__(self, out_root):
        self.out_root = out_root
        self.path = os.path.join(out_root, LOCK_NAME)

    def contents(self):
        try:
            with open(self.path, "r") as f:
                return f.read().strip()
        except OSError:
            return "<unreadable>"

    def acquire(self):
        """True when the lock was created; False when it already exists."""
        os.makedirs(self.out_root, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"pid": os.getpid(), "utc": rc.utc_now(),
                                "argv": sys.argv}) + "\n")
        return True

    def break_stale(self):
        """Print and remove an existing lock (explicit operator action)."""
        print(f"breaking stale launch lock {self.path}: {self.contents()}")
        os.remove(self.path)

    def release(self):
        try:
            os.remove(self.path)
        except OSError:
            pass


def parse_gpus(text):
    out = []
    for t in text.split(","):
        t = t.strip()
        if not t:
            continue
        try:
            out.append(int(t))
        except ValueError:
            raise ValueError(f"--gpus: cannot parse {t!r}")
    if not out:
        raise ValueError("--gpus: need at least one GPU index")
    if len(set(out)) != len(out):
        raise ValueError(f"--gpus: duplicates in {text!r}")
    if any(g < 0 for g in out):
        raise ValueError("--gpus: negative index")
    return out


def smi_busy(text, gpus):
    """(busy, missing) among the selected GPUs, from nvidia-smi output text."""
    stats = rc.parse_nvidia_smi(text)
    have = {i for i, _, _ in stats}
    wanted = set(gpus)
    busy = [(i, mem, util) for i, mem, util in stats
            if i in wanted and (mem > MEM_LIMIT_MIB or util > UTIL_LIMIT_PCT)]
    missing = [g for g in gpus if g not in have]
    return busy, missing


def read_pid(path):
    try:
        with open(path, "r") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def pid_alive(pid):
    """R7e #2: only an integer pid > 1 can be alive — pid 0 / 1 are never
    valid worker pids (os.kill(0, ...) would signal a whole process group),
    so they count as 'cannot verify', not alive and not exited."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # exists but is another user's
    except OSError:
        return False
    return True


def live_workers(out_root, workers=None):
    """[(k, pid)] over ALL logs/worker_*.pid files whose pid is alive —
    R7 #4: never truncated to this launch's GPU count, so an old worker on
    a slot beyond the new --gpus list is still detected.  `workers` is
    accepted for call compatibility and ignored."""
    out = []
    for pf in sorted(glob.glob(os.path.join(out_root, "logs", "worker_*.pid"))):
        k = os.path.basename(pf)[len("worker_"):-len(".pid")]
        pid = read_pid(pf)
        if pid_alive(pid):
            out.append((k, pid))
    return out


def cleanup_tmp_units(out_root):
    """Delete units/**/*.tmp.w* leftovers; returns the removed paths."""
    removed = []
    for p in sorted(glob.glob(os.path.join(out_root, "units", "*", "m*", "*.tmp.w*"))):
        os.remove(p)
        removed.append(p)
    return removed


def manifest_path(out_root):
    return os.path.join(out_root, "run_manifest.json")


def identity_launch_problems(out_root, payload):
    """Read-only identity gate (R7 #4): None when experiment_identity.json is
    absent (the first launch will create it) or matches the recomputed
    payload; an error string naming every differing field otherwise."""
    path = os.path.join(out_root, "experiment_identity.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            stored = json.load(f)
    except Exception as e:
        return f"refusing: {path} is not readable JSON ({e})"
    problems = rc.identity_file_problems(stored)
    if problems:
        return "refusing: " + "; ".join(problems)
    diff = rc.identity_diff(stored.get("payload") or {}, payload)
    if diff:
        return ("refusing: experiment identity changed; differing fields: "
                + ", ".join(diff))
    return None


def commit_identity(out_root, payload):
    """Write experiment_identity.json when absent (the read-only gate has
    already proven equality when it exists)."""
    if not os.path.exists(os.path.join(out_root, "experiment_identity.json")):
        rc.write_identity(out_root, payload)


def write_config_snapshot(out_root, config_path, launch_utc, data=None):
    """R7 #3: an immutable per-launch snapshot of the config file's bytes at
    <out_root>/configs/config_<launch_utc>.json (refuses to overwrite an
    existing snapshot).  R7b #3: pass `data` (the bytes the launcher already
    read and hashed) so parse / hash / snapshot cannot diverge if the
    original file changes mid-precheck.  Returns (snapshot_path,
    sha256_of_bytes)."""
    cdir = os.path.join(out_root, "configs")
    os.makedirs(cdir, exist_ok=True)
    dest = os.path.join(cdir, f"config_{launch_utc}.json")
    if os.path.exists(dest):
        raise ValueError(f"refusing to overwrite existing config snapshot {dest} "
                         f"(one snapshot per launch stamp)")
    if data is None:
        with open(config_path, "rb") as f:
            data = f.read()
    tmp = dest + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    return dest, rc.sha256_bytes(data)


def commit_name_problems(out_root, n_workers, launch_utc):
    """R7b #4 + R7c #8 + R7d #1: every commit-stage rejection predictable
    from the launch stamp alone — checked read-only BEFORE any persistent
    write, so a refused launch cannot even extend the time table.  The
    config snapshot, the per-worker env logs, the per-worker stdout/stderr
    logs and the launch record are the writes whose names derive from the
    stamp."""
    problems = []
    snap = os.path.join(out_root, "configs", f"config_{launch_utc}.json")
    if os.path.exists(snap):
        problems.append(f"refusing: config snapshot {snap} already exists (one "
                        f"snapshot per launch stamp; launch again for a fresh "
                        f"stamp)")
    lrec = rck.launch_record_path(out_root, launch_utc)
    if os.path.exists(lrec):
        problems.append(f"refusing: launch record {lrec} already exists (one "
                        "launch record per launch stamp)")
    for k in range(n_workers):
        envp = os.path.join(out_root, "logs", f"env_{launch_utc}_w{k}.json")
        if os.path.exists(envp):
            problems.append(f"refusing: env log {envp} already exists (one env "
                            f"log per worker per launch)")
    for k in range(n_workers):
        wlog = worker_log_path(out_root, k, launch_utc)
        if os.path.exists(wlog):
            problems.append(f"refusing: worker log {wlog} already exists (one "
                            f"worker log per worker per launch)")
    return problems


def worker_log_path(out_root, worker, launch_utc):
    """R7c #8: per-launch, never-overwritten worker stdout/stderr file."""
    return os.path.join(out_root, "logs", f"worker_{worker}_{launch_utc}.log")


COMPLETE_LINE_RE = re.compile(r"all \d+ units complete")


def worker_log_completed(path):
    """Whether a worker log carries the normal completion line
    ('[w<k>] all N units complete ...')."""
    try:
        with open(path, "r", errors="replace") as f:
            return any(COMPLETE_LINE_RE.search(line) for line in f)
    except OSError:
        return False


def launch_worker_logs(out_root, config_history):
    """{launch_utc: [(worker index, path)]} of the per-launch worker logs
    that exist on disk (R7c #8: --status and the watchdog read them per
    launch)."""
    logs = os.path.join(out_root, "logs")
    out = {}
    stamps, _problems = rc.launch_stamps(config_history)
    for stamp in sorted(stamps):
        found = []
        for p in sorted(glob.glob(os.path.join(logs,
                                               f"worker_*_{stamp}.log"))):
            m = re.fullmatch(r"worker_(\d+)_.+\.log", os.path.basename(p))
            if m is not None:
                found.append((int(m.group(1)), p))
        out[stamp] = found
    return out


def manifest_launch_problems(out_root, cfg, cfg_sha256, conds, identity_sha256):
    """Read-only manifest gate (R7 #4): None when run_manifest.json is absent
    (first launch) or the append rules (INTERFACE §4) are satisfied."""
    mp = manifest_path(out_root)
    if not os.path.exists(mp):
        return None
    try:
        with open(mp, "r") as f:
            stored = json.load(f)
    except Exception as e:
        return f"refusing: {mp} is not readable JSON ({e})"
    new = rc.build_manifest_core(cfg, cfg_sha256, conds, identity_sha256)
    problems, _ = rc.manifest_append_ok(stored, new)
    if problems:
        return "refusing: " + "; ".join(problems)
    return None


def commit_manifest(out_root, cfg, cfg_sha256, conds, identity_sha256, utc,
                    snapshot_name):
    """Write run_manifest.json if absent; append to config_history otherwise,
    allowing only n_blocks growth and condition additions (INTERFACE §4).
    Each history entry records the config snapshot file name and its sha256
    (R7 #3).  Only call after manifest_launch_problems returned None."""
    mp = manifest_path(out_root)
    entry = {"utc": utc, "config_sha256": cfg_sha256,
             "config_snapshot": snapshot_name,
             "n_blocks": int(cfg["n_blocks"]),
             "cond_ids": [c["cond_id"] for c in conds]}
    new = rc.build_manifest_core(cfg, cfg_sha256, conds, identity_sha256)
    if not os.path.exists(mp):
        os.makedirs(out_root, exist_ok=True)
        doc = dict(new, config_history=[entry])
        tmp = mp + ".tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, mp)
        return None
    with open(mp, "r") as f:
        stored = json.load(f)
    problems, merged = rc.manifest_append_ok(stored, new)
    if problems:
        return "refusing: " + "; ".join(problems)
    merged["config_history"] = list(stored.get("config_history", [])) + [entry]
    tmp = mp + ".tmp"
    with open(tmp, "w") as f:
        json.dump(merged, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, mp)
    return None


def spawn_workers(config_path, out_root, gpus, launch_utc):
    """One worker process per GPU; returns [(k, gpu, pid, log_path)].
    R7c #8: stdout/stderr go to the per-launch, never-overwritten
    logs/worker_<k>_<launch_utc>.log (the stamp collision is refused before
    any persistent write, so 'w' here always means a fresh file).  R7e #3:
    every successful Popen is registered in SPAWNED_WORKERS — the trusted
    child list the launch-failure window cleans up — as it happens, so a
    Popen that raises mid-loop leaves the already-started workers
    registered."""
    here = os.path.dirname(os.path.abspath(__file__))
    worker_py = os.path.join(here, "run_worker.py")
    logs = os.path.join(out_root, "logs")
    os.makedirs(logs, exist_ok=True)
    n = len(gpus)
    out = []
    for k, gpu in enumerate(gpus):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = worker_log_path(out_root, k, launch_utc)
        with open(log, "w") as lf:
            proc = subprocess.Popen(
                [sys.executable, worker_py, "--config", os.path.abspath(config_path),
                 "--worker", str(k), "--n-workers", str(n),
                 "--launch-utc", launch_utc],
                env=env, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True)
        SPAWNED_WORKERS.append((k, gpu, proc))
        with open(os.path.join(logs, f"worker_{k}.pid"), "w") as pf:
            pf.write(f"{proc.pid}\n")
        out.append((k, gpu, proc.pid, log))
    return out


def time_str(epoch):
    import datetime as _dt
    return _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def config_history_sha256_set(man):
    """The snapshot hashes registered in a loaded run manifest (R7b #5: a
    unit's config_sha256 must name one of them)."""
    return {e.get("config_sha256") for e in man.get("config_history", [])}


def is_cbottle3d_identity(payload):
    """Whether a validated identity names only cBottle-3D checkpoints."""
    if not isinstance(payload, dict):
        return False
    checkpoints = payload.get("checkpoints")
    return isinstance(checkpoints, list) and bool(checkpoints) and all(
        isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item["name"].startswith("cBottle-3d/")
        for item in checkpoints)


def collect_run_state(out_root, latent_spec=None):
    """R7c #5: everything --status prints and the watchdog needs to judge
    run completeness.  Unit files are validated against the manifest and the
    identity payload (only valid counts); 'run complete' additionally needs
    the manifest itself to be complete (condition-record keys, unique
    cond_ids, units_expected, config_history snapshot existence + hashes),
    the identity and time table valid, every VALID unit attributed to a
    (launch, worker) via that launch's progress done-lines, the condition
    audit's full line schema + coverage + pairwise cross-worker rules, and
    an env log bound to every (launch, unit-writing worker).  `latent_spec`
    (R7e #7) is handed to the latent-record check when explicitly supplied
    (the watchdog does this).  Otherwise the validated identity selects the
    mode: checkpoint names under cBottle-3d/ use
    CBOTTLE3D_LATENT_SPEC item by item; other identities keep cross-record
    consensus mode.  Returns a dict; 'incomplete' lists every reason,
    'run_complete' is units_complete and not incomplete."""
    mp = manifest_path(out_root)
    if not os.path.exists(mp):
        return {"manifest_missing": True, "manifest_path": mp,
                "incomplete": [f"{mp} not found (nothing launched here?)"],
                "units_complete": False, "run_complete": False,
                "total_valid": 0, "expected_total": 0}
    with open(mp, "r") as f:
        man = json.load(f)
    months = list(man.get("months", []))
    n_blocks = int(man.get("n_blocks", 0))
    conds = man.get("conditions", [])
    cond_list = conds if isinstance(conds, list) else []
    per_cond = len(months) * n_blocks
    incomplete = []

    # G3r15: failed launches are diagnostics, not successful launch records.
    # They remain part of final acceptance, however: their JSON shape must be
    # sound and every child the launcher started must be confirmed exited.
    failed_launches, failed_launch_problems = \
        rck.collect_failed_launch_records(out_root)
    incomplete += failed_launch_problems

    # manifest structure (R7b #5 + R7c #5: required condition keys,
    # units_expected, snapshot existence + sha256)
    incomplete += rc.manifest_problems(out_root, man)

    payload = None
    idp = os.path.join(out_root, "experiment_identity.json")
    if not os.path.exists(idp):
        incomplete.append("experiment_identity.json missing")
    else:
        try:
            with open(idp, "r") as f:
                stored = json.load(f)
            probs = rc.identity_file_problems(stored)
            if probs:
                incomplete.append("experiment_identity.json: " + "; ".join(probs))
            else:
                payload = stored.get("payload") or {}
                if stored.get("identity_sha256") != man.get("identity_sha256"):
                    incomplete.append("experiment_identity.json: identity_sha256 "
                                      "differs from the run manifest's")
        except Exception as e:
            incomplete.append(f"experiment_identity.json unreadable: {e}")
    if latent_spec is None and is_cbottle3d_identity(payload):
        effective_latent_spec = rck.CBOTTLE3D_LATENT_SPEC
        latent_validation_mode = "cBottle-3D model spec"
    elif latent_spec is None:
        effective_latent_spec = None
        latent_validation_mode = "cross-record consensus"
    else:
        effective_latent_spec = latent_spec
        latent_validation_mode = "explicit model spec"
    ttp = os.path.join(out_root, "time_table.json")
    tt_ok = False
    if not os.path.exists(ttp):
        incomplete.append("time_table.json missing")
    elif payload is not None:
        ok, reason = rc.verify_time_table_file(ttp, payload.get("time_seed"),
                                               months, n_blocks)
        if not ok:
            incomplete.append(f"time_table.json: {reason}")
        else:
            tt_ok = True

    units_complete = False
    total_valid = total_inv = total_mis = 0
    expected_total = per_cond * len(cond_list)
    by_cond = examples = None
    latest = 0.0
    unexpected = []
    quarantined = []
    valid_sigs = []
    writers_by_launch = set()
    cond_workers = set()
    n_found_units = 0
    if payload is not None and tt_ok and cond_list and per_cond:
        cfg_shaped = {"time_seed": payload["time_seed"],
                      "seed_base": payload["seed_base"], "months": months,
                      "n_blocks": n_blocks,
                      "block_size": int(man.get("block_size", 4))}
        cond_ids = [c["cond_id"] for c in cond_list]
        units = rc.build_units(cfg_shaped, cond_ids)
        dsst_sha = {c["cond_id"]: c.get("dsst_sha256") for c in cond_list}
        by_cond = {cid: {"valid": 0, "invalid": 0, "missing": 0} for cid in cond_ids}
        examples = []
        for u in units:
            exp = {"cond_id": u["cond_id"], "month": u["month"],
                   "block": u["block"], "seeds": u["seeds"], "times": u["times"],
                   "sample_index": u["sample_index"], "hour_bin": u["hour_bin"],
                   "identity_sha256": man.get("identity_sha256"),
                   "dsst_sha256": dsst_sha.get(u["cond_id"], ""),
                   "base_window_sha256": payload.get("base_window_sha256"),
                   "variables": list(man.get("variables", [])),
                   "block_size": int(man.get("block_size", 4)),
                   "config_history_sha256": config_history_sha256_set(man)}
            p = rc.unit_path(out_root, u["cond_id"], u["month"], u["block"])
            ok, reason = rc.validate_unit(p, exp)
            key = "valid" if ok else ("missing" if not os.path.exists(p)
                                      else "invalid")
            by_cond[u["cond_id"]][key] += 1
            if key == "valid":
                valid_sigs.append((u["cond_id"], u["month"], u["block"]))
            if os.path.exists(p):
                latest = max(latest, os.path.getmtime(p))
            if key == "invalid" and len(examples) < 3:
                examples.append(f"{u['cond_id']}/m{u['month']:02d}/"
                                f"b{u['block']:03d}: {reason}")
        total_valid = sum(t["valid"] for t in by_cond.values())
        total_inv = sum(t["invalid"] for t in by_cond.values())
        total_mis = sum(t["missing"] for t in by_cond.values())
        units_complete = (total_valid == expected_total and total_inv == 0
                          and total_mis == 0)
        expected_paths = {rc.unit_path(out_root, u["cond_id"], u["month"],
                                       u["block"]) for u in units}
        unexpected = sorted(set(glob.glob(os.path.join(out_root, "units", "*",
                                                       "m*", "b*.npz")))
                            - expected_paths)
        quarantined = [p for p in glob.glob(os.path.join(out_root,
                                                         "units_quarantine", "**"),
                                            recursive=True) if os.path.isfile(p)]
    else:
        n_found_units = len(glob.glob(os.path.join(out_root, "units", "*",
                                                   "m*", "b*.npz")))

    # unit attribution + condition audit + env logs (R7c #5): coverage can
    # no longer shrink to nothing when the progress logs disappear — every
    # valid unit needs a (launch, worker) whose launch is registered.
    # R7d: the audit goes through run_checks' type gate, env logs must also
    # carry their file name's launch, and the history / attribution /
    # latent-record / zero-base-byte / launch-record checks run here too.
    stamps = set(rc.launch_stamps(man.get("config_history", []))[0])
    conds_by_id = {c.get("cond_id"): c for c in cond_list}
    if payload is not None and tt_ok:
        attribution_problems, writers_by_launch, cond_workers = \
            rc.attribute_units(out_root, valid_sigs, stamps)
        incomplete += attribution_problems
        apath = os.path.join(out_root, "condition_audit.jsonl")
        if not os.path.exists(apath):
            incomplete.append("condition_audit.jsonl missing")
        else:
            try:
                with open(apath, "rb") as f:
                    raw_audit = f.read()
            except OSError as e:
                incomplete.append(f"condition_audit.jsonl unreadable ({e})")
            else:
                tmp_dir, tprob = rck.ensure_run_tmp(out_root)
                if tmp_dir is None:
                    incomplete.append(f"cannot run the condition-audit check: "
                                      f"{tprob}")
                else:
                    incomplete += rck.condition_audit_problems(
                        raw_audit, man.get("identity_sha256"), conds_by_id,
                        cond_workers, tmp_dir)
        incomplete += rck.env_log_problems(out_root, man.get("config_history",
                                                             []),
                                           writers_by_launch,
                                           man.get("identity_sha256"))
        incomplete += rck.history_problems(out_root, man)
        incomplete += rck.unit_config_attribution_problems(
            out_root, valid_sigs, man.get("config_history", []))
        incomplete += rck.latent_capture_problems(
            out_root, payload.get("seed_base"), int(man.get("block_size", 4)),
            conds_by_id, required=writers_by_launch,
            spec=effective_latent_spec)
        incomplete += rck.existing_launch_record_problems(out_root, man)
    # R7d #12: byte-level comparison of every expected zero/base pair.
    if by_cond is not None:
        zp, _ncmp, _nwait = rck.zero_base_byte_problems(
            out_root, [c["cond_id"] for c in cond_list
                       if c.get("kind") == "zero"
                       and c.get("cond_id") != "base"], months, n_blocks)
        incomplete += zp
    return {"manifest": man, "months": months, "n_blocks": n_blocks,
            "conds": cond_list, "per_cond": per_cond, "payload": payload,
            "incomplete": incomplete, "by_cond": by_cond, "examples": examples,
            "total_valid": total_valid, "total_invalid": total_inv,
            "total_missing": total_mis, "expected_total": expected_total,
            "units_complete": units_complete, "unexpected": unexpected,
            "quarantined": quarantined, "latest_mtime": latest,
            "n_found_units": n_found_units,
            "writers_by_launch": writers_by_launch,
            "cond_workers": cond_workers,
            "failed_launches": failed_launches,
            "latent_validation_mode": latent_validation_mode,
            "run_complete": units_complete and not incomplete}


def print_status(out_root):
    """R7b #5 + R7c #5 status print over collect_run_state: valid / invalid /
    missing / unexpected unit files (only valid counts), per-launch worker
    logs, and an explicit split between 'units complete' and 'run complete'.
    Every broken item is listed as an 'incomplete:' line; the exit code is
    nonzero unless the run is complete."""
    st = collect_run_state(out_root)
    if st.get("manifest_missing"):
        print(f"ERROR: incomplete: {st['incomplete'][0]}")
        return 1
    man = st["manifest"]
    conds = st["conds"]
    per_cond = st["per_cond"]
    print(f"latent validation mode: {st['latent_validation_mode']}")
    if st["by_cond"] is not None:
        for c in conds:
            t = st["by_cond"][c["cond_id"]]
            print(f"  {c['cond_id']:<12s} {t['valid']:5d}/{per_cond:<5d} "
                  f"(invalid {t['invalid']}, missing {t['missing']})")
        print(f"total valid {st['total_valid']}/{st['expected_total']} "
              f"(invalid {st['total_invalid']}, missing {st['total_missing']}); "
              f"latest unit {time_str(st['latest_mtime']) if st['latest_mtime'] else '-'}")
        if st["examples"]:
            print("  invalid examples:")
            for e in st["examples"]:
                print(f"    {e}")
        if st["unexpected"]:
            print(f"unexpected unit files ({len(st['unexpected'])}, not counted):")
            for p in st["unexpected"][:10]:
                print(f"    {p}")
        if st["quarantined"]:
            print(f"quarantined unit files: {len(st['quarantined'])} "
                  f"(units_quarantine/)")
    else:
        print(f"cannot validate units (run bookkeeping incomplete): "
              f"{st['n_found_units']} unit files found, none counted as done")

    # per-launch worker logs (R7c #8: read by launch, never overwritten)
    for stamp, found in launch_worker_logs(out_root,
                                           man.get("config_history", [])).items():
        if not found:
            print(f"launch {stamp}: no worker logs "
                  f"(logs/worker_<k>_{stamp}.log)")
            continue
        for k, p in found:
            print(f"launch {stamp}: worker {k} log {os.path.relpath(p, out_root)} "
                  f"({'complete' if worker_log_completed(p) else 'no completion line'})")

    # R7d #1: the launch records the watchdog binds to
    for stamp in rck.list_launch_stamps(out_root):
        doc, probs = rck.read_launch_record(out_root, stamp)
        if doc is None:
            print(f"launch record {stamp}: unreadable ({probs[0]})")
            continue
        print(f"launch record {stamp}: launch_no {doc.get('launch_no')}, "
              f"{doc.get('n_workers')} worker(s), snapshot "
              f"{doc.get('config_snapshot')} "
              f"(sha {str(doc.get('config_sha256'))[:16]}...), "
              f"{sum(a.get('n_units') or 0 for a in doc.get('assignment')
                     or [])} assigned units")

    # G3r15: launch failures have their own schema and never participate in
    # latest-launch selection.  They are still printed one by one so an
    # operator sees why they happened and whether cleanup was confirmed.
    for item in st["failed_launches"]:
        stamp, doc = item["stamp"], item["doc"]
        if doc is None:
            print(f"failed launch {stamp}: reason unavailable; confirmed "
                  "exited unknown (record unreadable)")
            continue
        workers = doc.get("workers")
        worker_list = workers if isinstance(workers, list) else []
        confirmed = sum(isinstance(w, dict)
                        and w.get("confirmed_exited") is True
                        for w in worker_list)
        print(f"failed launch {stamp}: reason {doc.get('reason')}; "
              f"confirmed exited {confirmed}/{len(worker_list)}")

    print(f"units complete: {'yes' if st['units_complete'] else 'no'} "
          f"({st['total_valid']}/{per_cond * len(conds)} valid)")
    print(f"run complete: {'yes' if st['run_complete'] else 'no'} "
          "(needs identity, time table, manifest, condition audit + env logs "
          "+ unit attribution)")
    for note in st["incomplete"]:
        print(f"incomplete: {note}")
    for pf in sorted(glob.glob(os.path.join(out_root, "logs", "worker_*.pid"))):
        k = os.path.basename(pf)[len("worker_"):-len(".pid")]
        pid = read_pid(pf)
        print(f"  worker {k} (pid {pid}): {'alive' if pid_alive(pid) else 'dead'}")
    return 0 if st["run_complete"] else 1


def run_smi_text():
    r = subprocess.run(list(SMI_CMD), capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed (rc={r.returncode}): {r.stderr.strip()}")
    return r.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description="Launch SST-patch ensemble workers")
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", default=None, help="e.g. 4,5,6,7")
    ap.add_argument("--force-busy", action="store_true",
                    help="skip the GPU-idleness check")
    ap.add_argument("--break-stale-lock", action="store_true",
                    help="print and remove a leftover .launch.lock, then launch")
    ap.add_argument("--status", action="store_true",
                    help="report unit completeness and full run completeness "
                         "(identity, time table, condition audit, env logs); "
                         "nonzero exit when the run is incomplete")
    ap.add_argument("--audit-inputs-only", action="store_true",
                    help="run runner_core.audit_inputs(cfg) and exit")
    args = ap.parse_args(argv)

    # R7b #3: the config bytes are read exactly once — the same buffer is
    # parsed, hashed and snapshotted, so editing the original file during the
    # pre-check cannot desynchronize hash and snapshot.
    with open(args.config, "rb") as f:
        cfg_bytes = f.read()
    cfg = rc.load_config_bytes(cfg_bytes)
    out_root = cfg["out_root"]
    rc.check_out_root(out_root)
    cfg_sha256 = rc.sha256_bytes(cfg_bytes)

    if args.status:
        return print_status(out_root)

    problems, notes = rc.audit_inputs(cfg)
    for note in notes:
        print(f"NOTE: {note}")
    if args.audit_inputs_only:
        for p in problems:
            print(f"PROBLEM: {p}")
        print(f"input audit: {'FAILED (' + str(len(problems)) + ' problems)' if problems else 'ok'}")
        return 1 if problems else 0
    if problems:
        for p in problems:
            print(f"ERROR: input audit: {p}")
        return 1
    print("input audit: ok")

    if not args.gpus:
        print("ERROR: --gpus is required (e.g. --gpus 4,5,6,7)")
        return 2
    gpus = parse_gpus(args.gpus)
    conds = rc.load_conditions(cfg)      # every dSST file exists + sha256 matches
    print(f"config ok: {len(conds)} conditions, "
          f"{len(conds) * len(cfg['months']) * cfg['n_blocks']} units expected")

    lock = LaunchLock(out_root)
    if not lock.acquire():
        if not args.break_stale_lock:
            print(f"ERROR: {lock.path} exists (another launch is running or a "
                  f"crashed one left it behind); contents: {lock.contents()}; "
                  f"use --break-stale-lock once you are sure it is stale")
            return 1
        lock.break_stale()            # explicit operator action, then retry
        if not lock.acquire():
            print(f"ERROR: {lock.path} still exists after --break-stale-lock")
            return 1
    try:
        # ---- read-only validation (R7 #4): nothing below writes until every
        # gate has passed, so a refused launch cannot touch an existing run.
        # R7b #4: the launch stamp is taken here and every commit-stage name
        # rejection (existing snapshot / env log names) is checked before any
        # persistent write — a refused launch cannot even extend the time
        # table, so the previous config stays launchable.
        launch_utc = rc.utc_stamp()
        for err in commit_name_problems(out_root, len(gpus), launch_utc):
            print(f"ERROR: {err}")
            return 1

        err = rc.time_table_problems(out_root, cfg)
        if err:
            print(f"ERROR: {err}")
            return 1

        # experiment identity: checkpoint content hashes, versions, base
        # window (xarray over amip_midmonth_sst.nc), input and code sha256s
        facts = rw.collect_identity_facts(cfg)
        payload = rc.identity_payload(cfg, facts)
        identity_sha256 = rc.payload_sha256(payload)
        err = identity_launch_problems(out_root, payload)
        if err:
            print(f"ERROR: {err}")
            return 1
        err = manifest_launch_problems(out_root, cfg, cfg_sha256, conds,
                                       identity_sha256)
        if err:
            print(f"ERROR: {err}")
            return 1

        if not args.force_busy:
            try:
                text = run_smi_text()
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                print(f"ERROR: cannot check GPUs ({e}); use --force-busy to skip")
                return 1
            busy, missing = smi_busy(text, gpus)
            if missing:
                print(f"ERROR: selected GPU(s) {missing} not present in nvidia-smi output")
                return 1
            if busy:
                for i, mem, util in busy:
                    print(f"ERROR: GPU {i} is busy: {mem} MiB used, {util:g}% util "
                          f"(limits {MEM_LIMIT_MIB} MiB / {UTIL_LIMIT_PCT:g}%)")
                return 1
            print("GPU check: all selected GPUs idle")

        live = live_workers(out_root)     # over ALL worker_*.pid (R7 #4)
        if live:
            print("ERROR: refusing to start, live worker process(es) for this "
                  "out_root: "
                  + ", ".join(f"worker {k} (pid {p})" for k, p in live))
            return 1

        # ---- commit: every gate passed, writes are now allowed
        err = rc.update_time_table(out_root, cfg)
        if err:
            print(f"ERROR: {err}")
            return 1
        print(f"time table ok: {os.path.join(out_root, 'time_table.json')}")

        commit_identity(out_root, payload)
        print(f"experiment identity ok: {identity_sha256[:16]}...")

        snapshot_path, snapshot_sha = write_config_snapshot(out_root,
                                                            args.config,
                                                            launch_utc,
                                                            data=cfg_bytes)
        print(f"config snapshot: {snapshot_path} (sha256 {snapshot_sha[:16]}...)")

        err = commit_manifest(out_root, cfg, cfg_sha256, conds, identity_sha256,
                              rc.utc_now(), os.path.basename(snapshot_path))
        if err:
            print(f"ERROR: {err}")
            return 1
        print(f"manifest ok: {manifest_path(out_root)}")

        removed = cleanup_tmp_units(out_root)   # every old worker is dead
        if removed:
            print(f"cleaned {len(removed)} tmp leftovers:")
            for p in removed:
                print(f"  {p}")

        # R7e #3: everything from the FIRST Popen to the launch record's
        # safe landing is ONE protected window.  Any failure inside — a
        # worker's Popen raising (a partial start), make_launch_record /
        # write_launch_record failing, any other exception, or a SIGINT /
        # SIGTERM arriving now (the temporary handlers turn both into
        # LaunchWindowFailure) — cleans up the workers THIS launcher
        # started before the lock is released, so a failed launch can never
        # leave unadopted workers behind.
        SPAWNED_WORKERS.clear()
        saved_handlers = {}
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                saved_handlers[s] = signal.signal(s, _launch_signal_abort)
            except (ValueError, OSError):
                pass          # not the main thread: no handler to install
        record_written = False
        try:
            # R7d #1/#2: the launch record the watchdog binds to — expected
            # workers (pid + /proc starttime), the snapshot binding and a
            # digest of each worker's unit assignment.
            spawn_result = spawn_workers(snapshot_path, out_root, gpus,
                                         launch_utc)
            for k, gpu, pid, log in spawn_result:
                print(f"worker {k} on GPU {gpu}: pid {pid}, log {log} "
                      f"(config snapshot)")
            with open(manifest_path(out_root), "r") as f:
                n_launches = len(json.load(f).get("config_history", []))
            record = rck.make_launch_record(
                out_root, launch_utc, os.path.basename(snapshot_path),
                snapshot_sha, cfg, conds, spawn_result, n_launches)
            path = rck.write_launch_record(out_root, launch_utc, record)
            record_written = True
            print(f"launch record: {path} "
                  f"(start watch_run.py --launch {launch_utc} | --guard)")
            return 0
        except Exception as e:
            # a failed launch leaves no launch record (write_launch_record
            # refuses overwrites, so a landed record stays and is noted)
            return _failed_launch(out_root, launch_utc, e, record_written)
        finally:
            for s, h in saved_handlers.items():
                try:
                    signal.signal(s, h)
                except (ValueError, OSError):
                    pass
    finally:
        lock.release()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}", flush=True)
        sys.exit(1)
