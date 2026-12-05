"""Run-integrity checks shared by launch_workers --status and watch_run.

R7d rework (card cBottle-G3r10): runner_core.py and run_worker.py are frozen
( their sha256 is part of the experiment identity), so every NEW integrity /
consistency rule lives in this module and the two monitoring callers import
it.  What lives here:

  launch records   logs/launch_<stamp>.json, written by the launcher right
                   after spawning (launch number, config snapshot binding,
                   expected workers with pid + /proc starttime, per-worker
                   digests of the unit assignment) and re-verified by the
                   watchdog / guard / --status (R7d #1/#2).  R7e #2: the k
                   sets must be exactly 0..n_workers-1, pids distinct
                   integers > 1 (where start-time identity applies), while
                   proc_start_time is structurally integer-or-null.  A null
                   identity is rejected only when verifying a live process.
  history          every config_history entry is cross-checked against its
                   snapshot (n_blocks, months, condition set), entries only
                   grow over time and agree with the current manifest; env
                   logs carry the launch their file name claims; every valid
                   unit's config_sha256 is the snapshot of the launch the
                   progress log attributes it to (R7d #5).
  audit gate       condition_audit.jsonl is type-gated before the frozen
                   runner_core checker runs, so a malformed field (worker=[],
                   cond_id=[]) becomes a named problem instead of an
                   uncontrolled TypeError (R7d #3).
  zero/base        byte-level (bitwise, +0.0 != -0.0) comparison of the
                   expected zero/base pairs (R7d #12).
  latent records   full-schema check of every latent_capture progress record,
                   bound to the first unit its (launch, worker) sampled, with
                   cross-worker / cross-launch per-sample hash equality for
                   the same (month, block) seeds (R7d #7) — and R7e #7:
                   dtype + full shape equal the cBottle-3D latent SPEC
                   (CBOTTLE3D_LATENT_SPEC: float32,
                   [block_size, 45, 1, 49152]) item by item.
  run files        run_file_problems(): the CURRENT launch's required files
  (R7e #4)         for every watchdog cycle — snapshot existence + recorded
                   sha (mtime/size-cached), time_table.json verified against
                   the snapshot through the frozen runner_core checker, and
                   the assignment recomputed from the snapshot with its
                   problems propagated.
  during-run       evidence_gaps(): for the CURRENT launch, every unit
  evidence         completed since the launch record must be attributed in
                   that launch's progress done-lines, every (cond, worker)
                   with done lines must have an audit line, and every worker
                   with done lines must have a bound env log (R7d #4).  A
                   pure one-moment snapshot; the watchdog applies the bounded
                   retry across cycles.

Nothing here writes to the run except the launch record (the launcher) and
scratch files under <out_root>/_tmp (ensure_run_tmp, R7d #10).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np

import runner_core as rc
import last_resort_supervisor as lrs

LAUNCH_RECORD_SCHEMA = "launch_record_v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_LAUNCH_STAMP_PATTERN = r"\d{8}T\d{6}Z"
MAX_LAUNCH_WORKERS = 4096


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _utc_epoch(s):
    """The epoch seconds of one of rc.utc_now()'s strings, or None."""
    if not isinstance(s, str):
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


# ------------------------------------------------------------- scratch (R7d #10)
def ensure_run_tmp(out_root):
    """Create and verify <out_root>/_tmp; returns (path, None) on success or
    (None, problem) when it cannot be made writable — the callers turn that
    into a named problem / a controlled stop, never a crash."""
    path = os.path.join(out_root, "_tmp")
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".probe")
        with open(probe, "w") as f:
            f.write("ok\n")
        os.remove(probe)
    except OSError as e:
        return None, f"{path} cannot be created / written ({e})"
    return path, None


# --------------------------------------------------------- /proc start time (#2)
def have_proc():
    """Whether this host has /proc (the Linux server).  The launch record's
    proc_start_time identity — and the strict pid rules that go with a
    start-time-carrying record — bind there (R7e #2)."""
    return os.path.isdir("/proc")


def proc_start_time(pid):
    """Field 22 (starttime, clock ticks since boot) of /proc/<pid>/stat — the
    process-start identity the launch record stores per worker.  None where
    /proc does not exist (macOS) or the process is gone; there the command
    line alone governs identity."""
    if not _is_int(pid) or pid <= 0:
        return None
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    rparen = data.rfind(b")")              # comm may contain spaces
    if rparen < 0:
        return None
    fields = data[rparen + 2:].split()     # fields[0] is stat field 3
    if len(fields) < 20:
        return None
    try:
        return int(fields[19])             # field 22
    except ValueError:
        return None


# ---------------------------------------------------------------- launch records
def launch_record_path(out_root, stamp):
    return os.path.join(out_root, "logs", f"launch_{stamp}.json")


def _list_record_stamps(out_root, prefix):
    """Stamps of exactly ``<prefix><YYYYMMDDTHHMMSSZ>.json``.

    The glob only narrows the directory scan; the fullmatch is the file-type
    boundary.  In particular launch_failed_*.json, arbitrary launch_foo.json
    files and .json.tmp leftovers can never become successful launch records.
    """
    filename_re = re.compile(re.escape(prefix) + "(" +
                             _LAUNCH_STAMP_PATTERN + r")\.json")
    stamps = []
    for p in glob.glob(os.path.join(out_root, "logs", f"{prefix}*.json")):
        m = re.fullmatch(filename_re, os.path.basename(p))
        if m is not None:
            stamps.append(m.group(1))
    return sorted(stamps)


def latest_launch_stamp(out_root):
    """The newest launch_<stamp>.json's stamp (stamps sort chronologically),
    or None when the run has no launch record yet."""
    stamps = list_launch_stamps(out_root)
    return max(stamps) if stamps else None


def list_launch_stamps(out_root):
    return _list_record_stamps(out_root, "launch_")


def failed_launch_record_path(out_root, stamp):
    return os.path.join(out_root, "logs", f"launch_failed_{stamp}.json")


def list_failed_launch_stamps(out_root):
    """Strictly named failed-launch diagnostic stamps, in time order."""
    return _list_record_stamps(out_root, "launch_failed_")


def read_failed_launch_record(out_root, stamp):
    """Read one launch_failed diagnostic as a JSON object."""
    p = failed_launch_record_path(out_root, stamp)
    try:
        with open(p, "r") as f:
            doc = json.load(f)
    except Exception as e:
        return None, [f"failed launch record {p} is not readable JSON ({e})"]
    if not isinstance(doc, dict):
        return None, [f"failed launch record {p} is not a JSON object "
                      f"(a {type(doc).__name__})"]
    return doc, []


def failed_launch_record_problems(stamp, doc):
    """Structural and cleanup checks for one launch_failed record.

    A failed launch is harmless to run completeness only after every child it
    managed to spawn is explicitly confirmed exited.
    """
    tag = f"failed launch record launch_failed_{stamp}.json"
    if not isinstance(doc, dict):
        return [f"{tag}: not a JSON object"]
    problems = []
    for key in ("stamp", "reason", "workers"):
        if key not in doc:
            problems.append(f"{tag}: missing key {key!r}")
    if doc.get("stamp") != stamp:
        problems.append(f"{tag}: stamp {doc.get('stamp')!r} != the file "
                        f"name's stamp {stamp!r}")
    workers = doc.get("workers")
    if "workers" in doc and not isinstance(workers, list):
        problems.append(f"{tag}: workers must be a list, got {workers!r}")
        workers = []
    elif not isinstance(workers, list):
        workers = []
    for i, worker in enumerate(workers):
        if not isinstance(worker, dict):
            problems.append(f"{tag}: workers[{i}] is not a JSON object")
            continue
        label = worker.get("k", i)
        if worker.get("confirmed_exited") is not True:
            problems.append(
                f"failed launch {stamp} worker {label} "
                f"(pid {worker.get('pid')!r}) was not confirmed exited "
                f"(confirmed_exited={worker.get('confirmed_exited')!r})")
    return problems


def collect_failed_launch_records(out_root):
    """Return (records, problems) for all strictly named launch_failed files.

    Each record item carries stamp / parsed document / its own problems so
    --status can report the diagnostics even when one is malformed.
    """
    records, problems = [], []
    for stamp in list_failed_launch_stamps(out_root):
        doc, read_problems = read_failed_launch_record(out_root, stamp)
        item_problems = list(read_problems)
        if doc is not None:
            item_problems += failed_launch_record_problems(stamp, doc)
        records.append({"stamp": stamp, "doc": doc,
                        "problems": item_problems})
        problems += item_problems
    return records, problems


def assignment_digest(unit_keys):
    """A summary of one worker's assigned unit set: the sha256 of the
    canonical JSON of its sorted [cond_id, month, block] keys (R7d #1)."""
    return rc.sha256_bytes(rc.canonical_json(sorted(unit_keys))
                           .encode("utf-8"))


def make_launch_record(out_root, launch_utc, snapshot_name, snapshot_sha256,
                       cfg, conds, workers, launch_no):
    """Build logs/launch_<stamp>.json's content.  `workers` is what
    spawn_workers returns: [(k, gpu, pid, log)].  `epoch` is the precise
    write time — the watchdog's "completed by this launch" test compares unit
    mtimes against it (R7d #4)."""
    units = rc.build_units(cfg, [c["cond_id"] for c in conds])
    n = len(workers)
    assignment = []
    for k in range(n):
        keys = [[u["cond_id"], int(u["month"]), int(u["block"])]
                for u in rc.partition(units, k, n)]
        assignment.append({"k": k, "n_units": len(keys),
                           "units_sha256": assignment_digest(keys)})
    wlist = [{"k": k, "gpu": gpu, "pid": pid,
              "proc_start_time": proc_start_time(pid)}
             for k, gpu, pid, _log in sorted(workers)]
    return {"schema": LAUNCH_RECORD_SCHEMA,
            "launch_no": int(launch_no),
            "launch_utc": launch_utc,
            "utc": rc.utc_now(),
            "epoch": time.time(),
            "config_snapshot": snapshot_name,
            "config_sha256": snapshot_sha256,
            "n_workers": n,
            "months": [int(m) for m in cfg["months"]],
            "n_blocks": int(cfg["n_blocks"]),
            "cond_ids": [c["cond_id"] for c in conds],
            "units_total": len(units),
            "workers": wlist,
            "assignment": assignment,
            "proc_start_time_note": "field 22 (starttime) of /proc/<pid>/stat "
                                    "on Linux; null when unavailable or on "
                                    "platforms without /proc"}


def write_launch_record(out_root, stamp, doc):
    """One launch record per stamp, never overwritten (like snapshots)."""
    p = launch_record_path(out_root, stamp)
    if os.path.exists(p):
        raise ValueError(f"refusing to overwrite existing launch record {p} "
                         f"(one launch record per launch stamp)")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)
    return p


def read_launch_record(out_root, stamp):
    """(doc, problems): the parsed record, or (None, problems) when missing,
    not readable JSON, or not a JSON OBJECT (R7e #3: a JSON array or any
    other non-object is a NAMED problem here, so no later .get() on it can
    raise AttributeError).  Structural problems are judged separately
    (launch_record_problems) so a malformed record is a named problem, never
    an exception (R7d #3)."""
    p = launch_record_path(out_root, stamp)
    if not os.path.exists(p):
        return None, [f"launch record {p} not found"]
    try:
        with open(p, "r") as f:
            doc = json.load(f)
    except Exception as e:
        return None, [f"launch record {p} is not readable JSON ({e})"]
    if not isinstance(doc, dict):
        return None, [f"launch record {p} is not a JSON object "
                      f"(a {type(doc).__name__})"]
    return doc, []


def launch_record_problems(out_root, stamp, doc):
    """Structural validation of one launch record: schema, stamp agreement,
    snapshot existence + sha, a nonempty well-formed expected-worker list
    (integer k / gpu / pid, starttime int-or-null, no duplicate k) and a
    matching assignment block.  R7e #2 additions: the workers' and the
    assignment's k sets must be EXACTLY 0..n_workers-1 (a deleted worker no
    longer silently shrinks the monitored set), pids must be pairwise
    distinct integers > 1 (os.kill(0, ...) would signal a whole process
    group).  proc_start_time is structurally an integer or null on every
    platform: a worker can exit before its launch record is written, making
    the identity unavailable even on a /proc host.  The pid rules bind
    records that carry start-time identity — any non-null proc_start_time,
    or a /proc host, i.e. every real server launch.  At live-process
    verification time, null on a /proc host means the worker cannot be
    verified and is a mismatch; the SIGNAL path's pid>1 /
    never-confirm-an-invalid-pid rules still apply."""
    tag = f"launch record launch_{stamp}.json"
    problems = []
    if not isinstance(doc, dict):
        return [f"{tag}: not a JSON object"]
    if doc.get("schema") != LAUNCH_RECORD_SCHEMA:
        problems.append(f"{tag}: schema {doc.get('schema')!r} != "
                        f"{LAUNCH_RECORD_SCHEMA!r}")
    if doc.get("launch_utc") != stamp:
        problems.append(f"{tag}: launch_utc {doc.get('launch_utc')!r} != the "
                        f"file name's stamp {stamp!r}")
    for key in ("schema", "launch_no", "launch_utc", "utc", "epoch",
                "config_snapshot", "config_sha256", "n_workers", "months",
                "n_blocks", "cond_ids", "units_total", "workers",
                "assignment", "proc_start_time_note"):
        if key not in doc:
            problems.append(f"{tag}: missing key {key!r}")
    launch_no = doc.get("launch_no")
    if not _is_int(launch_no) or launch_no <= 0:
        problems.append(f"{tag}: launch_no {launch_no!r} is not a positive "
                        "integer")
    if not isinstance(doc.get("utc"), str) or not doc.get("utc"):
        problems.append(f"{tag}: utc {doc.get('utc')!r} is not a nonempty "
                        "string")
    epoch = doc.get("epoch")
    epoch_is_number = (isinstance(epoch, (int, float))
                       and not isinstance(epoch, bool))
    epoch_in_float_range = (epoch_is_number
                            and -sys.float_info.max <= epoch
                            <= sys.float_info.max)
    if not epoch_in_float_range or not math.isfinite(float(epoch)):
        problems.append(f"{tag}: epoch {epoch!r} is not a finite number")
    n = doc.get("n_workers")
    if not _is_int(n) or not 1 <= n <= MAX_LAUNCH_WORKERS:
        problems.append(f"{tag}: n_workers {n!r} is not an integer in "
                        f"1..{MAX_LAUNCH_WORKERS}")
        n = None
    months = doc.get("months")
    if not isinstance(months, list) or not months \
            or any(not _is_int(m) for m in months):
        problems.append(f"{tag}: months {months!r} is not a nonempty list "
                        "of integers")
    n_blocks = doc.get("n_blocks")
    if not _is_int(n_blocks) or n_blocks <= 0:
        problems.append(f"{tag}: n_blocks {n_blocks!r} is not a positive "
                        "integer")
    cond_ids = doc.get("cond_ids")
    if not isinstance(cond_ids, list) or not cond_ids \
            or any(not isinstance(c, str) or not c for c in cond_ids):
        problems.append(f"{tag}: cond_ids {cond_ids!r} is not a nonempty "
                        "list of nonempty strings")
    elif len(set(cond_ids)) != len(cond_ids):
        problems.append(f"{tag}: cond_ids contains duplicates")
    units_total = doc.get("units_total")
    if not _is_int(units_total) or units_total < 0:
        problems.append(f"{tag}: units_total {units_total!r} is not a "
                        "nonnegative integer")
    note = doc.get("proc_start_time_note")
    if not isinstance(note, str) or not note:
        problems.append(f"{tag}: proc_start_time_note {note!r} is not a "
                        "nonempty string")
    workers = doc.get("workers")
    if not isinstance(workers, list) or not workers:
        problems.append(f"{tag}: workers must be a nonempty list, got "
                        f"{workers!r}")
        workers = []
    ks = []
    strict_pids = have_proc() or any(
        isinstance(w, dict) and w.get("proc_start_time") is not None
        for w in workers)
    pids = []
    for i, w in enumerate(workers):
        if not isinstance(w, dict):
            problems.append(f"{tag}: workers[{i}] is not an object")
            continue
        for key in ("k", "gpu", "pid", "proc_start_time"):
            if key not in w:
                problems.append(f"{tag}: workers[{i}] missing key {key!r}")
        k = w.get("k")
        if not _is_int(k) or (n is not None and not 0 <= k < n):
            problems.append(f"{tag}: workers[{i}].k {k!r} is not a worker "
                            f"index in 0..{(n - 1) if n else '?'!r}")
        else:
            ks.append(k)
        gpu = w.get("gpu")
        if not _is_int(gpu) or gpu < 0:
            problems.append(f"{tag}: workers[{i}].gpu {gpu!r} is not a "
                            "nonnegative integer")
        pid = w.get("pid")
        if not _is_int(pid):
            problems.append(f"{tag}: workers[{i}].pid {pid!r} is "
                            f"not an integer pid")
        else:
            if strict_pids and pid <= 1:
                problems.append(f"{tag}: workers[{i}].pid {pid!r} is not an "
                                "integer > 1")
            if pid > lrs.platform_pid_max():
                problems.append(
                    f"{tag}: workers[{i}].pid {pid!r} exceeds the target "
                    f"platform pid_max {lrs.platform_pid_max()}")
            pids.append(pid)
        st = w.get("proc_start_time")
        if st is not None and not _is_int(st):
            problems.append(f"{tag}: workers[{i}].proc_start_time {st!r} is "
                            f"not an integer or null")
    if len(set(ks)) != len(ks):
        problems.append(f"{tag}: duplicate worker index in the expected list")
    if n is not None and set(ks) != set(range(n)):
        problems.append(f"{tag}: the expected-worker k set must be exactly "
                        f"0..{n - 1} (missing {sorted(set(range(n)) - set(ks))}"
                        f", unexpected {sorted(set(ks) - set(range(n)))})")
    if strict_pids and len(set(pids)) != len(pids):
        dups = sorted({p for p in pids if pids.count(p) > 1})
        problems.append(f"{tag}: duplicate pid(s) {dups} in the "
                        "expected-worker list (one pid = one controllable "
                        "worker)")
    snap = doc.get("config_snapshot")
    if isinstance(snap, str) and snap and os.path.basename(snap) == snap:
        p = os.path.join(out_root, "configs", snap)
        if not os.path.exists(p):
            problems.append(f"{tag}: config snapshot {snap!r} is missing ({p})")
        else:
            try:
                actual_sha = rc.sha256_file(p)
            except Exception as e:
                problems.append(f"{tag}: config snapshot {snap!r} cannot be "
                                f"hashed ({type(e).__name__}: {e})")
            else:
                if actual_sha != doc.get("config_sha256"):
                    problems.append(f"{tag}: config snapshot sha256 does not "
                                    "match the recorded config_sha256")
    elif "config_snapshot" in doc:
        problems.append(f"{tag}: config_snapshot {snap!r} is not a file name")
    config_sha = doc.get("config_sha256")
    if not isinstance(config_sha, str) or not _HEX64.fullmatch(config_sha):
        problems.append(f"{tag}: config_sha256 {config_sha!r} is not a "
                        "64-hex digest")
    assign = doc.get("assignment")
    if not isinstance(assign, list) or not assign:
        problems.append(f"{tag}: assignment must be a nonempty list, got "
                        f"{assign!r}")
    else:
        for i, a in enumerate(assign):
            if not isinstance(a, dict):
                problems.append(f"{tag}: assignment[{i}] is not an object")
                continue
            for key in ("k", "n_units", "units_sha256"):
                if key not in a:
                    problems.append(f"{tag}: assignment[{i}] missing key "
                                    f"{key!r}")
            if not _is_int(a.get("k")) \
                    or not _is_int(a.get("n_units")) \
                    or a.get("n_units", -1) < 0 \
                    or not (isinstance(a.get("units_sha256"), str)
                            and _HEX64.fullmatch(a["units_sha256"])):
                problems.append(f"{tag}: assignment[{i}] is not "
                                "{{k, n_units, units_sha256}} with an integer "
                                "k / nonnegative n_units and a 64-hex digest")
    if n is not None and isinstance(assign, list):
        got_ks = {a.get("k") for a in assign
                  if isinstance(a, dict) and _is_int(a.get("k"))}
        want = set(range(n))
        if got_ks != want:
            problems.append(f"{tag}: the assignment k set must be exactly "
                            f"0..{n - 1} (missing {sorted(want - got_ks)}, "
                            f"unexpected {sorted(got_ks - want)})")
    if isinstance(assign, list):
        valid_counts = [a.get("n_units") for a in assign
                        if isinstance(a, dict)
                        and _is_int(a.get("n_units"))
                        and a.get("n_units") >= 0]
        if _is_int(units_total) and len(valid_counts) == len(assign) \
                and sum(valid_counts) != units_total:
            problems.append(f"{tag}: assignment n_units sum "
                            f"{sum(valid_counts)} != units_total "
                            f"{units_total}")
    return problems


def snapshot_cond_ids(cfg):
    """(cond_ids, problem): the condition set a config snapshot selects,
    mirroring rc.load_conditions' selection from the patch / extra manifests
    WITHOUT opening the dSST files (a monitoring check must not depend on the
    inputs still being online)."""
    out = ["base"]
    try:
        cc = cfg["conditions"]
        with open(cc["patch_manifest"], "r") as f:
            man = json.load(f)
        files = man.get("files")
        if not isinstance(files, list) or not files:
            return None, "patch manifest has no 'files' list"
        by_patch, order = {}, []
        for r in files:
            pid = r.get("patch_id")
            if pid not in by_patch:
                by_patch[pid] = []
                order.append(pid)
            by_patch[pid].append(r)
        if cc.get("patch_ids") is None:
            selected = list(order)
        else:
            missing = [p for p in cc["patch_ids"] if p not in by_patch]
            if missing:
                return None, f"no files for patch id(s) {missing}"
            wanted = set(cc["patch_ids"])
            selected = [p for p in order if p in wanted]
        for pid in selected:
            recs = by_patch[pid]
            warm = [r for r in recs if float(r.get("amp", 0.0)) > 0]
            cold = [r for r in recs if float(r.get("amp", 0.0)) < 0]
            if not warm or not cold or len(warm) > 1 or len(cold) > 1:
                return None, (f"patch {pid}: not exactly one warm and one "
                              f"cold file")
            out.append(f"{pid}_w")
            out.append(f"{pid}_c")
        if cc.get("extra_manifest"):
            with open(cc["extra_manifest"], "r") as f:
                eman = json.load(f)
            recs = eman.get("conditions")
            if not isinstance(recs, list) or not recs:
                return None, "extra manifest has no 'conditions' list"
            if cc.get("extra_ids") is None:
                out += [r["cond_id"] for r in recs]
            else:
                by = {r["cond_id"]: r for r in recs}
                missing = [i for i in cc["extra_ids"] if i not in by]
                if missing:
                    return None, f"no record(s) for extra id(s) {missing}"
                wanted = set(cc["extra_ids"])
                out += [r["cond_id"] for r in recs if r["cond_id"] in wanted]
    except Exception as e:
        return None, f"cannot derive the snapshot's condition set ({e!r})"
    if len(set(out)) != len(out):
        return None, "duplicate cond_id(s) in the selection"
    return out, None


def launch_assignment(out_root, doc):
    """({worker k: set of (cond, month, block)}, problems): the per-worker
    unit assignment recomputed from the launch's own snapshot.  The recorded
    digests are compared with the recomputation, so a record that disagrees
    with the snapshot it names is a problem (R7d #1)."""
    tag = f"launch {doc.get('launch_utc')!r} assignment"
    problems = []
    snap = os.path.join(out_root, "configs",
                        str(doc.get("config_snapshot") or ""))
    if not os.path.exists(snap):
        return {}, []                      # already named by the record checks
    try:
        cfg = rc.load_config(snap)
    except Exception as e:
        return {}, [f"{tag}: snapshot does not parse as a config ({e})"]
    cids, cprob = snapshot_cond_ids(cfg)
    if cids is None:
        return {}, [f"{tag}: {cprob}"]
    n = doc.get("n_workers")
    if not _is_int(n) or n <= 0:
        return {}, []                      # already named by the record checks
    try:
        units = rc.build_units(cfg, cids)
    except Exception as e:
        return {}, [f"{tag}: cannot rebuild the unit list ({e})"]
    got = {}
    for k in range(n):
        keys = {(u["cond_id"], int(u["month"]), int(u["block"]))
                for u in rc.partition(units, k, n)}
        got[k] = keys
    for a in doc.get("assignment") or []:
        if not isinstance(a, dict) or not _is_int(a.get("k")) or a["k"] not in got:
            continue                       # already named by the record checks
        keys = sorted([list(sig) for sig in got[a["k"]]])
        want = (len(keys), assignment_digest(keys))
        if (a.get("n_units"), a.get("units_sha256")) != want:
            problems.append(
                f"{tag}: recorded assignment for worker {a['k']} "
                f"({a.get('n_units')} units, digest "
                f"{str(a.get('units_sha256'))[:16]}...) != the partition "
                f"recomputed from the snapshot ({want[0]} units, digest "
                f"{want[1][:16]}...)")
    return got, problems


def existing_launch_record_problems(out_root, man):
    """Every launch record on disk: readable, structurally valid, its
    assignment consistent with its snapshot, and its stamp registered in
    config_history.  Runs (pre-R7d) launches without records are not judged —
    see README_runner."""
    problems = []
    stamps = set(rc.launch_stamps(man.get("config_history", []))[0])
    for stamp in list_launch_stamps(out_root):
        doc, rprobs = read_launch_record(out_root, stamp)
        problems += rprobs
        if doc is None:
            continue
        problems += launch_record_problems(out_root, stamp, doc)
        _assign, aproblems = launch_assignment(out_root, doc)
        problems += aproblems
        if stamp not in stamps:
            problems.append(f"launch record launch_{stamp}.json: its stamp is "
                            "not registered in config_history (a worker "
                            "wrote under an unregistered launch)")
    return problems


# ------------------------------------------------- history association (R7d #5)
def history_problems(out_root, man):
    """Cross-checks between config_history entries, their snapshots, the env
    logs' internal launch numbers and the current manifest:
      - every entry's snapshot parses and its n_blocks equals the entry's,
        its months equal the manifest's (months are fixed), and its selected
        condition set equals the entry's cond_ids;
      - entries only grow over time (n_blocks non-decreasing, conditions
        never dropped) and the last entry agrees with the current manifest;
      - every (launch, worker) env log carries the launch its file name
        claims (checked per attributed pair in env_log_problems)."""
    problems = []
    hist = man.get("config_history") or []
    prev_nb, prev_cids = None, None
    for i, e in enumerate(hist):
        tag = f"config_history[{i}] ({str(e.get('config_snapshot'))[:32]!r})"
        nb, cids = e.get("n_blocks"), e.get("cond_ids")
        if not _is_int(nb):
            problems.append(f"{tag}: n_blocks {nb!r} is not an integer")
            nb = None
        if not isinstance(cids, list) \
                or not all(isinstance(c, str) for c in cids):
            problems.append(f"{tag}: cond_ids {cids!r} is not a list of "
                            "strings")
            cids = None
        snap = os.path.join(out_root, "configs",
                            str(e.get("config_snapshot") or ""))
        cfg = None
        if not os.path.exists(snap):
            problems.append(f"{tag}: snapshot is missing ({snap})")
        else:
            try:
                cfg = rc.load_config(snap)
            except Exception as ex:
                problems.append(f"{tag}: snapshot does not parse as a config "
                                f"({ex})")
        if cfg is not None:
            if nb is not None and cfg.get("n_blocks") != nb:
                problems.append(f"{tag}: snapshot n_blocks {cfg['n_blocks']} "
                                f"!= the entry's n_blocks {nb}")
            if list(cfg.get("months") or []) != list(man.get("months") or []):
                problems.append(f"{tag}: snapshot months "
                                f"{cfg.get('months')!r} != the manifest's "
                                f"{man.get('months')!r} (months are fixed)")
            if cids is not None:
                scids, sprob = snapshot_cond_ids(cfg)
                if scids is None:
                    problems.append(f"{tag}: {sprob}")
                elif sorted(scids) != sorted(cids):
                    problems.append(f"{tag}: the snapshot selects {scids!r} "
                                    f"but the entry records {sorted(cids)!r}")
        if prev_nb is not None and nb is not None and nb < prev_nb:
            problems.append(f"{tag}: n_blocks may only grow over launches "
                            f"({prev_nb} -> {nb})")
        if prev_cids is not None and cids is not None:
            dropped = sorted(set(prev_cids) - set(cids))
            if dropped:
                problems.append(f"{tag}: conditions may only be added over "
                                f"launches; {dropped} disappeared since the "
                                f"previous launch")
        prev_nb, prev_cids = nb, cids
    if hist:
        e = hist[-1]
        tag = f"config_history[-1] ({str(e.get('config_snapshot'))[:32]!r})"
        if _is_int(e.get("n_blocks")) \
                and e["n_blocks"] != man.get("n_blocks"):
            problems.append(f"{tag}: entry n_blocks {e['n_blocks']} != the "
                            f"current manifest's {man.get('n_blocks')}")
        man_cids = sorted({str(c.get("cond_id")) for c in
                           man.get("conditions") or []})
        if isinstance(e.get("cond_ids"), list) \
                and sorted(e["cond_ids"]) != man_cids:
            problems.append(f"{tag}: entry cond_ids differ from the current "
                            f"manifest's condition set")
    return problems


def env_log_problems(out_root, config_history, launch_workers,
                     identity_sha256):
    """rc.env_log_problems plus the R7d #5 rule: the env log's internal
    launch_utc must equal the launch its file name claims.  Message wording
    of the shared rules is kept identical to the frozen checker."""
    stamps, problems = rc.launch_stamps(config_history)
    for stamp, w in sorted(launch_workers, key=lambda x: (str(x[0]), x[1])):
        p = os.path.join(out_root, "logs", f"env_{stamp}_w{w}.json")
        if not os.path.exists(p):
            problems.append(f"env log missing for launch {stamp} worker {w} "
                            f"(it wrote units in that launch): {p}")
            continue
        try:
            with open(p, "r") as f:
                info = json.load(f)
            if not isinstance(info, dict):
                raise ValueError("not an object")
        except Exception as e:
            problems.append(f"env log for launch {stamp} worker {w} is not "
                            f"readable JSON ({e})")
            continue
        if identity_sha256 is not None \
                and info.get("identity_sha256") != identity_sha256:
            problems.append(f"env log for launch {stamp} worker {w}: "
                            f"identity_sha256 "
                            f"{str(info.get('identity_sha256'))[:16]!r}... is "
                            f"not this run's {identity_sha256[:16]!r}...")
        want = stamps.get(stamp, {}).get("config_sha256")
        if info.get("config_sha256") != want:
            problems.append(f"env log for launch {stamp} worker {w}: "
                            f"config_sha256 "
                            f"{str(info.get('config_sha256'))[:16]!r}... is "
                            f"not the launch's registered snapshot sha "
                            f"{str(want)[:16]!r}...")
        if info.get("launch_utc") != stamp:
            problems.append(f"env log for launch {stamp} worker {w}: internal "
                            f"launch_utc {info.get('launch_utc')!r} does not "
                            f"match the launch its file name claims ({stamp})")
    return problems


def _unit_config_sha256(path):
    """Only the config_sha256 member of one unit npz (lazy zip read)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "config_sha256" not in z.files:
                return None
            return str(z["config_sha256"])
    except Exception:
        return None


def unit_config_attribution_problems(out_root, valid_sigs, config_history):
    """R7d #5: a unit is written by the launch the progress log attributes it
    to, so its config_sha256 must be that launch's snapshot sha (a unit that
    claims another launch's snapshot while being attributed to this one is
    not the unit that launch produced)."""
    stamps, _problems = rc.launch_stamps(config_history)
    sha_by_stamp = {stamp: e.get("config_sha256")
                    for stamp, e in stamps.items()}
    attributed = {}
    for rec in rc._read_progress_done(out_root):
        w = rec.get("worker")
        launch = rec.get("launch_utc")
        sig = (str(rec.get("cond_id")), rec.get("month"), rec.get("block"))
        if launch not in stamps or not _is_int(w):
            continue
        if not all(_is_int(v) for v in sig[1:]):
            continue
        attributed.setdefault(sig, set()).add(launch)
    problems = []
    for cid, month, block in sorted(valid_sigs):
        p = rc.unit_path(out_root, cid, month, block)
        cs = _unit_config_sha256(p)
        if cs is None:
            problems.append(f"unit {cid}/m{month:02d}/b{block:03d}: its "
                            "config_sha256 cannot be read")
            continue
        for launch in sorted(attributed.get((cid, month, block), ())):
            want = sha_by_stamp.get(launch)
            if want is not None and cs != want:
                problems.append(
                    f"unit {cid}/m{month:02d}/b{block:03d} carries "
                    f"config_sha256 {cs[:16]}... but the progress log "
                    f"attributes it to launch {launch}, whose snapshot "
                    f"hashes to {str(want)[:16]}...")
    return problems


# ------------------------------------------- condition-audit type gate (R7d #3)
def condition_audit_problems(raw, identity_sha256, conds_by_id, required,
                             scratch_dir):
    """rc.condition_audit_problems over a pre-read byte buffer, with a type
    gate in front: a line whose worker / cond_id is not an integer / string
    (worker=[], cond_id=[]) is a NAMED problem and is withheld from the
    frozen checker, which would otherwise raise an uncontrolled TypeError.
    The kept lines go through a scratch snapshot under scratch_dir (one
    read; see also watch_run._audit_readable_lines for the torn-tail rule)."""
    lines = raw.decode("utf-8", "replace").split("\n")
    ends_nl = not raw or raw.endswith(b"\n")
    problems, keep = [], []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            ok = isinstance(rec, dict)
        except Exception:
            ok = False
        if ok:
            w, cid = rec.get("worker"), rec.get("cond_id")
            if not _is_int(w) or not isinstance(cid, str):
                problems.append(
                    f"condition_audit.jsonl line {i + 1}: worker {w!r} / "
                    f"cond_id {cid!r} is malformed (need an integer worker "
                    "and a string cond_id)")
                continue
        keep.append(line)
    body = "".join(l + "\n" for l in keep)
    if keep and not ends_nl:
        body = body.rstrip("\n")           # keep the trailing-fragment signal
    os.makedirs(scratch_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_audit_gate_",
                                     dir=scratch_dir) as scratch:
        sp = os.path.join(scratch, "condition_audit.jsonl")
        with open(sp, "wb") as f:
            f.write(body.encode("utf-8"))
        problems += rc.condition_audit_problems(scratch, identity_sha256,
                                                conds_by_id, required)
    return problems


# -------------------------------------------------- zero / base bytes (R7d #12)
def bitwise_equal(a, b):
    """True only when the two arrays agree dtype-for-dtype, shape-for-shape
    and byte-for-byte — np.array_equal would call +0.0 and -0.0 (and equal
    NaNs) equal, which is not the bitwise identity the zero rule promises."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.ascontiguousarray(a).tobytes() \
        == np.ascontiguousarray(b).tobytes()


def zero_base_byte_problems(out_root, zero_conds, months, n_blocks):
    """Full byte-level comparison of every expected zero/base (month, block)
    pair — the final-acceptance form of the zero rule (a missing side stays a
    unit-count problem).  Returns (problems, pairs compared, pairs waiting
    for their other side)."""
    problems, compared, waiting = [], 0, 0
    for zc in zero_conds:
        for m in months:
            for b in range(n_blocks):
                zp = rc.unit_path(out_root, zc, m, b)
                bp = rc.unit_path(out_root, "base", m, b)
                if not os.path.exists(zp) or not os.path.exists(bp):
                    if os.path.exists(zp) or os.path.exists(bp):
                        waiting += 1
                    continue
                try:
                    zf = rc.read_unit(zp)["fields"]
                    bf = rc.read_unit(bp)["fields"]
                except Exception as e:
                    problems.append(f"zero/base pair m{m:02d}/b{b:03d} cannot "
                                    f"be read ({e})")
                    continue
                compared += 1
                if not bitwise_equal(zf, bf):
                    problems.append(
                        f"zero unit {zc}/m{m:02d}/b{b:03d} is not bitwise "
                        f"identical to the base unit m{m:02d}/b{b:03d} "
                        f"(shape {zf.shape} vs {bf.shape}, dtype {zf.dtype} "
                        f"vs {bf.dtype})")
    return problems, compared, waiting


# ------------------------------------------------ latent capture records (#7)
# R7e #7: the cBottle-3D latent SPECIFICATION every latent_capture record
# must equal item by item (not merely agree with the other records):
#   dtype  "float32"
#   shape  [block_size, 45, 1, rc.N_HPX]
#          45 latent channels x 1 time step x the 49,152 HEALPix pixels of
#          the nside-64 grid (rc.N_HPX)
# The stage-1 records are exactly this — see
# tests/fixtures_r7e/main_v2_progress_w0_line1.jsonl (float32,
# [4, 45, 1, 49152]).
CBOTTLE3D_LATENT_SPEC = ("float32", (45, 1, rc.N_HPX))
# The ACTIVE spec the monitoring callers judge by (looked up at call time,
# so a non-cBottle test model can substitute its own: shape =
# [block_size] + shape_tail; a record-checking call with spec=None keeps
# the consensus-only mode of the pre-R7e checker).
LATENT_SPEC = CBOTTLE3D_LATENT_SPEC
def _progress_streams(out_root):
    """[(worker index, [records in file order])] over logs/progress_w*.jsonl;
    torn lines skipped; one file per worker so file order is time order."""
    out = []
    for pf in sorted(glob.glob(os.path.join(out_root, "logs",
                                            "progress_w*.jsonl"))):
        m = re.fullmatch(r"progress_w(\d+)\.jsonl", os.path.basename(pf))
        if m is None:
            continue
        recs = []
        try:
            with open(pf, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue             # torn progress line
                    if isinstance(rec, dict):
                        recs.append(rec)
        except OSError:
            continue
        out.append((int(m.group(1)), recs))
    return out


def progress_writers(out_root, launch=None):
    """{(launch_utc, worker)} with progress done-lines — all launches, or one
    launch when given (the watchdog's during-run presence requirement)."""
    out = set()
    for w, recs in _progress_streams(out_root):
        for rec in recs:
            if launch is not None and rec.get("launch_utc") != launch:
                continue
            if rec.get("event") is None and "cond_id" in rec:
                out.add((rec.get("launch_utc"), w))
    return out


def latent_capture_problems(out_root, seed_base, block_size, conds_by_id,
                            required=None, spec=False):
    """R7d #7 + R7e #7, the latent-capture record check:
      - every (launch, worker) in `required` (default: every writer of done
        lines) must have a latent_capture record, and it must be for the
        FIRST unit that (launch, worker) sampled per the progress-log order;
      - every record (any launch) carries the full schema: dtype, full shape
        (>= 2 positive dims, first == block_size), block_size distinct 64-hex
        per-sample hashes, a 64-hex batch hash, seeds equal to the unit's,
        and a unit key naming a known condition;
      - R7e #7: every record must ALSO equal the model latent spec item by
        item — dtype and the FULL shape, independently of what the other
        records say (`spec=False` resolves the active LATENT_SPEC, the
        cBottle-3D spec in production; `spec=None` keeps the consensus-only
        mode for a non-cBottle test model);
      - dtype and shape agree across all records, and the same (month, block)
        seeds produce the SAME per-sample and batch hashes in every record —
        across workers and across launches."""
    if spec is False:
        spec = LATENT_SPEC
    if required is None:
        required = progress_writers(out_root)
    streams = dict(_progress_streams(out_root))
    events, first_unit, problems = {}, {}, []
    order = {}                              # (launch, w) -> unit-naming recs
    for w, recs in streams.items():
        for rec in recs:
            launch = rec.get("launch_utc")
            key = (launch, w)
            cid = rec.get("cond_id")
            if rec.get("event") is None and "cond_id" in rec:
                if isinstance(cid, str) and _is_int(rec.get("month")) \
                        and _is_int(rec.get("block")):
                    order.setdefault(key, []).append(("done", cid,
                                                      rec["month"],
                                                      rec["block"]))
                continue
            if rec.get("event") != "latent_capture":
                continue
            if not isinstance(cid, str) or not _is_int(rec.get("month")) \
                    or not _is_int(rec.get("block")):
                problems.append(f"launch {launch} worker {w} latent_capture: "
                                f"unit key {cid!r}/m{rec.get('month')!r}/"
                                f"b{rec.get('block')!r} is malformed")
                continue
            order.setdefault(key, []).append(("capture", cid, rec["month"],
                                              rec["block"]))
            events.setdefault(key, []).append(rec)
    for launch, w in sorted(required, key=lambda x: (str(x[0]), x[1])):
        seq = order.get((launch, w), [])
        caps = [s for s in seq if s[0] == "capture"]
        dones = [s for s in seq if s[0] == "done"]
        if not caps:
            problems.append(f"launch {launch} worker {w} sampled units but "
                            "its progress log has no latent_capture record "
                            "for its first sampled unit")
            continue
        if seq[0][0] != "capture":
            problems.append(f"launch {launch} worker {w} latent_capture: the "
                            f"record is not the first unit this launch "
                            f"sampled (the progress log names "
                            f"{seq[0][1]}/m{seq[0][2]:02d}/b{seq[0][3]:03d} "
                            f"first)")
        elif dones and (caps[0][1], caps[0][2], caps[0][3]) != dones[0][1:]:
            problems.append(f"launch {launch} worker {w} latent_capture "
                            f"({caps[0][1]}/m{caps[0][2]:02d}/"
                            f"b{caps[0][3]:03d}) is not the first sampled "
                            f"unit the progress log names "
                            f"({dones[0][1]}/m{dones[0][2]:02d}/"
                            f"b{dones[0][3]:03d})")
    shapes, dtypes, by_seed = set(), set(), {}
    for (launch, w), group in sorted(events.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        for e in group:
            cid, month, block = e["cond_id"], e["month"], e["block"]
            tag = f"launch {launch} worker {w} latent_capture " \
                  f"({cid} m{month:02d} b{block:03d})"
            if conds_by_id and cid not in conds_by_id:
                problems.append(f"{tag}: unknown cond_id {cid!r}")
            shape = e.get("latent_shape")
            if not isinstance(shape, list) or len(shape) < 2 \
                    or not all(_is_int(d) and d > 0 for d in shape):
                problems.append(f"{tag}: latent_shape {shape!r} is not the "
                                "full shape (a list of >= 2 positive dims)")
            else:
                if shape[0] != block_size:
                    problems.append(f"{tag}: latent_shape {shape} does not "
                                    f"start with the block size {block_size}")
                elif spec is not None \
                        and tuple(shape) != (block_size,) + tuple(spec[1]):
                    problems.append(f"{tag}: latent_shape {shape} does not "
                                    f"equal the model spec shape "
                                    f"{[block_size] + list(spec[1])}")
                shapes.add(tuple(shape))
            dtype = e.get("latent_dtype")
            if not isinstance(dtype, str) or not dtype:
                problems.append(f"{tag}: latent_dtype {dtype!r} is not a "
                                "nonempty string")
            else:
                if spec is not None and dtype != spec[0]:
                    problems.append(f"{tag}: latent_dtype {dtype!r} does not "
                                    f"equal the model spec {spec[0]!r}")
                dtypes.add(dtype)
            ps = e.get("latent_per_sample_sha256")
            if not isinstance(ps, list) or len(ps) != block_size \
                    or not all(isinstance(h, str) and _HEX64.match(h)
                               for h in ps) or len(set(ps)) != block_size:
                problems.append(f"{tag}: latent_per_sample_sha256 is not "
                                f"{block_size} distinct 64-hex hashes")
                ps = None
            sha = e.get("latent_sha256")
            if not isinstance(sha, str) or not _HEX64.match(sha):
                problems.append(f"{tag}: latent_sha256 is not a 64-hex hash")
            want = rc.unit_seeds(seed_base, month, block, block_size).tolist()
            if e.get("seeds") != want:
                problems.append(f"{tag}: recorded seeds {e.get('seeds')!r} != "
                                f"the unit's seeds {want}")
            if ps is not None and isinstance(sha, str):
                prev = by_seed.setdefault((month, block), (tuple(ps), sha))
                if prev != (tuple(ps), sha):
                    problems.append(
                        f"latent_capture for (month {month:02d}, block "
                        f"{block:03d}): the same seeds produced different "
                        f"latent hashes in different records "
                        f"({prev[0][0][:16]}... vs {ps[0][:16]}...); "
                        "per-sample hashes must agree across workers and "
                        "launches")
    if len(shapes) > 1:
        problems.append(f"latent_capture records disagree on the latent "
                        f"shape: {sorted(shapes)}")
    if len(dtypes) > 1:
        problems.append(f"latent_capture records disagree on the latent "
                        f"dtype: {sorted(dtypes)}")
    return problems


# ------------------------------------------- during-run evidence gaps (R7d #4)
def cached_sha256(path, cache):
    """The sha256 of a file, cached by (mtime_ns, size): an unchanged file is
    never re-read (R7e #4's every-cycle file checks stay cheap).  `cache` is
    the watchdog's long-lived {path: (stat key, digest)} dict."""
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    hit = cache.get(path)
    if hit is not None and hit[0] == key:
        return hit[1]
    digest = rc.sha256_file(path)
    cache[path] = (key, digest)
    return digest


def run_file_problems(out_root, doc, cache):
    """R7e #4: the CURRENT launch's required files, judged every cycle —
      - its config snapshot exists and still hashes to the recorded
        config_sha256 (the hash memoised on the file's (mtime, size));
      - time_table.json exists and verifies against the SNAPSHOT through the
        frozen runner_core checker (time_seed / months / n_blocks);
      - the per-worker assignment recomputed from the snapshot: its problems
        propagate instead of being discarded, and a vanished snapshot is
        named as making the assignment uncomputable.
    The whole verdict is memoised on the (snapshot, time table) stat keys +
    the recorded sha, so an unchanged pair of files costs nothing on the
    next cycle."""
    if not isinstance(doc, dict):
        return []
    launch = doc.get("launch_utc")
    tag = f"launch {launch}"
    snap = os.path.join(out_root, "configs",
                        str(doc.get("config_snapshot") or ""))
    ttp = os.path.join(out_root, "time_table.json")

    def stat_key(path):
        try:
            st = os.stat(path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    key = (stat_key(snap), stat_key(ttp), doc.get("config_sha256"))
    hit = cache.get("run_files")
    if hit is not None and hit[0] == key:
        return list(hit[1])
    problems = []
    if not os.path.exists(snap):
        problems.append(f"{tag}: its config snapshot {snap} is missing")
        problems.append(f"{tag}: the per-worker assignment cannot be "
                        "recomputed (the snapshot is missing)")
    else:
        got = cached_sha256(snap, cache)
        if got != doc.get("config_sha256"):
            problems.append(f"{tag}: snapshot sha256 {str(got)[:16]}... does "
                            "not equal the recorded config_sha256 "
                            f"{str(doc.get('config_sha256'))[:16]}...")
        else:
            try:
                scfg = rc.load_config(snap)
            except Exception as e:
                problems.append(f"{tag}: the snapshot does not parse as a "
                                f"config ({e})")
                scfg = None
            if scfg is not None:
                if not os.path.exists(ttp):
                    problems.append("time_table.json is missing (required "
                                    "during the run)")
                else:
                    ok, reason = rc.verify_time_table_file(
                        ttp, scfg["time_seed"], scfg["months"],
                        scfg["n_blocks"])
                    if not ok:
                        problems.append(f"time_table.json: {reason}")
    _assign, aproblems = launch_assignment(out_root, doc)
    problems += aproblems
    cache["run_files"] = (key, list(problems))
    return problems


def _launch_epoch(doc):
    epoch = doc.get("epoch")
    if isinstance(epoch, (int, float)) and not isinstance(epoch, bool) \
            and -sys.float_info.max <= epoch <= sys.float_info.max:
        return float(epoch)
    return _utc_epoch(doc.get("utc"))


def audit_pairs(out_root):
    """{(cond_id, worker)} of the type-gated, parseable audit lines."""
    try:
        with open(os.path.join(out_root, "condition_audit.jsonl"), "rb") as f:
            raw = f.read()
    except OSError:
        return set()
    out = set()
    for line in raw.decode("utf-8", "replace").split("\n"):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        w, cid = rec.get("worker"), rec.get("cond_id")
        if _is_int(w) and isinstance(cid, str):
            out.add((cid, w))
    return out


def _env_one_problem(out_root, stamp, w, snapshot_sha, identity_sha256):
    """The env-log problems of ONE (launch, worker) pair (R7d #4 checks the
    log the first time the watchdog sees that worker's completed unit)."""
    return env_log_problems(out_root,
                            [{"config_snapshot": f"config_{stamp}.json",
                              "config_sha256": snapshot_sha}],
                            [(stamp, w)], identity_sha256)


def evidence_gaps(out_root, doc, man, validated=None):
    """(gaps, info) for the CURRENT launch (R7d #4): a pure one-moment
    snapshot — the watchdog compares consecutive snapshots for the bounded
    retry.  A gap is named when
      - a unit completed by this launch (mtime after the launch record; the
        worker writes the file before its done line, hence the retry) has no
        done line in this launch's progress log;
      - a (cond, worker) with done lines has no condition-audit line (the
        audit line is written BEFORE the unit, so no race);
      - a worker with done lines has no env log bound to this launch (the
        worker only warns when it cannot write one — this is where that is
        caught);
      - a done line names a unit outside the assignment recorded for that
        worker in the launch record.
    R7e #4: the on-disk units' evidence is judged for EVERY launch during
    the run, not only at the final completeness pass —
      - every (launch, worker) with done lines (all launches) must have its
        bound env log (internal launch_utc, identity, snapshot sha);
      - `validated` is the watchdog's {unit path: (mtime, ok)} map: a unit
        that validated OK earlier and has LOST its progress-log attribution
        (its done line is gone) is a gap."""
    launch = doc.get("launch_utc")
    gaps = []
    done = {}
    done_all = {}
    by_worker = {}
    for w, recs in _progress_streams(out_root):
        for rec in recs:
            if rec.get("event") is not None or "cond_id" not in rec:
                continue
            cid, m, b = rec.get("cond_id"), rec.get("month"), rec.get("block")
            if isinstance(cid, str) and _is_int(m) and _is_int(b):
                done_all[(cid, m, b)] = w
            if rec.get("launch_utc") != launch:
                continue
            if isinstance(cid, str) and _is_int(m) and _is_int(b):
                done[(cid, m, b)] = w
                by_worker.setdefault(w, set()).add((cid, m, b))
    new_units = []
    start = _launch_epoch(doc)
    if start is not None:
        for p in glob.glob(os.path.join(out_root, "units", "*", "m*",
                                        "b*.npz")):
            m = re.fullmatch(r"units[/\\](.+)[/\\]m(\d+)[/\\]b(\d+)\.npz",
                             os.path.relpath(p, out_root))
            if m is None:
                continue
            try:
                if os.path.getmtime(p) > start:
                    new_units.append(((m.group(1), int(m.group(2)),
                                       int(m.group(3))), p))
            except OSError:
                continue
    for sig, _p in sorted(new_units):
        if sig not in done:
            gaps.append(f"launch {launch}: unit {sig[0]}/m{sig[1]:02d}/"
                        f"b{sig[2]:03d} was completed by this launch (mtime "
                        "after the launch record) but has no done line in "
                        "its progress log")
    pairs = audit_pairs(out_root)
    for w in sorted(by_worker):
        for cid in sorted({s[0] for s in by_worker[w]}):
            if (cid, w) not in pairs:
                gaps.append(f"launch {launch}: (cond {cid}, worker {w}) "
                            "completed units but condition_audit.jsonl has "
                            "no line for it")
    identity = man.get("identity_sha256") if isinstance(man, dict) else None
    for w in sorted(by_worker):
        for prob in _env_one_problem(out_root, launch, w,
                                     doc.get("config_sha256"), identity):
            gaps.append(f"launch {launch}: {prob}")
    assign, _aproblems = launch_assignment(out_root, doc)
    if assign:
        for w, sigs in sorted(by_worker.items()):
            for sig in sorted(sigs - assign.get(w, set())):
                gaps.append(f"launch {launch}: worker {w} recorded "
                            f"{sig[0]}/m{sig[1]:02d}/b{sig[2]:03d}, which is "
                            "outside the assignment recorded for it in the "
                            "launch record")
    # R7e #4: every writer of done lines in ANY launch needs its bound env
    # log during the run too (the historical evidence of on-disk units), not
    # only at the final completeness pass.
    history = man.get("config_history", []) if isinstance(man, dict) else []
    identity = man.get("identity_sha256") if isinstance(man, dict) else None
    for prob in env_log_problems(out_root, history,
                                 progress_writers(out_root), identity):
        gaps.append(prob)
    # R7e #4: a unit that validated OK earlier and has since lost its
    # progress-log attribution (done line gone) is missing evidence.
    if validated:
        for p in sorted(validated):
            if not validated[p][1]:
                continue
            m = re.fullmatch(r"units[/\\](.+)[/\\]m(\d+)[/\\]b(\d+)\.npz",
                             os.path.relpath(p, out_root))
            if m is None:
                continue
            sig = (m.group(1), int(m.group(2)), int(m.group(3)))
            if sig not in done_all:
                gaps.append(f"validated unit {sig[0]}/m{sig[1]:02d}/"
                            f"b{sig[2]:03d} lost its progress-log attribution "
                            "(no done line in any launch's progress log)")
    return gaps, {"new_units": len(new_units), "done": len(done),
                  "workers": sorted(by_worker)}
