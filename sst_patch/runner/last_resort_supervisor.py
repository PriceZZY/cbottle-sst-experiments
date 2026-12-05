#!/usr/bin/env python3
"""Independent last-resort supervision for one launch.

The binding comes only from --out-root and --launch.  This module never
reads a launch record or config snapshot, so damaged run metadata cannot
redirect cleanup.  It does read launch-bound terminal records as evidence,
but a record never replaces a fresh process-table check.
"""
from __future__ import annotations

import argparse
import datetime as dt
import errno
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

DEFAULT_PID_MAX = 4194304
TERM_WAIT_S = 60.0
KILL_CONFIRM_S = 10.0
STAMP_RE = re.compile(r"^\d{8}T\d{6}Z$")

WORKER_OPTIONS = {
    "--config": True,
    "--worker": True,
    "--n-workers": True,
    "--dry-run": False,
    "--write-geometry": True,
    "--launch-utc": True,
    "--verify-latents": False,
    "--save-npz": True,
}
MONITOR_OPTIONS = {
    "--config": True,
    "--interval": True,
    "--launch": True,
    "--guard": False,
    "--stale": True,
    "--guard-interval": True,
}


class ProcessTable(dict):
    """A process table plus whether every visible PID was readable."""

    def __init__(self, *args, query_errors=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_errors = list(query_errors or [])

    @property
    def complete(self):
        return not self.query_errors


def platform_pid_max():
    """Linux pid_max, or a conservative bound when it cannot be read."""
    try:
        with open("/proc/sys/kernel/pid_max", "r") as f:
            value = int(f.read().strip())
        if 2 <= value <= 2147483647:
            return value
    except (OSError, ValueError):
        pass
    return DEFAULT_PID_MAX


def valid_pid(value):
    return (isinstance(value, int) and not isinstance(value, bool)
            and 1 < value <= platform_pid_max())


def _proc_state(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except FileNotFoundError:
        return "X"
    except OSError:
        return "?"
    end = data.rfind(b")")
    if end < 0:
        return "?"
    return data[end + 2:end + 3].decode("ascii", "replace")


def probe_pid(pid):
    """Return alive, exited, or unknown; errors never mean confirmed exit."""
    if not valid_pid(pid):
        return "unknown"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "exited"
    except PermissionError:
        return "unknown"
    except OSError as exc:
        return "exited" if exc.errno == errno.ESRCH else "unknown"
    except (OverflowError, ValueError):
        return "unknown"
    if os.path.isdir("/proc"):
        proc_state = _proc_state(pid)
        if proc_state in ("X", "Z"):
            return "exited"
        if proc_state == "?":
            return "unknown"
    try:
        waited, _status = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            return "exited"
    except OSError:
        pass
    return "alive"


def normalize_argv(command):
    if isinstance(command, (list, tuple)) \
            and all(isinstance(arg, str) for arg in command):
        return list(command)
    if isinstance(command, str):
        try:
            return shlex.split(command)
        except ValueError:
            return None
    return None


def parse_cli_options(command, program, option_spec, unique_options=()):
    """Parse one supported CLI exactly as ``argparse`` sees long options.

    Both ``--option value`` and ``--option=value`` are accepted, and a
    unique prefix resolves to its full option name.  Unknown or ambiguous
    options and malformed values return ``None``.  Options named in
    ``unique_options`` must occur exactly once; other repeats retain
    argparse's last-value-wins behavior.
    """
    argv = normalize_argv(command)
    if not argv:
        return None
    positions = [i for i, arg in enumerate(argv)
                 if os.path.basename(arg) == program]
    if len(positions) != 1:
        return None
    values = {}
    i = positions[0] + 1
    while i < len(argv):
        token = argv[i]
        if token == "--" or not token.startswith("--"):
            return None
        key, separator, attached = token.partition("=")
        if key in option_spec:
            resolved = key
        else:
            matches = [name for name in option_spec if name.startswith(key)]
            if len(matches) != 1:
                return None
            resolved = matches[0]
        if resolved in values and resolved in unique_options:
            return None
        takes_value = option_spec[resolved]
        if takes_value:
            if separator:
                value = attached
            else:
                i += 1
                if i >= len(argv):
                    return None
                value = argv[i]
                if value.startswith("--"):
                    return None
            values[resolved] = value
        else:
            if separator:
                return None
            values[resolved] = True
        i += 1
    return values


def canonical_snapshot(out_root, launch):
    return os.path.abspath(os.path.join(
        os.path.abspath(out_root), "configs", f"config_{launch}.json"))


def cmdline_names_worker(command, out_root, launch):
    """Match the worker CLI's effective identity without ambiguity."""
    values = parse_cli_options(
        command, "run_worker.py", WORKER_OPTIONS,
        unique_options=("--config", "--launch-utc"))
    if values is None:
        return False
    config = values.get("--config")
    bound_launch = values.get("--launch-utc")
    return (config is not None and os.path.abspath(config)
            == canonical_snapshot(out_root, launch)
            and bound_launch == launch)


def cmdline_names_monitor(command, out_root, launch):
    """Match every supported watchdog/guard CLI form for this launch."""
    values = parse_cli_options(
        command, "watch_run.py", MONITOR_OPTIONS,
        unique_options=("--config", "--launch"))
    if values is None:
        return False
    config = values.get("--config")
    bound_launch = values.get("--launch")
    if config is None:
        return False
    if bound_launch is None:
        match = re.fullmatch(r"config_(\d{8}T\d{6}Z)\.json",
                             os.path.basename(os.path.abspath(config)))
        bound_launch = match.group(1) if match else None
    return (config is not None and os.path.abspath(config)
            == canonical_snapshot(out_root, launch)
            and bound_launch == launch)


def pid_cmdline(pid):
    """Read one PID's argv; disappearance is ``None``, other errors raise."""
    if not valid_pid(pid):
        raise OSError(f"pid {pid!r} is outside the safe platform range")
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError as exc:
            if isinstance(exc, (FileNotFoundError, ProcessLookupError)) \
                    or exc.errno in (errno.ENOENT, errno.ESRCH):
                return None
            raise
        if not raw:
            return None
        return [part.decode("utf-8", "replace")
                for part in raw.rstrip(b"\0").split(b"\0")]
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="], capture_output=True,
        text=True, timeout=15)
    if result.returncode:
        if result.returncode == 1 and not result.stdout.strip():
            return None
        raise OSError(f"pid {pid} command query failed "
                      f"(rc={result.returncode}): {result.stderr.strip()[:120]}")
    return normalize_argv(result.stdout.strip())


def enumerate_cmdlines():
    """Return a process table that records non-race per-PID read failures."""
    found = ProcessTable()
    if os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/cmdline", "rb") as f:
                    raw = f.read()
            except OSError as exc:
                if isinstance(exc, (FileNotFoundError, ProcessLookupError)) \
                        or exc.errno in (errno.ENOENT, errno.ESRCH):
                    continue
                found.query_errors.append(
                    f"pid {name} cmdline query failed "
                    f"({type(exc).__name__}: {exc})")
                continue
            if raw:
                found[int(name)] = [part.decode("utf-8", "replace")
                                    for part in raw.rstrip(b"\0").split(b"\0")]
        return found
    result = subprocess.run(
        ["ps", "-e", "-o", "pid=", "-o", "args="], capture_output=True,
        text=True, timeout=60)
    if result.returncode:
        raise OSError(f"process-table query failed (rc={result.returncode}): "
                      f"{result.stderr.strip()[:120]}")
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) == 2 and fields[0].isdigit():
            argv = normalize_argv(fields[1])
            if argv:
                found[int(fields[0])] = argv
    return found


def terminal_records(out_root, launch):
    """Return launch-bound records and every terminal record not readable.

    An unreadable/non-object record cannot safely be assigned to any launch,
    so callers must treat the second result as an out-root-wide unresolved
    state rather than filtering it by ``launch``.
    """
    records = []
    unreadable = []
    logs = os.path.join(out_root, "logs")
    for pattern in ("watchdog_done_*.json", "watchdog_stop_*.json",
                    "guard_stop_*.json", "supervisor_stop_*.json"):
        for path in sorted(glob.glob(os.path.join(logs, pattern))):
            try:
                with open(path, "r") as f:
                    doc = json.load(f)
            except Exception as exc:
                unreadable.append((path, f"{type(exc).__name__}: {exc}"))
                continue
            if not isinstance(doc, dict):
                unreadable.append(
                    (path, f"not a JSON object ({type(doc).__name__})"))
                continue
            if doc.get("launch") == launch:
                records.append((path, doc))
    return records, unreadable


def terminal_record_problems(path, doc):
    """Return reasons why a launch-bound record cannot permit stand-down."""
    name = os.path.basename(path)
    problems = []
    if name.startswith("watchdog_done_"):
        required_true = ("run_complete", "expected_workers_all_exited")
    elif name.startswith(("watchdog_stop_", "guard_stop_")):
        required_true = ("expected_workers_all_exited",)
    elif name.startswith("supervisor_stop_"):
        required_true = ("all_workers_confirmed_exited",)
    else:
        return ["unrecognised terminal-record kind"]

    for field in required_true:
        if doc.get(field) is not True:
            problems.append(f"{field} is not true")
    if doc.get("manual_intervention_required") is True:
        problems.append("manual_intervention_required is true")

    for field in ("expected_workers_all_exited",
                  "all_workers_confirmed_exited",
                  "identified_workers_all_exited",
                  "signalled_pids_all_exited", "all_pids_exited"):
        if field in doc and doc[field] is False:
            problems.append(f"{field} is false")
    for field in ("query_errors", "pid_query_failures"):
        if doc.get(field):
            problems.append(f"{field} is non-empty")

    workers = doc.get("workers")
    if isinstance(workers, dict):
        for worker, item in workers.items():
            if isinstance(item, str) and item not in ("dead", "exited"):
                problems.append(
                    f"worker {worker} state {item!r} is not an explicit "
                    "exit state")
            elif isinstance(item, dict):
                state_fields = (("state", "exited"),
                                ("liveness", "exited"),
                                ("pid_state", "dead"))
                present = False
                for field, exited_value in state_fields:
                    if field in item:
                        present = True
                    if field in item and item[field] != exited_value:
                        problems.append(
                            f"worker {worker} {field} {item[field]!r} is "
                            "not an explicit exit state")
                if "confirmed_exited" in item:
                    present = True
                if "confirmed_exited" in item \
                        and item["confirmed_exited"] is not True:
                    problems.append(
                        f"worker {worker} confirmed_exited is not true")
                if not present:
                    problems.append(
                        f"worker {worker} has no explicit exit state")
            else:
                problems.append(
                    f"worker {worker} has no explicit exit state")
    return problems


def terminal_record_confirms_exit(path, doc):
    """Return whether one internally consistent record permits stand-down."""
    return not terminal_record_problems(path, doc)


def launch_epoch(launch):
    return dt.datetime.strptime(launch, "%Y%m%dT%H%M%SZ").replace(
        tzinfo=dt.timezone.utc).timestamp()


def last_heartbeat_epoch(out_root, launch):
    path = os.path.join(out_root, "logs",
                        f"watchdog_heartbeat_{launch}.json")
    try:
        return os.path.getmtime(path)
    except OSError:
        return launch_epoch(launch)


def _targets(out_root, launch, probe_fn=None):
    if probe_fn is None:
        probe_fn = probe_pid
    table = enumerate_cmdlines()
    workers = {pid: argv for pid, argv in table.items()
               if cmdline_names_worker(argv, out_root, launch)
               and probe_fn(pid) != "exited"}
    monitors = {pid: argv for pid, argv in table.items()
                if cmdline_names_monitor(argv, out_root, launch)
                and probe_fn(pid) != "exited"}
    errors = list(getattr(table, "query_errors", []))
    return workers, monitors, errors


def stop_workers(out_root, launch, initial):
    """Strictly re-identify around signals; return results and failures."""
    term, killed, failures = [], [], []
    confirmation_query_failed = False

    def confirmation_probe(pid, phase):
        nonlocal confirmation_query_failed
        state = probe_pid(pid)
        if state == "unknown":
            confirmation_query_failed = True
            failures.append(
                f"pid {pid}: liveness query was unknown {phase}")
        return state

    for pid in sorted(initial):
        try:
            fresh, _monitors, errors = _targets(
                out_root, launch,
                probe_fn=lambda target: confirmation_probe(
                    target, "during pre-SIGTERM identity confirmation"))
        except Exception as exc:
            confirmation_query_failed = True
            failures.append(f"pid {pid}: pre-TERM identity query failed "
                            f"({type(exc).__name__}: {exc})")
            continue
        if errors:
            confirmation_query_failed = True
            failures.extend(f"pid {pid}: pre-TERM {error}"
                            for error in errors)
            continue
        state = confirmation_probe(pid, "before SIGTERM")
        if pid not in fresh:
            continue
        if state != "alive":
            if state == "unknown":
                confirmation_query_failed = True
                failures.append(f"pid {pid}: liveness was unknown before "
                                "SIGTERM")
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            term.append(pid)
        except OSError as exc:
            failures.append(f"pid {pid}: SIGTERM failed "
                            f"({type(exc).__name__}: {exc})")
    deadline = time.time() + TERM_WAIT_S
    while time.time() < deadline:
        states = [confirmation_probe(pid, "after SIGTERM") for pid in term]
        if all(state == "exited" for state in states):
            break
        if not any(state == "alive" for state in states):
            break
        time.sleep(0.5)
    for pid in term:
        if confirmation_probe(pid, "before SIGKILL") != "alive":
            continue
        try:
            fresh, _monitors, errors = _targets(
                out_root, launch,
                probe_fn=lambda target: confirmation_probe(
                    target, "during pre-SIGKILL identity confirmation"))
        except Exception as exc:
            confirmation_query_failed = True
            failures.append(f"pid {pid}: pre-SIGKILL identity query failed "
                            f"({type(exc).__name__}: {exc})")
            continue
        if errors:
            confirmation_query_failed = True
            failures.extend(f"pid {pid}: pre-SIGKILL {error}"
                            for error in errors)
            continue
        if pid not in fresh:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except OSError as exc:
            failures.append(f"pid {pid}: SIGKILL failed "
                            f"({type(exc).__name__}: {exc})")
    deadline = time.time() + KILL_CONFIRM_S
    while time.time() < deadline:
        states = [confirmation_probe(
            pid, "after SIGKILL" if pid in killed
            else "during final confirmation after SIGTERM")
                  for pid in term]
        if all(state == "exited" for state in states):
            break
        if not any(state == "alive" for state in states):
            break
        time.sleep(0.2)
    final = {str(pid): {"pid": pid, "argv": initial[pid],
                        "sigtermed": pid in term,
                        "sigkilled": pid in killed,
                        "state": confirmation_probe(pid, "at final check")}
             for pid in sorted(initial)}
    for pid, item in final.items():
        if item["state"] != "exited":
            confirmation_query_failed = True
            failures.append(f"pid {pid}: final liveness is {item['state']}")
    return (final, list(dict.fromkeys(failures)),
            confirmation_query_failed)


def write_stop_record(out_root, launch, workers, reason, *, query_errors=None,
                      cleanup_errors=None,
                      unreadable_records=None,
                      all_workers_confirmed_exited=None,
                      manual_intervention_required=False):
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    if all_workers_confirmed_exited is None:
        all_workers_confirmed_exited = bool(workers) and all(
            item["state"] == "exited" for item in workers.values())
    record = {"utc": dt.datetime.now(dt.timezone.utc).strftime(
                  "%Y-%m-%dT%H:%M:%SZ"),
              "kind": "supervisor_stop", "launch": launch,
              "reason": reason, "workers": workers,
              "query_errors": list(query_errors or []),
              "cleanup_errors": list(cleanup_errors or []),
              "unreadable_records": list(unreadable_records or []),
              "manual_intervention_required":
                  bool(manual_intervention_required),
              "all_workers_confirmed_exited":
                  bool(all_workers_confirmed_exited)}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(out_root, "logs", f"supervisor_stop_{stamp}.json")
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return path


def reject_unreadable_records(out_root, launch, unreadable):
    """Record an out-root-wide unresolved terminal-record state."""
    named = [{"path": path, "reason": problem}
             for path, problem in unreadable]
    detail = "; ".join(f"{item['path']}: {item['reason']}"
                       for item in named)
    reason = ("unreadable terminal record(s) under this out_root ("
              + detail
              + "); launch ownership and exit confirmation are unknown; "
                "manual takeover is required")
    path = write_stop_record(
        out_root, launch, {}, reason, unreadable_records=named,
        all_workers_confirmed_exited=False,
        manual_intervention_required=True)
    print(f"supervisor: UNCONFIRMED launch {launch}; {reason}; record "
          f"{path}", flush=True)
    return 2


def finish_cleanup(out_root, launch, workers, reason):
    """Record a cleanup and return 1 only when every worker is confirmed."""
    final, cleanup_errors, query_failed = stop_workers(
        out_root, launch, workers)
    confirmed = (not query_failed and bool(final) and all(
        item["state"] == "exited" for item in final.values()))
    if confirmed:
        path = write_stop_record(out_root, launch, final, reason,
                                 cleanup_errors=cleanup_errors,
                                 all_workers_confirmed_exited=True)
        print(f"supervisor: STOPPED launch {launch}; record {path}",
              flush=True)
        return 1
    detail = "; ".join(cleanup_errors) or (
        "cleanup did not confirm every identified worker exited")
    manual_reason = (f"{reason}; cleanup unconfirmed: {detail}; manual "
                     "takeover is required")
    path = write_stop_record(
        out_root, launch, final, manual_reason,
        cleanup_errors=cleanup_errors, all_workers_confirmed_exited=False,
        manual_intervention_required=True)
    print(f"supervisor: UNCONFIRMED launch {launch}; {manual_reason}; "
          f"record {path}", flush=True)
    return 2


def run(out_root, launch, interval=30.0, grace=180.0, max_cycles=None,
        sleep_fn=time.sleep):
    out_root = os.path.abspath(out_root)
    cycle = 0
    while True:
        cycle += 1
        records, unreadable = terminal_records(out_root, launch)
        try:
            workers, monitors, query_errors = _targets(out_root, launch)
        except Exception as exc:
            print(f"supervisor: process-table query failed: {exc}", flush=True)
            if unreadable:
                return reject_unreadable_records(
                    out_root, launch, unreadable)
            if max_cycles is not None and cycle >= max_cycles:
                return None
            sleep_fn(interval)
            continue
        if unreadable:
            return reject_unreadable_records(out_root, launch, unreadable)
        if query_errors:
            reason = ("process-table enumeration is incomplete; cannot prove "
                      "that this launch has no worker or monitor; manual "
                      "takeover is required")
            path = write_stop_record(
                out_root, launch, {}, reason, query_errors=query_errors,
                manual_intervention_required=True)
            print(f"supervisor: UNKNOWN launch {launch}; {reason}; record "
                  f"{path}", flush=True)
            return 2
        if records and workers:
            reason = (f"terminal record(s) exist but {len(workers)} strictly "
                      "identified worker(s) remain alive")
            return finish_cleanup(out_root, launch, workers, reason)
        if records and not workers:
            confirmed = all(terminal_record_confirms_exit(path, doc)
                            for path, doc in records)
            if confirmed:
                return 0
            rejected = []
            for record_path, doc in records:
                problems = terminal_record_problems(record_path, doc)
                if problems:
                    rejected.append(f"{os.path.basename(record_path)}: "
                                    + ", ".join(problems))
            reason = ("terminal record(s) rejected ("
                      + "; ".join(rejected)
                      + "); no strictly identifiable worker remains; manual "
                        "takeover is required")
            path = write_stop_record(
                out_root, launch, {}, reason,
                manual_intervention_required=True)
            print(f"supervisor: UNCONFIRMED launch {launch}; {reason}; record "
                  f"{path}", flush=True)
            return 2
        if not workers:
            return 0
        if not monitors:
            age = time.time() - last_heartbeat_epoch(out_root, launch)
            if age > grace:
                reason = (f"{len(workers)} live worker(s), no live watchdog "
                          f"or guard, last heartbeat age {age:.0f} s exceeds "
                          f"grace {grace:g} s")
                return finish_cleanup(out_root, launch, workers, reason)
        if max_cycles is not None and cycle >= max_cycles:
            return None
        sleep_fn(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="last-resort supervisor bound only to an out-root/launch")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--launch", required=True)
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--grace", type=float, default=180.0)
    args = parser.parse_args(argv)
    if not STAMP_RE.fullmatch(args.launch):
        parser.error("--launch must have YYYYMMDDTHHMMSSZ form")
    if args.interval <= 0 or args.grace < 0:
        parser.error("--interval must be positive and --grace nonnegative")
    return run(args.out_root, args.launch, args.interval, args.grace)


if __name__ == "__main__":
    sys.exit(main())
