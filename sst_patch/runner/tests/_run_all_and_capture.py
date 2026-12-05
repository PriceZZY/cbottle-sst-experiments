"""Run every local test suite and archive each output to
tests/_test_out_<name>.txt (the project's convention for kept test
evidence).  Prints one summary line per suite."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = ["test_runner_core", "test_run_worker_mock", "test_run_checks",
          "test_watch_run", "test_inputs_audit", "test_patchlib",
          "test_sensitivity"]
rc_bad = 0
for name in SUITES:
    out = subprocess.run([sys.executable, str(HERE / f"{name}.py")],
                         capture_output=True, text=True)
    (HERE / f"_test_out_{name}.txt").write_bytes(out.stdout.encode()
                                                + out.stderr.encode())
    tail = out.stdout.strip().splitlines()[-1] if out.stdout.strip() \
        else f"(no stdout; rc={out.returncode})"
    print(f"{name}: exit={out.returncode} :: {tail}")
    rc_bad |= out.returncode
sys.exit(1 if rc_bad else 0)
