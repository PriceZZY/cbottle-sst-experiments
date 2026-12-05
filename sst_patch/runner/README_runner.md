# SST-patch ensemble runner (runner_core / run_worker / launch_workers / watch_run / run_checks) — v2.4

One page for the runner half of `INTERFACE.md` v2 (2026-09-19, after design
audit R6; revised the same day after code audits R7, R7b, final audit R7c
and rework audit R7d — the monitoring layer only: `runner_core.py` and
`run_worker.py` are byte-frozen, every new rule lives in `run_checks.py`).
The reduce/figure side is a separate card reading the same interface.
Changes from v1: sha256-stratified 6-hour time table (no golden ratio),
per-sample seeds with a reproduced sampling path (`per_sample_latents_v1`)
instead of the stock wrapper call, an immutable experiment identity, an
append-only run manifest, a pre-launch input audit, and a per-worker
condition audit.  v2.1 (R7) hardens the input audit (finite-safe metadata
checks, manifest-vs-csv geometry, unified warm/cold pair check), gates the
HEALPix geometry and ocean mask, freezes the worker against the run
manifest via an immutable config snapshot, reorders the launcher behind an
exclusive lock so refused launches change nothing, quarantines invalid
units instead of wedging resumes, fixes the condition audit to
`audit_times` with a verdict and idempotency, adds a batch-4 equivalence
check plus `--verify-latents`, and records the era5/icon channel
provenance of every stored variable.  v2.2 (R7b) makes the required
metadata explicit (per-record key lists, the patch manifest's mask sha256
mandatory, strictly integer scalar nside), reads the config bytes exactly
once (parse / hash / snapshot share one buffer, and the worker verifies
its snapshot is registered in `config_history`), checks every predictable
commit-stage rejection before any persistent write, judges the unit's
`config_sha256` (format + history membership), splits `--status` into
units-complete vs run-complete (audit parse / coverage / cross-worker
rules + env logs, nonzero exit when incomplete), repairs a truncated
condition-audit tail under an exclusive flock and backfills missing audit
lines at worker start, and verifies the latents the sampler **actually
received** via a `core_model._sample_with_latents` capture hook (first
unit + `--verify-latents --save-npz`).  v2.3 (R7c) closes the run
completeness holes: every valid unit must be **attributable** to a
(launch, worker) through that launch's progress done-lines (deleting the
progress logs can no longer shrink the coverage requirement to nothing),
the condition audit gets a full line schema (required keys, types,
finiteness, base/zero exactly-zero and nonzero-perturbation encoded-change
semantics, unique `(identity, cond, worker)` keys) with the cross-worker
rules compared **pairwise over all lines**, env logs are required per
**(launch, worker that wrote units in that launch)** and are parsed for
identity + config-snapshot binding, and the manifest itself is checked
(condition-record keys, `units_expected`, `config_history` snapshot
existence + sha256).  The condition-audit tail is repaired and re-read
inside one exclusive flock at worker **start** (before any skip/backfill
decision), with the last line's legality judged by whether it parses as a
complete JSON record — not by whether the file's last byte is a newline.
Worker stdout/stderr move to per-launch, never-overwritten
`logs/worker_<k>_<launch_utc>.log`.  And a new **watchdog**
(`watch_run.py`, R7c release-opinion item 3) watches the whole run and
executes the stop-loss rule (see "The watchdog").  **v2.4 (R7d rework,
monitoring layer only)**: the launcher writes a per-launch **launch record**
`logs/launch_<stamp>.json` (launch number, snapshot binding, expected
workers with pid + `/proc` starttime, per-worker assignment digests) and the
watchdog **binds to one launch** (`--launch <stamp>`, default the latest
record) — completion / ERROR judgements read only that launch's worker
logs, so appending blocks to the same run and restarting after a historical
failure no longer trip the old logs.  PID control re-verifies identity
(record pid + command line + starttime) immediately before every signal,
distinguishing "all signalled pids exited" from "all expected workers
confirmed exited".  The watchdog's own failures (scratch dir unusable,
heartbeat/status unwritable, any exception inside a check, malformed
`worker=[]` audit lines) become named problems and a controlled stop
instead of a silent death; a **guard mode** watches the watchdog heartbeat
and stops the run when it goes stale or the watchdog dies without a
terminal record of the same launch (it can start before the watchdog and
waits for its first heartbeat).  A during-run **missing-evidence** rule (units completed
by the current launch must be attributed, their (cond, worker) audited,
their worker's env log bound — one cycle of grace for the write race),
**history / snapshot / env / unit-attribution** cross-checks, full-schema
**latent-record** checks with cross-worker hash equality, and **byte-level**
(+0.0 ≠ −0.0) zero/base comparison live in the new `run_checks.py`, shared
by `--status` and the watchdog.  Both create and verify `<out_root>/_tmp`
at startup and record the path in the heartbeat / status lines.

## Structure

| Layer | File | Owns | Imports |
|---|---|---|---|
| core | `runner_core.py` | config validation (v2, `load_config_bytes` for the one-time byte read), time table (read-only `time_table_problems` + committing `update_time_table`), per-sample seeds, unit list/partition, SST window + climatology + actual-year base, linear interp, exact 1° cell areas, dSST verification, condition list (+ required-key contracts `PATCH_RECORD_KEYS` / `EXTRA_RECORD_KEYS` / `COND_RECORD_KEYS` with per-kind nullability), experiment identity, run-manifest append rules (duplicate cond_id + key-set aware), input audit (`audit_inputs` → problems **and notes**), unit-file write/read/validate (dtype/shape strict, `config_sha256` format + history membership), quarantine helpers, HEALPix geometry/mask gates + earth2grid comparison (integer-scalar nside), status-completeness helpers (`progress_unit_writers`, **`attribute_units`**, `condition_audit_problems` (full line schema + pairwise cross-worker rules), `env_log_problems` (per launch–worker, parsed + identity/snapshot-bound), `launch_stamps`, `manifest_problems`), nvidia-smi parsing, sha256/utc helpers | numpy + stdlib + `patchlib` + `make_extra_conditions` |
| adapter | `run_worker.py` | the model. `load_model()` / `collect_identity_facts()` / `sample_block()` / `batch_latents()` / `write_geometry()` are the only places torch/earth2studio/xarray/cbottle are imported; `run_units(model, cfg, units, out_root, worker, state, sample_fn, latents_fn, launch_utc)` takes any model-shaped object and a sampling function (mock in tests). SST injection + its two checks, condition audit (`condition_audit.jsonl`: fixed `audit_times`, verdict, idempotent, **flock + start-of-run tail repair + worker-start backfill**), start-up identity + snapshot-registration + manifest-freeze + batch-1/batch-4 equivalence gates, **first-unit latent capture**, unit quarantine, `--verify-latents [--save-npz]`, channel provenance, env log; progress records carry the **launch stamp** the status attributes units by | `runner_core`, `patchlib` |
| launcher | `launch_workers.py` | guard rails: out_root prefix, config (**bytes read once**), **input audit** (problems + notes), dSST sha256s, **exclusive `.launch.lock`** (`--break-stale-lock`), **all read-only checks first** (launch-stamp name collisions incl. the per-launch worker logs and the launch record, time-table prefix, identity, manifest append rules, GPU idleness via nvidia-smi, live workers over **all** `worker_*.pid`), then commits (time table, identity, **config snapshot**, manifest, **launch record**), tmp cleanup only when every old worker is dead, spawns one worker per GPU on the snapshot with stdout/stderr in **per-launch `logs/worker_<k>_<launch_utc>.log`**, `--status` (`collect_run_state`: units-complete vs **run-complete** incl. attribution / audit schema / env binding / manifest / run_checks, nonzero exit when incomplete, per-launch worker-log and launch-record report), `--audit-inputs-only` | `runner_core`, `run_checks`, `run_worker` |
| checks | `run_checks.py` | the R7d integrity rules shared by `--status` and the watchdog: launch records (`launch_record_v1`: expected workers + `/proc` starttime, snapshot binding, assignment digests, verified against the snapshot's recomputed partition), history association (each `config_history` entry vs its snapshot's n_blocks / months / condition set, only-grow over launches, agreement with the current manifest, env logs carrying their file name's launch, each unit's `config_sha256` = the launch it is attributed to), the condition-audit **type gate** in front of the frozen `runner_core` checker (`worker=[]` is a named problem, never a TypeError), byte-level zero/base comparison, full-schema latent-record checks (first-sampled-unit binding, cross-worker / cross-launch hash equality), and the during-run evidence gaps for the current launch; `ensure_run_tmp` / `proc_start_time` helpers | `runner_core` |
| watchdog | `watch_run.py` | the stop-loss rule for **one launch** (`--launch <stamp>`, default the latest `logs/launch_<stamp>.json`): per interval identifies every expected worker against the record (pid + command line + `/proc` starttime — a missing / mismatching pid is **control lost**), reads only the current launch's worker logs for completion lines (matching the recorded unit count) and `ERROR`/`Traceback`, compares completed zero units **byte-level** against base, checks every latent-capture record, checks the audit's existing lines through the type gate, incrementally validates units, and enforces the during-run evidence rule with a one-cycle grace; its own failures become named problems and a controlled stop; writes `logs/watchdog_heartbeat_<stamp>.json` every cycle; on any problem re-verifies identity immediately before every SIGTERM / SIGKILL over the record's workers, then writes `logs/watchdog_stop_<utc>.json` (both exit booleans) and exits 1; when every expected worker finished normally **and exited**, runs the full run-completeness check (`watchdog_done_<utc>.json`, exit 0); **`--guard`** watches the watchdog heartbeat (`--stale 600`) and stops the launch's verified workers when it goes stale, names another launch, or the watchdog dies without a done/stop record of this launch (terminal records are launch-bound, G3r11; it waits up to --stale s for the first heartbeat, so it may start before the watchdog; `logs/guard_stop_<utc>.json`) | `runner_core`, `launch_workers`, `run_checks` |
| last resort | `last_resort_supervisor.py` | independent process-table supervision after watchdog and guard: understands every supported monitor CLI form, treats terminal records only as evidence, cleans strictly identified survivors, and exits 2 with explicit manual-takeover evidence when process enumeration or prior exit confirmation remains unknown | stdlib only |
| acceptance helper | `acc_launch_v4.sh` | launches the final three monitoring layers in watchdog → guard → last-resort order after watchdog readiness; records each layer's actual pid, full command and eventual exit code; if watchdog readiness fails, executes bounded tri-state worker cleanup | shell + `last_resort_supervisor` identity/liveness helpers |
| tool | `make_extra_conditions.py` | extra conditions `zero` / `uniform` / `patch_amp` / `patch_sum` + `extra_manifest.json`; `build_field()` is reused by the input audit (supersedes `make_uniform.py`, which now just prints and exits 2) | `patchlib` |

## What the mechanisms are

- **Time table** (`time_table.json`, INTERFACE §2): for each month and each
  6-hour bin k, every whole hour of the 2001 carrier month is a candidate;
  they are ordered by `sha256(f"{time_seed}|{m:02d}|{k}|{iso}")` ascending and
  block b takes the b-th candidate of each bin.  Pure hashlib — identical on
  any Python/numpy; appending blocks never changes earlier times.  The
  launcher *checks* the prefix property read-only (`time_table_problems`)
  before anything else and only writes/extends in the commit phase; every
  worker recomputes it and must match exactly.
- **Experiment identity** (`experiment_identity.json`, INTERFACE §4): the
  canonical-JSON sha256 of checkpoint content hashes, python/torch/
  earth2studio/cbottle/numpy/xarray versions, modality, sampler settings,
  months/variables, base state + its `base_window_sha256`, the mask/geometry
  file hashes, time/seed algorithm ids + seeds, the sampling-path id and the
  `runner_core.py`/`run_worker.py` hashes.  `n_blocks` and the condition list
  are excluded (they may grow).  The launcher computes it at every launch
  (checkpoint paths via the earth2studio package, base window via xarray over
  `amip_midmonth_sst.nc`); the worker recomputes the parts it sees and exits
  nonzero on any differing field, naming it.
- **Config snapshot + worker freeze** (R7 #3 + R7b #3): each launch copies
  the config file's **bytes** — read exactly once, the same buffer parsed,
  hashed and snapshotted, so an edit of the original file during the
  launcher's pre-check cannot desynchronize hash and snapshot — to
  `<out_root>/configs/config_<launch_utc>.json` (never overwritten), spawns
  workers on that snapshot, and records the snapshot file name + sha256 in
  `run_manifest.json`'s `config_history`.  The worker verifies its snapshot
  is registered there (name **and** sha256; a modified or unknown snapshot
  refuses), re-derives its conditions and compares them against the
  manifest — cond_ids unique on both sides, the complete set, one record no
  more and no fewer, every record's **key set** equal (a missing key is not
  a null), then every field equal — plus `months`, `n_blocks`, `block_size`,
  `variables`, `run_name`, `units_expected`; any difference exits nonzero
  before sampling.
- **Launch lock and write ordering** (R7 #4 + R7b #4): the launcher takes
  `<out_root>/.launch.lock` with `O_CREAT | O_EXCL` (content: pid, utc,
  argv), releases it on exit, refuses when it exists (hint:
  `--break-stale-lock`, which prints the lock's contents first).  Inside the
  lock it draws the launch stamp and checks **every commit-stage name
  rejection it can predict** (an already-existing
  `configs/config_<stamp>.json` or `logs/env_<stamp>_w<k>.json` refuses
  before any persistent write, so the time table is never extended by a
  launch that cannot finish), then runs **every read-only gate** — input
  audit, config, time-table prefix, identity, manifest append rules, GPU
  idleness, live workers over all `logs/worker_*.pid` (not just this
  launch's slots) — and only then commits writes.  A refused launch leaves
  the existing run byte-identical and the previous config launchable;
  `*.tmp.w*` leftovers are cleaned only after every old worker is dead.
- **Run manifest append rules** (`run_manifest.json`, INTERFACE §4):
  `config_history` gets one entry per launch (`utc`, `config_sha256`,
  `config_snapshot`, `n_blocks`, `cond_ids`).  A new launch may only
  **raise** `n_blocks` and **add** conditions; duplicate cond_ids on either
  side refuse (a dict comparison would collapse a conflicting duplicate);
  existing condition records must be identical key-set-for-key-set and
  field-for-field; months/block_size/variables/identity are fixed; anything
  else refuses with an explanation.
- **Unit validation and quarantine** (R7 #5 + R7b #5): `validate_unit`
  judges every INTERFACE §3 key for dtype and shape first —
  seeds/sample_index/hour_bin int64 (4,), month/block int64 0-d compared
  without truncation, wall_s float64 finite and ≥ 0, string keys `<U`,
  `config_sha256` a 0-d 64-hex string naming a snapshot registered in
  `config_history` (any launch of this run) — then by value.  An existing
  invalid file is logged and moved to
  `<out_root>/units_quarantine/<path relative to out_root>.<utc>` (bytes
  kept) before being recomputed; if its stored `identity_sha256` names a
  **different** experiment the worker refuses instead (no move, no
  overwrite).
- **`--status` completeness** (R7b #5 + R7c #5, computed by
  `launch_workers.collect_run_state` and reused by the watchdog): unit
  counts (valid / invalid / missing / unexpected; only valid counts) are
  reported separately from run completeness.  **Units complete** = every
  expected unit valid.  **Run complete** additionally requires:
  - **manifest completeness**: every condition record carries all
    `COND_RECORD_KEYS` (a missing key is named), cond_ids unique,
    `units_expected == len(conditions) × len(months) × n_blocks`, and every
    `config_history` snapshot existing under `configs/` with its registered
    sha256;
  - the identity file valid and matching the manifest, and
    `time_table.json` verifying;
  - **unit attribution**: every VALID unit traceable to a (launch, worker)
    through that launch's progress done-lines (`attribute_units`) — the
    progress logs being missing or silent about a valid unit is itself an
    `incomplete:` reason, so the coverage requirement can no longer shrink
    to nothing when they are deleted;
  - the **condition audit** passing its full line schema, coverage and
    pairwise cross-worker rules (below), with the required set derived from
    the attribution;
  - an **env log per (launch, worker that wrote units in that launch)**:
    `logs/env_<stamp>_w<k>.json` must exist, parse, and carry this run's
    `identity_sha256` and the launch's registered `config_sha256`.
  - every strictly named failed-launch diagnostic
    `logs/launch_failed_<YYYYMMDDTHHMMSSZ>.json` must be readable JSON
    object with `stamp`, `reason`, and `workers`; its internal `stamp` must
    equal the file-name stamp, and every worker entry must have
    `confirmed_exited: true`.  A failed launch which spawned no workers may
    carry an empty worker list.  `--status` prints each failed launch's
    stamp, reason, and confirmed-exit count.
  Every violation is listed as an `incomplete:` line (per-launch worker-log
  states are printed too) and the exit code is nonzero unless the run is
  complete.
- **Input audit** (`audit_inputs`, R7 #1/#2 + R7b #1/#2): re-derives every
  selected dSST file from the layout csv and the frozen mask; requires every
  metadata field to be present and finite, judged against explicit
  required-key lists (`PATCH_RECORD_KEYS` / `EXTRA_RECORD_KEYS`, with a
  nullable subset; comparisons are written `not (abs(a-b) <= tol)`, so
  NaN/inf never pass and a deleted key is not a null); requires the patch
  manifest's top-level `mask.sha256` to exist, be 64 hex and equal the
  frozen mask file; compares the manifest's `lat_c`/`lon_c` (mod 360°)/
  `dlat_full`/`dlon_full` with the csv row (≤ 1e-9); recomputes
  `ocean_mean_dsst_K` on both the patch and the extra side (≤ 1e-12); runs
  a **unified pair check** over all selected conditions (exactly two arms
  per `pair_id`, nonzero opposite amps, equal
  kind/patch_id/members/region/mask_sha256, fields exact negatives, and no
  `pair_id` used by both a patch and an extra); gates the HEALPix geometry
  (float64 (49152,) finite, lat ∈ [−90, 90], lon ∈ [0, 360), an
  **integer-scalar** nside == 64 — 64.9 is not truncated into acceptance —
  and NEST order) and regenerates the HEALPix ocean mask from the frozen
  1° mask.  On the server both the launcher and each worker compare the
  geometry coordinates value-for-value with `earth2grid.healpix.Grid(6,
  pixel_order=NEST)`; without earth2grid the step is skipped and reported
  as a note ("not done (no earth2grid)").
- **Condition audit** (`condition_audit.jsonl`, INTERFACE §6 + R7 #6 +
  R7b #6 + R7c #6): the first time a worker injects a condition it appends
  one line — the exact 1° integral, the model-regridder HEALPix
  integral/max/argmax/n_changed, and the change of the encoded condition
  tensor — always evaluated at the fixed `audit_times` (the run's earliest
  month, block 0; recorded in every line, together with
  `identity_sha256`).  The verdict is enforced on write: a nonzero
  perturbation must change the encoded condition (finite, > 0, with
  changed elements); `base` and `zero` must be exactly 0.  Lines are
  idempotent per (identity, cond_id, worker) — a resume does not duplicate
  them.  Every append happens under an exclusive `flock` on
  `condition_audit.jsonl.lock` (the file next to the audit).  At worker
  **start** — before any skip / backfill decision — the same lock is taken
  once to **repair and re-read** the tail: the last non-empty line's
  legality is judged by whether it parses as a *complete JSON record*, not
  by whether the file's last byte is a newline.  A complete record missing
  only its newline gets the newline; a damaged last line — with **or**
  without a trailing newline — moves to
  `condition_audit.fragment.<utc>` and the file is truncated back to the
  last complete record.  Both repairs run even when the worker then
  appends nothing (all units valid, every audit key present).  A worker
  start also backfills the audit line for each of its assigned conditions
  whose units are already valid but whose (identity, cond, worker) line is
  missing.  The `--status` rules over the stored lines: every required key
  present (`AUDIT_LINE_KEYS`), every numeric field finite, counts
  nonnegative integers, `argmax_lat/lon` in range, `audit_times` four ISO
  strings; base/zero lines exactly 0 everywhere, nonzero perturbations
  with a finite encoded change > 0; `(identity, cond, worker)` unique;
  every attributed (cond, worker) covered; and within one
  (identity, cond) **all pairs of worker lines** satisfy the cross-worker
  rules — integrals agree to 1e-6 relative, `max_abs_hpx_K` and
  `n_pix_changed` equal, and equal `audit_times` imply equal encoded
  fields.

## Sampling path (INTERFACE §2 `per_sample_latents_v1`)

The stock wrapper seeds every sample of a batch with the same seed
(`StackedRandomGenerator(device, seeds=[seed] * batch_size)`), so its 4
samples would share one latent noise field.  `run_worker.sample_block`
therefore reproduces the wrapper `__call__` for one batch:
`get_cbottle_input` → tensors to the model device → `core_model.sigma_max` /
`core_model.num_steps` → latents from
`StackedRandomGenerator(device, seeds=[seed_0..seed_3])` (`batch_latents`) →
`core_model._sample_with_latents(batch, pre_generated_latents=latents)` →
`out[:, var_idx][:, :, 0]`.  Variables are resolved against
`model.VARIABLES` at start-up (unknown name → immediate error).  Per-sample
seeds are `seed_base + 10000·month + 10·block + k`, independent of the
condition, so base/warm/cold share latents sample by sample.  **Every worker
starts with two equivalence checks** (R7 #7): a wrapper call at
2001-01-01T00:00 with batch 1 and seed `seed_base − 1`, and a wrapper call
at the earliest month's block-0 times with batch 4 and four equal seeds
`seed_base − 2` vs `sample_block(times, [s]*4)` — each must match bit for
bit in the raw dtype (the batch-4 leg catches any path that draws the whole
batch from one stream).  `batch_size`, `seed`, `core_model.sigma_max` and
`core_model.num_steps` are saved before and restored after both checks.

**Captured-latent verification (R7b #7, the closed acceptance gate).**  The
old `--verify-latents` judged latents it generated itself through a separate
`latents_fn` call — a bypass, not the sampler's input.  Now a context
manager (`run_worker.latent_capture`) temporarily wraps
`core_model._sample_with_latents` and records the `pre_generated_latents`
the sampler really received (dtype, shape, full-batch sha256, per-sample
sha256).  `check_captured_latents` then asserts, against
`latents_fn(model, [seed_k])` regenerated **one seed at a time**, that the
k-th captured sample is bitwise that per-seed generation and that different
k carry different latents — so a sampling function that repeats the first
seed across the batch (invisible to the equal-seed start-up checks) is
rejected.  This runs (a) on **the first unit each worker samples**, with
the record appended to `progress_w<k>.jsonl` as a `latent_capture` event,
and (b) throughout `--verify-latents`.

**`run_worker.py --verify-latents --config C [--save-npz P]`** is the
server acceptance companion (writes no units): for the earliest month,
block 0 it wraps the three real sample calls (base / one warm / one cold)
with the capture hook, prints each sample's latent summary (first 8 values,
mean, std, full sha256) plus the captured batch's dtype / shape / sha256,
asserts per-seed bitwise equality, distinctness across k and bitwise
condition-independence of the same k (latents cannot depend on the injected
SST), then prints the 3 × 4 outputs' **global means per variable**
(`t850=… tpf=… …`) and the `sic` min/max when `sic` is stored.
`--save-npz P` saves the 12 full output arrays, the full per-sample latent
hashes, the seeds and the audit times — run it on two GPUs and compare the
npz files for cross-GPU bitwise equality.

## The watchdog (`watch_run.py`, R7c item 3 + the R7d rework)

The launcher's exit code 0 only means the workers were started; the
stop-loss rule needs a supervisor that owns the whole run.  Start it on the
server in its own session (independent of any ssh connection), right after
a launch:

```sh
setsid python sst_patch/watch_run.py --config <out_root>/configs/config_<launch_utc>.json \
    --launch <launch_utc> --interval 120 \
    >> <out_root>/logs/watchdog_stdout.log 2>&1 &
# --launch <stamp> binds the watchdog to that launch's record
# logs/launch_<stamp>.json.  The canonical launch snapshot is required and
# locks both out_root and stamp before its content is parsed.
```

**Launch records (R7d #1/#2).**  Right after spawning, the launcher writes
`logs/launch_<stamp>.json` (never overwritten, one per stamp; a stamp whose
record already exists refuses before any persistent write): the launch
number, the config snapshot file name + sha256, `n_workers` / months /
`n_blocks` / cond set, the **expected worker list** — `{k, gpu, pid,
proc_start_time}` with field 22 (starttime) of `/proc/<pid>/stat` on Linux
(null on platforms without `/proc`, where the command line governs) — and a
**digest of each worker's unit assignment** (count + sha256 of the sorted
unit keys), which `--status` and the watchdog re-verify against the
partition recomputed from the snapshot.  The watchdog identifies every
expected worker through this record: the pid must be alive, its command
line must name `run_worker.py` **and this launch's own** snapshot, and the
`/proc` starttime must still equal the recorded one (a reused pid fails
there).  A pid that cannot be verified is **control lost**: the run is
stopped, the other verified workers are signalled, the failing pid never
is.

**What it does each interval.**  First it writes the heartbeat
`logs/watchdog_heartbeat_<stamp>.json` (utc, epoch, cycle, pid, scratch
path), then reads the record's workers and **only the current launch's**
`logs/worker_<k>_<stamp>.log` files: historical logs stay on disk but no
longer judge anything, so a finished or failed earlier launch cannot stop
the current one (the two-phase append and the post-failure restart are the
regressions for this).  A worker counts as normally finished only when its
current-launch log carries the `all N units complete` line **for the
recorded N** and its pid has exited.  `ERROR` / `Traceback` in a
current-launch log stops the run.  Beyond that, incrementally
(mtime-keyed): newly completed **zero** units byte-level (+0.0 ≠ −0.0)
against the same (month, block) base unit; every **latent-capture** record
of the run through `run_checks.latent_capture_problems` — full schema
(dtype, complete shape, block-size-many distinct 64-hex per-sample hashes,
batch hash, seeds = the unit's), the record must be the first unit its
(launch, worker) sampled per the progress-log order, dtype / shape agree
across all records, and the same (month, block) seeds carry **identical**
per-sample hashes across workers *and* launches; the **condition audit**'s
existing lines through the type gate (a malformed `worker=[]` line is a
named problem, never a crash) over a one-read scratch snapshot in
`<out_root>/_tmp`; **unit validation** of every new or changed file; and
the **during-run evidence rule** (R7d #4): once the current launch has
completed units (unit mtime after the record), each needs a done line in
that launch's progress log, its (cond, worker) an audit line, and its
worker a bound env log (`env_<stamp>_w<k>.json` with this run's identity
and the launch's snapshot sha — the worker only *warns* when it cannot
write one, so this is where that is caught).  These checks have two
different stop timings.  A missing or changed current snapshot, a missing
or invalid `time_table.json`, or an assignment that cannot be recomputed
is a stop condition in the **first cycle that observes it**.  Only an
environment/progress evidence gap uses the **two consecutive cycles**
rule: one cycle of grace covers the unit-file-before-done-line race, and
nothing is deferred to the end of the run.  Mid-run the audit check deliberately does **not** require coverage
(G3r8: a worker writes its first line for a condition only when it first
injects it); the status line says `audit: not yet written` until the first
line appears, then the line count.

**The watchdog's own failures (R7d #3).**  Anything that breaks the
checking or recording path — `<out_root>/_tmp` unusable, the heartbeat or
status line unwritable, an exception inside any check — becomes a named
problem and a **controlled stop** over the record's (re-verified) worker
list; the process never dies silently and leaves workers unsupervised.  A
separate **guard** covers the remaining hole (the watchdog itself):

```sh
setsid python sst_patch/watch_run.py --guard \
    --config <out_root>/configs/config_<launch_utc>.json \
    --launch <launch_utc> --stale 600 \
    >> <out_root>/logs/guard_stdout.log 2>&1 &
# It does exactly one thing: when the launch's heartbeat has not been
# updated for --stale seconds, or the watchdog process exited without a
# done/stop record OF THIS LAUNCH after its last heartbeat, it stops the
# launch's verified workers and writes logs/guard_stop_<utc>.json; a
# terminal record of this launch (readable JSON naming the launch) stands
# it down with exit 0.  Terminal records are launch-bound (G3r11): a
# done/stop left by an earlier phase of the same run — or one that is
# unreadable or carries no launch field — neither stands the guard down
# nor counts as this watchdog's end; each is named once in the output.
# The guard may start BEFORE the watchdog: while this launch's heartbeat
# file does not exist it waits up to --stale s from its own start
# ("waiting for the first heartbeat"), then stops the run if none ever
# came.  A heartbeat naming another launch is a named problem and a stop.
```

**Stop-loss.**  Any of: a worker exited without a normal completion line
for the recorded N; a pid failing the record identity check (control
lost); `ERROR` / `Traceback` in a current-launch worker log; zero ≠ base
(byte-level); a missing / invalid latent-capture record; an inconsistent
or malformed audit line; a failed unit; a persistent evidence gap.  Then:
SIGTERM to every live pid whose identity **re-verifies immediately before
the signal**, up to 60 s grace, SIGKILL to the survivors (re-verified
again), and `logs/watchdog_stop_<utc>.json` with the fields:

- `utc`, `kind` (`watchdog_stop` / `guard_stop`), `launch`;
- `reasons`, `evidence` (the named problems and their sources);
- `workers`: per expected worker the pid, its final identity verdict,
  whether its log showed normal completion, whether it was signalled /
  sigkilled, and whether its exit is confirmed;
- `pids_sigtermed`, `pids_sigkilled`;
- `signalled_pids_all_exited` — every pid we signalled is gone — and
  `expected_workers_all_exited` — every worker the record expected is
  confirmed exited (an alive, unidentified pid cannot be confirmed; the
  two claims are deliberately separate, R7d #2);
- in a degraded stop, `expected_workers_all_exited` is always false because
  the expected set is not trustworthy; `identified_workers_all_exited`
  separately says whether every worker selected by exact argv matching was
  confirmed gone (it is also false when no worker was identified);
- `identity_recheck_failures` — victims whose identity stopped verifying
  between the check and the signal (never signalled);
- `mismatched_pids_not_signalled` — the control-loss pids, spared.

**Normal end.**  Once every expected worker's log shows normal completion
**and its pid has exited**, the watchdog clears its incremental caches and
runs the full run-completeness check (the same `collect_run_state` behind
`--status`: units, identity, time table, manifest, attribution, audit,
env logs, plus the run_checks history / launch-record / latent rules and a
**fresh full byte-level zero/base pass** over every expected pair — R7d
#12).  This is where audit **coverage** is enforced.  Pass →
`logs/watchdog_done_<utc>.json` (with the launch and scratch path, plus
`run_complete: true` and `expected_workers_all_exited: true`), exit
0.  Fail → stop-loss with the completeness problems as the reasons.  Each
interval appends one status line to `logs/watchdog.jsonl` (launch, scratch
path, worker states, valid-unit count, zero pairs, audit status, pending
evidence gaps, problem count).  One watchdog per launch: after relaunching,
start a new watchdog for the new stamp (the old one keeps judging its own
launch's logs only).

**Scratch directory (R7d #10).**  The watchdog and the guard create and
verify `<out_root>/_tmp` at startup — inside the run's own directory, not
a shared parent — and every `tempfile` use passes `dir=` explicitly; the
path actually used is recorded in the heartbeat and in every status line.
An unusable scratch directory is a named problem and a controlled stop,
not a crash.

**After a stop — how to proceed.**  Look at
`logs/watchdog_stop_<utc>.json` (or `guard_stop_*.json`) first, then the
named evidence (worker log, unit path, audit line).

- **Recoverable file damage** — a truncated / corrupt unit (quarantined
  and recomputed on relaunch; same-identity valid units are never
  recomputed), a torn condition-audit tail (repaired at the next worker
  start), a missing audit line for a condition a restarted worker will
  inject again (backfilled at worker start): keep the same experiment
  identity and directory and simply relaunch
  (`launch_workers.py --config ... --gpus ...`), then start a fresh
  watchdog (and guard) for the new launch.
- **NOT recoverable by an ordinary relaunch** (R7d #8): a **lost env log
  or lost progress log of a past launch**.  The new launch writes its own
  env logs, and done lines only for the units it actually samples — valid
  units are skipped silently — so units written by the old launch stay
  unattributed and its (launch, worker) pairs stay without env logs; the
  run keeps reporting `units complete: yes` / `run complete: no`.
  Restore the real files from backup, or accept the loss explicitly: the
  incomplete verdict IS the missing-evidence handling — do not relaunch
  expecting repair, and do not fabricate records.
- **A code, input or experiment-definition problem** (identity mismatch,
  wrong dSST / mask / geometry bytes, a sampling-path deviation): do not
  touch the old directory.  Fix the cause, choose a **new identity and a
  new out_root**, and rerun from scratch; the old run stays as evidence.

## R7e rework (card cBottle-G3r12): launch-failure cleanup, PID rules, run files, latent spec, guard heartbeat

The five R7e gaps and how they are closed now.  `runner_core.py` and
`run_worker.py` stay frozen; everything below lives in `launch_workers.py`,
`watch_run.py` and `run_checks.py`.

**1. The spawn → launch-record window is a protected block (R7e #3,
blocking).**  From the first `Popen` to the safe landing of
`logs/launch_<stamp>.json`, the launcher wraps everything in one protection
block: a worker's `Popen` raising (a partial start), `make_launch_record`
/ `write_launch_record` failing, any other exception, or a SIGINT / SIGTERM
arriving in the window (temporary handlers turn both into a
`LaunchWindowFailure`) all take the same path — **clean up the workers this
launcher started**, using its own trusted child list (`SPAWNED_WORKERS`,
filled by `spawn_workers` as each Popen succeeds): SIGTERM, wait up to
`CLEANUP_TERM_WAIT_S` (60 s), SIGKILL the survivors, wait again, collect
every child's returncode.  Then it writes
`logs/launch_failed_<stamp>.json` (best effort) with `stamp`, `reason`,
`launch_record_written` and one `{k, gpu, pid, returncode,
confirmed_exited}` entry per spawned worker, prints `ERROR:`, exits
nonzero — and only then is the launch lock released.  A failure **before**
the launch record lands leaves no launch record (a leftover
`launch_<stamp>.json.tmp` is removed).  If the success record had already
landed and a later step failed, it is retained as the authoritative record
of which workers that launch created; cleanup also writes the separate
`launch_failed_<stamp>.json` diagnostic with
`launch_record_written: true`.  Thus “one launch, one launch record” means
at most one authoritative `launch_<stamp>.json`; a coexisting
`launch_failed_<stamp>.json` is failure/cleanup evidence, not a second
launch record.  Postmortem checks must inspect both and require every
failed-record worker to have `confirmed_exited: true`.

Successful launch records have one exact file-name form:
`logs/launch_<YYYYMMDDTHHMMSSZ>.json`, where the stamp matches
`\d{8}T\d{6}Z` in full.  This same strict rule drives launch enumeration,
latest-launch selection, status checks, watchdog binding and guard binding.
Thus `launch_failed_*.json`, `launch_foo.json`, and temporary names such as
`launch_<stamp>.json.tmp` are never launch records.  Failed-launch files use
their separate schema/check above; the snapshot and `config_history` entry
committed before the protected spawn window remain normal history and keep
all snapshot/history validation, while env logs are required only for
(launch, worker) pairs which actually wrote units.

**2. Degraded stop-loss when a monitoring start has no usable launch
record (R7e #3).**  The watchdog and the guard no longer just exit when the
launch record is missing, unreadable, not a JSON **object** (a JSON array
is a *named problem* in `read_launch_record`, never an `AttributeError`
later) or structurally rejected: they run the degraded stop-loss instead.
Workers are identified by one shared parser with the worker CLI's actual
`argparse` vocabulary: some argument's basename must be `run_worker.py`;
`--config` and `--launch-utc` accept space-separated values, `--opt=value`,
and any unique prefix that argparse accepts (`--conf`, `--launch`, etc.).
Their effective values must be the exact absolute snapshot path
`<out_root>/configs/config_<stamp>.json` and exact stamp.  Every identity
option may occur at most once; duplicate or otherwise ambiguous bindings are rejected
rather than applying argparse's last-value-wins result.  The worker-record,
watchdog, guard, helper, and last-resort-supervisor signal paths all call
this same parser.  Linux
keeps `/proc/<pid>/cmdline`'s NUL-separated argument boundaries.  Without
a caller-supplied stamp, the single `--launch-utc` value supplies it and
the config must still equal that stamp's canonical snapshot.  A structurally bad record
contributes its still-verifiable entries (pid > 1 whose command line passes
the same markers) to the union.  The command line is **re-verified
immediately before every SIGTERM and every SIGKILL**; a process that fails
the re-check — or never carried the markers — is never signalled.  The
command lines come from `/proc/<pid>/cmdline` on Linux and
`ps -e -o pid= -o args=` elsewhere (an unavailable table is a named reason;
nothing is signalled then).  The record written (`watchdog_stop_*` /
`guard_stop_*`, exit 1) carries `kind`, `launch` (the stamp, or null),
`reasons` (the record's specific problems), `identification:
"command line (no usable launch record)"`, the signalled pids and the
per-pid exit confirmations.

**3. Launch-record PID rules (R7e #2).**  `launch_record_problems` now
requires the `workers` k set and the `assignment` k set to be **exactly**
`{0..n_workers-1}` (deleting one worker no longer silently shrinks the
monitored set), pids to be pairwise-distinct integers **> 1** (`os.kill(0,
…)` would signal a whole process group), and `proc_start_time` to be an
integer **or null** structurally on every platform.  Null is possible on a
`/proc` host when a worker exits before the launch record is written.  The
pid rules bind records that carry start-time identity (any
non-null `proc_start_time`, or a `/proc` host — every real server launch);
the *live-process verification and signal path* rules still apply:
`verify_worker` returns `mismatch` on a `/proc` host whenever the current
start time cannot be read or the record carries none while the process
lives (unverifiable = control lost, never `match`), and `pid_alive` /
every kill path accepts only integer pids > 1.  In `stop_run`, a worker
whose pid is missing / 0 / 1 is *cannot verify*: it is never recorded as
`confirmed_exited`, and while such a worker exists **neither**
`signalled_pids_all_exited` **nor** `expected_workers_all_exited` may be
true (an alive-but-unverifiable pid keeps only the second one false).

R7g additionally caps each pid at Linux `/proc/sys/kernel/pid_max` (or
4,194,304 when that file is unavailable), caps `n_workers` at 4,096 before
constructing any range/set, and treats liveness as three states: alive,
confirmed exited, or unknown.  Permission/query/range failures are unknown,
never confirmed exit.  Per-worker query failures are isolated, so other
verified workers remain controllable.

**R7g path binding and last-resort supervisor.**  Monitoring CLI starts
accept only the canonical
`<out_root>/configs/config_<stamp>.json` path.  The path locks `out_root`
and `stamp` before the JSON is read; a different `out_root` inside the
snapshot is a named problem and cleanup stays on the path-locked run.
`acc_launch_v4.sh` starts `last_resort_supervisor.py` after watchdog and
guard readiness:

```bash
setsid python sst_patch/last_resort_supervisor.py \
  --out-root /absolute/run/root --launch 20260919T230801Z &
```

The supervisor reads neither launch records nor snapshot contents.  Every
30 seconds it finds this launch's workers and watchdog/guard by strict argv.
Monitor recognition uses the same CLI semantics as `watch_run.py`: the
config may use space, equals, or a unique prefix, and `--launch` may be
omitted because the canonical snapshot name supplies the stamp.  Duplicate
bindings are rejected.
If workers remain, no monitor remains, and the last heartbeat is older than
the 180-second grace, it performs SIGTERM, a bounded wait, SIGKILL, and a
bounded confirmation, then writes `logs/supervisor_stop_<stamp>.json`.
Exit 1 is reserved for cleanup in which every identified worker is confirmed
exited and every cleanup confirmation query succeeded.  Every `unknown`
probe is recorded in `cleanup_errors` with its phase (pre-signal identity,
after TERM, pre-KILL identity, after KILL, or final); that failure is latched,
so a later `exited` result does not erase it.  An alive/unknown final state or
any failed identity/confirmation query sets
`manual_intervention_required: true` and exits 2; a refused signal is likewise
recorded and cannot return 1 while the worker remains unconfirmed.  The same
cleanup result rule applies when workers remain after a terminal record.

A terminal record is only evidence: before exiting, the supervisor always
performs a fresh process-table scan.  Terminal content is validated by kind:
a watchdog done requires `run_complete: true` and
`expected_workers_all_exited: true`; a watchdog/guard stop requires
`expected_workers_all_exited: true`; and a supervisor stop requires
`all_workers_confirmed_exited: true`.  Any explicit false exit confirmation,
non-exit worker state, non-empty query-failure field, or
`manual_intervention_required: true` makes that record unconfirmed even if a
different field is true.  Worker states use a whitelist: the watchdog's
scalar state must be `dead` (the generic scalar `exited` is also accepted),
while structured `state`/`liveness` must be `exited`, `pid_state` must be
`dead`, and a present `confirmed_exited` must be true.  Thus `match` (live and
identity-matched) and `mismatch` (identity/control lost) never prove exit.

With no identifiable worker, **every** terminal record for the launch must be
internally consistent and positively confirm exit.  A later successful record
does not automatically clear an earlier unconfirmed/manual event; rejected
records are named in the new manual-takeover record and the supervisor exits 2.
There is deliberately no automatic record-based clearing rule: an operator
must investigate and explicitly archive/remove the rejected launch-bound
record before a future invocation may stand down.  Likewise, any per-PID
permission/I/O failure makes enumeration incomplete, so it cannot prove either
“no worker” or “no monitor”; it records the query errors, requests manual
takeover, and exits 2.  Only a complete scan with no workers, plus a complete
set of internally consistent, positively confirmed terminal records when any
exist, exits 0.

**4. During-run required files and associations (R7e #4).**  Every cycle
the watchdog checks, through `run_checks.run_file_problems`: the current
launch's snapshot exists and still hashes to the record's `config_sha256`
(the hash is cached by (mtime, size) — an unchanged file is never re-read;
the whole verdict is memoised on the snapshot + time-table stat keys);
`time_table.json` exists and verifies against the snapshot through the
frozen `runner_core` checker (time seed / months / n_blocks); and the
per-worker assignment recomputed from the snapshot — its problems
propagate instead of being discarded, and a vanished snapshot is named as
making the assignment uncomputable.  A disappearance is a stop condition
in the cycle that sees it.  The historical evidence of on-disk units is
also judged **during** the run, through the same two-cycle retry as R7d
#4: every `(launch, worker)` with done lines — **all launches, not only
the current one** — must have its bound env log (internal `launch_utc`,
identity, snapshot sha), and a unit that validated OK earlier and then
loses its progress-log attribution (its done line gone) is a named gap.

**5. Latent records against the model spec (R7e #7).**
`run_checks.CBOTTLE3D_LATENT_SPEC` documents the cBottle-3D latent
specification: dtype `"float32"`, full shape `[block_size, 45, 1,
rc.N_HPX]` — 45 channels × 1 time step × the 49,152 nside-64 HEALPix
pixels (the stage-1 records are exactly this; see
`tests/fixtures_r7e/main_v2_progress_w0_line1.jsonl`).  Every
`latent_capture` record must equal it **item by item** — one record with a
wrong shape, or all records consistently wrong, is rejected — and all the
cross-record consensus rules of R7d #7 are kept.  The active spec is the
module-level `run_checks.LATENT_SPEC` (call-time lookup, so a non-cBottle
test model can substitute its own; `spec=None` keeps the consensus-only
mode).  The watchdog applies its active spec every cycle and at final
acceptance.  `--status` selects from the validated experiment identity:
when every checkpoint `name` starts with `cBottle-3d/`, it applies
`CBOTTLE3D_LATENT_SPEC`; other identities (including mock fixtures) use
cross-record consensus.  The selected mode is printed in status output.
Acceptance helper capture output is not the complete latent-integrity
verdict: the full model dtype/shape specification, first-unit binding, and
cross-worker/cross-launch comparisons are performed by `--status` and by
the watchdog over all stored `latent_capture` records.

**6. Guard heartbeat validation (R7e #13).**  The heartbeat must be a JSON
object whose `launch` equals the guarded stamp, `epoch` a **finite real**
(not bool / NaN / inf), `pid` an integer > 1 and `cycle` an integer ≥ 1 —
any missing or invalid field is a named problem and a stop-loss (a NaN
epoch can no longer look fresh forever).  The guard remembers **having
seen** this launch's heartbeat: once seen, its disappearance is an
immediate stop reason, and the startup grace applies only to a heartbeat
that never came.  Guard stop-loss stdout is prefixed `guard: STOPPED …`
(like the record kind), not `watchdog: STOPPED`.

## Server steps (salamander, venv `$CBOTTLE_VENV`)

```sh
PY=$CBOTTLE_VENV/bin/python
ROOT=$CBOTTLE_DATA
cd <wherever sst_patch lives>

# 1. put the code there
# 2. mask (already prepared: oceanonly_mask_1deg_nc3.nc) and Barsugli patches
#    (already prepared: patches_barsugli/ from build_patches.py)
# 3. extra conditions (v2 spec: zero, uniform ±2, IP13/IP04/ATL36 ±1,
#    IP13+ATL36 ±2 — 11 conditions)
$PY sst_patch/make_extra_conditions.py --spec sst_patch/configs/extras_spec_v2.json \
    --mask $ROOT/sst_patch_inputs/oceanonly_mask_1deg_nc3.nc \
    --layout-csv $ROOT/sst_patch_inputs/barsugli2006_fig3_layout.csv \
    --out-dir $ROOT/sst_patch_inputs/extras_v2
# 4. geometry file (HEALPix nside 64 NEST pixel centres)
$PY sst_patch/run_worker.py --config sst_patch/configs/smoke.json \
    --worker 0 --n-workers 4 --write-geometry $ROOT/sst_patch_inputs/hpx_geometry.npz
# 5. HEALPix ocean mask: make_hpx_mask.py (separate card, analysis side)
# 6. input audit alone (geometry vs earth2grid runs here), dry run, then the
#    server acceptance check (capture-based latent verification, one run per
#    GPU with --save-npz, compare the two npz bitwise), then launch, then
#    status (exit 0 only when the run is complete)
$PY sst_patch/launch_workers.py --config sst_patch/configs/main.json --audit-inputs-only
$PY sst_patch/run_worker.py  --config sst_patch/configs/main.json --worker 0 --n-workers 4 --dry-run
CUDA_VISIBLE_DEVICES=4 $PY sst_patch/run_worker.py --verify-latents \
    --config sst_patch/configs/main.json --save-npz verify_gpu4.npz
CUDA_VISIBLE_DEVICES=5 $PY sst_patch/run_worker.py --verify-latents \
    --config sst_patch/configs/main.json --save-npz verify_gpu5.npz
python3 - <<'EOF'   # cross-GPU bitwise comparison of the saved arrays/hashes
import numpy as np
a, b = np.load("verify_gpu4.npz"), np.load("verify_gpu5.npz")
assert set(a.files) == set(b.files)
for k in a.files:
    assert np.array_equal(a[k], b[k]), k
print("cross-GPU verify npz: bitwise identical")
EOF
$PY sst_patch/launch_workers.py --config sst_patch/configs/main.json --gpus 4,5,6,7
# the stop-loss owner, in its own session, right after the launch (R7c
# item 3 + the R7d rework — see "The watchdog").  The launcher prints the
# launch stamp; use it for --launch:
setsid python sst_patch/watch_run.py \
    --config $ROOT/sst_patch_runs/main_v2/configs/config_<launch_stamp>.json \
    --launch <launch_stamp> --interval 120 \
    >> $CBOTTLE_DATA/sst_patch_runs/main_v2/logs/watchdog_stdout.log 2>&1 &
# and the guard over the watchdog (--stale in seconds; it waits up to
# --stale s for the watchdog's first heartbeat, so it may start first):
setsid python sst_patch/watch_run.py --guard \
    --config $ROOT/sst_patch_runs/main_v2/configs/config_<launch_stamp>.json \
    --launch <launch_stamp> --stale 600 \
    >> $CBOTTLE_DATA/sst_patch_runs/main_v2/logs/guard_stdout.log 2>&1 &
$PY sst_patch/launch_workers.py --config sst_patch/configs/main.json --status
# resume after a crash: run launch_workers.py again (valid units are
# skipped; invalid same-run files are quarantined and recomputed; files of a
# foreign identity refuse).  A crashed launcher may leave .launch.lock:
# inspect it, then relaunch with --break-stale-lock.  Raising n_blocks /
# adding conditions in the config is allowed and appends to
# run_manifest.json; `--force-busy` skips only the GPU check.
```

**Two-phase main experiment** (the R7c release gates — same run, one
identity, block-prefix preserved):

1. **Phase 1 — `n_blocks: 1`** in `main.json` (all 98 conditions, twelve
   months, 13 variables).  1,176 units / 4,704 samples; under the fixed
   four-GPU split each condition spans two workers, so expect 196 unique
   audit keys.  Let the watchdog finish the run, then check with
   `--status` (exit 0 = run complete): all units valid, the 12 zero/base
   groups bitwise, four first-unit latent captures, every cross-worker
   audit pair, every (launch, worker) env log.  This phase is engineering
   acceptance only.
2. **Phase 2 — same run, `n_blocks: 8`.**  Edit only `n_blocks` in the
   config and relaunch: the identity is unchanged, `config_history`
   appends (and the launcher writes a NEW launch record — the R7d #1
   regression), the time table grows as a verified prefix, and every
   block-0 unit hash stays valid (skipped, never recomputed).  Final gate:
   9,408 units and all 96 zero/base groups compared **byte-level**; a new
   launch's first unit may be block 1, so its latent check runs on that
   unit's own seeds.  Start a fresh watchdog (and guard) bound to the new
   launch: the phase-1 logs stay on disk but no longer judge anything.

Configs: `smoke.json` (unchanged v2 smoke: N=8, 5 patches ±2 K, zero,
uniform ±2 K — deliberately **without** `sic`, it is a finished run and
adding a variable would change the identity), `main.json` (N=32: all 43
patches, 11 extras from `extras_v2`, `variables` now end with `sic`,
out_root `main_v2`), `diag_icon.json` (ICON label; sic; `diag_icon_v2`),
`diag_actual_1997.json` / `diag_actual_1999.json` (base state = the real
year's SST in the 2001 carrier; sic; `_v2`).  All share `seed_base` /
`time_seed` so cross-run comparisons keep common random numbers.  Every run
has its own `out_root`; the `run_name` fields keep their v1 labels (only
`out_root` was changed per the work card).

## Output layout

```
<out_root>/
  experiment_identity.json   # written once by the launcher; immutable
  time_table.json            # written once, prefix-extended on growth
  run_manifest.json          # config_history appends per launch (snapshot name + sha)
  configs/config_<launch_utc>.json   # immutable per-launch config snapshot
  units/<cond_id>/m<MM>/b<BBB>.npz   # INTERFACE §3 v2 unit files
  units_quarantine/<relpath>.<utc>   # invalid same-run units moved aside, bytes kept
  condition_audit.jsonl      # idempotent per (identity, cond_id, worker)
  condition_audit.jsonl.lock # flock target for audit start-repair + append
  condition_audit.fragment.<utc>     # a damaged trailing line, moved aside
  .launch.lock               # only while a launcher is running
  _tmp/                      # the watchdog / guard / --status scratch dir,
                             # created and verified at startup (R7d #10)
  logs/launch_<launch_utc>.json     # R7d: the per-launch record the
                             # watchdog binds to — launch number, snapshot
                             # name + sha256, expected workers
                             # {k, gpu, pid, proc_start_time}, per-worker
                             # unit-assignment digests; never overwritten
  logs/env_<launch_utc>_w<k>.json    # one env log per worker per launch
                             # (internal launch_utc must match the name)
  logs/worker_<k>_<launch_utc>.log   # per-launch worker stdout/stderr,
                                      # never overwritten (R7c #8);
                                      # logs/worker_<k>.log is no longer used
  logs/worker_<k>.pid        # last launch's pid per worker slot
  logs/progress_w<k>.jsonl   # progress incl. quarantine and latent_capture
                             # events; done lines carry the launch stamp
  logs/watchdog.jsonl        # one watchdog status line per interval
                             # (launch, tmp, workers, gaps, problems)
  logs/watchdog_heartbeat_<launch_utc>.json   # written every watchdog cycle
                             # (utc, epoch, cycle, pid, launch, tmp) — the
                             # guard's lifeline
  logs/watchdog_stop_<utc>.json      # stop-loss record (see the field list)
  logs/guard_stop_<utc>.json         # the guard's stop-loss record
  logs/watchdog_done_<utc>.json      # run-complete record; stop and done
                             # records carry their launch — the guard binds
                             # on it (G3r11)
```

Conditions: `base` → manifest patches in manifest order (warm, cold per
patch) → extras selected by `extra_ids` in **extra-manifest order**.  Each
selected patch needs exactly one warm and one cold file.

## 与接口的关系 (conventions this card adds to INTERFACE.md v2)

The interface file itself is the client's to edit; these are the new
runner-side contracts that should be reflected there:

- **配置快照 (config snapshot)**: `<out_root>/configs/config_<launch_utc>.json`
  holds the launching config's bytes — read once, so parse / hash / snapshot
  cannot diverge — immutable (refuses to overwrite); workers run on the
  snapshot and verify it is registered in `config_history` (name + sha256).
- **启动锁 (launch lock)**: `<out_root>/.launch.lock` via `O_CREAT|O_EXCL`,
  removed on exit, `--break-stale-lock` for leftovers; the launch stamp's
  commit-name collisions and all other read-only gates run before any
  write, so a refused launch cannot alter an existing run (not even extend
  the time table).
- **隔离目录 (quarantine)**: invalid same-run units move to
  `<out_root>/units_quarantine/<relpath>.<utc>`; foreign-identity units
  refuse; `--status` reports valid / invalid / missing / unexpected and
  separates **units complete** from **run complete** (manifest incl.
  `units_expected` + snapshot hashes, identity, time table, unit
  attribution, condition audit incl. line schema + coverage + pairwise
  cross-worker rules, env logs bound per launch–worker), exiting nonzero
  when the run is incomplete.
- **单元归属 (unit attribution, R7c #5)**: progress done-lines carry the
  launch stamp; a run is complete only when every VALID unit is attributable
  to a registered (launch, worker) — missing or silent progress logs are
  themselves an incompleteness, and the audit / env-log coverage sets are
  derived from this attribution.
- **worker 日志 (worker logs, R7c #8)**: stdout/stderr of worker k of
  launch S go to `logs/worker_<k>_<S>.log`, one file per worker per launch,
  never overwritten (`logs/worker_<k>.log` is gone); `--status` and the
  watchdog read them per launch (normal end = an
  `all N units complete` line).
- **启动记录 (launch record, R7d)**: 每次启动写 `logs/launch_<stamp>.json`
  （启动编号、配置快照名 + sha256、预期 worker 清单 `{k, gpu, pid,
  proc_start_time}`——可取时用 Linux `/proc/<pid>/stat` 第 22 字段；读取不到、
  worker 在记录落盘前已退出或平台无 `/proc` 时为 null——以及每 worker 的单元
  分配摘要：数量 + 排序单元键的 sha256）；一次性、
  不覆盖，同名启动在只读阶段即被拒绝。`--status` 与看门狗都会把记录里的
  摘要与按快照重算的 partition 核对。null 在记录结构上合法；若该 pid 仍活着，
  Linux 核验无法取得并匹配启动时刻则是 `mismatch`（控制丢失）。
- **看门狗 (watchdog)**: `watch_run.py --config
  <out_root>/configs/config_<stamp>.json --launch <stamp>
  --interval 120`，via `setsid` independent of
  any ssh session.  完成与 ERROR/Traceback 判断**只看当前启动的**
  `logs/worker_<k>_<stamp>.log`（历史日志保留但不参与判断）；worker 正常
  结束 = 当前启动日志有 `all N units complete`（N 与记录一致）**且进程已退
  出**；每个预期 worker 用记录里的 pid + 命令行 + `/proc` starttime 核身份，
  找不到或身份不符 = **控制丢失**（停掉其余已确认 worker，绝不向身份不符的
  进程发信号）。停止条件：worker 无完成行退出、控制丢失、当前启动日志含
  ERROR/Traceback、zero ≠ base（**逐字节**，+0.0 ≠ −0.0）、latent 捕获记录
  缺失 / 不合 schema / 非首采样单元 / 跨 worker 同种子哈希不一致、审计行
  不一致或畸形（worker=[] 为具名问题而非 TypeError）、单元校验失败、运行中
  快照 / 时间表 / assignment 问题（首次发现即停），或环境 / progress 缺证
  （连续 2 个循环）。每次发 SIGTERM / SIGKILL 前都**重新核验身份**；
  `logs/watchdog_stop_<utc>.json` 分别给出 `signalled_pids_all_exited` 与
  `expected_workers_all_exited`；降级时后者固定为 false，另由
  `identified_workers_all_exited` 表示精确命令行识别集合是否全部确认退出，并记录
  `identity_recheck_failures` 与 `mismatched_pids_not_signalled`。看门狗自身
  的任何失败（`<out_root>/_tmp` 不可用、心跳 / 状态行写失败、检查中的异常）
  都转为具名问题并走受控止损；每循环写
  `logs/watchdog_heartbeat_<stamp>.json`。全部预期 worker 正常结束后清空增量
  缓存、做完整收尾检查（含重新逐字节比较全部 zero/base 配对），通过则
  `logs/watchdog_done_<utc>.json`、exit 0。G3r8: 运行中的审计检查只看已有
  的行（逐行 schema + 同条件跨 worker 两两比较；残缺尾行按读取端规则跳过），
  文件不存在记 `audit: not yet written`、不要求覆盖 —— 覆盖（每个写过单元的
  (cond, worker) 都有行）只在收尾的完整性检查里判。After a stop: 单元文件 /
  审计尾损 → quarantine + recompute / 修复回填（同身份同目录）；**丢失环境
  或进度日志普通重启不会补回**（新启动只写自己的 env 日志，跳过的单元不再
  写 done 行）→ 恢复真实备份，或按失证处理（该 run 保持 run complete:
  no）；code / input / definition problems → new identity + new directory.
- **守护 (guard, R7d/G3r11)**: `watch_run.py --guard --config
  <out_root>/configs/config_<stamp>.json --launch
  <stamp> --stale 600`。只做一件事：心跳超过 `--stale` 秒未更新、或看门狗
  进程已退出却没有（晚于最后一次心跳、且**绑定本启动**的）done / stop 记录
  → 停掉本启动全部已确认 worker 并写 `logs/guard_stop_<utc>.json`。终止记录
  按启动绑定（G3r11）：只有可读 JSON 且 `launch` 字段等于本启动编号的
  done / stop 才算——同一 run 里早期启动（如第一阶段）留下的记录、不可读
  的或缺 `launch` 的一律不算，只在守护输出里点名一次，不退场、不止损；
  出现**本启动**的终止记录则退出 0。守护可以先于看门狗启动：本启动的心跳
  文件尚不存在时最多等 `--stale` 秒（从守护启动计时，期间每循环打印
  waiting for the first heartbeat），超时仍无心跳 → 止损（理由 watchdog
  never wrote a heartbeat within --stale s of the guard start）。心跳里的
  `launch` 字段不是本启动编号 → 具名问题并止损。看门狗与守护都在启动时
  创建并验证 `<out_root>/_tmp`（tempfile 显式 `dir=`），路径写进心跳与状态行。
- **兜底监督 (last-resort supervisor, R7g/R7h)**:
  `last_resort_supervisor.py --out-root <out_root> --launch <stamp>
  --interval 30 --grace 180` 独立于前两层查询进程表。正常 helper 严格按
  **看门狗 → 守护 → 监督** 启动，日志记录三者实际 pid、完整命令和最终退出码。
  看门狗负责运行内容与 worker 身份，守护负责看门狗心跳，监督负责“两个监控
  都不在但 worker 仍在”的最后清理。监督只按 JSON 的 `launch` 字段绑定终止
  记录，不按文件名；见记录后仍查询一次进程。严格识别的遗留 worker 会继续
  清理（exit 1）；查询不完整或旧停止记录未确认全部预期 worker 退出时写
  `manual_intervention_required: true` 并 exit 2；只有完整查询确认无 worker，且
  已有终止记录为 done / 明确全退时才 exit 0。监控/worker argv 的空格、等号、
  唯一前缀形式共用同一个解析器，重复绑定一律不匹配。
- **重试边界**: 快照、时间表、assignment、worker/进程身份、日志错误、单元
  校验、zero/base、latent 与审计内容错误均是**首次发现即停**。只有可能由
  “单元先落盘、done/env/audit 后落盘”造成的运行中 evidence gap 才连续两轮
  确认；守护/监督的 interval、stale/grace 是轮询与失联时限，不是把内容错误
  延迟两轮。
- **`audit_times`**: the condition audit (and `--verify-latents`) always
  encode-compare at the run's earliest month, block 0 — four fixed times,
  recorded in every audit line; no per-unit times.
- **条件审计的判定与幂等**: nonzero perturbations must produce a finite,
  nonzero encoded-condition change with `n_changed > 0`; `base`/`zero` must
  be exactly 0; records are keyed by (`identity_sha256`, `cond_id`,
  `worker`) and written once; the worker takes an exclusive flock on
  `condition_audit.jsonl.lock` at start (before any skip/backfill
  decision) and at every append — the tail repair judges the last
  non-empty line by whether it parses as a complete JSON record (complete
  record missing its newline → newline appended; damaged line with or
  without a trailing newline → `condition_audit.fragment.<utc>`, file
  truncated back to the last complete record) — and a worker start
  backfills lines lost while all its units stayed valid.
- **条件审计的逐行与跨 worker 规则** (the client's INTERFACE wording):
  every line carries all required fields with finite values; base/zero are
  exactly 0; (`identity_sha256`, `cond_id`, `worker`) is unique; and within
  one (`identity_sha256`, `cond_id`) **all pairs** of worker lines agree —
  the 1° and HEALPix integrals to 1e-6 relative, `max_abs_hpx_K` and
  `n_pix_changed` equal, and equal `audit_times` imply equal encoded
  fields; `--status` and the watchdog enforce them.
- **`--verify-latents [--save-npz]`**: server acceptance subcommand — the
  latents **captured from `core_model._sample_with_latents`** (not a
  bypass) are checked per-seed bitwise, distinct across k and
  condition-independent; per-variable global means + sic min/max are
  printed; `--save-npz` writes the 12 full outputs + full latent hashes
  for cross-GPU bitwise comparison; writes no units.
- **通道来源记录 (channel provenance)**: each worker's env log records,
  for every stored variable, its `core_model.era5_mask` / `icon_mask`
  booleans (or an error string when those attributes are unavailable), so
  radiation diagnostics can label which branch filled each channel.
- Also: `variables` gains `sic` in main/diag configs (not smoke); extras_v2
  adds `ATL36_w1`/`ATL36_c1` (±1 K, pair `ATL36_a1`); the unified pair rule
  now requires **exactly two selected arms** per `pair_id` (a lone selected
  arm is an audit error, no longer tolerated silently).

## Tested locally vs server-only

Locally (this machine, Python 3.14/numpy 2.5, no torch/xarray/earth2grid):
`tests/test_runner_core.py` (time table incl. hand-sorted value and Feb
168/169 bound, read-only `time_table_problems`, seeds, units/partition,
window/base incl. actual-year base, climatology, interp, exact cell areas,
unit files incl. the R7 dtype/shape counterexamples — float seeds, month
1.9, block 0.9, NaN/inf/negative/float32 wall_s, int variables — the R7b
`config_sha256` counterexamples ([NaN, Inf] array, non-hex, wrong length,
unregistered snapshot), quarantine, identity, manifest rules incl. duplicate
cond_ids and deleted null-valued keys, the condition-record required-key
contract, the status-completeness rules (audit line schema incl. NaN /
missing-key / wrong-type / duplicate-key / base-zero-semantics
counterexamples and the pairwise cross-worker comparison incl. a third
worker's bad line, unit attribution incl. unregistered-launch and
silent-progress-log counterexamples, env logs bound per launch–worker,
`manifest_problems` incl. `units_expected` / deleted condition key /
snapshot-hash mismatch) and config + shipped configs),
`tests/test_run_worker_mock.py` (mock end-to-end: injection failure
detection, crash/resume bitwise identity, pairing, condition audit incl.
`audit_times`/idempotency/verdict, the R7b truncate → repair → append →
re-read → resume cycle plus the two R7c boundaries — a complete final
record missing only its newline and a damaged last line that CARRIES its
newline, both repaired at worker start with nothing to append, then an
idempotent resume — the valid-units
backfill, the first-unit latent capture incl. the repeat-first-seed
sampling counterexample, batch-1+4 equivalence checks incl. attribute
restore and the one-stream counterexample, `--verify-latents` on captured
latents incl. `--save-npz` and the repeat-first-seed / SST-dependent
counterexamples, worker manifest freeze incl. the tampered amp/dSST-hash,
duplicate-base and deleted-null-key counterexamples plus snapshot
registration, quarantine incl. the foreign-identity refusal, launcher main
end-to-end with fakes incl. the 8-blocks+ICON untouched-run, mid-precheck
config-edit and snapshot-name-collision counterexamples, live worker_3,
lock/`--break-stale-lock`, config snapshot, per-launch worker-log naming
+ collision refusal, and `--status`
valid/invalid/missing/unexpected + units-vs-run completeness incl. the
empty-audit/no-env-logs counterexample **and the five R7c #5
counterexamples as regressions**: audit emptied + progress logs deleted
(every valid unit unattributed), the restarted worker 2's env log deleted
(named per launch–worker), a required audit metric deleted, wrong
`units_expected` + a deleted condition key, and a third worker's
wrong-integral / NaN audit lines, **plus the R7d launcher-record tests**:
the launcher writes `logs/launch_<stamp>.json` with the expected workers /
assignment digests, `--status` prints it, and a tampered digest is named,
**plus the R7e launch-failure-window tests**: the record write failing
after four real worker subprocesses, a partial spawn (the 3rd `Popen`
raising) and a SIGINT inside the window each stop and reap exactly the
started workers, write `logs/launch_failed_<stamp>.json` (k / gpu / pid /
returncode / confirmed_exited per worker) and exit nonzero with NO launch
record; the cleanup escalates to SIGKILL for a TERM-ignoring worker; the
real `spawn_workers` populates the trusted child list),
`tests/test_run_checks.py` (the new module directly: launch-record
structure / overwrites / common nested JSON type substitutions are named
without raising; explicit huge-epoch, huge-worker-count, and pid-max
boundaries; assignment
digest vs the snapshot's recomputed partition; `proc_start_time`;
`ensure_run_tmp` incl. an unwritable out_root; history association incl.
the R7d counterexamples — an entry rewritten to `n_blocks=8 /
cond_ids=["base"]`, a shrinking second entry, a missing snapshot, the
manifest disagreement; the env log whose internal `launch_utc` names
another launch; the unit attributed to launch 2 while carrying launch 1's
snapshot sha; the audit type gate (`worker=[]` named, no TypeError, the
frozen checker still running behind it); byte-level zero/base with a
+0.0/−0.0 pair that `np.array_equal` accepts; every latent-record
counterexample (shape `[4]`, a disagreeing dtype, an unknown cond, another
well-formed hash set, wrong seeds, malformed fields, a record that is not
the first sampled unit); evidence gaps (audit / env / progress lost,
out-of-assignment done lines); `snapshot_cond_ids` and launch-filtered
progress writers; `--status` judging existing launch records; **R7e
regressions** on the REAL fixture record
(`tests/fixtures_r7e/acc_v7b_launch_20260919T170911Z.json`): a deleted
worker / duplicate pid / pid 0 / a shrunken assignment each named;
`verify_worker` strictness on a simulated `/proc` host (an unreadable
current start time or a record without one → mismatch, never match); the
stop path over a record containing pid 0 (both exit booleans false,
`confirmed_exited` false, `os.kill` never called with 0 or 1 — recorded
via monkeypatch); the latent **model spec** (`CBOTTLE3D_LATENT_SPEC`):
single and consistently-wrong `[4,1]` shapes and `float64` dtypes
rejected, the REAL stage-1 record
(`tests/fixtures_r7e/main_v2_progress_w0_line1.jsonl`) passes,
`spec=None` keeps the consensus-only mode; `run_file_problems` (missing /
byte-changed snapshot, missing / rewritten time table, propagated
assignment problems, (mtime, size)-cached hashing); the all-launch env-log
rule and the validated-unit attribution loss in `evidence_gaps`),
`tests/test_watch_run.py` (the
watchdog on a complete mock run incl. a zero condition: normal end →
`watchdog_done` + exit 0 incl. the CLI entry and the `--launch` flag;
a worker exiting without
completion → stop, the other fake worker SIGTERM'd and dead, full stop
record with the two distinct exit booleans; ERROR/Traceback in a log →
stop; zero ≠ base → stop (the unit
itself still valid); **R7d #2**: a record pid failing identity → control
loss (mismatched pid never signalled and surviving, the verified worker
stopped), an expected pid gone → control loss, and a victim whose command
line flips between check and signal → not signalled, named in
`identity_recheck_failures`; missing / seed-invalid latent-capture records
→ stop; a failed
unit and an inconsistent cross-worker audit → stop; all workers complete
but the run incomplete → stop with the completeness reasons; the status
line schema of `logs/watchdog.jsonl` (launch, tmp, pending evidence gaps);
**R7d #1 regressions**: the two-phase append (old completion lines do not
satisfy the new launch; phase 2 finishes normally, history preserved) and
the restart after a historical ERROR launch; **R7d #3**: an exception
inside a check and an unwritable heartbeat both become controlled stops;
the guard (fresh heartbeat → idle; stale heartbeat / dead watchdog without
a terminal record → `guard_stop` with the workers stopped; a done record →
stands down, exit 0); **G3r11 guard binding**: an earlier launch's done
(newest mtime, this launch's heartbeat not yet written) no longer stands
the guard down — it waits for the first heartbeat (grace up to `--stale` s
from its own start, then a stop saying the watchdog never wrote one), and
after the heartbeat another launch's stop, a launch-less done and an
unreadable record all count for nothing (named once), while a heartbeat
naming another launch is a named stop; **R7d #4**: audit / env / progress lost while units
are complete → one cycle of grace, then a stop naming the gap; **R7d #5**:
a tampered history entry fails the final acceptance; **R7d #7**: every
latent-record counterexample stops the watchdog; **R7d #12**: a ±0
byte difference (numerically equal) stops the run; G3r8 regressions: the
watchdog
started before any worker wrote an audit line (four workers alive,
loading, zero units) → several clean cycles with `audit: not yet
written` and no stop, consistent lines appearing one worker per cycle →
no stop with the audit status growing, an inconsistent line appearing
mid-run → stop with the differing workers and field named, and all
workers complete + one (cond, worker) audit line missing → the FINAL
completeness check still stops the run (coverage kept).  **R7e
regressions**: the degraded command-line stop-loss for a missing /
unreadable / JSON-array / worker-short record and for a run with no record
at all (real marker-bearing subprocesses stopped, an unmarked one never
signalled); the mid-run disappearance of the snapshot / `time_table.json`
(cycle 2) and of a historical launch's env log / progress log (two-cycle
retry) each stops the run naming the file; the guard's heartbeat field
rules (missing epoch / missing pid / NaN epoch) and a heartbeat seen once
then deleted inside the startup grace; **R7g regressions**: duplicate
identity options rejected, per-worker query exceptions isolated, canonical
snapshot path binding defeats a same-stamp different-run `out_root`
redirect in both watchdog and guard, and the independent supervisor covers
cleanup/no-monitor, monitor-present, no-worker, duplicate-argv decoys, and
fresh-heartbeat grace.  Real
subprocesses pose as workers;
the sandbox forbids `ps` and macOS has no `/proc`, so `pid_cmdline` and
`enumerate_cmdlines` are stubbed with the REAL argv of the spawned
subprocesses — classification, signals and
process liveness are real), `tests/test_inputs_audit.py`
(correct fixture passes; shifted centre, flipped amplitude, land values,
cold ≠ −warm, sha mismatch, mask bookkeeping, extra recipe mismatch,
non-opposite pair, missing inputs; R7 regressions: manifest lat_c/dlon_full
tamper with files unchanged, lon_c ±360 accepted, NaN/missing
ocean_mean_dsst_K on both sides, warm-IP13/cold-ATL36 shared pair_id,
patch/extra pair_id collision, geometry all-999/nside-1/RING/float32/lon
360, all-land and one-flipped-pixel HEALPix masks; R7b regressions: the
deleted mask.sha256 key / non-hex value / deleted mask object (audit and
`load_conditions`), deleted patch-record and extra-record keys, nside
64.9/64.0-float/non-scalar, and deterministic earth2grid fixture paths —
available+matching, available+mismatching, missing — via sys.modules
stand-ins so the suite passes unchanged on machines with the real package),
extras constructor kinds, overlap refusal, overwrite refusal;
`extras_spec_v2` + config checks; `make_uniform.py` exit 2).  All print one
PASS per check and end with `N PASS, M FAIL` (nonzero exit on any FAIL).

Server-only (cannot be verified here — the report says so explicitly): real
`CBottle3D` load and throughput; the reproduced sampling path against the
real wrapper (both start-up checks and `--verify-latents` are exactly the
detectors); `model.sst_regridder`'s input shape/dtype; the `condition`
member of `get_cbottle_input`'s return; xarray-backed injection (mocked
locally with numpy semantics); earth2grid geometry (the comparison logic is
tested with a stand-in); `core_model.era5_mask`/`icon_mask` (error-string
path tested); real nvidia-smi / pid / spawn / lock paths (their pure
decision functions are tested); checkpoint hashing via the earth2studio
package (tested with temp-file stand-ins through `hash_files`); `sic` being
in the server's 45-entry model lexicon.

## Known limitations / decisions

- **Time-table growth**: a strict "file must equal the recomputation" rule
  would deadlock the allowed n_blocks growth, so the launcher accepts a
  block-prefix and extends the file at commit time; any already-written
  time changing refuses.  Workers still demand an exact match with their
  config.
- **Env-log stamp / manual restarts**: the launch stamp is compact UTC
  (`%Y%m%dT%H%M%SZ`); the env log, the config snapshot and the worker log
  of a stamp are never overwritten.  Since R7c #5 the launch stamp is also
  what progress done-lines carry and `--status` attributes units by, so a
  manually restarted worker must run under a **registered** launch — in
  practice: relaunch through `launch_workers.py` (a new stamp, appended to
  `config_history`) rather than a bare `run_worker.py` with an ad-hoc
  `--launch-utc`.
- **Pair selection**: the unified audit demands exactly two selected arms
  per `pair_id` with opposite nonzero amps and matching metadata — a lone
  selected arm is now an error (v2 was lenient).  `make_extra_conditions`
  already demanded complete opposite pairs within one spec run.
- **Condition audit calls** `get_cbottle_input` twice per (identity,
  condition, worker) — only on first injection, not per unit; always at
  `audit_times`, so the encoded-diff numbers are comparable across workers
  and dates (R7 #6: `R(dSST)` is the nominal regridded perturbation; the
  float32 injection's actual difference is separately bounded by the two
  injection checks).
- Variables are checked against `model.VARIABLES` at worker start (45-entry
  lexicon on the server: 32 3-D + 13 surface), not in `load_config`.
- `--status` re-validates every expected unit against the manifest and
  identity payload (not just file counts); unexpected files under `units/`
  are listed, never counted; since R7b #5 (and R7c #5's attribution +
  schema + manifest rules) the exit code is nonzero unless the run is
  *complete* (units, manifest incl. `units_expected` + snapshot hashes,
  identity, time table, unit attribution, condition audit incl. line
  schema / coverage / pairwise cross-worker rules, env logs) — a run whose
  units are all valid but whose bookkeeping is broken reports
  `units complete: yes` / `run complete: no`.
- The watchdog's per-interval unit and zero/base checks are mtime-keyed
  (one full validation pass at start, then only new/changed files; the
  FINAL acceptance clears the caches and re-compares every zero/base pair
  byte-level).  Its pid guard identifies workers through the launch record
  (pid + `/proc/<pid>/cmdline`, starttime from `/proc/<pid>/stat`, `ps`
  fallback for the command line only — platforms without `/proc` rely on
  the command line alone).  One watchdog — and one guard — per launch:
  restart both after relaunching.  `watchdog_done`/`watchdog_stop` record
  names use one-second UTC stamps — do not start two watchdogs for one run
  within the same second.  Launches made before the R7d rework have no
  `launch_<stamp>.json`; since the R7e rework a monitoring start without a
  usable record runs the **degraded command-line stop-loss** (see the R7e
  section) instead of refusing — relaunch through the current launcher to
  get a record; `--status` judges only the launch records that exist.
- The audit flock (`fcntl.flock`) is POSIX-only — fine for both targets
  (macOS local, Linux server), not for Windows.
- Code targets both numpy 1.26 (server) and 2.x (local): no numpy-2-only
  APIs; Python ≥ 3.10 syntax only.
