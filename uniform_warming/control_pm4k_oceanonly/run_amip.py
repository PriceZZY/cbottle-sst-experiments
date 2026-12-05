"""cBottle Phase 3 — AMIP-default monthly climate generation (calibration run).

PURPOSE
=======
Generate 432 months (1979-01 .. 2014-12) x 4 ensemble members (base seeds
42/43/44/45) = 1728 samples of cBottle climate fields conditioned on the
default (unperturbed) AMIP midmonth observed SST, map the outputs to AIMIP
variable names, and store one compressed float32 npz per sample plus a
running per-member global-mean CSV. Used to calibrate against the NVIDIA
official aimip archive.

This revision incorporates the Codex preflight audit (2026-07-23): fixes for
B-1/B-2/B-3/B-4, M-2/M-3/M-4/M-6/M-7, metadata for M-1/M-5/M-8, and the
N-1/N-2/N-3 hardening items.  Each change is tagged with its audit ID in a
comment.  Dispositions in scripts/preflight_disposition.md.

INTERFACE CONCLUSION (verified against installed sources, 2026-07-23)
=====================================================================
The correct class is ``earth2studio.data.CBottle3D`` (a *data source*, in
``earth2studio/data/cbottle.py``), NOT the ``CBottleInfill`` diagnostic used
in the smoke test:

* ``CBottle3D.__call__(time, variable)`` implements exactly
  "timestamp + monthly AMIP SST -> full generated field": it builds the
  conditioning via ``get_cbottle_input()`` which
  - linearly time-interpolates ``tosbcs`` (+273.15) from the package's
    ``amip_midmonth_sst.nc``, regrids lat/lon -> HEALPix level 6 (nest),
    and encodes it with ``cbottle.datasets.dataset_2d.encode_sst``;
  - computes ``second_of_day`` / ``day_of_year`` scalars from the timestamp
    (solar conditioning);
  - sets the *entire* target to zeros with channels [38, 39, 42]
    (rlut, rsut, rsds) NaN-masked, i.e. NO observed field conditioning:
    the diffusion model generates all 45 channels freely, ERA5 modality
    label (``DatasetModality.ERA5``, one-hot class 1 of 1024).
  - ``CBottleInfill`` by contrast REQUIRES at least one observed input
    field to infill from — wrong tool for free-running climate generation.
* Model: ``MixtureOfExpertsDenoiser.from_pretrained([3 checkpoints],
  (100.0, 10.0))``, EDM sampler, default ``sampler_steps=18``,
  ``sigma_max=200`` (``CBottle3D.load_model`` defaults; kept as-is).
* Valid time range enforced by ``CBottle3D._validate_time``:
  1940-01-01 <= t < 2022-12-16T12. Our 1979-2014 window is inside it.
* Timestamps: we use the *native midmonth node times of amip_midmonth_sst.nc*
  (e.g. 1979-01-16T12:00, 1979-02-15T00:00) so the linear interpolation
  returns the exact tosbcs midmonth value — "default SST, no perturbation".
* SST source: EARTH2STUDIO_CACHE=$CBOTTLE_WORK/cache ->
  cache/cbottle/amip_midmonth_sst.nc (PCMDI-AMIP-1-1-9 tosbcs, 1870-2022).
  The three checkpoints are cached in the same dir; loading is offline.
* HEALPix padding: healpixpad_cuda extension is not built on this machine
  (no nvcc), so every generation call runs inside
  ``earth2grid.healpix.pad_backend(PaddingBackends.indexing)`` (pure torch),
  same workaround as the passing smoke test.

SEED / ENSEMBLE DESIGN (important correctness finding)
======================================================
``CBottle3d.sample`` (cbottle/inference.py line 488) builds its latent RNG as
``StackedRandomGenerator(device, seeds=[seed] * batch_size)`` — i.e. every
element of a batch gets an IDENTICAL latent, and the seed is re-used for
every internal batch of one ``__call__``. Naively batching months (or
members) in one call would therefore produce identical/correlated latents.

Fix implemented here: ``StackedRandomGenerator`` is monkeypatched
(``_PerElementSeedSRG``) to substitute an explicit per-element seed list set
by this script before each call. Each sample's latent seed is

    latent_seed = member_base_seed * 1_000_000 + month_index    (< 2^32)

with month_index in [0, 431] = the CANONICAL calendar index of the month in
1979-01 .. 2014-12 (B-2: no longer the SST-axis encounter order, though the
two coincide for a well-formed axis, which is verified at startup).  Unique
and deterministic per (member, month) and *independent of batch composition*,
so resume/re-runs and the single-sample fallback reproduce the same latents.
``StackedRandomGenerator`` seeds one ``torch.Generator`` per batch element
(diffusion_samplers.py line 214), so per-element substitution is exact.

B-3: the patch is *attested*: the patched constructor may only run while the
runner has armed a seed context, must run EXACTLY ONCE per model call, and
must consume a seed list of exactly the block length. After the model call
the runner asserts calls == 1 before accepting the data; zero patched calls
(e.g. a rebound library reference bypassing the patch) raises and the block
is discarded.  Unarmed constructions raise immediately.

VARIABLE MAPPING cBottle(earth2studio names) -> AIMIP
=====================================================
See ``AIMIP_SURFACE_MAP`` / ``LEVEL_MAP`` dicts below (single source of
truth, docstrings per entry) and protocol.md for the rendered table.

M-5 (verified 2026-07-23 against the installed cbottle package CDL metadata,
cbottle/datasets/dataset_2d.py, and numerically on 7 real generated samples):
native units are declared by the training-data CDL —
``pr: kg m-2 s-1`` (a FLUX, no accumulation conversion needed),
``pres_msl: Pa``, ``rlut/rsds/rsut: W m-2``, ``tas: K``, ``uas/vas: m s-1``,
``prw: kg m-2``, ``clivi: kg m-2``.  The earth2studio lexicon maps our
request names to exactly these native channels (tpf->pr, t2m->tas,
msl->pres_msl, tciw->clivi, u10m->uas, v10m->vas).  Numeric check on 7
samples: rlut 237.5-244.2, rsut 91-102, rsds 205-219 W m-2 (rlut>rsds>rsut
in all), pr mean ~3e-5 kg m-2 s-1 (~2.9 mm/day), prw 22.6-25.6 kg m-2,
zg500 5633-5690 m — all climatologically plausible.

N-3: the model vocabulary has 45 channels; we map 43. The 2 unmapped are
``tclw`` (total column cloud liquid water, native cllvi) and ``sic`` (sea
ice concentration) — neither is in the AIMIP 18-variable list.

Not mappable from the AIMIP 18-variable list: ``huss`` and ``ps`` (no
near-surface specific humidity and no surface pressure channel — only msl).
M-1: ``ts`` is stored from cBottle ``sst``: over ocean it is the conditioned
SST analogue; over land the values are NOT a physical skin temperature. The
ocean-only contract is machine-recorded in every npz meta (``ts_contract``);
the CSV ``ts`` column is an UNMASKED diagnostic mean, not a calibration
quantity. ``zg{p} = z{p} / 9.80665`` (cBottle Z is geopotential in m^2 s^-2;
verified z500 global mean ~5.39e4 m^2 s^-2 -> zg500 ~5633-5690 m).
Precipitation ``pr`` may contain small negative diffusion artifacts;
negatives are COUNTED AND RECORDED in the heartbeat/CSV but not clipped.

M-8: each sample is a SINGLE solar-time-conditioned midmonth snapshot
(native SST node time, 00Z or 12Z), NOT a monthly mean.  Every npz meta
records ``temporal_semantics`` and ``monthly_mean_verified: false``; the
comparison against the official aimip archive must reconcile cell_methods
before treating these as like-for-like (accepted-risk disposition).

ENGINEERING BEHAVIOR (frozen protocol)
======================================
* Output: $CBOTTLE_WORK/runs/amip_default/mNN_YYYYMM_seedS.npz
  (float32, np.savez_compressed, atomic tmp+rename), NN = member index 01-04.
* Resume: existing npz files are skipped; global-mean CSV rows are back-
  filled from existing npz if missing (heartbeat line marked RECOVERED, N-2).
* Heartbeat: one line per attempt in runs/amip_default/heartbeat.log
  (append-only log; the keyed CSV ledger is the deduplicated source of
  truth per sample, N-2).
* CSV ledger (M-4): validated keyed upsert — parse+validate every row,
  drop corrupt rows, sort by yyyymm, atomic tmp+fsync+os.replace rewrite.
* Quality gate (B-4): before save, every field must be finite with nonzero
  range; tas/psl/radiation/pr/prw/ts envelope checks + zg monotonicity;
  BLAKE2b(tas) digest manifest rejects identical same-month fields across
  members; per-variable min/max/mean/std persisted in npz meta.
* Batching: --batch B in [1,8] (default 4) groups missing months of one
  member into one model call. Any batched-call exception -> fallback to
  single-sample for that block; sample failures are counted PER SAMPLE in
  order (M-3); 10 CONSECUTIVE failures -> fatal. ENOSPC/EDQUOT/EROFS and
  budget exhaustion are immediately fatal, never retried.
* Flags (B-1): `.done`/`.FAILED` are written atomically and mutually
  exclusively; `.done` is removed at the start of every generation attempt
  and written ONLY after a full canonical inventory (4 seeds x 432 months =
  1728 distinct readable npz with the exact expected key set + 432 valid
  CSV rows per member). A subset run never writes global .done early.
* Seeds CLI (B-1/M-7): only unique nonempty subsets of {42,43,44,45}.
* N-1: exclusive pid lock; stale *.tmp.npz cleanup; startup+per-block free
  disk check; cumulative 300 GB output budget enforced before every write.

PM4K EXTENSION (2026-07-23, build phase — audited core logic unchanged)
========================================================================
Three additive, default-preserving parameters for the +-4K SST experiments
(see scripts/pm4k_protocol.md):

* ``--outdir DIR``   : run directory (default: the frozen amip_default).
  All derived paths (.done/.FAILED/.lock/heartbeat/digests/CSVs/npz) follow.
* ``--sst-file F``   : replace the conditioning SST dataset AFTER model load
  with F (opened exactly like the package default: engine="netcdf4",
  cache=False, .load()).  The lat/lon/time axes of F are asserted to be
  IDENTICAL to the package default, so the bilinear regridder built in
  ``CBottle3D.__init__`` from the default axes remains exactly valid and
  ``month_list`` semantics are unchanged.  Default: package default SST.
* ``--gate-shift K`` : shift the TEMPERATURE-family B-4 envelope bounds
  (tas_min/tas_max/ts_mean) by K kelvin.  Rationale: calibration pointwise
  tas_max reached 326.8 K vs the 330 K gate — a +4K experiment would trip
  the gate on valid warm samples.  Non-temperature envelopes have >=30%
  margin under +-4K and are NOT shifted.  Default 0.0 = bit-identical
  original gate.  Recorded in every npz meta as ``gate_shift_K``.

With all three defaults the script is behavior-identical to the audited
calibration version (regression-verified: resume dry-run skips 1728/1728).

PM4K v2 (2026-07-23, post-preflight-audit: B-1/M-1/M-5/m-1 fixes)
=================================================================
* B-1: ``--sst-file`` inputs are AUTHENTICATED before use: tosbcs
  dims/shape/dtype/units, pinned base SHA-256, final freezing-point-policy
  attributes, ``perturbation_delta_K == --gate-shift`` coupling, optional
  ``--expect-sst-sha256`` full-file digest. Every run directory carries an
  immutable ``run_config.json`` identity manifest (written once, chmod 444);
  an existing directory whose manifest differs from the live configuration
  is REFUSED (exit 3, no flags touched). Every npz meta carries the full
  forcing identity; resume and the canonical inventory parse every existing
  npz meta and require an exact match to the manifest — filename/key
  presence alone is never trusted again.
* M-1: ``--gate-shift`` now expands the temperature gates OUTWARD only
  (``gate_bounds()``): the forcing-facing tail moves by the shift, the
  opposite tail keeps the original calibration bound.
* M-5: outdir/SST paths are resolved with ``realpath``; the frozen
  calibration directory is additionally protected by ``os.path.samefile``.
* m-1: validation uses the same shared gate predicate as generation and
  records the run manifest plus per-sample latent seed, tas/ts/prw means
  and gate margins in validate_stats.json.
* ``--preflight-only`` [--expect-existing N]: STRICTLY READ-ONLY
  configuration check — validates the requested config, live SST/code
  hashes, the run manifest, and every existing npz meta without acquiring
  the lock, changing flags, or writing anything. Exit 0 = exact match;
  exit 3 = configuration/count mismatch; exit 1 = operational failure.

USAGE
=====
  python run_amip.py --validate      # 3 singles + 1 batch-4 block, stats JSON
  python run_amip.py                 # full run (resumable)
  python run_amip.py --seeds 42,43 --batch 4
  python run_amip.py --outdir $CBOTTLE_WORK/runs/amip_p4K \
      --sst-file $CBOTTLE_WORK/sst/sst_p4K.nc --gate-shift 4.0
  python run_amip.py --preflight-only --expect-existing 7 \
      --outdir $CBOTTLE_WORK/runs/amip_p4K \
      --sst-file $CBOTTLE_WORK/sst/sst_p4K.nc --gate-shift 4.0
"""

from __future__ import annotations

import argparse
import atexit
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone

os.environ.setdefault("EARTH2STUDIO_CACHE", "$CBOTTLE_WORK/cache")
os.environ["PATH"] = os.environ.get("PATH", "") + ":/usr/lib/wsl/lib"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

RUN_DIR = "$CBOTTLE_WORK/runs/amip_default"
DONE_FLAG = os.path.join(RUN_DIR, ".done")
FAILED_FLAG = os.path.join(RUN_DIR, ".FAILED")
HEARTBEAT = os.path.join(RUN_DIR, "heartbeat.log")
LOCK_FILE = os.path.join(RUN_DIR, ".lock")
DIGEST_MANIFEST = os.path.join(RUN_DIR, "digests.tsv")

# PM4K: run-scoped configuration; defaults reproduce the audited calibration
# behavior exactly.  Set once in main() before any run-dir I/O happens.
SST_FILE: str | None = None
SST_DESC = "amip_midmonth_sst.nc (PCMDI-AMIP-1-1-9 tosbcs, default)"
GATE_SHIFT = 0.0  # kelvin, applied to temperature-family B-4 bounds only


def rebind_run_dir(outdir: str) -> None:
    """PM4K: point every run-scoped path at outdir (called before any I/O)."""
    global RUN_DIR, DONE_FLAG, FAILED_FLAG, HEARTBEAT, LOCK_FILE, DIGEST_MANIFEST
    RUN_DIR = outdir
    DONE_FLAG = os.path.join(RUN_DIR, ".done")
    FAILED_FLAG = os.path.join(RUN_DIR, ".FAILED")
    HEARTBEAT = os.path.join(RUN_DIR, "heartbeat.log")
    LOCK_FILE = os.path.join(RUN_DIR, ".lock")
    DIGEST_MANIFEST = os.path.join(RUN_DIR, "digests.tsv")


# --- PM4K v2: forcing authentication + immutable run manifest (B-1) -------
BASE_SST_SHA256 = (
    "388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9")
FREEZING_POINT_POLICY_EXPECTED = "none_pure_mirror"  # RULING: mirror
# No-floor policies accepted by the forcing authenticator. Both share the
# load-bearing invariant freezing_point_floor_applied == 0. "none_ocean_only"
# is the ocean-only +4K provenance probe (warming only; freezing never in
# play; land pinned, ocean += 4 K); it carries mask-identity global attrs.
FREEZING_POINT_POLICIES_ACCEPTED = frozenset(
    {"none_pure_mirror", "none_ocean_only"})
GATE_POLICY = "outward_only_temperature_family_v2"   # M-1
RUN_CONFIG_NAME = "run_config.json"
RUN_CONFIG_SCHEMA = 1
FROZEN_CALIB_DIR = "$CBOTTLE_WORK/runs/amip_default"
DEFAULT_SST_PATH = os.path.join(
    os.environ["EARTH2STUDIO_CACHE"], "cbottle", "amip_midmonth_sst.nc")
# identity fields frozen into run_config.json; resume/inventory/preflight
# require an exact match (B-1)
IDENTITY_KEYS = [
    "run_config_schema", "outdir_realpath", "sst_file_realpath",
    "sst_sha256", "sst_base_sha256", "perturbation_delta_K",
    "freezing_point_policy", "freezing_point_floor_applied",
    "freezing_point_floor_K", "gate_shift_K", "gate_policy", "code_sha256",
    "model_id", "sampler_steps", "sigma_max", "modality",
    "member_seeds_canonical", "month_window", "official_comparison_status",
    # ocean-only probe mask identity (additive; None for uniform +-4K and
    # unperturbed default runs, so stored.get(k) == None keeps schema-1
    # run_config.json backward-compatible under the ensure_manifest compare).
    "perturbation_domain", "mask_source", "mask_source_sha256",
    "mask_file", "mask_file_sha256", "mask_threshold",
    "n_perturbed", "n_pinned",
]
# subset of identity fields stamped into and checked against every npz meta
NPZ_IDENTITY_KEYS = [
    "sst_file_realpath", "sst_sha256", "sst_base_sha256",
    "perturbation_delta_K", "freezing_point_policy",
    "freezing_point_floor_applied", "freezing_point_floor_K",
    "gate_shift_K", "gate_policy", "code_sha256",
]
MODEL_ID = "earth2studio.data.CBottle3D ngc cbottle@1.2 MoE(100,10)"
# B-2 disposition (pm4k_protocol.md appendix A): the official aimip-p4k
# definition presumes a masked-SST + fixed-sea-ice forcing interface and
# AIMIP Phase 1 documents divergent per-model land/ice conventions, so the
# official comparison is PROVISIONAL; the +-4K differential is unaffected.
OFFICIAL_COMPARISON_STATUS = (
    "provisional (B-2: consumed-cell equivalence with official aimip-p4k "
    "not literal; see pm4k_protocol.md appendix A)")
RUN_IDENTITY: dict = {}  # set once in main() before any run mode dispatch


class ConfigError(Exception):
    """B-1: configuration/authentication mismatch (exit code 3)."""


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_sha256() -> str:
    return file_sha256(os.path.realpath(__file__))


def authenticate_sst_file(path: str, gate_shift: float,
                          expect_sha: str | None) -> dict:
    """B-1: authenticate a perturbed SST file BEFORE any use.

    Validates tosbcs dims/shape/dtype/units, the pinned frozen base
    SHA-256, the final freezing-point-policy attributes, and the
    delta<->gate coupling; optionally pins the full-file SHA-256.
    """
    import netCDF4
    nc = netCDF4.Dataset(path)
    try:
        if "tosbcs" not in nc.variables:
            raise ConfigError(f"{path}: no 'tosbcs' variable")
        v = nc.variables["tosbcs"]
        if tuple(v.dimensions) != ("time", "lat", "lon"):
            raise ConfigError(f"{path}: tosbcs dims {v.dimensions} != "
                              "('time','lat','lon')")
        if tuple(v.shape) != (1836, 180, 360):
            raise ConfigError(f"{path}: tosbcs shape {v.shape} != "
                              "(1836,180,360)")
        if str(v.dtype) != "float32":
            raise ConfigError(f"{path}: tosbcs dtype {v.dtype} != float32")
        if getattr(v, "units", None) != "degC":
            raise ConfigError(f"{path}: tosbcs units "
                              f"{getattr(v, 'units', None)!r} != 'degC'")
        gattrs = set(nc.ncattrs())
        required = ("perturbation_delta_K", "base_file_sha256",
                    "freezing_point_policy", "freezing_point_floor_applied")
        missing = [a for a in required if a not in gattrs]
        if missing:
            raise ConfigError(f"{path}: missing global attrs {missing} "
                              "(pre-ruling or foreign SST file)")
        delta = float(nc.getncattr("perturbation_delta_K"))
        base_sha = str(nc.getncattr("base_file_sha256"))
        policy = str(nc.getncattr("freezing_point_policy"))
        floor_applied = int(nc.getncattr("freezing_point_floor_applied"))

        # Optional ocean-only mask identity (absent for uniform +-4K files;
        # coerced to JSON-serializable python types for run_config.json).
        def _opt_str(name):
            return str(nc.getncattr(name)) if name in gattrs else None

        def _opt_float(name):
            return float(nc.getncattr(name)) if name in gattrs else None

        def _opt_int(name):
            return int(nc.getncattr(name)) if name in gattrs else None

        mask_ident = {
            "perturbation_domain": _opt_str("perturbation_domain"),
            "mask_source": _opt_str("mask_source"),
            "mask_source_sha256": _opt_str("mask_source_sha256"),
            "mask_file": _opt_str("mask_file"),
            "mask_file_sha256": _opt_str("mask_file_sha256"),
            "mask_threshold": _opt_float("mask_threshold"),
            "n_perturbed": _opt_int("n_perturbed"),
            "n_pinned": _opt_int("n_pinned"),
        }
    finally:
        nc.close()
    if base_sha != BASE_SST_SHA256:
        raise ConfigError(f"{path}: base_file_sha256 {base_sha} != pinned "
                          f"{BASE_SST_SHA256}")
    if policy not in FREEZING_POINT_POLICIES_ACCEPTED:
        raise ConfigError(f"{path}: freezing_point_policy {policy!r} not in "
                          f"{sorted(FREEZING_POINT_POLICIES_ACCEPTED)}")
    if floor_applied != 0:
        raise ConfigError(f"{path}: freezing_point_floor_applied "
                          f"{floor_applied} != 0 (no-floor invariant)")
    if delta != float(gate_shift):
        raise ConfigError(f"{path}: perturbation_delta_K {delta} != "
                          f"--gate-shift {gate_shift} (B-1 coupling)")
    # ocean-only files must carry a complete, self-consistent mask identity
    if policy == "none_ocean_only":
        missing_mask = [k for k, val in mask_ident.items() if val is None]
        if missing_mask:
            raise ConfigError(f"{path}: none_ocean_only SST missing mask "
                              f"identity attrs {missing_mask}")
        if mask_ident["perturbation_domain"] != "ocean_only":
            raise ConfigError(f"{path}: perturbation_domain "
                              f"{mask_ident['perturbation_domain']!r} != "
                              "'ocean_only'")
        # Finding 1 (BLOCKER): the file's self-declared attrs are not
        # authentication. An ocean-only forcing MUST be pinned to a known-good
        # FULL-FILE SHA-256, which alone proves every byte (tosbcs values AND
        # mask attrs) matches the verified artifact. Fail closed if not pinned.
        if expect_sha is None:
            raise ConfigError(
                f"{path}: none_ocean_only forcing requires "
                "--expect-sst-sha256 <full-file sha256> (self-declared mask "
                "attrs are not authentication)")
    sha = file_sha256(path)
    if expect_sha is not None and sha != expect_sha:
        raise ConfigError(f"{path}: sha256 {sha} != expected {expect_sha}")
    out = {"sst_sha256": sha, "perturbation_delta_K": delta,
           "freezing_point_policy": policy,
           "freezing_point_floor_applied": False,
           "freezing_point_floor_K": None}
    out.update(mask_ident)
    return out


def build_run_identity(outdir: str, sst_file: str | None, gate_shift: float,
                       expect_sha: str | None) -> dict:
    ident = {
        "run_config_schema": RUN_CONFIG_SCHEMA,
        "outdir_realpath": outdir,
        "sst_file_realpath": sst_file,
        "gate_shift_K": float(gate_shift),
        "gate_policy": GATE_POLICY,
        "code_sha256": code_sha256(),
        "model_id": MODEL_ID,
        "sampler_steps": 18,
        "sigma_max": 200.0,
        "modality": "ERA5",
        "member_seeds_canonical": CANON_SEEDS,
        "month_window": "197901-201412",
        "official_comparison_status": OFFICIAL_COMPARISON_STATUS,
    }
    if sst_file is not None:
        ident.update(authenticate_sst_file(sst_file, gate_shift, expect_sha))
        ident["sst_base_sha256"] = BASE_SST_SHA256
    else:
        if gate_shift != 0.0:
            raise ConfigError("--gate-shift without --sst-file is forbidden "
                              "for the frozen +-4K design (B-1 coupling)")
        sha = file_sha256(DEFAULT_SST_PATH)
        if sha != BASE_SST_SHA256:
            raise ConfigError(f"default SST {DEFAULT_SST_PATH} sha256 {sha} "
                              f"!= pinned {BASE_SST_SHA256}")
        if expect_sha is not None and sha != expect_sha:
            raise ConfigError(f"default SST sha256 {sha} != expected "
                              f"{expect_sha}")
        ident.update({
            "sst_sha256": sha,
            "sst_base_sha256": BASE_SST_SHA256,
            "perturbation_delta_K": 0.0,
            "freezing_point_policy": "unperturbed_default",
            "freezing_point_floor_applied": False,
            "freezing_point_floor_K": None,
            # no mask for the unperturbed default (kept for identity parity)
            "perturbation_domain": None,
            "mask_source": None,
            "mask_source_sha256": None,
            "mask_file": None,
            "mask_file_sha256": None,
            "mask_threshold": None,
            "n_perturbed": None,
            "n_pinned": None,
        })
    return ident


def manifest_path() -> str:
    return os.path.join(RUN_DIR, RUN_CONFIG_NAME)


def ensure_manifest(identity: dict, readonly: bool = False) -> None:
    """B-1: immutable per-outdir run_config.json (written once, chmod 444).

    An existing manifest must match the live identity EXACTLY; in readonly
    (preflight) mode a missing manifest is a mismatch, never created.
    """
    p = manifest_path()
    if os.path.exists(p):
        with open(p) as f:
            stored = json.load(f)
        diffs = [k for k in IDENTITY_KEYS
                 if stored.get(k) != identity.get(k)]
        if diffs:
            detail = "; ".join(
                f"{k}: manifest={stored.get(k)!r} live={identity.get(k)!r}"
                for k in diffs)
            raise ConfigError(f"run_config.json mismatch in {p}: {detail}")
        return
    if readonly:
        raise ConfigError(f"{p} missing (no immutable run manifest)")
    doc = dict(identity)
    doc["created_utc"] = utcnow_iso() + "Z"
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    os.chmod(p, 0o444)
    log(f"B-1: immutable {RUN_CONFIG_NAME} written (chmod 444)")


def npz_meta_problems(z, identity: dict, name: str) -> list[str]:
    """B-1: check one OPEN npz against the run identity."""
    try:
        if "meta" not in z.files:
            return [f"{name}: npz has no meta"]
        meta = json.loads(str(z["meta"]))
    except Exception as e:  # noqa: BLE001
        return [f"{name}: unreadable meta: {type(e).__name__}: {e}"]
    probs = []
    for k in NPZ_IDENTITY_KEYS:
        if k not in meta:
            probs.append(f"{name}: meta missing {k!r} (pre-ruling sample?)")
        elif meta[k] != identity.get(k):
            probs.append(f"{name}: meta {k}={meta[k]!r} != "
                         f"{identity.get(k)!r}")
    # Finding 2: ocean-only samples MUST carry the full mask identity in the
    # nested run_config block; legacy default/+-4K runs skip this (their policy
    # is not none_ocean_only), so completed runs are unaffected.
    if identity.get("freezing_point_policy") == "none_ocean_only":
        rc = meta.get("run_config")
        if not isinstance(rc, dict):
            probs.append(f"{name}: meta missing nested run_config block")
        else:
            for k in ("perturbation_domain", "mask_source",
                      "mask_source_sha256", "mask_file", "mask_file_sha256",
                      "mask_threshold", "n_perturbed", "n_pinned"):
                if rc.get(k) != identity.get(k):
                    probs.append(f"{name}: run_config {k}={rc.get(k)!r} != "
                                 f"{identity.get(k)!r}")
    return probs


def scan_existing_samples(identity: dict,
                          check_keys: bool = True
                          ) -> tuple[int, list[str]]:
    """B-1: authenticate every existing canonical npz against the manifest;
    also flag non-canonical sample filenames. Read-only."""
    problems: list[str] = []
    n_existing = 0
    expected_names = set()
    for seed in CANON_SEEDS:
        mi = midx_of(seed)
        for ym in canonical_yms():
            p = sample_path(mi, ym, seed)
            expected_names.add(os.path.basename(p))
            if not os.path.exists(p):
                continue
            n_existing += 1
            name = os.path.basename(p)
            try:
                with np.load(p) as z:
                    if check_keys and set(z.files) != EXPECTED_NPZ_KEYS:
                        problems.append(f"{name}: bad key set")
                        continue
                    problems += npz_meta_problems(z, identity, name)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{name}: unreadable: {e}")
    for p in glob.glob(os.path.join(RUN_DIR, "m??_*_seed*.npz")):
        if os.path.basename(p) not in expected_names:
            problems.append(f"non-canonical sample file "
                            f"{os.path.basename(p)}")
    return n_existing, problems


def preflight_only(expect_existing: int | None) -> None:
    """STRICTLY READ-ONLY configuration preflight (audit checklist step 3).

    Exit 0: exact match. Exit 3: configuration/count mismatch.
    Exit 1: operational failure. Never locks, never writes, never
    touches flags.
    """
    try:
        if not os.path.isdir(RUN_DIR):
            raise ConfigError(f"outdir {RUN_DIR} does not exist")
        ensure_manifest(RUN_IDENTITY, readonly=True)
        n_existing, problems = scan_existing_samples(RUN_IDENTITY)
        if os.path.exists(DONE_FLAG) and n_existing != EXPECTED_TOTAL:
            problems.append(f".done present but {n_existing}/"
                            f"{EXPECTED_TOTAL} samples")
        if expect_existing is not None and n_existing != expect_existing:
            problems.append(f"existing sample count {n_existing} != "
                            f"expected {expect_existing}")
        if problems:
            for pr in problems[:20]:
                log(f"preflight: {pr}")
            raise ConfigError(f"{len(problems)} preflight problem(s)")
        log(f"PREFLIGHT OK: configuration authenticated "
            f"(sst_sha256={RUN_IDENTITY['sst_sha256'][:16]}..., "
            f"delta={RUN_IDENTITY['perturbation_delta_K']:+g} K, "
            f"gate_shift={RUN_IDENTITY['gate_shift_K']:+g} K); "
            f"{n_existing} existing samples verified against "
            f"{RUN_CONFIG_NAME}"
            + (f" (expected {expect_existing})"
               if expect_existing is not None else ""))
    except ConfigError as e:
        log(f"PREFLIGHT CONFIG MISMATCH: {e}")
        sys.exit(3)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        log(f"PREFLIGHT OPERATIONAL FAILURE: {type(e).__name__}: {e}")
        sys.exit(1)
    sys.exit(0)


MONTH_START_Y, MONTH_END_Y = 1979, 2014
N_MONTHS_EXPECTED = 432
MEMBER_SEEDS_DEFAULT = [42, 43, 44, 45]
# This run's canonical seed set + expected sample total. Defaults reproduce
# the frozen 4-seed x 432-month = 1728 design EXACTLY (so completed runs'
# resume/inventory are byte-for-byte unchanged). --canonical-seeds narrows
# them for a single-seed probe (e.g. 42 -> EXPECTED_TOTAL = 432); set once in
# main() before build_run_identity / any generation, inventory or preflight.
CANON_SEEDS = list(MEMBER_SEEDS_DEFAULT)
EXPECTED_TOTAL = len(CANON_SEEDS) * N_MONTHS_EXPECTED
G0 = 9.80665  # standard gravity, m s-2
STORAGE_BUDGET_BYTES = 300_000_000_000  # protocol hard cap on final outputs
SAMPLE_BYTES_HEADROOM = 165_000_000     # ~1.1x measured 148.7 MB
MIN_FREE_BYTES = 10_000_000_000         # N-1 free-space floor

# --- AIMIP mapping: single source of truth -------------------------------
# aimip_name -> (earth2studio/cbottle request name, rationale)
AIMIP_SURFACE_MAP = {
    "tas": ("t2m", "2 m air temperature, K (native 'tas'). Direct."),
    "ts": ("sst", "M-1 APPROXIMATE: cBottle 'sst' is sea surface temperature;"
                  " valid as ts over ocean only. Land values are NOT skin"
                  " temperature. Contract recorded in npz meta."),
    "pr": ("tpf", "Total precipitation flux (native 'pr', kg m-2 s-1 per CDL)."
                  " Diffusion output may contain small negatives; counted,"
                  " not clipped."),
    "prw": ("tcwv", "Total column water vapour, kg m-2 (native 'prw')."),
    "clivi": ("tciw", "Total column cloud ice water path, kg m-2 "
                      "(cBottle native name 'clivi')."),
    "psl": ("msl", "Mean sea level pressure, Pa (native 'pres_msl')."),
    "rlut": ("rlut", "TOA outgoing longwave, W m-2 per CDL. Direct."),
    "rsds": ("rsds", "Surface downwelling shortwave, W m-2 per CDL. Direct."),
    "rsut": ("rsut", "TOA outgoing shortwave, W m-2 per CDL. Direct."),
    "uas": ("u10m", "10 m zonal wind (native 'uas'), m s-1."),
    "vas": ("v10m", "10 m meridional wind (native 'vas'), m s-1."),
}
# AIMIP 18-var entries NOT producible from cBottle's 45-channel vocab:
AIMIP_UNMAPPABLE = {
    "huss": "no near-surface specific humidity channel in cBottle vocab",
    "ps": "no surface pressure channel (only mean sea level pressure)",
}
# N-3: model vocab is 45 channels; the 2 we deliberately do not map:
VOCAB_UNUSED = {
    "tclw": "total column cloud liquid water (native cllvi) — not in AIMIP 18",
    "sic": "sea ice concentration — not in AIMIP 18",
}
LEVELS = [1000, 850, 700, 500, 300, 200, 50, 10]  # hPa, cBottle's level set
# (aimip_prefix, cbottle_prefix, scale, rationale)
LEVEL_MAP = [
    ("ta", "t", 1.0, "air temperature on pressure level, K"),
    ("ua", "u", 1.0, "zonal wind on pressure level, m s-1"),
    ("va", "v", 1.0, "meridional wind on pressure level, m s-1"),
    ("zg", "z", 1.0 / G0, "cBottle Z is geopotential (m2 s-2); "
                          "zg = z / 9.80665 -> geopotential height (m)"),
]
# M-5: frozen units table (source CDL -> stored AIMIP variable units)
UNITS = {"tas": "K", "ts": "K (SST proxy, ocean-only contract)",
         "pr": "kg m-2 s-1", "prw": "kg m-2", "clivi": "kg m-2", "psl": "Pa",
         "rlut": "W m-2", "rsds": "W m-2", "rsut": "W m-2",
         "uas": "m s-1", "vas": "m s-1",
         "ta*": "K", "ua*": "m s-1", "va*": "m s-1", "zg*": "m"}


class SampleQualityError(Exception):
    """B-4: generated fields failed the pre-save physical quality gate."""


class BudgetError(Exception):
    """N-1: writing this sample would exceed the 300 GB output budget."""


def build_var_tables() -> tuple[list[str], list[str], dict[str, tuple[str, float]]]:
    """Return (source request list, aimip output list, aimip->(src, scale))."""
    mapping: dict[str, tuple[str, float]] = {}
    for aim, (src, _doc) in AIMIP_SURFACE_MAP.items():
        mapping[aim] = (src, 1.0)
    for aim_pre, src_pre, scale, _doc in LEVEL_MAP:
        for lev in LEVELS:
            mapping[f"{aim_pre}{lev}"] = (f"{src_pre}{lev}", scale)
    aimip_vars = list(mapping.keys())
    source_vars = [mapping[a][0] for a in aimip_vars]
    # M-2: the mapping must be one-to-one in both directions
    assert len(aimip_vars) == 43 and len(set(aimip_vars)) == 43
    assert len(set(source_vars)) == 43
    return source_vars, aimip_vars, mapping


SOURCE_VARS, AIMIP_VARS, VAR_MAP = build_var_tables()  # 43 channels
EXPECTED_NPZ_KEYS = set(AIMIP_VARS) | {"lat", "lon", "meta"}


# --- per-element latent seeding (see module docstring; B-3 attested) ------
_SEED_CTX: dict = {"seeds": None, "calls": 0}


def install_seed_patch() -> None:
    import cbottle.inference as cb_inf
    from cbottle.diffusion_samplers import StackedRandomGenerator as SRG

    if getattr(cb_inf.StackedRandomGenerator, "_phase3_patched", False):
        return  # idempotent

    class _PerElementSeedSRG(SRG):
        _phase3_patched = True

        def __init__(self, device, seeds):  # noqa: ANN001
            # B-3: fail-closed — construction is only legal inside an armed
            # seed context, exactly once, with a matching batch length.
            if _SEED_CTX["seeds"] is None:
                raise RuntimeError(
                    "B-3: StackedRandomGenerator constructed outside an "
                    "armed per-element seed context")
            _SEED_CTX["calls"] += 1
            if _SEED_CTX["calls"] > 1:
                raise RuntimeError(
                    "B-3: StackedRandomGenerator constructed more than once "
                    "in a single model call (internal chunking?)")
            if len(_SEED_CTX["seeds"]) != len(seeds):
                raise RuntimeError(
                    f"B-3: seed override len {len(_SEED_CTX['seeds'])} != "
                    f"library batch {len(seeds)}")
            super().__init__(device, list(_SEED_CTX["seeds"]))

    cb_inf.StackedRandomGenerator = _PerElementSeedSRG


def latent_seed(member_seed: int, month_idx: int) -> int:
    return member_seed * 1_000_000 + month_idx  # unique, < 2^32


# --- infra ----------------------------------------------------------------
def utcnow_iso() -> str:
    return (datetime.now(timezone.utc).replace(tzinfo=None)
            .isoformat(timespec="seconds"))


def log(msg: str) -> None:
    print(f"[{utcnow_iso()}Z] {msg}", flush=True)


def heartbeat(line: str) -> None:
    with open(HEARTBEAT, "a") as f:
        f.write(f"{utcnow_iso()}Z {line}\n")


def write_flag_atomic(path: str, text: str) -> None:
    """B-1: status flags are written atomically (tmp + fsync + replace)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fatal(reason: str) -> None:
    # B-1: .FAILED and .done are mutually exclusive
    if os.path.exists(DONE_FLAG):
        os.remove(DONE_FLAG)
    write_flag_atomic(FAILED_FLAG, f"{utcnow_iso()}Z {reason}\n")
    log(f"FATAL: {reason}")
    sys.exit(1)


def is_fatal_exc(e: BaseException) -> bool:
    """M-3: demonstrably global failures must not be retried 10 times."""
    if isinstance(e, BudgetError):
        return True
    if isinstance(e, OSError) and e.errno in (28, 122, 30):  # ENOSPC/EDQUOT/EROFS
        return True
    return False


def acquire_lock() -> None:
    """N-1: exclusive single-run lock with stale-pid recovery."""
    os.makedirs(RUN_DIR, exist_ok=True)
    for _ in range(3):
        try:
            fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            atexit.register(release_lock)
            return
        except FileExistsError:
            try:
                pid = int(open(LOCK_FILE).read().strip())
            except (ValueError, OSError):
                pid = -1
            if pid > 0 and os.path.exists(f"/proc/{pid}"):
                log(f"N-1: another run (pid {pid}) holds {LOCK_FILE}; exiting "
                    "without touching flags")
                sys.exit(1)
            log(f"N-1: removing stale lock (pid {pid})")
            try:
                os.remove(LOCK_FILE)
            except FileNotFoundError:
                pass
    log("N-1: could not acquire lock after retries")
    sys.exit(1)


def release_lock() -> None:
    try:
        with open(LOCK_FILE) as f:
            if int(f.read().strip()) == os.getpid():
                os.remove(LOCK_FILE)
    except (OSError, ValueError):
        pass


def cleanup_stale_tmp() -> None:
    """N-1: remove crash-orphaned temporary files at startup."""
    for p in glob.glob(os.path.join(RUN_DIR, "*.tmp.npz")) + \
             glob.glob(os.path.join(RUN_DIR, "*.csv.tmp")):
        log(f"N-1: removing stale tmp {p}")
        os.remove(p)


def check_free_space() -> None:
    """N-1: periodic free-space floor."""
    free = shutil.disk_usage(RUN_DIR).free
    if free < MIN_FREE_BYTES:
        raise OSError(28, f"free disk {free/1e9:.1f} GB below floor")


_CUM_BYTES = 0  # N-1: cumulative bytes of final canonical npz outputs


def init_cum_bytes() -> None:
    global _CUM_BYTES
    _CUM_BYTES = sum(os.path.getsize(p)
                     for p in glob.glob(os.path.join(RUN_DIR, "m??_*_seed*.npz")))
    log(f"N-1: existing canonical outputs {_CUM_BYTES/1e9:.1f} GB "
        f"(budget {STORAGE_BUDGET_BYTES/1e9:.0f} GB)")


def sample_path(member_idx: int, ym: str, member_seed: int) -> str:
    return os.path.join(RUN_DIR, f"m{member_idx:02d}_{ym}_seed{member_seed}.npz")


def area_weights(lat: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(lat))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def global_mean(field: np.ndarray, wlat: np.ndarray) -> float:
    return float(np.dot(wlat, field.mean(axis=1)))


def canonical_yms() -> list[str]:
    """B-2: the exact ordered canonical calendar 197901..201412."""
    return [f"{y}{m:02d}" for y in range(MONTH_START_Y, MONTH_END_Y + 1)
            for m in range(1, 13)]


def month_list(sst_times: np.ndarray) -> list[tuple[int, datetime, str]]:
    """B-2: axis-integrity-checked (canonical_idx, midmonth datetime, YYYYMM).

    Rejects duplicate/missing/extra in-window keys, tz-aware or non-datetime64
    axes, non-midmonth nodes, and sub-microsecond precision loss. Returns rows
    in canonical calendar order with the canonical month index (latent-seed
    input), independent of the file's encounter order.
    """
    yms = canonical_yms()
    lo, hi = yms[0], yms[-1]
    arr = np.asarray(sst_times)
    if not np.issubdtype(arr.dtype, np.datetime64):
        fatal(f"B-2: SST time axis dtype {arr.dtype} is not naive datetime64")
    found: dict[str, pd.Timestamp] = {}
    for t in arr:
        ts = pd.Timestamp(t)
        if ts.tz is not None:
            fatal(f"B-2: timezone-aware SST node {ts}")
        ym = f"{ts.year}{ts.month:02d}"
        if lo <= ym <= hi:  # zero-padded lexical compare (audit-confirmed)
            if ym in found:
                fatal(f"B-2: duplicate SST node for month {ym} "
                      f"({found[ym]} and {ts})")
            if not (14 <= ts.day <= 17):
                fatal(f"B-2: non-midmonth SST node {ts} for {ym}")
            if ts.nanosecond != 0:
                fatal(f"B-2: SST node {ts} has sub-microsecond precision that "
                      "to_pydatetime() would lose")
            found[ym] = ts
    missing = [ym for ym in yms if ym not in found]
    if missing:
        fatal(f"B-2: SST axis missing months (first 5): {missing[:5]}")
    if len(found) != N_MONTHS_EXPECTED:
        fatal(f"B-2: {len(found)} in-window months != {N_MONTHS_EXPECTED}")
    out = []
    for idx, ym in enumerate(yms):
        py = found[ym].to_pydatetime()
        if pd.Timestamp(py) != found[ym]:  # exact round-trip guarantee
            fatal(f"B-2: precision lost converting {found[ym]}")
        out.append((idx, py, ym))
    return out


# --- global-mean CSV (M-4: validated keyed upsert, atomic rewrite) --------
CSV_HEADER = "yyyymm," + ",".join(AIMIP_VARS) + ",pr_neg_pixels"
CSV_NFIELDS = 2 + len(AIMIP_VARS)


def csv_path(member_seed: int) -> str:
    return os.path.join(RUN_DIR, f"gmeans_seed{member_seed}.csv")


def csv_load(member_seed: int) -> dict[str, str]:
    """M-4: parse+validate every line; corrupt lines dropped (logged);
    duplicate keys: last wins. Returns ym -> row text."""
    p = csv_path(member_seed)
    rows: dict[str, str] = {}
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        lines = f.read().splitlines()
    body = lines[1:] if lines and lines[0].startswith("yyyymm") else lines
    if lines and lines[0].startswith("yyyymm") and lines[0] != CSV_HEADER:
        log(f"M-4: {p} header differs from expected; rows revalidated anyway")
    for ln in body:
        parts = ln.split(",")
        if len(parts) != CSV_NFIELDS:
            log(f"M-4: dropping malformed CSV row in {p}: {ln[:60]!r}")
            continue
        ym = parts[0]
        if not (len(ym) == 6 and ym.isdigit()):
            log(f"M-4: dropping bad-key CSV row in {p}: {ln[:60]!r}")
            continue
        try:
            for x in parts[1:-1]:
                float(x)
            int(parts[-1])
        except ValueError:
            log(f"M-4: dropping non-numeric CSV row in {p}: {ln[:60]!r}")
            continue
        rows[ym] = ln
    return rows


def csv_write(member_seed: int, rows: dict[str, str]) -> None:
    """M-4: sorted, atomic (tmp+fsync+replace) full rewrite."""
    p = csv_path(member_seed)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        f.write(CSV_HEADER + "\n")
        for ym in sorted(rows):
            f.write(rows[ym] + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def csv_upsert(member_seed: int, rows: dict[str, str], ym: str,
               means: dict[str, float], pr_neg: int) -> None:
    rows[ym] = (ym + "," + ",".join(f"{means[v]:.6g}" for v in AIMIP_VARS)
                + f",{pr_neg}")
    csv_write(member_seed, rows)


# --- B-4 digest manifest --------------------------------------------------
_DIG_MAP: dict[tuple[str, int], str] = {}


def digests_load() -> None:
    _DIG_MAP.clear()
    if not os.path.exists(DIGEST_MANIFEST):
        return
    with open(DIGEST_MANIFEST) as f:
        for ln in f:
            parts = ln.split()
            if len(parts) == 3 and parts[1].isdigit():
                _DIG_MAP[(parts[0], int(parts[1]))] = parts[2]


def digest_check_record(ym: str, member_seed: int, digest: str) -> None:
    """B-4: reject identical same-month tas across different members."""
    for s in CANON_SEEDS:
        if s != member_seed and _DIG_MAP.get((ym, s)) == digest:
            raise SampleQualityError(
                f"B-4: tas digest for {ym} seed {member_seed} identical to "
                f"member seed {s} — duplicated latent suspected")
    _DIG_MAP[(ym, member_seed)] = digest
    with open(DIGEST_MANIFEST, "a") as f:
        f.write(f"{ym} {member_seed} {digest}\n")


# --- B-4 quality gate -----------------------------------------------------
def gate_bounds() -> dict[str, float]:
    """M-1: temperature gates expand OUTWARD only under GATE_SHIFT.

    Only the forcing-facing tail moves (min for negative shift, max for
    positive shift); the opposite tail keeps the original calibration bound
    so a locally weak/opposite-signed response is never rejected by a
    tightened tail. GATE_SHIFT=0.0 reproduces the original envelope
    bit-for-bit. Shared by generation, validation, and preflight (m-1).
    """
    gs = GATE_SHIFT
    return {
        "tas_lo": 180.0 + min(gs, 0.0),
        "tas_hi": 330.0 + max(gs, 0.0),
        "ts_lo": 270.0 + min(gs, 0.0),
        "ts_hi": 310.0 + max(gs, 0.0),
        "prw_lo": 5.0,
        "prw_hi": 50.0,
    }


def quality_gate(means: dict[str, float], vstats: dict[str, dict]) -> None:
    """B-4: hard physical envelope; raises SampleQualityError on violation.

    Envelopes are generous (all 7 audited real samples pass with margin) and
    metadata-backed (units frozen per M-5). Radiation minima MAY be negative
    (diffusion artifacts in dark regions) so only means are gated.
    """
    for aim, st in vstats.items():
        if st["nonfinite"]:
            raise SampleQualityError(
                f"B-4: {aim} has {st['nonfinite']} non-finite values")
        if not (st["max"] > st["min"]):
            raise SampleQualityError(f"B-4: {aim} is constant/degenerate")
    # PM4K v2 (M-1): temperature-family bounds expand OUTWARD only with the
    # SST perturbation (GATE_SHIFT=0.0 keeps the original envelope).
    gb = gate_bounds()
    checks = [
        ("tas_min>=tas_lo", vstats["tas"]["min"] >= gb["tas_lo"]),
        ("tas_max<=tas_hi", vstats["tas"]["max"] <= gb["tas_hi"]),
        ("psl_mean", 9.0e4 <= means["psl"] <= 1.1e5),
        ("rlut_mean", 150.0 <= means["rlut"] <= 350.0),
        ("rsut_mean", 40.0 <= means["rsut"] <= 200.0),
        ("rsds_mean", 80.0 <= means["rsds"] <= 350.0),
        ("rlut>rsut", means["rlut"] > means["rsut"]),
        ("pr_mean", 5.0e-6 <= means["pr"] <= 1.0e-4),
        ("prw_mean", gb["prw_lo"] <= means["prw"] <= gb["prw_hi"]),
        ("ts_mean", gb["ts_lo"] <= means["ts"] <= gb["ts_hi"]),
    ]
    zgs = [means[f"zg{p}"] for p in LEVELS]  # LEVELS is decreasing pressure
    checks.append(("zg_monotonic_with_height",
                   all(a < b for a, b in zip(zgs, zgs[1:]))))
    bad = [name for name, ok in checks if not ok]
    if bad:
        raise SampleQualityError(f"B-4: envelope violations: {bad}")


# --- generation core ------------------------------------------------------
def load_datasource():
    from earth2studio.data import CBottle3D

    t0 = time.time()
    pkg = CBottle3D.load_default_package()
    model = CBottle3D.load_model(pkg, seed=0, verbose=False)
    model = model.to("cuda")
    log(f"model loaded in {time.time() - t0:.1f}s")
    if SST_FILE is not None:
        # PM4K: swap the conditioning SST dataset. Opened exactly like the
        # package default (earth2studio/data/cbottle.py load_model). Axes must
        # be identical so the regridder built in __init__ stays exactly valid.
        import xarray as xr
        ds = xr.open_dataset(SST_FILE, engine="netcdf4", cache=False).load()
        base = model.sst
        for ax in ("lat", "lon", "time"):
            if not np.array_equal(ds[ax].values, base[ax].values):
                fatal(f"PM4K: --sst-file {SST_FILE} axis {ax!r} differs from "
                      "the package default SST — regridder/month_list "
                      "semantics would break")
        if "tosbcs" not in ds:
            fatal(f"PM4K: --sst-file {SST_FILE} has no 'tosbcs' variable")
        model.sst = ds
        log(f"PM4K: conditioning SST swapped -> {SST_FILE}")
    return model


def generate_block(model, months: list[tuple[int, datetime, str]],
                   member_seed: int):
    """One model call for a block of months of one member. Returns DataArray.

    B-3: arms the per-element seed context and asserts the patched
    StackedRandomGenerator constructor ran exactly once before accepting data.
    """
    from earth2grid.healpix import PaddingBackends, pad_backend

    seeds = [latent_seed(member_seed, m[0]) for m in months]
    model.batch_size = len(months)  # force a single internal sample() call
    model.seed = seeds[0]           # non-None -> seeded path in sample()
    _SEED_CTX["seeds"] = seeds
    _SEED_CTX["calls"] = 0
    try:
        with pad_backend(PaddingBackends.indexing):
            da = model([m[1] for m in months], SOURCE_VARS)
        if _SEED_CTX["calls"] != 1:  # B-3: attest exactly-once consumption
            raise RuntimeError(
                f"B-3: patched StackedRandomGenerator ran "
                f"{_SEED_CTX['calls']} times (expected 1) — per-element "
                "seeding NOT attested; block discarded")
    finally:
        _SEED_CTX["seeds"] = None
        _SEED_CTX["calls"] = 0
    return da


def postprocess_and_save(da_t, member_idx: int, member_seed: int, ym: str,
                         latent: int, gen_s: float) -> dict:
    """Map one time slice to AIMIP names, gate quality (B-4), save npz.

    Raises SampleQualityError / BudgetError; caller handles per-sample (M-3).
    """
    global _CUM_BYTES
    t0 = time.time()
    lat = da_t["lat"].values.astype(np.float32)
    lon = da_t["lon"].values.astype(np.float32)
    wlat = area_weights(lat)
    fields: dict[str, np.ndarray] = {}
    means: dict[str, float] = {}
    vstats: dict[str, dict] = {}
    for aim in AIMIP_VARS:
        src, scale = VAR_MAP[aim]
        arr = da_t.sel(variable=src).values.astype(np.float32)
        if scale != 1.0:
            arr = (arr * scale).astype(np.float32)
        fields[aim] = arr
        means[aim] = global_mean(arr, wlat)
        vstats[aim] = {  # B-4: per-variable summary persisted in meta
            "min": float(arr.min()), "max": float(arr.max()),
            "mean_gw": means[aim], "std": float(arr.std()),
            "nonfinite": int((~np.isfinite(arr)).sum()),
        }
    pr_neg = int((fields["pr"] < 0).sum())

    quality_gate(means, vstats)  # B-4: raises before anything is written
    digest = hashlib.blake2b(fields["tas"].tobytes(),
                             digest_size=16).hexdigest()
    digest_check_record(ym, member_seed, digest)  # B-4: cross-member dup

    path = sample_path(member_idx, ym, member_seed)
    old_size = os.path.getsize(path) if os.path.exists(path) else 0
    # N-1: enforce the 300 GB final-output budget before writing
    if _CUM_BYTES - old_size + SAMPLE_BYTES_HEADROOM > STORAGE_BUDGET_BYTES:
        raise BudgetError(
            f"N-1: projected outputs would exceed "
            f"{STORAGE_BUDGET_BYTES/1e9:.0f} GB budget "
            f"(current {_CUM_BYTES/1e9:.1f} GB)")

    tmp = path + ".tmp.npz"
    if os.path.exists(tmp):  # N-1: this sample's stale tmp
        os.remove(tmp)
    meta = json.dumps({
        "ym": ym, "member_seed": member_seed, "latent_seed": latent,
        "model": "earth2studio.data.CBottle3D ngc cbottle@1.2 MoE(100,10)",
        "sampler_steps": 18, "sigma_max": 200.0, "modality": "ERA5",
        "sst": SST_DESC,
        "sst_file": SST_FILE,        # PM4K: None = package default
        "gate_shift_K": GATE_SHIFT,  # PM4K: B-4 temperature-envelope shift
        # B-1 (PM4K v2): authenticated per-sample forcing/config identity
        "sst_file_realpath": RUN_IDENTITY.get("sst_file_realpath"),
        "sst_sha256": RUN_IDENTITY.get("sst_sha256"),
        "sst_base_sha256": RUN_IDENTITY.get("sst_base_sha256"),
        "perturbation_delta_K": RUN_IDENTITY.get("perturbation_delta_K"),
        "freezing_point_policy": RUN_IDENTITY.get("freezing_point_policy"),
        "freezing_point_floor_applied":
            RUN_IDENTITY.get("freezing_point_floor_applied"),
        "freezing_point_floor_K": RUN_IDENTITY.get("freezing_point_floor_K"),
        "gate_policy": GATE_POLICY,
        "code_sha256": RUN_IDENTITY.get("code_sha256"),
        # Finding 2: the COMPLETE run identity (incl. the 8 ocean-only mask
        # fields) travels in every npz, so a sample is self-describing off its
        # run directory and inventory can detect a per-sample provenance gap.
        "run_config": {k: RUN_IDENTITY.get(k) for k in IDENTITY_KEYS},
        # M-8: temporal semantics are machine-readable in every artifact
        "sample_time_iso": da_t["time"].values.astype("datetime64[s]").item()
                           .isoformat() if "time" in da_t.coords else None,
        "calendar": "proleptic_gregorian (numpy datetime64, naive)",
        "temporal_semantics": "single_native_midmonth_solar_conditioned_snapshot",
        "monthly_mean_verified": False,
        # M-1: machine-readable ts contract
        "ts_contract": "ocean_only_proxy: cBottle 'sst' channel; land values "
                       "are NOT skin temperature; unmasked global mean in "
                       "CSV is a diagnostic, not a calibration quantity",
        # M-5: frozen units + mapping provenance
        "units": UNITS,
        "source_map": {a: VAR_MAP[a][0] for a in AIMIP_VARS},
        "transforms": {"zg*": "z / 9.80665"},
        "unmappable": AIMIP_UNMAPPABLE,
        "vocab_unused": VOCAB_UNUSED,
        "tas_blake2b16": digest,
        "var_stats": vstats,  # B-4: envelope-audited summaries
    })
    np.savez_compressed(tmp, lat=lat, lon=lon, meta=np.array(meta), **fields)
    os.replace(tmp, path)
    size = os.path.getsize(path)
    _CUM_BYTES += size - old_size
    size_mb = size / 1e6

    save_s = time.time() - t0
    dur_s = gen_s + save_s  # M-6: full per-sample cost incl. postprocess/save
    tas, psl = fields["tas"], fields["psl"]
    heartbeat(
        f"ym={ym} seed={member_seed} latent={latent} dur={dur_s:.1f}s"
        f"(gen{gen_s:.1f}+save{save_s:.1f}) size={size_mb:.1f}MB "
        f"tas[{tas.min():.1f},{tas.max():.1f}] "
        f"psl[{psl.min():.0f},{psl.max():.0f}] pr_neg={pr_neg} att=1 ok"
    )
    return {"ym": ym, "member_seed": member_seed, "latent_seed": latent,
            "dur_s": round(dur_s, 2), "gen_s": round(gen_s, 2),
            "save_s": round(save_s, 2), "size_mb": round(size_mb, 2),
            "pr_neg_pixels": pr_neg, "nonfinite": 0,
            "tas_min": vstats["tas"]["min"], "tas_max": vstats["tas"]["max"],
            "psl_mean": means["psl"], "pr_min": vstats["pr"]["min"],
            "pr_max": vstats["pr"]["max"], "pr_mean": means["pr"],
            "zg500_mean": means["zg500"], "rlut_mean": means["rlut"],
            "rsut_mean": means["rsut"], "rsds_mean": means["rsds"],
            # m-1: response-audit fields for validation JSON
            "tas_mean": means["tas"], "ts_mean": means["ts"],
            "prw_mean": means["prw"],
            "means": means}


def run_block(model, block, member_idx, member_seed, csv_rows
              ) -> tuple[list[tuple[str, bool]], list[dict], bool]:
    """Generate a block, save each month.

    M-2/M-3: returns (ordered per-sample outcomes [(ym, ok)...], stats,
    fallback_used). Postprocess/save/ledger errors are caught PER SAMPLE
    (logged + FAILED heartbeat + tmp cleanup) instead of aborting the run;
    globally-fatal errors (ENOSPC/EDQUOT/EROFS/budget) propagate immediately.
    """
    outcomes: list[tuple[str, bool]] = []
    stats: list[dict] = []
    t0 = time.time()
    try:
        da = generate_block(model, block, member_seed)
    except Exception as e:  # noqa: BLE001
        if is_fatal_exc(e):
            raise
        log(f"block {[m[2] for m in block]} seed={member_seed} failed "
            f"({type(e).__name__}: {e}); falling back to singles")
        if len(block) == 1:
            heartbeat(f"ym={block[0][2]} seed={member_seed} FAILED "
                      f"{type(e).__name__}: {e}")
            log(traceback.format_exc())
            return [(block[0][2], False)], stats, False
        torch.cuda.empty_cache()
        for m in block:  # M-3: per-sample outcomes preserved through fallback
            oc, st, _ = run_block(model, [m], member_idx, member_seed, csv_rows)
            outcomes.extend(oc)
            stats.extend(st)
        return outcomes, stats, True

    gen_each = (time.time() - t0) / len(block)
    for i, (midx, _dt, ym) in enumerate(block):
        try:
            st = postprocess_and_save(da.isel(time=i), member_idx, member_seed,
                                      ym, latent_seed(member_seed, midx),
                                      gen_each)
            csv_upsert(member_seed, csv_rows, ym, st["means"],
                       st["pr_neg_pixels"])
            outcomes.append((ym, True))
            stats.append(st)
        except Exception as e:  # noqa: BLE001  (M-3: per-sample containment)
            if is_fatal_exc(e):
                raise
            tmp = sample_path(member_idx, ym, member_seed) + ".tmp.npz"
            if os.path.exists(tmp):
                os.remove(tmp)
            heartbeat(f"ym={ym} seed={member_seed} FAILED "
                      f"{type(e).__name__}: {e}")
            log(f"sample {ym} seed={member_seed} postprocess/save failed: "
                f"{type(e).__name__}: {e}")
            log(traceback.format_exc())
            outcomes.append((ym, False))
    return outcomes, stats, False


def backfill_csv(member_idx: int, member_seed: int, months, csv_rows) -> None:
    """Recompute CSV rows for existing npz missing from the CSV (crash between
    npz write and csv append). N-2: emits an explicit RECOVERED heartbeat."""
    for _midx, _dt, ym in months:
        p = sample_path(member_idx, ym, member_seed)
        if ym in csv_rows or not os.path.exists(p):
            continue
        with np.load(p) as z:
            wlat = area_weights(z["lat"])
            means = {v: global_mean(z[v], wlat) for v in AIMIP_VARS}
            pr_neg = int((z["pr"] < 0).sum())
        csv_upsert(member_seed, csv_rows, ym, means, pr_neg)
        heartbeat(f"ym={ym} seed={member_seed} RECOVERED csv-backfill")
        log(f"csv backfill {ym} seed={member_seed}")


# --- B-1 canonical inventory / .done -------------------------------------
def canonical_inventory() -> tuple[int, list[str]]:
    """B-1: count distinct readable canonical npz (4 seeds x 432 months) with
    the exact expected key set AND a forcing-identity meta matching the run
    manifest (PM4K v2), and check 432 valid CSV rows per member."""
    yms = canonical_yms()
    n_ok = 0
    problems: list[str] = []
    for si, seed in enumerate(CANON_SEEDS, start=1):
        for ym in yms:
            p = sample_path(si, ym, seed)
            if not os.path.exists(p):
                problems.append(f"missing {os.path.basename(p)}")
                continue
            try:
                with np.load(p) as z:
                    if set(z.files) != EXPECTED_NPZ_KEYS:
                        problems.append(f"bad keys {os.path.basename(p)}")
                        continue
                    mp = npz_meta_problems(z, RUN_IDENTITY,
                                           os.path.basename(p))
                    if mp:
                        problems += mp
                        continue
            except Exception as e:  # noqa: BLE001
                problems.append(f"unreadable {os.path.basename(p)}: {e}")
                continue
            n_ok += 1
        csv_keys = set(csv_load(seed))
        if csv_keys != set(yms):
            problems.append(
                f"gmeans_seed{seed}.csv has {len(csv_keys)}/432 valid rows")
    return n_ok, problems


def finalize_done() -> None:
    """B-1: write global .done ONLY on a complete canonical inventory."""
    n_ok, problems = canonical_inventory()
    if n_ok == EXPECTED_TOTAL and not problems:
        write_flag_atomic(
            DONE_FLAG,
            f"{utcnow_iso()}Z "
            f"{EXPECTED_TOTAL} samples verified (canonical inventory: "
            f"{len(CANON_SEEDS)} seed(s) {CANON_SEEDS} x {N_MONTHS_EXPECTED} "
            "months, exact npz key set, valid CSV rows per member)\n")
        if os.path.exists(FAILED_FLAG):
            os.remove(FAILED_FLAG)
        log(f".done written after full canonical inventory "
            f"({n_ok}/{EXPECTED_TOTAL})")
    else:
        log(f"canonical inventory incomplete ({n_ok}/{EXPECTED_TOTAL}, "
            f"{len(problems)} problems): global .done NOT written")
        for p in problems[:10]:
            log(f"  inventory: {p}")


# --- main modes -----------------------------------------------------------
def parse_canonical_seeds(s: str) -> list[int]:
    """This run's canonical seed set: a unique, nonempty subset of the frozen
    42/43/44/45, returned in the frozen master order (so member indices m01..
    stay stable). Default '42,43,44,45' reproduces the original 1728 design."""
    try:
        req = [int(x) for x in s.split(",")]
    except ValueError:
        raise SystemExit(f"--canonical-seeds {s!r}: comma-separated integers")
    if not req or len(req) != len(set(req)):
        raise SystemExit("--canonical-seeds must be nonempty and unique")
    if not set(req) <= set(MEMBER_SEEDS_DEFAULT):
        raise SystemExit("--canonical-seeds must be a subset of the frozen "
                         f"{MEMBER_SEEDS_DEFAULT}")
    return [s for s in MEMBER_SEEDS_DEFAULT if s in set(req)]


def parse_seeds(s: str) -> list[int]:
    """B-1/M-7: only unique, nonempty subsets of this run's CANON_SEEDS."""
    try:
        req = [int(x) for x in s.split(",")]
    except ValueError:
        raise SystemExit(f"--seeds {s!r}: must be comma-separated integers")
    if not req or len(req) != len(set(req)):
        raise SystemExit("--seeds must be nonempty and unique")
    if not set(req) <= set(CANON_SEEDS):
        raise SystemExit("this run accepts only seeds from its canonical set "
                         f"{CANON_SEEDS}; exploratory seeds need a separate "
                         "run directory (M-7)")
    return req


def midx_of(seed: int) -> int:
    # M-7: seeds are restricted to the canonical set, so the member index
    # is always the stable canonical position (m01..).
    return CANON_SEEDS.index(seed) + 1


def full_run(member_seeds: list[int], batch: int) -> None:
    acquire_lock()
    cleanup_stale_tmp()
    # PM4K v2 (B-1): configuration must authenticate BEFORE any flag is
    # touched; a mismatched directory is refused with exit 3, unmodified.
    try:
        ensure_manifest(RUN_IDENTITY)
        n_existing, id_problems = scan_existing_samples(RUN_IDENTITY)
        if id_problems:
            for pr in id_problems[:20]:
                log(f"B-1 resume check: {pr}")
            raise ConfigError(f"{len(id_problems)} existing sample(s) do "
                              "not match the run manifest")
        log(f"B-1: {n_existing} existing samples authenticated against "
            f"{RUN_CONFIG_NAME}")
    except ConfigError as e:
        log(f"B-1 CONFIG MISMATCH: {e}")
        log("refusing to run; no flags changed")
        sys.exit(3)
    # B-1: any generation attempt invalidates prior completion claims
    for flag in (DONE_FLAG, FAILED_FLAG):
        if os.path.exists(flag):
            os.remove(flag)
    check_free_space()
    init_cum_bytes()
    digests_load()
    install_seed_patch()
    model = load_datasource()
    months = month_list(model.sst["time"].values)

    todos: dict[int, list] = {}
    for seed in member_seeds:
        midx = midx_of(seed)
        todos[seed] = [m for m in months
                       if not os.path.exists(sample_path(midx, m[2], seed))]
    total_todo = sum(len(v) for v in todos.values())
    total_skipped = len(member_seeds) * len(months) - total_todo
    log(f"run start: {total_todo} to generate, {total_skipped} skipped "
        f"(resume), batch={batch}")

    consecutive_failures = 0
    n_generated = 0
    run_t0 = time.time()
    for member_seed in member_seeds:
        member_idx = midx_of(member_seed)
        csv_rows = csv_load(member_seed)
        backfill_csv(member_idx, member_seed, months, csv_rows)
        todo = todos[member_seed]
        log(f"member {member_idx} (seed {member_seed}): {len(todo)} to "
            f"generate, {len(months) - len(todo)} skipped")
        for i in range(0, len(todo), batch):
            check_free_space()  # N-1
            block = todo[i:i + batch]
            outcomes, stats, fb = run_block(model, block, member_idx,
                                            member_seed, csv_rows)
            # M-3: strict ordered per-sample consecutive-failure accounting
            for _ym, ok in outcomes:
                if ok:
                    consecutive_failures = 0
                    n_generated += 1
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= 10:
                        fatal(f"{consecutive_failures} consecutive sample "
                              "failures")
            if n_generated:
                rate = (time.time() - run_t0) / n_generated
                remaining = total_todo - n_generated
                eta = (datetime.now(timezone.utc).replace(tzinfo=None)
                       + timedelta(seconds=rate * remaining))
                log(f"progress {n_generated}/{total_todo} "
                    f"avg={rate:.1f}s/sample "
                    f"eta={eta.isoformat(timespec='seconds')}Z"
                    + (" (fallback used)" if fb else ""))

    # completion of the REQUESTED subset (B-1: distinct from global .done)
    n_req = sum(
        os.path.exists(sample_path(midx_of(ms), m[2], ms))
        for ms in member_seeds for m in months
    )
    n_req_expect = len(member_seeds) * len(months)
    log(f"run finished: generated={n_generated} skipped={total_skipped} "
        f"requested-present={n_req}/{n_req_expect}")
    if n_req != n_req_expect:
        fatal(f"incomplete: {n_req}/{n_req_expect} requested samples present")
    finalize_done()  # B-1: global .done only from the canonical inventory


def validate() -> None:
    """3 single samples (1979-01 / 1979-07 / 2000-01, seed 42) + one batch-4
    block (1980-01..04, seed 42; all real protocol samples). Writes
    validate_stats.json and prints PASS/FAIL.

    M-2: PASS requires direct batch success (no fallback), exactly the 7
    expected unique months, on-disk npz key verification, 1:1 mapping,
    storage and wallclock budgets. N-3: zg500/pr stats persisted.
    NOTE: validation intentionally REGENERATES its 7 canonical samples (they
    are overwritten atomically) to measure real timing of the current code.
    """
    acquire_lock()
    cleanup_stale_tmp()
    # PM4K v2 (B-1): manifest + existing-sample authentication before any
    # flag change (validation regenerates its 7 canonical samples, but they
    # must belong to THIS configuration if present).
    try:
        ensure_manifest(RUN_IDENTITY)
        n_existing, id_problems = scan_existing_samples(RUN_IDENTITY)
        if id_problems:
            for pr in id_problems[:20]:
                log(f"B-1 validate check: {pr}")
            raise ConfigError(f"{len(id_problems)} existing sample(s) do "
                              "not match the run manifest")
    except ConfigError as e:
        log(f"B-1 CONFIG MISMATCH: {e}")
        log("refusing to run; no flags changed")
        sys.exit(3)
    if os.path.exists(DONE_FLAG):  # B-1: generation attempt
        os.remove(DONE_FLAG)
    check_free_space()
    init_cum_bytes()
    digests_load()
    install_seed_patch()
    model = load_datasource()
    months = month_list(model.sst["time"].values)
    by_ym = {m[2]: m for m in months}
    # Finding 3: use THIS run's canonical seed, not a hardcoded (1, 42), so a
    # narrowed --canonical-seeds validates the seed it actually advertises and
    # writes filenames the subsequent full run will recognize on resume.
    member_seed = CANON_SEEDS[0]
    member_idx = midx_of(member_seed)
    csv_rows = csv_load(member_seed)

    single_yms = ["197901", "197907", "200001"]
    batch_yms = ["198001", "198002", "198003", "198004"]
    single_stats: list[dict] = []
    single_walls: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    for ym in single_yms:
        t0 = time.time()
        oc, st, _fb = run_block(model, [by_ym[ym]], member_idx, member_seed,
                                csv_rows)
        single_walls.append(time.time() - t0)  # M-6: incl. save+CSV
        if not (len(oc) == 1 and oc[0][1]):
            fatal(f"validation single sample {ym} failed")
        single_stats.extend(st)
    vram_single = torch.cuda.max_memory_allocated() / 1e9

    torch.cuda.reset_peak_memory_stats()
    block = [by_ym[ym] for ym in batch_yms]
    t0 = time.time()
    oc, batch_stats, fallback_used = run_block(model, block, member_idx,
                                               member_seed, csv_rows)
    batch_wall = time.time() - t0
    vram_batch = torch.cuda.max_memory_allocated() / 1e9
    # M-2: direct batch success required — no fallback, all 4 samples ok
    batch_ok = (not fallback_used and len(oc) == 4
                and all(ok for _ym, ok in oc))

    all_stats = single_stats + batch_stats
    got_yms = [s["ym"] for s in all_stats]
    yms_ok = (sorted(got_yms) == sorted(single_yms + batch_yms)
              and len(set(got_yms)) == 7)  # M-2

    npz_keys_ok = True  # M-2: verify actual on-disk artifacts
    for ym in single_yms + batch_yms:
        p = sample_path(member_idx, ym, member_seed)
        try:
            with np.load(p) as z:
                if set(z.files) != EXPECTED_NPZ_KEYS:
                    npz_keys_ok = False
                    log(f"M-2: {p} key set mismatch")
        except Exception as e:  # noqa: BLE001
            npz_keys_ok = False
            log(f"M-2: cannot read {p}: {e}")

    checks = []
    gb = gate_bounds()  # m-1: SAME predicate as the generation gate
    for st in all_stats:
        ok = (st["nonfinite"] == 0
              and st["tas_min"] >= gb["tas_lo"]
              and st["tas_max"] <= gb["tas_hi"]
              and 9.0e4 <= st["psl_mean"] <= 1.1e5
              and gb["ts_lo"] <= st["ts_mean"] <= gb["ts_hi"]
              and gb["prw_lo"] <= st["prw_mean"] <= gb["prw_hi"])
        checks.append({**{k: st[k] for k in
                          ("ym", "latent_seed", "dur_s", "gen_s", "save_s",
                           "size_mb",
                           "pr_neg_pixels", "nonfinite", "tas_min", "tas_max",
                           "psl_mean",
                           # N-3: previously-unreproducible protocol claims
                           "zg500_mean", "pr_min", "pr_mean", "pr_max",
                           # M-5: radiation family record
                           "rlut_mean", "rsut_mean", "rsds_mean",
                           # m-1: response-audit means
                           "tas_mean", "ts_mean", "prw_mean")},
                       # m-1: explicit gate margins (positive = inside)
                       "gate_margins": {
                           "tas_min_minus_lo": st["tas_min"] - gb["tas_lo"],
                           "tas_hi_minus_max": gb["tas_hi"] - st["tas_max"],
                           "ts_mean_minus_lo": st["ts_mean"] - gb["ts_lo"],
                           "ts_hi_minus_mean": gb["ts_hi"] - st["ts_mean"],
                           "prw_mean_minus_lo": st["prw_mean"] - gb["prw_lo"],
                           "prw_hi_minus_mean": gb["prw_hi"] - st["prw_mean"],
                       },
                       "range_ok": ok})

    t_single = float(np.mean(single_walls))  # M-6: full wall incl. save
    size_mb = float(np.mean([s["size_mb"] for s in all_stats]))
    n_total = EXPECTED_TOTAL
    est = {
        "single_sample_s_full": round(t_single, 1),
        "single_gen_s_mean": round(float(np.mean(
            [s["gen_s"] for s in single_stats])), 1),
        "batch4_block_s": round(batch_wall, 1),
        "batch4_per_sample_s": round(batch_wall / 4, 1),
        "batch4_ok": batch_ok,
        "fallback_used": fallback_used,
        "vram_peak_single_GB": round(vram_single, 2),
        "vram_peak_batch4_GB": round(vram_batch, 2),
        "sample_size_MB": round(size_mb, 1),
        "est_total_storage_GB": round(size_mb * n_total / 1e3, 1),
        "storage_budget_GB": 300,
        "est_wallclock_single_h": round(t_single * n_total / 3600, 2),
        "est_wallclock_batch4_h": round(batch_wall / 4 * n_total / 3600, 2),
        "wallclock_target_h": 9,
    }
    mapping_ok = (len(AIMIP_VARS) == 43 and len(set(AIMIP_VARS)) == 43
                  and len(set(SOURCE_VARS)) == 43)  # M-2: 1:1 both ways
    all_ok = (all(c["range_ok"] for c in checks)
              and batch_ok and not fallback_used  # M-2
              and yms_ok and npz_keys_ok and mapping_ok  # M-2
              and est["est_total_storage_GB"] <= 300
              and est["est_wallclock_batch4_h"] <= 9.0)  # M-2/M-6
    report = {"pass": bool(all_ok), "n_aimip_vars": len(AIMIP_VARS),
              # m-1 (PM4K v2): complete run identity + shared gate bounds
              "run_config": {k: RUN_IDENTITY.get(k) for k in IDENTITY_KEYS},
              "gate_bounds": gb,
              "aimip_vars": AIMIP_VARS, "unmappable": AIMIP_UNMAPPABLE,
              # N-3: 45-channel vocabulary reconciliation
              "vocab_reconciliation": {"model_channels": 45, "mapped": 43,
                                       "unused": VOCAB_UNUSED},
              "yms_ok": yms_ok, "npz_keys_ok": npz_keys_ok,
              "mapping_one_to_one": mapping_ok,
              "samples": checks, "extrapolation": est}
    out = os.path.join(RUN_DIR, "validate_stats.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log(f"validation {'PASS' if all_ok else 'FAIL'} -> {out}")
    print(json.dumps(report["extrapolation"], indent=2))
    if not all_ok:
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated member base seeds to generate "
                         "(unique subset of --canonical-seeds; default: the "
                         "full canonical set)")
    ap.add_argument("--canonical-seeds",
                    default=",".join(map(str, MEMBER_SEEDS_DEFAULT)),
                    help="this run's canonical seed set defining completion "
                         "(EXPECTED_TOTAL = len x 432), the inventory/.done "
                         "target and member_seeds_canonical in run_config. "
                         "Subset of 42,43,44,45; default reproduces the frozen "
                         "1728 design. Use '42' for the single-seed probe")
    ap.add_argument("--batch", type=int, default=4,
                    help="months per model call, 1..8 (1 = single-sample)")
    ap.add_argument("--outdir", default=RUN_DIR,
                    help="run directory (default: frozen amip_default)")
    ap.add_argument("--sst-file", default=None,
                    help="PM4K: alternative conditioning SST netCDF "
                         "(axes must match the package default; "
                         "default: package amip_midmonth_sst.nc)")
    ap.add_argument("--gate-shift", type=float, default=0.0,
                    help="PM4K: kelvin shift of temperature-family B-4 "
                         "envelope bounds (use +4.0 / -4.0 for the +-4K "
                         "experiments; default 0.0 = original gate; "
                         "v2/M-1: expands the envelope OUTWARD only)")
    ap.add_argument("--preflight-only", action="store_true",
                    help="PM4K v2: strictly read-only configuration check; "
                         "exit 0 = match, 3 = config/count mismatch, "
                         "1 = operational failure")
    ap.add_argument("--expect-existing", type=int, default=None,
                    help="PM4K v2 (with --preflight-only): assert exactly N "
                         "existing canonical samples")
    ap.add_argument("--expect-sst-sha256", default=None,
                    help="PM4K v2: require the (resolved) SST file to have "
                         "exactly this SHA-256")
    args = ap.parse_args()
    if not (1 <= args.batch <= 8):  # M-7: no silent coercion
        raise SystemExit(f"--batch {args.batch}: must be in [1, 8]")
    if not (-10.0 <= args.gate_shift <= 10.0):
        raise SystemExit(f"--gate-shift {args.gate_shift}: must be in "
                         "[-10, 10] K")
    if args.sst_file is not None and not os.path.isfile(args.sst_file):
        raise SystemExit(f"--sst-file {args.sst_file}: file not found")
    if args.expect_existing is not None and not args.preflight_only:
        raise SystemExit("--expect-existing requires --preflight-only")
    if args.preflight_only and args.validate:
        raise SystemExit("--preflight-only and --validate are mutually "
                         "exclusive")
    # PM4K guard (M-5: realpath + samefile): perturbed SST or shifted gates
    # must NEVER write into the frozen calibration directory, including via
    # symlink/bind-mount aliases.
    outdir = os.path.realpath(args.outdir)
    pm4k_invoked = args.sst_file is not None or args.gate_shift != 0.0
    same_as_frozen = outdir == os.path.realpath(FROZEN_CALIB_DIR)
    if not same_as_frozen and os.path.isdir(outdir) \
            and os.path.isdir(FROZEN_CALIB_DIR):
        try:
            same_as_frozen = os.path.samefile(outdir, FROZEN_CALIB_DIR)
        except OSError:
            pass
    if same_as_frozen and pm4k_invoked:
        raise SystemExit("PM4K: refusing --sst-file/--gate-shift with the "
                         "frozen amip_default outdir (realpath/samefile "
                         "guard); use a dedicated --outdir")
    global SST_FILE, SST_DESC, GATE_SHIFT, RUN_IDENTITY
    global CANON_SEEDS, EXPECTED_TOTAL
    # Set this run's canonical seed set BEFORE identity/inventory/preflight so
    # member_seeds_canonical, EXPECTED_TOTAL and midx_of are all consistent.
    CANON_SEEDS = parse_canonical_seeds(args.canonical_seeds)
    EXPECTED_TOTAL = len(CANON_SEEDS) * N_MONTHS_EXPECTED
    # Finding 5: --seeds defaults to the full canonical set, so narrowing via
    # --canonical-seeds alone does the right thing. Still validated as a subset
    # of CANON_SEEDS by parse_seeds() at dispatch.
    if args.seeds is None:
        args.seeds = ",".join(map(str, CANON_SEEDS))
    rebind_run_dir(outdir)
    GATE_SHIFT = args.gate_shift
    if args.sst_file is not None:
        SST_FILE = os.path.realpath(args.sst_file)  # M-5
        SST_DESC = (f"{os.path.basename(SST_FILE)} (perturbed PCMDI-AMIP-1-1-9"
                    " tosbcs; see file global attrs 'perturbation' and"
                    " 'base_file_sha256')")
    # PM4K v2 (B-1): authenticate the full configuration before dispatch
    try:
        RUN_IDENTITY = build_run_identity(outdir, SST_FILE, GATE_SHIFT,
                                          args.expect_sst_sha256)
    except ConfigError as e:
        log(f"CONFIG AUTHENTICATION FAILED: {e}")
        sys.exit(3)
    except OSError as e:
        log(f"CONFIG AUTHENTICATION OPERATIONAL FAILURE: {e}")
        sys.exit(1)
    log(f"B-1: configuration authenticated: "
        f"sst={RUN_IDENTITY['sst_file_realpath'] or 'package default'} "
        f"sha256={RUN_IDENTITY['sst_sha256'][:16]}... "
        f"delta={RUN_IDENTITY['perturbation_delta_K']:+g}K "
        f"gate_shift={RUN_IDENTITY['gate_shift_K']:+g}K "
        f"policy={RUN_IDENTITY['freezing_point_policy']}")
    if args.preflight_only:
        preflight_only(args.expect_existing)  # exits 0/3/1, read-only
    seeds = parse_seeds(args.seeds)
    try:
        if args.validate:
            validate()
        else:
            full_run(seeds, args.batch)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        fatal(f"unhandled {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
