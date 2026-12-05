#!/usr/bin/env python3
"""Worker: run the units assigned to one worker index against cBottle (v2.1).

The real model is only touched inside load_model() / collect_identity_facts()
/ sample_block() / batch_latents() / write_geometry() (lazy torch +
earth2studio + xarray imports).  The main loop run_units(model, cfg, units,
out_root, worker, state, sample_fn) takes any model-shaped object plus a
sampling function, so the local mock test drives it without torch.  Sampling
goes through sample_block() (INTERFACE §2 'per_sample_latents_v1'), not the
stock wrapper __call__: the wrapper seeds every sample of a batch with the
same seed, so its 4 samples would share one latent noise field.

v2.1 (after code audit R7): the worker reads the launcher's immutable config
snapshot and freezes its conditions / months / n_blocks / variables /
run_name against run_manifest.json before sampling; invalid existing units
are quarantined (foreign-identity ones refuse); the condition audit uses
fixed audit_times (earliest month, block 0), is idempotent per (identity,
cond_id, worker), tolerates a truncated trailing line, and enforces the
encoded-diff verdict; the start-up equivalence check gains a batch-4 leg
with attribute save/restore; --verify-latents is the server acceptance
subcommand; the env log records the era5/icon channel provenance of every
stored variable.

v2.2 (after confirm audit R7b): the worker verifies its config snapshot is
registered in run_manifest.json's config_history (name AND sha256) and that
the manifest freeze gate sees duplicate cond_ids, record counts and record
key sets (missing key != null); condition_audit.jsonl appends happen under
an exclusive flock and repair a truncated trailing line (fragment moved
aside, file truncated back to the last complete record) instead of
concatenating onto it; valid-but-audit-less conditions get their audit line
backfilled at worker start; the latent actually handed to
core_model._sample_with_latents is captured and checked (per-seed bitwise,
distinct k) on the worker's first sampled unit and throughout
--verify-latents, which also gained --save-npz and per-variable means.

v2.3 (after final audit R7c): the condition-audit tail is repaired and
re-read inside one exclusive flock at worker START — before any skip /
backfill decision — so a damaged last line heals even when no append
follows; the last line's legality is judged by whether it parses as a
complete JSON record (not by whether the file's last byte is a newline),
so a complete record missing its newline only gains the newline while a
damaged last line is moved aside whether or not it carries one.  Progress
records (done / quarantine / latent_capture) carry the launch stamp, which
the --status attribution and the watchdog build on.

CLI: --config C --worker k --n-workers W [--dry-run] [--write-geometry PATH]
     [--launch-utc STAMP] | --verify-latents --config C [--save-npz PATH]
"""
from __future__ import annotations

import argparse
import fcntl              # POSIX only; both targets (macOS local, Linux server) have it
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime

import numpy as np

import patchlib as pl
import runner_core as rc

CHECKPOINT_NAMES = ("cBottle-3d/training-state-000512000.checkpoint",
                    "cBottle-3d/training-state-002048000.checkpoint",
                    "cBottle-3d/training-state-009856000.checkpoint")
IDENTITY_CODE_FILES = ("runner_core.py", "run_worker.py")   # INTERFACE §4
LOG_CODE_FILES = ("runner_core.py", "run_worker.py", "launch_workers.py")
INJECT_TOL_K = 1e-4     # both injection checks, K


def code_sha256(files=LOG_CODE_FILES):
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: rc.sha256_file(os.path.join(here, f)) for f in files}


def modality_label(name):
    """'ERA5'/'ICON' -> earth2studio DatasetModality on the server, the plain
    string locally (mock tests)."""
    try:
        from earth2studio.data.cbottle import DatasetModality
        return DatasetModality[name]
    except ImportError:
        return name


def load_model(cfg):
    """The only place torch / earth2studio get imported for inference."""
    import torch  # noqa: F401  (fail early with a clear traceback)
    from earth2studio.data import CBottle3D
    model = CBottle3D.load_model(
        CBottle3D.load_default_package(),
        lat_lon=False,
        sampler_steps=cfg["sampler"]["sampler_steps"],
        sigma_max=cfg["sampler"]["sigma_max"],
        seed=0,                      # unused by sample_block; set per call
        batch_size=cfg["block_size"],
        verbose=False,
    )
    return model.to("cuda")


def set_model_attrs(model, cfg):
    model.dataset_modality = modality_label(cfg["modality"])
    model.batch_size = cfg["block_size"]
    model.sampler_steps = cfg["sampler"]["sampler_steps"]
    model.sigma_max = cfg["sampler"]["sigma_max"]
    model.seed = 0


def variable_indices(model, variables):
    """Indices of the stored variables in the model lexicon (45 entries on
    the server: 32 3-D + 13 surface).  Unknown names are a start-up error."""
    lex = [str(v) for v in model.VARIABLES]
    out = []
    for name in variables:
        if name not in lex:
            raise ValueError(f"variable {name!r} is not in the model lexicon "
                             f"({len(lex)} variables)")
        out.append(lex.index(name))
    return out


# ------------------------------------------------------------- sampling path
def _to_numpy(x):
    if hasattr(x, "detach"):        # torch tensor
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _move_to_device(obj, device):
    """Recursively move tensor / tuple / list / dict batches to device."""
    if hasattr(obj, "to"):
        return obj.to(device)
    if isinstance(obj, (tuple, list)):
        return type(obj)(_move_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def batch_latents(model, seeds):
    """The batch latent noise sample_block injects (INTERFACE §2): one
    generator per sample seed via StackedRandomGenerator, shape (len(seeds),
    net.img_channels, core.time_length, net.domain.numel()).  Factored out
    so --verify-latents can inspect the latents themselves.  Server only
    (torch + cbottle)."""
    import torch                             # noqa: F401  (as sample_block)
    from cbottle.diffusion_samplers import StackedRandomGenerator

    core = model.core_model
    net = core.net                           # only for the latent shape
    device = model.device_buffer.device
    shape = (len(seeds), net.img_channels, core.time_length, net.domain.numel())
    return StackedRandomGenerator(device, seeds=[int(s) for s in seeds]).randn(
        shape, device=device)


def sample_block(model, times, seeds, var_idx):
    """INTERFACE §2 'per_sample_latents_v1': one batch of len(times) samples
    with per-sample latent noise, reproducing the wrapper __call__ step by
    step.  var_idx selects variables from the model lexicon; returns the
    model's raw dtype (float64 on the server: the EDM sampler integrates in
    float64 and post-processing keeps it) as a (len(times), len(var_idx),
    N_HPX) numpy; run_units casts to float32 for the unit files.  Server
    only (torch + cbottle); the local tests inject their own equivalent."""
    import torch
    from cbottle.diffusion_samplers import StackedRandomGenerator  # noqa: F401

    core = model.core_model
    device = model.device_buffer.device              # as the wrapper (line 201)
    batch = model.get_cbottle_input(times, dataset_modality=model.dataset_modality)
    batch = _move_to_device(batch, device)
    core.sigma_max = torch.Tensor([model.sigma_max]).to(device)   # wrapper line 207:
    core.num_steps = model.sampler_steps             # a 1-element tensor, not a list
    latents = batch_latents(model, seeds)
    out, _coords = core._sample_with_latents(batch, pre_generated_latents=latents)
    return _to_numpy(out[:, list(var_idx)][:, :, 0])


# ------------------------------------------------- captured-latent checks (R7b #7)
class latent_capture:
    """Temporarily wrap core_model._sample_with_latents so the
    pre_generated_latents actually handed to the sampler are recorded —
    dtype, shape, the full-batch sha256 and one sha256 per sample — instead
    of trusting what a separately-called latents_fn would have produced
    (R7b #7: the old --verify-latents compared a bypass, not the real input).
    Use as a context manager; records land in .records (one dict per call)."""

    def __init__(self, model):
        self.core = getattr(model, "core_model", None)
        if self.core is None or not callable(
                getattr(self.core, "_sample_with_latents", None)):
            raise RuntimeError(
                "model has no core_model._sample_with_latents to capture; the "
                "latent verification needs the real sampling entry point")
        self.records = []

    def __enter__(self):
        orig = self.core._sample_with_latents
        self._orig = orig
        self._had_own = "_sample_with_latents" in vars(self.core)
        capture = self

        def wrapped(batch, pre_generated_latents=None, **kw):
            capture.records.append(capture._summarize(pre_generated_latents))
            return orig(batch, pre_generated_latents=pre_generated_latents, **kw)

        self.core._sample_with_latents = wrapped
        return self

    def __exit__(self, *exc):
        if self._had_own:
            self.core._sample_with_latents = self._orig
        else:
            self.core.__dict__.pop("_sample_with_latents", None)
        return False

    def _summarize(self, latents):
        arr = np.asarray(_to_numpy(latents))
        return {"seeds": None, "dtype": str(arr.dtype),
                "shape": tuple(int(n) for n in arr.shape),
                "sha256": rc.sha256_bytes(np.ascontiguousarray(arr).tobytes()),
                "per_sample_sha256": [
                    rc.sha256_bytes(np.ascontiguousarray(arr[k]).tobytes())
                    for k in range(arr.shape[0])],
                "arr": arr}


def check_captured_latents(model, rec, seeds, latents_fn, what, stream=None):
    """R7b #7: judge the latent the sampler really received: sample k must be
    bitwise what latents_fn generates for [seed_k] alone, and different k
    must carry different latents (a sampling path that repeats the first seed
    fails here even though the equal-seed start-up checks see nothing).
    Returns the printable record (everything but the array)."""
    arr = rec["arr"]
    n = len(seeds)
    if arr.ndim < 1 or arr.shape[0] != n:
        raise RuntimeError(f"{what}: captured latent batch size {arr.shape} does "
                           f"not match the {n} sample seeds")
    for k in range(n):
        want = np.asarray(_to_numpy(latents_fn(model, [int(seeds[k])])))
        got = arr[k:k + 1]
        if got.shape != want.shape:
            raise RuntimeError(
                f"{what}: latent of sample {k} has shape {got.shape}, per-seed "
                f"generation gives {want.shape}")
        if got.dtype != want.dtype or np.ascontiguousarray(got).tobytes() \
                != np.ascontiguousarray(want).tobytes():
            raise RuntimeError(
                f"{what}: latent of sample {k} (seed {seeds[k]}) is not bitwise "
                f"the per-seed generation (dtype {got.dtype} vs {want.dtype}, "
                f"sha256 {rec['per_sample_sha256'][k][:16]}...) — the sampling "
                f"path did not use one generator per sample seed")
    for k in range(n):
        for j in range(k + 1, n):
            if rec["per_sample_sha256"][k] == rec["per_sample_sha256"][j]:
                raise RuntimeError(
                    f"{what}: samples {k} and {j} share the same latent (sha256 "
                    f"{rec['per_sample_sha256'][k][:16]}...; seeds {seeds[k]} / "
                    f"{seeds[j]}) — the sampling path repeats a seed")
    out = {k: v for k, v in rec.items() if k != "arr"}
    out["seeds"] = [int(s) for s in seeds]
    return out


def check_bitwise_equal(a, b, what):
    """(ok, reason) for exact array equality — the decision logic of the
    start-up wrapper-vs-sample_block equivalence check."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False, f"{what}: shapes {a.shape} vs {b.shape}"
    if a.dtype != b.dtype:
        return False, f"{what}: dtypes {a.dtype} vs {b.dtype}"
    if not np.array_equal(a, b):
        d = np.abs(a.astype("float64") - b.astype("float64"))
        i = np.unravel_index(int(d.argmax()), a.shape)
        return False, f"{what}: max abs diff {d.max():.3e} at {i}"
    return True, "ok"


def wrapper_equivalence_check(model, cfg, var_idx, sample_fn):
    """Two start-up equivalence checks (R7 #7), each wrapper __call__ vs
    sample_fn, bit for bit in the raw dtype:
      batch 1 — 2001-01-01T00:00, seed seed_base - 1;
      batch 4 — the earliest configured month's block-0 times, four equal
      seeds seed_base - 2 (catches any sampling path that draws the whole
      batch from one stream instead of per-sample generators).
    Every model attribute the checks touch (batch_size, seed,
    core_model.sigma_max, core_model.num_steps) is saved first and restored
    afterwards.  Raises RuntimeError on any mismatch; returns True."""
    saved = {"batch_size": getattr(model, "batch_size", None),
             "seed": getattr(model, "seed", None)}
    core = getattr(model, "core_model", None)
    for key in ("sigma_max", "num_steps"):
        if core is not None and hasattr(core, key):
            saved["core_model." + key] = getattr(core, key)
    try:
        variables = list(cfg["variables"])
        t1 = [datetime(rc.CARRIER_YEAR, 1, 1, 0, 0)]
        s1 = int(cfg["seed_base"]) - 1
        model.batch_size = 1
        model.seed = s1
        a = _to_numpy(model(t1, variables).values)
        b = _to_numpy(sample_fn(model, t1, [s1], var_idx))
        ok, reason = check_bitwise_equal(
            a, b, "wrapper __call__ vs sample_block (batch 1)")
        if not ok:
            raise RuntimeError(f"start-up equivalence check failed: {reason}")
        month0 = min(int(m) for m in cfg["months"])
        t4 = [datetime.fromisoformat(s)
              for s in rc.time_table(cfg["time_seed"], [month0], 1)[month0][0]]
        s4 = int(cfg["seed_base"]) - 2
        model.batch_size = len(t4)
        model.seed = s4
        a = _to_numpy(model(t4, variables).values)
        b = _to_numpy(sample_fn(model, t4, [s4] * len(t4), var_idx))
        ok, reason = check_bitwise_equal(
            a, b, "wrapper __call__ vs sample_block (batch 4, four equal seeds)")
        if not ok:
            raise RuntimeError(f"start-up equivalence check failed: {reason}")
        return True
    finally:
        model.batch_size = saved["batch_size"]
        model.seed = saved["seed"]
        for key in ("sigma_max", "num_steps"):
            fk = "core_model." + key
            if fk in saved:
                setattr(core, key, saved[fk])


# ------------------------------------------------------------- condition audit
def regrid_dsst_hpx(model, dsst):
    """Apply the model's own SST regridder (linear, NEST) to a 1-deg dSST
    field -> (N_HPX,) float64: the perturbation the model actually receives.
    The regridder is a submodule of the model (model.to('cuda') moves it), so
    torch tensors are built on model.device_buffer.device exactly like the
    wrapper's own SST call (float64 first, float32 fallback) and the result
    is brought back to numpy; without torch or without a device_buffer (mock)
    the plain numpy path runs.  Tries the batched (1, 180, 360) shape first,
    then (180, 360)."""
    try:
        import torch
    except ImportError:
        torch = None
    device = None
    if torch is not None:
        device = getattr(getattr(model, "device_buffer", None), "device", None)
    casts = []
    if device is not None:
        casts.append(lambda a: torch.as_tensor(a, dtype=torch.float64,
                                               device=device))
        casts.append(lambda a: torch.as_tensor(a, dtype=torch.float32,
                                               device=device))
    else:
        casts.append(lambda a: a)
    attempts = []
    for shape in ((1,) + tuple(dsst.shape), tuple(dsst.shape)):
        arr = np.ascontiguousarray(dsst, dtype="float64").reshape(shape)
        for cast in casts:
            try:
                out = model.sst_regridder(cast(arr))
            except Exception as e:
                attempts.append(f"{shape}: {e!r}")
                continue
            flat = _to_numpy(out).astype("float64").reshape(-1)
            if flat.size == rc.N_HPX:
                return flat
            attempts.append(f"{shape}: result size {flat.size} != {rc.N_HPX}")
    raise RuntimeError("cannot apply model.sst_regridder to a (180, 360) dSST "
                       "field (" + "; ".join(attempts) + ")")


def condition_tensor(ret):
    """The `condition` tensor out of a get_cbottle_input return value."""
    if hasattr(ret, "condition"):
        return ret.condition
    if isinstance(ret, dict) and "condition" in ret:
        return ret["condition"]
    return ret


def encoded_diff(c_base, c_pert):
    """(max abs diff, n changed elements) between two encoded condition
    tensors (float64)."""
    a = _to_numpy(condition_tensor(c_base)).astype("float64").ravel()
    b = _to_numpy(condition_tensor(c_pert)).astype("float64").ravel()
    if a.shape != b.shape:
        raise RuntimeError(f"encoded condition shapes differ: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0, 0
    return float(np.max(np.abs(a - b))), int(np.count_nonzero(a != b))


# ------------------------------------------------------------------- environment
def hash_files(names, paths):
    """[{name, bytes, sha256}] for checkpoint-content hashing; receives the
    path list so tests can stand in temp files."""
    return [{"name": n, "bytes": os.path.getsize(p), "sha256": rc.sha256_file(p)}
            for n, p in zip(names, paths)]


def collect_identity_facts(cfg, base_window_sha256=None):
    """Server-only environment facts for the identity payload.  The base
    window hash is taken from the loaded model when given; otherwise the
    amip file is opened with xarray (launcher path)."""
    from importlib.metadata import version
    import torch            # noqa: F401
    import xarray as xr
    from earth2studio.data import CBottle3D

    pkg = CBottle3D.load_default_package()
    paths = [pkg.resolve(n) for n in CHECKPOINT_NAMES]
    amip = pkg.resolve("amip_midmonth_sst.nc")
    if base_window_sha256 is None:
        da = xr.open_dataset(str(amip))["tosbcs"]
        base_window_sha256 = rc.window_sha256(
            rc.base_window(cfg, da.values, da.time.values))

    def ver(name):
        try:
            return version(name)
        except Exception:
            return None

    return {"checkpoints": hash_files(list(CHECKPOINT_NAMES), paths),
            "amip_midmonth_sst_sha256": rc.sha256_file(amip),
            "versions": {"python": platform.python_version(),
                         "torch": torch.__version__,
                         "earth2studio": ver("earth2studio"),
                         "cbottle": ver("cbottle"),
                         "numpy": np.__version__,
                         "xarray": xr.__version__},
            "input_sha256": {k: rc.sha256_file(cfg["inputs"][k])
                             for k in rc.INPUT_KEYS},
            "code_sha256": code_sha256(IDENTITY_CODE_FILES),
            "base_window_sha256": base_window_sha256}


def channel_provenance(model, variables):
    """R7 #13 truth table: for every stored variable, whether
    core_model.era5_mask / core_model.icon_mask select its channel.  When
    either attribute is unavailable the result is an error string instead —
    the worker records it and keeps running."""
    core = getattr(model, "core_model", None)
    if core is None:
        return {"error": "model has no core_model attribute; channel "
                         "provenance (era5_mask / icon_mask) not available"}
    try:
        em = np.asarray(_to_numpy(getattr(core, "era5_mask"))).astype(bool).ravel()
        im = np.asarray(_to_numpy(getattr(core, "icon_mask"))).astype(bool).ravel()
    except Exception as e:
        return {"error": f"cannot read core_model.era5_mask / icon_mask: {e!r}"}
    lex = [str(v) for v in model.VARIABLES]
    if em.size != len(lex) or im.size != len(lex):
        return {"error": f"era5_mask / icon_mask sizes {em.size} / {im.size} != "
                         f"model lexicon size {len(lex)}"}
    return {name: {"era5_mask": bool(em[lex.index(name)]),
                   "icon_mask": bool(im[lex.index(name)])}
            for name in variables}


def collect_env_info(cfg_sha256, launch_utc, identity_sha256,
                     channel_provenance_table=None):
    """Provenance log; each server-only piece degrades to an error string
    instead of killing the worker."""
    info = {"hostname": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": None, "torch_version": None, "earth2studio_version": None,
            "checkpoints": [], "amip_midmonth_sst": {}, "package_error": None,
            "code_sha256": code_sha256(), "config_sha256": cfg_sha256,
            "identity_sha256": identity_sha256, "launch_utc": launch_utc,
            "channel_provenance": channel_provenance_table,
            "start_utc": rc.utc_now()}
    try:
        import torch
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch_error"] = repr(e)
    try:
        from importlib.metadata import version
        info["earth2studio_version"] = version("earth2studio")
    except Exception as e:
        info["earth2studio_error"] = repr(e)
    try:
        from earth2studio.data import CBottle3D
        pkg = CBottle3D.load_default_package()
        for name in CHECKPOINT_NAMES:
            p = pkg.resolve(name)
            info["checkpoints"].append({"name": name, "path": str(p),
                                        "bytes": os.path.getsize(p)})
        amip = pkg.resolve("amip_midmonth_sst.nc")
        info["amip_midmonth_sst"] = {"path": str(amip), "sha256": rc.sha256_file(amip)}
    except Exception as e:
        info["package_error"] = repr(e)
    return info


def write_env_json(out_root, worker, info, launch_utc):
    """logs/env_<launch_utc>_w<k>.json: one file per worker per launch,
    never overwritten (INTERFACE §4)."""
    logs = os.path.join(out_root, "logs")
    os.makedirs(logs, exist_ok=True)
    path = os.path.join(logs, f"env_{launch_utc}_w{worker}.json")
    if os.path.exists(path):
        raise ValueError(f"refusing to overwrite existing {path} "
                         f"(one env log per launch; use a fresh --launch-utc)")
    with open(path, "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")


def write_geometry(path):
    """INTERFACE §5 geometry file; server only (earth2grid)."""
    if os.path.exists(path):
        raise ValueError(f"refusing to overwrite existing geometry file {path}")
    import earth2grid
    g = earth2grid.healpix.Grid(6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
    lat = np.asarray(g.lat, dtype="float64")
    lon = np.asarray(g.lon, dtype="float64")
    with open(path, "wb") as f:  # file object: respect the exact path
        np.savez(f, lat=lat, lon=lon, nside=np.int64(64),
                 pixel_order=np.array(["NEST"]))


# ------------------------------------------------------------------------- state
def make_state(model, cfg, config_sha256, conds=None, identity_sha256=""):
    """Precomputed per-run state: condition records + verified dSST fields +
    the base-state SST window written onto the 2001 carrier + variable
    indices + geometry for the condition audit (gate included, R7 #2) + the
    fixed audit_times (earliest month, block 0 — R7 #6)."""
    if conds is None:
        conds = rc.load_conditions(cfg)
    da = model.sst["tosbcs"]
    tosbcs = da.values
    time_values = da.time.values
    window_idx = rc.window_indices(time_values, rc.CARRIER_YEAR)   # carrier slots
    base = rc.base_window(cfg, tosbcs, time_values)                # source values
    with np.load(cfg["inputs"]["geometry"], allow_pickle=False) as z:
        hpx_lat = np.asarray(z["lat"], dtype="float64")
        hpx_lon = np.asarray(z["lon"], dtype="float64")
    if hpx_lat.shape != (rc.N_HPX,) or hpx_lon.shape != (rc.N_HPX,):
        raise ValueError(f"{cfg['inputs']['geometry']}: lat/lon must be "
                         f"({rc.N_HPX},), got {hpx_lat.shape}/{hpx_lon.shape}")
    ok, reason = rc.compare_geometry_earth2grid(hpx_lat, hpx_lon)
    if ok is False:
        raise ValueError(f"{cfg['inputs']['geometry']}: {reason}")
    if ok is None:
        print(f"NOTE: geometry vs earth2grid comparison {reason}", flush=True)
    month0 = min(int(m) for m in cfg["months"])
    audit_iso = rc.time_table(cfg["time_seed"], [month0], 1)[month0][0]
    return {"conds": conds,
            "cond_kind": {c["cond_id"]: c["kind"] for c in conds},
            "dsst": {c["cond_id"]:
                     (rc.read_dsst(c["dsst_file"], c["dsst_sha256"])
                      if c["dsst_file"] else
                      np.zeros(base.shape[1:], dtype="float64"))
                     for c in conds},
            "dsst_sha256": {c["cond_id"]: c["dsst_sha256"] for c in conds},
            "window_idx": window_idx,
            "window_times": time_values[window_idx],
            "base": base,
            "base_window_sha256": rc.window_sha256(base),
            "config_sha256": config_sha256,
            "identity_sha256": identity_sha256,
            "var_idx": variable_indices(model, cfg["variables"]),
            "hpx_lat": hpx_lat,
            "hpx_lon": hpx_lon,
            "audit_times": [datetime.fromisoformat(s) for s in audit_iso],
            "audit_times_iso": list(audit_iso)}


def write_condition_window(model, state, cond_id):
    """Write base(+dSST) of one condition into the carrier window (the
    Injector's state B; also the injection --verify-latents uses)."""
    target = (state["base"].astype("float64")
              + state["dsst"][cond_id][None, :, :]).astype("float32")
    write_window(model, state, target)


def write_window(model, state, values):
    model.sst["tosbcs"].values[state["window_idx"]] = values


def _parses_as_record(data):
    """Whether the bytes parse as one complete JSON *record* (an object) —
    the R7c #6 legality test for an audit tail line."""
    try:
        v = json.loads(data.decode("utf-8"))
    except Exception:
        return False
    return isinstance(v, dict)


def read_condition_audit(path):
    """Parsed lines of condition_audit.jsonl (R7 #6): a damaged LAST
    NON-EMPTY line is recognized, reported as a warning and skipped — with
    or without a terminating newline (R7c #6: legality is judged by JSON
    parseability, not by the last byte); a corrupt line elsewhere is a hard
    error."""
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        raw = f.read()
    lines = raw.split("\n")
    last_content = max((i for i, l in enumerate(lines) if l.strip()),
                       default=None)
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            if i == last_content:
                print(f"WARNING: {path}: ignoring damaged trailing line "
                      f"({len(line)} bytes)", flush=True)
            else:
                raise RuntimeError(f"{path} line {i + 1} is not valid JSON")
    return out


def repair_condition_audit_tail(path, utc=None):
    """R7c #6 / R7b #6, call while holding the audit lock
    (condition_audit.jsonl.lock): the LAST NON-EMPTY line's legality is
    judged by whether it parses as a complete JSON record — not by whether
    the file's last byte is a newline.  A complete record missing only its
    newline gets the newline appended; a damaged last line (a crash
    mid-append, with OR without a terminating newline) is moved to
    <path-minus-.jsonl>.fragment.<utc> and the file is truncated back to
    the last complete record.  Both repairs run even when no append
    follows (worker start).  Returns the fragment path, or None when
    nothing needed repairing."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        raw = f.read()
    body = raw.rstrip(b"\n")
    if not body:
        return None
    head, sep, last = body.rpartition(b"\n")
    if _parses_as_record(last):       # whole record, maybe missing newline
        if not raw.endswith(b"\n"):
            with open(path, "ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
        return None
    stem = os.path.basename(path)
    if stem.endswith(".jsonl"):
        stem = stem[:-len(".jsonl")]
    frag = os.path.join(os.path.dirname(path) or ".",
                        f"{stem}.fragment.{utc or rc.utc_stamp()}")
    with open(frag, "wb") as f:
        f.write(last)
        f.flush()
        os.fsync(f.fileno())
    keep = len(head) + 1 if sep else 0
    with open(path, "r+b") as f:
        f.truncate(keep)
        f.flush()
        os.fsync(f.fileno())
    print(f"WARNING: {path}: moved a {len(last)}-byte damaged trailing line "
          f"to {frag} and truncated back to the last complete record",
          flush=True)
    return frag


class Injector:
    """Writes base (+ dSST) into the model's 14-month carrier window, keeps
    the two injection checks (through the very xarray interp call the wrapper
    makes), and appends the condition-audit line the first time this worker
    injects each condition (INTERFACE §6).  R7 #6: the encoded-condition
    comparison always uses the fixed state['audit_times'] (earliest month,
    block 0) — never the current unit's times; records carry
    identity_sha256 and audit_times, are idempotent per (identity, cond_id,
    worker), and the encoded-diff verdict is enforced on write."""

    def __init__(self, model, state, out_root, worker):
        self.model = model
        self.state = state
        self.worker = worker
        self.path = os.path.join(out_root, "condition_audit.jsonl")
        self._current = None
        self._audited = set()
        # R7c #6: repair and re-read the audit inside one exclusive flock at
        # worker START — before any skip / backfill decision — so a damaged
        # tail heals even when this worker ends up appending nothing.
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path + ".lock", "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                repair_condition_audit_tail(self.path)
                records = read_condition_audit(self.path)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        for rec in records:
            # pre-existing lines of THIS identity count as already written;
            # legacy lines without identity_sha256 do not
            if rec.get("identity_sha256") is not None:
                self._audited.add((rec.get("identity_sha256"),
                                   rec.get("cond_id"), rec.get("worker")))

    def _audit_key(self, cond_id):
        return (self.state["identity_sha256"], cond_id, self.worker)

    def ensure(self, cond_id, times):
        if cond_id == self._current:
            return
        st = self.state
        dsst = st["dsst"][cond_id]
        base = st["base"]
        wi, wtimes = st["window_idx"], st["window_times"]
        da = self.model.sst["tosbcs"]
        t64 = np.array(times, dtype="datetime64[ns]")
        target = base.astype("float64") + dsst[None, :, :]
        audit = self._audit_key(cond_id) not in self._audited

        da.values[wi] = base                                    # state A: base
        xr_base = np.asarray(
            da.interp(time=t64, method="linear").values, dtype="float64")
        c_base = (self.model.get_cbottle_input(
            list(st["audit_times"]), dataset_modality=self.model.dataset_modality)
            if audit else None)
        da.values[wi] = target.astype("float32")                # state B: base+dSST
        xr_pert = np.asarray(
            da.interp(time=t64, method="linear").values, dtype="float64")

        # (1) xarray interp of the injected window vs our numpy interp
        ref = rc.interp_linear(wtimes, target, times)
        err1 = float(np.max(np.abs(xr_pert - ref)))
        if not err1 <= INJECT_TOL_K:
            raise RuntimeError(
                f"SST injection check 1 failed for {cond_id}: max|xarray - numpy| "
                f"= {err1:.3e} K > {INJECT_TOL_K:.0e} K (is model.sst['tosbcs'].values "
                f"a view of the dataset's buffer? correct window indices?)")

        # (2) injection amount = same xarray call under the two write states;
        # must equal the time-interpolated dSST, and be exactly 0 where dSST is 0
        diff = xr_pert - xr_base
        dsst_t = rc.interp_linear(wtimes, np.broadcast_to(dsst, base.shape), times)
        err2 = float(np.max(np.abs(diff - dsst_t)))
        if not err2 <= INJECT_TOL_K:
            raise RuntimeError(
                f"SST injection check 2 failed for {cond_id}: max|diff - "
                f"interp(dSST)| = {err2:.3e} K > {INJECT_TOL_K:.0e} K")
        land = dsst == 0.0
        if not np.all(diff[:, land] == 0.0):
            n_bad = int(np.count_nonzero(diff[:, land]))
            raise RuntimeError(
                f"SST injection check 2 failed for {cond_id}: diff is not exactly "
                f"0 at {n_bad} cells where dSST == 0")

        if audit:
            c_pert = self.model.get_cbottle_input(
                list(st["audit_times"]),
                dataset_modality=self.model.dataset_modality)
            self._append_audit(cond_id, dsst, c_base, c_pert)   # stays in state B
            self._audited.add(self._audit_key(cond_id))
        self._current = cond_id

    def _append_audit(self, cond_id, dsst, c_base, c_pert):
        st = self.state
        lat, lon = pl.canonical_grid()
        hpx = regrid_dsst_hpx(self.model, dsst)
        enc_max, enc_n = encoded_diff(c_base, c_pert)
        # R7 #6 verdict: a nonzero perturbation must change the encoded
        # condition (finite, > 0, with changed elements); base and zero must
        # be exactly 0.  Anything else fails the worker before units appear.
        if st["cond_kind"].get(cond_id) in ("base", "zero"):
            if enc_max != 0.0 or enc_n != 0:
                raise RuntimeError(
                    f"condition audit failed for {cond_id} "
                    f"(kind {st['cond_kind'].get(cond_id)!r}): encoded condition "
                    f"changed (max abs diff {enc_max!r}, n changed {enc_n}) but "
                    f"must be exactly 0")
        elif not (np.isfinite(enc_max) and enc_max > 0.0 and enc_n > 0):
            raise RuntimeError(
                f"condition audit failed for {cond_id} "
                f"(kind {st['cond_kind'].get(cond_id)!r}): a nonzero perturbation "
                f"must change the encoded condition, got max abs diff "
                f"{enc_max!r}, n changed {enc_n}")
        i = int(np.argmax(np.abs(hpx)))
        entry = {"cond_id": cond_id,
                 "identity_sha256": st["identity_sha256"],
                 "dsst_sha256": st["dsst_sha256"][cond_id],
                 "audit_times": list(st["audit_times_iso"]),
                 "integral_1deg_K_km2": rc.integral_1deg_K_km2(dsst, lat, lon),
                 "integral_hpx_K_km2": float(hpx.sum() * rc.HPX_CELL_AREA_KM2),
                 "max_abs_hpx_K": float(np.abs(hpx).max()),
                 "argmax_lat": float(st["hpx_lat"][i]),
                 "argmax_lon": float(st["hpx_lon"][i]),
                 "n_pix_changed": int((np.abs(hpx) > 1e-9).sum()),
                 "encoded_condition_max_abs_diff": enc_max,
                 "encoded_condition_n_changed": enc_n,
                 "worker": self.worker,
                 "utc": rc.utc_now()}
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        # R7b #6: repair-then-append under an exclusive flock, so concurrent
        # workers cannot interleave and a truncated trailing line can no
        # longer absorb the next append.
        with open(self.path + ".lock", "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                repair_condition_audit_tail(self.path)
                with open(self.path, "a") as f:
                    f.write(json.dumps(entry, sort_keys=True) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------------ main loop
def run_units(model, cfg, units, out_root, worker, state, sample_fn=None,
              latents_fn=None, launch_utc=None):
    """Process assigned units; idempotent (existing valid units are skipped).
    sample_fn(model, times, seeds, var_idx) supplies the sampling path — the
    real sample_block on the server, a mock equivalent in tests — and returns
    the model's raw dtype (float64 on the server); the raw output is checked
    for shape and finiteness, then cast to float32 for the unit files
    (INTERFACE §3), and re-checked for finiteness in case the cast overflows
    to inf.  R7b #6: assigned conditions that already have valid units but no
    audit line for this (identity, cond, worker) get it backfilled before any
    sampling.  R7b #7: the first unit this worker samples runs under a
    latent_capture and its record goes into the progress log.  R7c #5: every
    progress record carries `launch_utc` (the launch this worker runs for),
    which --status and the watchdog attribute units by.  Raises on any
    failed check -> the worker exits nonzero without writing the failing
    unit."""
    if sample_fn is None:
        sample_fn = sample_block
    if latents_fn is None:
        latents_fn = batch_latents
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    progress = os.path.join(out_root, "logs", f"progress_w{worker}.jsonl")
    variables = list(cfg["variables"])
    bs = cfg["block_size"]
    var_idx = state["var_idx"]
    inj = Injector(model, state, out_root, worker)
    skipped = 0
    # R7b #5: a unit's config_sha256 must name a snapshot registered in the
    # run manifest's config_history (the worker's own snapshot among them).
    hist = state.get("config_history_sha256") or {state["config_sha256"]}

    def expected_for(u):
        return {"cond_id": u["cond_id"], "month": u["month"], "block": u["block"],
                "seeds": u["seeds"], "times": u["times"],
                "sample_index": u["sample_index"], "hour_bin": u["hour_bin"],
                "identity_sha256": state["identity_sha256"],
                "dsst_sha256": state["dsst_sha256"][u["cond_id"]],
                "base_window_sha256": state["base_window_sha256"],
                "variables": variables, "block_size": bs,
                "config_history_sha256": hist}

    # R7b #6: worker-start audit backfill — every assigned condition lacking
    # this worker's audit line is injected (audited) now, so a resume whose
    # units are all valid still leaves the audit complete.
    backfilled = []
    for cond_id in dict.fromkeys(u["cond_id"] for u in units):
        if inj._audit_key(cond_id) not in inj._audited:
            inj.ensure(cond_id, state["audit_times"])
            backfilled.append(cond_id)
    if backfilled:
        print(f"[w{worker}] audit backfill: {', '.join(backfilled)}", flush=True)

    captured_first = False
    for u in units:
        tag = f"{u['cond_id']} m{u['month']:02d} b{u['block']:03d}"
        path = rc.unit_path(out_root, u["cond_id"], u["month"], u["block"])
        ok, reason = rc.validate_unit(path, expected_for(u))
        if ok:
            skipped += 1
            print(f"[w{worker}] skip  {tag} (exists, valid)", flush=True)
            continue
        if os.path.exists(path):
            # R7 #5: an existing invalid file is logged, then either refused
            # (its identity names a different experiment) or quarantined and
            # recomputed (corrupt / incomplete / keys of another run shape).
            ident = rc.unit_identity(path)
            if ident is not None and ident != state["identity_sha256"]:
                raise RuntimeError(
                    f"unit {tag}: existing file {path} is invalid ({reason}) and "
                    f"its identity_sha256 {ident} belongs to a different "
                    f"experiment (this run: {state['identity_sha256']}); refusing "
                    f"to quarantine or overwrite it")
            moved = rc.quarantine_unit(out_root, path, rc.utc_stamp())
            print(f"[w{worker}] quarantine {tag}: {reason} -> {moved}", flush=True)
            with open(progress, "a") as f:
                f.write(json.dumps({"event": "quarantine",
                                    "cond_id": u["cond_id"], "month": u["month"],
                                    "block": u["block"], "reason": reason,
                                    "moved_to": moved, "worker": worker,
                                    "launch_utc": launch_utc,
                                    "utc": rc.utc_now()}) + "\n")
        inj.ensure(u["cond_id"], u["times"])
        t0 = time.time()
        if not captured_first:
            # R7b #7: the first unit this worker samples is verified against
            # the latents the sampler really received.
            with latent_capture(model) as cap:
                x = np.asarray(sample_fn(model, u["times"], u["seeds"], var_idx))
            if len(cap.records) != 1:
                raise RuntimeError(
                    f"unit {tag}: expected exactly one sampler call to capture, "
                    f"got {len(cap.records)}")
            rec = check_captured_latents(model, cap.records[0], u["seeds"],
                                         latents_fn, f"unit {tag} (first captured)")
            captured_first = True
            with open(progress, "a") as f:
                f.write(json.dumps(
                    {"event": "latent_capture", "cond_id": u["cond_id"],
                     "month": u["month"], "block": u["block"], "worker": worker,
                     "launch_utc": launch_utc,
                     "latent_dtype": rec["dtype"],
                     "latent_shape": list(rec["shape"]),
                     "latent_sha256": rec["sha256"],
                     "latent_per_sample_sha256": rec["per_sample_sha256"],
                     "seeds": rec["seeds"], "utc": rc.utc_now()}) + "\n")
        else:
            x = np.asarray(sample_fn(model, u["times"], u["seeds"], var_idx))
        wall = time.time() - t0
        want = (bs, len(variables), rc.N_HPX)
        if x.shape != want or not np.isfinite(x).all():
            raise RuntimeError(
                f"unit {tag}: model output shape {x.shape} (expected {want}) "
                f"or non-finite values; aborting")
        x = x.astype(np.float32)     # INTERFACE §3: unit fields are float32;
        if not np.isfinite(x).all(): # float64 beyond float32 max becomes inf
            raise RuntimeError(
                f"unit {tag}: non-finite values after the float64->float32 "
                f"cast (overflow); aborting")
        rc.write_unit(path, {
            "fields": x,
            "variables": np.array(variables, dtype="<U16"),
            "times": np.array([t.strftime("%Y-%m-%dT%H:%M:%S") for t in u["times"]],
                              dtype="<U19"),
            "sample_index": np.asarray(u["sample_index"], dtype="int64"),
            "hour_bin": np.asarray(u["hour_bin"], dtype="int64"),
            "seeds": np.asarray(u["seeds"], dtype="int64"),
            "cond_id": np.array(u["cond_id"], dtype="<U64"),
            "month": np.int64(u["month"]),
            "block": np.int64(u["block"]),
            "identity_sha256": np.array(state["identity_sha256"], dtype="<U64"),
            "config_sha256": np.array(state["config_sha256"], dtype="<U64"),
            "dsst_sha256": np.array(state["dsst_sha256"][u["cond_id"]], dtype="<U64"),
            "base_window_sha256": np.array(state["base_window_sha256"], dtype="<U64"),
            "wall_s": np.float64(wall),
        }, worker)
        with open(progress, "a") as f:
            f.write(json.dumps({"cond_id": u["cond_id"], "month": u["month"],
                                "block": u["block"], "worker": worker,
                                "launch_utc": launch_utc,
                                "wall_s": round(wall, 3),
                                "utc": rc.utc_now()}) + "\n")
        print(f"[w{worker}] done  {tag} seeds={u['seeds'][0]}..{u['seeds'][-1]} "
              f"{wall:.1f}s", flush=True)

    bad = []
    for u in units:
        ok, reason = rc.validate_unit(rc.unit_path(out_root, u["cond_id"],
                                                   u["month"], u["block"]),
                                      expected_for(u))
        if not ok:
            bad.append(f"{u['cond_id']}/m{u['month']:02d}/b{u['block']:03d}: {reason}")
    if bad:
        raise RuntimeError("units finished invalid:\n  " + "\n  ".join(bad))
    print(f"[w{worker}] all {len(units)} units complete "
          f"({skipped} skipped, {len(units) - skipped} run)", flush=True)


# ------------------------------------------------------------------ start-up gates
def identity_problems(out_root, payload):
    """Worker-side gate: the stored experiment_identity.json must exist, be
    self-consistent, and match the recomputed payload field for field."""
    try:
        stored = rc.read_identity(out_root)
    except ValueError as e:
        return [str(e)]
    problems = rc.identity_file_problems(stored)
    problems += [f"experiment identity differs: {f}"
                 for f in rc.identity_diff(stored.get("payload") or {}, payload)]
    return problems


def config_history_sha256s(out_root, include=None):
    """The sha256 set registered in run_manifest.json's config_history (plus
    `include` when given); an unreadable manifest degrades to just `include`
    (the gates that need the manifest refuse elsewhere)."""
    mp = os.path.join(out_root, "run_manifest.json")
    out = set()
    try:
        with open(mp, "r") as f:
            man = json.load(f)
        out = {e.get("config_sha256") for e in man.get("config_history", [])}
    except (OSError, ValueError):
        pass
    if include is not None:
        out.add(include)
    return out


def check_config_registered(out_root, config_path, cfg_sha256):
    """R7b #3: the config snapshot this worker runs on must be registered in
    run_manifest.json's config_history under both its file name and its
    sha256 — a modified or unknown snapshot refuses before any sampling."""
    mp = os.path.join(out_root, "run_manifest.json")
    if not os.path.exists(mp):
        raise ValueError(f"{mp} not found: run launch_workers.py first")
    with open(mp, "r") as f:
        man = json.load(f)
    name = os.path.basename(os.path.abspath(config_path))
    for e in man.get("config_history", []):
        if e.get("config_snapshot") == name:
            if e.get("config_sha256") != cfg_sha256:
                raise ValueError(
                    f"{mp}: config snapshot {name} is registered with sha256 "
                    f"{e.get('config_sha256')} but the file's bytes hash to "
                    f"{cfg_sha256}; the snapshot was modified after the launch")
            return
    raise ValueError(f"{mp}: config snapshot {name} is not registered in "
                     f"config_history (workers must run on a launcher snapshot)")


def check_manifest_for_worker(out_root, cfg, conds, identity_sha256):
    """R7 #3 condition-freeze gate: the run manifest must carry exactly the
    condition set this (snapshot-read) config loads — one no more, one no
    fewer, every record field equal — and the same months / n_blocks /
    block_size / variables / run_name / units_expected.  R7b #3: cond_ids
    must be unique on both sides (a dict comparison would collapse a
    conflicting duplicate into silence), the record counts must match, and
    per-record key sets must be equal before fields are compared (a missing
    key is NOT a null).  Any difference refuses before any sampling."""
    mp = os.path.join(out_root, "run_manifest.json")
    if not os.path.exists(mp):
        raise ValueError(f"{mp} not found: run launch_workers.py first")
    with open(mp, "r") as f:
        man = json.load(f)
    if man.get("identity_sha256") != identity_sha256:
        raise ValueError(f"{mp}: identity_sha256 {man.get('identity_sha256')} != "
                         f"this run's {identity_sha256}")
    man_conds = man.get("conditions", [])
    for side, records in (("manifest", man_conds), ("this config", conds)):
        dup = rc.duplicate_cond_ids(records)
        if dup:
            raise ValueError(f"{mp}: duplicate cond_id(s) {dup} among the "
                             f"{side} conditions")
    if len(man_conds) != len(conds):
        raise ValueError(f"{mp}: manifest has {len(man_conds)} condition records, "
                         f"this config loads {len(conds)} (the condition set must "
                         f"match exactly)")
    man_by = {c["cond_id"]: c for c in man_conds}
    new_by = {c["cond_id"]: c for c in conds}
    missing = [cid for cid in new_by if cid not in man_by]
    if missing:
        raise ValueError(f"{mp}: condition(s) {missing} of this config are not in "
                         f"the manifest (launch_workers.py must add them first)")
    extra = [cid for cid in man_by if cid not in new_by]
    if extra:
        raise ValueError(f"{mp}: manifest condition(s) {extra} are not selected "
                         f"by this config (the condition set must match exactly)")
    for cid in sorted(new_by):
        dd = rc.condition_record_diff(man_by[cid], new_by[cid])
        if dd:
            raise ValueError(f"{mp}: condition record {cid} differs between the "
                            f"frozen run and this config (fields: {', '.join(dd)})")
    want = {"months": list(cfg["months"]),
            "n_blocks": int(cfg["n_blocks"]),
            "block_size": int(cfg["block_size"]),
            "variables": list(cfg["variables"]),
            "run_name": cfg["run_name"],
            "units_expected": len(conds) * len(cfg["months"]) * cfg["n_blocks"]}
    for key, got in want.items():
        if man.get(key) != got:
            raise ValueError(f"{mp}: {key} {man.get(key)!r} != this config's "
                             f"{got!r}; the run is frozen")


def prepare_and_run(model, cfg, cfg_sha256, units, out_root, worker, launch_utc,
                    facts_fn, sample_fn=None, conds=None, n_total=None,
                    latents_fn=None):
    """The post-load half of main(): make_state -> identity -> freeze gates ->
    env log -> equivalence checks -> run_units, factored out so the mock e2e
    can drive it with a fake facts_fn / sample_fn (collect_identity_facts
    needs the real earth2studio package).  Returns the experiment identity
    sha256; state['identity_sha256'] is set from it, so every unit written
    here carries it (INTERFACE §3)."""
    if sample_fn is None:
        sample_fn = sample_block
    if latents_fn is None:
        latents_fn = batch_latents
    state = make_state(model, cfg, cfg_sha256, conds=conds)
    facts = facts_fn(cfg, state["base_window_sha256"])
    payload = rc.identity_payload(cfg, facts)
    identity_sha256 = rc.payload_sha256(payload)
    state["identity_sha256"] = identity_sha256       # make_state default was ""
    problems = identity_problems(out_root, payload)
    if problems:
        raise RuntimeError("experiment identity gate failed:\n  "
                           + "\n  ".join(problems))
    check_manifest_for_worker(out_root, cfg, state["conds"], identity_sha256)
    # R7b #5: units may carry any launch's config_sha256, as long as it is
    # one of the snapshots config_history registered.
    state["config_history_sha256"] = config_history_sha256s(out_root,
                                                            include=cfg_sha256)
    try:
        write_env_json(out_root, worker,
                       collect_env_info(cfg_sha256, launch_utc, identity_sha256,
                                        channel_provenance(model,
                                                           list(cfg["variables"]))),
                       launch_utc)
    except OSError as e:
        print(f"WARNING: could not write env log: {e}", flush=True)

    # the reproduced sampling path must equal the stock wrapper bit for bit
    write_window(model, state, state["base"])
    wrapper_equivalence_check(model, cfg, state["var_idx"], sample_fn)

    print(f"[w{worker}] start: {len(units)}/{n_total if n_total is not None else len(units)} "
          f"units, modality={cfg['modality']}, batch_size={cfg['block_size']}", flush=True)
    run_units(model, cfg, units, out_root, worker, state, sample_fn=sample_fn,
              latents_fn=latents_fn, launch_utc=launch_utc)
    return identity_sha256


# ------------------------------------------------------------ --verify-latents
def verify_latents(model, cfg, state, sample_fn, latents_fn, stream=None,
                   save_npz=None):
    """R7b #7 server acceptance check (writes no units): for the earliest
    configured month, block 0 — the same audit_times the condition audit
    uses — wrap core_model._sample_with_latents during the real sample_fn
    calls and judge the latents the sampler actually received: per-sample k
    bitwise equal to latents_fn(model, [seed_k]) alone, distinct across k,
    and (b) the same k bitwise-identical under base / one warm / one cold
    condition (latents cannot depend on the injected SST).  Prints per-sample
    latent summaries and per-variable global means of the 3 x 4 outputs
    (plus the sic min/max when sic is stored), and optionally saves the 12
    output arrays and the full latent hashes to an npz for cross-GPU
    bitwise comparison.  Returns {cond_id: [per-sample latent summaries]}."""
    if stream is None:
        stream = sys.stdout
    month0 = min(int(m) for m in cfg["months"])
    times = list(state["audit_times"])
    seeds = rc.unit_seeds(cfg["seed_base"], month0, 0, cfg["block_size"])
    warm = next((c["cond_id"] for c in state["conds"]
                 if c["kind"] not in ("base", "zero") and (c["amp"] or 0.0) > 0), None)
    cold = next((c["cond_id"] for c in state["conds"]
                 if c["kind"] not in ("base", "zero") and (c["amp"] or 0.0) < 0), None)
    if warm is None or cold is None:
        raise ValueError("--verify-latents needs one warm and one cold nonzero "
                         "condition among the selected ones")
    chosen = ["base", warm, cold]
    lat_by_cond, summaries, outputs = {}, {}, {}
    for cond_id in chosen:
        write_condition_window(model, state, cond_id)
        with latent_capture(model) as cap:
            x = np.asarray(sample_fn(model, times, seeds, state["var_idx"]),
                           dtype="float64")
        if len(cap.records) != 1:
            raise RuntimeError(f"--verify-latents {cond_id}: expected exactly "
                               f"one sampler call to capture, got "
                               f"{len(cap.records)}")
        rec = cap.records[0]
        checked = check_captured_latents(model, rec, seeds, latents_fn,
                                         f"--verify-latents {cond_id}")
        lat_by_cond[cond_id] = rec["arr"]
        summaries[cond_id] = []
        for k in range(len(seeds)):
            a = np.asarray(rec["arr"][k], dtype="float64").ravel()
            summaries[cond_id].append({
                "k": k, "seed": int(seeds[k]),
                "first8": [float(v) for v in a[:8]],
                "mean": float(a.mean()), "std": float(a.std()),
                "sha256": rec["per_sample_sha256"][k]})
        if x.shape != (len(seeds), len(cfg["variables"]), rc.N_HPX) \
                or not np.isfinite(x).all():
            raise RuntimeError(f"--verify-latents: bad output sample shape "
                               f"{x.shape} or non-finite values under {cond_id}")
        outputs[cond_id] = x
    # (a) different k -> different latents, under every condition
    for cond_id in chosen:
        for k in range(len(seeds)):
            for j in range(k + 1, len(seeds)):
                if np.array_equal(lat_by_cond[cond_id][k], lat_by_cond[cond_id][j]):
                    raise RuntimeError(
                        f"--verify-latents: samples {k} and {j} share the same "
                        f"latent under {cond_id} (seeds {seeds[k]} / {seeds[j]})")
    # (b) the same k -> bitwise-identical latents across conditions
    for k in range(len(seeds)):
        for cond_id in chosen[1:]:
            if not np.array_equal(lat_by_cond[cond_id][k], lat_by_cond["base"][k]):
                raise RuntimeError(
                    f"--verify-latents: latent of sample {k} differs between "
                    f"{cond_id} and base (latents must not depend on the SST)")
    print(f"verify-latents: month {month0:02d} block 0, seeds {seeds.tolist()}, "
          f"conditions {chosen}", file=stream)
    r0 = checked
    print(f"  captured latent: dtype {r0['dtype']} shape {list(r0['shape'])} "
          f"batch sha256 {r0['sha256']}", file=stream)
    for cond_id in chosen:
        for s in summaries[cond_id]:
            print(f"  {cond_id:>10s} k={s['k']} seed={s['seed']} "
                  f"first8={['%.6g' % v for v in s['first8']]} "
                  f"mean={s['mean']:.8g} std={s['std']:.8g} "
                  f"sha256={s['sha256'][:16]}...", file=stream)
    print("  latent checks: per-sample bitwise vs its own seed: ok; distinct "
          "across k: ok; condition-independence: ok (bitwise, base vs "
          f"{chosen[1]} / {chosen[2]})", file=stream)
    variables = list(cfg["variables"])
    print("  output-sample global means per variable (manual check):",
          file=stream)
    for cond_id in chosen:
        row = "  ".join(f"{v}={float(outputs[cond_id][:, vi].mean()):+.6f}"
                        for vi, v in enumerate(variables))
        print(f"    {cond_id:>10s}  {row}", file=stream)
    if "sic" in variables:
        vi = variables.index("sic")
        print("  sic range (min / max over all 12 samples):", file=stream)
        for cond_id in chosen:
            s = outputs[cond_id][:, vi]
            print(f"    {cond_id:>10s}  min={float(s.min()):+.8g} "
                  f"max={float(s.max()):+.8g}", file=stream)
    if save_npz is not None:
        if os.path.exists(save_npz):
            raise ValueError(f"refusing to overwrite existing {save_npz}")
        arrays = {"cond_ids": np.array(chosen),
                  "variables": np.array(variables),
                  "seeds": np.asarray(seeds, dtype="int64"),
                  "audit_times_iso": np.array(state["audit_times_iso"])}
        for cond_id in chosen:
            arrays[f"out_{cond_id}"] = outputs[cond_id]
            arrays[f"latent_sha256_{cond_id}"] = np.array(
                [s["sha256"] for s in summaries[cond_id]], dtype="<U64")
        d = os.path.dirname(os.path.abspath(save_npz))
        os.makedirs(d, exist_ok=True)
        with open(save_npz, "wb") as f:      # file object: respect the exact path
            np.savez(f, **arrays)
        print(f"  saved {len(chosen) * len(seeds)} output samples + full latent "
              f"hashes to {save_npz}", file=stream)
    return summaries


def main(argv=None):
    ap = argparse.ArgumentParser(description="SST-patch ensemble worker")
    ap.add_argument("--config", required=True)
    ap.add_argument("--worker", type=int, default=None,
                    help="worker index (not needed for --verify-latents / "
                         "--write-geometry)")
    ap.add_argument("--n-workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-geometry", metavar="PATH", default=None)
    ap.add_argument("--launch-utc", metavar="STAMP", default=None,
                    help="launch stamp from launch_workers.py (env log name)")
    ap.add_argument("--verify-latents", action="store_true",
                    help="server acceptance check: latent summaries + "
                         "condition-independence + output means; writes no units")
    ap.add_argument("--save-npz", metavar="PATH", default=None,
                    help="with --verify-latents: save the 12 output samples "
                         "and the full latent hashes for cross-GPU bitwise "
                         "comparison")
    args = ap.parse_args(argv)

    # R7b #3: the config bytes are read exactly once; the same buffer is
    # parsed, hashed and (via cfg_sha256) frozen into every unit.
    with open(args.config, "rb") as f:
        cfg_bytes = f.read()
    cfg = rc.load_config_bytes(cfg_bytes)
    cfg_sha256 = rc.sha256_bytes(cfg_bytes)

    if args.write_geometry:
        write_geometry(args.write_geometry)
        print(f"wrote geometry to {args.write_geometry}")
        return 0

    if args.verify_latents:
        model = load_model(cfg)
        set_model_attrs(model, cfg)
        state = make_state(model, cfg, cfg_sha256)
        verify_latents(model, cfg, state, sample_fn=sample_block,
                       latents_fn=batch_latents, save_npz=args.save_npz)
        return 0

    if args.worker is None or args.n_workers is None:
        print("ERROR: --worker and --n-workers are required for a unit run")
        return 2
    if not 0 <= args.worker < args.n_workers:
        print(f"ERROR: --worker {args.worker} out of range 0..{args.n_workers - 1}")
        return 2

    out_root = cfg["out_root"]
    rc.check_out_root(out_root)

    conds = rc.load_conditions(cfg)
    cond_ids = [c["cond_id"] for c in conds]
    ttable = rc.time_table(cfg["time_seed"], cfg["months"], cfg["n_blocks"])
    units = rc.build_units(cfg, cond_ids, ttable)

    if args.dry_run:
        counts = [len(rc.partition(units, k, args.n_workers))
                  for k in range(args.n_workers)]
        print(f"units total {len(units)}; per worker {counts}")
        for u in units[:5]:
            print(f"  {u['cond_id']:>10s} m{u['month']:02d} b{u['block']:03d} "
                  f"seeds={u['seeds'].tolist()} times="
                  + ",".join(u["times_iso"]))
        return 0

    # R7b #3: a real unit run must execute a launcher snapshot registered in
    # the manifest's config_history (name and sha256 both matching).
    check_config_registered(out_root, args.config, cfg_sha256)
    ok, reason = rc.verify_time_table_file(
        os.path.join(out_root, "time_table.json"), cfg["time_seed"],
        cfg["months"], cfg["n_blocks"])
    if not ok:
        print(f"ERROR: {reason}")
        return 1
    launch_utc = args.launch_utc or rc.utc_stamp()

    model = load_model(cfg)
    set_model_attrs(model, cfg)
    prepare_and_run(model, cfg, cfg_sha256,
                    rc.partition(units, args.worker, args.n_workers),
                    out_root, args.worker, launch_utc,
                    facts_fn=collect_identity_facts, sample_fn=sample_block,
                    conds=conds, n_total=len(units))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}", flush=True)
        sys.exit(1)
