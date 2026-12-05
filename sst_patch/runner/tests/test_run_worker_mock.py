#!/usr/bin/env python3
"""Mock-model self-test for run_worker + launch_workers logic (v2).
No torch / xarray / earth2studio needed: the mock supplies sst_regridder,
get_cbottle_input, a wrapper-style __call__ and its own sample_block
equivalent (per-sample seeded noise + linear response to the injected SST).
torch, when importable, is used only for the mock's CPU device_buffer
stand-in (so regrid_dsst_hpx's torch branch runs); a plain stand-in
otherwise.  Run:  python3 sst_patch/tests/test_run_worker_mock.py
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sst_patch/
import launch_workers as lw  # noqa: E402
import patchlib as pl  # noqa: E402
import run_checks as rck  # noqa: E402
import runner_core as rc  # noqa: E402
import run_worker as rw  # noqa: E402

FAILURES = []
TOTAL = 0
N_HPX = rc.N_HPX
NOISE_SD = 0.05
# fixed grid points the mock's linear response sees: equator row (lat -0.5)
POINTS = ([89] * 8, [30, 75, 120, 165, 210, 255, 300, 345])
PATTERN = np.cos(2.0 * np.pi * np.arange(N_HPX) * 7.0 / N_HPX)   # O(1)
G = {"t850": 0.10, "tpf": 0.05}


def check(name, cond, info=""):
    global TOTAL
    TOTAL += 1
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


def simulated_proc(fn, *args):
    """Run launcher fixtures as on Linux when all placeholder pids are gone."""
    saved = (rck.have_proc, rck.proc_start_time)
    rck.have_proc = lambda: True
    rck.proc_start_time = lambda pid: None
    try:
        return fn(*args)
    finally:
        rck.have_proc, rck.proc_start_time = saved


def raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
        return None
    except Exception as e:
        return e


# ------------------------------------------------------------------- mock model
class Values:
    def __init__(self, arr):
        self.values = np.asarray(arr)


class Batch:
    def __init__(self, condition):
        self.condition = condition


class FakeCoord:
    def __init__(self, values):
        self.values = values


class TosbcsDA:
    """tosbcs stand-in: .values is the dataset's own buffer (in-place writable),
    .interp(time=..., method='linear') mirrors the wrapper's line-296 call."""

    def __init__(self, values, time_values):
        self._v = np.ascontiguousarray(values, dtype="float32")
        self.time = FakeCoord(time_values)

    @property
    def values(self):
        return self._v            # the SAME array object every time

    def interp(self, time=None, method=None):
        assert method == "linear"
        t = np.asarray(time).astype("datetime64[ns]")
        try:
            out = rc.interp_linear(self.time.values, self._v, t)
        except ValueError:        # outside the axis, like xarray -> NaN
            out = np.full((t.size,) + self._v.shape[1:], np.nan)
        return Values(out)


class CopyTosbcsDA(TosbcsDA):
    """Broken variant: .values returns a copy, so injection writes vanish."""

    @property
    def values(self):
        return self._v.copy()


class FakeSST:
    def __init__(self, da):
        self._da = da

    def __getitem__(self, key):
        assert key == "tosbcs"
        return self._da


def hpx_pixels(n=N_HPX):
    """Deterministic stand-in for the HEALPix nside-64 pixel centres: a
    Fibonacci sphere (equal-area-ish, NEST-independent)."""
    i = np.arange(n, dtype="float64")
    lat = np.degrees(np.arcsin(1.0 - 2.0 * (i + 0.5) / n))
    lon = np.mod(np.degrees(np.pi * (1.0 + 5.0 ** 0.5) * i), 360.0)
    return lat, lon


def nearest_cells(lat, lon):
    """INTERFACE §5 nearest-1-deg-cell mapping of pixel centres."""
    ilat = np.clip(np.floor(np.asarray(lat) + 90.0).astype(int), 0, 179)
    ilon = np.floor(np.mod(np.asarray(lon), 360.0)).astype(int) % 360
    return ilat, ilon


HPX_LAT, HPX_LON = hpx_pixels()
ILAT, ILON = nearest_cells(HPX_LAT, HPX_LON)


def midmonth_axis(y0=2000, y1=2002):
    out = []
    y, m = y0, 1
    while (y, m) <= (y1, 12):
        start = datetime(y, m, 1)
        nxt = datetime(y + 1, 1, 1) if m == 12 else datetime(y, m + 1, 1)
        out.append(np.datetime64(start + timedelta(days=(nxt - start).days / 2.0), "ns"))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return np.array(out)


def make_tosbcs(tv):
    """Deterministic synthetic SST: seasonal cycle + year trend + spatial field,
    float32 like the real tosbcs."""
    lat, lon = pl.canonical_grid()
    spatial = 15.0 * np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
    spatial += 5.0 * np.sin(np.deg2rad(lon))[None, :]
    vals = np.empty((tv.size,) + spatial.shape, dtype="float64")
    for i, t in enumerate(tv):
        mi = int(t.astype("datetime64[M]").astype("int64"))  # months since 1970-01
        month = mi % 12 + 1
        year = mi // 12 + 1970
        vals[i] = 275.0 + 8.0 * np.sin(2 * np.pi * month / 12.0) \
            + 0.5 * (year - 2000) + spatial
    return vals.astype("float32")


def _doy_frac(t):
    tt = t.timetuple()
    return tt.tm_yday + (tt.tm_hour * 3600 + tt.tm_min * 60 + tt.tm_sec) / 86400.0


def _noise(seed, nvar_tot):
    """One sample's latent noise: the whole (nvar, N_HPX) slab from its own
    fresh generator, like StackedRandomGenerator with per-sample seeds."""
    return np.random.default_rng(int(seed)).standard_normal(
        (nvar_tot, N_HPX)) * NOISE_SD


def _mock_fields(model, times, noise):
    """Deterministic mock output: noise (n, nvar_tot, N_HPX) + time
    climatology + linear response to the SST currently in the window."""
    t64 = np.array(times, dtype="datetime64[ns]")
    sst = model.sst["tosbcs"].interp(time=t64, method="linear").values \
        .astype("float64")
    out = np.array(noise, dtype="float64")
    for ti, t in enumerate(times):
        out[ti] += 0.3 * np.sin(2 * np.pi * _doy_frac(t) / 365.25)
    inj = sst[:, POINTS[0], POINTS[1]].mean(axis=1)
    for vi, v in enumerate(model.VARIABLES):
        out[:, vi, :] += PATTERN[None, :] * (G.get(v, 0.02) * inj)[:, None]
    return out


class MockCoreModel:
    """core_model stand-in: the sampler entry point the production
    sample_block drives.  _sample_with_latents applies the pre-generated
    latents as the noise term (so rw.latent_capture can wrap it, R7b #7) and
    carries the sigma_max / num_steps attributes the equivalence check saves
    and restores."""

    def __init__(self, model):
        self.model = model
        self.sigma_max = None
        self.num_steps = None

    def _sample_with_latents(self, batch, pre_generated_latents=None, **kw):
        noise = np.asarray(pre_generated_latents, dtype="float64")
        out = _mock_fields(self.model, batch.times, noise)
        return Values(out), None


def _drive_sampler(model, times, latents):
    """The mock's core_model._sample_with_latents call, shaped exactly like
    the production sample_block's (get_cbottle_input -> move -> sampler)."""
    batch = model.get_cbottle_input(list(times),
                                    dataset_modality=model.dataset_modality)
    batch.times = list(times)
    out, _coords = model.core_model._sample_with_latents(
        batch, pre_generated_latents=latents)
    return np.asarray(out.values)


def mock_sample_block(model, times, seeds, var_idx):
    """The mock's sample_block equivalent: per-sample seeded latents ->
    core_model._sample_with_latents -> deterministic mock fields.  Raw dtype
    float64 (n, len(var_idx), N_HPX) like the server's sampler (which
    integrates in float64); the wrapper stand-in below returns float64 too,
    so the equivalence check compares raw dtypes; run_units casts to float32
    for the unit files."""
    model._sample_hook()
    latents = mock_latents(model, seeds)
    return _drive_sampler(model, times, latents)[:, list(var_idx)]


def one_stream_sample_block(model, times, seeds, var_idx):
    """R7 #7 broken sampling path: the whole batch drawn from ONE rng stream
    seeded with the first seed (the pre-fix deviation class the batch-4
    start-up check exists to catch; invisible to the batch-1 check)."""
    model._sample_hook()
    nvar_tot = len(model.VARIABLES)
    noise = np.random.default_rng(int(seeds[0])).standard_normal(
        (len(times), nvar_tot, N_HPX)) * NOISE_SD
    return _drive_sampler(model, times, noise)[:, list(var_idx)]


def repeat_first_seed_sample_block(model, times, seeds, var_idx):
    """R7b #7 broken sampling path: the sampling function itself builds the
    latents by repeating the FIRST seed for all 4 samples and feeds them to
    the sampler.  Equal seeds see nothing in the start-up checks, so only
    the captured-latent checks (first unit / --verify-latents) can catch it."""
    model._sample_hook()
    latents = mock_latents(model, [int(seeds[0])] * len(seeds))
    return _drive_sampler(model, times, latents)[:, list(var_idx)]


def sst_dependent_sample_block(model, times, seeds, var_idx):
    """Broken sampling path whose latents depend on the injected SST but are
    otherwise per-seed consistent: passes the per-seed capture check and is
    only caught by the cross-condition comparison of --verify-latents."""
    model._sample_hook()
    latents = sst_dependent_latents(model, seeds)
    return _drive_sampler(model, times, latents)[:, list(var_idx)]


def mock_latents(model, seeds):
    """Latent stand-in for --verify-latents: one generator per sample seed,
    exactly the StackedRandomGenerator contract sample_block relies on."""
    nvar = len(model.VARIABLES)
    return np.stack([_noise(s, nvar) for s in seeds])


def fixed_seed_latents(model, seeds):
    """Broken per-seed reference for --verify-latents: ignores the seeds and
    always draws seed 0's noise, so the per-seed capture comparison must
    refuse it.  (Repeating *the given* first seed degenerates to a correct
    single-seed call, which is exactly why the check regenerates per seed.)"""
    nvar = len(model.VARIABLES)
    return np.stack([_noise(0, nvar)] * len(seeds))


def sst_dependent_latents(model, seeds):
    """Broken latents: a term read from the injected SST window, so the same
    k would differ across conditions."""
    return mock_latents(model, seeds) + 1e-3 * float(
        model.sst["tosbcs"].values.astype("float64").mean())


def bad_sample_block(model, times, seeds, var_idx):
    """Broken sampling path: wrong seed derivation -> fails the equivalence
    check / gives different noise per path."""
    return mock_sample_block(model, times, [int(s) + 1000 for s in seeds], var_idx)


def f32_sample_block(model, times, seeds, var_idx):
    """Same numbers as the mock sample path but cast to float32: the
    equivalence check must refuse it on dtype even when the values agree."""
    return mock_sample_block(model, times, seeds, var_idx).astype("float32")


def overflow_sample_block(model, times, seeds, var_idx):
    """Finite float64 output with one value beyond float32's range: passes
    the raw finiteness check, must be caught after the float32 cast."""
    x = mock_sample_block(model, times, seeds, var_idx)
    x[0, 0, 0] = 1e300
    return x


def bad_shape_sample_block(model, times, seeds, var_idx, nan=False):
    x = mock_sample_block(model, times, seeds, var_idx)
    x = x[:, :, :100]                       # wrong shape
    if nan:
        x = np.full((len(times), len(var_idx), 100), np.nan, dtype="float64")
    return x


class CpuDeviceStandIn:
    """device_buffer stand-in for machines without torch: rw.regrid_dsst_hpx
    only reads .device, and only when torch is importable."""

    device = "cpu"


class MockModel:
    """Interface twin of CBottle3D for the v2 runner: sst['tosbcs'] DA,
    sst_regridder (nearest 1-deg cell), get_cbottle_input (returns a Batch
    with a small encoded condition), and a wrapper-style __call__ (one batch
    rng stream seeded with model.seed)."""

    VARIABLES = np.array(["t850", "tpf", "t2m", "sst", "msl", "z500"])

    def __init__(self, time_values, tosbcs, da_cls=TosbcsDA):
        self.sst = FakeSST(da_cls(tosbcs, time_values))
        self.core_model = MockCoreModel(self)
        self.seed = None
        self.batch_size = None
        self.dataset_modality = None
        self.sampler_steps = None
        self.sigma_max = None
        try:                       # CPU stand-in for the wrapper's registered
            import torch           # device_buffer, so regrid_dsst_hpx's torch
            self.device_buffer = torch.empty(0)   # branch runs where torch exists
        except ImportError:
            self.device_buffer = CpuDeviceStandIn()
        self.n_calls = 0          # wrapper __call__ count
        self.n_samples = 0        # sample-path invocations

    def _sample_hook(self):
        self.n_samples += 1

    def sst_regridder(self, field):
        arr = np.asarray(field, dtype="float64")
        one_2d = arr.reshape(-1, 180, 360)
        out = one_2d[:, ILAT, ILON]                    # nearest-cell sampling
        return out[0] if arr.shape[0] == 1 and arr.ndim == 3 else out

    def get_cbottle_input(self, times, dataset_modality=None):
        t64 = np.array(times, dtype="datetime64[ns]")
        sst = self.sst["tosbcs"].interp(time=t64, method="linear").values \
            .astype("float64")
        lat = -89.5 + np.arange(180)
        trop = np.abs(lat) <= 30
        cond = np.stack([sst.mean(axis=(1, 2)),
                         sst[:, trop, :].mean(axis=(1, 2)),
                         sst[:, POINTS[0], POINTS[1]].mean(axis=1)], axis=1)
        return Batch(cond.astype("float32"))

    def __call__(self, times, variables):
        """Stock-wrapper stand-in, faithful to StackedRandomGenerator(device,
        seeds=[seed] * batch_size): every sample of the batch draws from its
        own fresh generator seeded with model.seed, so with one seed all rows
        share one noise field (the reason per-sample seeds exist).  Returns
        raw float64 like the real wrapper (the sampler integrates in
        float64)."""
        self.n_calls += 1
        nvar_tot = len(self.VARIABLES)
        noise = np.stack([_noise(self.seed, nvar_tot) for _ in times])
        out = _mock_fields(self, times, noise)
        idx = [list(map(str, self.VARIABLES)).index(v) for v in variables]
        return Values(out[:, idx])


class FlakyModel(MockModel):
    """Raises once, on the fail_at-th sample-path invocation, then recovers."""

    def __init__(self, *a, fail_at=None, **kw):
        super().__init__(*a, **kw)
        self.fail_at = fail_at
        self._fired = False

    def _sample_hook(self):
        if not self._fired and self.n_samples + 1 == self.fail_at:
            self._fired = True
            raise RuntimeError("simulated crash mid-run")
        self.n_samples += 1


# ------------------------------------------------------------------ test fixture
def build_fixture(root):
    """One warm+cold patch (manifest + files + layout csv) + mask + geometry
    + hpx mask + a v2 config JSON; returns (cfg_dict, config_path)."""
    lat, lon = pl.canonical_grid()
    mask = np.ones((180, 360))
    mask[np.ix_((lat >= 30) & (lat <= 45), (lon >= 280) & (lon <= 320))] = 0.0
    mask_path = Path(root) / "mask.nc"
    with netcdf_file(str(mask_path), "w") as f:
        f.createDimension("lat", lat.size)
        f.createDimension("lon", lon.size)
        for name, arr in (("lat", lat), ("lon", lon)):
            v = f.createVariable(name, "d", (name,))
            v[:] = arr
        v = f.createVariable("ocean_mask", "d", ("lat", "lon"))
        v[:] = mask

    pdir = Path(root) / "patches"
    pdir.mkdir()
    files = []
    for amp in (2.0, -2.0):
        field = pl.patch_field(pl.Patch("tp1", -0.5, 100.5, 20.0, 80.0, amp),
                               lat, lon, mask)
        fn = f"dsst_tp1_A{amp:+g}K.nc"
        pl.write_patch_nc(str(pdir / fn), field, lat, lon)
        files.append({"filename": fn, "sha256": rc.sha256_file(str(pdir / fn)),
                      "patch_id": "tp1", "lat_c": -0.5, "lon_c": 100.5,
                      "dlat_full": 20.0, "dlon_full": 80.0, "amp": amp,
                      "ocean_mean_dsst_K": pl.patch_stats(field, lat, mask)[0]})
    with open(pdir / "manifest.json", "w") as f:
        json.dump({"tool": "test", "mask": {"sha256": rc.sha256_file(str(mask_path)),
                                            "n_ocean_cells": int((mask == 1.0).sum())},
                   "files": files}, f, indent=2)
    layout = Path(root) / "layout.csv"
    layout.write_text("id,basin,lat_c,lon_c,dlat_full,dlon_full\n"
                      "tp1,TP,-0.5,100.5,20,80\n")
    geom = Path(root) / "hpx_geometry.npz"
    np.savez(geom, lat=HPX_LAT, lon=HPX_LON, nside=np.int64(64),
             pixel_order=np.array(["NEST"]))
    hpxmask = Path(root) / "hpx_ocean_mask.npz"
    np.savez(hpxmask, ocean=(mask[ILAT, ILON] == 1.0))

    cfg = {
        "run_name": "mocktest", "out_root": str(Path(root) / "out"),
        "modality": "ERA5",
        "base_state": {"kind": "climatology", "clim_years": [2000, 2001]},
        "months": [4, 7], "n_blocks": 2, "block_size": 4, "seed_base": 1234,
        "time_seed": 77,
        "variables": ["t850", "tpf"],
        "inputs": {"ocean_mask_nc": str(mask_path), "layout_csv": str(layout),
                   "geometry": str(geom), "hpx_ocean_mask": str(hpxmask)},
        "conditions": {"patch_manifest": str(pdir / "manifest.json"),
                       "patch_ids": ["tp1"], "extra_manifest": None,
                       "extra_ids": None},
        "sampler": {"sampler_steps": 18, "sigma_max": 200.0}}
    cfg_path = Path(root) / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg, str(cfg_path)


def fresh_model(tv=None, tos=None, **kw):
    tv = midmonth_axis() if tv is None else tv
    tos = make_tosbcs(tv) if tos is None else tos
    return MockModel(tv, tos, **kw)


def fake_facts():
    """Deterministic stand-in for collect_identity_facts (no earth2studio)."""
    return {"checkpoints": [{"name": "c1", "bytes": 1, "sha256": "1" * 64}],
            "amip_midmonth_sst_sha256": "2" * 64,
            "versions": {"python": "3.14", "torch": None, "earth2studio": None,
                         "cbottle": None, "numpy": np.__version__, "xarray": None},
            "input_sha256": {k: "3" * 64 for k in rc.INPUT_KEYS},
            "code_sha256": {"runner_core.py": "4" * 64, "run_worker.py": "5" * 64},
            "base_window_sha256": "6" * 64}


def fake_payload(cfg, cfg_sha):
    return rc.identity_payload(cfg, fake_facts())


# ------------------------------------------------------------------------ tests
def test_e2e(root):
    cfg, cfg_path = build_fixture(root)
    cfg = rc.load_config(cfg_path)
    cfg_sha = rc.sha256_file(cfg_path)
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    check("11 model attrs set (batch 4, ERA5, steps, sigma)",
          model.batch_size == 4
          and getattr(model.dataset_modality, "name", model.dataset_modality)
          == "ERA5"
          and model.sampler_steps == 18 and model.sigma_max == 200.0,
          f"batch={model.batch_size} modality={model.dataset_modality!r}")
    check("11 variable indices resolve against the model lexicon",
          rw.variable_indices(model, ["tpf", "t850"]) == [1, 0])
    e = raises(rw.variable_indices, model, ["nope"])
    check("11 unknown variable -> start-up error", isinstance(e, ValueError), repr(e))
    payload = fake_payload(cfg, cfg_sha)
    identity_sha = rc.payload_sha256(payload)
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256=identity_sha)
    cond_ids = [c["cond_id"] for c in state["conds"]]
    check("11 condition order base, tp1_w, tp1_c (+basin from layout csv)",
          cond_ids == ["base", "tp1_w", "tp1_c"]
          and state["conds"][1]["basin"] == "TP"
          and state["conds"][1]["pair_id"] == "tp1_a2", str(cond_ids))
    ym = [(int(t.astype("datetime64[M]").astype("int64")) // 12 + 1970,
           int(t.astype("datetime64[M]").astype("int64")) % 12 + 1)
          for t in state["window_times"]]
    check("11 base window (14, 180, 360) float32 on the 2001 carrier slots",
          state["base"].shape == (14, 180, 360) and state["base"].dtype == np.float32
          and ym == [(2000, 12)] + [(2001, m) for m in range(1, 13)] + [(2002, 1)])
    check("11 dsst shapes, base all zero",
          state["dsst"]["tp1_w"].shape == (180, 360)
          and float(state["dsst"]["base"].max()) == 0.0)
    units = rc.build_units(cfg, cond_ids)
    check("11 3 conditions x 2 months x 2 blocks = 12 units", len(units) == 12)
    out_root = cfg["out_root"]
    rw.run_units(model, cfg, units, out_root, 0, state,
                 sample_fn=mock_sample_block, latents_fn=mock_latents)
    files = sorted(Path(out_root).glob("units/*/m*/b*.npz"))
    check("11 all 12 unit files written", len(files) == 12)
    all_ok, all_reasons = [], []
    for u in units:
        ok, reason = rc.validate_unit(rc.unit_path(out_root, u["cond_id"],
                                                   u["month"], u["block"]), {
                "cond_id": u["cond_id"], "month": u["month"], "block": u["block"],
                "seeds": u["seeds"], "times": u["times"],
                "sample_index": u["sample_index"], "hour_bin": u["hour_bin"],
                "identity_sha256": identity_sha,
                "dsst_sha256": state["dsst_sha256"][u["cond_id"]],
                "base_window_sha256": state["base_window_sha256"],
                "variables": cfg["variables"], "block_size": 4,
                "config_history_sha256": {cfg_sha}})
        all_ok.append(ok)
        all_reasons.append(reason)
    check("11 validate_unit passes for all 12", all(all_ok),
          "; ".join(r for r in all_reasons if r != "ok")[:120])
    by_mb = {}
    for u in units:
        d = rc.read_unit(rc.unit_path(out_root, u["cond_id"], u["month"], u["block"]))
        by_mb.setdefault((u["month"], u["block"]), []).append(d)
    ok = all(len(v) == 3 for v in by_mb.values()) and all(
        np.array_equal(v[0]["seeds"], v[1]["seeds"])
        and np.array_equal(v[0]["seeds"], v[2]["seeds"])
        and np.array_equal(v[0]["times"], v[1]["times"])
        and np.array_equal(v[0]["sample_index"], v[1]["sample_index"])
        and np.array_equal(v[0]["hour_bin"], v[2]["hour_bin"])
        for v in by_mb.values())
    check("11 same (month, block): identical seeds, times, sample_index, "
          "hour_bin across conditions", ok)
    d0 = rc.read_unit(rc.unit_path(out_root, "base", 4, 0))
    check("11 unit carries identity + hour_bin + seeds (4,)",
          str(d0["identity_sha256"]) == identity_sha
          and d0["hour_bin"].tolist() == [0, 1, 2, 3]
          and d0["seeds"].shape == (4,)
          and d0["seeds"].tolist() == rc.unit_seeds(1234, 4, 0).tolist())
    prog = Path(out_root) / "logs" / "progress_w0.jsonl"
    lines = [json.loads(s) for s in prog.read_text().splitlines() if s.strip()]
    done = [l for l in lines if l.get("event") is None]
    caps = [l for l in lines if l.get("event") == "latent_capture"]
    check("11 progress jsonl has 12 done lines with wall_s + utc",
          len(done) == 12 and all("wall_s" in l and "utc" in l for l in done))
    # R7b #7: the first sampled unit left its captured-latent record
    check("11 progress jsonl has exactly one latent_capture event with full "
          "hashes (dtype, shape, per-sample sha256)",
          len(caps) == 1 and caps[0]["cond_id"] == "base"
          and caps[0]["latent_shape"] == [4, len(model.VARIABLES), N_HPX]
          and len(caps[0]["latent_per_sample_sha256"]) == 4
          and all(len(h) == 64 for h in caps[0]["latent_per_sample_sha256"])
          and len(caps[0]["latent_sha256"]) == 64
          and caps[0]["seeds"] == rc.unit_seeds(1234, 4, 0).tolist(),
          str(caps[0])[:110])
    return cfg, cfg_path, cfg_sha, state, units, out_root, identity_sha


def test_injection_caught(root, cfg):
    # (a) .values returns a copy -> injection writes vanish
    out_a = str(Path(root) / "out_copy")
    model_a = fresh_model(da_cls=CopyTosbcsDA)
    rw.set_model_attrs(model_a, cfg)
    state_a = rw.make_state(model_a, cfg, rc.sha256_file(
        str(Path(root) / "cfg.json")), identity_sha256="a" * 64)
    e = raises(rw.run_units, model_a, cfg, rc.build_units(
        cfg, [c["cond_id"] for c in state_a["conds"]]), out_a, 0, state_a,
        sample_fn=mock_sample_block, latents_fn=mock_latents)
    n_files = len(list(Path(out_a).glob("units/*/m*/b*.npz")))
    check("12a copy-.values model -> nonzero exit (RuntimeError), no units",
          isinstance(e, RuntimeError) and "check 1" in str(e) and n_files == 0,
          f"files={n_files} err={str(e)[:70]}")
    # (b) deliberately wrong window indices
    out_b = str(Path(root) / "out_badidx")
    model_b = fresh_model()
    rw.set_model_attrs(model_b, cfg)
    state_b = rw.make_state(model_b, cfg, rc.sha256_file(
        str(Path(root) / "cfg.json")), identity_sha256="a" * 64)
    state_b["window_idx"] = state_b["window_idx"] - 1
    e = raises(rw.run_units, model_b, cfg, rc.build_units(
        cfg, [c["cond_id"] for c in state_b["conds"]]), out_b, 0, state_b,
        sample_fn=mock_sample_block, latents_fn=mock_latents)
    n_files = len(list(Path(out_b).glob("units/*/m*/b*.npz")))
    check("12b shifted window_idx -> nonzero exit (RuntimeError), no units",
          isinstance(e, RuntimeError) and "check 1" in str(e) and n_files == 0,
          f"files={n_files} err={str(e)[:70]}")


def test_resume(root, cfg, units):
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    dir_a = str(Path(root) / "out_resume")
    model = FlakyModel(midmonth_axis(), make_tosbcs(midmonth_axis()), fail_at=9)
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    e = raises(rw.run_units, model, cfg, units, dir_a, 0, state,
               sample_fn=mock_sample_block, latents_fn=mock_latents)
    n_after_crash = len(list(Path(dir_a).glob("units/*/m*/b*.npz")))
    check("13 crash at sample call 9 -> exception, 8 units on disk",
          e is not None and n_after_crash == 8, f"units={n_after_crash}")
    rw.run_units(model, cfg, units, dir_a, 0, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    check("13 resume: only 4 more sample calls (12 total for 12 units)",
          model.n_samples == 12, f"n_samples={model.n_samples}")
    dir_b = str(Path(root) / "out_ref")
    model2 = fresh_model()
    rw.set_model_attrs(model2, cfg)
    state2 = rw.make_state(model2, cfg, cfg_sha, identity_sha256="a" * 64)
    rw.run_units(model2, cfg, units, dir_b, 0, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    worst = None
    for u in units:
        a = rc.read_unit(rc.unit_path(dir_a, u["cond_id"], u["month"], u["block"]))
        b = rc.read_unit(rc.unit_path(dir_b, u["cond_id"], u["month"], u["block"]))
        for k in rc.UNIT_KEYS:
            if k == "wall_s":
                continue
            if not np.array_equal(a[k], b[k]):
                worst = f"{u['cond_id']}/m{u['month']:02d}/b{u['block']:03d}:{k}"
    check("13 resumed units bitwise identical to a clean run "
          "(all keys except wall_s)", worst is None, str(worst))


def test_pairing(state, units, out_root):
    wtimes, base = state["window_times"], state["base"]
    px = np.arange(0, N_HPX, 64)
    worst = 0.0
    for cond in ("tp1_w", "tp1_c"):
        dsst = state["dsst"][cond]
        dsst_win = np.broadcast_to(dsst, base.shape)
        for u in units:
            if u["cond_id"] != "base":
                continue
            ub = dict(u, cond_id=cond)
            xb = rc.read_unit(rc.unit_path(out_root, "base",
                                           u["month"], u["block"]))["fields"]
            xc = rc.read_unit(rc.unit_path(out_root, cond,
                                           u["month"], u["block"]))["fields"]
            inj_t = rc.interp_linear(wtimes, dsst_win, list(u["times"]))
            injexp = inj_t[:, POINTS[0], POINTS[1]].mean(axis=1)   # (k,)
            for vi, v in enumerate(["t850", "tpf"]):
                for k in range(xb.shape[0]):
                    diff = xc[k, vi, :].astype("float64") - xb[k, vi, :].astype("float64")
                    want = PATTERN * (G[v] * injexp[k])
                    worst = max(worst, float(np.abs(diff[px] - want[px]).max()))
    check("14 paired diff == G x injected SST mean (<= 1e-5)",
          worst <= 1e-5, f"max dev {worst:.2e}")

    # mismatched pairing (different block) must inflate the std of the diffs
    def collect(pairs):
        vals = []
        for (cb, cc) in pairs:
            xb = rc.read_unit(rc.unit_path(out_root, "base", *cb))["fields"]
            xc = rc.read_unit(rc.unit_path(out_root, "tp1_w", *cc))["fields"]
            d = (xc.astype("float64") - xb.astype("float64"))[:, :, px]
            vals.append(d.reshape(-1))
        v = np.concatenate(vals)
        return float(v.std(ddof=1))

    months, blocks = [4, 7], [0, 1]
    matched = collect([((m, b), (m, b)) for m in months for b in blocks])
    mismatched = collect([((m, b), (m, 1 - b)) for m in months for b in blocks])
    check("14 shuffled pairing: diff std >> matched std (> 5x)",
          mismatched > 5 * matched,
          f"matched {matched:.4f} vs mismatched {mismatched:.4f}")


def test_condition_audit(cfg, state, units, out_root):
    path = Path(out_root) / "condition_audit.jsonl"
    lines = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    check("15 one line per condition (per worker): 3 lines after 12 units",
          len(lines) == 3 and [l["cond_id"] for l in lines]
          == ["base", "tp1_w", "tp1_c"], str([l["cond_id"] for l in lines]))
    fields = ["cond_id", "identity_sha256", "audit_times", "dsst_sha256",
              "integral_1deg_K_km2", "integral_hpx_K_km2",
              "max_abs_hpx_K", "argmax_lat", "argmax_lon", "n_pix_changed",
              "encoded_condition_max_abs_diff", "encoded_condition_n_changed",
              "utc", "worker"]
    check("15 all INTERFACE §6 fields present (+ worker, identity, audit_times)",
          all(set(fields) <= set(l) for l in lines)
          and all(l["worker"] == 0 for l in lines))
    # R7 #6: fixed audit_times = earliest month, block 0 (months are [4, 7])
    month0 = min(cfg["months"])
    want_times = rc.time_table(cfg["time_seed"], [month0], 1)[month0][0]
    check("15 audit_times = earliest month (04), block 0, from the time table",
          all(l["audit_times"] == want_times for l in lines), str(lines[0]["audit_times"]))
    check("15 every line carries the run identity",
          all(l["identity_sha256"] == state["identity_sha256"] for l in lines))
    base_line = lines[0]
    check("15 base: all differences 0",
          base_line["integral_1deg_K_km2"] == 0.0
          and base_line["integral_hpx_K_km2"] == 0.0
          and base_line["max_abs_hpx_K"] == 0.0
          and base_line["n_pix_changed"] == 0
          and base_line["encoded_condition_max_abs_diff"] == 0.0
          and base_line["encoded_condition_n_changed"] == 0)
    lat1, lon1 = pl.canonical_grid()
    for line, cond in zip(lines[1:], ("tp1_w", "tp1_c")):
        dsst = state["dsst"][cond]
        hpx = dsst[ILAT, ILON]
        i = int(np.argmax(np.abs(hpx)))
        ok = (abs(line["integral_1deg_K_km2"]
                  - rc.integral_1deg_K_km2(dsst, lat1, lon1)) <= 1e-6 * abs(line["integral_1deg_K_km2"])
              and abs(line["integral_hpx_K_km2"]
                      - hpx.sum() * rc.HPX_CELL_AREA_KM2) <= 1e-9 * abs(line["integral_hpx_K_km2"])
              and abs(line["max_abs_hpx_K"] - abs(hpx).max()) <= 1e-12
              and line["n_pix_changed"] == int((np.abs(hpx) > 1e-9).sum())
              and abs(line["argmax_lat"] - HPX_LAT[i]) < 1e-12
              and abs(line["argmax_lon"] - HPX_LON[i]) < 1e-12)
        check(f"15 {cond}: hpx quantities match the mock regridder exactly", ok)
        check(f"15 {cond}: 1-deg integral sign matches amp, encoded condition changed",
              np.sign(line["integral_1deg_K_km2"]) == np.sign(state["dsst"][cond].sum())
              and line["encoded_condition_max_abs_diff"] > 0.0
              and line["encoded_condition_n_changed"] > 0)


def test_sampling_path(root, cfg):
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    var_idx = state["var_idx"]
    rw.write_window(model, state, state["base"])
    # decision logic: equal -> pass, one-ULP difference -> refuse
    a = np.linspace(0.0, 1.0, 24, dtype="float32").reshape(1, 2, 12)
    check("16 check_bitwise_equal: equal arrays pass",
          rw.check_bitwise_equal(a, a.copy(), "t") == (True, "ok"))
    b = a.copy()
    b[0, 1, 5] = np.nextafter(b[0, 1, 5], np.float32(2.0))
    ok, reason = rw.check_bitwise_equal(a, b, "t")
    check("16 check_bitwise_equal: one-ULP difference refused",
          not ok and "t:" in reason, reason)
    ok, reason = rw.check_bitwise_equal(a.astype("float64"), a, "t")
    check("16 check_bitwise_equal: dtype mismatch refused (values equal)",
          not ok and "dtypes" in reason, reason)
    # wrapper vs mock sample path, batch 1 AND batch 4 -> bitwise identical
    # (both raw float64, like the server)
    model.core_model.sigma_max = "sig-before"
    model.core_model.num_steps = "steps-before"
    before = (model.batch_size, model.seed, model.core_model.sigma_max,
              model.core_model.num_steps)
    rw.wrapper_equivalence_check(model, cfg, var_idx, mock_sample_block)
    check("16 wrapper (batch 1 seed s / batch 4 four equal seeds) == mock "
          "sample path bitwise in raw float64", True)
    check("16 all touched model attributes restored after the checks",
          (model.batch_size, model.seed, model.core_model.sigma_max,
           model.core_model.num_steps) == before,
          f"{(model.batch_size, model.seed, model.core_model.sigma_max, model.core_model.num_steps)}")
    model2 = fresh_model()
    rw.set_model_attrs(model2, cfg)
    state2 = rw.make_state(model2, cfg, cfg_sha, identity_sha256="a" * 64)
    rw.write_window(model2, state2, state2["base"])
    e = raises(rw.wrapper_equivalence_check, model2, cfg, state2["var_idx"],
               f32_sample_block)
    check("16 float32 sample path vs float64 wrapper -> raises on dtype",
          isinstance(e, RuntimeError) and "dtypes" in str(e), str(e)[:90])
    e = raises(rw.wrapper_equivalence_check, model2, cfg, state2["var_idx"],
               bad_sample_block)
    check("16 broken sample path -> equivalence check raises",
          isinstance(e, RuntimeError) and "equivalence" in str(e), str(e)[:90])
    e = raises(rw.wrapper_equivalence_check, model2, cfg, state2["var_idx"],
               one_stream_sample_block)
    check("16 R7#7 one-stream batch-4 sampling -> batch-4 leg raises",
          isinstance(e, RuntimeError) and "batch 4" in str(e), str(e)[:90])
    rw.wrapper_equivalence_check(model2, cfg, state2["var_idx"],
                                 repeat_first_seed_sample_block)
    check("16 R7b#7 repeat-first-seed sampling passes the start-up checks "
          "(equal seeds see nothing; the captured-latent checks reject it — "
          "see 22b)", model2.batch_size == cfg["block_size"])
    # output checks: wrong shape / NaN / float32 overflow -> nonzero exit
    # naming the unit
    for tag, fn in (("shape", bad_shape_sample_block),
                    ("nan", lambda m, t, s, v: bad_shape_sample_block(m, t, s, v, nan=True)),
                    ("overflow", overflow_sample_block)):
        out = str(Path(root) / f"out_{tag}")
        model_x = fresh_model()
        rw.set_model_attrs(model_x, cfg)
        state_x = rw.make_state(model_x, cfg, cfg_sha, identity_sha256="a" * 64)
        units = rc.build_units(cfg, ["base"])
        e = raises(rw.run_units, model_x, cfg, units, out, 0, state_x,
                   sample_fn=fn, latents_fn=mock_latents)
        check(f"16 {tag} output -> run_units aborts naming the unit",
              isinstance(e, RuntimeError) and "base m04 b000" in str(e), str(e)[:90])


def test_identity_gate(root, cfg):
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    idir = str(Path(root) / "ident_run")
    os.makedirs(idir)
    payload = fake_payload(cfg, cfg_sha)
    rc.write_identity(idir, payload)
    check("17 worker identity gate: matching payload -> no problems",
          rw.identity_problems(idir, payload) == [])
    bad = json.loads(json.dumps(payload))
    bad["checkpoints"][0]["sha256"] = "9" * 64
    probs = rw.identity_problems(idir, bad)
    check("17 checkpoint hash change -> problem names 'checkpoints'",
          any("checkpoints" in p for p in probs), str(probs))
    bad = json.loads(json.dumps(payload))
    bad["base_window_sha256"] = "8" * 64
    probs = rw.identity_problems(idir, bad)
    check("17 base window change -> problem names 'base_window_sha256'",
          any("base_window_sha256" in p for p in probs), str(probs))
    probs = rw.identity_problems(str(Path(root) / "no_identity_dir"), payload)
    check("17 missing identity file -> problem", len(probs) == 1
          and "not found" in probs[0], str(probs))
    # units from a different identity are invalid (reuse the e2e output)
    out_root = cfg["out_root"]
    u = rc.build_units(cfg, ["base"])[0]
    d = rc.read_unit(rc.unit_path(out_root, "base", u["month"], u["block"]))
    ok, _ = rc.validate_unit(rc.unit_path(out_root, "base", u["month"], u["block"]),
                             {"cond_id": "base", "month": u["month"],
                              "block": u["block"], "seeds": u["seeds"],
                              "times": u["times"], "sample_index": u["sample_index"],
                              "hour_bin": u["hour_bin"], "identity_sha256": "e" * 64,
                              "dsst_sha256": "", "base_window_sha256": "b" * 64,
                              "variables": cfg["variables"], "block_size": 4})
    check("17 unit with a different identity -> invalid", not ok)


def test_launcher_logic(root, cfg, conds, identity_sha):
    # GPU idleness decision from fake nvidia-smi text
    idle_text = "0, 200, 0\n4, 300, 1\n5, 0, 0\n"
    busy_text = "0, 200, 0\n4, 200, 0\n5, 5120, 37\n"
    busy, missing = lw.smi_busy(idle_text, [4, 5])
    check("18 idle GPUs -> not busy, none missing", busy == [] and missing == [])
    busy, missing = lw.smi_busy(busy_text, [4, 5])
    check("18 busy GPU 5 named (mem 5120 > 1024, util 37 > 5)",
          busy == [(5, 5120, 37.0)] and missing == [], str(busy))
    busy, missing = lw.smi_busy("0, 10, 0\n", [7])
    check("18 selected GPU absent from nvidia-smi -> missing", missing == [7])
    busy, _ = lw.smi_busy("4, 100, 6\n", [4])
    check("18 util 6% > 5% limit -> busy", busy == [(4, 100, 6.0)])

    lroot = Path(root) / "launch"
    (lroot / "logs").mkdir(parents=True)
    own = os.getpid()
    (lroot / "logs" / "worker_0.pid").write_text(f"{own}\n")
    check("18 own pid counts as live worker",
          lw.live_workers(str(lroot)) == [("0", own)])
    p = subprocess.Popen(["/bin/sleep", "0.05"])
    p.wait()
    (lroot / "logs" / "worker_1.pid").write_text(f"{p.pid}\n")
    check("18 exited pid is not live",
          lw.live_workers(str(lroot)) == [("0", own)])
    # R7 #4: a live old worker on a slot beyond this launch's GPU count
    # (worker 3 alive while restarting with 2 GPUs) is still detected
    (lroot / "logs" / "worker_3.pid").write_text(f"{own}\n")
    live = lw.live_workers(str(lroot))
    check("18 live old worker_3 found despite a 2-GPU restart",
          ("3", own) in live, str(live))
    for k in ("0", "1", "3"):
        (lroot / "logs" / f"worker_{k}.pid").unlink()

    u = lroot / "units" / "base" / "m01"
    u.mkdir(parents=True)
    for name in ("b000.npz", "b000.npz.tmp.w0", "b001.npz.tmp.w3"):
        (u / name).write_bytes(b"x")
    removed = lw.cleanup_tmp_units(str(lroot))
    check("18 cleanup deletes *.tmp.w*, keeps complete units",
          sorted(os.path.basename(r) for r in removed)
          == ["b000.npz.tmp.w0", "b001.npz.tmp.w3"]
          and (u / "b000.npz").exists())

    # experiment identity: read-only gate + commit, re-accept, refuse naming
    # the field
    payload = fake_payload(cfg, "f" * 64)
    check("18 identity gate: absent file is fine (first launch)",
          lw.identity_launch_problems(str(lroot), payload) is None)
    lw.commit_identity(str(lroot), payload)
    check("18 identity written on first launch",
          (lroot / "experiment_identity.json").exists())
    check("18 same identity re-accepted",
          lw.identity_launch_problems(str(lroot), payload) is None)
    bad = json.loads(json.dumps(payload))
    bad["versions"]["earth2studio"] = "0.15.0"
    err = lw.identity_launch_problems(str(lroot), bad)
    check("18 changed version -> refused, field named",
          err is not None and "versions.earth2studio" in err, str(err))
    bad = json.loads(json.dumps(payload))
    bad["checkpoints"][0]["sha256"] = "9" * 64
    err = lw.identity_launch_problems(str(lroot), bad)
    check("18 changed checkpoint hash -> refused, 'checkpoints' named",
          err is not None and "checkpoints" in err, str(err))

    # run manifest: read-only gate + commit; fresh write, same, growth ok;
    # change/shrink/drop refused
    check("18 manifest gate: absent file is fine (first launch)",
          lw.manifest_launch_problems(str(lroot), cfg, "f" * 64, conds,
                                      identity_sha) is None)
    err = lw.commit_manifest(str(lroot), cfg, "f" * 64, conds, identity_sha,
                             "2026-09-19T00:00:00Z", "config_t0.json")
    man = json.loads((lroot / "run_manifest.json").read_text())
    check("18 manifest v2 written with config_history + units_expected",
          err is None and man["identity_sha256"] == identity_sha
          and len(man["config_history"]) == 1
          and man["config_history"][0]["config_snapshot"] == "config_t0.json"
          and man["units_expected"] == len(conds) * len(cfg["months"])
          * cfg["n_blocks"])
    err = lw.commit_manifest(str(lroot), cfg, "f2" * 32, conds, identity_sha,
                             "2026-09-19T01:00:00Z", "config_t1.json")
    man = json.loads((lroot / "run_manifest.json").read_text())
    check("18 re-launch appends config_history (n_blocks growth allowed)",
          err is None and len(man["config_history"]) == 2
          and [e["config_snapshot"] for e in man["config_history"]]
          == ["config_t0.json", "config_t1.json"])
    grown = dict(cfg, n_blocks=4)
    grown["conditions"] = cfg["conditions"]
    more = conds + [dict(conds[0], cond_id="zero", kind="zero", amp=0.0)]
    err = lw.commit_manifest(str(lroot), grown, "f3" * 32, more, identity_sha,
                             "2026-09-19T02:00:00Z", "config_t2.json")
    man = json.loads((lroot / "run_manifest.json").read_text())
    check("18 grow blocks + add condition ok",
          err is None and man["n_blocks"] == 4
          and [c["cond_id"] for c in man["conditions"]]
          == [c["cond_id"] for c in more], str(err))
    err = lw.commit_manifest(str(lroot), dict(cfg, n_blocks=1), "f4" * 32, more,
                             identity_sha, "t4", "config_t3.json")
    check("18 shrink blocks refused", err is not None and "n_blocks" in err, str(err))
    err = lw.commit_manifest(str(lroot), grown, "f5" * 32, conds, identity_sha,
                             "t5", "config_t4.json")
    check("18 drop condition refused", err is not None and "dropped" in err, str(err))
    changed = json.loads(json.dumps(more))
    for c in changed:
        if c["cond_id"] == "tp1_w":
            c["amp"] = 1.0
    err = lw.commit_manifest(str(lroot), grown, "f6" * 32, changed, identity_sha,
                             "t6", "config_t5.json")
    check("18 changed condition record refused",
          err is not None and "tp1_w" in err, str(err))

    # env log naming: one file per launch, never overwritten
    info = {"hostname": "x"}
    rw.write_env_json(str(lroot), 0, info, "20260919T030000Z")
    check("18 env log written as env_<launch_utc>_w<k>.json",
          (lroot / "logs" / "env_20260919T030000Z_w0.json").exists())
    e = raises(rw.write_env_json, str(lroot), 0, info, "20260919T030000Z")
    check("18 env log refuses overwrite", isinstance(e, ValueError))
    rw.write_env_json(str(lroot), 1, info, "20260919T030000Z")
    check("18 second worker, same launch -> separate file",
          (lroot / "logs" / "env_20260919T030000Z_w1.json").exists())

    # R7c #8: per-launch, never-overwritten worker stdout/stderr logs
    check("18 R7c#8 worker log path is logs/worker_<k>_<launch_utc>.log",
          lw.worker_log_path(str(lroot), 2, "S1")
          == os.path.join(str(lroot), "logs", "worker_2_S1.log"))
    check("18 R7c#8 fresh stamp names collide with nothing",
          lw.commit_name_problems(str(lroot), 2, "S1") == [])
    (lroot / "logs" / "worker_1_S1.log").write_text("old stdout\n")
    check("18 R7c#8 an existing worker log for the stamp refuses the launch "
          "before any write",
          lw.commit_name_problems(str(lroot), 2, "S1")
          == [f"refusing: worker log "
              f"{lw.worker_log_path(str(lroot), 1, 'S1')} already exists "
              "(one worker log per worker per launch)"])
    done_log = lroot / "logs" / "worker_0_S1.log"
    done_log.write_text("[w0] spawned\n[w0] all 12 units complete "
                        "(3 skipped, 9 run)\n")
    check("18 R7c#8 worker_log_completed needs the completion line",
          not lw.worker_log_completed(str(lroot / "logs" / "worker_1_S1.log"))
          and lw.worker_log_completed(str(done_log)))
    logs_map = lw.launch_worker_logs(str(lroot), [
        {"utc": "t", "config_snapshot": "config_S1.json", "config_sha256": "1"}])
    check("18 R7c#8 launch_worker_logs groups the per-launch logs by stamp",
          logs_map.get("S1") == [(0, str(done_log)),
                                 (1, str(lroot / "logs" / "worker_1_S1.log"))]
          and "S0" not in logs_map, str(logs_map))


def test_actual_base_state(root):
    """base_state actual: window values from the source year, times still in
    the 2001 carrier."""
    adir = Path(root) / "actual"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    cfg["base_state"] = {"kind": "actual", "sst_year": 2001}
    tv = midmonth_axis(1999, 2003)
    tos = make_tosbcs(tv)
    model = MockModel(tv, tos)
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, "0" * 64, identity_sha256="a" * 64)
    check("19 actual: window == source-year (2001) tosbcs values",
          np.array_equal(state["base"], tos[rc.window_indices(tv, 2001)]))
    ym = [(int(t.astype("datetime64[M]").astype("int64")) // 12 + 1970,
           int(t.astype("datetime64[M]").astype("int64")) % 12 + 1)
          for t in state["window_times"]]
    check("19 actual: window slots (interpolation times) stay on the 2001 carrier",
          ym == [(2000, 12)] + [(2001, m) for m in range(1, 13)] + [(2002, 1)])
    units = rc.build_units(cfg, ["base"])
    out = str(Path(root) / "actual_out")
    rw.run_units(model, cfg, units[:2], out, 0, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    check("19 actual: units run against the actual-year base window",
          len(list(Path(out).glob("units/*/m*/b*.npz"))) == 2)


def test_prepare_and_run(root):
    """main()'s post-load half (prepare_and_run: make_state -> identity ->
    gates -> equivalence -> run_units) end to end on the mock: every unit
    must carry the identity from experiment_identity.json (it was '' before
    the identity was written back into the state)."""
    adir = Path(root) / "prep"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    cfg_sha = rc.sha256_file(cfg_path)
    out_root = cfg["out_root"]
    os.makedirs(out_root, exist_ok=True)

    def fake_facts(cfg_, base_window_sha256):
        facts = fake_payload(cfg_, "")
        facts["base_window_sha256"] = base_window_sha256
        return facts

    conds = rc.load_conditions(cfg)
    cond_ids = [c["cond_id"] for c in conds]
    units = rc.build_units(cfg, cond_ids)

    # the launcher's files: identity (from the same deterministic payload)
    # and the run manifest (carries identity_sha256 + the condition ids)
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    state0 = rw.make_state(model, cfg, cfg_sha, conds=conds)
    payload = rc.identity_payload(cfg, fake_facts(cfg, state0["base_window_sha256"]))
    rc.write_identity(out_root, payload)
    identity_file_sha = rc.payload_sha256(payload)
    err = lw.commit_manifest(out_root, cfg, cfg_sha, conds, identity_file_sha,
                             "2026-09-19T00:00:00Z", "config_test.json")
    check("20 launcher files written for prepare_and_run (manifest ok)",
          err is None, str(err))

    got = rw.prepare_and_run(model, cfg, cfg_sha, units, out_root, 0,
                             "20260919T000000Z", facts_fn=fake_facts,
                             sample_fn=mock_sample_block,
                             latents_fn=mock_latents, conds=conds,
                             n_total=len(units))
    check("20 prepare_and_run returns the identity file's identity_sha256",
          got == identity_file_sha and len(got) == 64 and got != "")
    ids = [str(rc.read_unit(rc.unit_path(out_root, u["cond_id"], u["month"],
                                         u["block"]))["identity_sha256"])
           for u in units]
    check("20 every unit carries identity_sha256 == identity file value "
          "(non-empty)", ids == [identity_file_sha] * len(units))
    n_files = len(list(Path(out_root).glob("units/*/m*/b*.npz")))
    check("20 all 12 units written; gates ran (2 wrapper calls: batch 1 + 4, "
          "14 sample calls)", n_files == 12 and model.n_calls == 2
          and model.n_samples == 14,
          f"files={n_files} calls={model.n_calls} samples={model.n_samples}")
    envp = Path(out_root) / "logs" / "env_20260919T000000Z_w0.json"
    check("20 env log written by prepare_and_run, channel provenance recorded",
          envp.exists()
          and "channel_provenance" in json.loads(envp.read_text()))
    check("20 env log channel provenance: mock has no core_model -> error str",
          "error" in json.loads(envp.read_text())["channel_provenance"],
          str(json.loads(envp.read_text())["channel_provenance"])[:100])

    # re-run with a fresh launch stamp and a fresh model (a second worker
    # process would reload; the first call leaves the window injected):
    # units skip, identity still matches
    model_b = fresh_model()
    rw.set_model_attrs(model_b, cfg)
    got2 = rw.prepare_and_run(model_b, cfg, cfg_sha, units, out_root, 0,
                              "20260919T000002Z", facts_fn=fake_facts,
                              sample_fn=mock_sample_block,
                              latents_fn=mock_latents, conds=conds,
                              n_total=len(units))
    check("20 second prepare_and_run: same identity, all units skipped",
          got2 == identity_file_sha and model_b.n_samples == 2
          and model_b.n_calls == 2,
          f"samples={model_b.n_samples} calls={model_b.n_calls}")

    # missing experiment_identity.json -> gate raises before any unit is written
    out2 = str(Path(root) / "prep_noident")
    os.makedirs(out2)
    model2 = fresh_model()
    rw.set_model_attrs(model2, cfg)
    e = raises(rw.prepare_and_run, model2, cfg, cfg_sha, units, out2, 0,
               "20260919T000003Z", facts_fn=fake_facts,
               sample_fn=mock_sample_block, latents_fn=mock_latents)
    n2 = len(list(Path(out2).glob("units/*/m*/b*.npz")))
    check("20 missing identity file -> RuntimeError, no units written",
          isinstance(e, RuntimeError) and "not found" in str(e) and n2 == 0,
          f"files={n2} err={str(e)[:60]}")


# --------------------------------------------- 21 R7#3: config snapshot + freeze
def test_freeze_and_snapshot(root):
    adir = Path(root) / "freeze"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    out_root = cfg["out_root"]
    conds = rc.load_conditions(cfg)
    identity_sha = "a" * 64
    snap, snap_sha = lw.write_config_snapshot(out_root, cfg_path,
                                              "20260919T010000Z")
    check("21 config snapshot written under configs/, bytes identical, sha256",
          snap == os.path.join(out_root, "configs", "config_20260919T010000Z.json")
          and Path(snap).read_bytes() == Path(cfg_path).read_bytes()
          and snap_sha == rc.sha256_file(cfg_path))
    e = raises(lw.write_config_snapshot, out_root, cfg_path, "20260919T010000Z")
    check("21 config snapshot refuses to be overwritten (immutable)",
          isinstance(e, ValueError), repr(e))
    err = lw.commit_manifest(out_root, cfg, snap_sha, conds, identity_sha,
                             "2026-09-19T01:00:00Z", os.path.basename(snap))
    mp = Path(out_root) / "run_manifest.json"
    orig = mp.read_text()
    check("21 manifest history records the snapshot name + sha256",
          err is None
          and json.loads(orig)["config_history"][0]["config_snapshot"]
          == "config_20260919T010000Z.json"
          and json.loads(orig)["config_history"][0]["config_sha256"] == snap_sha)
    check("21 worker freeze gate: matching config passes",
          raises(rw.check_manifest_for_worker, out_root, cfg, conds,
                 identity_sha) is None)

    def with_manifest(mutate):
        man = json.loads(orig)
        mutate(man)
        mp.write_text(json.dumps(man, indent=2, sort_keys=True))

    # the R7 #3 counterexample: the manifest's dSST hash and amp edited
    with_manifest(lambda m: next(c for c in m["conditions"]
                                 if c["cond_id"] == "tp1_w").update(
                                     amp=1.0, dsst_sha256="9" * 64))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 tampered manifest amp + dsst_sha256 -> freeze gate names both",
          isinstance(e, ValueError) and "amp" in str(e)
          and "dsst_sha256" in str(e), str(e)[:140])
    for key, mutate in [("months", lambda m: m.update(months=[1, 2])),
                        ("n_blocks", lambda m: m.update(n_blocks=8)),
                        ("block_size", lambda m: m.update(block_size=2)),
                        ("variables", lambda m: m.update(variables=["t850"])),
                        ("run_name", lambda m: m.update(run_name="other")),
                        ("units_expected", lambda m: m.update(units_expected=99))]:
        mp.write_text(orig)
        with_manifest(mutate)
        e = raises(rw.check_manifest_for_worker, out_root, cfg, conds,
                   identity_sha)
        check(f"21 manifest {key} changed -> freeze gate names it and refuses",
              isinstance(e, ValueError) and key in str(e), str(e)[:100])
    mp.write_text(orig)
    with_manifest(lambda m: m.__setitem__(
        "conditions", [c for c in m["conditions"] if c["cond_id"] != "tp1_c"]))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 manifest condition dropped -> freeze gate refuses (R7b#3: the "
          "record-count mismatch is named first)",
          isinstance(e, ValueError) and "condition records" in str(e)
          and "2" in str(e) and "3" in str(e), str(e)[:100])
    mp.write_text(orig)
    with_manifest(lambda m: m["conditions"].append(
        dict(m["conditions"][0], cond_id="ghost")))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 manifest extra condition -> freeze gate refuses (count mismatch "
          "named)", isinstance(e, ValueError) and "condition records" in str(e),
          str(e)[:100])
    mp.write_text(orig)
    cfg8 = json.loads(json.dumps(cfg))
    cfg8["n_blocks"] = 8
    e = raises(rw.check_manifest_for_worker, out_root, cfg8, conds, identity_sha)
    check("21 worker config with n_blocks 8 vs the frozen 2 -> refuses",
          isinstance(e, ValueError) and "n_blocks" in str(e), str(e)[:100])

    # R7b #3: a conflicting duplicate base record INSERTED BEFORE the real one
    # used to pass (the dict comparison kept the last record); now duplicates
    # refuse on either side
    mp.write_text(orig)
    with_manifest(lambda m: m["conditions"].insert(
        0, dict(m["conditions"][0], amp=1.0)))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 R7b#3 conflicting duplicate base record -> freeze gate refuses "
          "as a duplicate",
          isinstance(e, ValueError) and "duplicate" in str(e)
          and "base" in str(e), str(e)[:110])
    mp.write_text(orig)
    with_manifest(lambda m: m["conditions"].append(dict(m["conditions"][0])))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 R7b#3 exact duplicate record -> refused too",
          isinstance(e, ValueError) and "duplicate" in str(e), str(e)[:110])
    # R7b #3: deleting a key whose original value is null is a change
    mp.write_text(orig)
    with_manifest(lambda m: m["conditions"][0].pop("amp"))     # base amp: None
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 R7b#3 deleted null-valued key 'amp' -> freeze gate names it",
          isinstance(e, ValueError) and "base" in str(e)
          and "amp" in str(e), str(e)[:110])
    # R7b #3: extra condition records make the counts differ
    mp.write_text(orig)
    with_manifest(lambda m: m["conditions"].append(
        dict(m["conditions"][1], cond_id="ghost2")))
    e = raises(rw.check_manifest_for_worker, out_root, cfg, conds, identity_sha)
    check("21 R7b#3 record-count mismatch named before set comparison",
          isinstance(e, ValueError) and "condition records" in str(e),
          str(e)[:110])
    mp.write_text(orig)

    # R7b #3: the worker's snapshot must be registered in config_history
    # (name AND sha256)
    check("21 R7b#3 registered snapshot + matching sha -> accepted",
          raises(rw.check_config_registered, out_root, snap, snap_sha) is None)
    e = raises(rw.check_config_registered, out_root, cfg_path, snap_sha)
    check("21 R7b#3 unregistered config file -> refused",
          isinstance(e, ValueError) and "not registered" in str(e), str(e)[:110])
    e = raises(rw.check_config_registered, out_root, snap, "9" * 64)
    check("21 R7b#3 snapshot with a modified hash -> refused",
          isinstance(e, ValueError) and "modified" in str(e), str(e)[:110])


# ---------------------------------------------------- 22 R7#7/R7b#7: --verify-latents
def test_verify_latents(root):
    adir = Path(root) / "vl"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, "0" * 64, identity_sha256="a" * 64)
    buf = io.StringIO()
    npz_path = Path(adir) / "verify.npz"
    summaries = rw.verify_latents(model, cfg, state, mock_sample_block,
                                  mock_latents, stream=buf,
                                  save_npz=str(npz_path))
    out = buf.getvalue()
    check("22 verify-latents ok run: 3 conditions x 4 summaries + per-variable "
          "means printed",
          set(summaries) == {"base", "tp1_w", "tp1_c"}
          and all(len(v) == 4 for v in summaries.values())
          and "global means per variable" in out and "t850=" in out
          and "tpf=" in out, out.splitlines()[-1][:80])
    check("22 printed latent summaries carry first8/mean/std/sha256",
          all(("sha256=" in line and "mean=" in line and "std=" in line)
              for line in out.splitlines() if "first8" in line))
    check("22 printed capture line names dtype/shape/full batch sha256",
          "captured latent: dtype" in out and "batch sha256" in out)
    check("22 no sic in variables -> no sic range block",
          "sic range" not in out)
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        arr_ok = all(z[f"out_{c}"].shape == (4, len(cfg["variables"]), N_HPX)
                     for c in ("base", "tp1_w", "tp1_c"))
        lat_ok = all(len(str(h)) == 64 for c in ("base", "tp1_w", "tp1_c")
                     for h in z[f"latent_sha256_{c}"])
        check("22 --save-npz: 12 output samples + full latent hashes + seeds",
              {"out_base", "out_tp1_w", "out_tp1_c", "latent_sha256_base",
               "latent_sha256_tp1_w", "latent_sha256_tp1_c", "seeds",
               "cond_ids", "variables", "audit_times_iso"} <= keys
              and arr_ok and lat_ok
              and z["seeds"].tolist() == rc.unit_seeds(cfg["seed_base"],
                                                       min(cfg["months"]), 0).tolist(),
              str(sorted(keys)))
        out_base = np.array(z["out_base"])
    # the saved outputs are the sampled ones (noise visible, not zeros)
    check("22 --save-npz outputs carry the latent noise (std > 0)",
          float(out_base.std()) > 0.0)
    e = raises(rw.verify_latents, model, cfg, state, mock_sample_block,
               mock_latents, save_npz=str(npz_path))
    check("22 --save-npz refuses to overwrite an existing file",
          isinstance(e, ValueError) and "refusing" in str(e), str(e)[:90])

    # R7b #7: the wrong SAMPLING FUNCTION (latents that repeat the first
    # seed) must be refused — the check judges what the sampler received,
    # not what a bypassing latents_fn would produce.
    e = raises(rw.verify_latents, model, cfg, state,
               repeat_first_seed_sample_block, mock_latents)
    check("22 R7b#7 repeat-first-seed SAMPLING -> verify-latents refuses "
          "(captured latent not per-seed bitwise)",
          isinstance(e, RuntimeError)
          and "not bitwise the per-seed generation" in str(e), str(e)[:110])
    # R7 #7 (legacy counterexamples, still refused through the capture)
    e = raises(rw.verify_latents, model, cfg, state, mock_sample_block,
               fixed_seed_latents)
    check("22 seed-ignoring latents_fn (per-seed reference wrong) -> "
          "verify-latents refuses",
          isinstance(e, RuntimeError)
          and "not bitwise the per-seed generation" in str(e), str(e)[:110])
    e = raises(rw.verify_latents, model, cfg, state, mock_sample_block,
               sst_dependent_latents)
    check("22 SST-dependent latents_fn -> verify-latents refuses",
          isinstance(e, RuntimeError)
          and ("per-seed" in str(e) or "must not depend" in str(e)),
          str(e)[:110])
    # a sampling function whose latents are per-seed consistent but read the
    # injected SST: only the cross-condition comparison can catch it
    e = raises(rw.verify_latents, model, cfg, state,
               sst_dependent_sample_block, sst_dependent_latents)
    check("22 SST-dependent SAMPLING consistent with its latents_fn -> caught "
          "by condition-independence",
          isinstance(e, RuntimeError) and "must not depend" in str(e),
          str(e)[:110])

    # variables including sic (the main-config case): per-variable global
    # means and the sic min/max block are printed
    class SicModel(MockModel):
        VARIABLES = np.array(["t850", "tpf", "sic"])

    cfg_s = json.loads(json.dumps(cfg))
    cfg_s["variables"] = ["t850", "tpf", "sic"]
    model_s = SicModel(midmonth_axis(), make_tosbcs(midmonth_axis()))
    rw.set_model_attrs(model_s, cfg_s)
    state_s = rw.make_state(model_s, cfg_s, "0" * 64, identity_sha256="a" * 64)
    buf_s = io.StringIO()
    rw.verify_latents(model_s, cfg_s, state_s, mock_sample_block, mock_latents,
                      stream=buf_s)
    out_s = buf_s.getvalue()
    check("22 variables incl. sic -> per-variable means + sic min/max printed",
          "t850=" in out_s and "tpf=" in out_s and "sic=" in out_s
          and "sic range (min / max over all 12 samples):" in out_s
          and "min=" in out_s and "max=" in out_s,
          [l for l in out_s.splitlines() if "sic" in l][-1][:90])


# ---------------------------------------------- 22b R7b#7: first-unit capture
def test_first_unit_latent_capture(root, cfg):
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    d = str(Path(root) / "capfirst")
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    units = rc.build_units(cfg, ["base"])
    e = raises(rw.run_units, model, cfg, units[:1], d, 0, state,
               sample_fn=repeat_first_seed_sample_block, latents_fn=mock_latents)
    n_files = len(list(Path(d).glob("units/*/m*/b*.npz")))
    check("22b R7b#7 repeat-first-seed sampling -> the FIRST-UNIT capture "
          "check refuses, no unit written",
          isinstance(e, RuntimeError)
          and "not bitwise the per-seed generation" in str(e)
          and "base m04 b000" in str(e) and n_files == 0,
          f"files={n_files} err={str(e)[:90]}")
    d2 = str(Path(root) / "capfirst2")
    model2 = fresh_model()
    rw.set_model_attrs(model2, cfg)
    state2 = rw.make_state(model2, cfg, cfg_sha, identity_sha256="a" * 64)
    e = raises(rw.run_units, model2, cfg, rc.build_units(cfg, ["base"])[:1], d2, 0,
               state2, sample_fn=one_stream_sample_block, latents_fn=mock_latents)
    check("22b one-stream sampling -> first-unit capture refuses too",
          isinstance(e, RuntimeError)
          and "not bitwise the per-seed generation" in str(e), str(e)[:90])
    # the capture is restored after use: later sampler calls work unwrapped
    model3 = fresh_model()
    rw.set_model_attrs(model3, cfg)
    state3 = rw.make_state(model3, cfg, cfg_sha, identity_sha256="a" * 64)
    d3 = str(Path(root) / "capfirst3")
    rw.run_units(model3, cfg, units[:1], d3, 0, state3,
                 sample_fn=mock_sample_block, latents_fn=mock_latents)
    check("22b capture wraps only the first unit (later calls unwrapped)",
          callable(model3.core_model._sample_with_latents)
          and "_sample_with_latents" not in vars(model3.core_model)
          and model3.n_samples == 1, f"n_samples={model3.n_samples}")


# ------------------------------------------------------ 23 R7#5: unit quarantine
def test_quarantine(root, cfg, units):
    qdir = str(Path(root) / "quar")
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    target = units[0]
    p = rc.unit_path(qdir, target["cond_id"], target["month"], target["block"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Path(p).write_bytes(b"garbage, not a npz")
    rw.run_units(model, cfg, units[:1], qdir, 0, state,
                 sample_fn=mock_sample_block, latents_fn=mock_latents)
    qfiles = [q for q in Path(qdir, "units_quarantine").rglob("*")
              if q.is_file()]
    check("23 corrupt unit quarantined (bytes kept under units_quarantine/) "
          "and recomputed",
          len(qfiles) == 1 and qfiles[0].read_bytes() == b"garbage, not a npz"
          and str(rc.read_unit(p)["cond_id"]) == target["cond_id"],
          str(qfiles))
    prog = (Path(qdir) / "logs" / "progress_w0.jsonl").read_text()
    check("23 quarantine logged with its reason", '"event": "quarantine"' in prog
          and "cannot read" in prog)
    # a valid unit of a DIFFERENT experiment: refuse, do not move or touch
    u2 = next(u for u in units if u["cond_id"] == "base" and u["month"] == 7
              and u["block"] == 1)
    p2 = rc.unit_path(qdir, "base", 7, 1)
    arrays = dict(rc.read_unit(p))
    arrays.update(month=np.int64(7), block=np.int64(1),
                  times=np.array([t.strftime("%Y-%m-%dT%H:%M:%S")
                                  for t in u2["times"]], dtype="<U19"),
                  seeds=np.asarray(u2["seeds"], dtype="int64"),
                  sample_index=np.asarray(u2["sample_index"], dtype="int64"),
                  hour_bin=np.asarray(u2["hour_bin"], dtype="int64"),
                  identity_sha256=np.array("e" * 64, dtype="<U64"))
    rc.write_unit(p2, arrays, 0)
    before = len(qfiles)
    e = raises(rw.run_units, model, cfg, [u2], qdir, 0, state,
               sample_fn=mock_sample_block, latents_fn=mock_latents)
    qafter = [q for q in Path(qdir, "units_quarantine").rglob("*")
              if q.is_file()]
    check("23 foreign-identity unit -> refuses, file untouched, no quarantine",
          isinstance(e, RuntimeError) and "different experiment" in str(e)
          and str(rc.read_unit(p2)["identity_sha256"]) == "e" * 64
          and len(qafter) == before, str(e)[:110])


# --------------------------------- 24 R7#6: audit idempotency, verdict, tail
def test_condition_audit_v2(root, cfg, units):
    d = str(Path(root) / "ca2")
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    part0, part1 = rc.partition(units, 0, 2), rc.partition(units, 1, 2)
    rw.run_units(model, cfg, part0, d, 0, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    path = Path(d) / "condition_audit.jsonl"
    check("24 first worker: 3 lines (one per condition)",
          len(path.read_text().splitlines()) == 3)
    rw.run_units(model, cfg, part0, d, 0, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    check("24 idempotent: same (identity, cond, worker) re-run adds no lines",
          len(path.read_text().splitlines()) == 3)
    model1 = fresh_model()
    rw.set_model_attrs(model1, cfg)
    rw.run_units(model1, cfg, part1, d, 1, state, sample_fn=mock_sample_block, latents_fn=mock_latents)
    check("24 a second worker appends its own 3 lines",
          len(path.read_text().splitlines()) == 6)
    d_id = str(Path(root) / "ca2_id")
    os.makedirs(d_id, exist_ok=True)
    shutil.copyfile(path, Path(d_id) / "condition_audit.jsonl")
    model3 = fresh_model()
    rw.set_model_attrs(model3, cfg)
    state3 = rw.make_state(model3, cfg, cfg_sha, identity_sha256="b" * 64)
    rw.run_units(model3, cfg, part1, d_id, 1, state3, sample_fn=mock_sample_block, latents_fn=mock_latents)
    lines = [json.loads(s) for s in (Path(d_id) / "condition_audit.jsonl")
             .read_text().splitlines() if s.strip()]
    check("24 a different identity re-audits (per-(identity, cond, worker))",
          len(lines) == 9
          and sum(l["identity_sha256"] == "b" * 64 for l in lines) == 3)
    with open(path, "a") as f:
        f.write('{"cond_id": "base", "iden')          # crash mid-append
    got = rw.read_condition_audit(str(path))
    check("24 truncated trailing line skipped without crashing",
          len(got) == 6, str(len(got)))
    text = path.read_text().splitlines()
    text.insert(2, "not json at all")
    path.write_text("\n".join(text) + "\n")
    e = raises(rw.read_condition_audit, str(path))
    check("24 corrupt non-trailing line -> hard error",
          isinstance(e, RuntimeError) and "not valid JSON" in str(e),
          str(e)[:90])

    # verdict, driven directly through _append_audit's decision
    d2 = str(Path(root) / "ca3")
    model4 = fresh_model()
    rw.set_model_attrs(model4, cfg)
    state4 = rw.make_state(model4, cfg, cfg_sha, identity_sha256="a" * 64)
    inj = rw.Injector(model4, state4, d2, 0)
    same = Batch(np.zeros((4, 3), dtype="float32"))
    tiny = Batch(np.concatenate([np.zeros((4, 2), np.float32),
                                 np.full((4, 1), 1e-6, np.float32)], axis=1))
    nan = Batch(np.full((4, 3), np.nan, np.float32))
    e = raises(inj._append_audit, "tp1_w", state4["dsst"]["tp1_w"], same, same)
    check("24 nonzero perturbation with zero encoded diff -> refuses",
          isinstance(e, RuntimeError) and "must change the encoded condition" in str(e),
          str(e)[:110])
    e = raises(inj._append_audit, "tp1_w", state4["dsst"]["tp1_w"], same, nan)
    check("24 NaN encoded diff -> refuses (finiteness judged)",
          isinstance(e, RuntimeError) and "max abs diff" in str(e), str(e)[:110])
    e = raises(inj._append_audit, "base", state4["dsst"]["base"], same, tiny)
    check("24 base with nonzero encoded diff -> refuses (must be exactly 0)",
          isinstance(e, RuntimeError) and "must be exactly 0" in str(e),
          str(e)[:110])


# ------------------- 24b R7b#6: truncate -> repair -> append -> re-read -> resume
def test_audit_tail_repair_and_backfill(root, cfg, units):
    cfg_sha = rc.sha256_file(str(Path(root) / "cfg.json"))
    d = str(Path(root) / "catail")
    model = fresh_model()
    rw.set_model_attrs(model, cfg)
    state = rw.make_state(model, cfg, cfg_sha, identity_sha256="a" * 64)
    part0, part1 = rc.partition(units, 0, 2), rc.partition(units, 1, 2)
    rw.run_units(model, cfg, part0, d, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    path = Path(d) / "condition_audit.jsonl"
    fragment = '{"cond_id": "tp1_c", "identity_sha'      # crash mid-append
    complete_before = path.read_bytes()                  # 6 clean records
    with open(path, "a") as f:
        f.write(fragment)
    good_before = complete_before
    got = rw.read_condition_audit(str(path))
    check("24b truncated trailing line tolerated on read (3 records)",
          len(got) == 3, str(len(got)))
    # the R7b #6 failure mode pre-fix: appending would concatenate onto the
    # fragment; now the locked append repairs the tail first
    model1 = fresh_model()
    rw.set_model_attrs(model1, cfg)
    rw.run_units(model1, cfg, part1, d, 1, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    raw = path.read_bytes()
    frags = sorted(Path(d).glob("condition_audit.fragment.*"))
    check("24b append after a fragment: fragment moved aside, file = 6 clean "
          "records + newline-terminated appends",
          len(frags) == 1 and frags[0].read_text() == fragment
          and raw.endswith(b"\n")
          and raw.startswith(good_before)
          and len([l for l in raw.decode().split("\n") if l.strip()]) == 6,
          f"frags={[f.name for f in frags]} lines={len(raw.decode().splitlines())}")
    check("24b re-read after repair: 6 records, no error",
          len(rw.read_condition_audit(str(path))) == 6)
    model1b = fresh_model()
    rw.set_model_attrs(model1b, cfg)
    rw.run_units(model1b, cfg, part1, d, 1, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    check("24b resume is idempotent after the repair (still 6 records, no new "
          "sampling)", len(rw.read_condition_audit(str(path))) == 6
          and model1b.n_samples == 0, f"n_samples={model1b.n_samples}")

    # a complete final JSON record missing only its newline must not absorb
    # the next append (no fragment to save, just the newline)
    d2 = str(Path(root) / "catail2")
    model2 = fresh_model()
    rw.set_model_attrs(model2, cfg)
    rw.run_units(model2, cfg, part0, d2, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    p2 = Path(d2) / "condition_audit.jsonl"
    stripped = p2.read_bytes().rstrip(b"\n")
    p2.write_bytes(stripped)
    model2b = fresh_model()
    rw.set_model_attrs(model2b, cfg)
    rw.run_units(model2b, cfg, part1, d2, 1, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    check("24b missing final newline repaired (no fragment file, 6 clean lines)",
          not list(Path(d2).glob("condition_audit.fragment.*"))
          and len([l for l in p2.read_text().split("\n") if l.strip()]) == 6
          and p2.read_bytes().endswith(b"\n"))

    # R7b #6 backfill: the audit file was lost but every unit is valid ->
    # the next worker start restores the lines without re-sampling
    d3 = str(Path(root) / "caback")
    model3 = fresh_model()
    rw.set_model_attrs(model3, cfg)
    rw.run_units(model3, cfg, part0, d3, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    (Path(d3) / "condition_audit.jsonl").unlink()
    model3b = fresh_model()
    rw.set_model_attrs(model3b, cfg)
    rw.run_units(model3b, cfg, part0, d3, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents)
    lines = [json.loads(s) for s in (Path(d3) / "condition_audit.jsonl")
             .read_text().splitlines() if s.strip()]
    check("24b lost audit backfilled for valid units, no re-sampling",
          sorted(l["cond_id"] for l in lines) == ["base", "tp1_c", "tp1_w"]
          and all(l["worker"] == 0 for l in lines)
          and model3b.n_samples == 0, f"n_samples={model3b.n_samples}")

    # R7c #6 boundary 1: a complete final JSON record missing only its
    # newline, with every unit valid and every audit key present — the
    # worker START repairs it inside the lock even though NOTHING is
    # appended afterwards (pre-fix the repair never ran on a resume that
    # only skips, and status kept reporting a tail fragment).
    d4 = str(Path(root) / "catail3")
    model4 = fresh_model()
    rw.set_model_attrs(model4, cfg)
    rw.run_units(model4, cfg, part0, d4, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents, launch_utc="20260919T050000Z")
    p4 = Path(d4) / "condition_audit.jsonl"
    good = p4.read_bytes()
    p4.write_bytes(good.rstrip(b"\n"))          # drop only the final newline
    model4b = fresh_model()
    rw.set_model_attrs(model4b, cfg)
    rw.run_units(model4b, cfg, part0, d4, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents, launch_utc="20260919T050001Z")
    check("24b R7c#6 complete record without its newline: repaired at worker "
          "start with zero appends (newline back, no fragment, no sampling)",
          p4.read_bytes() == good
          and not list(Path(d4).glob("condition_audit.fragment.*"))
          and model4b.n_samples == 0,
          f"samples={model4b.n_samples}")

    # R7c #6 boundary 2: a DAMAGED last line that DOES carry its newline —
    # pre-fix the repair returned early (it only judged the last byte) and
    # the subsequent read raised; now the fragment moves aside, the file
    # truncates back to the last complete record, and the resume works.
    damaged = b'{"cond_id": "tp1_w", "iden\n'
    p4.write_bytes(good + damaged)
    model4c = fresh_model()
    rw.set_model_attrs(model4c, cfg)
    rw.run_units(model4c, cfg, part0, d4, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents, launch_utc="20260919T050002Z")
    frags = sorted(Path(d4).glob("condition_audit.fragment.*"))
    check("24b R7c#6 damaged last line WITH newline: fragment moved aside, "
          "file back to the clean records, worker start does not raise",
          len(frags) == 1
          and frags[0].read_bytes() == damaged.rstrip(b"\n")
          and p4.read_bytes() == good
          and len(rw.read_condition_audit(str(p4))) == 3
          and model4c.n_samples == 0,
          f"frags={[f.name for f in frags]} samples={model4c.n_samples}")
    model4d = fresh_model()
    rw.set_model_attrs(model4d, cfg)
    rw.run_units(model4d, cfg, part0, d4, 0, state, sample_fn=mock_sample_block,
                 latents_fn=mock_latents, launch_utc="20260919T050003Z")
    check("24b R7c#6 resume after the repair is idempotent (still 3 records, "
          "no new fragments, all units skipped)",
          len(rw.read_condition_audit(str(p4))) == 3
          and p4.read_bytes() == good and model4d.n_samples == 0
          and len(list(Path(d4).glob("condition_audit.fragment.*"))) == 1,
          f"samples={model4d.n_samples}")


# ------------------------------- 25/26 R7#4: launcher main end-to-end + status
def test_launcher_main(root):
    adir = Path(root) / "lmain"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    out_root = cfg["out_root"]
    spawned = []
    # workers whose env log comes from the real worker run (prepare_and_run)
    # instead of fake_spawn — the launches the mock drives below run their
    # units through the worker path, which writes env_<stamp>_w0.json itself
    env_skip = {0}

    def fake_spawn(config_path, out_root_, gpus, launch_utc):
        spawned.append((config_path, tuple(gpus), launch_utc))
        # R7b #5 + R7c #5: real workers write an env log per launch; the fake
        # does too (with the identity + snapshot sha the status checks bind
        # to), except for env_skip workers, and it also leaves the per-launch
        # worker log files (R7c #8) the status reads.
        man = json.loads(Path(out_root_, "run_manifest.json").read_text())
        sha = rc.sha256_file(config_path)
        logs = Path(out_root_, "logs")
        logs.mkdir(exist_ok=True)
        for k, _g in enumerate(gpus):
            (logs / f"worker_{k}_{launch_utc}.log").write_text(
                f"[w{k}] spawned by fake_spawn on the snapshot\n")
            if k in env_skip:
                continue
            rw.write_env_json(out_root_, k,
                              {"fake_spawn": True, "launch_utc": launch_utc,
                               "identity_sha256": man["identity_sha256"],
                               "config_sha256": sha},
                              launch_utc)
        return [(k, g, 4242 + k, str(logs / f"worker_{k}_{launch_utc}.log"))
                for k, g in enumerate(gpus)]

    stamps = iter([f"20260919T0000{k:02d}Z" for k in range(16)])
    tv = midmonth_axis()
    real_window_sha = rc.window_sha256(rc.base_window(cfg, make_tosbcs(tv), tv))
    saved = (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
             rc.utc_stamp, rc.utc_now, rc.check_out_root)
    lw.run_smi_text = lambda: "0, 200, 0\n1, 100, 0\n2, 50, 0\n"
    lw.spawn_workers = fake_spawn
    rw.collect_identity_facts = lambda cfg_: dict(fake_facts(),
                                                  base_window_sha256=real_window_sha)
    rc.utc_stamp = lambda: next(stamps)
    rc.utc_now = lambda: "2026-09-19T00:00:00Z"
    rc.check_out_root = lambda p, prefix=None: os.path.realpath(os.fspath(p))
    try:
        def run_main(args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ = lw.main(args)
            return rc_, buf.getvalue()

        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        ttp = Path(out_root, "time_table.json")
        mp = Path(out_root, "run_manifest.json")
        snap1 = Path(out_root, "configs", "config_20260919T000000Z.json")
        man = json.loads(mp.read_text())
        check("25 first launch: rc 0, time table 2 blocks, identity, snapshot, "
              "manifest, lock released",
              rc_ == 0 and len(json.loads(ttp.read_text())["times"]["04"]) == 2
              and Path(out_root, "experiment_identity.json").exists()
              and snap1.exists()
              and snap1.read_bytes() == Path(cfg_path).read_bytes()
              and len(man["config_history"]) == 1
              and man["config_history"][0]["config_snapshot"] == snap1.name
              and not Path(out_root, ".launch.lock").exists(), out[-200:])
        check("25 workers spawned on the snapshot path (not the original)",
              spawned and spawned[0][0] == str(snap1)
              and spawned[0][1] == (0, 1), str(spawned))

        # R7 #4 counterexample: mistaken "8 blocks + ICON" launch on the
        # existing run — must refuse WITHOUT touching any file
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["n_blocks"] = 8
        cfg2["modality"] = "ICON"
        cfg2_path = Path(adir) / "cfg_bad.json"
        cfg2_path.write_text(json.dumps(cfg2, indent=2) + "\n")
        tt_before, man_before = ttp.read_bytes(), mp.read_bytes()
        rc_, out = run_main(["--config", str(cfg2_path), "--gpus", "0,1"])
        check("25 mistaken 8-blocks+ICON launch -> refused",
              rc_ == 1 and "identity" in out, out[-160:])
        check("25 refused launch left time_table.json and run_manifest.json "
              "byte-identical (table NOT pre-extended to 8)",
              ttp.read_bytes() == tt_before and mp.read_bytes() == man_before
              and len(json.loads(ttp.read_text())["times"]["04"]) == 2)
        check("25 no extra spawn / snapshot for the refused launch",
              len(spawned) == 1
              and len(list(Path(out_root, "configs").glob("*.json"))) == 1)

        # the original config can still launch (nothing was wedged)
        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        check("25 original config relaunches fine after the refusal",
              rc_ == 0 and len(json.loads(mp.read_text())["config_history"]) == 2
              and len(json.loads(ttp.read_text())["times"]["04"]) == 2, out[-160:])

        # R7b #3: the original config is EDITED DURING the pre-check — the
        # launcher must hash and snapshot the same one-time-read bytes, not
        # old hash + new bytes
        orig_bytes = Path(cfg_path).read_bytes()
        fired = []

        def mutating_facts(cfg_):
            if not fired:
                fired.append(1)
                with open(cfg_path, "ab") as f:
                    f.write(b" ")          # mid-precheck edit of the source
            return dict(fake_facts(), base_window_sha256=real_window_sha)

        rw.collect_identity_facts = mutating_facts
        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        man = json.loads(mp.read_text())
        last = man["config_history"][-1]
        snap_last = Path(out_root, "configs", last["config_snapshot"])
        check("25 R7b#3 config edited mid-precheck: snapshot = the bytes that "
              "were hashed (one-time read)",
              rc_ == 0 and snap_last.read_bytes() == orig_bytes
              and last["config_sha256"] == rc.sha256_bytes(orig_bytes)
              and rc.sha256_file(str(snap_last)) == last["config_sha256"]
              and rc.sha256_file(str(cfg_path)) != last["config_sha256"],
              f"rc={rc_} disk_changed={rc.sha256_file(str(cfg_path)) != last['config_sha256']}")
        Path(cfg_path).write_bytes(orig_bytes)      # restore for later launches
        rw.collect_identity_facts = lambda cfg_: dict(
            fake_facts(), base_window_sha256=real_window_sha)

        # ----------------------------- 26 status: valid / invalid / missing /
        # unexpected + incompleteness (drive the real units through the mock,
        # under the REGISTERED launch stamps so R7c #5 attribution applies)
        conds = rc.load_conditions(cfg)
        units12 = rc.build_units(cfg, [c["cond_id"] for c in conds])

        def drive(stamp, worker=0, units=None):
            """The real worker path under a registered launch stamp; the
            snapshot of that stamp provides cfg_sha256 and (with the env log
            the worker writes) the launch binding the status checks need."""
            snap = Path(out_root, "configs", f"config_{stamp}.json")
            m = fresh_model()
            rw.set_model_attrs(m, cfg)
            rw.prepare_and_run(m, cfg, rc.sha256_file(str(snap)),
                               units12 if units is None else units,
                               out_root, worker, stamp,
                               facts_fn=lambda c, b: dict(fake_facts(),
                                                          base_window_sha256=b),
                               sample_fn=mock_sample_block,
                               latents_fn=mock_latents, conds=conds,
                               n_total=len(units12))
            return m

        model = drive("20260919T000003Z")       # the mid-edit launch (stamp 3)
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 status after a complete mock run: 12/12 valid, units AND run "
              "complete (attribution + env logs + audit all verified), rc 0",
              "total valid 12/12" in out
              and "units complete: yes" in out and "run complete: yes" in out
              and "incomplete" not in out and rc_ == 0, out[-260:])
        check("26 R7c#8 status reads the worker logs per launch (no completion "
              "line in the fake spawn banners)",
              "launch 20260919T000003Z: worker 0 log" in out
              and "worker 1 log" in out and "no completion line" in out
              and "worker_0_20260919T000003Z.log" in out, out[-260:])
        wl = Path(out_root, "logs", "worker_0_20260919T000003Z.log")
        wl.write_text(wl.read_text()
                      + "[w0] all 12 units complete (12 skipped, 0 run)\n")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 R7c#8 a worker log with the completion line -> '(complete)'",
              "launch 20260919T000003Z: worker 0 log" in out
              and "(complete)" in out and rc_ == 0, out[-260:])
        garbage = Path(rc.unit_path(out_root, "tp1_w", 4, 0))
        keep = garbage.read_bytes()
        garbage.write_bytes(b"junk")
        Path(rc.unit_path(out_root, "tp1_c", 7, 1)).unlink()
        ghost = Path(out_root, "units", "ghost", "m01", "b000.npz")
        ghost.parent.mkdir(parents=True)
        ghost.write_bytes(b"x")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 status separates invalid / missing / unexpected; only valid "
              "counts", "invalid 1, missing 1" in out
              and "total valid 10/12" in out
              and "unexpected unit files (1" in out, out[-260:])
        garbage.write_bytes(keep)
        Path(out_root, "condition_audit.jsonl").unlink()
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 missing condition audit -> explicit 'incomplete' line",
              "incomplete: condition_audit.jsonl missing" in out, out[-200:])

        # R7b #6 recovery: every unit valid, audit lost -> a worker start
        # under a fresh REGISTERED launch backfills the audit without
        # re-sampling everything; complete again
        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        model_r = drive("20260919T000004Z")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 lost audit backfilled at worker start -> run complete again "
              "(only the 1 missing unit + 2 equivalence legs sampled)",
              rc_ == 0 and "run complete: yes" in out and model_r.n_samples == 3,
              f"rc={rc_} n_samples={model_r.n_samples}")

        # R7b #5 counterexample: every unit valid, audit file EMPTY, env logs
        # gone -> status must not call the run complete and must exit nonzero
        (Path(out_root) / "condition_audit.jsonl").write_bytes(b"")
        for p in Path(out_root, "logs").glob("env_*.json"):
            p.unlink()
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26 R7b#5 valid NPZs + empty audit + no env logs -> units "
              "complete but run NOT complete, nonzero exit, every reason listed",
              rc_ == 1 and "units complete: yes" in out
              and "run complete: no" in out
              and any("no line for (base, worker 0)" in l
                      for l in out.splitlines())
              and any("env log missing for launch" in l and "worker 0" in l
                      for l in out.splitlines()), out[-450:])

        # ------------------ 26b R7c #5 counterexamples (each one named) ------
        # restore a fully complete state: re-drive the worker under every
        # attributed launch so each (launch, worker) env log exists again
        drive("20260919T000003Z")
        drive("20260919T000004Z")
        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        drive("20260919T000005Z")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 fixture restored after the env-log wipe: run complete",
              rc_ == 0 and "run complete: yes" in out, out[-300:])

        # (a) restarted worker 2: delete one of ITS partition's units, relaunch
        # (worker 2's env log comes from the worker itself), then delete that
        # env log
        part2 = rc.partition(units12, 2, 4)
        os.remove(rc.unit_path(out_root, part2[0]["cond_id"],
                               part2[0]["month"], part2[0]["block"]))
        env_skip.clear()
        env_skip.add(2)
        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1,2"])
        env_skip.clear()
        env_skip.add(0)
        drive("20260919T000006Z", worker=2, units=part2)
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 restarted worker 2 finished its share -> run complete",
              rc_ == 0 and "run complete: yes" in out, out[-300:])
        env6 = Path(out_root, "logs", "env_20260919T000006Z_w2.json")
        env6_bytes = env6.read_bytes()
        env6.unlink()
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 RESTARTED worker 2's env log deleted -> incomplete, "
              "the (launch, worker) pair named, nonzero exit",
              rc_ == 1 and "units complete: yes" in out
              and any("env log missing for launch 20260919T000006Z worker 2" in l
                      for l in out.splitlines()), out[-400:])
        env6.write_bytes(env6_bytes)
        audit_path = Path(out_root) / "condition_audit.jsonl"
        audit_clean = audit_path.read_bytes()
        audit_lines = [json.loads(s) for s in audit_path.read_text()
                       .splitlines() if s.strip()]

        # (b) a required audit metric deleted from one line
        target = next(l for l in audit_lines if l["cond_id"] == "tp1_w"
                      and l["worker"] == 0)
        del target["max_abs_hpx_K"]
        audit_path.write_text("".join(json.dumps(l, sort_keys=True) + "\n"
                                      for l in audit_lines))
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 required audit metric deleted -> incomplete, the key "
              "named",
              rc_ == 1 and any("missing required key 'max_abs_hpx_K'" in l
                               for l in out.splitlines()), out[-300:])
        audit_path.write_bytes(audit_clean)

        # (c) units_expected wrong AND a condition-record key deleted
        man_clean = mp.read_bytes()
        man = json.loads(man_clean)
        man["units_expected"] = man["units_expected"] + 1
        del man["conditions"][0]["pair_id"]            # the base record
        mp.write_text(json.dumps(man, indent=2, sort_keys=True))
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 wrong units_expected + deleted condition key -> "
              "incomplete, both named",
              rc_ == 1 and any("units_expected" in l for l in out.splitlines())
              and any("missing key 'pair_id'" in l for l in out.splitlines()),
              out[-400:])
        mp.write_bytes(man_clean)

        # (d) a third worker's line with a wrong integral / with NaN — used
        # to escape because only the first two lines of a group were compared
        # (re-read from the restored file: (b) mutated the in-memory list)
        audit_lines = [json.loads(s) for s in audit_path.read_text()
                       .splitlines() if s.strip()]
        good_line = next(l for l in audit_lines if l["cond_id"] == "tp1_w"
                         and l["worker"] == 0)
        bad3 = dict(good_line, worker=3,
                    integral_1deg_K_km2=good_line["integral_1deg_K_km2"] * 1.001)
        audit_path.write_text(audit_clean.decode()
                              + json.dumps(bad3, sort_keys=True) + "\n")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 third worker's wrong integral -> incomplete, compared "
              "against every other line of the group",
              rc_ == 1 and any("integral_1deg_K_km2 differs between workers"
                               in l for l in out.splitlines()), out[-350:])
        nan3 = dict(good_line, worker=3, integral_1deg_K_km2=float("nan"))
        audit_path.write_text(audit_clean.decode()
                              + json.dumps(nan3, sort_keys=True) + "\n")
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 third worker's NaN integral -> incomplete, finiteness "
              "named",
              rc_ == 1 and any("integral_1deg_K_km2" in l
                               and "not a finite number" in l
                               for l in out.splitlines()), out[-350:])
        audit_path.write_bytes(audit_clean)

        # (e) the audit emptied AND the progress logs deleted — used to
        # shrink the coverage requirement to nothing
        audit_path.write_bytes(b"")
        for p in Path(out_root, "logs").glob("progress_w*.jsonl"):
            p.unlink()
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("26b R7c#5 audit emptied + progress logs deleted -> every valid "
              "unit unattributed, incomplete, nonzero exit",
              rc_ == 1 and "units complete: yes" in out
              and "run complete: no" in out
              and sum("has no progress-log attribution" in l
                      for l in out.splitlines()) == 12, out[-400:])

        # legitimate growth: n_blocks 2 -> 4 with the same identity
        cfg3 = json.loads(json.dumps(cfg))
        cfg3["n_blocks"] = 4
        cfg3_path = Path(adir) / "cfg_grow.json"
        cfg3_path.write_text(json.dumps(cfg3, indent=2) + "\n")
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1"])
        check("25 legitimate n_blocks growth extends the table in place",
              rc_ == 0 and len(json.loads(ttp.read_text())["times"]["04"]) == 4
              and json.loads(ttp.read_text())["times"]["04"][:2]
              == json.loads(tt_before.decode())["times"]["04"], out[-160:])

        # R7b #4: this launch's snapshot name already exists (stamp reuse) —
        # the refusal must come BEFORE any persistent write, so the time table
        # is not extended and the same config still launches afterwards
        n_snaps = len(list(Path(out_root, "configs").glob("*.json")))
        saved_stamp = rc.utc_stamp
        rc.utc_stamp = lambda: "20260919T000000Z"      # collides with snap1
        tt_b, man_b = ttp.read_bytes(), mp.read_bytes()
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1"])
        check("25 R7b#4 snapshot-name collision -> refused, reason names the "
              "snapshot", rc_ == 1 and "config_20260919T000000Z.json" in out
              and "already exists" in out, out[-200:])
        check("25 R7b#4 nothing persisted: table still 4 blocks, manifest and "
              "snapshot set byte-identical",
              ttp.read_bytes() == tt_b and mp.read_bytes() == man_b
              and len(json.loads(ttp.read_text())["times"]["04"]) == 4
              and len(list(Path(out_root, "configs").glob("*.json"))) == n_snaps)
        rc.utc_stamp = saved_stamp
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1"])
        check("25 R7b#4 with a fresh stamp the same config launches fine",
              rc_ == 0
              and len(list(Path(out_root, "configs").glob("*.json"))) == n_snaps + 1,
              out[-160:])

        # launch lock: exists -> refuse; --break-stale-lock -> proceed
        Path(out_root, ".launch.lock").write_text('{"pid": 1}\n')
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1"])
        check("25 existing lock -> refused with the hint",
              rc_ == 1 and "break-stale-lock" in out, out[-160:])
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1",
                             "--break-stale-lock"])
        check("25 --break-stale-lock prints the contents and launches",
              rc_ == 0 and "breaking stale launch lock" in out
              and not Path(out_root, ".launch.lock").exists(), out[-160:])

        # a live old worker on slot 3 blocks a 2-GPU restart (R7 #4)
        Path(out_root, "logs").mkdir(exist_ok=True)
        Path(out_root, "logs", "worker_3.pid").write_text(f"{os.getpid()}\n")
        rc_, out = run_main(["--config", str(cfg3_path), "--gpus", "0,1"])
        check("25 live old worker_3 blocks a 2-GPU restart (all pid files "
              "enumerated)", rc_ == 1 and "worker 3" in out, out[-160:])
        Path(out_root, "logs", "worker_3.pid").unlink()
    finally:
        (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
         rc.utc_stamp, rc.utc_now, rc.check_out_root) = saved


def install_fake_earth2grid(lat, lon):
    """R7b #9: put a matching earth2grid stand-in into sys.modules so the
    tests pass unchanged whether or not the real package (server) is
    installed; returns a restore function."""
    saved = sys.modules.pop("earth2grid", None)

    class _FakeGrid:
        def __init__(self, nside, pixel_order=None):
            assert nside == 6 and pixel_order == "NEST"
            self.lat, self.lon = lat, lon

    class _PO:
        NEST = "NEST"

    mod = types.ModuleType("earth2grid")
    mod.healpix = types.SimpleNamespace(
        PixelOrder=_PO,
        Grid=lambda nside, pixel_order=None: _FakeGrid(nside, pixel_order))
    sys.modules["earth2grid"] = mod

    def restore():
        sys.modules.pop("earth2grid", None)
        if saved is not None:
            sys.modules["earth2grid"] = saved
    return restore


# ------------------------------------------- 27 R7b#3: worker CLI entry gates
def test_worker_main_gates(root):
    adir = Path(root) / "wmain"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    rc.load_config(cfg_path)
    saved_cor = rc.check_out_root
    rc.check_out_root = lambda p, prefix=None: os.path.realpath(os.fspath(p))
    try:
        # the README pre-launch step: dry-run before anything exists
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = rw.main(["--config", cfg_path, "--worker", "0",
                           "--n-workers", "4", "--dry-run"])
        check("27 --dry-run runs before any launch (no manifest needed yet)",
              rc_ == 0 and "units total" in buf.getvalue(),
              buf.getvalue().strip().splitlines()[-1][:80])
        # a unit run on the ORIGINAL config (not a registered snapshot)
        # refuses at the registration gate, before any model load (nothing
        # has been launched, so the manifest itself is missing)
        os.makedirs(cfg["out_root"], exist_ok=True)
        e = raises(rw.main, ["--config", cfg_path, "--worker", "0",
                             "--n-workers", "4"])
        check("27 unit run with no launched run -> registration gate refuses "
              "on the missing manifest",
              isinstance(e, ValueError) and "run_manifest.json" in str(e),
              str(e)[:110])
    finally:
        rc.check_out_root = saved_cor


# ------------------ 28 R7d #1/#2: launcher writes the launch record; --status judges it
def test_launch_records(root):
    adir = Path(root) / "lrec"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    out_root = cfg["out_root"]

    def fake_spawn(config_path, out_root_, gpus, launch_utc):
        logs = Path(out_root_, "logs")
        logs.mkdir(exist_ok=True)
        for k, _g in enumerate(gpus):
            (logs / f"worker_{k}_{launch_utc}.log").write_text(
                f"[w{k}] spawned by fake_spawn\n")
        return [(k, g, 4242 + k, str(logs / f"worker_{k}_{launch_utc}.log"))
                for k, g in enumerate(gpus)]

    tv = midmonth_axis()
    real_window_sha = rc.window_sha256(rc.base_window(cfg, make_tosbcs(tv), tv))
    saved = (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
             rc.utc_stamp, rc.utc_now, rc.check_out_root)
    lw.run_smi_text = lambda: "0, 200, 0\n1, 100, 0\n"
    lw.spawn_workers = fake_spawn
    rw.collect_identity_facts = lambda cfg_: dict(fake_facts(),
                                                  base_window_sha256=real_window_sha)
    rc.utc_stamp = lambda: "20260919T050000Z"
    rc.utc_now = lambda: "2026-09-19T05:00:00Z"
    rc.check_out_root = lambda p, prefix=None: os.path.realpath(os.fspath(p))
    try:
        def run_main(args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ = lw.main(args)
            return rc_, buf.getvalue()

        rc_, out = run_main(["--config", cfg_path, "--gpus", "0,1"])
        p = Path(out_root, "logs", "launch_20260919T050000Z.json")
        doc = json.loads(p.read_text())
        conds = rc.load_conditions(cfg)
        units12 = rc.build_units(cfg, [c["cond_id"] for c in conds])
        check("28 the launcher writes logs/launch_<stamp>.json: schema, "
              "launch number, snapshot binding, expected workers (k, gpu, "
              "pid) and per-worker assignment digests",
              rc_ == 0 and p.exists()
              and doc["schema"] == "launch_record_v1"
              and doc["launch_no"] == 1
              and doc["config_snapshot"] == "config_20260919T050000Z.json"
              and doc["config_sha256"] == rc.sha256_file(
                  str(Path(out_root, "configs", doc["config_snapshot"])))
              and [(w["k"], w["gpu"], w["pid"]) for w in doc["workers"]]
              == [(0, 0, 4242), (1, 1, 4243)]
              and doc["n_workers"] == 2 and doc["units_total"] == 12
              and [a["n_units"] for a in doc["assignment"]] == [6, 6]
              and all(a["units_sha256"] == rck.assignment_digest(
                  [[u["cond_id"], u["month"], u["block"]]
                   for u in rc.partition(units12, a["k"], 2)])
                  for a in doc["assignment"]), str(doc)[:150])
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("28 --status prints the launch record summary",
              "launch record 20260919T050000Z: launch_no 1, 2 worker(s)" in out
              and "12 assigned units" in out, out[-200:])
        doc["assignment"][0]["n_units"] = 7      # tamper the recorded digest
        p.write_text(json.dumps(doc, indent=2, sort_keys=True))
        rc_, out = run_main(["--config", cfg_path, "--status"])
        check("28 tampered assignment digest -> run judged incomplete, the "
              "partition recomputed from the snapshot named",
              rc_ == 1 and any("!= the partition recomputed from the snapshot"
                               in l for l in out.splitlines()), out[-260:])
    finally:
        (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
         rc.utc_stamp, rc.utc_now, rc.check_out_root) = saved


# ------------------- 29 R7e #3: the spawn->record window is a protected block
def test_launch_failure_window(root):
    """R7e #3: from the first Popen to the launch record's safe landing, any
    failure (the record write, a partial spawn, SIGINT) cleans up the
    workers THIS launcher started — SIGTERM, bounded wait, SIGKILL, collected
    returncodes, logs/launch_failed_<stamp>.json, nonzero exit, NO launch
    record, and the lock released only afterwards."""
    import signal
    import time as _time
    adir = Path(root) / "lfail"
    adir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = build_fixture(str(adir))
    cfg = rc.load_config(cfg_path)
    out_root = cfg["out_root"]
    spawned = []

    def spawn_real_mock_workers(config_path, out_root_, gpus, launch_utc):
        """Real subprocesses posing as the workers of this launch (argv with
        the markers), registered in the launcher's trusted child list —
        what the failure window must clean up."""
        logs = Path(out_root_, "logs")
        logs.mkdir(exist_ok=True)
        out = []
        for k, g in enumerate(gpus):
            lf = open(logs / f"worker_{k}_{launch_utc}.log", "w")
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)",
                 "run_worker.py", "--config", os.path.abspath(config_path),
                 "--launch-utc", launch_utc],
                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            lf.close()
            spawned.append(proc)
            if hasattr(lw, "SPAWNED_WORKERS"):
                lw.SPAWNED_WORKERS.append((k, g, proc))
            out.append((k, g, proc.pid,
                        str(logs / f"worker_{k}_{launch_utc}.log")))
        return out

    def spawn_partial(config_path, out_root_, gpus, launch_utc):
        """The 3rd Popen fails: two workers are already running."""
        logs = Path(out_root_, "logs")
        logs.mkdir(exist_ok=True)
        out = []
        for k, g in enumerate(gpus):
            if k == 2:
                raise RuntimeError("simulated spawn failure at worker 2")
            lf = open(logs / f"worker_{k}_{launch_utc}.log", "w")
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)",
                 "run_worker.py", "--config", os.path.abspath(config_path),
                 "--launch-utc", launch_utc],
                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            lf.close()
            spawned.append(proc)
            if hasattr(lw, "SPAWNED_WORKERS"):
                lw.SPAWNED_WORKERS.append((k, g, proc))
            out.append((k, g, proc.pid,
                        str(logs / f"worker_{k}_{launch_utc}.log")))
        return out

    tv = midmonth_axis()
    real_window_sha = rc.window_sha256(rc.base_window(cfg, make_tosbcs(tv), tv))
    saved = (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
             rc.utc_stamp, rc.utc_now, rc.check_out_root,
             rck.write_launch_record)
    real_write = rck.write_launch_record
    stamps = iter(f"20260919T0600{k:02d}Z" for k in range(4))
    try:
        lw.run_smi_text = lambda: "0, 200, 0\n1, 100, 0\n2, 50, 0\n3, 10, 0\n"
        lw.spawn_workers = spawn_real_mock_workers
        rw.collect_identity_facts = lambda cfg_: dict(
            fake_facts(), base_window_sha256=real_window_sha)
        rc.utc_stamp = lambda: next(stamps)
        rc.utc_now = lambda: "2026-09-19T06:00:00Z"
        rc.check_out_root = lambda p, prefix=None: os.path.realpath(
            os.fspath(p))

        # (a) the record write fails after FOUR real workers
        def failing_write(*a, **k):
            raise OSError("simulated launch-record write failure")

        rck.write_launch_record = failing_write
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc_a = lw.main(["--config", cfg_path, "--gpus", "0,1,2,3"])
        except Exception as e:      # pre-fix: the error escapes the launcher
            rc_a = f"{type(e).__name__}: {e}"
        lf_files = sorted(Path(out_root, "logs").glob("launch_failed_*.json"))
        rec = json.loads(lf_files[-1].read_text()) if lf_files else None
        check("29 record write fails after 4 real workers -> rc 1, all four "
              "stopped and confirmed, launch_failed_<stamp>.json written, "
              "NO launch record, lock released",
              rc_a == 1 and rec is not None
              and rec["stamp"] == "20260919T060000Z"
              and "simulated launch-record write failure" in rec["reason"]
              and len(rec["workers"]) == 4
              and all(w["confirmed_exited"] and w["returncode"] is not None
                      and w["pid"] > 1 for w in rec["workers"])
              and all(p.poll() is not None for p in spawned)
              and not Path(out_root, "logs",
                           "launch_20260919T060000Z.json").exists()
              and not Path(out_root, ".launch.lock").exists(),
              str(rec)[:200] if rec else f"rc={rc_a}")
        check("29 launch_failed worker entries carry k / gpu / pid / "
              "returncode",
              rec is not None
              and {w["k"] for w in rec["workers"]} == {0, 1, 2, 3}
              and all(isinstance(w["gpu"], int)
                      and isinstance(w["returncode"], int)
                      and isinstance(w["pid"], int) for w in rec["workers"]),
              str(rec.get("workers"))[:180] if rec else "")

        # (b) partial spawn: the 3rd Popen raises -> the 2 started are
        # stopped (no record write at all)
        spawned.clear()
        if hasattr(lw, "SPAWNED_WORKERS"):
            lw.SPAWNED_WORKERS.clear()
        lw.spawn_workers = spawn_partial
        rck.write_launch_record = real_write
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc_b = lw.main(["--config", cfg_path, "--gpus", "0,1,2"])
        except Exception as e:
            rc_b = f"{type(e).__name__}: {e}"
        lf_files = sorted(Path(out_root, "logs").glob("launch_failed_*.json"))
        rec_b = json.loads(lf_files[-1].read_text()) if lf_files else None
        check("29 partial spawn (3rd Popen raises) -> the 2 already-started "
              "workers are stopped, rc 1, launch_failed written, no launch "
              "record",
              rc_b == 1 and rec_b is not None
              and rec_b["stamp"] == "20260919T060001Z"
              and len(rec_b["workers"]) == 2
              and all(w["confirmed_exited"] for w in rec_b["workers"])
              and all(p.poll() is not None for p in spawned)
              and not Path(out_root, "logs",
                           "launch_20260919T060001Z.json").exists(),
              str(rec_b)[:200] if rec_b else f"rc={rc_b}")

        # (c) SIGINT inside the window is converted to a failure and cleaned
        spawned.clear()
        if hasattr(lw, "SPAWNED_WORKERS"):
            lw.SPAWNED_WORKERS.clear()
        lw.spawn_workers = spawn_real_mock_workers

        def interrupting_write(*a, **k):
            os.kill(os.getpid(), signal.SIGINT)
            _time.sleep(0.2)         # the window's handler fires in here
            raise AssertionError("unreachable")

        rck.write_launch_record = interrupting_write
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc_c = lw.main(["--config", cfg_path, "--gpus", "0,1"])
        except BaseException as e:   # pre-fix: SIGINT -> KeyboardInterrupt
            rc_c = f"{type(e).__name__}: {e}"
        lf_files = sorted(Path(out_root, "logs").glob("launch_failed_*.json"))
        rec_c = json.loads(lf_files[-1].read_text()) if lf_files else None
        check("29 SIGINT during the window -> converted to a launch failure, "
              "workers cleaned up, launch_failed names the signal, no launch "
              "record",
              rc_c == 1 and rec_c is not None
              and rec_c["stamp"] == "20260919T060002Z"
              and "SIGINT" in rec_c["reason"]
              and all(w["confirmed_exited"] for w in rec_c["workers"])
              and not Path(out_root, "logs",
                           "launch_20260919T060002Z.json").exists(),
              str(rec_c)[:200] if rec_c else f"rc={rc_c}")

        # (d) the cleanup escalates: a worker that IGNORES SIGTERM is
        # SIGKILLed after the bounded wait (called directly, short wait)
        term_die = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)",
             "run_worker.py", "--config", "x"])
        ignores = subprocess.Popen(
            [sys.executable, "-c", "import signal, time; "
             "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "time.sleep(120)", "run_worker.py", "--config", "x"])
        _time.sleep(0.3)
        try:
            entries = lw.stop_spawned_workers([(0, 0, term_die),
                                               (1, 1, ignores)],
                                              term_wait=0.4)
        finally:
            for p in (term_die, ignores):
                if p.poll() is None:
                    p.kill()
                    p.wait()
        check("29 the cleanup escalates to SIGKILL for a TERM-ignoring "
              "worker; both children confirmed with returncodes",
              entries[0]["returncode"] == -signal.SIGTERM
              and entries[1]["returncode"] == -signal.SIGKILL
              and all(e["confirmed_exited"] for e in entries),
              str(entries))

        # (e) the real spawner registers its children in the trusted list
        lw.spawn_workers = saved[1]
        lroot = Path(root) / "lspawn"
        (lroot / "logs").mkdir(parents=True)
        res = lw.spawn_workers(cfg_path, str(lroot), [0, 1],
                               "20260919T060300Z")
        try:
            check("29 the real spawn_workers populates the trusted child "
                  "list (k, gpu, Popen) and returns the usual tuples",
                  len(res) == 2
                  and [(k, g) for k, g, _p, _l in res] == [(0, 0), (1, 1)]
                  and [(k, g) for k, g, _p in lw.SPAWNED_WORKERS]
                  == [(0, 0), (1, 1)]
                  and all(hasattr(p, "poll") and p.pid > 1
                          for _k, _g, p in lw.SPAWNED_WORKERS),
                  str([(k, p.pid) for k, _g, p in lw.SPAWNED_WORKERS]))
        finally:
            lw.stop_spawned_workers(list(lw.SPAWNED_WORKERS), term_wait=2.0)
    finally:
        (lw.run_smi_text, lw.spawn_workers, rw.collect_identity_facts,
         rc.utc_stamp, rc.utc_now, rc.check_out_root,
         rck.write_launch_record) = saved
        for p in spawned:
            if p.poll() is None:
                p.kill()
                p.wait()


def main():
    root = tempfile.mkdtemp(prefix="_tmp_worker_", dir=HERE)
    # R7b #9: the mock geometry is a Fibonacci sphere, so the whole run needs
    # a matching earth2grid stand-in (or none) — never the real package.
    restore_e2g = install_fake_earth2grid(HPX_LAT, HPX_LON)
    try:
        cfg, cfg_path, cfg_sha, state, units, out_root, identity_sha = test_e2e(root)
        test_injection_caught(root, cfg)
        test_resume(root, cfg, units)
        test_pairing(state, units, out_root)
        test_condition_audit(cfg, state, units, out_root)
        test_condition_audit_v2(root, cfg, units)
        test_audit_tail_repair_and_backfill(root, cfg, units)
        test_sampling_path(root, cfg)
        test_first_unit_latent_capture(root, cfg)
        test_identity_gate(root, cfg)
        test_launcher_logic(root, cfg, state["conds"], identity_sha)
        test_actual_base_state(root)
        test_prepare_and_run(root)
        test_freeze_and_snapshot(root)
        test_verify_latents(root)
        test_quarantine(root, cfg, units)
        simulated_proc(test_launcher_main, root)
        simulated_proc(test_launch_records, root)
        try:
            test_launch_failure_window(root)
        except Exception as e:
            check("29 launch failure window (driver)", False,
                  f"{type(e).__name__}: {e}")
        test_worker_main_gates(root)
    finally:
        restore_e2g()
        shutil.rmtree(root)
    print(f"\n{TOTAL - len(FAILURES)} PASS, {len(FAILURES)} FAIL"
          + (f"  (FAILURES: {', '.join(FAILURES)})" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
