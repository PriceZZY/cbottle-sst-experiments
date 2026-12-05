# Run / reduce interface (fixed; both sides must follow it exactly)

Version 2, 2026-09-19 (after design audit R6). Producer of unit files, `run_manifest.json`, `experiment_identity.json`, `time_table.json` and `condition_audit.jsonl`: `launch_workers.py` / `run_worker.py`. Consumer: `reduce_runs.py`. Consumer of the reduce outputs: the analysis / figure code.

## 1. Conditions and ids
- `base`: no perturbation.
- Patch conditions come from a `build_patches.py` manifest (`manifest.json`, key `files`: `filename`, `sha256`, `patch_id`, `lat_c`, `lon_c`, `dlat_full`, `dlon_full`, `amp`, `ocean_mean_dsst_K`). `cond_id = f"{patch_id}_{'w' if amp > 0 else 'c'}"`; `kind = "patch"`; `pair_id = f"{patch_id}_a{abs(amp):g}"` (e.g. `IP13_a2`).
- Extra conditions come from a `make_extra_conditions.py` manifest (`extra_manifest.json`) and are listed in the run config by `cond_id`. Each record: `cond_id` (`^[A-Za-z0-9_]{1,40}$`), `kind` ∈ {`zero`, `uniform`, `patch_amp`, `patch_sum`}, signed `amp` (K; 0 for `zero`; for `patch_sum` the amplitude of each member), `pair_id` (warm/cold pairing key, or null), `patch_id` (for `patch_amp`), `members` (list of patch ids, for `patch_sum`), `region` (text, for `uniform`), `mask_sha256`, `filename`, `sha256`, `ocean_mean_dsst_K`, `recipe` (text).
- All dSST files: NetCDF3 readable by `scipy.io.netcdf_file`, variable `dsst(lat, lon)` float64 on the PCMDI 1° grid (lat −89.5..89.5 ascending, 180; lon 0.5..359.5 ascending, 360), exactly 0.0 on every land cell of the frozen ocean mask, all finite.
- Warm/cold pairs: two conditions with the same `pair_id`, one with amp > 0 (warm) and one with amp < 0 (cold).

## 2. Samples, units, seeds
- The carrier year is fixed: **Y = 2001** (part of the experiment definition; Gregorian calendar, non-leap). The SST source is set separately by the base state (§4).
- `block_size = 4`. Sample index within (condition, month): `s = block * 4 + k`, `k = 0..3`; `k` is also the hour bin: bin k covers hours `6k .. 6k+5`.
- Candidate times for (month m, bin k): every whole hour `2001-MM-DDTHH:00:00` with day 1..D_m and hour in bin k (6·D_m candidates). They are ordered by `sha256(f"{time_seed}|{m:02d}|{k}|{iso}")` (hex digest, ascending); block b uses the b-th candidate of each bin. So each block has one sample in each 6-hour bin; appending blocks never changes earlier times; `n_blocks ≤ 168`.
- The launcher writes the full time table for the planned `n_blocks` to `<out_root>/time_table.json` (`{"time_seed", "algorithm": "strat4x6h-sha256-v1", "times": {"MM": [[iso_k0, iso_k1, iso_k2, iso_k3], ...per block]}}`); workers and reduce recompute it and must get the same table. When `n_blocks` grows, the launcher requires the stored table to be a block prefix of the recomputed one and extends it in place; any change to an already written time is refused.
- Unit = `(cond_id, month, block)` = one batch of the block's 4 times in bin order k = 0..3. Per-sample seeds: `seed_k = seed_base + 10000 * month + 10 * block + k`, independent of the condition.
- Sampling path (`per_sample_latents_v1`): the runner reproduces the wrapper's `__call__` for one batch — `get_cbottle_input(times, dataset_modality)` → tensors to the model device → `core_model.sigma_max = torch.Tensor([sigma_max]).to(device)` (a 1-element tensor on `model.device_buffer.device`, exactly as the wrapper), `core_model.num_steps = sampler_steps` → latents `L = StackedRandomGenerator(device, seeds=[seed_0..seed_3]).randn((4, net.img_channels, core_model.time_length, net.domain.numel()), device=device)` → `out, coords = core_model._sample_with_latents(batch, pre_generated_latents=L)` (all other arguments at the defaults that `sample()` uses) → `out[:, var_idx][:, :, 0]`. Reason: the stock wrapper seeds every sample of a batch with the same seed (`StackedRandomGenerator(device, seeds=[seed] * batch_size)`), so the 4 samples would share their latent noise. The sampler is otherwise deterministic (EDM Heun, S_churn = 0). Verified on salamander 2026-09-19: this path equals the stock wrapper bit for bit for a batch of 1 (seed s) and for a batch of 4 with four equal seeds; each worker repeats the batch-of-1 check at start.

## 3. Unit file
Path: `<out_root>/units/<cond_id>/m<MM>/b<BBB>.npz` (MM two digits, BBB three digits), `numpy.savez` (no pickle; load with `allow_pickle=False`). Keys:

| key | dtype / shape | meaning |
|---|---|---|
| `fields` | float32 (4, n_var, 49152) | model output, HEALPix nside 64, NEST order, units as returned |
| `variables` | `<U16` (n_var,) | variable names in `fields` order (= `model.VARIABLES[var_idx]`, checked) |
| `times` | `<U19` (4,) | ISO times, equal to the time table (checked) |
| `sample_index` | int64 (4,) | `s` |
| `hour_bin` | int64 (4,) | `k` |
| `seeds` | int64 (4,) | per-sample seeds |
| `cond_id` | `<U64` 0-d | |
| `month`, `block` | int64 0-d | |
| `identity_sha256` | `<U64` 0-d | experiment identity (§4) |
| `config_sha256` | `<U64` 0-d | sha256 of the config file bytes at the time the unit was written (provenance only) |
| `dsst_sha256` | `<U64` 0-d | sha256 of the dSST file ('' for base) |
| `base_window_sha256` | `<U64` 0-d | sha256 of the float32 base-state SST window (C order) |
| `wall_s` | float64 0-d | wall time of the model call |

Written atomically: `<path>.tmp.w<worker>` → flush → `os.fsync` → `os.replace`.

## 4. Experiment identity and run manifest
- `<out_root>/experiment_identity.json`: canonical JSON (sorted keys) of: the three checkpoint files (name, bytes, sha256 of content) and `amip_midmonth_sst.nc` (sha256); versions of python, torch, earth2studio, cbottle (if importable), numpy, xarray; modality; sampler_steps; sigma_max; block_size; carrier_year; months; variables; base state (`{"kind": "climatology", "clim_years": [y0, y1]}` or `{"kind": "actual", "sst_year": Y}`) and its `base_window_sha256`; sha256 of the ocean mask file, the geometry file and the HEALPix ocean-mask file; time algorithm id + `time_seed`; seed algorithm id + `seed_base`; sampling path id (`per_sample_latents_v1`); sha256 of `runner_core.py` and `run_worker.py`. `identity_sha256` = sha256 of those canonical bytes; the file stores `{"identity_sha256", "payload"}`. The launcher computes it at every launch; workers recompute the parts they can see (model, versions, base window, code) at start; any mismatch with the stored file → refuse.
- Excluded from the identity (may grow append-only): `n_blocks` and the condition list.
- `<out_root>/run_manifest.json`: `{"run_name", "identity_sha256", "config_history": [{"utc", "config_sha256", "n_blocks", "cond_ids"}], "conditions": [<records>], "months", "n_blocks", "block_size", "variables", "units_expected"}`. A new launch may only raise `n_blocks` and add conditions; existing condition records must be identical; otherwise refuse.
- Condition record: `{"cond_id", "kind", "pair_id", "dsst_file", "dsst_sha256", "patch_id", "members", "amp", "lat_c", "lon_c", "dlat_full", "dlon_full", "basin", "region", "mask_sha256", "ocean_mean_dsst_K"}` (null where not applicable).
- `<out_root>/logs/env_<launch_utc>_w<k>.json`: one file per worker per launch (never overwritten).

## 5. Geometry and masks
- `hpx_geometry.npz`: `lat`, `lon` float64 (49152,) pixel-centre degrees, NEST order (from `earth2grid.healpix.Grid(6, pixel_order=NEST)`), `nside` = 64, `pixel_order` = 'NEST'. Equal-area pixels: an area mean is the plain pixel mean; pixel area = 4πR²/49152 with R = 6371.0 km.
- `hpx_ocean_mask.npz`: `ocean` bool (49152,) NEST order; the 1° cell containing each pixel centre (lat index floor(φ + 90), lon index floor(λ mod 360), clipped). Mandatory for reduce.

## 6. Condition audit (`<out_root>/condition_audit.jsonl`, one line per (condition, worker), written by each worker the first time it injects that condition; lines carry `"worker"`; reduce requires the lines of one condition to agree)
`{"cond_id", "dsst_sha256", "integral_1deg_K_km2", "integral_hpx_K_km2", "max_abs_hpx_K", "argmax_lat", "argmax_lon", "n_pix_changed", "encoded_condition_max_abs_diff", "encoded_condition_n_changed", "utc"}` where the HEALPix fields are the model's own regridder applied to the dSST (`model.sst_regridder`, linear, NEST), `integral_hpx = Σ_pix ΔSST_hpx · 4πR²/49152` over all pixels (no ocean mask), and the encoded-condition entries compare the tensor that `get_cbottle_input` returns for this condition with the one for `base` at the same times.

## 7. Reduce outputs (`<reduce_out>/`)
Variables: every stored variable, plus derived `rtnet_rel = −(rsut + rlut)` (W m⁻²; TOA net radiation minus the fixed insolation; meaningful only as a difference), computed per sample.
Regions (pixel-centre latitude φ): `glob`; `ntx` φ > 30; `trop` −30 ≤ φ ≤ 30; `stx` φ < −30; `ocn`, `lnd` from `hpx_ocean_mask.npz`.
Pairing by explicit sample keys `(month, block, k)`: paired difference `d = x_c − x_base`; warm-minus-cold for a `pair_id`: `e = x_warm − x_cold`. Only keys present in both.
Monthly statistics (per condition or pair, month, variable, region, and per pixel for fields): block mean = mean over the 4 bins of a block; `mean` = mean of block means; `se` = sd(block means, ddof=1)/sqrt(n_blocks); also `sd_sample` (per-sample sd, information only). All accumulation in float64.
Seasons: DJF (months 12, 1, 2 of the carrier year), MAM, JJA, SON, ANN, weighted by calendar days of 2001: `w_m = D_m / Σ D`; seasonal mean `Σ w_m mean_m`, `se = sqrt(Σ w_m² se_m²)`. A season exists only if all its months are present.

Files:
- `conditions.csv`: cond_id, kind, pair_id, patch_id, members, amp, lat_c, lon_c, dlat_full, dlon_full, basin, region, dsst_sha256, mask_sha256, ocean_mean_dsst_K, integral_1deg_K_km2 (Σ_j dsst_j dA_j, exact cell areas R²Δλ(sin φ_top − sin φ_bottom), R = 6371.0 km, all cells), integral_hpx_K_km2 (from the condition audit).
- `paired_monthly.csv`: cond_id, month, var, region, n_blocks, mean, se, sd_sample.
- `paired_seasonal.csv`: cond_id, season, var, region, n_months, n_blocks_total, mean, se.
- `wc_monthly.csv`, `wc_seasonal.csv`: same columns keyed by pair_id.
- `paired_blocks.csv`: cond_id, month, block, var, region, value (block mean of d over its 4 samples); `wc_blocks.csv`: pair_id, month, block, var, region, value (block mean of e). These carry the block keys so that bootstrap resampling and derived contrasts (for example additivity: e_sum − e_A − e_B on the same blocks) can use the same blocks for every condition.
- `samples.csv` (long): cond_id, month, block, k, s, time, seed, var, region, value (seed = that sample's seed).
- `fields/<cond_id>.npz` (conditions other than base only): `seasons` `<U3` (5,), `variables`, `mean` float32 (5, n_var, 49152) of d, `se` float32 same shape.
- `fields_wc/<pair_id>.npz`: same layout for e.
- `fields_base.npz`: `seasons`, `variables`, `mean` float32 (5, n_var, 49152) of x_base, `sd_sample` float32.
- `reduce_log.json`: identity, units expected / found, missing and duplicate keys, per condition and month the number of pairs used, checks and results, and `"exploratory": true` when `--allow-incomplete` was used with anything missing (then every output file name also gets the suffix `_EXPLORATORY`).
Units: as returned by the model (t K, tpf kg m⁻² s⁻¹, radiation W m⁻², z as returned); conversions (tpf × 86400 → mm day⁻¹) happen once, in the analysis code, for means and SEs alike.

## 8. Run-control conventions added after code audit R7 (2026-09-19)
- Each launch stores the exact config bytes as `<out_root>/configs/config_<launch_utc>.json` (never overwritten); workers read only that snapshot and compare every loaded condition record, and `months`, `n_blocks`, `block_size`, `variables`, `run_name`, `units_expected`, with `run_manifest.json` before sampling.
- Launches take an exclusive lock `<out_root>/.launch.lock`, check every `logs/worker_*.pid`, finish all read-only checks before writing anything; a refused launch leaves the run unchanged.
- An invalid existing unit is logged; a damaged or inconsistent file is moved to `<out_root>/units_quarantine/` and recomputed; a unit with another experiment's identity stops the worker. `--status` counts only valid units.
- Condition audit: encoded-condition comparisons use the four times of block 0 of the earliest month (`audit_times`, stored in each line); non-zero perturbations must change the encoded condition (finite, > 0), base and zero must not; one line per (identity, condition, worker), an unparseable last line is repaired at worker start (fragment moved to `condition_audit.fragment.<utc>`) before any skip or backfill decision. `integral_hpx` is the nominal regridded dSST; the float32 injection differs from it within the injection tolerance.
- Start-up equivalence: batch of 1 and batch of 4 (four equal seeds) against the stock wrapper, bit for bit; all modified model attributes are restored. `run_worker.py --verify-latents` prints per-sample latent summaries for the real-machine check (different k differ; the same k is identical across conditions).
- The environment log records, for every stored variable, whether it is on the ERA5 or the ICON channel mask of the model.
- Condition-audit comparison rules: lines of one (identity, cond) from different workers must agree to 1e-6 relative on both integrals and exactly on `max_abs_hpx_K` and `n_pix_changed`; encoded-condition fields must agree exactly when `audit_times` are equal and are not compared otherwise. Writes take an exclusive lock on `condition_audit.jsonl.lock`, repair a truncated or unparseable last line (the fragment is moved to `condition_audit.fragment.<utc>`), end with a newline, flush and fsync.
- Each worker checks, on its first unit, that the latents actually passed to the sampler equal the per-seed draws sample by sample and differ between samples; the record goes to its progress log.
- Under the ERA5 label, rlut, rsut and rsds come from the model's ICON branch (era5_mask false, icon_mask true in the environment log of the acceptance run); TOA radiation results are labelled accordingly.
