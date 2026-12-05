# cBottle SST-perturbation experiments

Scripts used to run NVIDIA's cBottle ("Climate in a Bottle") generative model of the global atmosphere with
perturbed sea-surface temperature (SST), and to compute the diagnostics of its output:

- **Uniform warming.** A control run, runs with the SST changed uniformly by +4 K and by −4 K, a run in which only
  ocean grid cells are warmed by 4 K, and a paired control / +4 K comparison between three sets of model weights
  (the public checkpoint, the public EMA checkpoint and the AIMIP "p4" checkpoint).
- **SST patch experiments.**
  - The patch ensemble: following the design of Barsugli et al. (2006), 43 tropical ocean patches are warmed and
    cooled by 2 K one at a time, to map how temperature, precipitation and other fields respond to the location of a
    tropical SST anomaly.
  - Follow-up patch and band experiments with the same runner (extratropical patches, other amplitudes, pairs of
    patches, latitude bands and their edges, uniform ocean warming at several amplitudes).
  - Tropical Pacific and Indian Ocean warming patterns after Fletcher and Kushner (2011), and an analysis of the
    ENSO regressions in the archived AIMIP cBottle output.

Developed during a research assistantship in the Fletcher Climate Group, University of Waterloo (2026).

This repository holds code and documentation only: no cBottle code, no model weights, no data, no outputs and no
figures. Large inputs and outputs are stored on the group's servers; see the data-location list provided
separately.

Some code comments are in Chinese.

## Contents

```
forcing/                         SST perturbation fields (see forcing/README.md)
  uniform_warming/               +4 K / -4 K files, ocean-only mask and ocean-only +4 K file
uniform_warming/
  control_pm4k_oceanonly/        control, +4 K, -4 K and ocean-only +4 K runs (July 2026, one GPU)
  checkpoint_comparison/         paired control / +4 K runs with three sets of weights (October 2026)
    ema/                         download and set-up of the EMA weights
sst_patch/
  runner/                        multi-GPU runner of the patch ensemble, its configurations and tests
  launch_replicate.sh            launch of the replicate ensemble (second set of random seeds)
  runner_v18_band/               the two runner files changed for the follow-up experiments, and their queue driver
  enso_tropical/
    fk2011/                      tropical Pacific / Indian Ocean warming after Fletcher and Kushner (2011)
    enso_regression/             ENSO regressions of the archived AIMIP cBottle output against ERA5
diagnostics/
  uniform_warming/               climatologies and responses of the July runs
    checkpoint_comparison/       land / ocean responses of the paired October runs
  sst_patch/                     reduction of the patch runs, sensitivities, figures and tests
env/                             software environments (ENVIRONMENT.md) and package lists
AS_RUN_SHA256.txt                SHA-256 of the original of each file (see "Paths")
```

`phase2` and `phase3` in file and directory names are the stage numbers of the July work (stage 2 compared the
archived AIMIP cBottle output with CMIP6 models; stage 3 is the July uniform-warming runs).

## What you need besides this repository

- **cBottle code.** https://github.com/NVlabs/cBottle (Apache License 2.0), used either directly or through
  earth2studio (`pip install "earth2studio[cbottle]"`). The version used by each experiment is in
  `env/ENVIRONMENT.md`.
- **Model weights.** The public cBottle-3d checkpoints, version 1.2 (downloaded from NVIDIA NGC by earth2studio's
  `CBottle3D`), the public EMA checkpoints (Hugging Face, `nvidia/cbottle`) and, for one comparison only, the AIMIP
  p4 checkpoints, which NVIDIA provided on request and which must not be redistributed. Checksums are in
  `env/ENVIRONMENT.md`.
- **SST data.**
  - `amip_midmonth_sst.nc`, the AMIP mid-month SST on the PCMDI 1° grid that ships with the cBottle model files
    (SHA-256 `388d06b4…`). It is the base SST of the July runs and of the patch experiments.
  - `ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc`, the AIMIP Phase 1 forcing file (monthly SST, sea ice and
    land-sea mask at 0.25°) distributed by the AIMIP project (https://github.com/ai2cm/AIMIP), SHA-256
    `a52caf37…`. It is the SST forcing of the October runs, the source of the climatological SST of the
    Fletcher and Kushner runs, and its land-sea mask defines the ocean-only mask of the July runs.
  - HadISST (Met Office Hadley Centre), for the El Niño composite of the Fletcher and Kushner runs.
- **Reference output for the diagnostics.** The archived AIMIP cBottle output (`aimip` members p1–p5 and
  `aimip-p4k` member p4, monthly) and CMIP6 `amip` / `amip-p4K` output, reduced to climatologies by the stage-2
  pipeline; ERA5 monthly fields for the ENSO regressions. The data-location list gives the server copies.
- **Python environments.** See `env/ENVIRONMENT.md`.

## Paths

The scripts were written for fixed directories on the machines they ran on. Those paths and the account name were
replaced by placeholders; nothing else was changed, except one shortened sentence in the docstring of
`diagnostics/uniform_warming/checkpoint_comparison/spatial_similarity.py`. `AS_RUN_SHA256.txt` lists the SHA-256 of
the original of every file.

| Placeholder | Meaning |
|---|---|
| `$CBOTTLE_DATA` | data directory of the experiment: inputs, runs and products of the patch experiments; the stage-2/3 analysis directory (`$CBOTTLE_DATA/phase2/...`) for the July diagnostics |
| `$CBOTTLE_WORK` | working directory of the uniform-warming runs: `scripts/`, `sst/`, `cache/`, `runs/`, `logs/` for the July runs; `aimip_p4_20261019/` and `ema_20261028/` for the October runs |
| `$CBOTTLE_ARCHIVE` | directory that holds the public model files in `cbottle-1.2/` |
| `$CBOTTLE_VENV`, `$CBOTTLE_PYTHON` | the Python environment / interpreter that has cBottle installed |
| `<user>` | an account name |

In shell scripts these are ordinary environment variables. In Python files and JSON configurations they are
plain text: replace them with real paths before running. In particular, the patch runner only writes below
`runner_core.ALLOWED_PREFIX`, which must be set to the parent directory of the run outputs. Scripts that record a
checksum of their own code (`runner_core.py` in the experiment identity, `run_amip.py` in `run_config.json`) record
a different checksum than in the original runs.

## 1. Uniform warming

### 1a. Control, +4 K, −4 K and ocean-only +4 K (July 2026)

Model: public cBottle-3d 1.2 through earth2studio's `CBottle3D` data source (three experts, EDM Heun sampler,
18 steps, sigma_max 200, ERA5 label). Each sample is one mid-month snapshot, conditioned on the SST of that month,
for every month from 1979-01 to 2014-12 (432 months). Output: one compressed npz per sample on the 0.25° grid
(721 × 1440) with 43 fields under AIMIP variable names (surface fields and `ta`, `ua`, `va`, `zg` on eight pressure
levels), plus per-member global-mean CSV files, logs and, for the three perturbed runs, a `run_config.json` that
records the forcing file, its SHA-256 and the code SHA-256.

| Run | SST | Members (seeds) | Samples |
|---|---|---|---|
| control (`amip_default`) | `amip_midmonth_sst.nc` | 4 (42–45) | 1,728 |
| +4 K (`amip_p4K`) | whole field + 4 K | 4 (42–45) | 1,728 |
| −4 K (`amip_m4K`) | whole field − 4 K, no freezing-point floor | 4 (42–45) | 1,728 |
| ocean-only +4 K (`amip_oceanonly_p4K`) | + 4 K on ocean cells only, land cells unchanged | 1 (42) | 432 |

Order of work (scripts in `forcing/uniform_warming/` and `uniform_warming/control_pm4k_oceanonly/`):

1. Forcing: `make_perturbed_sst.py` writes `sst_p4K.nc` and `sst_m4K.nc` from the base file;
   `extract_mask_0p25.py` → `make_oceanonly_mask.py` → `make_oceanonly_sst.py` write the 1° ocean-only mask and
   `sst_oceanonly_p4K.nc`. See `forcing/README.md`.
2. Control: `python run_amip.py` (defaults: four members, output `runs/amip_default`); `--validate` runs a short
   timing and range check first.
3. +4 K then −4 K: `step11_capacity.sh` (disk and process checks), then `step12_launch.sh`, which starts
   `run_pm4k.sh`. The chain checks the SST files against `forcing/uniform_warming/sst_pinned_sha256.env`, runs
   `run_amip.py --outdir runs/amip_p4K --sst-file sst/sst_p4K.nc --gate-shift 4.0` and then the same for −4 K.
   `step9_adjudicate.py` checks the validation samples before launch.
4. Ocean-only +4 K: `launch_oceanonly.sh` (one member, seed 42).
5. Climatologies: `diagnostics/uniform_warming/compute_clim_oceanonly.py`, set through `CLIM_RUNS`, `CLIM_OUTDIR`,
   `CLIM_RUNTAG` and `CLIM_MEMBERS`, so that despite its name it can be used for all four runs. It writes 1979–2014
   annual climatologies (and seasonal ones for `pr`) per member and for the member mean. This version made the
   ocean-only climatology; the control and ±4 K climatologies were made with earlier versions of the same script
   (`compute_clim.py`), which are not included here.
6. Diagnostics (CPU, `diagnostics/uniform_warming/`; all import `phase2lib.py` from the same directory and read
   reference climatologies from `$CBOTTLE_DATA/phase2/cache/`):
   - `phase3_calibrate.py`: the control run against the archived AIMIP cBottle members p1–p5;
   - `phase3_response.py`: the +4 K response (+4 K minus control, member by member) against the archived
     `aimip-p4k` minus `aimip` response of member p4 and against the CMIP6 multi-model mean `amip-p4K` minus `amip`;
   - `phase3_response_symmetry.py`: the −4 K response and the symmetry residual (+4 K response plus −4 K response);
   - `phase3_oceanonly_response.py`: whole-field versus ocean-only +4 K, split into land and ocean.

`run_amip.py` is the last revision (used for the ocean-only run) and can also run the other three. The revisions
that produced the control run and the ±4 K runs are in `previous_revisions/`; the later revisions add the
perturbed-SST options and their input checks, and then the ocean-only option.

### 1b. Paired control / +4 K with three sets of weights (October 2026)

`uniform_warming/checkpoint_comparison/run_pair.py` runs the upstream cBottle sampling path (NVlabs/cBottle source
on `PYTHONPATH`, commit in `env/ENVIRONMENT.md`) twice per time, once with the AIMIP forcing SST and once with that
SST + 4 K (the offset is added to valid SST values after regridding; cells without SST are filled with 290 K, as
in the upstream AIMIP loader). Both arms of a time share one latent, drawn from a seed fixed per time, so the
difference is a paired response. Times: the 432 mid-month snapshots of 1979–2014 in `times_432.csv`
(`make_times.py`; the hour of day cycles through the eight 3-hourly phases). Saved channels: `tas`, `sst`, `sic`,
`pr`, `pres_msl`, `uas`, `vas`, `skt`, `T850`, `Z500` on the HEALPix level-6 grid, NEST order.

| Weights | Command (run in `$CBOTTLE_WORK/aimip_p4_20261019/`, where the script was in `code/`, with the cBottle source on `PYTHONPATH`) |
|---|---|
| public 1.2 | `python code/run_pair.py --model public --times code/times_432.csv --out runs/public_ai2_432 --batch 8 --check` |
| AIMIP p4 | `python code/run_pair.py --model aimip-p4 --times code/times_432.csv --out runs/aimip_p4_ai2_432 --batch 8 --check` |
| public EMA | `ema/download_ema.sh`, `ema/make_roots.py`, then `ema/launch_stage0.sh` (16-time test runs with the calendar flag of the EMA files as shipped, False, and set to True as in the public weights) and `ema/launch_stage1.sh` (the 432-time run `runs/ema_shipped_432` with the flag as shipped, and its analysis) |

Diagnostics (`diagnostics/uniform_warming/checkpoint_comparison/`): `analyze.py` (land, ocean and box means of
the +4 K `tas` response on a 1° grid, with the land-sea mask of the reference file), `crosscheck.py` (the same
means directly on the HEALPix grid, and per-sample regional means), `paired_ema.py` (EMA minus public, paired by
time, with a bootstrap interval), `diurnal_phase.py` (checks that the diurnal cycle of land `tas` follows local
solar time, used to choose the calendar setting of the EMA weights; `ema/make_raw_fixed_root.py` builds the public
weights with only that setting changed), `postrun_check_ema.sh`, and `spatial_similarity.py` (land mean, spatial
spread, sign and pattern correlation of the three mean land-response maps, with resampling intervals). The
reference file `oceanonly_response_maps_tas.nc` (1° land-sea mask and response maps) is an output of
`phase3_oceanonly_response.py` (section 1a).

## 2. SST patch experiments

### 2a. Patch ensemble (September 2026)

Design (see `sst_patch/runner/INTERFACE.md`):

- Patches: 43 tropical patches (27 Indo-Pacific, 16 Atlantic) at the positions of Fig. 3 of Barsugli et al. (2006),
  digitised in `barsugli2006_fig3_layout.csv`; cosine-squared shape in latitude and longitude, peak amplitude
  ±2 K, ocean cells only (land exactly zero on a fixed 1° ocean mask), on the PCMDI 1° grid. Built by
  `sst_patch/runner/build_patches.py` with `patchlib.py`.
- Extra conditions (`configs/extras_spec_v2.json`, built by `make_extra_conditions.py`): a zero-perturbation
  control, uniform ±2 K over the whole ocean, three patches (IP13, IP04, ATL36) at ±1 K and the sum of two patches
  (IP13 + ATL36) at ±2 K.
- Base state: the 1971–2020 climatology of the AMIP mid-month SST; carrier year 2001; ERA5 label.
- Sampling: for each condition and calendar month, 8 blocks of 4 samples (one in each 6-hour band of the day),
  with seeds that depend on month, block and sample but not on the condition, so all conditions share their latents
  sample by sample. 98 conditions × 12 months × 8 blocks = 9,408 units of 4 samples (37,632 samples).
- Output: 13 fields (`t850`, `tpf`, `t2m`, `rlut`, `rsut`, `rsds`, `z500`, `z200`, `u200`, `msl`, `tcwv`, `sst`,
  `sic`) on the HEALPix nside-64 grid, NEST order, one npz per unit.

Order of work:

1. Inputs: the ocean mask (a NetCDF3 copy of the 1° ocean-only mask of section 1a, same values), the patch files
   (`build_patches.py`), the extra conditions (`make_extra_conditions.py`), the HEALPix geometry
   (`run_worker.py --write-geometry`) and the HEALPix ocean mask (`diagnostics/sst_patch/make_hpx_mask.py`).
2. Run: `launch_workers.py --config configs/main.json` (input audit, dry run, cross-GPU latent check, launch,
   status), with `watch_run.py` and `last_resort_supervisor.py` as watchdogs; `acc_launch_v4.sh` starts all of them.
   The main run was done in two stages, first one block (`n_blocks: 1`), then the full eight blocks in the same run
   directory. The exact commands are under "Server steps" in `sst_patch/runner/README_runner.md`.
3. Replicate: `sst_patch/launch_replicate.sh` repeats the main run with the same code and a second set of seeds
   (`seed_base` 20260922, `time_seed` 20260923 instead of 20260919 / 20260920); the configuration file it used is
   stored with the run output. Its first lines wait for an unrelated job to finish and can be removed.
4. Reduction, analysis and figures (`diagnostics/sst_patch/`): `reduce_runs.py` → `barsugli_analysis.py` →
   `make_figures.py`, driven by `run_stage2_analysis.sh` for the main run and by `run_replicate_analysis.sh` for the
   replicate. The reduction checks that the zero-perturbation condition equals the base condition bit for bit.
   The analysis computes the Barsugli et al. (2006) sensitivity of each scalar (global and regional means of each
   field, by season) to each patch, the additivity of two patches, the dependence on amplitude (±1 K against
   ±2 K) and block-bootstrap standard errors; the figures are the smoothed and unsmoothed sensitivity maps of
   their Figs. 5 and 9. Details: `diagnostics/sst_patch/README_analysis.md`.

Self-tests: `python3 tests/<file>.py` in `sst_patch/runner/` and `diagnostics/sst_patch/` (synthetic runs and
mocks, no GPU). Some test fixtures contain the path placeholders, and the tests were not rerun after the path
replacement.

### 2b. Follow-up patch and band experiments (September 2026)

Fourteen experiments with the same sampling design (12 months × 8 blocks of 4 samples per condition), the same
public weights and the same reduction and analysis code as 2a, each with its own set of conditions (all include the
zero-perturbation control and uniform ±2 K over the whole ocean as references). All used the seeds of the main
ensemble except `E2rep_seedB` (`seed_base` 20260923, `time_seed` 20260924):

| Experiment | Conditions |
|---|---|
| `diag_unifband` | uniform warming and cooling of the tropical ocean (±1 and ±2 K) and of the extratropical ocean (±2 K); the bands meet in a 25–35° cosine taper |
| `E1_extra_bands_v1` | uniform ±2 K over the extratropical ocean, both hemispheres and each hemisphere |
| `E2_extratrop_patches_v1` | extratropical patches, ±2 K |
| `E2rep_seedB` | E2 repeated with a second set of seeds |
| `E3_amp4_v1` | the 43 tropical patches at ±4 K |
| `E4_transition_latitude_sweep` | patches at seven Northern Hemisphere latitudes and four longitudes, ±2 K |
| `E5_pairwise_superposition` | six pairs of patches warmed or cooled together, ±2 K |
| `E6_amplitude_half_K` | IP04, IP13 and ATL36 at ±0.5 K |
| `E7_uniform_tropical_amplitude` | uniform warming and cooling of the tropical ocean at 0.5, 1 and 4 K |
| `E8_transition_latitude_sweep_sh` | the Southern Hemisphere counterpart of E4 |
| `E9_negative_patch_controls` | four patches (XS17, XS16, XN03, IP17) as at ±2 K, masked where the SST can reach freezing, eroded at the coast, and at ±1 K |
| `EA_extratrop_amplitude` | uniform warming and cooling of the extratropical ocean at 0.5, 1 and 4 K |
| `EB_transition_width` | tropical and extratropical bands with a 20–40° taper instead of 25–35° |
| `EC_uniform_amplitude` | uniform warming and cooling of the whole ocean at 0.5, 1, 2 and 4 K |

Code (`sst_patch/runner_v18_band/`): these runs used runner version "v18_band", which is identical to
`sst_patch/runner/` except for two files, included here (it also added three tests):

- `runner_core.py`: the configuration may select no patch conditions at all (`conditions.patch_ids: []`).
- `make_extra_conditions.py`: uniform warming over the tropical and the extratropical ocean (25–35° or 20–40°
  cosine taper), and over the extratropical ocean of one hemisphere. This file was extended from experiment to
  experiment; the copy here is the one used by EA, EB and EC, and E9 used a variant with its two control types.

`run_queued_experiment.sh` is the queue driver that ran one experiment package end to end: protection of the
finished runs, a new output directory, checks of the delivered code and of the regenerated condition files, a smoke
run with bit-for-bit control checks, the full run, the reduction and analysis with the code in
`diagnostics/sst_patch/`, and a table of readings. E1 and E3–E9 recorded this revision's checksum in their logs, and
EA, EB and EC were started through small wrapper scripts around the same staged driver; E2 ran with an earlier
revision, `E2rep_seedB` with its own launch script and `diag_unifband` with a single-experiment predecessor of the
driver, none of which are included. The driver expects a staging directory that holds the
runner, the per-experiment packages (condition specification and run configurations) and the analysis scripts;
that directory and a copy of the code each run used are stored with the run outputs.

### 2c. Tropical warming patterns and ENSO (October–November 2026)

**Fletcher and Kushner (2011) patterns** (`sst_patch/enso_tropical/fk2011/`, run on the GPU workstation of 1b with
the same cBottle source and the public weights):

- Forcing (`make_forcing.py`): the composite of the five warmest December–February El Niño episodes of 1950–2001
  in HadISST; only the positive anomalies inside the tropical Pacific box TPO (15°S–15°N, 172°E–285°E) and the
  tropical Indian Ocean box TIO (30°S–30°N, 40°E–120°E) are kept. The TIO pattern is scaled so that its
  area-integrated forcing is 30% of that of TPO, as in Fletcher and Kushner (2011); TIP is TPO + TIO. The patterns
  are added to a monthly climatological SST (the AIMIP forcing averaged over 1979–2014); land is never perturbed.
  `forcing_variants.py` shows how other reconstruction choices change the TIO / TPO ratio.
- Runs (`run_fk.py`): 472 times in January–February 2001 (59 days × 8 three-hourly times, `times_fk.csv`), each
  sampled under the control SST and the TPO, TIO and TIP patterns with one shared latent; saved channels: geopotential
  height at eight levels, zonal wind at four levels, mean sea-level pressure, OLR, precipitation and 2 m
  temperature. `check_plot.py` maps the SST condition the model received.
- Analysis and figures: `analyze_fk.py` and `plot_fk.py` are the versions fixed before the main run;
  `analyze_fk_final.py` and `plot_fk_final.py` are the versions that made the comparison figure with Figs. 3 and 5
  of Fletcher and Kushner (2011) (their docstrings list the changes). `precip_sig.py` and `plot_precip.py` make the
  tropical precipitation-response figure next to their Fig. 2. The figure scripts place crops of the published
  figures next to the cBottle panels; those crops are not included.

**ENSO regressions in the archived AIMIP output** (`sst_patch/enso_tropical/enso_regression/`, CPU only, no new
model runs): `fetch.py` downloads the monthly `tas` and `psl` of the archived AIMIP cBottle-1.3 members p1–p5 and
ERA5 monthly fields from the AIMIP object store; `analyze_enso.py` regresses them on the Niño-3.4 index of
`enso_index.py` and compares the regression error in 2015–2024 with that in earlier periods of the same length.
It needs healpy. Its `--prereg` argument only records the checksum of the analysis-plan file used at the time.

## Reference

Barsugli, J. J., S.-I. Shin and P. D. Sardeshmukh (2006). Sensitivity of global warming to the pattern of tropical
ocean warming. Climate Dynamics, 27, 483–492. https://doi.org/10.1007/s00382-006-0143-7

Fletcher, C. G. and P. J. Kushner (2011). The role of linear interference in the annular mode response to tropical
SST forcing. J. Climate, 24, 778–794. https://doi.org/10.1175/2010JCLI3735.1

## Licence

MIT (see `LICENSE`) for the code in this repository, with two exceptions taken from the AIMIP repository
(https://github.com/ai2cm/AIMIP, Apache License 2.0): `sst_patch/enso_tropical/enso_regression/enso_index.py`
(an unmodified copy of `evaluations/notebooks/enso_index.py` at commit 1d667b2) and the function
`healpix_conservative_weights` in `analyze_enso.py`, as marked in that file. The text of the Apache License 2.0
that covers them is in `LICENSES/AIMIP-Apache-2.0.txt`. cBottle itself is distributed by NVIDIA under the Apache
License 2.0 and is not included.
