# Software environments

The experiments ran on four machines with three different cBottle installations. This file records what each
experiment used, as far as it was recorded at run time. "Unknown" means the information was not recorded in the
run records kept with this code.

## cBottle

- Upstream code: https://github.com/NVlabs/cBottle (Apache License 2.0). It is not included in this repository.
- Model weights (not included):
  - Public cBottle-3d checkpoints, version 1.2 (`training-state-000512000/002048000/009856000.checkpoint`), together
    with the SST file `amip_midmonth_sst.nc` that ships with them. earth2studio's `CBottle3D` data source downloads
    them from NVIDIA NGC on first use. Files with the same names are also published on Hugging Face
    (`nvidia/cbottle`); whether those are byte-identical to the NGC files was not checked (compare with the
    checksums below).
  - Public EMA checkpoints (`cBottle-3d-ema/ema-checkpoint-*.checkpoint`) from Hugging Face (`nvidia/cbottle`,
    revision `368507e5caefe75721f29aaf408d59482626d0c1`, downloaded 2026-10-28);
    `uniform_warming/checkpoint_comparison/ema/download_ema.sh` downloads them and checks their SHA-256 against
    the values published by Hugging Face.
  - AIMIP "p4" checkpoints (`training-state-000640000/002176000/009728000.checkpoint`), provided by NVIDIA on
    request. They are not publicly downloadable and must not be redistributed.

SHA-256 of the public 1.2 files, as recorded by the runs:

```
0f3c78a49ac331ff5fcb503f282eec02aaa75ad2df5564e2591463dc5dda930f  cBottle-3d/training-state-000512000.checkpoint
a037294f096333a2ab9f4a73778bf5cb5600332698845fc67b6717f33ccf754f  cBottle-3d/training-state-002048000.checkpoint
95894e3e04e10e0e33d807b9605f33180bf1ca6feb1a79ccded23c57c40c97d1  cBottle-3d/training-state-009856000.checkpoint
388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9  amip_midmonth_sst.nc
```

## By experiment

| Experiment | Machine | Python | cBottle code | Other key packages |
|---|---|---|---|---|
| Uniform warming: control, +4 K, −4 K, ocean-only +4 K (July 2026) | local workstation, one NVIDIA RTX 4080 (WSL2) | 3.12 (conda environment) | `cbottle` 2025.5.1 as installed by `earth2studio[cbottle]` 0.11.0; commit unknown on this machine | earth2studio 0.11.0 (`earth2studio.data.CBottle3D`); torch: unknown |
| SST patch ensemble (September 2026) | NVIDIA Brev GPU server ("salamander"), 8 × A100-SXM4-80GB | 3.12.13 (shared virtual environment) | `cbottle` 2025.5.1; commit unknown | earth2studio 0.14.0a0, torch 2.10.0+cu128, numpy 1.26.4, xarray 2026.2.0 |
| Uniform +4 K with three sets of weights (October 2026) | GPU workstation "env-cess", NVIDIA RTX 6000 Ada | 3.12.13 | source checkout of NVlabs/cBottle at commit `83e856a452e5b517791ab17f3c9dddd86a1b9397`, put first on `PYTHONPATH` (the environment also has `cbottle` 2025.5.1 installed through `earth2studio[cbottle]` 0.11.0, pinned there to commit `9250793894f8a9963f6968d62112884869fde3e1`) | torch 2.5.1+cu121, earth2studio 0.11.0, earth2grid 2025.7.1+torch25, numpy 2.5.1, xarray 2026.7.0, scipy 1.18.0, netCDF4 1.7.2 |
| Tropical Pacific / Indian Ocean patterns after Fletcher and Kushner (2011) (November 2026) | GPU workstation "env-cess" | 3.12.13 | as for the October runs (source checkout at `83e856a…` on `PYTHONPATH`) | as for the October runs |
| ENSO regressions of the archived AIMIP output (October 2026; CPU only) | GPU workstation "env-cess" | 3.12.13 (virtual environment on top of the October environment, plus healpy 1.20.1) | not needed | healpy 1.20.1, s3fs for the download |
| Diagnostics of the July runs | CPU analysis server "manabe" | 3.10.12 (virtual environment) | not needed | see `requirements-diagnostics-manabe.txt` |
| Reduction and analysis of the SST patch ensemble and of the follow-up experiments | the GPU server above, same environment | 3.12.13 | not needed | numpy, scipy, matplotlib only |
| Follow-up patch and band experiments (September 2026) | the same GPU server | 3.12.13 (same environment) | as for the patch ensemble | as for the patch ensemble |

Sources: the experiment-identity and environment records written by the runners (`experiment_identity.json`,
per-worker `env_*.json`, `run_config.json`, run `manifest.json`), the `*.dist-info` metadata of the October
environment (full list in `packages-env-cess.txt`), and the package list of the July analysis environment
(`requirements-diagnostics-manabe.txt`).

## Notes

- The July runs used earth2studio's `CBottle3D` wrapper (mixture of three experts, switching at sigma 100 and 10;
  EDM Heun sampler, 18 steps, sigma_max 200).
- The SST patch runner calls the same wrapper but draws one latent per sample instead of one per batch; see
  `sst_patch/runner/INTERFACE.md` section 2 and `sst_patch/runner/README_runner.md` ("Sampling path").
- The October runs call `_sample_with_latents` of the upstream model directly (bf16, 18 Heun steps, sigma
  200 → 0.02, expert thresholds 100 and 10) with one latent per time shared by the control and the +4 K arm.
- The SST patch reduction and analysis code (`diagnostics/sst_patch/`) needs only numpy, scipy and matplotlib; its
  own README states that it was run with numpy 1.26 (Python 3.12) and numpy 2.x (Python 3.14).
