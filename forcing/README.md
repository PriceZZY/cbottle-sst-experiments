# SST perturbation fields

## Uniform warming (`uniform_warming/`)

All files are written under `$CBOTTLE_WORK/sst/`. The base file is the AMIP mid-month SST that ships with the
cBottle model files (`amip_midmonth_sst.nc`, variable `tosbcs` in °C, PCMDI 1° grid, 1836 months; SHA-256
`388d06b45aea206c3eda982f7cf7d3020d607ed685874951d5b62dd87a6919b9`, checked by the scripts that read it). The two
SST scripts copy the whole base file, rewrite only the `tosbcs` values, verify the result in a temporary file
before installing it, and add global attributes that record how the file was made.

| Script | Output | What it does |
|---|---|---|
| `make_perturbed_sst.py` | `sst_p4K.nc`, `sst_m4K.nc` | adds +4.0 K and −4.0 K to every value of `tosbcs`; no freezing-point floor (values that fall below 271.35 K are counted and recorded, not changed) |
| `extract_mask_0p25.py` | `aimip_land_sea_mask_0p25.nc` | reads only the `land_sea_mask` variable (0.25° land fraction) of the AIMIP Phase 1 forcing file over HTTP |
| `make_oceanonly_mask.py` | `oceanonly_mask_1deg.nc` | conservative regridding of that land fraction to the 1° `tosbcs` grid; cells with land fraction < 0.5 are ocean |
| `make_oceanonly_sst.py` | `sst_oceanonly_p4K.nc` | adds +4.0 K to `tosbcs` on ocean cells only; land cells keep their original bytes |

`sst_pinned_sha256.env` holds the SHA-256 of the `sst_p4K.nc` and `sst_m4K.nc` files that the runs used;
`uniform_warming/control_pm4k_oceanonly/run_pm4k.sh` reads it from `$CBOTTLE_WORK/sst/`. The SHA-256 of the
ocean-only file that was used (`0065d512744c7aa9e46b48df861c2a259612795addf907e91d85141c4b97ecdc`) is passed on
the command line in `launch_oceanonly.sh`. Files regenerated with these scripts have the same SST values, but their
provenance attributes (creation time, script path) differ, so their checksums differ from the pinned ones: update
both places after regenerating.

The 1° ocean-only mask (SHA-256 `f1a83502e694b26e13d06a9103c99a8763ccb1d872525342d79b5120eebe4aef`, 42,868 ocean
cells) is also the ocean mask of the SST patch ensemble, which uses a NetCDF3 copy of it with the same values.

## SST patch ensemble

The patch fields are built by scripts that live next to the runner, because the runner imports the same
`patchlib.py` and re-derives every input field from the layout and the mask before a launch:

```sh
cd sst_patch/runner
# 43 Barsugli et al. (2006) patches, +2 K and -2 K, ocean cells only
python build_patches.py --layout csv:barsugli2006_fig3_layout.csv --amps 2,-2 \
    --mask <oceanonly_mask_1deg_nc3.nc> --out-dir <patches_barsugli>
# extra conditions: zero, uniform +-2 K over the ocean, IP13/IP04/ATL36 at +-1 K, IP13+ATL36 at +-2 K
python make_extra_conditions.py --spec configs/extras_spec_v2.json \
    --mask <oceanonly_mask_1deg_nc3.nc> --layout-csv barsugli2006_fig3_layout.csv --out-dir <extras_v2>
```

Each field is a NetCDF3 file with one variable `dsst(lat, lon)` (float64, PCMDI 1° grid, exactly zero on land);
`build_patches.py` and `make_extra_conditions.py` also write a manifest with the SHA-256 of every file, which the
run configuration points to. `configs/extras_spec_v1.json` is the first, smaller set of extra conditions (no
ATL36 ±1 K pair), used by the smoke run (`configs/smoke.json`).
