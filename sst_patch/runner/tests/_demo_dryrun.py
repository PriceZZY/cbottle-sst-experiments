import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/private/tmp/glm-work-cbg3-runner-71634/sst_patch")
import numpy as np
from scipy.io import netcdf_file

import patchlib as pl
import runner_core as rc

tmp = Path("/private/tmp/glm-work-cbg3-runner-71634/sst_patch/tests/_tmp_dry")
tmp.mkdir(exist_ok=True)
lat, lon = pl.canonical_grid()
m = np.ones((180, 360))
m[:90, :] = 0.0
with netcdf_file(str(tmp / "mask.nc"), "w") as f:
    f.createDimension("lat", 180)
    f.createDimension("lon", 360)
    v = f.createVariable("lat", "d", ("lat",))
    v[:] = lat
    v = f.createVariable("lon", "d", ("lon",))
    v[:] = lon
    v = f.createVariable("ocean_mask", "d", ("lat", "lon"))
    v[:] = m
files = []
for amp in (2.0, -2.0):
    fld = pl.patch_field(pl.Patch("IP13", -0.1, 164.2, 44.0, 90.0, amp), lat, lon, m)
    fn = "dsst_IP13_A%+gK.nc" % amp
    pl.write_patch_nc(str(tmp / fn), fld, lat, lon)
    files.append({"filename": fn, "sha256": rc.sha256_file(str(tmp / fn)),
                  "patch_id": "IP13", "lat_c": -0.1, "lon_c": 164.2,
                  "dlat_full": 44.0, "dlon_full": 90.0, "amp": amp,
                  "ocean_mean_dsst_K": 0.1})
(tmp / "manifest.json").write_text(json.dumps({"files": files}))
u = subprocess.run([sys.executable,
                    "/private/tmp/glm-work-cbg3-runner-71634/sst_patch/make_uniform.py",
                    "--mask", str(tmp / "mask.nc"), "--amp", "2",
                    "--out", str(tmp / "unif.nc")], capture_output=True, text=True)
sha_u = u.stdout.split("sha256 ")[1].strip()
cfg = {"run_name": "drydemo", "out_root": str(tmp / "out"), "modality": "ERA5",
       "base_state": {"kind": "climatology", "clim_years": [2000, 2001],
                      "carrier_year": 2001},
       "months": [1, 2], "n_blocks": 2, "block_size": 2, "seed_base": 99,
       "variables": ["t850", "tpf"],
       "conditions": {"patch_manifest": str(tmp / "manifest.json"),
                      "patch_ids": ["IP13"], "layout_csv": None,
                      "extra": [{"cond_id": "unif_p2", "kind": "uniform",
                                 "dsst_file": str(tmp / "unif.nc"),
                                 "sha256": sha_u}]},
       "sampler": {"sampler_steps": 18, "sigma_max": 200.0}}
(tmp / "cfg.json").write_text(json.dumps(cfg, indent=2) + "\n")
r = subprocess.run([sys.executable,
                    "/private/tmp/glm-work-cbg3-runner-71634/sst_patch/run_worker.py",
                    "--config", str(tmp / "cfg.json"), "--worker", "1",
                    "--n-workers", "4", "--dry-run"], capture_output=True, text=True)
print(r.stdout, r.stderr)
print("dry-run rc =", r.returncode)
r = subprocess.run([sys.executable,
                    "/private/tmp/glm-work-cbg3-runner-71634/sst_patch/launch_workers.py",
                    "--config", str(tmp / "cfg.json"), "--status"],
                   capture_output=True, text=True)
print("status rc =", r.returncode, "|", (r.stdout + r.stderr).strip())
shutil.rmtree(tmp)
