"""Fletcher & Kushner (2011) experiment with the public cBottle weights: control, TPO, TIO and TIP arms.

Run on env-cess with PYTHONPATH pointing at the upstream cBottle src (commit 83e856a):
  PYTHONPATH=$A/src/cBottle/src $CBOTTLE_PYTHON code/run_fk.py --times code/times_fk.csv \
      --forcing data/fk_forcing.npz --sst-clim data/sst_clim_1979_2014.nc --out runs/main

Per batch of times:
  * four datasets share one AI2-type SST loader that reads the climatological SST file (control arm);
    the TPO / TIO / TIP arms add the F&K warm pattern (0.25 degree, regridded by the loader's own regridder);
    land cells stay NaN in the loader and are filled with 290 K by the dataset, so land is never perturbed;
  * one latent per time from torch.Generator(cuda).manual_seed(seed); the same latent for all four arms;
  * model._sample_with_latents (NVIDIA's call; 18 Heun levels, sigma 200 -> 0.02, bf16 default);
  * saves selected channels (HEALPix level 6, NEST order, physical units) for every arm.
--check (first batch): in each warm arm minus control, only one condition channel changes, no value decreases,
and the change summed over pixels equals the regridded pattern summed over the control's ocean pixels.
Resumable: existing batch files are skipped; a directory written with other inputs is refused.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

SEL = ["Z1000", "Z850", "Z700", "Z500", "Z300", "Z200", "Z50", "Z10",
       "U850", "U200", "U50", "U10", "pres_msl", "rlut", "pr", "tas"]
ARMS = [("ctrl", None), ("tpo", "tpo"), ("tio", "tio"), ("tip", "tip")]
SST_MEAN, SST_SCALE, SST_FILL = 287.6897, 15.5862, 290.0


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", required=True)
    ap.add_argument("--forcing", required=True)
    ap.add_argument("--sst-clim", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--public-root", default="$CBOTTLE_ARCHIVE/cbottle-1.2")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    for p in (args.times, args.forcing, args.sst_clim):
        if not os.path.isfile(p):
            sys.exit(f"missing input: {p}")
    os.environ["AIMIP_1ST_MONTH_SST"] = os.path.abspath(args.sst_clim)   # read by cbottle.config at import
    os.makedirs(args.out, exist_ok=True)

    with open(args.times) as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]

    names = ["training-state-000512000.checkpoint", "training-state-002048000.checkpoint",
             "training-state-009856000.checkpoint"]
    ckpts = [os.path.join(args.public_root, "cBottle-3d", n) for n in names]
    ident = {"times": sha256(args.times), "forcing": sha256(args.forcing), "sst_clim": sha256(args.sst_clim),
             "script": sha256(os.path.abspath(__file__)), "limit": args.limit, "batch": args.batch,
             "checkpoints": [sha256(p) for p in ckpts]}
    run_id = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    man_path = os.path.join(args.out, "manifest.json")
    if os.path.exists(man_path):
        with open(man_path) as fh:
            if json.load(fh).get("run_id") != run_id:
                sys.exit(f"{args.out} holds a run with different inputs; refusing to mix")

    import torch
    import pandas as pd
    import cbottle
    import cbottle.inference
    from cbottle.datasets import dataset_3d
    from cbottle.datasets.dataset_3d import VARIABLE_CONFIGS

    model = cbottle.inference.load("cbottle-3d-moe", root=args.public_root)
    batch_info = model.coords.batch_info
    variables = dataset_3d.guess_variable_config(batch_info.channels)
    sel = [c for c in SEL if c in batch_info.channels]
    if sel != SEL:
        sys.exit(f"channels missing: {sorted(set(SEL) - set(sel))}")
    sel_idx = [list(batch_info.channels).index(c) for c in sel]

    fz = np.load(args.forcing)
    base_cls = dataset_3d.AImip_SSTLoader
    shared = {}

    def loader_cls(key):
        class ArmLoader:
            def __init__(self, target_grid=None, sst_offset=0.0):
                if "base" not in shared:
                    shared["base"] = base_cls(target_grid, sst_offset=0.0)
                self.base = shared["base"]
                if key is None:
                    self.field = None
                else:
                    if key not in shared:
                        ll = np.nan_to_num(fz[f"anom025_{key}"].astype("f8"))   # float64: the regridder's dtype
                        shared[key] = self.base.regrid(torch.from_numpy(ll)).double()
                    self.field = shared[key]

            async def sel_time(self, times):
                regd = self.base.regrid(self.base.interp(times))
                if self.field is not None:
                    regd = regd + self.field.to(regd.dtype)
                return {("tosbcs", -1): regd}
        return ArmLoader

    times = pd.DatetimeIndex([r["time"] for r in rows])
    seeds = [int(r["seed"]) for r in rows]

    def make_ds():
        ds = dataset_3d.get_dataset(rank=0, world_size=1, split="", dataset="amip", sst_input=True,
                                    infinite=False, shuffle=False,
                                    variable_config=VARIABLE_CONFIGS[variables], sst_offset=0.0)
        ds.set_times(times)
        ds.infinite = False
        ds.batch_info = batch_info
        return ds

    datasets = []
    for name, key in ARMS:
        cls = loader_cls(key)
        dataset_3d.AImip_SSTLoader = cls
        dataset_3d.AmipSSTLoader = cls
        datasets.append(make_ds())
    dataset_3d.AImip_SSTLoader = base_cls
    loaders = [torch.utils.data.DataLoader(d, batch_size=args.batch, drop_last=False) for d in datasets]

    manifest = {
        "run_id": run_id, "identity": ident,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
        "cbottle_file": cbottle.__file__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "checkpoints": ckpts, "variable_config": variables, "channels": list(batch_info.channels),
        "saved_channels": sel, "arms": [a for a, _ in ARMS], "n_times": len(rows),
        "sampler": {"sigma_min": model.sigma_min, "sigma_max": model.sigma_max, "num_steps": model.num_steps,
                    "time_stepper": model.time_stepper, "sigma_thresholds": list(model.net.sigma_thresholds)},
        "latent_rule": "per time: torch.Generator(cuda).manual_seed(seed); randn(C,1,npix); same latent all arms",
    }
    if os.path.exists(man_path):
        with open(os.path.join(args.out, "resumes.log"), "a") as fh:
            fh.write(f"{manifest['started_utc']} resumed\n")
    else:
        with open(man_path, "w") as fh:
            json.dump(manifest, fh, indent=1, default=str)

    checks, t_start, n_done = [], time.time(), 0
    C, npix = model.net.img_channels, model.net.domain.numel()
    for b, batches in enumerate(zip(*loaders)):
        fn = os.path.join(args.out, f"batch_{b:04d}.npz")
        bsz = batches[0]["target"].shape[0]
        bseeds = seeds[n_done: n_done + bsz]
        ts = batches[0]["timestamp"].numpy()
        if any(not np.array_equal(ts, x["timestamp"].numpy()) for x in batches[1:]):
            sys.exit("arms out of step")
        if os.path.exists(fn):
            n_done += bsz
            continue
        if args.check and b == 0:
            cc = batches[0]["condition"].double()
            for (name, key), x in zip(ARMS[1:], batches[1:]):
                d = x["condition"].double() - cc
                chans = [c for c in range(d.shape[1]) if bool((d[:, c].abs() > 1e-7).any())]
                rec = {"arm": name, "condition_shape": list(d.shape), "changed_channels": chans,
                       "min_change_scaled_K": float(d.min() * SST_SCALE)}
                if len(chans) == 1:
                    c = chans[0]
                    got = (d[:, c] * SST_SCALE).flatten(1).sum(1)
                    # expected, in the loader's own pixel order: pattern summed where the control SST is finite
                    base = shared["base"]
                    exp = []
                    for t in times[n_done: n_done + bsz]:
                        reg_c = base.regrid(base.interp(t)).reshape(-1)
                        exp.append(float((shared[key].reshape(-1) * torch.isfinite(reg_c).to(torch.float64)).sum()))
                    exp = torch.tensor(exp, dtype=torch.float64)
                    rec.update({"sum_change_K": got.tolist(), "sum_expected_K": exp.tolist(),
                                "max_rel_diff": float(((got - exp).abs() / exp.abs()).max()),
                                "max_change_K": float(d[:, c].max() * SST_SCALE),
                                "max_pattern_K": float(shared[key].max())})
                    np.save(os.path.join(args.out, f"check_condition_change_{name}.npy"),
                            (d[0, c] * SST_SCALE).reshape(-1).numpy())
                checks.append(rec)
            print(json.dumps(checks, indent=1), flush=True)
        lat = torch.stack([torch.randn((C, model.time_length, npix),
                                       generator=torch.Generator(device="cuda").manual_seed(s), device="cuda")
                           for s in bseeds])
        t0 = time.time()
        outs = {}
        for (name, _), x in zip(ARMS, batches):
            o, _ = model._sample_with_latents(x, pre_generated_latents=lat)
            outs[name] = o[:, sel_idx, 0, :].float().cpu().numpy()
            if not np.isfinite(outs[name]).all():
                sys.exit(f"non-finite output in batch {b}, arm {name}")
        torch.cuda.synchronize()
        dt = time.time() - t0
        np.savez(fn + ".tmp.npz", timestamp=ts, seeds=np.array(bseeds), channels=np.array(sel), **outs)
        os.replace(fn + ".tmp.npz", fn)
        n_done += bsz
        zi = sel.index("Z500")
        print(f"batch {b} n={bsz} {dt:.1f}s ({dt / bsz / len(ARMS):.2f}s/sample) "
              f"Z500_ctrl_mean={outs['ctrl'][:, zi].mean():.1f} "
              f"Z500_tpo_minus_ctrl={(outs['tpo'][:, zi] - outs['ctrl'][:, zi]).mean():+.2f}", flush=True)

    summary = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_done": n_done,
               "wall_s": round(time.time() - t_start, 1), "checks": checks}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print("DONE", json.dumps({k: summary[k] for k in ("finished_utc", "n_done", "wall_s")}))


if __name__ == "__main__":
    main()
