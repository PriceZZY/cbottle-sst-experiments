"""Paired control / +offset snapshots through NVIDIA's upstream cBottle sampling path.

Run on env-cess with PYTHONPATH pointing at the upstream cBottle src (commit 83e856a), e.g.
  PYTHONPATH=$W/src/cBottle/src $CBOTTLE_PYTHON run_pair.py --model aimip-p4 --times times_432.csv --out $W/runs/aimip_p4

What it does, per batch of times:
  * builds the upstream "amip" dataset twice (offset 0 and +offset); the SST loader is the AI2 one
    (AImip_SSTLoader: offset added to finite SST after regridding, NaN cells filled with 290 K later);
    for the public weights the loader class is swapped to the same AI2 loader so only the weights differ;
  * draws one latent per time from torch.Generator(seed) and uses it for both arms (paired);
  * calls model._sample_with_latents (NVIDIA's call, bf16 default, 18 Heun steps, sigma 200 -> 0.02);
  * saves selected output channels (HEALPix level 6, NEST order, physical units) for both arms.
Checks (--check): checkpoint format/channels before loading, SST-condition arithmetic, expert call counts.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zipfile

import numpy as np

W = os.path.expanduser("$CBOTTLE_WORK/aimip_p4_20261019")
SEL = ["tas", "sst", "sic", "pr", "pres_msl", "uas", "vas", "skt", "T850", "Z500"]
SST_MEAN, SST_SCALE, SST_FILL = 287.6897, 15.5862, 290.0


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def static_checkpoint_facts(paths):
    """Read only the JSON members of each checkpoint zip (no unpickling)."""
    facts = []
    for p in paths:
        with zipfile.ZipFile(p) as z:
            names = sorted(z.namelist())
            meta = json.loads(z.read("metadata.json")) if "metadata.json" in names else None
            model = json.loads(z.read("model.json")) if "model.json" in names else None
            binfo = json.loads(z.read("batch_info.json")) if "batch_info.json" in names else None
        facts.append({"path": p, "members": names, "metadata": meta, "model": model,
                      "channels": (binfo or {}).get("channels"),
                      "n_center": len((binfo or {}).get("center") or []),
                      "n_scales": len((binfo or {}).get("scales") or []),
                      "scales_ok": bool(binfo and binfo.get("scales") and all(
                          np.isfinite(s) and s > 0 for s in binfo["scales"]))})
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["aimip-p4", "public"], required=True)
    ap.add_argument("--offset", type=float, default=4.0)
    ap.add_argument("--times", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--aimip-root", default=os.path.join(W, "weights"))
    ap.add_argument("--public-root", default="$CBOTTLE_ARCHIVE/cbottle-1.2")
    ap.add_argument("--ai2-sst", default=os.path.join(W, "forcing", "ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.ai2_sst):
        sys.exit(f"AI2 SST file missing: {args.ai2_sst} (refusing: the loader would try to download)")
    os.environ["AIMIP_1ST_MONTH_SST"] = args.ai2_sst  # read by cbottle.config at import time
    os.makedirs(args.out, exist_ok=True)

    if args.model == "aimip-p4":
        names = ["training-state-000640000.checkpoint", "training-state-002176000.checkpoint",
                 "training-state-009728000.checkpoint"]
        ckpts = [os.path.join(args.aimip_root, "aimip_v3", n) for n in names]
        load_name, root = "cbottle-3d-moe-aimip-p4", args.aimip_root
    else:
        names = ["training-state-000512000.checkpoint", "training-state-002048000.checkpoint",
                 "training-state-009856000.checkpoint"]
        ckpts = [os.path.join(args.public_root, "cBottle-3d", n) for n in names]
        load_name, root = "cbottle-3d-moe", args.public_root

    facts = static_checkpoint_facts(ckpts)
    for f in facts:
        if f["metadata"] is None:
            sys.exit(f"{f['path']}: no metadata.json -> old format would unpickle with weights_only=False; refusing")
    chans = [f["channels"] for f in facts]
    if any(c != chans[0] for c in chans):
        sys.exit("experts disagree on channel lists; refusing")

    with open(args.times) as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]

    import torch
    import pandas as pd
    import cbottle
    import cbottle.inference
    from cbottle.datasets import dataset_3d
    from cbottle.datasets.dataset_3d import VARIABLE_CONFIGS

    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv, "model": args.model, "load_name": load_name, "offset_K": args.offset,
        "cbottle_file": cbottle.__file__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoints": [{"path": p, "sha256": sha256(p)} for p in ckpts],
        "checkpoint_static": facts,
        "ai2_sst": {"path": args.ai2_sst, "sha256": sha256(args.ai2_sst)},
        "times_file": {"path": args.times, "sha256": sha256(args.times), "n_used": len(rows)},
        "latent_rule": "per time: torch.Generator(cuda).manual_seed(seed from times file); randn(C,1,npix); same latent both arms",
        "this_script_sha256": sha256(os.path.abspath(__file__)),
    }

    model = cbottle.inference.load(load_name, root=root)
    batch_info = model.coords.batch_info
    variables = dataset_3d.guess_variable_config(batch_info.channels)
    if variables != "aimip":
        # Same AI2 SST product for the public weights, so only the weights differ between runs.
        dataset_3d.AmipSSTLoader = dataset_3d.AImip_SSTLoader
    manifest.update({
        "variable_config": variables, "n_channels": len(batch_info.channels),
        "channels": list(batch_info.channels),
        "sampler": {"sigma_min": model.sigma_min, "sigma_max": model.sigma_max,
                    "num_steps": model.num_steps, "time_stepper": model.time_stepper,
                    "sigma_thresholds": list(model.net.sigma_thresholds), "bf16": True},
    })
    sel = [c for c in SEL if c in batch_info.channels]
    sel_idx = [list(batch_info.channels).index(c) for c in sel]
    manifest["saved_channels"] = sel

    times = pd.DatetimeIndex([r["time"] for r in rows])
    seeds = [int(r["seed"]) for r in rows]

    def make_ds(offset):
        ds = dataset_3d.get_dataset(rank=0, world_size=1, split="", dataset="amip", sst_input=True,
                                    infinite=False, shuffle=False,
                                    variable_config=VARIABLE_CONFIGS[variables], sst_offset=offset)
        ds.set_times(times)
        ds.infinite = False
        ds.batch_info = batch_info
        return ds

    loaders = [torch.utils.data.DataLoader(make_ds(o), batch_size=args.batch, drop_last=False)
               for o in (0.0, args.offset)]
    manifest["sst_loader_class"] = dataset_3d.AmipSSTLoader.__name__ if variables != "aimip" else "AImip_SSTLoader"
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, default=str)

    calls = [0] * len(model.net.experts)
    hooks = []
    if args.check:
        for i, e in enumerate(model.net.experts):
            hooks.append(e.register_forward_pre_hook(lambda m, a, i=i: calls.__setitem__(i, calls[i] + 1)))

    checks, t_start, n_done = [], time.time(), 0
    C, npix = model.net.img_channels, model.net.domain.numel()
    for b, (bc, bw) in enumerate(zip(*loaders)):
        fn = os.path.join(args.out, f"batch_{b:04d}.npz")
        bsz = bc["target"].shape[0]
        bseeds = seeds[n_done: n_done + bsz]
        if not np.array_equal(bc["timestamp"].numpy(), bw["timestamp"].numpy()):
            sys.exit("arms out of step")
        if os.path.exists(fn):
            n_done += bsz
            continue
        if args.check and b == 0:
            cc, cw = bc["condition"].double().flatten(1), bw["condition"].double().flatten(1)
            d = (cw - cc).numpy()
            changed = np.abs(d) > 1e-4
            fillv = (SST_FILL - SST_MEAN) / SST_SCALE
            checks.append({
                "expected_shift": args.offset / SST_SCALE,
                "shift_on_changed_min": float(d[changed].min()) if changed.any() else None,
                "shift_on_changed_max": float(d[changed].max()) if changed.any() else None,
                "n_changed_per_sample": changed.sum(1).tolist(),
                "unchanged_values_near_fill": int(np.isclose(cc.numpy()[~changed], fillv, atol=1e-4).sum()),
                "n_unchanged_total": int((~changed).sum()),
                "condition_all_finite": bool(np.isfinite(cc.numpy()).all() and np.isfinite(cw.numpy()).all()),
            })
        g_lat = []
        for s in bseeds:
            g = torch.Generator(device="cuda").manual_seed(s)
            g_lat.append(torch.randn((C, model.time_length, npix), generator=g, device="cuda"))
        lat = torch.stack(g_lat)
        t0 = time.time()
        calls_before = list(calls)
        out_c, coords = model._sample_with_latents(bc, pre_generated_latents=lat)
        calls_c = [a - b_ for a, b_ in zip(calls, calls_before)]
        out_w, _ = model._sample_with_latents(bw, pre_generated_latents=lat)
        torch.cuda.synchronize()
        dt_s = time.time() - t0
        oc = out_c[:, sel_idx, 0, :].float().cpu().numpy()
        ow = out_w[:, sel_idx, 0, :].float().cpu().numpy()
        if not (np.isfinite(oc).all() and np.isfinite(ow).all()):
            sys.exit(f"non-finite output in batch {b}")
        np.savez(fn + ".tmp.npz", ctrl=oc, warm=ow, timestamp=bc["timestamp"].numpy(),
                 seeds=np.array(bseeds), channels=np.array(sel))
        os.replace(fn + ".tmp.npz", fn)
        n_done += bsz
        if args.check:
            checks.append({"batch": b, "expert_calls_ctrl_arm": calls_c})
        ti = sel.index("tas")
        print(f"batch {b} n={bsz} {dt_s:.1f}s ({dt_s / bsz / 2:.2f}s/sample) "
              f"tas_ctrl_mean={oc[:, ti].mean():.2f} tas_resp_mean={(ow[:, ti] - oc[:, ti]).mean():+.3f}",
              flush=True)

    summary = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_done": n_done,
               "wall_s": round(time.time() - t_start, 1), "checks": checks}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary)[:2000])


if __name__ == "__main__":
    main()
