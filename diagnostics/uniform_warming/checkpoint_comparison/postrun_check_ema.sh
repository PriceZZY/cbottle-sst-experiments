#!/usr/bin/env bash
# Read-only post-run check for EMA stage 1 (r2 design-review checklist). Run: ssh env-cess 'bash -s' < postrun_check_ema.sh
set -u
W=$CBOTTLE_WORK/aimip_p4_20261019
E=$CBOTTLE_WORK/ema_20261028
echo "# EMA postrun check $(date -u +%FT%TZ)"
cat "$E/logs/ema.timeline" | tail -n 19
python3 -I - "$W" "$E" <<'PY'
import json, sys, glob, os
import numpy as np
W, E = sys.argv[1], sys.argv[2]
m = json.load(open(f"{E}/runs/ema_shipped_432/manifest.json"))
s = json.load(open(f"{E}/runs/ema_shipped_432/summary.json"))
m0 = json.load(open(f"{W}/runs/public_ai2_432/manifest.json"))
want = {"000512000": "2f094ad198625fec597ddcb8a8444b8ed118e38ab435ad5689da59af86457268", "002048000": "50f69ee240abffaa04fcc83153db091b192748c9489777fdad873362dc3694a9", "009856000": "2c1efa81b05e3a69cbece7a1a1e3c578125359744c04d10df44ae9cb87e0a1f4"}
print("1 files/config:")
print("  checkpoint paths:", [c["path"].split("ema_20261028/")[-1] for c in m["checkpoints"]])
print("  checkpoint sha == HF LFS:", all(c["sha256"] == want[c["path"].split("training-state-")[1][:9]] for c in m["checkpoints"]))
print("  calendar flag / classifier (static model.json):", [ (f["model"].get("calendar_include_legacy_bug"), f["model"].get("enable_classifier")) for f in m["checkpoint_static"]])
print("  script sha same as 10/19:", m["this_script_sha256"] == m0["this_script_sha256"], "| sst sha same:", m["ai2_sst"]["sha256"] == m0["ai2_sst"]["sha256"], "| times sha same:", m["times_file"]["sha256"] == m0["times_file"]["sha256"], "n_used", m["times_file"]["n_used"])
print("  sampler same:", m["sampler"] == m0["sampler"], m["sampler"], "| channels", m["n_channels"], "| sst loader", m["sst_loader_class"], "| saved channels same:", m["saved_channels"] == m0["saved_channels"])
def load(d):
    fs = sorted(glob.glob(os.path.join(d, "batch_*.npz")))
    ts, sd, c, w = [], [], [], []
    for f in fs:
        z = np.load(f); i = list(z["channels"]).index("tas")
        ts.append(z["timestamp"]); sd.append(z["seeds"]); c.append(z["ctrl"][:, i]); w.append(z["warm"][:, i])
    return len(fs), np.concatenate(ts), np.concatenate(sd), np.concatenate(c), np.concatenate(w)
nb, t1, s1, c1, w1 = load(f"{E}/runs/ema_shipped_432")
nb0, t0, s0, c0, w0 = load(f"{W}/runs/public_ai2_432")
print("2 completeness/pairing: batches", nb, "samples", len(t1), "| same timestamps", np.array_equal(t1, t0), "| same seeds", np.array_equal(s1, s0), "| stage-0 dirs separate:", not os.path.samefile(f"{E}/runs/ema_shipped_432", f"{E}/runs/stage0_shipped"))
chk = s["checks"]
c0k = [x for x in chk if "expected_shift" in x][0]
print("3 conditions: expected", round(c0k["expected_shift"], 6), "changed min/max", round(c0k["shift_on_changed_min"], 6), round(c0k["shift_on_changed_max"], 6), "| unchanged near fill", c0k["unchanged_values_near_fill"], "of", c0k["n_unchanged_total"], "| finite", c0k["condition_all_finite"])
calls = [x["expert_calls_ctrl_arm"] for x in chk if "batch" in x]
print("  expert calls per batch: n", len(calls), "all [10,24,36]:", all(cc == [10, 24, 36] for cc in calls))
print("4 outputs: finite", bool(np.isfinite(c1).all() and np.isfinite(w1).all()), "| ctrl not bitwise equal to raw:", not np.array_equal(c1, c0))
a = json.load(open(f"{E}/analysis/main_ema.json"))
print("  ctrl tas global mean K (EMA run):", round(a["runs"]["ema_shipped_432"]["ctrl_tas_global_mean_K"], 3), "| raw:", round(a["runs"]["public_ai2_432"]["ctrl_tas_global_mean_K"], 3))
r = json.load(open(f"{E}/analysis/repro_public_1019.json"))["runs"]["public_ai2_432"]["mean"]["land"]
b = json.load(open(f"{W}/analysis/main_432.json"))["runs"]["public_ai2_432"]["mean"]["land"]
print("5 baseline reproduction:", repr(r), repr(b), "abs diff", abs(r - b), "< 1e-6:", abs(r - b) < 1e-6)
PY
echo "6 reverse diagnostic root (model.json only changed):"; grep -v NVML "$E/logs/rawfixed_root.log"
