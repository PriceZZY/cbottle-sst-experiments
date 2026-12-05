"""Checklist step 9 — adjudicate the final validation batches from
machine-readable evidence only (AUDIT_REPORT.md step 9 criteria).

Exit 0 = all criteria met; exit 1 = any violation (do not launch).
"""
import hashlib
import json
import sys

PHASE3 = "$CBOTTLE_WORK"
PIN = {"p4K": "cea6cc47f058ac189a14b2a4faca9c46a51928afd95e47590a888472a750ff6f",
       "m4K": "d9ba3587513360a783295faa4e3df152b86bc6e9dfb6901a1a82f0d2aff7d55a"}
EXPECT_MONTHS = sorted(["197901", "197907", "200001",
                        "198001", "198002", "198003", "198004"])
fails = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def chk(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {msg}")
    if not cond:
        fails.append(msg)


code_sha = sha256(f"{PHASE3}/scripts/run_amip.py")
# ground truth: live base file hash must equal the constant pinned in
# run_amip.py (B-1) — both are checked against run_config
base_sha_live = sha256(f"{PHASE3}/cache/cbottle/amip_midmonth_sst.nc")
with open(f"{PHASE3}/scripts/run_amip.py") as f:
    drv = f.read()
chk(f'"{base_sha_live[:32]}' in drv.replace("\n    ", "")
    or base_sha_live[:32] in drv,
    f"run_amip.py pins the live base hash {base_sha_live[:16]}...")

# calibration means (frozen amip_default, seed 42): yyyymm,tas,ts,pr,prw,...
calib = {}
with open(f"{PHASE3}/runs/amip_default/gmeans_seed42.csv") as f:
    lines = f.read().splitlines()
assert lines[0].startswith("yyyymm")
hdr = lines[0].split(",")
i_tas, i_ts, i_prw = hdr.index("tas"), hdr.index("ts"), hdr.index("prw")
for ln in lines[1:]:
    p = ln.split(",")
    calib[p[0]] = {"tas": float(p[i_tas]), "ts": float(p[i_ts]),
                   "prw": float(p[i_prw])}

deltas = {}
for side, gate in (("p4K", 4.0), ("m4K", -4.0)):
    with open(f"{PHASE3}/runs/amip_{side}/validate_stats.json") as f:
        rep = json.load(f)
    rc = rep.get("run_config", {})
    est = rep["extrapolation"]
    chk(rep.get("pass") is True, f"{side}: pass=true")
    yms = sorted(s["ym"] for s in rep["samples"])
    chk(yms == EXPECT_MONTHS and len(set(yms)) == 7,
        f"{side}: 7 unique expected months")
    chk(est.get("batch4_ok") is True, f"{side}: direct batch-4 success")
    chk(est.get("fallback_used") is False, f"{side}: no fallback")
    chk(all(s["nonfinite"] == 0 for s in rep["samples"]),
        f"{side}: no non-finite values")
    chk(all(s.get("range_ok") for s in rep["samples"]),
        f"{side}: all samples pass shared gate predicate")
    chk(all("gate_margins" in s and "latent_seed" in s
            for s in rep["samples"]),
        f"{side}: gate margins + latent seeds recorded")
    chk(rc.get("sst_sha256") == PIN[side],
        f"{side}: run_config sst_sha256 == pinned final hash")
    chk(rc.get("sst_base_sha256") == base_sha_live,
        f"{side}: run_config base sha == live pinned base file hash")
    chk(rc.get("perturbation_delta_K") == gate,
        f"{side}: perturbation_delta_K == {gate:+g}")
    chk(rc.get("gate_shift_K") == gate,
        f"{side}: gate_shift_K == {gate:+g}")
    chk(rc.get("freezing_point_policy") == "none_pure_mirror",
        f"{side}: freezing_point_policy == none_pure_mirror")
    chk(rc.get("freezing_point_floor_applied") is False,
        f"{side}: floor_applied == false")
    chk(rc.get("freezing_point_floor_K") is None,
        f"{side}: floor_K == null")
    chk(rc.get("gate_policy") == "outward_only_temperature_family_v2",
        f"{side}: gate_policy v2 (outward-only)")
    chk(rc.get("code_sha256") == code_sha,
        f"{side}: run_config code_sha256 == live run_amip.py sha")
    chk(sha256(f"{PHASE3}/sst/sst_{side}.nc") == PIN[side],
        f"{side}: LIVE sst_{side}.nc sha256 == pinned")
    # wallclock: the frozen protocol gate is the 9.0 h target enforced
    # by validate() itself; the audited point estimate was 18.4 s/sample
    # (~8.8 h). Report both; require the frozen <=9.0 h gate.
    chk(est.get("est_wallclock_batch4_h", 99) <= 9.0,
        f"{side}: batch-4 {est.get('batch4_per_sample_s')}s/sample -> "
        f"{est.get('est_wallclock_batch4_h')} h within the frozen 9.0 h "
        f"wallclock target (audited estimate 18.4 s -> 8.82 h)")
    chk(est.get("est_total_storage_GB", 999) <= 300,
        f"{side}: projected storage {est.get('est_total_storage_GB')} GB "
        "<= 300 GB budget")
    # paired deltas vs calibration (same seed 42, same latent)
    d = {"tas": [], "ts": [], "prw": []}
    for s in rep["samples"]:
        c = calib[s["ym"]]
        d["tas"].append(s["tas_mean"] - c["tas"])
        d["ts"].append(s["ts_mean"] - c["ts"])
        d["prw"].append(s["prw_mean"] - c["prw"])
    deltas[side] = d
    sign = 1.0 if side == "p4K" else -1.0
    for var in ("tas", "ts", "prw"):
        vals = d[var]
        chk(all(v * sign > 0 for v in vals),
            f"{side}: every {var} delta has sign {sign:+g} "
            f"(min|max = {min(vals):+.3f}|{max(vals):+.3f})")
        mean_abs = sum(abs(v) for v in vals) / len(vals)
        lo, hi = (1.5, 2.7) if var in ("tas", "ts") else (1.5, 3.2)
        chk(lo <= mean_abs <= hi,
            f"{side}: mean |d{var}| = {mean_abs:.3f} in [{lo},{hi}]")
        print(f"    {side} d{var}: " +
              " ".join(f"{v:+.3f}" for v in vals))

# side-magnitude mismatch: abs(|mp|-|mm|) / ((|mp|+|mm|)/2)
for var, thresh in (("tas", 0.15), ("ts", 0.15), ("prw", 0.10)):
    mp = sum(abs(v) for v in deltas["p4K"][var]) / len(deltas["p4K"][var])
    mm = sum(abs(v) for v in deltas["m4K"][var]) / len(deltas["m4K"][var])
    mismatch = abs(mp - mm) / ((mp + mm) / 2)
    chk(mismatch <= thresh,
        f"side mismatch {var}: {mismatch:.4f} <= {thresh} "
        f"(|p|={mp:.3f}, |m|={mm:.3f})")

print()
if fails:
    print(f"STEP9 FAIL: {len(fails)} criterion/criteria violated")
    sys.exit(1)
print("STEP9 PASS: all validation-adjudication criteria met")
