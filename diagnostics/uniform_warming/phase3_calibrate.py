#!/usr/bin/env python3
"""Phase 3 calibration: self-run (ourrun) climatology vs official cBottle AIMIP archive.

- Regrids ourrun 0.25deg fields to the common 1deg grid with
  phase2lib.latlon_to_1deg (conservative for pr/rlut/rsds/rsut, bilinear for
  state variables -- identical rule to the Phase 2 CMIP6 side).
- Compares per-field global cos-lat means: ourrun 4 members (m01..m04) +
  ens4mean vs official 5 physics members (r1i1p1f1..r1i1p5f1) + ens5mean.
- Writes phase3_ourrun/calibration_table.{csv,json}; figures to
  figs/phase3_calibration/ (tas & pr pair maps on shared colorbar, Phase 2
  render_pair rules; all-variable in_spread summary chart).

M-8 temporal semantics (carried into tiering, table, json meta and figures):
archive fields are calendar-day-weighted MONTHLY MEANS
(cell_methods='time: mean (interval: 1 month; weighted by calendar days)');
ourrun samples are single midmonth solar-conditioned SNAPSHOTS
(temporal_semantics=single_native_midmonth_solar_conditioned_snapshot).
Radiation (rsds/rsut/rlut) -> reference_only; pr/uas/vas -> moderate_reference;
slow fields (tas ts psl prw clivi zg ta ua va) -> main battleground (gated).
"""
import csv
import json
import os
import sys
import time

import numpy as np
import xarray as xr

P2 = "$CBOTTLE_DATA/phase2"
sys.path.insert(0, os.path.join(P2, "scripts"))
import phase2lib as p2l  # noqa: E402

OUR = os.path.join(P2, "phase3_ourrun")
OFF = os.path.join(P2, "cache", "cbottle")
FIGD = os.path.join(P2, "figs", "phase3_calibration")
os.makedirs(FIGD, exist_ok=True)

SURF = ["tas", "ts", "psl", "prw", "clivi", "pr", "rlut", "rsds", "rsut", "uas", "vas"]
LEVS = [1000, 850, 700, 500, 300, 200, 50, 10]
LEV_BASES = ["ta", "ua", "va", "zg"]
OUR_MEMBERS = ["m01", "m02", "m03", "m04"]
OFF_MEMBERS = ["r1i1p1f1", "r1i1p2f1", "r1i1p3f1", "r1i1p4f1", "r1i1p5f1"]

GATE_RATIO = 1.5  # main-tier gate: in_spread OR |dmean|/spread < 1.5

TIER = {}
for _v in ["tas", "ts", "psl", "prw", "clivi", "ta", "ua", "va", "zg"]:
    TIER[_v] = ("main",
                "slow field: snapshot-vs-monthly-mean effect small (M-8 LOW); "
                "calibration main battleground, gated")
for _v in ["uas", "vas"]:
    TIER[_v] = ("moderate_reference",
                "near-surface wind has a diurnal component; 432 snapshots average "
                "much of it out but residual bias possible (M-8 MODERATE); not gated")
TIER["pr"] = ("moderate_reference",
              "precipitation has a diurnal cycle; snapshot climatology may retain "
              "residual diurnal aliasing (M-8 MODERATE); not gated")
for _v in ["rsds", "rsut", "rlut"]:
    TIER[_v] = ("reference_only",
                "radiation: single solar-conditioned snapshot vs calendar-day-weighted "
                "monthly mean differ SYSTEMATICALLY (insolation/diurnal aliasing, M-8); "
                "reference only, never gated")


def fields():
    out = [(v, None) for v in SURF]
    for b in LEV_BASES:
        for l in LEVS:
            out.append((b, l))
    return out


def our_path(mem, base, lev):
    n = (f"ourrun_{mem}_{base}_clim.nc" if lev is None
         else f"ourrun_{mem}_{base}_{lev}_clim.nc")
    return os.path.join(OUR, n)


def off_path(mem, base, lev):
    n = (f"cbottle_aimip_{mem}_{base}_clim_1deg.nc" if lev is None
         else f"cbottle_aimip_{mem}_{base}_{lev}hPa_clim_1deg.nc")
    return os.path.join(OFF, n)


def wdiff_stats(a_da, b_da):
    """cos-lat-weighted RMSE + centered pattern correlation on the 1deg grid."""
    a = np.asarray(a_da.values, dtype="float64")
    b = np.asarray(b_da.values, dtype="float64")
    lat = np.asarray(a_da["lat"].values, dtype="float64")
    w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, a.shape[1]))
    m = np.isfinite(a) & np.isfinite(b)
    w = np.where(m, w2, 0.0)
    sw = w.sum()
    if sw <= 0:
        return float("nan"), float("nan")
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    am = (w * a0).sum() / sw
    bm = (w * b0).sum() / sw
    d = np.where(m, a - b, 0.0)
    rmse = float(np.sqrt((w * d * d).sum() / sw))
    aa = np.where(m, a - am, 0.0)
    bb = np.where(m, b - bm, 0.0)
    va = (w * aa * aa).sum() / sw
    vb = (w * bb * bb).sum() / sw
    corr = float(((w * aa * bb).sum() / sw) / np.sqrt(va * vb)) if va > 0 and vb > 0 else float("nan")
    return rmse, corr


# ---------------------------------------------------------------- pre-scan
errors = []
units_map = {}
for base, lev in fields():
    for mem in OUR_MEMBERS + ["ens4mean"]:
        f = our_path(mem, base, lev)
        if not os.path.exists(f):
            errors.append("missing " + f)
    for mem in OFF_MEMBERS + ["ens5mean"]:
        f = off_path(mem, base, lev)
        if not os.path.exists(f):
            errors.append("missing " + f)
    if errors:
        continue
    with xr.open_dataset(our_path("ens4mean", base, lev)) as d1, \
         xr.open_dataset(off_path("ens5mean", base, lev)) as d2:
        u1 = d1[base].attrs.get("units")
        u2 = d2[base].attrs.get("units")
        units_map[(base, lev)] = (u1, u2)
        # ourrun units may carry a parenthetical caveat, e.g. ts:
        # 'K (SST proxy, ocean-only contract; ...)' -- physical unit identical
        u1c = (u1 or "").split(" (")[0].strip()
        u2c = (u2 or "").split(" (")[0].strip()
        if u1c != u2c:
            errors.append(f"units mismatch {base} lev={lev}: ourrun={u1!r} official={u2!r}")
if errors:
    print("PRESCAN FAIL:")
    for e in errors:
        print("  ", e)
    sys.exit(2)
print(f"prescan OK: {len(fields())} fields x 11 files present, units match", flush=True)

# grab semantics attrs once for provenance
with xr.open_dataset(our_path("ens4mean", "tas", None)) as _d:
    OUR_SEMANTICS = {k: str(_d.attrs.get(k)) for k in
                     ("temporal_semantics", "monthly_mean_verified", "temporal_caveat",
                      "climatology_period", "grid")}
with xr.open_dataset(off_path("ens5mean", "tas", None)) as _d:
    OFF_ATTRS = {k: str(_d.attrs.get(k)) for k in
                 ("source_id", "experiment_id", "climatology_period", "regrid_method")}

# ---------------------------------------------------------------- main loop
rows = []
keep_maps = {}
t0 = time.time()
for base, lev in fields():
    tier, reason = TIER[base]
    fkey = base if lev is None else f"{base}_{lev}"

    # ourrun: ens4mean FIRST (kept as the reference map), then members
    our_g = {}
    our_member_rmse = {}
    qa_ens4 = None
    our_map = None
    for mem in ["ens4mean"] + OUR_MEMBERS:
        with xr.open_dataset(our_path(mem, base, lev)) as ds:
            da = ds[base].sortby("lat").load()
        da.name = base
        out, qa = p2l.latlon_to_1deg(da, var=base)
        our_g[mem] = float(p2l.coslat_mean(out))
        if mem == "ens4mean":
            qa_ens4 = qa
            our_map = out
        else:
            r, _c = wdiff_stats(out, our_map)
            our_member_rmse[mem] = r

    # official archive 1deg: ens5mean first, then members
    off_g = {}
    off_member_rmse = {}
    off_map = None
    for mem in ["ens5mean"] + OFF_MEMBERS:
        with xr.open_dataset(off_path(mem, base, lev)) as ds:
            da = ds[base].load()
        off_g[mem] = float(p2l.coslat_mean(da))
        if mem == "ens5mean":
            off_map = da
        else:
            r, _c = wdiff_stats(da, off_map)
            off_member_rmse[mem] = r

    our_members_g = [our_g[m] for m in OUR_MEMBERS]
    off_members_g = [off_g[m] for m in OFF_MEMBERS]
    our_mean = our_g["ens4mean"]
    off_mean = off_g["ens5mean"]
    our_min, our_max = min(our_members_g), max(our_members_g)
    off_min, off_max = min(off_members_g), max(off_members_g)
    in_spread = bool(off_min <= our_mean <= off_max)
    diff = our_mean - off_mean
    spread = off_max - off_min
    ratio = abs(diff) / spread if spread > 0 else float("inf")
    gate_pass = (in_spread or ratio < GATE_RATIO) if tier == "main" else None

    rmse_vs_off, pat_corr = wdiff_stats(our_map, off_map)
    off_rmse_max = max(off_member_rmse.values())
    rmse_ratio = rmse_vs_off / off_rmse_max if off_rmse_max > 0 else float("inf")

    row = {
        "field": fkey, "base_var": base,
        "lev_hPa": lev if lev is not None else "",
        "tier": tier, "tier_reason": reason,
        "units": (units_map[(base, lev)][0] or "").split(" (")[0].strip(),
        **{f"our_{m}_gmean": our_g[m] for m in OUR_MEMBERS},
        "our_ens4_gmean": our_mean,
        "our_member_min": our_min, "our_member_max": our_max,
        "our_member_spread": our_max - our_min,
        **{f"off_{m}_gmean": off_g[m] for m in OFF_MEMBERS},
        "off_ens5_gmean": off_mean,
        "off_member_min": off_min, "off_member_max": off_max,
        "off_member_spread": spread,
        "in_spread": in_spread,
        "diff_our_minus_off": diff,
        "abs_diff_over_off_spread": ratio,
        "gate_pass": gate_pass,
        "rmse_ours_vs_off_ens5": rmse_vs_off,
        "off_member_rmse_max_vs_ens5": off_rmse_max,
        "rmse_ratio_ours_over_offmax": rmse_ratio,
        "pattern_corr_ours_vs_off_ens5": pat_corr,
        "our_member_rmse_max_vs_ens4": max(our_member_rmse.values()),
        "ens4file_minus_membermean": our_mean - float(np.mean(our_members_g)),
        "regrid_method": qa_ens4["method"],
        "regrid_rel_diff_ens4": qa_ens4["rel_diff"],
        "regrid_n_polar_filled": qa_ens4["n_polar_filled"],
        "n_nan_our_1deg": int(np.isnan(np.asarray(our_map.values)).sum()),
        "n_nan_off_1deg": int(np.isnan(np.asarray(off_map.values)).sum()),
    }
    rows.append(row)
    if base in ("tas", "pr") and lev is None:
        keep_maps[base] = (our_map.copy(), off_map.copy())
    print(f"[{time.time()-t0:7.1f}s] {fkey:8s} tier={tier:18s} our={our_mean:.6g} "
          f"off={off_mean:.6g} in_spread={in_spread} ratio={ratio:.3g}", flush=True)

# ---------------------------------------------------------------- outputs
csv_path = os.path.join(OUR, "calibration_table.csv")
fieldnames = list(rows[0].keys())
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("wrote", csv_path)

main_rows = [r for r in rows if r["tier"] == "main"]
main_fail = [r["field"] for r in main_rows if not r["gate_pass"]]
meta = {
    "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    "script": os.path.abspath(__file__),
    "ourrun": {
        "dir": OUR, "members": OUR_MEMBERS, "ensemble": "ens4mean",
        "native_grid": "0.25deg regular lat/lon 721x1440",
        "semantics": OUR_SEMANTICS,
    },
    "official_archive": {
        "dir": OFF, "members": OFF_MEMBERS, "ensemble": "ens5mean",
        "files": "cbottle_aimip_<member>_<var>[_<lev>hPa]_clim_1deg.nc (Phase 2 cache)",
        "attrs": OFF_ATTRS,
        "cell_methods_evidence": ("archive AIMIP monthly fields carry cell_methods="
                                  "'time: mean (interval: 1 month; weighted by calendar days)' "
                                  "(verified in Phase 2 on the source archive)"),
    },
    "common_grid": "1x1 deg centers (lat -89.5..89.5, lon -179.5..179.5), phase2lib TARGET_GRID",
    "regrid_rule": ("phase2lib.latlon_to_1deg, Phase 2 CMIP6-side rule: conservative for "
                    "pr/rlut/rsds/rsut (flux conservation), bilinear for state variables; "
                    "lon wrap-padded, -180..180"),
    "scalar_metric": "global cos-lat-weighted mean (phase2lib.coslat_mean) on the common 1deg grid",
    "column_definitions": {
        "in_spread": "official member min <= our ens4 gmean <= official member max",
        "abs_diff_over_off_spread": "|our ens4 gmean - official ens5 gmean| / (off member max - min)",
        "gate_pass": f"main tier only: in_spread OR ratio < {GATE_RATIO}; null for non-gated tiers",
        "rmse_ratio_ours_over_offmax": ("cos-lat RMSE(our ens4 map, off ens5 map) / max over official "
                                        "members of RMSE(member map, off ens5 map) -- pattern-level "
                                        "yardstick, useful where global means are near zero (winds)"),
    },
    "m8_temporal_semantics": ("Archive = calendar-day-weighted monthly means; ourrun = single "
                              "midmonth solar-conditioned snapshots (temporal_semantics attr). "
                              "Radiation (rsds/rsut/rlut) differs systematically -> reference_only; "
                              "pr/uas/vas moderate_reference; slow fields are the gated main tier."),
    "gate_rule": f"ALL main-tier fields must be in_spread or ratio < {GATE_RATIO}",
    "n_fields": len(rows),
    "n_main": len(main_rows),
    "main_gate_failures": main_fail,
    "verdict_pass": len(main_fail) == 0,
}
json_path = os.path.join(OUR, "calibration_table.json")
with open(json_path, "w") as fh:
    json.dump({"meta": meta, "rows": rows}, fh, indent=1)
print("wrote", json_path)

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PERIOD = "1979-2014"
for base in ["tas", "pr"]:
    our_map, off_map = keep_maps[base]
    fac, dunits = p2l.display_transform(base)
    units = dunits or units_map[(base, None)][0]
    L = (our_map * fac)
    R = (off_map * fac)
    L.name = base
    R.name = base
    vmin, vmax = p2l.shared_range([L, R], base)
    neg = None
    extra = ""
    if base == "pr":
        neg = {"ourrun ens4": int((np.asarray(L.values) < 0).sum()),
               "archive ens5": int((np.asarray(R.values) < 0).sum())}
        extra = " [M-8: snapshot semantics, moderate_reference tier]"
    sup = (f"{base} [{units}] annual climatology {PERIOD} — cBottle self-run AIMIP "
           f"ens4mean (m01–m04, 0.25°→1°) vs official AIMIP archive ens5mean "
           f"(r1i1p1f1–r1i1p5f1, HEALPix→1°){extra}")
    gm = p2l.render_pair(
        os.path.join(FIGD, f"{base}_ourrun_ens4_vs_archive_ens5.png"),
        L, R,
        "ourrun ens4mean (0.25°→1°)",
        "archive ens5mean (HEALPix→1°)",
        sup, vmin, vmax, units, var=base, neg_counts=neg)
    print(f"figure {base}: gmeans {gm}")

# summary chart: ratio bars, ordered by tier
tier_order = {"main": 0, "moderate_reference": 1, "reference_only": 2}
rs = sorted(rows, key=lambda r: (tier_order[r["tier"]], SURF.index(r["base_var"])
            if r["base_var"] in SURF else 99, LEV_BASES.index(r["base_var"])
            if r["base_var"] in LEV_BASES else -1, r["lev_hPa"] if r["lev_hPa"] != "" else -1))
labels = [r["field"] for r in rs]
ratios = [max(r["abs_diff_over_off_spread"], 1e-2) for r in rs]
colors = []
for r in rs:
    if r["in_spread"]:
        colors.append("#2e7d32")
    elif r["abs_diff_over_off_spread"] < GATE_RATIO:
        colors.append("#f9a825")
    else:
        colors.append("#c62828")
fig, ax = plt.subplots(figsize=(10, 0.26 * len(rs) + 2.6))
y = np.arange(len(rs))[::-1]
ax.barh(y, ratios, color=colors, height=0.72)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=7)
ax.set_xscale("log")
ax.axvline(1.0, color="k", ls="--", lw=0.9)
ax.axvline(GATE_RATIO, color="#c62828", ls=":", lw=1.1)
ax.text(1.0, len(rs) + 0.3, " spread width", fontsize=7, ha="left")
ax.text(GATE_RATIO, len(rs) + 0.3, f" gate {GATE_RATIO}x", fontsize=7, ha="left", color="#c62828")
ax.set_xlabel("|our ens4 global mean − archive ens5 global mean| / archive 5-member spread (log)")
# tier separators
prev = None
for i, r in enumerate(rs):
    if r["tier"] != prev:
        if prev is not None:
            ax.axhline(y[i] + 0.5, color="k", lw=0.6)
        ax.text(1.05, 0.0, "", transform=ax.transAxes)
        prev = r["tier"]
# annotate tier + in_spread on the right margin
for i, r in enumerate(rs):
    tag = "in" if r["in_spread"] else f"OUT {r['abs_diff_over_off_spread']:.2g}x"
    ax.text(ax.get_xlim()[1] * 1.05, y[i], f"{tag}  [{r['tier'].split('_')[0]}]",
            fontsize=6, va="center", clip_on=False)
n_in = sum(1 for r in rows if r["in_spread"])
ax.set_title(
    f"Phase 3 calibration — ourrun ens4 vs archive member spread ({n_in}/{len(rows)} in-spread; "
    f"main tier gate: in-spread or <{GATE_RATIO}x)\n"
    "M-8: snapshot-vs-monthly-mean semantics — radiation reference-only, pr/uas/vas moderate; "
    "gate applies to main (slow-field) tier only", fontsize=9)
fig.savefig(os.path.join(FIGD, "calibration_summary_inspread.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote summary figure")
print("MAIN-TIER GATE:", "PASS" if not main_fail else f"FAIL {main_fail}")
print("DONE in %.1fs" % (time.time() - t0))
