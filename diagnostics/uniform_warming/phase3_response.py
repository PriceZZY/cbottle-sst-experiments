#!/usr/bin/env python3
"""Phase 3 +4K response three-way comparison (PRELIMINARY).

Core question: does the archived cBottle weak warming response reproduce in
our own multi-seed rerun, under a controlled (same-pipeline) differential
design (CALIBRATION_VERDICT.md v2 section 6.1)?

Responses (all same-member differences, computed AFTER unifying on the 1 deg
common grid):
  a. ourrun:  Delta_s = p4K(seed s) - baseline(seed s), s = m01..m04
              (seeds 42..45)  -> 4 response fields + mean + seed spread
  b. archive: aimip-p4k(r1i1p4f1) - aimip(r1i1p4f1)  (only computable pair:
              the p4k archive holds a single physics member, p4)
  c. CMIP6:   MMM(amip-p4K) - MMM(amip)   (clivi: GFDL-CM4-only, frozen spec)

Outputs:
  phase3_ourrun/response_p4K/response_table.{csv,json}
  phase3_ourrun/response_p4K/response_maps_tas_pr.nc  (audit convenience)
  figs/phase3_response/{tas_response_triptych,tas_response_seeds_2x2,
                        pr_response_triptych}.png

M-8 note carried into tiering: a response is a same-semantics self-difference
on each source, so the first-order snapshot-vs-monthly-mean bias cancels
WITHIN each source; the tiers are retained because the archive side's temporal
semantics still differ from ours, so the CROSS-SOURCE response comparison
remains cautious (the aliasing bias's own response need not cancel).
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
import xarray as xr

P2 = "$CBOTTLE_DATA/phase2"
sys.path.insert(0, os.path.join(P2, "scripts"))
import phase2lib as p2l  # noqa: E402

OUR_BASE = os.path.join(P2, "phase3_ourrun")
OUR_P4K = os.path.join(P2, "phase3_ourrun", "p4K")
OFF = os.path.join(P2, "cache", "cbottle")
MMM = os.path.join(P2, "cache", "mmm")
OUTD = os.path.join(P2, "phase3_ourrun", "response_p4K")
FIGD = os.path.join(P2, "figs", "phase3_response")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(FIGD, exist_ok=True)

SURF = ["tas", "ts", "psl", "prw", "clivi", "pr", "rlut", "rsds", "rsut", "uas", "vas"]
LEVS = [1000, 850, 700, 500, 300, 200, 50, 10]
LEV_BASES = ["ta", "ua", "va", "zg"]
MEMBERS = ["m01", "m02", "m03", "m04"]
SEED_OF = {"m01": 42, "m02": 43, "m03": 44, "m04": 45}
OFF_MEM = "r1i1p4f1"

# ---- tiers carried over from phase3_calibrate.py, reasons updated for the
# ---- response context (task card: first-order snapshot bias cancels in the
# ---- self-difference; cross-source comparison still cautious).
RESP_QUALIFIER = (
    "response = same-semantics self-difference within each source, so the "
    "first-order snapshot-vs-monthly-mean bias cancels within each source; "
    "tier retained because the archive side's temporal semantics (monthly "
    "means) differ from ours (midmonth snapshots), so the cross-source "
    "response comparison itself still needs caution (the response OF the "
    "aliasing bias need not cancel)")
TIER = {}
for _v in ["tas", "psl", "prw", "clivi", "ta", "ua", "va", "zg"]:
    TIER[_v] = ("main", "slow field (M-8 LOW); " + RESP_QUALIFIER)
TIER["ts"] = ("diagnostic",
              "ourrun ts is an ocean-only SST proxy by pre-registered contract "
              "(CALIBRATION_VERDICT v2 section 1); its response is reported as a "
              "diagnostic only; " + RESP_QUALIFIER)
for _v in ["uas", "vas"]:
    TIER[_v] = ("moderate_reference",
                "near-surface wind, diurnal component (M-8 MODERATE); " + RESP_QUALIFIER)
TIER["pr"] = ("reference",
              "precipitation, diurnal cycle (M-8 MODERATE); marked reference per "
              "the response-table rule (radiation + pr flagged reference); " + RESP_QUALIFIER)
for _v in ["rsds", "rsut", "rlut"]:
    TIER[_v] = ("reference",
                "radiation: snapshot vs monthly-mean semantics differ SYSTEMATICALLY "
                "(M-8); " + RESP_QUALIFIER)


def fields():
    out = [(v, None) for v in SURF]
    for b in LEV_BASES:
        for l in LEVS:
            out.append((b, l))
    return out


def our_path(exp, mem, base, lev):
    if exp == "base":
        n = (f"ourrun_{mem}_{base}_clim.nc" if lev is None
             else f"ourrun_{mem}_{base}_{lev}_clim.nc")
        return os.path.join(OUR_BASE, n)
    n = (f"ourrun_p4K_{mem}_{base}_clim.nc" if lev is None
         else f"ourrun_p4K_{mem}_{base}_{lev}_clim.nc")
    return os.path.join(OUR_P4K, n)


def off_path(exp, base, lev):
    tag = "aimip" if exp == "base" else "aimip-p4k"
    n = (f"cbottle_{tag}_{OFF_MEM}_{base}_clim_1deg.nc" if lev is None
         else f"cbottle_{tag}_{OFF_MEM}_{base}_{lev}hPa_clim_1deg.nc")
    return os.path.join(OFF, n)


def mmm_path(exp, base, lev):
    tag = "amip" if exp == "base" else "amip-p4K"
    if base == "clivi":
        return os.path.join(MMM, f"GFDL-CM4-only_{tag}_clivi_clim_1deg.nc")
    n = (f"mmm_{tag}_{base}_clim_1deg.nc" if lev is None
         else f"mmm_{tag}_{base}_{lev}hPa_clim_1deg.nc")
    return os.path.join(MMM, n)


def load_our_1deg(exp, mem, base, lev):
    with xr.open_dataset(our_path(exp, mem, base, lev)) as ds:
        da = ds[base].sortby("lat").load()
    da.name = base
    out, qa = p2l.latlon_to_1deg(da, var=base)
    return out, qa


def load_1deg(path, base):
    with xr.open_dataset(path) as ds:
        da = ds[base].load()
    return da


def wstats(a_da, b_da):
    """cos-lat weighted RMSE + centered pattern corr (finite-intersection)."""
    a = np.asarray(a_da.values, dtype="float64")
    b = np.asarray(b_da.values, dtype="float64")
    assert a.shape == b.shape == (180, 360), (a.shape, b.shape)
    lat = np.asarray(a_da["lat"].values, dtype="float64")
    w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, a.shape[1]))
    m = np.isfinite(a) & np.isfinite(b)
    w = np.where(m, w2, 0.0)
    sw = w.sum()
    if sw <= 0:
        return float("nan"), float("nan")
    am = (w * np.where(m, a, 0.0)).sum() / sw
    bm = (w * np.where(m, b, 0.0)).sum() / sw
    d = np.where(m, a - b, 0.0)
    rmse = float(np.sqrt((w * d * d).sum() / sw))
    aa = np.where(m, a - am, 0.0)
    bb = np.where(m, b - bm, 0.0)
    va = (w * aa * aa).sum() / sw
    vb = (w * bb * bb).sum() / sw
    corr = (float(((w * aa * bb).sum() / sw) / np.sqrt(va * vb))
            if va > 0 and vb > 0 else float("nan"))
    return rmse, corr


def box_mean(da, la0, la1, lo0, lo1):
    return float(p2l.coslat_mean(da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))))


BOXES = {
    "Siberia_50-70N_60-140E": (50, 70, 60, 140),
    "Canada_50-70N_120-60W": (50, 70, -120, -60),
}

# ---------------------------------------------------------------- pre-scan
errors = []
for base, lev in fields():
    for mem in MEMBERS + ["ens4mean"]:
        for exp in ("base", "p4K"):
            f = our_path(exp, mem, base, lev)
            if not os.path.exists(f):
                errors.append("missing " + f)
    for exp in ("base", "p4K"):
        for f in (off_path(exp, base, lev), mmm_path(exp, base, lev)):
            if not os.path.exists(f):
                errors.append("missing " + f)
if errors:
    print("PRESCAN FAIL:")
    for e in errors:
        print("  ", e)
    sys.exit(2)
print(f"prescan OK: {len(fields())} fields, all baseline/p4K/archive/MMM files present",
      flush=True)

# ---------------------------------------------------------------- main loop
rows = []
keep = {}
t0 = time.time()
for base, lev in fields():
    tier, reason = TIER[base]
    fkey = base if lev is None else f"{base}_{lev}"

    # -- ourrun member responses (regrid both climates to 1 deg, then subtract)
    member_resp = {}
    regrid_method = None
    for mem in MEMBERS:
        b1, qa_b = load_our_1deg("base", mem, base, lev)
        p1, qa_p = load_our_1deg("p4K", mem, base, lev)
        member_resp[mem] = p1 - b1
        regrid_method = qa_b["method"]
    our_mean_resp = sum(member_resp[m] for m in MEMBERS) / float(len(MEMBERS))
    our_g = {m: float(p2l.coslat_mean(member_resp[m])) for m in MEMBERS}
    our_mean_g = float(p2l.coslat_mean(our_mean_resp))
    g_min, g_max = min(our_g.values()), max(our_g.values())
    seed_spread = g_max - g_min

    # ens4mean-file response consistency (elementwise, float64)
    eb, _ = load_our_1deg("base", "ens4mean", base, lev)
    ep, _ = load_our_1deg("p4K", "ens4mean", base, lev)
    ens4_resp = ep - eb
    ens4_g = float(p2l.coslat_mean(ens4_resp))
    ens4_dev = float(np.nanmax(np.abs(
        np.asarray(ens4_resp.values, dtype="float64")
        - np.asarray(our_mean_resp.values, dtype="float64"))))

    # -- official archive response (single computable pair p4)
    off_resp = (load_1deg(off_path("p4K", base, lev), base)
                - load_1deg(off_path("base", base, lev), base))
    off_g = float(p2l.coslat_mean(off_resp))

    # -- CMIP6 response
    mm_b = load_1deg(mmm_path("base", base, lev), base)
    mm_p = load_1deg(mmm_path("p4K", base, lev), base)
    mm_resp = mm_p - mm_b
    mm_g = float(p2l.coslat_mean(mm_resp))
    with xr.open_dataset(mmm_path("base", base, lev)) as _d:
        nm = _d.attrs.get("n_models", "")
        cmip6_source = ("GFDL-CM4-only (not MMM, frozen spec)" if base == "clivi"
                        else f"MMM ({nm} models)")

    rmse_oo, corr_oo = wstats(our_mean_resp, off_resp)
    _, corr_om = wstats(our_mean_resp, mm_resp)
    _, corr_fm = wstats(off_resp, mm_resp)

    diff = our_mean_g - off_g
    ratio_seed = abs(diff) / seed_spread if seed_spread > 0 else float("inf")
    with xr.open_dataset(our_path("base", "ens4mean", base, lev)) as _d:
        units = (_d[base].attrs.get("units") or "").split(" (")[0].strip()

    row = {
        "field": fkey, "base_var": base,
        "lev_hPa": lev if lev is not None else "",
        "tier": tier, "tier_reason": reason, "units": units,
        **{f"our_{m}_resp_gmean": our_g[m] for m in MEMBERS},
        "our_mean_resp_gmean": our_mean_g,
        "our_seed_min": g_min, "our_seed_max": g_max,
        "our_seed_spread": seed_spread,
        "ens4file_resp_gmean": ens4_g,
        "ens4file_vs_membermean_maxabs": ens4_dev,
        "off_p4_resp_gmean": off_g,
        "cmip6_resp_gmean": mm_g,
        "cmip6_source": cmip6_source,
        "diff_ourmean_minus_off": diff,
        "off_in_our_seed_band": bool(g_min <= off_g <= g_max),
        "abs_diff_over_seed_spread": ratio_seed,
        "ratio_our_over_cmip6": (our_mean_g / mm_g if mm_g != 0 else float("inf")),
        "ratio_off_over_cmip6": (off_g / mm_g if mm_g != 0 else float("inf")),
        "patcorr_our_vs_off": corr_oo,
        "rmse_our_vs_off": rmse_oo,
        "patcorr_our_vs_cmip6": corr_om,
        "patcorr_off_vs_cmip6": corr_fm,
        "our_regrid_method": regrid_method,
        "n_nan_our_1deg": int(np.isnan(np.asarray(our_mean_resp.values)).sum()),
        "n_nan_off_1deg": int(np.isnan(np.asarray(off_resp.values)).sum()),
        "n_nan_cmip6_1deg": int(np.isnan(np.asarray(mm_resp.values)).sum()),
    }
    rows.append(row)

    if base in ("tas", "pr") and lev is None:
        keep[base] = {
            "our_mean": our_mean_resp.copy(), "off": off_resp.copy(),
            "cmip6": mm_resp.copy(),
            "members": {m: member_resp[m].copy() for m in MEMBERS},
        }
    print(f"[{time.time()-t0:7.1f}s] {fkey:8s} our={our_mean_g:+.6g} "
          f"(seed spread {seed_spread:.3g}) off={off_g:+.6g} cmip6={mm_g:+.6g}",
          flush=True)

# ---------------------------------------------------------------- region boxes (tas)
tas = keep["tas"]
region = {}
for rname, bx in BOXES.items():
    region[rname] = {
        "box_lat_lon": bx,
        "our_mean": box_mean(tas["our_mean"], *bx),
        "our_members": {m: box_mean(tas["members"][m], *bx) for m in MEMBERS},
        "off_p4": box_mean(tas["off"], *bx),
        "cmip6": box_mean(tas["cmip6"], *bx),
    }
neg_frac = {k: float(np.mean(np.asarray(tas[k].values) < 0))
            for k in ("our_mean", "off", "cmip6")}

# ---------------------------------------------------------------- outputs
csv_path = os.path.join(OUTD, "response_table.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("wrote", csv_path)


def _finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


meta = {
    "status": "PRELIMINARY (pending -4K experiment and Codex falsification audit)",
    "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    "script": os.path.abspath(__file__),
    "design": ("differential design per CALIBRATION_VERDICT.md v2 section 6.1: "
               "response = same-member self-difference; all subtractions on the "
               "common 1 deg grid (phase2lib TARGET_GRID)"),
    "ourrun": {
        "baseline_dir": OUR_BASE, "p4K_dir": OUR_P4K,
        "members": {m: f"seed {SEED_OF[m]}" for m in MEMBERS},
        "native_grid": "0.25deg regular lat/lon 721x1440, regridded with "
                       "phase2lib.latlon_to_1deg (Phase 2 rule: conservative "
                       "pr/rlut/rsds/rsut, bilinear otherwise)",
        "p4K_convention": ("whole-field +4 K SST perturbation (documented, "
                           "hashed, manifest-bound; see PROVENANCE_FINDINGS.md)"),
    },
    "official_archive": {
        "pair": "cbottle_aimip-p4k_r1i1p4f1 minus cbottle_aimip_r1i1p4f1 (1deg cache)",
        "note": ("the aimip-p4k archive holds a SINGLE physics member (p4); no "
                 "archive-side member spread of the response is computable. "
                 "PROVENANCE_FINDINGS.md: the archived p4k run is not exactly "
                 "reproducible from public artifacts (unpinned ERA5-derived "
                 "forcing; perturbation domain inherited from NaN propagation)"),
    },
    "cmip6": {
        "pair": "mmm_amip-p4K minus mmm_amip (1deg cache)",
        "clivi": "GFDL-CM4-only for both experiments (frozen spec), not an MMM",
    },
    "scalar_metric": "global cos-lat-weighted mean of the response field (phase2lib.coslat_mean)",
    "m8_temporal_semantics_update": RESP_QUALIFIER,
    "tas_region_boxes": region,
    "tas_negative_response_area_fraction": neg_frac,
    "column_definitions": {
        "our_seed_spread": "max - min over the 4 seed-member response gmeans",
        "off_in_our_seed_band": "our seed min <= archive p4 response gmean <= our seed max",
        "abs_diff_over_seed_spread": "|our mean resp - archive p4 resp| / our seed spread",
        "ens4file_vs_membermean_maxabs": ("elementwise max |(ens4mean-file p4K - ens4mean-file "
                                          "base) - mean over members of member responses| on "
                                          "the 1 deg grid (float64)"),
        "ratio_*_over_cmip6": ("global-mean response ratios; meaningful for tas/pr-like "
                               "fields, ill-posed where the CMIP6 response gmean is near "
                               "zero (winds)"),
    },
    "n_fields": len(rows),
}
json_path = os.path.join(OUTD, "response_table.json")
with open(json_path, "w") as fh:
    json.dump({"meta": meta,
               "rows": [{k: _finite(v) for k, v in r.items()} for r in rows]},
              fh, indent=1)
print("wrote", json_path)

# response maps for the audit chain (tas + pr, three parties + members)
ds_out = xr.Dataset({
    "tas_resp_our_mean": tas["our_mean"], "tas_resp_off_p4": tas["off"],
    "tas_resp_cmip6": tas["cmip6"],
    **{f"tas_resp_{m}": tas["members"][m] for m in MEMBERS},
    "pr_resp_our_mean": keep["pr"]["our_mean"], "pr_resp_off_p4": keep["pr"]["off"],
    "pr_resp_cmip6": keep["pr"]["cmip6"],
})
ds_out.attrs["title"] = "Phase 3 +4K response maps (1 deg), PRELIMINARY"
ds_out.attrs["note"] = ("our = same-seed p4K minus baseline; off = archive "
                        "aimip-p4k p4 minus aimip p4; cmip6 = MMM amip-p4K minus amip")
nc_path = os.path.join(OUTD, "response_maps_tas_pr.nc")
ds_out.to_netcdf(nc_path)
print("wrote", nc_path)

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402

PC = ccrs.PlateCarree()


def sym_range(fields_, pcts=(2, 98)):
    vals = np.concatenate([np.asarray(f.values, dtype="float64").ravel()
                           for f in fields_])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, list(pcts))
    m = max(abs(lo), abs(hi))
    m = float(np.ceil(m)) if m >= 2 else float(np.ceil(m * 10) / 10)
    return -m, m


def add_boxes(ax):
    for (la0, la1, lo0, lo1) in BOXES.values():
        ax.add_patch(mpatches.Rectangle(
            (lo0, la0), lo1 - lo0, la1 - la0, transform=PC,
            fill=False, edgecolor="k", linewidth=1.1, linestyle="--"))


def triptych(fname, panels, suptitle, units, cmap, vmin, vmax, boxes=False,
             box_notes=None):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6),
                             subplot_kw={"projection": ccrs.Robinson()})
    for ax, (da, label) in zip(axes, panels):
        im = ax.pcolormesh(da.lon, da.lat, da.values, transform=PC,
                           cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.coastlines(linewidth=0.5)
        ax.set_global()
        ax.set_title(label, fontsize=10)
        if boxes:
            add_boxes(ax)
    fig.suptitle(suptitle, fontsize=12)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05,
                      pad=0.07, extend="both", shrink=0.5)
    cb.set_label(units)
    if box_notes:
        fig.text(0.5, 0.005, box_notes, ha="center", fontsize=8)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -- tas triptych
vmin, vmax = sym_range([tas["our_mean"], tas["off"], tas["cmip6"]])
r1 = region["Siberia_50-70N_60-140E"]
r2 = region["Canada_50-70N_120-60W"]
notes = ("dashed boxes: Siberia 50-70N 60-140E / Canada 50-70N 120-60W; "
         f"box means [K] our/off/CMIP6 -- Siberia {r1['our_mean']:+.2f} / "
         f"{r1['off_p4']:+.2f} / {r1['cmip6']:+.2f}; Canada {r2['our_mean']:+.2f} / "
         f"{r2['off_p4']:+.2f} / {r2['cmip6']:+.2f}")
g_our = rows[0]["our_mean_resp_gmean"]
g_off = rows[0]["off_p4_resp_gmean"]
g_mm = rows[0]["cmip6_resp_gmean"]
triptych(
    os.path.join(FIGD, "tas_response_triptych.png"),
    [(tas["our_mean"], f"ourrun 4-seed mean (m01-m04, seeds 42-45)\nglobal mean {g_our:+.2f} K"),
     (tas["off"], f"official archive (aimip-p4k p4 minus aimip p4)\nglobal mean {g_off:+.2f} K"),
     (tas["cmip6"], f"CMIP6 MMM (amip-p4K minus amip, 5 models)\nglobal mean {g_mm:+.2f} K")],
    ("PRELIMINARY | tas response to uniform +4 K SST | 1979-2014 climatology, 1 deg "
     "common grid | all responses same-member differences"),
    "tas response [K]", "RdBu_r", vmin, vmax, boxes=True, box_notes=notes)
print("figure tas triptych done", flush=True)

# -- tas seeds 2x2 (same scale as triptych for comparability)
fig, axes = plt.subplots(2, 2, figsize=(13, 7.6),
                         subplot_kw={"projection": ccrs.Robinson()})
for ax, m in zip(axes.ravel(), MEMBERS):
    da = tas["members"][m]
    im = ax.pcolormesh(da.lon, da.lat, da.values, transform=PC,
                       cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="auto")
    ax.coastlines(linewidth=0.5)
    ax.set_global()
    g = rows[0][f"our_{m}_resp_gmean"]
    ax.set_title(f"{m} (seed {SEED_OF[m]}): global mean {g:+.4f} K", fontsize=10)
    add_boxes(ax)
fig.suptitle(("PRELIMINARY | ourrun tas response per seed member (p4K minus baseline, "
              "same seed) | seed-spread of global means "
              f"{rows[0]['our_seed_spread']:.2g} K | same color scale as triptych"),
             fontsize=12)
cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05,
                  pad=0.06, extend="both", shrink=0.5)
cb.set_label("tas response [K]")
fig.savefig(os.path.join(FIGD, "tas_response_seeds_2x2.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)
print("figure tas seeds done", flush=True)

# -- pr triptych (display mm/day, BrBG: green = wetter)
prk = keep["pr"]
fac, punits = p2l.display_transform("pr")
prow = next(r for r in rows if r["field"] == "pr")
Lm, Om, Cm = prk["our_mean"] * fac, prk["off"] * fac, prk["cmip6"] * fac
pvmin, pvmax = sym_range([Lm, Om, Cm])
triptych(
    os.path.join(FIGD, "pr_response_triptych.png"),
    [(Lm, f"ourrun 4-seed mean\nglobal mean {prow['our_mean_resp_gmean']*fac:+.3f} mm/day"),
     (Om, f"official archive (p4)\nglobal mean {prow['off_p4_resp_gmean']*fac:+.3f} mm/day"),
     (Cm, f"CMIP6 MMM\nglobal mean {prow['cmip6_resp_gmean']*fac:+.3f} mm/day")],
    ("PRELIMINARY | pr response to uniform +4 K SST | REFERENCE tier (M-8 snapshot "
     "semantics; first-order bias cancels in the self-difference, cross-source "
     "comparison stays cautious) | BrBG: green = wetter"),
    "pr response [mm/day]", "BrBG", pvmin, pvmax)
print("figure pr triptych done", flush=True)

print("DONE in %.1fs" % (time.time() - t0))
