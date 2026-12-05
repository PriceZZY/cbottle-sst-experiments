#!/usr/bin/env python3
"""Phase 3 pm4K response + +/-4K SYMMETRY analysis (PRELIMINARY).

Extends phase3_response.py to the -4K companion experiment and the central
science question of this task: is cBottle's SST-forced response ODD-SYMMETRIC
about the baseline climate?

  resp(+4K)_s = p4K(seed s) - baseline(seed s)      s = m01..m04 (seeds 42..45)
  resp(-4K)_s = m4K(seed s) - baseline(seed s)
  S_s         = resp(+4K)_s + resp(-4K)_s           (odd-symmetric => S ~ 0)

All differences are same-member self-differences computed AFTER unifying every
field on the 1 deg common grid (phase2lib TARGET_GRID; Phase 2 regrid rule:
conservative for pr/rlut/rsds/rsut, bilinear for state fields).

Per variable we report the symmetric residual S:
  * global cos-lat weighted mean of S          (K, mm/day, ... )
  * global cos-lat weighted spatial RMS of S   (magnitude of the residual field)
  * both compared against the 4-seed spread => significance vs seed noise
  * S RMS normalised by the mean signal RMS (|resp(+4K)|,|resp(-4K)|) => how
    large the asymmetry is relative to the response itself.

Counterfactual note (honesty): there is NO amip-m4K / aimip-m4k data. Neither
the CMIP6 archive nor the official cBottle AIMIP submission ran a -4K
experiment, so the -4K response and the symmetry residual are OURRUN-INTERNAL
quantities only. No archive or CMIP6 symmetry cross-check is possible; this is
stated, not silently skipped.

-4K is an OUT-OF-DISTRIBUTION sensitivity experiment: the -4K SST field pushes
~33% of grid cells below the 271.35 K seawater freezing point (baseline 2.25%,
+4K 0.11%; scripts/pm4k_subfreeze_stats.csv), and our perturbation does NOT
truncate at the freezing point (documented, whole-field convention). This script
localises where the symmetry breaks (high-lat ocean / sea-ice edge) so the OOD
signature can be read off the residual field.

Outputs:
  phase3_ourrun/response_pm4K/symmetry_table.{csv,json}
  phase3_ourrun/response_pm4K/response_maps_pm4K_tas_pr.nc
  figs/phase3_response/{tas_response_m4K_triptych,tas_response_m4K_seeds_2x2,
                        tas_symmetric_residual,pr_symmetric_residual}.png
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
OUR_M4K = os.path.join(P2, "phase3_ourrun", "m4K")
OUTD = os.path.join(P2, "phase3_ourrun", "response_pm4K")
FIGD = os.path.join(P2, "figs", "phase3_response")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(FIGD, exist_ok=True)

SURF = ["tas", "ts", "psl", "prw", "clivi", "pr", "rlut", "rsds", "rsut", "uas", "vas"]
LEVS = [1000, 850, 700, 500, 300, 200, 50, 10]
LEV_BASES = ["ta", "ua", "va", "zg"]
MEMBERS = ["m01", "m02", "m03", "m04"]
SEED_OF = {"m01": 42, "m02": 43, "m03": 44, "m04": 45}

RESP_QUALIFIER = (
    "response = same-semantics self-difference within each source, so the "
    "first-order snapshot-vs-monthly-mean bias cancels within OURRUN; symmetry "
    "residual S is fully ourrun-internal (no cross-source term)")
TIER = {}
for _v in ["tas", "psl", "prw", "clivi", "ta", "ua", "va", "zg"]:
    TIER[_v] = ("main", "slow field (M-8 LOW); " + RESP_QUALIFIER)
TIER["ts"] = ("diagnostic",
              "ourrun ts is an ocean-only SST proxy by pre-registered contract; "
              "its response/residual is a diagnostic only; " + RESP_QUALIFIER)
for _v in ["uas", "vas"]:
    TIER[_v] = ("moderate_reference",
                "near-surface wind, diurnal component (M-8 MODERATE); " + RESP_QUALIFIER)
TIER["pr"] = ("reference",
              "precipitation, diurnal cycle (M-8 MODERATE); reference per the "
              "response-table rule; " + RESP_QUALIFIER)
for _v in ["rsds", "rsut", "rlut"]:
    TIER[_v] = ("reference",
                "radiation: snapshot vs monthly-mean semantics differ (M-8); "
                + RESP_QUALIFIER)


def fields():
    out = [(v, None) for v in SURF]
    for b in LEV_BASES:
        for l in LEVS:
            out.append((b, l))
    return out


def our_path(exp, mem, base, lev):
    if exp == "base":
        d, pre = OUR_BASE, "ourrun"
    elif exp == "p4K":
        d, pre = OUR_P4K, "ourrun_p4K"
    elif exp == "m4K":
        d, pre = OUR_M4K, "ourrun_m4K"
    else:
        raise ValueError(exp)
    n = (f"{pre}_{mem}_{base}_clim.nc" if lev is None
         else f"{pre}_{mem}_{base}_{lev}_clim.nc")
    return os.path.join(d, n)


def load_our_1deg(exp, mem, base, lev):
    with xr.open_dataset(our_path(exp, mem, base, lev)) as ds:
        da = ds[base].sortby("lat").load()
    da.name = base
    out, qa = p2l.latlon_to_1deg(da, var=base)
    return out, qa


def coslat_w(lat, shape):
    return np.cos(np.deg2rad(np.asarray(lat, dtype="float64")))[:, None] * np.ones((1, shape[1]))


def gmean(da):
    return float(p2l.coslat_mean(da))


def spatial_rms(da):
    """cos-lat weighted spatial RMS over finite cells: sqrt(<x^2>_w)."""
    a = np.asarray(da.values, dtype="float64")
    lat = np.asarray(da["lat"].values, dtype="float64")
    w = coslat_w(lat, a.shape)
    m = np.isfinite(a)
    w = np.where(m, w, 0.0)
    sw = w.sum()
    if sw <= 0:
        return float("nan")
    return float(np.sqrt((w * np.where(m, a * a, 0.0)).sum() / sw))


def band_rms(da, la0, la1):
    return spatial_rms(da.sel(lat=slice(la0, la1)))


def box_mean(da, la0, la1, lo0, lo1):
    return float(p2l.coslat_mean(da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))))


BOXES = {
    "Siberia_50-70N_60-140E": (50, 70, 60, 140),
    "Canada_50-70N_120-60W": (50, 70, -120, -60),
    "SouthernOcean_seaice_edge_55-70S": (-70, -55, -180, 180),
}

# ---------------------------------------------------------------- pre-scan
errors = []
for base, lev in fields():
    for mem in MEMBERS + ["ens4mean"]:
        for exp in ("base", "p4K", "m4K"):
            f = our_path(exp, mem, base, lev)
            if not os.path.exists(f):
                errors.append("missing " + f)
if errors:
    print("PRESCAN FAIL (%d):" % len(errors))
    for e in errors[:40]:
        print("  ", e)
    sys.exit(2)
print(f"prescan OK: {len(fields())} fields x base/p4K/m4K x 5 members present", flush=True)

# ---------------------------------------------------------------- main loop
rows = []
keep = {}
t0 = time.time()
for base, lev in fields():
    tier, reason = TIER[base]
    fkey = base if lev is None else f"{base}_{lev}"

    rp4, rm4, S = {}, {}, {}
    regrid_method = None
    for mem in MEMBERS:
        b1, qa_b = load_our_1deg("base", mem, base, lev)
        p1, _ = load_our_1deg("p4K", mem, base, lev)
        m1, _ = load_our_1deg("m4K", mem, base, lev)
        rp4[mem] = p1 - b1
        rm4[mem] = m1 - b1
        S[mem] = rp4[mem] + rm4[mem]
        regrid_method = qa_b["method"]

    def mean_over(d):
        return sum(d[m] for m in MEMBERS) / float(len(MEMBERS))

    rp4_mean, rm4_mean, S_mean = mean_over(rp4), mean_over(rm4), mean_over(S)

    rp4_g = {m: gmean(rp4[m]) for m in MEMBERS}
    rm4_g = {m: gmean(rm4[m]) for m in MEMBERS}
    S_g = {m: gmean(S[m]) for m in MEMBERS}

    rp4_mg, rm4_mg, S_mg = gmean(rp4_mean), gmean(rm4_mean), gmean(S_mean)

    def spread(d):
        vals = list(d.values())
        return max(vals) - min(vals)

    rp4_spread, rm4_spread, S_spread = spread(rp4_g), spread(rm4_g), spread(S_g)

    S_rms = spatial_rms(S_mean)
    rp4_rms = spatial_rms(rp4_mean)
    rm4_rms = spatial_rms(rm4_mean)
    signal_rms = 0.5 * (rp4_rms + rm4_rms)

    # OOD localisation: where does the residual concentrate?
    S_rms_highN = band_rms(S_mean, 55, 90)
    S_rms_highS = band_rms(S_mean, -90, -55)
    S_rms_tropics = band_rms(S_mean, -30, 30)

    with xr.open_dataset(our_path("base", "ens4mean", base, lev)) as _d:
        units = (_d[base].attrs.get("units") or "").split(" (")[0].strip()

    # significance vs seed noise
    S_g_over_spread = abs(S_mg) / S_spread if S_spread > 0 else float("inf")
    # antisymmetry index: 0 = perfectly odd-symmetric, 1 = no cancellation
    antisym_gmean = (abs(S_mg) / (0.5 * (abs(rp4_mg) + abs(rm4_mg)))
                     if (abs(rp4_mg) + abs(rm4_mg)) > 0 else float("nan"))
    antisym_rms = S_rms / signal_rms if signal_rms > 0 else float("nan")

    row = {
        "field": fkey, "base_var": base,
        "lev_hPa": lev if lev is not None else "",
        "tier": tier, "units": units,
        # three-column response magnitudes (global cos-lat mean)
        "resp_p4K_gmean": rp4_mg,
        "resp_m4K_gmean": rm4_mg,
        "S_symres_gmean": S_mg,
        # residual field magnitude
        "S_symres_rms": S_rms,
        "resp_p4K_rms": rp4_rms,
        "resp_m4K_rms": rm4_rms,
        # seed spreads
        "resp_p4K_seedspread": rp4_spread,
        "resp_m4K_seedspread": rm4_spread,
        "S_seedspread": S_spread,
        # significance / symmetry indices
        "S_gmean_over_seedspread": S_g_over_spread,
        "antisym_index_gmean": antisym_gmean,
        "antisym_index_rms": antisym_rms,
        # OOD localisation of the residual
        "S_rms_highlat_N_55-90": S_rms_highN,
        "S_rms_highlat_S_90-55S": S_rms_highS,
        "S_rms_tropics_30S-30N": S_rms_tropics,
        # per-seed gmeans (audit)
        **{f"resp_p4K_{m}_gmean": rp4_g[m] for m in MEMBERS},
        **{f"resp_m4K_{m}_gmean": rm4_g[m] for m in MEMBERS},
        **{f"S_{m}_gmean": S_g[m] for m in MEMBERS},
        "our_regrid_method": regrid_method,
        "n_nan_m4K_1deg": int(np.isnan(np.asarray(rm4_mean.values)).sum()),
    }
    rows.append(row)

    if base in ("tas", "pr") and lev is None:
        keep[base] = {
            "rp4_mean": rp4_mean.copy(), "rm4_mean": rm4_mean.copy(),
            "S_mean": S_mean.copy(),
            "rp4_members": {m: rp4[m].copy() for m in MEMBERS},
            "rm4_members": {m: rm4[m].copy() for m in MEMBERS},
        }

    print(f"[{time.time()-t0:7.1f}s] {fkey:8s} +4K={rp4_mg:+.5g} -4K={rm4_mg:+.5g} "
          f"S={S_mg:+.4g} (spread {S_spread:.3g}, rms {S_rms:.4g}, "
          f"antisym_rms {antisym_rms:.3f})", flush=True)

# ---------------------------------------------------------------- tas boxes
tas = keep["tas"]
region = {}
for rname, bx in BOXES.items():
    region[rname] = {
        "box_lat_lon": bx,
        "resp_p4K": box_mean(tas["rp4_mean"], *bx),
        "resp_m4K": box_mean(tas["rm4_mean"], *bx),
        "S_symres": box_mean(tas["S_mean"], *bx),
    }

# ---------------------------------------------------------------- table out
csv_path = os.path.join(OUTD, "symmetry_table.csv")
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
    "status": "PRELIMINARY (pending Codex falsification audit)",
    "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    "script": os.path.abspath(__file__),
    "design": ("odd-symmetry test about the baseline climate; "
               "resp(+4K)=p4K-baseline, resp(-4K)=m4K-baseline, "
               "S=resp(+4K)+resp(-4K); all same-member self-differences on the "
               "1 deg common grid (phase2lib TARGET_GRID)"),
    "ourrun": {
        "baseline_dir": OUR_BASE, "p4K_dir": OUR_P4K, "m4K_dir": OUR_M4K,
        "members": {m: f"seed {SEED_OF[m]}" for m in MEMBERS},
        "perturbation_convention": ("whole-field +/-4 K SST shift, freezing point "
                                    "NOT truncated (documented, hashed, "
                                    "manifest-bound; PROVENANCE_FINDINGS.md)"),
    },
    "counterfactual_absence": (
        "NO amip-m4K / aimip-m4k data exists: neither CMIP6 nor the official "
        "cBottle AIMIP submission ran a -4K experiment. The -4K response and the "
        "symmetry residual S are OURRUN-INTERNAL only; no archive/CMIP6 symmetry "
        "cross-check is possible (stated, not skipped)."),
    "ood_note": (
        "-4K is out-of-distribution: the -4K SST field has ~33.1% of cells below "
        "the 271.35 K seawater freezing point (baseline 2.25%, +4K 0.11%; "
        "scripts/pm4k_subfreeze_stats.csv), and our whole-field shift does not "
        "truncate at the freezing point. S_rms_highlat_* columns localise where "
        "the symmetry breaks."),
    "metrics": {
        "gmean": "global cos-lat weighted mean of the field (phase2lib.coslat_mean)",
        "rms": "global cos-lat weighted spatial RMS = sqrt(<x^2>_w) over finite cells",
        "antisym_index_gmean": "|S_gmean| / mean(|resp(+4K)_gmean|,|resp(-4K)_gmean|); 0=odd-symmetric",
        "antisym_index_rms": "S_rms / mean(resp(+4K)_rms, resp(-4K)_rms); 0=odd-symmetric",
        "S_gmean_over_seedspread": "|S global mean| / 4-seed spread of S global mean",
    },
    "tas_region_boxes": region,
    "n_fields": len(rows),
}
json_path = os.path.join(OUTD, "symmetry_table.json")
with open(json_path, "w") as fh:
    json.dump({"meta": meta,
               "rows": [{k: _finite(v) for k, v in r.items()} for r in rows]},
              fh, indent=1)
print("wrote", json_path)

# response maps (tas + pr: +4K, -4K, S, + members)
ds_out = xr.Dataset({
    "tas_resp_p4K": tas["rp4_mean"], "tas_resp_m4K": tas["rm4_mean"],
    "tas_symres_S": tas["S_mean"],
    "pr_resp_p4K": keep["pr"]["rp4_mean"], "pr_resp_m4K": keep["pr"]["rm4_mean"],
    "pr_symres_S": keep["pr"]["S_mean"],
})
ds_out.attrs["title"] = "Phase 3 +/-4K response + symmetry residual maps (1 deg), PRELIMINARY"
ds_out.attrs["note"] = ("resp_p4K = p4K-baseline; resp_m4K = m4K-baseline; "
                        "symres_S = resp_p4K + resp_m4K (odd-symmetric => 0). "
                        "ourrun 4-seed mean, same-member self-differences.")
nc_path = os.path.join(OUTD, "response_maps_pm4K_tas_pr.nc")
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
    vals = np.concatenate([np.asarray(f.values, dtype="float64").ravel() for f in fields_])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, list(pcts))
    m = max(abs(lo), abs(hi))
    m = float(np.ceil(m)) if m >= 2 else float(np.ceil(m * 20) / 20)
    return -m, m


def add_boxes(ax):
    for (la0, la1, lo0, lo1) in [BOXES["Siberia_50-70N_60-140E"],
                                 BOXES["Canada_50-70N_120-60W"]]:
        ax.add_patch(mpatches.Rectangle(
            (lo0, la0), lo1 - lo0, la1 - la0, transform=PC,
            fill=False, edgecolor="k", linewidth=1.1, linestyle="--"))


def na_panel(ax, txt):
    ax.set_global()
    ax.coastlines(linewidth=0.4, color="0.6")
    ax.text(0.5, 0.5, txt, transform=ax.transAxes, ha="center", va="center",
            fontsize=11, color="0.35", wrap=True,
            bbox=dict(boxstyle="round", fc="0.93", ec="0.6"))


# -- tas -4K version of the triptych (archive/CMIP6 columns explicitly N/A)
vmin, vmax = sym_range([tas["rp4_mean"], tas["rm4_mean"]])
r1 = region["Siberia_50-70N_60-140E"]
r2 = region["Canada_50-70N_120-60W"]
fig, axes = plt.subplots(1, 3, figsize=(19, 5.6),
                         subplot_kw={"projection": ccrs.Robinson()})
g_m4 = rows[0]["resp_m4K_gmean"]
im = axes[0].pcolormesh(tas["rm4_mean"].lon, tas["rm4_mean"].lat,
                        tas["rm4_mean"].values, transform=PC, cmap="RdBu_r",
                        vmin=vmin, vmax=vmax, shading="auto")
axes[0].coastlines(linewidth=0.5); axes[0].set_global(); add_boxes(axes[0])
axes[0].set_title(f"ourrun 4-seed mean  m4K minus baseline (seeds 42-45)\n"
                  f"global mean {g_m4:+.2f} K", fontsize=10)
na_panel(axes[1], "official archive -4K\nNOT AVAILABLE\n(aimip-m4k was never run)")
na_panel(axes[2], "CMIP6 MMM -4K\nDOES NOT EXIST\n(no amip-m4K experiment)")
fig.suptitle(("PRELIMINARY | tas response to uniform -4 K SST (OUT-OF-DISTRIBUTION: "
              "~33% of SST cells below 271.35 K freezing point, not truncated) | "
              "1979-2014, 1 deg | no archive/CMIP6 -4K counterfactual exists"),
             fontsize=11)
cb = fig.colorbar(im, ax=[axes[0]], orientation="horizontal", fraction=0.05,
                  pad=0.07, extend="both", shrink=0.8)
cb.set_label("tas response [K]")
notes = (f"box means [K]  Siberia {r1['resp_m4K']:+.2f}  Canada {r2['resp_m4K']:+.2f}  "
         f"(compare +4K:  Siberia {r1['resp_p4K']:+.2f}  Canada {r2['resp_p4K']:+.2f})")
fig.text(0.5, 0.02, notes, ha="center", fontsize=8)
fig.savefig(os.path.join(FIGD, "tas_response_m4K_triptych.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figure tas m4K triptych done", flush=True)

# -- tas -4K per-seed 2x2
fig, axes = plt.subplots(2, 2, figsize=(13, 7.6),
                         subplot_kw={"projection": ccrs.Robinson()})
for ax, m in zip(axes.ravel(), MEMBERS):
    da = tas["rm4_members"][m]
    im = ax.pcolormesh(da.lon, da.lat, da.values, transform=PC, cmap="RdBu_r",
                       vmin=vmin, vmax=vmax, shading="auto")
    ax.coastlines(linewidth=0.5); ax.set_global(); add_boxes(ax)
    ax.set_title(f"{m} (seed {SEED_OF[m]}): global mean {rows[0][f'resp_m4K_{m}_gmean']:+.4f} K",
                 fontsize=10)
fig.suptitle(("PRELIMINARY | ourrun tas response per seed to uniform -4 K SST "
              f"(m4K minus baseline) | seed-spread {rows[0]['resp_m4K_seedspread']:.2g} K"),
             fontsize=12)
cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06,
                  extend="both", shrink=0.5)
cb.set_label("tas response [K]")
fig.savefig(os.path.join(FIGD, "tas_response_m4K_seeds_2x2.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figure tas m4K seeds done", flush=True)

# -- tas symmetric residual S (0-centred)
S_da = tas["S_mean"]
srow = rows[0]
smax = float(np.ceil(spatial_rms(S_da) * 3 * 20) / 20)
smax = max(smax, 0.1)
fig = plt.figure(figsize=(11, 6.2))
ax = plt.axes(projection=ccrs.Robinson())
im = ax.pcolormesh(S_da.lon, S_da.lat, S_da.values, transform=PC, cmap="RdBu_r",
                   vmin=-smax, vmax=smax, shading="auto")
ax.coastlines(linewidth=0.5); ax.set_global(); add_boxes(ax)
ax.set_title(("tas symmetric residual  S = resp(+4K) + resp(-4K)\n"
              f"global mean {srow['S_symres_gmean']:+.4f} K   spatial RMS {srow['S_symres_rms']:.4f} K   "
              f"(|resp| RMS ~ {0.5*(srow['resp_p4K_rms']+srow['resp_m4K_rms']):.2f} K, "
              f"antisym_rms {srow['antisym_index_rms']:.3f})\n"
              f"high-lat N RMS {srow['S_rms_highlat_N_55-90']:.3f} | high-lat S RMS "
              f"{srow['S_rms_highlat_S_90-55S']:.3f} | tropics RMS {srow['S_rms_tropics_30S-30N']:.3f} K"),
             fontsize=10)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, extend="both", shrink=0.7)
cb.set_label("tas symmetric residual S [K]  (0 = perfect odd symmetry)")
fig.savefig(os.path.join(FIGD, "tas_symmetric_residual.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figure tas symmetric residual done", flush=True)

# -- pr symmetric residual S (0-centred, mm/day)
fac, _ = p2l.display_transform("pr")
prS = keep["pr"]["S_mean"] * fac
prow = next(r for r in rows if r["field"] == "pr")
pmax = float(np.ceil(spatial_rms(prS) * 3 * 100) / 100)
pmax = max(pmax, 0.05)
fig = plt.figure(figsize=(11, 6.2))
ax = plt.axes(projection=ccrs.Robinson())
im = ax.pcolormesh(prS.lon, prS.lat, prS.values, transform=PC, cmap="BrBG",
                   vmin=-pmax, vmax=pmax, shading="auto")
ax.coastlines(linewidth=0.5); ax.set_global()
ax.set_title(("PRELIMINARY (REFERENCE tier) | pr symmetric residual  S = resp(+4K)+resp(-4K)\n"
              f"global mean {prow['S_symres_gmean']*fac:+.4f} mm/day   "
              f"spatial RMS {prow['S_symres_rms']*fac:.4f} mm/day   "
              f"antisym_rms {prow['antisym_index_rms']:.3f}"),
             fontsize=10)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, extend="both", shrink=0.7)
cb.set_label("pr symmetric residual S [mm/day]")
fig.savefig(os.path.join(FIGD, "pr_symmetric_residual.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figure pr symmetric residual done", flush=True)

print("DONE in %.1fs" % (time.time() - t0))
