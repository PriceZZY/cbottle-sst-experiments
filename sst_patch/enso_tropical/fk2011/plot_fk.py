"""Comparison figure: Fletcher & Kushner (2011) Figs. 3 and 5 next to the public cBottle response to the same forcing.

usage: plot_fk.py RESULTS_JSON MAPS_NPZ CROPS_DIR FORCING_FACTS_JSON OUT_STEM
"""
import json
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

res_p, maps_p, crops, facts_p, stem = sys.argv[1:6]
res = json.load(open(res_p))
fac = json.load(open(facts_p))
m = np.load(maps_p)
lat1, lon1, levels = m["lat1"], m["lon1"], [int(x) for x in m["levels"]]
ARMS = [("tpo", "TPO: tropical Pacific warming"), ("tio", "TIO: tropical Indian Ocean warming"),
        ("tip", "TIP: both together")]
POS = [v for v in range(20, 401, 20)]
NEG = [-v for v in POS[::-1]]
FK8 = res["fk_fig8_pcapZ850_m_approx"]


def fmt(d, unit, nd=0):
    f = f"{{:+.{nd}f}}"
    return f"{f.format(d['mean'])} {unit} [{f.format(d['lo95'])}, {f.format(d['hi95'])}]"


def padded(paths):
    ims = [mpimg.imread(p) for p in paths]
    H = max(i.shape[0] for i in ims)
    W = max(i.shape[1] for i in ims)
    out = []
    for i in ims:
        c = np.ones((H, W, i.shape[2]), dtype=i.dtype)
        y0, x0 = (H - i.shape[0]) // 2, (W - i.shape[1]) // 2
        c[y0:y0 + i.shape[0], x0:x0 + i.shape[1]] = i
        out.append(c)
    return out


fig = plt.figure(figsize=(12.5, 17.6))
gs = fig.add_gridspec(5, 3, height_ratios=[1.0, 1.0, 0.80, 0.80, 0.40], hspace=0.32, wspace=0.14,
                      left=0.095, right=0.985, top=0.925, bottom=0.015)
fig.suptitle("JF response to El Niño-type tropical SST warming: Fletcher & Kushner (2011, GFDL AM2) vs public cBottle",
             fontsize=13, fontweight="bold", y=0.986)
sub = ("Same forcing as F&K: HadISST composite of the five warmest DJF El Niños 1950-2001 "
       f"({', '.join(w.replace('/19', '/') for w in fac['selected_winters'])}), warm anomalies only, in their TPO and TIO boxes. "
       f"cBottle: {res['n_times']} paired January-February snapshots per experiment (warmed minus control, same noise), "
       "control = 1979-2014 monthly climatological SST. Contour interval 20 m in all panels; dashed = negative.")
fig.text(0.5, 0.957, "\n".join(textwrap.wrap(sub, 150)), ha="center", va="center", fontsize=9.2)

fk3 = padded([f"{crops}/fk3_{a}.png" for a, _ in ARMS])
fk5 = padded([f"{crops}/fk5_{a}.png" for a, _ in ARMS])
axes_rows = [[], [], [], []]
for j, (a, title) in enumerate(ARMS):
    ax = fig.add_subplot(gs[0, j])
    ax.imshow(fk3[j])
    ax.set_axis_off()
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=4)
    axes_rows[0].append(ax)

    ax = fig.add_subplot(gs[1, j], projection=ccrs.NorthPolarStereo(central_longitude=0))
    ax.set_extent([-180, 180, 15, 90], ccrs.PlateCarree())
    f, lonc = add_cyclic_point(m[f"{a}_dZ200_wave"], coord=lon1)
    ax.contour(lonc, lat1, f, levels=POS, colors="#d7191c", linewidths=1.3, linestyles="solid",
               transform=ccrs.PlateCarree())
    ax.contour(lonc, lat1, f, levels=NEG, colors="#2c3e9e", linewidths=1.3, linestyles="dashdot",
               transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.5, color="0.35")
    for la in (30, 60):
        ax.plot(np.linspace(-180, 180, 361), np.full(361, la), color="0.4", lw=0.5, transform=ccrs.PlateCarree())
    for lo in (0, 90, 180, 270):
        ax.plot([lo, lo], [15, 90], color="0.4", lw=0.5, transform=ccrs.PlateCarree())
    ax.set_title("PNA-like index of Z500: " + fmt(res["Q3_pna_Z500_m"][a], "m"), fontsize=8.6, pad=3)
    axes_rows[1].append(ax)

    ax = fig.add_subplot(gs[2, j])
    ax.imshow(fk5[j])
    ax.set_axis_off()
    ax.set_title(f"F&K Fig. 8, polar cap (>60N) Z850: about {FK8[a]:+.0f} m", fontsize=8.6, pad=3)
    axes_rows[2].append(ax)

    ax = fig.add_subplot(gs[3, j])
    z = m[f"{a}_dZ_zonal"]
    keep = lat1 >= 0
    X, Y = np.meshgrid(lat1[keep], levels)
    zz = z[:, keep]
    cp = ax.contour(X, Y, zz, levels=POS, colors="#d7191c", linewidths=1.3, linestyles="solid")
    cn = ax.contour(X, Y, zz, levels=NEG, colors="#2c3e9e", linewidths=1.3, linestyles="dashdot")
    for c in (cp, cn):
        if len(c.levels):
            ax.clabel(c, fmt="%d", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(1000, 10)
    ax.set_xlim(0, 90)
    ax.set_yticks([1000, 100, 10])
    ax.set_yticklabels(["1000", "100", "10"])
    ax.minorticks_off()
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xticklabels(["20N", "40N", "60N", "80N"])
    ax.tick_params(labelsize=8)
    for lev in levels:
        ax.plot([87.5, 90], [lev, lev], color="k", lw=0.9)
    if j == 0:
        ax.set_ylabel("Pressure (hPa)", fontsize=8.5)
    ax.set_title("cBottle polar cap (>60N) Z850: " + fmt(res["Q1_pcap_Z850_m"][a], "m") + "\n"
                 "U10 at 55-65N: " + fmt(res["Q4_U10_55_65N_ms"][a], "m/s", 2), fontsize=8.4, pad=3)
    axes_rows[3].append(ax)

row_lab = ["F&K 2011 Fig. 3 (AM2)\n200-hPa wave height", "cBottle (this work)\n200-hPa wave height",
           "F&K 2011 Fig. 5 (AM2)\nzonal-mean height", "cBottle (this work)\nzonal-mean height"]
for lab, axs in zip(row_lab, axes_rows):
    bb = axs[0].get_position()
    fig.text(0.006, (bb.y0 + bb.y1) / 2, lab, rotation=90, ha="left", va="center", fontsize=9, color="0.15",
             fontweight="bold")

cr = res["criteria"]
desc = [("S1_pcapZ850_TPO_pos", "TPO raises polar-cap Z850 (negative NAM)"),
        ("S2_pcapZ850_TIO_neg", "TIO lowers polar-cap Z850 (positive NAM)"),
        ("S3_pcapZ850_TIP_cancellation", "TIP: TPO and TIO largely cancel"),
        ("S4_PNA_TPO_pos", "TPO: positive PNA"),
        ("S5_PNA_TIO_neg", "TIO: negative PNA"),
        ("S6_U10_TPO_neg", "TPO weakens the polar vortex"),
        ("S7_U10_TIO_pos", "TIO strengthens the polar vortex")]
ax = fig.add_subplot(gs[4, :])
ax.set_axis_off()
head = (f"Signs as in F&K, fixed before the run: {res['n_met_of_7']} of 7 met. Brackets: 95% intervals, bootstrap over "
        "days; an interval that includes 0 counts as not met.")
items = [f"{'MET' if cr[k] else 'not met'}: {t}" for k, t in desc]
body = ["  " + "   |   ".join(items[0:3]), "  " + "   |   ".join(items[3:5]), "  " + "   |   ".join(items[5:7])]
notes = (f"Notes. F&K state that their TIO forcing is 30% of TPO's (area integral); our composite gave "
         f"{fac['tio_over_tpo_ratio_unscaled'] * 100:.0f}%, so TIO is scaled by {fac['tio_scale_factor']:.2f}. "
         "F&K values from their Fig. 8 are read off the plot. cBottle has 8 pressure levels (short ticks inside the "
         "right edge of the zonal-mean panels), so its stratosphere is only 50 and 10 hPa. cBottle draws independent snapshots and "
         "does not integrate in time: a similar response shows that it has learned the link between these SST patterns and "
         "the circulation, not that it simulates the dynamical pathway.")
txt = "\n".join([head] + body + textwrap.wrap(notes, 165))
ax.text(0.0, 1.0, txt, ha="left", va="top", fontsize=9, linespacing=1.5)

fig.savefig(stem + ".png", dpi=150)
fig.savefig(stem + ".pdf")
print("saved", stem)
