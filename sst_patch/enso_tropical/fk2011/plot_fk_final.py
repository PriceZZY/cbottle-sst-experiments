"""Comparison figure: Fletcher & Kushner (2011) Figs. 3 and 5 next to the public cBottle response to the same forcing.

usage: plot_fk_final.py RESULTS_JSON MAPS_NPZ CROPS_DIR FORCING_FACTS_JSON OUT_STEM

Presentation-only changes to the frozen plot_fk.py, made after the main results were seen (no quantity, interval or
criterion changes): subtitle says "rebuilt following F&K" and names the TIO scaling; contour legend spelled out; panels
with no contour say so and give the largest |dZ|; F&K Fig. 8 values printed as read (-22.5, not rounded); a result
paragraph built from the JSON (with guards that stop the script if the wording no longer fits the numbers); OLR over
the warmed boxes (pre-registered Q5) added; last caveat sentence reworded.
"""
import json
import re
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


fig = plt.figure(figsize=(12.5, 20.6))
gs = fig.add_gridspec(5, 3, height_ratios=[1.0, 1.0, 0.80, 0.80, 1.12], hspace=0.30, wspace=0.14,
                      left=0.095, right=0.985, top=0.934, bottom=0.008)
fig.suptitle("JF response to El Niño-type tropical SST warming: Fletcher & Kushner (2011, GFDL AM2) vs public cBottle",
             fontsize=13, fontweight="bold", y=0.988)
sub = ("Forcing rebuilt following F&K: HadISST composite of the five warmest DJF El Niños 1950-2001 "
       f"({', '.join(w.replace('/19', '/') for w in fac['selected_winters'])}), warm anomalies only, in their TPO and TIO boxes "
       "(TIO scaled to the 30% of TPO that F&K state; see notes). "
       f"cBottle: {res['n_times']} paired January-February snapshots per experiment (warmed minus control, same noise), "
       "control = 1979-2014 monthly climatological SST. Contour interval 20 m in all panels, as in F&K; "
       "red solid = positive, blue dash-dot = negative.")
fig.text(0.5, 0.963, "\n".join(textwrap.wrap(sub, 150)), ha="center", va="center", fontsize=9.2)


ANN = {}


def no_contour_note(ax, field, key):
    mx = float(np.nanmax(np.abs(field)))
    ANN[key] = mx
    if mx < POS[0]:
        ax.text(0.5, 0.5, f"no contour: |ΔZ| < {POS[0]} m everywhere\n(largest |ΔZ| in this panel = {mx:.0f} m)",
                transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.25",
                bbox=dict(facecolor="white", edgecolor="0.6", boxstyle="round,pad=0.4"))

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
        ax.text(45, la, f"{la}N", transform=ccrs.PlateCarree(), fontsize=7, color="0.3", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for lo in (0, 90, 180, 270):
        ax.plot([lo, lo], [15, 90], color="0.4", lw=0.5, transform=ccrs.PlateCarree())
    no_contour_note(ax, f[lat1 >= 15], f"{a}_dZ200_wave_north_of_15N_maxabs_m")
    ax.set_title("PNA-like index of Z500: " + fmt(res["Q3_pna_Z500_m"][a], "m"), fontsize=8.6, pad=3)
    axes_rows[1].append(ax)

    ax = fig.add_subplot(gs[2, j])
    ax.imshow(fk5[j])
    ax.set_axis_off()
    ax.set_title(f"F&K Fig. 8, polar cap (>60N) Z850: about {FK8[a]:+g} m", fontsize=8.6, pad=3)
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
    no_contour_note(ax, zz, f"{a}_dZ_zonal_0_90N_maxabs_m")
    if j == 0:
        ax.set_ylabel("Pressure (hPa)", fontsize=8.5)
    ax.set_title("cBottle polar cap (>60N) Z850: " + fmt(res["Q1_pcap_Z850_m"][a], "m") + "\n"
                 "Δ zonal wind at 10 hPa, 55-65N: " + fmt(res["Q4_U10_55_65N_ms"][a], "m/s", 2), fontsize=8.4, pad=3)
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
q1, q2, q3, q4 = (res["Q1_pcap_Z850_m"], res["Q2_pcap_Z_m_by_level"], res["Q3_pna_Z500_m"], res["Q4_U10_55_65N_ms"])
olr = res["Q5_olr_box_Wm2"]
# guards: the result paragraph below is worded for these signs and sizes; stop if the numbers do not fit it
assert q3["tpo"]["lo95"] > 0 and FK8["tpo"] > 0 > FK8["tip"] > FK8["tio"]
assert q1["tpo"]["hi95"] < 0 and all(q2["tpo"][lev]["hi95"] < 0 for lev in q2["tpo"])
assert q4["tpo"]["lo95"] > 0
assert q1["tio"]["hi95"] < 0 and abs(q1["tio"]["mean"]) < abs(FK8["tio"]) / 2
assert abs(q1["tip"]["mean"] - q1["tpo"]["mean"]) < abs(q1["tip"]["mean"] - FK8["tip"])
assert olr["tpo"]["TPO_box"]["hi95"] < 0 and olr["tio"]["TIO_box"]["hi95"] < 0
result = (f"Result. Polar-cap (>60N) Z850, cBottle vs AM2 (F&K Fig. 8): TPO {q1['tpo']['mean']:+.0f} m vs about {FK8['tpo']:+g} m; "
          f"TIO {q1['tio']['mean']:+.0f} m vs about {FK8['tio']:+g} m; TIP {q1['tip']['mean']:+.0f} m vs about {FK8['tip']:+g} m. "
          "So in cBottle the TPO polar-cap response has the opposite sign to AM2's (heights fall at all eight cBottle levels), "
          "the TIO polar-cap response is much smaller, and TIP stays close to TPO instead of the partial cancellation in AM2. "
          f"Under TPO, the zonal wind at 10 hPa, 55-65N, increases by {q4['tpo']['mean']:.1f} m/s in cBottle; F&K report a weaker "
          "polar vortex under TPO in AM2. TPO gives a positive four-point PNA-like Z500 index in cBottle "
          f"({q3['tpo']['mean']:+.0f} m); F&K describe a positive PNA-like wave pattern in AM2. Mean OLR over each experiment's "
          f"forcing box falls by {-olr['tpo']['TPO_box']['mean']:.1f} W/m2 in TPO and {-olr['tio']['TIO_box']['mean']:.1f} W/m2 in TIO.")
head = (f"cBottle meets {res['n_met_of_7']} of 7 criteria (F&K's signs). Six were fixed before the main run. During batch 4, the polar-cap "
        "Z850 cancellation criterion (TIP) was revised to follow F&K Fig. 8; it uses point estimates only. For each of the other six, the 95% "
        "day-bootstrap interval (in brackets) must lie on the specified side of zero.")
items = [f"{'MET' if cr[k] else 'not met'}: {t}" for k, t in desc]
body = ["  " + "   |   ".join(items[0:3]), "  " + "   |   ".join(items[3:5]), "  " + "   |   ".join(items[5:7])]
notes = (f"Notes. F&K state that their TIO forcing is 30% of TPO's (area integral); our composite gave "
         f"{fac['tio_over_tpo_ratio_unscaled'] * 100:.0f}% (on the HadISST grid), so TIO is scaled by {fac['tio_scale_factor']:.2f}. "
         "cBottle control: 1979-2014 AIMIP ERA5 monthly SST climatology; the warming is applied to ocean input cells only. "
         "AM2: forcing switched on 1 December, January-February averaged; cBottle: paired January-February snapshots. "
         "AM2 values from F&K Fig. 8 are read off the plot (about +-1 m). The PNA-like index uses the four Wallace-Gutzler "
         "centres of Z500 (raw height differences). Map extents and cross-section aspect ratios differ between the F&K and cBottle rows; "
         "compare locations using coastlines, latitude and pressure. cBottle has 8 pressure levels (short ticks inside the "
         "right edge of the zonal-mean panels), so its stratosphere is only 50 and 10 hPa. cBottle draws independent snapshots and "
         "does not integrate in time, so this compares the SST-circulation relation it learned from data with AM2's simulated "
         "response; it does not test the dynamical pathway that F&K diagnose.")
def keep_units(t):  # keep each number with its unit
    return re.sub(r"(\d) (m|m/s|W/m2|hPa)\b", "\\1\u00a0\\2", t)


res_lines = textwrap.wrap(keep_units(result), 132, break_on_hyphens=False)
rest = "\n".join(textwrap.wrap(keep_units(head), 165, break_on_hyphens=False) + body
                 + textwrap.wrap(keep_units(notes), 165, break_on_hyphens=False))
fs, lsp = 9.0, 1.5
ax_h_pt = ax.get_position().height * fig.get_figheight() * 72.0
ax.text(0.0, 1.0, "\n".join(res_lines), ha="left", va="top", fontsize=9.6, linespacing=lsp, fontweight="bold")
y2 = 1.0 - (len(res_lines) * 9.6 * lsp + 0.9 * fs * lsp) / ax_h_pt
ax.text(0.0, y2, rest, ha="left", va="top", fontsize=fs, linespacing=lsp)

fig.savefig(stem + ".png", dpi=150)
with open(stem + "_annotations.json", "w") as fh:
    json.dump(ANN, fh, indent=1)
fig.savefig(stem + ".pdf")
print("saved", stem)
