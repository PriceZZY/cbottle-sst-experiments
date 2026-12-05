"""Figure for Chris (2026-11-21): F&K (2011) Fig. 2 (AM2 OLR) next to the public cBottle precipitation response.

usage: plot_precip.py PRECIP_SIG_NPZ CROPS_DIR OUT_STEM

Left column: the four panels of F&K (2011) Fig. 2, cropped exactly at their frames (0-360E, 36S-36N) and placed on the
same axes as the cBottle panels. Right column: cBottle precipitation response (mean over 472 paired times), blank where
the pointwise t test on the 59 daily means gives p >= 0.05. Nothing is computed here except masking and plotting.
"""
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.feature as cfeature

sig_p, crops, stem = sys.argv[1:4]
m = np.load(sig_p)
lat1, lon1 = m["lat1"], m["lon1"]
ROWS = [("tip", "a_TIP", "TIP\n(both regions)"), ("tpo", "b_TPO", "TPO\n(tropical Pacific)"),
        ("tio", "c_TIO", "TIO\n(tropical Indian Ocean)"), ("sum", "d_SUM", "TPO + TIO\n(sum of the two)")]
BOXES = {"tpo": [(172, 285, -15, 15)], "tio": [(40, 120, -30, 30)],
         "tip": [(172, 285, -15, 15), (40, 120, -30, 30)], "sum": [(172, 285, -15, 15), (40, 120, -30, 30)]}
LEV = [-16, -8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8, 16]
cols = plt.get_cmap("RdBu")(np.linspace(0.02, 0.98, len(LEV) + 1))
cols[len(LEV) // 2] = (1, 1, 1, 1)                         # the -0.5..0.5 bin is white
CMAP = ListedColormap(cols)
NORM = BoundaryNorm(LEV, CMAP.N, extend="both")

coast = []
for geom in cfeature.COASTLINE.geometries():
    for line in getattr(geom, "geoms", [geom]):
        x, y = np.asarray(line.coords).T
        x = np.mod(x, 360.0)
        cut = np.where(np.abs(np.diff(x)) > 180)[0] + 1
        coast += [(xs, ys) for xs, ys in zip(np.split(x, cut), np.split(y, cut)) if len(xs) > 1]


def frame(ax):
    ax.set_xlim(0, 360)
    ax.set_ylim(-36, 36)
    ax.set_aspect("auto")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xticklabels(["0", "90E", "180", "90W", "0"], fontsize=8)
    ax.set_yticks([-30, 0, 30])
    ax.set_yticklabels(["30S", "0", "30N"], fontsize=8)


fig = plt.figure(figsize=(13.0, 15.4))
gs = fig.add_gridspec(4, 2, hspace=0.22, wspace=0.06, left=0.105, right=0.99, top=0.848, bottom=0.122)
fig.suptitle("JF tropical response to El Niño-type SST warming:\nFletcher & Kushner (2011, GFDL AM2) OLR vs public "
             "cBottle precipitation", fontsize=13.5, fontweight="bold", y=0.985)
fig.text(0.5, 0.918, "How to read the cBottle column: in AM2, the convective heating that comes with the tropical "
         "rainfall changes generates the extratropical wave response.\ncBottle has no such step: it generates rainfall "
         "and circulation together, as parts of one sample drawn from what it learned from data.\nThese maps show the "
         "rainfall cBottle produces for each SST pattern; they cannot be read as the forcing of its circulation response.",
         ha="center", va="center", fontsize=10.2, color="#7a0000",
         bbox=dict(boxstyle="round,pad=0.5", fc="#fff3f0", ec="#b00000", lw=1.2))
fig.text(0.105 + 0.4425 / 2, 0.852, "F&K (2011) Fig. 2, GFDL AM2: OLR response (shading and white contours,\n"
         "every 10 W m$^{-2}$; blue = lower OLR, consistent with enhanced deep convection)\n"
         "and 200-hPa velocity potential response (black contours)",
         ha="center", va="bottom", fontsize=9.6)
fig.text(0.5475 + 0.4425 / 2, 0.852, "Public cBottle: precipitation response (mm day$^{-1}$; blue = wetter);\n"
         "white where |response| < 0.5 mm day$^{-1}$ or not significant at the 5% level",
         ha="center", va="bottom", fontsize=9.6)

for r, (arm, crop, label) in enumerate(ROWS):
    axl = fig.add_subplot(gs[r, 0])
    axl.imshow(mpimg.imread(f"{crops}/fk2_{crop}.png"), extent=(0, 360, -36, 36), aspect="auto", interpolation="lanczos")
    frame(axl)
    axl.text(-0.097, 0.5, label, transform=axl.transAxes, ha="center", va="center", rotation=90, fontsize=10.5,
             fontweight="bold")
    axr = fig.add_subplot(gs[r, 1])
    z = np.where(m[f"{arm}_p"] < 0.05, m[f"{arm}_dpr_mean"], np.nan)
    zc = np.concatenate([z, z[:, :1]], axis=1)              # cyclic column at 360E
    lc = np.concatenate([lon1, [360.0]])
    pc = axr.pcolormesh(lc, lat1, zc, cmap=CMAP, norm=NORM, shading="nearest", rasterized=True)
    for xs, ys in coast:
        axr.plot(xs, ys, color="0.35", lw=0.55)
    for x0, x1, y0, y1 in BOXES[arm]:
        axr.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="0.15", lw=0.9, ls=(0, (4, 3)))
    for x in (90, 180, 270):
        axr.axvline(x, color="0.6", lw=0.5)
    for y in (-30, 0, 30):
        axr.axhline(y, color="0.6", lw=0.5)
    frame(axr)
    axr.set_yticklabels([])

cax = fig.add_axes([0.5475 + 0.06, 0.094, 0.4425 - 0.12, 0.011])
cb = fig.colorbar(pc, cax=cax, orientation="horizontal", ticks=LEV, extend="both")
cb.ax.tick_params(labelsize=8)
cb.ax.set_xticklabels([f"{v:g}".replace("-", "\u2212") for v in LEV])
cb.set_label("cBottle precipitation response (mm day$^{-1}$)", fontsize=9)
notes = ("cBottle: the same samples as the previous figure (472 Jan-Feb times = 59 days x 8; control and perturbed SST "
         "sampled with the same noise). Response = perturbed - control, averaged over all times. Significance: two-sided "
         "Student t test on the 59 daily-mean differences at each grid point (no correction for multiple testing). "
         "Sum = TPO response + TIO response. Velocity potential is not shown for cBottle because meridional wind was not "
         "saved. Dashed boxes (right column): warmed regions (TPO 15S-15N, 172E-75W; TIO 30S-30N, 40E-120E, scaled so that its "
         "area-integrated warming is 30% of TPO's). Left column reproduced from Fletcher & Kushner (2011), J. Climate 24, "
         "778-794, Fig. 2.")
notes = "\n".join(textwrap.wrap(notes, 205))
fig.text(0.015, 0.018, notes, ha="left", va="bottom", fontsize=7.6, color="0.25")
fig.savefig(stem + ".png", dpi=150)
fig.savefig(stem + ".pdf")
print("saved", stem)
