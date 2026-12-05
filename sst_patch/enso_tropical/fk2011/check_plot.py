"""Plot the SST condition change the model actually received on a map.
The condition tensor is in HEALPIX_PAD_XY order (cbottle/datasets/dataset_3d.py reorders NEST -> HEALPIX_PAD_XY);
it is reordered back to NEST before regridding."""
import sys
import numpy as np
import torch
import earth2grid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

d = sys.argv[1]
lat = np.arange(-89.5, 90, 1.0)
lon = np.arange(0.5, 360, 1.0)
src = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
reg = earth2grid.get_regridder(src, earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))).to(torch.float64)
fig, axs = plt.subplots(3, 1, figsize=(10, 9), subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)})
for ax, arm in zip(axs, ("tpo", "tio", "tip")):
    x = np.load(f"{d}/check_condition_change_{arm}.npy")
    xn = earth2grid.healpix.reorder(torch.from_numpy(x.astype("f8")), earth2grid.healpix.HEALPIX_PAD_XY,
                                    earth2grid.healpix.PixelOrder.NEST)
    m = reg(xn).numpy()
    cs = ax.contourf(lon, lat, np.where(m > 0.05, m, np.nan), levels=[0.05, 0.25, 0.5, 1, 1.5, 2, 2.5, 3],
                     cmap="Reds", transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.5)
    ax.set_extent([0, 359.9, -45, 45], crs=ccrs.PlateCarree())
    ax.set_title(f"{arm}: SST condition change seen by the model (K), max {x.max():.2f}", fontsize=9)
    plt.colorbar(cs, ax=ax, shrink=0.7)
fig.savefig(f"{d}/check_condition_change.png", dpi=110, bbox_inches="tight")
print("ok")
