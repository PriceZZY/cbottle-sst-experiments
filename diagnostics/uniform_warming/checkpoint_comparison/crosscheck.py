"""Independent cross-check: land/ocean means directly on HEALPix (equal-area pixels), land mask = the archive's
1-degree ocean_mask sampled at each pixel centre (nearest). Also writes per-sample regional means (1-degree path)."""
import glob, os, sys, csv, numpy as np, xarray as xr, torch, earth2grid
ref = xr.open_dataset(sys.argv[1])[["ocean_mask"]].load()
src = earth2grid.healpix.Grid(level=6, pixel_order=earth2grid.healpix.PixelOrder.NEST)
plat, plon = np.asarray(src.lat, "f8"), ((np.asarray(src.lon, "f8") + 180) % 360) - 180
ilat = np.clip(np.floor(plat + 90).astype(int), 0, 179); ilon = np.clip(np.floor(plon + 180).astype(int), 0, 359)
land_hpx = ref.ocean_mask.values[ilat, ilon] == 0
lat, lon = ref.lat.values, ref.lon.values
reg = earth2grid.get_regridder(src, earth2grid.latlon.LatLonGrid(lat=list(lat), lon=list(lon))).to(torch.float64)
w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360)); om = ref.ocean_mask.values
boxes = {"siberia": (50, 70, 60, 140), "canada": (50, 70, -120, -60)}
masks = {"global": np.ones_like(om, bool), "ocean": om == 1, "land": om == 0}
for k, (a0, a1, o0, o1) in boxes.items():
    masks[k] = (lat[:, None] >= a0) & (lat[:, None] <= a1) & (lon[None, :] >= o0) & (lon[None, :] <= o1)
for d in sys.argv[2:]:
    rows, hp_land, hp_ocean = [], [], []
    for f in sorted(glob.glob(os.path.join(d, "batch_*.npz"))):
        z = np.load(f); i = list(z["channels"]).index("tas")
        r = (z["warm"][:, i] - z["ctrl"][:, i]).astype("f8")
        hp_land.append(r[:, land_hpx].mean(1)); hp_ocean.append(r[:, ~land_hpx].mean(1))
        ll = reg(torch.as_tensor(r)).numpy()
        for t, x in zip(z["timestamp"], ll):
            rows.append([np.datetime64(int(t), "s").astype(str)] + [float((x * w2 * m).sum() / (w2 * m).sum()) for m in masks.values()])
    hl, ho = np.concatenate(hp_land), np.concatenate(hp_ocean)
    name = os.path.basename(os.path.normpath(d))
    print(name, "N", len(hl), "HEALPix-direct land %.3f ocean %.3f" % (hl.mean(), ho.mean()), "land pixel frac %.3f" % land_hpx.mean())
    with open(f"analysis/per_sample_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["time"] + list(masks)); w.writerows(rows)
