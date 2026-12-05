import time, hashlib, json
import numpy as np
import fsspec
import xarray as xr
import netCDF4

URL = ("https://zenodo.org/api/records/17065758/files/"
       "ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc/content")
OUT = "$CBOTTLE_WORK/sst/aimip_land_sea_mask_0p25.nc"
ZENODO_RECORD = "17065758"
CONCEPT_DOI = "10.5281/zenodo.16782372"

t0 = time.time()
fs = fsspec.filesystem("http")
f = fs.open(URL, block_size=4 * 1024 * 1024)
ds = xr.open_dataset(f, engine="h5netcdf")
lsm = ds["land_sea_mask"].load()
lat = ds["latitude"].load()
lon = ds["longitude"].load()
print("loaded land_sea_mask in %.1fs" % (time.time() - t0))

lat_v = np.asarray(lat.values, dtype=np.float64)
lon_v = np.asarray(lon.values, dtype=np.float64)
m = np.asarray(lsm.values, dtype=np.float64)

print("lat: n=%d first5=%s last5=%s step=%.4f" %
      (lat_v.size, lat_v[:5], lat_v[-5:], lat_v[1] - lat_v[0]))
print("lon: n=%d first5=%s last5=%s step=%.4f" %
      (lon_v.size, lon_v[:5], lon_v[-5:], lon_v[1] - lon_v[0]))
uniq = np.unique(m)
print("land_sea_mask: min=%.6f max=%.6f n_unique=%d" %
      (m.min(), m.max(), uniq.size))
print("  first 12 unique:", uniq[:12])
print("  frac==0:", float((m == 0).mean()),
      " frac==1:", float((m == 1).mean()),
      " frac in(0,1):", float(((m > 0) & (m < 1)).mean()))
print("  global mean (unweighted):", float(m.mean()))
# cosine-weighted land fraction (rough global land area fraction ~0.29)
w = np.cos(np.deg2rad(lat_v))[:, None] * np.ones((1, lon_v.size))
print("  cos-weighted mean:", float((m * w).sum() / w.sum()))
# spot checks: Sahara (~23N,10E) should be land~1; mid-Pacific (0N,200E) ocean~0
def nearest(arr, val):
    return int(np.argmin(np.abs(arr - val)))
iy = nearest(lat_v, 23.0); ix = nearest(lon_v, 10.0)
print("  Sahara(23N,10E) lsm=%.3f (lat=%.2f lon=%.2f)" % (m[iy, ix], lat_v[iy], lon_v[ix]))
iy = nearest(lat_v, 0.0); ix = nearest(lon_v, 200.0)
print("  Pacific(0N,200E) lsm=%.3f (lat=%.2f lon=%.2f)" % (m[iy, ix], lat_v[iy], lon_v[ix]))
iy = nearest(lat_v, 40.0); ix = nearest(lon_v, 280.0)
print("  US(40N,280E) lsm=%.3f" % m[iy, ix])

# write compact netCDF (mask + coords only), no perturbation
nc = netCDF4.Dataset(OUT, "w", format="NETCDF4")
nc.createDimension("latitude", lat_v.size)
nc.createDimension("longitude", lon_v.size)
vlat = nc.createVariable("latitude", "f8", ("latitude",))
vlon = nc.createVariable("longitude", "f8", ("longitude",))
vm = nc.createVariable("land_sea_mask", "f4", ("latitude", "longitude"),
                       zlib=True, complevel=4)
vlat[:] = lat_v
vlon[:] = lon_v
vm[:] = m.astype(np.float32)
vlat.units = "degrees_north"
vlon.units = "degrees_east"
vm.long_name = "ERA5 land-sea mask (land fraction) extracted from AIMIP-1 forcing"
nc.source_url = URL
nc.zenodo_record = ZENODO_RECORD
nc.zenodo_concept_doi = CONCEPT_DOI
nc.extracted_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
nc.close()

h = hashlib.sha256()
with open(OUT, "rb") as fh:
    for c in iter(lambda: fh.read(1 << 20), b""):
        h.update(c)
print("WROTE", OUT, "sha256", h.hexdigest())
