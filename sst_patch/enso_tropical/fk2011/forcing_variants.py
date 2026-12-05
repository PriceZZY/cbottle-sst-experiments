"""Which reconstruction choice moves the TIO/TPO ratio of area-integrated forcing (F&K 2011: 30%)?
Diagnostic only; prints a table. Same conventions as make_forcing.py."""
import sys
import numpy as np
import xarray as xr

hd = xr.open_dataset(sys.argv[1])
sst = hd["sst"].where(hd["sst"] > -100.0)
lat = hd["latitude"].values.astype("f8")
lon = hd["longitude"].values.astype("f8")
lon360 = np.mod(lon, 360.0)
cos = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
tpo = ((lat[:, None] >= -15) & (lat[:, None] <= 15)) & ((lon360[None, :] >= 172) & (lon360[None, :] <= 285))
tio = ((lat[:, None] >= -30) & (lat[:, None] <= 30)) & ((lon360[None, :] >= 40) & (lon360[None, :] <= 120))


def djf_stack(y0, y1):
    out = []
    for y in range(y0, y1 + 1):
        s = sst.sel(time=slice(f"{y}-12-01", f"{y + 1}-02-28"))
        assert s.sizes["time"] == 3
        out.append(s.mean("time").values.astype("f8"))
    return np.stack(out)


def idx(anom, box):
    v = anom[:, box]
    w = cos[box]
    return np.array([np.nansum(a * w) / np.sum(w * np.isfinite(a)) for a in v])


def ratio(comp, thr=0.0):
    a_p = np.where(tpo & np.isfinite(comp) & (comp > thr), comp, 0.0)
    a_i = np.where(tio & np.isfinite(comp) & (comp > thr), comp, 0.0)
    return (a_i * cos).sum() / (a_p * cos).sum(), a_p.max(), a_i.max()


y0, y1 = 1950, 2000
D = djf_stack(y0, y1)
yrs = np.arange(y0, y1 + 1)
n34 = ((lat[:, None] >= -5) & (lat[:, None] <= 5)) & ((lon[None, :] >= -170) & (lon[None, :] <= -120))
n3 = ((lat[:, None] >= -5) & (lat[:, None] <= 5)) & ((lon[None, :] >= -150) & (lon[None, :] <= -90))


def detrend(D):
    t = yrs - yrs.mean()
    out = D.copy()
    ok = np.isfinite(D).all(axis=0)
    X = D[:, ok]
    b = (t[:, None] * (X - X.mean(0))).sum(0) / (t ** 2).sum()
    out[:, ok] = X - b[None, :] * t[:, None]
    return out


rows = []
for name, Dv in (("raw", D), ("detrended", detrend(D))):
    anom = Dv - np.nanmean(Dv, axis=0)
    for iname, box in (("nino34", n34), ("nino3", n3)):
        v = idx(anom, box)
        top = np.argsort(v)[::-1][:5]
        comp = np.nanmean(anom[top], axis=0)
        r, mp, mi = ratio(comp)
        r25, _, _ = ratio(comp, 0.25)
        rows.append((name, iname, ",".join(str(yrs[i]) for i in top), r, r25, mp, mi))
print("anomalies | index | winters (Dec year) | TIO/TPO | TIO/TPO (>0.25K only) | max TPO | max TIO")
for r in rows:
    print(f"{r[0]:9s} | {r[1]:6s} | {r[2]} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.2f} | {r[6]:.2f}")
# per-winter contributions for the raw nino34 choice
anom = D - np.nanmean(D, axis=0)
v = idx(anom, n34)
print("raw nino34 top 8:", [(int(yrs[i]), round(float(v[i]), 2)) for i in np.argsort(v)[::-1][:8]])
for i in np.argsort(v)[::-1][:8]:
    r, mp, mi = ratio(anom[i])
    print(f"  single winter {yrs[i]}: TIO/TPO {r:.3f}, max TPO {mp:.2f}, max TIO {mi:.2f}")
