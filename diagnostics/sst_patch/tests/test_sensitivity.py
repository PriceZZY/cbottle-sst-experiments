#!/usr/bin/env python3
"""Synthetic-data self-test for sensitivity.py (tests 4-6 of the work card
plus eq.-5 reconstruction and the local/remote split).
Run:  python3 sst_patch/tests/test_sensitivity.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sst_patch/
import patchlib as pl  # noqa: E402
import sensitivity as sn  # noqa: E402

FAILURES = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


LAT, LON = pl.canonical_grid()
MASK = np.ones((180, 360))
MASK[np.ix_((LAT >= 30) & (LAT <= 45), (LON >= 280) & (LON <= 320))] = 0.0  # continent
OC = MASK == 1.0
W = np.broadcast_to(pl.area_weights(LAT)[:, None], (180, 360))
A_TOT = W[OC].sum()

LAYOUT = pl.layout_gfmip(amp=2.0)
FIELDS = np.stack([pl.patch_field(p, LAT, LON, MASK) for p in LAYOUT])
DMEANS = np.array([pl.patch_stats(f, LAT, MASK)[0] for f in FIELDS])


def linear_df(g):
    """Strictly linear responses: df_p = sum_i g_i a_i dSST_p,i / a_tot."""
    ga = g * W
    return np.array([(ga * FIELDS[p])[OC].sum() / A_TOT for p in range(len(FIELDS))])


def smooth_g():
    # Variation scales (360 deg) are deliberately much larger than patch
    # widths (20 x 80 deg) so the patch-averaging quantization stays small.
    return (2.0 + 0.5 * np.sin(np.deg2rad(LAT))[:, None]
            + 0.2 * np.cos(np.deg2rad(LON))[None, :])


def test_recovery():
    g_const = np.full((180, 360), 3.0)
    maps = sn.sensitivity_maps(FIELDS, DMEANS, linear_df(g_const), np.full(len(LAYOUT), 0.1))
    err = np.abs(maps["warm"]["value"][OC] - 3.0).max()
    check("4 constant g recovered to 1e-12", err < 1e-12, f"max err {err:.2e}")

    g = smooth_g()
    maps = sn.sensitivity_maps(FIELDS, DMEANS, linear_df(g), np.full(len(LAYOUT), 0.1))
    err = np.abs(maps["warm"]["value"][OC] - g[OC]).max()
    med = np.median(np.abs(maps["warm"]["value"][OC] - g[OC]))
    # Bound = lon-term amplitude (0.2, unrecoverable at the polar rings where
    # the only covering patch is full-circle and averages over all longitudes)
    # plus lat smoothing of the 0.5*sin(lat) term across a 20-deg patch.
    check("4 smooth g recovered (patch-scale quantization)", err < 0.25,
          f"max err {err:.4f}, median {med:.4f}")
    check("4 NaN outside coverage, finite on covered ocean",
          np.isnan(maps["warm"]["value"][~OC]).all()
          and np.isfinite(maps["warm"]["value"][OC]).all())

    df = linear_df(g)
    # eq. 5 is exact for the exact g; with the estimated map the error is the
    # map's own quantization carried through the same weighted sum.
    rec_exact = sn.reconstruct(g, FIELDS[0], LAT, MASK)
    rec_est = sn.reconstruct(maps["warm"]["value"], FIELDS[0], LAT, MASK)
    check("4 eq.5 exact for exact g", abs(rec_exact - df[0]) < 1e-12,
          f"{rec_exact:.15f} vs {df[0]:.15f}")
    rel = abs(rec_est - df[0]) / abs(df[0])
    check("4 eq.5 with estimated map ~ quantization level", rel < 0.02, f"rel err {rel:.2e}")


def test_sig_mask():
    # Single warm patch: value = df/<dSST>, SE = se/<dSST> (w = 1), so the
    # significance mask reduces to |value| > 2*SE by construction.
    f, dm = FIELDS[:1], DMEANS[:1]
    cov = f[0] != 0.0
    weak = sn.sensitivity_maps(f, dm, dm * 1.0, dm * 0.6)["warm"]   # 1 < 2*0.6
    strong = sn.sensitivity_maps(f, dm, dm * 2.0, dm * 0.1)["warm"]  # 2 > 2*0.1
    check("4 sig mask = |value| > 2*SE", not weak["sig"][cov].any()
          and strong["sig"][cov].all())
    check("4 sig False where value is NaN", not weak["sig"][~cov].any())


def test_monte_carlo_se():
    rng = np.random.default_rng(12345)
    sel = np.array([abs(p.lat_c) == 20.0 for p in LAYOUT])  # two rings, 18 patches
    F, dm = FIELDS[sel], DMEANS[sel]
    g = smooth_g()
    ga = g * W
    df = np.array([(ga * F[p])[OC].sum() / A_TOT for p in range(len(F))])
    se_p = 0.03 * np.abs(dm) + 0.002
    ana = sn.sensitivity_maps(F, dm, df, se_p)["warm"]["se"]

    den = F.sum(axis=0)
    cov = den != 0.0
    flat = F.reshape(len(F), -1)[:, cov.ravel()]
    n_draws, chunk = 2000, 250
    acc_sum = np.zeros(flat.shape[1])
    acc_sq = np.zeros(flat.shape[1])
    for _ in range(n_draws // chunk):
        eps = rng.normal(size=(chunk, len(F))) * se_p          # response noise
        vals = ((df + eps) / dm) @ flat / den[cov]             # eq. 3 per draw
        acc_sum += vals.sum(axis=0)
        acc_sq += (vals ** 2).sum(axis=0)
    mc_std = np.sqrt(acc_sq / n_draws - (acc_sum / n_draws) ** 2)
    rel = np.abs(mc_std - ana[cov]) / ana[cov]
    check("5 MC(2000) vs analytic SE: median < 3%", np.median(rel) < 0.03,
          f"median {np.median(rel):.3%}, p95 {np.quantile(rel, 0.95):.3%}, max {rel.max():.3%}")
    check("5 MC(2000) vs analytic SE: p95 < 10%", np.quantile(rel, 0.95) < 0.10,
          f"n cells {cov.sum()}")


def test_warm_cold_cancellation():
    sel = np.array([abs(p.lat_c) == 20.0 for p in LAYOUT])
    Fw = FIELDS[sel]
    Fc = np.stack([pl.patch_field(pl.Patch(p.id, p.lat_c, p.lon_c, p.dlat_full,
                                           p.dlon_full, -2.0), LAT, LON, MASK)
                   for p in np.array(LAYOUT, dtype=object)[sel]])
    dw = np.array([pl.patch_stats(f, LAT, MASK)[0] for f in Fw])
    dc = np.array([pl.patch_stats(f, LAT, MASK)[0] for f in Fc])
    g, q = 1.5, 3.0
    df = np.concatenate([g * dw + q * dw ** 2,     # warm: linear + quadratic
                         g * dc + q * dc ** 2])    # cold (dc = -dw)
    maps = sn.sensitivity_maps(np.concatenate([Fw, Fc]), np.concatenate([dw, dc]),
                               df, np.ones_like(df) * 0.05)
    cov = (Fw.sum(axis=0) != 0.0) & OC
    bias_w = np.abs(maps["warm"]["value"][cov] - g).max()
    err_pm = np.abs(maps["pm"]["value"][cov] - g).max()
    check("6 quadratic term visible in warm-only map", bias_w > 0.01, f"bias {bias_w:.4f}")
    check("6 warm/cold average cancels even term to 1e-12", err_pm < 1e-12,
          f"max err {err_pm:.2e}")


def test_local_remote():
    p = next(p for p in LAYOUT if p.lat_c == 20.0 and abs(p.lon_c - 180.0) < 1e-9)
    f = pl.patch_field(p, LAT, LON, MASK)
    inside = np.abs(f) >= 1.0  # |A|/2 with A = 2 K
    resp = np.where(inside, 3.0, 1.0)
    split = sn.local_remote_split(resp, f, 2.0, LAT)
    check("7 local/remote split means", abs(split["inside_mean"] - 3.0) < 1e-12
          and abs(split["outside_mean"] - 1.0) < 1e-12,
          f"in {split['inside_mean']:.6f}, out {split['outside_mean']:.6f}")
    check("7 footprint nonempty on ocean", split["n_inside"] > 0,
          f"{split['n_inside']} cells, area frac {split['area_frac_inside']:.4f}")


def main():
    test_recovery()
    test_sig_mask()
    test_monte_carlo_se()
    test_warm_cold_cancellation()
    test_local_remote()
    print(f"\n{'ALL PASS' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
