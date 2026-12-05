"""GFMIP sensitivity products from patch experiments (protocol eqs. 2-5).

Inputs come from a build_patches manifest (per-patch dSST fields, <dSST_p>,
amplitudes) plus per-patch scalar responses df_p and standard errors se_p
(e.g. global-mean dt2m from sampler runs). Pure numpy.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.io import netcdf_file

import patchlib as pl


def load_manifest(manifest_path):
    with open(manifest_path) as f:
        return json.load(f)


def load_patch_set(manifest_path):
    """Read everything a manifest references.

    Returns (fields, dmeans, amps, lat, lon) with fields (P, nlat, nlon).
    """
    manifest = load_manifest(manifest_path)
    base = os.path.dirname(os.path.abspath(manifest_path))
    fields, dmeans, amps = [], [], []
    for rec in manifest["files"]:
        path = os.path.join(base, rec["filename"])
        with netcdf_file(path, "r", mmap=False) as f:
            fields.append(f.variables["dsst"][:].astype("float64"))
            lat = f.variables["lat"][:].astype("float64")
            lon = f.variables["lon"][:].astype("float64")
        dmeans.append(float(rec["ocean_mean_dsst_K"]))
        amps.append(float(rec["amp"]))
    return np.stack(fields), np.asarray(dmeans), np.asarray(amps), lat, lon


def _one_group(fields, dmeans, df, se):
    """Eq. (3) value map + propagated SE for one single-sign patch group."""
    c = df / dmeans                     # per-patch sensitivity estimates
    s = se / dmeans
    den = fields.sum(axis=0)            # exactly 0.0 where no patch covers
    num = np.tensordot(c, fields, axes=(0, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(den != 0.0, num / den, np.nan)
        w = fields / den                # w_{p,i} = dSST_{p,i} / sum_p dSST_{p,i}
        var = np.tensordot(s ** 2, w ** 2, axes=(0, 0))
        sem = np.where(den != 0.0, np.sqrt(var), np.nan)
    return val, sem


def _pair_mean(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    return np.where(both, 0.5 * (a + b), np.where(np.isfinite(a), a, b))


def _pair_se(sa, sb):
    # Warm and cold ensembles are independent, so errors add in quadrature.
    both = np.isfinite(sa) & np.isfinite(sb)
    return np.where(both, 0.5 * np.sqrt(sa ** 2 + sb ** 2),
                    np.where(np.isfinite(sa), sa, sb))


def sensitivity_maps(fields, dmeans, df, se):
    """Normalized-derivative maps (GFMIP eq. 3) for warm / cold / +- groups.

    fields (P, nlat, nlon); dmeans (P,) = <dSST_p> (same sign as A_p);
    df, se (P,) = response change and its standard error. Returns
    {'warm', 'cold', 'pm'}, each {'value', 'se', 'sig'} with 'sig' =
    |value| > 2*se (False where NaN) and NaN at uncovered grid cells.
    'pm' averages warm and cold; where only one exists it falls back to it.
    """
    fields = np.asarray(fields, dtype="float64")
    dmeans = np.asarray(dmeans, dtype="float64")
    df = np.asarray(df, dtype="float64")
    se = np.asarray(se, dtype="float64")
    if np.any(dmeans == 0.0):
        raise ValueError("patch with <dSST> = 0 (fully land-covered?) carries no signal")
    if not (np.isfinite(df).all() and np.isfinite(se).all() and (se >= 0).all()):
        raise ValueError("df must be finite, se finite and >= 0")
    nan = np.full(fields.shape[1:], np.nan)
    out = {}
    for name, sel in (("warm", dmeans > 0), ("cold", dmeans < 0)):
        if sel.any():
            val, sem = _one_group(fields[sel], dmeans[sel], df[sel], se[sel])
            out[name] = {"value": val, "se": sem}
        else:
            out[name] = {"value": nan.copy(), "se": nan.copy()}
    out["pm"] = {"value": _pair_mean(out["warm"]["value"], out["cold"]["value"]),
                 "se": _pair_se(out["warm"]["se"], out["cold"]["se"])}
    for group in out.values():
        with np.errstate(invalid="ignore"):
            group["sig"] = np.abs(group["value"]) > 2.0 * group["se"]
    return out


def reconstruct(g_map, dsst, lat, ocean_mask):
    """GFMIP eq. (5): df ~= sum_i g_i * a_i * dSST_i / a_tot.

    a = cos(lat), a_tot = sum of a over ocean cells. NaN entries of g
    (uncovered cells) contribute 0 -- dSST is exactly 0 there by construction.
    """
    a = np.broadcast_to(pl.area_weights(lat)[:, None], np.asarray(dsst).shape)
    oc = ocean_mask == 1.0
    g0 = np.where(np.isfinite(g_map), g_map, 0.0)
    return float((g0 * a * dsst)[oc].sum() / a[oc].sum())


def local_remote_split(response, patch_field, amp, lat):
    """Area-weighted mean of a response field inside vs outside the footprint.

    Footprint = |dSST_p| >= |A_p|/2 (the half-amplitude contour of GFMIP
    Fig. 2; taken as a magnitude so cooling patches, A < 0, work too).
    Weights cos(lat) over the whole globe -- atmospheric response fields are
    defined over land as well.
    """
    a = np.broadcast_to(pl.area_weights(lat)[:, None], np.asarray(response).shape)
    inside = np.abs(patch_field) >= abs(amp) / 2.0
    r = np.asarray(response, dtype="float64")
    ai, ao = a[inside], a[~inside]
    out = {"n_inside": int(inside.sum()),
           "area_frac_inside": float(ai.sum() / a.sum())}
    out["inside_mean"] = float((r[inside] * ai).sum() / ai.sum()) if ai.size else float("nan")
    out["outside_mean"] = float((r[~inside] * ao).sum() / ao.sum()) if ao.size else float("nan")
    return out
