#!/usr/bin/env python3
"""Self-test for the pre-launch input audit (runner_core.audit_inputs) and
the make_extra_conditions constructor (work card cBottle-G3r2 §6 / §7, R7
#1/#2 regressions).  Synthetic mask + layout + patches (build_patches.build)
+ extras (make_extra_conditions.build_conditions); every deliberate
corruption must be caught and named.  Run:
python3 sst_patch/tests/test_inputs_audit.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sst_patch/
import build_patches as bp  # noqa: E402
import make_extra_conditions as mec  # noqa: E402
import patchlib as pl  # noqa: E402
import runner_core as rc  # noqa: E402

FAILURES = []
TOTAL = 0


def check(name, cond, info=""):
    global TOTAL
    TOTAL += 1
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))
    if not cond:
        FAILURES.append(name)


def force_no_earth2grid():
    """R7b #9: make `import earth2grid` fail deterministically whatever this
    machine has installed (None in sys.modules -> ImportError)."""
    saved = sys.modules.pop("earth2grid", None)
    sys.modules["earth2grid"] = None

    def restore():
        sys.modules.pop("earth2grid", None)
        sys.modules["earth2grid"] = saved      # may be None: stays missing
    return restore


def raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
        return None
    except Exception as e:
        return e


LAYOUT_ROWS = ("id,basin,lat_c,lon_c,dlat_full,dlon_full\n"
               "IP13,IP,-0.1,164.2,44,90\n"
               "IP04,IP,-0.1,74.0,44,90\n"
               "ATL36,ATL,-0.1,325.9,44,66\n"
               "OV1,IP,-0.1,165.0,44,90\n")


def write_mask(root):
    lat, lon = pl.canonical_grid()
    mask = np.ones((180, 360))
    mask[np.ix_((lat >= 30) & (lat <= 45), (lon >= 280) & (lon <= 320))] = 0.0
    mask_path = Path(root) / "mask.nc"
    with netcdf_file(str(mask_path), "w") as f:
        f.createDimension("lat", lat.size)
        f.createDimension("lon", lon.size)
        for name, arr in (("lat", lat), ("lon", lon)):
            v = f.createVariable(name, "d", (name,))
            v[:] = arr
        v = f.createVariable("ocean_mask", "d", ("lat", "lon"))
        v[:] = mask
    return mask_path, lat, lon, mask


def build_fixture(root):
    """Everything a run needs: mask, layout, patches (+manifest), extras from
    the shipped configs/extras_spec_v1.json (+manifest), geometry, hpx mask,
    and the config dict pointing at them."""
    mask_path, lat, lon, mask = write_mask(root)
    layout = Path(root) / "layout.csv"
    layout.write_text(LAYOUT_ROWS)
    pdir = Path(root) / "patches"
    bp.build(("csv", str(layout)), [2.0, -2.0], str(mask_path), "ocean_mask",
             str(pdir))
    edir = Path(root) / "extras"
    spec = json.loads((HERE.parent / "configs" / "extras_spec_v1.json").read_text())
    mec.build_conditions(spec, str(mask_path), str(layout), str(edir))
    geom = Path(root) / "hpx_geometry.npz"
    i = np.arange(rc.N_HPX, dtype="float64")
    plat = np.degrees(np.arcsin(1.0 - 2.0 * (i + 0.5) / rc.N_HPX))
    plon = np.mod(np.degrees(np.pi * (1.0 + 5.0 ** 0.5) * i), 360.0)
    np.savez(geom, lat=plat, lon=plon, nside=np.int64(64),
             pixel_order=np.array(["NEST"]))
    ilat = np.clip(np.floor(plat + 90.0).astype(int), 0, 179)
    ilon = np.floor(np.mod(plon, 360.0)).astype(int) % 360
    hpxmask = Path(root) / "hpx_ocean_mask.npz"
    np.savez(hpxmask, ocean=(mask[ilat, ilon] == 1.0))

    cfg = {
        "run_name": "audit", "out_root": "/x/y", "modality": "ERA5",
        "base_state": {"kind": "climatology", "clim_years": [1971, 2020]},
        "months": [1], "n_blocks": 2, "block_size": 4, "seed_base": 1,
        "time_seed": 2, "variables": ["t850"],
        "inputs": {"ocean_mask_nc": str(mask_path), "layout_csv": str(layout),
                   "geometry": str(geom), "hpx_ocean_mask": str(hpxmask)},
        "conditions": {"patch_manifest": str(pdir / "manifest.json"),
                       "patch_ids": ["IP13", "IP04"],
                       "extra_manifest": str(edir / "extra_manifest.json"),
                       "extra_ids": ["zero", "unif_p2", "unif_m2",
                                     "sum_IP13_ATL36_w", "sum_IP13_ATL36_c"]},
        "sampler": {"sampler_steps": 18, "sigma_max": 200.0}}
    return cfg, lat, lon, mask


def replace_file(path, field, lat, lon):
    """Overwrite a patch file in place (audit-fixture surgery)."""
    if os.path.exists(path):
        os.remove(path)
    pl.write_patch_nc(str(path), field, lat, lon)


def build_tampered_patches(root, name, layout_text=None, manifest_from=None,
                           mutate=None):
    """A second patches dir (fresh build), optionally from a different layout;
    then either copy a foreign manifest or mutate one file's field."""
    tdir = Path(root) / name
    tdir.mkdir(parents=True, exist_ok=True)
    mask_path = root / "mask.nc"
    layout = Path(root) / f"layout_{name}.csv"
    layout.write_text(layout_text or LAYOUT_ROWS)
    bp.build(("csv", str(layout)), [2.0, -2.0], str(mask_path), "ocean_mask",
             str(tdir))
    if manifest_from:
        shutil.copyfile(manifest_from, tdir / "manifest.json")
    if mutate:
        lat, lon = pl.canonical_grid()
        for fn, f in mutate(tdir, lat, lon).items():
            replace_file(tdir / fn, f, lat, lon)
    return tdir


def audit_with(cfg, **over):
    c = json.loads(json.dumps(cfg))
    for k, v in over.items():
        if k in ("patch_manifest", "patch_ids", "extra_manifest", "extra_ids"):
            c["conditions"][k] = v
        else:
            c["inputs"][k] = v
    problems, _notes = rc.audit_inputs(c)
    return problems


def main():
    root = Path(tempfile.mkdtemp(prefix="_tmp_audit_", dir=HERE))
    restore_e2g = force_no_earth2grid()     # deterministic skip notes everywhere
    try:
        cfg, lat, lon, mask = build_fixture(root)

        # ------------------------------------------------- 20 correct set passes
        problems, notes = rc.audit_inputs(cfg)
        check("20 correct fixture passes the audit with no problems",
              problems == [], "; ".join(problems)[:200])
        check("20 audit notes only carry the local earth2grid skip",
              all(n == "geometry vs earth2grid: not done (no earth2grid)"
                  for n in notes), str(notes))

        # ---------------------------------------------------- 21 centre shifted
        shifted = LAYOUT_ROWS.replace("IP13,IP,-0.1,164.2", "IP13,IP,0.9,164.2")
        tdir = build_tampered_patches(root, "shift", layout_text=shifted,
                                      manifest_from=cfg["conditions"]["patch_manifest"])
        problems = audit_with(cfg, patch_manifest=str(tdir / "manifest.json"))
        hit = [p for p in problems if "IP13" in p and "recomputed" in p]
        check("21 centre shifted 1 deg -> caught, patch and file named",
              len(hit) >= 1, str(hit[:1])[:140])

        # --------------------------------------------------- 22 amp sign flipped
        def flip(tdir, lat, lon):
            out = {}
            for fn in sorted(os.listdir(tdir)):
                if fn.startswith("dsst_IP13_A+2"):
                    f, _, _ = pl.read_patch_nc(str(tdir / fn))
                    out[fn] = -f
            return out
        tdir = build_tampered_patches(root, "flip", mutate=flip)
        problems = audit_with(cfg, patch_manifest=str(tdir / "manifest.json"))
        check("22 amp sign flipped in the warm file -> sign check + cold!=-warm caught",
              any("IP13" in p and "sign of amp" in p for p in problems)
              and any("cold != -warm" in p for p in problems),
              str([p for p in problems if "IP13" in p])[:160])

        # ------------------------------------------------------ 23 land nonzero
        def land(tdir, lat, lon):
            out = {}
            for fn in sorted(os.listdir(tdir)):
                if fn.startswith("dsst_IP04_A+2"):
                    f, _, _ = pl.read_patch_nc(str(tdir / fn))
                    f = f.copy()
                    f[np.ix_((lat >= 30) & (lat <= 45),
                             (lon >= 280) & (lon <= 300))] += 0.5   # land block
                    out[fn] = f
            return out
        tdir = build_tampered_patches(root, "land", mutate=land)
        problems = audit_with(cfg, patch_manifest=str(tdir / "manifest.json"))
        check("23 nonzero on land cells -> caught and named",
              any("IP04" in p and "land cells" in p for p in problems),
              str([p for p in problems if "land" in p])[:140])

        # ----------------------------------------------------- 24 cold != -warm
        def halfcold(tdir, lat, lon):
            out = {}
            for fn in sorted(os.listdir(tdir)):
                if fn.startswith("dsst_IP13_A-2"):
                    f, _, _ = pl.read_patch_nc(str(tdir / fn))
                    out[fn] = 0.5 * f
            return out
        tdir = build_tampered_patches(root, "halfcold", mutate=halfcold)
        problems = audit_with(cfg, patch_manifest=str(tdir / "manifest.json"))
        check("24 cold != -warm -> caught and named",
              any("cold != -warm" in p for p in problems),
              str([p for p in problems if "warm" in p])[:140])

        # ------------------------------------------------ 25 manifest sha mismatch
        tdir = build_tampered_patches(root, "sha")
        fn = next(f for f in sorted(os.listdir(tdir)) if f.startswith("dsst_IP04_A-2"))
        with open(tdir / fn, "ab") as f:
            f.write(b"\x00")                       # same field values, new bytes
        problems = audit_with(cfg, patch_manifest=str(tdir / "manifest.json"))
        check("25 file bytes changed -> sha256 mismatch named",
              any(fn in p and "sha256 mismatch" in p for p in problems),
              str([p for p in problems if "sha256" in p])[:140])

        # -------------------------------------------- 26 mask bookkeeping (patch)
        tdir = build_tampered_patches(root, "mcount")
        mp = tdir / "manifest.json"
        man = json.loads(mp.read_text())
        man["mask"]["n_ocean_cells"] = man["mask"]["n_ocean_cells"] + 7
        man["mask"]["sha256"] = "0" * 64
        mp.write_text(json.dumps(man, indent=2))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("26 mask ocean count / sha in manifest -> caught",
              any("n_ocean_cells" in p for p in problems)
              and any("mask sha256" in p for p in problems),
              str(problems)[:160])

        # R7b #1: the patch manifest's top-level mask hash is required
        # metadata — deleting the key (or a malformed value) is an audit
        # error, and load_conditions refuses too
        def mask_tampered(name, mutate_mask):
            tdir = build_tampered_patches(root, name)
            mp_ = tdir / "manifest.json"
            man_ = json.loads(mp_.read_text())
            mutate_mask(man_)
            mp_.write_text(json.dumps(man_, indent=2))
            return mp_

        def cfg_with_patch_manifest(mp_):
            c = json.loads(json.dumps(cfg))
            c["conditions"]["patch_manifest"] = str(mp_)
            return c

        mp2 = mask_tampered("nomasksha", lambda m: m["mask"].pop("sha256"))
        problems = audit_with(cfg, patch_manifest=str(mp2))
        check("26 R7b#1 mask.sha256 key deleted -> audit catches (was skipped)",
              any("mask.sha256 is missing" in p for p in problems),
              str([p for p in problems if "mask" in p])[:160])
        e = raises(rc.load_conditions, cfg_with_patch_manifest(mp2))
        check("26 R7b#1 mask.sha256 deleted -> load_conditions refuses "
              "(patch mask hash is required metadata)",
              isinstance(e, ValueError)
              and "mask_sha256" in str(e) and "null" in str(e), str(e)[:140])
        mp3 = mask_tampered("badmasksha", lambda m: m["mask"].update(sha256="zz"))
        problems = audit_with(cfg, patch_manifest=str(mp3))
        check("26 R7b#1 mask.sha256 not 64 hex -> caught",
              any("not 64 hexadecimal" in p for p in problems),
              str([p for p in problems if "mask" in p])[:160])
        mp4 = mask_tampered("nomaskobj", lambda m: m.pop("mask"))
        problems = audit_with(cfg, patch_manifest=str(mp4))
        check("26 R7b#1 whole mask object deleted -> caught",
              any("'mask' object" in p for p in problems),
              str([p for p in problems if "mask" in p])[:160])

        # ------------------------------------------------- 27 extra recipe mismatch
        edir2 = Path(root) / "extras_badrecipe"
        shutil.copytree(Path(cfg["conditions"]["extra_manifest"]).parent, edir2)
        lat2, lon2 = pl.canonical_grid()
        patches = {p.id: p for p in pl.layout_from_csv(str(root / "layout.csv"),
                                                       amp=None)}
        spec25 = {"kind": "uniform", "amp": 2.5, "region": "global_ocean"}
        replace_file(edir2 / "dsst_unif_p2.nc",
                     mec.build_field(spec25, lat2, lon2, mask, patches), lat2, lon2)
        problems = audit_with(cfg, extra_manifest=str(edir2 / "extra_manifest.json"))
        check("27 extra file != recipe recomputed from the record -> caught",
              any("unif_p2" in p and ("recipe" in p or "sha256" in p) for p in problems),
              str([p for p in problems if "unif_p2" in p])[:160])

        # ------------------------------------------------ 28 extra pair not opposite
        edir3 = Path(root) / "extras_badpair"
        edir3.mkdir()
        mask_path = str(root / "mask.nc")
        lat3, lon3, mask3 = pl.read_mask(mask_path)
        recs = []
        for cid, amp in (("a_w", 2.0), ("a_c", 3.0)):     # not opposite
            field = amp * mask3
            fn = f"dsst_{cid}.nc"
            pl.write_patch_nc(str(edir3 / fn), field, lat3, lon3)
            recs.append({"cond_id": cid, "kind": "uniform", "amp": amp,
                         "pair_id": "a_pair", "patch_id": None, "members": None,
                         "region": "global_ocean",
                         "mask_sha256": rc.sha256_file(mask_path),
                         "filename": fn, "sha256": rc.sha256_file(str(edir3 / fn)),
                         "ocean_mean_dsst_K": pl.patch_stats(field, lat3, mask3)[0],
                         "recipe": "uniform"})
        (edir3 / "extra_manifest.json").write_text(json.dumps(
            {"tool": "test", "conditions": recs}, indent=2))
        problems = audit_with(cfg, extra_manifest=str(edir3 / "extra_manifest.json"),
                              extra_ids=["a_w", "a_c"])
        check("28 pair_id with non-opposite amps -> caught",
              any("a_pair" in p and "opposites" in p for p in problems),
              str([p for p in problems if "pair" in p])[:140])

        # ------------------------------------------------------- 29 missing inputs
        problems = audit_with(cfg, geometry=str(root / "nope.npz"))
        check("29 missing geometry -> caught",
              any("geometry" in p for p in problems), str(problems)[:120])
        problems = audit_with(cfg, ocean_mask_nc=str(root / "nope.nc"))
        check("29 missing ocean mask -> caught, rest of the audit still runs",
              any("ocean mask" in p for p in problems), str(problems)[:120])

        # -------------------------------------------------- 30 extras constructor
        small = [
            {"cond_id": "z0", "kind": "zero", "amp": 0.0, "pair_id": None},
            {"cond_id": "u2", "kind": "uniform", "amp": 2.0, "pair_id": "u",
             "region": "global_ocean"},
            {"cond_id": "um2", "kind": "uniform", "amp": -2.0, "pair_id": "u",
             "region": "global_ocean"},
            {"cond_id": "p1", "kind": "patch_amp", "amp": 1.0, "pair_id": None,
             "patch_id": "IP13"},
        ]
        odir = Path(root) / "extras_small"
        man = mec.build_conditions(small, str(root / "mask.nc"),
                                   str(root / "layout.csv"), str(odir))
        check("30 zero: all-zero field, amp 0, pair null",
              not (pl.read_patch_nc(str(odir / "dsst_z0.nc"))[0] != 0.0).any()
              and man["conditions"][0]["amp"] == 0.0)
        u2, _, _ = pl.read_patch_nc(str(odir / "dsst_u2.nc"))
        check("30 uniform: amp * ocean mask exactly", np.array_equal(u2, 2.0 * mask))
        p1, _, _ = pl.read_patch_nc(str(odir / "dsst_p1.nc"))
        patches = {p.id: p for p in pl.layout_from_csv(str(root / "layout.csv"),
                                                       amp=None)}
        p13 = patches["IP13"]
        want = pl.patch_field(pl.Patch("IP13", p13.lat_c, p13.lon_c, p13.dlat_full,
                                       p13.dlon_full, 1.0), lat, lon, mask)
        check("30 patch_amp: layout patch recomputed at amp", np.array_equal(p1, want))
        sumf, _, _ = pl.read_patch_nc(
            str(Path(cfg["conditions"]["extra_manifest"]).parent
                / "dsst_sum_IP13_ATL36_w.nc"))
        a36 = patches["ATL36"]
        want_sum = (pl.patch_field(pl.Patch("IP13", p13.lat_c, p13.lon_c,
                                            p13.dlat_full, p13.dlon_full, 2.0),
                                   lat, lon, mask)
                    + pl.patch_field(pl.Patch("ATL36", a36.lat_c, a36.lon_c,
                                              a36.dlat_full, a36.dlon_full, 2.0),
                                     lat, lon, mask))
        check("30 patch_sum: member fields summed at the same amp",
              np.array_equal(sumf, want_sum))
        rec = man["conditions"][0]
        check("30 manifest records carry every INTERFACE §1 field",
              set(rec) == {"cond_id", "kind", "amp", "pair_id", "patch_id",
                           "members", "region", "mask_sha256", "filename",
                           "sha256", "ocean_mean_dsst_K", "recipe"}
              and rec["mask_sha256"] == rc.sha256_file(str(root / "mask.nc")))
        e = raises(mec.build_conditions, small, str(root / "mask.nc"),
                   str(root / "layout.csv"), str(odir))
        check("30 refuses to overwrite an existing extras dir",
              isinstance(e, ValueError) and "refusing" in str(e), str(e)[:90])
        e = raises(mec.build_field, {"kind": "zero", "amp": 0.5}, lat, lon, mask,
                   patches)
        check("30 zero with amp != 0 -> error", isinstance(e, ValueError), repr(e))
        e = raises(mec.build_field, {"kind": "uniform", "amp": 1.0,
                                     "region": "tropics"}, lat, lon, mask, patches)
        check("30 uniform with unsupported region -> error",
              isinstance(e, ValueError) and "global_ocean" in str(e), repr(e))
        e = raises(mec.build_conditions,
                   [{"cond_id": "ov", "kind": "patch_sum", "amp": 2.0,
                     "pair_id": None, "members": ["IP13", "OV1"]}],
                   str(root / "mask.nc"), str(root / "layout.csv"),
                   str(root / "extras_overlap"))
        check("30 patch_sum with overlapping members -> error naming them",
              isinstance(e, ValueError) and "IP13" in str(e) and "OV1" in str(e),
              str(e)[:120])
        # extras selected through load_conditions: order + records + sha checks
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["conditions"]["extra_ids"] = ["zero", "IP13_w1", "sum_IP13_ATL36_c"]
        conds = rc.load_conditions(cfg2)
        got = [(c["cond_id"], c["kind"], c["amp"], c["pair_id"]) for c in conds]
        check("30 load_conditions: base + patches + selected extras in manifest order",
              got == [("base", "base", None, None),
                      ("IP13_w", "patch", 2.0, "IP13_a2"),
                      ("IP13_c", "patch", -2.0, "IP13_a2"),
                      ("IP04_w", "patch", 2.0, "IP04_a2"),
                      ("IP04_c", "patch", -2.0, "IP04_a2"),
                      ("zero", "zero", 0.0, None),
                      ("IP13_w1", "patch_amp", 1.0, "IP13_a1"),
                      ("sum_IP13_ATL36_c", "patch_sum", -2.0, "sum_IP13_ATL36_a2")],
              str(got))

        # ------------------------------------------------------ 31 make_uniform
        r = subprocess.run([sys.executable, str(HERE.parent / "make_uniform.py")],
                           capture_output=True, text=True)
        check("31 make_uniform.py: exit 2 with the superseded notice",
              r.returncode == 2 and "make_extra_conditions.py" in r.stdout
              + r.stderr, f"rc={r.returncode}")

        # ------------------------------------- 32 hash_files with temp stand-ins
        ck = Path(root) / "ck.bin"
        ck.write_bytes(b"checkpoint-bytes")
        recs2 = rw_hash_files(["c1"], [str(ck)])
        check("32 hash_files temp stand-in: bytes + content sha256",
              recs2 == [{"name": "c1", "bytes": 16,
                         "sha256": rc.sha256_bytes(b"checkpoint-bytes")}], str(recs2))

        # ------------------------- 33 R7#1: manifest centre / width vs layout csv
        # (files untouched: only the new manifest-vs-csv check sees this)
        def tamper_patch_manifest(name, mutate_rec):
            tdir = build_tampered_patches(root, name)
            mp = tdir / "manifest.json"
            man = json.loads(mp.read_text())
            mutate_rec(man)
            mp.write_text(json.dumps(man, indent=2))
            return mp

        mp = tamper_patch_manifest("mlat", lambda m: m["files"][0].update(lat_c=2.9))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("33 manifest lat_c shifted (files unchanged) -> caught, named",
              any("IP13" in p and "lat_c" in p and "layout csv" in p
                  for p in problems),
              str([p for p in problems if "lat_c" in p])[:160])
        mp = tamper_patch_manifest("mwid", lambda m: m["files"][1].update(dlon_full=67.0))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("33 manifest dlon_full changed (files unchanged) -> caught, named",
              any("dlon_full" in p and "layout csv" in p for p in problems),
              str([p for p in problems if "dlon_full" in p])[:160])
        mp = tamper_patch_manifest("mlon360",
                                   lambda m: m["files"][0].update(lon_c=164.2 + 360.0))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("33 manifest lon_c shifted by exactly 360 -> accepted (cyclic)",
              not any("lon_c" in p for p in problems),
              str([p for p in problems if "lon_c" in p])[:160])
        # R7b #1: deleting a whole required key (not just changing its value)
        mp = tamper_patch_manifest("mdroplat", lambda m: m["files"][0].pop("lat_c"))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("33 R7b#1 patch record lat_c key deleted -> audit catches "
              "the missing key",
              any("missing key lat_c" in p for p in problems),
              str([p for p in problems if "lat_c" in p])[:160])
        c_drop = json.loads(json.dumps(cfg))
        c_drop["conditions"]["patch_manifest"] = str(mp)
        e = raises(rc.load_conditions, c_drop)
        check("33 R7b#1 patch record lat_c deleted -> load_conditions refuses "
              "(null required value)",
              isinstance(e, ValueError) and "lat_c" in str(e)
              and "null" in str(e), str(e)[:140])
        edir7 = Path(root) / "extras_droprregion"
        shutil.copytree(Path(cfg["conditions"]["extra_manifest"]).parent, edir7)
        em = json.loads((edir7 / "extra_manifest.json").read_text())
        for r in em["conditions"]:
            if r["cond_id"] == "unif_p2":
                r.pop("region")
        (edir7 / "extra_manifest.json").write_text(json.dumps(em, indent=2))
        problems = audit_with(cfg, extra_manifest=str(edir7 / "extra_manifest.json"))
        check("33 R7b#1 extra record region key deleted -> audit catches",
              any("missing key region" in p for p in problems),
              str([p for p in problems if "region" in p])[:160])

        # ---------------------------------- 34 R7#1: NaN / missing ocean mean
        mp = tamper_patch_manifest(
            "mnan", lambda m: m["files"][0].update(ocean_mean_dsst_K=float("nan")))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("34 patch ocean_mean_dsst_K = NaN -> caught (finite-safe compare)",
              any("ocean_mean_dsst_K" in p for p in problems),
              str([p for p in problems if "ocean_mean" in p])[:160])
        mp = tamper_patch_manifest("mdropmean",
                                   lambda m: m["files"][0].pop("ocean_mean_dsst_K"))
        problems = audit_with(cfg, patch_manifest=str(mp))
        check("34 patch ocean_mean_dsst_K key missing -> caught",
              any("missing key ocean_mean_dsst_K" in p for p in problems),
              str([p for p in problems if "ocean_mean" in p])[:160])
        edir4 = Path(root) / "extras_nanmean"
        shutil.copytree(Path(cfg["conditions"]["extra_manifest"]).parent, edir4)
        em = json.loads((edir4 / "extra_manifest.json").read_text())
        for r in em["conditions"]:
            if r["cond_id"] == "unif_p2":
                r["ocean_mean_dsst_K"] = float("nan")
        (edir4 / "extra_manifest.json").write_text(json.dumps(em, indent=2))
        problems = audit_with(cfg, extra_manifest=str(edir4 / "extra_manifest.json"))
        check("34 extra ocean_mean_dsst_K = NaN -> caught",
              any("unif_p2" in p and "ocean_mean_dsst_K" in p for p in problems),
              str([p for p in problems if "unif_p2" in p])[:160])

        # ------------------- 35 R7#1: warm IP13 and cold ATL36 on one pair_id
        edir5 = Path(root) / "extras_badshare"
        edir5.mkdir()
        lat5, lon5 = pl.canonical_grid()
        patches5 = {p.id: p for p in pl.layout_from_csv(str(root / "layout.csv"),
                                                        amp=None)}
        recs5 = []
        for cid, pid5, amp5 in (("IP13_w1", "IP13", 1.0), ("ATL36_c1", "ATL36", -1.0)):
            field = mec.build_field({"kind": "patch_amp", "amp": amp5,
                                     "patch_id": pid5}, lat5, lon5, mask, patches5)
            fn = f"dsst_{cid}.nc"
            pl.write_patch_nc(str(edir5 / fn), field, lat5, lon5)
            recs5.append({"cond_id": cid, "kind": "patch_amp", "amp": amp5,
                          "pair_id": "shared_a1", "patch_id": pid5, "members": None,
                          "region": None,
                          "mask_sha256": rc.sha256_file(str(root / "mask.nc")),
                          "filename": fn, "sha256": rc.sha256_file(str(edir5 / fn)),
                          "ocean_mean_dsst_K": pl.patch_stats(field, lat5, mask)[0],
                          "recipe": "patch_amp"})
        (edir5 / "extra_manifest.json").write_text(json.dumps(
            {"tool": "test", "conditions": recs5}, indent=2))
        problems = audit_with(cfg, extra_manifest=str(edir5 / "extra_manifest.json"),
                              extra_ids=["IP13_w1", "ATL36_c1"])
        check("35 warm IP13 + cold ATL36 sharing one pair_id -> caught: "
              "patch_id differs and fields are not negatives",
              any("shared_a1" in p and "patch_id differs" in p for p in problems)
              and any("shared_a1" in p and "exact negative" in p for p in problems),
              str([p for p in problems if "shared_a1" in p])[:200])

        # ------------------------------- 36 R7#1: patch / extra pair_id collision
        edir6 = Path(root) / "extras_collision"
        shutil.copytree(Path(cfg["conditions"]["extra_manifest"]).parent, edir6)
        em = json.loads((edir6 / "extra_manifest.json").read_text())
        for r in em["conditions"]:
            if r["cond_id"] == "unif_p2":
                r["pair_id"] = "IP13_a2"        # collides with the patch pair
        (edir6 / "extra_manifest.json").write_text(json.dumps(em, indent=2))
        problems = audit_with(cfg, extra_manifest=str(edir6 / "extra_manifest.json"))
        check("36 extra pair_id colliding with a patch pair -> caught",
              any("IP13_a2" in p and "both patch and extra" in p for p in problems),
              str([p for p in problems if "IP13_a2" in p])[:160])

        # ------------------------------------- 37 R7#2: HEALPix geometry gates
        geom_ok = Path(cfg["inputs"]["geometry"])
        with np.load(geom_ok, allow_pickle=False) as z:
            glat, glon = np.array(z["lat"]), np.array(z["lon"])

        def geom_variant(name, **arrays):
            p = Path(root) / f"geom_{name}.npz"
            np.savez(p, **arrays)
            return str(p)

        bad999 = geom_variant("999", lat=np.full_like(glat, 999.0),
                              lon=np.full_like(glon, 999.0),
                              nside=np.int64(64), pixel_order=np.array(["NEST"]))
        problems = audit_with(cfg, geometry=bad999)
        check("37 geometry all-999 coordinates -> caught",
              any("geometry" in p and ("lat outside" in p or "lon outside" in p)
                  for p in problems), str([p for p in problems if "geometry" in p])[:160])
        problems = audit_with(cfg, geometry=geom_variant(
            "nside1", lat=glat, lon=glon, nside=np.int64(1),
            pixel_order=np.array(["NEST"])))
        check("37 geometry nside 1 -> caught",
              any("nside" in p for p in problems), str(problems)[:140])
        problems = audit_with(cfg, geometry=geom_variant(
            "ring", lat=glat, lon=glon, nside=np.int64(64),
            pixel_order=np.array(["RING"])))
        check("37 geometry pixel_order RING -> caught",
              any("pixel_order" in p for p in problems), str(problems)[:140])
        # R7b #2: nside must be an integer SCALAR equal to 64 — never rescued
        # by int() truncation
        problems = audit_with(cfg, geometry=geom_variant(
            "nside649", lat=glat, lon=glon, nside=np.float64(64.9),
            pixel_order=np.array(["NEST"])))
        check("37 R7b#2 geometry nside 64.9 (float) -> caught, not truncated "
              "to 64",
              any("nside" in p and "integer scalar" in p for p in problems),
              str([p for p in problems if "nside" in p])[:160])
        problems = audit_with(cfg, geometry=geom_variant(
            "nside640", lat=glat, lon=glon, nside=np.float64(64.0),
            pixel_order=np.array(["NEST"])))
        check("37 R7b#2 geometry nside 64.0 float -> caught (type judged, not "
              "just value)",
              any("nside" in p and "integer scalar" in p for p in problems),
              str([p for p in problems if "nside" in p])[:160])
        problems = audit_with(cfg, geometry=geom_variant(
            "nsidearr", lat=glat, lon=glon, nside=np.array([64], dtype="int64"),
            pixel_order=np.array(["NEST"])))
        check("37 R7b#2 geometry nside shape (1,) -> caught (scalar required)",
              any("nside" in p and "integer scalar" in p for p in problems),
              str([p for p in problems if "nside" in p])[:160])
        problems = audit_with(cfg, geometry=geom_variant(
            "f32", lat=glat.astype("float32"), lon=glon,
            nside=np.int64(64), pixel_order=np.array(["NEST"])))
        check("37 geometry float32 lat -> caught",
              any("float64" in p for p in problems), str(problems)[:140])
        lon360 = glon.copy()
        lon360[7] = 360.0
        problems = audit_with(cfg, geometry=geom_variant(
            "lon360", lat=glat, lon=lon360, nside=np.int64(64),
            pixel_order=np.array(["NEST"])))
        check("37 geometry lon == 360 -> caught ([0, 360) is half-open)",
              any("lon outside" in p for p in problems), str(problems)[:140])

        # --------------------------- 38 R7#2: HEALPix mask regeneration gate
        alland = Path(root) / "hpx_allland.npz"
        np.savez(alland, ocean=np.zeros(rc.N_HPX, dtype=bool))
        problems = audit_with(cfg, hpx_ocean_mask=str(alland))
        check("38 all-land HEALPix mask -> caught by regeneration",
              any("regenerated" in p for p in problems),
              str([p for p in problems if "hpx" in p])[:160])
        with np.load(Path(cfg["inputs"]["hpx_ocean_mask"]), allow_pickle=False) as z:
            oc_ok = np.array(z["ocean"])
        flipped = oc_ok.copy()
        flipped[12345] = not flipped[12345]
        oneflip = Path(root) / "hpx_oneflip.npz"
        np.savez(oneflip, ocean=flipped)
        problems = audit_with(cfg, hpx_ocean_mask=str(oneflip))
        check("38 one flipped mask pixel -> caught",
              any("disagrees" in p and "1 pixels" in p for p in problems),
              str([p for p in problems if "hpx" in p])[:160])

        # --------------------- 39 R7#2/R7b#9: earth2grid comparison paths
        # Explicit sys.modules stand-ins: available+matching, available but
        # mismatching, and missing — the results must not depend on whether
        # this machine happens to have the real package installed.
        def install_fake_earth2grid(lat, lon):
            saved = sys.modules.pop("earth2grid", None)

            class _FakeGrid:
                def __init__(self, nside, pixel_order=None):
                    assert nside == 6 and pixel_order == "NEST"
                    self.lat, self.lon = lat, lon

            class _PO:
                NEST = "NEST"

            mod = types.ModuleType("earth2grid")
            mod.healpix = types.SimpleNamespace(
                PixelOrder=_PO,
                Grid=lambda nside, pixel_order=None: _FakeGrid(nside,
                                                               pixel_order))
            sys.modules["earth2grid"] = mod

            def restore():
                sys.modules.pop("earth2grid", None)
                sys.modules["earth2grid"] = saved      # may be None: missing
            return restore

        r1 = install_fake_earth2grid(glat.copy(), glon.copy())
        ok, reason = rc.compare_geometry_earth2grid(glat, glon)
        check("39 earth2grid available and matching -> (True, 'ok')",
              ok is True and reason == "ok", f"{ok} {reason}")
        probs, nts = rc.audit_inputs(cfg)
        check("39 audit with matching stand-in: no problems, no notes",
              probs == [] and nts == [], f"{probs[:1]} {nts}")
        glat_bad = glat.copy()
        glat_bad[11] += 1e-6
        ok, reason = rc.compare_geometry_earth2grid(glat_bad, glon)
        check("39 earth2grid available but one pixel shifted -> (False, named)",
              ok is False and "lat differs" in reason, f"{ok} {reason}")
        r1()
        r2 = install_fake_earth2grid(glat + 1e-3, glon)
        probs, _ = rc.audit_inputs(cfg)
        check("39 audit with mismatching stand-in -> problem",
              any("earth2grid" in p for p in probs), str(probs)[:140])
        r2()
        ok, reason = rc.compare_geometry_earth2grid(glat, glon)
        check("39 earth2grid missing (forced) -> (None, 'not done'), never "
              "silently ok",
              ok is None and "not done" in reason, f"{ok} {reason}")
        probs, nts = rc.audit_inputs(cfg)
        check("39 audit without earth2grid: no problems, exactly the skip note",
              probs == [] and nts == ["geometry vs earth2grid: not done "
                                      "(no earth2grid)"], str(nts))

        # --------------------------------------- 40 R7: configs v2 / sic
        spec1 = json.loads((HERE.parent / "configs" / "extras_spec_v1.json").read_text())
        spec2 = json.loads((HERE.parent / "configs" / "extras_spec_v2.json").read_text())
        check("40 extras_spec_v2.json = v1's 9 + ATL36_w1/c1 (patch_amp ±1)",
              spec2[:9] == spec1 and len(spec2) == 11
              and spec2[9] == {"cond_id": "ATL36_w1", "kind": "patch_amp",
                               "amp": 1.0, "pair_id": "ATL36_a1",
                               "patch_id": "ATL36"}
              and spec2[10] == {"cond_id": "ATL36_c1", "kind": "patch_amp",
                                "amp": -1.0, "pair_id": "ATL36_a1",
                                "patch_id": "ATL36"}, str(spec2[9:]))
        check("40 extras_spec_v2 validates (ids, kinds, opposite pairs)",
              raises(mec.validate_specs, spec2) is None)
        mainc = rc.load_config(str(HERE.parent / "configs" / "main.json"))
        check("40 main.json: 11 extras, extras_v2 manifest, main_v2, sic last",
              mainc["conditions"]["extra_ids"][-2:] == ["ATL36_w1", "ATL36_c1"]
              and len(mainc["conditions"]["extra_ids"]) == 11
              and mainc["conditions"]["extra_manifest"].endswith(
                  "/extras_v2/extra_manifest.json")
              and mainc["out_root"].endswith("/sst_patch_runs/main_v2")
              and mainc["variables"][-1] == "sic", str(mainc["conditions"]))
        smoke = json.loads((HERE.parent / "configs" / "smoke.json").read_text())
        check("40 smoke.json untouched: no sic, smoke_v2, extras_v1, 9-key vars",
              "sic" not in smoke["variables"]
              and smoke["out_root"].endswith("/sst_patch_runs/smoke_v2")
              and smoke["conditions"]["extra_manifest"].endswith(
                  "/extras_v1/extra_manifest.json")
              and len(smoke["variables"]) == 12)
        for name in ("diag_icon", "diag_actual_1997", "diag_actual_1999"):
            c = rc.load_config(str(HERE.parent / "configs" / f"{name}.json"))
            check(f"40 {name}.json: sic appended, out_root _v2",
                  c["variables"][-1] == "sic" and len(c["variables"]) == 13
                  and c["out_root"].endswith(f"/sst_patch_runs/{name}_v2"),
                  c["out_root"])
    finally:
        restore_e2g()
        shutil.rmtree(root)
    print(f"\n{TOTAL - len(FAILURES)} PASS, {len(FAILURES)} FAIL"
          + (f"  (FAILURES: {', '.join(FAILURES)})" if FAILURES else ""))
    return 1 if FAILURES else 0


def rw_hash_files(names, paths):
    import run_worker as rw
    return rw.hash_files(names, paths)


if __name__ == "__main__":
    sys.exit(main())
