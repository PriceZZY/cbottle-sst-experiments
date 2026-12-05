#!/usr/bin/env python3
"""Analysis-side self-tests after the R8 rework.

Tests 5 (denominator signs / truth recovery), 6 (zero-perturbation status),
7 (additivity + amplitude dependence), 8 (block bootstrap), 9 (smoothing),
11 (figures) -- plus the R8 audit counterexamples as regressions:
DJF residual 0/0/10 pooling (#4), ratio of equal seasonal sensitivities
(#4), physical-unit smoothing invariance (#5), 2 blocks/month with zero
valid splits (#6), SE = NaN -> SNR NaN / grey x (#10), main-figure mixing
of +/-1 K and sum pairs (#11), exploratory state loss and stale formal
tables (#2), missing batch MANIFESTs / tampered inputs / upstream mismatch
(#3), truncation of complete conditions' tail blocks (#9), cache binding
(#14), and the real v2 fixtures (#13/#14).

G4r4 (15): a run over January + July only (no complete season) walks
reduce -> analysis -> figures end to end -- header-only tables, the
missing-season note in every log and batch MANIFEST, figures skipped with
recorded reasons -- and a DJF-complete run plus July computes DJF only,
with the note in the fig9 title and the missing panels.

G4r5 (16): the exploratory warm/cold correlation uses the whole-group
common per-month block keys for the point estimate AND the bootstrap
(closes R8 #9 for the correlation, the R8b -0.811-type counterexample); a
truth-+1 ragged dataset that the pre-G4r5 estimator scores at r ~ -1 now
scores +1, months with < 2 common blocks are skipped and recorded, the
group is skipped when no month remains, and complete (formal) data
reproduces the pre-G4r5 output within float tolerance (frozen values +
the strict in-code common-sample assertion; G4r6: the frozen strings were
made on numpy 2.5 -- numpy 1.26 on the server sums the same data in a
different order, so the last digits of r / CI / rms differ without any
estimator change).

G4r6 (17): the main fig9 is the paper's two columns only (global-mean
T850 + precipitation, 3 seasons -> 6 panels); 2 m temperature and every
other --vars entry moves to its own fig9_<var>.png; panel titles are
two-line (variable + unit / season + sample size); every figure's text
boxes (figure title, panel titles, footer) are pairwise non-overlapping
and the per-patch value labels alternate up/down and are spread until
their boxes stop overlapping (both recorded in figure_log.json); every
plotted variable must have a display unit (a missing entry is an error,
never "[]", sic = dimensionless "1").

Run:  python3 sst_patch/tests/test_barsugli_analysis.py
Shares the cache with test_reduce_runs.py ($SST_PATCH_TEST_CACHE or
sst_patch/tests/_cache).  Prints one PASS line per check; exits nonzero on
any failure.
"""
import csv
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SST_PATCH = os.path.dirname(HERE)
sys.path.insert(0, SST_PATCH)
sys.path.insert(0, HERE)
import barsugli_analysis as ba  # noqa: E402
import make_figures as mfg  # noqa: E402
import make_synthetic_run as msr  # noqa: E402
import patchlib as pl  # noqa: E402
import reduce_runs as rr  # noqa: E402
from test_reduce_runs import (CACHE, FAILURES, FIXTURES, PASS_COUNT, check,  # noqa: E402
                              find, geom_and_mask, read_bytes, read_csv,
                              reduce_run, restore_file, rewrite_npz,
                              write_json)


def ensure_analysis(cache, tag, run_dir, extra_args=(), force=False):
    """Reduce + analyse one synthetic run once, cached against the code
    sha256 of both stages AND the analysis parameters (audit R8 #14: a
    changed code or parameter set -> rebuild)."""
    red = os.path.join(cache, f"reduce_{tag}")
    reduce_run(run_dir, red)
    ana = os.path.join(cache, f"analysis_{tag}")
    args = _args(extra_args)
    want = {"bootstrap_B": args.bootstrap_B,
            "bootstrap_seed": args.bootstrap_seed,
            "smooth_boot_n": args.smooth_boot_n,
            "no_smooth": bool(args.no_smooth)}
    stale = True
    man = os.path.join(ana, "MANIFEST.json")
    if os.path.exists(man):
        try:
            got = json.load(open(man))
            stale = (got.get("code_sha256") != ba.CODE_SHA256
                     or got.get("parameters") != want)
        except (OSError, json.JSONDecodeError):
            stale = True
    if force or stale or not os.path.exists(man):
        if os.path.exists(ana):
            shutil.rmtree(ana)
        ba.run_analysis(red, ana, args)
    return red, ana


class _Args:
    def __init__(self, extra=()):
        self.bootstrap_B = 1000
        self.bootstrap_seed = 20260919
        self.smooth_boot_n = 200
        self.no_smooth = False
        for item in extra:
            if "=" in item:
                k, v = item.split("=", 1)
                k = k.lstrip("-").replace("-", "_")
                setattr(self, k, int(v) if v.isdigit() else v)
            elif item == "--no-smooth":
                self.no_smooth = True


def _args(extra=()):
    return _Args(extra)


def sens_row(ana, **kw):
    return find(read_csv(os.path.join(ana, "sensitivity_barsugli.csv")), **kw)


# --------------------------------------------------------------- test 5

def test_5_denominators(cache):
    """Noise-free run: S, S_w, S_c recover the truth; SEs of the cold arm and
    the negative-amplitude uniform arm are positive (R6 #13)."""
    run = msr.ensure_zero_noise_run(cache)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    _red, ana = ensure_analysis(cache, "zero_noise", run, ("--no-smooth",))
    sens = read_csv(os.path.join(ana, "sensitivity_barsugli.csv"))
    worst = 0.0
    for r in sens:
        if r["region"] != "glob" or r["season"] != "DJF" \
                or r["var"] == "sst" or r["pair_kind"] != "+/-2 K patch" \
                or r["patch_id"] not in truth["S_eff"]["a2"]:
            continue          # sst responds as alpha*dsst; a1 checked below
        st = truth["S_eff"]["a2"][r["patch_id"]][r["var"]]
        got = float(r["S_1e9"])
        worst = max(worst, abs(got - st) / max(abs(st), 1e-12))
    r1 = [r for r in sens if r["pair_kind"] == "+/-1 K patch"
          and r["season"] == "DJF" and r["region"] == "glob"
          and r["var"] != "sst"][0]
    st1 = truth["S_eff"]["a1"][r1["patch_id"]][r1["var"]]
    worst_a1 = abs(float(r1["S_1e9"]) - st1) / max(abs(st1), 1e-12)
    check("5 S recovers S_true (1+C) on +/-2 K pairs and (1+C/4) on the "
          "+/-1 K pair (<= 1e-4 rel)", worst <= 1e-4 and worst_a1 <= 1e-4,
          f"worst rel a2 {worst:.2e}, a1 {worst_a1:.2e}")

    ok_pos, worst_arm = True, 0.0
    wc_rows = read_csv(os.path.join(ana, "sensitivity_warm_cold.csv"))
    for r in wc_rows:
        if r["season"] != "DJF" or r["region"] != "glob" or r["var"] == "sst":
            continue
        if r["pair_kind"] == "+/-1 K patch":
            st = truth["S_eff"]["a1"][r["patch_id"]][r["var"]]
        elif r["pair_kind"] == "+/-2 K patch":
            st = truth["S_eff"]["a2"][r["patch_id"]][r["var"]]
        else:
            continue                      # sum pair: checked via additivity
        got = float(r["S_arm_1e9"])
        worst_arm = max(worst_arm, abs(got - st) / max(abs(st), 1e-12))
        ok_pos = ok_pos and float(r["SE_arm"]) >= 0.0
    check("5 S_w / S_c recover truth; SE_arm >= 0 on the cold (negative "
          "denominator) arm", worst_arm <= 1e-4 and ok_pos,
          f"worst rel {worst_arm:.2e}")

    uni = read_csv(os.path.join(ana, "uniform_response.csv"))
    ru_c = find(uni, pair_id="UNIF_a2", scope="arm", cond_id="UNIF_a2_c",
                season="DJF", var="t2m", region="lnd")
    ok = (float(ru_c["resp_per_K"]) > 0            # -0.2 K / | -2 | = +0.1
          and float(ru_c["se"]) >= 0.0
          and abs(float(ru_c["resp_per_K"]) - 0.10) < 1e-5)
    check("5 negative-amplitude uniform arm: response per K = mean/|amp|, "
          "SE >= 0", ok,
          f"resp/K {ru_c['resp_per_K'][:8]} (expect 0.1), se {ru_c['se'][:8]}")

    r_hpx = [r for r in sens if r["region"] == "glob" and r["season"] == "DJF"
             and r["pair_kind"] == "+/-2 K patch"][0]
    rel = float(r_hpx["S_hpx_rel_diff"])
    check("5 S_hpx from the condition audit differs from S_1deg by the "
          "regridding amount only", 0 < abs(rel) < 1e-3,
          f"rel diff {rel:.3e} (hpx/1deg area ratio ~ 1.0000152)")

    ok = all(r["SE_state"] in (ba.SE_STATE_ESTIMABLE, ba.SE_STATE_ZERO,
                               ba.SE_STATE_NONEST) for r in sens)
    check("5 every sensitivity row carries an SE_state (R8 #10)", ok)


# --------------------------------------------------------------- test 6

def test_6_zero(cache):
    """The zero status is the reducer's per-sample check and propagates into
    the analysis log / zero_check.csv (audit R8 #7)."""
    run = msr.ensure_djf_run(cache)
    _red, ana = ensure_analysis(cache, "djf", run)
    log = json.load(open(os.path.join(ana, "analysis_log.json")))
    zrows = read_csv(os.path.join(ana, "zero_check.csv"))
    check("6 clean run: zero check pass in analysis log and zero_check.csv",
          log["zero_check"]["status"] == "pass"
          and zrows[0]["status"] == "pass"
          and zrows[0]["max_abs_diff"] == "0.0",
          f"status {log['zero_check']['status']}, max "
          f"{zrows[0]['max_abs_diff']}")

    # inject +0.01 K into the zero condition's t850 channel of one unit
    victim = rr.unit_path(run, "zero", 1, 0)
    original_bytes = read_bytes(victim)
    with np.load(victim, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    fields = data["fields"].copy()
    fields[:, data["variables"].tolist().index("t850"), :] += 0.01
    rewrite_npz(victim, fields=fields)
    red2 = os.path.join(cache, "reduce_zero_bad")
    ana2 = os.path.join(cache, "analysis_zero_bad")
    try:
        for d in (red2, ana2):
            if os.path.exists(d):
                shutil.rmtree(d)
        rr.reduce_run(run, *geom_and_mask(run), red2)
        ba.run_analysis(red2, ana2, _args(("--no-smooth",)))
        log2 = json.load(open(os.path.join(ana2, "analysis_log.json")))
        zc = read_csv(os.path.join(ana2, "zero_check.csv"))
        check("6 injected +0.01 K into zero -> per-sample check FAILS in the "
              "analysis log, named in zero_check.csv",
              log2["zero_check"]["status"] == "fail"
              and abs(float(zc[0]["max_abs_diff"]) - 0.01) < 1e-4
              and zc[0]["var"] == "t850",
              f"status {log2['zero_check']['status']}, max "
              f"{zc[0]['max_abs_diff'][:8]} at var {zc[0]['var']}")
    finally:
        restore_file(victim, original_bytes)            # byte-exact restore


# -------------------------------------------------- test 7 + 7b: R8 #4

def test_7_additivity_amplitude(cache):
    run = msr.ensure_zero_noise_run(cache)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    _red, ana = ensure_analysis(cache, "zero_noise", run, ("--no-smooth",))
    amp = read_csv(os.path.join(ana, "amplitude_dependence.csv"))
    pid = truth["amp_pair"]["patch_id"]
    exp_ratio = (1.0 + truth["cubic_C"]) / (1.0 + truth["cubic_C"] / 4.0)
    r = find(amp, patch_id=pid, season="DJF", var="t850", region="glob")
    ok = (abs(float(r["ratio"]) - exp_ratio) / exp_ratio < 1e-4
          and abs(float(r["diff_1e9"]) - truth["S_true"][pid]["t850"]
                  * 0.75 * truth["cubic_C"]) < 1e-3
          and float(r["diff_se"]) >= 0.0 and int(r["n_blocks"]) == 6)
    check("7 amplitude dependence: ratio of seasonal sensitivities = "
          "(1+C)/(1+C/4), common-block bootstrap SE", ok,
          f"ratio {r['ratio'][:8]} vs {exp_ratio:.6f}, "
              f"diff {r['diff_1e9'][:8]}e-9")

    add = read_csv(os.path.join(ana, "additivity.csv"))
    g = truth["resp_glob_native"]
    ap = truth["additivity_pair"]
    ra = find(add, pair_id=ap["pair_id"], season="DJF", var="t850",
              region="glob")
    ma, mb = ap["members"]
    exp = ((g[f"{ma}_{mb}_a2_w"]["t850"] - g[f"{ma}_{mb}_a2_c"]["t850"])
           - (g[f"{ma}_w"]["t850"] - g[f"{ma}_c"]["t850"])
           - (g[f"{mb}_w"]["t850"] - g[f"{mb}_c"]["t850"]))
    ok = abs(float(ra["mean"]) - exp) / max(abs(exp), 1e-30) < 1e-4 \
        and int(ra["n_blocks"]) == 6
    check("7 additivity: e_sum - e_A - e_B recovers the injected interaction",
          ok, f"mean {ra['mean'][:12]} vs expected {exp:.6e}")


def test_7b_seasonal_contrasts():
    """The audit's #4 counterexamples at function level."""
    # (a) DJF additivity residuals 0 / 0 / 10: the day-weighted seasonal
    # mean is 28/90*10 = 3.111... with SE 0 -- not the pooled 3.333 with
    # SE 2.108 the old mixed-months code produced.
    months = (12, 1, 2)
    mean, se, n_per = ba.season_block_stats(
        [np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([10.0, 10.0])],
        months)
    check("7b DJF residuals 0/0/10 -> seasonal mean 3.1111, SE 0 (day "
          "weights, no month pooling)", abs(mean - 280.0 / 90.0) < 1e-12
          and se == 0.0 and n_per == [2, 2, 2],
          f"mean {mean:.6f} (old code 3.333333), se {se} (old 2.108185)")
    # a single block in one month -> SE not estimable, never 0
    mean1, se1, _n = ba.season_block_stats(
        [np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([10.0])],
        months)
    ok = abs(mean1 - 28.0 / 90.0 * 10.0) < 1e-12 and math.isnan(se1)
    check("7b one month with a single block -> SE NaN (not estimable)", ok,
          f"mean {mean1:.6f}, se {se1}")
    # (b) both amplitude seasonal sensitivities equal 2 -> ratio exactly 1;
    # the old mean-of-per-block-ratios would report ~1.667 here
    s1_list = [np.array([1.0, 3.0])] * 3
    s2_list = [np.array([3.0, 1.0])] * 3
    S1, _se1, _st1, _n1 = ba._sens_from_lists(s1_list, months, 1.0)
    S2, _se2, _st2, _n2 = ba._sens_from_lists(s2_list, months, 1.0)
    naive = float(np.mean([3.0 / 1.0, 1.0 / 3.0]))
    check("7b equal seasonal sensitivities (2) -> ratio 1, not the "
          "mean of per-block ratios", abs(S1 - 2.0) < 1e-12
          and abs(S2 - 2.0) < 1e-12
          and abs(S2 / S1 - 1.0) < 1e-12 and naive != 1.0,
          f"S_a2 = S_a1 = 2 -> ratio {S2 / S1:.6f}; naive per-block mean "
          f"{naive:.3f}")


# -------------------------------------------------- test 8 + 8b: R8 #9

def test_8_bootstrap(cache):
    """(a) statistically: on iid blocks the bootstrap SE matches the analytic
    SE (with the usual sqrt((n-1)/n) small-sample factor at n=3); (b) fixed
    seed reproduces; (c) on the main run the two agree in median."""
    rng = np.random.default_rng(11)

    def boot_vs_analytic(n_blocks, reps=40, B=1000):
        rel = []
        n_months = 12
        w = rr.season_weight(list(range(1, 13)))
        for _ in range(reps):
            blocks = rng.normal(size=(n_months, n_blocks))
            analytic = math.sqrt(sum(w[m] ** 2 * blocks[m].std(ddof=1) ** 2
                                     / n_blocks for m in range(n_months)))
            draws = np.array([rng.integers(0, n_blocks, n_blocks)
                              for _ in range(B)])
            means = np.array([[blocks[m][draws[b]].mean()
                               for m in range(n_months)] for b in range(B)])
            rel.append((means @ w).std(ddof=1) / analytic
                       if analytic > 0 else float("nan"))
        return float(np.nanmedian(rel))

    med8 = boot_vs_analytic(8)
    check("8 iid blocks (n=8/month): bootstrap SE vs analytic SE (< 15%)",
          0.85 <= med8 <= 1.15, f"median ratio {med8:.3f}")
    med3 = boot_vs_analytic(3)
    expect3 = math.sqrt(2.0 / 3.0)      # E[boot var] = (n-1)/n * analytic^2
    check("8 n=3/month: ratio follows the known sqrt((n-1)/n) factor",
          abs(med3 - expect3) < 0.10,
          f"median ratio {med3:.3f} vs sqrt(2/3) = {expect3:.3f}")

    run = msr.ensure_main_run(cache)
    red, ana = ensure_analysis(cache, "main", run, ("--no-smooth",))
    boot = read_csv(os.path.join(ana, "bootstrap_se.csv"))
    ratios = [float(r["ratio_boot_over_analytic"]) for r in boot
              if r["region"] == "glob" and r["var"] == "t850"
              and math.isfinite(float(r["ratio_boot_over_analytic"]))
              and float(r["se_analytic"]) > 0]
    med_run = float(np.median(ratios))
    check("8 main run: median boot/analytic close to 1 (no block correlation "
          "in this run)", 0.7 <= med_run <= 1.3,
          f"median {med_run:.3f} over {len(ratios)} rows")

    ana_b = os.path.join(cache, "analysis_main_b")
    if os.path.exists(ana_b):
        shutil.rmtree(ana_b)
    ba.run_analysis(red, ana_b, _args(("--bootstrap-B=200",
                                       "--bootstrap-seed=123", "--no-smooth")))
    boot_b = read_csv(os.path.join(ana_b, "bootstrap_se.csv"))
    ba.run_analysis(red, ana_b + "_2", _args(
        ("--bootstrap-B=200", "--bootstrap-seed=123", "--no-smooth")))
    boot_b2 = read_csv(os.path.join(ana_b + "_2", "bootstrap_se.csv"))
    identical = [r["se_boot"] for r in boot_b] == [r["se_boot"]
                                                   for r in boot_b2]
    check("8 same seed -> identical bootstrap SEs (reproducible)", identical,
          f"{len(boot_b)} rows compared")


def test_8b_common_keys(cache):
    """R8 #9: common-key sample for point estimate and bootstrap alike; no
    truncation by array length; formal mode refuses ragged keys."""
    # (a) the audit's counterexample: values [0, 0, 30] against a condition
    # missing the last block -- the joint statistic must use keys {0, 1}
    months = (12, 1, 2)
    e_full = {"months": list(months),
              "keys": {m: [0, 1, 2] for m in months}}
    e_short = {"months": list(months),
               "keys": {m: [0, 1] for m in months}}
    data = ba.ReduceData.__new__(ba.ReduceData)   # only the cache is needed
    data._season_keys = {}
    common = data.common_keys([e_full, e_short], "DJF")
    ok = common == [[0, 1]] * 3
    arr = [np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0])]
    S, SE, state, n_per = ba._sens_from_lists(arr, months, 1.0)
    ok = ok and S == 0.0 and SE == 0.0 and n_per == [2, 2, 2]
    check("8b complete condition [0,0,30] vs missing tail -> joint sample "
          "is the common keys {0,1}: point estimate 0 (not 10), SE 0", ok,
          f"common keys {common}, S {S}, SE {SE}")
    # same key sets -> same draws (synchronised joint resampling)
    dc = ba.DrawCache(64, 7)
    d1 = dc.draws([[0, 1], [0, 1]])
    d2 = dc.draws([[0, 1], [0, 1]])
    d3 = dc.draws([[0, 1, 2], [0, 1]])
    check("8b DrawCache: identical key sets share draws, different key "
          "sets do not", np.array_equal(d1[0], d2[0])
          and not np.array_equal(d1[0], d3[0]))

    # (b) formal mode refuses ragged keys (method level, real ReduceData)
    run = msr.ensure_djf_run(cache)
    red = os.path.join(cache, "reduce_djf_clean")
    # G4r6: build it when the cache is cold -- nothing else creates this
    # directory, so a fresh checkout must be able to make it here itself
    if not os.path.exists(os.path.join(red, "MANIFEST.json")):
        if os.path.exists(red):
            shutil.rmtree(red)
        rr.reduce_run(run, *geom_and_mask(run), red)
    data = ba.ReduceData(red)
    pid = "IP01_a2"
    data.blocks_wc()[pid]["keys"][1] = [1]        # simulate a lost block
    try:
        data._require_uniform_keys()
        refused = False
    except ba.AnalysisError as e:
        refused = "ragged" in str(e) and "IP01_a2" in str(e)
    check("8b formal (non-exploratory) mode refuses ragged block keys",
          refused)

    # (c) exploratory end-to-end: statistics run on the intersections
    run = msr.ensure_djf_run(cache)
    victims = [rr.unit_path(run, "IP01_w", 1, 0), rr.unit_path(run, "IP01_c", 1, 0)]
    backups = []
    for v in victims:
        b = v + ".bak_y"
        shutil.move(v, b)
        backups.append((v, b))
    try:
        red_e = os.path.join(cache, "reduce_exploratory")
        if os.path.exists(red_e):
            shutil.rmtree(red_e)
        rr.reduce_run(run, *geom_and_mask(run), red_e, True)
        ana_e = os.path.join(cache, "analysis_exploratory")
        if os.path.exists(ana_e):
            shutil.rmtree(ana_e)
        ba.run_analysis(red_e, ana_e, _args(("--no-smooth",)))
        log = json.load(open(os.path.join(ana_e,
                                          "analysis_log_EXPLORATORY.json")))
        amp = read_csv(os.path.join(ana_e,
                                    "amplitude_dependence_EXPLORATORY.csv"))
        r = find(amp, patch_id="IP01", season="DJF", var="t850",
                 region="glob")
        ok = (log["exploratory"] is True
              and int(r["n_blocks"]) == 5          # 1 common (m1) + 2 + 2
              and all(f.endswith("_EXPLORATORY.csv")
                      or f.endswith("_EXPLORATORY.json")
                      or f in ("MANIFEST.json", "smoothed")
                      for f in os.listdir(ana_e)))
        check("8b exploratory analysis: all files suffixed, joint "
              "statistics on the common keys (amplitude n_blocks 5 = 1+2+2)",
              ok, f"n_blocks {r['n_blocks']}, "
                  f"log exploratory {log['exploratory']}")
        # SE non-estimable where a month has a single common block
        sens = read_csv(os.path.join(ana_e,
                                     "sensitivity_barsugli_EXPLORATORY.csv"))
        r_ip = [x for x in sens if x["pair_id"] == "IP01_a2"
                and x["season"] == "DJF" and x["var"] == "t850"
                and x["region"] == "glob"][0]
        check("8b exploratory: month with 1 common block -> SE_state "
              "'nonestimable' and SNR NaN",
              r_ip["SE_state"] == ba.SE_STATE_NONEST
              and r_ip["S_over_SE"] == "nan"
              and r_ip["SE"] == "nan", f"SE_state {r_ip['SE_state']}, "
                                       f"SNR {r_ip['S_over_SE']}")
    finally:
        for v, b in backups:
            shutil.move(b, v)


# --------------------------------------------------------------- test 9

def test_9_smoothing(cache):
    """Skip reasons, the dimensionless lambda (R8 #5), the stratified
    split-half selection (R8 #6) and the scale-invariance regression."""
    grid_lat = -40.0 + np.arange(41, dtype="float64")
    grid_lon = 2.0 * np.arange(180, dtype="float64")

    def truth_field(lat_c, lon_c):
        return 3.0 * np.cos(np.deg2rad(lat_c * 1.5)) + 2.0 * np.sin(
            np.deg2rad(lon_c))

    # (a) too few points
    lat_c = np.array([-20.0, 0.0, 15.0, -5.0])
    lon_c = np.array([40.0, 140.0, 250.0, 320.0])
    sm = ba.Smoother(lat_c, lon_c,
                     lambda sel: (np.full(4, 1.0), np.full(4, 0.3)))
    check("9 smoothing skipped: fewer than 10 points",
          not sm.prepare() and "10" in sm.skip_reason,
          f"reason: {sm.skip_reason}")

    # (b) SE non-finite -> skip
    rng = np.random.default_rng(5)
    lat12 = np.linspace(-30, 30, 12)
    lon12 = 30.0 * np.arange(12)
    sm = ba.Smoother(lat12, lon12,
                     lambda sel: (np.full(12, 1.0), np.full(12, np.nan)))
    check("9 smoothing skipped: SE not estimable (non-finite)", not
          sm.prepare() and "SE" in sm.skip_reason,
          f"reason: {sm.skip_reason}")

    # (c) coplanar (equator-only) centres -> rank-deficient polynomial part
    sm = ba.Smoother(np.zeros(12), lon12,
                     lambda sel: (np.full(12, 1.0), np.full(12, 0.3)))
    check("9 smoothing skipped: coplanar centres (rank-deficient)",
          not sm.prepare() and "rank" in sm.skip_reason,
          f"reason: {sm.skip_reason}")

    # (d) R8 #5: multiplying S and SE by 1e-9 (or 1e3) leaves the smoothed
    # shape (divided by the same scale) unchanged
    n = 14
    lat_c = np.linspace(-30, 30, n)
    lon_c = 360.0 * rng.random(n)
    vals = truth_field(lat_c, lon_c)
    se_true = np.full(n, 0.35)
    fits = {}
    for tag, fac in (("phys", 1e-9), ("big", 1e3), ("unit", 1.0)):
        sm = ba.Smoother(lat_c, lon_c,
                         lambda sel, f=fac: (vals * f, se_true * f))
        assert sm.prepare(), sm.skip_reason
        fits[tag] = sm.evaluate(1.0, grid_lat, grid_lon) / fac
    ok = (np.nanmax(np.abs(fits["phys"] - fits["unit"])) < 1e-6
          and np.nanmax(np.abs(fits["big"] - fits["unit"])) < 1e-6)
    check("9 S,SE x 1e-9 / x 1e3 -> identical smoothed shape after dividing "
          "by the same scale (dimensionless lambda)", ok,
          f"max |phys-unit| {np.nanmax(np.abs(fits['phys'] - fits['unit'])):.2e}, "
          f"max |big-unit| {np.nanmax(np.abs(fits['big'] - fits['unit'])):.2e}")

    # (e) physical units still denoise (the audit's S ~ 1e-9 no-op example)
    n_blocks = 6
    errs_raw, errs_smooth = [], []
    for rep in range(8):
        rng_rep = np.random.default_rng(100 + rep)
        noise = rng_rep.normal(size=(n, n_blocks)) * 0.5e-9
        keys = [list(range(n_blocks))] * 3

        def sens_fn(sel, noise=noise):
            if sel is None:
                sel = keys
            S = np.empty(n)
            SE = np.empty(n)
            for i in range(n):
                parts = [noise[i, s].mean() for s in sel]
                ses = [noise[i, s].std(ddof=1) / math.sqrt(len(s))
                       if len(s) > 1 else float("nan") for s in sel]
                w3 = np.array([2.0, 3.0, 1.0]) / 6.0
                S[i] = vals[i] * 1e-9 + float(np.dot(w3, parts))
                SE[i] = math.sqrt(np.dot(w3 ** 2, np.square(ses)))
            return S, SE

        sm = ba.Smoother(lat_c, lon_c, sens_fn)
        if not sm.prepare():
            continue
        lam, info = sm.choose_lambda((12, 1, 2), keys, splits=10)
        if lam is None:
            continue
        sm.S, sm.SE = sens_fn(None)
        f = sm._fit(lam)(sm.xyz) * sm.scale
        errs_smooth.append(float(np.sqrt(np.mean((f - vals * 1e-9) ** 2))))
        errs_raw.append(float(np.sqrt(np.mean((sm.S - vals * 1e-9) ** 2))))
    ok = len(errs_smooth) >= 6 and float(np.mean(errs_smooth)) < \
        float(np.mean(errs_raw))
    check("9 physical-unit S ~ 1e-9: split-half smoothing still denoises "
          "(the audit's no-op example)", ok,
          f"rmse smooth {np.mean(errs_smooth):.2e} < raw "
          f"{np.mean(errs_raw):.2e} over {len(errs_smooth)} reps")

    # (f) R8 #6: 2 (and 3) blocks per month -> zero valid splits -> skip
    sm = ba.Smoother(lat_c, lon_c,
                     lambda sel: (vals * 1e-9, np.full(n, 0.2e-9)))
    assert sm.prepare()
    lam, info = sm.choose_lambda((12, 1, 2), [[0, 1]] * 3)
    check("9 2 blocks/month -> smoothing skipped, 0 valid splits (old code "
          "returned lambda 0.001)", lam is None
          and info["n_valid_splits"] == 0 and "split" in info["reason"],
          f"reason: {info['reason']}")
    lam, info = sm.choose_lambda((12, 1, 2), [[0, 1, 2]] * 3)
    check("9 3 blocks/month -> halves of 1 and 2 blocks: still 0 valid "
          "splits", lam is None and info["n_valid_splits"] == 0)
    lam, info = sm.choose_lambda((12, 1, 2), [list(range(6))] * 3)
    check("9 6 blocks/month -> valid split-half selection with >= 5 valid "
          "splits and per-lambda scores",
          lam is not None and info["n_valid_splits"] >= 5
          and all(v["n_valid_scores"] >= 0 for v in
                  info["lambda_errors"].values())
          and any(v["n_valid_scores"] > 0 for v in
                  info["lambda_errors"].values()),
          f"lam {lam}, valid splits {info['n_valid_splits']}")

    # (g) end-to-end: the 4-blocks/month DJF run smooths; the 3-blocks/month
    # main run is correctly skipped
    run = msr.ensure_smooth_run(cache)
    _red, ana = ensure_analysis(cache, "smooth", run)
    sm_log = json.load(open(os.path.join(ana, "analysis_log.json")))["smoothing"]
    ok_log = all(sm_log[k]["status"] == "ok" for k in sm_log) \
        and set(sm_log) == {"t850_DJF", "tpf_DJF"}
    fit = np.load(os.path.join(ana, "smoothed", "t850_DJF_glob.npz"))
    gLA, gLO = np.meshgrid(fit["lat"], fit["lon"], indexing="ij")
    dist = ba.great_circle_deg(
        ba.unit_xyz(gLA.ravel(), gLO.ravel()),
        ba.unit_xyz(fit["lat_c"], fit["lon_c"])).min(axis=1)
    vals9 = fit["S_1e9"].ravel()
    far, near = dist > ba.MAX_DIST_DEG, dist <= ba.MAX_DIST_DEG
    sh = sm_log["t850_DJF"]
    ok_fit = (bool(np.isnan(vals9[far]).all())
              and bool(np.isfinite(vals9[near]).all())
              and float(np.nanmax(fit["boot_sd_1e9"])) > 0
              and fit["chi2_over_n"] > 0 and float(fit["scale"]) > 0
              and bool(fit["exploratory"]) is False)
    check("9 smooth run (4 blocks/month): 2 DJF panels ok, scale + "
          "split-half info recorded, 20 deg display limit, bootstrap spread",
          ok_log and ok_fit and sh["split_half"]["n_valid_splits"] >= 5,
          f"{sorted(sm_log)}, lam {sh.get('lam')}, scale {sh.get('scale'):.2e}, "
          f"valid splits {sh['split_half']['n_valid_splits']}")

    run = msr.ensure_main_run(cache)
    _red, ana = ensure_analysis(cache, "main", run)
    sm_log = json.load(open(os.path.join(ana, "analysis_log.json")))["smoothing"]
    ok = all(v["status"] == "skipped" for v in sm_log.values()) \
        and any("split" in (v.get("reason") or "")
                for v in sm_log.values())
    check("9 main run (3 blocks/month): smoothing skipped, reason names the "
          "split eligibility", ok,
          f"{ {k: v.get('reason') for k, v in sm_log.items()} }")


# ------------------------------------------------- test 8c: R8 #8 footprint

def test_8c_sst_following(cache):
    """The SST-following diagnostic uses the actual (hash-verified) dSST
    fields, the SINGLE-ARM |dSST| >= 1 K footprint and a through-origin
    regression; the synthetic truth is e_sst = ALPHA_FOLLOW * (dSST_w -
    dSST_c), so the slope must recover ALPHA_FOLLOW (audit R8 #8)."""
    run = msr.ensure_zero_noise_run(cache)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    _red, ana = ensure_analysis(cache, "zero_noise", run, ("--no-smooth",))
    sstf = read_csv(os.path.join(ana, "sst_following.csv"))
    pid = next(iter(truth["S_true"])) + "_a2"
    r = find(sstf, pair_id=pid, season="DJF")
    # independent footprint counts from the run's own dSST files
    man = json.load(open(os.path.join(run, "run_manifest.json")))
    recs = {c["cond_id"]: c for c in man["conditions"]}
    warm_field, _la, _lo = pl.read_patch_nc(recs[f"{pid[:-3]}_w"]["dsst_file"])
    cold_field, _la, _lo = pl.read_patch_nc(recs[f"{pid[:-3]}_c"]["dsst_file"])
    z = np.load(os.path.join(run, "hpx_geometry.npz"))
    from make_hpx_mask import ocean_at_pixels  # noqa: E402  (mapping rule)
    ilat = np.clip(np.floor(z["lat"] + 90.0), 0, 179).astype(int)
    ilon = np.clip(np.floor(np.mod(z["lon"], 360.0)), 0, 359).astype(int)
    warm_h = warm_field[ilat, ilon]
    pair_h = warm_field[ilat, ilon] - cold_field[ilat, ilon]
    n_single = int((np.abs(warm_h) >= 1.0).sum())
    n_pair = int((np.abs(pair_h) >= 1.0).sum())
    ok = (abs(float(r["slope"]) - truth["alpha_follow"]) < 1e-6
          and int(r["n_pix"]) == n_single
          and n_single != n_pair
          and float(r["intercept"]) == 0.0
          and math.isfinite(float(r["r_space"]))
          and int(r["n_blocks_total"]) == 6)
    check("8c SST following: slope = ALPHA_FOLLOW exactly, footprint = "
          "single-arm |dSST| >= 1 K (not the pair field), intercept 0",
          ok, f"slope {r['slope'][:10]} (truth "
              f"{truth['alpha_follow']}), n_pix {r['n_pix']} == single-arm "
              f"{n_single} != pair-field {n_pair}, r2 {r['r_space'][:8]}")
    ok = all(f in ("pair_id", "season", "n_pix", "mean_dsst_K",
                   "mean_e_sst_K", "slope", "se_boot", "r_space", "n_months",
                   "n_blocks_total", "intercept", "SE_state")
             for f in r.keys()) and float(r["mean_dsst_K"]) > 2.0
    check("8c SST following: x = dSST_w - dSST_c on the footprint (mean > "
          "2 K for a +/-2 K pair), block-bootstrap SE column present "
          "(+ the R8c #3 SE_state column)", ok,
          f"mean dSST {r['mean_dsst_K'][:8]} K, se_boot {r['se_boot'][:8]}")


# -------------------------------------------------- test 10: R8 #10 + #16

def test_10_se_states(cache):
    """SNR is NaN when the SE is not estimable (never inf); noise_rows reads
    the physical S/SE columns (R8 #16)."""
    check("10 snr_of: nonestimable -> NaN, zero SE -> inf (S != 0), "
          "estimable -> |S|/SE",
          math.isnan(ba.snr_of(1.0, float("nan"), ba.SE_STATE_NONEST))
          and math.isinf(ba.snr_of(1.0, 0.0, ba.SE_STATE_ZERO))
          and ba.snr_of(-1.0, 0.25, ba.SE_STATE_ESTIMABLE) == 4.0)
    log_any = json.load(open(os.path.join(
        os.path.join(cache, "analysis_main"), "analysis_log.json")))
    check("10 analysis log records stage timings and peak RSS (R8 #15)",
          "timings_s" in log_any and "peak_rss_mb" in log_any
          and log_any["peak_rss_mb"] > 0,
          f"{log_any.get('timings_s')}, rss {log_any.get('peak_rss_mb')} MB")
    run = msr.ensure_main_run(cache)
    _red, ana = ensure_analysis(cache, "main", run, ("--no-smooth",))
    noise = read_csv(os.path.join(ana, "noise_report.csv"))
    sens = read_csv(os.path.join(ana, "sensitivity_barsugli.csv"))
    r_n = find(noise, pair_id="IP01_a2", season="DJF", var="t850")
    r_s = find(sens, pair_id="IP01_a2", season="DJF", var="t850",
               region="glob")
    ok = (r_n["S"] == r_s["S"] and r_n["SE"] == r_s["SE"]
          and float(r_n["S"]) < 1e-6 and "SE_state" in r_n
          and r_n["SNR"] == r_s["S_over_SE"])
    check("10 noise_report reads physical S/SE (values ~1e-9, identical to "
          "the sensitivity table's physical columns)", ok,
          f"S = {r_n['S'][:12]}, SE = {r_n['SE'][:12]}")
    # the analysis-side view of the exploratory run: SNR NaN carried through
    ana_e = os.path.join(cache, "analysis_exploratory")
    if os.path.exists(ana_e):
        noise_e = read_csv(os.path.join(ana_e, "noise_report_EXPLORATORY.csv"))
        r = find(noise_e, pair_id="IP01_a2", season="DJF", var="t850")
        check("10 exploratory noise_report: SNR NaN where the SE is not "
              "estimable", r["SNR"] == "nan" and r["SE_state"]
              == ba.SE_STATE_NONEST, f"SNR {r['SNR']}")


# ------------------------------------------------- test 11: R8 #11 + #13

def test_11_figures(cache):
    run = msr.ensure_main_run(cache)
    red, ana = ensure_analysis(cache, "main", run)
    figs = os.path.join(cache, "figs_main")
    if os.path.exists(figs):
        shutil.rmtree(figs)
    truth = json.load(open(os.path.join(run, "synthetic_truth.json")))
    pids = sorted(truth["S_true"])[:2]
    mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
              "--geometry", os.path.join(run, "hpx_geometry.npz"),
              "--out-dir", figs, "--mask-nc", os.path.join(run,
                                                           "ocean_mask_1deg.nc"),
              "--response-maps", ",".join(f"{p}_a2" for p in pids),
              "--uniform-maps"])
    flog = json.load(open(os.path.join(figs, "figure_log.json")))
    by_file = {f["file"]: f for f in flog["figures"]}
    main_pairs = [r["pair_id"] for r in read_csv(os.path.join(ana,
                                                              "main_pair_ids.csv"))]
    ok = ("fig9_unsmoothed.png" in by_file
          and sorted(by_file["fig9_unsmoothed.png"]["pair_ids"])
          == sorted(main_pairs)
          and len(main_pairs) == 12
          and "IP01_a1" not in by_file["fig9_unsmoothed.png"]["pair_ids"]
          and "IP01_IP22_a2" not in by_file["fig9_unsmoothed.png"]["pair_ids"]
          and "UNIF_a2" not in by_file["fig9_unsmoothed.png"]["pair_ids"]
          and by_file["fig9_unsmoothed.png"]["n_panels"] == 6)
    check("11 fig9 uses ONLY the 12 standard +/-2 K patches (6 panels); "
          "the pair_id list is written out", ok,
          f"{len(by_file['fig9_unsmoothed.png']['pair_ids'])} pairs")
    ok = "fig9_extras.png" in by_file \
        and "IP01_a1" in by_file["fig9_extras.png"]["pair_ids"] \
        and truth["additivity_pair"]["pair_id"] in \
        by_file["fig9_extras.png"]["pair_ids"] \
        and "UNIF_a2" in by_file["fig9_extras.png"]["pair_ids"]
    check("11 extras figure carries the +/-1 K, sum and uniform pairs "
          "separately", ok,
          f"{sorted(by_file['fig9_extras.png']['pair_ids'])}")
    ok = all(f["overflow"] == [] for f in flog["figures"])
    check("11 no title/note overflows the figure bounds (canvas-draw check)",
          ok, str({f["file"]: f["overflow"] for f in flog["figures"]}))
    # G4r6: pairwise text-box overlap (title / panel titles / footer) on
    # every figure of this batch -- main, extras AND the response maps
    resp_overlap = {f["file"]: f["overlap"] for f in flog["figures"]
                    if f["file"].startswith("resp_")}
    ok = bool(resp_overlap) and all(f["overlap"] == []
                                    for f in flog["figures"])
    check("11 no pairwise text-box overlaps (figure title x panel titles x "
          "footer), response maps included", ok,
          str({f["file"]: f["overlap"] for f in flog["figures"]
               if f["overlap"]}))
    ok = all(f["label_overlaps"]["n_pairs"] == 0 for f in flog["figures"])
    check("11 fig9 value labels: alternating up/down spread leaves no "
          "overlapping label boxes (counts in figure_log.json)", ok,
          str({f["file"]: f["label_overlaps"]["n_pairs"]
               for f in flog["figures"]
               if f["label_overlaps"]["n_pairs"]}))
    units = [(f["file"], v, u) for f in flog["figures"]
             for v, u in (f.get("panel_units") or {}).items()]
    units += [(f["file"], f["var"], f["unit"]) for f in flog["figures"]
              if "unit" in f]
    ok = bool(units) and all(u for _f, _v, u in units)
    check("11 every plotted variable carries a non-empty display unit in "
          "figure_log.json (no '[]' panels)", ok,
          f"{len(units)} panel/response units, e.g. {units[:2]}")
    ok = ("cBottle-3D-synthetic" in by_file["fig9_unsmoothed.png"]["title"]
          and "checkpoint" in by_file["fig9_unsmoothed.png"]["title"]
          and "main_run" not in by_file["fig9_unsmoothed.png"]["title"]
          and "zero-perturbation check: PASS" in
          by_file["fig9_unsmoothed.png"]["title"]
          and "synthetic-era5" in by_file["fig9_unsmoothed.png"]["title"])
    check("11 fig9 title: model + label + checkpoint from the identity "
          "payload, zero status included, run name absent", ok,
          by_file["fig9_unsmoothed.png"]["title"][:90].replace("\n", " "))
    resp = [f for f in flog["figures"] if f["file"].startswith("resp_")]
    ok = all(f["file"].endswith(("_perpatch.png", "_perK.png"))
             and "n = " in f["title"] for f in resp) \
        and any(f["file"].endswith("_perpatch.png") and f["pair_id"] == pids[0]
                + "_a2" for f in resp) \
        and any(f["file"].endswith("_perK.png") and f["pair_id"] == "UNIF_a2"
                for f in resp)
    check("11 response maps: normalisation in file name and title, "
          "per-panel sample size, uniform per K vs patch per_patch", ok,
          f"{[f['file'] for f in resp][:3]}")
    fig5 = [f for f in flog["figures"] if f["file"] == "fig5_smoothed.png"]
    check("11 fig5 absent on the main run (smoothing correctly skipped)",
          not fig5 and not os.path.exists(os.path.join(figs,
                                                       "fig5_smoothed.png")))

    # exploratory figures: prominent annotation + grey x for non-estimable SE
    ana_e = os.path.join(cache, "analysis_exploratory")
    red_e = os.path.join(cache, "reduce_exploratory")
    figs_e = os.path.join(cache, "figs_exploratory")
    if os.path.exists(figs_e):
        shutil.rmtree(figs_e)
    djf_run = msr.ensure_djf_run(cache)
    mfg.main(["--reduce-dir", red_e, "--analysis-dir", ana_e,
              "--geometry", os.path.join(djf_run, "hpx_geometry.npz"),
              "--out-dir", figs_e, "--seasons", "DJF"])
    flog_e = json.load(open(os.path.join(figs_e,
                                         "figure_log_EXPLORATORY.json")))
    f9 = next(f for f in flog_e["figures"]
              if f["file"].startswith("fig9_unsmoothed"))
    counts = f9["marker_counts"]
    ok = ("EXPLORATORY" in f9["title"] and "missing" in f9["title"]
          and any(c["se_nonestimable"] > 0 for c in counts.values())
          and f9["file"] == "fig9_unsmoothed_EXPLORATORY.png")
    check("11 exploratory figure: suffixed name, prominent annotation with "
          "missing units, grey x markers for non-estimable SE", ok,
          f"{ {k: c['se_nonestimable'] for k, c in counts.items()} }")
    ok = all(f["overlap"] == [] and f["label_overlaps"]["n_pairs"] == 0
             for f in flog_e["figures"])
    check("11 exploratory figures (longest titles): no pairwise text-box "
          "or value-label overlap after the shrink + spacing retries", ok,
          str({f["file"]: f["overlap"] for f in flog_e["figures"]
               if f["overlap"]}))

    # captions follow the identity payload: same run shape, different label
    caps, pngs = {}, {}
    for mod in ("synthetic-era5", "synthetic-icon"):
        tiny = msr.ensure_tiny_run(cache, mod)
        tred, tana = ensure_analysis(cache, f"tiny_{mod}", tiny,
                                     ("--no-smooth",))
        tfig = os.path.join(cache, f"figs_tiny_{mod}")
        if os.path.exists(tfig):
            shutil.rmtree(tfig)
        mfg.main(["--reduce-dir", tred, "--analysis-dir", tana,
                  "--geometry", os.path.join(tiny, "hpx_geometry.npz"),
                  "--out-dir", tfig, "--seasons", "DJF"])
        tlog = json.load(open(os.path.join(tred, "reduce_log.json")))
        caps[mod] = ba.caption_info(tlog)
        pngs[mod] = os.path.join(tfig, "fig9_unsmoothed.png")
    label_a = mfg.caption_label(caps["synthetic-era5"])
    label_b = mfg.caption_label(caps["synthetic-icon"])
    differ = ("synthetic-era5" in label_a and "synthetic-icon" in label_b
              and label_a != label_b)
    bytes_differ = (os.path.exists(pngs["synthetic-era5"])
                    and os.path.exists(pngs["synthetic-icon"])
                    and read_bytes(pngs["synthetic-era5"])[:200000]
                    != read_bytes(pngs["synthetic-icon"])[:200000])
    check("11 caption labels come from the identity payload (modality "
          "change propagates to the figure)", differ and bytes_differ,
          f"'{label_a[:60]}' vs '{label_b[:60]}'")


# ------------------------------------------- test 12: R8 #2 + #3 batches

def test_12_batches(cache):
    run = msr.ensure_djf_run(cache)
    red, ana = ensure_analysis(cache, "djf", run, ("--no-smooth",))

    # (a) reduce output without a MANIFEST -> analysis refuses
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        bare = os.path.join(tmp, "bare_reduce")
        shutil.copytree(red, bare)
        os.remove(os.path.join(bare, "MANIFEST.json"))
        try:
            ba.ReduceData(bare)
            ok = False
        except ba.AnalysisError as e:
            ok = "MANIFEST" in str(e)
        check("12 reduce output without MANIFEST.json -> analysis refuses "
              "(incomplete / pre-R8)", ok)

    # (b) a tampered reduce file fails the batch hash check
    with tempfile.TemporaryDirectory() as tmp:
        tampered = os.path.join(tmp, "tampered_reduce")
        shutil.copytree(red, tampered)
        with open(os.path.join(tampered, "wc_seasonal.csv"), "a") as f:
            f.write("# tampered\n")
        try:
            ba.ReduceData(tampered)
            ok = False
        except ba.AnalysisError as e:
            ok = "sha256" in str(e) or "MANIFEST" in str(e)
        check("12 tampered reduce input -> batch hash mismatch refuses", ok)

    # (c) figures refuse an analysis that sits on a different reduce batch
    other_run = msr.ensure_blocky_run(cache)
    red2 = os.path.join(cache, "reduce_blocky")
    reduce_run(other_run, red2)
    figs_bad = os.path.join(cache, "figs_mismatch")
    if os.path.exists(figs_bad):
        shutil.rmtree(figs_bad)
    import subprocess
    p = subprocess.run(
        [sys.executable, os.path.join(SST_PATCH, "make_figures.py"),
         "--reduce-dir", red2, "--analysis-dir", ana,
         "--geometry", os.path.join(run, "hpx_geometry.npz"),
         "--out-dir", figs_bad], capture_output=True, text=True)
    msg = p.stderr.strip().splitlines()[-1][:90] if p.stderr.strip() else ""
    check("12 figures refuse analysis/reduce batches that do not match",
          p.returncode != 0 and not os.path.exists(figs_bad),
          f"rc={p.returncode}; {msg}")

    # (d) R8 #2: a stale FORMAL table next to exploratory outputs is never
    # read; the exploratory file is used and the result is unchanged
    red_e = os.path.join(cache, "reduce_exploratory")
    with tempfile.TemporaryDirectory() as tmp:
        mixed = os.path.join(tmp, "mixed_reduce")
        shutil.copytree(red_e, mixed)
        # plant a formal-named stale table with wrong content
        shutil.copy(os.path.join(mixed, "wc_monthly_EXPLORATORY.csv"),
                    os.path.join(mixed, "wc_monthly.csv"))
        with open(os.path.join(mixed, "wc_seasonal.csv"), "w") as f:
            f.write("pair_id,season,var,region,n_months,n_blocks_total,mean,se"
                    "\nBOGUS,DJF,t850,glob,3,6,42,0\n")
        ana_m = os.path.join(tmp, "ana_mixed")
        ba.run_analysis(mixed, ana_m, _args(("--no-smooth",)))
        sens_m = read_csv(os.path.join(ana_m,
                                       "sensitivity_barsugli_EXPLORATORY.csv"))
        ok = not any(r["pair_id"] == "BOGUS" for r in sens_m) \
            and all(f.endswith("_EXPLORATORY.csv")
                    or f.endswith("_EXPLORATORY.json")
                    or f in ("MANIFEST.json", "smoothed")
                    for f in os.listdir(ana_m))
        ref = os.path.join(cache, "analysis_exploratory")
        sens_ref = read_csv(os.path.join(
            ref, "sensitivity_barsugli_EXPLORATORY.csv"))
        ok = ok and [r["S"] for r in sens_m] == [r["S"] for r in sens_ref]
        check("12 stale formal tables in an exploratory reduce dir are "
              "ignored (exploratory files used, identical results)", ok)

    # (e) missing exploratory file + present formal variant -> error, no
    # fallback
    with tempfile.TemporaryDirectory() as tmp:
        holed = os.path.join(tmp, "holed_reduce")
        shutil.copytree(red_e, holed)
        # the stale formal variant exists but must not be substituted
        with open(os.path.join(holed, "wc_seasonal.csv"), "w") as f:
            f.write("pair_id,season,var,region,n_months,n_blocks_total,mean,se"
                    "\nBOGUS,DJF,t850,glob,3,6,42,0\n")
        os.remove(os.path.join(holed, "wc_seasonal_EXPLORATORY.csv"))
        try:
            ba.ReduceData(holed)
            ok = False
        except ba.AnalysisError as e:
            ok = "wc_seasonal_EXPLORATORY.csv" in str(e) \
                and "NOT used" in str(e)
        check("12 missing exploratory table with a formal variant present "
              "-> named error, never a fallback", ok)

    # (f) the analysis output itself is a batch: re-analysis replaces it
    # wholesale and its MANIFEST hashes every file
    batch = json.load(open(os.path.join(ana, "MANIFEST.json")))
    ok = (batch["stage"] == "analysis" and batch["complete"] is True
          and batch["upstream"]["stage"] == "reduce"
          and batch["upstream"]["batch_id"]
          == json.load(open(os.path.join(red, "MANIFEST.json")))["batch_id"]
          and batch["files"]["sensitivity_barsugli.csv"]["sha256"]
          == rr.sha256_file(os.path.join(ana, "sensitivity_barsugli.csv")))
    check("12 analysis MANIFEST: complete, upstream = reduce batch, files "
          "hash-verified", ok, f"{len(batch['files'])} files")


# ------------------------------------------- test 13: fixtures + captions

def test_13_fixtures():
    """Real v2 metadata: the caption resolves model / label / checkpoint
    from the identity payload (R8 #13), including the checkpoint-name
    fallback when the payload has no explicit model key."""
    man = rr.load_manifest(FIXTURES)
    ident = rr.load_identity(FIXTURES, man)
    log = {"identity": ident}
    cap = ba.caption_info(log)
    ok = (cap["model"] == "cBottle-3d"            # from checkpoint names
          and cap["modality"] == "ERA5"
          and cap["checkpoint"] == "training-state-009856000.checkpoint"
          and cap["base"] == "climatology 1971-2020"
          and cap["year"] == "2001"
          and "smoke_v2" not in mfg.caption_label(cap))
    check("13 fixture caption: model from checkpoint prefix, ERA5 label, "
          "checkpoint name, no run name", ok, mfg.caption_label(cap))


# ------------------------------------------- test 14: cache binding

def test_14_cache_binding(cache):
    """Runs are rebuilt when the builder's sha256 or the arguments change
    (audit R8 #14)."""
    name = "_cache_binding_probe"
    path = os.path.join(cache, name)
    if os.path.exists(path):
        shutil.rmtree(path)
    msr._ensure(cache, name, n_patches=2, months=[12, 1], n_blocks=2)
    man1 = json.load(open(os.path.join(path, "run_manifest.json")))
    info1 = json.load(open(os.path.join(path, "build_info.json")))
    # same call again -> reused (mtime of the manifest unchanged)
    stamp = os.path.getmtime(os.path.join(path, "run_manifest.json"))
    msr._ensure(cache, name, n_patches=2, months=[12, 1], n_blocks=2)
    reused = os.path.getmtime(os.path.join(path, "run_manifest.json")) \
        == stamp
    # different arguments -> rebuilt
    msr._ensure(cache, name, n_patches=2, months=[12, 1], n_blocks=3)
    man2 = json.load(open(os.path.join(path, "run_manifest.json")))
    info2 = json.load(open(os.path.join(path, "build_info.json")))
    # a forged code sha256 (simulating an edited builder) -> rebuilt
    info2["code_sha256"] = "0" * 64
    write_json(os.path.join(path, "build_info.json"), info2)
    msr._ensure(cache, name, n_patches=2, months=[12, 1], n_blocks=3)
    man3 = json.load(open(os.path.join(path, "run_manifest.json")))
    info3 = json.load(open(os.path.join(path, "build_info.json")))
    ok = (reused and man1["n_blocks"] == 2 and man2["n_blocks"] == 3
          and man3["n_blocks"] == 3
          and info3["code_sha256"] == msr._code_sha256()
          and info1["code_sha256"] == msr._code_sha256())
    check("14 synthetic-run cache binds code sha256 + arguments (rebuild on "
          "change, reuse otherwise)", ok)
    # reduce/analysis caches likewise rebuild when their code changes
    ok = (rr.CODE_SHA256 == hashlib_of(os.path.join(SST_PATCH,
                                                    "reduce_runs.py"))
          and ba.CODE_SHA256 == hashlib_of(os.path.join(SST_PATCH,
                                                       "barsugli_analysis.py")))
    check("14 stage code hashes match the sources (cache invalidation key)",
          ok)


def hashlib_of(path):
    return rr.sha256_file(path)


# ------------------------------------- test 15: G4r4 partial-month runs

def test_15_partial_months(cache):
    """January + July only (the acceptance-run shape): no complete season,
    but reduce -> analysis -> figures all finish.  Tables are header-only,
    the missing-season note (with the tag 缺月，季节未计算) lands in every
    log and batch MANIFEST, and figures are skipped with recorded reasons
    instead of exiting.  A DJF-complete run with July added computes DJF
    only; fig9 carries the note in its title and in the missing panels."""
    want_missing = {"DJF": [12, 2], "MAM": [3, 4, 5], "JJA": [6, 8],
                    "SON": [9, 10, 11],
                    "ANN": [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]}

    # ---- (a) January + July: the whole pipeline must not error
    run = msr._ensure(cache, "janjul_run", n_patches=3, months=[1, 7],
                      n_blocks=2, shared_noise_amp=0.5, cond_noise_amp=0.05,
                      seed_base=13000)
    red, ana = ensure_analysis(cache, "janjul", run, ("--no-smooth",))
    rlog = json.load(open(os.path.join(red, "reduce_log.json")))
    ok = (rlog["seasons_missing_months"] == want_missing
          and "缺月，季节未计算" in rlog["note_missing_seasons"]
          and json.load(open(os.path.join(red, "MANIFEST.json")))
          ["seasons_missing_months"] == want_missing)
    check("15 janjul reduce: seasons_missing_months exact in log and batch "
          "MANIFEST, note carries the tag", ok)
    ok = (read_csv(os.path.join(red, "wc_seasonal.csv")) == []
          and read_csv(os.path.join(red, "paired_seasonal.csv")) == []
          and os.path.exists(os.path.join(red, "fields_wc", "IP01_a2.npz")))
    with np.load(os.path.join(red, "fields_wc", "IP01_a2.npz")) as z:
        ok = ok and bool(np.all(np.isnan(z["mean"])))
    check("15 janjul reduce: seasonal tables header-only, fields all NaN", ok)

    alog = json.load(open(os.path.join(ana, "analysis_log.json")))
    uni = read_csv(os.path.join(ana, "uniform_response.csv"))
    zero_rows = read_csv(os.path.join(ana, "zero_check.csv"))
    ok = (alog["n_sensitivity_rows"] == 0
          and alog["seasons_missing_months"] == want_missing
          and "缺月，季节未计算" in alog["note_missing_seasons"]
          and len(alog["uniform_response_skipped"]) == 1
          and "UNIF_a2" in alog["uniform_response_skipped"][0]
          and "header-only" in alog["uniform_response_skipped"][0]
          and uni == []
          and len(zero_rows) == 1
          and json.load(open(os.path.join(ana, "MANIFEST.json")))
          ["seasons_missing_months"] == want_missing)
    check("15 janjul analysis: header-only tables (uniform_response with a "
          "skip note, not AnalysisError), zero check still written, note in "
          "log + MANIFEST", ok,
          alog["uniform_response_skipped"][0][:80])

    figs = os.path.join(cache, "figs_janjul")
    if os.path.exists(figs):
        shutil.rmtree(figs)
    rc = mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
                   "--geometry", os.path.join(run, "hpx_geometry.npz"),
                   "--out-dir", figs])
    flog = json.load(open(os.path.join(figs, "figure_log.json")))
    skipped = flog.get("skipped") or []
    ok = (rc == 0
          and flog["figures"] == []
          and flog["seasons_missing_months"] == want_missing
          and "缺月，季节未计算" in flog["note_missing_seasons"]
          and len(skipped) == 2
          and all("season not computed" in s for s in skipped)
          and not [f for f in os.listdir(figs)
                   if f.endswith((".png", ".npz"))]
          and json.load(open(os.path.join(figs, "MANIFEST.json")))
          ["seasons_missing_months"] == want_missing)
    check("15 janjul figures: batch published (no error exit), no PNGs, "
          "skip reasons and missing seasons recorded in log + MANIFEST", ok,
          f"{len(skipped)} skipped figures")

    # ---- (b) DJF complete + July: DJF computed, the other seasons noted
    run2 = msr._ensure(cache, "djfjul_run", n_patches=3, months=[12, 1, 2, 7],
                       n_blocks=2, shared_noise_amp=0.5, cond_noise_amp=0.05,
                       seed_base=14000)
    red2, ana2 = ensure_analysis(cache, "djfjul", run2, ("--no-smooth",))
    rlog2 = json.load(open(os.path.join(red2, "reduce_log.json")))
    alog2 = json.load(open(os.path.join(ana2, "analysis_log.json")))
    uni2 = read_csv(os.path.join(ana2, "uniform_response.csv"))
    want2 = {"MAM": [3, 4, 5], "JJA": [6, 8], "SON": [9, 10, 11],
             "ANN": [3, 4, 5, 6, 8, 9, 10, 11]}
    ok = (rlog2["seasons_missing_months"] == want2
          and alog2["seasons_missing_months"] == want2
          and alog2["n_sensitivity_rows"] > 0
          and len(uni2) == 12
          and {r["season"] for r in uni2} == {"DJF"})
    check("15 djfjul: DJF computed (12 uniform rows), MAM/JJA/SON/ANN "
          "recorded as missing months", ok,
          f"{len(uni2)} uniform rows, "
          f"{alog2['n_sensitivity_rows']} sensitivity rows")

    figs2 = os.path.join(cache, "figs_djfjul")
    if os.path.exists(figs2):
        shutil.rmtree(figs2)
    rc2 = mfg.main(["--reduce-dir", red2, "--analysis-dir", ana2,
                    "--geometry", os.path.join(run2, "hpx_geometry.npz"),
                    "--out-dir", figs2])
    flog2 = json.load(open(os.path.join(figs2, "figure_log.json")))
    by_file = {f["file"]: f for f in flog2["figures"]}
    f9 = by_file["fig9_unsmoothed.png"]
    ok = (rc2 == 0
          and set(f9.get("missing_season_panels", {}))
          == {"JJA/t850", "JJA/tpf", "ANN/t850", "ANN/tpf"}
          and all("season not computed" in t
                  for t in f9["missing_season_panels"].values())
          and "season not computed" in f9["title"]
          and f9["n_panels"] == 2
          and json.load(open(os.path.join(figs2, "MANIFEST.json")))
          ["seasons_missing_months"] == want2)
    check("15 djfjul fig9: DJF panels plotted, JJA/ANN panels and title "
          "carry the missing-months note, MANIFEST records it", ok,
          f"panels {f9['n_panels']}, missing "
          f"{sorted(f9.get('missing_season_panels', {}))}")


# ------------------------------------- test 16: G4r5 exploratory correlation

CORR_MONTHS = (12, 1, 2)
CORR_N_BLOCKS = 4
CORR_OFFSETS = (40.0, -40.0, 0.0, 0.0)   # per-block t850 offsets (K)

# Complete-data (formal) warm/cold correlation of the injected 6-patch run,
# frozen from the pre-G4r5 code (seed 21000, B=1000, seed 20260919, numpy
# 2.5 on the local machine): the G4r5 implementation must reproduce these
# within float tolerance (audit R8 #9 / card G4r5; G4r6: numpy 1.26 on the
# server sums the identical data in a different order, moving the last 1-2
# digits of r / CI / rms -- BITWISE string equality failed on the server
# with r(t850 glob) 0.9999999999 vs 0.9999999999999962 while the estimator
# is unchanged).  Fields: var, region, n_patches, r, boot_lo95, boot_hi95,
# rms_S_w, rms_S_c, ratio_cold_warm (season is DJF in every row); the
# numeric fields are compared at 1e-12 relative / 1e-15 absolute tolerance,
# var / region / n_patches stay exact strings.
FROZEN_FORMAL_CORR = [
    ('t850', 'glob', '6', '0.9999999999999962', '0.9999999999999961', '1.0000000000000002', '9.796137327345088e-09', '9.796138416475663e-09', '1.0000001111795944'),
    ('t850', 'ntx', '6', '0.9999999999999574', '0.9999999999999577', '1.0000000000000002', '7.697047196198636e-09', '7.697049229171436e-09', '1.000000264123728'),
    ('t850', 'trop', '6', '0.9999999999999958', '0.9999999999999959', '1.0000000000000002', '1.1895228596417148e-08', '1.1895229237184894e-08', '1.0000000538676277'),
    ('t850', 'stx', '6', '0.999999999999959', '0.9999999999999589', '1.0000000000000002', '7.697044920348096e-09', '7.697045962359789e-09', '1.000000135378149'),
    ('t850', 'ocn', '6', '0.9999999999999977', '0.9999999999999976', '1.0000000000000002', '1.0171476468801538e-08', '1.017147705265041e-08', '1.0000000574006018'),
    ('t850', 'lnd', '6', '0.9999999999998855', '0.9999999999998856', '1.0000000000000002', '8.089938673375434e-09', '8.08994205939061e-09', '1.000000418546458'),
    ('tpf', 'glob', '6', '1.0', '1.0', '1.0', '3.0612930905176432e-09', '3.0612930898679263e-09', '0.9999999997877639'),
    ('tpf', 'ntx', '6', '1.0', '1.0', '1.0', '4.209329691801244e-09', '4.209329661962441e-09', '0.9999999929112697'),
    ('tpf', 'trop', '6', '1.0', '1.0', '1.0', '1.913257444735602e-09', '1.9132574526358454e-09', '1.000000004129211'),
    ('tpf', 'stx', '6', '0.9999999999999998', '1.0000000000000002', '1.0000000000000002', '4.209327780798121e-09', '4.209327792237585e-09', '1.000000002717646'),
    ('tpf', 'ocn', '6', '1.0', '1.0', '1.0', '2.865648307946645e-09', '2.8656483107834596e-09', '1.0000000009899381'),
    ('tpf', 'lnd', '6', '1.0', '0.9999999999999998', '0.9999999999999998', '3.950645752709103e-09', '3.950645736210503e-09', '0.9999999958238218'),
    ('t2m', 'glob', '6', '0.9999999999999715', '0.9999999999999718', '0.9999999999999718', '7.347102800557976e-09', '7.3471027169008244e-09', '0.9999999886135863'),
    ('t2m', 'ntx', '6', '0.9999999999998589', '0.999999999999859', '0.999999999999859', '6.050588489701063e-09', '6.050586235701895e-09', '0.99999962747439'),
    ('t2m', 'trop', '6', '0.9999999999999832', '0.9999999999999831', '0.9999999999999831', '8.643619254674169e-09', '8.643618888171791e-09', '0.999999957598505'),
    ('t2m', 'stx', '6', '0.9999999999998979', '0.9999999999998979', '0.9999999999998979', '6.050584203183066e-09', '6.05058685556072e-09', '1.0000004383671997'),
    ('t2m', 'ocn', '6', '0.9999999999999769', '0.9999999999999771', '0.9999999999999771', '7.577119673035656e-09', '7.57711949285845e-09', '0.9999999762208842'),
    ('t2m', 'lnd', '6', '0.9999999999998767', '0.9999999999998765', '0.9999999999998765', '6.3015031418326655e-09', '6.301503496936025e-09', '1.0000000563521674'),
    ('rsut', 'glob', '6', '0.9999999999999997', '0.9999999999999997', '0.9999999999999997', '4.898068721107568e-09', '4.898069006346168e-09', '1.0000000582349118'),
    ('rsut', 'ntx', '6', '0.9999999999999925', '0.9999999999999927', '0.9999999999999927', '4.230107085527304e-09', '4.230107242468873e-09', '1.0000000371010866'),
    ('rsut', 'trop', '6', '0.9999999999999984', '0.9999999999999986', '0.9999999999999986', '5.566029615748643e-09', '5.566030227025529e-09', '1.000000109822787'),
    ('rsut', 'stx', '6', '0.9999999999999906', '0.9999999999999906', '0.9999999999999906', '4.230108567405784e-09', '4.2301083288649095e-09', '0.9999999436088056'),
    ('rsut', 'ocn', '6', '0.9999999999999993', '0.9999999999999997', '0.9999999999999997', '5.010862480757657e-09', '5.010862787896972e-09', '1.0000000612947004'),
    ('rsut', 'lnd', '6', '0.9999999999999934', '0.9999999999999936', '0.9999999999999936', '4.385336262284977e-09', '4.3853364479692995e-09', '1.0000000423420945'),
    ('rlut', 'glob', '6', '0.9999999999999815', '0.9999999999999816', '0.9999999999999816', '3.6735515398915986e-09', '3.673552043340688e-09', '1.000000137046965'),
    ('rlut', 'ntx', '6', '0.9999999999999664', '0.9999999999999665', '0.9999999999999665', '4.521323933127722e-09', '4.521323841462696e-09', '0.9999999797260652'),
    ('rlut', 'trop', '6', '0.9999999999998533', '0.9999999999998531', '0.9999999999998531', '2.8257801103679428e-09', '2.825780954529558e-09', '1.0000002987357763'),
    ('rlut', 'stx', '6', '0.9999999999999901', '0.9999999999999905', '0.9999999999999905', '4.521322005704072e-09', '4.521322422840945e-09', '1.0000000922599346'),
    ('rlut', 'ocn', '6', '0.9999999999999748', '0.9999999999999748', '0.9999999999999748', '3.5280888266872412e-09', '3.528089271114292e-09', '1.0000001259682147'),
    ('rlut', 'lnd', '6', '0.9999999999999519', '0.9999999999999518', '0.9999999999999518', '4.334788959761276e-09', '4.334789731507787e-09', '1.0000001780355443'),
    ('sst', 'glob', '6', '0.999992166526583', '0.9999921665265834', '0.9999921665265834', '1.4703677340844778e-09', '1.4703673470375407e-09', '0.9999997367686136'),
    ('sst', 'ntx', '6', '0.9999999981300269', '0.9999999981300272', '0.9999999981300272', '7.382243083406194e-12', '7.38224447287429e-12', '1.0000001882176028'),
    ('sst', 'trop', '6', '0.9999999364140099', '0.99999993641401', '0.99999993641401', '2.9386158529371366e-09', '2.9386150875585907e-09', '0.9999997395445392'),
    ('sst', 'stx', '6', 'nan', 'nan', 'nan', '0.0', '0.0', 'nan'),
    ('sst', 'ocn', '6', '0.9999921665313802', '0.9999921665313807', '0.9999921665313807', '1.7938274681846021e-09', '1.7938269959947655e-09', '0.9999997367696476'),
    ('sst', 'lnd', '6', 'nan', 'nan', 'nan', '0.0', '0.0', 'nan'),
    ('rtnet_rel', 'glob', '6', '0.9999999999999969', '0.9999999999999964', '0.9999999999999964', '8.5716202609994e-09', '8.571621049686811e-09', '1.0000000920114736'),
    ('rtnet_rel', 'ntx', '6', '0.9999999999999953', '0.9999999999999953', '0.9999999999999953', '8.751431018654599e-09', '8.751431083932028e-09', '1.0000000074590578'),
    ('rtnet_rel', 'trop', '6', '0.9999999999999829', '0.9999999999999829', '0.9999999999999829', '8.39180972611641e-09', '8.39181118155474e-09', '1.0000001734355732'),
    ('rtnet_rel', 'stx', '6', '0.9999999999999982', '0.9999999999999982', '0.9999999999999982', '8.751430573109639e-09', '8.751430751705733e-09', '1.0000000204076458'),
    ('rtnet_rel', 'ocn', '6', '0.9999999999999963', '0.9999999999999962', '0.9999999999999962', '8.538951307444643e-09', '8.53895205901103e-09', '1.0000000880162399'),
    ('rtnet_rel', 'lnd', '6', '0.9999999999999887', '0.9999999999999887', '0.9999999999999887', '8.720125222045573e-09', '8.720126179476992e-09', '1.0000001097956044'),
]


def _corr_base_run(cache):
    """The pristine zero-noise 6-patch DJF base run of the counterexample."""
    return msr._ensure(cache, "corr_base_run", n_patches=6,
                       months=list(CORR_MONTHS), n_blocks=CORR_N_BLOCKS,
                       shared_noise_amp=0.0, block_noise_amp=0.0,
                       cond_noise_amp=0.0, seed_base=21000)


def _corr_patch_betas(patches):
    return {p: 1.0 + 0.7 * i for i, p in enumerate(patches)}


def _inject_t850_offsets(run, betas):
    """Mirror a per-block t850 offset into each patch's arms (warm += o_b,
    cold -= o_b): on ANY common block set S_w(p) == S_c(p) exactly (the true
    pattern correlation is +1), while each block carries a different value so
    different block sets estimate different things."""
    for p, beta in betas.items():
        for m in CORR_MONTHS:
            for b in range(CORR_N_BLOCKS):
                for arm, sign in (("w", 1.0), ("c", -1.0)):
                    path = rr.unit_path(run, f"{p}_{arm}", m, b)
                    with np.load(path, allow_pickle=False) as z:
                        fields = z["fields"].copy()
                        iv = z["variables"].tolist().index("t850")
                    fields[:, iv, :] = fields[:, iv, :] \
                        + sign * beta * CORR_OFFSETS[b]
                    rewrite_npz(path, fields=fields)


def _corr_deletions(patches, thin):
    """Ragged missing-block pattern: group A (first half) warm misses block
    0 / cold block 1, group B mirrored -- every arm keeps a different block,
    the whole-group common set of months 12 and 1 is {2, 3}.  Month 2 loses
    its intersection entirely; `thin` extends that to every month."""
    out = []
    for i, p in enumerate(patches):
        w_miss, c_miss = ((0, 1) if i < len(patches) // 2 else (1, 0))
        for m in CORR_MONTHS:
            out.append((f"{p}_w", m, w_miss))
            out.append((f"{p}_c", m, c_miss))
    p0, p1, p2, p3, p4 = patches[:5]
    out += [(f"{p0}_w", 2, 2), (f"{p0}_w", 2, 3)]
    if thin:
        out += [(f"{p1}_w", 12, 2), (f"{p2}_c", 12, 3),
                (f"{p3}_w", 1, 2), (f"{p4}_w", 1, 3)]
    return sorted(out)


def _ensure_corr_run(cache, name, deletions):
    """One variant of the counterexample: the cached base run, plus the
    mirrored per-block t850 offsets, plus unit deletions.  Rebuilt when the
    builder's sha256 or the exact spec changes (audit R8 #14)."""
    src = _corr_base_run(cache)
    path = os.path.join(cache, name)
    man = json.load(open(os.path.join(src, "run_manifest.json")))
    patches = sorted({c["patch_id"] for c in man["conditions"]
                      if c["kind"] == "patch"})
    betas = _corr_patch_betas(patches)
    spec = {"builder": msr._code_sha256(),
            "offsets": list(CORR_OFFSETS),
            "betas": {p: betas[p] for p in sorted(betas)},
            "deletions": [list(d) for d in sorted(deletions)]}
    info_path = os.path.join(path, "build_info.json")
    fresh = os.path.exists(os.path.join(path, "run_manifest.json"))
    if fresh:
        try:
            with open(info_path) as f:
                fresh = json.load(f) == spec
        except (OSError, json.JSONDecodeError):
            fresh = False
    if not fresh:
        if os.path.exists(path):
            shutil.rmtree(path)
        shutil.copytree(src, path)
        _inject_t850_offsets(path, betas)
        for cid, m, b in deletions:
            os.remove(rr.unit_path(path, cid, m, b))
        with open(info_path, "w") as f:
            json.dump(spec, f, indent=2, sort_keys=True)
            f.write("\n")
    return path, patches


def _ensure_corr_reduce(cache, tag, run, exploratory):
    red = os.path.join(cache, f"reduce_{tag}")
    spec = json.load(open(os.path.join(run, "build_info.json")))
    stamp = {"code_sha256": rr.CODE_SHA256, "run_spec": spec,
             "exploratory": exploratory}
    stamp_path = red + ".g4r5_stamp"
    ok = False
    if os.path.exists(os.path.join(red, "MANIFEST.json")) \
            and os.path.exists(stamp_path):
        try:
            with open(stamp_path) as f:
                ok = json.load(f) == stamp
        except (OSError, json.JSONDecodeError):
            ok = False
    if not ok:
        if os.path.exists(red):
            shutil.rmtree(red)
        rr.reduce_run(run, *geom_and_mask(run), red, exploratory)
        with open(stamp_path, "w") as f:
            json.dump(stamp, f, indent=2, sort_keys=True)
            f.write("\n")
    return red


def _ensure_corr_analysis(cache, tag, red):
    ana = os.path.join(cache, f"analysis_{tag}")
    args = _args(("--no-smooth",))
    want = {"bootstrap_B": args.bootstrap_B,
            "bootstrap_seed": args.bootstrap_seed,
            "smooth_boot_n": args.smooth_boot_n,
            "no_smooth": bool(args.no_smooth)}
    man = os.path.join(ana, "MANIFEST.json")
    stale = True
    if os.path.exists(man):
        try:
            with open(man) as f:
                got = json.load(f)
            stale = (got.get("code_sha256") != ba.CODE_SHA256
                     or got.get("parameters") != want)
        except (OSError, json.JSONDecodeError):
            stale = True
    if stale or not os.path.exists(man):
        if os.path.exists(ana):
            shutil.rmtree(ana)
        ba.run_analysis(red, ana, args)
    return ana


def test_16_exploratory_correlation(cache):
    """G4r5 (closes R8 #9 for the correlation): a truth-correlation-+1
    exploratory dataset whose conditions miss DIFFERENT blocks."""
    src = _corr_base_run(cache)
    man = json.load(open(os.path.join(src, "run_manifest.json")))
    patches = sorted({c["patch_id"] for c in man["conditions"]
                      if c["kind"] == "patch"})
    # ---- (a) ragged: truth +1, pre-G4r5 estimator ~ -1
    run_a, _patches = _ensure_corr_run(cache, "corr_ragged_run",
                                       _corr_deletions(patches, False))
    red_a = _ensure_corr_reduce(cache, "corr_ragged", run_a, True)
    ana_a = _ensure_corr_analysis(cache, "corr_ragged", red_a)
    log_a = json.load(open(os.path.join(ana_a,
                                        "analysis_log_EXPLORATORY.json")))
    corr = read_csv(os.path.join(
        ana_a, "warm_cold_correlation_EXPLORATORY.csv"))
    r = find(corr, var="t850", region="glob")
    # the pre-G4r5 estimator by hand: each arm over its OWN blocks (the
    # paired_seasonal reading the old correlation_rows did)
    ps = read_csv(os.path.join(red_a, "paired_seasonal_EXPLORATORY.csv"))
    conds = {c["cond_id"]: c for c in read_csv(
        os.path.join(red_a, "conditions_EXPLORATORY.csv"))}
    xs, ys = [], []
    for p in patches:
        for arm, lst in (("w", xs), ("c", ys)):
            cid = f"{p}_{arm}"
            row = find(ps, cond_id=cid, season="DJF", var="t850",
                       region="glob")
            lst.append(float(row["mean"])
                       / float(conds[cid]["integral_1deg_K_km2"]))
    r_old = ba.pearson_r(xs, ys)
    check("16 ragged exploratory: the pre-G4r5 estimator (each arm over its "
          "own blocks) shows the R8b -0.811-type failure (truth +1)",
          r_old < 0.0, f"r_old = {r_old:.6f}")
    ok = (float(r["r"]) > 1.0 - 1e-9
          and abs(float(r["boot_lo95"]) - 1.0) < 1e-9
          and abs(float(r["boot_hi95"]) - 1.0) < 1e-9
          and r["n_patches"] == str(len(patches))
          and r["months_used"] == "12|1"
          and r["common_blocks_per_month"] == "2|2"
          and r["n_common_blocks"] == "4"
          and r["pair_ids"] == ";".join(f"{p}_a2" for p in patches))
    check("16 ragged exploratory: common-key correlation r = +1 (and its "
          "bootstrap interval); participating patches and per-month common "
          "block counts in the table", ok,
          f"r {r['r'][:12]}, CI [{r['boot_lo95'][:10]}, {r['boot_hi95'][:12]}]"
          f", months {r['months_used']}, common {r['common_blocks_per_month']}")
    g = log_a["warm_cold_correlation"]["main"]["groups"]["DJF/patch"]
    ok = (g["pair_ids"] == [f"{p}_a2" for p in patches]
          and g["months_used"] == [12, 1]
          and g["months_not_participating"] == {"2": 0}
          and g["common_blocks_per_month"] == {"12": 2, "1": 2, "2": 0}
          and g["n_conditions"] == 2 * len(patches))
    check("16 ragged exploratory: log records the participating patches, "
          "per-month common counts and the dropped month (2: 0 common blocks)",
          ok, json.dumps(g))

    # the OTHER cross-condition joint statistics stay on the common keys of
    # exactly the conditions they involve (G4r5 incidental check): the sum
    # pair is complete but both member pairs only share blocks {2, 3}, and
    # the +/-1 K pair is complete while its +/-2 K twin is not
    add = read_csv(os.path.join(ana_a, "additivity_EXPLORATORY.csv"))
    ra = find(add, season="DJF", var="t850", region="glob")
    amp = read_csv(os.path.join(ana_a, "amplitude_dependence_EXPLORATORY.csv"))
    am = find(amp, season="DJF", var="t850", region="glob")
    ok = (ra["blocks_per_month"] == "2|2|2" and int(ra["n_blocks"]) == 6
          and int(am["n_blocks"]) == 6)
    check("16 ragged exploratory: additivity (sum + both member pairs) and "
          "the amplitude contrast (+/-2 K vs +/-1 K pair) draw on their own "
          "conditions' common blocks (2 per month, not the union or one "
          "condition's own set)", ok,
          f"additivity {ra['pair_id']} {ra['blocks_per_month']} "
          f"(n {ra['n_blocks']}), amplitude {am['patch_id']} "
          f"n_blocks {am['n_blocks']}")

    # ---- (b) thin: every month below 2 common blocks -> group skipped
    run_b, _patches = _ensure_corr_run(cache, "corr_thin_run",
                                       _corr_deletions(patches, True))
    red_b = _ensure_corr_reduce(cache, "corr_thin", run_b, True)
    ana_b = _ensure_corr_analysis(cache, "corr_thin", red_b)
    log_b = json.load(open(os.path.join(ana_b,
                                        "analysis_log_EXPLORATORY.json")))
    corr_b = read_csv(os.path.join(
        ana_b, "warm_cold_correlation_EXPLORATORY.csv"))
    g_b = log_b["warm_cold_correlation"]["main"]["groups"]["DJF/patch"]
    ok = (corr_b == [] and "skipped" in g_b
          and "no month" in g_b["skipped"]
          and g_b["months_not_participating"] == {"12": 0, "1": 0, "2": 0})
    check("16 every month with < 2 common blocks -> header-only correlation "
          "table, skip recorded with the per-month counts", ok,
          f"{g_b.get('skipped')}; {g_b.get('months_not_participating')}")

    # ---- (c) complete data: numerically equal to the pre-G4r5 output
    run_c, _patches = _ensure_corr_run(cache, "corr_complete_run", [])
    red_c = _ensure_corr_reduce(cache, "corr_complete", run_c, False)
    ana_c = _ensure_corr_analysis(cache, "corr_complete", red_c)
    corr_c = read_csv(os.path.join(ana_c, "warm_cold_correlation.csv"))
    text_keys = ("var", "region", "n_patches")
    num_keys = ("r", "boot_lo95", "boot_hi95", "rms_S_w", "rms_S_c",
                "ratio_cold_warm")

    def _close(a, b):
        # G4r6: cross-numpy float summation order moves the last digits of
        # these statistics; 1e-12 relative / 1e-15 absolute absorbs exactly
        # that while a real estimator change (the counterexample moves r by
        # O(1)) still fails
        return np.isclose(float(a), float(b), rtol=1e-12, atol=1e-15,
                          equal_nan=True)

    same = len(corr_c) == len(FROZEN_FORMAL_CORR) and all(
        all(want == row[k] for want, k in zip(frozen, text_keys))
        and all(_close(want, row[k])
                for want, k in zip(frozen[len(text_keys):], num_keys))
        for frozen, row in zip(FROZEN_FORMAL_CORR, corr_c))
    log_c = json.load(open(os.path.join(ana_c, "analysis_log.json")))
    g_c = log_c["warm_cold_correlation"]["main"]["groups"]["DJF/patch"]
    ok = same and g_c["months_used"] == [12, 1, 2] \
        and g_c["common_blocks_per_month"] == {"12": 4, "1": 4, "2": 4} \
        and "months_not_participating" not in g_c
    check("16 complete (formal) data: every pre-G4r5 column reproduced "
          "from the frozen values within 1e-12 rel / 1e-15 abs (numpy "
          "version changes the summation order, not the estimator); common "
          "sample = every arm's own keys (in-code assertion, exact)", ok,
          f"{len(corr_c)} rows, r(t850 glob) "
          f"{corr_c[0]['r'][:12] if corr_c else 'missing'}")


# --------------------------- test 17: G4r6 layout, labels, unit table

CARD_UNIT_VARS = ("t850", "t2m", "tpf", "rlut", "rsut", "rsds", "rtnet_rel",
                  "z500", "z200", "u200", "msl", "tcwv", "sst", "sic")


def test_17_g4r6_layout_units(cache):
    """G4r6: the paper's two-column main figure, other variables moved to
    their own fig9_<var>.png, non-overlapping text boxes / value labels and
    a complete unit table (a missing unit is an error, never '[]')."""
    # ---- (a) the unit table: every card variable has a display unit
    ok = all(v in ba.UNIT_DISPLAY and ba.UNIT_DISPLAY[v]
             for v in CARD_UNIT_VARS)
    check("17 unit table: every figure-bound variable of the card has a "
          "non-empty display unit (14 vars incl. rsds, z200, tcwv, sic)",
          ok, f"{sum(v in ba.UNIT_DISPLAY for v in CARD_UNIT_VARS)}"
              f"/{len(CARD_UNIT_VARS)} present")
    ok = (mfg.var_unit("sic") == "1"
          and "K" in mfg.sens_unit("t2m")
          and "(K km$^2$)$^{-1}$" in mfg.sens_unit("t2m"))
    check("17 sic is the dimensionless unit '1'; the 2 m temperature "
          "sensitivity unit renders as 10^-9 K (K km^2)^-1 (was the empty "
          "[] of the stage-1 figure)", ok, mfg.sens_unit("t2m"))
    try:
        mfg.var_unit("definitely_not_a_var")
        raised = False
    except mfg.FigureUnitError:
        raised = True
    check("17 a variable missing from the unit table raises instead of "
          "drawing an empty unit", raised)

    # ---- (b) --vars t850,tpf,t2m: two-column main figure + fig9_t2m.png
    run = msr.ensure_main_run(cache)
    red, ana = ensure_analysis(cache, "main", run)
    figs = os.path.join(cache, "figs_g4r6")
    if os.path.exists(figs):
        shutil.rmtree(figs)
    mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
              "--geometry", os.path.join(run, "hpx_geometry.npz"),
              "--out-dir", figs, "--mask-nc", os.path.join(run,
                                                           "ocean_mask_1deg.nc"),
              "--vars", "t850,tpf,t2m"])
    flog = json.load(open(os.path.join(figs, "figure_log.json")))
    by_file = {f["file"]: f for f in flog["figures"]}
    f9 = by_file["fig9_unsmoothed.png"]
    panels = sorted(f9["marker_counts"])
    ok = (f9["vars"] == ["t850", "tpf"] and f9["n_panels"] == 6
          and panels == sorted(f"{s}/{v}" for s in ("DJF", "JJA", "ANN")
                               for v in ("t850", "tpf"))
          and not any("/t2m" in k for k in panels))
    check("17 main figure: exactly the paper's two columns (global-mean "
          "T850 + precipitation x DJF/JJA/ANN = 6 panels), t2m moved off",
          ok, f"vars {f9['vars']}, {f9['n_panels']} panels")
    t2m = by_file.get("fig9_t2m.png")
    ok = (t2m is not None and t2m["vars"] == ["t2m"] and t2m["n_panels"] == 3
          and set(t2m["marker_counts"]) == {f"{s}/t2m" for s in
                                            ("DJF", "JJA", "ANN")}
          and "(K km$^2$)$^{-1}$" in t2m["panel_units"]["t2m"])
    check("17 fig9_t2m.png: the 2 m temperature figure of the same main "
          "pairs, 3 season panels, unit 10^-9 K (K km^2)^-1 in every panel "
          "title", ok,
          f"{t2m['file'] if t2m else 'missing'}, unit "
          f"{t2m['panel_units']['t2m'] if t2m else '?'}")
    ok = (by_file["fig9_extras.png"]["vars"] == ["t850", "tpf"]
          and any("panels not plotted" in s and "UNIF_a2/t2m" in s
                  for s in (flog.get("skipped") or [])))
    check("17 extras figure stays two-column; the non-standard pairs x t2m "
          "panels are named in the skip log instead of drawn silently",
          ok, str([s for s in (flog.get("skipped") or [])
                   if "panels not plotted" in s])[:100])
    for name in ("fig9_unsmoothed.png", "fig9_t2m.png", "fig9_extras.png"):
        m = by_file[name]
        ok = (m["overlap"] == [] and m["overflow"] == []
              and m["label_overlaps"]["n_pairs"] == 0)
        check(f"17 {name}: no pairwise text-box overlap, no bounds "
              f"overflow, no overlapping value-label boxes", ok,
                  f"overlap {m['overlap']}, labels "
                  f"{m['label_overlaps']['n_pairs']}/"
                  f"{m['label_overlaps']['n_labels']}")

    # ---- (c) --vars t2m only: the main figure is skipped with a reason,
    # not drawn with wrong columns
    figs_b = os.path.join(cache, "figs_g4r6_t2monly")
    if os.path.exists(figs_b):
        shutil.rmtree(figs_b)
    mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
              "--geometry", os.path.join(run, "hpx_geometry.npz"),
              "--out-dir", figs_b, "--vars", "t2m", "--seasons", "DJF"])
    flog_b = json.load(open(os.path.join(figs_b, "figure_log.json")))
    by_file_b = {f["file"]: f for f in flog_b["figures"]}
    ok = ("fig9_unsmoothed.png" not in by_file_b
          and "fig9_t2m.png" in by_file_b
          and any("fig9_unsmoothed.png" in s and "paper variables" in s
                  for s in (flog_b.get("skipped") or [])))
    check("17 --vars t2m only: the two-column main figure is skipped with "
          "the paper-variables reason, fig9_t2m.png is still drawn", ok,
          str([s for s in (flog_b.get("skipped") or [])
               if "fig9_unsmoothed" in s]))


# --------------------- R8c rework regressions (G4r7: card #2/#3/#5/#6/#7/#9)

STAGE1_FIXTURES = os.path.join(HERE, "fixtures", "stage1_meta")


def test_18_r8c_corr_months(cache):
    """R8c #2: after G4r5's month dropping, the data rows must be selected
    per KEPT month.  Dropping the first or the middle month of DJF leaves the
    correlation row silently missing (the old code read the wrong month's
    rows); the truth pattern correlation is +1 on the kept months."""
    src = _r8c_corr_base_run(cache)
    man = json.load(open(os.path.join(src, "run_manifest.json")))
    patches = sorted({c["patch_id"] for c in man["conditions"]
                      if c["kind"] == "patch"})
    for drop_month, want_months in ((12, "1|2"), (1, "12|2"), (2, "12|1")):
        run = _r8c_corr_variant(cache, drop_month)
        red = _r8c_corr_reduce(cache, drop_month, run)
        ana = _r8c_corr_analysis(cache, drop_month, red)
        corr = read_csv(os.path.join(
            ana, "warm_cold_correlation_EXPLORATORY.csv"))
        ok, info = False, "row missing"
        try:
            r = find(corr, var="t850", region="glob")
            ok = (float(r["r"]) > 1.0 - 1e-9
                  and abs(float(r["boot_lo95"]) - 1.0) < 1e-9
                  and abs(float(r["boot_hi95"]) - 1.0) < 1e-9
                  and r["months_used"] == want_months
                  and r["common_blocks_per_month"] == "4|4"
                  and r["n_patches"] == str(len(patches)))
            info = (f"r {r['r'][:12]}, CI [{r['boot_lo95'][:10]}, "
                    f"{r['boot_hi95'][:10]}], months_used "
                    f"{r['months_used']}, common {r['common_blocks_per_month']}")
        except AssertionError as e:
            info = f"{e} ({len(corr)} rows)"
        check(f"18 drop month {drop_month} (< 2 common blocks): truth +1 "
              f"correlation on the kept months {want_months}", ok, info)


def test_18b_r8c_single_block(cache):
    """R8c #3: one block per month gives zero-width bootstrap intervals and
    ~0 SEs by construction; every derived uncertainty must instead say
    'not estimable' while the point estimates stay as descriptive values."""
    run = msr._ensure(cache, "r8c_single_block", n_patches=4,
                      months=[12, 1, 2], n_blocks=1, shared_noise_amp=0.5,
                      block_noise_amp=0.0, cond_noise_amp=0.05,
                      seed_base=26000)
    red, ana = ensure_analysis(cache, "r8c_single", run, ("--no-smooth",))
    amp = read_csv(os.path.join(ana, "amplitude_dependence.csv"))
    ra = find(amp, var="t850", region="glob")
    ok = (ra["SE_state"] == ba.SE_STATE_NONEST
          and ra["ratio_se"] == "nan" and ra["diff_se"] == "nan"
          and math.isfinite(float(ra["ratio"]))
          and math.isfinite(float(ra["diff"]))
          and math.isfinite(float(ra["S_a2"])))
    check("18b amplitude dependence: ratio/diff point estimates kept, their "
          "bootstrap SEs 'nan' / not estimable (was SE ~ 1e-16)", ok,
          f"ratio {ra['ratio'][:10]}, ratio_se {ra['ratio_se']}, "
          f"SE_state {ra['SE_state']}")
    corr = find(read_csv(os.path.join(ana, "warm_cold_correlation.csv")),
                var="t850", region="glob")
    ok = (corr["SE_state"] == ba.SE_STATE_NONEST
          and corr["boot_lo95"] == "nan" and corr["boot_hi95"] == "nan"
          and math.isfinite(float(corr["r"])))
    check("18b warm/cold correlation: r kept as a descriptive value, the "
          "95% interval not estimable (was a zero-width [x, x])", ok,
          f"r {corr['r'][:12]}, CI [{corr['boot_lo95']}, "
          f"{corr['boot_hi95']}], SE_state {corr['SE_state']}")
    boot = read_csv(os.path.join(ana, "bootstrap_se.csv"))
    ok = bool(boot) and all(r["SE_state"] == ba.SE_STATE_NONEST
                            and r["se_boot"] == "nan"
                            and math.isfinite(float(r["S"]))
                            and r["ratio_boot_over_analytic"] == "nan"
                            for r in boot)
    check("18b every bootstrap_se row: SE_state not estimable, se_boot NaN, "
          "S finite (was se_boot = 0 / ratio 0)", ok,
          f"{len(boot)} rows, e.g. se_boot {boot[0]['se_boot']}, "
          f"state {boot[0]['SE_state']}")
    sstf = read_csv(os.path.join(ana, "sst_following.csv"))
    ok = bool(sstf) and all(r["SE_state"] == ba.SE_STATE_NONEST
                            and r["se_boot"] == "nan"
                            and math.isfinite(float(r["slope"]))
                            for r in sstf)
    check("18b sst_following rows carry the not-estimable state with the "
          "slope kept", ok,
          f"{len(sstf)} rows, slope {sstf[0]['slope'][:10]}, "
          f"se_boot {sstf[0]['se_boot']}")
    log = json.load(open(os.path.join(ana, "analysis_log.json")))
    non = log.get("uncertainty_nonestimable", {})
    ok = ("reason" in non and non.get("bootstrap_rows") == len(boot)
          and non.get("amplitude_patches") and non.get("correlation_groups"))
    check("18b analysis_log names the reason and counts the affected "
          "rows / patches / groups", ok, json.dumps(non)[:160])
    # figures say it (ASCII): every fig9 panel title of this run
    figs = os.path.join(cache, "figs_r8c_single")
    if os.path.exists(figs):
        shutil.rmtree(figs)
    mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
              "--geometry", os.path.join(run, "hpx_geometry.npz"),
              "--out-dir", figs, "--mask-nc", os.path.join(run,
                                                           "ocean_mask_1deg.nc"),
              "--seasons", "DJF"])
    flog = json.load(open(os.path.join(figs, "figure_log.json")))
    f9 = next(f for f in flog["figures"]
              if f["file"].startswith("fig9_unsmoothed"))
    ok = f9["sample_text"] and all(
        "uncertainty not estimable" in t for t in f9["sample_text"].values())
    check("18b fig9 panel titles state 'uncertainty not estimable' when "
          "every SE of the panel is not estimable", ok,
          str(f9.get("sample_text")))


R8C_MONTHS = (12, 1, 2)
R8C_N_BLOCKS = 4
R8C_OFFSETS = (1.0, 3.0, 5.0, 7.0)          # per block, all distinct
R8C_MONTH_MU = {12: 3.0, 1: -2.0, 2: 5.0}  # per month, all distinct


def _r8c_corr_base_run(cache):
    return msr._ensure(cache, "r8c_corr_run", n_patches=4,
                       months=list(R8C_MONTHS), n_blocks=R8C_N_BLOCKS,
                       shared_noise_amp=0.0, block_noise_amp=0.0,
                       cond_noise_amp=0.0, seed_base=24000)


def _r8c_corr_variant(cache, drop_month):
    """Base run + per-month/block t850 offsets (warm += beta*mu_m*o_b,
    cold -= ...: S_w and S_c are both proportional to +beta on ANY common
    block set, so the truth correlation is +1) + blocks 1..3 of ONE arm of
    the last patch deleted in `drop_month` -> that month has exactly 1
    common block and must be dropped from the correlation group."""
    src = _r8c_corr_base_run(cache)
    path = os.path.join(cache, f"r8c_corr_drop{drop_month}_run")
    man = json.load(open(os.path.join(src, "run_manifest.json")))
    patches = sorted({c["patch_id"] for c in man["conditions"]
                      if c["kind"] == "patch"})
    betas = {p: 1.0 + 0.6 * i for i, p in enumerate(patches)}
    deletions = [(f"{patches[-1]}_w", drop_month, b) for b in (1, 2, 3)]
    spec = {"builder": msr._code_sha256(),
            "betas": {p: betas[p] for p in sorted(betas)},
            "deletions": [list(d) for d in deletions]}
    info_path = os.path.join(path, "build_info.json")
    fresh = os.path.exists(os.path.join(path, "run_manifest.json"))
    if fresh:
        try:
            with open(info_path) as f:
                fresh = json.load(f) == spec
        except (OSError, json.JSONDecodeError):
            fresh = False
    if not fresh:
        if os.path.exists(path):
            shutil.rmtree(path)
        shutil.copytree(src, path)
        for p, beta in betas.items():
            for m in R8C_MONTHS:
                for b in range(R8C_N_BLOCKS):
                    off = beta * R8C_MONTH_MU[m] * R8C_OFFSETS[b]
                    for arm, sign in (("w", 1.0), ("c", -1.0)):
                        upath = rr.unit_path(path, f"{p}_{arm}", m, b)
                        with np.load(upath, allow_pickle=False) as z:
                            fields = z["fields"].copy()
                            iv = z["variables"].tolist().index("t850")
                        fields[:, iv, :] = fields[:, iv, :] + sign * off
                        rewrite_npz(upath, fields=fields)
        for cid, m, b in deletions:
            os.remove(rr.unit_path(path, cid, m, b))
        with open(info_path, "w") as f:
            json.dump(spec, f, indent=2, sort_keys=True)
            f.write("\n")
    return path


def _r8c_corr_reduce(cache, drop_month, run):
    red = os.path.join(cache, f"reduce_r8c_corr_drop{drop_month}")
    stamp = {"code_sha256": rr.CODE_SHA256,
             "run_spec": json.load(open(os.path.join(run, "build_info.json")))}
    stamp_path = red + ".r8c_stamp"
    ok = False
    if os.path.exists(os.path.join(red, "MANIFEST.json")) \
            and os.path.exists(stamp_path):
        try:
            with open(stamp_path) as f:
                ok = json.load(f) == stamp
        except (OSError, json.JSONDecodeError):
            ok = False
    if not ok:
        if os.path.exists(red):
            shutil.rmtree(red)
        rr.reduce_run(run, *geom_and_mask(run), red, True)
        with open(stamp_path, "w") as f:
            json.dump(stamp, f, indent=2, sort_keys=True)
            f.write("\n")
    return red


def _r8c_corr_analysis(cache, drop_month, red):
    ana = os.path.join(cache, f"analysis_r8c_corr_drop{drop_month}")
    args = _args(("--no-smooth",))
    want = {"bootstrap_B": args.bootstrap_B,
            "bootstrap_seed": args.bootstrap_seed,
            "smooth_boot_n": args.smooth_boot_n,
            "no_smooth": bool(args.no_smooth)}
    man = os.path.join(ana, "MANIFEST.json")
    stale = True
    if os.path.exists(man):
        try:
            got = json.load(open(man))
            stale = (got.get("code_sha256") != ba.CODE_SHA256
                     or got.get("parameters") != want
                     or got.get("upstream", {}).get("batch_id")
                     != json.load(open(os.path.join(red, "MANIFEST.json")))
                     .get("batch_id"))
        except (OSError, json.JSONDecodeError):
            stale = True
    if stale or not os.path.exists(man):
        if os.path.exists(ana):
            shutil.rmtree(ana)
        ba.run_analysis(red, ana, args)
    return ana


def test_19_r8c_smoothing(cache):
    """R8c #5/#6/#7: the smoothing bootstrap reports successes, failures and
    reasons (2-D grid always, never 'ok' with an unusable spread); the
    smoothed npz is FOUND through the analysis batch manifest in exploratory
    mode (the producer never wrote the suffixed name the consumer looked
    for); figures state block counts as blocks/month x months = total."""
    # ---- (a) unit level: bootstrap_spread returns (spread, info)
    rng = np.random.default_rng(9)
    n = 12
    lat_c = np.linspace(-30, 30, n)
    lon_c = 30.0 * np.arange(n)
    vals = np.cos(np.deg2rad(lat_c * 3.0)) + 0.1 * rng.random(n)

    def sens_fn(sel):
        if sel is None:
            return vals, np.full(n, 0.3)
        if sel[0][0] == 999:                    # a poisoned replicate
            return vals, np.full(n, np.nan)
        return vals, np.full(n, 0.3)

    sm = ba.Smoother(lat_c, lon_c, sens_fn)
    assert sm.prepare(), sm.skip_reason
    grid_lat = -40.0 + np.arange(9, dtype="float64")
    grid_lon = 2.0 * np.arange(12, dtype="float64")
    good = [list(range(4))] * 3
    try:
        spread, info = sm.bootstrap_spread(1.0, grid_lat, grid_lon,
                                           [good, good])
        ok = (info.get("n_attempted") == 2 and info.get("n_ok") == 2
              and info.get("n_failed") == 0
              and info.get("state") == ba.SE_STATE_ESTIMABLE
              and spread.shape == (len(grid_lat), len(grid_lon))
              and bool(np.isfinite(spread).any()))
        info_txt = json.dumps(info)[:120]
    except Exception as e:                     # noqa: BLE001 (pre-fix shape)
        ok, info_txt = False, f"{type(e).__name__}: {e}"
    check("19 bootstrap_spread returns (spread, info): 2 attempted / 2 ok, "
          "2-D grid", ok, info_txt)
    try:
        spread, info = sm.bootstrap_spread(
            1.0, grid_lat, grid_lon,
            [[[999] + list(range(1, 4))] * 3] * 3)
        ok = (info["n_attempted"] == 3 and info["n_ok"] == 0
              and info["n_failed"] == 3
              and info["state"] == ba.SE_STATE_NONEST
              and spread.shape == (len(grid_lat), len(grid_lon))
              and bool(np.isnan(spread).all())
              and any("finite" in r for r in info["fail_reasons"]))
        info_txt = json.dumps(info)[:140]
    except Exception as e:                     # noqa: BLE001
        ok, info_txt = False, f"{type(e).__name__}: {e}"
    check("19 all replicates failing (non-finite SE): 0 ok / 3 failed, state "
          "not estimable, spread stays 2-D all-NaN with the reason", ok,
          info_txt)
    try:
        spread, info = sm.bootstrap_spread(
            1.0, grid_lat, grid_lon, [good, [[999] + list(range(1, 4))] * 3,
                                      good])
        ok = (info["n_ok"] == 2 and info["n_failed"] == 1
              and spread.shape == (len(grid_lat), len(grid_lon)))
        info_txt = f"n_ok {info.get('n_ok')}, n_failed {info.get('n_failed')}"
    except Exception as e:                     # noqa: BLE001
        ok, info_txt = False, f"{type(e).__name__}: {e}"
    check("19 partial failure: successes and failures counted separately",
          ok, info_txt)
    orig_fit = sm._fit
    calls = [0]

    def flaky_fit(lam, S=None, SE=None):
        calls[0] += 1
        if calls[0] % 2 == 0:
            raise RuntimeError("controlled fit failure")
        return orig_fit(lam, S, SE)

    sm._fit = flaky_fit
    try:
        spread, info = sm.bootstrap_spread(1.0, grid_lat, grid_lon,
                                           [good] * 4)
        ok = (info["n_attempted"] == 4 and info["n_ok"] == 2
              and info["n_failed"] == 2
              and any("fit" in r for r in info["fail_reasons"]))
        info_txt = json.dumps(info)[:140]
    except Exception as e:                     # noqa: BLE001
        ok, info_txt = False, f"{type(e).__name__}: {e}"
    finally:
        del sm._fit
    check("19 injected RBF fit failures are counted as failures with their "
          "reason (not as attempts)", ok, info_txt)

    # R8d #1: a callable fit can return normally but still be a numerical
    # failure. Such predictions must never reach the streaming sums.
    def prediction_case(values):
        pending = iter(values)
        sm._fit = lambda lam, S=None, SE=None: (                 # noqa: E731
            lambda where, value=next(pending):
            np.full(len(where), value, dtype="float64"))
        try:
            return sm.bootstrap_spread(1.0, grid_lat, grid_lon,
                                       [good] * len(values))
        finally:
            del sm._fit

    spread, info = prediction_case([np.nan, np.nan, np.nan])
    ok = (info["n_ok"] == 0 and info["n_failed"] == 3
          and info["state"] == ba.SE_STATE_NONEST
          and np.isnan(spread).all()
          and any("prediction" in r for r in info["fail_reasons"]))
    check("19 R8d all-NaN fitted predictions: 0 ok / 3 failed, spread and "
          "state not estimable, reason recorded", ok, json.dumps(info)[:180])

    spread, info = prediction_case([np.inf, np.inf, np.inf])
    ok = (info["n_ok"] == 0 and info["n_failed"] == 3
          and info["state"] == ba.SE_STATE_NONEST
          and np.isnan(spread).all()
          and any("prediction" in r for r in info["fail_reasons"]))
    check("19 R8d all-Inf fitted predictions: 0 ok / 3 failed, spread and "
          "state not estimable, reason recorded", ok, json.dumps(info)[:180])

    spread, info = prediction_case([1.0, np.nan, 1.0])
    ok = (info["n_ok"] == 2 and info["n_failed"] == 1
          and info["state"] == ba.SE_STATE_ESTIMABLE
          and np.isfinite(spread).all()
          and any("prediction" in r for r in info["fail_reasons"]))
    check("19 R8d partial NaN fitted predictions: 2 valid / 1 failed and "
          "the valid spread is not polluted", ok, json.dumps(info)[:180])

    # A non-finite scalar returned by the scoring step is not a valid score.
    sm._fit = lambda lam, S=None, SE=None: (                     # noqa: E731
        lambda where: np.ones(len(where), dtype="float64"))
    sm._selection_score = lambda observed, predicted, se: np.nan
    try:
        lam, score_info = sm.choose_lambda((12, 1, 2),
                                           [list(range(4))] * 3, splits=5)
    finally:
        del sm._fit
        del sm._selection_score
    ok = (lam is None and score_info["n_valid_splits"] == 0
          and score_info["n_failed_scores"] == 5 * len(sm.LAMBDA_GRID)
          and all(v["n_valid_scores"] == 0
                  for v in score_info["lambda_errors"].values())
          and any("score" in r
                  for r in score_info["score_fail_reasons"]))
    check("19 R8d injected NaN selection scores are all failures and no "
          "lambda is selected", ok, json.dumps(score_info)[:200])

    old_sens_fn = sm.sens_fn
    sm.sens_fn = lambda sel: (vals, np.zeros(n))
    try:
        spread, info = sm.bootstrap_spread(1.0, grid_lat, grid_lon,
                                           [good, good])
    finally:
        sm.sens_fn = old_sens_fn
    ok = (info["n_ok"] == 0 and info["n_failed"] == 2
          and info["state"] == ba.SE_STATE_NONEST
          and any("zero" in r for r in info["fail_reasons"]))
    check("19 R8d all-zero SE cannot form 0/0 normalized weights and is "
          "counted as an explicit failure", ok, json.dumps(info)[:180])

    zero_sm = ba.Smoother(lat_c, lon_c,
                          lambda sel: (vals, np.zeros(n)))
    ok = not zero_sm.prepare() and "zero" in (zero_sm.skip_reason or "")
    check("19 R8d all-zero panel SE is explicitly not estimable before "
          "lambda selection", ok, str(zero_sm.skip_reason))

    ok = (ba._smooth_boot_status({"n_ok": 5, "n_failed": 0}) == "ok"
          and ba._smooth_boot_status({"n_ok": 1, "n_failed": 4}) != "ok")
    check("19 too few valid replicates -> the smoothing entry is NOT "
          "status 'ok'", ok,
          f"{ba._smooth_boot_status({'n_ok': 1, 'n_failed': 4})!r}")

    # ---- (b) end to end: exploratory reduce whose MAIN pairs stay complete
    # (the deleted unit belongs to the +/-1 K pair) -> smoothing succeeds and
    # the figure must find it through the batch manifest (R8c #6)
    run = msr.ensure_smooth_run(cache)
    man = json.load(open(os.path.join(run, "run_manifest.json")))
    amp_w = next(c["cond_id"] for c in man["conditions"]
                 if c["kind"] == "patch_amp" and float(c["amp"]) > 0)
    amp_pid = next(c["pair_id"] for c in man["conditions"]
                   if c["cond_id"] == amp_w)
    m0 = man["months"][0]
    victim = rr.unit_path(run, amp_w, m0, 0)
    original = read_bytes(victim)
    red = os.path.join(cache, "reduce_r8c_smooth_expl")
    ana = os.path.join(cache, "analysis_r8c_smooth_expl")
    figs = os.path.join(cache, "figs_r8c_smooth_expl")
    for d in (red, ana, figs):
        if os.path.exists(d):
            shutil.rmtree(d)
    try:
        os.remove(victim)
        rr.reduce_run(run, *geom_and_mask(run), red, True)
        ba.run_analysis(red, ana, _args())
        log = json.load(open(os.path.join(ana,
                                          "analysis_log_EXPLORATORY.json")))
        sm_log = log["smoothing"]
        batch_files = json.load(open(os.path.join(ana, "MANIFEST.json")))
        batch_files = batch_files["files"]
        ok = bool(sm_log) and all(v["status"] == "ok" for v in sm_log.values())
        for k, v in sm_log.items():
            ok = ok and v.get("file") == f"smoothed/{k}_glob.npz" \
                and v["file"] in batch_files \
                and v["n_boot_reps"] == v["boot"]["n_ok"] >= 2 \
                and v["boot"]["n_failed"] >= 0 \
                and isinstance(v.get("common_blocks_per_month"), list)
        check("19 exploratory smoothing ok: file named once and listed in "
              "the batch; n_boot_reps counts SUCCESSES with failures and "
              "the common sample recorded", ok,
              json.dumps({k: {kk: v.get(kk) for kk in
                              ("status", "file", "n_boot_reps")}
                          for k, v in sm_log.items()})[:180])
        mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
                  "--geometry", os.path.join(run, "hpx_geometry.npz"),
                  "--out-dir", figs, "--mask-nc", os.path.join(
                      run, "ocean_mask_1deg.nc"), "--seasons", "DJF",
                  "--response-maps", amp_pid])
        flog = json.load(open(os.path.join(figs,
                                           "figure_log_EXPLORATORY.json")))
        f5 = next((f for f in flog["figures"]
                   if f["file"].startswith("fig5")), None)
        ok = (f5 is not None and f5["n_panels"] == 2
              and os.path.exists(os.path.join(figs,
                                              "fig5_smoothed_EXPLORATORY.png"))
              and not any("fig5" in s for s in (flog.get("skipped") or [])))
        check("19 exploratory fig5: the smoothed fields are found through "
              "the analysis batch manifest and drawn (was 'not in the "
              "analysis batch' -> skipped)", ok,
              str([s for s in (flog.get("skipped") or []) if "fig5" in s])[:120]
              or f"{f5['n_panels'] if f5 else 0} panels")
        ok = f5 is not None and f5["sample_text"] and all(
            t == "4 blocks/month x 3 months common = 12 blocks, "
                 "3x4 common samples"
            for t in f5["sample_text"].values())
        check("19 fig5 states its OWN common sample (the smoothing's common "
              "blocks of DJF), not the pair-level sample of the first "
              "season", ok, str(f5.get("sample_text") if f5 else None))
        f9 = next(f for f in flog["figures"]
                  if f["file"].startswith("fig9_unsmoothed"))
        ok = (f9["sample_text"].get("DJF/t850")
              == "4 blocks/month x 3 months = 12 blocks (4 samples/block)")
        check("19 fig9 sample text 'blocks/month x months = total' "
              "(n_blocks_total is no longer multiplied by the month count)",
              ok, str(f9.get("sample_text")))
        fx = next(f for f in flog["figures"]
                  if f["file"].startswith("fig9_extras"))
        ok = (fx["sample_text"].get("DJF/t850")
              == "3-4 blocks/month over 3 months = 11-12 blocks "
                 "(4 samples/block)")
        check("19 ragged extras panel states the actual per-panel range "
              "(the +/-1 K pair lost one block)", ok,
              str(fx.get("sample_text")))
        ragged_resp = next(
            f for f in flog["figures"]
            if f["file"] == f"resp_{amp_pid}_DJF_t850_perpatch.png")
        ok = (ragged_resp["n"]
              == "3-4 blocks/month over 3 months = 11 blocks "
                 "(4 samples/block)")
        check("19 ragged response map uses the actual monthly block range "
              "and total", ok, ragged_resp["n"])

        ragged = mfg.season_sample_text([
            {"season": "DJF", "n_blocks_total": "11", "n_months": "3",
             "blocks_per_month": "3|4|4"}], "DJF", 4)
        check("19 R8d one 11-block panel uses actual monthly counts",
              ragged == "3-4 blocks/month over 3 months = 11 blocks "
                        "(4 samples/block)", ragged)
        fallback = mfg.season_sample_text([
            {"season": "DJF", "n_blocks_total": "11", "n_months": "3"}],
            "DJF", 4)
        check("19 R8d panel without monthly counts does not invent a "
              "blocks/month value",
              fallback == "3 months, 11 blocks (4 samples/block)", fallback)
        smooth_fit = {
            "n": np.int64(12), "months": np.array([12, 1, 2]),
            "common_blocks_per_month": np.array([4, 5, 6]),
            "boot_state": np.array(ba.SE_STATE_NONEST)}
        line2, smooth_sample = mfg._smooth_panel_text(smooth_fit, "DJF")
        ok = (smooth_sample
              == "4-6 blocks/month over 3 months common = 15 blocks "
                 "(4 samples/block) (uncertainty not estimable)"
              and "uncertainty not estimable" in line2)
        check("19 R8d smoothing [4,5,6] uses actual common counts and a "
              "<2-valid-replicate title says uncertainty not estimable",
              ok, line2)
    finally:
        restore_file(victim, original)

    # ---- (c) the main run's wording (stage 1 said '36 blocks x 12 months')
    run2 = msr.ensure_main_run(cache)
    red2, ana2 = ensure_analysis(cache, "main", run2)
    figs2 = os.path.join(cache, "figs_r8c_main")
    if os.path.exists(figs2):
        shutil.rmtree(figs2)
    mfg.main(["--reduce-dir", red2, "--analysis-dir", ana2,
              "--geometry", os.path.join(run2, "hpx_geometry.npz"),
              "--out-dir", figs2, "--mask-nc", os.path.join(
                  run2, "ocean_mask_1deg.nc"),
              "--response-maps", "IP01_a2,UNIF_a2"])
    flog = json.load(open(os.path.join(figs2, "figure_log.json")))
    f9 = next(f for f in flog["figures"]
              if f["file"] == "fig9_unsmoothed.png")
    ok = (f9["sample_text"].get("ANN/t850")
          == "3 blocks/month x 12 months = 36 blocks (4 samples/block)")
    check("19 main-run fig9 ANN: '3 blocks/month x 12 months = 36 blocks, "
          "4 samples/block' (the real stage-1 figure said 36 blocks x 12 "
          "months)", ok, str(f9.get("sample_text")))
    resp = {f["file"]: f for f in flog["figures"]
            if f["file"].startswith("resp_")}
    r_unif_tpf = next(f for name, f in resp.items()
                      if "UNIF" in name and "ANN" in name
                      and name.endswith("_tpf_perK.png"))
    r_unif_t = next(f for name, f in resp.items()
                    if "UNIF" in name and "ANN" in name
                    and name.endswith("_t850_perK.png"))
    r_patch = next(f for name, f in resp.items()
                   if "ANN" in name and name.endswith("_perpatch.png"))
    ok = (r_unif_tpf["unit"] == "mm day$^{-1}$ K$^{-1}$"
          and r_unif_t["unit"] == "K K$^{-1}$"
          and r_patch["unit"] == "K"
          and r_unif_tpf["n"] == "3 blocks/month x 12 months = 36 blocks "
                                 "(4 samples/block)")
    check("19 per-K response maps carry the complete unit (K K^-1, "
          "mm day^-1 K^-1) and the block-count sample size", ok,
          f"tpf perK '{r_unif_tpf['unit']}', t850 perK '{r_unif_t['unit']}', "
          f"patch '{r_patch['unit']}', n '{r_unif_tpf['n']}'")


def test_20_r8c_stage1_geometry(cache):
    """R8c #9/#4/#7 on the real stage-1 metadata: the +/-1 K conditions of
    conditions.csv have EMPTY geometry columns; the pair geometry is
    resolved through patch_id, the actual dSST file (path + sha from the
    reduce batch's full condition records) drives the 1 K contour with the
    REAL amplitude in the fallback, the extras figure stops calling them
    'no single patch centre', and the figure inputs are hash-bound to the
    batches they came from."""
    layout_rows = read_csv(os.path.join(SST_PATCH,
                                        "barsugli2006_fig3_layout.csv"))
    ip13 = next(r for r in layout_rows if r["id"] == "IP13")
    layout = os.path.join(cache, "r8c_stage1_layout.csv")
    with open(layout, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(ip13.keys()))
        w.writerow([ip13[k] for k in ip13])
        for r in [x for x in layout_rows if x["id"] != "IP13"][:9]:
            w.writerow([r[k] for k in ip13])
    run = msr._ensure(cache, "r8c_stage1_run", layout_csv=layout,
                      n_patches=10, months=[12, 1, 2], n_blocks=2,
                      shared_noise_amp=0.5, block_noise_amp=0.0,
                      cond_noise_amp=0.05, seed_base=27000)
    red = os.path.join(cache, "reduce_r8c_stage1")
    reduce_run(run, red)
    # swap in the REAL stage-1 conditions.csv (patch_amp / patch_sum geometry
    # columns empty) and re-seal its batch file entry -- exactly the state
    # the real machine published.  The batch's full condition records keep
    # pointing at the ACTUAL dSST files (their cond_ids are renamed to the
    # real stage-1 names IP13_w1 / IP13_c1 so the warm row of conditions.csv
    # finds its file, as it would on the real machine).
    shutil.copyfile(os.path.join(STAGE1_FIXTURES, "conditions.csv"),
                    os.path.join(red, "conditions.csv"))
    man_path = os.path.join(red, "MANIFEST.json")
    bm = json.load(open(man_path))
    bm["files"]["conditions.csv"] = {
        "sha256": rr.sha256_file(os.path.join(red, "conditions.csv")),
        "bytes": os.path.getsize(os.path.join(red, "conditions.csv"))}
    cf = dict(bm["conditions_full"])
    for old, new in (("IP13_a1_w", "IP13_w1"), ("IP13_a1_c", "IP13_c1")):
        if old in cf:
            cf[new] = dict(cf.pop(old))
    bm["conditions_full"] = cf
    with open(man_path, "w") as f:
        json.dump(bm, f, indent=2, sort_keys=True)
        f.write("\n")

    # the geometry fallback alone: patch_shapes with the pair's REAL +1 K
    lat1, lon1 = pl.canonical_grid()
    by_pid = mfg.load_pair_geometry(red, "")
    ok = by_pid["IP13_a1"]["geometry"] and all(
        math.isfinite(v) for v in by_pid["IP13_a1"]["geometry"][0][:4])
    check("20 load_pair_geometry resolves IP13_a1 through patch_id (the "
          "real conditions.csv row is empty)", ok,
          str(by_pid["IP13_a1"]["geometry"][:1]))
    ones = np.ones((lat1.size, lon1.size))
    shapes = mfg.patch_shapes(by_pid, "IP13_a1", lat1, lon1,
                              (lat1, lon1, ones), amp=1.0)
    la, lo, dlat, dlon, _gamp = by_pid["IP13_a1"]["geometry"][0]
    want = pl.patch_field(pl.Patch("IP13", la, lo, dlat, dlon, 1.0),
                          lat1, lon1, ones)
    ok = (len(shapes) == 2                        # one geometry per arm
          and all(np.array_equal(s, want) for s in shapes)
          and float(np.abs(shapes[0]).max()) < 1.0 + 1e-12)
    check("20 the shape fallback uses the REAL amplitude (the +1 K field "
          "itself per arm, not amp 2 K scaled by 1/2)", ok,
          f"n {len(shapes)}, equal {np.array_equal(shapes[0], want)}, "
          f"max {float(np.abs(shapes[0]).max()):.6f}" if shapes else "none")

    ana = os.path.join(cache, "analysis_r8c_stage1")
    if os.path.exists(ana):
        shutil.rmtree(ana)
    ba.run_analysis(red, ana, _args(("--no-smooth",)))
    sens = read_csv(os.path.join(ana, "sensitivity_barsugli.csv"))
    row = find(sens, pair_id="IP13_a1", var="t850", region="glob",
               season="DJF")
    real = find(read_csv(os.path.join(STAGE1_FIXTURES, "conditions.csv")),
                cond_id="IP13_w")
    ok = row["lat_c"] == real["lat_c"] and row["lon_c"] == real["lon_c"] \
        and row["lat_c"] != ""
    check("20 sensitivity table carries the resolved +/-1 K geometry (was "
          "empty -> 'no single patch centre')", ok,
          f"lat_c {row['lat_c']}, lon_c {row['lon_c']} (IP13 standard "
          f"{real['lat_c']}, {real['lon_c']})")

    figs = os.path.join(cache, "figs_r8c_stage1")
    if os.path.exists(figs):
        shutil.rmtree(figs)
    mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
              "--geometry", os.path.join(run, "hpx_geometry.npz"),
              "--out-dir", figs, "--mask-nc", os.path.join(
                  run, "ocean_mask_1deg.nc"),
              "--response-maps", "IP13_a1", "--seasons", "DJF"])
    flog = json.load(open(os.path.join(figs, "figure_log.json")))
    fx = next(f for f in flog["figures"]
              if f["file"].startswith("fig9_extras"))
    no_centre = fx.get("no_centre_pairs", [])
    ok = ("IP13_a1" in (fx.get("pair_ids") or []) and "IP13_a1" not in no_centre)
    check("20 extras figure: IP13_a1 is drawn at its patch centre, not in "
          "the 'no single patch centre' corner block (was mislabelled)",
          ok, f"pairs {fx.get('pair_ids')}, no-centre {no_centre}")
    resp = [f for f in flog["figures"] if f.get("pair_id") == "IP13_a1"]
    ok = bool(resp) and all(f["contour_source"] == "dSST file "
                            "(hash-verified)" for f in resp)
    check("20 response maps of the real +/-1 K condition IP13_a1 succeed "
          "with the hash-verified actual dSST file contour (was ValueError: "
          "IP13_a1: lat_c is not finite)", ok,
          str([(f["file"], f["contour_source"]) for f in resp])[:160])
    ok = all(f["title"].find("linear response") >= 0 for f in resp)
    check("20 response-map titles carry the +1 K patch normalisation", ok,
          resp[0]["title"][:90].replace("\n", " ") if resp else "none")

    # ---- R8c #4: the figure inputs are bound to the batches
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        # (a) an ocean mask that is NOT the reduce batch's mask -> refuse
        wrong = os.path.join(tmp, "wrong_mask.nc")
        shutil.copyfile(os.path.join(run, "ocean_mask_1deg.nc"), wrong)
        with pl.netcdf_file(wrong, "a") as f:
            f.variables["ocean_mask"][90, 180] = 0.0
        try:
            mfg.main(["--reduce-dir", red, "--analysis-dir", ana,
                      "--geometry", os.path.join(run, "hpx_geometry.npz"),
                      "--out-dir", os.path.join(tmp, "figs_wrong_mask"),
                      "--mask-nc", wrong, "--seasons", "DJF"])
            ok, msg = False, "accepted"
        except SystemExit as e:
            ok = "sha256" in str(e)
            msg = str(e)[:120]
        check("20 figures refuse an ocean mask whose sha256 is not the "
              "reduce batch's mask", ok, msg)
        # (b) a tampered response field (sha no longer matches the batch)
        red2 = os.path.join(tmp, "red_tampered_field")
        shutil.copytree(red, red2)
        rewrite_npz(os.path.join(red2, "fields_wc", "IP13_a1.npz"),
                    seasons=np.array(["DJF"], dtype="<U3"))
        try:
            mfg.main(["--reduce-dir", red2, "--analysis-dir", ana,
                      "--geometry", os.path.join(run, "hpx_geometry.npz"),
                      "--out-dir", os.path.join(tmp, "figs_tamper_field"),
                      "--response-maps", "IP13_a1", "--seasons", "DJF"])
            ok, msg = False, "accepted"
        except (SystemExit, ba.AnalysisError) as e:
            ok = "sha256" in str(e)
            msg = str(e)[:120]
        check("20 figures refuse a response-field npz that fails its batch "
              "sha256 (was: existence + listing only)", ok, msg)
        # (c) a tampered sst_following npz -> the analysis refuses
        red3 = os.path.join(tmp, "red_tampered_sstf")
        shutil.copytree(red, red3)
        rewrite_npz(os.path.join(red3, "sst_following_blocks", "IP13_a2.npz"),
                    n_pix=np.int64(1))
        try:
            ba.run_analysis(red3, os.path.join(tmp, "ana_tamper_sstf"),
                            _args(("--no-smooth",)))
            ok, msg = False, "accepted"
        except ba.AnalysisError as e:
            ok = "sha256" in str(e)
            msg = str(e)[:120]
        check("20 analysis refuses a tampered sst_following npz (sha256 vs "
              "the reduce batch MANIFEST)", ok, msg)


# ----------------------------------------------------------------- main

def main():
    import hashlib  # noqa: F401  (used via hashlib_of)
    os.makedirs(CACHE, exist_ok=True)
    test_5_denominators(CACHE)
    test_6_zero(CACHE)
    test_7_additivity_amplitude(CACHE)
    test_7b_seasonal_contrasts()
    test_8_bootstrap(CACHE)
    test_8b_common_keys(CACHE)
    test_8c_sst_following(CACHE)
    test_9_smoothing(CACHE)
    test_10_se_states(CACHE)
    test_11_figures(CACHE)
    test_12_batches(CACHE)
    test_13_fixtures()
    test_14_cache_binding(CACHE)
    test_15_partial_months(CACHE)
    test_16_exploratory_correlation(CACHE)
    test_17_g4r6_layout_units(CACHE)
    test_18_r8c_corr_months(CACHE)
    test_18b_r8c_single_block(CACHE)
    test_19_r8c_smoothing(CACHE)
    test_20_r8c_stage1_geometry(CACHE)
    print(f"\n{PASS_COUNT[0]} PASS, {len(FAILURES)} FAIL"
          + ("  (FAILURES: " + ", ".join(FAILURES) + ")" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
