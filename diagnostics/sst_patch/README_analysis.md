# From unit files to Barsugli figures — analysis pipeline (INTERFACE v2 + R8)

One page for the consumer side of `INTERFACE.md` **v2** (§7, plus the §8
reading-side conventions): `reduce_runs.py`, `make_hpx_mask.py`,
`barsugli_analysis.py`, `make_figures.py`.  Pure numpy / scipy / matplotlib,
no xarray / netCDF4 / healpy / cartopy; runs with numpy 1.26 (server, Python
3.12) and 2.x (local, 3.14).  Self-tests: `tests/test_reduce_runs.py`
(identity/input binding, key checks, block SE, season weights, rtnet_rel,
exploratory mode, zero check, condition audit, batches, fixtures),
`tests/test_barsugli_analysis.py` (sensitivity truth, zero status,
amplitude/additivity seasonal contrasts, common-key bootstrap, smoothing,
SST-following footprint, SE states, figures, batch/no-fallback, fixtures,
cache binding) on synthetic runs from `tests/make_synthetic_run.py` whose
identity/audit files now use the **real v2 structure** (checked against
`tests/fixtures/smoke_v2_meta`).  Reworked after design audit R6 and
analysis audit R8 (items #1–#16), then after the first real-machine runs
(G4r4: the geometry-metadata shapes the runner actually froze, and runs
over a subset of months — no complete season — no longer fail the
analysis), then in G4r5 (the exploratory warm/cold correlation moved to
the whole-group common per-month block keys for its point estimate and
bootstrap alike, closing R8 #9's counterexample of a +1 truth scored at
r ≈ −0.8; `make_hpx_mask.py` now shares the reducer's geometry-metadata
rule instead of a divergent `str()`-based copy that rejected the real
shape-(1,) `['NEST']` pixel_order); then in G4r6 after the first-stage
real figures.  G4r6: the main figure is the paper's **two columns** —
global-mean T850 and precipitation — with every other `--vars` entry
moved to its own `fig9_<var>.png` (e.g. `fig9_t2m.png`); panel titles
are two lines (variable + unit / season + sample size); the frozen
warm/cold-correlation values of test 16 compare within 1e-12 relative /
1e-15 absolute instead of bitwise (numpy 1.26 on the server sums the
identical data in a different order than numpy 2.5 locally — the
estimator is unchanged).  The real acceptance-run metadata and
the real geometry / masks are fixed fixtures under
`tests/fixtures/acc_v4_meta` and `tests/fixtures/real_inputs`, and the
first-stage real reduce metadata (98 conditions, ±1 K / synthetic-sum /
uniform / zero extras) under `tests/fixtures/stage1_meta`.  Reworked once
more after final audit R8c (G4r7): the zero check locates the true
(sample, variable, pixel) argmax and follows every `kind == "zero"`
condition by name; the reduce batch id binds the units actually read
(each with its file sha256), the missing keys and the full condition
records; the condition-audit positivity rules hold on every worker line;
a dropped month no longer shifts the warm/cold correlation onto another
month's rows; single-block months mark every derived uncertainty "not
estimable" instead of emitting zero-width intervals and ~0 SEs; the
smoothing bootstrap counts its successes/failures and its npz address is
resolved from the analysis batch (never rebuilt as a suffixed name);
figures state sample sizes as *k blocks/month × m months = N blocks (4
samples/block)* with real per-panel ranges and complete per-K units; and
±1 K geometry / actual dSST files resolve through `patch_id` and the
batch's full condition records.  Superseded products (GFMIP
normalised-derivative map, local/remote split — R6 #14) remain **deferred**
and are not produced by this code.

## Pipeline

```bash
cd sst_patch
# 0. (once) HEALPix ocean mask from the frozen 1-deg mask (mandatory in v2;
#    its sha256 is part of the experiment identity; the geometry is
#    validated before use -- R8 #1 -- with the reducer's nside/pixel_order
#    metadata rule, G4r5)
python3 make_hpx_mask.py --mask-nc <ocean_mask_1deg.nc> --geometry <hpx_geometry.npz> \
    --out <hpx_ocean_mask.npz>
# 1. unit files + run_manifest.json v2 -> tables and mean fields.  Binds the
#    run to its frozen identity and inputs, re-derives the HEALPix mask from
#    the 1-deg freeze, checks the condition audit, accumulates the
#    per-sample zero-perturbation check, writes per-block sst footprint
#    fields, and publishes everything as one batch (R8 #1/#3/#7/#8/#12)
python3 reduce_runs.py --run-dir R --geometry G --ocean-mask-hpx M \
    --out-dir REDUCE [--ocean-mask-1deg M1] [--allow-incomplete]
# 2. sensitivities (unconditional tables first), check quantities, common-key
#    block bootstrap, optional smoothing -- again one published batch whose
#    upstream must be the reduce batch (R8 #2-#11/#15/#16)
python3 barsugli_analysis.py --reduce-dir REDUCE --out-dir ANA \
    [--bootstrap-B 1000] [--bootstrap-seed 20260919] [--smooth-boot-n 200] [--no-smooth]
# 3. figures (unsmoothed main = the paper's two columns, T850 +
#    precipitation, standard +/-2 K patches only; other --vars entries in
#    their own fig9_<var>.png; extras separate, smoothed secondary,
#    response maps with an explicit normalisation in file name and title)
python3 make_figures.py --reduce-dir REDUCE --analysis-dir ANA --geometry G \
    --out-dir FIGS [--mask-nc <ocean_mask_1deg.nc>] \
    [--response-maps IP13_a2,IP04_a2] [--uniform-maps] \
    [--resp-norm per_K|per_patch] [--seasons DJF,JJA,ANN] [--vars t850,tpf]
```

For the formal figure run, also generate response maps from a **real ±1 K
condition** (for example `--response-maps IP13_a1`), rather than treating
the synthetic response-map regression as real-data validation.  Retain the
perturbation summary and the source record (path and sha256) with those
figures.

`--ocean-mask-1deg` defaults to the identity payload's `inputs` entry and
then to `<run-dir>/ocean_mask_1deg.nc`; if the frozen 1-deg mask cannot be
found at all the reducer **errors** (the HEALPix mask cannot be re-derived —
R8 #1).

## Batches and the exploratory state (audit R8 #2/#3)

Every stage writes its complete output set into `<out>.staging_<utc>`,
self-checks it, writes `MANIFEST.json` (batch id over the condition set,
`n_blocks`, code sha256, input digest / upstream batch, exploratory flag;
plus per-file sha256 and byte counts) and publishes by an atomic directory
rename.  A failed run publishes nothing; a re-run replaces the previous
output **wholesale** (stale products — e.g. old smoothed files — cannot
survive).  Consumers require a complete `MANIFEST.json` of the right stage,
re-verify the sha256 of every file they open, and check the chain
(figure batch → analysis batch → reduce batch); a mixed or pre-R8 directory
is refused with a message naming the offender.  The exploratory state is
determined **once** from `reduce_log.json`: every file is then addressed by
its exact `_EXPLORATORY`-suffixed name with **no per-file fallback**, so a
stale formal table left in the directory is never read by mistake (and a
missing suffixed file next to a formal variant is a named error).  The state
propagates to every analysis output name, the NPZs, `analysis_log.json` and
every figure (prominent annotation with the actual unit counts and the
missing list).

## Reduce: verification before statistics (audits R6 #2, R8 #1, R8 #12)

The reducer does not trust the tree it reads.  It recomputes the canonical
identity payload digest (`json.dumps(payload, sort_keys=True,
separators=(",", ":"))` → sha256) and requires it to equal both the stored
`identity_sha256` and the manifest value; the payload's immutable fields
(months, variables, block_size, carrier_year) are compared with the
manifest.  Before any statistic it hashes the actual geometry, the frozen
1-deg mask, the HEALPix mask and **every dSST file** against the frozen
values; the geometry must be float64 (49152,) finite in range at nside 64
NEST — `nside` a **0-dim integer equal to 64**, `pixel_order` a unicode
string of shape **() or (1,)** whose unique value is exactly `"NEST"`
(G4r4: the interface fixes the values, not the storage shape, and the real
`hpx_geometry.npz` froze the shape-(1,) array `['NEST']`; byte strings,
other shapes and other values are rejected); the HEALPix mask must be
`bool` and equal, value by value, to the mask re-derived from the 1-deg
freeze (containing-cell rule); dSST files must be
on the canonical 1-deg grid, float64, finite and exactly zero on land.
From `run_manifest.json` + the identity it regenerates the expected
`(cond_id, month, block)` keys, the time table (compared with the archived
`time_table.json` entry by entry) and the seed formula; every unit is
checked for identity, path-vs-content keys, seeds, times, sample_index,
hour_bin, variable order, `dsst_sha256`, a uniform `base_window_sha256`,
float32/finite fields.  The condition audit (§6/§8 reading side) must have
finite numeric fields everywhere, one line per (cond, worker), worker
consistency of `dsst_sha256`, both integrals (1e-6 relative),
`max_abs_hpx_K` and `n_pix_changed` (exact); encoded-condition fields are
required equal only between lines with identical `audit_times`, are
recorded (not compared) when the audit times differ, and old-format lines
without `audit_times` are logged as "old format, not compared" (the smoke
fixtures behave this way); the 1° integral is recomputed from the
hash-verified dSST file; base/zero must show zero perturbation, non-zero
kinds a non-zero encoded change.  The log lists exactly which fields were
checked.  `--allow-incomplete` pairs by sample-key intersection and marks
everything `_EXPLORATORY` as described above.

## Reduce outputs (`REDUCE/`, exact columns = INTERFACE v2 §7)

`conditions.csv` (one row per condition; `integral_1deg_K_km2` recomputed
from the hash-verified dSST file with exact 1° cell areas R²Δλ(sin φ_top −
sin φ_bot), R = 6371 km; `integral_hpx_K_km2` from the condition audit; base
= 0.0), `paired_monthly/seasonal.csv` (x_c − x_base keyed by cond_id),
`wc_monthly/seasonal.csv` (x_warm − x_cold keyed by **pair_id**),
`paired_blocks.csv` / `wc_blocks.csv` (block-mean values with their
`(month, block)` keys — the input for bootstrap, additivity and amplitude
contrasts on the same blocks), `samples.csv` (long; per-sample regional
means with time and seed), `fields/<cond>.npz` (conditions other than base),
`fields_wc/<pair>.npz`, `fields_base.npz` (mean + `sd_sample`) — float32 (5,
n_var, 49152), seasons always in the fixed order **DJF, MAM, JJA, SON, ANN**
(consumers read by key) — `sst_following_blocks/<pair>.npz` (per-block
warm−cold sst response on the single-arm |ΔSST| ≥ 1 K footprint with the
hash-verified x = ΔSST_w − ΔSST_c, R8 #8), `reduce_log.json` and the batch
`MANIFEST.json`.  Variables = stored variables + derived `rtnet_rel =
−(rsut + rlut)` (W m⁻²), computed **per sample** before any statistic.
Regions: `glob`, `ntx` (φ>30°), `trop`, `stx`, `ocn`, `lnd` (ocean mask
mandatory).  Units as returned by the model; the tpf ×86400 conversion
happens once, in the analysis, for means and SEs alike.

The **zero-perturbation check** (R8 #7) accumulates the maximum
|zero − base| over every sample, variable and pixel of every complete block
pair (errors that cancel in a mean, e.g. +1/−1 across samples, still fail),
records where it occurred, and reports pass / fail / not-checked (no zero
condition) in the log, the batch MANIFEST, and from there in **every**
figure caption.

### Standard errors: why blocks

One block = 4 samples, one in each 6-hour bin, sharing the block's latent
seeds.  The independent unit of the sampling design is the **block**, not
the sample.  Monthly statistics take the mean of the 4 bin values per
block, then `mean` = mean of block means, `se` = sd(block means, ddof=1)/√n
(NaN where n_blocks < 2 — the SE is then *not estimable*, see below);
seasons are weighted by **calendar days** of the carrier year 2001, mean
Σ w_m mean_m, SE = √(Σ w_m² se_m²); a season exists only when all its
months are present.

### Runs over a subset of months (G4r4)

A run over, say, January and July only (the acceptance-run shape) has **no
complete season**.  That is a fact about the run, not an error: the reducer
writes `seasons_missing_months` (season → its missing calendar months)
into `reduce_log.json` **and the batch MANIFEST**, prints the note
`missing month(s), season not computed (缺月，季节未计算)` with the exact
months, and still writes every seasonal table (header-only when every
season is missing) plus the all-NaN field npz.  The analysis skips such
seasons everywhere — the uniform-response table that used to abort with
`no wc_seasonal rows` is written header-only with a
`uniform_response_skipped` note in `analysis_log.json`; a season that *is*
computed but lacks its ocn/lnd rows remains an error.  Figures skip a
missing season's panels (panel title carries the ASCII note "missing
month(s) …, season not computed", as does the figure title), a figure with
no plottable panel is skipped with the reason recorded in
`figure_log.json` and the batch MANIFEST — never an error exit.

### Exploratory joint statistics on ragged block keys (G4r5)

An exploratory reduce (`--allow-incomplete`) may leave different conditions
with different per-month block keys.  Cross-condition statistics then need
one well-defined joint sample; for the warm/cold pattern correlation that
sample is, per month, the **intersection over all participating patches and
both their arms** (see `warm_cold_correlation.csv` below for the month-drop
rule and the recorded provenance).  R8b's counterexample — a dataset whose
true correlation is +1 where each arm's own-block seasonal means score
r ≈ −0.8 — is a standing regression (test 16).  The amplitude dependence,
additivity and smoothing already drew on the common keys of exactly the
conditions they involve (R8 #4/#6); `bootstrap_se.csv` remains per-condition
on each condition's own keys.

## Analysis outputs (`ANA/`)

Written unconditionally, before any smoothing (audit R6 #11):

- `sensitivity_barsugli.csv` — per pair × season × var × region:
  S = mean_wc/(I_w − I_c), SE = se_wc/|I_w − I_c| (**physical units**), the
  SE classification `SE_state` ∈ {estimable, zero, nonestimable} and
  `S_over_SE` = NaN whenever the SE is not estimable (R8 #10); the same
  with the HEALPix integrals (`S_hpx`, `SE_hpx`) and their relative
  difference; display columns `S_1e9`, `SE_1e9`, `S_hpx_1e9` carry the
  paper's 10⁻⁹ scaling — the scaling never feeds back into any computation
  (R8 #16: the noise report reads the physical `S`/`SE` columns).
- `main_pair_ids.csv` — the standard `kind='patch'`, |amp|=2 pairs that the
  **main** statistics use (R8 #11); fig9 and the warm/cold correlation read
  this list, and the ±1 K / two-patch-sum / uniform pairs go to
  `fig9_extras` and `warm_cold_correlation_extras.csv` instead of mixing
  into the main selection.
- `sensitivity_warm_cold.csv` — single arms S_w = mean_d(w)/I_w,
  S_c = mean_d(c)/I_c, SE divided by |I_arm| (+ `SE_state`).
- `warm_cold_correlation.csv` / `..._extras.csv` — pattern correlation of
  S_w vs S_c across patches with a bootstrap 95 % interval computed from
  the **same common-key sample** as the point estimates (R8 #9).  G4r5 made
  that sample the **whole-group** one: per month, the intersection of the
  block-key sets of *every* participating patch and **both** its arms —
  point estimate and interval resample exactly those blocks (one
  synchronized draw set).  In exploratory mode a month whose intersection
  holds fewer than 2 blocks does not participate (the calendar-day weights
  renormalise over the participating months) and a group left with no month
  is skipped; the participating `pair_ids`, `months_used`,
  `common_blocks_per_month` and `n_common_blocks` are columns of the table
  and recorded per group in `analysis_log*.json` (`warm_cold_correlation`).
  On complete data the point estimate stays the reducer's seasonal-table
  value and the code asserts the common sample **is** every arm's own
  sample, so formal results are bitwise the pre-G4r5 numbers (regression
  tested against frozen values).
- `noise_report.csv` — physical S, SE, SE_state, SNR and the block count
  per month for (t850, tpf) × glob; `n_blocks_needed_snr3` is the SNR=3
  diagnostic only.
- Check quantities (design §9): `zero_check.csv` (the reducer's per-sample
  zero-perturbation result with the offending key), `uniform_response.csv`
  (ocn/lnd t2m and tpf per K; **missing ocn/lnd rows within a computed
  season are an error**; a season with no months at all is skipped with a
  note — header-only when every season is missing, G4r4),
  `amplitude_dependence.csv` and `additivity.csv` (**monthly-then-seasonal**,
  R8 #4: per-month contrasts on the common blocks, monthly mean and SE,
  then calendar-day weighted seasonal mean and SE — the amplitude ratio is
  the ratio of the two seasonal sensitivities with a common-block bootstrap
  SE; a missing month means no season), `sst_following.csv` (through-origin
  regression of e_sst on ΔSST_w − ΔSST_c over the single-arm |ΔSST| ≥ 1 K
  footprint, SE by block bootstrap, spatial R²; the intercept is fixed at 0
  by construction — a paired difference vanishes with zero forcing — and is
  not estimated, R8 #8).
- `bootstrap_se.csv` — per-condition block bootstrap (B = 1000, fixed seed)
  on each condition's **own per-month key sets** (the correct sample for a
  per-condition SE; R8 #9): identical key sets share one resample, formal
  mode refuses ragged keys outright, and the cross-condition joint
  statistics (the warm/cold correlation above, amplitude dependence,
  additivity, smoothing) draw on the common keys of exactly the conditions
  they involve — never a truncation by array length or an index clip.
  Replicates are computed season by season and released (R8 #15).

## Smoothing (optional, `ANA/smoothed/*.npz`)

A **visualisation approximation**, never a claim that only statistically
robust features remain: thin-plate RBF on the sphere embedding.
**Dimensionless** (R8 #5): S and SE are divided by a fixed reference scale
(the median |S| of the panel, recorded in the npz and the log) and the
per-point smoothing weight is `λ · (SE/scale)² / mean((SE/scale)²)`, so the
smoothed shape (divided by the same scale) is invariant under a common
rescaling of S and SE — the physical-unit regime S ≈ 10⁻⁹ works exactly
like the O(1) regime (regression-tested at 1e-9 and 1e3).  The λ search is
a **month-stratified, cross-condition synchronised split-half predictive
check** (R8 #6): each month's common blocks are split into halves of ≥ 2
blocks each (a month with fewer than 4 blocks makes the run ineligible),
the same split indices are used for every patch, valid splits are counted,
and fewer than 5 valid splits (or all-λ fit failures) skips smoothing with
the reason and the per-λ valid-score counts logged.  Non-finite fitted
predictions, selection losses or scalar scores are logged as failures and
never counted or accumulated; all-zero SE weights are explicitly
non-estimable rather than normalized as 0/0.  Fewer than two valid smoothing
bootstrap replicates makes the spread non-estimable and is stated in the
panel title.  χ²/n at the chosen λ is stored for reference only; display is
limited to ≤ 20° great-circle
from the nearest patch centre (a display range limit).  Each npz carries
the field plus a bootstrap spread and the `exploratory` flag.

## Figures (`FIGS/`)

`fig9_unsmoothed.png` (main): DJF/JJA/ANN × t850/precipitation of the
**standard ±2 K patches only** (the pair list comes from
`main_pair_ids.csv`) — the paper's Fig. 9 layout, **exactly two columns**
(G4r6: global-mean T850 and global-mean precipitation; every other
`--vars` entry, e.g. the 2 m temperature, is drawn in its own
`fig9_<var>.png` of the same pairs instead).  The unsmoothed S in 10⁻⁹
units at each patch centre, filled where |S| ≥ 2 SE, open otherwise,
**grey x where the SE is not estimable** ("cannot judge the 2 SE
relation", R8 #10), with each panel title on two lines — variable + unit
/ season + actual sample size (balanced blocks × months, actual monthly
ranges for ragged data, or months plus total blocks when monthly counts are
unavailable) — plus the
zero-perturbation status, the exploratory annotation when applicable, and a
model caption from the identity payload (model + dataset label + checkpoint
name — never the run name, R8 #13).  The per-patch value labels use a
small font, alternate above/below the marker in patch-position order and
are pushed apart until their rendered boxes stop overlapping (G4r6, for
dense regions like the Atlantic); pairs without a single patch centre
(two-patch sums, the uniform ocean) list their values in a small corner
block instead of a label at a NaN position.  `fig9_extras.png`: the ±1 K,
sum and uniform pairs (paper variables), separate from the main figure
(R8 #11) — non-standard-pair panels of the moved variables are named in
the `skipped` log, not drawn silently.  `fig5_smoothed.png`:
only panels whose smoothed npz is listed in the analysis batch MANIFEST.
`resp_<pair>_<season>_<var>_<perK|perpatch>.png`: linear response field
with the **normalisation in the file name and the title**
(`--resp-norm per_K|per_patch`; patch kinds default to "+2 K patch response
= e/2", uniform defaults to per K); black stipple where the SE is estimable
and |mean| < 2 SE, grey stipple where the SE is not estimable
(significance cannot be judged); the dashed 1 K |ΔSST| contour comes from
the hash-verified dSST file when readable (fallback: the patch shape on the
real ocean mask — never an all-ocean mask).  Every figure variable
must have a display unit — the table in `barsugli_analysis.UNIT_DISPLAY`
covers all 14 figure-bound variables (t850, t2m, tpf, rlut, rsut, rsds,
rtnet_rel, z500, z200, u200, msl, tcwv, sst, sic; sic is the
dimensionless `1`) and a missing entry raises instead of drawing an empty
`[]` (G4r6).  Long titles and footers are
wrapped and verified against the rendered figure bounds
(`fig.canvas.draw()` + text bboxes), shrinking the font until they fit,
**and** the text boxes (figure title, panel titles, footer note) are
checked pairwise for overlap with the same shrink / re-wrap retries
(G4r6); the check results (`overflow`, `overlap`, `label_overlaps`) are
stored in `figure_log.json` next to each figure's metadata (vars, panel
units, pair ids, marker counts, panel counts — R8 #13/#14).  Seasons without
months are skipped, not fatal (G4r4): the note goes into the panel title,
the figure title, `figure_log.json` (`skipped` list with reasons) and the
batch MANIFEST (`seasons_missing_months`).  The figure set is
itself a published batch whose upstream must be the analysis batch.

## Resources and caches (audit R8 #15, R8c #10)

`reduce_log.json` and `analysis_log.json` record per-stage timings and the
peak RSS (`resource.getrusage`; the analysis processes bootstrap replicates
season by season and releases them).  Synthetic test runs are cached bound
to the builder's sha256 and build arguments (`build_info.json`); reduce /
analysis test caches are bound to the stage `code_sha256` (and the analysis
parameters) recorded in their batch MANIFESTs — either change rebuilds
(R8 #14).

**Workspace and memory budget (R8c #10).**  Reserve at least **20 GB of
free disk per analysis workspace beyond the raw run outputs** — the reduce
staging dir briefly holds the new batch next to the previous one, the
per-month field scratch peaks around 9.6 GB and the final float32 field
set around 4 GB at the full 98-condition × 12-month × 8-block scale, and
the publish step needs room for both generations — plus a **few GiB of
RAM** for the streaming reducer and the seasonal bootstrap.  The stage-one
measurement (1,176 units reduced in 833 s, peak RSS ≈ 0.75 GiB) scales by
a factor of eight to roughly **1.85 h** for 9,408 units.  Per-unit sha256
now adds input reads, but its separate I/O and timing cost was not measured.
This remains a budget estimate only: final-scale RSS, I/O volume and wall
time are to be measured and recorded by the client on the server for the
reduction, analysis, smoothing and figure stages, and the real
smoothing path (43 points, ≥ 8 blocks/month) has not yet been exercised on
real data (R8c #10) — do not treat the smoke-run figures as its
validation.

## Correspondence with Barsugli et al. (2006) appendix A, and differences

Same role: sensitivity of global- and regional-mean fields to SST patches,
S = (warm − cold)/(I_w − I_c), unsmoothed values with SEs primary, smoothed
contours as a visual aid, split into warm/cold arms with their correlation.
Different by design (R6 #6, #12, #16; R8 #4/#10): SEs come from paired
same-seed blocks combined monthly-then-seasonally with calendar weights,
not a control-run variance or a cross-month pool; the smoother is a 3-D
sphere-embedding RBF with a dimensionless, split-half-chosen λ instead of
RKPACK's spherical spline with χ² = n; the quantitative Fig. 9 comparison
stays **qualitative** until a digitised table of their values exists; the
uniform ocean pair is this experiment's own diagnostic, not their pattern
II.  Deferred from this round: GFMIP normalised-derivative maps and the
local/remote decomposition (R6 #14).

## Known limitations

- `--allow-incomplete` mixes months with different block counts; every
  joint statistic then uses the per-month common key sets (recorded per
  table via `n_blocks` / `blocks_per_month`) and the seasonal SE ignores
  the resulting slight variance heterogeneity.
- The bootstrap resamples the *observed* blocks; with n_blocks = 3 per
  month it cannot resolve within-month structure and reads low by the
  √((n−1)/n) factor noted above.
- Response maps regrid HEALPix → 1° by nearest pixel (nside 64 ≈ 0.9°):
  fine for display, not area-weighted regridding.
- Smoothing treats patch sensitivities as independent; patch overlap is not
  modelled in SE.
- The synthetic self-test geometry is a Fibonacci sphere (≈ equal-area, not
  true HEALPix) — good enough for mean-statistics tests, not for anything
  pixel-order-sensitive; the identity / audit file **structure** is the
  real v2 one (verified against the smoke fixtures), and the geometry /
  mask **readers** are additionally verified against the real nside-64
  files of `tests/fixtures/real_inputs` (test 14b).
- `make_hpx_mask.py` still expects a 0-dim `pixel_order` string (it is not
  part of the G4r4 change set); building a *new* HEALPix mask from the
  real geometry file with the shape-(1,) `['NEST']` entry therefore needs
  the array reshaped first.  The reducer accepts both shapes.
- The main-scale resource figures of R8 #15 are code-level estimates plus
  the smoke-run measurements; a full-scale benchmark has not been run.
