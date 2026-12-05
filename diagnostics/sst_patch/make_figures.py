#!/usr/bin/env python3
"""Figures in the style of Barsugli et al. (2006) from reduce + analysis v2.

fig9_unsmoothed.png : MAIN figure -- unsmoothed sensitivity (10^-9 units)
                       of the STANDARD kind='patch', |amp|=2 pairs only
                       (audit R8 #11), written at each patch centre, in the
                       paper's two-column layout: DJF / JJA / ANN x
                       global-mean T850 / global-mean precipitation (G4r6:
                       2 m temperature and every other --vars entry moves
                       to its own fig9_<var>.png, e.g. fig9_t2m.png).
                       Red = positive, blue = negative; filled where
                       |S| >= 2 SE, open otherwise, grey x where the SE is
                       not estimable (audit R8 #10).  Panel titles are two
                       lines (variable + unit / season + sample size) and
                       the per-patch value labels alternate above / below
                       the marker and are pushed apart until their boxes
                       stop overlapping (G4r6).
fig9_<var>.png      : the same main pairs for each requested variable off
                       the paper's two (G4r6), same layout rules.
fig9_extras.png     : the +/-1 K, two-patch-sum and uniform pairs (paper
                       variables), separate from the main figure (R8 #11).
fig5_smoothed.png   : only panels whose smoothing succeeded and are listed
                       in the analysis batch MANIFEST; a visualisation
                       approximation (dimensionless-lambda thin-plate RBF,
                       month-stratified split-half selection).
resp_<pair>_<season>_<var>_<norm>.png : linear response field of one pair
                       with the definition in the file name and the title
                       (--resp-norm per_K|per_patch; patch default
                       "+2 K patch response = e/2", uniform default per K).
                       Stippled black where the SE is estimable and
                       |wc mean| < 2 SE; grey where the SE is not
                       estimable; the 1 K |dSST| contour is drawn from the
                       hash-verified dSST file (fallback: the patch shape on
                       the real ocean mask), never from an all-ocean mask.

Every caption fact (model from the identity payload, dataset label,
checkpoint, base state, per-panel sample size, exploratory state,
zero-perturbation status) is read from the published batches via
reduce_log.json / analysis_log.json / MANIFEST.json -- nothing is
hard-coded, the run name is never used as a model label (audit R8 #13).
Long titles and footers are wrapped and checked against the rendered
figure bounds (fig.canvas.draw()); the font is shrunk until they fit and
the check result is returned with the figure metadata (audit R8 #13/#14).
G4r6: every figure variable must have a display unit (a missing entry is
an error, never an empty "[]"), and finalize_figure additionally checks
that the rendered text boxes (figure title, panel titles, footer note)
are pairwise NON-overlapping, shrinking fonts / re-wrapping and failing
that recording the overlap in figure_log.json.

G4r4 (real-machine data): a run over a subset of months has seasons with
no data (e.g. only January and July -> no complete season at all).  Such
seasons are skipped, never an error: panel titles, the figure title, the
printed reasons, figure_log.json and the batch MANIFEST all carry the
note "missing month(s), season not computed" (ASCII-only in figure text;
the log note adds the tag 缺月，季节未计算), and a figure with no plottable
panel is skipped with the reason recorded instead of failing the batch.

The whole figure set is written to a staging directory and published with
a batch MANIFEST (upstream = the analysis batch, which must itself sit on
the reduce batch) -- a failed run cannot leave mixed products (R8 #3).

R8c rework:
  #3  a panel whose SEs are ALL not estimable says so in its title, and
      fig5 notes when its bootstrap spread is not estimable;
  #4  the --mask-nc ocean mask is hash-bound to the reduce batch's mask,
      every response-field npz is hash-verified against the batch, and the
      figure log / batch record the concrete reduce batch id;
  #6  smoothed npz addresses are resolved from the analysis batch MANIFEST
      (the producer's file name is unsuffixed; the old consumer built a
      suffixed name in exploratory mode and always missed it);
  #7  sample sizes read 'k blocks/month x m months = N blocks (4
      samples/block)' with the actual per-panel ranges -- n_blocks_total
      already sums the months -- fig5 states its own common sample, and
      per-K response maps carry complete units (K K^-1, mm day^-1 K^-1);
  #9  +/-1 K pair geometry is resolved through patch_id when its
      conditions.csv row is empty, the actual dSST file (path + sha from
      the reduce batch's full condition records) drives the 1 K contour,
      and the shape fallback uses the REAL amplitude.

Usage:
  make_figures.py --reduce-dir D --analysis-dir A --geometry G --out-dir O
      [--mask-nc M.nc] [--response-maps IP13_a2,IP04_a2] [--uniform-maps]
      [--resp-norm per_K|per_patch] [--seasons DJF,JJA,ANN] [--vars t850,tpf]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import textwrap
from datetime import datetime, timezone

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import barsugli_analysis as ba  # noqa: E402
import patchlib as pl  # noqa: E402
import reduce_runs as rr  # noqa: E402

FIG9_NOTE = ("2 SE marks are pointwise hints only, no multiple-comparison "
             "correction; grey x: SE not estimable, cannot judge the 2 SE "
             "relation")
TICK_LON = [60, 120, 180, 240, 300, 360]
TICK_LAB = ["60°E", "120°E", "180°", "120°W", "60°W", "0°"]
# G4r6: the main figure follows the paper's Fig. 9 -- exactly two columns,
# global-mean T850 and global-mean precipitation; every other --vars entry
# is drawn in its own fig9_<var>.png instead (card G4r6 #1).
MAIN_FIG9_VARS = ("t850", "tpf")
VAR_LABEL = {"t850": "850 hPa air temperature", "tpf": "precipitation",
             "t2m": "2 m temperature", "sst": "SST",
             "z500": "500 hPa geopotential", "z200": "200 hPa geopotential",
             "u200": "200 hPa wind", "msl": "mean sea-level pressure",
             "tcwv": "total column water vapour", "sic": "sea-ice fraction",
             "rlut": "TOA outgoing longwave radiation",
             "rsut": "TOA reflected shortwave radiation",
             "rsds": "surface downwelling shortwave radiation",
             "rtnet_rel": "TOA net radiation (relative)"}


class FigureUnitError(Exception):
    """A plotted variable has no display unit (G4r6: never draw "[]")."""


def _math_unit(raw):
    """ASCII reduce unit -> mathtext: "W m-2" -> "W m$^{-2}$"."""
    return re.sub(r"([a-zA-Z]+)-([0-9]+)", r"\1$^{-\2}$", raw)


def var_unit(var):
    """Display unit of one plotted variable, from the analysis unit table;
    a missing entry is an error, never an empty unit (G4r6 #3)."""
    if var not in ba.UNIT_DISPLAY:
        raise FigureUnitError(
            f"no display unit for variable '{var}' (known: "
            f"{', '.join(sorted(ba.UNIT_DISPLAY))}) -- refusing to draw an "
            f"empty unit [] in the figure")
    return _math_unit(ba.UNIT_DISPLAY[var])


def sens_unit(var):
    """Display unit of the 10^-9 sensitivity of one variable."""
    return f"$10^{{-9}}$ {var_unit(var)} (K km$^2$)$^{{-1}}$"


TPF_CONV = 86400.0
CODE_SHA256 = hashlib.sha256(
    open(os.path.abspath(__file__), "rb").read()).hexdigest()


def read_table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    v = row.get(key, "")
    return float("nan") if v in ("", None) else float(v)


def caption_label(cap):
    return (f"{cap['model']}, {cap['modality']} label, checkpoint "
            f"{cap['checkpoint']}; base: {cap['base']}; carrier year "
            f"{cap['year']}")


def zero_status_text(zc):
    status = zc.get("status", "unknown")
    if status == "pass":
        return (f"zero-perturbation check: PASS (max |zero - base| = 0 over "
                f"every sample, variable and pixel of "
                f"{zc.get('n_block_pairs', '?')} complete block pairs)")
    if status == "fail":
        return (f"*** ZERO-PERTURBATION CHECK FAILED: max |zero - base| = "
                f"{zc.get('max_abs_diff')} at {zc.get('where')} ***")
    return (f"zero-perturbation check: NOT CHECKED "
            f"({zc.get('note', 'no zero condition')})")


def exploratory_text(reduce_log):
    if not reduce_log.get("exploratory"):
        return ""
    miss = reduce_log.get("units_missing") or []
    more = f" (+{len(miss) - 5} more)" if len(miss) > 5 else ""
    shown = ", ".join(miss[:5])
    return (f"*** EXPLORATORY (incomplete run, {reduce_log.get('units_found')}"
            f"/{reduce_log.get('units_expected')} units): missing {shown}"
            f"{more}; paired by sample-key intersection only ***")


# --------------------------------------- missing seasons (G4r4, ASCII only)

def season_missing_text(reduce_log, season):
    """Panel-level note for one season without data ('' when complete).
    Figure text stays ASCII: the log note in reduce_runs.py carries the
    card's tag 缺月，季节未计算."""
    missing = (reduce_log.get("seasons_missing_months") or {}).get(season)
    if not missing:
        return ""
    return (f"missing month(s) " + ",".join(str(m) for m in missing)
            + ", season not computed")


def missing_seasons_text(reduce_log, seasons=None):
    """Figure-level note over the requested seasons ('' when all complete)."""
    parts = []
    for season in (seasons if seasons is not None
                   else sorted((reduce_log.get("seasons_missing_months")
                                or {}))):
        txt = season_missing_text(reduce_log, season)
        if txt:
            parts.append(f"{season}: {txt}")
    return "; ".join(parts)


# ------------------------------------------------- title wrapping + bounds

def _wrap(text, width):
    # break_on_hyphens=False: hyphenated payload tokens (the model name
    # "cBottle-3D-synthetic", "zero-perturbation check") must survive the
    # wrap as contiguous substrings -- a hyphen break once split the model
    # name across lines and failed the title checks (G4r6)
    return "\n".join(textwrap.wrap(text, width=width,
                                   break_on_hyphens=False))


def _caption_artists(fig):
    """(name, artist) of every long figure text: suptitle, footer note and
    the non-empty panel titles (G4r6 pairwise overlap check)."""
    arts = []
    if fig._suptitle is not None and fig._suptitle.get_text():
        arts.append(("figure title", fig._suptitle))
    foot = getattr(fig, "_audit_footer", None)
    if foot is not None and foot.get_text():
        arts.append(("footer note", foot))
    for i, ax in enumerate(fig.axes):
        if ax.title.get_text():
            arts.append((f"panel title #{i}", ax.title))
    return arts


def _boxes_overlap(a, b, tol=0.5):
    """True when two window extents share more than `tol` px in x AND y."""
    return (min(a.x1, b.x1) - max(a.x0, b.x0) > tol
            and min(a.y1, b.y1) - max(a.y0, b.y0) > tol)


def _text_overlaps(fig, renderer):
    """Descriptions of every overlapping pair of caption text boxes."""
    arts = _caption_artists(fig)
    boxes = [art.get_window_extent(renderer=renderer) for _n, art in arts]
    bad = []
    for i in range(len(arts)):
        for j in range(i + 1, len(arts)):
            if _boxes_overlap(boxes[i], boxes[j]):
                bad.append(f"{arts[i][0]} x {arts[j][0]}")
    return bad


def finalize_figure(fig, title, footer=None, note_font=8):
    """Set a wrapped suptitle (and footer note), then verify with a real
    render that (a) nothing exceeds the figure bounds and (b) no two
    caption text boxes (figure title, panel titles, footer note) overlap;
    shrink the fonts / re-wrap / add title spacing (a taller canvas and a
    lower tight_layout top) and retry, and record whatever overlap remains
    (audit R8 #13, G4r6 #2).  Returns {'overflow': [...], 'overlap': [...],
    'title': str}."""
    overflows, overlaps = [], []
    panel_sizes = (8.0, 7.5, 7.0, 6.5)
    base_w, base_h = fig.get_size_inches()
    for attempt, (fontsize, width, top) in enumerate(
            ((9, 105, 0.92), (8, 120, 0.90), (7, 135, 0.88), (6, 150, 0.86))):
        st = fig._suptitle
        if st is not None:
            st.set_text(_wrap(title, width))
            st.set_fontsize(fontsize)
        else:
            fig.suptitle(_wrap(title, width), fontsize=fontsize)
        foot = getattr(fig, "_audit_footer", None)
        if footer and foot is not None:
            foot.set_text(_wrap(footer, width + 20))
            foot.set_fontsize(note_font)
        for ax in fig.axes:               # spacing: shrink panel titles too
            if ax.title.get_text():
                ax.title.set_fontsize(panel_sizes[attempt])
        # ... and give the (re-wrapped) title block more room: a taller
        # canvas plus a lower tight_layout top on every retry
        fig.set_size_inches(base_w, base_h + 0.35 * attempt)
        fig.tight_layout(rect=(0, 0.05, 1, top))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_bb = fig.bbox
        overflows = []
        for name, art in (("title", fig._suptitle),
                          ("footer", getattr(fig, "_audit_footer", None))):
            if art is None:
                continue
            bb = art.get_window_extent(renderer=renderer)
            if bb.x0 < fig_bb.x0 - 1 or bb.x1 > fig_bb.x1 + 1 \
                    or bb.y0 < fig_bb.y0 - 1 or bb.y1 > fig_bb.y1 + 1:
                overflows.append(name)
        overlaps = _text_overlaps(fig, renderer)
        if not overflows and not overlaps:
            break
    return {"overflow": overflows, "overlap": overlaps,
            "title": _wrap(title, 105)}


def setup_tropical_axis(ax):
    ax.set_xlim(0.0, 360.0)
    ax.set_ylim(-45.0, 45.0)
    ax.set_xticks(TICK_LON)
    ax.set_xticklabels(TICK_LAB)
    ax.set_yticks([-30, 0, 30])
    ax.set_yticklabels(["30°S", "EQ", "30°N"])


def coast(ax, mask_data):
    if mask_data is None:
        return
    lat1, lon1, mask = mask_data
    ax.contour(lon1, lat1, mask, levels=[0.5], colors="k", linewidths=0.6)


def season_sample_text(rows, season, block_size=None):
    """Describe actual monthly block counts, or fall back to totals only."""
    selected = [r for r in rows if r.get("season") == season
                and r.get("n_blocks_total") not in (None, "")
                and r.get("n_months") not in (None, "")]
    ns = sorted({(int(r["n_blocks_total"]), int(r["n_months"]))
                 for r in selected})
    if not ns:
        return "n = ?"
    per_rows = []
    for r in selected:
        raw = r.get("blocks_per_month")
        try:
            per = [int(v) for v in str(raw).split("|") if str(v) != ""]
            if len(per) != int(r["n_months"]):
                per = []
        except (TypeError, ValueError):
            per = []
        per_rows.append(per)
    months = {m for _n, m in ns}
    totals = sorted({n for n, _m in ns})
    mtxt = str(min(months)) if len(months) == 1 \
        else f"{min(months)}-{max(months)}"
    ttxt = f"{totals[0]}" if len(totals) == 1 \
        else f"{totals[0]}-{totals[-1]}"
    if per_rows and all(per_rows):
        counts = [n for per in per_rows for n in per]
        totals = sorted({sum(per) for per in per_rows})
        ttxt = str(totals[0]) if len(totals) == 1 \
            else f"{totals[0]}-{totals[-1]}"
        btxt = str(min(counts)) if min(counts) == max(counts) \
            else f"{min(counts)}-{max(counts)}"
        op = "x" if min(counts) == max(counts) else "over"
        txt = (f"{btxt} block{'s' if btxt != '1' else ''}/month {op} "
               f"{mtxt} month{'s' if mtxt != '1' else ''} = "
               f"{ttxt} block{'s' if ttxt != '1' else ''}")
    else:
        txt = (f"{mtxt} month{'s' if mtxt != '1' else ''}, "
               f"{ttxt} block{'s' if ttxt != '1' else ''}")
    if block_size:
        txt += f" ({block_size} samples/block)"
    return txt


# ------------------------------------------------------------------- fig 9

LABEL_FONT = 5              # G4r6: small value labels ...
LABEL_DY = 3.0              # ... alternating this many degrees up/down
LABEL_DX = 1.5


def _panel_title(var, line2):
    """Two-line panel title: variable + unit / season + sample size (G4r6
    #1 -- one long line made adjacent columns' titles collide)."""
    return (f"global-mean {VAR_LABEL.get(var, var)} [{sens_unit(var)}]\n"
            f"{line2}")


def _fig9_panel(ax, rows, season, var, mask_data, block_size=None):
    line2 = f"{season}; {season_sample_text(rows, season, block_size)}"
    # R8c #3: when EVERY SE of the panel is not estimable (e.g. one block
    # per month) the panel says so instead of only marking grey x
    if rows and all(r.get("SE_state", ba.SE_STATE_ESTIMABLE)
                    == ba.SE_STATE_NONEST for r in rows):
        line2 += "; uncertainty not estimable"
    ax.set_title(_panel_title(var, line2), fontsize=8)
    coast(ax, mask_data)
    # counts cover every row (as before); pairs without a single patch
    # centre (two-patch sums, the uniform ocean) have no marker and their
    # values go into one corner block instead of a NaN-position label
    n_est = n_open = n_x = 0
    for r in rows:
        S, SE = num(r, "S_1e9"), num(r, "SE_1e9")
        if r.get("SE_state", ba.SE_STATE_ESTIMABLE) == ba.SE_STATE_NONEST:
            n_x += 1
        else:
            n_est += 1
            n_open += 0 if (math.isfinite(SE)
                            and abs(S) >= 2.0 * SE) else 1
    labels = []
    nocentre = []
    placed = [r for r in rows if math.isfinite(num(r, "lon_c"))
              and math.isfinite(num(r, "lat_c"))]
    # value labels alternate above / below the marker in patch-position
    # (lon, lat) order, so neighbouring patches in a dense region (the
    # Atlantic, card G4r6 #3/4) do not both label into the same gap
    order = sorted(placed, key=lambda r: (num(r, "lon_c"), num(r, "lat_c")))
    for k, r in enumerate(order):
        S, SE = num(r, "S_1e9"), num(r, "SE_1e9")
        lon_c, lat_c = num(r, "lon_c"), num(r, "lat_c")
        if r.get("SE_state", ba.SE_STATE_ESTIMABLE) == ba.SE_STATE_NONEST:
            ax.plot(lon_c, lat_c, "x", ms=5, mew=1.2, color="0.45")
        else:
            sig = math.isfinite(SE) and abs(S) >= 2.0 * SE
            ax.plot(lon_c, lat_c, "o", ms=4,
                    mfc=("k" if sig else "none"), mec="k", mew=0.8)
        up = (k % 2 == 0)
        right_side = lon_c < 345.0
        dx = LABEL_DX if right_side else -LABEL_DX
        dy = LABEL_DY if up else -LABEL_DY
        labels.append({
            "text": ax.text(lon_c + dx, lat_c + dy, f"{S:.1f}",
                            fontsize=LABEL_FONT,
                            color=("red" if S >= 0 else "blue"),
                            ha="left" if right_side else "right",
                            va="bottom" if up else "top"),
            "lon": lon_c, "lat": lat_c, "dx": dx, "dy": dy, "fixed": False})
    for r in rows:
        if not (math.isfinite(num(r, "lon_c"))
                and math.isfinite(num(r, "lat_c"))):
            nocentre.append((r["pair_id"], num(r, "S_1e9")))
    if nocentre:
        block = ax.text(
            0.015, 0.03, "no single patch centre:\n" + "\n".join(
                f"{pid}: {S:.1f}" for pid, S in nocentre),
            transform=ax.transAxes, fontsize=LABEL_FONT, ha="left",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      pad=1.0))
        labels.append({"text": block, "fixed": True})
    setup_tropical_axis(ax)
    return {"filled": n_est - n_open, "open": n_open, "se_nonestimable": n_x,
            "labels": labels,
            "no_centre_pairs": [pid for pid, _S in nocentre],
            "sample_text": line2.split("; ", 1)[1]}


def _spread_value_labels(fig, panels, rounds=5, factor=1.7):
    """Push overlapping per-panel value-label boxes apart (G4r6 #4): every
    colliding movable label moves farther from its marker (keeping its
    up/down side) for up to `rounds` renders; fixed blocks (the no-centre
    corner lists) only push the movable labels away.  Returns the final
    per-panel count of overlapping label pairs -- whatever the spreading
    could not fix lands in figure_log.json and fails the figure tests."""
    for _ in range(rounds):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        moved = False
        for items in panels.values():
            boxes = [it["text"].get_window_extent(renderer=renderer)
                     for it in items]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    if not _boxes_overlap(boxes[i], boxes[j]):
                        continue
                    movable = [k for k in (i, j) if not items[k]["fixed"]]
                    if not movable:
                        continue
                    moved = True
                    for k in movable:
                        items[k]["dy"] *= factor
                        items[k]["text"].set_position(
                            (items[k]["lon"] + items[k]["dx"],
                             items[k]["lat"] + items[k]["dy"]))
        if not moved:
            break
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    per_panel = {}
    for key, items in panels.items():
        boxes = [it["text"].get_window_extent(renderer=renderer)
                 for it in items]
        per_panel[key] = sum(
            1 for i in range(len(items)) for j in range(i + 1, len(items))
            if _boxes_overlap(boxes[i], boxes[j]))
    return per_panel


def build_fig9(analysis_dir, mask_data, out_dir, cap, seasons, vars_, pairs,
               reduce_rows, zero_txt, expl_txt, fname, fig_title_kind,
               reduce_log=None, skip_log=None):
    """One unsmoothed-sensitivity figure for the given pair list; returns
    (meta, saved_path) or (None, None) when there is nothing to plot (the
    reason then goes to stdout and `skip_log`; a season without data gets
    the missing-months note in its panel title, G4r4)."""
    sens_rows = [r for r in reduce_rows if r["var"] in vars_
                 and r["region"] == "glob" and r["pair_id"] in set(pairs)]
    miss_txt = missing_seasons_text(reduce_log or {}, seasons)
    if not sens_rows:
        reason = ("no sensitivity rows for the given pairs"
                  + (f" ({miss_txt})" if miss_txt else ""))
        print(f"{fname} skipped: {reason}")
        if skip_log is not None:
            skip_log.append(f"{fname}: {reason}")
        return None, None
    nrow = len(seasons)
    fig, axes = plt.subplots(nrow, len(vars_), figsize=(11.5, 3.4 * nrow),
                             squeeze=False)
    got_any = False
    counts = {}
    label_items = {}
    missing_panels = {}
    sample_texts = {}
    no_centre_pairs = set()
    for isea, season in enumerate(seasons):
        for ivar, var in enumerate(vars_):
            ax = axes[isea, ivar]
            rows = [r for r in sens_rows
                    if r["season"] == season and r["var"] == var]
            if not rows:
                note = season_missing_text(reduce_log or {}, season) \
                    or "no data"
                ax.set_title(f"{season} {var}: {note}", fontsize=8)
                if note != "no data":
                    missing_panels[f"{season}/{var}"] = note
                continue
            got_any = True
            panel = _fig9_panel(ax, rows, season, var, mask_data,
                                block_size=(reduce_log or {}).get("block_size"))
            counts[(season, var)] = {
                k: v for k, v in panel.items()
                if k not in ("labels", "sample_text", "no_centre_pairs")}
            label_items[f"{season}/{var}"] = panel["labels"]
            sample_texts[f"{season}/{var}"] = panel["sample_text"]
            for pid in panel["no_centre_pairs"]:       # R8c #9 diagnostics
                no_centre_pairs.add(pid)
            if isea == nrow - 1:
                ax.set_xlabel("longitude")
            if ivar == 0:
                ax.set_ylabel("latitude")
    if not got_any:
        plt.close(fig)
        reason = ("no sensitivity rows"
                  + (f" ({miss_txt})" if miss_txt else ""))
        print(f"{fname} skipped: {reason}")
        if skip_log is not None:
            skip_log.append(f"{fname}: {reason}")
        return None, None
    title = (f"{fig_title_kind} — {caption_label(cap)}; sample size and "
             f"units in each panel title; filled: |S| >= 2 SE, open: "
             f"|S| < 2 SE — {FIG9_NOTE}")
    if miss_txt:
        title += f"; {miss_txt}"
    if zero_txt:
        title += f"; {zero_txt}"
    if expl_txt:
        title += f"; {expl_txt}"
    fig._audit_footer = fig.text(0.5, 0.005, "", ha="center", va="bottom",
                                 fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    meta = finalize_figure(fig, title,
                           footer=f"model: {cap['model']} ({cap['modality']} "
                                  f"label, checkpoint {cap['checkpoint']}); "
                                  f"units per panel title")
    overlap_labels = _spread_value_labels(fig, label_items)
    n_lab_pairs = sum(overlap_labels.values())
    out = os.path.join(out_dir, fname)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")
    return {"file": fname, "n_panels": len(counts), "vars": list(vars_),
            "panel_units": {v: sens_unit(v) for v in vars_},
            "marker_counts": {f"{s}/{v}": c for (s, v), c in counts.items()},
            "sample_text": sample_texts,          # R8c #7 (per panel)
            "no_centre_pairs": sorted(no_centre_pairs),   # R8c #9
            "overflow": meta["overflow"],
            "overlap": meta["overlap"],
            "label_overlaps": {"n_pairs": n_lab_pairs,
                               "n_labels": sum(len(v) for v
                                               in label_items.values()),
                               "per_panel": overlap_labels},
            "title": meta["title"],
            "pair_ids": sorted({r["pair_id"] for r in sens_rows}),
            **({"missing_season_panels": missing_panels}
               if missing_panels else {}), **(
               {"missing_seasons_note": miss_txt} if miss_txt else {})}, out


# ------------------------------------------------------------------- fig 5

def smoothed_npz_rels(analysis):
    """(season, var) -> relname of every smoothed npz LISTED in the analysis
    batch MANIFEST (R8c #6: the consumer never builds the file name itself
    -- the producer writes one unsuffixed name, and the old consumer looked
    for a suffixed variant in exploratory mode and always missed it)."""
    pat = re.compile(r"^smoothed/([A-Za-z0-9]+)_([A-Z]{3})_glob(?:_.*)?\.npz$")
    out = {}
    for rel in analysis["manifest"].get("files", {}):
        m = pat.match(rel)
        if m:
            out[(m.group(2), m.group(1))] = rel
    return out


def _smooth_sample_text(fit):
    """The smoothing panel's OWN common sample, from the fit file (R8c #7 --
    not the first season's pair-level sample size)."""
    try:
        months = [int(m) for m in fit["months"].tolist()]
        per = [int(n) for n in fit["common_blocks_per_month"].tolist()]
    except (KeyError, IndexError):
        return None
    if not months or len(per) != len(months):
        return None
    total = sum(per)
    if min(per) == max(per):
        # Keep the established wording for balanced panels.
        return (f"{per[0]} block{'s' if per[0] != 1 else ''}/month x "
                f"{len(months)} month{'s' if len(months) != 1 else ''} "
                f"common = {total} block{'s' if total != 1 else ''}, "
                f"{len(months)}x{per[0]} common samples")
    return (f"{min(per)}-{max(per)} blocks/month over {len(months)} months "
            f"common = {total} blocks (4 samples/block)")


def _smooth_panel_text(fit, season):
    """Second title line and logged sample text for one smoothed panel."""
    line2 = f"{season}; n = {int(fit['n'])} patches"
    sample = _smooth_sample_text(fit)
    if sample:
        line2 += f"; sample {sample}"
    files = fit.files if hasattr(fit, "files") else fit
    boot_state = str(fit["boot_state"]) if "boot_state" in files else ""
    if boot_state == ba.SE_STATE_NONEST:
        line2 += "; uncertainty not estimable"
        sample = (sample or "") + " (uncertainty not estimable)"
    return line2, sample


def build_fig5(analysis, mask_data, out_dir, cap, seasons, vars_, zero_txt,
               expl_txt, season_rows, reduce_log=None, skip_log=None):
    fits = {}
    sample_texts = {}
    miss_txt = missing_seasons_text(reduce_log or {}, seasons)
    # R8c #6: addresses come from the batch manifest, not from a name we
    # assembled (which carried the wrong suffix in exploratory mode)
    available = smoothed_npz_rels(analysis)
    for season in seasons:
        for var in vars_:
            rel = available.get((season, var))
            if rel is not None \
                    and os.path.exists(os.path.join(analysis["dir"], rel)):
                ba.verify_batch_files(analysis["dir"], analysis["manifest"],
                                      [rel], analysis["dir"])
                fits[(season, var)] = np.load(os.path.join(analysis["dir"],
                                                           rel))
            else:
                note = (f"; {season_missing_text(reduce_log or {}, season)}"
                        if season_missing_text(reduce_log or {}, season)
                        else "")
                print(f"fig5 panel {var} {season} skipped: no smoothed file "
                      f"for it in the analysis batch (smoothing skipped, "
                      f"failed or stale{note})")
    if not fits:
        reason = ("no smoothed fields (unsmoothed values are the primary "
                  "product"
                  + (f"; {miss_txt}" if miss_txt else "") + ")")
        print(f"fig5 skipped entirely: {reason}")
        if skip_log is not None:
            skip_log.append(f"fig5_smoothed{analysis['suffix']}.png: {reason}")
        return None, None
    fig, axes = plt.subplots(len(seasons), len(vars_),
                             figsize=(11.5, 3.4 * len(seasons)), squeeze=False)
    vmax_by_var = {}
    for (season, var), fit in fits.items():
        v = float(np.nanmax(np.abs(fit["S_1e9"])))
        vmax_by_var[var] = max(vmax_by_var.get(var, 0.0), v)
    cf = None
    for isea, season in enumerate(seasons):
        for ivar, var in enumerate(vars_):
            ax = axes[isea, ivar]
            if (season, var) not in fits:
                ax.set_title(f"{season} {var}: smoothing skipped", fontsize=8)
                continue
            fit = fits[(season, var)]
            vmax = math.ceil(max(vmax_by_var[var], 1e-12) * 10) / 10
            levels = np.linspace(-vmax, vmax, 21)
            cf = ax.contourf(fit["lon"], fit["lat"], fit["S_1e9"],
                             levels=levels, cmap="RdBu_r", extend="both")
            coast(ax, mask_data)
            ax.plot(fit["lon_c"], fit["lat_c"], "o", ms=4, mfc="k", mec="w",
                    mew=0.5)
            setup_tropical_axis(ax)
            # R8c #7: the panel states the smoothing's own common sample;
            # R8c #3/#5: the bootstrap spread of this panel is not estimable
            line2, sst = _smooth_panel_text(fit, season)
            if sst:
                sample_texts[f"{season}/{var}"] = sst
            ax.set_title(_panel_title(var, line2), fontsize=8)
            if isea == len(seasons) - 1:
                ax.set_xlabel("longitude")
            if ivar == 0:
                ax.set_ylabel("latitude")
            fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.02).set_label(
                f"sensitivity, {sens_unit(var)}", fontsize=8)
    note = str(next(iter(fits.values()))["note"]) \
        if "note" in next(iter(fits.values())).files else ""
    title = (f"Smoothed sensitivity — {caption_label(cap)}; "
             f"common sample per panel title; "
             f"{note}; shown only within {ba.MAX_DIST_DEG:.0f}° of a patch "
             f"centre (display range limit); unsmoothed values are the "
             f"primary product")
    if miss_txt:
        title += f"; {miss_txt}"
    if zero_txt:
        title += f"; {zero_txt}"
    if expl_txt:
        title += f"; {expl_txt}"
    fig._audit_footer = fig.text(0.5, 0.005, "", ha="center", va="bottom",
                                 fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    meta = finalize_figure(fig, title)
    fname = f"fig5_smoothed{analysis['suffix']}.png"
    out = os.path.join(out_dir, fname)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")
    return {"file": fname, "n_panels": len(fits),
            "vars": [v for v in vars_ if any(k[1] == v for k in fits)],
            "panel_units": {v: sens_unit(v) for v in vars_},
            "sample_text": sample_texts,           # R8c #7 (common samples)
            "overflow": meta["overflow"], "overlap": meta["overlap"],
            "label_overlaps": {"n_pairs": 0, "n_labels": 0, "per_panel": {}},
            "title": meta["title"],
            **({"missing_seasons_note": miss_txt} if miss_txt else {})}, out


# ------------------------------------------------------------ response maps

def nearest_grid(hpx_lat, hpx_lon, glat, glon):
    """Indices of the nearest HEALPix pixel for every 1-deg grid point."""
    def xyz(la_deg, lo_deg):
        la, lo = np.deg2rad(la_deg), np.deg2rad(lo_deg)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                         np.sin(la)], axis=-1)
    LA, LO = np.meshgrid(glat, glon, indexing="ij")
    tree = cKDTree(xyz(hpx_lat, hpx_lon))
    _d, idx = tree.query(xyz(LA.ravel(), LO.ravel()))
    return idx.reshape(LA.shape)


def patch_shapes(conds_by_pair, pid, lat1, lon1, mask_data, amp):
    """1-deg |dSST| shapes of the pair's member patch(es) on the REAL ocean
    mask (never all-ocean, audit R8 #8) -- fallback when the dSST file is
    not readable.  R8c #9: `amp` is the pair's REAL warm amplitude (the
    fallback used to hardcode 2 K, drawing a wrong 1 K footprint for the
    +/-1 K conditions)."""
    if mask_data is None:
        return []
    _mlat, _mlon, mask = mask_data
    shapes = []
    for geom in conds_by_pair[pid]["geometry"]:
        la, lo, dlat, dlon = geom[:4]
        geom_amp = geom[4] if len(geom) > 4 and math.isfinite(geom[4]) \
            else amp
        member = pid if len(conds_by_pair[pid]["geometry"]) == 1 else \
            f"{pid[:32]}{len(shapes)}"
        shapes.append(pl.patch_field(
            pl.Patch(member, la, lo, dlat, dlon, geom_amp), lat1, lon1, mask))
    return shapes


def actual_dsst_field(row, lat1, lon1, dsst_files=None):
    """The pair's warm-arm dSST file, hash-verified, or None (audit R8 #8).

    R8c #9: conditions.csv has no dsst_file column; the path and sha come
    from the reduce batch's full condition records (`dsst_files`,
    cid -> (path, sha)), falling back to a row column if one exists."""
    cand = []
    if dsst_files and row.get("cond_id") in dsst_files:
        cand.append(dsst_files[row["cond_id"]])
    if row.get("dsst_file"):
        cand.append((row["dsst_file"], row.get("dsst_sha256") or ""))
    for path, sha in cand:
        if not path or not os.path.exists(path):
            continue
        if sha and rr.sha256_file(path) != sha:
            print(f"response map: dSST file {path} fails its frozen sha256 "
                  f"-- contour falls back to the shape on the ocean mask")
            continue
        field, flat, flon = pl.read_patch_nc(path)
        if not (np.array_equal(flat, lat1) and np.array_equal(flon, lon1)):
            continue
        return field
    return None


def _finite_geom(c, conds, std_by_patch):
    """(lat, lon, dlat, dlon, amp) of one conditions.csv row, resolving a
    patch_amp row with EMPTY geometry through the standard kind='patch' row
    of the same patch_id (R8c #9)."""
    la, lo = num(c, "lat_c"), num(c, "lon_c")
    dlat, dlon = num(c, "dlat_full"), num(c, "dlon_full")
    if not all(math.isfinite(v) for v in (la, lo, dlat, dlon)) \
            and c["kind"] == "patch_amp" and c.get("patch_id") in std_by_patch:
        src = std_by_patch[c["patch_id"]]
        la, lo = num(src, "lat_c"), num(src, "lon_c")
        dlat, dlon = num(src, "dlat_full"), num(src, "dlon_full")
    return (la, lo, dlat, dlon, abs(num(c, "amp")))


def load_pair_geometry(reduce_dir, suffix):
    path = os.path.join(reduce_dir, f"conditions{suffix}.csv")
    conds = read_table(path)
    std_by_patch = {c["patch_id"]: c for c in conds
                    if c["kind"] == "patch" and c.get("patch_id")
                    and math.isfinite(num(c, "lat_c"))}
    by_pid = {}
    for c in conds:
        pid = c.get("pair_id") or ""
        if not pid or c["cond_id"] == "base":
            continue
        d = by_pid.setdefault(pid, {"kind": c["kind"], "geometry": [],
                                    "amp_w": float("nan"), "warm_row": None})
        if num(c, "amp") > 0:
            d["amp_w"] = num(c, "amp")
            d["warm_row"] = c
        if c["kind"] == "patch_sum":
            for m in (x for x in (c.get("members") or "").split("|") if x):
                src = next((x for x in conds if x.get("patch_id") == m
                            and x["kind"] == "patch"), None)
                if src is not None:
                    d["geometry"].append(_finite_geom(src, conds,
                                                      std_by_patch))
        elif c["kind"] in ("patch", "patch_amp"):
            d["geometry"].append(_finite_geom(c, conds, std_by_patch))
    return by_pid


def build_response_maps(reduce_info, analysis, geometry, mask_data, out_dir,
                        pids, seasons, vars_, cap, zero_txt, expl_txt,
                        norm=None, sample_rows=None, reduce_log=None,
                        dsst_files=None):
    """(meta_list, saved_paths) of the linear-response maps of `pids`.
    norm: None = per patch-kind default, 'per_K' or 'per_patch' (R8 #13).
    A season without data (missing months, G4r4) is skipped with the note
    in the printed reason, never an error.  R8c #4: every fields npz read is
    hash-verified against the reduce batch; R8c #9: `dsst_files` (cid ->
    (path, sha) from the reduce batch's full condition records) supplies the
    actual perturbation files and the fallback amplitude is real."""
    geom = np.load(geometry)
    hlat, hlon = geom["lat"].astype("float64"), geom["lon"].astype("float64")
    lat1, lon1 = pl.canonical_grid()
    idx = nearest_grid(hlat, hlon, lat1, lon1)
    conds_by_pair = load_pair_geometry(reduce_info["dir"], reduce_info["suffix"])
    suffix = reduce_info["suffix"]
    metas, saved = [], []
    for pid in pids:
        meta = conds_by_pair.get(pid)
        fields_rel = f"fields_wc/{pid}{suffix}.npz"
        fields_path = os.path.join(reduce_info["dir"], fields_rel)
        if meta is None or fields_rel not in reduce_info["manifest"].get(
                "files", {}) or not os.path.exists(fields_path):
            print(f"response map skipped: pair {pid} missing "
                  f"(meta={meta is not None}, in batch="
                  f"{fields_rel in reduce_info['manifest'].get('files', {})})")
            continue
        ba.verify_batch_files(reduce_info["dir"], reduce_info["manifest"],
                              [fields_rel], reduce_info["dir"])   # R8c #4
        with np.load(fields_path) as z:
            seasons_arr = [str(s) for s in z["seasons"].tolist()]
            variables = [str(v) for v in z["variables"].tolist()]
        amp = meta["amp_w"] if math.isfinite(meta.get("amp_w", float("nan"))) \
            else 2.0
        use_norm = norm or ("per_K" if meta["kind"] == "uniform" else "per_patch")
        divisor = 2.0 * abs(amp) if use_norm == "per_K" else 2.0
        if use_norm == "per_K":
            scale_txt = f"per K = (warm − cold)/{2.0 * abs(amp):g}"
        else:
            scale_txt = (f"+{abs(amp):g} K patch linear response = "
                         f"(warm − cold)/2")
        for season in seasons:
            if season not in seasons_arr:
                print(f"response map skipped: {pid} {season} not in fields file")
                continue
            miss_txt = missing_seasons_text(reduce_log or {}, [season])
            si = seasons_arr.index(season)
            with np.load(fields_path) as z:
                for var in vars_:
                    if var not in variables:
                        print(f"response map skipped: variable {var} not in run")
                        continue
                    iv = variables.index(var)
                    mean = z["mean"][si, iv].astype("float64")
                    se = z["se"][si, iv].astype("float64")
                    conv = TPF_CONV if var == "tpf" else 1.0
                    resp = mean * conv / divisor
                    if not np.isfinite(resp).any():
                        reason = (miss_txt or "season incomplete")
                        print(f"response map skipped: {pid} {season} {var} "
                              f"all-NaN ({reason})")
                        continue
                    se_est = np.isfinite(se)
                    sig = se_est & (np.abs(mean * conv) >= 2.0 * np.abs(se * conv))
                    gresp = resp[idx]
                    vmax = np.nanpercentile(np.abs(gresp), 98)
                    if not math.isfinite(vmax) or vmax == 0:
                        vmax = 1.0
                    fig, ax = plt.subplots(figsize=(10.5, 5.6))
                    levs = np.linspace(-vmax, vmax, 19)
                    cf = ax.contourf(lon1, lat1, gresp, levels=levs,
                                     cmap="RdBu_r", extend="both")
                    yy, xx = np.where(se_est[idx] & ~sig[idx])
                    ax.plot(lon1[xx], lat1[yy], ".", ms=1.2, color="k",
                            alpha=0.35, rasterized=True)
                    yy, xx = np.where(~se_est[idx])
                    ax.plot(lon1[xx], lat1[yy], ".", ms=1.2, color="0.55",
                            alpha=0.5, rasterized=True,
                            label="SE not estimable")
                    contour_src = "dSST file (hash-verified)"
                    shapes = []
                    if meta["kind"] != "uniform":
                        field = actual_dsst_field(meta["warm_row"], lat1, lon1,
                                                  dsst_files) \
                            if meta["warm_row"] else None
                        if field is not None:
                            shapes = [field]
                        else:
                            shapes = patch_shapes(conds_by_pair, pid, lat1,
                                                  lon1, mask_data,
                                                  amp=abs(amp))
                            contour_src = "patch shape on ocean mask"
                    for shape in shapes:
                        ax.contour(lon1, lat1, np.abs(shape), levels=[1.0],
                                   colors="green", linewidths=1.2,
                                   linestyles="--")
                    coast(ax, mask_data)
                    ax.set_xlim(0.0, 360.0)
                    ax.set_xticks(TICK_LON)
                    ax.set_xticklabels(TICK_LAB)
                    ax.set_ylabel("latitude")
                    # R8c #7: the per-K colour unit is complete (K K^-1,
                    # mm day^-1 K^-1), not the bare variable unit
                    unit = f"{var_unit(var)} K$^{{-1}}$" \
                        if use_norm == "per_K" else var_unit(var)
                    fig.colorbar(cf, ax=ax, pad=0.01, shrink=0.85).set_label(
                        f"{VAR_LABEL.get(var, var)} response "
                        f"[{unit}] ({scale_txt})")
                    n_txt = "?"
                    if sample_rows is not None:
                        row = next((r for r in sample_rows
                                    if r["pair_id"] == pid
                                    and r["season"] == season
                                    and r["var"] == var
                                    and r["region"] == "glob"), None)
                        if row is not None:
                            n_txt = season_sample_text(
                                [row], season,
                                (reduce_log or {}).get("block_size"))
                    kind = meta["kind"]
                    title = (f"{pid} ({kind}) {season} "
                             f"{VAR_LABEL.get(var, var)}: linear response, "
                             f"{scale_txt}; n = {n_txt} — {caption_label(cap)}")
                    if miss_txt:
                        title += f"; {miss_txt}"
                    if not se_est.any():
                        title += "; SE not estimable for every pixel"
                    if zero_txt:
                        title += f"; {zero_txt}"
                    if expl_txt:
                        title += f"; {expl_txt}"
                    fig._audit_footer = fig.text(
                        0.5, 0.005, "", ha="center", va="bottom", fontsize=8)
                    fig.tight_layout(rect=(0, 0.05, 1, 1))
                    meta_t = finalize_figure(
                        fig, title,
                        footer="stippled black: SE estimable and |warm−cold "
                               "mean| < 2·SE (pointwise hint, no multiple-"
                               "comparison correction); grey: SE not "
                               "estimable, significance cannot be judged; "
                               "dashed green: |ΔSST| = 1 K contour "
                               f"({contour_src}); HEALPix → 1° nearest pixel")
                    norm_tag = "perK" if use_norm == "per_K" else "perpatch"
                    out = os.path.join(
                        out_dir, f"resp_{pid}_{season}_{var}_{norm_tag}.png")
                    fig.savefig(out, dpi=200)
                    plt.close(fig)
                    print(f"wrote {out}")
                    metas.append({"file": os.path.basename(out), "pair_id": pid,
                                  "season": season, "var": var, "norm": use_norm,
                                  "unit": unit,
                                  "contour_source": contour_src,
                                  "n": n_txt, "overflow": meta_t["overflow"],
                                  "overlap": meta_t["overlap"],
                                  "label_overlaps": {"n_pairs": 0,
                                                     "n_labels": 0,
                                                     "per_panel": {}},
                                  "title": meta_t["title"],
                                  **({"missing_seasons_note": miss_txt}
                                     if miss_txt else {})})
                    saved.append(out)
    return metas, saved


# ------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reduce-dir", required=True)
    ap.add_argument("--analysis-dir", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mask-nc", default=None,
                    help="1-deg ocean mask NetCDF (coastlines, patch shapes)")
    ap.add_argument("--response-maps", default=None,
                    help="comma-separated pair ids, e.g. IP13_a2,IP04_a2")
    ap.add_argument("--uniform-maps", action="store_true",
                    help="response maps of the uniform pair (t2m, tpf, per K)")
    ap.add_argument("--resp-norm", default=None, choices=("per_K", "per_patch"),
                    help="response-map normalisation (default: uniform per K, "
                         "patch kinds '+N K patch response = e/2')")
    ap.add_argument("--seasons", default="DJF,JJA,ANN")
    ap.add_argument("--vars", default="t850,tpf",
                    help="variables to draw; the main figure keeps only the "
                         "paper's two (t850, tpf), every other variable is "
                         "written to its own fig9_<var>.png (G4r6)")
    args = ap.parse_args(argv)
    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
    vars_ = [v.strip() for v in args.vars.split(",") if v.strip()]

    # ---- batch chain: figures <- analysis <- reduce (audit R8 #3)
    reduce_man = ba.load_batch_manifest(args.reduce_dir, "reduce")
    analysis_man = ba.load_batch_manifest(args.analysis_dir, "analysis")
    if analysis_man.get("upstream", {}).get("batch_id") != \
            reduce_man.get("batch_id"):
        raise SystemExit(
            f"analysis batch {analysis_man.get('batch_id')} does not sit on "
            f"this reduce batch {reduce_man.get('batch_id')} -- the figure "
            "inputs are from different batches")
    log_name = ("analysis_log_EXPLORATORY.json"
                if analysis_man.get("exploratory") else "analysis_log.json")
    sfx = "_EXPLORATORY" if analysis_man.get("exploratory") else ""
    ba.verify_batch_files(args.analysis_dir, analysis_man,
                          [log_name, f"sensitivity_barsugli{sfx}.csv",
                           f"main_pair_ids{sfx}.csv"],
                          args.analysis_dir)
    with open(os.path.join(args.analysis_dir, log_name)) as f:
        ana_log = json.load(f)
    suffix = "_EXPLORATORY" if ana_log.get("exploratory") else ""
    reduce_info = {"dir": args.reduce_dir, "manifest": reduce_man,
                   "suffix": suffix}
    analysis = {"dir": args.analysis_dir, "manifest": analysis_man,
                "suffix": suffix}
    wc_season_rel = f"wc_seasonal{suffix}.csv"
    ba.verify_batch_files(args.reduce_dir, reduce_man,
                          [wc_season_rel, f"conditions{suffix}.csv"],
                          args.reduce_dir)
    wc_season_rows = read_table(os.path.join(args.reduce_dir, wc_season_rel))
    sens_rows = read_table(os.path.join(
        args.analysis_dir, f"sensitivity_barsugli{suffix}.csv"))
    main_pairs = [r["pair_id"] for r in read_table(os.path.join(
        args.analysis_dir, f"main_pair_ids{suffix}.csv"))]

    reduce_log_name = f"reduce_log{suffix}.json"
    ba.verify_batch_files(args.reduce_dir, reduce_man, [reduce_log_name],
                          args.reduce_dir)
    with open(os.path.join(args.reduce_dir, reduce_log_name)) as f:
        reduce_log = json.load(f)
    geom_sha = rr.sha256_file(args.geometry)
    if geom_sha != reduce_log.get("geometry_sha256"):
        raise SystemExit(f"geometry {args.geometry} sha256 {geom_sha} != the "
                         f"geometry the reduce batch used "
                         f"({reduce_log.get('geometry_sha256')})")

    cap = ba.caption_info(reduce_log)
    zero_txt = zero_status_text(ana_log.get("zero_check", {}))
    expl_txt = exploratory_text(reduce_log)

    mask_data = None
    if args.mask_nc:
        # R8c #4: the coastline / patch-shape mask is bound to the mask the
        # reduce batch used (its sha256), not just "some valid mask file"
        mask_sha = rr.sha256_file(args.mask_nc)
        want_mask = (reduce_man.get("input_digest", {})
                     .get("ocean_mask_nc", {}) or {}).get("sha256") \
            or reduce_log.get("ocean_mask_1deg_sha256")
        if want_mask and mask_sha != want_mask:
            raise SystemExit(
                f"ocean mask {args.mask_nc} sha256 {mask_sha} is not the "
                f"mask of this reduce batch ({want_mask}) -- the figure "
                "inputs must come from the batch they are attributed to")
        lat1, lon1, mask = pl.read_mask(args.mask_nc, "ocean_mask")
        mask_data = (lat1, lon1, mask)

    # R8c #9: the actual dSST files (path + sha) come from the reduce
    # batch's complete condition records; conditions.csv has no dsst_file
    dsst_files = {}
    for cid, rec in (reduce_man.get("conditions_full") or {}).items():
        path, sha = rec.get("dsst_file"), rec.get("dsst_sha256")
        if path:
            dsst_files[cid] = (path, sha)

    staging = args.out_dir + ".staging_" + ba.utc_compact()
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    planned = []
    try:
        out_dir = staging
        metas = []
        skipped = []
        miss_seasons = reduce_log.get("seasons_missing_months") or {}
        # G4r6 #1: the main figure carries exactly the paper's two columns
        # (global-mean T850, global-mean precipitation); every other
        # requested variable moves to its own fig9_<var>.png (fig9_t2m.png)
        main_vars = [v for v in MAIN_FIG9_VARS if v in set(vars_)]
        extra_vars = [v for v in vars_ if v not in MAIN_FIG9_VARS]
        fig9_name = f"fig9_unsmoothed{suffix}.png" if suffix \
            else "fig9_unsmoothed.png"
        if not main_vars:
            reason = (f"none of the paper variables "
                      f"{', '.join(MAIN_FIG9_VARS)} requested "
                      f"(--vars {','.join(vars_)})")
            print(f"{fig9_name} skipped: {reason}")
            skipped.append(f"{fig9_name}: {reason}")
        else:
            m, _ = build_fig9(args.analysis_dir, mask_data, out_dir, cap,
                              seasons, main_vars, main_pairs, sens_rows,
                              zero_txt, expl_txt, fig9_name,
                              "Unsmoothed sensitivity (10^-9 units) at patch "
                              "centres, standard +/-2 K patches only, paper "
                              "two-column layout (T850, precipitation)",
                              reduce_log=reduce_log, skip_log=skipped)
            if m:
                metas.append(m)
                planned.append(m["file"])
        for var in extra_vars:
            m, _ = build_fig9(args.analysis_dir, mask_data, out_dir, cap,
                              seasons, [var], main_pairs, sens_rows,
                              zero_txt, expl_txt,
                              f"fig9_{var}{suffix}.png",
                              f"Unsmoothed sensitivity (10^-9 units) of "
                              f"{VAR_LABEL.get(var, var)}, standard +/-2 K "
                              f"patches only -- moved off the two-column "
                              f"main figure (G4r6)",
                              reduce_log=reduce_log, skip_log=skipped)
            if m:
                metas.append(m)
                planned.append(m["file"])
        extra_pairs = sorted({r["pair_id"] for r in sens_rows
                              if r["pair_id"] not in set(main_pairs)})
        if extra_pairs and not main_vars:
            reason = (f"non-standard pairs are drawn for the paper "
                      f"variables only, none requested "
                      f"(--vars {','.join(vars_)})")
            print(f"fig9_extras{suffix}.png skipped: {reason}")
            skipped.append(f"fig9_extras{suffix}.png: {reason}")
        elif extra_pairs:
            m, _ = build_fig9(args.analysis_dir, mask_data, out_dir, cap,
                              seasons, main_vars, extra_pairs, sens_rows,
                              zero_txt, expl_txt,
                              f"fig9_extras{suffix}.png" if suffix
                              else "fig9_extras.png",
                              "Unsmoothed sensitivity (10^-9 units), "
                              "non-standard pairs (+/-1 K, two-patch sum, "
                              "uniform) -- separate from the main figure",
                              reduce_log=reduce_log, skip_log=skipped)
            if m:
                metas.append(m)
                planned.append(m["file"])
            dropped = sorted({f"{pid}/{r['var']}" for pid in extra_pairs
                              for r in sens_rows
                              if r["pair_id"] == pid
                              and r["var"] in set(extra_vars)
                              and r["region"] == "glob"})
            if dropped and m:
                note = (f"fig9_extras{suffix}.png: non-standard pairs are "
                        f"drawn for the paper variables only; panels not "
                        f"plotted: {', '.join(dropped)}")
                print(note)
                skipped.append(note)
        m, _ = build_fig5(analysis, mask_data, out_dir, cap, seasons, vars_,
                          zero_txt, expl_txt, wc_season_rows,
                          reduce_log=reduce_log, skip_log=skipped)
        if m:
            metas.append(m)
            planned.append(m["file"])
        if args.response_maps:
            mm, _ = build_response_maps(
                reduce_info, analysis, args.geometry, mask_data, out_dir,
                [p.strip() for p in args.response_maps.split(",") if p.strip()],
                seasons, vars_, cap, zero_txt, expl_txt, args.resp_norm,
                sens_rows, reduce_log=reduce_log, dsst_files=dsst_files)
            metas += mm
            planned += [x["file"] for x in mm]
        if args.uniform_maps:
            uni_pids = [pid for pid, meta in
                        load_pair_geometry(args.reduce_dir, suffix).items()
                        if meta["kind"] == "uniform"]
            if uni_pids:
                mm, _ = build_response_maps(
                    reduce_info, analysis, args.geometry, mask_data, out_dir,
                    uni_pids, seasons, ("t2m", "tpf"), cap, zero_txt, expl_txt,
                    args.resp_norm or "per_K", sens_rows,
                    reduce_log=reduce_log, dsst_files=dsst_files)
                metas += mm
                planned += [x["file"] for x in mm]
            else:
                print("uniform response maps skipped: no kind='uniform' pair")
        log = {"tool": "sst_patch/make_figures.py", "code_sha256": CODE_SHA256,
               "reduce_dir": os.path.abspath(args.reduce_dir),
               "analysis_dir": os.path.abspath(args.analysis_dir),
               "upstream_batch_id": analysis_man.get("batch_id"),
               "upstream_reduce_batch_id": reduce_man.get("batch_id"),
               "ocean_mask_sha256": rr.sha256_file(args.mask_nc)
               if args.mask_nc else None,
               "exploratory": bool(ana_log.get("exploratory")),
               "output_suffix": suffix,
               "main_pairs": main_pairs,
               "zero_check": ana_log.get("zero_check", {}),
               "figures": metas,
               "seasons_missing_months": miss_seasons,
               **({"note_missing_seasons":
                   rr.missing_seasons_note(miss_seasons)}
                  if miss_seasons else {}),
               **({"skipped": skipped} if skipped else {}),
               "caption": cap,
               "seconds": 0.0}
        with open(os.path.join(out_dir, f"figure_log{suffix}.json"), "w") as f:
            json.dump(log, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        planned.append(f"figure_log{suffix}.json")
        batch = {
            "stage": "figures",
            "tool": "sst_patch/make_figures.py",
            "code_sha256": CODE_SHA256,
            "created_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "upstream": {"stage": "analysis",
                         "batch_id": analysis_man.get("batch_id"),
                         "reduce_batch_id": reduce_man.get("batch_id")},
            "parameters": {"seasons": seasons, "vars": vars_,
                           "resp_norm": args.resp_norm,
                           "response_maps": args.response_maps,
                           "uniform_maps": bool(args.uniform_maps)},
            "exploratory": bool(ana_log.get("exploratory")),
            "seasons_missing_months": miss_seasons,
        }
        batch["batch_id"] = rr.sha256_bytes(rr.canonical_json_bytes(
            {k: batch[k] for k in ("stage", "code_sha256", "upstream",
                                   "parameters", "exploratory")}))
        rr.write_batch_manifest(out_dir, batch, planned)
        rr.publish_staging(staging, args.out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if miss_seasons:
        print("NOTE: " + rr.missing_seasons_note(miss_seasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
