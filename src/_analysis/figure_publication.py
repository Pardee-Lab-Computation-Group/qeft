"""
Publication figure modifications and composites.

Generates modified/composite figures for publication from pre-computed data.
Does NOT run GPU inference or model loading — only reads existing CSV/NPY files
and re-renders matplotlib figures. Outputs to
  resources/output/<collection>/figures/publication/

Output convention:
  Every revised figure is written to `figures/publication/` in BOTH .svg and
  .png (600 dpi) and, when it has a base-category home, also into that category
  dir (`ft_perf/`, `ft_compute/`, `uncon_compute/`) via `_save_dual`. Genuinely
  standalone component plots (e.g. the QLoRA−Full probe contrast) are also
  emitted individually. This module is the single source of truth for these
  publication figures.

Physical sizing (drop straight into Word, 1" margins on US Letter → 6.5"
  usable column):
  - Each figure is BUILT at its final physical width — WIDTH_FULL_IN (6.5") or
    WIDTH_TWO_THIRD_IN — via `publication_figure`
    or an explicit `figsize`, so it inserts at 1:1 (no scaling) and the
    point-based fonts stay their true on-page size.
  - Figures are exported at EXACT size (no `bbox_inches="tight"`, which would
    crop the canvas and change the width). Constrained layout packs decorations
    inside; axis-off DATA canvases (the manual heatmaps) are fitted with
    `_fit_canvas` / `_fit_row_canvases` (axes fill the figure, height set from
    content aspect).
  - Assignment: most figures full width; `uncon_characteristics_profile` and the
    KL line plots two-thirds; `uncon_compute_heatmap` two-thirds (long title).
  - In Word: Insert → Pictures, then set the width numerically with aspect
    locked (full ≈ 16.5 cm, two-thirds ≈ 11 cm, half ≈ 8.3 cm).

Typography:
  A single consistent font hierarchy in POINTS (FS_TICK 7 / FS_LABEL 8 /
  FS_TITLE 9 / FS_LEGEND 7 / FS_ANNOT 7 / FS_SUPTITLE 10) is applied via
  rcParams at import and reused by name throughout, so text is the same true
  size at every figure width. Font family: Arial, falling back to the
  metric-compatible Liberation Sans. `_assert_metric_compatible_font` runs
  before any render and RAISES if neither is installed, because matplotlib
  resolves a missing family to DejaVu Sans silently and DejaVu's advance widths
  differ — every text-fitted element then reflows and the figure is published in
  the wrong typeface with no warning. `svg.fonttype:none` keeps SVG text
  editable so Word renders it in real Arial.
  Model / dataset / family names come from the shared maps in
  `_constants.run_defaults` (MODEL_MAP, DATASET_MAP, FAMILY_MAP) so labels are
  identical across every figure.

Subroutines:
  publication_figure        — make a figure at an exact physical width + constrained layout
  _save_dual                — export SVG+PNG at exact size to publication/ + optional
                              category mirror; returns every file written
  _fit_canvas / _fit_row_canvases — fit axis-off data canvas(es) to an exact width
  _summary_to_matrix        — NPY summary → (grid, H) with auto-detected grid_size
  _grouped_row_layout       — model keys → grouped (ordered_keys, size labels, family brackets)
  _draw_row_brackets        — per-group family brackets + names, measured left of row labels
  combine_heatmaps_horizontal — side-by-side depth-heatmap panels with shared legend
  NeutralBandNorm           — diverging norm with a white parity dead-band around 1.0
  plot_heatmap_publication  — ft_perf heatmap, grouped columns, neutral-band norm
  plot_perf_barplots        — ft_perf per-dataset Full/QLoRA bars + paired-ratio overlay
  plot_size_scatter_esm2    — 6 per-dataset subplots, ESM2-only, solid blue lines
  plot_cka_combined         — full_qlora models_by_depth + ESM2 8M/3B datasets
  plot_probe_full_contrast_combined — full probe (left) + QLoRA−Full contrast (right)
  plot_probe_base_qlora_4panel_combined — base+QLoRA probe pair (top) merged with
                                 the ESM2 8M/3B × full/qlora 4-panel (bottom),
                                 one shared probe-score colorbar
  plot_profile              — unconditional characteristics line profile (grouped legend)
  plot_kl_hexbin_shared_fixed — hexbin with genuinely shared axes
  plot_kl_vs_entropy_legend_outside / plot_kl_vs_position_legend_outside
  plot_kl_combined             — entropy+position (left stacked) + hexbin grid (right),
                                 Confidence/Change trend wedges on the ProtGPT2 panel
  plot_kl_length_combined      — ECDF+bar (left stacked) + position-by-length grid (right)
  _clean_compute_df         — pair QLoRA/full benchmark rows on (model, batch, SEED)
  _paired_energy_frame      — same pairing, energy/throughput columns + window mask
  plot_compute_heatmaps     — Fig. 8 memory+speed and Fig. 9 power+energy heatmaps
  write_compute_tables      — hardware + dispersion tables (JSON + Markdown)
  plot_gen_compute_heatmap  — gen compute heatmap, fixed column order
  plot_base_cka_combined    — base-full + base-qlora CKA
  plot_length_and_ss_fixed  — length-binned structural/SS metrics
  load_arm_decomposition    — join the fp16 LoRA arm onto the last-block full/QLoRA aggregate
  _pooled_contrast_stats    — two-stage geometric mean ratio + 95% CI over all cells
  plot_arm_decomposition    — quantization separated from low-rank adaptation

Notes:
  - NeutralBandNorm keeps parity (1.0 ± 0.02) pure white; outside the band each
    side ramps independently to its real data extent with gamma<1 accentuation.
  - Font sizes come from the FS_* hierarchy (points, uniform across figure sizes).
  - NPY grid_size is auto-detected from data (typically 50), not hardcoded
  - Compute pairing: a QLoRA/full pair is (model, batch size, SEED) —
    `_COMPUTE_PAIR_KEYS`. The benchmark CSV does not list the three seeds in a
    fixed order within a (model, batch size, method) group (all six
    permutations of 4/20/11235 occur), so ROW ORDER is not a replicate id and
    must never be used to pair. Cell MEANS are nearly insensitive to the
    pairing (memory entirely so: it is seed-deterministic), but the per-cell
    `±` dispersion printed in Figs 8-9 is not — the paired design cancels
    between-seed noise only when the replicate is matched correctly.
  - `plot_arm_decomposition` reads BOTH of its inputs from pinned locations,
    not from `--collection`: the fp16 LoRA arm from `_LORA_COLLECTION`
    (`lora_arm`, the only aggregate carrying `lora_seed_*`
    columns) and the full/QLoRA arms from the last-block aggregate
    `finetuning/finetuning-perfs-last-block.csv`. The OUTPUT still follows
    `--collection`.

Short measurement windows
    NVML's `power.draw` is a rolling ~1 s average, so a benchmark cell whose
    window is under `ENERGY_MIN_WINDOW_S` reports power partly accumulated
    during warmup. 27 of 378 full/QLoRA pairs — the smallest models at the
    smallest batch sizes — are affected. Those pairs are REPLACED, in every
    frame and every panel, by the `benchmark_longwin` re-measurement, which
    gives each cell a >=30 s window. `_short_window_pairs` is the single
    definition of an affected pair, read off `benchmark.elapsed_s`, so the
    heatmaps, the energy/throughput figure and the dispersion table can never
    disagree about which cells were substituted.

    Substituted cells are not marked on the panels: both arms of a pair always
    come from one session, so each cell's contrast is internally valid.
    `energy_source` is kept on the frame to record, per cell, which measurement
    set it came from.

Target contract:
  Every entry in FIGURE_REGISTRY returns the path(s) it wrote, or None when its
  input is not present in the collection, or raises. The CLI reports those three
  outcomes separately (wrote / skipped / failed) and exits non-zero on either of
  the last two.

Usage:
    # The published archive lives at the output ROOT, i.e. collection "." —
    # which is the `--collection` default.
    cd src && python -m _analysis.figure_publication
    cd src && python -m _analysis.figure_publication --collection . --only heatmap
    cd src && python -m _analysis.figure_publication --collection . \
        --only scatter_esm2,probe_full_contrast

    # The compute figures and the compute tables (Figs 8-9, dispersion)
    cd src && python -m _analysis.figure_publication \
        --collection . --only compute,energy_throughput,compute_tables

    # Quantization-vs-adaptation decomposition. Its inputs are pinned, so the
    # collection selects only where the figure is written.
    cd src && python -m _analysis.figure_publication \
        --collection . --only arm_decomp

    # Render into a scratch collection. Nothing outside it is written: the
    # mirror of main-text figures into the published collection is opt-in.
    cd src && python -m _analysis.figure_publication \
        --collection scratch --only arm_decomp

    # Same render, also refreshing the published copy of the main-text figure
    cd src && python -m _analysis.figure_publication \
        --collection scratch --only arm_decomp --mirror
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.font_manager as font_manager
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy import stats

from _analysis.finetuning_perf_analysis import LAST_BLOCK_CSV_NAME, PERF_CSV_NAME
from _constants.paths import OUTPUT_PATH, fig_path, figures_dir, stage_dir
from _constants.run_defaults import (
    ACCENT_PURPLE,
    ACCURACY_DATASETS,
    ALL_MODELS,
    DATASET_COLORS,
    POOLED_COLOR,
    DATASET_MAP,
    FAMILY_COLORS,
    FAMILY_MAP,
    FULL_COLOR,
    GENERATIVE_MODELS,
    GEN_MODEL_DISPLAY_NAMES,
    HEATMAP_MODEL_MAP,
    MODEL_COLORS,
    MODEL_MAP,
    MODEL_SIZE_MAP,
    QLORA_COLOR,
    NEUTRAL_GRID_COLOR as PARITY_LINE_COLOR,
    SEEDS,
)

WIDTH_FULL_IN = 6.5                    # full text width  (≈165 mm)
WIDTH_TWO_THIRD_IN = 6.5 * 2 / 3       # two-thirds width (≈110 mm, ~4.33 in)

# ── One font hierarchy in POINTS, identical at every figure size ────────────
# Point sizes stay fixed regardless of a figure's physical width (that is the
# whole reason we fix the physical width). Do NOT shrink these for busier
# figures — widen the figure or simplify it instead.
FS_TICK = 7         # tick labels
FS_LABEL = 8        # axis labels
FS_TITLE = 9        # subplot / panel titles
FS_LEGEND = 7       # legend entries
FS_ANNOT = 7        # in-plot annotations (cell values, wedge labels, …)
FS_SUPTITLE = 10    # figure suptitle

# Arial is the Word body font and is rarely present on Linux, so the chain falls
# back to Liberation Sans, which is metric-compatible: identical advance widths,
# so the text-extent-driven layout below (`_fit_texts_uniformly`,
# `_fit_ticklabels`, `_reserve_panel_label_headroom`) places elements exactly
# where Arial would.
# DejaVu Sans is NOT metric-compatible and is only matplotlib's last resort; see
# `_assert_metric_compatible_font` for why reaching it is a hard error.
# `svg.fonttype: none` keeps SVG text as real text, so Word renders it in true
# Arial regardless of what drew the PNG.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS_LABEL,
    "axes.titlesize": FS_TITLE,
    "axes.labelsize": FS_LABEL,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND,
    "legend.title_fontsize": FS_LEGEND,
    "figure.titlesize": FS_SUPTITLE,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.0,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "svg.fonttype": "none",
})

#: Fonts whose glyph metrics match Arial's. Anything else silently reflows every
#: figure, because the layout helpers size and position from measured text
#: extents rather than from fixed offsets.
METRIC_COMPATIBLE_FONTS = ("Arial", "Liberation Sans")


def _assert_metric_compatible_font() -> str:
    """Fail loudly when the sans-serif request falls through to DejaVu Sans.

    matplotlib resolves a missing family silently, so an image can be written
    in the wrong typeface with no warning anywhere. Raise instead, naming the
    fix.

    Returns the resolved family name.
    """
    resolved = font_manager.FontProperties(
        fname=font_manager.findfont(
            font_manager.FontProperties(family=plt.rcParams["font.sans-serif"])
        )
    ).get_name()
    if resolved not in METRIC_COMPATIBLE_FONTS:
        raise RuntimeError(
            f"Publication figures require Arial or Liberation Sans; matplotlib "
            f"resolved {resolved!r}, which has different glyph metrics and would "
            f"reflow every text-fitted element. Install the fonts "
            f"(`apt-get install fonts-liberation`, already in docker/Dockerfile) "
            f"and clear the matplotlib cache (`rm -rf ~/.cache/matplotlib`)."
        )
    return resolved


#: The published archive sits at the OUTPUT ROOT, addressed as collection ".".
#: `resolve_collection_name(None)` would invent a datetime string, so it has to
#: be passed explicitly. This is where the paper's figures are assembled from.
PUBLISHED_COLLECTION = "."
PUB_SUBDIR = "publication"

# Formats every publication figure is written in (vector + high-dpi raster).
PUB_FORMATS = (".svg", ".png")


def publication_figure(width_in: float = WIDTH_FULL_IN, aspect: float = 0.62,
                        **subplots_kw):
    """Create a figure (via ``plt.subplots``) at its intended final physical
    size: ``width_in`` inches wide, ``width_in * aspect`` tall, with
    ``layout="constrained"`` so decorations pack inside the fixed canvas.
    Extra kwargs pass straight through to ``plt.subplots``."""
    return plt.subplots(
        figsize=(width_in, width_in * aspect),
        layout="constrained",
        **subplots_kw,
    )

# ── Panel labels ───────────────────────────────────────────────────────────
# Every multi-panel figure carries (a)(b)(c) labels, and the text must
# refer to panels by letter. One helper so the letters are the same size, in the
# same corner, at the same offset in every figure; `annotation_clip=False` keeps
# a label visible when it sits outside its axes, which it must in order to clear
# the y tick labels.

#: Padding, in points, between a panel's top edge and its letter.
_PANEL_LABEL_PAD = 6.0


def _fit_texts_uniformly(texts, ax, *, data_span: float, vertical: bool,
                         floor: float = 0.65) -> None:
    """Shrink a whole set of labels by the one factor the worst of them needs.

    Fitting each label on its own leaves one label visibly smaller than its
    neighbours, which reads as emphasis that is not meant. The axis keeps a
    single type size; it is just the size the longest label can live at.
    """
    if not texts:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    o = ax.transData.transform((0, 0))
    q = ax.transData.transform((data_span, data_span))
    limit = abs(q[1] - o[1]) if vertical else abs(q[0] - o[0])
    if limit <= 0:
        return
    worst = 1.0
    for t in texts:
        bb = t.get_window_extent(rend)
        got = bb.height if vertical else bb.width
        if got > limit:
            worst = min(worst, limit / got)
    if worst < 1.0:
        for t in texts:
            t.set_fontsize(max(t.get_fontsize() * worst,
                               floor * t.get_fontsize()))


def _fit_ticklabels(ax, axis: str = "y", *, floor: float = 0.65) -> None:
    """Shrink an axis's tick labels so the worst of them fits its row/column.

    Used where a label wraps -- "Secondary Structure" over two lines is taller
    than the row it belongs to once the panel is short -- and would otherwise
    crowd its neighbours. Call after the panel's final geometry is set.

    ONE size is applied to the whole axis, chosen by the label that needs the
    most shrinking. Fitting each label independently left neighbouring row
    labels at visibly different sizes, which reads as emphasis that is not
    meant; an axis carries a single type size.
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    ticks = ax.get_yticks() if axis == "y" else ax.get_xticks()
    if len(ticks) < 2 or not labels:
        return
    step = abs(float(ticks[1]) - float(ticks[0]))
    o = ax.transData.transform((0, 0))
    q = ax.transData.transform((step, step))
    pitch_px = abs(q[1] - o[1]) if axis == "y" else abs(q[0] - o[0])
    if pitch_px <= 0:
        return
    worst = 1.0
    for lab in labels:
        if not lab.get_text():
            continue
        bb = lab.get_window_extent(rend)
        got = bb.height if axis == "y" else bb.width
        if got > 0.80 * pitch_px:
            worst = min(worst, 0.80 * pitch_px / got)
    if worst < 1.0:
        for lab in labels:
            fs = lab.get_fontsize()
            lab.set_fontsize(max(fs * worst, floor * fs))


def _panel_label(ax, letter: str, dx: float = -28, dy: float = 4,
                 y: float | None = None, x: float | None = None) -> None:
    """Draw a bare bold `letter` above the top-left corner of `ax`'s panel.

    The letter is placed just outside the top-left corner of the panel's tight
    bounding box -- the axes plus its tick labels, y-axis title and any title.
    Anchoring to the axes box alone puts the letter on top of the y-axis title,
    because a rotated y-title reaches almost to the top of the axes; anchoring
    INSIDE the tight box does the same. It has to sit outside it, above.

    `dx`/`dy` are fallback offsets in points from the axes corner, used only
    when no renderer is available to measure the tight box. `y`, when given,
    overrides the measured baseline, which is how a row of panels is made to
    carry its letters on one line.
    """
    fig = ax.figure
    try:
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        tight = _panel_extent(ax, fig.canvas.get_renderer(), inv)
        pad_y = _PANEL_LABEL_PAD / 72.0 / fig.get_figheight()
        x_at = min(max(tight.x0 if x is None else x, 0.002), 0.98)
        # Top of the TIGHT box, not of the axes box: a panel that carries a
        # title (or, for a spanning axes, a block of column titles above it)
        # would otherwise have the letter land on that title. The ceiling
        # leaves room for the letter's own cap height, so a panel that reaches
        # the canvas edge gets a letter that is placed, not clipped.
        ceiling = 1.0 - (FS_TITLE + 1.0) / 72.0 / fig.get_figheight()
        own = tight.y1 + pad_y
        # An aligned y is a request, not an instruction: if the ceiling clamps
        # it below this panel's own top the letter would be printed over the
        # panel, which is worse than a row of letters that does not line up.
        y_at = min(own if y is None else max(min(y, ceiling), own), ceiling)
        fig.text(x_at, y_at, letter, ha="left", va="bottom",
                 fontsize=FS_TITLE, fontweight="bold")
        return
    except Exception:
        pass
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                fontsize=FS_TITLE, fontweight="bold", va="bottom",
                annotation_clip=False)


def _panel_extent(ax, rend, inv):
    """The panel's real outer box, in figure coordinates.

    `Axes.get_tightbbox` under constrained layout does NOT always include the
    axis labels, so a letter placed above the reported tight box can still land
    on the y-axis title. The axis labels and the axes title are unioned in
    explicitly rather than trusted to be there.
    """
    bb = ax.get_tightbbox(rend)
    extras = []
    for artist in (ax.yaxis.label, ax.xaxis.label, ax.title):
        if artist is not None and artist.get_text():
            try:
                extras.append(artist.get_window_extent(rend))
            except Exception:
                pass
    if extras:
        bb = mtransforms.Bbox.union([bb] + extras)
    return bb.transformed(inv)


def _tunable_engine(fig):
    """The figure's layout engine, only if it can still be re-tuned.

    `fig.set_layout_engine("none")` leaves a placeholder behind rather than
    None, and calling `set()` on it raises NotImplementedError. Figures whose
    geometry has been frozen -- every figure carrying a family-bracket column
    -- hit that, so the engine is probed here and None is returned instead.
    """
    engine = fig.get_layout_engine()
    if engine is None or not hasattr(engine, "set"):
        return None
    if not getattr(engine, "adjust_compatible", True):
        return None
    try:
        engine.set()
    except (NotImplementedError, TypeError, ValueError, AttributeError):
        return None
    return engine


def _reserve_panel_label_headroom(fig, axes) -> None:
    """Shrink the layout so the panel letters have somewhere to go.

    A letter is drawn just above its panel's tight bounding box. A panel whose
    tight box already reaches the canvas edge has no room for its letter: the
    placement is clamped back down and the letter lands on the y-axis title.
    Constrained layout is instead told to keep the panels inside a slightly
    shorter rectangle, freeing exactly the room needed.
    Figures laid out by hand (`_fit_canvas`) have no engine and are skipped.
    """
    engine = _tunable_engine(fig)
    if engine is None:
        return
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    per_in = 1.0 / 72.0 / fig.get_figheight()
    # Room for the pad plus the letter's own cap height.
    need = max(_panel_extent(ax, rend, inv).y1
               for ax in axes) + (_PANEL_LABEL_PAD + FS_TITLE) * per_in - 1.0
    if need <= 0:
        return
    try:
        engine.set(rect=(0.0, 0.0, 1.0, 1.0 - min(need, 0.15)))
        fig.canvas.draw()
    except (NotImplementedError, TypeError, ValueError, AttributeError):
        pass


def _panel_labels(axes, dx: float = -28, dy: float = 4, start: int = 0,
                  align_y: list[tuple[int, ...]] | None = None,
                  align_x: list[tuple[int, ...]] | None = None) -> None:
    """Label a sequence of axes a, b, c, ... in the order given.

    Pass only the axes that are their own panel: where one panel spans several
    axes, pass just the first, and the rest are told apart by their titles.

    Letters are otherwise placed at the top-left of each panel's own tight
    box, which steps them whenever neighbouring panels carry different
    furniture. `align_y` groups indices onto one line (the highest in the
    group) -- for panels side by side, where one has a header above it.
    `align_x` groups them into one margin (the leftmost in the group) -- for
    panels stacked vertically, where one has row labels and the other does
    not. They are separate because a stacked pair must share an x and keep
    its own y, and a side-by-side pair the reverse; aligning both would put
    two letters on top of each other."""
    flat = [a for a in np.ravel(np.asarray(axes, dtype=object)).tolist()
            if a is not None]
    if not flat:
        return
    fig = flat[0].figure
    _reserve_panel_label_headroom(fig, flat)
    ys: dict[int, float] = {}
    xs: dict[int, float] = {}
    if align_y or align_x:
        try:
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            inv = fig.transFigure.inverted()
            pad_y = _PANEL_LABEL_PAD / 72.0 / fig.get_figheight()
            boxes = [_panel_extent(a, rend, inv) for a in flat]
            tops = [b.y1 + pad_y for b in boxes]
            lefts = [b.x0 for b in boxes]
            for grp in (align_y or []):
                idx = [i for i in grp if 0 <= i < len(tops)]
                if idx:
                    hi = max(tops[i] for i in idx)
                    for i in idx:
                        ys[i] = hi
            for grp in (align_x or []):
                idx = [i for i in grp if 0 <= i < len(lefts)]
                if idx:
                    lo = min(lefts[i] for i in idx)
                    for i in idx:
                        xs[i] = lo
        except Exception:
            ys, xs = {}, {}
    for i, ax in enumerate(flat):
        _panel_label(ax, chr(ord("a") + start + i), dx, dy,
                     y=ys.get(i), x=xs.get(i))


# ESM-2 family colour (tab10 blue) — reused for the ESM2-only size scatter.
ESM2_BLUE = FAMILY_COLORS["ESM-2"]

# Left→right column order for the unconditional generation compute heatmap.
GEN_COMPUTE_MODEL_ORDER = ["prollama", "proteinglm", "progen2", "protgpt2", "esm3"]


def _pub_dir(collection_name: str) -> Path:
    d = Path(OUTPUT_PATH) / collection_name / "figures" / PUB_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_dual(
    fig,
    collection_name: str,
    pub_filename: str,
    *,
    category: str | None = None,
    formats: tuple[str, ...] = PUB_FORMATS,
) -> list[Path]:
    """Export `fig` at its EXACT design size (no ``bbox_inches="tight"``) as
    both SVG and PNG into `publication/` and, if `category` is given, also into
    that base figure category dir (auto-prefixing `<category>_` per the folder
    convention).

    Exact-size export is deliberate: it makes the on-disk width equal the
    figure's design width so the image drops into Word 1:1. The raster dpi comes
    from ``savefig.dpi`` (600).

    Returns EVERY file written: the `publication/` copies in `formats` order,
    then the category mirrors in the same order. The caller hands that list
    straight to the driver, which asserts each path exists, so a figure whose
    category mirror failed to write is reported rather than passing as a
    complete one.
    """
    stem = Path(pub_filename).stem
    pub_dir = _pub_dir(collection_name)
    if category:
        figures_dir(category, collection_name).mkdir(parents=True, exist_ok=True)

    # Two kinds of figure need opposite treatment, so the crop is decided per
    # figure rather than by a single global `savefig.bbox`. A DATA-CANVAS
    # figure (`_fit_canvas`/`_fit_row_canvases`) draws row labels and colour bars
    # outside the axes, so it must be cropped or they are cut off; those
    # helpers pre-shrink the canvas so the crop lands on the design width, and
    # mark the figure here. Every other figure uses constrained layout, which
    # already manages its margins: cropping one only shaves it below its
    # design width (6.435 in instead of 6.5), so it is written at exact size.
    crop = bool(getattr(fig, "_pub_crop", False))
    save_kw = ({"bbox_inches": "tight", "pad_inches": _PUB_PAD_IN}
               if crop else {})

    pub_paths: list[Path] = []
    mirror_paths: list[Path] = []
    for ext in formats:
        out = pub_dir / f"{stem}{ext}"
        fig.savefig(out, **save_kw)
        print(f"Saved → {out}")
        pub_paths.append(out)
        if category:
            bp = fig_path(category, stem + ext, collection_name)
            fig.savefig(bp, **save_kw)
            print(f"Saved → {bp}")
            mirror_paths.append(bp)
    return pub_paths + mirror_paths


#: Padding, in inches, left around a cropped publication figure.
_PUB_PAD_IN = 0.01


def _compensate_crop(fig, width_in: float, reposition) -> None:
    """Make the CROPPED export exactly `width_in` wide.

    The data-canvas figures draw their row labels and colour bars OUTSIDE the
    axes, so an exact-size export clips them -- the leading character of the
    longest row label and the colour bar's tick labels. Cropping keeps them,
    but then the saved width is the canvas plus whatever those labels need,
    which overshoots the design width.

    So: measure what the crop adds, shrink the canvas by exactly that, and the
    cropped result lands on `width_in` with nothing cut off. `reposition(w)`
    re-lays the axes for a canvas of width `w`; two passes are enough, the
    second only correcting the small second-order change in label extent.
    """
    #: Tells `_save_dual` this figure must be cropped, not written at exact
    #: size: its labels live outside the axes.
    fig._pub_crop = True
    for _ in range(2):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb is None:
            return
        excess = (bb.width + 2 * _PUB_PAD_IN) - width_in
        if abs(excess) < 0.005:
            return
        cur = fig.get_size_inches()[0]
        reposition(max(cur - excess, 0.5 * width_in))


def _fit_canvas(fig, ax, width_in: float) -> None:
    """Pin an axis-off, equal-aspect DATA canvas (the manual heatmaps whose
    cells live in data units) to an exact physical width.

    Those figures encode their true extent in the axes' xlim/ylim, not in
    `figsize`, so we make the single axes fill the whole figure and set the
    figure to `width_in` wide × the content's aspect tall. The exported width is
    then exactly `width_in` with no wasted margin and no reliance on
    `bbox_inches="tight"`. Call after all drawing + `set_xlim/set_ylim`."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr, yr = (x1 - x0), (y1 - y0)
    def _lay(canvas_w: float) -> None:
        fig.set_size_inches(canvas_w, canvas_w * yr / xr)
        ax.set_position([0, 0, 1, 1])

    _lay(width_in)
    _compensate_crop(fig, width_in, _lay)


#: Clear space between two side-by-side data canvases, as a fraction of the
#: figure width. Without it the panels are packed edge to edge, so one panel's
#: colour bar touches the next panel's first column of cells and the next
#: panel's letter has nowhere to sit.
_ROW_CANVAS_GUTTER = 0.045


def _fit_row_canvases(fig, axes, width_in: float,
                      gutter: float = _ROW_CANVAS_GUTTER) -> None:
    """Like `_fit_canvas` but for a row of side-by-side data canvases that share
    the same y-range (e.g. the speed + power compute heatmaps). Splits the exact
    `width_in` between them in proportion to each canvas's x-extent, less one
    `gutter` per join, so both fill their share with no distortion, no wasted
    margin, and a visible gap between them. The figure height follows the same
    reduced width, which is what keeps the cells square."""
    xrs = []
    yr = None
    for ax in axes:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xrs.append(x1 - x0)
        yr = y1 - y0
    total = sum(xrs)
    n_gaps = max(len(axes) - 1, 0)
    usable = 1.0 - n_gaps * gutter

    def _lay(canvas_w: float) -> None:
        fig.set_size_inches(canvas_w, canvas_w * usable * yr / total)
        x = 0.0
        for i, (ax, xr) in enumerate(zip(axes, xrs)):
            w = xr / total * usable
            ax.set_position([x, 0, w, 1])
            x += w + (gutter if i < n_gaps else 0.0)

    _lay(width_in)
    _compensate_crop(fig, width_in, _lay)


# ── Helper: load rep-analysis NPY summary ──────────────────────────────────

#: Collection holding the representation sweep the paper reports: the sweep
#: evaluated under `DATASET_SPLIT_SEED`, the same split the fine-tuning runs
#: use, so the held-out set does not overlap the training data. Figs. 4, 5, S2
#: and S3 are drawn from THIS tree. The INPUT is pinned here and does not
#: follow --collection; the output still does. The pin is load-bearing: the
#: root collection carries summaries of the SAME filenames split with seed 42,
#: whose "held-out" set overlaps the training data, so without it the
#: documented `--collection .` rebuild silently re-renders all four figures
#: from them. Same shape as `_LONGWIN_COLLECTION` below.
_REP_COLLECTION = "rep_corrected"


def _rep_summary_dir(collection_name: str):
    """Summary dir for the representation figures.

    Always `_REP_COLLECTION`; `collection_name` is accepted so callers read
    uniformly and is deliberately ignored. See `_REP_COLLECTION`.
    """
    del collection_name
    return stage_dir("rep_analysis", _REP_COLLECTION) / "summary"


def _load_npy_summary(collection_name: str, npy_name: str) -> dict:
    p = _rep_summary_dir(collection_name) / npy_name
    return np.load(p, allow_pickle=True).item()


# ── Helper: build heatmap matrix from NPY summary ──────────────────────────

def _summary_to_matrix(summary: dict, keys: list[str]):
    first_key = next((k for k in keys if k in summary), None)
    if first_key is None:
        raise ValueError(f"None of {keys} found in summary")
    grid = np.array(summary[first_key]["depths"], dtype=np.float32)
    grid_size = len(grid)
    rows = []
    for k in keys:
        if k in summary:
            rows.append(np.array(summary[k]["mean"], dtype=np.float32))
        else:
            rows.append(np.full(grid_size, np.nan, dtype=np.float32))
    H = np.stack(rows, axis=0)
    return grid, H


# ═══════════════════════════════════════════════════════════════════════════
# 1.  ft_perf_heatmap — grouped columns, balanced power norm, legend height
# ═══════════════════════════════════════════════════════════════════════════

from _analysis.finetuning_perf_analysis import (
    SymmetricPowerNorm,
    NeutralBandNorm,
    compute_paired_stats,
    compute_all_dataset_stats,
    T_CRIT,    PERF_MODELS,
)

PARITY_BAND = 0.02  # QLoRA/Full ratio within 1.0 ± this reads as parity (white)


COLUMN_GROUPS = [
    ("ESM-2",        ["esm2_t6_8m", "esm2_t12_35m", "esm2_t30_150m", "esm2_t33_650m", "esm2_t36_3b"]),
    ("ESMC",        ["esmc_small", "esmc_large"]),
    (None,           ["protbert"]),
    (None,           ["prott5_half"]),
    (None,           ["ankh_base"]),
    (None,           ["ankh3_large"]),
    ("Profluent-E1", ["profluent_e1_150m", "profluent_e1_300m", "profluent_e1_600m"]),
]

SIZE_LABELS = {
    "esm2_t6_8m": "8M", "esm2_t12_35m": "35M", "esm2_t30_150m": "150M",
    "esm2_t33_650m": "650M", "esm2_t36_3b": "3B",
    "esmc_small": "300M", "esmc_large": "600M",
    "protbert": "ProtBert", "prott5_half": "ProtT5\nXL",
    "ankh_base": "Ankh\nBase", "ankh3_large": "Ankh3\nLarge",
    "profluent_e1_150m": "150M", "profluent_e1_300m": "300M", "profluent_e1_600m": "600M",
}

DISPLAY_DATASETS_PUB = {
    "gfp": "GFP",
    "stability": "Stability",
    "secondary_structure": "Secondary\nStructure",
    "gb1": "GB1",
    "solubility": "Solubility",
    "polya": "PolyA",
}

#: One-line task labels for a SHORT panel. "Secondary Structure" wraps to two
#: lines, which is taller than a row of the two stacked right-hand panels of
#: Fig. 6; the axis then has to shrink -- and, since an axis carries one type
#: size, shrink ALL six labels -- to about 4.6 pt, well under the 7 pt floor of
#: the house scale. A single-line abbreviation keeps every label at 7 pt.
DISPLAY_DATASETS_ONELINE = {
    **DISPLAY_DATASETS_PUB,
    "secondary_structure": "Sec. Structure",
}


# ── Row-oriented family grouping for the representation heatmaps ────────────
# The ft_perf heatmap groups model *columns* by family, labelling each member
# by size only and gathering multi-checkpoint families under a bracket with the
# family name outside. These helpers replicate that convention for heatmaps
# whose models run down the *rows* (CKA / kNN-probe depth heatmaps): grouped
# families get size-only row labels + a vertical bracket; singleton models keep
# their full display name and no bracket. Row order follows COLUMN_GROUPS
# (identical to MODEL_MAP order), so existing row data need not be reordered.

def _grouped_row_layout(present_keys: list[str]):
    """Map the model keys present in a summary to a grouped row layout.

    Returns (ordered_keys, row_labels, brackets) where:
      • ordered_keys follows COLUMN_GROUPS family order, filtered to those
        present (row 0 = first entry; with bottom-origin pcolormesh this is the
        bottom row, matching the pre-existing layout);
      • row_labels[i] is the size-only label for a member of a multi-checkpoint
        family, else the full MODEL_MAP display name (singletons);
      • brackets = [(family_name, start_idx, count), …] for the multi-member
        families that earn a vertical bracket.
    """
    present = set(present_keys)
    ordered: list[str] = []
    row_labels: list[str] = []
    brackets: list[tuple[str, int, int]] = []
    idx = 0
    for family_name, members in COLUMN_GROUPS:
        members_present = [m for m in members if m in present]
        if not members_present:
            continue
        grouped = bool(family_name) and len(members_present) > 1
        start = idx
        for m in members_present:
            ordered.append(m)
            row_labels.append(SIZE_LABELS[m] if grouped else MODEL_MAP.get(m, m))
            idx += 1
        if grouped:
            brackets.append((family_name, start, len(members_present)))
    return ordered, row_labels, brackets


#: Keep at least this many pixels between a family label and the canvas edge.
_MIN_EDGE_PX = 3.0


def _reserve_bracket_margin(ax, brackets, *, fontsize, bracket_pad_px,
                            gap_px) -> None:
    """Widen the constrained-layout rectangle so a bracket column has room.

    The column's width is the bracket offset plus the gap plus one rotated
    line height, plus room for the axis label that sits outside it, measured
    from the leftmost bracketed row label. If that reaches past the canvas
    edge, the layout rectangle's left edge is moved right by the shortfall and
    the figure is re-laid out. Both this and the axis label's pad are set
    before any bracket is placed, because a bracket's x lives in the axes' own
    fraction: a later re-solve that narrows the axes would slide the whole
    column right, onto the labels it is meant to sit beside. For the same
    reason the caller places its panel letters first -- that is the other
    thing that re-solves the layout.
    """
    fig = ax.figure
    engine = _tunable_engine(fig)
    if engine is None or not brackets:
        return
    rend = fig.canvas.get_renderer()
    labels = ax.get_yticklabels()
    bracketed = {i for _n, start, count in brackets
                 for i in range(start, start + count)}
    ticks = [labels[i] for i in sorted(bracketed)
             if i < len(labels) and labels[i].get_text()]
    if not ticks:
        return
    left_px = min(t.get_window_extent(rend).x0 for t in ticks)
    # The bracket column's own width, and the axis label that has to clear it.
    # Both are set while the layout engine is still live, so constrained
    # layout reserves the room; afterwards the geometry is frozen and a later
    # `labelpad` would simply push the label off the canvas.
    column_pt = bracket_pad_px + gap_px + 1.3 * fontsize
    if ax.yaxis.label.get_text():
        ax.yaxis.labelpad = max(ax.yaxis.labelpad, column_pt + 4.0)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        left_px = min(t.get_window_extent(rend).x0 for t in ticks)
    need_px = (column_pt + 1.6 * FS_LABEL) * fig.dpi / 72.0
    deficit = _MIN_EDGE_PX + need_px - left_px
    if deficit <= 0:
        return
    rect = getattr(engine, "get", lambda: {})().get("rect", (0.0, 0.0, 1.0, 1.0))
    try:
        x0, y0, w, h = rect
    except (TypeError, ValueError):
        x0, y0, w, h = 0.0, 0.0, 1.0, 1.0
    shift = min(deficit / (fig.get_figwidth() * fig.dpi), 0.12)
    try:
        engine.set(rect=(x0 + shift, y0, max(w - shift, 0.1), h))
        fig.canvas.draw()
    except (NotImplementedError, TypeError, ValueError, AttributeError):
        pass


#: One spacing for every bracket column in the paper, so two figures placed on
#: facing pages do not offset their family names differently. `BRACKET_PAD_PX`
#: is the bracket rule's distance left of the size labels it gathers, and
#: `BRACKET_GAP_PX` the clear space between that rule and the rotated family
#: name. Callers do not override them.
BRACKET_PAD_PX, BRACKET_GAP_PX, BRACKET_TIP_PX = 9.0, 7.0, 5.0


def _draw_row_brackets(ax, brackets, *, fontsize=FS_TICK,
                       bracket_pad_px=BRACKET_PAD_PX, tip_px=BRACKET_TIP_PX,
                       gap_px=BRACKET_GAP_PX,
                       y_span=None, uniform_x=True) -> float | None:
    """Draw vertical family brackets + rotated family names just left of the row
    labels of a heatmap whose rows occupy y ∈ [0, M] (row i in [i, i+1]).

    Every bracket sits at ONE x, `bracket_pad_px` left of the leftmost pixel
    reached by a label that is INSIDE a bracket -- the size numbers -- and
    every family name is set at the axis's own tick size.

    The common x is measured over the BRACKETED labels only -- the size
    numbers -- so the column sits just left of them, identical for every
    family, and still clear of the singleton labels, which reach further right
    ("Ankh3 Large"). Measuring over all row labels instead would strand the
    column out past the widest singleton, far from the sizes it gathers, and
    hugging each group to its own labels would place the brackets at slightly
    different x, because "8M" is narrower than "600M". Family names keep the
    axis's tick size and are never shrunk to fit: one column, one offset, one
    type size. A name longer than its own bracket overhangs it, which is
    unambiguous because the bracket's tips mark its ends.
    Offsets are stored in the blended y-axis transform (x: axes fraction, y: row
    data), robust to the axes being repositioned at constant width.

    A bracket's (start, count) always indexes the ROW LABELS, left to right as
    `set_yticklabels` received them; where those rows sit in y is the caller's
    business. Heatmap rows span [i, i+1], which is the default. A plot that
    plots rows elsewhere — the forest in `plot_arm_decomposition` centres them
    on integers and runs top-down — passes `y_span(start, count) -> (y0, y1)`.
    Keeping the two apart matters: deriving the label index from the y position
    measures a different family's labels and mis-places the bracket."""
    if not brackets:
        return None
    fig = ax.figure
    fig.canvas.draw()  # realise tick-label positions before measuring them
    renderer = fig.canvas.get_renderer()

    # Reserve the margin the assembly needs BEFORE placing it. It is drawn
    # with `ax.text`, so constrained layout never measures it; on a figure
    # whose row labels are short (the top-k grid) the bracket column ran off
    # the left edge and the clamp below pulled the family names back on top of
    # the row labels. Widening the layout rectangle moves every panel right by
    # the same amount instead, which keeps the columns aligned.
    _reserve_bracket_margin(ax, brackets, fontsize=fontsize,
                            bracket_pad_px=bracket_pad_px, gap_px=gap_px)
    # Freeze the layout. Everything below is positioned in the axes' own
    # fraction, so a constrained-layout re-solve after this point -- which
    # setting the axis label's pad would cause -- rescales those offsets and
    # walks the bracket column right, over the size labels.
    if fig.get_layout_engine() is not None:
        fig.canvas.draw()
        fig.set_layout_engine("none")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_labels = ax.get_yticklabels()
    inv_axes = ax.transAxes.inverted()
    trans = ax.get_yaxis_transform()

    def _frac_x(px):  # display-x (pixels) → axes-fraction x
        return float(inv_axes.transform((px, 0.0))[0])

    # Rotated family label footprint ≈ its line height; keep its right edge
    # `gap_px` left of the bracket line.
    label_half_px = 0.5 * 1.3 * fontsize * fig.dpi / 72.0

    placed: list = []
    bracketed = {i for _n, start, count in brackets
                 for i in range(start, start + count)}
    grouped_x0 = [tick_labels[i].get_window_extent(renderer).x0
                  for i in sorted(bracketed)
                  if i < len(tick_labels) and tick_labels[i].get_text()]
    common_left_px = min(grouped_x0) if grouped_x0 else 0.0

    for family_name, start, count in brackets:
        x0s = [
            tick_labels[i].get_window_extent(renderer).x0
            for i in range(start, start + count)
            if i < len(tick_labels)
        ]
        group_left_px = (common_left_px if uniform_x
                         else (min(x0s) if x0s else 0.0))
        bracket_px = group_left_px - bracket_pad_px
        bracket_x = _frac_x(bracket_px)
        tip_x = _frac_x(bracket_px + tip_px)
        label_x = _frac_x(bracket_px - gap_px - label_half_px)

        y0, y1 = (y_span(start, count) if y_span is not None
                  else (start + 0.22, start + count - 0.22))
        ymid = 0.5 * (y0 + y1)
        ax.plot([bracket_x, bracket_x], [y0, y1], transform=trans,
                color="#333333", linewidth=1.0, clip_on=False)
        ax.plot([bracket_x, tip_x], [y0, y0], transform=trans,
                color="#333333", linewidth=1.0, clip_on=False)
        ax.plot([bracket_x, tip_x], [y1, y1], transform=trans,
                color="#333333", linewidth=1.0, clip_on=False)
        # A long family name rotated 90 degrees can be TALLER than the bracket
        # it belongs to ("Profluent-E1" over three rows) and then overhangs
        # both ends. It is set at the axis's tick size regardless: the
        # bracket's tips mark which rows it gathers.
        t = ax.text(label_x, ymid, family_name, transform=trans,
                    ha="center", va="center", rotation=90,
                    fontsize=fontsize, clip_on=False)
        placed.append(t)

    # The assembly sits in the left margin, which is sized by the widest ROW
    # label and knows nothing about these, so on a short-rowed figure a family
    # name can run off the canvas. Pull the WHOLE column back by one offset, so
    # the names stay aligned with each other.
    if placed:
        overhang = _MIN_EDGE_PX - min(t.get_window_extent(renderer).x0
                                      for t in placed)
        if overhang > 0:
            for t in placed:
                px = ax.transAxes.transform((t.get_position()[0], 0.0))[0]
                t.set_x(_frac_x(px + overhang))
        fig.canvas.draw()
        return min(t.get_window_extent(renderer).x0 for t in placed)
    return None


#: A ratio of two near-zero scores carries no information about either score.
#: Any cell whose FULL-PRECISION baseline mean falls below this is hatched and
#: its ratio is not printed, so the figure cannot be read as if a 0.9x on a
#: baseline of 0.1 meant the same thing as a 0.9x on a baseline of 0.9. The
#: value is a Spearman/accuracy score, and 0.2 is chosen as the point below
#: which a rank correlation carries essentially no signal on these tasks.
#: In the published data no cell falls below the floor — the weakest baseline
#: mean is GB1 at 0.525 — so it suppresses nothing there. `_plot_perf_heatmap`
#: applies it to every cell of the full-precision baseline and reports how many
#: it suppressed, so whether any cell is masked is a property of the data rather
#: than an assumption.
PERF_BASELINE_FLOOR = 0.20


def plot_heatmap_publication(collection_name: str) -> list[Path]:
    """Figure 2: the paired QLoRA/Full geometric-mean ratio per (task, model).

    The grid is a ratio, not an absolute difference: a per-cell delta still
    says nothing about the level it sits on. Supplementary Fig. S1 carries the
    absolute scores of both arms, and the largest absolute drops are named in
    this figure's caption, so the ratio can be read against a real scale.
    """
    return _plot_perf_heatmap(collection_name)


def _perf_csv(collection_name: str):
    """The performance aggregate for `collection_name`.

    Prefers `LAST_BLOCK_CSV_NAME`, the last-block aggregate, over the plain
    `PERF_CSV_NAME`. A result CSV can hold several appended run blocks, left
    by a writer that appended rather than overwrote when a run was stopped and
    restarted; the last block is the authoritative one, while the plain
    aggregate picks a block arbitrarily. The two files therefore disagree on
    the cells whose result CSV carries more than one block.

    Falls back to the plain aggregate when a collection carries no last-block
    file, so such collections still render. The fallback is announced on
    stdout, because the two files are not interchangeable.
    """
    stage = stage_dir("finetuning", collection_name)
    corrected = stage / LAST_BLOCK_CSV_NAME
    if corrected.exists():
        return corrected
    legacy = stage / PERF_CSV_NAME
    print(f"[perf] NOTE: no {LAST_BLOCK_CSV_NAME} in {stage}; "
          f"falling back to the UNCORRECTED {legacy.name}")
    return legacy


def _plot_perf_heatmap(collection_name: str) -> Path:
    csv_path = _perf_csv(collection_name)
    df = pd.read_csv(csv_path)

    datasets = list(DATASET_MAP.keys())
    models_flat = [m for _, members in COLUMN_GROUPS for m in members]
    n_ds = len(datasets)
    n_m = len(models_flat)

    ratio_matrix = np.full((n_ds, n_m), np.nan)
    half_matrix = np.full((n_ds, n_m), np.nan)
    # Baseline mean per cell, kept so the floor can be applied and reported.
    baseline_matrix = np.full((n_ds, n_m), np.nan)

    for i, ds in enumerate(datasets):
        for j, m in enumerate(models_flat):
            row = df[(df["dataset_name"] == ds) & (df["model_name"] == m)]
            if row.empty:
                continue
            row = row.iloc[0]
            full_vals = [row["full_seed_1"], row["full_seed_2"], row["full_seed_3"]]
            qlora_vals = [row["qlora_seed_1"], row["qlora_seed_2"], row["qlora_seed_3"]]
            baseline_matrix[i, j] = float(np.mean(full_vals))
            geo_mean, half_width, _, _ = compute_paired_stats(full_vals, qlora_vals)
            ratio_matrix[i, j] = geo_mean
            half_matrix[i, j] = half_width

    # Cells whose baseline is below the floor are not interpretable as
    # a ratio and are masked rather than drawn in a misleading colour.
    below_floor = np.isfinite(baseline_matrix) & (baseline_matrix < PERF_BASELINE_FLOOR)
    if below_floor.any():
        print(f"  [perf-floor] {int(below_floor.sum())} cell(s) below the "
              f"{PERF_BASELINE_FLOOR} baseline floor; suppressed.")
        ratio_matrix[below_floor] = np.nan
        half_matrix[below_floor] = np.nan
    else:
        print(f"  [perf-floor] no cell falls below the {PERF_BASELINE_FLOOR} baseline "
              f"floor (weakest baseline {np.nanmin(baseline_matrix):.3f}).")

    # ── Neutral-band norm: parity (1.0 ± PARITY_BAND) is pure white. Colour
    #    intensity is SYMMETRIC in |ratio − 1| (a 0.04 rise is as dull as a 0.04
    #    drop; only a large drop like 0.42 is fully saturated). The colour bar's
    #    displayed range is the real, possibly-asymmetric data span.
    data_min = float(np.nanmin(ratio_matrix))
    data_max = float(np.nanmax(ratio_matrix))
    centre = 1.0
    # The parity dead-band is a fraction of the ratio scale; in score units the
    # equivalent "indistinguishable" width is one hundredth of a score point,
    # which is finer than the figure prints.
    band = PARITY_BAND
    half = max(centre - data_min, data_max - centre, band + 0.02)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "bwr_custom", [(0, "#d73027"), (0.5, "#ffffff"), (1, "#4575b4")]
    )
    norm = NeutralBandNorm(band=band, vcenter=centre,
                           vmin=centre - half, vmax=centre + half, gamma=0.7)

    # ── Layout constants (extra height/width so the larger labels don't collide)
    cell_w, cell_h = 1.0, 0.85
    gap = 0.02
    fig_w = n_m * cell_w + 3.6
    fig_h = n_ds * cell_h + 4.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_aspect("equal")
    ax.axis("off")

    def cell_xy(r, c):
        return c * (cell_w + gap), -(r * (cell_h + gap))

    # ── Draw cells
    for r in range(n_ds):
        for c in range(n_m):
            val = ratio_matrix[r, c]
            err = half_matrix[r, c]
            x, y = cell_xy(r, c)
            suppressed = bool(below_floor[r, c])
            color = (0.90, 0.90, 0.90) if suppressed else cmap(norm(val))
            rect = mpatches.FancyBboxPatch(
                (x + gap / 2, y + gap / 2), cell_w - gap, cell_h - gap,
                boxstyle="square,pad=0", linewidth=0, facecolor=color,
                hatch="///" if suppressed else None,
                edgecolor="#9a9a9a" if suppressed else "none",
                transform=ax.transData, clip_on=False,
            )
            ax.add_patch(rect)
            cx, cy = x + cell_w / 2, y + cell_h / 2
            if suppressed:
                # The baseline, not the ratio: what the cell shows instead is
                # why its ratio is not shown.
                ax.text(cx, cy, f"base\n{baseline_matrix[r, c]:.2f}",
                        ha="center", va="center", fontsize=FS_ANNOT - 1,
                        color="#555555")
                continue
            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            tc = "white" if lum < 0.55 else "#1a1a1a"
            val_text = f"{val:.2f}"
            ax.text(cx, cy + 0.16, val_text, ha="center", va="center",
                    fontsize=FS_ANNOT, color=tc)
            err_fmt = "±{:.2f}"
            floor_v = 0.01
            err_text = (err_fmt.format(err) if (np.isnan(err) or err >= floor_v)
                        else f"<{floor_v}")
            ax.text(cx, cy - 0.20, err_text, ha="center", va="center",
                    fontsize=FS_ANNOT - 1, color=tc, alpha=0.85)

    # ── Row labels (datasets) with "Secondary\nStructure". Kept so they can be
    #    fitted to their cells AFTER `_fit_canvas` rescales the figure: the text
    #    is sized in points and the cells in data units, so the two only have
    #    their final relative size once the canvas is at its publication width.
    row_label_texts: list = []
    col_label_texts: list = []
    for r, ds in enumerate(datasets):
        x, y = cell_xy(r, 0)
        row_label_texts.append(
            ax.text(x - 0.15, y + cell_h / 2, DISPLAY_DATASETS_PUB[ds],
                    ha="right", va="center", fontsize=FS_TICK,
                    linespacing=0.95))

    # ── Column labels: grouped with family name + bracket (offsets enlarged so
    #    the bigger size/family labels and bracket do not collide)
    bottom_y = cell_xy(n_ds - 1, 0)[1]
    label_y1 = bottom_y - 0.28
    label_y2 = bottom_y - 0.90
    bracket_y = bottom_y - 0.64

    col_idx = 0
    for family_name, members in COLUMN_GROUPS:
        n = len(members)
        for i, m in enumerate(members):
            x, _ = cell_xy(0, col_idx + i)
            cx = x + cell_w / 2
            col_label_texts.append(
                ax.text(cx, label_y1, SIZE_LABELS[m], ha="center", va="top",
                        fontsize=FS_TICK))

        if family_name and n > 1:
            x_left, _ = cell_xy(0, col_idx)
            x_right, _ = cell_xy(0, col_idx + n - 1)
            bracket_left = x_left + cell_w * 0.15
            bracket_right = x_right + cell_w * 0.85
            bracket_mid = (bracket_left + bracket_right) / 2

            ax.plot([bracket_left, bracket_right], [bracket_y, bracket_y],
                    color="#333333", linewidth=1.0, clip_on=False, transform=ax.transData)
            ax.plot([bracket_left, bracket_left], [bracket_y, bracket_y + 0.06],
                    color="#333333", linewidth=1.0, clip_on=False, transform=ax.transData)
            ax.plot([bracket_right, bracket_right], [bracket_y, bracket_y + 0.06],
                    color="#333333", linewidth=1.0, clip_on=False, transform=ax.transData)
            ax.text(bracket_mid, label_y2, family_name, ha="center", va="top",
                    fontsize=FS_TICK)
        col_idx += n

    # ── Colorbar — same height as heatmap grid
    y_top = cell_xy(0, 0)[1] + cell_h
    y_bot = cell_xy(n_ds - 1, 0)[1]
    x_right_edge = cell_xy(0, n_m - 1)[0] + cell_w
    cb_x = x_right_edge + 0.45
    cb_w = 0.30

    # Colour bar displays the REAL data range (rounded to a 0.02 grid); colours
    # within it follow the symmetric-intensity norm.
    cb_lo = float(np.floor(data_min / 0.02) * 0.02) - 0.02
    cb_hi = float(np.ceil(data_max / 0.02) * 0.02) + 0.02
    cb_bounds = np.linspace(cb_lo, cb_hi, 256)
    cax = ax.inset_axes([cb_x, y_bot, cb_w, y_top - y_bot], transform=ax.transData)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
        boundaries=cb_bounds, orientation="vertical",
    )
    # The quantity is QLoRA divided by Full -- `compute_paired_stats` takes
    # the log of (qlora / full). The direction is spelled out on the label so
    # the colour bar cannot be read as its reciprocal.
    cb.set_label("QLoRA Score / Full Score", fontsize=FS_LABEL)
    # Evenly-spaced ticks in value across the real range; step widens for wider
    # ranges so labels stay uncluttered.
    total = cb_hi - cb_lo
    step = 0.02 if total <= 0.16 else (0.05 if total <= 0.4 else 0.1)
    ticks = np.round(np.arange(cb_lo, cb_hi + 1e-9, step), 2)
    cb.set_ticks(ticks.tolist())
    cb.set_ticklabels([f"{t:.2f}×"
                       for t in ticks], fontsize=FS_TICK)

    # ── Manual axis labels (the canvas is axis("off")): "Dataset" vertical to
    #    the left of the dataset row labels, "Model" horizontal below the grouped
    #    column labels. Both centred on the grid extent.
    grid_cx = x_right_edge / 2
    grid_cy = (y_top + y_bot) / 2
    ax.text(-2.15, grid_cy, "Dataset", ha="center", va="center", rotation=90,
            fontsize=FS_LABEL)
    ax.text(grid_cx, bottom_y - 1.50, "Model", ha="center", va="top",
            fontsize=FS_LABEL)

    ax.set_xlim(-2.6, cb_x + cb_w + 0.9)
    ax.set_ylim(y_bot - 1.55, y_top + 0.5)

    _fit_canvas(fig, ax, WIDTH_FULL_IN)

    # Now the canvas is at its final width, shrink any label that does not fit
    # its own cell: "Secondary Structure" wraps to two lines taller than its
    # row, and "ProtBert"/"ProtT5 XL" are wider than one column and collide.
    # The shrink is applied to the WHOLE axis, not only to the label that did
    # not fit: a single small label among full-size ones reads as emphasis.
    _fit_texts_uniformly(row_label_texts, ax, data_span=cell_h * 0.52,
                         vertical=True)
    _fit_texts_uniformly(col_label_texts, ax, data_span=cell_w * 0.94,
                         vertical=False)

    out = _save_dual(fig, collection_name, "ft_perf_heatmap.png",
                     category="ft_perf")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 2.  ESM2-only model-size scatter (6 per-dataset subplots)
# ═══════════════════════════════════════════════════════════════════════════

from _analysis.finetuning_perf_analysis import (
    _data_ylim,
    _fmt_params,
)

_SCATTER_X_TICKS_M = [10, 100, 1_000, 3_000]


def plot_size_scatter_esm2(collection_name: str) -> list[Path]:
    """6 per-dataset subplots (2×3), ESM2 family only.

    Each subplot shows the QLoRA/Full geometric-mean ratio (with 95% CI bars)
    versus model size for the five ESM2 checkpoints (8M→3B), joined by a
    **solid** line. Points, line, and error bars are all the ESM2 family blue.
    A dashed parity line marks ratio = 1.0; y-limits are shared per subplot row.
    """
    csv_path = _perf_csv(collection_name)
    df = pd.read_csv(csv_path)

    datasets = list(DATASET_MAP.keys())
    esm2_models = sorted(
        [m for m in ALL_MODELS if FAMILY_MAP.get(m) == "ESM-2"],
        key=lambda m: MODEL_SIZE_MAP[m],
    )
    xs = [MODEL_SIZE_MAP[m] for m in esm2_models]

    per_ds: dict[str, tuple[list, list, list]] = {}
    for ds in datasets:
        gm_list, lo_list, hi_list = [], [], []
        for m in esm2_models:
            row = df[(df["dataset_name"] == ds) & (df["model_name"] == m)]
            if row.empty:
                gm_list.append(np.nan); lo_list.append(np.nan); hi_list.append(np.nan)
                continue
            row = row.iloc[0]
            fv = np.array([row["full_seed_1"], row["full_seed_2"], row["full_seed_3"]])
            qv = np.array([row["qlora_seed_1"], row["qlora_seed_2"], row["qlora_seed_3"]])
            gm, _, lo, hi = compute_paired_stats(fv, qv)
            gm_list.append(gm); lo_list.append(lo); hi_list.append(hi)
        per_ds[ds] = (gm_list, lo_list, hi_list)

    def _row_ylim(ds_list):
        all_gm, all_lo, all_hi = [], [], []
        for ds in ds_list:
            gm_list, lo_list, hi_list = per_ds[ds]
            all_gm.extend(gm_list); all_lo.extend(lo_list); all_hi.extend(hi_list)
        return _data_ylim(all_gm, all_lo, all_hi)
    row1_ylim = _row_ylim(datasets[:3])
    row2_ylim = _row_ylim(datasets[3:])

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.45),
                             sharex=True, layout="constrained")

    for idx, ds in enumerate(datasets):
        sub_row, sub_col = idx // 3, idx % 3
        ax = axes[sub_row, sub_col]

        gm_list, lo_list, hi_list = per_ds[ds]
        gm = np.array(gm_list, dtype=float)
        lo = np.array(lo_list, dtype=float)
        hi = np.array(hi_list, dtype=float)

        ax.plot(xs, gm, color=ESM2_BLUE, linewidth=1.6, linestyle="-", zorder=2)
        ax.errorbar(xs, gm, yerr=[gm - lo, hi - gm], fmt="o", color=ESM2_BLUE,
                    markersize=5, elinewidth=1.0, capsize=3, zorder=3)

        ax.set_ylim(*(row1_ylim if sub_row == 0 else row2_ylim))
        ax.axhline(y=1.0, color=PARITY_LINE_COLOR, linestyle="--", linewidth=1.0, zorder=1)
        ax.text(0.05, 0.95, DATASET_MAP[ds], transform=ax.transAxes,
                fontsize=FS_ANNOT, fontweight="bold", va="top", ha="left")

        # Log axis ticked at the actual ESM2 sizes, with tight limits so the
        # five points span the full width (no dead space on the left).
        ax.set_xscale("log")
        ax.set_xlim(xs[0] * 0.72, xs[-1] * 1.38)
        ax.set_xticks(xs)
        ax.get_xaxis().set_minor_locator(mticker.NullLocator())
        ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
        if sub_row == 1:
            ax.set_xticklabels([_fmt_params(s) for s in xs],
                               rotation=45, ha="right", fontsize=FS_TICK)

        if sub_col != 0:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", labelsize=FS_TICK)

    # Single shared axis labels centred on the SUBPLOTS themselves (a group axes
    # spanning the grid CELLS), not on the full figure width/height — the latter
    # would shift them off-centre by the left/bottom tick-label margins.
    gs = axes[0, 0].get_gridspec()
    shared = _blank_span_axes(fig, gs[:, :])
    shared.set_xlabel("Model Parameters", fontsize=FS_LABEL, labelpad=30)
    shared.set_ylabel("QLoRA / Full Ratio", fontsize=FS_LABEL, labelpad=22)

    # Fig. 3's caption defines no panels: the six axes are one captioned
    # object separated by dataset title. No letters.
    out = _save_dual(fig, collection_name, "ft_perf_model_size_esm2.png",
                     category="ft_perf")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 2b.  ft_perf barplots — per-dataset Full vs QLoRA bars + paired-ratio overlay
# ═══════════════════════════════════════════════════════════════════════════

def plot_perf_barplots(collection_name: str) -> list[Path]:
    """Per-dataset grouped bar chart (one stacked panel per dataset).

    Each panel shows the mean Full and QLoRA raw scores (±SD across the three
    seeds) as paired bars, with the paired QLoRA/Full geometric-mean ratio
    (95% CI) overlaid as points on the same axis and a dashed parity line at
    1.0. Publication port of `finetuning_perf_analysis.plot_barplots`: full text
    width, the shared POINT font hierarchy, constrained layout, and exact-size
    dual SVG+PNG export into `ft_perf/` (→ `ft_perf_barplots.*`). Models run in
    the family-grouped COLUMN_GROUPS order and use the same intra-family x-axis
    labelling as the heatmap: horizontal size-only labels per checkpoint with a
    family bracket + name below each multi-checkpoint family (singletons keep
    their full name), all via SIZE_LABELS.
    """
    csv_path = _perf_csv(collection_name)
    df = pd.read_csv(csv_path)

    datasets = list(DATASET_MAP.keys())
    models = [m for _, members in COLUMN_GROUPS for m in members]
    n_ds = len(datasets)
    n_m = len(models)

    fig, axes = plt.subplots(
        n_ds, 1, figsize=(WIDTH_FULL_IN, min(WIDTH_FULL_IN * 1.5, 9.0)),
        sharex=True, layout="constrained",
    )
    x = np.arange(n_m)
    bar_width = 0.38
    half_gap = 0.02
    legend_handles = None

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        full_means, full_sds = [], []
        qlora_means, qlora_sds = [], []
        geo_means, lower_cis, upper_cis = [], [], []

        for m in models:
            r = df[(df["dataset_name"] == ds) & (df["model_name"] == m)]
            if r.empty:
                for lst in (full_means, full_sds, qlora_means, qlora_sds,
                            geo_means, lower_cis, upper_cis):
                    lst.append(np.nan)
                continue
            r = r.iloc[0]
            full_vals = np.array([r["full_seed_1"], r["full_seed_2"], r["full_seed_3"]])
            qlora_vals = np.array([r["qlora_seed_1"], r["qlora_seed_2"], r["qlora_seed_3"]])

            full_means.append(np.mean(full_vals)); full_sds.append(np.std(full_vals, ddof=1))
            qlora_means.append(np.mean(qlora_vals)); qlora_sds.append(np.std(qlora_vals, ddof=1))

            geo_mean, _, lo, hi = compute_paired_stats(full_vals, qlora_vals)
            geo_means.append(geo_mean); lower_cis.append(lo); upper_cis.append(hi)

        full_means = np.array(full_means); full_sds = np.array(full_sds)
        qlora_means = np.array(qlora_means); qlora_sds = np.array(qlora_sds)
        geo_means = np.array(geo_means); lower_cis = np.array(lower_cis); upper_cis = np.array(upper_cis)

        b1 = ax.bar(x - bar_width / 2 - half_gap, full_means, bar_width,
                    yerr=full_sds, color=FULL_COLOR, capsize=2, label="Full",
                    error_kw={"elinewidth": 0.8, "ecolor": "black", "alpha": 0.6})
        b2 = ax.bar(x + bar_width / 2 + half_gap, qlora_means, bar_width,
                    yerr=qlora_sds, color=QLORA_COLOR, capsize=2, label="QLoRA",
                    error_kw={"elinewidth": 0.8, "ecolor": "black", "alpha": 0.6})
        ax.axhline(y=1.0, color=PARITY_LINE_COLOR, linestyle="--", linewidth=1.0, zorder=2)

        y_err_lo = geo_means - lower_cis
        y_err_hi = upper_cis - geo_means
        eb = ax.errorbar(x, geo_means, yerr=[y_err_lo, y_err_hi], fmt="o",
                         color="#000", markersize=3, elinewidth=1.0,
                         capsize=2, zorder=5, label="QLoRA/Full ratio (95% CI)")

        y_max = max(1.1, float(np.nanmax(upper_cis)) + 0.05)
        ax.set_ylim(0, y_max)
        ylabel = "Accuracy" if ds in ACCURACY_DATASETS else "SpearmanR"
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        ax.set_title(DATASET_MAP[ds], fontsize=FS_TITLE, pad=3)
        ax.tick_params(axis="y", labelsize=FS_TICK)

        if legend_handles is None:
            legend_handles = [b1, b2, eb]

    # ── X labels: same intra-family grouping as the heatmap columns. Every
    #    column gets its SIZE_LABELS entry (size-only for multi-checkpoint
    #    families, full name for singletons), drawn HORIZONTAL; multi-member
    #    families additionally get a bracket + family name below the size labels.
    ax_b = axes[-1]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SIZE_LABELS[m] for m in models],
                         rotation=0, ha="center", fontsize=FS_TICK)
    # Reserve vertical room below the size labels for the family brackets/names
    # (constrained layout accounts for the padded, otherwise-blank xlabel).
    ax_b.set_xlabel("Model", labelpad=20)

    # Blended transform: x in data units (bar positions), y in axes fraction so
    # the bracket sits a fixed distance below the axis regardless of data scale.
    trans = ax_b.get_xaxis_transform()
    bracket_y, tick_up, family_y = -0.23, 0.03, -0.27
    col_idx = 0
    for family_name, members in COLUMN_GROUPS:
        n = len(members)
        if family_name and n > 1:
            left, right = col_idx - 0.3, col_idx + n - 1 + 0.3
            mid = 0.5 * (left + right)
            ax_b.plot([left, right], [bracket_y, bracket_y], transform=trans,
                      color="#333333", linewidth=1.0, clip_on=False)
            ax_b.plot([left, left], [bracket_y, bracket_y + tick_up], transform=trans,
                      color="#333333", linewidth=1.0, clip_on=False)
            ax_b.plot([right, right], [bracket_y, bracket_y + tick_up], transform=trans,
                      color="#333333", linewidth=1.0, clip_on=False)
            ax_b.text(mid, family_y, family_name, transform=trans,
                      ha="center", va="top", fontsize=FS_TICK, clip_on=False)
        col_idx += n

    fig.legend(handles=legend_handles,
               labels=["Full", "QLoRA", "QLoRA/Full ratio (95% CI)"],
               loc="outside upper center", ncol=3, fontsize=FS_LEGEND, frameon=False)

    # (a)-(f), one per dataset panel, in DATASET_MAP order.
    # Fig. S1's caption defines no panels; the axes are per-dataset facets.
    out = _save_dual(fig, collection_name, "ft_perf_barplots.png", category="ft_perf")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Shared-label helper: one axis label centred on a group of subplots
# ═══════════════════════════════════════════════════════════════════════════

def _blank_span_axes(fig, subplotspec):
    """Add an invisible axes over `subplotspec` (which may span several grid
    cells) for hosting a SINGLE shared axis label/title centred on just those
    subplots. Frame, patch, ticks and spines are all hidden, so only the
    xlabel / ylabel / title set on the returned axes ever render — and because
    the axes spans exactly the subplot CELLS, those labels centre on the plots
    themselves (decorations like row/col tick labels sit outside the cells and
    don't shift the centring)."""
    a = fig.add_subplot(subplotspec, frameon=False)
    a.set_xticks([])
    a.set_yticks([])
    for spine in a.spines.values():
        spine.set_visible(False)
    a.patch.set_visible(False)
    return a


# ═══════════════════════════════════════════════════════════════════════════
# Reusable horizontal heatmap combine utility
# ═══════════════════════════════════════════════════════════════════════════

def combine_heatmaps_horizontal(
    panels: list[dict],
    out_path: Path,
    *,
    share_y: bool = True,
    share_legend: bool = True,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cbar_label: str = "Value",
    suptitle: str | None = None,
    shared_xlabel: bool = False,
    ylabel: str | None = None,
) -> Path:
    """Combine multiple depth-heatmap panels side by side.

    Each panel dict has:
      summary: dict loaded from NPY {key: {"depths": [...], "mean": [...]}}
      keys: list of row keys (model or dataset keys) in order
      labels: list of display labels for rows
      title: panel title
      brackets: optional [(family_name, start_idx, count), …] to draw vertical
        family brackets left of the row labels (only on the y-labelled panel).

    `shared_xlabel`: draw ONE "Normalized Depth" label centred under the panels
    (not per panel, and excluding the colorbar column) instead of one each.
    `ylabel`: if given, a y-axis label on the left panel (outside its row labels /
    family brackets).
    """
    n_panels = len(panels)

    # Build heatmap matrices — derive grid from data
    matrices = []
    n_rows_list = []
    grid = None
    for p in panels:
        g, H = _summary_to_matrix(p["summary"], p["keys"])
        matrices.append(H)
        n_rows_list.append(H.shape[0])
        if grid is None:
            grid = g

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                              0.5 * (grid[:-1] + grid[1:]),
                              [grid[-1] + 0.5 * dx]))

    # Verify shared y-axis compatibility
    if share_y:
        assert all(n == n_rows_list[0] for n in n_rows_list), \
            f"Row counts differ: {n_rows_list}; cannot share y-axis"

    max_rows = max(n_rows_list)

    # Family brackets (if any) are drawn per-group left of the labelled panel's
    # row labels; the wide singleton labels already reserve enough left margin.
    bracket_spec = next((p.get("brackets") for p in panels if p.get("brackets")), None)

    # A thin spacer column between adjacent data panels: constrained layout
    # packs them tight otherwise.
    width_ratios: list[float] = []
    for i in range(n_panels):
        if i:
            width_ratios.append(0.10)
        width_ratios.append(1.0)
    if share_legend:
        width_ratios.append(0.045)

    # Width is the fixed full text column.
    fig, axes = plt.subplots(
        1, len(width_ratios),
        figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.5),
        gridspec_kw={"width_ratios": width_ratios},
        squeeze=False, layout="constrained",
    )
    #: Column index of each data panel, skipping the spacer columns.
    panel_cols = [2 * i for i in range(n_panels)]
    for i in range(n_panels - 1):
        axes[0, 2 * i + 1].set_visible(False)

    last_pc = None
    for p_idx, (panel, H) in enumerate(zip(panels, matrices)):
        ax = axes[0, panel_cols[p_idx]]
        M = H.shape[0]
        H_masked = np.ma.array(H, mask=~np.isfinite(H))
        y_edges = np.arange(0, M + 1, 1.0)
        pc = ax.pcolormesh(x_edges, y_edges, H_masked, vmin=vmin, vmax=vmax, shading="flat")
        pc.cmap.set_bad(color="#e6e6e6")
        ax.set_ylim(0, M)
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_xticks([0, 0.5, 1.0])
        if not shared_xlabel:
            ax.set_xlabel("Normalized Depth", fontsize=FS_LABEL)
        ax.set_title(panel["title"], fontsize=FS_TITLE, pad=6)
        last_pc = pc

        if p_idx == 0 or not share_y:
            ax.set_yticks(np.arange(M) + 0.5)
            ax.set_yticklabels(panel["labels"], fontsize=FS_TICK)
        else:
            ax.set_yticks([])

        if not share_legend:
            cb = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02)
            cb.set_label(cbar_label, fontsize=FS_LABEL)
            cb.ax.tick_params(labelsize=FS_TICK)

    if shared_xlabel:
        gs = axes[0, 0].get_gridspec()
        span = _blank_span_axes(fig, gs[0, 0:panel_cols[-1] + 1])
        span.set_xlabel("Normalized Depth", fontsize=FS_LABEL, labelpad=18)

    # The axis label is set BEFORE the brackets, because `_draw_row_brackets`
    # pads it to clear the column it is about to draw.
    if ylabel:
        axes[0, 0].set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=5)
    _pending_brackets = (axes[0, 0], bracket_spec)

    if share_legend and last_pc is not None:
        cax = axes[0, -1]
        cb = fig.colorbar(last_pc, cax=cax)
        cb.set_label(cbar_label, fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_TICK)

    if suptitle:
        fig.suptitle(suptitle, fontsize=FS_SUPTITLE)

    # (a), (b), ... over the DATA panels only -- the last column is the shared
    # colour bar when `share_legend`, and a letter on it would number a legend.
    _panel_labels([axes[0, c] for c in panel_cols], dx=-22)
    if _pending_brackets[1] is not None:
        _draw_row_brackets(*_pending_brackets)

    for ext in PUB_FORMATS:
        p = out_path.with_suffix(ext)
        fig.savefig(p)
        print(f"Saved → {p}")
    plt.close(fig)
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Combined CKA similarity heatmap
# ═══════════════════════════════════════════════════════════════════════════

def plot_cka_combined(collection_name: str) -> Path:
    """Left: full_qlora models_by_depth. Right: ESM-2 8M (top) + ESM-2 3B
    (bottom) stacked, sharing bottom x-axis. Single legend on right."""
    sum_dir = _rep_summary_dir(collection_name)

    # Left panel data
    main_summary = _load_npy_summary(collection_name, "full_qlora_cka_depth_mean_std.npy")
    model_keys, model_labels, model_brackets = _grouped_row_layout(
        [m for m in MODEL_MAP if m in main_summary])

    # Right panel data
    ds_8m = _load_npy_summary(collection_name,
        "full_qlora_cka_heatmap_esm2_t6_8m_datasets_by_depth_mean_std.npy")
    ds_3b = _load_npy_summary(collection_name,
        "full_qlora_cka_heatmap_esm2_t36_3b_datasets_by_depth_mean_std.npy")
    ds_keys = [d for d in DATASET_MAP if d in ds_8m]
    ds_labels = [DISPLAY_DATASETS_ONELINE.get(d, DATASET_MAP.get(d, d)) for d in ds_keys]

    grid, H_main = _summary_to_matrix(main_summary, model_keys)
    _, H_8m = _summary_to_matrix(ds_8m, ds_keys)
    _, H_3b = _summary_to_matrix(ds_3b, ds_keys)

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                              0.5 * (grid[:-1] + grid[1:]),
                              [grid[-1] + 0.5 * dx]))

    n_models = len(model_keys)
    n_ds = len(ds_keys)

    # Layout: left wide panel (models) + right column (8M top, 3B bottom) +
    # colorbar. Full text width.
    #
    # The VERTICAL gap between the two stacked right panels (ESM-2 8M / 3B) is
    # the constrained-layout engine's `hspace` (fraction of a panel's height
    # between rows) — NOT the GridSpec's hspace, which constrained layout
    # ignores. It is set explicitly below to tighten the gap. The lower panel's
    # title ("ESM-2 3B") still sets a floor on the visible gap, so the tightest
    # this goes is roughly one title-height.
    fig = plt.figure(figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.5),
                     layout="constrained")
    fig.get_layout_engine().set(hspace=0)
    gs = fig.add_gridspec(2, 4, width_ratios=[2.0, 0.1, 1.3, 0.06])

    # Left panel (spans both rows)
    ax_left = fig.add_subplot(gs[:, 0])
    y_edges_main = np.arange(0, n_models + 1, 1.0)
    H_main_m = np.ma.array(H_main, mask=~np.isfinite(H_main))
    pc = ax_left.pcolormesh(x_edges, y_edges_main, H_main_m, vmin=0.0, vmax=1.0, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax_left.set_ylim(0, n_models)
    ax_left.set_xlim(x_edges[0], x_edges[-1])
    ax_left.set_yticks(np.arange(n_models) + 0.5)
    ax_left.set_yticklabels(model_labels, fontsize=FS_TICK)
    ax_left.set_xticks([0, 0.5, 1.0])
    ax_left.set_xlabel("Normalized Depth", fontsize=FS_LABEL)
    ax_left.set_title("Mean CKA across models", fontsize=FS_TITLE, pad=6)
    # "Model" outside the row labels; extra pad clears the family brackets (drawn
    # manually with a wider pad here, so not measured by constrained layout).
    ax_left.set_ylabel("Model", fontsize=FS_LABEL, labelpad=10)

    # Right top: ESM-2 8M
    ax_rt = fig.add_subplot(gs[0, 2])
    y_edges_ds = np.arange(0, n_ds + 1, 1.0)
    H_8m_m = np.ma.array(H_8m, mask=~np.isfinite(H_8m))
    ax_rt.pcolormesh(x_edges, y_edges_ds, H_8m_m, vmin=0.0, vmax=1.0, shading="flat")
    ax_rt.set_ylim(0, n_ds)
    ax_rt.set_xlim(x_edges[0], x_edges[-1])
    ax_rt.set_yticks(np.arange(n_ds) + 0.5)
    ax_rt.set_yticklabels(ds_labels, fontsize=FS_TICK)
    ax_rt.set_ylabel("Dataset", fontsize=FS_LABEL)
    ax_rt.set_xticks([0, 0.5, 1.0])
    ax_rt.set_xticklabels([])
    ax_rt.set_title(MODEL_MAP["esm2_t6_8m"], fontsize=FS_TITLE, pad=6)

    # Right bottom: ESM-2 3B
    ax_rb = fig.add_subplot(gs[1, 2])
    H_3b_m = np.ma.array(H_3b, mask=~np.isfinite(H_3b))
    ax_rb.pcolormesh(x_edges, y_edges_ds, H_3b_m, vmin=0.0, vmax=1.0, shading="flat")
    ax_rb.set_ylim(0, n_ds)
    ax_rb.set_xlim(x_edges[0], x_edges[-1])
    ax_rb.set_yticks(np.arange(n_ds) + 0.5)
    ax_rb.set_yticklabels(ds_labels, fontsize=FS_TICK)
    ax_rb.set_ylabel("Dataset", fontsize=FS_LABEL)
    ax_rb.set_xticks([0, 0.5, 1.0])
    ax_rb.set_xlabel("Normalized Depth", fontsize=FS_LABEL)
    ax_rb.set_title(MODEL_MAP["esm2_t36_3b"], fontsize=FS_TITLE, pad=6)

    # Single colorbar on the right
    cax = fig.add_subplot(gs[:, 3])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("Mean CKA (QLoRA vs. Full)", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK)

    # Fig. 4: "a Mean CKA ... b Dataset-specific CKA profiles for ESM-2 8M
    # and 3B". Panel b is BOTH right-hand axes, so it takes one letter on the
    # first of them; the two are told apart by their own titles.
    # "Secondary Structure" wraps to two lines taller than its row in the two
    # short right-hand panels, crowding "GB1" and "Stability".
    for _a in (ax_rt, ax_rb):
        _fit_ticklabels(_a, "y")

    _panel_labels([ax_left, ax_rt], dx=-30)
    _draw_row_brackets(ax_left, model_brackets)

    out = _pub_dir(collection_name) / "ft_rep_cka_combined.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Probe heatmaps: full + QLoRA−Full contrast, and base + QLoRA
# ═══════════════════════════════════════════════════════════════════════════

# Diverging map for the QLoRA − Full contrast: red (QLoRA worse) → white
# (parity) → blue (QLoRA better), matching the ft_perf ratio heatmap convention.
_CONTRAST_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "contrast_bwr", [(0, "#d73027"), (0.5, "#ffffff"), (1, "#4575b4")]
)


def _probe_grid_edges(summary: dict, keys: list[str]):
    """Return (x_edges, H) for a depth-probe summary over `keys`."""
    grid, H = _summary_to_matrix(summary, keys)
    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                              0.5 * (grid[:-1] + grid[1:]),
                              [grid[-1] + 0.5 * dx]))
    return x_edges, H


def _draw_probe_panel(ax, x_edges, H, labels, title, *, cmap, vmin, vmax, show_y=True):
    """Render one depth-probe heatmap panel; returns the QuadMesh."""
    M = H.shape[0]
    H_m = np.ma.array(H, mask=~np.isfinite(H))
    y_edges = np.arange(0, M + 1, 1.0)
    pc = ax.pcolormesh(x_edges, y_edges, H_m, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, M)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Normalized Depth", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE, pad=6)
    if show_y:
        ax.set_yticks(np.arange(M) + 0.5)
        ax.set_yticklabels(labels, fontsize=FS_TICK)
    else:
        ax.set_yticks([])
    return pc


def _draw_depth_heatmap_panel(ax, x_edges, H, *, labels=None, title,
                              show_x=True, show_y=True, xlabel="Normalized Depth",
                              cmap=None, vmin=0.0, vmax=1.0):
    """Render one depth heatmap panel (rows = models/datasets, x = normalized
    depth) with independent control of whether the x-axis tick labels and the
    y-axis row labels are shown — so the panel composes into a multi-block
    figure where only the outer edges carry axis decorations. `show_x` toggles
    the x tick labels; `xlabel` is the per-panel axis label (pass ``None`` to
    suppress it, e.g. when a single shared label is drawn across several
    panels). Returns the QuadMesh (for a shared colorbar)."""
    M = H.shape[0]
    H_m = np.ma.array(H, mask=~np.isfinite(H))
    y_edges = np.arange(0, M + 1, 1.0)
    pc = ax.pcolormesh(x_edges, y_edges, H_m, cmap=cmap, vmin=vmin, vmax=vmax,
                       shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, M)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_title(title, fontsize=FS_TITLE, pad=5)
    if not show_x:
        ax.set_xticklabels([])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    if show_y:
        ax.set_yticks(np.arange(M) + 0.5)
        ax.set_yticklabels(labels, fontsize=FS_TICK)
    else:
        ax.set_yticks([])
    return pc


def _save_probe_contrast_standalone(collection_name, x_edges, contrast, labels, vext) -> Path:
    """Standalone individual QLoRA − Full contrast heatmap → ft_rep/."""
    n = contrast.shape[0]
    fig, ax = plt.subplots(figsize=(WIDTH_FULL_IN, min(0.30 * n + 1.1, 9.0)),
                           layout="constrained")
    pc = _draw_probe_panel(ax, x_edges, contrast, labels,
                           "kNN Task Probe: QLoRA − Full (Δ)",
                           cmap=_CONTRAST_CMAP, vmin=-vext, vmax=vext, show_y=True)
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Δ Probe Score (QLoRA − Full)", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK)
    figures_dir("ft_rep", collection_name).mkdir(parents=True, exist_ok=True)
    out = fig_path("ft_rep", "qlora_full_contrast.png", collection_name)
    for ext in PUB_FORMATS:
        fig.savefig(Path(out).with_suffix(ext))
        print(f"Saved → {Path(out).with_suffix(ext)}")
    plt.close(fig)
    return out


def plot_probe_full_contrast_combined(collection_name: str) -> list[Path]:
    """Left: full kNN task-probe heatmap. Right: QLoRA − Full contrast heatmap
    (diverging, centred at 0) so the sign and magnitude of QLoRA's deviation
    from full fine-tuning is directly legible. Also emits the standalone
    contrast heatmap individually into ft_rep/."""
    full_sum = _load_npy_summary(collection_name, "full_probe_depth_mean_std.npy")
    qlora_sum = _load_npy_summary(collection_name, "qlora_probe_depth_mean_std.npy")

    model_keys, row_labels, brackets = _grouped_row_layout(
        [m for m in MODEL_MAP if m in full_sum])
    # Full display names (in the same grouped order) for the standalone contrast
    # figure, which keeps un-abbreviated row labels and no bracket.
    model_labels = [MODEL_MAP.get(m, m) for m in model_keys]

    x_edges, H_full = _probe_grid_edges(full_sum, model_keys)
    _, H_qlora = _probe_grid_edges(qlora_sum, model_keys)
    contrast = H_qlora - H_full

    finite = contrast[np.isfinite(contrast)]
    vext = max(float(np.max(np.abs(finite))) if finite.size else 0.1, 1e-3)

    # Columns: full panel, its colorbar, a thin spacer, the contrast panel, its
    # colorbar. Explicit colorbar columns keep the two panels close instead of
    # separated by a wide colorbar-stealing gap. Family brackets are drawn
    # per-group left of the full panel's row labels.
    n_models = len(model_keys)
    fig, axes = plt.subplots(
        1, 5, figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.5),
        gridspec_kw={"width_ratios": [1.0, 0.045, 0.03, 1.0, 0.045]},
        squeeze=True, layout="constrained",
    )
    ax_full, cax_full, spacer, ax_con, cax_con = axes
    spacer.set_visible(False)

    pc_full = _draw_probe_panel(ax_full, x_edges, H_full, row_labels,
                                "kNN Task Probe (Full FT)",
                                cmap="viridis", vmin=0.0, vmax=1.0, show_y=True)
    # "Model" outside the row labels; extra pad clears the family brackets.
    ax_full.set_ylabel("Model", fontsize=FS_LABEL, labelpad=10)
    cb_full = fig.colorbar(pc_full, cax=cax_full)
    cb_full.set_label("Mean Probe Score", fontsize=FS_LABEL)
    cb_full.ax.tick_params(labelsize=FS_TICK)

    pc_con = _draw_probe_panel(ax_con, x_edges, contrast, model_labels,
                               "QLoRA − Full (Δ Probe)",
                               cmap=_CONTRAST_CMAP, vmin=-vext, vmax=vext, show_y=False)
    cb_con = fig.colorbar(pc_con, cax=cax_con)
    cb_con.set_label("Δ Probe Score (QLoRA − Full)", fontsize=FS_LABEL)
    cb_con.ax.tick_params(labelsize=FS_TICK)

    _panel_labels([ax_full, ax_con], dx=-26)
    _draw_row_brackets(ax_full, brackets)

    out = _save_dual(fig, collection_name,
                     "ft_rep_full_qlora_full_contrast_combined.png")
    plt.close(fig)

    _save_probe_contrast_standalone(collection_name, x_edges, contrast, model_labels, vext)
    return out


def plot_probe_base_qlora_4panel_combined(collection_name: str) -> Path:
    """Merge of the two probe figures into one stacked figure sharing a single
    colorbar:

      • TOP — base (pre-finetune) and QLoRA kNN task-probe heatmaps, models by
        Normalized Depth, side by side (family brackets on the base panel).
      • BOTTOM — the 2×2 ESM-2 8M/3B × Full/QLoRA datasets-by-depth panels.

    Both blocks use the identical [0, 1] "Mean Probe Score" viridis scale, so a
    single colorbar aligned with the top pair serves the whole figure; the lower
    4-panel carries no legend of its own. All six panels live in ONE gridspec so
    constrained layout snaps their two data columns onto a shared alignment grid
    (left/right edges line up across every row); a thin empty spacer row sets the
    gap between the top pair and the 2×2 below, and the far-right column is a
    dedicated gutter holding just the colorbar.
    """
    # ── Top block: base + QLoRA, models by depth ──
    base_sum = _load_npy_summary(collection_name, "base_probe_depth_mean_std.npy")
    qlora_sum = _load_npy_summary(collection_name, "qlora_probe_depth_mean_std.npy")
    model_keys, model_labels, brackets = _grouped_row_layout(
        [m for m in MODEL_MAP if m in base_sum])
    x_edges, H_base = _probe_grid_edges(base_sum, model_keys)
    _, H_qlora = _probe_grid_edges(qlora_sum, model_keys)
    n_models = len(model_keys)

    # ── Bottom block: ESM-2 8M/3B × Full/QLoRA, datasets by depth ──
    ds_keys = list(DATASET_MAP.keys())
    esm2_8m, esm2_3b = MODEL_MAP["esm2_t6_8m"], MODEL_MAP["esm2_t36_3b"]
    panel_specs = [
        ("full_probe_heatmap_esm2_t6_8m_datasets_by_depth_mean_std.npy", f"Full {esm2_8m}"),
        ("full_probe_heatmap_esm2_t36_3b_datasets_by_depth_mean_std.npy", f"Full {esm2_3b}"),
        ("qlora_probe_heatmap_esm2_t6_8m_datasets_by_depth_mean_std.npy", f"QLoRA {esm2_8m}"),
        ("qlora_probe_heatmap_esm2_t36_3b_datasets_by_depth_mean_std.npy", f"QLoRA {esm2_3b}"),
    ]
    bottom_panels = []
    for npy_name, title in panel_specs:
        summary = _load_npy_summary(collection_name, npy_name)
        valid_keys = [d for d in ds_keys if d in summary]
        valid_labels = [DISPLAY_DATASETS_PUB.get(d, DATASET_MAP.get(d, d)) for d in valid_keys]
        _, H = _probe_grid_edges(summary, valid_keys)
        bottom_panels.append((H, valid_labels, title))

    # ── Layout: ONE 4-row × 3-col gridspec for the whole figure so constrained
    #    layout aligns the two data columns across every row. Row 0 = top pair;
    #    row 1 = empty spacer (the block gap); rows 2–3 = the 2×2. Column 2 is
    #    the colorbar gutter. Row height ratios ≈ each block's row count (top =
    #    n_models model rows; each bottom panel = 6 dataset rows) so heatmap
    #    cells stay a similar height across blocks; `spacer_h` sizes the gap.
    spacer_h = 1.3
    fig = plt.figure(figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 1.2),
                     layout="constrained")
    gs = fig.add_gridspec(
        4, 3,
        width_ratios=[1.0, 1.0, 0.05],
        height_ratios=[n_models, spacer_h, 6, 6],
        wspace=0.01, hspace=0.02,
    )

    # Top pair (row 0): models by depth. Titles are just Base / QLoRA — the
    # caption establishes that every panel is a kNN task probe.
    # Per-panel x labels are suppressed (xlabel=None); each block gets ONE shared
    # "Normalized Depth" label spanning its two data columns (added below).
    ax_base = fig.add_subplot(gs[0, 0])
    _draw_depth_heatmap_panel(ax_base, x_edges, H_base, labels=model_labels,
                              title="Base", show_x=True, show_y=True, xlabel=None)
    # "Model" for the top block; extra pad clears the family brackets.
    ax_base.set_ylabel("Model", fontsize=FS_LABEL, labelpad=10)
    ax_qlora = fig.add_subplot(gs[0, 1])
    pc = _draw_depth_heatmap_panel(ax_qlora, x_edges, H_qlora, title="QLoRA",
                                   show_x=True, show_y=False, xlabel=None)

    # Bottom 2×2 (rows 2–3; row 1 is the spacer): datasets by depth. Each left
    # column panel gets its own "Dataset" y-axis label (one per bottom row).
    bottom_cells = [(2, 0), (2, 1), (3, 0), (3, 1)]
    bottom_axes = []
    for (H, labels, title), (gr, gc) in zip(bottom_panels, bottom_cells):
        ax = fig.add_subplot(gs[gr, gc])
        bottom_axes.append(ax)
        _draw_depth_heatmap_panel(ax, x_edges, H, labels=labels, title=title,
                                  show_x=(gr == 3), show_y=(gc == 0), xlabel=None)
        if gc == 0:
            ax.set_ylabel("Dataset", fontsize=FS_LABEL)

    # Single shared colorbar in the far-right gutter, aligned with the top pair.
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("Mean Probe Score", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK)

    # One shared "Normalized Depth" label for the top pair, another for the
    # bottom 2×2 — each centred on its block's two data columns.
    _blank_span_axes(fig, gs[0, 0:2]).set_xlabel(
        "Normalized Depth", fontsize=FS_LABEL, labelpad=18)
    _blank_span_axes(fig, gs[2:4, 0:2]).set_xlabel(
        "Normalized Depth", fontsize=FS_LABEL, labelpad=18)

    # (a) Base, (b) QLoRA, then the 2x2 dataset block in reading order.
    # Fig. S3: "a Mean kNN probe scores ... for pretrained base models and
    # QLoRA fine-tuned models. b Dataset-specific ...". Panel a is the whole
    # top row and panel b the whole bottom row; one letter each.
    _panel_labels([ax_base] + bottom_axes[:1], dx=-26, align_x=[(0, 1)])

    # Family brackets last: they measure realised tick-label pixel positions, so
    # draw after the colorbar + shared labels are added and the layout is final.
    _draw_row_brackets(ax_base, brackets)

    out = _pub_dir(collection_name) / "ft_rep_probe_base_qlora_4panel_combined.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Unconditional characteristics profile plot
# ═══════════════════════════════════════════════════════════════════════════

PROFILE_METRICS = [
    ("foldseek_passed", "FS Pass Rate"),
    ("avg_lddt",        "FS LDDT"),
    ("avg_alntmscore",  "FS Align Score"),
    ("avg_prob",        "FS Homology"),
    ("boltz_avg_plddt", "Boltz2 pLDDT"),
    ("boltz_avg_ptm",   "Boltz2 pTM"),
    ("avg_disorder",    "Disorder Prob"),
    ("avg_helix",       "Helix Content"),
    ("avg_sheet",       "Sheet Content"),
    ("avg_coil",        "Coil Content"),
]

#: The generation profile's per-model colours. Same rule as MODEL_COLORS: no
#: arm colour is used for a model, because the arm is encoded by line style in
#: this figure and blue/green already mean full/4-bit elsewhere.
PROFILE_COLORS = {
    "prollama":    "#e07b54",  # orange
    "protgpt2":    "#2a9d8f",  # teal
    "progen2":     "#8c6d31",  # olive
    "proteinglm":  "#c77dba",  # pink
    "esm3":        "#d93025",  # red
}


def _per_seed_means(df, model_name, condition, cols, seeds):
    cond_df = df[(df["model"] == model_name) & (df["type"] == condition)]
    seed_values = []
    for seed in seeds:
        seed_df = cond_df[cond_df["seed"] == seed]
        seed_values.append([seed_df[col].mean() for col in cols])
    return np.array(seed_values, dtype=float)


def _seed_ci_halfwidth(seed_values: np.ndarray, ci: float = 0.95) -> np.ndarray:
    """
    Half-width of the t-interval on a mean over GENERATION SEEDS.

    The replicate here is the seed, not the sequence: the 2,250 sequences from
    one seed share a sampling run, so they are not 2,250 independent
    observations of what the model generates, and resampling over them would
    give an interval roughly an order of magnitude too narrow. The unit is
    therefore the seed, of which there are three, so t_{0.975, df=2} = 4.303
    and the intervals are correspondingly wide. This is the same convention as
    the fine-tuning ratios.

    `seed_values` is (n_seeds, n_metrics); returns one half-width per metric,
    NaN where fewer than two seeds are finite.
    """
    out = np.full(seed_values.shape[1], np.nan)
    for j in range(seed_values.shape[1]):
        col = seed_values[:, j]
        col = col[np.isfinite(col)]
        if col.size < 2:
            continue
        sd = float(np.std(col, ddof=1))
        tcrit = float(stats.t.ppf(0.5 + ci / 2, df=col.size - 1))
        out[j] = tcrit * sd / np.sqrt(col.size)
    return out


def plot_profile(collection_name: str) -> Path:
    from _analysis.gen_analysis import load_summary_results
    output_dir = stage_dir("unconditional", collection_name)
    model_names = list(GENERATIVE_MODELS)
    seeds = SEEDS

    df = load_summary_results(output_dir, model_names, seeds)

    n_metrics = len(PROFILE_METRICS)
    metric_cols = [c for c, _ in PROFILE_METRICS]
    metric_labels = [l for _, l in PROFILE_METRICS]
    x = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.5),
                           layout="constrained")

    for model_name in model_names:
        color = PROFILE_COLORS.get(model_name, "#555555")
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)

        for condition, ls, marker, lw in [("full", "-", "o", 1.2), ("quantized", "dotted", "^", 1.1)]:
            seed_vals = _per_seed_means(df, model_name, condition, metric_cols, seeds)
            mean_vals = np.nanmean(seed_vals, axis=0)
            # Error bars are the 95% t-interval on the mean over generation
            # seeds (see `_seed_ci_halfwidth`), not the spread across them.
            err_vals = _seed_ci_halfwidth(seed_vals)

            label = f"{display_name} {'Full' if condition == 'full' else 'Quant'}"
            ax.errorbar(x, mean_vals, yerr=err_vals, fmt=marker, color=color,
                        linestyle=ls, linewidth=lw, markersize=3.2,
                        markerfacecolor="white" if condition == "full" else color,
                        markeredgecolor=color, markeredgewidth=0.8,
                        capsize=2, elinewidth=0.8, label=label, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=35, ha="right", fontsize=FS_TICK)
    ax.set_xlabel("Characteristic", fontsize=FS_LABEL)
    ax.set_ylabel("Value", fontsize=FS_LABEL)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)

    # ── Single legend with "Model" and "Method" section headers, separated by a
    #    blank row. One legend can't self-overlap, so this is robust to font
    #    size; two separate legends overlap once the fonts grow.
    blank = mlines.Line2D([], [], linestyle="", marker="")
    model_handles, model_labels_list = [], []
    for model_name in model_names:
        color = PROFILE_COLORS.get(model_name, "#555555")
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        model_handles.append(
            mlines.Line2D([], [], color=color, linestyle="-", marker="o",
                          markersize=3.2, markerfacecolor="white",
                          markeredgecolor=color, linewidth=1.2)
        )
        model_labels_list.append(display_name)

    method_handles = [
        mlines.Line2D([], [], color="#555555", linestyle="-", marker="o",
                      markersize=3.2, markerfacecolor="white", markeredgecolor="#555555",
                      linewidth=1.2),
        mlines.Line2D([], [], color="#555555", linestyle="dotted", marker="^",
                      markersize=3.2, markerfacecolor="#555555", markeredgecolor="#555555",
                      linewidth=1.1),
    ]

    handles = [blank] + model_handles + [blank, blank] + method_handles
    labels = ["Model"] + model_labels_list + ["", "Method"] + ["Full", "Quantized"]
    # Figure-level legend with an "outside" loc so constrained layout reserves
    # room for it inside the fixed figure width (nothing is clipped).
    leg = fig.legend(handles, labels, fontsize=FS_LEGEND, frameon=False, ncol=1,
                     loc="outside center right",
                     handletextpad=0.6, labelspacing=0.5)
    leg._legend_box.align = "left"
    # Bold the two section headers (indices 0 and after the Model block + spacer).
    texts = leg.get_texts()
    # for hdr_idx in (0, 1 + len(model_labels_list) + 1):
    #     texts[hdr_idx].set_fontweight("bold")

    out = _pub_dir(collection_name) / "uncon_characteristics_profile.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 6.  KL figures: hexbin shared axes + legend outside
# ═══════════════════════════════════════════════════════════════════════════

from _analysis.kl_analysis_figures import (
    load_kl_data,
    _bootstrap_ci,
    cluster_ids,
    _color_for,
    _hexbin_panel,
)


def plot_kl_hexbin_shared_fixed(collection_name: str) -> Path | None:
    """Hexbin with genuinely shared bottom x-axis and left y-axis labels only."""
    from _analysis.kl_analysis_figures import _hexbin_panel
    from _constants.run_defaults import CAUSAL_MODELS

    output_dir = stage_dir("kl_divergence", collection_name)
    model_names = CAUSAL_MODELS
    seeds = SEEDS
    gridsize = 50

    n_models = len(model_names)
    cols = min(n_models, 2)
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                             figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.9),
                             squeeze=False, layout="constrained")

    dfs = {}
    for model_name in model_names:
        try:
            dfs[model_name] = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue

    if not dfs:
        plt.close(fig)
        print("  No KL data — skipped hexbin_shared_fixed")
        return None

    y_floor = 1e-4
    y_cap = max(float(np.quantile(d["kl_divergence"].values, 0.995)) for d in dfs.values())
    global_ent_max = max(float(np.quantile(d["entropy"].values, 0.995)) for d in dfs.values())

    # Estimate global max count
    global_max_count = 0
    for model_name in model_names:
        if model_name not in dfs:
            continue
        df = dfs[model_name]
        ent, kl = df["entropy"].values, df["kl_divergence"].values
        mask = (ent <= global_ent_max) & (kl >= y_floor) & (kl <= y_cap)
        if mask.sum() == 0:
            continue
        h, _, _ = np.histogram2d(ent[mask], np.log10(kl[mask]), bins=gridsize,
                                 range=[[0, global_ent_max], [np.log10(y_floor), np.log10(y_cap)]])
        if h.size:
            global_max_count = max(global_max_count, int(h.max()))
    vmax_count = global_max_count if global_max_count > 1 else None

    last_hb = None
    for idx, model_name in enumerate(model_names):
        r, c = idx // cols, idx % cols
        ax = axes[r, c]
        if model_name not in dfs:
            ax.set_visible(False)
            continue

        df = dfs[model_name]
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ent, kl = df["entropy"].values, df["kl_divergence"].values

        hb = _hexbin_panel(ax, ent, kl, global_ent_max, y_floor, y_cap, gridsize, vmax_count)
        last_hb = hb
        ax.set_xlim(0, global_ent_max)
        ax.set_ylim(y_floor, y_cap)
        ax.set_title(display_name, fontsize=FS_TITLE)

        # Only bottom row gets x labels
        if r == rows - 1:
            ax.set_xlabel("Reference Entropy (nats)", fontsize=FS_LABEL)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])

        # Only left column gets y labels
        if c == 0:
            ax.set_ylabel("Per-token KL (nats, log)", fontsize=FS_LABEL)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])

    for idx in range(n_models, rows * cols):
        axes[idx // cols, idx % cols].set_visible(False)

    # No caption in the manuscript names panels here (the hexbins reach the
    # paper through Fig. 7c), so nothing to letter.

    if last_hb is not None:
        cb = fig.colorbar(last_hb, ax=axes, location="right", fraction=0.046, pad=0.02)
        cb.set_label("count (log scale)", fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_TICK)

    fig.suptitle("Joint density of per-token entropy and KL divergence",
                 fontsize=FS_SUPTITLE)

    out = _pub_dir(collection_name) / "uncon_kl_div_kl_vs_entropy_hexbin_shared.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


def plot_kl_vs_entropy_legend_outside(collection_name: str) -> Path | None:
    from _constants.run_defaults import CAUSAL_MODELS
    output_dir = stage_dir("kl_divergence", collection_name)
    model_names = CAUSAL_MODELS
    seeds = SEEDS
    n_entropy_bins = 12

    fig, ax = plt.subplots(figsize=(WIDTH_TWO_THIRD_IN, WIDTH_TWO_THIRD_IN * 0.72),
                           layout="constrained")
    plotted = 0
    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        df["entropy_bin"] = pd.cut(df["entropy"], bins=n_entropy_bins)
        df["entropy_bin_mid"] = df["entropy_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)
        grouped = df.groupby("entropy_bin_mid", observed=True)
        bc, mk, cl, ch = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bc.append(float(bin_mid))
            kv = group["kl_divergence"].values
            mk.append(float(np.mean(kv)))
            lo, hi = _bootstrap_ci(kv, clusters=cluster_ids(group))
            cl.append(lo); ch.append(hi)
        bc, mk, cl, ch = [np.array(a) for a in (bc, mk, cl, ch)]
        order = np.argsort(bc)
        ax.plot(bc[order], mk[order], color=color, linewidth=2, label=display_name)
        ax.fill_between(bc[order], cl[order], ch[order], color=color, alpha=0.15)
        plotted += 1

    # Same missing-input contract as the other KL targets: with no model
    # loaded this would otherwise write an empty, legend-less canvas over
    # the published figure and report it as a success.
    if not plotted:
        plt.close(fig)
        print("  No KL data — skipped kl_vs_entropy")
        return None

    ax.set_xlabel("Reference Entropy (full model, nats)", fontsize=FS_LABEL)
    ax.set_ylabel("Mean KL Divergence (nats)", fontsize=FS_LABEL)
    ax.set_title("KL Divergence vs. Reference Entropy", fontsize=FS_TITLE)
    fig.legend(fontsize=FS_LEGEND, loc="outside right upper", frameon=False)
    ax.grid(alpha=0.3)

    out = _pub_dir(collection_name) / "uncon_kl_div_kl_vs_entropy.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


def plot_kl_vs_position_legend_outside(collection_name: str) -> Path | None:
    from _constants.run_defaults import CAUSAL_MODELS
    output_dir = stage_dir("kl_divergence", collection_name)
    model_names = CAUSAL_MODELS
    seeds = SEEDS
    n_position_bins = 30

    fig, ax = plt.subplots(figsize=(WIDTH_TWO_THIRD_IN, WIDTH_TWO_THIRD_IN * 0.72),
                           layout="constrained")
    plotted = 0
    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        pos_bins = np.linspace(0, 1, n_position_bins + 1)
        df["pos_bin"] = pd.cut(df["normalized_position"], bins=pos_bins, include_lowest=True)
        df["pos_bin_mid"] = df["pos_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)
        grouped = df.groupby("pos_bin_mid", observed=True)
        bc, mk, cl, ch = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bc.append(float(bin_mid))
            kv = group["kl_divergence"].values
            mk.append(float(np.mean(kv)))
            lo, hi = _bootstrap_ci(kv, clusters=cluster_ids(group))
            cl.append(lo); ch.append(hi)
        bc, mk, cl, ch = [np.array(a) for a in (bc, mk, cl, ch)]
        order = np.argsort(bc)
        ax.plot(bc[order], mk[order], color=color, linewidth=2, label=display_name)
        ax.fill_between(bc[order], cl[order], ch[order], color=color, alpha=0.15)
        plotted += 1

    # Same missing-input contract as the other KL targets: with no model
    # loaded this would otherwise write an empty, legend-less canvas over
    # the published figure and report it as a success.
    if not plotted:
        plt.close(fig)
        print("  No KL data — skipped kl_vs_position")
        return None

    ax.set_xlabel("Normalized Sequence Position", fontsize=FS_LABEL)
    ax.set_ylabel("Mean KL Divergence (nats)", fontsize=FS_LABEL)
    ax.set_title("KL Divergence vs. Sequence Position", fontsize=FS_TITLE)
    fig.legend(fontsize=FS_LEGEND, loc="outside right upper", frameon=False)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)

    out = _pub_dir(collection_name) / "uncon_kl_div_kl_vs_position.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 6b.  Combined KL figure: entropy + position (left) + hexbin grid (right)
# ═══════════════════════════════════════════════════════════════════════════

_WEDGE_FACE = "#e9e9e9"
_WEDGE_EDGE = "#8a8a8a"
_WEDGE_TEXT = "#333333"


def _add_trend_wedges(ax) -> None:
    """Annotate one hexbin panel with two right-triangle trend wedges, drawn
    just outside the axes in axes-fraction coordinates (clip disabled):

      • Top border — horizontal wedge, right angle on the LEFT (tall→thin,
        L→R), labelled "Confidence": lower reference entropy ⇒ higher model
        confidence along the x-axis.
      • Right side — vertical wedge, right angle at the TOP (wide top→point
        bottom, increasing upward), labelled "Change": higher KL divergence ⇒
        greater change between the two distributions along the y-axis.
    """
    # Top "Confidence" wedge — small gap above the top spine, same thickness
    # as the "Change" wedge. The word is LEFT-ALIGNED at the wide end and sits
    # low in the wedge: centred at 0.15 it runs out past the tapering
    # hypotenuse on the right and past the triangle's left edge.
    top = mpatches.Polygon(
        [(0.0, 1.14), (0.0, 1.03), (1.0, 1.03)],
        closed=True, transform=ax.transAxes, clip_on=False,
        facecolor=_WEDGE_FACE, edgecolor=_WEDGE_EDGE, linewidth=0.8, zorder=5,
    )
    ax.add_patch(top)
    ax.text(0.035, 1.065, "Confidence", transform=ax.transAxes, clip_on=False,
            ha="left", va="center", fontsize=FS_ANNOT - 2,
            color=_WEDGE_TEXT, zorder=6)

    # Right "Change" wedge — small gap right of the axes, before the colorbar.
    right = mpatches.Polygon(
        [(1.04, 1.0), (1.14, 1.0), (1.04, 0.0)],
        closed=True, transform=ax.transAxes, clip_on=False,
        facecolor=_WEDGE_FACE, edgecolor=_WEDGE_EDGE, linewidth=0.8, zorder=5,
    )
    ax.add_patch(right)
    # Top-anchored and set below y=1 so the rotated word runs down into the
    # wide end of the wedge instead of overshooting its top edge.
    ax.text(1.082, 0.97, "Change", transform=ax.transAxes, clip_on=False,
            rotation=90, ha="center", va="top", fontsize=FS_ANNOT - 2,
            color=_WEDGE_TEXT, zorder=6)


def plot_kl_combined(collection_name: str) -> Path | None:
    """Left: KL-vs-entropy (top) + KL-vs-position (bottom) with shared legend.
    Right: 2×2 hexbin grid (full height) with titles in bottom-right of each panel."""
    from _constants.run_defaults import CAUSAL_MODELS

    output_dir = stage_dir("kl_divergence", collection_name)
    model_names = CAUSAL_MODELS
    seeds = SEEDS
    n_entropy_bins = 12
    n_position_bins = 30
    gridsize = 50

    dfs = {}
    for model_name in model_names:
        try:
            dfs[model_name] = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue

    if not dfs:
        plt.close("all")
        print("  No KL data — skipped kl_combined")
        return None

    # ── Figure layout: flat 2×4 grid so all rows share exact same height ──
    n_hex = len(model_names)
    hex_cols = min(n_hex, 2)
    hex_rows = (n_hex + hex_cols - 1) // hex_cols

    fig = plt.figure(figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.62),
                     layout="constrained")
    # Col 3 is an empty spacer so the "Change" trend wedge added to the
    # top-right (ProtGPT2) hexbin sits between that panel and the colorbar.
    gs = fig.add_gridspec(2, 6, width_ratios=[1.0, 0.15, 1.0, 1.0, 0.05, 0.05])

    ax_entropy = fig.add_subplot(gs[1, 0])
    ax_position = fig.add_subplot(gs[0, 0])

    # ── Top-left: KL vs Entropy ──
    for model_name in model_names:
        if model_name not in dfs:
            continue
        df = dfs[model_name].copy()
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        df["entropy_bin"] = pd.cut(df["entropy"], bins=n_entropy_bins)
        df["entropy_bin_mid"] = df["entropy_bin"].apply(
            lambda x: x.mid if pd.notna(x) else np.nan
        )
        grouped = df.groupby("entropy_bin_mid", observed=True)
        bc, mk, cl, ch = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bc.append(float(bin_mid))
            kv = group["kl_divergence"].values
            mk.append(float(np.mean(kv)))
            lo, hi = _bootstrap_ci(kv, clusters=cluster_ids(group))
            cl.append(lo); ch.append(hi)
        bc, mk, cl, ch = [np.array(a) for a in (bc, mk, cl, ch)]
        order = np.argsort(bc)
        ax_entropy.plot(bc[order], mk[order], color=color, linewidth=2, label=display_name)
        ax_entropy.fill_between(bc[order], cl[order], ch[order], color=color, alpha=0.15)

    ax_entropy.set_xlabel("Reference Entropy (full model, nats)", fontsize=FS_LABEL)
    ax_entropy.set_ylabel("Mean KL Divergence (nats)", fontsize=FS_LABEL)
    ax_entropy.grid(alpha=0.3)

    # ── Bottom-left: KL vs Position ──
    for model_name in model_names:
        if model_name not in dfs:
            continue
        df = dfs[model_name].copy()
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        pos_bins = np.linspace(0, 1, n_position_bins + 1)
        df["pos_bin"] = pd.cut(df["normalized_position"], bins=pos_bins, include_lowest=True)
        df["pos_bin_mid"] = df["pos_bin"].apply(
            lambda x: x.mid if pd.notna(x) else np.nan
        )
        grouped = df.groupby("pos_bin_mid", observed=True)
        bc, mk, cl, ch = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bc.append(float(bin_mid))
            kv = group["kl_divergence"].values
            mk.append(float(np.mean(kv)))
            lo, hi = _bootstrap_ci(kv, clusters=cluster_ids(group))
            cl.append(lo); ch.append(hi)
        bc, mk, cl, ch = [np.array(a) for a in (bc, mk, cl, ch)]
        order = np.argsort(bc)
        ax_position.plot(bc[order], mk[order], color=color, linewidth=2, label=display_name)
        ax_position.fill_between(bc[order], cl[order], ch[order], color=color, alpha=0.15)

    ax_position.set_xlabel("Normalized Sequence Position", fontsize=FS_LABEL)
    ax_position.set_ylabel("Mean KL Divergence (nats)", fontsize=FS_LABEL)
    ax_position.grid(alpha=0.3)
    ax_position.set_xlim(0, 1)

    # Shared legend in top-right whitespace of the entropy subplot
    ax_entropy.legend(fontsize=FS_LEGEND, loc="upper right", frameon=True,
                      fancybox=True, framealpha=0.9, edgecolor="#cccccc")

    # ── Right: Hexbin panels ──
    y_floor = 1e-4
    y_cap = max(
        float(np.quantile(d["kl_divergence"].values, 0.995)) for d in dfs.values()
    )
    global_ent_max = max(
        float(np.quantile(d["entropy"].values, 0.995)) for d in dfs.values()
    )

    global_max_count = 0
    for model_name in model_names:
        if model_name not in dfs:
            continue
        df = dfs[model_name]
        ent, kl = df["entropy"].values, df["kl_divergence"].values
        mask = (ent <= global_ent_max) & (kl >= y_floor) & (kl <= y_cap)
        if mask.sum() == 0:
            continue
        h, _, _ = np.histogram2d(
            ent[mask], np.log10(kl[mask]), bins=gridsize,
            range=[[0, global_ent_max], [np.log10(y_floor), np.log10(y_cap)]],
        )
        if h.size:
            global_max_count = max(global_max_count, int(h.max()))
    vmax_count = global_max_count if global_max_count > 1 else None

    last_hb = None
    hex_axes = []
    for idx, model_name in enumerate(model_names):
        r, c = idx // hex_cols, idx % hex_cols
        ax = fig.add_subplot(gs[r, 2 + c])
        if model_name not in dfs:
            ax.set_visible(False)
            continue
        hex_axes.append(ax)

        df = dfs[model_name]
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ent, kl = df["entropy"].values, df["kl_divergence"].values

        hb = _hexbin_panel(ax, ent, kl, global_ent_max, y_floor, y_cap, gridsize, vmax_count)
        last_hb = hb
        ax.set_xlim(0, global_ent_max)
        ax.set_ylim(y_floor, y_cap)

        ax.annotate(
            display_name, xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0, -5), textcoords="offset points",
            fontsize=FS_ANNOT, fontweight="bold", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.5),
        )

        # ProtGPT2 (top-right of the hexbin grid) carries the trend wedges.
        if model_name == "protgpt2":
            _add_trend_wedges(ax)

        # Every hex row keeps its own x tick labels + a shared x-axis label
        # (added per row below), repeated so the top row is labelled too — the
        # taller gap under it (the left stack's two different x-labels) would
        # otherwise leave the top row's axis unlabelled.
        ax.set_xlabel("")

        if c == 0:
            ax.set_ylabel("Per-token KL (nats, log)", fontsize=FS_LABEL)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])

    for idx in range(n_hex, hex_rows * hex_cols):
        r, c = idx // hex_cols, idx % hex_cols
        ax = fig.add_subplot(gs[r, 2 + c])
        ax.set_visible(False)

    # One shared "Reference Entropy (nats)" label centred under each hex row's
    # pair of panels (columns 2–3), repeated for the top and bottom rows.
    for hr in range(hex_rows):
        span = _blank_span_axes(fig, gs[hr, 2:4])
        span.set_xlabel("Reference Entropy (nats)", fontsize=FS_LABEL, labelpad=18)

    if last_hb is not None:
        cbar_ax = fig.add_subplot(gs[:, 4])
        cb = fig.colorbar(last_hb, cax=cbar_ax)
        cb.set_label("Count (log scale)", fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_TICK)

    # (a) position, (b) entropy -- the stacked left column top-to-bottom --
    # then the hexbin panels in reading order. `hex_axes` is collected as the
    # panels are built so a model with no data, whose axes is hidden, does not
    # consume a letter.
    # Fig. 7: "a ... position, b ... entropy, c Joint count density of
    # tokens ...". Panel c spans every hexbin, so only the first is lettered.
    _panel_labels([ax_position, ax_entropy] + hex_axes[:1], dx=-30)

    out = _pub_dir(collection_name) / "uncon_kl_div_combined.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 6c.  Combined KL length figure: ECDF + bar chart (left) + position grid (right)
# ═══════════════════════════════════════════════════════════════════════════


def plot_kl_length_combined(collection_name: str) -> Path | None:
    """Left: ECDF (top) + KL-by-length-bin bar chart (bottom).
    Right: model × length-bin position grid (full height) under a "Bin (length)"
    header, columns titled by the bare length range; each row's model name sits
    horizontal on the left and its shared "KL (nats)" y-axis (ticks + label) on
    the right."""
    from _constants.run_defaults import CAUSAL_MODELS

    output_dir = stage_dir("kl_divergence", collection_name)
    model_names = CAUSAL_MODELS
    seeds = SEEDS
    n_position_bins = 25

    # ── Load data once ──
    per_model = {}
    bins_all = []
    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue
        per_model[model_name] = df
        bins_all.extend(df["length_bin"].dropna().unique().tolist())

    if not per_model:
        print("  No KL data — skipped kl_length_combined")
        return None

    def _sort_key(label):
        try:
            return int(str(label).split("-")[0])
        except ValueError:
            return 0

    length_bins = sorted(set(bins_all), key=_sort_key)
    n_models = len(per_model)
    n_bins = len(length_bins)

    # ── Layout: outer 2-col split; left gets nested 2×1, right gets n×m ──
    fig = plt.figure(figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.6),
                     layout="constrained")
    # A band at the top for the panel letters. The left column's ECDF reaches
    # the canvas edge otherwise, so its letter is clamped back down onto the
    # y-axis title and lands on a different line from the right block's, whose
    # "Bin (length)" header already sits below such a band.
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.93))
    outer_gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.12, 1.0],  wspace=0, hspace=0)

    left_gs = outer_gs[0, 0].subgridspec(2, 1, hspace=0.15)
    right_gs = outer_gs[0, 2].subgridspec(n_models, n_bins, hspace=0, wspace=0)

    # Invisible group axes spanning the whole grid — hosts the SINGLE shared
    # labels: "Bin (length)" header on top, "Normalized position" on the bottom,
    # and "KL (nats)" on the right. Because it spans exactly the grid CELLS, its
    # title/labels centre on the subplots themselves; the left model names and
    # right KL tick numbers live outside the cells and don't shift the centre.
    grid_ax = _blank_span_axes(fig, right_gs[:, :])
    grid_ax.set_title("Bin (length)", fontsize=FS_LABEL, pad=16)
    # The right-hand block is 5 models x 3 length bins. Fifteen letters would be
    # unusable in text, so the block takes ONE letter, (c), on its spanning
    # axes, and the caption names its rows and columns.
    grid_ax.set_xlabel("Normalized position", fontsize=FS_LABEL, labelpad=18)
    grid_ax.yaxis.set_label_position("right")
    grid_ax.set_ylabel("KL (nats)", fontsize=FS_LABEL, labelpad=30)

    # ── Top-left: ECDF ──
    ax_ecdf = fig.add_subplot(left_gs[0])
    for model_name in per_model:
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        vals = np.sort(per_model[model_name]["kl_divergence"].values)
        vals = vals[vals > 0]
        if vals.size == 0:
            continue
        y = np.arange(1, vals.size + 1) / vals.size
        ax_ecdf.plot(vals, y, color=color, linewidth=2, label=display_name)

    ax_ecdf.set_xscale("log")
    ax_ecdf.set_xlabel("Per-token KL Divergence (nats, log scale)", fontsize=FS_LABEL)
    ax_ecdf.set_ylabel("Cumulative Fraction of Tokens", fontsize=FS_LABEL)
    ax_ecdf.axhline(0.95, color="#888888", linestyle=":", linewidth=1)
    ax_ecdf.axhline(0.99, color="#888888", linestyle=":", linewidth=1)
    ax_ecdf.set_ylim(0, 1.02)
    ax_ecdf.legend(fontsize=FS_LEGEND, loc="upper left")
    ax_ecdf.grid(alpha=0.3, which="both")

    # ── Bottom-left: KL by length bin ──
    ax_bar = fig.add_subplot(left_gs[1])

    x_bar = np.arange(n_models)
    total_width = 0.8
    bar_width = total_width / max(n_bins, 1)
    bin_cmap = plt.cm.viridis(np.linspace(0.15, 0.8, n_bins))

    for b_idx, length_bin in enumerate(length_bins):
        means, err_lo, err_hi = [], [], []
        for model_name in per_model:
            df = per_model[model_name]
            bin_df = df[df["length_bin"] == length_bin]
            seed_means = [
                bin_df[bin_df["seed"] == s]["kl_divergence"].mean()
                for s in seeds
            ]
            seed_means = np.array([m for m in seed_means if not np.isnan(m)])
            if seed_means.size == 0:
                means.append(np.nan); err_lo.append(0.0); err_hi.append(0.0)
                continue
            m = float(np.mean(seed_means))
            means.append(m)
            err_lo.append(m - float(np.min(seed_means)))
            err_hi.append(float(np.max(seed_means)) - m)

        offset = (b_idx - (n_bins - 1) / 2) * bar_width
        ax_bar.bar(x_bar + offset, means, bar_width, yerr=[err_lo, err_hi],
                   color=bin_cmap[b_idx], capsize=3,
                   label=f"{length_bin} aa",
                   edgecolor="#222222", linewidth=0.4)

    ax_bar.set_xticks(x_bar)
    ax_bar.set_xticklabels(
        [GEN_MODEL_DISPLAY_NAMES.get(m, m) for m in per_model], fontsize=FS_TICK,
    )
    ax_bar.set_ylabel("Mean KL Divergence (nats)", fontsize=FS_LABEL)
    ax_bar.legend(title="Length bin", fontsize=FS_LEGEND, title_fontsize=FS_LEGEND,
                  loc="upper left", frameon=True, fancybox=True,
                  framealpha=0.9, edgecolor="#cccccc")
    ax_bar.grid(axis="y", alpha=0.3)

    # ── Right: model × length-bin position grid ──
    pos_edges = np.linspace(0, 1, n_position_bins + 1)
    pos_mids = 0.5 * (pos_edges[:-1] + pos_edges[1:])

    per_model_ymax = {}
    curves = {}
    for model_name, df in per_model.items():
        ymax = 0.0
        for length_bin in length_bins:
            sub = df[df["length_bin"] == length_bin]
            if sub.empty:
                continue
            digitized = np.clip(
                np.digitize(sub["normalized_position"].values, pos_edges) - 1,
                0, n_position_bins - 1,
            )
            kl_vals = sub["kl_divergence"].values
            sub_clusters = cluster_ids(sub)
            mean_kl = np.full(n_position_bins, np.nan)
            ci_lo = np.full(n_position_bins, np.nan)
            ci_hi = np.full(n_position_bins, np.nan)
            for b in range(n_position_bins):
                sel = digitized == b
                if sel.sum() < 10:
                    continue
                v = kl_vals[sel]
                mean_kl[b] = float(np.mean(v))
                lo, hi = _bootstrap_ci(
                    v, clusters=None if sub_clusters is None else sub_clusters[sel],
                    n_boot=500)
                ci_lo[b] = lo
                ci_hi[b] = hi
            curves[(model_name, length_bin)] = (mean_kl, ci_lo, ci_hi)
            finite_hi = ci_hi[np.isfinite(ci_hi)]
            if finite_hi.size:
                ymax = max(ymax, float(finite_hi.max()))
        per_model_ymax[model_name] = ymax * 1.15 if ymax > 0 else 1.0

    row_first_ax = {}
    for r, model_name in enumerate(per_model):
        color = _color_for(model_name)
        display_name = GEN_MODEL_DISPLAY_NAMES.get(model_name, model_name)
        row_ymax = per_model_ymax.get(model_name, 1.0)
        for c, length_bin in enumerate(length_bins):
            share = row_first_ax.get(r)
            ax = fig.add_subplot(right_gs[r, c], sharey=share)
            if r not in row_first_ax:
                row_first_ax[r] = ax

            key = (model_name, length_bin)
            if key not in curves:
                ax.set_visible(False)
                continue
            mean_kl, ci_lo, ci_hi = curves[key]
            mask = np.isfinite(mean_kl)
            ax.plot(pos_mids[mask], mean_kl[mask], color=color, linewidth=1.8)
            ax.fill_between(
                pos_mids[mask], ci_lo[mask], ci_hi[mask], color=color, alpha=0.18,
            )

            if r == 0:
                ax.set_title(f"{length_bin}", fontsize=FS_TITLE)

            # All y tick marks on the RIGHT for every column (no left ticks at
            # all); only the rightmost column shows the tick labels. The single
            # "KL (nats)" axis label is on the shared group axes, not per-row.
            ax.yaxis.tick_right()
            if c == 0:
                # Model name on the LEFT, horizontal. `tick_right` only moves the
                # ticks, so the axis label stays on the left; small labelpad keeps
                # it snug against the leftmost subplot.
                ax.set_ylabel(display_name, rotation=0, ha="right", va="center",
                              fontsize=FS_TICK, labelpad=3)
            if c == n_bins - 1:
                ax.tick_params(axis="y", labelright=True, labelleft=False,
                               labelsize=FS_TICK)
            else:
                ax.tick_params(axis="y", labelright=False, labelleft=False)

            # Bottom row keeps its x tick labels; the single "Normalized position"
            # label lives on the shared group axes.
            if r != n_models - 1:
                ax.set_xticklabels([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, row_ymax)
            ax.grid(alpha=0.3)

    fig.get_layout_engine().set(
        w_pad=0.01,
        h_pad=0.01,
        wspace=0,
        hspace=0
    )

    # a (ECDF) and c (the model x length-bin block) sit side by side; the block
    # carries a "Bin (length)" header above it, so without this their letters
    # would be on different lines.
    # Placed from the axes BOXES, not from tight boxes. The left column's
    # rotated y titles reach almost to the top of their panels, so a letter
    # anchored to a tight box lands on the title; and the right block sits
    # under a "Bin (length)" header, so tight-box placement also steps the
    # letters. An axes box is exact: the letters sit above the frames, a and c
    # on one line, a and b in one margin.
    fig.canvas.draw()
    _rend = fig.canvas.get_renderer()
    _inv = fig.transFigure.inverted()
    pad = 5.0 / 72.0 / fig.get_figheight()
    # Tight boxes, so the letters clear the rotated y titles, which reach
    # above their own panels; the band reserved by `rect` above is what makes
    # room for them. a and c take one line, a and b one margin.
    _tops = {a: _panel_extent(a, _rend, _inv).y1
             for a in (ax_ecdf, ax_bar, grid_ax)}
    _line = max(_tops[ax_ecdf], _tops[grid_ax]) + pad
    _margin = min(_panel_extent(ax_ecdf, _rend, _inv).x0,
                  _panel_extent(ax_bar, _rend, _inv).x0)
    _panel_label(ax_ecdf, "a", x=_margin, y=_line)
    _panel_label(ax_bar, "b", x=_margin, y=_tops[ax_bar] + pad)
    _panel_label(grid_ax, "c",
                 x=_panel_extent(grid_ax, _rend, _inv).x0, y=_line)

    out = _pub_dir(collection_name) / "uncon_kl_div_length_combined.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 7.  Compute heatmaps: common scale, combined speed+power, titles
# ═══════════════════════════════════════════════════════════════════════════

_COMPUTE_DIR = Path(OUTPUT_PATH) / "final" / "benchmark"
_COMPUTE_CSV = _COMPUTE_DIR / "compute_benchmark_dgx_spark.csv"

#: Filename of the compute-benchmark summary inside a collection's `benchmark/`
#: stage. The published archive lives at the output ROOT (collection "."), so
#: the file is resolved per collection; `_COMPUTE_CSV` above is a fixed
#: fallback path. A collection whose CSV cannot be found makes the compute
#: figures skip themselves.
_COMPUTE_CSV_NAME = "compute_benchmark_dgx_spark.csv"


def _resolve_compute_csv(collection_name: str) -> Path | None:
    """
    Locate the compute-benchmark CSV for a collection.

    Tries the collection's own `benchmark/` stage first, then the fixed
    `_COMPUTE_CSV` path. Returns None when neither exists, which the callers
    report rather than raise on.
    """
    candidates = [
        stage_dir("benchmark", collection_name) / _COMPUTE_CSV_NAME,
        _COMPUTE_CSV,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None

#: Key that identifies one QLoRA/full PAIR in the compute benchmark. The CSV
#: holds one row per (model, batch size, method, seed); a pair is the two
#: methods of the SAME seed. Never pair by row order: the benchmark sweep did
#: not emit the seeds in a fixed order, so position is not a replicate id.
_COMPUTE_PAIR_KEYS = ["model", "batch_size", "seed"]


def _warn_duplicate_pair_keys(df) -> None:
    """
    Warn if (model, batch size, method, seed) is not unique in a benchmark CSV.

    Keying the QLoRA/full merge on the seed is only well defined while that
    tuple identifies one row. A re-run appended to an existing sweep would
    duplicate keys and turn the inner merge into a small cartesian product
    (silently inflating n), so it is checked once per load rather than assumed.
    """
    dup = df.duplicated(subset=_COMPUTE_PAIR_KEYS + ["method"]).sum()
    if dup:
        print(f"  WARNING: {int(dup)} duplicate (model, batch, method, seed) "
              f"row(s) in the compute benchmark; pairs will be over-counted.")


_COMPUTE_MODEL_ORDER = [
    "prott5_half", "esm2_t36_3b", "ankh3_large", "esm2_t33_650m",
    "profluent_e1_600m", "esmc_large", "ankh_base", "protbert",
    "profluent_e1_300m", "esmc_small", "profluent_e1_150m",
    "esm2_t30_150m", "esm2_t12_35m", "esm2_t6_8m",
]


def _clean_compute_df(df, collection_name: str | None = None):
    """
    Pair the QLoRA and full-precision benchmark rows and add the % differences.

    Pairing key is `_COMPUTE_PAIR_KEYS` = (model, batch size, SEED): the two
    arms of a pair must be the same replicate, and the three seeds do NOT
    appear in the same order in the two arms (all six permutations of
    4/20/11235 occur across the model x batch x method groups). A positional
    key such as `cumcount()` would therefore pair rows from different seeds
    and, while memory is seed-deterministic, every power/speed/energy cell
    would inherit between-seed variance that inflates the per-cell `±` values.
    """
    df = df.copy()
    df["batch_size"] = df["config.batch_size"]
    df["method"] = df["config.method"]
    df["model"] = df["config.model"]
    df["seed"] = df["config.seed"]
    _warn_duplicate_pair_keys(df)

    qlora_df = df[df["method"] == "qlora"].copy()
    full_df = df[df["method"] == "full"].copy()

    mem_key = "benchmark.peak_mem_allocated_mb"
    power_key = "benchmark.avg_power_w"
    step_key = "benchmark.steps_per_s"

    qlora_df = qlora_df.rename(columns={mem_key: "mem_qlora", power_key: "power_qlora"})
    full_df = full_df.rename(columns={mem_key: "mem_full", power_key: "power_full"})

    if step_key in qlora_df.columns:
        qlora_df = qlora_df.rename(columns={step_key: "speed_qlora"})
    if step_key in full_df.columns:
        full_df = full_df.rename(columns={step_key: "speed_full"})

    paired = pd.merge(qlora_df, full_df, on=_COMPUTE_PAIR_KEYS, how="inner")
    paired["mem_pct_diff"] = ((paired["mem_qlora"] - paired["mem_full"]) / paired["mem_full"]) * 100
    paired["power_pct_diff"] = ((paired["power_qlora"] - paired["power_full"]) / paired["power_full"]) * 100
    if "speed_qlora" in paired.columns and "speed_full" in paired.columns:
        paired["speed_pct_diff"] = ((paired["speed_qlora"] - paired["speed_full"]) / paired["speed_full"]) * 100
    if collection_name is not None:
        # Same substitution, same suspect-cell definition, as the
        # energy frame — otherwise Figure 9's two panels would describe the
        # same cells from two different measurements.
        paired = _substitute_long_window(
            paired, {"mem": "mem", "power": "power", "speed": "steps_per_s"},
            _short_window_pairs(collection_name), "memory/power/speed frame")
    return paired


def _compute_get_color(val, vmin=-50, vmid=0, vmax=100):
    deep_red = np.array([0.65, 0.10, 0.15])
    light_neutral = np.array([0.97, 0.97, 0.97])
    mid_blue = np.array([0.40, 0.60, 0.85])
    deep_blue = np.array([0.10, 0.30, 0.65])
    if val < vmid:
        t = max(0, val / vmin)
        return tuple((1 - t) * light_neutral + t * deep_red)
    else:
        t = min(1, val / vmax)
        if t < 0.4:
            s = t / 0.4
            return tuple((1 - s) * light_neutral + s * mid_blue)
        else:
            s = (t - 0.4) / 0.6
            return tuple((1 - s) * mid_blue + s * deep_blue)


def _draw_compute_heatmap(ax, fig, mean_matrix, std_matrix, rows, cols, get_color,
                          title, draw_legend=False, vmin=-50, vmax=100,
                          invert_color=True, skip_legend_label=False,
                          xlabel=None, xlabel_padding=None, xlabel_rotate=None, ylabel=None,
                          cbar_match_height=False, cbar_width=0.3, cell_sizing=(0.8, 0.6, 0.02), shared=False,
                          small_map=False):
    cell_w, cell_h, gap = cell_sizing
    nrows, ncols = len(rows), len(cols)
    ax.set_aspect("equal")
    ax.axis("off")

    def cell_xy(r, c):
        return c * (cell_w + gap), -(r * (cell_h + gap))

    for r in range(nrows):
        for c in range(ncols):
            val = mean_matrix.iloc[r, c]
            err = std_matrix.iloc[r, c]
            x, y = cell_xy(r, c)
            cx, cy = x + cell_w / 2, y + cell_h / 2

            # A cell with no trustworthy measurement is drawn as a neutral
            # blank, not as a colour: `get_color` maps NaN to the bottom of
            # the scale, which would paint a missing value as the strongest
            # result on the panel, and the text would read "nan".
            if not np.isfinite(val):
                ax.add_patch(mpatches.FancyBboxPatch(
                    (x + gap / 2, y + gap / 2), cell_w - gap, cell_h - gap,
                    boxstyle="square,pad=0", linewidth=0.4,
                    facecolor="#f2f2f2", edgecolor="#cccccc",
                    transform=ax.transData, clip_on=False))
                ax.text(cx, cy, "—", ha="center", va="center",
                        fontsize=FS_ANNOT - 1, color="#999999")
                continue

            color_val = -1 * val if invert_color else val
            color = get_color(color_val, vmin=vmin, vmax=vmax)
            color = tuple(max(0.0, min(1.0, v)) for v in color)
            rect = mpatches.FancyBboxPatch(
                (x + gap / 2, y + gap / 2), cell_w - gap, cell_h - gap,
                boxstyle="square,pad=0",
                linewidth=0,
                edgecolor="none",
                facecolor=color,
                transform=ax.transData, clip_on=False,
            )
            ax.add_patch(rect)
            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            tc = "white" if lum < 0.55 else "#1a1a1a"
            # The two numbers in a cell are a value and its spread, not one
            # two-line figure, so they are set apart. The shared (Figs. 8-9)
            # geometry has a cell height of 1.0 and sets them 0.40 apart
            # (+0.14 / -0.26), far enough not to read as wrapped text; the
            # single-panel geometry has a cell height of 0.6 and sets them
            # 0.19 apart (+0.07 / -0.12).
            ax.text(cx, cy + (0.14 if shared else 0.07), f"{val:.1f}", ha="center", va="center",
                    fontsize=FS_ANNOT - (1 if not small_map else 0), color=tc)
            err_text = f"±{err:.1f}" if (np.isnan(err) or err >= 0.01) else "<0.01"
            ax.text(cx, cy - (0.26 if shared else 0.12), err_text, ha="center", va="center",
                    fontsize=FS_ANNOT - (2 if not small_map else 1), color=tc, alpha=0.85)

    for r, row_name in enumerate(rows):
        x, y = cell_xy(r, 0)
        ax.text(x - 0.15, y + cell_h / 2, row_name, ha="right", va="center", fontsize=FS_TICK - (1 if not small_map else 0))

    for c, col_name in enumerate(cols):
        x, y = cell_xy(nrows - 1, c)
        ax.text(x + cell_w / 2, y - 0.15, col_name, ha="center", va="top", fontsize=FS_TICK, rotation=xlabel_rotate)

    x_max = cell_xy(0, ncols - 1)[0] + cell_w
    y_min_ax = cell_xy(nrows - 1, 0)[1]
    y_max_ax = cell_xy(0, 0)[1] + cell_h

    # Optional axis labels (rendered manually — the axes are turned off). The
    # y-label sits well left of the row labels so they never touch.
    left_lim, bottom_pad = -0.9, 0.0
    # Provisional limits BEFORE measuring anything in data coordinates: until
    # they are set, `transData` is the autoscale default and converting a
    # pixel extent through it gives a meaningless number.
    ax.set_xlim(-4.0, x_max + 0.1)
    ax.set_ylim(y_min_ax - 0.7, y_max_ax + 1.1)
    if ylabel:
        # The row labels end at x = -0.15 and run left from there, so the
        # rotated axis title has to clear the longest of them. It is placed
        # from the measured row labels rather than at a fixed offset, which on
        # one map lands on the longest label and on another an inch away from
        # it. The canvas's left edge then follows the title, so the figure
        # carries no dead margin.
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        row_texts = [t for t in ax.texts if t.get_text() in set(rows)]
        if row_texts:
            left_data = min(
                inv.transform((t.get_window_extent(rend).x0, 0.0))[0]
                for t in row_texts)
        else:
            left_data = -0.9
        label_x = left_data - 0.30
        ax.text(label_x, (y_min_ax + y_max_ax) / 2, ylabel,
                ha="center", va="center", rotation=90, fontsize=FS_LABEL)
        left_lim = label_x - 0.30
    if xlabel:
        ax.text(x_max / 2, y_min_ax - 0.55 - (xlabel_padding or (0.3 if shared else 0)), xlabel, ha="center", va="top",
                fontsize=FS_LABEL)
        bottom_pad = 0.55 if shared else 0

    # Title drawn INSIDE the data canvas (not set_title) so that fitting the
    # axes to the whole figure for exact-size export keeps it visible. A falsy
    # title draws nothing AND gives its headroom back, so a panel whose caption
    # already says what it is does not carry a band of white above it.
    if title:
        ax.text(x_max / 2, y_max_ax + 0.34, title, ha="center", va="bottom",
                fontsize=FS_TITLE)

    ax.set_xlim(left_lim, x_max + 0.1)
    ax.set_ylim(y_min_ax - 0.7 - bottom_pad, y_max_ax + (1.1 if title else 0.25))

    if draw_legend:
        norm = Normalize(vmin=vmin, vmax=vmax)
        sample_values = np.linspace(vmin, vmax, 256)
        sampled_colors = [get_color(v, vmin=vmin, vmax=vmax) for v in sample_values]
        cmap_obj = LinearSegmentedColormap.from_list("custom", sampled_colors)
        sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])

        if cbar_match_height:
            # Colour bar pinned to the exact heatmap height, with controllable
            # thickness (data units), sitting just right of the last column.
            cb_x = x_max + 0.35
            cax = ax.inset_axes([cb_x, y_min_ax, cbar_width, y_max_ax - y_min_ax],
                                transform=ax.transData)
            cbar = fig.colorbar(sm, cax=cax)
            ax.set_xlim(ax.get_xlim()[0], cb_x + cbar_width + 1.0)
        else:
            heatmap_h = nrows * (cell_h + gap)
            axes_h = (y_max_ax + 0.6) - (y_min_ax - 0.7)
            cbar_shrink = max(0.3, min(1.0, heatmap_h / axes_h * 1.1))
            cbar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.02, aspect=30,
                                shrink=cbar_shrink)

        tick_step = 50 if nrows <= 5 else 25
        cbar_ticks = [t for t in range(vmin, vmax + 1, tick_step)]
        cbar.set_ticks(cbar_ticks)
        if invert_color:
            cbar.set_ticklabels([f"{-t:.0f}%" for t in cbar_ticks])
            cbar.ax.invert_yaxis()
        else:
            cbar.set_ticklabels([f"{t:.0f}%" for t in cbar_ticks])

        if not skip_legend_label:
            cbar.set_label("Percent Difference", fontsize=FS_LABEL)

        cbar.ax.tick_params(labelsize=FS_TICK)


def plot_compute_heatmaps(collection_name: str) -> list[Path] | None:
    csv_path = _resolve_compute_csv(collection_name)
    if csv_path is None:
        print("  Skipping compute heatmaps — no compute_benchmark CSV found")
        return None

    full_df = pd.read_csv(csv_path)
    paired = _clean_compute_df(full_df, collection_name)

    get_color = _compute_get_color
    common_vmin, common_vmax = -50, 100

    outputs: list[Path] = []

    # ── Figure 8: memory (a) + steps per second (b)
    #
    # These two are paired because they are the two numbers a practitioner
    # actually decides on: whether the run FITS, and how long it will TAKE.
    # Energy and power are paired with each other in the next figure -- rate
    # and its integral -- rather than split across both. Three panels in one
    # row is not an option: the grid is 14 models x 9 batch sizes with two
    # lines of text per cell, and at three panels the column falls to 0.199 in
    # against a widest cell string of 0.255 in at 6 pt.
    mean_mem = paired.pivot_table(index="model", columns="batch_size", values="mem_pct_diff", aggfunc="mean")
    std_mem = paired.pivot_table(index="model", columns="batch_size", values="mem_pct_diff", aggfunc="std")
    mean_mem = mean_mem.reindex(_COMPUTE_MODEL_ORDER)
    std_mem = std_mem.reindex(_COMPUTE_MODEL_ORDER)
    rows = [HEATMAP_MODEL_MAP[m] for m in mean_mem.index]
    cols_bs = list(mean_mem.columns)

    # ── Combined speed + power (sharing y-axis)
    has_speed = "speed_pct_diff" in paired.columns
    if has_speed:
        mean_speed = paired.pivot_table(index="model", columns="batch_size", values="speed_pct_diff", aggfunc="mean")
        std_speed = paired.pivot_table(index="model", columns="batch_size", values="speed_pct_diff", aggfunc="std")
        mean_speed = mean_speed.reindex(_COMPUTE_MODEL_ORDER)
        std_speed = std_speed.reindex(_COMPUTE_MODEL_ORDER)

    mean_power = paired.pivot_table(index="model", columns="batch_size", values="power_pct_diff", aggfunc="mean")
    std_power = paired.pivot_table(index="model", columns="batch_size", values="power_pct_diff", aggfunc="std")
    mean_power = mean_power.reindex(_COMPUTE_MODEL_ORDER)
    std_power = std_power.reindex(_COMPUTE_MODEL_ORDER)

    rows_empty = [""] * len(rows)

    if has_speed:
        fig, (ax1, ax2) = plt.subplots(1, 2)
        _draw_compute_heatmap(ax1, fig, mean_mem, std_mem, rows, cols_bs, get_color,
                              "Memory Peak Allocation", draw_legend=True,
                              skip_legend_label=True,
                              vmin=common_vmin, vmax=common_vmax,
                              xlabel="Batch Size", ylabel="Model",
                              cbar_match_height=True, cbar_width=0.3,
                              cell_sizing=(1.2, 1.0, 0.02), shared=True)
        _draw_compute_heatmap(ax2, fig, mean_speed, std_speed, rows_empty, cols_bs, get_color,
                              "Steps per Second", draw_legend=True,
                              vmin=common_vmin, vmax=common_vmax, invert_color=False,
                              xlabel="Batch Size",
                              cbar_match_height=True, cbar_width=0.3,
                              cell_sizing=(1.2, 1.0, 0.02), shared=True)
        # AFTER the canvas fit: `_fit_row_canvases` resizes the figure and
        # repositions both axes, and the labels are placed in figure
        # coordinates, so labelling first strands them mid-plot.
        _fit_row_canvases(fig, [ax1, ax2], WIDTH_FULL_IN)
        _panel_labels([ax1, ax2], dx=-8, dy=-2)
        out = _save_dual(fig, collection_name,
                         "memory_speed_percent_diff_heatmap.png",
                         category="ft_compute")
        plt.close(fig)
        outputs.extend(out)

    # ── Figure 9: power (a) + energy per training sequence (b). The rate and
    #    its integral side by side: drawing less power per unit time does not
    #    by itself decide the cost of a run, which is why both are shown.
    energy = _paired_energy_frame(collection_name)
    if energy is not None and "j_per_sample_pct_diff" in energy:
        # Drop the cells whose measurement window is too short for the
        # energy counter to be meaningful; they are left blank in the panel.
        trusted = energy
        if "energy_trusted" in energy:
            n_drop = int((~energy["energy_trusted"]).sum())
            if n_drop:
                print(f"  [energy-window] {n_drop} energy pair(s) under "
                      f"{ENERGY_MIN_WINDOW_S:g}s measurement window; masked.")
            trusted = energy[energy["energy_trusted"]]
        mean_e = trusted.pivot_table(index="model", columns="batch_size",
                                     values="j_per_sample_pct_diff", aggfunc="mean")
        std_e = trusted.pivot_table(index="model", columns="batch_size",
                                    values="j_per_sample_pct_diff", aggfunc="std")
        mean_e = mean_e.reindex(columns=cols_bs)
        std_e = std_e.reindex(columns=cols_bs)
        mean_e = mean_e.reindex(_COMPUTE_MODEL_ORDER)
        std_e = std_e.reindex(_COMPUTE_MODEL_ORDER)

        # The substituted cells are NOT marked on the panel. They are a
        # provenance difference, not a difference in what is being measured:
        # both arms of every pair still come from one session, so the contrast
        # each cell reports is internally valid. Marking them would also draw
        # the eye to the cells with the LONGEST measurement window in the
        # figure. The count and the cell list go to the caption and the
        # manifest instead.
        if "energy_source" in trusted:
            n_lw = int((trusted["energy_source"] == "long_window").sum())
            if n_lw:
                print(f"  [short-window] energy panel: {n_lw} of {len(trusted)} cell "
                      f"measurements from the long-window re-measurement "
                      f"(provenance -> caption, not marked on the panel)")

        fig, (ax1, ax2) = plt.subplots(1, 2)
        _draw_compute_heatmap(ax1, fig, mean_power, std_power, rows, cols_bs, get_color,
                              "Power Consumption", draw_legend=True,
                              skip_legend_label=True,
                              vmin=common_vmin, vmax=common_vmax,
                              xlabel="Batch Size", ylabel="Model",
                              cbar_match_height=True, cbar_width=0.3,
                              cell_sizing=(1.2, 1.0, 0.02), shared=True)
        _draw_compute_heatmap(ax2, fig, mean_e, std_e, rows_empty, cols_bs, get_color,
                              "Energy per Training Sequence", draw_legend=True,
                              vmin=common_vmin, vmax=common_vmax,
                              xlabel="Batch Size",
                              cbar_match_height=True, cbar_width=0.3,
                              cell_sizing=(1.2, 1.0, 0.02), shared=True)
        _fit_row_canvases(fig, [ax1, ax2], WIDTH_FULL_IN)
        _panel_labels([ax1, ax2], dx=-8, dy=-2)
        out = _save_dual(fig, collection_name,
                         "power_energy_percent_diff_heatmap.png",
                         category="ft_compute")
        plt.close(fig)
        outputs.extend(out)


    return outputs


# ═══════════════════════════════════════════════════════════════════════════
# 7a.  Energy, throughput, hardware and dispersion
# ═══════════════════════════════════════════════════════════════════════════
# This section reports three quantities the compute benchmark records beyond
# the memory/power/speed heatmaps:
#
#   * ENERGY (J), which average POWER (W) does not determine: a method can
#     draw less power and still cost more per training example if it is
#     slower. `energy_j`, `joules_per_step` and `joules_per_sample` are
#     recorded per cell.
#   * sequences per second, which unlike steps/second is comparable across the
#     batch-size axis. Both are already recorded.
#   * which GPU ran which cell, which the per-cell JSONs record and which
#     Methods must agree with.
#
# One quantitative point governs how these are presented. Within a paired cell
# the batch size and the measured-step count are held fixed, so
#   samples_per_s   = steps_per_s x batch_size
#   joules_per_step = energy_j / measured_steps
#   joules_per_sample = joules_per_step / batch_size
# and every per-pair PERCENTAGE difference in the three energy quantities is
# therefore numerically identical, as is sequences/s against steps/s. Plotting
# four heatmaps that agree to the last decimal would be padding. So:
#   - one energy heatmap, in energy per TRAINING EXAMPLE, the unit that stays
#     comparable across the batch-size axis;
#   - one absolute-scale panel pair, where the two throughput units genuinely
#     differ, showing sequences/s and Wh/sample for both arms;
#   - the identity itself stated in the caption, so the percentage panels that
#     are not drawn can be read off the one that is.

#: Columns pulled from the benchmark CSV for the paired energy analysis, mapped
#: to the short names used in the paired frame.
_ENERGY_COLUMNS = {
    "benchmark.peak_mem_allocated_mb": "mem",
    "benchmark.avg_power_w": "power",
    "benchmark.steps_per_s": "steps_per_s",
    "benchmark.samples_per_s": "samples_per_s",
    "benchmark.energy_j": "energy_j",
    "benchmark.joules_per_step": "j_per_step",
    "benchmark.joules_per_sample": "j_per_sample",
}

#: Joules per watt-hour. Energy is stored in joules; watt-hours read better in
#: a figure and are what an infrastructure cost estimate is quoted in.
_J_PER_WH = 3600.0

#: Quantities summarised in the dispersion table, with the sign convention that
#: makes "adverse" mean "QLoRA is worse". For memory, power and energy a
#: positive percentage difference is adverse; for throughput a negative one is.
_DISPERSION_METRICS = [
    ("peak memory (MB)", "mem", "higher_is_adverse"),
    ("average power (W)", "power", "higher_is_adverse"),
    ("steps / s", "steps_per_s", "lower_is_adverse"),
    ("sequences / s", "samples_per_s", "lower_is_adverse"),
    ("energy per step (J)", "j_per_step", "higher_is_adverse"),
    ("energy per sequence (J)", "j_per_sample", "higher_is_adverse"),
]


#: NVML's integrated energy counter is unreliable over a very short
#: measurement window. Every benchmark cell runs a fixed 15 measured steps, so
#: the window is short exactly where the model is small and the batch is small.
#: Checking the identity energy_j == power x duration against that duration:
#:
#:     < 1 s   n=18   median error 23.8%   max 44.3%
#:     1-2 s   n= 9   median error  8.7%   max 11.0%
#:     2-5 s   n=51   median error  3.2%   max  5.7%
#:     5-20 s  n=102  median error  1.1%   max  3.3%
#:     > 20 s  n=198  median error  0.1%   max  0.9%
#:
#: Below about two seconds the counter is not measuring what it claims: the
#: worst affected cell, ESM-2 8M at batch size 2, reports +111% energy where
#: its own power and throughput together imply about +30%. Energy cells whose
#: SHORTER arm ran under this many seconds are therefore masked rather than
#: plotted. Power, memory and throughput are instantaneous or rate quantities
#: and are NOT affected; only the integrated energy counter is, so only the
#: energy panel is masked.
ENERGY_MIN_WINDOW_S = 2.0


#: Collection the long-window energy measurements are read from: the cells
#: whose measurement window falls under `ENERGY_MIN_WINDOW_S`, measured with a
#: warmup long enough for NVML's rolling average to forget it and a window long
#: enough that the residual lag is a small fraction of it.
_LONGWIN_COLLECTION = "benchmark_longwin"


#: Collection the generation-latency benchmark Fig. 10 reports is read from,
#: at n=50 sequences per cell. The INPUT is pinned here and does not follow
#: --collection; same shape as `_REP_COLLECTION`.
_GEN_BENCHMARK_COLLECTION = "gen_benchmark_n50"


def _longwin_paired_energy() -> pd.DataFrame | None:
    """
    Build the QLoRA/full paired energy frame from the long-window sweep.

    Same shape, same column names and the same (model, batch size, seed) key as
    `_paired_energy_frame` builds from the archive CSV, so a row from here can
    be substituted into that frame field for field. The two sources differ only
    in storage: the archive is one flat CSV, this is one JSON per run.

    Returns None when the collection is absent, so a checkout without it simply
    falls back to masking.
    """
    root = stage_dir("benchmark", _LONGWIN_COLLECTION)
    if not root.exists():
        return None

    short = {k.split(".", 1)[1]: v for k, v in _ENERGY_COLUMNS.items()}
    records = []
    for path in sorted(root.glob("*.json")):
        try:
            blob = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if blob.get("status") != "ok":
            continue
        cfg, bench = blob.get("config", {}), blob.get("benchmark", {})
        if cfg.get("method") not in ("full", "qlora"):
            continue
        row = {"model": cfg.get("model"), "batch_size": cfg.get("batch_size"),
               "seed": cfg.get("seed"), "method": cfg.get("method")}
        row.update({name: bench.get(key) for key, name in short.items()})
        records.append(row)
    if not records:
        return None

    df = pd.DataFrame.from_records(records)
    keys = list(_COMPUTE_PAIR_KEYS)
    names = list(short.values())
    q = (df[df.method == "qlora"][keys + names]
         .rename(columns={n: f"{n}_qlora" for n in names}))
    f = (df[df.method == "full"][keys + names]
         .rename(columns={n: f"{n}_full" for n in names}))
    return pd.merge(q, f, on=keys, how="inner")


def _paired_energy_frame(collection_name: str) -> pd.DataFrame | None:
    """
    Pair every QLoRA cell with its full-precision counterpart.

    Pairing is on `_COMPUTE_PAIR_KEYS` = (model, batch size, SEED), exactly as
    `_clean_compute_df` does, so the energy numbers here and the memory/power
    numbers in Figures 8-9 describe the same 378 pairs, and each pair is one
    replicate rather than two different seeds (see `_clean_compute_df` for why
    row order is not a replicate id). Returns None when the benchmark CSV is
    absent.

    The `energy_trusted` window mask below is computed per ARM from that arm's
    own columns, so it does not depend on the pairing: 27 pairs, over 9 cells,
    fall under `ENERGY_MIN_WINDOW_S`.
    """
    csv_path = _resolve_compute_csv(collection_name)
    if csv_path is None:
        return None

    df = pd.read_csv(csv_path)
    df = df[df.get("status", "ok") == "ok"].copy()
    df["model"] = df["config.model"]
    df["batch_size"] = df["config.batch_size"]
    df["method"] = df["config.method"]
    df["seed"] = df["config.seed"]
    _warn_duplicate_pair_keys(df)

    keys = list(_COMPUTE_PAIR_KEYS)
    present = {c: n for c, n in _ENERGY_COLUMNS.items() if c in df.columns}
    q = (df[df.method == "qlora"][keys + list(present)]
         .rename(columns={c: f"{n}_qlora" for c, n in present.items()}))
    f = (df[df.method == "full"][keys + list(present)]
         .rename(columns={c: f"{n}_full" for c, n in present.items()}))
    paired = pd.merge(q, f, on=keys, how="inner")

    for short in present.values():
        qv, fv = paired[f"{short}_qlora"], paired[f"{short}_full"]
        paired[f"{short}_pct_diff"] = (qv - fv) / fv * 100.0

    # Measurement-window length per arm, recovered from the recorded numbers:
    # samples = energy / (energy per sample), steps = samples / batch size,
    # and duration = steps / (steps per second). Used only to mask energy.
    if {"energy_j_full", "j_per_sample_full", "steps_per_s_full"} <= set(paired):
        for arm in ("full", "qlora"):
            steps = (paired[f"energy_j_{arm}"] / paired[f"j_per_sample_{arm}"]
                     / paired["batch_size"])
            paired[f"window_s_{arm}"] = steps / paired[f"steps_per_s_{arm}"]
        paired["window_s"] = paired[["window_s_full", "window_s_qlora"]].min(axis=1)
        paired["energy_trusted"] = paired["window_s"] >= ENERGY_MIN_WINDOW_S
    paired = _substitute_long_window(
        paired, {n: n for n in present.values()},
        _short_window_pairs(collection_name), "energy frame")
    return paired


def _short_window_pairs(collection_name: str) -> set[tuple] | None:
    """
    The (model, batch size, seed) pairs whose measurement window is too short.

    Read straight off `benchmark.elapsed_s` rather than reconstructed from the
    energy columns, and taken as the MINIMUM over the two arms, because a pair
    is only as trustworthy as its shorter measurement. Returns None when the
    benchmark CSV is missing. This is the single definition of "suspect cell"
    that both `_clean_compute_df` and `_paired_energy_frame` substitute on, so
    the power panel, the energy panel and the dispersion table cannot disagree
    about which cells were replaced.
    """
    csv_path = _resolve_compute_csv(collection_name)
    if csv_path is None:
        return None
    df = pd.read_csv(csv_path)
    df = df[df.get("status", "ok") == "ok"]
    if "benchmark.elapsed_s" not in df.columns:
        return None
    wide = df.pivot_table(index=["config.model", "config.batch_size", "config.seed"],
                          columns="config.method", values="benchmark.elapsed_s")
    arms = [a for a in ("full", "qlora") if a in wide.columns]
    if not arms:
        return None
    short = wide[wide[arms].min(axis=1) < ENERGY_MIN_WINDOW_S]
    return set(short.index)


def _substitute_long_window(paired: pd.DataFrame, colmap: dict[str, str],
                            suspect: set[tuple] | None, label: str) -> pd.DataFrame:
    """
    Replace the suspect pairs with their long-window re-measurement.

    A pair whose window is under `ENERGY_MIN_WINDOW_S` is biased in a known
    direction: NVML's power reading is a rolling ~1 s average, so a window that
    short still carries warmup power. The long-window measurement of the same
    cell supplies power, speed and energy in its place.

    Memory is substituted too, although it does not need to be (it is torch's
    per-process allocator stat and agrees across the two measurement sets), so
    that a cell never mixes two sources.

    Both arms of a substituted pair come from the SAME session, which is what
    these panels need: they plot the QLoRA-minus-full difference, and a
    difference taken inside one session is free of the device-level offset
    between measurement sessions.

    `colmap` maps this frame's short column names to the long-window frame's
    (they differ: `speed` here is `steps_per_s` there). A pair with no
    counterpart in the long-window frame is left untouched, and an energy cell
    that stays suspect remains masked.
    """
    paired["energy_source"] = "archive"
    if not suspect:
        return paired
    longwin = _longwin_paired_energy()
    if longwin is None:
        return paired

    keys = list(_COMPUTE_PAIR_KEYS)
    repl = longwin.set_index(keys)
    pairs = pd.MultiIndex.from_frame(paired[keys])
    hit = paired.index[[k in suspect and k in repl.index for k in pairs]]
    if len(hit) == 0:
        return paired

    take = repl.loc[pd.MultiIndex.from_frame(paired.loc[hit, keys])]
    for here, there in colmap.items():
        for arm in ("qlora", "full"):
            if f"{here}_{arm}" in paired.columns and f"{there}_{arm}" in take.columns:
                paired.loc[hit, f"{here}_{arm}"] = take[f"{there}_{arm}"].to_numpy()
        if f"{here}_pct_diff" in paired.columns:
            qv, fv = paired.loc[hit, f"{here}_qlora"], paired.loc[hit, f"{here}_full"]
            paired.loc[hit, f"{here}_pct_diff"] = (qv - fv) / fv * 100.0
    paired.loc[hit, "energy_source"] = "long_window"
    if "energy_trusted" in paired.columns:
        paired.loc[hit, "energy_trusted"] = True
    print(f"  [short-window] {label}: {len(hit)} short-window pair(s) replaced by the "
          f"long-window re-measurement.")
    return paired




def plot_energy_throughput(collection_name: str) -> list[Path] | None:
    """
    Absolute energy cost and throughput against batch size.

    Where the heatmaps show relative differences, this shows the quantities
    themselves, which is where sequences/second and steps/second stop agreeing:
    the percentage difference between the two arms is identical in the two
    units, but their absolute values differ by a factor of the batch size, and
    only the per-sequence one is comparable across the x-axis.

    Each line is the MEDIAN over the 14 models at that batch size, with an
    inter-quartile ribbon. A mean would be dominated by ProtT5 and ESM-2 3B;
    the spread between models is an order of magnitude, which is the point the
    ribbon makes.
    """
    paired = _paired_energy_frame(collection_name)
    if paired is None:
        print("  Skipping energy/throughput panels — no compute benchmark CSV found")
        return None

    panels = [
        ("samples_per_s", "Throughput (Sequences s$^{-1}$)", True),
        ("j_per_sample", "Energy per Sequence (Wh)", True),
    ]
    arms = [("full", "Full Precision", FULL_COLOR, "o", "-"),
            ("qlora", "QLoRA (NF4)", QLORA_COLOR, "s", "--")]

    fig, axes = publication_figure(WIDTH_FULL_IN, aspect=0.40, ncols=2)
    # Keeps panel b's y label and tick labels clear of panel a's frame.
    fig.get_layout_engine().set(wspace=0.12)
    batch_sizes = sorted(paired["batch_size"].unique())

    for ax, (short, ylabel, logy) in zip(axes, panels):
        for arm, label, colour, marker, ls in arms:
            col = f"{short}_{arm}"
            if col not in paired.columns:
                continue
            scale = 1.0 / _J_PER_WH if short.startswith("j_per") else 1.0
            g = paired.groupby("batch_size")[col]
            med = g.median() * scale
            lo, hi = g.quantile(0.25) * scale, g.quantile(0.75) * scale
            ax.fill_between(batch_sizes, lo.reindex(batch_sizes),
                            hi.reindex(batch_sizes), color=colour, alpha=0.16,
                            linewidth=0)
            ax.plot(batch_sizes, med.reindex(batch_sizes), color=colour, ls=ls,
                    marker=marker, ms=2.8, lw=1.0, label=label)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(batch_sizes)
        ax.set_xticklabels([str(b) for b in batch_sizes])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Batch Size", fontsize=FS_LABEL)
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        ax.grid(True, which="major", color=PARITY_LINE_COLOR, lw=0.4, alpha=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].legend(loc="upper left", fontsize=FS_LEGEND, frameon=False,
                   handletextpad=0.5, borderaxespad=0.2)
    _panel_labels(axes, dx=-26)

    out = _save_dual(fig, collection_name, "energy_throughput_by_batch_size.png",
                     category="ft_compute")
    plt.close(fig)
    return out


def _dispersion_rows(paired: pd.DataFrame) -> list[dict]:
    """Mean, median, geometric mean, range and adverse-count for each metric."""
    rows = []
    for label, short, direction in _DISPERSION_METRICS:
        col = f"{short}_pct_diff"
        if col not in paired.columns:
            continue
        d = paired[col].dropna()
        ratio = paired[f"{short}_qlora"] / paired[f"{short}_full"]
        adverse = (d > 0).sum() if direction == "higher_is_adverse" else (d < 0).sum()
        rows.append({
            "metric": label,
            "n_pairs": int(len(d)),
            "mean_pct": round(float(d.mean()), 2),
            "median_pct": round(float(d.median()), 2),
            "geometric_pct": round(float((np.exp(np.log(ratio).mean()) - 1) * 100), 2),
            "min_pct": round(float(d.min()), 1),
            "max_pct": round(float(d.max()), 1),
            "adverse_pairs": int(adverse),
        })
    return rows


def write_compute_tables(collection_name: str) -> Path | None:
    """
    The two compute tables, as JSON plus a Markdown copy.

    `hardware`  — every distinct (gpu, cuda, torch, nvml) tuple with the cells
                  that ran on it, and an explicit list of any QLoRA/full pair
                  whose two halves disagree about the GPU. This establishes
                  what Methods reports about the benchmark hardware from the
                  files rather than from memory. A re-run cannot substitute: it
                  would report today's hardware, not the hardware that produced
                  Figures 8-10.
    `dispersion`— mean, median, geometric mean, full range and the count of
                  configurations moving the WRONG way, for each headline
                  compute quantity. The means are arithmetically right but sit
                  on badly skewed distributions, so the median and the adverse
                  count are what a reader needs beside them.
    """
    csv_path = _resolve_compute_csv(collection_name)
    if csv_path is None:
        print("  Skipping compute tables — no compute benchmark CSV found")
        return None

    df = pd.read_csv(csv_path)
    hw_cols = [c for c in ("hw.gpu_name", "hw.cuda", "hw.torch", "hw.nvml")
               if c in df.columns]
    hw_counts = (df.groupby(hw_cols).size().reset_index(name="cells")
                 if hw_cols else pd.DataFrame())

    # A pair is "mismatched" when its QLoRA and full halves ran on different
    # GPUs. Checked per (model, batch size, SEED) — the same pairing key the
    # figures use (`_COMPUTE_PAIR_KEYS`) rather than row order, which is not a
    # replicate id — because a sweep that migrated mid-run would stripe rather
    # than split.
    mismatched: list[dict] = []
    if "hw.gpu_name" in df.columns:
        wide = df.pivot_table(index=["config.model", "config.batch_size",
                                     "config.seed"],
                              columns="config.method", values="hw.gpu_name",
                              aggfunc="first")
        if {"full", "qlora"}.issubset(wide.columns):
            bad = wide[wide["full"] != wide["qlora"]].dropna(how="any")
            mismatched = [
                {"model": i[0], "batch_size": int(i[1]), "seed": int(i[2]),
                 "full_gpu": r["full"], "qlora_gpu": r["qlora"]}
                for i, r in bad.iterrows()
            ]

    paired = _paired_energy_frame(collection_name)
    dispersion = _dispersion_rows(paired) if paired is not None else []

    # The generation benchmark is a separate sweep on separate hardware, so it
    # is reported beside the training benchmark rather than merged into it. Its
    # hardware is read from `_GEN_BENCHMARK_COLLECTION`, the same collection
    # the generation figure plots, not from `collection_name`.
    gen_hw: list[dict] = []
    gen_dir = stage_dir("benchmark", _GEN_BENCHMARK_COLLECTION)
    for jf in sorted(gen_dir.glob("gen_*.json")):
        try:
            blob = json.loads(jf.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        hw = blob.get("hw", {})
        gen_hw.append({"file": jf.name, "gpu_name": hw.get("gpu_name"),
                       "cuda": hw.get("cuda"), "torch": hw.get("torch")})
    gen_gpus = sorted({g["gpu_name"] for g in gen_hw if g.get("gpu_name")})

    # Machine-readable record of the short-window substitution: which (model,
    # batch size, seed) pairs the long-window measurement supplied, the
    # threshold they were selected by, and how many of the pairs they are.
    # Figs. 9-10 and the dispersion table above plot those substituted values,
    # while the compute CSV holds the original ones, so this block is what
    # tells the two apart. It is derived from the `energy_source` column that
    # `_substitute_long_window` sets, so it cannot disagree with the figures.
    substitution = {
        "longwin_collection": _LONGWIN_COLLECTION,
        "threshold_s": ENERGY_MIN_WINDOW_S,
        "n_pairs_total": 0,
        "n_substituted": 0,
        "pairs": [],
    }
    if paired is not None and "energy_source" in paired.columns:
        sub = paired[paired["energy_source"] == "long_window"]
        substitution["n_pairs_total"] = int(len(paired))
        substitution["n_substituted"] = int(len(sub))
        substitution["pairs"] = [
            {"model": r.get("model"), "batch_size": int(r["batch_size"]),
             "seed": int(r["seed"])}
            for _, r in sub.iterrows()
            if {"batch_size", "seed"} <= set(sub.columns)
        ]

    payload = {
        "source_csv": str(csv_path),
        "short_window_substitution": substitution,
        "training_benchmark": {
            "cells": int(len(df)),
            "hardware": hw_counts.to_dict("records") if len(hw_counts) else [],
            "mismatched_pairs": mismatched,
        },
        "generation_benchmark": {
            "files": len(gen_hw),
            "gpus": gen_gpus,
            "per_file": gen_hw,
        },
        "dispersion": dispersion,
    }

    out_dir = _pub_dir(collection_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "compute_tables.json"
    out_json.write_text(json.dumps(payload, indent=2))

    lines = ["# Compute benchmark tables", "",
             f"Source: `{csv_path}`", "",
             "## Hardware per benchmark", ""]
    if len(hw_counts):
        lines.append("| " + " | ".join(hw_cols + ["cells"]) + " |")
        lines.append("|" + "---|" * (len(hw_cols) + 1))
        for _, r in hw_counts.iterrows():
            lines.append("| " + " | ".join(
                [str(r[c]) for c in hw_cols] + [str(int(r["cells"]))]) + " |")
    lines += ["",
              f"Mismatched QLoRA/full pairs: **{len(mismatched)}**"
              f"{' — none, so every pair in Figs 8-9 is matched by construction.' if not mismatched else ':'}",
              ""]
    for m in mismatched:
        lines.append(f"- {m['model']} bs={m['batch_size']} seed={m['seed']}: "
                     f"full on {m['full_gpu']}, QLoRA on {m['qlora_gpu']}")
    lines += ["",
              f"Generation benchmark: {len(gen_hw)} runs on "
              f"{', '.join(gen_gpus) if gen_gpus else 'unknown hardware'}.", "",
              "## Dispersion of the headline compute differences", "",
              "Percentage difference (QLoRA − full) / full, over paired "
              "configurations.", "",
              "| metric | n | mean | median | geometric | min | max | adverse |",
              "|---|---|---|---|---|---|---|---|"]
    for r in dispersion:
        lines.append(
            f"| {r['metric']} | {r['n_pairs']} | {r['mean_pct']:+.2f}% | "
            f"{r['median_pct']:+.2f}% | {r['geometric_pct']:+.2f}% | "
            f"{r['min_pct']:+.1f}% | {r['max_pct']:+.1f}% | "
            f"{r['adverse_pairs']}/{r['n_pairs']} |")
    lines += ["",
              "*adverse* counts configurations moving in the direction that "
              "disfavours QLoRA (more memory, more power, more energy, lower "
              "throughput).", ""]
    out_md = out_dir / "compute_tables.md"
    out_md.write_text("\n".join(lines))

    print(f"Saved → {out_json}")
    print(f"Saved → {out_md}")
    return out_md


# ═══════════════════════════════════════════════════════════════════════════
# 7b.  Gen compute heatmap — 0.25 increment legend
# ═══════════════════════════════════════════════════════════════════════════

def plot_gen_compute_heatmap(collection_name: str) -> list[Path] | None:
    from _analysis.gen_benchmark_analysis import (
        _seed_aligned_pair, METRICS as GEN_METRICS,
    )

    # The INPUT is pinned to `_GEN_BENCHMARK_COLLECTION`, the sweep Fig. 10
    # reports; a CSV of the same name exists in other collections. The OUTPUT
    # still follows `collection_name`.
    csv_path = (stage_dir("benchmark", _GEN_BENCHMARK_COLLECTION)
                / "gen-benchmark-perfs.csv")
    if not csv_path.exists():
        print(f"  Skipping gen compute heatmap — {csv_path} not found")
        return None

    df = pd.read_csv(csv_path)
    # Fixed left→right column order for the figure.
    models = [m for m in GEN_COMPUTE_MODEL_ORDER if m in GENERATIVE_MODELS]
    models += [m for m in GENERATIVE_MODELS if m not in models]
    seeds = SEEDS
    n_metrics = len(GEN_METRICS)
    n_models = len(models)

    metric_labels = [m[0] for m in GEN_METRICS]
    ratio_matrix = np.full((n_metrics, n_models), np.nan)
    half_matrix = np.full((n_metrics, n_models), np.nan)

    for i, (label, col, kind) in enumerate(GEN_METRICS):
        for j, model in enumerate(models):
            pair = _seed_aligned_pair(df, model, col, seeds)
            if pair is None:
                continue
            full_vals, q_vals = pair
            if kind == "latency":
                geo, hw, _, _ = compute_paired_stats(q_vals, full_vals)
            else:
                geo, hw, _, _ = compute_paired_stats(full_vals, q_vals)
            ratio_matrix[i, j] = geo
            half_matrix[i, j] = hw

    pct_matrix = (ratio_matrix - 1.0) * 100
    pct_hw = half_matrix * 100

    model_display = [GEN_MODEL_DISPLAY_NAMES.get(m, m) for m in models]
    mean_df = pd.DataFrame(pct_matrix, index=metric_labels, columns=model_display)
    half_df = pd.DataFrame(pct_hw, index=metric_labels, columns=model_display)

    vmin, vmax = -100, 100

    fig, ax = plt.subplots()
    _draw_compute_heatmap(ax, fig, mean_df, half_df, metric_labels, model_display,
                          _compute_get_color,
                          # No in-canvas title: the figure's caption already
                          # names it.
                          "",
                          draw_legend=True, vmin=vmin, vmax=vmax, invert_color=True,
                          xlabel="Model", xlabel_padding=0.2, xlabel_rotate=15, ylabel="Metric",
                          cbar_match_height=True, cbar_width=0.2, cell_sizing=(0.85, 0.6, 0.02), small_map=True)
    _fit_canvas(fig, ax, WIDTH_TWO_THIRD_IN)

    out = _save_dual(fig, collection_name, "uncon_compute_heatmap.png",
                     category="uncon_compute", formats=(".svg", ".png", ".eps"))
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 8a.  Combined base_{full,qlora} CKA heatmaps
# ═══════════════════════════════════════════════════════════════════════════

def plot_base_cka_combined(collection_name: str) -> Path:
    bf_sum = _load_npy_summary(collection_name, "base_full_cka_depth_mean_std.npy")
    bq_sum = _load_npy_summary(collection_name, "base_qlora_cka_depth_mean_std.npy")

    model_keys, model_labels, brackets = _grouped_row_layout(
        [m for m in MODEL_MAP if m in bf_sum])

    out = _pub_dir(collection_name) / "ft_rep_base_cka_combined.png"
    return combine_heatmaps_horizontal(
        panels=[
            {"summary": bf_sum, "keys": model_keys, "labels": model_labels,
             "title": "Base-Full", "brackets": brackets},
            {"summary": bq_sum, "keys": model_keys, "labels": model_labels,
             "title": "Base-QLoRA"},
        ],
        out_path=out,
        cbar_label="Mean CKA",
        shared_xlabel=True,
        ylabel="Model",
    )


# ═══════════════════════════════════════════════════════════════════════════
# 9.  Length-binned structural and secondary-structure metrics
# ═══════════════════════════════════════════════════════════════════════════

STRUCTURAL_METRICS_PUB = [
    ("foldseek_passed", "FS Pass Rate"),
    ("avg_lddt",        "FS LDDT"),
    ("avg_alntmscore",  "FS Align Score"),
    ("avg_prob",        "FS Homology"),
    ("boltz_avg_plddt", "Boltz2 pLDDT"),
    ("boltz_avg_ptm",   "Boltz2 pTM"),
]

SS_DISORDER_METRICS = [
    ("avg_helix",    "Helix Fraction"),
    ("avg_sheet",    "Sheet Fraction"),
    ("avg_coil",     "Coil Fraction"),
    ("avg_disorder", "Disorder Prob"),
]


def _length_sort_key(label) -> int:
    try:
        return int(str(label).split("-")[0])
    except (ValueError, AttributeError):
        return 0


def plot_length_and_ss_fixed(collection_name: str) -> Path:
    from _analysis.gen_analysis import load_summary_results
    output_dir = stage_dir("unconditional", collection_name)
    model_names = list(GENERATIVE_MODELS)
    seeds = SEEDS

    df = load_summary_results(output_dir, model_names, seeds)
    bins = sorted(df["length_bin"].dropna().unique().tolist(), key=_length_sort_key)
    metrics = STRUCTURAL_METRICS_PUB + SS_DISORDER_METRICS

    n_metrics = len(metrics)
    n_bins = len(bins)
    n_models = len(model_names)

    fig, axes = plt.subplots(
        n_metrics, n_bins,
        figsize=(WIDTH_FULL_IN, min(WIDTH_FULL_IN * 1.35, 9.0)),
        sharex=True, sharey="row", layout="constrained",
    )
    if n_metrics == 1:
        axes = axes[np.newaxis, :]
    if n_bins == 1:
        axes = axes[:, np.newaxis]

    x = np.arange(n_models)
    width = 0.34

    for col_idx, bin_label in enumerate(bins):
        bin_df = df[df["length_bin"] == bin_label]
        for row_idx, (metric_col, metric_label) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            for offset, condition, color in [
                (-width / 2, "full", FULL_COLOR),
                (width / 2, "quantized", QLORA_COLOR),
            ]:
                # Each bar is the mean over the three generation seeds with a
                # 95% t-interval, the same rule as `plot_profile`, so the two
                # figures can be read against each other. Errors are clipped
                # at zero only for drawing: several metrics are bounded at 0 and
                # a bar whose interval crosses it would otherwise render below
                # the axis.
                means, errs = [], []
                for model_name in model_names:
                    cond_df = bin_df[(bin_df["model"] == model_name)
                                     & (bin_df["type"] == condition)]
                    per_seed = np.array(
                        [[cond_df[cond_df["seed"] == sd][metric_col].mean()]
                         for sd in seeds], dtype=float)
                    means.append(float(np.nanmean(per_seed)))
                    errs.append(float(_seed_ci_halfwidth(per_seed)[0]))
                means_arr = np.asarray(means, dtype=float)
                errs_arr = np.nan_to_num(np.asarray(errs, dtype=float), nan=0.0)
                lower = np.minimum(errs_arr, means_arr)
                ax.bar(x + offset, means_arr, width, color=color, alpha=0.85,
                       edgecolor="#222222", linewidth=0.3,
                       yerr=np.vstack([lower, errs_arr]), capsize=1.2,
                       error_kw={"elinewidth": 0.5, "capthick": 0.5,
                                 "ecolor": "#333333"})

            if col_idx == 0:
                # Ten stacked rows leave each one shorter than a rotated
                # label like "FS Align Score", so neighbouring row labels run
                # into each other. Shrink any that does not fit its own row.
                lab = ax.set_ylabel(metric_label, fontsize=FS_LABEL)
                fig.canvas.draw()
                rend = fig.canvas.get_renderer()
                row_px = ax.get_window_extent(rend).height
                lab_px = lab.get_window_extent(rend).height
                if lab_px > row_px:
                    lab.set_fontsize(max(FS_LABEL * row_px / lab_px,
                                         0.65 * FS_LABEL))
            if row_idx == 0:
                ax.set_title(f"{bin_label}", fontsize=FS_TITLE)
            if row_idx == n_metrics - 1:
                ax.set_xticks(x)
                ax.set_xticklabels(
                    [GEN_MODEL_DISPLAY_NAMES.get(m, m) for m in model_names],
                    rotation=45, ha="right", fontsize=FS_TICK,
                )
            else:
                ax.set_xticks(x)
                ax.set_xticklabels([])

            # Consistent decimal formatting on y-axis (dense small-multiple axis
            # keeps a slightly smaller tick than the shared FS_TICK).
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
            ax.tick_params(axis="y", labelsize=FS_TICK - 1)
            ax.grid(axis="y", alpha=0.3, linewidth=0.4)

    # Shared "Bin (length)" header centred above all columns (above the per-column
    # bin-number titles), spanning the full grid width.
    gs_full = axes[0, 0].get_gridspec()
    header = _blank_span_axes(fig, gs_full[0, :])
    header.set_title("Bin (length)", fontsize=FS_LABEL, pad=18)

    # This grid is 10 metrics x 3 length bins. Letters go on the COLUMNS -- the
    # three length bins -- because that is the axis the text refers to; the rows
    # are named by their own y labels. Thirty letters would be unreadable.
    # Fig. S4's caption defines no panels; the columns are length bins named
    # in the caption text. No letters.

    # Shared x ("Model") + y ("Characteristic (value)") labels centred on the
    # whole grid, outside the bottom model tick labels and the per-row metric
    # labels respectively.
    shared = _blank_span_axes(fig, gs_full[:, :])
    shared.set_xlabel("Model", fontsize=FS_LABEL, labelpad=40)
    shared.set_ylabel("Characteristic (value)", fontsize=FS_LABEL, labelpad=36)

    # The top strip is reserved for the legend by shortening the layout
    # rectangle, and the legend is then placed in it at a fixed figure
    # position. An `outside upper center` legend is packed flush against the
    # axes block -- which includes the "Bin (length)" header -- so the two
    # touched, and the header's own `pad` cannot separate them: it moves the
    # plots down, not the header up.
    fig.get_layout_engine().set(
        w_pad=0.01,
        h_pad=0.01,
        wspace=0.,
        hspace=0.,
        rect=(0.0, 0.0, 1.0, 0.962),
    )

    handles = [
        plt.Line2D([], [], color=FULL_COLOR, linewidth=6, label="Full"),
        plt.Line2D([], [], color=QLORA_COLOR, linewidth=6, label="Quantized"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=2, fontsize=FS_LEGEND, frameon=False)

    out = _pub_dir(collection_name) / "uncon_characteristics_length_and_ss.png"
    for ext in PUB_FORMATS:
        fig.savefig(out.with_suffix(ext))
        print(f"Saved → {out.with_suffix(ext)}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Quantization vs low-rank adaptation decomposition
# ═══════════════════════════════════════════════════════════════════════════
# A QLoRA-versus-full contrast alone cannot attribute a result to quantization:
# the two arms differ in BOTH numerical precision and which parameters are
# trainable. The fp16 LoRA arm supplies the missing third cell and makes the
# effect separable:
#
#   QLoRA / Full   combined effect  (4-bit base + rank-8 adapters vs fp16 all-params)
#   LoRA  / Full   adaptation alone (fp16 base + rank-8 adapters vs fp16 all-params)
#   QLoRA / LoRA   quantization alone (4-bit vs fp16 base, adaptation held fixed)
#
# The third contrast is the one that isolates precision.

#: The three contrasts, each (numerator method, denominator method). Colour is
#: NOT part of this spec: in this figure colour encodes the TASK, and a contrast
#: is identified by its row and y label. A contrast is a ratio of two arms, so
#: no single arm colour describes it, and borrowing one would fight the
#: blue=full / orange=quantized / green=QLoRA convention used elsewhere.
ARM_CONTRASTS: dict[str, tuple[str, str]] = {
    "QLoRA / Full":  ("qlora", "full"),
    "LoRA / Full":   ("lora",  "full"),
    "QLoRA / LoRA":  ("qlora", "lora"),
}

#: Collection holding the fp16 LoRA aggregate the decomposition needs: the only
#: aggregate carrying `lora_seed_*` columns, so the LoRA arm cannot be read
#: from an arbitrary `collection_name`. The INPUT is fixed here and the OUTPUT
#: still follows `collection_name`.
_LORA_COLLECTION = "lora_arm"

#: Default baseline aggregate for the full/qlora arms: the last-block
#: aggregate, not `finetuning-perfs.csv` (see `_perf_csv` for the difference).
ARM_BASELINE_CSV = Path(OUTPUT_PATH) / "finetuning" / LAST_BLOCK_CSV_NAME

#: Parity dead-band drawn behind the ratio axes (±2%), matching NeutralBandNorm.
ARM_PARITY_BAND = 0.02

#: Marker and vertical stagger per task. Colour comes from the shared
#: DATASET_COLORS; shape is redundant with it so the two tasks stay separable in
#: greyscale and for colour-vision deficiency. One model therefore needs one row
#: label instead of two.
ARM_DATASET_MARKERS: dict[str, tuple[str, float]] = {
    "gfp": ("o", 0.30),
    "secondary_structure": ("^", -0.30),
}

#: Marker for a value pooled over BOTH tasks (dark diamond, forest convention).
ARM_POOLED_MARKER = "D"


def _seed_cols(method: str) -> list[str]:
    return [f"{method}_seed_{i}" for i in (1, 2, 3)]


def load_arm_decomposition(
    collection_name: str,
    baseline_csv: Path | None = None,
) -> pd.DataFrame:
    """Join the fp16 LoRA arm onto the full/QLoRA aggregate.

    Reads `finetuning/finetuning-perfs.csv` from `_LORA_COLLECTION` (built by
    `build_perf_csv(..., methods=("lora",))` over the merged per-seed runs) and
    inner-joins it on (model_name, dataset_name) with `baseline_csv`, which
    defaults to the last-block aggregate.

    `collection_name` is accepted so callers read uniformly and is deliberately
    ignored for the INPUT; it still selects where the figure is written. See
    `_LORA_COLLECTION`.

    Aborts if the join drops any LoRA cell, because a silently missing baseline
    would quietly shrink the figure rather than fail.
    """
    lora_csv = stage_dir("finetuning", _LORA_COLLECTION) / PERF_CSV_NAME
    if not lora_csv.exists():
        raise FileNotFoundError(
            f"No LoRA aggregate at {lora_csv}. Build it first with\n"
            f"  build_perf_csv({_LORA_COLLECTION!r}, methods=('lora',), ...)"
        )
    base_csv = Path(baseline_csv) if baseline_csv is not None else ARM_BASELINE_CSV
    if not base_csv.exists():
        raise FileNotFoundError(f"No full/QLoRA baseline aggregate at {base_csv}.")

    lora = pd.read_csv(lora_csv)
    base = pd.read_csv(base_csv)
    df = lora.merge(base, on=["model_name", "dataset_name"], how="left")

    needed = _seed_cols("lora") + _seed_cols("full") + _seed_cols("qlora")
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"Decomposition inputs are missing columns: {missing_cols}")
    dropped = df[df[_seed_cols("full")].isna().any(axis=1)]
    if not dropped.empty:
        listed = "\n  - ".join(
            f"model={r.model_name!r}, dataset={r.dataset_name!r}" for r in dropped.itertuples()
        )
        raise RuntimeError(
            f"{len(dropped)} LoRA cell(s) have no full/QLoRA baseline in {base_csv.name}:\n"
            f"  - {listed}\n"
            "The decomposition needs all three arms for every cell."
        )
    return df


def _pooled_contrast_stats(df: pd.DataFrame, num: str, den: str) -> tuple[float, float, float, int]:
    """Two-stage pooled geometric mean ratio over every (model, dataset) cell.

    Stage 1 takes each cell's mean log ratio over its 3 paired seeds; stage 2
    averages those cell means and puts a t interval on them with df = n_cells−1.
    Seeds are paired within a cell, so stage 1 removes the seed variance and
    stage 2's spread is genuine between-cell variation.

    Returns (geometric mean, lower 95%, upper 95%, n_cells).
    """
    mu = np.array([
        np.mean(np.log(
            np.asarray(r[_seed_cols(num)], dtype=float)
            / np.asarray(r[_seed_cols(den)], dtype=float)
        ))
        for _, r in df.iterrows()
    ])
    n = len(mu)
    se = np.std(mu, ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return float(np.exp(mu.mean())), float(np.exp(mu.mean() - t_crit * se)), \
           float(np.exp(mu.mean() + t_crit * se)), n


def _ratio_ticks(lo: float, hi: float) -> list[float]:
    """Decimal ticks covering [lo, hi] and always including parity, at a step
    chosen so the labels stay legible in a narrow panel: these axes are shared
    between a wide and a narrow panel, and at 0.02 the narrow one runs "1.00"
    into "1.02"."""
    span = hi - lo
    step = 0.01 if span <= 0.04 else 0.02 if span <= 0.08 else 0.05
    k0, k1 = int(np.floor((lo - 1.0) / step)), int(np.ceil((hi - 1.0) / step))
    return [round(1.0 + k * step, 4) for k in range(k0, k1 + 1)]


def _ratio_axis(ax, lo: float, hi: float) -> None:
    """Style a ratio x-axis: log scale (so r and 1/r sit equidistant from
    parity), a dashed parity line at 1.0, a shaded +/-ARM_PARITY_BAND dead-band
    matching NeutralBandNorm, and plain decimal ticks."""
    ax.set_xscale("log")
    ax.axvspan(1 - ARM_PARITY_BAND, 1 + ARM_PARITY_BAND,
               color=PARITY_LINE_COLOR, alpha=0.45, lw=0, zorder=0)
    ax.axvline(1.0, color="#888888", ls="--", lw=0.7, zorder=1)
    ax.set_xlim(lo, hi)
    ticks = [t for t in _ratio_ticks(lo, hi) if lo <= t <= hi]
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)


def plot_arm_decomposition(collection_name: str = PUBLISHED_COLLECTION,
                           baseline_csv: Path | None = None,
                           mirror_to_published: bool = False) -> list[Path]:
    """Figure: quantization separated from low-rank adaptation.

    Panel (a) - the three contrasts, each shown per task and pooled over both,
    as geometric mean ratios with 95% CIs. Reads as the decomposition: the
    combined QLoRA/Full effect and the adaptation-only LoRA/Full effect
    coincide, and the precision-only QLoRA/LoRA contrast sits on parity. Per
    task as well as pooled, so a reader can see the null is not an average of
    two opposite task effects.

    Panel (b) - the precision-only contrast per cell, so the null is shown to
    hold everywhere rather than only on average. One row per model, the two
    tasks staggered within the row, families bracketed down the left exactly as
    in the ft_perf heatmap, and the pooled estimate as a diamond below a rule.

    Encoding, shared by both panels: COLOUR AND SHAPE both encode the task
    (DATASET_COLORS + ARM_DATASET_MARKERS, redundant so it survives greyscale
    and colour-vision deficiency); a value pooled over both tasks is a dark
    diamond; the contrast is given by the row label in (a) and by the whole
    panel in (b).

    Why geometric and not arithmetic means: every quantity here is a RATIO, and
    ratios are only symmetric on a log scale - 1.25x and 0.8x are the same
    deviation in opposite directions, but average arithmetically to 1.025x, a
    spurious 2.5% effect. `compute_paired_stats` therefore averages log ratios
    and exponentiates, which is the geometric mean, and the CI is built on the
    log scale for the same reason. Both panels are geometric means; they differ
    only in what they average OVER - (a) across cells, (b) across the 3 paired
    seeds of one cell - so the two x labels are not identical.

    Both panels share one x range, derived from the plotted intervals so no
    whisker is ever clipped, which also makes (a) and (b) directly comparable.

    Writes `pub_arm_decomposition.{svg,png}` to `figures/publication/` and
    `figures/ft_perf/` of `collection_name`, plus a sidecar JSON of every
    plotted statistic. With `mirror_to_published=True` and a `collection_name`
    other than `PUBLISHED_COLLECTION`, the figure is additionally written into
    the published collection; the default is False, so a render into a scratch
    collection stays inside it.
    """
    df = load_arm_decomposition(collection_name, baseline_csv)
    datasets = [d for d in ARM_DATASET_MARKERS if d in set(df.dataset_name)]
    ordered, row_labels, brackets = _grouped_row_layout(sorted(set(df.model_name)))

    # ── statistics first, so the shared axis range can cover every interval ─
    pooled: dict[str, dict] = {}
    for label, (num, den) in ARM_CONTRASTS.items():
        g, lo, hi, n = _pooled_contrast_stats(df, num, den)
        entry = {"both_tasks": {"geo_mean": g, "ci_low": lo, "ci_high": hi, "n_cells": n}}
        for ds in datasets:
            g_d, lo_d, hi_d, n_d = _pooled_contrast_stats(df[df.dataset_name == ds], num, den)
            entry[ds] = {"geo_mean": g_d, "ci_low": lo_d, "ci_high": hi_d, "n_cells": n_d}
        pooled[label] = entry

    num, den = ARM_CONTRASTS["QLoRA / LoRA"]
    cells: list[dict] = []
    for idx, m in enumerate(ordered):
        for ds in datasets:
            r = df[(df.model_name == m) & (df.dataset_name == ds)]
            if r.empty:
                continue
            r = r.iloc[0]
            g, _hw, lo, hi = compute_paired_stats(
                r[_seed_cols(den)].to_numpy(dtype=float),
                r[_seed_cols(num)].to_numpy(dtype=float),
            )
            cells.append({"model": m, "label": MODEL_MAP.get(m, m), "dataset": ds,
                          "row": idx, "geo_mean": g, "ci_low": lo, "ci_high": hi})

    bounds = [v for e in pooled.values() for d in e.values() for v in (d["ci_low"], d["ci_high"])]
    bounds += [c["ci_low"] for c in cells] + [c["ci_high"] for c in cells]
    pad = 0.18 * (max(bounds) - min(bounds))
    x_lo, x_hi = min(bounds) - pad, max(bounds) + pad

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(WIDTH_FULL_IN, WIDTH_FULL_IN * 0.46),
        gridspec_kw={"width_ratios": [1.1, 1.25]}, layout="constrained",
    )
    # A wide gutter: panel b carries its own y labels AND a family-bracket
    # column outside them, which at the default spacing run up against panel
    # a's value annotations and leave the "b" letter nowhere to sit.
    fig.get_layout_engine().set(w_pad=0.10, wspace=0.18)

    def _point(ax, x, y, lo, hi, *, mk, color, ms, lw=1.0, cap=2.2, z=3):
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=mk, color=color, ms=ms,
                    mec="#222222", mew=0.4, elinewidth=lw, capsize=cap,
                    capthick=0.8, zorder=z)

    # ── (a) decomposition, per task and pooled ─────────────────────────────
    labels = list(ARM_CONTRASTS)
    for i, label in enumerate(labels):
        y = len(labels) - 1 - i
        for ds in datasets:
            mk, dy = ARM_DATASET_MARKERS[ds]
            st = pooled[label][ds]
            _point(ax_a, st["geo_mean"], y + dy, st["ci_low"], st["ci_high"],
                   mk=mk, color=DATASET_COLORS[ds], ms=3.8, lw=0.9, cap=1.9)
        st = pooled[label]["both_tasks"]
        _point(ax_a, st["geo_mean"], y, st["ci_low"], st["ci_high"],
               mk=ARM_POOLED_MARKER, color=POOLED_COLOR, ms=4.8, lw=1.2, z=4)
        # Pooled % right-aligned in the panel: above the diamond it would land
        # under the GFP marker a third of a row up.
        ax_a.annotate(f"{100 * (st['geo_mean'] - 1):+.2f}%", xy=(0.985, y),
                      xycoords=("axes fraction", "data"), ha="right", va="center",
                      fontsize=FS_ANNOT, color=POOLED_COLOR)
    ax_a.set_yticks(range(len(labels)))
    ax_a.set_yticklabels(labels[::-1], fontsize=FS_TICK)
    ax_a.set_ylim(-0.75, len(labels) - 0.25)
    _ratio_axis(ax_a, x_lo, x_hi)
    ax_a.set_xlabel("Geometric Mean Ratio", fontsize=FS_LABEL)

    # ── (b) precision-only contrast, per cell ──────────────────────────────
    n_rows = len(ordered)
    row_y = lambda idx: n_rows - 1 - idx
    for c in cells:
        mk, dy = ARM_DATASET_MARKERS[c["dataset"]]
        _point(ax_b, c["geo_mean"], row_y(c["row"]) + dy, c["ci_low"], c["ci_high"],
               mk=mk, color=DATASET_COLORS[c["dataset"]], ms=3.6, lw=0.9, cap=1.8)

    st = pooled["QLoRA / LoRA"]["both_tasks"]
    y_sum = -1.5
    ax_b.axhline(-0.75, color="#bbbbbb", lw=0.5)
    _point(ax_b, st["geo_mean"], y_sum, st["ci_low"], st["ci_high"],
           mk=ARM_POOLED_MARKER, color=POOLED_COLOR, ms=5.0, lw=1.3, cap=2.5, z=4)

    ax_b.set_yticks([row_y(i) for i in range(n_rows)] + [y_sum])
    # Cell count stays in the caption and the sidecar JSON, not on the tick --
    # the row is self-evidently the pool of the rows above it.
    ax_b.set_yticklabels(row_labels + ["Pooled"], fontsize=FS_TICK)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.set_ylim(y_sum - 0.85, n_rows - 0.4)
    _ratio_axis(ax_b, x_lo, x_hi)
    ax_b.set_xlabel("QLoRA / LoRA Geometric Mean Ratio", fontsize=FS_LABEL)

    handles = [mlines.Line2D([], [], color=DATASET_COLORS[ds], marker=ARM_DATASET_MARKERS[ds][0],
                             ls="none", ms=3.6, mec="#222222", mew=0.4,
                             label=DATASET_MAP.get(ds, ds)) for ds in datasets]
    handles.append(mlines.Line2D([], [], color=POOLED_COLOR, marker=ARM_POOLED_MARKER,
                                 ls="none", ms=4.4, mec="#222222", mew=0.4,
                                 label="Both tasks"))
    fig.legend(handles=handles, loc="outside right center", fontsize=FS_LEGEND,
               frameon=False, borderpad=0.3, handletextpad=0.4, labelspacing=0.5)

    # Family brackets last: they measure realised tick-label pixel extents, so
    # every label must already be set.
    _draw_row_brackets(
        ax_b, brackets,
        y_span=lambda start, count: (row_y(start + count - 1) - 0.42,
                                     row_y(start) + 0.42),
    )

    _panel_labels([ax_a, ax_b], dx=-30)

    out = _save_dual(fig, collection_name, "pub_arm_decomposition.png", category="ft_perf")
    # This arm lives in its own collection, but the figure is a main-text one,
    # so `mirror_to_published` offers a second write into the published
    # collection's publication/ dir, where the rest of the paper's figures are
    # assembled from. Rendering both copies from one figure object keeps them
    # from drifting, which a manual copy would not.
    #
    # The mirror is OPT-IN (`--mirror` on the CLI) because it writes outside
    # `collection_name`: with it on, a render into any scratch collection also
    # replaces the published figure. Off, a render never writes outside the
    # collection it names.
    #
    # Note also that this second save re-exports the SAME figure object after
    # the first save, and matplotlib's layout solver returns slightly different
    # sub-pixel coordinates on the second pass. The published copy therefore
    # differs from the collection copy by a few hundred lines of coordinates
    # while being identical in data -- `pub_arm_decomposition_stats.json` is
    # byte-identical between them.
    if mirror_to_published and collection_name != PUBLISHED_COLLECTION:
        _save_dual(fig, PUBLISHED_COLLECTION, "pub_arm_decomposition.png",
                   category="ft_perf")
    plt.close(fig)

    sp = _pub_dir(collection_name) / "pub_arm_decomposition_stats.json"
    sp.write_text(json.dumps({
        "pooled": pooled,
        "per_cell_qlora_over_lora": cells,
        "x_range": [x_lo, x_hi],
        "row_order": ordered,
        "datasets": datasets,
        "baseline_csv": str(baseline_csv or ARM_BASELINE_CSV),
    }, indent=2))
    print(f"Saved → {sp}")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Driver
# ═══════════════════════════════════════════════════════════════════════════

FIGURE_REGISTRY = {
    "heatmap":            plot_heatmap_publication,
    "barplots":           plot_perf_barplots,
    "scatter_esm2":       plot_size_scatter_esm2,
    "cka_combined":       plot_cka_combined,
    "probe_full_contrast": plot_probe_full_contrast_combined,
    "probe_base_qlora_4panel": plot_probe_base_qlora_4panel_combined,
    "profile":            plot_profile,
    "hexbin":           plot_kl_hexbin_shared_fixed,
    "kl_entropy":       plot_kl_vs_entropy_legend_outside,
    "kl_position":      plot_kl_vs_position_legend_outside,
    "kl_combined":      plot_kl_combined,
    "kl_length":        plot_kl_length_combined,
    "compute":          plot_compute_heatmaps,
    "energy_throughput": plot_energy_throughput,
    "compute_tables":   write_compute_tables,
    "gen_compute":      plot_gen_compute_heatmap,
    "base_cka":         plot_base_cka_combined,
    "length_ss":        plot_length_and_ss_fixed,
    "arm_decomp":       plot_arm_decomposition,
}

#: The contract every registry entry obeys, because the driver can only tell a
#: skip from a success if the targets agree on it:
#:   list[Path] / Path  it wrote these files, and every one must exist
#:   None               its input is not in this collection; nothing written
#:   raise              it failed
#: A bare `Path()` is NOT a skip signal and no target may return one:
#: `PosixPath('.').exists()` is True, so the driver's artefact check accepts it
#: and reports a missing-input skip as a success. A skip is `None`.


def main():
    """
    CLI entry point: run every registered figure target, or the `--only` subset.

    `--collection` defaults to `"."`, the output ROOT, because that is where
    the published archive lives and it is the value every real invocation
    passes.

    `--mirror` / `--no-mirror` (default: no mirror) controls whether a target
    that has a main-text copy in the published collection — currently only
    `arm_decomp` — also writes there when `--collection` names some other
    collection. Off by default, so a render into a scratch collection never
    writes outside it; pass `--mirror` to refresh the published copy.

    Each target is reported as one of three outcomes — wrote / skipped
    (missing input) / failed — and both of the last two exit non-zero. The
    outcome is decided on the FILES a target reports, not on it returning
    without raising; see the contract above `FIGURE_REGISTRY`.
    """
    parser = argparse.ArgumentParser(description="Publication figure generator")
    parser.add_argument("--collection", default=".")
    parser.add_argument("--only", default=None,
                        help=f"Comma-separated subset of: {','.join(FIGURE_REGISTRY)}")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Also write main-text figures into the published "
                             "collection when --collection names another one. "
                             "Off by default: a render then writes only inside "
                             "the collection it names.")
    args = parser.parse_args()

    targets = list(FIGURE_REGISTRY.keys())
    if args.only:
        targets = [t.strip() for t in args.only.split(",")]

    font = _assert_metric_compatible_font()

    print(f"Collection: {args.collection}")
    print(f"Output dir: {_pub_dir(args.collection)}")
    print(f"Font:       {font}")
    print(f"Targets: {targets}\n")

    wrote: list[str] = []
    skipped: list[tuple[str, str]] = []
    failures: list[tuple[str, str]] = []
    for name in targets:
        fn = FIGURE_REGISTRY.get(name)
        if fn is None:
            print(f"Unknown target: {name!r}")
            failures.append((name, "unknown target"))
            continue
        print(f"── {name} ──")
        try:
            if name == "arm_decomp":
                out = fn(args.collection, mirror_to_published=args.mirror)
            else:
                out = fn(args.collection)
            # The artefact check lives INSIDE the try, so a target that returns
            # something unexpected is reported as that one target failing
            # rather than aborting the run before the targets after it are
            # rendered: e.g. a TypeError from coercing a returned list of paths
            # has to be caught by this handler, not escape it.
            if out is None:
                status, detail = "skipped", "input not present in this collection"
            else:
                written = list(out) if isinstance(out, (list, tuple)) else [out]
                missing = [str(o) for o in written if o is None or not Path(o).exists()]
                if not written:
                    status, detail = "failed", "returned no path"
                elif missing:
                    status, detail = "failed", f"reported {missing} but they do not exist"
                else:
                    status, detail = "wrote", f"{len(written)} file(s)"
        except Exception as exc:
            status, detail = "failed", repr(exc)

        if status == "wrote":
            wrote.append(name)
        elif status == "skipped":
            print(f"  SKIPPED: {detail}")
            skipped.append((name, detail))
        else:
            print(f"  ERROR: {detail}")
            failures.append((name, detail))
        print()

    print(f"Summary: {len(wrote)} wrote, {len(skipped)} skipped (missing input), "
          f"{len(failures)} failed, of {len(targets)} target(s)")
    for name, why in skipped:
        print(f"  - SKIPPED {name}: {why}")
    for name, why in failures:
        print(f"  - FAILED  {name}: {why}")

    # A skip exits non-zero as well as a failure. Nothing distinguishes the two
    # for a caller re-rendering the paper: a figure that was never written is
    # missing whether its input was absent or its code raised. The distinction
    # is in the message, which is where it is actionable.
    if failures or skipped:
        sys.exit(1)

    # Read the exported figures back and check they drew the panel
    # letters their captions declare. Only meaningful over a full render, so
    # it is skipped for a --only subset.
    if not args.only:
        from _analysis.panel_label_audit import audit_dir
        ok, problems = audit_dir(_pub_dir(args.collection))
        print(f"[panel-labels] {ok} of {ok + len(problems)} figures match their caption spec")
        for prob in problems:
            print(f"[panel-labels MISMATCH] {prob}")
        if problems:
            sys.exit(1)

    print(f"Done. {len(targets)} target(s), all wrote their files.")


if __name__ == "__main__":
    main()
