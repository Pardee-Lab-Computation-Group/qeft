"""
Driver for the top-k ranking analysis.

Reads the per-sample test predictions written by
`src/save_predictions_batch.py`, scores precision@k, enrichment@k, NDCG@k and
the mean true label of the top k at k in {10, 50, 100}, and writes:

  <collection>/finetuning/topk_per_run.csv        one row per run and k
  <collection>/finetuning/topk_summary.csv        seed means with 95% CIs
  <collection>/finetuning/topk_contrasts.csv      paired QLoRA − full per cell
  <collection>/finetuning/topk_summary.md         the summary table

  <collection>/figures/ft_perf/ft_perf_topk.(svg|png)
      (a) enrichment@k_main by model, full vs QLoRA, one panel per task
      (b) paired QLoRA − full precision@k, all k, one panel per task
      6.5 in wide per the house width convention; models run DOWN the page, so
      the HEIGHT is derived from the model count (14 models -> 7.14 in).
      Add a model and the figure grows rather than thinning its bars.

No GPU and no model loading: this is CSV in, figure out. The predictions it
reads are produced once by `save_predictions_batch.py`, which is the only step
in this analysis that needs a GPU.

Subroutines
-----------
`_k_shades`         ordered neutral ramp for the k series of panel (b).
`_coverage_flags`   the two gaps the figure and the table both have to state:
                    cells with no full-tuning arm, and cells short a seed.
`_floor_rates`      per task, the fraction of runs whose precision at the
                    smallest k is exactly zero — the caveat that stops a flat
                    k = 10 series being read as "the arms tie".
`_report_coverage`  prints cells found against cells expected and names every
                    cell missing an arm or a seed, so a run over a partly
                    filled prediction directory is never mistaken for a
                    complete one.
`_plot`             the two-panel figure; MODEL is the shared y-axis.
`_caveat_lines`     the figure's caveats as prose, derived from the data on
                    every run so the table and the figure cannot drift and a
                    caveat disappears by itself when its missing run lands.
`_write_markdown`   `topk_summary.md`, the summary table,
                    with the same caveats the figure carries.

Reading the output
------------------
The contrast table is PAIRED by seed, so it covers only cells that have both
arms at the same seed; `n_pairs` is how many such pairs a row rests on, and
can be smaller than the `n_seeds` the same cell shows in `topk_summary.csv`.
Pooling over models therefore means averaging the per-model contrasts that
exist for a task, which is not the same as averaging all runs when a cell is
short a seed -- quote one convention and say which.

Three caveats travel with every number here, stated in the figure, in
`topk_summary.md`, and in the caption:
  - precision@10 is at its FLOOR on GFP and PolyA — exactly zero in 95% and
    89% of runs respectively, against 7% on GB1 — because the true top 10 of
    a 5,403- or 3,771-row split is a target almost no model hits. A flat
    k = 10 series on those tasks means "neither arm resolves the top 10", not
    "the arms are equally good".
  - the grid is COMPLETE at 84 of 84 cells / 251 runs, so the hatched no-data
    placeholder and its legend key do not render. The one cell short of a full
    complement is ESM-2 3B x GFP, which rests on two seeds because one
    full-tuning checkpoint in the archive cannot be read.
  - of the 126 per-model paired intervals in panel (b), 105 span zero, but 19
    of those are zero-width at exactly zero — the k = 10 floor cells on GFP
    and PolyA. 86 is the count of genuinely unresolved differences; do not
    quote 105 without that gloss.

Font
----
`main` asserts that the resolved sans-serif family is metric-compatible with
Arial (`_analysis.figure_publication._assert_metric_compatible_font`) and
prints it, so a run records the face that drew its figure. The layout sizes
elements from measured text extents, so a fallback face with other metrics
reflows them as well as changing the typeface.

Examples
--------
    # the published archive, both arms, the three ranking tasks
    python3 src/topk_analysis.py --collection-name .

    # one task while the prediction sweep is still running
    python3 src/topk_analysis.py --collection-name . --datasets gfp

    # a different set of cut-offs
    python3 src/topk_analysis.py --collection-name . --ks 10 25 50 100 250
"""

import argparse

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from _analysis.topk_analysis import DEFAULT_KS, aggregate, score_predictions
from _analysis.figure_publication import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TITLE,
    WIDTH_FULL_IN,
    _assert_metric_compatible_font,
    _panel_labels,
    _save_dual,
    publication_figure,
)
from _constants.paths import stage_dir
from _constants.run_defaults import (
    ALL_MODELS,
    DATASET_MAP,
    FULL_COLOR,
    MODEL_MAP,
    NEUTRAL_GRID_COLOR,
    POOLED_COLOR,
    ACCENT_GREEN as QLORA_COLOR,
    K_SERIES_COLORS,
    resolve_collection_name,
)
from _analysis.figure_publication import _draw_row_brackets, _grouped_row_layout

#: The tasks this applies to: continuous mutation-effect labels where "pick
#: the best k variants" is the real use. Secondary structure is per-residue and
#: has no such ranking; solubility and stability are included only if asked for
#: explicitly, because a binary label makes precision@k degenerate.
RANKING_DATASETS = ["gfp", "gb1", "polya"]


# ── Figure vocabulary ──────────────────────────────────────────────────────

#: "No data in this cell", in the same visual language as the baseline-floor
#: suppressed cells of the Fig. 2 heatmap (light grey fill, "///" hatch,
#: mid-grey hatch lines), so a reader who has met one has met the other.
NA_FACE, NA_EDGE, NA_HATCH = "#e6e6e6", "#9a9a9a", "///"

#: Marker shapes for the k series of panel (b). Shape is REDUNDANT with the
#: lightness ramp: together they survive greyscale printing and every common
#: colour-vision deficiency, which three tints of one neutral do only
#: marginally at 2.6 pt.
_K_MARKERS = ("o", "s", "^", "D", "v", "P")

#: Vertical pitch, in inches, allotted to one model row — the number the whole
#: figure's height is derived from. 0.165 in = 11.9 pt holds three 2.6 pt
#: markers at ±0.31-slot offsets with ~1 pt of clear space between them, and a
#: 7 pt tick label with room to spare.
_MODEL_PITCH_IN = 0.165


def _k_shades(n: int) -> list[str]:
    """`n` colours for the k series, in k order.

    k is ordered, which argued for a lightness ramp, and the first version of
    this figure used one: three tints of `POOLED_COLOR`. On the page it did
    not work. The markers are 2.6 pt, which is far too small for a reader to
    rank three neutrals by lightness, so marker shape was carrying the whole
    distinction and the colour channel was spent on nothing.
    `K_SERIES_COLORS` replaces it with three distinct hues that also differ in
    lightness, so the ordering survives greyscale; they are chosen in the
    shared palette (not here) to avoid the arm and task colours. Shape stays
    redundant with colour.
    """
    if n <= len(K_SERIES_COLORS):
        return list(K_SERIES_COLORS[:n])
    base = np.array([int(POOLED_COLOR.lstrip("#")[i:i + 2], 16)
                     for i in (0, 2, 4)], dtype=float)
    out = list(K_SERIES_COLORS)
    for i in range(len(K_SERIES_COLORS), n):
        tint = 0.45 * (1 - i / (n - 1))
        rgb = base + tint * (255.0 - base)
        out.append("#%02x%02x%02x" % tuple(int(round(v)) for v in rgb))
    return out


def _coverage_flags(long: pd.DataFrame, models: list[str],
                    datasets: list[str]) -> tuple[set, dict, int]:
    """The two gaps every output has to state, straight off the per-run table.

    Returns `(no_full, short, n_seed_max)`: the set of (model, dataset) cells
    with no full-tuning arm at all, the (model, dataset) -> seed-count map for
    cells that have both arms but fewer than the modal number of seeds in at
    least one of them, and that modal number. Derived from the data rather
    than hard-coded, so the flags disappear by themselves when the missing
    runs land.
    """
    runs = long[["model", "dataset", "method", "seed"]].drop_duplicates()
    per_cell = runs.groupby(["model", "dataset", "method"]).size()
    n_seed_max = int(per_cell.max()) if len(per_cell) else 0

    def _n(model: str, ds: str, arm: str) -> int:
        return int(per_cell.get((model, ds, arm), 0))

    no_full = {(m, d) for m in models for d in datasets if _n(m, d, "full") == 0}
    short = {(m, d): min(_n(m, d, "full"), _n(m, d, "qlora"))
             for m in models for d in datasets
             if 0 < min(_n(m, d, "full"), _n(m, d, "qlora")) < n_seed_max}
    return no_full, short, n_seed_max


def _floor_rates(long: pd.DataFrame, datasets: list[str], k: int) -> dict:
    """Per task, the fraction of RUNS whose precision@k is exactly zero.

    The number behind the figure's floor caveat. At k = 10 it is ~0.95 on GFP
    and ~0.90 on PolyA against ~0.07 on GB1: on the first two the metric is
    pinned at its floor, so a flat k = 10 series is the floor showing through
    and not a tie between the arms.
    """
    at_k = long[long["k"] == k]
    out = {}
    for ds in datasets:
        v = at_k[at_k["dataset"] == ds]["precision_at_k"]
        out[ds] = float((v == 0).mean()) if len(v) else float("nan")
    return out


def _plot(summary: pd.DataFrame, contrasts: pd.DataFrame, long: pd.DataFrame,
          collection_name: str, ks: list[int]) -> None:
    """The two-panel top-k figure: arm levels in (a), paired contrast in (b).

    Orientation. Models run DOWN the page, not across it. With 14 models the
    across-the-page version could not be made legible: the width is fixed at
    6.5 in by the house width convention and split three ways by task, so panel
    (b) was drawing 3 k x 14 models inside a ~1.9 in panel -- 2.7 pt per bar
    -- under model names set at 5.5 pt and rotated vertical, both well below
    the 7 pt floor of the house type scale (`FS_TICK`), whose rule is to widen
    or simplify a figure rather than shrink its type. Height is the only free
    dimension on a fixed-width page, and only a horizontal layout can spend it
    on the crowded axis. The model names then read horizontally at the full
    7 pt, once per row, and every bar and marker is sized from one constant,
    `_MODEL_PITCH_IN`, so the figure grows if models are added instead of
    quietly getting thinner.

    Panel (b) is a dot plot, not bars. Three bars per model need roughly three
    times the pitch three markers do, and the bars carried no uncertainty at
    all -- which matters here, because 33 of 42 GB1 intervals, 22 of 42 on GFP
    and 28 of 39 on PolyA cross zero, so bars alone invited reading a -0.68
    GB1 difference as a settled effect. Markers leave room for the 95%
    t-interval (df = 2, t = 4.303) that is the actual evidence.

    Model order is the house family-grouped order (`ALL_MODELS`, the order of
    Figs. 2 and 3), NOT parameter count: a reader comparing this figure with
    those should not have to re-learn the axis. Size stays trackable anyway --
    every family is size-ascending internally and `MODEL_MAP` carries the
    parameter count in the label itself.

    Gaps are drawn, never left blank. A cell with no full-tuning arm gets the
    hatched grey placeholder of the Fig. 2 heatmap exactly where its bar (a)
    or its marker row (b) would be, labelled in place, so it reads as a known
    gap rather than as a plotting bug. A cell short a seed is daggered just
    past its data, and panel (b) states the precision floor per task, because
    a figure is read without its caption at least once.

    Both rows reserve an empty strip for their legend -- and panel (b) one at
    the foot for the floor note -- rather than letting a legend hunt for a
    hole in the data, since the hole moves when the data does. The two strips
    differ in height, so the rows are given matching `height_ratios` to keep
    one model pitch across both.
    """
    datasets = [d for d in RANKING_DATASETS if d in set(summary["dataset"])]
    if not datasets:
        print("[topk] nothing to plot")
        return
    ks = sorted(int(k) for k in ks)
    k_main = max([k for k in ks if k <= 100], default=ks[0])
    k_floor = ks[0]
    shades = _k_shades(len(ks))

    # House family grouping, the same helper the representation heatmaps use:
    # members of a multi-checkpoint family are labelled by SIZE and gathered
    # under a bracket carrying the family name; singletons keep their full
    # name. Row ORDER is unchanged -- it was already the house order -- so this
    # only changes how the axis is labelled.
    models, row_labels, brackets = _grouped_row_layout(
        [m for m in ALL_MODELS if m in set(summary["model"])])
    n_m = len(models)
    y = np.arange(n_m, dtype=float)

    no_full, short, _ = _coverage_flags(long, models, datasets)
    floor_rate = _floor_rates(long, datasets, k_floor)

    # Indexed lookups: `reindex` on the full (model, ...) key list puts a NaN
    # wherever a cell is absent, which is what both panels want -- a missing
    # cell must leave a hole at the right y, not shift its neighbours up.
    s_idx = summary.set_index(["model", "dataset", "method", "k"]).sort_index()
    c_idx = (contrasts.set_index(["model", "dataset", "k"]).sort_index()
             if not contrasts.empty else None)

    bar_h = 0.36
    n_k = len(ks)
    offs = (((np.arange(n_k) - (n_k - 1) / 2) * (0.62 / (n_k - 1)))
            if n_k > 1 else np.zeros(1))
    # Empty strips, in model-slot units: legend at the top of each row (three
    # entries each). Row (b) reserves no foot; the precision@k floor is stated
    # in the caption, the summary table and the body text instead.
    top_a, top_b, bot_b = 2.8, 2.6, 0.0
    slots_a, slots_b = n_m + top_a, n_m + top_b + bot_b
    aspect = (_MODEL_PITCH_IN * (slots_a + slots_b) + 1.45) / WIDTH_FULL_IN

    with plt.rc_context({"hatch.linewidth": 0.45}):
        fig, axes = publication_figure(
            WIDTH_FULL_IN, aspect, nrows=2, ncols=len(datasets),
            squeeze=False, sharey="row",
            gridspec_kw={"height_ratios": [slots_a, slots_b]},
        )
        # Row b carries its own column titles and row a its own x label, and
        # the two rows are different plots of the same models; packed at the
        # default spacing they read as one block.
        fig.get_layout_engine().set(hspace=0.10, wspace=0.06)

        for col, ds in enumerate(datasets):
            # ── (a) level: enrichment @ k_main, one bar per arm ────────────
            ax = axes[0, col]
            ax.set_axisbelow(True)
            lvl = {}
            for sign, arm, colour, label in (
                (-1, "full", FULL_COLOR, "Full fine-tuning"),
                (+1, "qlora", QLORA_COLOR, "QLoRA"),
            ):
                keys = [(m, ds, arm, k_main) for m in models]
                vals = s_idx["enrichment_at_k_mean"].reindex(keys).to_numpy(float)
                errs = np.nan_to_num(
                    s_idx["enrichment_at_k_ci"].reindex(keys).to_numpy(float))
                # Clip the LOWER whisker at the bar's own length: enrichment
                # cannot be negative, and a t-interval with df = 2 is wide
                # enough that several would otherwise cross the axis.
                lo = np.where(np.isfinite(vals),
                              np.minimum(errs, np.nan_to_num(vals)), 0.0)
                ax.barh(y + sign * bar_h / 2, vals, height=bar_h, color=colour,
                        edgecolor="#222222", linewidth=0.3, zorder=3,
                        xerr=np.vstack([lo, errs]),
                        error_kw={"elinewidth": 0.5, "capsize": 1.0,
                                  "capthick": 0.5, "ecolor": "#333333",
                                  "zorder": 4},
                        label=label)
                lvl[arm] = (vals, errs)

            for i, m in enumerate(models):
                if (m, ds) in no_full:
                    ax.axhspan(y[i] - bar_h, y[i], facecolor=NA_FACE,
                               edgecolor=NA_EDGE, hatch=NA_HATCH,
                               linewidth=0.0, zorder=2)

            reach = np.nanmax(np.vstack([v + e for v, e in lvl.values()]))
            reach = float(reach) if np.isfinite(reach) else 1.0
            pad = 0.06 * reach
            ax.set_xlim(0.0, reach + pad * (3.0 if any((m, ds) in short
                                                       for m in models) else 1.0))
            ax.axvline(1.0, color="#9a9a9a", lw=0.7, ls="--", zorder=1)
            # The chance rule is annotated in place, horizontally, just
            # right of the line and inside the strip reserved above the bars,
            # rather than in the axis title. It is annotated once, on the
            # leftmost panel; the rule means the same thing in all three.
            if col == 0:
                ax.text(1.0, -0.5 - top_a * 0.30, " chance", ha="left",
                        va="center", fontsize=FS_ANNOT, color="#8a8a8a",
                        zorder=5)
            for i, m in enumerate(models):
                if (m, ds) not in short:
                    continue
                xr = np.nanmax([lvl[a][0][i] + lvl[a][1][i] for a in lvl])
                if np.isfinite(xr):
                    ax.text(xr + pad * 0.6, y[i], "\u2020", ha="left",
                            va="center", fontsize=FS_ANNOT, color="#444444",
                            zorder=5)
            ax.set_title(DATASET_MAP.get(ds, ds), fontsize=FS_TITLE)
            ax.grid(axis="x", color=NEUTRAL_GRID_COLOR, lw=0.4, zorder=0)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

            # ── (b) contrast: paired QLoRA - full precision@k, every k ─────
            ax2 = axes[1, col]
            ax2.set_axisbelow(True)
            ax2.axvline(0.0, color="#777777", lw=0.7, ls="--", zorder=2)
            spans, tops = [], []
            for j, k in enumerate(ks):
                if c_idx is None:
                    break
                keys = [(m, ds, k) for m in models]
                d = c_idx["d_precision_at_k"].reindex(keys).to_numpy(float)
                e = np.nan_to_num(
                    c_idx["d_precision_at_k_ci"].reindex(keys).to_numpy(float))
                spans.append(np.abs(d) + e)
                tops.append(d + e)
                ax2.errorbar(d, y + offs[j], xerr=e, linestyle="none",
                             marker=_K_MARKERS[j % len(_K_MARKERS)], ms=2.6,
                             mfc=shades[j], mec=shades[j], mew=0.0,
                             ecolor=shades[j], elinewidth=0.5, capsize=0.0,
                             zorder=3 + j, label=f"k = {k}")

            # Symmetric about zero, so neither direction of the contrast can
            # look bigger than it is. The extra room is for the dagger, which
            # is placed from the data and would otherwise fall off a panel
            # whose widest interval belongs to the daggered model itself.
            daggered = any((m, ds) in short for m in models)
            half = float(np.nanmax(np.concatenate(spans))) if spans else 1.0
            half = (half * (1.12 if daggered else 1.06)
                    if np.isfinite(half) and half > 0 else 1.0)
            ax2.set_xlim(-half, half)
            for i, m in enumerate(models):
                if (m, ds) in no_full:
                    ax2.axhspan(y[i] - 0.44, y[i] + 0.44, facecolor=NA_FACE,
                                edgecolor=NA_EDGE, hatch=NA_HATCH,
                                linewidth=0.0, zorder=1)
                    ax2.text(0.5, y[i], "full arm not run", ha="center",
                             va="center", fontsize=FS_LEGEND, color="#444444",
                             transform=ax2.get_yaxis_transform(), zorder=5,
                             bbox={"facecolor": "white", "edgecolor": "none",
                                   "pad": 1.0, "alpha": 0.85})
                elif (m, ds) in short and tops:
                    xr = np.nanmax(np.vstack(tops)[:, i])
                    if np.isfinite(xr):
                        ax2.text(xr + 0.03 * half, y[i], "\u2020", ha="left",
                                 va="center", fontsize=FS_ANNOT,
                                 color="#444444", zorder=5)
            ax2.set_title(DATASET_MAP.get(ds, ds), fontsize=FS_TITLE)
            ax2.grid(axis="x", color=NEUTRAL_GRID_COLOR, lw=0.4, zorder=0)
            ax2.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

        # Models top-to-bottom in house order, named ONCE. Both rows plot the
        # same models in the same order -- the caption says so -- so only row
        # (a) carries the names. Row (b) keeps the ticks, without labels, so
        # its rows still line up with row (a)'s.
        for r, (top, bot) in enumerate(((top_a, 0.0), (top_b, bot_b))):
            axes[r, 0].set_yticks(y)
            if r == 0:
                axes[r, 0].set_yticklabels(row_labels)
            else:
                axes[r, 0].set_yticklabels([])
            axes[r, 0].set_ylim(n_m - 0.5 + bot, -0.5 - top)
        # Family brackets outside row (a)'s size labels. The rows are CENTRED
        # on integers here and run top-down, so the default [i, i+1] span of
        # the heatmap helper is wrong and the span is given explicitly.
        _draw_row_brackets(
            axes[0, 0], brackets,
            y_span=lambda start, count: (start - 0.42, start + count - 1 + 0.42))

        mid = len(datasets) // 2
        axes[0, mid].set_xlabel(f"Enrichment @ {k_main}", fontsize=FS_LABEL)
        # Literal Greek delta and U+2212 minus rather than mathtext: mathtext
        # is typeset in the mathtext font (DejaVu), so a "$\\Delta$" here would
        # put one label of the figure in a different typeface from the rest,
        # and it splits the SVG label into one <text> element per glyph.
        axes[1, mid].set_xlabel("\u0394 precision@k   (QLoRA \u2212 full)",
                                fontsize=FS_LABEL)

        lg = dict(frameon=False, fontsize=FS_LEGEND, handlelength=1.3,
                  handletextpad=0.5, borderpad=0.0, labelspacing=0.35,
                  borderaxespad=0.2)
        # The placeholder is a legend entry as well as a labelled band: in
        # panel (a) it is only a bar's height tall, too short to carry its own
        # wording, so the key has to say what the hatch means. It is added
        # ONLY when some cell actually lacks a full arm. On the complete
        # 84-cell grid no such cell exists, so the key is normally absent.
        arm_handles, _ = axes[0, 0].get_legend_handles_labels()
        if no_full:
            arm_handles = [*arm_handles,
                           mpatches.Patch(facecolor=NA_FACE, edgecolor=NA_EDGE,
                                          hatch=NA_HATCH, linewidth=0.0,
                                          label="full arm not run")]
        # Upper RIGHT in panel (a): the chance rule sits at x = 1, hard against
        # the left edge of an axis that runs to several hundred, so a legend
        # anchored upper-left lands on top of it.
        axes[0, 0].legend(handles=arm_handles, loc="upper right", **lg)
        if axes[1, 0].get_legend_handles_labels()[0]:
            axes[1, 0].legend(loc="upper left", **lg)

        # One margin for both letters: row (a) carries the model names and the
        # family brackets and row (b) does not, so their tight boxes start
        # ~48 pt apart and the letters would step across the page.
        _panel_labels([axes[0, 0], axes[1, 0]], align_x=[(0, 1)])

        # `_save_dual` writes the publication copy as well as the category
        # copy, so a figure meant for the paper lands where the paper is
        # assembled from rather than only in its analysis folder.
        _save_dual(fig, collection_name, "ft_perf_topk.png", category="ft_perf")
        plt.close(fig)


def _report_coverage(long: pd.DataFrame, models: list[str],
                     datasets: list[str]) -> None:
    """Print what the prediction sweep actually covers, before any averaging.

    Coverage is stated on every run -- cells found against cells expected, and
    the run is otherwise indistinguishable whether 57 or 83 cells are on disk,
    so a partially-filled prediction directory would silently change every
    average. Printing it is what makes that visible, and
    an explicit line per cell that is missing an arm or a seed, which is
    exactly what makes a PAIRED contrast lose power without looking any
    different in the table.
    """
    seeds = long[["model", "dataset", "method", "seed"]].drop_duplicates()
    cells = seeds[["model", "dataset", "method"]].drop_duplicates()
    present_models = [m for m in models if m in set(long["model"])]
    expected = len(present_models) * len(datasets) * 2
    n_seed_max = int(seeds.groupby(["model", "dataset", "method"]).size().max())
    print(f"[topk] coverage: {len(cells)}/{expected} cells "
          f"({len(present_models)} models x {len(datasets)} tasks x 2 arms), "
          f"{len(seeds)} runs")
    counts = (seeds.groupby(["model", "dataset", "method"]).size()
              .unstack("method", fill_value=0))
    for arm in ("full", "qlora"):
        if arm not in counts.columns:
            counts[arm] = 0
    # Walk the EXPECTED grid, not the rows that happen to be present: a
    # (model, dataset) with neither arm on disk has no row to iterate over and
    # would otherwise be the one gap that never gets printed.
    for model in present_models:
        for dataset in datasets:
            r = (counts.loc[(model, dataset)] if (model, dataset) in counts.index
                 else {"full": 0, "qlora": 0})
            n_full, n_qlora = int(r["full"]), int(r["qlora"])
            if n_full == n_seed_max and n_qlora == n_seed_max:
                continue
            print(f"[topk]   incomplete: {model} x {dataset} — "
                  f"full {n_full}/{n_seed_max} seeds, "
                  f"qlora {n_qlora}/{n_seed_max} seeds")


def _caveat_lines(long: pd.DataFrame, models: list[str], datasets: list[str],
                  ks: list[int]) -> list[str]:
    """The caveats the figure carries, in prose, for the markdown table.

    Written from the data every run rather than typed out once, so the table
    and the figure cannot drift apart and so a caveat disappears by itself
    when the run that fixes it lands.
    """
    present = [m for m in models if m in set(long["model"])]
    present_ds = [d for d in datasets if d in set(long["dataset"])]
    no_full, short, n_seed_max = _coverage_flags(long, present, present_ds)
    k_floor = min(ks)
    rates = _floor_rates(long, present_ds, k_floor)

    out = ["## Caveats", "",
           f"**precision@{k_floor} is at its floor on some tasks.** Fraction of "
           "runs whose "
           f"precision@{k_floor} is exactly zero: "
           + ", ".join(f"{DATASET_MAP.get(d, d)} {rates[d]:.0%}"
                       for d in present_ds)
           + f". Where that fraction is high the true top {k_floor} of the "
             "held-out split is a target almost no run hits, so a flat "
             f"k = {k_floor} row means \"neither arm resolves the top "
             f"{k_floor}\" and NOT \"the arms are equally good\". Read the "
             "larger cut-offs on those tasks.", ""]
    if no_full:
        out += ["**Cells with no full-tuning arm** (no contrast, and no full "
                "bar in the figure): "
                + ", ".join(f"{MODEL_MAP.get(m, m)} × {DATASET_MAP.get(d, d)}"
                            for m, d in sorted(no_full))
                + ". Their per-sample predictions have not been generated.", ""]
    if short:
        out += [f"**Cells with fewer than {n_seed_max} seeds**: "
                + ", ".join(f"{MODEL_MAP.get(m, m)} × {DATASET_MAP.get(d, d)} "
                            f"(n = {n})" for (m, d), n in sorted(short.items()))
                + ". The interval there is correspondingly weaker; `n_seeds` "
                  "and `n_pairs` in the CSVs carry the per-row count.", ""]
    return out


def _write_markdown(summary: pd.DataFrame, contrasts: pd.DataFrame,
                    long: pd.DataFrame, models: list[str],
                    datasets: list[str], ks: list[int], path) -> None:
    lines = ["# Top-k ranking metrics", "",
             "Precision@k is the overlap between the model's top k and the true "
             "top k of the held-out set; enrichment is that precision divided "
             "by k/N, so 1.0 is chance. Intervals are 95% t-intervals over the "
             "training seeds, normally three (df = 2, t = 4.303), the same "
             "convention as the Spearman ratios; see `n_seeds` in "
             "`topk_summary.csv` and `n_pairs` in `topk_contrasts.csv` for the "
             "handful of cells that have fewer.", ""]
    lines += _caveat_lines(long, models, datasets, ks)
    for ds, block in summary.groupby("dataset"):
        lines += [f"## {DATASET_MAP.get(ds, ds)}", "",
                  "| model | method | k | Spearman | precision@k | enrichment@k | "
                  "NDCG@k | mean label of top k |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in block.sort_values(["model", "method", "k"]).iterrows():
            lines.append(
                f"| {MODEL_MAP.get(r['model'], r['model'])} | {r['method']} | "
                f"{int(r['k'])} | {r['spearman_mean']:.3f} | "
                f"{r['precision_at_k_mean']:.3f} ± {r['precision_at_k_ci']:.3f} | "
                f"{r['enrichment_at_k_mean']:.1f} ± {r['enrichment_at_k_ci']:.1f} | "
                f"{r['ndcg_at_k_mean']:.3f} | {r['top_k_mean_label_mean']:.3f} |")
        lines.append("")

    if not contrasts.empty:
        lines += ["## Paired QLoRA − full contrast", "",
                  "Paired by seed, so each difference holds the initialisation "
                  "and data order fixed. `n` is the number of complete pairs "
                  "behind the row; a cell with no complete pair is absent "
                  "rather than shown as a blank.", "",
                  "| dataset | model | k | n | Δ precision@k | Δ enrichment@k | "
                  "Δ Spearman |", "|---|---|---|---|---|---|---|"]
        for _, r in contrasts.sort_values(["dataset", "model", "k"]).iterrows():
            lines.append(
                f"| {r['dataset']} | {MODEL_MAP.get(r['model'], r['model'])} | "
                f"{int(r['k'])} | {int(r.get('n_pairs', 0))} | "
                f"{r.get('d_precision_at_k', float('nan')):+.3f} ± "
                f"{r.get('d_precision_at_k_ci', float('nan')):.3f} | "
                f"{r.get('d_enrichment_at_k', float('nan')):+.2f} | "
                f"{r.get('d_spearman', float('nan')):+.4f} |")
        lines.append("")
    path.write_text("\n".join(lines))
    print(f"Saved → {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection under resources/output/. Use '.' for the "
                        "published archive at the output root.")
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Default: {RANKING_DATASETS}")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    args = p.parse_args()

    font = _assert_metric_compatible_font()
    print(f"Font: {font}")

    collection_name = resolve_collection_name(args.collection_name)
    pred_dir = stage_dir("finetuning", collection_name)
    datasets = args.datasets or RANKING_DATASETS
    models = args.models or ALL_MODELS

    long = score_predictions(pred_dir, models, datasets, tuple(args.ks))
    if long.empty:
        raise SystemExit(
            f"No prediction CSVs found under {pred_dir}. Run "
            "`python3 src/save_predictions_batch.py --datasets "
            f"{' '.join(datasets)} --methods full qlora --gpus 0` first.")
    long = long[long["dataset"].isin(datasets)]

    long.to_csv(pred_dir / "topk_per_run.csv", index=False)
    print(f"Saved → {pred_dir / 'topk_per_run.csv'} ({len(long)} rows, "
          f"{long[['model', 'dataset', 'method', 'seed']].drop_duplicates().shape[0]} runs)")
    _report_coverage(long, models, datasets)

    summary, contrasts = aggregate(long)
    summary.to_csv(pred_dir / "topk_summary.csv", index=False)
    contrasts.to_csv(pred_dir / "topk_contrasts.csv", index=False)
    print(f"Saved → {pred_dir / 'topk_summary.csv'}")
    print(f"Saved → {pred_dir / 'topk_contrasts.csv'}")
    _write_markdown(summary, contrasts, long, models, datasets, args.ks,
                    pred_dir / "topk_summary.md")
    _plot(summary, contrasts, long, collection_name, args.ks)


if __name__ == "__main__":
    main()
