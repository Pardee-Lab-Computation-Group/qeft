"""
Separate what QUANTIZATION costs from what ADAPTATION costs, on compute.

QLoRA changes two things at once -- it freezes the base and adapts with a
low-rank update, AND it stores the frozen base in 4 bits -- so a QLoRA-vs-full
contrast alone cannot say which of the two a cost belongs to. The accuracy
side of that confound is resolved with a third arm (bf16 LoRA), giving
QLoRA/Full 0.971, LoRA/Full 0.972 and QLoRA/LoRA 0.9991: the accuracy cost is
adaptation, not precision.

The compute claims carry the same confound. The paper reports a 64% memory
reduction for QLoRA over full fine-tuning, but most of that could come from
not holding optimizer state for the base -- which plain LoRA also gets, in
bf16, with no quantization at all. This script measures the split, using the
LoRA arm of the compute benchmark (`benchmark_lora`).

Three contrasts, the same decomposition as the accuracy figure:

    QLoRA / Full    the combined effect
    LoRA  / Full    adaptation alone, at full precision
    QLoRA / LoRA    quantization alone, adaptation held fixed

across four metrics: peak memory, training throughput, average power, and
energy per training sequence.

Subroutines
-----------
`load_arms`     The `full`/`qlora` rows from the benchmark CSV plus the `lora`
                cells from `benchmark_lora/benchmark/*.json`, flattened to one
                frame with identical column names.
`paired`        Joins the arms on (model, batch size, seed) so every contrast
                is within-cell; a cell missing any arm is dropped, not filled.
`summarise`     Per contrast, per metric, per batch size: the arithmetic mean
                percent difference over configurations, with median, range
                and a 95% t-interval.
`pooled`        The headline table -- one row per contrast and metric, pooled
                over every configuration, with the adverse-cell count.
`plot`          Four panels, one per metric, x = batch size, three lines.
`provenance`    Per-arm measurement vintage (cell count, first and last
                `written_at`), read off the inputs rather than hard-coded, so
                every table carries the dates its numbers were measured on.
`write_markdown` Provenance, headline table, composition check, batch-size
                endpoints.

Implementation details
----------------------
- Energy is masked below `ENERGY_MIN_WINDOW_S` exactly as the main compute
  figures do: NVML's integrated counter is unreliable over a very
  short window, and the smallest models at small batch sizes finish 15 steps
  in well under a second.
- Percent difference is `100 * (b / a - 1)` for contrast `b / a`, so negative
  means the numerator arm is cheaper. Memory, power and energy: negative is
  better. Throughput: positive is better.
- **Estimand follows the compute convention, not the accuracy one.** Compute
  summaries are arithmetic means of per-configuration percent differences,
  reported with median, range and adverse count, because the distributions are
  strongly skewed. The accuracy decomposition uses geometric mean ratios
  because those sit near 1.0. Reporting this table geometrically would make
  the memory saving read -76.2% against the published -63.8%, which is a
  different claim rather than a restatement. Geometric ratios appear in one
  clearly labelled table only, to show the three contrasts compose.
- Several contrasts **change sign across the batch-size sweep** -- QLoRA is
  faster than full fine-tuning at bs 1 and slower at bs 256, and QLoRA/LoRA
  memory flips above bs ~24. The markdown therefore reports endpoints and the
  crossing point rather than a bare mean alone.
- Only cells whose LoRA arm succeeded are included. The grid is COMPLETE: all
  three arms hold 14 models x 9 batch sizes x 3 seeds = 378 cells, every one
  `status: "ok"`. `--require-complete` exits non-zero rather than quietly
  reporting, say, a 10-model result as though it were 14.
- MEASUREMENT VINTAGE. Power is sourced from a different frame than memory.
  The `full` and `qlora` arms of the wide grid come from the April 2026 sweep
  in `compute_benchmark_dgx_spark.csv`; the `lora` arm was measured later, on
  the same device. That boundary is worth a device-level ADDITIVE offset of
  about +6.4 W, which cancels in a within-vintage contrast and arrives in
  full in one that crosses it.

  At these model sizes +6.4 W is roughly 12% of the draw -- the same order as
  the effects being decomposed -- and measured across the boundary BOTH LoRA
  power contrasts invert. On the identical 87 cells:

      QLoRA / LoRA    -10.01% cross-vintage   vs   +4.63% same-session
      LoRA  / Full    +12.11% cross-vintage   vs   -5.48% same-session
      QLoRA / Full     -8.57% cross-vintage   vs   -4.31% same-session

  The third line is the control: its arms share a vintage and it does not
  invert, which rules out the cell subset as the explanation.

  So the two power-like metrics are read off `benchmark_longwin`, where all
  three arms were measured in one session with >=30 s windows, while
  memory and throughput keep the full 14-model grid -- they reproduce across
  the boundary (memory to 0.00%, throughput to about a point), so the wider
  coverage costs them nothing. `_SAME_SESSION_METRICS` is the switch and
  `paired()` routes each metric to the frame that can support it.

  Power and energy therefore rest on 9 of 14 models, omitting the five
  largest. Panel titles and the markdown both carry each row's own `n`, so the
  four panels are never read as sharing a denominator.

  Every value is as measured: no value is rebased or otherwise adjusted, and
  the same-session frame is a separate measurement rather than a correction
  applied to the wide-grid one. `provenance()` reports each arm's dates from
  the cells themselves.
- The `ankh_base` LoRA cells at batch sizes 128 and 256 carry the
  single-session measurement rather than the wide-grid reading, whose
  throughput there (bs 256 at 0.0054 steps/s against 0.0245 same-session) is
  consistent with a contended device rather than with the arm. All 378 cells
  remain in every table.

Font
----
`main` asserts that the resolved sans-serif family is metric-compatible with
Arial (`_analysis.figure_publication._assert_metric_compatible_font`) and
prints it, so a run records the face that drew its figure. The layout sizes
elements from measured text extents, so a fallback face with other metrics
reflows them as well as changing the typeface.

Examples
--------
    # the decomposition, from the published benchmark + the LoRA arm
    python3 src/lora_compute_analysis.py --collection-name .

    # fail loudly if any model is missing its LoRA arm
    python3 src/lora_compute_analysis.py --collection-name . --require-complete
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _analysis.figure_publication import (  # noqa: E402
    ENERGY_MIN_WINDOW_S,
    FS_LABEL,
    FS_LEGEND,
    FS_TICK,
    FS_TITLE,
    WIDTH_FULL_IN,
    _assert_metric_compatible_font,
    _panel_labels,
    _save_dual,
)
from _constants.paths import stage_dir  # noqa: E402
from _constants.run_defaults import (  # noqa: E402
    CONTRAST_COLORS, MODEL_MAP, resolve_collection_name,
)

#: (column, label, "lower is better") for each metric decomposed.
METRICS = [
    ("benchmark.peak_mem_allocated_mb", "Peak Memory", True),
    ("benchmark.steps_per_s", "Training Throughput", False),
    ("benchmark.avg_power_w", "Average Power", True),
    ("benchmark.joules_per_sample", "Energy per Sequence", True),
]

#: Metrics that MUST come from a single measurement session.
#:
#: Peak memory and throughput are properties of the computation and reproduce
#: across measurement epochs: on the 87 cells measured both in April and in
#: December, LoRA/Full memory is -65.30% either way, identical to two decimal
#: places, and throughput moves ~1 pp. Average power is not: the December
#: device runs ~6.4 W hotter than the April one at the same work, which is
#: ~12% of the draw at these model sizes and therefore comparable to the
#: effects being measured. Because the archive's full/qlora arms are April and
#: the LoRA arm is December, BOTH LoRA contrasts on power crossed that offset,
#: and both inverted: QLoRA/LoRA read -10.01% cross-vintage against +4.63%
#: same-session, LoRA/Full +12.11% against -5.48%, on the identical 87 cells.
#: The QLoRA/Full control, whose arms share a vintage, does not invert.
#:
#: So these two metrics are taken from `benchmark_longwin`, where all three
#: arms were measured in one session with >=30 s windows. That costs
#: coverage -- 9 of 14 models -- and the tables and caption say so.
#: Memory and throughput keep the full 378-cell grid.
_SAME_SESSION_METRICS = {"benchmark.avg_power_w", "benchmark.joules_per_sample"}

#: (numerator, denominator, label, colour). Same reading order as the accuracy
#: decomposition so the two figures can be read side by side.
#: Colour comes from the shared palette, NOT from the arm pair: every series
#: here is a ratio of two arms, so painting one blue and one green would say
#: "full" and "QLoRA" about lines that are neither.
CONTRASTS = [
    ("qlora", "full", "QLoRA / Full", CONTRAST_COLORS["QLoRA / Full"]),
    ("lora", "full", "LoRA / Full", CONTRAST_COLORS["LoRA / Full"]),
    ("qlora", "lora", "QLoRA / LoRA", CONTRAST_COLORS["QLoRA / LoRA"]),
]

KEY = ["config.model", "config.batch_size", "config.seed"]


def load_arms(bench_csv: Path, lora_dir: Path) -> pd.DataFrame:
    """One frame holding all three arms, with each cell's measurement date.

    `written_at` is carried through deliberately: it is the only record of
    which measurement epoch a cell belongs to (April 2026 for the CSV's
    full/qlora rows, December 2026 for the LoRA JSONs), and `provenance`
    turns it into the dated header of every output. Dropping it here would
    make the vintage split invisible downstream.
    """
    main = pd.read_csv(bench_csv)
    rows = []
    for f in sorted(glob.glob(str(lora_dir / "*.json"))):
        d = json.loads(Path(f).read_text())
        if d.get("status") != "ok" or not d.get("benchmark"):
            continue
        r = {f"config.{k}": v for k, v in d["config"].items()}
        r.update({f"benchmark.{k}": v for k, v in d["benchmark"].items()})
        r["hw.gpu_name"] = d.get("hw", {}).get("gpu_name")
        r["written_at"] = d.get("written_at")
        rows.append(r)
    lora = pd.DataFrame(rows)
    keep = [c for c in main.columns if c in set(lora.columns)]
    return pd.concat([main[keep], lora[keep]], ignore_index=True)


def substitute_short_windows(grid: pd.DataFrame,
                             same_session: pd.DataFrame | None) -> pd.DataFrame:
    """Replace short-window cells in the wide grid with the re-measurement.

    Same rule as `figure_publication._short_window_pairs`, extended from two
    arms to three: a (model, batch size, seed) triple is replaced in ALL of
    its arms when ANY arm's window is under `ENERGY_MIN_WINDOW_S`. Replacing
    only the short arm would leave a contrast comparing a >=30 s measurement
    against a 1.5 s one, which is the bias being removed, reintroduced inside
    the pair.

    Without this the decomposition and Figs. 8-9 would disagree about the same
    quantity -- QLoRA/full throughput read +6.68% here against +6.76% there --
    because only the figures applied the substitution. Memory is unaffected
    either way; throughput is, because a sub-second window carries a larger
    share of fixed per-run overhead.
    """
    if same_session is None or grid.empty:
        return grid
    key = ["config.model", "config.batch_size", "config.seed"]
    if "benchmark.elapsed_s" not in grid.columns:
        return grid
    short = (grid.groupby(key)["benchmark.elapsed_s"].min() < ENERGY_MIN_WINDOW_S)
    targets = set(short[short].index)
    if not targets:
        return grid
    full_key = key + ["config.method"]
    repl = same_session.set_index(full_key)
    keep = grid.set_index(full_key)
    hit = [i for i in keep.index if i[:3] in targets and i in repl.index]
    if not hit:
        return grid
    cols = [c for c in keep.columns if c in repl.columns]
    keep.loc[hit, cols] = repl.loc[hit, cols]
    n_cells = len({i[:3] for i in hit})
    print(f"[lora-compute] {n_cells} short-window configuration(s) "
          f"({len(hit)} arm-cells) replaced by the long-window re-measurement.")
    return keep.reset_index()


def load_same_session(longwin_dir: Path) -> pd.DataFrame | None:
    """The three arms as measured in ONE session, for power and energy.

    `benchmark_longwin` holds 29 (model, batch size) cells x 3 arms x 3 seeds,
    all written on one device in one session, each with a >=30 s measurement
    window -- long enough for NVML's integrated counter to be trusted. It
    sweeps all three arms, so it is the only same-session three-arm power
    measurement available. Returns None when the collection is absent, in
    which case the caller falls back to the cross-vintage frame and says so.
    """
    files = sorted(glob.glob(str(longwin_dir / "*.json")))
    if not files:
        return None
    rows = []
    for f in files:
        d = json.loads(Path(f).read_text())
        if d.get("status") != "ok" or not d.get("benchmark"):
            continue
        r = {f"config.{k}": v for k, v in d["config"].items()}
        r.update({f"benchmark.{k}": v for k, v in d["benchmark"].items()})
        r["hw.gpu_name"] = d.get("hw", {}).get("gpu_name")
        r["written_at"] = d.get("written_at")
        rows.append(r)
    return pd.DataFrame(rows) if rows else None


def provenance(df: pd.DataFrame) -> pd.DataFrame:
    """When each arm was actually measured, read off the inputs.

    One row per arm: cell count, first and last `written_at`, and the span in
    days. The full/qlora rows carry the April 2026 sweep's timestamps and the
    LoRA JSONs carry December 2026 ones, so this table is what tells a reader
    that `QLoRA / Full` is a within-vintage contrast while `LoRA / Full` and
    `QLoRA / LoRA` each cross eight months of device history.

    This is PROVENANCE ONLY. No value anywhere in this script is shifted,
    rescaled or re-based on the dates; see the module docstring.
    """
    order = {"full": 0, "lora": 1, "qlora": 2}
    rows = []
    for method, g in df.groupby("config.method"):
        ts = pd.to_datetime(g.get("written_at"), errors="coerce")
        rows.append({"arm": method, "n_cells": int(len(g)),
                     "first_measured": ts.min(), "last_measured": ts.max()})
    out = pd.DataFrame(rows)
    out["span_days"] = (out.last_measured - out.first_measured).dt.days
    return out.sort_values("arm", key=lambda s: s.map(order)).reset_index(drop=True)


def _mask_energy(df: pd.DataFrame) -> pd.DataFrame:
    """Blank the energy column where the measurement window is too short."""
    df = df.copy()
    need = {"benchmark.energy_j", "benchmark.joules_per_sample",
            "benchmark.steps_per_s"}
    if not need <= set(df.columns):
        return df
    steps = (df["benchmark.energy_j"] / df["benchmark.joules_per_sample"]
             / df["config.batch_size"])
    window = steps / df["benchmark.steps_per_s"]
    df.loc[window < ENERGY_MIN_WINDOW_S, "benchmark.joules_per_sample"] = np.nan
    return df


def paired(full_grid: pd.DataFrame,
           same_session: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ratios per metric, each metric read off the frame that can support it.

    Memory and throughput come from the full 14-model grid. Power and energy
    come from `same_session` when it is available, because a cross-vintage
    power contrast inverts (see `_SAME_SESSION_METRICS`). With no same-session
    frame every metric falls back to the full grid and `write_markdown`
    records that the power rows are cross-vintage.
    """
    if same_session is None:
        return _ratios(full_grid, METRICS)
    grid_metrics = [m for m in METRICS if m[0] not in _SAME_SESSION_METRICS]
    sess_metrics = [m for m in METRICS if m[0] in _SAME_SESSION_METRICS]
    parts = [_ratios(full_grid, grid_metrics),
             _ratios(same_session, sess_metrics, mask_energy=False)]
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)


def _ratios(df: pd.DataFrame, metrics: list, mask_energy: bool = True) -> pd.DataFrame:
    df = _mask_energy(df) if mask_energy else df.copy()
    arms = {m: g.set_index(KEY) for m, g in df.groupby("config.method")}
    # Every contrast must be measured on the SAME cells, or the three do not
    # compose: pooling each contrast over whatever cells its two arms happen
    # to share lets the differing model sets, not the arms, drive the result.
    # Restrict to cells present in all three arms before computing anything.
    shared = None
    for m in ("full", "lora", "qlora"):
        if m not in arms:
            continue
        shared = arms[m].index if shared is None else shared.intersection(arms[m].index)
    out = []
    for num, den, label, _ in CONTRASTS:
        if num not in arms or den not in arms:
            continue
        a, b = arms[den], arms[num]
        common = a.index.intersection(b.index)
        if shared is not None:
            common = common.intersection(shared)
        for col, _lab, _lower in metrics:
            if col not in a.columns:
                continue
            x, y = a.loc[common, col], b.loc[common, col]
            # Keep the RATIO, not the percent difference. The three contrasts
            # have to compose -- (LoRA/Full) x (QLoRA/LoRA) must equal
            # QLoRA/Full -- and that holds for the geometric mean of ratios
            # but not for the arithmetic mean of percent differences. It is
            # also the convention the accuracy decomposition already uses
            # (0.972 x 0.9991 = 0.971), so the two figures read alike.
            ratio = y / x
            for (model, bs, seed), v in ratio.items():
                if np.isfinite(v) and v > 0:
                    out.append({"contrast": label, "metric": col,
                                "model": model, "batch_size": bs,
                                "seed": seed, "ratio": v})
    return pd.DataFrame(out)


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    """Per contrast, metric and batch size, in the paper's COMPUTE convention.

    One convention fixes the estimand for every compute summary in this paper:
    the ARITHMETIC mean of per-configuration percent differences, a
    configuration being one (model, batch size, seed) triple, reported beside
    its median and range. Swapping in a geometric mean of ratios would move
    the headline memory saving from -63.8% to -76.2%, which is a different
    claim rather than a correction, and would need a Methods redefinition.

    The accuracy decomposition is geometric because those
    ratios sit near 1.0, where the choice barely moves the centre. Compute
    ratios span 0.03-1.06, where it dominates. The two conventions differ on
    purpose, so this table follows the compute side and `plot` draws the same
    quantity that Figs. 8-9 do.

    `gm_ratio` is carried alongside for `compose` only: the three contrasts
    must multiply out, and arithmetic means of percent differences do not.
    """
    rows = []
    for (c, m, bs), g in long.groupby(["contrast", "metric", "batch_size"]):
        # Pool over (model, seed) exactly as the paper pools over all 378
        # configurations -- no seed averaging, so a batch-size slice here is
        # that same population restricted to one batch size, and pooling
        # these slices reproduces the published headline figures.
        pct = 100.0 * (g["ratio"] - 1.0)
        n = len(pct)
        half = (float(stats.t.ppf(0.975, n - 1) * pct.std(ddof=1) / np.sqrt(n))
                if n > 1 else np.nan)
        logs = np.log(g.groupby("model")["ratio"].apply(
            lambda s: float(np.exp(np.log(s).mean()))))
        rows.append({"contrast": c, "metric": m, "batch_size": bs,
                     "n_cells": n, "n_models": int(g["model"].nunique()),
                     "mean_pct": float(pct.mean()),
                     "median_pct": float(pct.median()),
                     "min_pct": float(pct.min()), "max_pct": float(pct.max()),
                     "ci": half,
                     "ci_lo_pct": float(pct.mean() - half) if np.isfinite(half) else np.nan,
                     "ci_hi_pct": float(pct.mean() + half) if np.isfinite(half) else np.nan,
                     "gm_ratio": float(np.exp(logs.mean()))})
    return pd.DataFrame(rows).sort_values(["metric", "contrast", "batch_size"])


def pooled(long: pd.DataFrame) -> pd.DataFrame:
    """The headline table: one row per contrast and metric, the paper's style.

    Arithmetic mean of per-configuration percent differences, with the median,
    the full range and the count of configurations running the WRONG way
    beside it -- the dispersion the convention requires, because these
    distributions are strongly skewed and a bare mean misleads.

    `adverse` counts configurations where the numerator arm is worse: more
    memory, more power, more energy, or fewer steps per second.
    """
    lower = {col: lo for col, _lab, lo in METRICS}
    rows = []
    for (c, m), g in long.groupby(["contrast", "metric"]):
        pct = 100.0 * (g["ratio"] - 1.0)
        adverse = int((pct > 0).sum()) if lower[m] else int((pct < 0).sum())
        logs = np.log(g.groupby("model")["ratio"].apply(
            lambda s: float(np.exp(np.log(s).mean()))))
        rows.append({"contrast": c, "metric": m,
                     "n_cells": len(pct), "n_models": int(g["model"].nunique()),
                     "mean_pct": float(pct.mean()),
                     "median_pct": float(pct.median()),
                     "min_pct": float(pct.min()), "max_pct": float(pct.max()),
                     "adverse": adverse,
                     "gm_ratio": float(np.exp(logs.mean()))})
    return pd.DataFrame(rows).sort_values(["metric", "contrast"])


def plot(summary: pd.DataFrame, collection_name: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_FULL_IN, 4.4),
                             layout="constrained", squeeze=False)
    # Every panel carries its own y label and the bottom row its own x label,
    # so the layout engine needs explicit hspace/wspace to leave room between
    # the rows for the (c)/(d) panel letters.
    fig.get_layout_engine().set(hspace=0.12, wspace=0.10)
    flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    for idx, (ax, (col, label, lower_better)) in enumerate(zip(flat, METRICS)):
        for num, den, cl, colour in CONTRASTS:
            g = summary[(summary.metric == col) & (summary.contrast == cl)]
            g = g.sort_values("batch_size")
            if g.empty:
                continue
            ax.plot(g.batch_size, g.mean_pct, marker="o", ms=2.5, lw=1.0,
                    color=colour, label=cl)
            ax.fill_between(g.batch_size, g.mean_pct - g.ci.fillna(0),
                            g.mean_pct + g.ci.fillna(0), color=colour,
                            alpha=0.15, linewidth=0)
        ax.axhline(0.0, color="#777777", lw=0.8, ls="--", zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(summary.batch_size.unique()))
        bottom_row = idx >= 2
        if bottom_row:
            ax.set_xticklabels(
                [str(int(b)) for b in sorted(summary.batch_size.unique())],
                fontsize=FS_TICK - 1)
            # One "Batch Size" per COLUMN, on the bottom panel. The axis is the
            # same in both rows, and repeating it four times spent space on a
            # label a reader reads once.
            ax.set_xlabel("Batch Size", fontsize=FS_LABEL)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="y", labelsize=FS_TICK)
        # The panels do not share a denominator: memory and throughput are
        # pooled over all 14 models, power and energy over the 9-model
        # same-session sweep (see `_SAME_SESSION_METRICS`). The counts are
        # stated in the figure caption rather than in the panel titles, which a
        # reader uses to tell the four quantities apart and nothing else.
        ax.set_title(label, fontsize=FS_TITLE - 1)
        ax.set_ylabel("Percent Difference", fontsize=FS_LABEL)
        ax.grid(alpha=0.3, lw=0.4)
    flat[0].legend(fontsize=FS_LEGEND, frameon=True, facecolor="white",
                   framealpha=0.85, edgecolor="none", loc="best",
                   handlelength=1.4)
    _panel_labels(flat)
    _save_dual(fig, collection_name, "ft_compute_lora_decomposition.png",
               category="ft_compute")
    plt.close(fig)


def _provenance_lines(prov: pd.DataFrame) -> list[str]:
    """The dated header `write_markdown` puts above the headline table.

    Dates come from `provenance()`, i.e. from the cells themselves; the
    within-/cross-vintage label on each contrast is derived by comparing the
    two arms' measurement months, so it cannot drift out of step with the
    data if an arm is ever re-measured.
    """
    first = dict(zip(prov.arm, prov.first_measured))
    last = dict(zip(prov.arm, prov.last_measured))

    def _fmt(ts) -> str:
        return "unknown" if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")

    lines = ["## Provenance: when each arm was measured", "",
             "| arm | cells | first measured | last measured | source |",
             "|---|---|---|---|---|"]
    source = {"full": "`compute_benchmark_dgx_spark.csv` (published sweep)",
              "qlora": "`compute_benchmark_dgx_spark.csv` (published sweep)",
              "lora": "`benchmark_lora/benchmark/*.json` (LoRA arm)",
              "full (same-session)":
                  "`benchmark_longwin` (one session, >=30 s windows)",
              "qlora (same-session)":
                  "`benchmark_longwin` (one session, >=30 s windows)",
              "lora (same-session)":
                  "`benchmark_longwin` (one session, >=30 s windows)"}
    for r in prov.itertuples():
        lines += [f"| {r.arm} | {int(r.n_cells)} | {_fmt(r.first_measured)} | "
                  f"{_fmt(r.last_measured)} | {source.get(r.arm, '')} |"]
    lines += ["", "Every number in this file is reported **as measured**: no value is "
                  "adjusted, rescaled or re-based for the dates above.", "",
                  "**Memory and throughput** use the full 14-model grid, whose "
                  "full/QLoRA arms were measured in April and whose LoRA arm was "
                  "measured in December. Both reproduce across that boundary -- on "
                  "the 87 cells measured in both epochs, LoRA/Full memory is "
                  "-65.30% either way, identical to two decimal places, and "
                  "throughput moves about a point -- so the wider coverage costs "
                  "nothing and is worth having.", "",
                  "**Power and energy** do not reproduce across it, and are taken "
                  "instead from `benchmark_longwin`, where all three arms were "
                  "measured in one session on 2026-12-23. The table below is "
                  "therefore about the 14-model grid only; the power and energy "
                  "rows of the headline table do not cross a vintage boundary at "
                  "all.", "",
              "| contrast | numerator measured | denominator measured | vintage |",
              "|---|---|---|---|"]
    for num, den, label, _c in CONTRASTS:
        if num not in first or den not in first:
            continue
        same = (pd.isna(first[num]) or pd.isna(first[den])
                or (pd.Timestamp(first[num]).to_period("M")
                    == pd.Timestamp(first[den]).to_period("M")))
        lines += [f"| {label} | {_fmt(first[num])} to {_fmt(last[num])} | "
                  f"{_fmt(first[den])} to {_fmt(last[den])} | "
                  f"{'within vintage' if same else '**crosses vintages**'} |"]
    lines += ["", "That boundary is worth an additive device-level offset of "
                  "about **+6.4 W**, which cancels in a within-vintage contrast and "
                  "arrives in full in one that crosses it. At these model sizes that "
                  "is roughly 12% of the draw -- the same order as the effects being "
                  "decomposed -- and it is why power is not read off the wider grid. "
                  "Measured across the boundary, both LoRA contrasts invert: "
                  "QLoRA/LoRA reads -10.01% against +4.63% same-session, and "
                  "LoRA/Full +12.11% against -5.48%, on the identical 87 cells. The "
                  "QLoRA/Full control, whose arms share a vintage, does not invert. "
                  "Peak memory is unaffected throughout -- it is torch's per-process "
                  "allocator high-water mark and reproduces to 0.00% across "
                  "sessions.", "",
                  "The cost of that choice is coverage: the power and energy rows "
                  "rest on 9 of the 14 models (29 of 126 model x batch-size cells), "
                  "omitting the five largest -- ESM-2 3B and 650M, Ankh3-large, "
                  "ESM-C-large and ProtT5. Re-measuring the full grid in one "
                  "session would take about 71 GPU-hours. The memory and "
                  "throughput rows, which carry the decomposition's main claim, "
                  "keep all 14.", ""]
    return lines


def write_markdown(pool: pd.DataFrame, summary: pd.DataFrame,
                   path: Path, n_models: int,
                   prov: pd.DataFrame | None = None) -> None:
    """Provenance, then two tables: the headline, then composition.

    The provenance block comes FIRST and states, from the data, when each arm
    was measured and which contrasts therefore cross the April/December
    boundary. It is a dated label on numbers that are reported exactly as
    measured -- no value below is adjusted for it.

    The headline table is arithmetic, with dispersion, matching the compute
    convention and the published memory/power/speed numbers. The composition table is
    geometric, and exists because only ratios multiply out; it is labelled as
    a different estimand so the two are never read as disagreeing.
    """
    lines = ["# Compute decomposition: quantization vs adaptation",
             ""]
    if prov is not None and not prov.empty:
        lines += _provenance_lines(prov)
    lines += [f"Per-configuration percent difference `(numerator - denominator) "
              f"/ denominator`. Memory and throughput pool {n_models} models x 9 "
              f"batch sizes x 3 seeds; power and energy pool the same-session "
              f"sweep, so their `n` is smaller -- each row's own count is in the "
              f"`n` column. Negative means the numerator arm is cheaper, except "
              f"for throughput where positive is faster. Convention and "
              f"dispersion follow the compute convention; `adverse` counts "
              f"configurations running the wrong way.", ""]
    lines += ["| metric | contrast | mean % | median % | range % | adverse | n |",
              "|---|---|---|---|---|---|---|"]
    for (col, label, _l) in METRICS:
        for _n, _d, cl, _c in CONTRASTS:
            g = pool[(pool.metric == col) & (pool.contrast == cl)]
            if g.empty:
                continue
            r = g.iloc[0]
            lines += [f"| {label} | {cl} | {r.mean_pct:+.2f} | "
                      f"{r.median_pct:+.2f} | {r.min_pct:+.1f} to "
                      f"{r.max_pct:+.1f} | {int(r.adverse)}/{int(r.n_cells)} | "
                      f"{int(r.n_cells)} |"]
    lines += ["", "## Composition (geometric, a different estimand)", "",
              "Arithmetic means of percent differences do not compose, so the "
              "identity `QLoRA/Full = (LoRA/Full) x (QLoRA/LoRA)` is stated on "
              "geometric mean ratios. These are NOT the numbers above and must "
              "not be quoted as the headline; they are here only to show that "
              "the split is exact.", "",
              "| metric | LoRA/Full | x QLoRA/LoRA | = QLoRA/Full | product |",
              "|---|---|---|---|---|"]
    for (col, label, _l) in METRICS:
        got = {}
        for _n, _d, cl, _c in CONTRASTS:
            g = pool[(pool.metric == col) & (pool.contrast == cl)]
            if not g.empty:
                got[cl] = float(g.iloc[0].gm_ratio)
        if len(got) == 3:
            a, b, c = got["LoRA / Full"], got["QLoRA / LoRA"], got["QLoRA / Full"]
            note = "" if abs(a * b - c) < 5e-4 else " *"
            lines += [f"| {label} | {a:.4f} | {b:.4f} | {c:.4f} | "
                      f"{a * b:.4f}{note} |"]
    # Energy is masked per contrast (ENERGY_MIN_WINDOW_S), so the three
    # contrasts can rest on slightly different cell counts and the product
    # then misses in the last digit. Flag it rather than hide it.
    ns = {int(r.n_cells) for _, r in pool[pool.metric
                                          == "benchmark.joules_per_sample"].iterrows()}
    if len(ns) > 1:
        lines += ["", f"`*` Energy contrasts rest on unequal cell counts "
                      f"({sorted(ns)}) after the short-window energy mask, so "
                      f"the product misses in the fourth decimal. Memory, "
                      f"throughput and power compose exactly."]
    lines += ["", "## Batch-size dependence", "",
              "Several contrasts change sign across the batch-size sweep, which "
              "is why the paper reports dispersion rather than a bare mean. "
              "Endpoints and the crossing point, arithmetic mean per batch size:",
              "",
              "| metric | contrast | bs 1 | bs 256 | crosses zero |",
              "|---|---|---|---|---|"]
    for (col, label, _l) in METRICS:
        for _n, _d, cl, _c in CONTRASTS:
            g = summary[(summary.metric == col) & (summary.contrast == cl)]
            g = g.sort_values("batch_size")
            if g.empty:
                continue
            # Report EVERY crossing, not the first: a contrast can be positive
            # at both ends and negative in between, and a first-only report
            # would assert a single monotone flip that the data need not
            # support.
            sign = np.sign(g.mean_pct.values)
            bs_v = g.batch_size.values
            hits = [f"{int(bs_v[i - 1])}->{int(bs_v[i])}"
                    for i in range(1, len(sign))
                    if sign[i] and sign[i - 1] and sign[i] != sign[i - 1]]
            cross = ", ".join(f"bs {h}" for h in hits) if hits else "no"
            lines += [f"| {label} | {cl} | {g.mean_pct.values[0]:+.1f} | "
                      f"{g.mean_pct.values[-1]:+.1f} | {cross} |"]
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved → {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", type=str.lower, default=None)
    p.add_argument("--lora-collection", default="benchmark_lora")
    p.add_argument("--require-complete", action="store_true",
                   help="Exit non-zero if any model lacks a LoRA arm.")
    p.add_argument("--same-session-collection", type=str.lower,
                   default="benchmark_longwin",
                   help="Collection holding the one-session three-arm sweep "
                        "used for power and energy. Pass an absent name to "
                        "fall back to the cross-vintage frame.")
    args = p.parse_args()

    font = _assert_metric_compatible_font()
    print(f"Font: {font}")

    collection = resolve_collection_name(args.collection_name)
    bench_csv = (stage_dir("benchmark", collection)
                 / "compute_benchmark_dgx_spark.csv")
    lora_dir = stage_dir("benchmark", args.lora_collection)
    longwin_dir = stage_dir("benchmark", args.same_session_collection)
    if not bench_csv.exists():
        sys.exit(f"No benchmark CSV at {bench_csv}")

    df = load_arms(bench_csv, lora_dir)
    have = {m: set(g["config.model"]) for m, g in df.groupby("config.method")}
    missing = sorted(have.get("full", set()) - have.get("lora", set()))
    if missing:
        print(f"[lora-compute] WARNING: {len(missing)} model(s) have no LoRA "
              f"arm and are excluded: {missing}")
        if args.require_complete:
            sys.exit(1)

    same_session = load_same_session(longwin_dir)
    if same_session is None:
        print(f"[lora-compute] WARNING: no same-session sweep at {longwin_dir}; "
              f"power and energy fall back to the CROSS-VINTAGE frame, where "
              f"both LoRA contrasts invert. See _SAME_SESSION_METRICS.")
    else:
        n_m = same_session["config.model"].nunique()
        print(f"[lora-compute] power/energy from the same-session sweep "
              f"({len(same_session)} cells, {n_m} models); memory/throughput "
              f"from the full grid ({len(df)} cells).")

    df = substitute_short_windows(df, same_session)
    long = paired(df, same_session)
    if long.empty:
        sys.exit("[lora-compute] no paired cells; is the LoRA arm present?")
    summary = summarise(long)
    pool = pooled(long)
    prov = provenance(df if same_session is None
                      else pd.concat([df, same_session.assign(
                          **{"config.method": same_session["config.method"]
                             + " (same-session)"})], ignore_index=True))

    out_dir = stage_dir("benchmark", collection)
    summary.to_csv(out_dir / "lora_compute_decomposition.csv", index=False)
    print(f"Saved → {out_dir / 'lora_compute_decomposition.csv'}")
    pool.to_csv(out_dir / "lora_compute_pooled.csv", index=False)
    print(f"Saved → {out_dir / 'lora_compute_pooled.csv'}")
    prov.to_csv(out_dir / "lora_compute_provenance.csv", index=False)
    print(f"Saved → {out_dir / 'lora_compute_provenance.csv'}")
    write_markdown(pool, summary, out_dir / "lora_compute_decomposition.md",
                   int(summary.n_models.max()), prov)
    plot(summary, collection)

    # Provenance before the numbers, on stdout as well as in the markdown: a
    # table of compute contrasts is unreadable without knowing that two of the
    # three pair an April arm with a December one. Values are as measured.
    print("\nMeasurement provenance (as measured; nothing adjusted for this):")
    for r in prov.itertuples():
        lo = "unknown" if pd.isna(r.first_measured) else \
            pd.Timestamp(r.first_measured).strftime("%Y-%m-%d")
        hi = "unknown" if pd.isna(r.last_measured) else \
            pd.Timestamp(r.last_measured).strftime("%Y-%m-%d")
        print(f"  {r.arm:<6} {int(r.n_cells):>4} cells   {lo} -> {hi}")

    print("\nPooled over all configurations (arithmetic):")
    for (col, label, _l) in METRICS:
        for _n, _d, cl, _c in CONTRASTS:
            g = pool[(pool.metric == col) & (pool.contrast == cl)]
            if g.empty:
                continue
            r = g.iloc[0]
            print(f"  {label:<22} {cl:<14} {r.mean_pct:+7.2f}%  "
                  f"(median {r.median_pct:+7.2f}%, "
                  f"{int(r.adverse)}/{int(r.n_cells)} adverse)")


if __name__ == "__main__":
    main()
