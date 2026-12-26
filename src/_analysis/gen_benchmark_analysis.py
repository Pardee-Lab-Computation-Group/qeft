"""
Aggregator + heatmap renderer for the unconditional-generation compute benchmark.

Inputs (per cell): `<collection>/benchmark/gen_<model>_<method>_seed<S>.json`,
written by `src/_benchmark/gen_runner.py`.

Outputs:
  CSV     `<collection>/benchmark/gen-benchmark-perfs.csv`
            One row per (model, method, seed) cell. status=="ok" rows only;
            skipped cells are reported once at aggregation time.
  Figure  `<collection>/figures/uncon_compute/uncon_compute_heatmap.{png,svg,eps}`
            3 rows (Memory / Latency / Power) × N model columns.
            Each cell shows the paired geometric-mean ratio across 3 seeds with
            a ±half-width annotation. All metrics are oriented so that
            lower = better (blue), with a single shared colour bar.

Ratio orientation
-----------------
All ratios are expressed in "q / full" in natural units — lower < 1 means
quantization wins, unified blue-at-low colour convention:

  Memory   q_mem   / full_mem    <1 ⇒ quantization uses less memory
  Latency  q_time  / full_time   <1 ⇒ quantization is faster
           (stored as aa_per_s; ratio = full_speed / q_speed = q_time / full_time)
  Power    q_power / full_power  <1 ⇒ quantization draws less power

Statistics
----------
Per cell uses `compute_paired_stats` from `finetuning_perf_analysis` — the same
log-space geometric mean and t-based 95% CI we use for the finetune heatmap.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _analysis.finetuning_perf_analysis import (
    SymmetricPowerNorm,
    build_custom_heatmap,
    compute_paired_stats,
)
from _constants.paths import fig_path, figures_dir, stage_dir
from _constants.run_defaults import (
    GENERATIVE_MODELS,
    GEN_MODEL_DISPLAY_NAMES,
    SEEDS,
)


# Per-metric layout: (display label, JSON column, "latency"/"memory"/"power" kind).
# All ratios are lower-is-better (q / full in natural units).  "latency" kind
# uses full/q in aa_per_s units, which equals q/full in time units.
METRICS: list[tuple[str, str, str]] = [
    ("Memory",  "peak_mem_allocated_mb", "memory"),
    ("Latency", "aa_per_s",              "latency"),
    ("Power",   "avg_power_w",           "power"),
]

# Fixed left→right column order for the heatmap (kept in sync with
# `figure_publication.GEN_COMPUTE_MODEL_ORDER`).
GEN_COMPUTE_MODEL_ORDER: list[str] = ["prollama", "proteinglm", "progen2", "protgpt2", "esm3"]


# ---------------------------------------------------------------------------
# JSON aggregation
# ---------------------------------------------------------------------------

_FLAT_BENCHMARK_KEYS = (
    "elapsed_s", "n_seqs", "total_aa", "total_new_tokens",
    "aa_per_s", "tokens_per_s", "s_per_seq",
    "avg_power_w", "energy_j",
    "steady_mem_allocated_mb", "steady_mem_reserved_mb",
    "peak_mem_allocated_mb", "peak_mem_reserved_mb",
    "joules_per_aa", "joules_per_seq", "joules_per_token",
)


def _flatten(payload: dict) -> dict:
    """Project a per-cell JSON into a flat row for the long CSV."""
    cfg = payload.get("config", {}) or {}
    bench = payload.get("benchmark", {}) or {}
    hw = payload.get("hw", {}) or {}
    row = {
        "model": cfg.get("model"),
        "method": cfg.get("method"),
        "seed": cfg.get("seed"),
        "status": payload.get("status"),
        "gpu_name": hw.get("gpu_name"),
    }
    for k in _FLAT_BENCHMARK_KEYS:
        row[k] = bench.get(k)
    return row


def build_gen_perf_csv(
    collection_name: str,
    models: Iterable[str] | None = None,
) -> Path:
    """Aggregate per-cell `gen_*.json` into `gen-benchmark-perfs.csv`.

    A PARTIAL sweep still writes: cells with status != "ok", or unreadable
    ones, are reported at the end rather than aborting, because a partial sweep
    is useful for inspection. An EMPTY one does not. Two cases are refused
    before anything is written, and they are different faults:

      no `gen_*.json` at all   the collection holds no generation benchmark.
                               Almost always the wrong `--collection-name`.
      every cell failed        the sweep ran and produced nothing usable.

    Writing a header-only CSV for either would re-create, under the exact
    published filename, a file that looks like an artefact and contains no
    measurement.
    """
    bench_dir = stage_dir("benchmark", collection_name)
    if not bench_dir.exists():
        raise FileNotFoundError(
            f"No benchmark stage directory at {bench_dir} — run gen_benchmark first."
        )

    models = list(models) if models is not None else list(GENERATIVE_MODELS)
    rows: list[dict] = []
    skipped: list[str] = []

    for path in sorted(bench_dir.glob("gen_*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception as exc:
            skipped.append(f"{path.name}: unreadable ({exc!r})")
            continue
        status = payload.get("status")
        if status != "ok":
            skipped.append(f"{path.name}: status={status} error={payload.get('error')!r}")
            continue
        row = _flatten(payload)
        if row["model"] not in models:
            continue
        rows.append(row)

    if not rows and not skipped:
        raise FileNotFoundError(
            f"No gen_*.json under {bench_dir} \u2014 collection {collection_name!r} "
            "holds no generation-benchmark cells, so there is nothing to "
            "aggregate and no CSV will be written. Run "
            "src/gen_benchmark_batch.py first, or name the collection that has "
            "them (the published sweep is 'gen_benchmark_n50')."
        )
    if not rows:
        raise RuntimeError(
            f"All {len(skipped)} gen_*.json under {bench_dir} failed; refusing to "
            f"write a 0-row {bench_dir / 'gen-benchmark-perfs.csv'}:\n"
            + "\n".join(f"  - {line}" for line in skipped)
        )

    df = pd.DataFrame(rows, columns=["model", "method", "seed", "status", "gpu_name", *_FLAT_BENCHMARK_KEYS])
    out_path = bench_dir / "gen-benchmark-perfs.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} ok rows)")
    if skipped:
        print(f"Skipped {len(skipped)} cell(s):")
        for line in skipped:
            print(f"  - {line}")
    return out_path


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def _paired_stats_for_metric(
    full_vals: np.ndarray, q_vals: np.ndarray, kind: str
) -> tuple[float, float]:
    """Returns (geo_mean_ratio, half_width) oriented so lower = better for all metrics.
    Latency uses full/q in aa_per_s units, which equals q_time/full_time."""
    if kind == "latency":
        geo, hw, _, _ = compute_paired_stats(q_vals, full_vals)   # full/q in speed = q/full in time
    else:
        geo, hw, _, _ = compute_paired_stats(full_vals, q_vals)   # q/full
    return geo, hw


def _seed_aligned_pair(
    df: pd.DataFrame, model: str, metric_col: str, seeds: list[int]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (full_vals, q_vals) aligned by seed in `seeds` order, or None
    if any required (method, seed) cell is missing, NaN, or non-positive
    (compute_paired_stats takes a log so 0/negative values would blow up)."""
    full_vals: list[float] = []
    q_vals: list[float] = []
    for s in seeds:
        full_row = df[(df["model"] == model) & (df["method"] == "full") & (df["seed"] == s)]
        q_row    = df[(df["model"] == model) & (df["method"] == "q")    & (df["seed"] == s)]
        if full_row.empty or q_row.empty:
            return None
        f = float(full_row.iloc[0][metric_col])
        q = float(q_row.iloc[0][metric_col])
        if not (np.isfinite(f) and np.isfinite(q) and f > 0 and q > 0):
            return None
        full_vals.append(f)
        q_vals.append(q)
    return np.asarray(full_vals), np.asarray(q_vals)


def plot_gen_heatmap(
    df: pd.DataFrame,
    collection_name: str,
    models: list[str],
    seeds: list[int],
) -> Path:
    """Render the 3-metric × N-model heatmap. Returns the path to the PNG."""
    # Canonical left→right column order (unlisted models appended in input order).
    models = [m for m in GEN_COMPUTE_MODEL_ORDER if m in models] + \
             [m for m in models if m not in GEN_COMPUTE_MODEL_ORDER]
    n_metrics = len(METRICS)
    n_models = len(models)

    metric_labels = [m[0] for m in METRICS]
    ratio_matrix = np.full((n_metrics, n_models), np.nan)
    half_matrix = np.full((n_metrics, n_models), np.nan)

    missing: list[str] = []
    for i, (label, col, kind) in enumerate(METRICS):
        for j, model in enumerate(models):
            pair = _seed_aligned_pair(df, model, col, seeds)
            if pair is None:
                missing.append(f"model={model} metric={col}")
                continue
            full_vals, q_vals = pair
            geo, hw = _paired_stats_for_metric(full_vals, q_vals, kind)
            ratio_matrix[i, j] = geo
            half_matrix[i, j] = hw

    if missing:
        print("Heatmap: skipped (model, metric) pairs without all 3 paired seeds:")
        for line in missing:
            print(f"  - {line}")

    # Single unified cmap: blue=low=better for all metrics
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "bwr_rev", [(0, "#4575b4"), (0.5, "#ffffff"), (1, "#d73027")]
    )

    deviations = np.abs(ratio_matrix - 1.0)
    nanmax_dev = np.nanmax(deviations) if np.any(np.isfinite(deviations)) else np.nan
    abs_dev = max(float(nanmax_dev) if np.isfinite(nanmax_dev) else 0.5, 0.05)
    norm = SymmetricPowerNorm(gamma=0.5, vcenter=1.0, vmin=1.0 - abs_dev, vmax=1.0 + abs_dev)

    mean_df = pd.DataFrame(ratio_matrix, index=metric_labels, columns=models)
    half_df = pd.DataFrame(half_matrix, index=metric_labels, columns=models)

    fig, ax = build_custom_heatmap(
        mean_df,
        half_df,
        model_name_order=metric_labels,
        model_name_conversion=GEN_MODEL_DISPLAY_NAMES,
        title="Generation Compute: Quantization vs. Full Precision",
        save_path=None,
        get_color=cmap,
        norm=norm,
        abs_dev=abs_dev,
    )

    # Layout constants mirroring build_custom_heatmap internals
    cell_w, cell_h, gap = 1.0, 0.75, 0.02
    x_max = (n_models - 1) * (cell_w + gap) + cell_w
    y_top = cell_h                                    # top edge of row 0
    y_bot = -((n_metrics - 1) * (cell_h + gap))      # bottom edge of last row
    cb_w = 0.20
    cb_x = x_max + 0.30

    # Unified colour bar pinned to exact heatmap height — blue at bottom (low = better)
    candidate_ticks = np.array([0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0])
    cb_bounds = np.linspace(1.0 - abs_dev, 1.0 + abs_dev, 256)
    cax = ax.inset_axes(
        [cb_x, y_bot, cb_w, y_top - y_bot],
        transform=ax.transData,
    )
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        boundaries=cb_bounds,
        orientation="vertical",
    )
    cb.set_label("q / full ratio  (lower = better)", fontsize=9)
    valid = (candidate_ticks >= cb_bounds[0]) & (candidate_ticks <= cb_bounds[-1])
    cb.set_ticks(candidate_ticks[valid].tolist())
    cb.set_ticklabels([f"{r:.2g}×" for r in candidate_ticks[valid]], fontsize=8)
    ax.set_xlim(-0.9, cb_x + cb_w + 0.6)

    fig.suptitle("Generation Compute: Quantization vs. Full Precision",
                 fontsize=16, x=0.5, ha="center", y=0.98)
    fig.tight_layout()

    figures_dir("uncon_compute", collection_name).mkdir(parents=True, exist_ok=True)
    out_png = fig_path("uncon_compute", "heatmap.png", collection_name)
    out_svg = fig_path("uncon_compute", "heatmap.svg", collection_name)
    out_eps = fig_path("uncon_compute", "heatmap.eps", collection_name)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    fig.savefig(out_eps, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap → {out_png}")
    print(f"Saved heatmap → {out_svg}")
    print(f"Saved heatmap → {out_eps}")
    return out_png


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def run_gen_perf_analysis(
    collection_name: str,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    rebuild_csv: bool = True,
) -> None:
    models = list(models or GENERATIVE_MODELS)
    seeds = list(seeds or SEEDS)

    if rebuild_csv:
        build_gen_perf_csv(collection_name, models=models)

    csv_path = stage_dir("benchmark", collection_name) / "gen-benchmark-perfs.csv"
    if not csv_path.exists():
        sys.exit(f"ERROR: {csv_path} not found. Re-run with rebuild_csv=True.")
    df = pd.read_csv(csv_path)
    if df.empty:
        sys.exit(f"ERROR: {csv_path} has no rows — no successful gen_benchmark cells found.")

    plot_gen_heatmap(df, collection_name, models=models, seeds=seeds)
