"""
Finetuning performance analysis figures + CSV aggregator.

Statistical methodology
-----------------------
All figures compare QLoRA fine-tuning against full fine-tuning via the
**paired geometric mean ratio** (QLoRA / Full).

Per-cell statistic (heatmap, bar plots, per-dataset scatter)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
For each (model, dataset) cell with n=3 paired replicates at fixed seeds:

    log_ratios_i = log(qlora_i / full_i),  i = 1..3
    geometric mean ratio  = exp( mean(log_ratios) )
    95% CI                = exp( mean ± t_{0.975, df=2} · sd / √3 )

Two-stage aggregation across datasets (all-dataset scatter)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  Stage 1 – per-dataset log geo-mean  μ_d = mean(log_ratios_{d,1..3})
  Stage 2 – across-dataset mean       μ̄ = mean({μ_1, …, μ_6}),
            CI on log scale with t_{0.975, df=5}.

CSV input format
----------------
`finetuning-perfs.csv` has one row per (model, dataset) with columns:
  model_name, dataset_name, full_seed_1..3, qlora_seed_1..3
where seed_1, seed_2, seed_3 map to the canonical seeds (4, 20, 11235).

Use `build_perf_csv(...)` to (re)generate the summary CSV from per-run
merged finetune CSVs in `<collection>/finetuning/`.

The last-block aggregate
------------------------
`finetuning-perfs-last-block.csv` is the aggregate the publication figures read
(Figs. 2, 3, S1 and `pub_arm_decomposition`). It is a deposited measurement of
record, not a derived file: it is read here, never written. It carries the same
six value columns as `finetuning-perfs.csv`.

Some merged run CSVs hold more than one run of the same configuration, appended
as repeated `epoch,...` header blocks. The last block is the authoritative one,
and `_read_test_row` applies that rule uniformly, so the same reader serves both
aggregates.

Colour scaling
--------------
The heatmap uses `NeutralBandNorm`: QLoRA/Full ratios within 1.0 ± 0.02 render
pure white (a parity dead-band of ±2%); outside the band each side ramps
independently to its real data extent, optionally with a gamma<1 accentuation
of small deviations. `SymmetricPowerNorm` is the symmetric alternative, used by
`gen_benchmark_analysis` and `figure_publication`.
"""

import json
import matplotlib.patches as patches
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

from _constants.paths import fig_path, figures_dir, stage_dir
from _constants.run_defaults import (
    ACCURACY_DATASETS,
    ALL_MODELS,
    DATASET_MAP,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    FAMILY_COLORS,
    FAMILY_MAP,
    FULL_COLOR,
    ACCENT_GREEN as QLORA_COLOR,
    HEATMAP_MODEL_MAP,
    MODEL_BATCH_SIZES,
    MODEL_LEARNING_RATES,
    MODEL_MAP,
    MODEL_SIZE_MAP,
    NEUTRAL_GRID_COLOR as PARITY_LINE_COLOR,
    SEEDS,
)


# Active analysis sets, derived from run_defaults.
PERF_MODELS: list[str] = list(ALL_MODELS)
PERF_DATASETS: list[str] = list(DATASET_MAP.keys())

#: The two aggregates under `<collection>/finetuning/`. `PERF_CSV_NAME` is the
#: plain aggregate; `LAST_BLOCK_CSV_NAME` is the aggregate the publication figures
#: read, and is checksummed in `artefact_index.csv`.
PERF_CSV_NAME = "finetuning-perfs.csv"
LAST_BLOCK_CSV_NAME = "finetuning-perfs-last-block.csv"



# ---------------------------------------------------------------------------
# CSV aggregation: per-run merged CSVs -> finetuning-perfs.csv
# ---------------------------------------------------------------------------

def _merged_csv_name(model_name: str, dataset_name: str, method: str,
                     seeds: list[int]) -> str:
    seed_str = "_".join(str(s) for s in seeds)
    lr = MODEL_LEARNING_RATES[model_name]
    bs = MODEL_BATCH_SIZES[model_name]
    return (
        f"{model_name}-{dataset_name}-{method}-e-{DEFAULT_EPOCHS}-p-{DEFAULT_PATIENCE}-"
        f"lr-{lr}-bs-{bs}-seeds-{seed_str}.csv"
    )


def _eval_metric_col(dataset_name: str, seed: int) -> str:
    metric = "accuracy" if dataset_name in ACCURACY_DATASETS else "spearmanr"
    return f"eval_{metric}_seed_{seed}"


def _read_test_row(csv_path: Path) -> pd.Series:
    """Return a Series of each seed's final test metrics from a merged finetune CSV.

    Locates each seed's test value **independently**, by the row in which that
    seed's own `train_loss_seed_<s>` column holds the literal string "test". That
    marker is written by `finetune.py` on exactly the row carrying that seed's test
    evaluation, so it identifies the right row per seed even when the seeds are not
    aligned with each other.

    They often are not: early stopping lets seeds finish at different epochs, so
    a merged CSV can carry each seed's test row on a different line. Taking "the
    row whose epoch column says test" would then read some seeds' *epoch*
    metrics as their test metrics, or miss them entirely.

    Repeated header blocks (a config appended to across several invocations) are
    handled by taking the last block.
    """
    text = csv_path.read_text().splitlines()
    header_idxs = [i for i, line in enumerate(text) if line.startswith("epoch,")]
    if not header_idxs:
        raise RuntimeError(f"No header row found in {csv_path}")
    block = "\n".join(text[header_idxs[-1]:])
    df = pd.read_csv(pd.io.common.StringIO(block))

    seed_cols = [c for c in df.columns if c.startswith("train_loss_seed_")]
    if not seed_cols:
        raise RuntimeError(f"No per-seed columns found in {csv_path}")

    merged: dict[str, float] = {}
    found_any = False
    for train_col in seed_cols:
        seed = train_col[len("train_loss_seed_"):]
        marker = df[df[train_col].astype(str).str.strip() == "test"]
        if marker.empty:
            continue
        found_any = True
        row = marker.iloc[-1]
        for col in df.columns:
            if col.endswith(f"_seed_{seed}") and not col.startswith("train_loss"):
                if pd.notna(row[col]):
                    merged[col] = float(row[col])

    if not found_any:
        raise RuntimeError(f"No 'test' marker found for any seed in {csv_path}")
    return pd.Series(merged)


def build_perf_csv(
    collection_name: str,
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
    methods: tuple[str, ...] = ("full", "qlora"),
) -> Path:
    """Aggregate per-run merged CSVs into `finetuning-perfs.csv`.

    Output: `<collection>/finetuning/finetuning-perfs.csv` with columns
    `model_name, dataset_name, full_seed_1..3, qlora_seed_1..3` where
    seed_1..3 map to the actual seed values in `seeds` (default
    `run_defaults.SEEDS = [4, 20, 11235]`).

    Aborts with a precise listing if any (model, dataset, method) merged CSV
    is missing or its 'test' row lacks a per-seed metric column.
    """
    models = list(models or PERF_MODELS)
    datasets = list(datasets or PERF_DATASETS)
    seeds = list(seeds or SEEDS)
    if len(seeds) != 3:
        raise ValueError(f"`finetuning-perfs.csv` schema expects exactly 3 seeds, got {seeds}")

    ft_dir = stage_dir("finetuning", collection_name)
    missing: list[str] = []
    rows: list[dict] = []

    for model_name in models:
        for dataset_name in datasets:
            row: dict = {"model_name": model_name, "dataset_name": dataset_name}
            ok = True
            for method in methods:
                csv_name = _merged_csv_name(model_name, dataset_name, method, seeds)
                csv_path = ft_dir / csv_name
                if not csv_path.exists():
                    missing.append(str(csv_path))
                    ok = False
                    continue
                try:
                    test_row = _read_test_row(csv_path)
                except Exception as exc:
                    missing.append(f"{csv_path}: {exc}")
                    ok = False
                    continue
                for i, seed in enumerate(seeds, start=1):
                    col = _eval_metric_col(dataset_name, seed)
                    if col not in test_row.index or pd.isna(test_row[col]):
                        missing.append(f"{csv_path} :: {col}")
                        ok = False
                        continue
                    row[f"{method}_seed_{i}"] = float(test_row[col])
            if ok:
                rows.append(row)

    if missing:
        details = "\n  - ".join(missing)
        raise RuntimeError(
            "Cannot build finetuning-perfs.csv — missing or malformed inputs:\n"
            f"  - {details}\n"
            "Investigate why these are missing before continuing."
        )

    df = pd.DataFrame(rows, columns=[
        "model_name", "dataset_name",
        *[f"{m}_seed_{i}" for m in methods for i in (1, 2, 3)],
    ])
    out_path = ft_dir / PERF_CSV_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows)")
    return out_path



def _validate_csv_against_models(df: pd.DataFrame, models: list[str], datasets: list[str]) -> None:
    """Abort with precise listing if any (model, dataset) row is missing in the CSV."""
    missing: list[tuple[str, str]] = []
    for m in models:
        for d in datasets:
            row = df[(df["dataset_name"] == d) & (df["model_name"] == m)]
            if row.empty:
                missing.append((m, d))
    if missing:
        listed = "\n  - ".join(f"model={m!r}, dataset={d!r}" for m, d in missing)
        raise RuntimeError(
            "finetuning-perfs.csv is missing rows for the requested models/datasets:\n"
            f"  - {listed}\n"
            "Re-run finetuning for these or remove them from --models/--datasets."
        )


# ---------------------------------------------------------------------------
# Custom norm: symmetric power scaling around a centre value
# ---------------------------------------------------------------------------

class SymmetricPowerNorm(mcolors.Normalize):
    """
    Linear in ratio units but with a power (gamma) compression so that small
    deviations from vcenter map to visible colour.  gamma < 1 accentuates
    small differences; gamma = 1 is equivalent to plain Normalize.
    """

    def __init__(self, gamma=0.5, vcenter=1.0, vmin=None, vmax=None):
        super().__init__(vmin=vmin, vmax=vmax)
        self.gamma = gamma
        self.vcenter = vcenter

    def __call__(self, value, clip=None):  # noqa: ARG002
        vmin: float = self.vmin  # type: ignore[assignment]
        vmax: float = self.vmax  # type: ignore[assignment]
        half = max(self.vcenter - vmin, vmax - self.vcenter)
        x = np.ma.asarray(value, dtype=float)
        d = np.ma.clip((x - self.vcenter) / half, -1.0, 1.0)
        d_pow = np.sign(d) * np.ma.power(np.ma.abs(d), self.gamma)
        return np.ma.array(0.5 + 0.5 * d_pow, mask=np.ma.getmask(x))

    def inverse(self, value):
        vmin: float = self.vmin  # type: ignore[assignment]
        vmax: float = self.vmax  # type: ignore[assignment]
        half = max(self.vcenter - vmin, vmax - self.vcenter)
        t = np.clip(2.0 * (np.asarray(value) - 0.5), -1.0, 1.0)
        t_inv = np.sign(t) * np.abs(t) ** (1.0 / self.gamma)
        return self.vcenter + t_inv * half


class NeutralBandNorm(mcolors.Normalize):
    """Diverging normalize with a flat white parity dead-band around `vcenter`.

    Values within ``[vcenter - band, vcenter + band]`` map to exactly 0.5 (the
    colormap's neutral/white midpoint). Outside the band, colour intensity is a
    function of **absolute distance from ``vcenter``** using a single shared
    scale (``half = max(vcenter - vmin, vmax - vcenter)``). This is deliberately
    symmetric: a deviation of +0.04 is exactly as intense as −0.04, so a value
    just above parity can never look as saturated as a large drop below it.

    ``gamma`` shapes the (shared) ramp: ``gamma < 1`` lifts small deviations a
    little on both sides equally; ``gamma = 1`` is linear. The colour bar's
    displayed *range* is chosen separately by the caller, so the legend can
    still show the real (possibly asymmetric) data span.
    """

    def __init__(self, band=0.02, vcenter=1.0, vmin=None, vmax=None, gamma=1.0):
        super().__init__(vmin=vmin, vmax=vmax)
        self.band = band
        self.vcenter = vcenter
        self.gamma = gamma

    def _denom(self) -> float:
        half = max(self.vcenter - self.vmin, self.vmax - self.vcenter)  # type: ignore[operator]
        return max(half - self.band, 1e-9)

    def __call__(self, value, clip=None):  # noqa: ARG002
        x = np.ma.asarray(value, dtype=float)
        denom = self._denom()
        d = x - self.vcenter
        tr = np.ma.clip((d - self.band) / denom, 0.0, 1.0) ** self.gamma
        tl = np.ma.clip((-d - self.band) / denom, 0.0, 1.0) ** self.gamma
        out = np.ma.where(
            d > self.band, 0.5 + 0.5 * tr,
            np.ma.where(d < -self.band, 0.5 - 0.5 * tl, 0.5),
        )
        return np.ma.array(out, mask=np.ma.getmask(x))

    def inverse(self, value):
        v = np.asarray(value, dtype=float)
        denom = self._denom()
        inv_g = 1.0 / self.gamma
        return np.where(
            v >= 0.5,
            self.vcenter + self.band + (((v - 0.5) / 0.5) ** inv_g) * denom,
            self.vcenter - self.band - (((0.5 - v) / 0.5) ** inv_g) * denom,
        )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

T_CRIT = stats.t.ppf(0.975, df=2)   # ≈ 4.303 for n=3 pairs

def compute_paired_stats(full_vals, qlora_vals):
    full = np.asarray(full_vals, dtype=float)
    qlora = np.asarray(qlora_vals, dtype=float)
    log_ratios = np.log(qlora / full)
    l_bar = np.mean(log_ratios)
    se = np.std(log_ratios, ddof=1) / np.sqrt(3)
    lower = np.exp(l_bar - T_CRIT * se)
    upper = np.exp(l_bar + T_CRIT * se)
    geo_mean = np.exp(l_bar)
    half_width = (upper - lower) / 2
    return geo_mean, half_width, lower, upper


def compute_all_dataset_stats(df, datasets, model):
    per_dataset_log_means = []
    for ds in datasets:
        row = df[(df["dataset_name"] == ds) & (df["model_name"] == model)]
        if row.empty:
            sys.exit(f"ERROR: missing combination model={model!r}, dataset={ds!r} in CSV")
        row = row.iloc[0]
        full_vals = np.array([row["full_seed_1"], row["full_seed_2"], row["full_seed_3"]])
        qlora_vals = np.array([row["qlora_seed_1"], row["qlora_seed_2"], row["qlora_seed_3"]])
        mu_d = np.mean(np.log(qlora_vals / full_vals))
        per_dataset_log_means.append(mu_d)

    mu = np.array(per_dataset_log_means)
    n = len(mu)
    mu_bar = np.mean(mu)
    se = np.std(mu, ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    lower = np.exp(mu_bar - t_crit * se)
    upper = np.exp(mu_bar + t_crit * se)
    return np.exp(mu_bar), lower, upper


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def plot_heatmap(df, dataset_map, model_map, collection_name: str):
    datasets = list(dataset_map.keys())
    models = list(model_map.keys())
    n_ds = len(datasets)
    n_m = len(models)

    ratio_matrix = np.full((n_ds, n_m), np.nan)
    half_matrix = np.full((n_ds, n_m), np.nan)

    for i, ds in enumerate(datasets):
        for j, m in enumerate(models):
            row = df[(df["dataset_name"] == ds) & (df["model_name"] == m)]
            if row.empty:
                sys.exit(f"ERROR: missing combination model={m!r}, dataset={ds!r} in CSV")
            row = row.iloc[0]
            full_vals = [row["full_seed_1"], row["full_seed_2"], row["full_seed_3"]]
            qlora_vals = [row["qlora_seed_1"], row["qlora_seed_2"], row["qlora_seed_3"]]
            geo_mean, half_width, _, _ = compute_paired_stats(full_vals, qlora_vals)
            ratio_matrix[i, j] = geo_mean
            half_matrix[i, j] = half_width

    # Neutral parity dead-band: ratios within 1.0 ± PARITY_BAND render white.
    PARITY_BAND = 0.02
    deviations = np.abs(ratio_matrix - 1.0)
    abs_dev = max(float(np.nanmax(deviations)), PARITY_BAND + 0.01)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "bwr_custom",
        [(0, "#d73027"), (0.5, "#ffffff"), (1, "#4575b4")],
    )

    display_datasets = [dataset_map[d] for d in datasets]
    norm = NeutralBandNorm(band=PARITY_BAND, vcenter=1.0, vmin=1.0 - abs_dev, vmax=1.0 + abs_dev)
    fig, ax = build_custom_heatmap(
        pd.DataFrame(ratio_matrix, columns=models, index=display_datasets),
        pd.DataFrame(half_matrix, columns=models, index=display_datasets),
        model_name_order=display_datasets,
        model_name_conversion=HEATMAP_MODEL_MAP,
        title="Finetuning Performance Ratio",
        save_path=None,
        get_color=cmap,
        norm=norm,
        abs_dev=abs_dev
    )

    candidate_ticks = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98, 1.0, 1.02, 1.1])
    data_ratio_min = float(np.nanmin(ratio_matrix))
    data_ratio_max = float(np.nanmax(ratio_matrix))
    cb_pad = abs_dev * 0.05
    cb_lower = max(min(data_ratio_min - cb_pad, float(candidate_ticks[0])),  1.0 - abs_dev)
    cb_upper = min(max(data_ratio_max + cb_pad, float(candidate_ticks[-1])), 1.0 + abs_dev)
    cb_bounds = np.linspace(cb_lower, cb_upper, 256)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                      boundaries=cb_bounds, fraction=0.03, pad=0.02)
    cb.set_label("QLoRA / Full ratio", fontsize=9)
    valid = (candidate_ticks >= cb_bounds[0]) & (candidate_ticks <= cb_bounds[-1])
    cb.set_ticks(candidate_ticks[valid].tolist())
    cb.set_ticklabels([f"{r:.1f}×" for r in candidate_ticks[valid]], fontsize=8)

    fig.suptitle("Finetuning Performance Ratio", fontsize=18, x=0.5, ha='center', y=0.96)


    fig.tight_layout()
    out_path = fig_path("ft_perf", "heatmap.png", collection_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap → {out_path}")


def build_custom_heatmap(
    mean_matrix,
    err_matrix,
    model_name_order=None,
    model_name_conversion=None,
    title="Heatmap",
    save_path=None,
    get_color=None,
    norm=None,
    abs_dev=None,
    row_colormaps=None,
):
    """
    Create a custom heatmap with values and their ± interval half-widths.

    Parameters
    ----------
    mean_matrix : pd.DataFrame
    err_matrix : pd.DataFrame
    model_name_order : list, optional
        Row order
    model_name_conversion : dict, optional
        Column (model) name mapping for display labels
    title : str
    save_path : str or None
        If provided, saves png/svg/eps
    """

    # --- Reindex ---

    if model_name_order is not None:
        mean_matrix = mean_matrix.reindex(model_name_order)
        err_matrix = err_matrix.reindex(model_name_order)

    rows = list(mean_matrix.index)
    if model_name_conversion:
        mean_matrix = mean_matrix.rename(columns=model_name_conversion)
        err_matrix = err_matrix.rename(columns=model_name_conversion)

    cols = list(mean_matrix.columns)

    # --- Layout ---
    nrows, ncols = len(rows), len(cols)
    cell_w, cell_h = 1.0, 0.75
    gap = 0.02

    fig_w = ncols * cell_w + 2.5
    fig_h = nrows * cell_h + 1.8

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_aspect('equal')
    ax.axis('off')

    def cell_xy(r, c):
        x = c * (cell_w + gap)
        y = -(r * (cell_h + gap))
        return x, y

    # --- Draw cells ---
    for r, row in enumerate(rows):
        for c, col in enumerate(cols):
            val = mean_matrix.iloc[r, c]
            err = err_matrix.iloc[r, c]

            if row_colormaps is not None:
                rc, rn = row_colormaps[r]
                color = rc(rn(val))
            else:
                color = get_color(norm(val))
            x, y = cell_xy(r, c)

            rect = patches.FancyBboxPatch(
                (x + gap/2, y + gap/2),
                cell_w - gap, cell_h - gap,
                boxstyle="square,pad=0",
                linewidth=0,
                facecolor=color,
                transform=ax.transData,
                clip_on=False,
            )
            ax.add_patch(rect)

            cx = x + cell_w / 2
            cy = y + cell_h / 2

            luminance = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
            txt_color = 'white' if luminance < 0.55 else '#1a1a1a'

            ax.text(cx, cy + 0.07, f"{val:.2f}",
                    ha='center', va='center',
                    fontsize=12, fontweight='bold',
                    color=txt_color)

            err_text = (
                f"±{err:.2f}"
                if (np.isnan(err) or err >= 0.01)
                else "<0.01"
            )

            ax.text(cx, cy - 0.13, err_text,
                    ha='center', va='center',
                    fontsize=9, color=txt_color, alpha=0.85)

    # --- Row labels ---
    for r, row in enumerate(rows):
        x, y = cell_xy(r, 0)
        ax.text(x - 0.15, y + cell_h / 2, row,
                ha='right', va='center', fontsize=12)

    # --- Column labels ---
    for c, col in enumerate(cols):
        x, y = cell_xy(nrows - 1, c)
        ax.text(x + cell_w / 2, y - 0.15, col,
                ha='center', va='top', fontsize=12)

    # --- Limits ---
    x_max = cell_xy(0, ncols - 1)[0] + cell_w
    y_min = cell_xy(nrows - 1, 0)[1]
    y_max = cell_xy(0, 0)[1] + cell_h

    ax.set_xlim(-0.9, x_max + 0.1)
    ax.set_ylim(y_min - 0.7, y_max + 0.6)

    # ax.set_title(title)

    plt.tight_layout(pad=0.1)

    # --- Save ---
    if save_path:
        plt.savefig(f"{save_path}.png", dpi=500, bbox_inches='tight')
        plt.savefig(f"{save_path}.svg", dpi=500, bbox_inches='tight')
        plt.savefig(f"{save_path}.eps", dpi=500, bbox_inches='tight')

    return fig, ax


# ---------------------------------------------------------------------------
# Bar plots
# ---------------------------------------------------------------------------

def plot_barplots(df, dataset_map, model_map, collection_name):
    datasets = list(dataset_map.keys())
    models = list(model_map.keys())
    n_ds = len(datasets)
    n_m = len(models)

    fig, axes = plt.subplots(n_ds, 1, figsize=(max(8, n_m * 0.85), n_ds * 2.33), sharex=True)
    x = np.arange(n_m)
    bar_width = 0.35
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
                sys.exit(f"ERROR: missing combination model={m!r}, dataset={ds!r} in CSV")
            r = r.iloc[0]
            full_vals = np.array([r["full_seed_1"], r["full_seed_2"], r["full_seed_3"]])
            qlora_vals = np.array([r["qlora_seed_1"], r["qlora_seed_2"], r["qlora_seed_3"]])

            full_means.append(np.mean(full_vals))
            full_sds.append(np.std(full_vals, ddof=1))
            qlora_means.append(np.mean(qlora_vals))
            qlora_sds.append(np.std(qlora_vals, ddof=1))

            geo_mean, _, lo, hi = compute_paired_stats(full_vals, qlora_vals)
            geo_means.append(geo_mean); lower_cis.append(lo); upper_cis.append(hi)

        full_means = np.array(full_means); full_sds = np.array(full_sds)
        qlora_means = np.array(qlora_means); qlora_sds = np.array(qlora_sds)
        geo_means = np.array(geo_means); lower_cis = np.array(lower_cis); upper_cis = np.array(upper_cis)

        b1 = ax.bar(x - bar_width / 2 - half_gap, full_means, bar_width,
                    yerr=full_sds, color=FULL_COLOR, capsize=3, label="Full",
                    error_kw={"elinewidth": 1, "ecolor": "black", "alpha": 0.6})
        b2 = ax.bar(x + bar_width / 2 + half_gap, qlora_means, bar_width,
                    yerr=qlora_sds, color=QLORA_COLOR, capsize=3, label="QLoRA",
                    error_kw={"elinewidth": 1, "ecolor": "black", "alpha": 0.6})
        ax.axhline(y=1.0, color=PARITY_LINE_COLOR, linestyle="--", linewidth=1.2, zorder=2)

        y_err_lo = geo_means - lower_cis
        y_err_hi = upper_cis - geo_means
        eb = ax.errorbar(x, geo_means, yerr=[y_err_lo, y_err_hi], fmt="o",
                         color=FULL_COLOR, markersize=4, elinewidth=1.2,
                         capsize=3, zorder=5, label="QLoRA/Full ratio (95% CI)")

        y_max = max(1.1, float(np.nanmax(upper_cis)) + 0.05)
        ax.set_ylim(0, y_max)
        ylabel = "Accuracy" if ds in ACCURACY_DATASETS else "SpearmanR"
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(dataset_map[ds], fontsize=9, fontweight="bold", pad=3)

        if legend_handles is None:
            legend_handles = [b1, b2, eb]

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([model_map[m] for m in models], rotation=45, ha="right", fontsize=8)

    fig.legend(handles=legend_handles,
               labels=["Full", "QLoRA", "QLoRA/Full ratio (95% CI)"],
               loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    out_path = fig_path("ft_perf", "barplots.png", collection_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved barplots → {out_path}")


# ---------------------------------------------------------------------------
# Model-size scatter plots
# ---------------------------------------------------------------------------

_SCATTER_X_TICKS_M = [10, 100, 1_000, 3_000]


def _build_family_series(models, family_map, model_size_map):
    families: dict[str, list[str]] = {}
    for m in models:
        fam = family_map.get(m)
        if fam is None:
            continue
        families.setdefault(fam, []).append(m)
    for fam in families:
        families[fam].sort(key=lambda m: model_size_map[m])
    return families


def _compute_x_positions(models, model_size_map, jitter_factor=1.06):
    from collections import defaultdict
    size_to_models: dict = defaultdict(list)
    for m in models:
        if m in model_size_map:
            size_to_models[model_size_map[m]].append(m)
    positions: dict[str, float] = {}
    for size, group in size_to_models.items():
        n = len(group)
        for i, m in enumerate(group):
            offset = i - (n - 1) / 2.0
            positions[m] = size * (jitter_factor ** offset)
    return positions


def _data_ylim(geo_means, lower_cis, upper_cis, pad=0.04):
    gm = np.array(geo_means); lo = np.array(lower_cis); hi = np.array(upper_cis)
    med_lo = float(np.median(gm - lo)); med_hi = float(np.median(hi - gm))
    y_lo = float(np.min(gm)) - med_lo - pad
    y_hi = max(float(np.max(gm)), 1.0) + med_hi + pad
    for i in range(len(gm)):
        lower_visible = lo[i] >= y_lo
        upper_visible = hi[i] <= y_hi
        if not lower_visible and not upper_visible:
            lo_hw = float(gm[i] - lo[i]); hi_hw = float(hi[i] - gm[i])
            if lo_hw <= hi_hw:
                y_lo = min(y_lo, float(lo[i]) - pad)
            else:
                y_hi = max(y_hi, float(hi[i]) + pad)
    return y_lo, y_hi


def _scatter_on_ax(ax, models, family_map, family_colors, x_positions,
                   model_size_map, geo_means, lower_cis, upper_cis,
                   drawn_families):
    """Draw connected family lines (dashed) and scatter points with CI bars on *ax*."""
    gm = {m: geo_means[i] for i, m in enumerate(models)}
    lo = {m: lower_cis[i] for i, m in enumerate(models)}
    hi = {m: upper_cis[i] for i, m in enumerate(models)}

    families = _build_family_series(models, family_map, model_size_map)
    new_handles = []

    for fam, members in families.items():
        color = family_colors.get(fam, "#555555")
        xs = [x_positions[m] for m in members if m in x_positions]
        ys = [gm[m] for m in members if m in x_positions]
        y_lo = [gm[m] - lo[m] for m in members if m in x_positions]
        y_hi = [hi[m] - gm[m] for m in members if m in x_positions]

        if len(xs) > 1:
            ax.plot(xs, ys, color=color, linewidth=1.2, linestyle="--", zorder=2)

        ax.errorbar(xs, ys, yerr=[y_lo, y_hi], fmt="o", color=color,
                    markersize=5, elinewidth=1.0, capsize=3, zorder=3)

        if fam not in drawn_families:
            proxy = mlines.Line2D(
                [], [], marker="o", color=color,
                linewidth=1.2 if len(xs) > 1 else 0,
                linestyle="--" if len(xs) > 1 else "-",
                markersize=5,
            )
            new_handles.append((proxy, fam))
            drawn_families.add(fam)

    return new_handles


def _apply_scatter_x_axis(ax, fontsize=8):
    ax.set_xscale("log")
    ax.set_xticks(_SCATTER_X_TICKS_M)
    ax.set_xticklabels(
        [_fmt_params(s) for s in _SCATTER_X_TICKS_M],
        rotation=45, ha="right", fontsize=fontsize,
    )
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())


def plot_size_scatter_all(df, dataset_map, model_map, model_size_map,
                          family_map, family_colors, collection_name: str) -> dict:
    datasets = list(dataset_map.keys())
    models = list(model_map.keys())

    geo_means, lower_cis, upper_cis = [], [], []
    for m in models:
        gm, lo, hi = compute_all_dataset_stats(df, datasets, m)
        geo_means.append(gm); lower_cis.append(lo); upper_cis.append(hi)

    x_positions = _compute_x_positions(models, model_size_map)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    drawn_families: set[str] = set()
    handles_labels = _scatter_on_ax(
        ax, models, family_map, family_colors, x_positions, model_size_map,
        geo_means, lower_cis, upper_cis, drawn_families,
    )

    # Compute regression stats (not drawn on figure)
    x_sizes = [model_size_map[m] for m in models if m in model_size_map]
    gm_reg = [geo_means[i] for i, m in enumerate(models) if m in model_size_map]
    slope, intercept, r2 = _compute_regression_log_x(x_sizes, gm_reg)

    ax.set_ylim(*_data_ylim(geo_means, lower_cis, upper_cis))
    ax.axhline(y=1.0, color=PARITY_LINE_COLOR, linestyle="--", linewidth=1.0, zorder=1)
    _apply_scatter_x_axis(ax, fontsize=8)
    ax.set_xlabel("Model parameters", fontsize=10)
    ax.set_ylabel("QLoRA / Full ratio (geo. mean, 95% CI)", fontsize=9)
    ax.set_title("QLoRA vs Full fine-tuning across all datasets", fontsize=10)

    legend_handles = [h for h, _ in handles_labels]
    legend_labels = [l for _, l in handles_labels]
    ax.legend(legend_handles, legend_labels, fontsize=8, frameon=False, loc="best", ncol=1)

    fig.tight_layout()
    out_path = fig_path("ft_perf", "model_size_performance_all_datasets.png", collection_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved size scatter (all datasets) → {out_path}")
    return {
        "overall": {
            "slope": slope,
            "intercept": intercept,
            "r_squared": r2,
            "equation": f"y = {slope:.4f} * log10(params_M) + {intercept:.4f}",
        },
        "per_family": _compute_family_regressions(models, family_map, model_size_map, geo_means),
    }


def plot_size_scatter_per_dataset(df, dataset_map, model_map, model_size_map,
                                  family_map, family_colors, collection_name) -> dict:
    datasets = list(dataset_map.keys())
    models = list(model_map.keys())
    n_ds = len(datasets)
    n_cols = 3
    n_rows = (n_ds + n_cols - 1) // n_cols

    x_positions = _compute_x_positions(models, model_size_map)
    x_sizes = [model_size_map[m] for m in models if m in model_size_map]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4.5, n_rows * 4.0), sharey=False)
    axes_flat = axes.flatten()

    all_handles: list = []
    all_labels: list = []
    drawn_families_global: set[str] = set()
    per_dataset_stats: dict = {}

    for idx, ds in enumerate(datasets):
        ax = axes_flat[idx]
        geo_means, lower_cis, upper_cis = [], [], []
        for m in models:
            row = df[(df["dataset_name"] == ds) & (df["model_name"] == m)]
            if row.empty:
                sys.exit(f"ERROR: missing combination model={m!r}, dataset={ds!r} in CSV")
            row = row.iloc[0]
            full_vals = np.array([row["full_seed_1"], row["full_seed_2"], row["full_seed_3"]])
            qlora_vals = np.array([row["qlora_seed_1"], row["qlora_seed_2"], row["qlora_seed_3"]])
            gm, _, lo, hi = compute_paired_stats(full_vals, qlora_vals)
            geo_means.append(gm); lower_cis.append(lo); upper_cis.append(hi)

        drawn_families_subplot: set[str] = set()
        new_hl = _scatter_on_ax(
            ax, models, family_map, family_colors, x_positions, model_size_map,
            geo_means, lower_cis, upper_cis, drawn_families_subplot,
        )
        for h, l in new_hl:
            if l not in drawn_families_global:
                all_handles.append(h); all_labels.append(l)
                drawn_families_global.add(l)

        # Compute regression stats for this dataset (not drawn on figure)
        gm_reg = [geo_means[i] for i, m in enumerate(models) if m in model_size_map]
        slope, intercept, r2 = _compute_regression_log_x(x_sizes, gm_reg)
        per_dataset_stats[ds] = {
            "overall": {
                "slope": slope,
                "intercept": intercept,
                "r_squared": r2,
                "equation": f"y = {slope:.4f} * log10(params_M) + {intercept:.4f}",
            },
            "per_family": _compute_family_regressions(models, family_map, model_size_map, geo_means),
        }

        ax.set_ylim(*_data_ylim(geo_means, lower_cis, upper_cis))
        ax.axhline(y=1.0, color=PARITY_LINE_COLOR, linestyle="--", linewidth=1.0, zorder=1)
        _apply_scatter_x_axis(ax, fontsize=7)
        ax.set_title(dataset_map[ds], fontsize=9, fontweight="bold")
        ax.set_xlabel("Model parameters", fontsize=8)
        ax.set_ylabel("QLoRA / Full ratio", fontsize=8)

    for idx in range(n_ds, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.legend(all_handles, all_labels, loc="upper center", ncol=len(all_labels),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout()
    out_path = fig_path("ft_perf", "model_size_performance_per_dataset.png", collection_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved size scatter (per dataset) → {out_path}")
    return per_dataset_stats


def _fmt_params(m_params: int) -> str:
    if m_params >= 1000:
        val = m_params / 1000
        return f"{val:g}B"
    return f"{m_params:g}M"


def _compute_regression_log_x(
    sizes_m: list[float], y_vals: list[float]
) -> tuple[float, float, float]:
    """Fit y = slope * log10(size_M) + intercept. Returns (slope, intercept, r²)."""
    log_x = np.log10(np.array(sizes_m, dtype=float))
    y = np.array(y_vals, dtype=float)
    slope, intercept, r, _, _ = stats.linregress(log_x, y)
    return float(slope), float(intercept), float(r ** 2)


def _compute_family_regressions(
    models: list[str],
    family_map: dict[str, str],
    model_size_map: dict[str, int],
    geo_means: list[float],
) -> dict[str, dict]:
    """Per-family log-x regression stats, only for families with ≥2 models in model_size_map."""
    from collections import defaultdict
    family_data: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for m, gm in zip(models, geo_means):
        fam = family_map.get(m)
        if fam is None or m not in model_size_map:
            continue
        family_data[fam].append((float(model_size_map[m]), gm))

    result: dict = {}
    for fam in sorted(family_data):
        pairs = sorted(family_data[fam], key=lambda p: p[0])
        if len(pairs) < 2:
            continue
        sizes = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        slope, intercept, r2 = _compute_regression_log_x(sizes, ys)
        result[fam] = {
            "slope": slope,
            "intercept": intercept,
            "r_squared": r2,
            "equation": f"y = {slope:.4f} * log10(params_M) + {intercept:.4f}",
        }
    return result


# ---------------------------------------------------------------------------
# Top-level driver (used by `src/perf_analysis.py`)
# ---------------------------------------------------------------------------

def run_perf_analysis(
    collection_name: str,
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    only: str | None = None,
    rebuild_csv: bool = True,
) -> None:
    """End-to-end finetuning-performance analysis for a collection.

    Builds (or refreshes) the per-collection `finetuning-perfs.csv`, then
    renders the heatmap, barplots, and size scatters under
    `<collection>/figures/ft_perf/`.
    """
    models = list(models or PERF_MODELS)
    datasets = list(datasets or PERF_DATASETS)

    if rebuild_csv:
        build_perf_csv(collection_name, models=models, datasets=datasets)

    csv_path = stage_dir("finetuning", collection_name) / "finetuning-perfs.csv"
    df = pd.read_csv(csv_path)
    required_cols = {
        "model_name", "dataset_name",
        "full_seed_1", "full_seed_2", "full_seed_3",
        "qlora_seed_1", "qlora_seed_2", "qlora_seed_3",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        sys.exit(f"ERROR: CSV is missing columns: {missing_cols}")

    _validate_csv_against_models(df, models, datasets)

    dataset_map = {d: DATASET_MAP[d] for d in datasets}
    model_map = {m: MODEL_MAP[m] for m in models}

    figures_dir("ft_perf", collection_name).mkdir(parents=True, exist_ok=True)

    run_heatmap = only in (None, "heatmap")
    run_barplot = only in (None, "barplot")
    run_scatter_all = only in (None, "scatter_all")
    run_scatter_per_dataset = only in (None, "scatter_per_dataset")

    if run_heatmap:
        plot_heatmap(df, dataset_map, model_map, collection_name)
    if run_barplot:
        plot_barplots(df, dataset_map, model_map, collection_name)

    regression_stats: dict = {}
    if run_scatter_all:
        regression_stats["all_datasets"] = plot_size_scatter_all(
            df, dataset_map, model_map, MODEL_SIZE_MAP, FAMILY_MAP, FAMILY_COLORS, collection_name
        )
    if run_scatter_per_dataset:
        regression_stats["per_dataset"] = plot_size_scatter_per_dataset(
            df, dataset_map, model_map, MODEL_SIZE_MAP, FAMILY_MAP, FAMILY_COLORS, collection_name
        )
    if regression_stats:
        stats_path = figures_dir("ft_perf", collection_name) / "model_size_regression_stats.json"
        stats_path.write_text(json.dumps(regression_stats, indent=2))
        print(f"Saved regression stats → {stats_path}")
