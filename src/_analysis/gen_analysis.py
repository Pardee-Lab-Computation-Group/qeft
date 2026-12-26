"""
Unconditional generation analysis figures.

Produces the figures placed under
`<collection>/figures/uncon_characteristics/`:

  - `uncon_characteristics_radar.png`              (extended radar, no whiskers)
  - `uncon_characteristics_radar_with_whiskers.png` (same + per-vertex seed
     min-max whiskers)
  - `uncon_characteristics_length_and_ss.png`      (10-row x 3-bin grid:
     6 structural metrics + 4 SS/disorder rows)

Metric uncertainty is carried by the radar's per-vertex whiskers, which span
the per-seed minimum and maximum; the SS and disorder rows are part of the
length-and-ss grid.

Subroutines
-----------
`load_summary_results`  concatenate the per (model, seed, length bin) summary
                        CSVs in one `unconditional` output directory.
`_per_seed_means`       (n_seeds, n_metrics) array of bin-aggregated means for
                        one model and condition.
`_draw_radar_panel`     one model's polar panel, with or without whiskers.
`plot_radar`            both radar variants, with and without whiskers.
`plot_length_and_ss`    the metric x length-bin grid, y shared along each row.
`generate_gen_figures`  entry point: creates the figure directory and writes
                        every figure above.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _constants.paths import figures_dir, fig_path
from _constants.run_defaults import (
    FULL_COLOR,
    GEN_MODEL_DISPLAY_NAMES as MODEL_DISPLAY_NAMES,
    QLORA_COLOR,
)


plt.rcParams["figure.dpi"] = 140
#: Savefig rcParams must NOT be written globally here. `figure_publication`
#: imports this module, so a module-level `savefig.bbox = "tight"` applies to
#: every publication figure saved in the same process and overrides
#: `_save_dual`'s exact-size export. Each savefig below asks for tight
#: cropping itself.


# Metrics for the radar plots (all on [0, 1] scale — Boltz2 pLDDT is native 0-1)
RADAR_METRICS_EXTENDED = [
    ("foldseek_passed", "Foldseek\nPass Rate"),
    ("avg_lddt", "Foldseek\nLDDT"),
    ("avg_alntmscore", "Foldseek\nAlign Score"),
    ("avg_prob", "Foldseek Homology\nProbability"),
    ("boltz_avg_plddt", "Boltz2\npLDDT"),
    ("boltz_avg_ptm", "Boltz2\npTM"),
    ("avg_disorder", "Disorder\nProbability"),
    ("avg_helix", "Helix\nContent"),
    ("avg_sheet", "Sheet\nContent"),
    ("avg_coil", "Coil\nContent"),
]

# Structural metrics for the length-bin figure
STRUCTURAL_METRICS = [
    ("foldseek_passed", "Foldseek Pass Rate"),
    ("avg_lddt", "Foldseek LDDT"),
    ("avg_alntmscore", "Foldseek Align Score"),
    ("avg_prob", "Foldseek Homology Prob"),
    ("boltz_avg_plddt", "Boltz2 pLDDT"),
    ("boltz_avg_ptm", "Boltz2 pTM"),
]

SS_DISORDER_METRICS = [
    ("avg_helix", "Helix Fraction"),
    ("avg_sheet", "Sheet Fraction"),
    ("avg_coil", "Coil Fraction"),
    ("avg_disorder", "Disorder Probability"),
]


# ---------------------------------------------------------------------------
# CSV loaders
# ---------------------------------------------------------------------------

def load_summary_results(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
) -> pd.DataFrame:
    """Load and concatenate summary CSV files for all models, seeds, and bins."""
    frames: list[pd.DataFrame] = []
    for model_name in model_names:
        for seed in seeds:
            pattern = f"{model_name}_results_seed-{seed}_bin-*.csv"
            for csv_path in sorted(output_dir.glob(pattern)):
                df = pd.read_csv(csv_path)
                df["seed"] = seed
                frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No summary CSVs found in {output_dir} for models={model_names}, seeds={seeds}"
        )
    return pd.concat(frames, ignore_index=True)


def _per_seed_means(df: pd.DataFrame, model_name: str, condition: str,
                    cols: list[str], seeds: list[int]) -> np.ndarray:
    """Return (n_seeds, n_metrics) array of bin-aggregated means per seed."""
    cond_df = df[(df["model"] == model_name) & (df["type"] == condition)]
    seed_values = []
    for seed in seeds:
        seed_df = cond_df[cond_df["seed"] == seed]
        seed_values.append([seed_df[col].mean() for col in cols])
    return np.array(seed_values, dtype=float)


# ---------------------------------------------------------------------------
# Radar (extended)
# ---------------------------------------------------------------------------

def _draw_radar_panel(ax, model_name, df, seeds, *, with_whiskers: bool) -> None:
    """Draw one model's radar panel onto an existing polar axis."""
    metrics = RADAR_METRICS_EXTENDED
    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    cols = [c for c, _ in metrics]

    for condition, color, ls, marker in [
        ("full", FULL_COLOR, "-", "o"),
        ("quantized", QLORA_COLOR, "--", "^"),
    ]:
        seed_vals = _per_seed_means(df, model_name, condition, cols, seeds)  # (S, M)
        mean_vals = np.nanmean(seed_vals, axis=0)
        min_vals = np.nanmin(seed_vals, axis=0)
        max_vals = np.nanmax(seed_vals, axis=0)

        mean_closed = np.append(mean_vals, mean_vals[0])
        ax.plot(angles_closed, mean_closed, color=color, linewidth=2,
                linestyle=ls, label=("Full" if condition == "full" else "Quantized"),
                marker=marker, markersize=4, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.2, zorder=3)

        if with_whiskers:
            # Per-vertex radial whiskers from seed min to seed max.
            for ang, lo, hi in zip(angles, min_vals, max_vals):
                if not np.isfinite(lo) or not np.isfinite(hi):
                    continue
                ax.plot([ang, ang], [lo, hi], color=color, linewidth=1.4,
                        alpha=0.85, zorder=2)
                # Small caps so the whisker reads as a range, not a tangent line
                cap = 0.012  # angular half-width
                for end in (lo, hi):
                    ax.plot([ang - cap, ang + cap], [end, end],
                            color=color, linewidth=1.0, alpha=0.85, zorder=2)

    ax.set_xticks(angles)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=7.5)
    ax.tick_params(axis="x", pad=18)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=6.5, color="#555555")
    ax.set_title(MODEL_DISPLAY_NAMES.get(model_name, model_name), fontsize=11, pad=22)
    ax.grid(alpha=0.4)


def _plot_radar(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    out_path: Path,
    *,
    with_whiskers: bool,
) -> None:
    """Render the extended radar in a 2x3 grid; last cell holds the shared legend."""
    df = load_summary_results(output_dir, model_names, seeds)
    n_models = len(model_names)
    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(15, 10),
                             subplot_kw=dict(polar=True))
    axes = np.atleast_2d(axes)

    for idx, model_name in enumerate(model_names):
        r, c = divmod(idx, cols)
        _draw_radar_panel(axes[r, c], model_name, df, seeds,
                          with_whiskers=with_whiskers)

    # Hide unused panels except the last one — repurpose it for the legend.
    legend_axis = None
    for idx in range(n_models, rows * cols):
        r, c = divmod(idx, cols)
        ax_extra = axes[r, c]
        ax_extra.set_visible(False)
        if idx == rows * cols - 1:
            legend_axis = ax_extra

    handles = [
        plt.Line2D([], [], color=FULL_COLOR, linestyle="-", marker="o",
                   markersize=6, markerfacecolor="white",
                   markeredgecolor=FULL_COLOR, markeredgewidth=1.5,
                   label="Full"),
        plt.Line2D([], [], color=QLORA_COLOR, linestyle="--", marker="^",
                   markersize=6, markerfacecolor="white",
                   markeredgecolor=QLORA_COLOR, markeredgewidth=1.5,
                   label="Quantized"),
    ]
    if with_whiskers:
        handles.append(plt.Line2D([], [], color="#555555", linestyle="-",
                                  linewidth=1.4, label="Seed min–max (whiskers)"))

    if legend_axis is not None:
        legend_axis.set_visible(True)
        legend_axis.axis("off")
        legend_axis.legend(handles=handles, loc="center", fontsize=11,
                           frameon=False, handlelength=3)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.02))

    title = "Structural Quality + Secondary Structure & Disorder: Full vs. Quantized"
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved radar plot -> {out_path}")


def plot_radar(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
) -> None:
    """Generate both radar variants — without whiskers and with whiskers."""
    _plot_radar(
        output_dir, model_names, seeds,
        out_path=fig_path("uncon_characteristics", "radar.png", collection_name),
        with_whiskers=False,
    )
    _plot_radar(
        output_dir, model_names, seeds,
        out_path=fig_path("uncon_characteristics", "radar_with_whiskers.png", collection_name),
        with_whiskers=True,
    )


# ---------------------------------------------------------------------------
# Length-bin + SS/disorder merged figure
# ---------------------------------------------------------------------------

def _length_sort_key(label) -> int:
    try:
        return int(str(label).split("-")[0])
    except (ValueError, AttributeError):
        return 0


def plot_length_and_ss(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
) -> None:
    """10-row × 3-bin grid: structural metrics + SS/disorder, row-shared y, fits A4."""
    df = load_summary_results(output_dir, model_names, seeds)
    bins = sorted(df["length_bin"].dropna().unique().tolist(), key=_length_sort_key)
    metrics = STRUCTURAL_METRICS + SS_DISORDER_METRICS

    n_metrics = len(metrics)
    n_bins = len(bins)
    n_models = len(model_names)

    fig, axes = plt.subplots(
        n_metrics, n_bins,
        figsize=(7.5, 9.6),  # A4 portrait
        sharex=True, sharey="row",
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
                means = []
                for model_name in model_names:
                    cond_df = bin_df[
                        (bin_df["model"] == model_name) & (bin_df["type"] == condition)
                    ]
                    means.append(cond_df[metric_col].mean())
                ax.bar(x + offset, means, width, color=color, alpha=0.85,
                       edgecolor="#222222", linewidth=0.3)

            if col_idx == 0:
                ax.set_ylabel(metric_label, fontsize=7)
            if row_idx == 0:
                ax.set_title(f"{bin_label} aa", fontsize=8.5)
            if row_idx == n_metrics - 1:
                ax.set_xticks(x)
                ax.set_xticklabels(
                    [MODEL_DISPLAY_NAMES.get(m, m) for m in model_names],
                    rotation=45, ha="right", fontsize=6.5,
                )
            else:
                ax.set_xticks(x)
                ax.set_xticklabels([])
            ax.tick_params(axis="y", labelsize=6)
            ax.grid(axis="y", alpha=0.3, linewidth=0.4)

    handles = [
        plt.Line2D([], [], color=FULL_COLOR, linewidth=6, label="Full"),
        plt.Line2D([], [], color=QLORA_COLOR, linewidth=6, label="Quantized"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_path = fig_path("uncon_characteristics", "length_and_ss.png", collection_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved length-and-ss figure -> {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_gen_figures(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
) -> None:
    """Generate all unconditional generation analysis figures."""
    fig_dir = figures_dir("uncon_characteristics", collection_name)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating unconditional generation figures...")
    plot_radar(output_dir, model_names, seeds, collection_name)
    plot_length_and_ss(output_dir, model_names, seeds, collection_name)
    print("All generation figures saved.")
