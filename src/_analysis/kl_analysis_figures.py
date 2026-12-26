"""
KL divergence analysis figures.

All figures land under `<collection>/figures/uncon_kl_div/` and are prefixed
with `uncon_kl_div_`, followed by a stable descriptor of the figure.

Outputs:
  uncon_kl_div_kl_vs_entropy.png             — main: KL vs entropy bin
  uncon_kl_div_kl_vs_position.png            — main: KL vs normalised position
  uncon_kl_div_kl_ecdf.png                   — SI: per-token KL ECDF (log x)
  uncon_kl_div_kl_vs_entropy_hexbin.png      — SI: per-panel autoscaled hexbin
  uncon_kl_div_kl_vs_entropy_hexbin_shared.png — SI: shared axes + colorbar
  uncon_kl_div_kl_by_length_bin.png          — SI: bars by length bin
  uncon_kl_div_kl_vs_position_by_length.png  — SI: model × length grid

KL and entropy are reported in **nats** (natural log throughout).
"""

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _constants.paths import fig_path, figures_dir
from _constants.run_defaults import (
    GEN_MODEL_DISPLAY_NAMES as MODEL_DISPLAY_NAMES,
    MODEL_COLORS,
)


#: Interactive convenience only. Savefig rcParams must NOT be set globally
#: here: `figure_publication` imports this module, so a module-level write of
#: `savefig.bbox = "tight"` applies to every publication figure saved in the
#: same process and overrides `_save_dual`'s exact-size export, widening each
#: one by the tight pad. Each savefig in THIS module passes
#: `bbox_inches="tight"` explicitly instead.
plt.rcParams["figure.dpi"] = 140


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_kl_data(
    output_dir: Path,
    model_name: str,
    seeds: list[int],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for seed in seeds:
        pattern = f"{model_name}_kl_seed-{seed}_bin-*.csv"
        for csv_path in sorted(output_dir.glob(pattern)):
            df = pd.read_csv(csv_path)
            df["seed"] = seed
            df["model"] = model_name
            frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No KL CSVs found in {output_dir} for model={model_name}, seeds={seeds}"
        )
    return pd.concat(frames, ignore_index=True)


#: Columns that together identify one held-out sequence. A KL row is one TOKEN,
#: and tokens within a sequence are strongly dependent, so a sequence -- not a
#: token -- is the independent unit here. The same `seq_idx` is reused across
#: length bins, hence both columns.
#:
#: `seed` is deliberately NOT a cluster column. `kl_analysis.prepare_kl_dataset`
#: builds the held-out set ONCE, outside the seed loop, and the evaluation is a
#: deterministic teacher-forced forward pass, so the per-seed CSVs are byte
#: identical: the three "seeds" are the same sequence measured three times, not
#: three independent draws. Adding `seed` would make the bootstrap resample
#: 900 clusters per model where only 300 are distinct, narrowing every interval
#: by about sqrt(3). Clustering on the sequence alone is the correct unit
#: whether or not the repeats happen to be identical: repeated measurements of
#: one sequence belong to that sequence's cluster.
CLUSTER_COLUMNS = ("length_bin", "seq_idx")


def cluster_ids(frame: pd.DataFrame) -> np.ndarray | None:
    """
    Integer sequence id per row, for the cluster bootstrap.

    Returns None when the frame does not carry all of `CLUSTER_COLUMNS`, which
    is the signal for `_bootstrap_ci` to fall back to token-level resampling.
    No caller should rely on that fallback for a published figure.
    """
    if not all(c in frame.columns for c in CLUSTER_COLUMNS):
        return None
    keys = list(zip(*(frame[c].to_numpy() for c in CLUSTER_COLUMNS)))
    return pd.factorize(pd.Index(keys))[0]


def _bootstrap_ci(values: np.ndarray, clusters: np.ndarray | None = None,
                  n_boot: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """
    Percentile bootstrap CI for a mean KL, resampling SEQUENCES when it can.

    The resampling unit is the SEQUENCE, not the token row. Tokens within a
    sequence share a context, a length bin and a sampling seed, so treating each
    residue as an independent draw understates the variance badly and yields
    intervals that are far too narrow.

    With `clusters` given, the resampling unit is the cluster: clusters are
    drawn with replacement, every token of a drawn cluster is taken, and the
    statistic is the pooled mean (sum of sampled cluster sums over sum of
    sampled cluster sizes). That is the standard cluster bootstrap, and because
    clusters differ in length it is NOT the same as averaging per-cluster means.

    Without `clusters` the fallback resamples token rows, so a caller whose
    data lacks the identifying columns still produces an interval -- but a
    token-level interval is too narrow and must not reach a figure.
    """
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    if n < 2:
        m = float(np.mean(values)) if n else float("nan")
        return m, m

    rng = np.random.default_rng(42)
    alpha = (1 - ci) / 2

    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = values[idx].mean(axis=1)
    else:
        clusters = np.asarray(clusters)
        codes, _ = pd.factorize(clusters)
        n_clusters = int(codes.max()) + 1 if codes.size else 0
        if n_clusters < 2:
            m = float(values.mean())
            return m, m
        sums = np.bincount(codes, weights=values, minlength=n_clusters)
        sizes = np.bincount(codes, minlength=n_clusters).astype(float)
        draw = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        boot_means = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)

    return (
        float(np.percentile(boot_means, 100 * alpha)),
        float(np.percentile(boot_means, 100 * (1 - alpha))),
    )


def _color_for(model_name: str) -> str:
    return MODEL_COLORS.get(model_name, "#333333")


# ---------------------------------------------------------------------------
# KL vs entropy bin (main)
# ---------------------------------------------------------------------------

def plot_kl_vs_entropy(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
    n_entropy_bins: int = 12,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            print(f"  Skipping {model_name} (no KL data found)")
            continue

        color = _color_for(model_name)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        df["entropy_bin"] = pd.cut(df["entropy"], bins=n_entropy_bins)
        df["entropy_bin_mid"] = df["entropy_bin"].apply(
            lambda x: x.mid if pd.notna(x) else np.nan
        )
        grouped = df.groupby("entropy_bin_mid", observed=True)

        bin_centers, mean_kls, ci_lows, ci_highs = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bin_centers.append(float(bin_mid))
            kl_vals = group["kl_divergence"].values
            mean_kls.append(float(np.mean(kl_vals)))
            lo, hi = _bootstrap_ci(kl_vals, clusters=cluster_ids(group))
            ci_lows.append(lo)
            ci_highs.append(hi)

        bin_centers = np.array(bin_centers)
        mean_kls = np.array(mean_kls)
        ci_lows = np.array(ci_lows)
        ci_highs = np.array(ci_highs)
        order = np.argsort(bin_centers)
        ax.plot(bin_centers[order], mean_kls[order], color=color, linewidth=2, label=display_name)
        ax.fill_between(bin_centers[order], ci_lows[order], ci_highs[order],
                        color=color, alpha=0.15)

    ax.set_xlabel("Reference Entropy (full model, nats)", fontsize=11)
    ax.set_ylabel("Mean KL Divergence (nats)", fontsize=11)
    ax.set_title("KL Divergence vs. Reference Entropy", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    out_path = fig_path("uncon_kl_div", "kl_vs_entropy.png", collection_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KL vs entropy -> {out_path}")


# ---------------------------------------------------------------------------
# KL vs normalised position (main)
# ---------------------------------------------------------------------------

def plot_kl_vs_position(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
    n_position_bins: int = 30,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            print(f"  Skipping {model_name} (no KL data found)")
            continue

        color = _color_for(model_name)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        pos_bins = np.linspace(0, 1, n_position_bins + 1)
        df["pos_bin"] = pd.cut(df["normalized_position"], bins=pos_bins, include_lowest=True)
        df["pos_bin_mid"] = df["pos_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)
        grouped = df.groupby("pos_bin_mid", observed=True)

        bin_centers, mean_kls, ci_lows, ci_highs = [], [], [], []
        for bin_mid, group in grouped:
            if len(group) < 10:
                continue
            bin_centers.append(float(bin_mid))
            kl_vals = group["kl_divergence"].values
            mean_kls.append(float(np.mean(kl_vals)))
            lo, hi = _bootstrap_ci(kl_vals, clusters=cluster_ids(group))
            ci_lows.append(lo)
            ci_highs.append(hi)

        bin_centers = np.array(bin_centers)
        mean_kls = np.array(mean_kls)
        ci_lows = np.array(ci_lows)
        ci_highs = np.array(ci_highs)
        order = np.argsort(bin_centers)
        ax.plot(bin_centers[order], mean_kls[order], color=color, linewidth=2, label=display_name)
        ax.fill_between(bin_centers[order], ci_lows[order], ci_highs[order],
                        color=color, alpha=0.15)

    ax.set_xlabel("Normalized Sequence Position", fontsize=11)
    ax.set_ylabel("Mean KL Divergence (nats)", fontsize=11)
    ax.set_title("KL Divergence vs. Sequence Position", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)

    out_path = fig_path("uncon_kl_div", "kl_vs_position.png", collection_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KL vs position -> {out_path}")


# ---------------------------------------------------------------------------
# Per-token ECDF (SI)
# ---------------------------------------------------------------------------

def plot_kl_ecdf(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
) -> None:
    """Per-token KL ECDF on a log x-axis.

    For each model, this plots the cumulative fraction of all per-token KL
    values at or below each KL magnitude. A near-vertical step at small KL
    with a long tail means most tokens are barely affected by quantization
    while a small fraction is catastrophically different ("confidently
    wrong"). A shallower curve means damage is distributed across most
    tokens. Useful as an SI figure to support the tail-vs-bulk story behind
    the main KL-vs-entropy figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            print(f"  Skipping {model_name} (no KL data found)")
            continue

        color = _color_for(model_name)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        vals = np.sort(df["kl_divergence"].values)
        vals = vals[vals > 0]
        if vals.size == 0:
            continue
        y = np.arange(1, vals.size + 1) / vals.size
        ax.plot(vals, y, color=color, linewidth=2, label=display_name)

    ax.set_xscale("log")
    ax.set_xlabel("Per-token KL Divergence (nats, log scale)", fontsize=11)
    ax.set_ylabel("Cumulative Fraction of Tokens", fontsize=11)
    ax.set_title("Per-token KL ECDF by Model", fontsize=13)
    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1)
    ax.axhline(0.99, color="#888888", linestyle=":", linewidth=1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3, which="both")

    out_path = fig_path("uncon_kl_div", "kl_ecdf.png", collection_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KL ECDF -> {out_path}")


# ---------------------------------------------------------------------------
# Hexbin variants (SI)
# ---------------------------------------------------------------------------

def _hexbin_panel(ax, ent, kl, ent_max, y_floor, y_cap, gridsize, vmax_count):
    """Hexbin panel that uses LogNorm directly so a shared colorbar is well-defined.

    `vmax_count` shares the colour scale across panels when set; if None the
    panel autoscales to its own max count.
    """
    mask = (ent <= ent_max) & (kl >= y_floor) & (kl <= y_cap)
    extent = (0, ent_max, np.log10(y_floor), np.log10(y_cap))
    norm = mcolors.LogNorm(vmin=1, vmax=vmax_count) if vmax_count and vmax_count > 1 else None
    return ax.hexbin(
        ent[mask], kl[mask],
        gridsize=gridsize,
        cmap="viridis",
        mincnt=1,
        yscale="log",
        extent=extent,
        norm=norm,
    )


def _plot_hexbin(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    out_path: Path,
    *,
    shared_axes: bool,
    gridsize: int = 50,
) -> None:
    n_models = len(model_names)
    cols = min(n_models, 2) if n_models > 1 else 1
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)

    dfs: dict[str, pd.DataFrame] = {}
    for model_name in model_names:
        try:
            dfs[model_name] = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue

    if not dfs:
        plt.close(fig)
        print(f"  No KL data — skipped {out_path.name}")
        return

    y_floor = 1e-4
    y_cap = max(float(np.quantile(df["kl_divergence"].values, 0.995)) for df in dfs.values())

    if shared_axes:
        global_ent_max = max(
            float(np.quantile(df["entropy"].values, 0.995)) for df in dfs.values()
        )
    else:
        global_ent_max = None

    # Estimate a global max count across panels so the colorbar is shared.
    # histogram2d gives a close-enough proxy for hexbin densities.
    global_max_count = 0
    for model_name in model_names:
        if model_name not in dfs:
            continue
        df = dfs[model_name]
        ent = df["entropy"].values
        kl = df["kl_divergence"].values
        ent_max = global_ent_max if shared_axes else float(np.quantile(ent, 0.995))
        if ent_max <= 0:
            continue
        mask = (ent <= ent_max) & (kl >= y_floor) & (kl <= y_cap)
        if mask.sum() == 0:
            continue
        h, _, _ = np.histogram2d(
            ent[mask], np.log10(kl[mask]),
            bins=gridsize,
            range=[[0, ent_max], [np.log10(y_floor), np.log10(y_cap)]],
        )
        if h.size:
            global_max_count = max(global_max_count, int(h.max()))
    vmax_count = global_max_count if global_max_count > 1 else None

    last_hb = None
    for idx, model_name in enumerate(model_names):
        ax = axes[idx // cols, idx % cols]
        if model_name not in dfs:
            ax.set_visible(False)
            continue
        df = dfs[model_name]
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        ent = df["entropy"].values
        kl = df["kl_divergence"].values
        ent_max = global_ent_max if shared_axes else float(np.quantile(ent, 0.995))
        if ent_max <= 0:
            ax.set_visible(False)
            continue

        # In shared-axes mode, every panel uses the global vmax for colour;
        # in per-panel mode each panel autoscales (vmax_count=None below skips
        # the set_clim call inside _hexbin_panel).
        hb = _hexbin_panel(
            ax, ent, kl, ent_max, y_floor, y_cap, gridsize,
            vmax_count if shared_axes else None,
        )
        last_hb = hb

        ax.set_xlim(0, ent_max)
        ax.set_ylim(y_floor, y_cap)
        ax.set_xlabel("Reference Entropy (nats)", fontsize=10)
        ax.set_ylabel("Per-token KL (nats, log)", fontsize=10)
        ax.set_title(display_name, fontsize=11)
        if not shared_axes:
            cb = fig.colorbar(hb, ax=ax, shrink=0.85)
            cb.set_label("count (log scale)", fontsize=8)

    for idx in range(n_models, rows * cols):
        axes[idx // cols, idx % cols].set_visible(False)

    if shared_axes and last_hb is not None:
        cbar_ax = fig.add_axes((0.92, 0.15, 0.02, 0.7))
        cb = fig.colorbar(last_hb, cax=cbar_ax)
        cb.set_label("count (log scale)", fontsize=9)

    title = (
        "Joint density of per-token entropy and KL divergence "
        + ("(shared axes + colorbar)" if shared_axes else "(per-panel scaling)")
    )
    fig.suptitle(title, fontsize=13, y=1.0)
    rect = (0, 0, 0.9, 1.0) if shared_axes else (0, 0, 1, 1)
    fig.tight_layout(rect=rect)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved hexbin -> {out_path}")


def plot_kl_vs_entropy_hexbin(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
    gridsize: int = 50,
) -> None:
    """Generate both hexbin variants (per-panel autoscaling and shared axes)."""
    _plot_hexbin(
        output_dir, model_names, seeds,
        out_path=fig_path("uncon_kl_div", "kl_vs_entropy_hexbin.png", collection_name),
        shared_axes=False, gridsize=gridsize,
    )
    _plot_hexbin(
        output_dir, model_names, seeds,
        out_path=fig_path("uncon_kl_div", "kl_vs_entropy_hexbin_shared.png", collection_name),
        shared_axes=True, gridsize=gridsize,
    )


# ---------------------------------------------------------------------------
# Mean KL by length bin (SI)
# ---------------------------------------------------------------------------

def plot_kl_by_length_bin(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(max(9.5, 1.6 * len(model_names) + 2.5), 5))

    length_bins_all: list[str] = []
    per_model: dict[str, pd.DataFrame] = {}
    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue
        per_model[model_name] = df
        length_bins_all.extend(df["length_bin"].dropna().unique().tolist())

    if not per_model:
        plt.close(fig)
        return

    def _sort_key(label: str) -> int:
        try:
            return int(str(label).split("-")[0])
        except ValueError:
            return 0

    length_bins = sorted(set(length_bins_all), key=_sort_key)
    n_bins = len(length_bins)
    n_models = len(per_model)
    x = np.arange(n_models)
    total_width = 0.8
    width = total_width / max(n_bins, 1)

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

        offset = (b_idx - (n_bins - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=[err_lo, err_hi],
               color=bin_cmap[b_idx], capsize=3,
               label=f"{length_bin} aa",
               edgecolor="#222222", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY_NAMES.get(m, m) for m in per_model], fontsize=10)
    ax.set_ylabel("Mean KL Divergence (nats)", fontsize=11)
    ax.set_title("Mean per-token KL by sequence length bin", fontsize=13)
    # Move legend outside the plot area so it never overlaps the rightmost bars.
    ax.legend(title="Length bin", fontsize=9, title_fontsize=9,
              bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.3)

    out_path = fig_path("uncon_kl_div", "kl_by_length_bin.png", collection_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KL by length bin -> {out_path}")


# ---------------------------------------------------------------------------
# KL vs position grid (SI)
# ---------------------------------------------------------------------------

def plot_kl_vs_position_by_length(
    output_dir: Path,
    model_names: list[str],
    seeds: list[int],
    collection_name: str,
    n_position_bins: int = 25,
) -> None:
    per_model: dict[str, pd.DataFrame] = {}
    bins_all: list[str] = []
    for model_name in model_names:
        try:
            df = load_kl_data(output_dir, model_name, seeds)
        except FileNotFoundError:
            continue
        per_model[model_name] = df
        bins_all.extend(df["length_bin"].dropna().unique().tolist())

    if not per_model:
        return

    def _sort_key(label: str) -> int:
        try:
            return int(str(label).split("-")[0])
        except ValueError:
            return 0

    length_bins = sorted(set(bins_all), key=_sort_key)
    n_rows = len(per_model)
    n_cols = len(length_bins)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.4 * n_rows),
                             sharex=True, squeeze=False)

    pos_edges = np.linspace(0, 1, n_position_bins + 1)
    pos_mids = 0.5 * (pos_edges[:-1] + pos_edges[1:])

    per_model_ymax: dict[str, float] = {}
    curves: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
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

    for r, model_name in enumerate(per_model):
        color = _color_for(model_name)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        row_ymax = per_model_ymax.get(model_name, 1.0)
        for c, length_bin in enumerate(length_bins):
            ax = axes[r, c]
            key = (model_name, length_bin)
            if key not in curves:
                ax.set_visible(False)
                continue
            mean_kl, ci_lo, ci_hi = curves[key]
            mask = np.isfinite(mean_kl)
            ax.plot(pos_mids[mask], mean_kl[mask], color=color, linewidth=1.8)
            ax.fill_between(pos_mids[mask], ci_lo[mask], ci_hi[mask], color=color, alpha=0.18)

            if r == 0:
                ax.set_title(f"{length_bin} aa", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{display_name}\nKL (nats)", fontsize=9)
            if r == n_rows - 1:
                ax.set_xlabel("Normalized position", fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, row_ymax)
            ax.grid(alpha=0.3)

    fig.suptitle("KL vs. normalized position, stratified by length bin", fontsize=13, y=1.0)
    fig.tight_layout()
    out_path = fig_path("uncon_kl_div", "kl_vs_position_by_length.png", collection_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KL vs position by length -> {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_kl_figures(
    output_dir: Path,
    model_names: list[str] | str,
    seeds: list[int],
    collection_name: str,
) -> None:
    if isinstance(model_names, str):
        model_names = [model_names]

    figures_dir("uncon_kl_div", collection_name).mkdir(parents=True, exist_ok=True)

    print("\nGenerating KL divergence figures...")
    plot_kl_vs_entropy(output_dir, model_names, seeds, collection_name)
    plot_kl_vs_position(output_dir, model_names, seeds, collection_name)
    plot_kl_ecdf(output_dir, model_names, seeds, collection_name)
    plot_kl_vs_entropy_hexbin(output_dir, model_names, seeds, collection_name)
    plot_kl_by_length_bin(output_dir, model_names, seeds, collection_name)
    plot_kl_vs_position_by_length(output_dir, model_names, seeds, collection_name)
    print("All KL figures saved.")
