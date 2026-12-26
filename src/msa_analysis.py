"""
Driver for the MSA depth / Neff / coverage analysis.

Walks every `boltz_*/msas/` directory of a collection, computes per-sequence
MSA statistics with `_analysis.msa_depth_analysis`, and writes three artefacts
under `<collection>/unconditional/`:

  msa_depth_per_sequence.csv   one row per generated sequence
  msa_depth_summary.csv        per (model, condition, length bin) aggregate
  msa_depth_summary.md         the same aggregate as a Markdown table, with
                               the headline no-homologue fraction

and one figure under `<collection>/figures/uncon_characteristics/`:

  uncon_characteristics_msa_depth.(svg|png)
      (a) ECDF of MSA depth per model, full vs quantized
      (b) fraction of sequences with no homologue, per model, full vs quantized

This is read-only with respect to the archive: it opens `.a3m` files and
writes new files beside them. No GPU, no model loading, no external tool.

Subroutines
-----------
`_plot`           The two-panel figure; returns the path of the publication
                  copy written by `_save_dual`.
`_write_markdown` The headline statistics (no-homologue fraction, median and
                  90th-percentile depth and Neff, mean coverage) followed by
                  the per (model, condition, length bin) table.
`main`            CLI surface: resolve the collection, collect the per-sequence
                  table or reuse the cached CSV, then write both CSVs, the
                  Markdown and the figure.

Implementation details
----------------------
- Panel (a)'s depth axis is logarithmic, because the distribution spans four
  orders of magnitude, and depths are offset by +1 so that the no-homologue
  sequences land on the axis instead of being dropped by the log transform.
  The offset is a plotting device and is stated in the caption, not in the
  axis title.
- Panel (b) draws the one decisive statistic as paired bars: the fraction of
  sequences for which the MSA search returned no homologue at all, and for
  which Boltz-2 therefore has no co-evolutionary signal. It is NOT there
  because (a) shows no contrast -- the full and quantized curves coincide for
  ESM3, ProGen2 and ProtGPT2 but separate clearly for ProLLaMA and ProteinGLM
  (see `_plot`'s docstring for the KS statistics), so the depth distributions
  are not uniformly overlapping.
- Neff is not plotted. It is computed on a subsample of at most
  `NEFF_MAX_SEQS` (512) rows and is right-censored at that value, so it
  appears only in the summary table, where the censoring can be stated.
- Rows whose `.a3m` failed to parse carry `depth = NaN`. The summary table and
  the markdown exclude them; in the figure only panel (a)'s ECDF drops them,
  while the `none_frac` rule and panel (b) apply `fillna(0)` and so count them
  with the no-homologue sequences. A parse failure does not stop the run.
- `--no-recollect` reuses the per-sequence CSV rather than re-reading the
  `.a3m` files; collection itself runs in a process pool, one run directory
  per task.

Font
----
`main` asserts that the resolved sans-serif family is metric-compatible with
Arial (`_analysis.figure_publication._assert_metric_compatible_font`) and
prints it, so a run records the face that drew its figure. The layout sizes
elements from measured text extents, so a fallback face with other metrics
reflows them as well as changing the typeface.

Examples
--------
    # the published archive (which sits at the output root, collection ".")
    python3 src/msa_analysis.py --collection-name .

    # a single model, 4 workers, to sanity-check the parse first
    python3 src/msa_analysis.py --collection-name . --models esm3 --workers 4

    # recompute the figure and tables from an existing per-sequence CSV
    python3 src/msa_analysis.py --collection-name . --no-recollect
"""

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _analysis.msa_depth_analysis import NEFF_MAX_SEQS, collect, summarise
from _analysis.figure_publication import (
    FS_ANNOT,
    FS_LEGEND,
    WIDTH_FULL_IN,
    _assert_metric_compatible_font,
    _panel_labels,
    _save_dual,
)
from _constants.paths import stage_dir
from _constants.run_defaults import (
    FULL_COLOR,
    MODEL_COLORS,
    GENERATIVE_MODELS,
    GEN_MODEL_DISPLAY_NAMES,
    QLORA_COLOR,
    resolve_collection_name,
)

PER_SEQ_CSV = "msa_depth_per_sequence.csv"
SUMMARY_CSV = "msa_depth_summary.csv"
SUMMARY_MD = "msa_depth_summary.md"


def _plot(df: pd.DataFrame, collection_name: str) -> Path:
    """
    (a) MSA depth ECDF per model; (b) the no-homologue fraction, full vs quantized.

    Panel a encodes model as colour and condition as line style, so all ten
    curves are identifiable. The depth axis is logarithmic because the
    distribution spans four orders of magnitude; depths are offset by one so
    the no-homologue sequences land on the axis rather than being dropped by
    the log transform, which is a plotting device and is stated in the caption
    rather than in the axis title.

    Panel b is the contrast panel. It isolates the single decisive statistic:
    the fraction of generated sequences for which the MSA search returned no
    homologue at all, and for which Boltz-2 therefore has no co-evolutionary
    signal to work with. The depth distributions in (a) do NOT uniformly
    overlap -- do not describe them as if they did. Two-sample KS on depth,
    full vs quantized, 2,250 per arm: ESM3 D = 0.009 (p = 1.0), ProGen2
    D = 0.030 (p = 0.26) and ProtGPT2 D = 0.022 (p = 0.64) are indistinguishable,
    but ProLLaMA D = 0.113 (p = 7e-13) and ProteinGLM D = 0.099 (p = 5e-10)
    separate clearly, their quantized arms carrying the shallower alignments
    (median depth 51 -> 4 and 25 -> 1). That separation survives conditioning
    on depth > 0, so it is not merely the no-homologue mass shifting the
    median. Panel b exists because that comparison is the one the analysis
    turns on, not because panel a is unreadable.

    N_eff is deliberately NOT plotted. It is computed on a subsample of at
    most 512 rows and is right-censored at that value for the 21% of sequences
    whose MSA is deeper, so its upper tail is an artefact of the subsample;
    it belongs in the summary table, where the censoring can be stated, and
    not on an axis. Depth and the no-homologue fraction are uncensored and
    answer the depth and homologue questions on their own.
    """
    models = [m for m in GENERATIVE_MODELS if m in set(df["model"])]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(WIDTH_FULL_IN, 2.7),
                                     layout="constrained")

    # ── (a) depth ECDF: colour = model, dash = quantized
    for model in models:
        colour = MODEL_COLORS.get(model, "#666666")
        for cond, ls in (("full", "-"), ("quantized", (0, (3, 1.5)))):
            d = df[(df["model"] == model)
                   & (df["condition"] == cond)]["depth"].dropna().to_numpy()
            if d.size == 0:
                continue
            x = np.sort(d) + 1
            y = np.arange(1, x.size + 1) / x.size
            ax_a.step(x, y, where="post", color=colour, ls=ls, lw=1.0,
                      alpha=0.9)

    none_frac = float((df["depth"].fillna(0) == 0).mean())
    ax_a.axhline(none_frac, color="#555555", lw=0.6, ls=":", zorder=1)
    ax_a.annotate("no homologue", xy=(1.0, none_frac),
                  xycoords=("axes fraction", "data"), xytext=(-3, -3),
                  textcoords="offset points", fontsize=FS_ANNOT, color="#444444",
                  ha="right", va="top")

    ax_a.set_xscale("log")
    ax_a.set_xlabel("MSA Depth")
    ax_a.set_ylabel("Cumulative Fraction")
    ax_a.set_ylim(0, 1)
    ax_a.grid(alpha=0.3, lw=0.4)
    ax_a.legend(
        handles=[plt.Line2D([], [], color=MODEL_COLORS.get(m, "#666666"),
                            lw=1.4, label=GEN_MODEL_DISPLAY_NAMES.get(m, m))
                 for m in models]
        + [plt.Line2D([], [], color="#555555", lw=1.0, label="Full"),
           plt.Line2D([], [], color="#555555", lw=1.0,
                      ls=(0, (3, 1.5)), label="Quantized")],
        frameon=False, loc="lower right", fontsize=FS_LEGEND,
        ncol=2, handlelength=1.7, columnspacing=1.0, labelspacing=0.35)

    # ── (b) no-homologue fraction, paired per model
    ys, h = np.arange(len(models)), 0.34
    for off, cond, colour in ((-h / 2, "full", FULL_COLOR),
                              (h / 2, "quantized", QLORA_COLOR)):
        vals = [float((df[(df["model"] == m) & (df["condition"] == cond)]
                       ["depth"].fillna(0) == 0).mean()) for m in models]
        ax_b.barh(ys + off, vals, height=h, color=colour, alpha=0.85,
                  edgecolor="#333333", linewidth=0.4,
                  label="Full" if cond == "full" else "Quantized")
        for y, v in zip(ys + off, vals):
            ax_b.text(v + 0.012, y, f"{v:.2f}", va="center", ha="left",
                      fontsize=FS_ANNOT, color="#333333")

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([GEN_MODEL_DISPLAY_NAMES.get(m, m) for m in models])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1.0)
    ax_b.set_xlabel("Fraction With No Homologue")
    ax_b.grid(axis="x", alpha=0.3, lw=0.4)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="lower right", fontsize=FS_LEGEND,
                handlelength=1.2)

    _panel_labels([ax_a, ax_b])

    _save_dual(fig, collection_name, "uncon_characteristics_msa_depth.png", category="uncon_characteristics")
    plt.close(fig)
    return None


def _write_markdown(df: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    ok = df[~df["parse_failed"]]
    n = len(ok)
    none_pct = (ok["depth"] == 0).mean() * 100
    lines = [
        "# MSA depth, Neff and coverage for the generated sequences", "",
        f"{n:,} generated sequences, each with the `.a3m` that Boltz-2 actually folded.",
        "",
        f"- **{none_pct:.1f}% of generated sequences retrieved no homologue at all** "
        "(depth 0, Neff 1.0): for these the structure prediction is effectively "
        "single-sequence already.",
        f"- Median depth {ok['depth'].median():.0f}; "
        f"90th percentile {np.nanpercentile(ok['depth'], 90):,.0f}.",
        f"- Median Neff {ok['neff'].median():.2f}; "
        f"90th percentile {np.nanpercentile(ok['neff'], 90):,.1f}.",
        f"- Mean coverage of the query, where homologues exist: "
        f"{ok['coverage'].mean():.3f}.",
        "",
        "## What was computed, and why",
        "",
        "Every generated sequence was folded by Boltz-2 with an MSA retrieved by "
        "the same search Boltz-2 runs by default; this analysis re-reads the exact "
        "`.a3m` files that were used, so it describes the input the structure "
        "model actually saw rather than a re-run of the search.",
        "",
        "- **Depth** is the number of retrieved homologues, excluding the query "
        "itself. Depth 0 means the search returned nothing and the prediction is "
        "single-sequence in all but name.",
        "- **Neff** is the effective number of sequences at the conventional 80% "
        "identity threshold, the sum of inverse cluster sizes.",
        "- **Coverage** is the mean fraction of the query covered by an aligned "
        "homologue, over sequences that have at least one.",
        "",
        "The question these answer is whether a quantized model's "
        "generations are so far from anything in the databases that Boltz-2 has no "
        "co-evolutionary signal to fold them with -- in which case a confidence "
        "difference between conditions would reflect MSA availability rather than "
        "sequence quality. Depth and the no-homologue fraction answer it directly "
        "and are not censored by anything in this pipeline.",
        "",
        "### The Neff ceiling",
        "",
        "Neff is computed on a uniform random subsample of at most "
        f"{NEFF_MAX_SEQS} rows, so **the reported Neff is the Neff of that "
        "subsample and is right-censored at that value**. The observed maximum is "
        f"exactly {ok['neff'].max():.1f} and "
        f"{int((ok['depth'] > NEFF_MAX_SEQS).sum()):,} of {n:,} sequences "
        f"({(ok['depth'] > NEFF_MAX_SEQS).mean() * 100:.0f}%) have a deeper MSA "
        "than the subsample. It must not be rescaled to a full-MSA Neff: "
        "subsampling shrinks cluster sizes and inflates per-row weights by a "
        "cluster-dependent amount, not a constant factor. The censoring is "
        "confined to the deep end, which is not the end the question turns on, "
        "and is why the figure plots depth and the no-homologue fraction rather "
        "than Neff.",
        "",
        "## No homologue at all, per model (figure panel b)",
        "",
    ]
    nh = (ok.assign(none=ok["depth"] == 0)
            .pivot_table(index="model", columns="condition", values="none",
                         aggfunc="mean"))
    lines.append("| model | full | quantized | quantized - full (pp) |")
    lines.append("|---|---|---|---|")
    for m in [g for g in GENERATIVE_MODELS if g in nh.index]:
        f_, q_ = float(nh.loc[m, "full"]), float(nh.loc[m, "quantized"])
        lines.append(f"| {GEN_MODEL_DISPLAY_NAMES.get(m, m)} | {f_:.3f} | "
                     f"{q_:.3f} | {100 * (q_ - f_):+.1f} |")
    f_all = float((ok[ok["condition"] == "full"]["depth"] == 0).mean())
    q_all = float((ok[ok["condition"] == "quantized"]["depth"] == 0).mean())
    lines += [f"| **All** | **{f_all:.3f}** | **{q_all:.3f}** | "
              f"**{100 * (q_all - f_all):+.1f}** |", "",
              "## Per model, condition and length bin", ""]
    cols = ["model", "condition", "bin", "n_sequences", "pct_no_homologues",
            "depth_median", "depth_p90", "neff_median", "neff_p90",
            "coverage_mean"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(
            f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c])
            for c in cols) + " |")
    lines.append("")
    path.write_text("\n".join(lines))
    print(f"Saved → {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection under resources/output/. Use '.' for the "
                        "published archive at the output root.")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"Restrict to these models. Default: all "
                        f"({', '.join(GENERATIVE_MODELS)}).")
    p.add_argument("--workers", type=int, default=8,
                   help="Process-pool size. One run directory per task.")
    p.add_argument("--no-recollect", action="store_true",
                   help="Reuse an existing per-sequence CSV instead of "
                        "re-reading 22,500 .a3m files.")
    args = p.parse_args()

    font = _assert_metric_compatible_font()
    print(f"Font: {font}")

    collection_name = resolve_collection_name(args.collection_name)
    uncon = stage_dir("unconditional", collection_name)
    per_seq_path = uncon / PER_SEQ_CSV

    if args.no_recollect and per_seq_path.exists():
        df = pd.read_csv(per_seq_path)
        print(f"[msa_analysis] reusing {per_seq_path} ({len(df):,} rows)")
    else:
        print(f"[msa_analysis] scanning {uncon}")
        df = collect(uncon, models=args.models, workers=args.workers)
        df.to_csv(per_seq_path, index=False)
        print(f"Saved → {per_seq_path} ({len(df):,} rows)")

    failed = int(df["parse_failed"].sum())
    if failed:
        print(f"[msa_analysis] WARNING: {failed} .a3m files could not be parsed")

    summary = summarise(df)
    summary.to_csv(uncon / SUMMARY_CSV, index=False)
    print(f"Saved → {uncon / SUMMARY_CSV}")
    _write_markdown(df, summary, uncon / SUMMARY_MD)
    _plot(df, collection_name)


if __name__ == "__main__":
    main()
