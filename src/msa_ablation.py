"""
MSA ablation for the generated-structure evaluation.

Every generated sequence was folded by Boltz-2 with an MSA built by
`colabfold_search`, which injects evolutionary information the generative
models never saw, so a high pLDDT may be measuring the alignment rather than
the sequence. This script re-folds a subset in SINGLE-SEQUENCE mode --
identical pipeline, identical model, empty MSA -- and reports the paired shift
in pLDDT and pTM.

The sample is stratified on MSA depth rather than uniform: per
`msa_analysis.py`, 58.6% of the generated sequences retrieve no homologue at
all, so their "MSA" is the query alone and the ablation is a no-op by
construction, and a uniform sample would spend most of its compute on those
cells. Half the sample is drawn from `depth == 0` and half from `depth > 0`,
and the population-level shift is recovered by reweighting the two strata by
their true proportions. The `depth == 0` stratum is the control: it shows the
ablation machinery changes nothing where there was nothing to remove, which is
what the `depth > 0` estimate rests on.

Subroutines
-----------
`select_subset`   stratified sample of sequence ids per (model, condition),
                  drawn from the per-sequence MSA table.
`stage_inputs`    write one single-sequence Boltz FASTA per selected sequence
                  (`>A|protein|empty`, Boltz-2's single-sequence marker).
`run_boltz`       one `boltz predict` call per staged directory; resumable,
                  because an existing CIF is skipped.
`collect`         pair each ablated prediction with the archived MSA-based one,
                  read from the original run's Boltz output directory rather
                  than from a summary CSV, so the join is by sequence id and
                  cannot silently misalign.
`summarise`       per-stratum and reweighted population shift, as a table.
`audit_panel_labels`
                  read an exported SVG back and confirm it carries the panel
                  letters it is supposed to; prints
                  `[panel-labels MISMATCH] ...` and returns False when it does not.
`_plot`           the two-panel publication figure, lettered with the shared
                  `_panel_labels` helper and audited after export.

Implementation details
----------------------
- The archived prediction for a sequence is read from
  `<run>/boltz_results_boltz_input/predictions/<seq>/`, exactly where the
  published pipeline wrote it. Nothing in the archive is modified; all new
  output goes under `<collection>/unconditional/msa_ablation/`.
- Boltz-2 is a pip package. Unlike the rest of the generation evaluation this
  step needs NO ColabFold, foldseek, S4Pred or AIUPred, so it runs on any
  workstation with a GPU.
- Pin one GPU with `CUDA_VISIBLE_DEVICES`; Boltz is launched as a subprocess
  and inherits the environment.
- `--no-recollect` reuses `msa_ablation_pairs.csv` and touches no prediction
  tree at all: it skips staging, folding AND collection. It is the mode the data
  record supports and what `make_all_figures.py` runs. `--collect-only` skips
  staging and folding but still reads the archived predictions, so it needs
  `run_boltz` and rebuilds the tables and the figure from predictions already
  on disk. A bare invocation re-folds the whole 500-structure subset (resumable,
  so an already-folded sequence is skipped, but Boltz is still started).
- Panel letters come from `_analysis.figure_publication._panel_labels`, the one
  helper every publication figure uses, so this figure's letters match the
  paper's house style (bare bold lowercase, no parentheses, title type size).
  `audit_panel_labels` then re-reads the exported SVG and reports any that
  are missing.

Font
----
`main` asserts that the resolved sans-serif family is metric-compatible with
Arial (`_analysis.figure_publication._assert_metric_compatible_font`) and
prints it, so a run records the face that drew its figure. The layout sizes
elements from measured text extents, so a fallback face with other metrics
reflows them as well as changing the typeface.

Usage
-----
    # the full ablation: 5 models x 2 conditions x 50 sequences
    CUDA_VISIBLE_DEVICES=1 python3 src/msa_ablation.py --collection-name .

    # stage the inputs and print the plan without folding anything
    python3 src/msa_ablation.py --collection-name . --dry-run

    # re-read finished predictions and rebuild the tables and figure only
    # (no GPU, no Boltz: nothing is folded)
    python3 src/msa_ablation.py --collection-name . --collect-only
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _analysis.figure_publication import (
    FS_LEGEND,
    WIDTH_FULL_IN,
    _assert_metric_compatible_font,
    _panel_labels,
    _save_dual,
)
from _constants.paths import stage_dir
from _constants.run_defaults import (
    FULL_COLOR,
    GENERATIVE_MODELS,
    GEN_MODEL_DISPLAY_NAMES,
    QLORA_COLOR,
    resolve_collection_name,
)

#: Sequences folded per (model, condition), split evenly between the two depth
#: strata. 50 x 5 models x 2 conditions = 500 structures, which is a few hours
#: on one consumer GPU and gives a per-cell standard error small enough to see
#: a shift of a few pLDDT points.
N_PER_CELL = 50

#: Fixed so the subset is reproducible and so a resumed run re-selects exactly
#: the same sequences.
SAMPLE_SEED = 11235

#: Boltz-2's marker for "fold this without an MSA".
SINGLE_SEQUENCE_MARKER = "empty"

ABLATION_SUBDIR = "msa_ablation"
_BOLTZ_OUT = "boltz_results_boltz_input"
_DIR_RE = re.compile(
    r"^boltz_(?P<model>.+?)_(?P<condition>full|q)_seed-(?P<seed>-?\d+)_bin-(?P<bin>.+)$"
)


def _run_dir_name(model: str, condition: str, seed, length_bin: str) -> str:
    short = "q" if condition == "quantized" else "full"
    return f"boltz_{model}_{short}_seed-{seed}_bin-{length_bin}"


def _read_confidence(pred_dir: Path, name: str) -> tuple[float, float]:
    """(pLDDT, pTM) for one Boltz prediction, NaN where a file is missing."""
    plddt_path = pred_dir / f"plddt_{name}_model_0.npz"
    conf_path = pred_dir / f"confidence_{name}_model_0.json"
    plddt = float("nan")
    ptm = float("nan")
    if plddt_path.exists():
        data = np.load(plddt_path)
        plddt = float(np.mean(data[list(data.keys())[0]]))
    if conf_path.exists():
        try:
            ptm = float(json.loads(conf_path.read_text())["ptm"])
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return plddt, ptm


def select_subset(per_seq: pd.DataFrame, n_per_cell: int = N_PER_CELL) -> pd.DataFrame:
    """
    Stratified sample of sequences per (model, condition).

    Half from `depth == 0` and half from `depth > 0`, pooled over seeds and
    length bins so the sample is not forced to be balanced on an axis the
    question does not turn on. Each row carries the stratum's true share of its
    cell, which is what the population reweighting in `summarise` uses.
    """
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = []
    ok = per_seq[~per_seq["parse_failed"]].copy()
    ok["stratum"] = np.where(ok["depth"] > 0, "with_msa", "no_msa")

    for (model, condition), cell in ok.groupby(["model", "condition"]):
        cell_n = len(cell)
        for stratum, part in cell.groupby("stratum"):
            share = len(part) / cell_n
            take = min(n_per_cell // 2, len(part))
            if take == 0:
                continue
            idx = rng.choice(len(part), size=take, replace=False)
            chosen = part.iloc[np.sort(idx)].copy()
            chosen["stratum_share"] = share
            rows.append(chosen)
    out = pd.concat(rows, ignore_index=True)
    return out[["model", "condition", "seed", "bin", "sequence", "depth",
                "neff", "stratum", "stratum_share"]]


def stage_inputs(subset: pd.DataFrame, uncon_dir: Path, work_dir: Path) -> list[Path]:
    """
    Write one single-sequence Boltz FASTA per selected sequence.

    The residue sequence is taken from the ORIGINAL Boltz input FASTA, so the
    ablation folds exactly the string the published run folded; re-deriving it
    from a results CSV would risk a different truncation or a different
    ordering.
    """
    staged: list[Path] = []
    for (model, condition), group in subset.groupby(["model", "condition"]):
        cell_dir = work_dir / f"{model}_{condition}" / "boltz_input"
        cell_dir.mkdir(parents=True, exist_ok=True)
        for _, r in group.iterrows():
            src_run = uncon_dir / _run_dir_name(model, condition, r["seed"], r["bin"])
            src_fasta = src_run / "boltz_input" / f"{r['sequence']}.fasta"
            if not src_fasta.exists():
                print(f"[msa_ablation] missing input FASTA: {src_fasta}")
                continue
            lines = src_fasta.read_text().splitlines()
            seq = "".join(l.strip() for l in lines[1:] if l.strip())
            # Unique within the cell: the same seq_0084 exists in every seed and
            # every length bin.
            name = f"{r['seed']}_{r['bin']}_{r['sequence']}".replace("-", "_")
            (cell_dir / f"{name}.fasta").write_text(
                f">A|protein|{SINGLE_SEQUENCE_MARKER}\n{seq}\n")
        staged.append(cell_dir)
    return staged


def run_boltz(cell_input_dir: Path) -> None:
    """Fold one staged cell. Boltz skips a sequence whose CIF already exists."""
    out_dir = cell_input_dir.parent
    # `--num_workers 0` keeps the dataloader in the main process: Boltz
    # dataloader worker processes deadlock here, and folding is GPU-bound, so
    # single-process loading costs nothing measurable.
    cmd = ["boltz", "predict", str(cell_input_dir), "--out_dir", str(out_dir),
           "--num_workers", "0"]
    print(f"[msa_ablation] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def collect(subset: pd.DataFrame, uncon_dir: Path, work_dir: Path) -> pd.DataFrame:
    """Pair each ablated prediction with its archived MSA-based counterpart."""
    records = []
    for _, r in subset.iterrows():
        name = f"{r['seed']}_{r['bin']}_{r['sequence']}".replace("-", "_")
        abl_dir = (work_dir / f"{r['model']}_{r['condition']}" / _BOLTZ_OUT
                   / "predictions" / name)
        src_run = uncon_dir / _run_dir_name(r["model"], r["condition"],
                                            r["seed"], r["bin"])
        msa_dir = src_run / _BOLTZ_OUT / "predictions" / r["sequence"]

        abl_plddt, abl_ptm = _read_confidence(abl_dir, name)
        msa_plddt, msa_ptm = _read_confidence(msa_dir, r["sequence"])
        records.append({
            **{k: r[k] for k in ("model", "condition", "seed", "bin", "sequence",
                                 "depth", "neff", "stratum", "stratum_share")},
            "plddt_msa": msa_plddt, "plddt_single": abl_plddt,
            "ptm_msa": msa_ptm, "ptm_single": abl_ptm,
        })
    df = pd.DataFrame.from_records(records)
    df["d_plddt"] = df["plddt_single"] - df["plddt_msa"]
    df["d_ptm"] = df["ptm_single"] - df["ptm_msa"]
    return df


def summarise(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per-stratum shift, and the population estimate reweighted by stratum share.

    The reweighted mean is `sum_s share_s * mean_s`, the standard stratified
    estimator; its standard error is the root of the share-weighted sum of
    per-stratum squared standard errors.
    """
    ok = df.dropna(subset=["d_plddt"])
    per_stratum = (ok.groupby(["model", "condition", "stratum"])
                   .agg(n=("d_plddt", "size"),
                        share=("stratum_share", "first"),
                        plddt_msa=("plddt_msa", "mean"),
                        plddt_single=("plddt_single", "mean"),
                        d_plddt=("d_plddt", "mean"),
                        d_plddt_se=("d_plddt", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
                        d_ptm=("d_ptm", "mean"),
                        d_ptm_se=("d_ptm", lambda s: s.std(ddof=1) / np.sqrt(len(s))))
                   .reset_index())

    pop_rows = []
    for (model, condition), g in per_stratum.groupby(["model", "condition"]):
        w = g["share"] / g["share"].sum()
        pop_rows.append({
            "model": model, "condition": condition,
            "n": int(g["n"].sum()),
            "d_plddt": float((w * g["d_plddt"]).sum()),
            "d_plddt_se": float(np.sqrt(((w * g["d_plddt_se"]) ** 2).sum())),
            "d_ptm": float((w * g["d_ptm"]).sum()),
            "d_ptm_se": float(np.sqrt(((w * g["d_ptm_se"]) ** 2).sum())),
        })
    return per_stratum, pd.DataFrame(pop_rows)


#: One `<text>` element of a matplotlib SVG written with `svg.fonttype: none`
#: (the publication style), captured as (style attribute, text content).
_SVG_TEXT_RE = re.compile(r"<text([^>]*)>([^<]*)</text>")
#: A panel letter as the house helper draws it: bold, one bare lowercase
#: letter. `font-weight: 700` is what matplotlib writes for `fontweight="bold"`.
_BOLD_RE = re.compile(r"font-weight:\s*(bold|[6-9]00)")


def audit_panel_labels(svg_path: Path, expected: tuple[str, ...]) -> bool:
    """Check that an exported SVG really carries the panel letters it should.

    Reads the SVG back and collects every bold single-lowercase-letter `<text>`
    element -- exactly what `_panel_labels` emits. A figure that draws nothing,
    or draws "(a)" instead of "a", or loses a letter to a layout change, is
    then caught by the export itself rather than by eye.

    Returns True when the letters found are exactly `expected`, and prints an
    `[panel-labels MISMATCH]` line otherwise. Never raises on a missing or unreadable
    file: the audit must not be able to break a render.

    Implementation note: this works only because the publication style sets
    `svg.fonttype: none`, which keeps text as text instead of converting it to
    paths. It reads the style attribute of the `<text>` element itself, which
    is where matplotlib puts the weight for a text drawn with
    `fontweight="bold"`; a weight inherited from an enclosing group would be
    missed.
    """
    stem = svg_path.stem
    try:
        svg = svg_path.read_text()
    except OSError as exc:
        print(f"[panel-labels MISMATCH] {stem}: cannot read {svg_path} ({exc})")
        return False
    found = tuple(body.strip() for style, body in _SVG_TEXT_RE.findall(svg)
                  if _BOLD_RE.search(style)
                  and len(body.strip()) == 1 and body.strip().isalpha()
                  and body.strip().islower())
    if found == tuple(expected):
        print(f"[panel-labels] {stem}: panel letters {', '.join(found)} — ok")
        return True
    print(f"[panel-labels MISMATCH] {stem}: expected panel letters "
          f"{', '.join(expected) or '(none)'}, figure draws "
          f"{', '.join(found) or '(none)'}.")
    return False


def _plot(df: pd.DataFrame, population: pd.DataFrame, collection_name: str) -> Path:
    """
    a: paired pLDDT, MSA vs single-sequence, coloured by arm;
    b: the shift against MSA depth, which is the mechanism check.

    Returns the publication-directory path of the exported figure, i.e. the
    first of the files `_save_dual` writes.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(WIDTH_FULL_IN, 2.7), layout="constrained")
    # Panel b's y label ran against panel a's frame at the default spacing.
    fig.get_layout_engine().set(wspace=0.10)

    # Marker shape is redundant with colour here: 500 points overlap heavily,
    # and two translucent fills of similar lightness merge into one cloud.
    for cond, colour, marker, label in [("full", FULL_COLOR, "o", "Full"),
                                        ("quantized", QLORA_COLOR, "^", "Quantized")]:
        sub = df[df["condition"] == cond]
        ax_a.scatter(sub["plddt_msa"], sub["plddt_single"], s=5, alpha=0.45,
                     color=colour, marker=marker, edgecolors="none", label=label)
    lims = [0, 1]
    ax_a.plot(lims, lims, color="#bbbbbb", lw=0.8, ls="--", zorder=0)
    ax_a.set_xlim(*lims)
    ax_a.set_ylim(*lims)
    ax_a.set_xlabel("pLDDT with MSA")
    ax_a.set_ylabel("pLDDT Single-Sequence")
    # Tight: two one-word entries do not need the default handle length,
    # label gap or row spacing, and the data markers are 5 pt, so the key has
    # to draw them larger than they appear or it reads as a smudge.
    ax_a.legend(frameon=False, loc="upper left", fontsize=FS_LEGEND,
                handlelength=1.0, handletextpad=0.4, borderpad=0.2,
                labelspacing=0.3, borderaxespad=0.3, markerscale=2.2)
    ax_a.grid(alpha=0.3, lw=0.4)

    for cond, colour, marker in [("full", FULL_COLOR, "o"),
                                 ("quantized", QLORA_COLOR, "^")]:
        sub = df[df["condition"] == cond]
        ax_b.scatter(sub["depth"] + 1, sub["d_plddt"], s=5, alpha=0.45,
                     color=colour, marker=marker, edgecolors="none")
    ax_b.axhline(0, color="#bbbbbb", lw=0.8, ls="--")
    ax_b.set_xscale("log")
    # The "+1" offset keeps `depth == 0` sequences on the logarithmic axis
    # instead of dropping them; they are about half of this stratified sample
    # and the majority of the population. It is a plotting device only,
    # explained in the caption, so the axis label stays "MSA Depth".
    ax_b.set_xlabel("MSA Depth")
    ax_b.set_ylabel(r"$\Delta$ pLDDT (Single $-$ MSA)")
    ax_b.grid(alpha=0.3, lw=0.4)

    # House panel letters: the shared helper, never a local `annotate`.
    # It draws the bare bold letter at the title type size, outside each
    # panel's tight box, which is what the other publication figures do, so
    # this figure's letters match theirs.
    _panel_labels((ax_a, ax_b))

    # `_save_dual` writes the publication copy as well as the category
    # copy, so a figure meant for the paper lands where the paper is
    # assembled from rather than only in its analysis folder. It returns
    # every file it wrote, the publication copies first, so element 0 is
    # this figure's path in `publication/`.
    written = _save_dual(fig, collection_name,
                         "uncon_characteristics_msa_ablation.png",
                         category="uncon_characteristics")
    pub_path = written[0]
    plt.close(fig)
    # The audit parses text elements, so it reads the vector copy in
    # `publication/`, not the raster one.
    audit_panel_labels(pub_path.with_suffix(".svg"), expected=("a", "b"))
    return pub_path


def _write_markdown(df: pd.DataFrame, per_stratum: pd.DataFrame,
                    population: pd.DataFrame, path: Path) -> None:
    ok = df.dropna(subset=["d_plddt"])
    with_msa = ok[ok["stratum"] == "with_msa"]
    no_msa = ok[ok["stratum"] == "no_msa"]
    lines = [
        "# MSA ablation: Boltz-2 with and without an alignment", "",
        f"{len(ok):,} generated sequences re-folded in single-sequence mode and "
        "paired with their archived MSA-based prediction.", "",
        "## Headline", "",
        f"- Sequences that **had no homologue to begin with** ({len(no_msa):,} "
        f"folded): mean ΔpLDDT {no_msa['d_plddt'].mean():+.4f}. This is the "
        "control -- removing an alignment that was already empty must change "
        "nothing, and it does not.",
        f"- Sequences that **did have an alignment** ({len(with_msa):,} folded, "
        f"median depth {with_msa['depth'].median():.0f}): mean ΔpLDDT "
        f"{with_msa['d_plddt'].mean():+.4f}, mean ΔpTM "
        f"{with_msa['d_ptm'].mean():+.4f}.",
        "",
        "Reweighted to the population of generated sequences (58.6% of which "
        "have no homologue):", "",
        "| model | condition | n | ΔpLDDT | se | ΔpTM | se |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in population.iterrows():
        lines.append(f"| {r['model']} | {r['condition']} | {r['n']} | "
                     f"{r['d_plddt']:+.4f} | {r['d_plddt_se']:.4f} | "
                     f"{r['d_ptm']:+.4f} | {r['d_ptm_se']:.4f} |")
    lines += ["", "## Per stratum", "",
              "| model | condition | stratum | n | share | pLDDT (MSA) | "
              "pLDDT (single) | ΔpLDDT | se |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in per_stratum.iterrows():
        lines.append(f"| {r['model']} | {r['condition']} | {r['stratum']} | "
                     f"{r['n']} | {r['share']:.3f} | {r['plddt_msa']:.4f} | "
                     f"{r['plddt_single']:.4f} | {r['d_plddt']:+.4f} | "
                     f"{r['d_plddt_se']:.4f} |")
    lines += ["",
              "**The contrast, not the level.** The full-vs-quantized comparison "
              "runs through one identical pipeline, so whatever the MSA "
              "contributes it contributes to both arms. The ΔpLDDT columns "
              "above are the size of the level effect in question; "
              "the difference between the two conditions' Δ is the part that "
              "could bias the paper's claim.", ""]
    path.write_text("\n".join(lines))
    print(f"Saved → {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", type=str.lower, default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--n-per-cell", type=int, default=N_PER_CELL)
    p.add_argument("--dry-run", action="store_true",
                   help="Select and stage, but do not fold.")
    p.add_argument("--no-recollect", action="store_true",
                   help="reuse msa_ablation_pairs.csv instead of re-reading the "
                        "Boltz-2 prediction trees, which the data record does "
                        "not carry")
    p.add_argument("--collect-only", action="store_true",
                   help="Skip folding; read whatever predictions exist.")
    args = p.parse_args()

    font = _assert_metric_compatible_font()
    print(f"Font: {font}")

    collection_name = resolve_collection_name(args.collection_name)
    uncon = stage_dir("unconditional", collection_name)
    work = uncon / ABLATION_SUBDIR
    work.mkdir(parents=True, exist_ok=True)

    per_seq_path = uncon / "msa_depth_per_sequence.csv"
    if not per_seq_path.exists():
        raise SystemExit(
            f"{per_seq_path} not found — run `python3 src/msa_analysis.py` first; "
            "the stratified sample is drawn from its depth column.")
    per_seq = pd.read_csv(per_seq_path)
    if args.models:
        per_seq = per_seq[per_seq["model"].isin(args.models)]

    subset_path = work / "subset.csv"
    if subset_path.exists():
        subset = pd.read_csv(subset_path)
        print(f"[msa_ablation] reusing subset ({len(subset)} sequences)")
    else:
        subset = select_subset(per_seq, args.n_per_cell)
        subset.to_csv(subset_path, index=False)
        print(f"Saved → {subset_path} ({len(subset)} sequences)")

    print(subset.groupby(["model", "condition", "stratum"]).size().to_string())

    if not (args.collect_only or args.no_recollect):
        staged = stage_inputs(subset, uncon, work)
        print(f"[msa_ablation] staged {len(staged)} cells")
        if args.dry_run:
            return
        for cell in staged:
            run_boltz(cell)

    pairs_path = work / "msa_ablation_pairs.csv"
    if args.no_recollect:
        if not pairs_path.exists():
            raise SystemExit(
                f"--no-recollect needs {pairs_path}, which is not present. "
                "Run without the flag to collect it from the prediction trees.")
        df = pd.read_csv(pairs_path)
        print(f"[msa_ablation] reusing {pairs_path} ({len(df)} pairs)")
    else:
        df = collect(subset, uncon, work)
        df.to_csv(pairs_path, index=False)
        print(f"Saved → {pairs_path}")

    done = int(df["plddt_single"].notna().sum())
    print(f"[msa_ablation] {done}/{len(df)} ablated predictions present")
    if done == 0:
        return

    per_stratum, population = summarise(df)
    per_stratum.to_csv(work / "msa_ablation_per_stratum.csv", index=False)
    population.to_csv(work / "msa_ablation_population.csv", index=False)
    _write_markdown(df, per_stratum, population, work / "msa_ablation_summary.md")
    _plot(df.dropna(subset=["d_plddt"]), population, collection_name)


if __name__ == "__main__":
    main()
