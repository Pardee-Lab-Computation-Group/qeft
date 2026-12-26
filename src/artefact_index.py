"""
Index every artefact the manuscript cites: checksum it, and say what wrote it.

`resources/` is not under version control, so this index is the provenance
record for the artefacts the manuscript rests on -- `finetuning-perfs-last-block.csv`,
`lora_compute_decomposition.md`, the top-k tables, the corrected representation
sweep and all 23 publication figures. It holds one row per file: path, size,
SHA-256, mtime, the script that writes the file, and the exact command that
regenerates it. Running it before and after a pass that touches `resources/`
and diffing the two indexes reports what moved.

The `derivable` column
----------------------
Not every artefact can be rebuilt from what is on disk:

  `yes`     a script in `src/` rebuilds it from inputs that are present.
  `partial` a script rebuilds part of it, or rebuilds all of it from an input
            this tree does not carry. `kl_divergence/` is the second kind:
            `kl_analysis.py` writes all of it, but the held-out sequences it
            scores are drawn at run time from a rolling Swiss-Prot release, so
            a rebuild scores a different sample.
  `no`      nothing here rebuilds it from what is on disk. Either the file IS
            the measurement, or its regeneration needs the checkpoint tree,
            the generated-structure tree, or the measurement hardware -- none
            of which the deposit carries. The recorded command still names the
            writer, with the missing input stated in a trailing comment, so
            the lineage is readable even where the rebuild is not possible.

`compute_benchmark_dgx_spark.csv` is a measurement of record. It is the
full/QLoRA training-compute sweep itself and the sole source of the compute
figures; its per-cell JSONs are not in this tree, so the aggregate CSV together
with the `hw` block recording what it ran on is the primary evidence. Running
the sweep again on the same hardware produces a new measurement rather than a
reproduction of this one, which is why it is indexed with `derivable=no` and no
writer.

Subroutines
-----------
`ARTEFACTS`    The declarative table: one entry per artefact or glob, carrying
               its writer, its regeneration command and its derivable flag.
               Edit THIS when an artefact is added, not the walking code.
`check_commands`
               Assert every recorded command names the collection it acts on,
               and that the script or module it runs exists. An omitted
               selector resolves to a fresh datetime collection, so the command
               writes into an empty directory and regenerates nothing while
               looking like it worked; a writer that is not on disk means the
               entry names something that cannot be run.
`command_targets`
               The scripts (`src/foo.py`) and modules (`-m pkg.mod`, resolved
               under `src/`) one recorded command runs.
`sha256`       Streamed digest, so a 200 MB CSV costs no more memory than a
               small one.
`resolve`      Expand one entry's glob under the output root into concrete
               files, in sorted order. A glob that matches nothing is reported
               as missing rather than skipped silently.
`build`        Walk `ARTEFACTS` and return (rows, missing).
`write_csv` /
`write_markdown`
               The index itself, and a human-readable summary grouped by
               derivable flag.
`main`         CLI surface: runs the command check, builds the index, prints
               the per-flag counts, writes both files unless `--check`, and
               exits non-zero if anything is missing or any command is bad.

Non-obvious implementation details
----------------------------------
* Missing artefacts are reported and set a non-zero exit status, so a step that
  reported success while producing nothing is still caught here.
* mtimes are recorded in UTC with second resolution. They are the only
  ordering evidence available for a gitignored tree, and the one real use is
  catching a figure older than the CSV it reads.
* Figures are indexed as a glob over `figures/publication/`, so a stem added
  or removed shows up as a row count change rather than needing a code edit.
* The index is written INTO `resources/output/`, which means running the
  script changes the tree it indexes. It excludes its own output for that
  reason.
* `check_commands` runs before any file is touched, so a malformed regeneration
  command is reported without first checksumming the whole tree.
* Entries recorded as inputs rather than outputs (the predictions CSVs, the
  per-slice curves, the KL and generation result CSVs) carry the same shape as
  the aggregates: the index is the deposit manifest, so it records what each
  figure read as well as what it wrote.

Examples
--------
    # Write the index for the published archive (the normal invocation)
    python3 src/artefact_index.py

    # Check only -- report what is missing, write nothing, exit 1 if anything is
    python3 src/artefact_index.py --check

    # Compare against an index taken earlier
    python3 src/artefact_index.py --out /tmp/after.csv
    diff <(cut -d, -f1,3 /tmp/before.csv) <(cut -d, -f1,3 /tmp/after.csv)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

#: Repository output root. Everything in `ARTEFACTS` is relative to this.
#: The tree the index covers. `QEFT_OUTPUT_ROOT` points it at an unpacked copy of
#: the data record, which is the only way a reader who has the deposit but not
#: this checkout's `resources/` can run `--check`.
OUTPUT_ROOT = Path(os.environ.get("QEFT_OUTPUT_ROOT") or
                   Path(__file__).resolve().parent.parent / "resources" / "output")

#: Default index location, inside the tree it indexes (and excluded from it).
DEFAULT_OUT = OUTPUT_ROOT / "artefact_index.csv"

#: One entry per artefact the manuscript cites, and per input those artefacts
#: are derived from, so the index doubles as the deposit manifest.
#:   (glob, writer, regeneration command, derivable)
#: `writer` is the file in `src/` that writes it, or a plain-language note when
#: nothing does. Keep the command runnable and copy-pasteable.
ARTEFACTS: list[tuple[str, str, str, str]] = [
    # ---- fine-tuning performance -------------------------------------------
    ("finetuning/finetuning-perfs-last-block.csv",
     "nothing in this repository -- the aggregate Figs 2, 3, S1 and "
     "pub_arm_decomposition read, deposited as a measurement of record",
     "(not derived -- this file IS the record)", "no"),
    ("finetuning/finetuning-perfs.csv",
     "src/_analysis/finetuning_perf_analysis.py (via src/perf_analysis.py)",
     "python3 src/perf_analysis.py --collection-name .", "yes"),
    ("finetuning/checkpoint_manifest.csv", "src/checkpoint_manifest.py",
     "python3 src/checkpoint_manifest.py --collection-name .   "
     "# needs the checkpoint tree", "no"),
    ("finetuning/checkpoint_manifest.md", "src/checkpoint_manifest.py",
     "python3 src/checkpoint_manifest.py --collection-name .   "
     "# needs the checkpoint tree", "no"),
    ("finetuning/*.predictions.csv",
     "src/save_predictions_batch.py -- per-run held-out predictions on the "
     "regression tasks; the only published artefact that stands in for the "
     "checkpoints",
     "python3 src/save_predictions_batch.py --collection-name .   "
     "# needs the checkpoint tree", "no"),

    # ---- top-k ranking metrics ---------------------------------------------
    ("finetuning/topk_summary.csv", "src/topk_analysis.py",
     "python3 src/topk_analysis.py --collection-name .", "yes"),
    ("finetuning/topk_contrasts.csv", "src/topk_analysis.py",
     "python3 src/topk_analysis.py --collection-name .", "yes"),
    ("finetuning/topk_per_run.csv", "src/topk_analysis.py",
     "python3 src/topk_analysis.py --collection-name .", "yes"),
    ("finetuning/topk_summary.md", "src/topk_analysis.py",
     "python3 src/topk_analysis.py --collection-name .", "yes"),

    # ---- training compute --------------------------------------------------
    ("benchmark/compute_benchmark_dgx_spark.csv",
     "NO WRITER. The published full/QLoRA training-compute sweep, 756 rows, "
     "aggregated ad hoc; its per-cell JSONs are not in this tree",
     "(not rebuildable -- this file IS the record)", "no"),
    ("benchmark/lora_compute_decomposition.md", "src/lora_compute_analysis.py",
     "python3 src/lora_compute_analysis.py --collection-name .", "yes"),
    ("benchmark/lora_compute_decomposition.csv", "src/lora_compute_analysis.py",
     "python3 src/lora_compute_analysis.py --collection-name .", "yes"),
    ("benchmark/lora_compute_pooled.csv", "src/lora_compute_analysis.py",
     "python3 src/lora_compute_analysis.py --collection-name .", "yes"),
    ("benchmark/lora_compute_provenance.csv", "src/lora_compute_analysis.py",
     "python3 src/lora_compute_analysis.py --collection-name .", "yes"),
    ("benchmark_lora/benchmark/*.json",
     "src/benchmark.py (378 LoRA cells, the bf16 LoRA arm of the sweep)",
     "(re-measurement only -- needs the DGX Spark, run SOLO)", "no"),

    # ---- generation compute (Fig. 10) --------------------------------------
    ("gen_benchmark_n50/benchmark/gen-benchmark-perfs.csv",
     "src/gen_perf_analysis.py -- the n=50 sweep Fig. 10 reports",
     "python3 src/gen_perf_analysis.py --collection-name gen_benchmark_n50", "yes"),
    ("benchmark/gen-benchmark-perfs.csv",
     "src/gen_perf_analysis.py -- the n=10 sweep. Fig. 10 reports the n=50 "
     "sweep instead; this is the only source for the n=10 measurements",
     "python3 src/gen_perf_analysis.py --collection-name .", "yes"),

    # ---- representation sweep (Figs 4, 5, S2, S3) --------------------------
    ("rep_corrected/rep_analysis/summary/*.npy",
     "src/rep_analysis.py (aggregation step) -- the arrays Figs 4/5/S2/S3 draw, "
     "re-aggregated from the per-slice CSVs without touching a checkpoint",
     "python3 src/rep_analysis.py --collection-name rep_corrected --from-cache",
     "yes"),
    ("rep_corrected/rep_analysis/per_slice/*.csv",
     "src/rep_analysis.py (per-slice step) -- the probe and CKA curves behind "
     "the summary arrays; what --from-cache reads",
     "python3 src/rep_analysis.py --collection-name rep_corrected "
     "--finetuning-collection .   # needs the checkpoint tree", "no"),

    # ---- generation characteristics ----------------------------------------
    ("unconditional/*_results_seed-*.csv",
     "src/generate_eval.py -- per (model, seed, length bin) generation results; "
     "`<model>_results_*` is the two-row full/quantized summary and "
     "`<model>_all_results_*` the per-sequence detail Figs 6 and S4 read",
     "python3 src/generate_eval.py --all-models --collection-name . "
     "--analysis-only   # needs the generated-structure tree", "no"),
    ("unconditional/msa_ablation/msa_ablation_pairs.csv", "src/msa_ablation.py "
     "-- the paired single-sequence/MSA predictions; collected from the Boltz-2 "
     "prediction trees, which are not deposited",
     "python3 src/msa_ablation.py --collection-name .   "
     "# needs the prediction trees", "no"),
    ("unconditional/msa_ablation/subset.csv", "src/msa_ablation.py -- the "
     "stratified 500-sequence sample; fixed, so the pairs table keys to it",
     "python3 src/msa_ablation.py --collection-name .   "
     "# needs the prediction trees", "no"),
    ("unconditional/msa_ablation/msa_ablation_summary.md", "src/msa_ablation.py",
     "python3 src/msa_ablation.py --collection-name . --no-recollect", "yes"),
    ("unconditional/msa_ablation/msa_ablation_population.csv", "src/msa_ablation.py",
     "python3 src/msa_ablation.py --collection-name . --no-recollect", "yes"),
    ("unconditional/msa_ablation/msa_ablation_per_stratum.csv", "src/msa_ablation.py",
     "python3 src/msa_ablation.py --collection-name . --no-recollect", "yes"),
    ("unconditional/msa_depth_per_sequence.csv", "src/msa_analysis.py -- read "
     "from the .a3m alignment files, which are not deposited",
     "python3 src/msa_analysis.py --collection-name .   "
     "# needs the alignment files", "no"),
    ("unconditional/msa_depth_summary.md", "src/msa_analysis.py",
     "python3 src/msa_analysis.py --collection-name . --no-recollect", "yes"),
    ("unconditional/msa_depth_summary.csv", "src/msa_analysis.py",
     "python3 src/msa_analysis.py --collection-name . --no-recollect", "yes"),

    # ---- token-level KL divergence (Fig. 7) --------------------------------
    ("kl_divergence/*.csv",
     "src/kl_analysis.py -- per (model, seed, length bin) teacher-forced KL "
     "against held-out real sequences; the input of every Fig. 7 panel",
     "python3 src/kl_analysis.py --all-models --collection-name .", "partial"),

    # ---- fp16 LoRA replication arm (pub_arm_decomposition) -----------------
    ("lora_arm/finetuning/*-seeds-*.csv",
     "src/finetune.py -- the per-run CSVs of the full-precision LoRA arm",
     "(not derived -- needs the GPU sweep)", "no"),
    ("lora_arm/finetuning/finetuning-perfs.csv",
     "src/_analysis/finetuning_perf_analysis.py (via src/perf_analysis.py)",
     "python3 src/perf_analysis.py --collection-name lora_arm", "yes"),
    ("figures/publication/pub_arm_decomposition*",
     "src/_analysis/figure_publication.py (arm_decomp target) -- rendered from "
     "the lora_arm collection and mirrored to the published set",
     "cd src && python3 -m _analysis.figure_publication "
     "--collection lora_arm --only arm_decomp --mirror", "yes"),

    # ---- figures -----------------------------------------------------------
    ("figures/publication/*.svg",
     "src/_analysis/figure_publication.py for 19 of the 23 stems, plus "
     "topk_analysis.py, msa_ablation.py, msa_analysis.py and "
     "lora_compute_analysis.py for the other four; src/make_all_figures.py runs "
     "all five in dependency order",
     "python3 src/make_all_figures.py --collection .", "yes"),
    ("figures/publication/*.png",
     "src/make_all_figures.py -- the same five writers; every stem is written "
     "as both .svg and .png",
     "python3 src/make_all_figures.py --collection .", "yes"),
    ("figures/publication/compute_tables.md",
     "src/_analysis/figure_publication.py (compute_tables target)",
     "cd src && python3 -m _analysis.figure_publication --collection . --only compute_tables",
     "yes"),

    # ---- manuscript tables -------------------------------------------------
    ("tables/table_*.md",
     "src/manuscript_tables.py -- the hyperparameter, quantization/adapter and "
     "dataset tables, read out of the archived run configs, the model loaders' "
     "source and the dataset classes rather than transcribed by hand",
     "python3 src/manuscript_tables.py --collection-name .", "yes"),
    ("tables/table_*.tex",
     "src/manuscript_tables.py -- the same three tables as `tabular` blocks, "
     "which drop into the manuscript in place of the hand-written ones",
     "python3 src/manuscript_tables.py --collection-name .", "yes"),
]


def sha256(path: Path) -> str:
    """SHA-256 of one file, streamed in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(pattern: str) -> list[Path]:
    """Concrete files for one `ARTEFACTS` glob, sorted. May be empty."""
    if any(ch in pattern for ch in "*?["):
        return sorted(p for p in OUTPUT_ROOT.glob(pattern) if p.is_file())
    p = OUTPUT_ROOT / pattern
    return [p] if p.is_file() else []


#: Flags by which a recorded command names the collection it acts on.
COLLECTION_FLAGS: tuple[str, ...] = ("--collection-name ", "--collection ", "--target ")

#: Entry points that pin their collections as constants in their own source and
#: therefore take no collection flag. Exempt from `check_commands`.
PINNED_COLLECTION_SCRIPTS: frozenset[str] = frozenset()

#: Repository root. Recorded commands name their writer relative to it.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: `python3 src/foo.py ...`: the script a command runs.
_SCRIPT_RE = re.compile(r"\bsrc/[\w./-]+\.py\b")

#: `cd src && python3 -m pkg.mod ...`: the module a command runs. Every such
#: command changes into `src/` first, so the module resolves under `src/`.
_MODULE_RE = re.compile(r"-m\s+([A-Za-z_][\w.]*)")


def command_targets(command: str) -> list[tuple[str, Path]]:
    """(as written, path on disk) for every script and module a command runs."""
    targets = [(script, REPO_ROOT / script) for script in _SCRIPT_RE.findall(command)]
    for module in _MODULE_RE.findall(command):
        path = REPO_ROOT / "src" / (module.replace(".", "/") + ".py")
        targets.append((f"-m {module}", path))
    return targets


def check_commands() -> list[str]:
    """Report entries whose command names no collection, or no writer that exists.

    Two ways a recorded command is wrong on its face:

    * No collection selector. Every analysis entry point resolves an omitted
      collection to a FRESH datetime directory, so the command writes into a new
      empty collection and regenerates nothing -- while appearing to succeed.
    * It names a script or module that is not on disk. A writer that moved, was
      renamed, or lives inside the gitignored data tree leaves the entry naming
      a command that cannot be run, which is cheaper to catch here than by
      running it.

    Notes in parentheses are not commands and are skipped; every other entry
    must name at least one writer.
    """
    problems: list[str] = []
    for pattern, _writer, command, _derivable in ARTEFACTS:
        if command.lstrip().startswith("("):
            continue
        has_selector = (any(flag in command for flag in COLLECTION_FLAGS)
                        or any(s in command for s in PINNED_COLLECTION_SCRIPTS))
        if not has_selector:
            problems.append(f"{pattern}: no collection selector in `{command}`")
        targets = command_targets(command)
        if not targets:
            problems.append(f"{pattern}: no script or module named in `{command}`")
        for written, path in targets:
            if not path.is_file():
                problems.append(f"{pattern}: `{written}` is not on disk "
                                f"(looked for {path})")
    return problems


def build() -> tuple[list[dict], list[str]]:
    """Walk `ARTEFACTS`. Returns (rows, patterns that matched nothing)."""
    rows: list[dict] = []
    missing: list[str] = []
    for pattern, writer, command, derivable in ARTEFACTS:
        found = [p for p in resolve(pattern) if p.resolve() != DEFAULT_OUT.resolve()]
        if not found:
            missing.append(pattern)
            continue
        for p in found:
            st = p.stat()
            rows.append({
                "path": p.relative_to(OUTPUT_ROOT).as_posix(),
                "bytes": st.st_size,
                "sha256": sha256(p),
                "mtime_utc": datetime.fromtimestamp(
                    st.st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "derivable": derivable,
                "writer": writer,
                "command": command,
            })
    return rows, missing


FIELDS = ["path", "bytes", "sha256", "mtime_utc", "derivable", "writer", "command"]


def write_csv(rows: list[dict], out: Path) -> None:
    """The index itself."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def write_markdown(rows: list[dict], missing: list[str], out: Path) -> None:
    """Human-readable summary, grouped by how re-derivable each artefact is."""
    total = sum(r["bytes"] for r in rows)
    lines = [
        "# Artefact index", "",
        f"{len(rows)} files, {total / 1_048_576:.1f} MiB. "
        "`resources/` is gitignored, so this index is its only provenance record.",
        "",
    ]
    if missing:
        lines += ["## MISSING", "",
                  "These are cited by the manuscript and are not on disk:", ""]
        lines += [f"- `{m}`" for m in missing] + [""]
    for flag, title in (
            ("no", "Not re-derivable -- the file IS the record"),
            ("partial", "Partly re-derivable"),
            ("yes", "Re-derivable")):
        group = [r for r in rows if r["derivable"] == flag]
        if not group:
            continue
        lines += [f"## {title} ({len(group)} files)", ""]
        seen: set[str] = set()
        for r in group:
            if r["writer"] in seen:
                continue
            seen.add(r["writer"])
            same = [g for g in group if g["writer"] == r["writer"]]
            lines.append(f"**{r['writer']}**")
            lines.append("")
            lines.append(f"    {r['command']}")
            lines.append("")
            for g in same:
                lines.append(f"- `{g['path']}` — {g['bytes']:,} B, "
                             f"{g['mtime_utc']}, `{g['sha256'][:16]}…`")
            lines.append("")
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"Index CSV path (default {DEFAULT_OUT}).")
    p.add_argument("--check", action="store_true",
                   help="Report only; write nothing.")
    args = p.parse_args()

    bad_commands = check_commands()
    if bad_commands:
        print(f"[index] COMMAND CHECK -- {len(bad_commands)} recorded "
              f"command(s) cannot regenerate what they are recorded against:")
        for problem in bad_commands:
            print(f"   {problem}")

    rows, missing = build()
    total = sum(r["bytes"] for r in rows)
    print(f"[index] {len(rows)} files, {total / 1_048_576:.1f} MiB")
    for flag in ("no", "partial", "yes"):
        n = sum(1 for r in rows if r["derivable"] == flag)
        print(f"[index]   derivable={flag:<8} {n:4d}")

    if missing:
        print(f"\n[index] MISSING -- {len(missing)} pattern(s) matched nothing:")
        for m in missing:
            print(f"   {m}")

    if not args.check:
        write_csv(rows, args.out)
        md = args.out.with_suffix(".md")
        write_markdown(rows, missing, md)
        print(f"\nSaved → {args.out}")
        print(f"Saved → {md}")

    if missing or bad_commands:
        sys.exit(1)


if __name__ == "__main__":
    main()
