"""
Render every published figure, in dependency order, with one command.

The paper's 23 publication stems do not all come from one place: 19 are
registry targets inside `_analysis.figure_publication`, and four are written by
standalone analysis scripts that compute their own inputs first. "Every
publication figure at once" therefore means five processes, which is what this
driver runs:

    step                      stem(s) it must write
    ------------------------  -----------------------------------------------
    msa_analysis.py           uncon_characteristics_msa_depth
    msa_ablation.py           uncon_characteristics_msa_ablation
    topk_analysis.py          ft_perf_topk
    lora_compute_analysis.py  ft_compute_lora_decomposition
    _analysis.figure_publication   the remaining 19

Every stem is written as both `.svg` and `.png` into
`<output root>/<collection>/figures/publication/`; the driver checks all 46
files at the end and exits non-zero if any is absent, so a step that "succeeded"
without producing its figure is still a failure.

Subroutines:
  Step            — one subprocess: its name, argv, and the stems it must write
  STEPS           — the ordered step table; the order IS the dependency order
  publication_dir — `figures/publication/` of a collection
  missing_files   — the `.svg`/`.png` of the given stems that are not on disk
  run_step        — run (or, with --dry-run, print) one step's command
  main            — CLI: run the steps, check the stems, set the exit status

Implementation details:
  - Only one ordering constraint is real: `msa_ablation` draws its stratified
    sample from the per-sequence depth CSV `msa_analysis` writes and exits
    non-zero without it. The other three are independent of each other and of
    the registry; they are listed in a fixed order only so two logs of the same
    run can be diffed.
  - Steps are SUBPROCESSES, not imports. `figure_publication` is a module under
    `_analysis` and the four scripts are top-level, so they do not share one
    import style; each also configures matplotlib at import time. Subprocesses
    also keep a crash inside one step from taking the other four with it. They
    run with `cwd=src/`, which is what puts both import roots on `sys.path`.
  - The two MSA steps are invoked in their re-use modes (`--no-recollect`,
    `--collect-only`). Their collection phases re-read 22,500 alignment files
    and re-fold sequences with Boltz-2 respectively; neither input ships with
    the data deposit, and both phases are reruns of work whose results the
    deposit already carries. Pass `--recollect` to do the full thing anyway.
  - A failing step does not stop the run. The step table is mostly independent,
    so stopping first would hide three results to report one, and the stem
    check at the end reports the real state either way.
  - Rendering into a collection other than `.` writes only inside that
    collection. `pub_arm_decomposition` is a main-text figure that also has a
    copy under the published collection, and `figure_publication` can write
    both from one figure object; that second write is opt-in on both CLIs
    (`--mirror` here, passed through as `--mirror`/`--no-mirror`), because it
    replaces a published artefact from a scratch render.
  - Only `.svg` and `.png` are required of a stem. `uncon_compute_heatmap` is
    additionally written as `.eps`, but that is one target's extra format, not
    part of the contract every figure meets.

Usage:
    # Every published figure, from the deposited archive at the output root
    python3 src/make_all_figures.py --collection .

    # Show the five commands without running anything
    python3 src/make_all_figures.py --collection . --dry-run

    # Re-render into a scratch collection, re-reading the MSA inputs. The
    # published collection is left untouched; add --mirror to also refresh
    # its copy of the main-text decomposition figure.
    python3 src/make_all_figures.py --collection scratch --recollect

    # One step, by name
    python3 src/make_all_figures.py --collection . --only figure_publication

    # Against an unpacked copy of the published data archive
    QEFT_OUTPUT_ROOT=/data/qeft-archive python3 src/make_all_figures.py --collection .
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from _constants.paths import collection_root

#: Directory every step is run from: `_analysis.figure_publication` is a
#: module inside it and the four analysis scripts sit at its top level.
SRC_DIR = Path(__file__).resolve().parent

#: Formats every publication figure is written in and is checked for.
REQUIRED_FORMATS = (".svg", ".png")


@dataclass(frozen=True)
class Step:
    """One subprocess in the render.

    `argv` is the command after the interpreter, with `{collection}` and
    `{mirror_flag}` left to be substituted. `recollect_argv` is the variant
    used by `--recollect`, for the two steps whose default invocation reuses an
    already-collected input. `stems` is what the step must leave in
    `figures/publication/`.
    """

    name: str
    argv: tuple[str, ...]
    stems: tuple[str, ...]
    recollect_argv: tuple[str, ...] = field(default=())

    def command(self, collection: str, recollect: bool = False,
                mirror: bool = False) -> list[str]:
        argv = self.recollect_argv if (recollect and self.recollect_argv) else self.argv
        flag = "--mirror" if mirror else "--no-mirror"
        return [sys.executable,
                *(a.format(collection=collection, mirror_flag=flag) for a in argv)]


STEPS: tuple[Step, ...] = (
    # First: msa_ablation's sample is drawn from the depth CSV this writes.
    Step(
        "msa_analysis",
        ("msa_analysis.py", "--collection-name", "{collection}", "--no-recollect"),
        ("uncon_characteristics_msa_depth",),
        recollect_argv=("msa_analysis.py", "--collection-name", "{collection}"),
    ),
    Step(
        "msa_ablation",
        ("msa_ablation.py", "--collection-name", "{collection}", "--no-recollect"),
        ("uncon_characteristics_msa_ablation",),
        recollect_argv=("msa_ablation.py", "--collection-name", "{collection}"),
    ),
    Step(
        "topk_analysis",
        ("topk_analysis.py", "--collection-name", "{collection}"),
        ("ft_perf_topk",),
    ),
    Step(
        "lora_compute_analysis",
        ("lora_compute_analysis.py", "--collection-name", "{collection}"),
        ("ft_compute_lora_decomposition",),
    ),
    Step(
        "figure_publication",
        ("-m", "_analysis.figure_publication", "--collection", "{collection}",
         "{mirror_flag}"),
        (
            "energy_throughput_by_batch_size",
            "ft_perf_barplots",
            "ft_perf_heatmap",
            "ft_perf_model_size_esm2",
            "ft_rep_base_cka_combined",
            "ft_rep_cka_combined",
            "ft_rep_full_qlora_full_contrast_combined",
            "ft_rep_probe_base_qlora_4panel_combined",
            "memory_speed_percent_diff_heatmap",
            "power_energy_percent_diff_heatmap",
            "pub_arm_decomposition",
            "uncon_characteristics_length_and_ss",
            "uncon_characteristics_profile",
            "uncon_compute_heatmap",
            "uncon_kl_div_combined",
            "uncon_kl_div_kl_vs_entropy",
            "uncon_kl_div_kl_vs_entropy_hexbin_shared",
            "uncon_kl_div_kl_vs_position",
            "uncon_kl_div_length_combined",
        ),
    ),
)

def publication_dir(collection: str) -> Path:
    """`figures/publication/` of `collection`, under the active output root
    (`QEFT_OUTPUT_ROOT`, else `resources/output`). Not created here: a step
    that ran creates it, and its absence is itself the diagnosis."""
    return collection_root(collection) / "figures" / "publication"


def missing_files(collection: str, stems: tuple[str, ...]) -> list[Path]:
    """Every `<stem>.svg` / `<stem>.png` of `stems` that is not on disk."""
    pub = publication_dir(collection)
    return [pub / f"{stem}{ext}"
            for stem in stems for ext in REQUIRED_FORMATS
            if not (pub / f"{stem}{ext}").exists()]


def run_step(step: Step, collection: str, *, recollect: bool, mirror: bool,
             dry_run: bool) -> bool:
    """Run one step and return whether it exited 0 (always True on a dry run).

    The command is printed in the form a reader can paste, including the
    working directory the steps need.
    """
    cmd = step.command(collection, recollect=recollect, mirror=mirror)
    printable = f"cd {shlex.quote(str(SRC_DIR))} && {shlex.join(cmd)}"
    if dry_run:
        print(printable)
        return True

    print(f"\n── {step.name} ──\n{printable}", flush=True)
    code = subprocess.run(cmd, cwd=SRC_DIR).returncode
    if code != 0:
        print(f"  ERROR: {step.name} exited {code}")
    return code == 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render every published figure, in dependency order.")
    parser.add_argument("--collection", default=".",
                        help="Collection under the output root. Default '.', "
                             "the published archive at the root itself.")
    parser.add_argument("--only", default=None,
                        help="Comma-separated subset of: "
                             + ",".join(s.name for s in STEPS))
    parser.add_argument("--recollect", action="store_true",
                        help="Let the two MSA steps rebuild their inputs "
                             "(re-reads every alignment; re-folds with "
                             "Boltz-2) instead of reusing the collected CSVs.")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Let the main-text figures that have a published "
                             "copy (currently pub_arm_decomposition) also be "
                             "written into collection '.' when --collection "
                             "names another one. Off by default, so a render "
                             "into a scratch collection stays inside it.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands that would run, and the "
                             "figures that are missing now, without running "
                             "anything.")
    args = parser.parse_args()

    steps = STEPS
    if args.only:
        wanted = [n.strip() for n in args.only.split(",")]
        by_name = {s.name: s for s in STEPS}
        unknown = [n for n in wanted if n not in by_name]
        if unknown:
            parser.error(f"unknown step(s): {', '.join(unknown)}. "
                         f"Choose from: {', '.join(by_name)}")
        steps = tuple(by_name[n] for n in wanted)

    stems = tuple(stem for step in steps for stem in step.stems)
    print(f"Collection: {args.collection}")
    print(f"Figures:    {publication_dir(args.collection)}")
    print(f"Steps:      {', '.join(s.name for s in steps)} "
          f"({len(stems)} stem(s))\n")

    failed = [s.name for s in steps
              if not run_step(s, args.collection, recollect=args.recollect,
                              mirror=args.mirror, dry_run=args.dry_run)]

    missing = missing_files(args.collection, stems)
    print(f"\n{len(stems) * len(REQUIRED_FORMATS) - len(missing)} of "
          f"{len(stems) * len(REQUIRED_FORMATS)} expected file(s) present in "
          f"{publication_dir(args.collection)}")
    for path in missing:
        print(f"  MISSING {path.name}")
    for name in failed:
        print(f"  FAILED  {name}")

    if args.dry_run:
        # A dry run reports the state it found; it has not tried to change it,
        # so missing figures are not an error.
        print("\nDry run: nothing was executed.")
        return
    if failed or missing:
        sys.exit(1)
    print("\nDone. Every expected figure is present.")


if __name__ == "__main__":
    main()
