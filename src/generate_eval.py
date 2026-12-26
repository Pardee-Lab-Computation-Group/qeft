"""
Unconditional generation evaluation pipeline.

Overview
--------
Evaluates the impact of 4-bit quantization on the quality of protein sequences
generated unconditionally by autoregressive protein language models (ProLlama,
ProtGPT2, ProGen2, ProteinGLM) and ESM3. For each model, sequences are generated
from both the full-precision and quantized variants, then passed through a battery
of independent structural and biophysical assessors.

How it works
------------
1. Generation
   Both the full-precision and quantized versions of a model are loaded
   sequentially (not simultaneously, to stay within VRAM limits).  Each
   generates N unconditional sequences within a requested amino-acid length
   bin (default bins: 100–150, 150–200, 200–300 aa).  Sequences that fall
   outside the target range are discarded and regeneration is attempted until
   the quota is filled.  Existing sequence files are reused across runs so
   interrupted jobs resume from where they left off.

2. Structure prediction (Boltz2)
   Each sequence is folded independently using Boltz2 with a locally precomputed
   MSA (colabfold_search against a local ColabFold database).  Two confidence
   metrics are extracted per structure from Boltz2's output JSON:
     - pLDDT  (complex_plddt, 0–1): per-residue confidence averaged over the
       chain.  Higher values indicate the model is confident in its predicted
       coordinates.
     - pTM    (ptm, 0–1): predicted TM-score, measuring how well the overall
       topology matches a real protein fold.  Values above ~0.5 suggest a
       plausible globular fold.
   Per-residue pLDDT values are also available in the .npz sidecar files.

3. Foldseek homology search
   Each predicted structure is searched against the PDB using foldseek
   (easy-search, 3Di + AA alphabet).  Three metrics are captured:
     - LDDT            : structural overlap with the best PDB hit.
     - Alignment TM-score (alntmscore): template-modelling score of the alignment.
     - Probability (prob): foldseek's estimated probability that the hit is a
       true structural homologue.
   The pass rate is the fraction of sequences that returned any foldseek hit
   (i.e., have detectable structural similarity to a known PDB entry).

4. Secondary structure (s4pred)
   s4pred predicts 3-class secondary structure (helix / sheet / coil) directly
   from sequence.  The fraction of residues in each class is recorded.

5. Disorder prediction (AIUPred)
   AIUPred assigns a per-residue disorder probability.  The mean is taken per
   sequence and then averaged across the batch.

What the results mean
---------------------
Quantization degrades generation quality when the quantized model's outputs
show lower structural plausibility than the full-precision baseline:
  - Lower pLDDT / pTM → the model produces sequences that cannot be confidently
    folded into any single structure (likely disordered or non-protein-like).
  - Lower foldseek pass rate or probability → the generated structures have no
    detectable homologue in the PDB, suggesting they lack real protein-like
    geometry even if folded.
  - Higher disorder, lower helix/sheet fractions → sequences that are more
    unstructured, which may indicate the model has lost the ability to encode
    structural biases learned during pretraining.

If full and quantized results are nearly identical across seeds and bins, the
quantization scheme preserves generation quality. Divergence that grows with
sequence length (visible in the length-bin breakout) can flag specific failure
modes of the quantization, e.g. accumulation of token prediction errors.

Subroutines
-----------
`get_model_classes`          Factory returning the (full, quantized) pair of
                             wrapper instances for one model name; raises for
                             any other name.
`parse_length_bins`          Turns the flat `--length-bins` integers into
                             (low, high) pairs, rejecting an odd count or a
                             non-increasing bin.
`_gpu_count`                 Visible CUDA device count, 0 when torch or CUDA
                             is unavailable.
`_launch_worker_subprocess`  Spawns one generation-only child pinned to a
                             single GPU.
`run_generation`             Per model, seed and length bin, runs
                             `compare_generation` for the full and quantized
                             arms.
`run_analysis_only`          Rebuilds every figure from the CSVs already on
                             disk.
`__main__` block             CLI surface, GPU split and the single analysis
                             pass that follows generation.

Implementation details
----------------------
- The two arms of a model are loaded sequentially, never together, so VRAM
  only ever holds one copy.
- Dual-GPU parallelism is used only when more than one model is requested, at
  least two GPUs are visible and `--no-parallel` is not set. Models are split
  round-robin across GPU 0 and GPU 1, so wall time is roughly balanced
  whichever models land where.
- A worker is pinned by setting `CUDA_VISIBLE_DEVICES` in the child's OS
  environment before the interpreter starts, so imports that initialise a CUDA
  context (bitsandbytes), and the `colabfold_search` and `boltz` subprocesses
  the worker spawns, all see the one assigned GPU.
- Workers run with `--no-parallel --skip-analysis` and so only generate; the
  parent waits for both, fails the run if either exits non-zero, and then
  performs the analysis once itself. `--skip-analysis` is the internal flag
  that enforces that (suppressed from `--help`).
- Generation resumes by default: existing sequence files are reused and only
  the shortfall to `n_seqs_per_bin` is generated. `--clean` discards them and
  regenerates.
- `--analysis-only` skips generation entirely and is the only mode that needs
  no model and no GPU.

Figures produced (under <output_dir>/figures/)
----------------------------------------------
main/fig1_radar.png
    Radar (spider) plot: six structural-quality axes (Foldseek Pass Rate, LDDT,
    Align Score, Homology Probability, Boltz2 pLDDT, Boltz2 pTM).  One subplot
    per model.  Solid line = full-precision mean across seeds; dashed line =
    quantized mean.  Shaded band = seed min–max range.  A tighter quantized
    polygon relative to the full-precision polygon indicates quality loss.

main/fig1_radar_extended.png
    Same radar but with four additional axes: Disorder Probability, Helix
    Content, Sheet Content, Coil Content, giving a complete biophysical picture.

supporting/fig4_metric_uncertainty.png
    Point-range plots (mean ± seed range) for every metric, one panel per
    metric, models on the x-axis.  Reveals which models and which metrics are
    most affected by quantization, and how consistent the effect is across seeds.

supporting/fig5_length_bins.png
    Small-multiples bar chart of structural metrics broken out by length bin
    (100–150, 150–200, 200–300 aa).  Useful for detecting whether quality
    degradation scales with sequence length.

supporting/fig6_ss_disorder.png
    Horizontal grouped bar chart of secondary structure fractions and mean
    disorder probability per model and condition.  Complements the structural
    quality figures with a sequence-level biophysical perspective.

Sample run commands (from project root)
---------------------------------------
# Full pipeline — single model, 3 seeds, 250 sequences/bin:
#   python src/generate_eval.py -mn prollama -s 4 20 11235
#
# Two specific models (repeatable -mn flag):
#   python src/generate_eval.py -mn prollama -mn protgpt2 -s 4 20 11235
#
# All models — automatically split across 2 GPUs if available:
#   python src/generate_eval.py --all-models -s 4 20 11235
#
# Skip Boltz2 structure prediction (faster, sequence-level metrics only):
#   python src/generate_eval.py -mn prollama -s 4 --skip-structure
#
# Force single-GPU sequential execution:
#   python src/generate_eval.py --all-models -s 4 20 11235 --no-parallel
#
# Re-run figures from existing CSVs without regenerating sequences:
#   python src/generate_eval.py --all-models --analysis-only --collection-name 20260405
"""

import argparse
import os
import subprocess
import sys

from _models.prot_model import ModelMethod, Task
from _generate.generate import compare_generation
from _utils.deterministic import set_seed
from _constants.paths import stage_dir
from _constants.run_defaults import (
    DEFAULT_LENGTH_BINS,
    DEFAULT_N_SEQS_PER_BIN,
    GENERATIVE_MODELS,
    SEEDS,
    resolve_collection_name,
)

ALL_MODEL_NAMES = GENERATIVE_MODELS


def get_model_classes(model_name: str):
    """Return (model_class, q_model_class) for the given model name."""
    if model_name == "prollama":
        from _models.prollama import ProLlama
        return ProLlama(), ProLlama()
    elif model_name == "protgpt2":
        from _models.protgpt2 import ProtGPT2
        return ProtGPT2(), ProtGPT2()
    elif model_name == "esm3":
        from _models.esm3 import ESM3
        return ESM3(), ESM3()
    elif model_name == "progen2":
        from _models.progen2 import ProGen2
        return ProGen2(), ProGen2()
    elif model_name == "proteinglm":
        from _models.proteinglm import ProteinGLM
        return ProteinGLM(), ProteinGLM()
    else:
        raise ValueError(f"Invalid model name {model_name}")


def parse_length_bins(flat_list: list[int]) -> list[tuple[int, int]]:
    """Parse flat list of ints into pairs: [100, 150, 200, 300] -> [(100,150), (200,300)]."""
    if len(flat_list) % 2 != 0:
        raise ValueError(f"--length-bins must have an even number of values, got {len(flat_list)}")
    bins = []
    for i in range(0, len(flat_list), 2):
        lo, hi = flat_list[i], flat_list[i + 1]
        if lo >= hi or lo < 0:
            raise ValueError(f"Invalid length bin ({lo}, {hi})")
        bins.append((lo, hi))
    return bins


def _gpu_count() -> int:
    """Return the number of CUDA GPUs visible to this process."""
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _launch_worker_subprocess(
    gpu_id: int,
    model_names: list[str],
    seeds: list[int],
    n_seqs_per_bin: int,
    length_bins: list[tuple[int, int]],
    collection_name: str,
    skip_structure: bool,
    clean: bool,
) -> subprocess.Popen:
    """Spawn a fresh generate_eval.py process pinned to a single GPU.

    CUDA_VISIBLE_DEVICES is injected into the child OS environment before the
    Python interpreter starts, so every import — including CUDA-aware libraries
    like bitsandbytes that may initialise a CUDA context at import time — sees
    only the assigned GPU.  colabfold_search and boltz subprocesses spawned by
    the worker also inherit this environment and are restricted to the same GPU.

    The worker runs with --no-parallel and --skip-analysis so it only performs
    generation; the main process runs analysis once after both workers finish.
    """
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--no-parallel",
        "--skip-analysis",
        "--collection-name", collection_name,
        "-s", *[str(s) for s in seeds],
        "-ns", str(n_seqs_per_bin),
    ]
    for mn in model_names:
        cmd += ["-mn", mn]
    if length_bins != DEFAULT_LENGTH_BINS:
        cmd += ["--length-bins"] + [str(x) for lo, hi in length_bins for x in (lo, hi)]
    if skip_structure:
        cmd.append("--skip-structure")
    if clean:
        cmd.append("--clean")

    print(f"[GPU {gpu_id}] Launching worker for models: {model_names}")
    return subprocess.Popen(cmd, env=env)


def run_generation(
    model_names: list[str],
    seeds: list[int],
    n_seqs_per_bin: int,
    length_bins: list[tuple[int, int]],
    output_dir: str,
    skip_structure: bool = False,
    clean: bool = False,
):
    """Run the full generation + evaluation pipeline.

    Resumes from existing sequence files by default. Only generates
    the sequences still missing to reach n_seqs_per_bin. Pass clean=True
    to discard existing sequences and regenerate from scratch.
    """
    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        model_class, q_model_class = get_model_classes(model_name)

        for seed in seeds:
            set_seed(seed)
            for lr_low, lr_high in length_bins:
                bin_label = f"{lr_low}-{lr_high}"
                print(f"\n--- Seed {seed}, Bin {bin_label} ---")
                compare_generation(
                    model_class,
                    q_model_class,
                    n_seqs=n_seqs_per_bin,
                    length_range=(lr_low, lr_high),
                    seed=seed,
                    output_dir=output_dir,
                    length_bin_label=bin_label,
                    skip_structure=skip_structure,
                    clean=clean,
                )


def run_analysis_only(
    model_names: list[str],
    seeds: list[int],
    output_dir: str,
    collection_name: str,
):
    """Re-run figures from existing CSV data."""
    from _analysis.gen_analysis import generate_gen_figures
    from pathlib import Path
    generate_gen_figures(Path(output_dir), model_names, seeds, collection_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unconditional generation evaluation pipeline"
    )
    parser.add_argument(
        "-mn", "--model-name",
        type=str,
        choices=ALL_MODEL_NAMES,
        action="append",
        dest="model_names",
        metavar="MODEL",
        help="Model(s) to run — can be repeated: -mn prollama -mn protgpt2",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run all 5 generative models (auto-split across GPUs if 2 are available)",
    )
    parser.add_argument(
        "-ns", "--n-seqs-per-bin",
        type=int,
        default=DEFAULT_N_SEQS_PER_BIN,
        help=f"Number of sequences to generate per length bin (default: {DEFAULT_N_SEQS_PER_BIN})",
    )
    parser.add_argument(
        "--length-bins",
        type=int,
        nargs="+",
        help="Length bin boundaries as pairs (e.g., 100 150 150 200 200 300). Default: 100-150, 150-200, 200-300",
    )
    parser.add_argument(
        "-s", "--seeds",
        type=int,
        nargs="+",
        action="extend",
        help="Random seed(s) for this run (default: 4 20 11235)",
    )
    parser.add_argument(
        "--collection-name",
        type=str.lower,
        help="Collection folder under resources/output/ (default: fresh datetime string).",
        default=None,
    )
    parser.add_argument(
        "--skip-structure",
        action="store_true",
        help="Skip Boltz2 structure prediction (run generation + secondary analysis only)",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Skip generation, re-run analysis and figures from existing CSVs",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Discard existing sequences and regenerate from scratch (default: resume from existing)",
    )
    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Disable dual-GPU parallelism and run all models sequentially on one GPU",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help=argparse.SUPPRESS,  # internal flag used by worker subprocesses
    )

    args = parser.parse_args()

    # Validate model selection
    if not args.model_names and not args.all_models and not args.analysis_only:
        parser.error("Either -mn/--model-name or --all-models is required (unless --analysis-only)")

    model_names = ALL_MODEL_NAMES if args.all_models else (args.model_names or ALL_MODEL_NAMES)
    seeds = args.seeds or list(SEEDS)
    length_bins = parse_length_bins(args.length_bins) if args.length_bins else list(DEFAULT_LENGTH_BINS)
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[generate_eval] Collection: {collection_name}")

    output_dir = str(stage_dir("unconditional", collection_name))
    os.makedirs(output_dir, exist_ok=True)


    if args.analysis_only:
        run_analysis_only(model_names, seeds, output_dir, collection_name)
    else:
        n_gpus = _gpu_count()
        use_parallel = (
            not args.no_parallel
            and n_gpus >= 2
            and len(model_names) > 1
        )

        if use_parallel:
            # Distribute models round-robin across two GPUs so wall time is
            # roughly balanced regardless of which models end up on each GPU.
            gpu0_models = model_names[0::2]
            gpu1_models = model_names[1::2]
            print(f"\nDetected {n_gpus} GPUs — running in parallel:")
            print(f"  GPU 0: {gpu0_models}")
            print(f"  GPU 1: {gpu1_models}")

            workers = [
                _launch_worker_subprocess(0, gpu0_models, seeds, args.n_seqs_per_bin, length_bins, collection_name, args.skip_structure, args.clean),
                _launch_worker_subprocess(1, gpu1_models, seeds, args.n_seqs_per_bin, length_bins, collection_name, args.skip_structure, args.clean),
            ]
            for p in workers:
                p.wait()

            failed = [p for p in workers if p.returncode != 0]
            if failed:
                raise RuntimeError(f"{len(failed)} worker(s) exited with non-zero status — check output above")
        else:
            if n_gpus < 2:
                print(f"\nSingle GPU detected — running sequentially.")
            elif args.no_parallel:
                print(f"\n--no-parallel set — running sequentially.")
            else:
                print(f"\nSingle model requested — no parallelism needed.")
            run_generation(
                model_names, seeds, args.n_seqs_per_bin,
                length_bins, output_dir,
                skip_structure=args.skip_structure,
                clean=args.clean,
            )

        if not args.skip_analysis:
            # Analysis runs once in the main process after all generation is done
            run_analysis_only(model_names, seeds, output_dir, collection_name)
