"""
Token-level KL divergence analysis between full-precision and quantized models.

Overview
--------
Measures how much 4-bit quantization shifts a causal protein language model's
next-token probability distributions, using teacher-forced evaluation on a
held-out set of real Swiss-Prot sequences.  Only autoregressive (causal) models
are supported: ProLlama, ProtGPT2, ProGen2, and ProteinGLM.  ESM3 is excluded
because it uses masked iterative generation rather than left-to-right token
prediction.

How it works
------------
1. Dataset preparation
   A held-out evaluation set is sampled from UniProt Swiss-Prot (the curated,
   manually reviewed portion of UniProt), filtered to canonical amino acids,
   and binned by sequence length (100–150, 150–200, 200–300 aa).  N sequences
   per bin (default 500) are sampled with a fixed seed and cached to disk so
   the same sequences are reused across runs.  The dataset is kept independent
   of any sequences used for model training.

2. Teacher-forced forward passes
   For each sequence, both the full-precision and quantized model predict a
   probability distribution over the vocabulary at every token position, with
   the ground-truth token provided as context at each step (i.e. the model
   never generates — it is only asked to score the real sequence).  This
   isolates the model's internal probability estimates from any compounding
   sampling noise.

   To avoid holding both models in VRAM simultaneously (which would exhaust
   GPU memory), two sequential passes are performed:
     Pass 1 — full-precision model collects logits for all pending bins and
              stores them on CPU as float16.
     Pass 2 — quantized model runs the same sequences, loads the stored
              full-precision logits back per-sequence, and computes KL.

3. KL divergence computation
   At each token position i, both models produce a probability distribution
   over the amino-acid vocabulary.  The divergence is measured as:

       KL(P_full || P_quant)_i = Σ_v P_full(v|context) · log[ P_full(v) / P_quant(v) ]

   This is the extra bits (nats) required to encode the full-precision
   model's preferred tokens using the quantized model's distribution.  It is
   asymmetric: a large value means P_quant assigns low probability to tokens
   that P_full considers likely — i.e. the quantized model is confidently
   wrong relative to the full-precision baseline.

   The entropy of P_full is also recorded at each position:

       H(P_full)_i = -Σ_v P_full(v) · log P_full(v)

   Entropy captures the inherent uncertainty in the prediction independent of
   quantization, providing a normalization reference.

4. Results
   Per-token KL and entropy values are stored in flat CSVs with sequence index,
   position, and normalized position (position / sequence_length).  Mean KL and
   mean entropy are printed per bin.

What the results mean
---------------------
KL divergence is a direct measure of how differently the quantized model
"thinks" about every step of protein sequence generation:

  - KL ≈ 0: the quantized model's token probabilities are nearly identical
    to the full-precision model's at this position — quantization has not
    changed the model's predictions here.

  - KL > 0: the quantized model has shifted probability mass away from the
    tokens the full-precision model favors.  Larger values mean a larger shift.

  - KL relative to entropy: if KL ≫ H(P_full), the shift is large compared
    to the inherent uncertainty of the prediction.  If KL ≪ H(P_full), the
    shift is small compared to what the model was already uncertain about —
    likely benign in practice.

  - Position patterns: KL that grows toward the end of sequences could
    indicate error accumulation effects even under teacher forcing (e.g. the
    quantized model has corrupted weight patterns that affect long-range
    context representations).  Uniform KL across positions suggests a global
    shift in the probability distributions rather than a position-specific one.

  - Bin differences: higher KL for longer sequences may indicate that the
    quantized model struggles more with longer-range dependencies.

Subroutines
-----------
`get_model_class`      Factory mapping a model name to its causal-model
                       wrapper (ProLlama, ProtGPT2, ProGen2, ProteinGLM);
                       raises for any other name.
`_kl_csv_path`         The per-(model, seed, length bin) CSV path, the one
                       definition both the resume check and the writer use.
`_all_bins_complete`   Resume predicate: True when every bin CSV for one
                       (model, seed) already exists, so that pair is skipped.
`__main__` block       CLI surface: prepares the dataset, runs the two passes
                       per (model, seed), writes the CSVs and then generates
                       the figures. Figure generation always runs, including
                       under `--analysis-only`.

Implementation details
----------------------
- The two models are never resident together: the full-precision pass runs to
  completion and its model is freed (`gc.collect`, `empty_cache`,
  `ipc_collect`) before the quantized model is loaded, because both copies of
  a multi-billion-parameter model do not fit in VRAM.
- Pass 1 stages its logits on CPU as float16. That keeps the staged tensors
  off the GPU for the whole of pass 2 and halves their size; KL is computed
  from them in pass 2 for the same sequences, in the same order.
- Resume granularity is one (model, seed, length bin) CSV. A (model, seed)
  whose bins are all present is skipped entirely, and an interrupted pair
  re-runs only its missing bins (`pending_bins`).
- The evaluation set is sampled once with a fixed seed and cached by
  `prepare_kl_dataset`, so every model and seed scores the same sequences;
  `set_seed(seed)` before each pair's passes governs model-side
  nondeterminism only.

Figures produced (under <output_dir>/figures/)
----------------------------------------------
Main (<output_dir>/figures/main/)
  fig2_kl_vs_entropy.png
      Mean KL(P_full || P_quant) as a function of the full model's reference
      entropy bin.  Tokens where the full model is highly confident (low
      entropy) but KL is nonetheless large are the "confidently wrong" failure
      mode.  Tokens at high entropy have intrinsic uncertainty so moderate KL
      there is less harmful.

  fig3_kl_vs_position.png
      Mean KL as a function of normalized sequence position (0 = start,
      1 = end), aggregated across sequences and seeds.  A flat line indicates
      uniform degradation; a rising line toward the end suggests the quantized
      model progressively diverges as it processes longer contexts.

Supporting (<output_dir>/figures/supporting/)
  fig7_kl_ecdf.png
      ECDF of per-token KL on a log x-axis, one line per model.  Reveals
      whether damage is distributed broadly (shallow curve) or concentrated in
      a small tail of catastrophic tokens (steep rise + long tail).

  fig8_kl_vs_entropy_hexbin.png
      2D density (hexbin) of (entropy, KL) per model with the conditional
      mean E[KL | entropy] overlaid.  Shows the full joint distribution that
      fig2 collapses, making the upper-left "confidently wrong" region
      explicit.

  fig9_kl_by_length_bin.png
      Mean KL by sequence-length bin (100-150, 150-200, 200-300 aa), grouped
      per model, with seed min–max error bars.  Tests whether longer
      sequences incur larger divergence.

  fig10_kl_vs_position_by_length.png
      Grid of KL-vs-position curves with rows = models and columns = length
      bins.  Isolates position × length interactions that pooling across
      length bins would obscure (e.g., end-of-sequence drift confined to long
      sequences).

Sample run commands (from project root)
---------------------------------------
# Full KL pipeline — single model, 3 seeds, 500 sequences/bin:
#   python src/kl_analysis.py -mn prollama -s 4 20 11235
#
# All causal models sequentially:
#   python src/kl_analysis.py --all-models -s 4 20 11235
#
# Smaller dataset for a quick test:
#   python src/kl_analysis.py -mn protgpt2 --n-per-bin 100 -s 4
#
# Re-run figures from existing CSVs without recomputing KL:
#   python src/kl_analysis.py --all-models --analysis-only --collection-name 20260405
"""

import argparse
import gc
from pathlib import Path

import torch

from _constants.paths import stage_dir
from _constants.run_defaults import (
    CAUSAL_MODELS,
    DEFAULT_KL_N_PER_BIN,
    SEEDS,
    resolve_collection_name,
)
from _generate.kl_dataset import prepare_kl_dataset, LENGTH_BINS
from _generate.kl_divergence import (
    CausalModel,
    collect_logits_for_sequences,
    compute_kl_from_logit_lists,
    save_kl_results,
)
from _analysis.kl_analysis_figures import generate_kl_figures
from _models.prot_model import ModelMethod, Task
from _utils.deterministic import set_seed


def get_model_class(model_name: str) -> CausalModel:
    """Factory for causal model classes."""
    if model_name == "prollama":
        from _models.prollama import ProLlama
        return ProLlama()
    elif model_name == "protgpt2":
        from _models.protgpt2 import ProtGPT2
        return ProtGPT2()
    elif model_name == "progen2":
        from _models.progen2 import ProGen2
        return ProGen2()
    elif model_name == "proteinglm":
        from _models.proteinglm import ProteinGLM
        return ProteinGLM()
    else:
        raise ValueError(f"Invalid model name for KL analysis: {model_name}")


def _kl_csv_path(output_dir: Path, model_name: str, seed: int, bin_label: str) -> Path:
    return output_dir / f"{model_name}_kl_seed-{seed}_bin-{bin_label}.csv"


def _all_bins_complete(output_dir: Path, model_name: str, seed: int, bin_labels: list[str]) -> bool:
    """Return True if every (model, seed, bin) CSV already exists."""
    return all(_kl_csv_path(output_dir, model_name, seed, b).exists() for b in bin_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Token-level KL divergence analysis (teacher-forced on held-out real proteins)"
    )
    parser.add_argument(
        "-mn", "--model-name",
        type=str,
        choices=CAUSAL_MODELS,
        help="Causal model to evaluate (ESM3 excluded — not autoregressive)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run all causal models sequentially",
    )
    parser.add_argument(
        "-s", "--seeds",
        type=int,
        nargs="+",
        action="extend",
        help="Random seed(s) (default: 4 20 11235)",
    )
    parser.add_argument(
        "--n-per-bin",
        type=int,
        default=DEFAULT_KL_N_PER_BIN,
        help=f"Number of held-out sequences per length bin (default: {DEFAULT_KL_N_PER_BIN})",
    )
    parser.add_argument(
        "--collection-name",
        type=str.lower,
        default=None,
        help="Collection folder under resources/output/ (default: fresh datetime string).",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Skip KL computation, regenerate figures from saved CSVs",
    )

    args = parser.parse_args()

    if not args.model_name and not args.all_models and not args.analysis_only:
        parser.error("Either -mn/--model-name or --all-models is required (unless --analysis-only)")

    model_names = CAUSAL_MODELS if args.all_models else (
        [args.model_name] if args.model_name else CAUSAL_MODELS
    )
    seeds = args.seeds or list(SEEDS)
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[kl_analysis] Collection: {collection_name}")

    output_dir = stage_dir("kl_divergence", collection_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.analysis_only:
        # Prepare held-out dataset (cached after first download)
        dataset = prepare_kl_dataset(n_per_bin=args.n_per_bin)
        bin_labels = list(dataset.keys())

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for model_name in model_names:
            print(f"\n{'='*60}")
            print(f"Model: {model_name}")
            print(f"{'='*60}")

            for seed in seeds:
                print(f"\n--- Seed: {seed} ---")

                # Skip if all CSVs for this (model, seed) already exist
                if _all_bins_complete(output_dir, model_name, seed, bin_labels):
                    print(f"All bins already complete for {model_name} seed={seed}, skipping.")
                    continue

                set_seed(seed)

                pending_bins = {
                    label: seqs for label, seqs in dataset.items()
                    if not _kl_csv_path(output_dir, model_name, seed, label).exists()
                }

                # --- Pass 1: full-precision model → collect logits on CPU ---
                print(f"\n  Pass 1 (full model): collecting logits for {len(pending_bins)} bin(s)")
                model_class = get_model_class(model_name)
                model_class.init_model(Task.CAUSAL, ModelMethod.FULL)
                full_model = model_class._model

                full_logits: dict[str, list] = {}
                for bin_label, sequences in pending_bins.items():
                    print(f"\n  Bin {bin_label}: {len(sequences)} sequences")
                    full_logits[bin_label] = collect_logits_for_sequences(
                        model_class, full_model, sequences, device,
                        label=f"{bin_label} full",
                    )

                del full_model, model_class._model
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

                # --- Pass 2: quantized model → compute KL using cached logits ---
                print(f"\n  Pass 2 (quantized model): computing KL divergence")
                q_model_class = get_model_class(model_name)
                q_model_class.init_model(Task.CAUSAL, ModelMethod.Q)
                quant_model = q_model_class._model

                for bin_label, sequences in pending_bins.items():
                    result = compute_kl_from_logit_lists(
                        q_model_class, quant_model, sequences,
                        full_logits[bin_label], bin_label, seed, device,
                    )
                    save_kl_results(result, output_dir)
                    print(f"  Bin {bin_label} — Mean KL: {result.mean_kl:.6f}, Mean Entropy: {result.mean_entropy:.4f}")

                del quant_model, q_model_class._model
                del full_logits
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    # Generate figures (always runs)
    print(f"\nGenerating KL figures...")
    generate_kl_figures(output_dir, model_names, seeds, collection_name)
    print("Done.")
