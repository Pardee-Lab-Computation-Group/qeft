"""
Benchmark entry point for a single (model, method, seed) generation cell.

One run writes one JSON at:
    {OUTPUT_PATH}/{collection_name}/benchmark/gen_{model}_{method}_seed{S}.json

Co-located with the finetune-benchmark JSONs (which use the
`<model>_<method>_bs<N>_seed<S>.json` pattern); the `gen_` prefix here lets
downstream aggregators pick the right ones.

See `src/_benchmark/gen_runner.py` for the full schema and per-model notes.

--------------------------------------------------------------------------------
HOW IT WORKS
--------------------------------------------------------------------------------

A run is a *measurement window* around `n_measured_seqs` generate() calls. The
cell loads one model in one precision, runs `n_warmup_seqs` untimed calls so
caches/JIT settle, then opens the window and measures total elapsed time, AAs
emitted (and tokens emitted for HF models), peak/steady GPU memory, and
trapezoidal NVML power.

Generation has no Trainer and no DataLoader, and ESM3 is not on the HF path,
so this uses its own runner (`_benchmark/gen_runner.py`) rather than the
Trainer step loop driven by `benchmark.py`.

--------------------------------------------------------------------------------
WHY aa_per_s, NOT tokens_per_s
--------------------------------------------------------------------------------

ESM3's generate() runs `num_steps` full forward passes against a fixed-length
masked scaffold — its "tokens generated" metric isn't comparable to a left-to-
right autoregressive model's. The four HF models also disagree among
themselves on what one token is (BPE in ProGen2 / ProteinGLM packs multiple
amino acids per token). AA per second normalises both away. tokens_per_s is
still recorded for the four HF models as a per-model diagnostic.

Defaults: 2 warmup sequences, 10 measured sequences, max_new_tokens=200,
sample period 0.2 s. Sample size is set so even the slowest 7B-param model
finishes a cell in a few minutes; raise --n-measured-seqs to dampen noise.

--------------------------------------------------------------------------------
SUBROUTINES
--------------------------------------------------------------------------------

_parse_args   CLI surface. Model, method and seed are required; the window
              parameters default to `_constants/run_defaults.py`.
main          Resolves the collection name and measures the one cell through
              `_benchmark.gen_runner.run_one`.

--------------------------------------------------------------------------------
EXAMPLES
--------------------------------------------------------------------------------

    # One smoke cell. Raise --n-measured-seqs to dampen per-sequence noise.
    python3 src/gen_benchmark.py -mn protgpt2 -m full -s 4 -cn smoke
"""

import argparse

from _benchmark.gen_runner import run_one
from _constants.run_defaults import (
    GEN_BENCHMARK_MAX_NEW_TOKENS,
    GEN_BENCHMARK_METHODS,
    GEN_BENCHMARK_N_MEASURED_SEQS,
    GEN_BENCHMARK_N_WARMUP_SEQS,
    GEN_BENCHMARK_SAMPLE_PERIOD_S,
    GENERATIVE_MODELS,
    resolve_collection_name,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("-mn", "--model-name", type=str.lower, required=True,
                   choices=GENERATIVE_MODELS)
    p.add_argument("-m", "--method", type=str.lower, required=True,
                   choices=GEN_BENCHMARK_METHODS)
    p.add_argument("-s", "--seed", type=int, required=True)
    p.add_argument("-cn", "--collection-name", type=str, default=None,
                   help="Collection folder under resources/output/. Default: fresh datetime.")
    p.add_argument("--n-warmup-seqs", type=int, default=GEN_BENCHMARK_N_WARMUP_SEQS)
    p.add_argument("--n-measured-seqs", type=int, default=GEN_BENCHMARK_N_MEASURED_SEQS)
    p.add_argument("--max-new-tokens", type=int, default=GEN_BENCHMARK_MAX_NEW_TOKENS)
    p.add_argument("--sample-period-s", type=float, default=GEN_BENCHMARK_SAMPLE_PERIOD_S)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[gen_benchmark] Collection: {collection_name}")
    run_one(
        model_name=args.model_name,
        method=args.method,
        seed=args.seed,
        collection_name=collection_name,
        n_warmup_seqs=args.n_warmup_seqs,
        n_measured_seqs=args.n_measured_seqs,
        max_new_tokens=args.max_new_tokens,
        sample_period_s=args.sample_period_s,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
