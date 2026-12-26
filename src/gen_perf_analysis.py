"""
Top-level entry point for the unconditional-generation compute-benchmark analysis.

Aggregates per-(model, method, seed) generation-benchmark JSONs into
`<collection>/benchmark/gen-benchmark-perfs.csv`, then renders the heatmap
under `<collection>/figures/uncon_compute/`:

  - uncon_compute_heatmap.png / .svg / .eps

Default behaviour: every model in `run_defaults.GENERATIVE_MODELS` and every
seed in `run_defaults.SEEDS`. Narrow with --models / --seeds.

Subroutines
-----------
`main`  CLI surface and the only subroutine: resolves the collection name and
        hands the model/seed selection to
        `_analysis.gen_benchmark_analysis.run_gen_perf_analysis`, which does
        the aggregation and the drawing. `--no-rebuild-csv` passes
        `rebuild_csv=False`, so the heatmap is drawn from the CSV on disk.

Examples
--------
# Full pipeline against the published generation-benchmark collection
python src/gen_perf_analysis.py --collection-name gen_benchmark_n50

# Subset of models
python src/gen_perf_analysis.py --collection-name gen_benchmark_n50 --models prollama protgpt2

# Skip CSV rebuild (use whatever's already on disk)
python src/gen_perf_analysis.py --collection-name gen_benchmark_n50 --no-rebuild-csv
"""

import argparse

from _analysis.gen_benchmark_analysis import run_gen_perf_analysis
from _constants.run_defaults import GENERATIVE_MODELS, SEEDS, resolve_collection_name


def main() -> None:
    p = argparse.ArgumentParser(description="Generation-benchmark analysis driver.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder under resources/output/. Default: fresh datetime.")
    p.add_argument("--models", nargs="+", default=None, choices=GENERATIVE_MODELS,
                   help=f"Models to include. Default: all ({len(GENERATIVE_MODELS)} models).")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Seeds to include. Default: {list(SEEDS)}.")
    p.add_argument("--no-rebuild-csv", action="store_true",
                   help="Skip rebuilding gen-benchmark-perfs.csv; use whatever's on disk.")
    args = p.parse_args()

    collection_name = resolve_collection_name(args.collection_name)
    print(f"[gen_perf_analysis] Collection: {collection_name}")

    run_gen_perf_analysis(
        collection_name=collection_name,
        models=args.models,
        seeds=args.seeds,
        rebuild_csv=not args.no_rebuild_csv,
    )


if __name__ == "__main__":
    main()
