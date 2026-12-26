"""
Top-level entry point for finetuning performance analysis.

Aggregates per-(model, dataset, method, seed) finetuning results into
`<collection>/finetuning/finetuning-perfs.csv`, then renders the publication
figures under `<collection>/figures/ft_perf/`:

  - ft_perf_heatmap.png
  - ft_perf_barplots.png
  - ft_perf_model_size_performance_all_datasets.png
  - ft_perf_model_size_performance_per_dataset.png

Default behaviour: every model in `run_defaults.ALL_MODELS` and every dataset in
`run_defaults.DATASET_NAMES`. Narrow the run with --models / --datasets / --only.

`finetuning-perfs-last-block.csv`, the aggregate Figs. 2, 3, S1 and
`pub_arm_decomposition` read, is a deposited measurement of record. This script
does not write it.

Subroutines
-----------
`main`  CLI surface and the only subroutine: resolves the collection name and
        hands the model/dataset/figure selection to
        `_analysis.finetuning_perf_analysis.run_perf_analysis`, which does the
        aggregation and the drawing. `--no-rebuild-csv` passes
        `rebuild_csv=False`, so the figures are drawn from the CSV on disk.

Examples
--------
# Full pipeline against the deposited collection
python src/perf_analysis.py --collection-name .

# Just the heatmap
python src/perf_analysis.py --collection-name . --only heatmap

# Subset of models (rest of the CSV is left alone)
python src/perf_analysis.py --collection-name . --models esm2_t6_8m esm2_t12_35m

# Skip the CSV rebuild (use whatever's already on disk)
python src/perf_analysis.py --collection-name . --no-rebuild-csv
"""


import argparse

from _analysis.finetuning_perf_analysis import (
    PERF_DATASETS,
    PERF_MODELS,
    run_perf_analysis,
)
from _constants.run_defaults import resolve_collection_name


def main() -> None:
    p = argparse.ArgumentParser(description="Finetuning performance analysis driver.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder under resources/output/. Default: fresh datetime.")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"Models to include. Default: all ({len(PERF_MODELS)} models).")
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Datasets to include. Default: all ({len(PERF_DATASETS)} datasets).")
    p.add_argument("--only", default=None,
                   choices=["heatmap", "barplot", "scatter_all", "scatter_per_dataset"],
                   help="Run only one figure type (default: all).")
    p.add_argument("--no-rebuild-csv", action="store_true",
                   help="Skip rebuilding finetuning-perfs.csv; use whatever's on disk.")

    args = p.parse_args()

    collection_name = resolve_collection_name(args.collection_name)
    print(f"[perf_analysis] Collection: {collection_name}")

    run_perf_analysis(
        collection_name=collection_name,
        models=args.models,
        datasets=args.datasets,
        only=args.only,
        rebuild_csv=not args.no_rebuild_csv,
    )


if __name__ == "__main__":
    main()
