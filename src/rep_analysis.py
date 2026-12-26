"""
Layerwise representation similarity analysis for finetuning variants.

See `_analysis/rep_analysis.py` for the methodology details. This file is the
top-level driver: it walks every (model, dataset, seed) slice, runs CKA +
kNN-task probes for the three comparison pairs (base/full, base/qlora,
full/qlora), caches one CSV per slice and metric under
`<collection>/rep_analysis/per_slice/`, aggregates those curves into the summary
arrays under `<collection>/rep_analysis/summary/`, and renders the heatmaps under
`<collection>/figures/ft_rep/`.

There are two modes:

* the default **compute** mode, which loads both checkpoints of every slice and
  therefore needs the full fine-tuning tree (504 run directories, ~643 GB); and
* **`--from-cache`**, which re-aggregates and re-renders from the per-slice CSVs
  alone. The CSVs are 1,506 small files, ~1 MB of data (6 MB of blocks), and
  travel with the published archive, so this is the mode a third party uses to
  reproduce the representation figures without the checkpoints. It never
  imports a model or touches a GPU, and it reads and writes different
  collections: `--collection-name` is the cache it reads, `--out-collection`
  the destination, which defaults to a fresh datetime collection so the
  published summaries stay as they are and can be diffed against the
  reproduction.

Subroutines
-----------
`parse_args`
    CLI. `--collection-name` selects the collection written to, and under
    `--from-cache` the one the per-slice CSVs are read from;
    `--out-collection` the destination in that mode; `--finetuning-collection`
    the one checkpoints are read from (compute mode); `--from-cache` selects
    cache mode; `--models/--datasets/--seeds` subset the sweep; `--split-seed`
    overrides the seed of the train/val/test partition.
`_weights_readable`
    True when a run's safetensors can actually be opened. Reads only the file
    header, so the check is immediate even for a sharded 3 B checkpoint.
`_run_name`
    Reconstructs an archived run's directory name from `archived_run_configs`.
`_slice_csvs`
    The six per-slice cache paths (3 CKA + 3 probe) for one (model, dataset,
    seed) cell.
`_checkpoint_preflight`
    Compute mode: every expected run directory must exist and be non-empty.
`_cache_preflight`
    Cache mode: classifies every cell as complete, wholly absent, or partial.
`main`
    Pre-flight, the slice sweep, then CKA and probe heatmap rendering.

Implementation details
----------------------
* **Partial slices are fatal, wholly-absent ones are not.** A cell missing some
  of its six CSVs means a truncated or interrupted cache, and aggregating it
  would silently produce a summary over an unknown n; `--from-cache` names the
  exact files and exits 1. A cell missing all six is the same situation compute
  mode already handles by skipping, and is reported in the same way at the end.
  The published cache has one such cell, `esm2_t36_3b` / `gfp` / seed 11235,
  whose archived full-finetune checkpoint cannot be opened (see
  `_weights_readable`); its curves were never computed and that cell is
  reported at n=2.
* The summary `.npy` files are written by the `render_*` functions in
  `_analysis/rep_analysis.py`, not here; re-aggregation and re-rendering are the
  same operation, which is why `--from-cache` reproduces both.
* **A summary array is rewritten whole, never merged.** Each `render_*` call
  saves one `.npy` per label holding exactly the models in the aggregates of the
  run that produced it, so a run over part of the grid replaces a full-grid
  summary with a partial one wherever it lands. Two things follow: cache mode
  writes to `--out-collection`, a fresh datetime collection unless told
  otherwise; and in either mode a subset run (`--models/--datasets/--seeds`)
  aborts before writing anything when its destination already holds summary
  arrays.
* `trunc_side` is passed to `prepare_dataset_for_training`, so a slice is
  tokenised exactly as it was fine-tuned, as in `_finetune/finetune.py`:
  truncating the other end would feed the model a different subsequence than
  training did and the similarity curves would not describe the trained model.
  It is "right" for every dataset in `DATASET_MAP`.
* Aggregation uses the depth grid of the first slice loaded for a model as the
  reference grid, so slices of one model must share a layer count. They do: the
  grid is a function of the architecture.

Usage
-----
    # Reproduce Figs 4, 5, S2 and S3 from the published per-slice CSVs. No
    # checkpoints, no GPU. The summaries and figures land in a fresh datetime
    # collection, which is what the published ones are compared against.
    python src/rep_analysis.py --from-cache --collection-name rep_corrected

    # Same, restricted to two models, into a named scratch collection. A subset
    # cannot be sent back to rep_corrected: its summary arrays cover the whole
    # model grid and are rewritten whole.
    python src/rep_analysis.py --from-cache --collection-name rep_corrected \
        --out-collection rep_two_models --models esm2_t6_8m esm2_t12_35m

    # Full recompute into a fresh datetime collection, reading the flat
    # published checkpoint archive at resources/output/finetuning/.
    python src/rep_analysis.py --finetuning-collection .

    # Recompute one model from the same published checkpoints into a named
    # scratch collection. A subset must go somewhere that holds no summary
    # arrays yet; the published ones are left untouched and can be compared
    # against.
    python src/rep_analysis.py --collection-name rep_one_model \
        --finetuning-collection . --models esm2_t6_8m
"""

import argparse
import gc
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel

from _models.prot_model import ProtModel

from _analysis.rep_analysis import (
    add_to_dataset_aggregates,
    add_to_model_aggregates,
    load_cached_cka_csv,
    load_cached_probe_csv,
    render_dataset_heatmap,
    render_main_heatmap,
    render_probe_dataset_heatmap,
    render_probe_heatmap,
    run_knn_task_probe,
    run_representation_similarity,
)
from _constants.paths import figures_dir, stage_dir
from _constants.run_defaults import (
    ALL_MODELS,
    DATASET_MAP,
    DATASET_SPLIT_SEED,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    MODEL_BATCH_SIZES,
    MODEL_LEARNING_RATES,
    MODEL_MAP,
    SEEDS,
    resolve_collection_name,
)
from _constants.archived_run_configs import get_run_config
from _finetune.prep import prep_model_and_dataset
from _finetune.processing import prepare_dataset_for_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Representation similarity / kNN probe analysis.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder under resources/output/. Default: fresh datetime.")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"Models to analyse. Default: all ALL_MODELS ({len(ALL_MODELS)}).")
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Datasets. Default: all ({len(DATASET_MAP)}).")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Seeds. Default: {SEEDS}.")
    p.add_argument("--finetuning-collection", type=str.lower, default=None,
                   help="Collection to READ checkpoints from, if different from the "
                        "one written to. Use '.' for the flat archive at "
                        "resources/output/finetuning/. Defaults to --collection-name, "
                        "which is the right thing when a sweep writes where it read.")
    p.add_argument("--split-seed", type=int, default=DATASET_SPLIT_SEED,
                   help="Seed for the train/val/test partition. Defaults to "
                        f"DATASET_SPLIT_SEED ({DATASET_SPLIT_SEED}), the seed the "
                        "models were trained and evaluated under. Override only to "
                        "compare against a different partition.")
    p.add_argument("--out-collection", type=str.lower, default=None,
                   help="With --from-cache: the collection summaries and figures are "
                        "WRITTEN to, when it differs from the one read. Default: a "
                        "fresh datetime collection, so re-aggregating never writes "
                        "over the published summary arrays it just read. Name the read "
                        "collection explicitly to regenerate it in place. Any run over "
                        "part of the grid is refused where summary arrays already "
                        "exist, in this mode and in compute mode alike.")
    p.add_argument("--from-cache", action="store_true",
                   help="Re-aggregate and re-render from the per-slice CSVs already "
                        "under <collection>/rep_analysis/per_slice/, without loading "
                        "any checkpoint. This is how the representation figures are "
                        "reproduced from the published archive, which carries the "
                        "CSVs but not the 643 GB checkpoint tree.")
    return p.parse_args()


def _weights_readable(run_dir) -> bool:
    """True when this run's weights can actually be opened.

    Reads only the safetensors HEADER of each file, so the check is immediate
    even for a sharded 3 B checkpoint, and it catches exactly the failure that
    matters: a file truncated mid-write, whose header no longer covers the
    tensors the index promises.
    """
    from pathlib import Path as _Path
    from safetensors import safe_open as _safe_open
    run_dir = _Path(run_dir)
    if not run_dir.is_dir():
        return False
    single = run_dir / "model.safetensors"
    index = run_dir / "model.safetensors.index.json"
    if single.is_file():
        files = [single]
    elif index.is_file():
        import json as _json
        with index.open() as fh:
            files = [run_dir / s for s in sorted(set(_json.load(fh)["weight_map"].values()))]
    else:
        return False
    for f in files:
        if not f.is_file():
            return False
        try:
            with _safe_open(f, framework="pt"):
                pass
        except Exception:
            return False
    return True


def _run_name(model_name: str, dataset_name: str, method: str, seeds: list[int],
              seed: int) -> str:
    """
    Reconstruct the directory name of an archived fine-tuning run.

    The hyperparameters come from `archived_run_configs` -- i.e. from the
    `training_args.bin` of the runs themselves -- not from `run_defaults`. The
    defaults describe what the code would choose today, which is not evidence of
    what produced the checkpoints on disk; editing a default would otherwise make
    this function look in a directory that never existed. `run_defaults` is kept
    only as a fallback for cells with no archived run; taking it prints a
    warning naming the cell.
    """
    try:
        cfg = get_run_config(model_name, dataset_name, method)
        lr, bs = cfg["learning_rate"], cfg["batch_size"]
        epochs, patience = cfg["epochs"], cfg["patience"]
    except KeyError:
        print(
            f"[run_name] WARNING: no archived config for "
            f"{model_name}/{dataset_name}/{method}; falling back to run_defaults. "
            "If the resulting path is not found, that is why."
        )
        lr = MODEL_LEARNING_RATES[model_name]
        bs = MODEL_BATCH_SIZES[model_name]
        epochs, patience = DEFAULT_EPOCHS, DEFAULT_PATIENCE

    seed_str = "_".join(str(s) for s in seeds)
    return (
        f"{model_name}-{dataset_name}-{method}-e-{epochs}-p-{patience}-"
        f"lr-{lr}-bs-{bs}-seeds-{seed_str}-seed-{seed}"
    )


#: The three CKA comparison pairs, in render order. One source of truth: the
#: sweep, the cache pre-flight and the heatmap rendering all derive their run ids
#: (and hence their CSV filenames) from these, so the three cannot drift apart.
_CKA_PAIRS: tuple[tuple[str, str], ...] = (
    ("base", "full"),
    ("base", "qlora"),
    ("full", "qlora"),
)

#: The three model variants a kNN probe is run on, in render order.
_PROBE_VARIANTS: tuple[str, ...] = ("base", "full", "qlora")


def _slice_csvs(outs_dir: Path, model_name: str, dataset_name: str,
                seed: int) -> list[Path]:
    """Every per-slice CSV one (model, dataset, seed) cell is expected to produce.

    Six files: one CKA table per comparison pair and one kNN-probe table per
    variant. Returned in a stable order so the pre-flight's failure listing is
    reproducible.
    """
    cell = f"{model_name}_{dataset_name}_seed_{seed}"
    paths = [outs_dir / f"{a}_{b}_{cell}_rep_metrics.csv" for a, b in _CKA_PAIRS]
    paths += [outs_dir / f"{v}_{cell}_knn_probe.csv" for v in _PROBE_VARIANTS]
    return paths


def _checkpoint_preflight(model_dir: Path, models: list[str], datasets: list[str],
                          seeds: list[int]) -> None:
    """Abort unless every expected run directory exists and is non-empty.

    Both fine-tuning methods are needed for every cell, so the expected count is
    2 x |models| x |datasets| x |seeds| (504 for the full sweep). The abort says
    how large the gap is before listing it, and points at `--from-cache`, which
    needs none of these directories.
    """
    missing: list[str] = []
    empty: list[str] = []
    expected = 0
    for model_name in models:
        for dataset_name in datasets:
            for seed in seeds:
                for method in ("full", "qlora"):
                    expected += 1
                    run_name = _run_name(model_name, dataset_name, method, seeds, seed)
                    p = model_dir / run_name
                    if not p.exists():
                        missing.append(run_name)
                    elif not any(p.iterdir()):
                        empty.append(run_name)

    if not (missing or empty):
        print(f"[rep_analysis] Pre-flight OK: {expected} checkpoint directories present.")
        return

    print(f"Aborting — {len(missing) + len(empty)} of {expected} required finetuned "
          f"checkpoint directories are missing or empty.")
    if missing:
        print(f"Missing run directories ({len(missing)}):")
        for run_name in missing:
            print(f"  {model_dir / run_name}")
    if empty:
        print(f"Empty run directories ({len(empty)}):")
        for run_name in empty:
            print(f"  {model_dir / run_name}")
    print(
        "\nThe checkpoints are only needed to recompute the per-slice CKA and kNN "
        "probe curves. If the per-slice CSVs are already present (they ship with "
        "the published archive, ~1 MB in total), re-run with --from-cache to "
        "re-aggregate the summaries and re-render the figures without them:\n"
        "  python src/rep_analysis.py --from-cache --collection-name <collection>"
    )
    raise SystemExit(1)


def _cache_preflight(outs_dir: Path, models: list[str], datasets: list[str],
                     seeds: list[int]) -> set[tuple[str, str, int]]:
    """Classify every cell's cache, and return the wholly-absent cells to skip.

    A cell holding some but not all six of its CSVs is fatal: aggregating it
    would mix comparison pairs computed over different numbers of slices and
    produce a summary that looks complete and is not. Every missing file of
    every such cell is named, then the run exits 1.

    A cell holding none of its six is a slice that was never computed, and is
    skipped exactly as compute mode skips it. The caller reports these at the
    end.
    """
    absent: set[tuple[str, str, int]] = set()
    partial: list[tuple[str, list[Path]]] = []
    complete = 0
    for model_name in models:
        for dataset_name in datasets:
            for seed in seeds:
                cell = f"{model_name} | {dataset_name} | seed {seed}"
                paths = _slice_csvs(outs_dir, model_name, dataset_name, seed)
                found = [p for p in paths if p.exists()]
                if len(found) == len(paths):
                    complete += 1
                elif not found:
                    absent.add((model_name, dataset_name, seed))
                else:
                    partial.append((cell, [p for p in paths if not p.exists()]))

    if partial:
        print(f"Aborting — {len(partial)} cached slice(s) are incomplete in "
              f"{outs_dir}.")
        for cell, gaps in partial:
            print(f"  {cell}: {len(gaps)} of 6 CSVs missing")
            for p in gaps:
                print(f"    {p}")
        print(
            "\nA partly-cached slice cannot be aggregated without silently "
            "changing the n behind a published cell. Either restore the missing "
            "CSVs, recompute that slice from its checkpoints (drop --from-cache), "
            "or exclude it with --models/--datasets/--seeds."
        )
        raise SystemExit(1)

    if not complete:
        print(f"Aborting — no cached per-slice CSVs found under {outs_dir}.")
        print("--from-cache has nothing to aggregate. Check --collection-name.")
        raise SystemExit(1)

    print(f"[rep_analysis] Cache pre-flight OK: {complete} complete slice(s), "
          f"{len(absent)} never computed.")
    return absent


def main() -> None:
    args = parse_args()
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[rep_analysis] Collection: {collection_name}")
    if args.out_collection and not args.from_cache:
        raise SystemExit(
            "--out-collection applies to --from-cache only. A compute run writes its "
            "per-slice CSVs, summaries and figures into a single collection: name it "
            "with --collection-name, and name the checkpoint tree it reads with "
            "--finetuning-collection."
        )
    #: Runs skipped because their archived weights cannot be opened. Reported
    #: at the end so a damaged checkpoint shows up as a named gap rather than
    #: a quietly smaller n.
    skipped_unreadable: list[str] = []
    #: Slices skipped under --from-cache because none of their CSVs exist --
    #: the cache-mode counterpart of the above, reported the same way and for
    #: the same reason.
    skipped_uncached: list[str] = []

    models_to_run = list(args.models or ALL_MODELS)
    datasets_to_run = list(args.datasets or DATASET_MAP.keys())
    seeds = list(args.seeds or SEEDS)
    is_subset = (len(models_to_run) != len(ALL_MODELS)
                 or len(datasets_to_run) != len(DATASET_MAP)
                 or len(seeds) != len(SEEDS))

    # Compute mode writes everything into --collection-name. Cache mode reads
    # that collection and writes into --out-collection, defaulting to a fresh
    # datetime collection so the summaries it read stay as they are.
    write_collection = collection_name
    if args.from_cache:
        write_collection = args.out_collection or resolve_collection_name(None)
        # Compared as resolved directories, not as names: "." and "./x" name
        # the same tree as "" and "x".
        if (stage_dir("rep_analysis", write_collection).resolve()
                != stage_dir("rep_analysis", collection_name).resolve()):
            print(f"[rep_analysis] Writing summaries and figures to: {write_collection}")

    # `render_main_heatmap` and its siblings rewrite each summary .npy wholesale
    # from the aggregates of the current run, in either mode, so a subset run
    # landing where summaries already exist replaces a full-grid summary with a
    # partial one over an unknown n. Checked before anything is created.
    summary_dir = stage_dir("rep_analysis", write_collection) / "summary"
    existing_summaries = sorted(summary_dir.glob("*.npy")) if summary_dir.is_dir() else []
    if is_subset and existing_summaries:
        print(f"Aborting — refusing to write a subset run's summaries into "
              f"{summary_dir}, which already holds {len(existing_summaries)} "
              f".npy summaries.")
        print(f"  {len(models_to_run)} of {len(ALL_MODELS)} models, "
              f"{len(datasets_to_run)} of {len(DATASET_MAP)} datasets, "
              f"{len(seeds)} of {len(SEEDS)} seeds.")
        print("  The summary arrays are rewritten whole, so the subset would "
              "replace the full-grid ones. Send the run to a collection with no "
              "summaries -- --out-collection <name> under --from-cache, "
              "--collection-name <name> otherwise -- and compare.")
        raise SystemExit(1)

    # Checkpoints may live somewhere other than where results are written -- the
    # published archive is a flat resources/output/finetuning/ with no collection
    # above it, and re-analysis must not overwrite it.
    source_collection = args.finetuning_collection or collection_name
    model_dir = stage_dir("finetuning", source_collection)
    outs_dir = stage_dir("rep_analysis", collection_name) / "per_slice"
    if args.from_cache:
        print(f"[rep_analysis] Re-aggregating from cached CSVs in: {outs_dir}")
        print("[rep_analysis] No checkpoints will be read.")
    else:
        print(f"[rep_analysis] Reading checkpoints from: {model_dir}")

    split_seed = args.split_seed
    if split_seed != DATASET_SPLIT_SEED:
        print(f"[rep_analysis] WARNING: split seed {split_seed} is NOT the seed the "
              f"models were trained under ({DATASET_SPLIT_SEED}). The 'held-out' set "
              "will overlap their training data. This is for diagnostic comparison "
              "only -- do not publish figures from it.")
    print(f"[rep_analysis] Dataset split seed: {split_seed}")

    dataset_map = {d: DATASET_MAP[d] for d in datasets_to_run}
    model_map = {m: MODEL_MAP[m] for m in models_to_run}

    # Pre-flight. In cache mode the checkpoints are irrelevant and the CSVs are
    # the input, so the two modes check different things; both abort precisely.
    uncached_slices: set[tuple[str, str, int]] = set()
    if args.from_cache:
        uncached_slices = _cache_preflight(outs_dir, models_to_run, datasets_to_run, seeds)
    else:
        _checkpoint_preflight(model_dir, models_to_run, datasets_to_run, seeds)

    # Ensure output dirs exist. Cache mode writes no per-slice CSV, and
    # `outs_dir` belongs to the collection being read, so it is not created
    # here -- the pre-flight above has already confirmed it holds curves.
    figures_dir("ft_rep", write_collection).mkdir(parents=True, exist_ok=True)
    (stage_dir("rep_analysis", write_collection) / "summary").mkdir(parents=True, exist_ok=True)
    if not args.from_cache:
        outs_dir.mkdir(parents=True, exist_ok=True)

    base_full_aggregates = {}
    base_full_dataset_aggs_by_model = defaultdict(dict)
    base_qlora_aggregates = {}
    base_qlora_dataset_aggs_by_model = defaultdict(dict)
    full_qlora_aggregates = {}
    full_qlora_dataset_aggs_by_model = defaultdict(dict)

    pair_aggregates = {
        "base_full": (base_full_aggregates, base_full_dataset_aggs_by_model),
        "base_qlora": (base_qlora_aggregates, base_qlora_dataset_aggs_by_model),
        "full_qlora": (full_qlora_aggregates, full_qlora_dataset_aggs_by_model),
    }

    for model_name in models_to_run:
        for dataset_name in datasets_to_run:
            for seed in seeds:
                print(f"Running model {model_name} | dataset {dataset_name} | seed {seed}")

                full_run_name = q_run_name = None
                if args.from_cache:
                    # The pre-flight has already guaranteed that this cell is
                    # either complete or wholly absent, so the only decision
                    # left is whether to skip it. Nothing below this point
                    # touches a checkpoint.
                    if (model_name, dataset_name, seed) in uncached_slices:
                        print("  [SKIP] no cached curves for this slice")
                        skipped_uncached.append(f"{model_name} | {dataset_name} | seed {seed}")
                        continue
                else:
                    full_run_name = _run_name(model_name, dataset_name, "full", seeds, seed)
                    # A run whose weights cannot be opened is skipped and its
                    # cell reports a reduced n, rather than aborting the sweep:
                    # `safe_open` raises on a truncated shard, which would
                    # otherwise take the other 1,100 cells with it. The skip is
                    # printed so it cannot pass unnoticed, and
                    # `checkpoint_manifest.py --strict` reports the same file.
                    if not _weights_readable(model_dir / full_run_name):
                        print(f"  [SKIP] unreadable checkpoint: {full_run_name}")
                        skipped_unreadable.append(full_run_name)
                        continue
                    q_run_name = _run_name(model_name, dataset_name, "qlora", seeds, seed)

                for _model_1, _model_2 in _CKA_PAIRS:
                    label = f"{_model_1}_{_model_2}"
                    agg, ds_agg = pair_aggregates[label]
                    cka_run_id = f"{label}_{model_name}_{dataset_name}_seed_{seed}"
                    cka_csv_path = outs_dir / f"{cka_run_id}_rep_metrics.csv"
                    probe_1_id = f"{_model_1}_{model_name}_{dataset_name}_seed_{seed}"
                    probe_2_id = f"{_model_2}_{model_name}_{dataset_name}_seed_{seed}"
                    probe_1_csv = outs_dir / f"{probe_1_id}_knn_probe.csv"
                    probe_2_csv = outs_dir / f"{probe_2_id}_knn_probe.csv"

                    cka_cached = cka_csv_path.exists()
                    probe_1_cached = probe_1_csv.exists()
                    probe_2_cached = probe_2_csv.exists()

                    if cka_cached and probe_1_cached and probe_2_cached:
                        print(f"  [{label}] All cached, loading from CSV")
                        cka_result = load_cached_cka_csv(cka_csv_path)
                        add_to_model_aggregates(model_name, cka_result, agg)
                        add_to_dataset_aggregates(dataset_name, cka_result, ds_agg[model_name])
                        continue

                    if args.from_cache:
                        # Unreachable by construction: the pre-flight admits a
                        # cell only when all six of its CSVs exist, so the
                        # branch above always takes it. Fail loudly rather than
                        # begin loading a 3 B model under a flag that promises
                        # not to.
                        raise RuntimeError(
                            f"--from-cache: cached CSVs for {cka_run_id} disappeared "
                            "between pre-flight and aggregation."
                        )

                    def init_models(_model):
                        if _model == "base":
                            return prep_model_and_dataset(model_name, "full", dataset_name)
                        if _model == "full":
                            (model_class, model_instance, dataset, dataset_task) = prep_model_and_dataset(
                                model_name, "full", dataset_name,
                                model_dir=model_dir / full_run_name,
                            )
                        elif _model == "qlora":
                            (model_class, model_instance, dataset, dataset_task) = prep_model_and_dataset(
                                model_name, "q", dataset_name,
                            )
                            # `"q"` is `ModelMethod.Q`, which stops after
                            # `from_pretrained`. bitsandbytes forces
                            # `torch_dtype=float16` when the caller passes none
                            # (transformers `quantizer_bnb_4bit.update_torch_dtype`),
                            # and this repo passes none for Q and QLORA alike, so
                            # every tensor the quantizer did NOT convert -- the
                            # embeddings, all the LayerNorm weights,
                            # `relative_attention_bias` -- lands in fp16, and the
                            # residual stream is then evaluated in fp16.
                            #
                            # The arm that was trained and evaluated is
                            # `ModelMethod.QLORA`, whose
                            # `prepare_model_for_kbit_training` upcasts exactly those
                            # tensors to fp32. We cannot call that here, because it
                            # also wraps the model in a fresh PEFT model while the
                            # archived adapter has to be attached by
                            # `PeftModel.from_pretrained`. So do the one part of it
                            # that changes the numerics, and nothing else.
                            #
                            # Ankh-Base's encoder reaches |h| ~ 1.5e6, 23x fp16's
                            # 65504 ceiling, so without the upcast this arm
                            # overflows to Inf and then NaN from layer ~38 of 48
                            # while the model it is meant to describe does not.
                            # Ankh3-Large (same depth) peaks at 6.1e3 and ProtT5 at
                            # 4.6e3, so only Ankh-Base is affected; every other
                            # model stays inside fp16 range.
                            #
                            # Do NOT instead change `ModelMethod.Q` itself:
                            # `_benchmark/gen_runner.py` uses it for the published
                            # generation benchmark, whose memory and throughput
                            # numbers were measured with the fp16 tensors.
                            for p in model_instance.parameters():
                                if (p.dtype in (torch.float16, torch.bfloat16)
                                        and p.__class__.__name__ != "Params4bit"):
                                    p.data = p.data.to(torch.float32)
                            # Same audit line every fine-tuning run writes, so the
                            # rep-analysis logs carry their own dtype evidence.
                            ProtModel._assert_base_dtype(model_instance, quantized=True)
                            model_instance = PeftModel.from_pretrained(
                                model_instance, model_dir / q_run_name, is_trainable=False
                            )
                        else:
                            raise ValueError(f"Unknown model type {_model}")
                        return model_class, model_instance, dataset, dataset_task

                    (model_class_1, model_instance_1, dataset, dataset_task) = init_models(_model_1)
                    (model_class_2, model_instance_2, dataset, dataset_task) = init_models(_model_2)

                    # Same rule as `_finetune/finetune.py`: a slice must be
                    # tokenised the way it was fine-tuned. Every dataset in
                    # `DATASET_MAP` was fine-tuned with right truncation.
                    trunc_side = "right"
                    data_split = prepare_dataset_for_training(
                        dataset, model_class_1,
                        dataset.input_col_name, dataset.target_col_name,
                        seed=split_seed, trunc_side=trunc_side, map_ds=["test"],
                    )
                    test_set = data_split["test"]

                    need_probes = not probe_1_cached or not probe_2_cached

                    res = run_representation_similarity(
                        model_class_1,
                        model_instance_1,
                        model_instance_2,
                        dataset_task,
                        test_set,
                        run_id=cka_run_id,
                        # Per-model, not a flat 32. Two copies of the model are
                        # resident for the pairwise comparison and every layer's
                        # hidden states are retained, so a batch that is fine
                        # for ESM-2 8M exhausts 31 GiB on ESM-2 3B. These are
                        # the batch sizes the models were fine-tuned at.
                        batch_size=min(32, MODEL_BATCH_SIZES[model_name]),
                        rp_dim=512,
                        sample_tokens_per_layer=20000,
                        every_other_layer=False,
                        add_seqlevel_cosine=True,
                        collect_probe_embeddings=need_probes,
                        collection_name=write_collection,
                    )

                    add_to_model_aggregates(model_name, res, agg)
                    add_to_dataset_aggregates(dataset_name, res, ds_agg[model_name])

                    if need_probes:
                        layer_idxs = res["layer_indices"]
                        norm_depths = res["normalized_depths"]
                        labels = res["probe_labels"]
                        probe_task = res["probe_task_type"]

                        if not probe_1_cached:
                            print(f"  [{label}] Running probe for {_model_1}")
                            run_knn_task_probe(
                                res["probe_embeddings_model1"], labels, probe_task,
                                layer_idxs=layer_idxs, norm_depths=norm_depths, k=10,
                                run_id=probe_1_id, collection_name=write_collection,
                            )
                        if not probe_2_cached:
                            print(f"  [{label}] Running probe for {_model_2}")
                            run_knn_task_probe(
                                res["probe_embeddings_model2"], labels, probe_task,
                                layer_idxs=layer_idxs, norm_depths=norm_depths, k=10,
                                run_id=probe_2_id, collection_name=write_collection,
                            )

                    torch.cuda.synchronize()
                    del data_split, test_set, dataset, model_class_1, model_instance_1
                    del model_class_2, model_instance_2, res

                    print("Clearing CUDA...")
                    gc.collect()
                    torch.cuda.empty_cache()
                    gc.collect()
                    torch.cuda.synchronize()
                    print("Cache cleared.")

    # ----------------------------
    # Render CKA heatmaps
    # ----------------------------
    for label, (agg, ds_agg) in pair_aggregates.items():
        render_main_heatmap(label, agg, collection_name=write_collection,
                            grid_size=50, overlay_points=False, model_map=model_map)
        for model_name, ds_aggs in ds_agg.items():
            render_dataset_heatmap(
                label, model_name, ds_aggs,
                collection_name=write_collection,
                grid_size=50, overlay_points=False,
                model_map=model_map, ds_map=dataset_map,
            )

    # ----------------------------
    # Aggregate and render probe heatmaps
    # ----------------------------
    for variant in _PROBE_VARIANTS:
        probe_model_agg = {}
        probe_ds_aggs_by_model = defaultdict(dict)

        for model_name in models_to_run:
            for dataset_name in datasets_to_run:
                for seed in seeds:
                    probe_id = f"{variant}_{model_name}_{dataset_name}_seed_{seed}"
                    probe_csv = outs_dir / f"{probe_id}_knn_probe.csv"
                    if probe_csv.exists():
                        probe_res = load_cached_probe_csv(probe_csv)
                        add_to_model_aggregates(model_name, probe_res, probe_model_agg,
                                                value_key="probe_scores")
                        add_to_dataset_aggregates(
                            dataset_name, probe_res, probe_ds_aggs_by_model[model_name],
                            value_key="probe_scores",
                        )

        if probe_model_agg:
            render_probe_heatmap(
                variant, probe_model_agg,
                collection_name=write_collection,
                grid_size=50, overlay_points=False,
                model_map=model_map,
            )
            for model_name, ds_aggs in probe_ds_aggs_by_model.items():
                render_probe_dataset_heatmap(
                    variant, model_name, ds_aggs,
                    collection_name=write_collection,
                    grid_size=50, overlay_points=False,
                    model_map=model_map, ds_map=dataset_map,
                )

    if skipped_unreadable:
        print(f"\n[rep_analysis] {len(skipped_unreadable)} run(s) SKIPPED, "
              f"weights unreadable:")
        for r in skipped_unreadable:
            print(f"  {r}")
        print("  These cells report a reduced n. See checkpoint_manifest.py.")

    if skipped_uncached:
        print(f"\n[rep_analysis] {len(skipped_uncached)} slice(s) SKIPPED, no cached "
              f"curves on disk:")
        for r in skipped_uncached:
            print(f"  {r}")
        print("  These cells report a reduced n, as they do in the published "
              "figures. Recompute them from their checkpoints to close the gap.")


if __name__ == "__main__":
    main()
