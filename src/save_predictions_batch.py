"""
Dump per-sample test predictions from archived checkpoints.

The published runs never saved per-sample predictions, so the top-k ranking
metrics (precision@k, enrichment) cannot be computed from the archive as it
stands. Every ingredient is nevertheless already on disk: the checkpoints, and a
train/val/test partition at a FIXED seed (`DATASET_SPLIT_SEED` = 11235) that is
independent of the training seed. Re-running the test split through each
checkpoint therefore recovers the predictions exactly, with no retraining.

This script enumerates the checkpoint directories that actually exist, calls
`finetune_model(..., eval_only=True, save_predictions=True)` on each, and writes
only `<run_name>.predictions.csv` beside them. It never opens a result CSV.

`finetune_batch.py --eval-only --save-predictions` cannot be used in its place:

1. `finetune.py` appends its result CSV in mode "a". Pointed at the published
   collection it would append a second header and a second result block to the
   180 archived CSVs the paper is built on.
2. Per-seed sharding rewrites the seed field of the run name
   (`-seeds-4`), so the reconstructed name no longer matches the archived
   checkpoint directory (`-seeds-4_20_11235-seed-4`) and nothing loads.
3. The resume check keys on the result CSV, which always exists here, so every
   cell is skipped unless `--force` is passed -- at which point (1) fires.

Subroutines
-----------
`discover_runs`   scan a collection's `finetuning/` directory, parse each
                  checkpoint directory name into (model, dataset, method, lr, bs,
                  seed), and filter by the CLI selectors. Parsing is anchored on
                  the known model and dataset names rather than on a positional
                  regex, because learning rates such as `5e-05` contain the same
                  hyphen the fields are split on.
`run_one`         load one checkpoint and write its predictions. Executed in a
                  child process with exactly one GPU visible.
`launch_sharded`  longest-job-first assignment of runs to GPUs, one pinned
                  subprocess per device, mirroring `finetune_batch.py`.

Implementation details
----------------------
- Token-level tasks (secondary structure) are skipped by `_save_test_predictions`
  itself: per-residue outputs are ragged and ranking metrics do not apply. They
  are also filtered out here so they never cost a model load.
- Resume is by the presence of a non-empty `<run_name>.predictions.csv`. A run
  killed mid-write leaves a short file; delete it and re-run.
- `CUDA_VISIBLE_DEVICES` is pinned per child. With several GPUs visible
  HuggingFace `Trainer` wraps the model in `DataParallel`, which breaks 4-bit
  models outright -- the same hazard documented in `finetune.py`.
- The eval batch size is read from the checkpoint directory name, so each cell is
  evaluated at the batch size it was trained at.

Usage
-----
    # everything the top-k analysis needs: the three ranking tasks, both published arms
    python3 src/save_predictions_batch.py \
        --datasets gfp gb1 polya --methods full qlora --gpus 0 1

    # see the work list without running anything
    python3 src/save_predictions_batch.py --datasets gfp --dry-run

    # one cell, foreground, for debugging
    CUDA_VISIBLE_DEVICES=0 python3 src/save_predictions_batch.py \
        --one esm2_t6_8m-gfp-full-e-20-p-3-lr-5e-05-bs-32-seeds-4_20_11235-seed-4
"""

import argparse
import os
import subprocess
import sys
import json
from pathlib import Path

from _constants.paths import stage_dir
from _constants.run_defaults import ALL_MODELS, DATASET_NAMES, SEEDS

#: Tasks whose predictions are per-residue. Ranking metrics do not apply, and
#: `_save_test_predictions` refuses them anyway.
TOKEN_DATASETS = {"secondary_structure"}

#: Rough parameter-count proxies, used only to balance shards across GPUs.
_MODEL_COST = {
    "esm2_t6_8m": 1, "esm2_t12_35m": 2, "esm2_t30_150m": 5, "esm2_t33_650m": 18,
    "esm2_t36_3b": 80, "esmc_small": 10, "esmc_large": 20, "protbert": 12,
    "prott5_half": 45, "ankh_base": 12, "ankh3_large": 50,
    "profluent_e1_150m": 5, "profluent_e1_300m": 10, "profluent_e1_600m": 18,
}
#: Test-split row counts, the other half of the cost model.
_DATASET_COST = {"gfp": 5403, "stability": 5362, "gb1": 14937,
                 "solubility": 7142, "polya": 3771}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", default=".",
                   help="Collection holding the checkpoints. Default: '.', which "
                        "resolves to resources/output/finetuning -- the published "
                        "archive, which sits at the output root rather than inside "
                        "a named collection folder.")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Default: the ranking tasks. Known: {DATASET_NAMES}")
    p.add_argument("--methods", nargs="+", default=None,
                   choices=["full", "qlora", "lora"])
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Default: {SEEDS}")
    p.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="Local GPU indices to shard across, e.g. --gpus 0 1.")
    p.add_argument("--force", action="store_true",
                   help="Re-dump cells whose predictions file already exists.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--one", default=None,
                   help="Internal/debug: evaluate exactly this checkpoint "
                        "directory name and exit.")
    return p.parse_args()


def parse_run_dir(name: str) -> dict | None:
    """
    Split a checkpoint directory name into its fields, or None if it is not one.

    Anchored on the known model and dataset names instead of a positional regex:
    the learning-rate field (`5e-05`) contains a hyphen, so field position alone
    is not a reliable parse.
    """
    model = next((m for m in sorted(ALL_MODELS, key=len, reverse=True)
                  if name.startswith(m + "-")), None)
    if model is None:
        return None
    rest = name[len(model) + 1:]
    dataset = next((d for d in sorted(_DATASET_COST, key=len, reverse=True)
                    if rest.startswith(d + "-")), None)
    if dataset is None:
        return None
    rest = rest[len(dataset) + 1:]
    method = next((m for m in ("qlora", "full", "lora")
                   if rest.startswith(m + "-")), None)
    if method is None:
        return None

    parts = name.split("-")
    try:
        bs = int(parts[parts.index("bs") + 1])
        seed = int(parts[len(parts) - 1])
        if parts[len(parts) - 2] != "seed":
            return None
    except (ValueError, IndexError):
        return None
    return {"run_name": name, "model": model, "dataset": dataset,
            "method": method, "bs": bs, "seed": seed}


def discover_runs(args: argparse.Namespace) -> tuple[list[dict], int]:
    """Checkpoint directories matching the selectors, minus those already dumped."""
    root = Path(stage_dir("finetuning", args.collection_name))
    if not root.is_dir():
        raise SystemExit(f"[save_predictions] no such collection: {root}")

    models = set(args.models or ALL_MODELS)
    datasets = set(args.datasets or ["gfp", "gb1", "polya"])
    methods = set(args.methods or ["full", "qlora"])
    seeds = set(args.seeds or SEEDS)

    runs, skipped = [], 0
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        info = parse_run_dir(d.name)
        if info is None:
            continue
        if (info["model"] not in models or info["dataset"] not in datasets
                or info["method"] not in methods or info["seed"] not in seeds):
            continue
        if info["dataset"] in TOKEN_DATASETS:
            continue
        out = root / f"{info['run_name']}.predictions.csv"
        if not args.force and out.exists() and out.stat().st_size > 0:
            skipped += 1
            continue
        runs.append(info)
    return runs, skipped


def _estimated_cost(run: dict) -> float:
    return _MODEL_COST.get(run["model"], 15) * _DATASET_COST.get(run["dataset"], 5000)


def run_one(run_name: str, collection_name: str) -> None:
    """
    Load one checkpoint and write `<run_name>.predictions.csv` beside it.

    Imports are local so the parent process never pulls torch in -- it only
    shards and waits, and a parent holding a CUDA context would be visible to
    every child.
    """
    from _finetune.finetune import finetune_model
    from _finetune.prep import prep_model_and_dataset

    info = parse_run_dir(run_name)
    if info is None:
        raise SystemExit(f"[save_predictions] unparseable run name: {run_name}")

    output_dir = str(stage_dir("finetuning", collection_name))
    ckpt = Path(output_dir) / run_name
    if not ckpt.is_dir():
        raise SystemExit(f"[save_predictions] no checkpoint at {ckpt}")

    # An archived adapter must be rebuilt with the `modules_to_save` it was
    # TRAINED with, not with the current superset: PEFT would otherwise wrap a
    # head the run never wrapped and then fail looking for its weights. See
    # `ProtModel.restrict_modules_to_save`. `model_class` is the wrapper whose
    # `lora_config` is consulted, so it is set before the model is built.
    adapter_cfg = ckpt / "adapter_config.json"
    archived_mts = None
    if info["method"] in ("qlora", "lora") and adapter_cfg.is_file():
        with adapter_cfg.open() as fh:
            archived_mts = json.load(fh).get("modules_to_save")

    model_class, model_instance, dataset, dataset_task = prep_model_and_dataset(
        info["model"], info["method"], info["dataset"],
        modules_to_save=archived_mts,
    )
    print(f"[save_predictions] {run_name}: task={dataset_task} bs={info['bs']}",
          flush=True)

    finetune_model(
        model_class,
        model_instance,
        dataset,
        info["bs"],
        dataset.input_col_name,
        dataset.target_col_name,
        dataset_task,
        # "epoch" matches the save strategy TrainingArguments insists on when
        # `load_best_model_at_end` is set; the eval-only branch of
        # `finetune_model` switches it to "no" after construction.
        "epoch",
        1,
        5e-5,
        run_name=run_name,
        eval_metric="spearmanr",
        seed=info["seed"],
        skip_wandb=True,
        save_model=False,
        model_output_dir=output_dir,
        eval_only=True,
        save_predictions=True,
    )


def launch_sharded(runs: list[dict], args: argparse.Namespace) -> None:
    """Longest-job-first across `--gpus`, one pinned subprocess per device."""
    shards: dict[int, list[dict]] = {g: [] for g in args.gpus}
    load: dict[int, float] = {g: 0.0 for g in args.gpus}
    for run in sorted(runs, key=_estimated_cost, reverse=True):
        gpu = min(load, key=lambda g: load[g])
        shards[gpu].append(run)
        load[gpu] += _estimated_cost(run)

    log_dir = Path(stage_dir("finetuning", args.collection_name))
    procs = []
    for gpu, shard in shards.items():
        if not shard:
            continue
        # `trap 'kill 0'` so signalling the shard takes its running child with it;
        # without it the orphan starts the next cell on a GPU already reassigned.
        script = "trap 'kill 0' INT TERM\n" + "\n".join(
            f"'{sys.executable}' 'src/save_predictions_batch.py' "
            f"--collection-name '{args.collection_name}' --one '{r['run_name']}'"
            " || echo '[shard] cell exited non-zero, continuing'"
            for r in shard
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        log = log_dir / f"predictions_shard_gpu{gpu}.log"
        print(f"[save_predictions] GPU {gpu}: {len(shard)} cells "
              f"(cost {load[gpu]:.3g}) -> {log}")
        with open(log, "w", encoding="utf-8") as fh:
            procs.append((gpu, subprocess.Popen(
                ["bash", "-c", script], env=env, stdout=fh,
                stderr=subprocess.STDOUT
            )))

    failures = [gpu for gpu, p in procs if p.wait() != 0]
    if failures:
        print(f"[save_predictions] WARNING: shards on GPUs {failures} exited "
              "non-zero; check their logs before treating the sweep as complete.")


def main() -> None:
    args = parse_args()
    if args.one:
        run_one(args.one, args.collection_name)
        return

    runs, skipped = discover_runs(args)
    print(f"[save_predictions] collection={args.collection_name}")
    print(f"[save_predictions] {len(runs)} cells to do, {skipped} already present")
    if args.dry_run or not runs:
        for r in runs:
            print(f"  {r['run_name']}")
        return

    if args.gpus:
        launch_sharded(runs, args)
        return

    # In-process mode runs each cell in a subprocess of its own rather than
    # calling `run_one` directly. A model whose tokenizer cannot be built would
    # otherwise take the whole sweep down with it, and memory from a 3B model is
    # returned reliably by process exit in a way `del` plus `empty_cache` is not.
    failures = []
    for i, r in enumerate(runs, 1):
        print(f"[save_predictions] ({i}/{len(runs)}) {r['run_name']}", flush=True)
        code = subprocess.call(
            [sys.executable, "src/save_predictions_batch.py",
             "--collection-name", args.collection_name, "--one", r["run_name"]]
        )
        if code != 0:
            print(f"[save_predictions] cell exited {code}, continuing", flush=True)
            failures.append(r["run_name"])
    if failures:
        print(f"[save_predictions] {len(failures)} cells failed:")
        for f in failures:
            print(f"  {f}")


if __name__ == "__main__":
    main()
