"""
Fine-tuning sweep runner: one `src/finetune.py` subprocess per cell.

Sweeps every (model, dataset, method) combination over the seed list. The run
list is controlled entirely from the command line -- no file edit is needed to
change what a sweep covers -- and three properties of it matter, each explained
where it is implemented below:

resume      A combination whose result CSV already exists is skipped, so an
            interrupted sweep restarts where it stopped instead of from zero.
            Two CSV layouts count as done: one file per seed
            (`...-seeds-4.csv`), and a multi-seed file covering that seed
            (`...-seeds-4_20_11235.csv`, what `merge_seed_runs.py` writes),
            checked column by column. Without the second check a relaunch
            recomputes every cell whose result sits in a multi-seed file.
sharding    `--gpus` partitions the run list across local devices and launches one
            subprocess per device with `CUDA_VISIBLE_DEVICES` pinned to it. Pinning
            is not an optimisation: with several GPUs visible, HuggingFace `Trainer`
            wraps the model in `DataParallel`, which breaks 4-bit runs outright and
            silently changes the effective batch size of full runs.
configs     Hyperparameters come from `archived_run_configs` -- read out of the
            `training_args.bin` of the archived runs -- not from `run_defaults`.
            Defaults describe what the code would pick today, which is not evidence
            of what produced the archived numbers. `--use-defaults` opts out for
            genuinely new cells.

Methods
-------
full      every weight trained
qlora     NF4 base, LoRA adapters
lora      bf16 base, LoRA adapters -- the unquantized counterpart of qlora. It
          borrows its hyperparameters from the paired qlora run, so that
          base-weight storage is the only difference between the two arms.

Subroutines
-----------
parse_args          : CLI surface. Every dimension of the sweep is a flag.
_resolve_config     : hyperparameters for one cell, archive first, defaults second.
_run_name           : the run name `finetune.py` will give a cell. Must stay in
                      step with it, because resume is a filename check.
_result_exists      : resume predicate for the per-seed CSV layout.
_seed_done_in_multi : resume predicate for the one-CSV-per-configuration
                      layout, checked column by column.
_build_command      : the `finetune.py` argv for one cell.
_estimated_cost     : relative wall-clock estimate for one unit. Shard balancing
                      only, never a timing measurement.
_launch_sharded     : assigns units to GPUs longest-first and runs one pinned
                      subprocess per device.
main                : builds the run list, then runs it serially or sharded.

Non-obvious implementation details
----------------------------------
- The default collection name is a fresh datetime string
  (`run_defaults.resolve_collection_name`), so an unnamed sweep never writes into
  an existing collection.
- Shards are assigned longest-processing-time-first, not round-robin. The run
  list is ordered by model and therefore by cost, so contiguous blocks would hand
  every large model to one device and leave the others idle part-way through.
- Each shard is a bash script beginning `trap 'kill 0' INT TERM`. Without it, a
  signal to the python leaves the bash alive and it starts the *next* unit, which
  then shares the GPU with whatever replaced it -- halving throughput for both and
  looking like a hardware fault. Stop a sweep by signalling the shard
  (`pkill -f finetune_batch.py`), not the python.
- A non-zero exit from one cell is reported and the sweep continues, so one bad
  cell does not abandon the rest. Any shard that exited non-zero is named in the
  final summary.
- `--seed-label` lets a machine running one seed of a multi-seed set name its
  outputs as part of that set, so `merge_seed_runs.py` can join the machines'
  results afterwards.

Examples
--------
    # the full accuracy sweep: full + qlora, every model, dataset and seed
    python3 src/finetune_batch.py --collection-name my_run --gpus 0 1

    # preview the run list without launching anything
    python3 src/finetune_batch.py --methods lora --datasets gfp --dry-run

    # the unquantized LoRA arm, sharded over two GPUs
    python3 src/finetune_batch.py --methods lora \
        --datasets gfp secondary_structure \
        --models esm2_t6_8m esm2_t12_35m esm2_t30_150m esm2_t33_650m esm2_t36_3b \
                 esmc_small esmc_large \
        --collection-name lora_arm --gpus 0 1

    # one seed of a long model, as this box's share of a multi-seed set
    python3 src/finetune_batch.py --methods lora --models esm2_t36_3b --datasets gfp \
        --seeds 20 --seed-label 4_20_11235 \
        --collection-name lora_arm_box2 --gpus 0

    # per-sample test predictions, for the top-k precision analysis
    python3 src/finetune_batch.py --methods full qlora --save-predictions

    # resume an interrupted sweep: the same command again, finished cells skipped
    # stop a sharded sweep cleanly (signals the shards, which take their runs along)
    pkill -f finetune_batch.py
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from _constants.archived_run_configs import get_run_config
from _constants.paths import stage_dir
from _constants.run_defaults import (
    ACCURACY_DATASETS,
    ALL_MODELS,
    DATASET_NAMES,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    MODEL_BATCH_SIZES,
    MODEL_LEARNING_RATES,
    SEEDS,
    resolve_collection_name,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Finetuning batch runner.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder; default is a fresh datetime string.")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"Models to run. Default: all ALL_MODELS ({len(ALL_MODELS)}).")
    p.add_argument("--datasets", nargs="+", default=None,
                   help=f"Datasets to run. Default: all DATASET_NAMES ({len(DATASET_NAMES)}).")
    p.add_argument("--methods", nargs="+", default=None,
                   choices=["full", "qlora", "lora"],
                   help="Methods to run. Default: full + qlora.")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Seeds to run. Default: {SEEDS}.")
    p.add_argument("--seed-label", type=str, default=None,
                   help="Seed-list string to use in run names, when this machine runs "
                        "only part of a multi-seed set. e.g. `--seeds 20 --seed-label "
                        "4_20_11235`. Outputs are then named as part of the full set and "
                        "merge cleanly with the other machines' via merge_seed_runs.py.")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override the archived epoch count. Default: use the archive.")
    p.add_argument("--patience", type=int, default=None,
                   help="Override the archived patience. Default: use the archive.")
    p.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="Local GPU indices to shard across, e.g. --gpus 0 1. "
                        "One subprocess per GPU, each pinned via CUDA_VISIBLE_DEVICES.")
    p.add_argument("--use-defaults", action="store_true",
                   help="Take hyperparameters from run_defaults instead of the "
                        "archived run configs. Only for genuinely new cells.")
    p.add_argument("--force", action="store_true",
                   help="Re-run combinations whose result CSV already exists.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the planned runs and exit.")
    p.add_argument("--save-predictions", action="store_true",
                   help="Write per-sample test predictions for each run.")
    p.add_argument("--per-seed", dest="per_seed", action="store_true", default=True,
                   help="Shard one seed at a time (default). Each unit writes its own "
                        "per-seed CSV, so shards never collide, and merge_seed_runs.py "
                        "joins them afterwards. Gives finer load balancing, so a single "
                        "invocation per machine saturates every GPU to completion.")
    p.add_argument("--no-per-seed", dest="per_seed", action="store_false",
                   help="One unit per (model, dataset, method), running all seeds "
                        "sequentially and writing one multi-seed CSV directly.")
    p.add_argument("--skip-wandb", action="store_true", default=True)
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def _resolve_config(model_name: str, dataset_name: str, method: str,
                    args: argparse.Namespace) -> dict:
    """
    Hyperparameters for one cell, preferring the archive over the defaults.

    See the module docstring: the defaults are a present-day choice, the archive is
    a record of what ran. For `lora` the archive returns the paired `qlora` config,
    which is what holds everything but base-weight storage fixed between the arms.
    """
    if not args.use_defaults:
        try:
            cfg = get_run_config(model_name, dataset_name, method)
            return {
                "lr": cfg["learning_rate"],
                "bs": cfg["batch_size"],
                "epochs": args.epochs if args.epochs is not None else cfg["epochs"],
                "patience": args.patience if args.patience is not None else cfg["patience"],
                "metric": cfg["metric_for_best_model"],
                "source": "archive",
            }
        except KeyError:
            print(f"[finetune_batch] no archived config for "
                  f"{model_name}/{dataset_name}/{method}; using run_defaults")

    return {
        "lr": MODEL_LEARNING_RATES[model_name],
        "bs": MODEL_BATCH_SIZES[model_name],
        "epochs": args.epochs if args.epochs is not None else DEFAULT_EPOCHS,
        "patience": args.patience if args.patience is not None else DEFAULT_PATIENCE,
        "metric": "accuracy" if dataset_name in ACCURACY_DATASETS else "spearmanr",
        "source": "defaults",
    }


def _run_name(model_name: str, dataset_name: str, method: str, cfg: dict,
              seeds: list[int], seed_label: str | None = None) -> str:
    """The name `finetune.py` will give this run. Must stay in step with it."""
    seed_str = seed_label or "_".join(str(s) for s in seeds)
    return (
        f"{model_name}-{dataset_name}-{method}-e-{cfg['epochs']}-p-{cfg['patience']}-"
        f"lr-{cfg['lr']}-bs-{cfg['bs']}-seeds-{seed_str}"
    )


def _result_exists(collection_name: str, run_name: str) -> bool:
    """A combination is done when `finetune.py` has written its result CSV."""
    return (Path(stage_dir("finetuning", collection_name)) / f"{run_name}.csv").exists()


def _seed_done_in_multi(collection_name: str, multi_run_name: str, seed: int) -> bool:
    """
    True when an existing multi-seed CSV already carries this seed's results.

    Cells finished before per-seed sharding were written as one CSV per
    configuration (`-seeds-4_20_11235.csv`). Their per-seed names never exist, so
    the per-seed resume check alone re-runs work that is already on disk -- and the
    re-run then lands beside the original as a second copy of the same seed, which
    `merge_seed_runs.py` refuses to merge. Checked by column rather than by file so
    a partially written multi-seed CSV does not mask a missing seed.
    """
    path = Path(stage_dir("finetuning", collection_name)) / f"{multi_run_name}.csv"
    if not path.exists():
        return False
    marker = f"train_loss_seed_{seed}"
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("epoch,") and marker in line.split(","):
            return True
    return False


def _build_command(run: dict, collection_name: str, seeds: list[int],
                   args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable, "src/finetune.py",
        "-mn", run["model"], "-dn", run["dataset"], "-m", run["method"],
        "-e", str(run["cfg"]["epochs"]), "-l", str(run["cfg"]["lr"]),
        "-bs", str(run["cfg"]["bs"]), "-p", str(run["cfg"]["patience"]),
        "--metric", run["cfg"]["metric"],
        "--collection-name", collection_name,
    ]
    # A per-seed unit runs exactly one seed and labels its CSV with that seed, so
    # parallel shards never write the same filename. `merge_seed_runs.py` joins
    # them back into the canonical multi-seed CSV afterwards.
    if run.get("seed") is not None:
        cmd += ["--seeds", str(run["seed"]), "--seed-label", str(run["seed"])]
    else:
        cmd += ["--seeds", *[str(s) for s in seeds]]
        if args.seed_label:
            cmd += ["--seed-label", args.seed_label]
    if args.skip_wandb:
        cmd.append("--skip-wandb")
    if args.eval_only:
        cmd.append("--eval-only")
    if args.save_predictions:
        cmd.append("--save-predictions")
    return cmd


#: Relative cost per run unit, used only to balance shards across GPUs. Values are
#: rough parameter-count proxies; exact numbers do not matter, only the ordering.
_MODEL_COST = {
    "esm2_t6_8m": 1, "esm2_t12_35m": 2, "esm2_t30_150m": 5, "esm2_t33_650m": 18,
    "esm2_t36_3b": 80, "esmc_small": 10, "esmc_large": 20, "protbert": 12,
    "prott5_half": 45, "ankh_base": 12, "ankh3_large": 50,
    "profluent_e1_150m": 5, "profluent_e1_300m": 10, "profluent_e1_600m": 18,
}
#: GFP has ~6x the training rows of secondary structure, so the task matters as
#: much as the model when balancing.
_DATASET_COST = {"gfp": 6.0, "secondary_structure": 1.0, "stability": 6.0,
                 "gb1": 17.0, "solubility": 8.0, "polya": 4.0}


def _estimated_cost(run: dict) -> float:
    """Relative wall-clock estimate for one run unit. Balancing only, never timing."""
    m = _MODEL_COST.get(run["model"], 15)
    d = _DATASET_COST.get(run["dataset"], 5.0)
    n = 1 if run.get("seed") is not None else 3
    return m * d * n


def _launch_sharded(runs: list[dict], collection_name: str, seeds: list[int],
                    args: argparse.Namespace) -> None:
    """
    Assign the runs across `--gpus` and run one pinned subprocess per device.

    Assignment is longest-processing-time-first: units are sorted by
    `_estimated_cost` descending and each goes to whichever GPU has the least work
    queued. The run list is ordered by model and therefore by cost, so contiguous
    blocks or naive round-robin would leave one device holding every large model
    while the others idle. Each child sees exactly one GPU, so `Trainer` cannot
    wrap it in DataParallel.
    """
    shards: dict[int, list[dict]] = {g: [] for g in args.gpus}
    load: dict[int, float] = {g: 0.0 for g in args.gpus}
    for run in sorted(runs, key=_estimated_cost, reverse=True):
        gpu = min(load, key=lambda g: load[g])
        shards[gpu].append(run)
        load[gpu] += _estimated_cost(run)
    for g in args.gpus:
        print(f"[finetune_batch] GPU {g}: {len(shards[g])} units, "
              f"estimated relative cost {load[g]:.1f}")

    procs = []
    for gpu, shard in shards.items():
        if not shard:
            continue
        # `trap 'kill 0'` makes a signal to the shard take its running child with
        # it. Without it, killing the python leaves this bash alive and it starts
        # the *next* run -- which then shares the GPU with whatever replaced it,
        # halving throughput for both and looking like a hardware problem. To stop
        # a sweep, signal the shard (or `pkill -f finetune_batch`), not the python.
        # Ordinary non-zero exits are still tolerated, so one bad cell does not
        # abandon the rest of the sweep.
        script = "trap 'kill 0' INT TERM\n" + "\n".join(
            " ".join(f"'{c}'" for c in _build_command(r, collection_name, seeds, args))
            + " || echo '[shard] run exited non-zero, continuing'"
            for r in shard
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        log = Path(stage_dir("finetuning", collection_name)) / f"shard_gpu{gpu}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"[finetune_batch] GPU {gpu}: {len(shard)} runs -> {log}")
        with open(log, "w", encoding="utf-8") as fh:
            procs.append((gpu, subprocess.Popen(
                ["bash", "-c", script], env=env, stdout=fh, stderr=subprocess.STDOUT
            )))

    failures = []
    for gpu, proc in procs:
        code = proc.wait()
        print(f"[finetune_batch] GPU {gpu} finished with exit code {code}")
        if code != 0:
            failures.append(gpu)
    if failures:
        print(f"[finetune_batch] WARNING: shards on GPUs {failures} exited non-zero; "
              "check their logs before treating the sweep as complete.")


def main() -> None:
    args = parse_args()
    collection_name = resolve_collection_name(args.collection_name)
    models = args.models or ALL_MODELS
    datasets = args.datasets or DATASET_NAMES
    methods = args.methods or ["full", "qlora"]
    seeds = args.seeds or list(SEEDS)

    print(f"[finetune_batch] collection={collection_name}")
    print(f"[finetune_batch] models={models}")
    print(f"[finetune_batch] datasets={datasets}")
    print(f"[finetune_batch] methods={methods}")
    print(f"[finetune_batch] seeds={seeds}")

    runs, skipped = [], 0
    for model_name in models:
        for dataset_name in datasets:
            for method in methods:
                cfg = _resolve_config(model_name, dataset_name, method, args)
                run_name = _run_name(model_name, dataset_name, method, cfg, seeds,
                                     args.seed_label)
                if (not args.per_seed and not args.force
                        and _result_exists(collection_name, run_name)):
                    skipped += 1
                    print(f"[finetune_batch] skip (exists): {run_name}")
                    continue
                if args.per_seed:
                    for sd in seeds:
                        rn = _run_name(model_name, dataset_name, method, cfg,
                                       [sd], str(sd))
                        if not args.force and (
                                _result_exists(collection_name, rn)
                                or _seed_done_in_multi(collection_name, run_name, sd)):
                            skipped += 1
                            print(f"[finetune_batch] skip (exists): {rn}")
                            continue
                        runs.append({"model": model_name, "dataset": dataset_name,
                                     "method": method, "cfg": cfg, "run_name": rn,
                                     "seed": sd})
                else:
                    runs.append({"model": model_name, "dataset": dataset_name,
                                 "method": method, "cfg": cfg,
                                 "run_name": run_name})

    sources = {r["cfg"]["source"] for r in runs}
    print(f"[finetune_batch] {len(runs)} runs to do, {skipped} already present "
          f"(hyperparameters from: {', '.join(sorted(sources)) or 'n/a'})")

    if args.dry_run:
        for r in runs:
            print("  " + " ".join(_build_command(r, collection_name, seeds, args)))
        print("[finetune_batch] dry run: nothing launched")
        return

    if not runs:
        print("--------------------------- Nothing to do")
        return

    if args.gpus:
        _launch_sharded(runs, collection_name, seeds, args)
    else:
        for i, run in enumerate(runs, 1):
            cmd = _build_command(run, collection_name, seeds, args)
            print(f"[finetune_batch] [{i}/{len(runs)}] {' '.join(cmd)}")
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                print(f"[finetune_batch] WARNING: exit {result.returncode} for "
                      f"{run['run_name']}; continuing with the rest of the sweep.")

    print("--------------------------- Batch complete")


if __name__ == "__main__":
    main()
