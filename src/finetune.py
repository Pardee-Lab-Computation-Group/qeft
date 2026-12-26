"""
Fine-tuning entry point: one (model, dataset, method) cell, looped over seeds.

Trains a protein language model on a downstream task and writes a per-epoch result
CSV, optionally the trained weights/adapters, per-sample test predictions, and a
provenance manifest.

Methods
-------
full    every weight is trained.
qlora   base weights quantized to NF4 (double quant, bf16 compute); LoRA adapters
        (r=8, alpha=32, dropout=0.05) plus the task head are trained.
lora    base weights in bf16, otherwise identical to qlora. The unquantized
        counterpart of qlora: holding the adapter config, the head, the splits and
        the seeds fixed, it isolates the effect of 4-bit storage alone. See
        `ProtModel._set_lora_for_model` for the dtype guard that makes the
        comparison valid.

Hyperparameters
---------------
`-e/--epochs`, `-l/--learning-rate`, `-bs/--batch-size`, `-p/--patience` and
`--metric` are all optional. For any (model, dataset, method) cell that has archived
runs, each one defaults to the value that cell actually trained with, read back out
of the runs themselves by `_constants/archived_run_configs.py`. A published cell
therefore reproduces from `-mn`, `-dn` and `-m` alone. `-m lora` resolves to its
paired `qlora` configuration, which is what keeps base-weight storage the only
difference between the two arms.

A cell with no archived run falls back to `MODEL_LEARNING_RATES`,
`MODEL_BATCH_SIZES`, `DEFAULT_EPOCHS` and `DEFAULT_PATIENCE` in
`_constants/run_defaults.py`, with the metric chosen by `ACCURACY_DATASETS`. A
flag given explicitly always wins over both. Every field's resolved value and its
source (archive / fallback default / CLI override) is printed at startup, so it is
never ambiguous which was used.

Subroutines
-----------
_fallback_config(model_name, dataset_name)
    Present-day defaults for a cell the archive does not cover. Entries are `None`
    where the model is absent from the per-model tables, which forces an explicit
    flag rather than a silently wrong value.
_resolve_hyperparameters(args)
    Merge CLI flags over the archived (or fallback) configuration, returning the
    values, the per-field source, and a one-line note naming the base used. Exits
    with an actionable message if a field ends up unset.
_print_resolved_config(values, sources, note)
    Report the merge result, one line per field, before any model is loaded.

Outputs (under `resources/output/<collection>/finetuning/`)
-----------------------------------------------------------
<run_name>.csv                 per-epoch train/eval loss and metric, one column set
                               per seed, with a final "test" row
<run_name>-seed-<s>/           saved model or adapter plus tokenizer (unless
                               --skip-save-model)
<run_name>-seed-<s>.manifest.json
                               hardware, library versions, git commit and the
                               resolved hyperparameters for that run
<run_name>-seed-<s>.predictions.csv
                               per-sample test predictions keyed by test-split row
                               index (with --save-predictions; not for token tasks)

Important details
-----------------
- The train/validation/test partition is 80/10/10 at a FIXED seed
  (`DATASET_SPLIT_SEED` = 11235), independent of the training seed. Predictions from
  different runs therefore join on `row_index`.
- Effective batch size is `--batch-size` x 4 (gradient accumulation is 4, set in
  `_finetune/finetune.py`), not `--batch-size`.
- The run name is built from the *resolved* hyperparameters, so a cell left to its
  archived defaults produces exactly the names the archive already uses. That is
  what lets `--eval-only` find an existing checkpoint without restating the
  configuration; an override changes the name and therefore the output paths.
- **Pin a single GPU.** With several visible, HuggingFace `Trainer` wraps the model
  in `DataParallel`: 4-bit runs crash, and full runs quietly train at a different
  per-device batch size. The script warns, but does not override your environment.
- This module deliberately imports no dataset class. `-dn/--dataset-name` is
  validated against `DATASET_NAMES` (`_constants/run_defaults.py`) and passed
  straight to `prep_model_and_dataset`; the name -> class dispatch and the
  per-dataset `Task` assignment live solely in `_finetune/prep.py`. Add a dataset
  there and in `DATASET_NAMES`, not here.

Usage
-----
    # reproduce an archived cell: model, dataset and method are enough -- epochs,
    # learning rate, batch size, patience and metric come from the archived run
    CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
        -mn esm2_t6_8m -dn gfp -m qlora -cn my_run --skip-wandb

    # the same for the unquantized LoRA arm (takes the paired qlora config),
    # with predictions kept for downstream top-k analysis
    CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
        -mn esm2_t36_3b -dn gfp -m lora -cn lora_arm --skip-wandb \
        --save-predictions

    # override one field; everything else still comes from the archive
    CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
        -mn esm2_t6_8m -dn gfp -m qlora -bs 16 -cn bs_sweep --skip-wandb

    # a model outside the per-model default tables: nothing can be resolved for
    # it, so give every hyperparameter explicitly
    CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
        -mn esm2_t48_15b -dn gfp -m qlora -e 20 -l 5e-5 -bs 32 -p 3 \
        --metric spearmanr -cn extras --skip-wandb

    # re-score an existing checkpoint without retraining (the resolved
    # hyperparameters must name the same run, so let them default)
    CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
        -mn esm2_t6_8m -dn gfp -m qlora -cn my_run \
        --eval-only --save-predictions --skip-wandb

For whole sweeps use `src/finetune_batch.py`, which resumes and shards across GPUs.
"""

import argparse
import os
from pathlib import Path
import json
import torch
import gc
from itertools import zip_longest

import wandb

from _constants.archived_run_configs import get_run_config
from _constants.paths import WANDB_PATH, stage_dir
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
from _finetune.prep import prep_model_and_dataset
from _models.ankh import AnkhModelVersion
from _models.prot_model import Task, ModelMethod
from _models.esm2 import ESM2ModelVersion
from _models.esmc import ESMCModelVersion
from _models.proteinglm import ProteinGLMModelVersion
from _models.prott5 import ProtT5ModelVersion

from _finetune.finetune import finetune_model
from _utils.deterministic import set_seed
from _utils.run_manifest import warn_if_multi_gpu

#: Hyperparameters that default to the archived configuration of the requested
#: cell. Order is the order they are reported in at startup; the second element is
#: the flag to name in messages, the third the key used by `get_run_config`.
_RESOLVED_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("epochs", "-e/--epochs", "epochs"),
    ("learning_rate", "-l/--learning-rate", "learning_rate"),
    ("batch_size", "-bs/--batch-size", "batch_size"),
    ("patience", "-p/--patience", "patience"),
    ("metric", "--metric", "metric_for_best_model"),
)


def _fallback_config(model_name: str, dataset_name: str) -> dict:
    """
    Defaults for a cell the archive does not cover.

    `learning_rate` and `batch_size` are `None` when the model is absent from the
    per-model tables. `_resolve_hyperparameters` turns such a `None` into a request
    for an explicit flag rather than substituting an arbitrary value.
    """
    return {
        "epochs": DEFAULT_EPOCHS,
        "learning_rate": MODEL_LEARNING_RATES.get(model_name),
        "batch_size": MODEL_BATCH_SIZES.get(model_name),
        "patience": DEFAULT_PATIENCE,
        "metric": "accuracy" if dataset_name in ACCURACY_DATASETS else "spearmanr",
    }


def _resolve_hyperparameters(args: argparse.Namespace) -> tuple[dict, dict, str]:
    """
    Merge the CLI flags over the configuration of the requested cell.

    Returns `(values, sources, note)`: the resolved value per field, where each came
    from ("archive", "fallback default" or "CLI override"), and a one-line
    description of the base that was used. Raises `SystemExit` if a field is still
    unset after the merge, naming the flag that has to be supplied.
    """
    cli = {
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "metric": args.metric,
    }

    try:
        cfg = get_run_config(args.model_name, args.dataset_name, args.method)
    except KeyError:
        base = _fallback_config(args.model_name, args.dataset_name)
        base_source = "fallback default"
        note = (
            f"no archived run for {args.model_name}/{args.dataset_name}/"
            f"{args.method}; unset fields come from _constants/run_defaults.py"
        )
    else:
        base = {field: cfg[cfg_key] for field, _, cfg_key in _RESOLVED_FIELDS}
        base_source = "archive"
        archived_as = "qlora (paired arm)" if args.method == "lora" else args.method
        note = (
            f"archived run config for {args.model_name}/{args.dataset_name}/"
            f"{archived_as}"
        )

    values, sources = {}, {}
    for field, _, _ in _RESOLVED_FIELDS:
        if cli[field] is not None:
            values[field], sources[field] = cli[field], "CLI override"
        else:
            values[field], sources[field] = base[field], base_source

    unset = [flag for field, flag, _ in _RESOLVED_FIELDS if values[field] is None]
    if unset:
        raise SystemExit(
            f"[finetune] {note}.\n"
            f"[finetune] No default is available for: {', '.join(unset)}.\n"
            "[finetune] Pass them explicitly, or pick a cell that has archived runs."
        )
    return values, sources, note


def _print_resolved_config(values: dict, sources: dict, note: str) -> None:
    """Report the merge, one line per field, before anything is loaded."""
    print(f"[finetune] Hyperparameter source: {note}")
    for field, flag, _ in _RESOLVED_FIELDS:
        print(f"[finetune]   {flag:<20} {values[field]!s:<12} ({sources[field]})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-pn",
        "--project-name",
        type=str,
        required=False,
        help="Name of project for WandB"
    )
    # `-mn` also accepts the models `_finetune/prep.py` can build that are not in
    # ALL_MODELS. Those have no entry in the per-model default tables, so their
    # hyperparameters must be given explicitly.
    _FT_MODEL_CHOICES = sorted(set(ALL_MODELS) | {
        "esm2_t48_15b", "prott5_full", "protgpt2", "prollama", "ankh_large",
    })
    parser.add_argument(
        "-mn",
        "--model-name",
        type=str.lower,
        required=True,
        help="Which model to train (and optional size variant)",
        choices=_FT_MODEL_CHOICES,
    )
    parser.add_argument(
        "-dn",
        "--dataset-name",
        type=str.lower,
        required=True,
        help=f"Which dataset to train on: {', '.join(sorted(DATASET_NAMES))}.",
        choices=sorted(DATASET_NAMES),
    )
    parser.add_argument(
        "-m",
        "--method",
        type=str.lower,
        required=True,
        help=(
            "full (all weights), qlora (NF4 base + LoRA adapters), or "
            "lora (bf16 base + LoRA adapters -- the unquantized counterpart of qlora)"
        ),
        choices=["full", "qlora", "lora"],
    )
    parser.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=None,
        help=(
            "How many epochs to train. Default: the archived run's value for this "
            "cell, else DEFAULT_EPOCHS."
        ),
    )
    parser.add_argument(
        "-l",
        "--learning-rate",
        type=float,
        default=None,
        help=(
            "Initial learning rate. Default: the archived run's value for this "
            "cell, else the model's entry in MODEL_LEARNING_RATES."
        ),
    )
    parser.add_argument(
        "-bs",
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Per-device batch size (effective batch size is this x 4). Default: the "
            "archived run's value for this cell, else the model's entry in "
            "MODEL_BATCH_SIZES."
        ),
    )
    parser.add_argument(
        "-opt",
        "--optimizer",
        type=str,
        help="Optimizer used for training.",
        default="adamw_torch",
    )
    parser.add_argument(
        "--metric",
        type=str.lower,
        choices=["spearmanr", "accuracy"],
        help=(
            "Evaluation and model-selection metric. Default: the archived run's "
            "value for this cell, else accuracy for the token-level task and "
            "spearmanr for the rest."
        ),
        default=None,
    )
    # parser.add_argument("-rn", "--run-name", type=str, help="Name of the run.")
    parser.add_argument(
        "-s",
        "--seeds",
        type=int,
        nargs="+",
        action="extend",
        help="The random seed(s) for this run.",
    )
    parser.add_argument(
        "-cn",
        "--collection-name",
        type=str.lower,
        help="Collection folder (under resources/output/) — defaults to a fresh datetime string.",
        default=None,
    )
    parser.add_argument(
        "--skip-wandb",
        action="store_true",
        help="Skip W&B."
    )
    parser.add_argument(
        "--skip-save-model",
        action="store_true",
        help="Whether to save the final finetuned model."
    )
    parser.add_argument(
        "-p",
        "--patience",
        type=int,
        default=None,
        help=(
            "Early-stopping patience, in epochs. Default: the archived run's value "
            "for this cell, else DEFAULT_PATIENCE."
        ),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run eval on test set only from saved model."
    )
    parser.add_argument(
        "--seed-label",
        type=str,
        default=None,
        help=(
            "Override the seed-list portion of the run name. Use when one seed of a "
            "multi-seed run is executed on its own machine: `--seeds 20 "
            "--seed-label 4_20_11235` names its outputs as part of the full set, so "
            "the per-seed CSVs merge and the checkpoint directories match the "
            "archive convention. Default: the seeds actually run."
        )
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help=(
            "Write per-sample test predictions to <run_name>.predictions.csv, keyed "
            "by test-split row index. Ignored for the token-level task."
        )
    )

    args = parser.parse_args()

    project_name = args.project_name
    model_name = args.model_name.lower()
    dataset_name = args.dataset_name.lower()
    method = args.method

    # The archived runs record what produced the published results; the
    # run_defaults tables hold what the code would pick today. The archive wins,
    # the tables are the fallback, an explicit flag beats both, and the source of
    # every resolved field is printed below.
    resolved, resolved_sources, resolved_note = _resolve_hyperparameters(args)
    number_of_epochs = resolved["epochs"]
    learning_rate = resolved["learning_rate"]
    batch_size = resolved["batch_size"]
    metric = resolved["metric"]
    patience = resolved["patience"]

    optimizer = args.optimizer
    seeds = args.seeds or list(SEEDS)
    skip_wandb = args.skip_wandb
    collection_name = resolve_collection_name(args.collection_name)
    save_model = not args.skip_save_model
    eval_only = args.eval_only
    save_predictions = args.save_predictions
    print(f"[finetune] Collection: {collection_name}")
    _print_resolved_config(resolved, resolved_sources, resolved_note)

    # Trainer silently wraps in DataParallel when several GPUs are visible, which
    # changes the effective batch size and breaks 4-bit runs outright. Launches
    # should pin one device; this makes an unpinned run obvious in the log.
    warn_if_multi_gpu()

    results = []
    seed_label = args.seed_label or "_".join(str(x) for x in seeds)
    run_name = (
        f"{model_name}-{dataset_name}-{method}-e-{number_of_epochs}-p-{patience}-" +
        f"lr-{learning_rate}-bs-{batch_size}-seeds-{seed_label}"
    )

    output_dir = str(stage_dir("finetuning", collection_name))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for seed in seeds:
        set_seed(seed)

        (
            model_class, 
            model_instance, 
            dataset, 
            dataset_task
        ) = prep_model_and_dataset(model_name, method, dataset_name)

        if not skip_wandb:
            wandb.init(project=project_name, dir=WANDB_PATH)
            wandb.run.name = run_name

        print(
            f"\nStarting {'finetuning' if not eval_only else 'testing'}...\n",
            "-----------------------\n",
            f"Model: {model_name}\n",
            f"Model quant type: {method}\n",
            f"Datadataset: {dataset_name}\n",
            f"   Input column: {dataset.input_col_name}\n",
            f"   Target column: {dataset.target_col_name}\n",
            f"Task: {dataset_task}\n",
            f"Batch size: {batch_size}\n",
            f"Learning rate: {learning_rate}\n",
            f"Epochs: {number_of_epochs}\n",
            f"Early Stopping Patience: {patience}\n",
            f"Seed: {seed}\n"
            "-----------------------\n",
        )

        logs = finetune_model(
            model_class,
            model_instance,
            dataset,
            batch_size,
            dataset.input_col_name,
            dataset.target_col_name,
            dataset_task,
            "epoch",
            number_of_epochs,
            learning_rate,
            optimizer=optimizer,
            early_stopping_patience=patience,
            run_name=run_name+f"-seed-{seed}",
            eval_metric=metric,
            seed=seed,
            skip_wandb=skip_wandb,
            save_model=save_model,
            model_output_dir=output_dir,
            eval_only=eval_only,
            save_predictions=save_predictions,
            manifest_extra={
                "model_name": model_name,
                "dataset_name": dataset_name,
            },
        )

        # Extract the results
        test_eval = logs[-1]
        logs = logs[:-2]
        trains, evals = logs[::2], logs[1::2]
        res = [
            (round(t['epoch']), t["loss"], e["eval_loss"], e[f"eval_{metric}"])
            for t, e in zip(trains, evals)
        ]
        res.append(("test", "test", test_eval["eval_loss"], test_eval[f"eval_{metric}"]))
        res = [[str(x) for x in r] for r in res]
        results.append(res)

        print("\nRun complete...\n\n")

        del model_instance
        del dataset
        gc.collect()
        torch.cuda.empty_cache()
        print("Allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
        print("Reserved:", torch.cuda.memory_reserved() / 1024**2, "MB")

    # Align the seeds before writing.
    #
    # Each seed's `results` is [epoch rows..., test row]. Early stopping lets seeds
    # stop at different epochs, so zipping them directly would put each seed's test
    # row on a different line, under an epoch label taken from the first seed.
    #
    # Padding every seed's epoch block to the longest before appending its test row
    # puts every seed's test value on one final `test` line.
    per_seed = [(r[:-1], r[-1]) for r in results]
    max_epochs = max((len(epoch_rows) for epoch_rows, _ in per_seed), default=0)
    blank = ["", "", "", ""]
    aligned = [
        list(epoch_rows) + [blank] * (max_epochs - len(epoch_rows)) + [test_row]
        for epoch_rows, test_row in per_seed
    ]

    with open(f"{output_dir}/{run_name}.csv", mode="a", newline="") as f:
        header = (
            "epoch",
            *[f"train_loss_seed_{x}" for x in seeds],
            *[f"eval_loss_seed_{x}" for x in seeds],
            *[f"eval_{metric}_seed_{x}" for x in seeds]
        )
        lines = [header]
        for row_idx, all_replicate_iter in enumerate(zip(*aligned)):
            _, train_losses, eval_losses, eval_metrics = zip(*all_replicate_iter)
            label = "test" if row_idx == max_epochs else str(row_idx + 1)
            lines.append((label, *train_losses, *eval_losses, *eval_metrics))
        f.writelines(",".join(str(x) for x in line)+"\n" for line in lines)
    print("Clearing")
