"""
The fine-tuning loop itself: dataset preparation, Trainer setup, train/eval, and the
artefacts written alongside a run.

`finetune_model` is the single entry point. It builds the 80/10/10 split at a fixed
seed, configures `TrainingArguments`, trains with early stopping on the validation
metric, evaluates on the test split, and returns the per-epoch log list that
`src/finetune.py` turns into a result CSV.

Subroutines
-----------
finetune_model             Train (or, with `eval_only`, only score) one run.
_save_test_predictions     Per-sample test predictions keyed by test-split row index.
_write_run_manifest        Hardware/version/config provenance sidecar.

Important details
-----------------
- `dataset_seed` (default `DATASET_SPLIT_SEED` = 11235) fixes *which* sequences land
  in each split and is independent of the training `seed`. Every published model was
  trained and evaluated under this value, and anything that scores the held-out split
  must pass it: a different seed overlaps "held-out" data with training data.
- Gradient accumulation is fixed at 4, so the effective batch size is four times the
  `batch_size` argument.
- The `eval_only` path reloads weights by method: full runs from `model.safetensors`,
  adapter runs (`qlora` and `lora`) from `adapter_model.safetensors`. The method is
  read from `model_instance.model_method`, not inferred from the run name, because
  `lora` run names contain neither "full" nor "qlora".
- The best intermediate checkpoint is deleted after training; only the final saved
  model is kept.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import (
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback
)
import json
from safetensors.torch import load_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME
from peft import set_peft_model_state_dict

from _constants.paths import MODELS_PATH, OUTPUT_PATH
from _constants.run_defaults import DATASET_SPLIT_SEED
from _models.prot_model import ProtModel, Task
from _utils.run_manifest import collect_manifest, write_manifest
from .metrics import compute_metric_spearmanr, compute_metrics_accuracy, preprocess_logits_for_metrics
from .processing import prepare_dataset_for_training


class CustomLogger(TrainerCallback):
    def __init__(self):
        super().__init__()
        self.logs = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.logs.append(logs)


def _load_full_state_dict(run_dir: Path) -> dict:
    """Read a full fine-tuning checkpoint, sharded or not.

    Transformers writes a single `SAFE_WEIGHTS_NAME` up to a size threshold and
    splits into `model-0000k-of-0000n.safetensors` plus a `SAFE_WEIGHTS_INDEX_NAME`
    above it. Both layouts have to be handled: ESM-2 3B is the only model here
    large enough to be sharded, and a sharded run directory holds no
    `model.safetensors` at all.

    `transformers.modeling_utils.load_sharded_checkpoint` would cover the same
    ground, but it loads straight into the model and returns only the key
    report. The caller needs the raw state dict: it compares storage pointers
    against it to tell a genuinely unloaded parameter from a tied one, which is
    what distinguishes a silently random embedding from a correct T5 load. The
    canonical filenames are taken from transformers rather than written out.
    """
    single = run_dir / SAFE_WEIGHTS_NAME
    if single.is_file():
        return load_file(single)

    index = run_dir / SAFE_WEIGHTS_INDEX_NAME
    if not index.is_file():
        raise FileNotFoundError(
            f"Neither {SAFE_WEIGHTS_NAME} nor {SAFE_WEIGHTS_INDEX_NAME} "
            f"in {run_dir}")
    with index.open() as fh:
        shards = sorted(set(json.load(fh)["weight_map"].values()))
    state: dict = {}
    for shard in shards:
        state.update(load_file(run_dir / shard))
    print(f"[eval-only] loaded {len(state)} tensors from {len(shards)} shards")
    return state


def finetune_model(
    model_class: ProtModel,
    model_instance: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size,
    feature_column: str,
    target_column: str,
    task: Task,
    evaluation_strategy="epoch",
    num_train_epochs: int = 10,
    learning_rate: float = 5e-5,
    optimizer: str = "adamw_torch",
    early_stopping_patience: int = 3,
    run_name: str | None = None,
    eval_metric: str = "spearmanr",
    seed: int = 42,
    dataset_seed: int = DATASET_SPLIT_SEED,
    skip_wandb: bool = False,
    save_model: bool = True,
    model_output_dir: str = "",
    eval_only: bool = False,
    save_predictions: bool = False,
    manifest_extra: dict | None = None
) -> list:
    """
    task: One of ["classification", "regression", "causal", "masked", "token"]
    method: One of ["full", "lora", "qlora"]
    evaluation_strategy: One of ["steps", "epoch, no"]
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if task == "token":
        data_collator = DataCollatorForTokenClassification(
            tokenizer=model_class.tokenizer,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
            return_tensors="pt"
        )
    else:
        data_collator = DataCollatorWithPadding(
            tokenizer=model_class.tokenizer,
            pad_to_multiple_of=8
        )

    trunc_side = "right"
    
    split = prepare_dataset_for_training(
        dataset, 
        model_class, 
        feature_column, 
        target_column, 
        seed=dataset_seed,
        trunc_side=trunc_side,
        map_ds=["train", "validation", "test"] if not eval_only else ["test"]
    )

    
    try:
        model_instance.to(device)
    except:
        pass

    if eval_metric == "spearmanr":
        compute_metrics = compute_metric_spearmanr
        greater_is_better = True
    elif eval_metric == "accuracy":
        compute_metrics = compute_metrics_accuracy
        greater_is_better = True
    else:
        raise ValueError("Invalid compute metric selected")

    training_args = TrainingArguments(
        output_dir=f"{model_output_dir}/{run_name}",
        bf16=True,
        learning_rate=learning_rate,
        per_device_eval_batch_size=batch_size,
        per_device_train_batch_size=batch_size,
        gradient_checkpointing=True,
        gradient_accumulation_steps=4,
        
        save_safetensors=True,
        save_total_limit=1,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,

        do_eval=True,
        eval_strategy=evaluation_strategy,
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=eval_metric,
        greater_is_better=greater_is_better,

        num_train_epochs=num_train_epochs,
        label_names=["labels"],

        optim=optimizer,
        run_name=run_name,
        report_to="none" if skip_wandb else "wandb",
        seed=seed,
    )

    custom_logger = CustomLogger()

    # ---------- Eval only
    if eval_only:
        assert run_name
        # The method is read off the model (set by `ProtModel.init_model`) rather
        # than sniffed from the run name: run names for the unquantized `lora` arm
        # contain neither "full" nor the substring "qlora", so name-sniffing
        # misclassifies them.
        run_method = str(getattr(model_instance, "model_method", "") or "")
        if not run_method:
            if "full" in run_name:
                run_method = "full"
            elif "qlora" in run_name:
                run_method = "qlora"
            elif "-lora-" in run_name:
                run_method = "lora"
            else:
                raise Exception(
                    f"Cannot determine the method for run {run_name!r}: the model "
                    "carries no `model_method` and the name is not recognisable."
                )

        if run_method == "full":
            state_dict = _load_full_state_dict(Path(model_output_dir) / run_name)
            missing, unexpected = model_instance.load_state_dict(state_dict, strict=False)
            if len(missing) or len(unexpected):
                print(f"missing {missing}")
                print(f"unexpected {unexpected}")
                # A safetensors checkpoint stores each tensor once, so a tied
                # parameter appears under one name only. Every T5-family encoder
                # here ties `encoder.embed_tokens.weight` to `shared.weight`, so
                # that key is missing from the FILE while being fully restored in
                # the MODEL. Re-tying and then checking storage identity -- rather
                # than trusting the name -- distinguishes that from a genuinely
                # unloaded parameter, which would otherwise silently score a
                # randomly initialised embedding.
                model_instance.tie_weights()
                # `state_dict()` is used rather than `named_parameters()` because
                # the latter de-duplicates aliases and so does not even list the
                # key being explained; the former lists both names of a tied
                # tensor, which is exactly the comparison needed.
                model_sd = model_instance.state_dict()
                loaded_ptrs = {
                    model_sd[k].data_ptr() for k in state_dict if k in model_sd
                }

                def _excused(key: str) -> bool:
                    if "position_embedding" in key:
                        return True
                    t = model_sd.get(key)
                    return t is not None and t.data_ptr() in loaded_ptrs

                unresolved = [k for k in [*missing, *unexpected] if not _excused(k)]
                if unresolved:
                    raise Exception(f"Model state loading error: missing {missing} | unexpected {unexpected}")
                print(f"[eval-only] {len(missing)} missing key(s) resolved as tied "
                      "or position-embedding parameters; load is complete.")
        elif run_method in ("qlora", "lora"):
            adapter_state = load_file(Path(model_output_dir)/run_name/"adapter_model.safetensors")
            set_peft_model_state_dict(model_instance, adapter_state)
        else:
            raise Exception(f"Unsupported method {run_method!r} for eval-only loading.")

        training_args.eval_strategy = "no"
        trainer = Trainer(
            model=model_instance,
            args=training_args,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            data_collator=data_collator,
            callbacks=[
                custom_logger
            ]
        )
        trainer.evaluate(split["test"])
        if save_predictions:
            _save_test_predictions(
                trainer, split["test"], task, model_output_dir, run_name
            )
        return custom_logger.logs


    # ---------- Train & Test
    model_instance.config.use_cache = False
    model_instance.gradient_checkpointing_enable()
    trainer = Trainer(
        model=model_instance,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["validation"],
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        data_collator=data_collator,
        callbacks=[
            custom_logger,
            EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)
        ]
    )

    trainer.train()

    # This final test eval is also appended to logs via custom_logger on Trainer callbacks
    metrics = trainer.evaluate(split["test"])

    if save_model:
        trainer.save_model(
            f"{model_output_dir}/{run_name}"
        )
        model_class.tokenizer.save_pretrained(
            f"{model_output_dir}/{run_name}",
            safe_serialization=False
        )

    if save_predictions:
        _save_test_predictions(
            trainer, split["test"], task, model_output_dir, run_name
        )

    _write_run_manifest(
        model_instance, training_args, task, run_name, model_output_dir,
        metrics, manifest_extra
    )

    import shutil, os
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt and os.path.isdir(best_ckpt):
        shutil.rmtree(best_ckpt)

    return custom_logger.logs


def _save_test_predictions(
    trainer,
    test_split,
    task: Task,
    model_output_dir: str,
    run_name: str | None,
) -> None:
    """
    Dump per-sample test-set predictions as `<run_name>.predictions.csv`.

    Keyed by the test-split row index, which is reproducible because the split seed
    is fixed (`dataset_seed=11235`), so predictions from different runs join on
    `row_index` without re-running anything; the top-k precision analysis reads
    these files instead of retraining.

    Skipped for token-level tasks: per-residue outputs are ragged, far larger, and
    ranking metrics do not apply to them.
    """
    if task == Task.TOKEN:
        print("[predictions] skipped: not meaningful for the token-level task")
        return
    if not run_name:
        print("[predictions] skipped: no run name")
        return

    try:
        output = trainer.predict(test_split)
    except Exception as exc:  # noqa: BLE001
        print(f"[predictions] WARNING: predict() failed, nothing written: {exc}")
        return

    preds = np.asarray(output.predictions).squeeze()
    labels = np.asarray(output.label_ids).squeeze()

    path = Path(model_output_dir) / f"{run_name}.predictions.csv"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("row_index,prediction,label\n")
            for i, (p, l) in enumerate(zip(preds.tolist(), labels.tolist())):
                fh.write(f"{i},{p},{l}\n")
        print(f"[predictions] wrote {len(preds)} rows -> {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[predictions] WARNING: could not write {path}: {exc}")


def _write_run_manifest(
    model_instance,
    training_args,
    task: Task,
    run_name: str | None,
    model_output_dir: str,
    metrics: dict | None,
    manifest_extra: dict | None,
) -> None:
    """
    Write the provenance sidecar for a completed run.

    Records the hardware, library versions, git state and resolved hyperparameters
    that produced this run, so which GPU produced which number is recoverable from
    the run's own outputs. Failures here are reported and swallowed: a finished run
    must not be lost to its own bookkeeping.
    """
    if not run_name:
        return
    try:
        config = {
            "learning_rate": training_args.learning_rate,
            "batch_size": training_args.per_device_train_batch_size,
            "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
            "epochs": int(training_args.num_train_epochs),
            "weight_decay": training_args.weight_decay,
            "warmup_steps": training_args.warmup_steps,
            "lr_scheduler_type": str(training_args.lr_scheduler_type),
            "optim": str(training_args.optim),
            "max_grad_norm": training_args.max_grad_norm,
            "bf16": training_args.bf16,
            "gradient_checkpointing": training_args.gradient_checkpointing,
            "metric_for_best_model": training_args.metric_for_best_model,
            "seed": training_args.seed,
            "dataset_seed": DATASET_SPLIT_SEED,
            "task": str(task),
        }
        if metrics:
            config["final_test_metrics"] = {
                k: v for k, v in metrics.items() if isinstance(v, (int, float))
            }

        manifest = collect_manifest(
            run_name=run_name,
            model_name=str(manifest_extra.get("model_name", "")) if manifest_extra else "",
            dataset_name=str(manifest_extra.get("dataset_name", "")) if manifest_extra else "",
            method=str(getattr(model_instance, "model_method", "") or ""),
            config=config,
            dtype_audit=getattr(model_instance, "base_dtype_histogram", None),
        )
        write_manifest(manifest, model_output_dir, run_name)
    except Exception as exc:  # noqa: BLE001
        print(f"[manifest] WARNING: could not record manifest for {run_name}: {exc}")
