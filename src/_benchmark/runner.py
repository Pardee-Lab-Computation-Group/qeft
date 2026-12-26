"""
Single-cell runner for the benchmark.

Owns one (model, method, batch_size, seed) combination end-to-end:
  * prep model + dataset via the existing finetune prep helpers
  * build a no-eval / no-save / no-log Trainer
  * attach the benchmark callback (which manages the measurement window)
  * run `trainer.train()` to exhaustion of the window (callback stops it)
  * write a JSON summary to {OUTPUT_PATH}/{collection}/benchmark/{...}.json

OOM and other exceptions are caught and written out as status="oom" /
status="error" JSON so the orchestrator can continue the sweep.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import traceback
from typing import Any

import torch
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from _constants.paths import stage_dir
from _finetune.prep import prep_model_and_dataset
from _finetune.processing import prepare_dataset_for_training
from _utils.deterministic import set_seed

from .callback import BenchmarkCallback, TokenCountingCollator
from .metrics import summarize, write_result
from .sampler import PowerMemorySampler


def _result_path(collection_name: str, model_name: str, method: str,
                 batch_size: int, seed: int, output_dir: str | None = None) -> str:
    base = output_dir or str(stage_dir("benchmark", collection_name))
    fname = f"{model_name}_{method}_bs{batch_size}_seed{seed}.json"
    return os.path.join(base, fname)


def _hw_info(device_index: int, nvml_ok: bool) -> dict[str, Any]:
    try:
        name = torch.cuda.get_device_name(device_index)
    except Exception:
        name = None
    return {
        "gpu_name": name,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "nvml": nvml_ok,
        "device_index": device_index,
    }


def _config_block(
    model_name: str, method: str, batch_size: int, seed: int,
    learning_rate: float, max_length: int,
    warmup_steps: int, measured_steps: int, sample_period_s: float,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "method": method,
        "dataset": "gfp",
        "batch_size": batch_size,
        "grad_accum": 1,
        "seq_len": max_length,
        "dtype": "bf16",
        "gradient_checkpointing": True,
        "seed": seed,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "sample_period_s": sample_period_s,
    }


def run_one(
    model_name: str,
    method: str,
    batch_size: int,
    seed: int,
    collection_name: str,
    learning_rate: float,
    warmup_steps: int = 3,
    measured_steps: int = 15,
    sample_period_s: float = 0.2,
    max_length: int = 256,
    output_dir: str | None = None,
) -> str:
    """Runs one benchmark cell. Returns the path to the written JSON."""
    device_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    out_path = _result_path(collection_name, model_name, method, batch_size, seed, output_dir)
    config = _config_block(
        model_name, method, batch_size, seed, learning_rate, max_length,
        warmup_steps, measured_steps, sample_period_s,
    )

    sampler = PowerMemorySampler(device_index=device_index, period_s=sample_period_s)
    hw = _hw_info(device_index, sampler.nvml_ok)

    model_instance = None
    trainer = None
    callback: BenchmarkCallback | None = None
    status = "ok"
    error_message: str | None = None

    try:
        set_seed(seed)

        model_class, model_instance, dataset, task = prep_model_and_dataset(
            model_name, method, "gfp"
        )

        split = prepare_dataset_for_training(
            dataset, model_class,
            feature_column=dataset.input_col_name,
            target_column=dataset.target_col_name,
            seed=seed,
            trunc_side="right",
            map_ds=["train"],
        )

        inner_collator = DataCollatorWithPadding(
            tokenizer=model_class.tokenizer,
            padding="max_length",
            max_length=max_length,
            pad_to_multiple_of=8,
        )
        batch_stats: dict[str, int] = {}
        collator = TokenCountingCollator(inner_collator, batch_stats)

        run_output_dir = os.path.join(
            str(stage_dir("benchmark", collection_name)),
            "_trainer",
            f"{model_name}_{method}_bs{batch_size}_seed{seed}",
        )
        training_args = TrainingArguments(
            output_dir=run_output_dir,
            bf16=True,
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            remove_unused_columns=False,
            dataloader_pin_memory=True,
            dataloader_num_workers=2,
            do_eval=False,
            eval_strategy="no",
            save_strategy="no",
            logging_strategy="no",
            save_total_limit=0,
            num_train_epochs=1,
            max_steps=warmup_steps + measured_steps + 1,
            label_names=["labels"],
            optim="adamw_torch",
            report_to="none",
            seed=seed,
        )

        model_instance.config.use_cache = False
        try:
            model_instance.gradient_checkpointing_enable()
        except Exception:
            pass

        callback = BenchmarkCallback(
            sampler=sampler,
            batch_stats=batch_stats,
            device_index=device_index,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
        )
        # The collator's token counts cross a process boundary when the dataloader
        # uses workers, and are lost. `dataloader_num_workers` is deliberately left
        # at its published value so new cells stay comparable with the archived
        # 756-cell sweep -- the counts are marked invalid instead, so that per-token
        # energy is reported as absent rather than as a division by zero.
        callback.token_counts_valid = training_args.dataloader_num_workers == 0
        trainer = Trainer(
            model=model_instance,
            args=training_args,
            train_dataset=split["train"],
            data_collator=collator,
            callbacks=[callback],
        )

        trainer.train()

        if callback.stats.measured_steps != measured_steps:
            status = "error"
            error_message = (
                f"measured_steps={callback.stats.measured_steps} != "
                f"expected {measured_steps} (dataloader exhausted too early?)"
            )

    except torch.cuda.OutOfMemoryError as e:
        status = "oom"
        error_message = repr(e)
    except Exception as e:
        status = "error"
        error_message = f"{e!r}\n{traceback.format_exc()}"

    benchmark_block: dict[str, Any] | None = None
    if status == "ok" and callback is not None:
        benchmark_block = summarize(callback.stats, batch_size=batch_size,
                              token_counts_valid=callback.token_counts_valid)

    payload = {
        "status": status,
        "error": error_message,
        "config": config,
        "benchmark": benchmark_block,
        "hw": hw,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_result(out_path, payload)
    print(f"[benchmark] {status}: {out_path}")

    # Cleanup
    try:
        if trainer is not None:
            del trainer
        if model_instance is not None:
            del model_instance
    except Exception:
        pass
    sampler.stop()
    sampler.shutdown()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path
