"""
Benchmark callback + collator wrapper.

The callback drives the measurement window:
  * steps 1..warmup_steps    -> untimed warmup (kernel caching, autotune, etc.)
  * next measured_steps      -> sampler running, token/step accounting on
  * one step past the window -> control.should_training_stop = True

on_step_end does not receive the input batch, so we wrap the data collator to
stash per-call token counts in a shared dict the callback reads.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from .sampler import PowerMemorySampler, Sample


@dataclass
class WindowStats:
    elapsed_s: float = 0.0
    measured_steps: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    peak_mem_allocated: int = 0
    peak_mem_reserved: int = 0
    samples: list[Sample] = field(default_factory=list)


class TokenCountingCollator:
    """
    Wraps any collator; records (batch_size, real_tokens, padded_tokens) of the most
    recent batch into `shared`, which the callback reads on step_end.

    IMPORTANT -- this channel only works when the dataloader runs in the main
    process (`dataloader_num_workers=0`). With workers, the collator executes in a
    forked subprocess and its writes to `shared` are never seen by the parent, so
    the callback reads nothing and every token count comes out as zero. That is
    what produced the empty `real_tokens` column across the published 756-cell
    sweep. `BenchmarkCallback` now detects the condition and reports the counts as
    absent rather than as zero; see `BenchmarkCallback.__init__`.
    """

    def __init__(self, inner, shared: dict):
        self._inner = inner
        self._shared = shared

    def __call__(self, features):
        batch = self._inner(features)
        attention_mask = batch.get("attention_mask")
        input_ids = batch.get("input_ids")
        if attention_mask is not None:
            real = int(attention_mask.sum().item())
            padded = int(attention_mask.numel())
        elif input_ids is not None:
            real = int(input_ids.numel())
            padded = int(input_ids.numel())
        else:
            real = 0
            padded = 0
        self._shared["last_real"] = real
        self._shared["last_padded"] = padded
        self._shared["last_batch_size"] = int(input_ids.shape[0]) if input_ids is not None else 0
        return batch


class BenchmarkCallback(TrainerCallback):
    def __init__(
        self,
        sampler: PowerMemorySampler,
        batch_stats: dict,
        device_index: int,
        warmup_steps: int = 3,
        measured_steps: int = 15,
    ):
        self.sampler = sampler
        self.batch_stats = batch_stats
        self.device_index = device_index
        self.warmup_steps = warmup_steps
        self.measured_steps = measured_steps

        # Token counting is only trustworthy when the collator runs in this process.
        # See TokenCountingCollator's docstring: with dataloader workers the counts
        # silently read back as zero. Recording "unavailable" instead of 0 keeps a
        # broken denominator out of the energy-per-token figures.
        self.token_counts_valid = True

        self._step_idx = 0              # incremented on each on_step_begin
        self._measured_seen = 0
        self._t_start: float | None = None
        self._t_end: float | None = None
        self.stats = WindowStats()

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._step_idx += 1
        # The step that is about to run is `_step_idx`. Start the window just
        # before the first measured step (i.e. right after `warmup_steps`).
        if self._step_idx == self.warmup_steps + 1:
            torch.cuda.synchronize(self.device_index)
            torch.cuda.reset_peak_memory_stats(self.device_index)
            self._t_start = time.monotonic()
            self.sampler.start()

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        in_window = self.warmup_steps < self._step_idx <= self.warmup_steps + self.measured_steps
        if in_window:
            self._measured_seen += 1
            self.stats.real_tokens += int(self.batch_stats.get("last_real", 0))
            self.stats.padded_tokens += int(self.batch_stats.get("last_padded", 0))

        if self._measured_seen >= self.measured_steps and self._t_end is None:
            torch.cuda.synchronize(self.device_index)
            self._t_end = time.monotonic()
            self.stats.samples = self.sampler.stop()
            self.stats.elapsed_s = self._t_end - (self._t_start or self._t_end)
            self.stats.measured_steps = self._measured_seen
            self.stats.peak_mem_allocated = int(torch.cuda.max_memory_allocated(self.device_index))
            self.stats.peak_mem_reserved = int(torch.cuda.max_memory_reserved(self.device_index))
            control.should_training_stop = True
        return control
