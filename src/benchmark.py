"""
Benchmark entry point for a single (model, method, batch_size, seed) cell.

One run writes one JSON at:
    {OUTPUT_PATH}/{collection_name}/benchmark/{model}_{method}_bs{N}_seed{S}.json

--------------------------------------------------------------------------------
HOW IT WORKS
--------------------------------------------------------------------------------

A run is a *measurement window* inside a HuggingFace Trainer loop — not a real
fine-tune. The Trainer has eval/save/logging disabled and is stopped by
`BenchmarkCallback` once the window is full. Lifecycle of one cell:

    step 1..warmup_steps          warmup — kernels JIT, allocator settles,
                                  cuDNN autotune picks kernels. NOT measured.
    step warmup_steps + 1         window opens:
                                    * torch.cuda.synchronize()
                                    * torch.cuda.reset_peak_memory_stats()
                                    * sampler thread starts (5 Hz by default)
                                    * t_start = time.monotonic()
    next measured_steps           in-window: per-batch token counts and step
                                  counts accumulate; sampler keeps polling.
    end of last measured step     window closes:
                                    * torch.cuda.synchronize()
                                    * t_end = time.monotonic()
                                    * sampler.stop() returns the sample list
                                    * peak_mem_* read from torch.cuda
                                    * control.should_training_stop = True

Defaults: 3 warmup steps, 15 measured steps, 0.2 s sample period, max_length=256
(GFP sequences are ~236 AA so padding fills to 256, pad_to_multiple_of=8).
`gradient_accumulation_steps=1` so the batch_size axis = physical batch size.
bf16 + gradient_checkpointing on, matching real fine-tune runs.

OOMs and other exceptions are caught in the runner and written out as
status="oom" / status="error" so the orchestrator can keep sweeping.

--------------------------------------------------------------------------------
JSON SCHEMA
--------------------------------------------------------------------------------

Top level: {status, error, config, benchmark, hw, written_at}

    status      "ok" | "oom" | "error". On non-ok, `benchmark` is null and
                `error` carries the message.
    config      Echoes the run knobs (model, method, dataset, batch_size,
                grad_accum, seq_len, dtype, gradient_checkpointing, seed,
                learning_rate, warmup_steps, measured_steps, sample_period_s).
    hw          {gpu_name, cuda, torch, nvml, device_index}. `nvml=false`
                means power readings were unavailable on this box; all
                energy/power fields in `benchmark` will be null.
    written_at  Local timestamp string.

`benchmark` block (present only when status == "ok"):

    Time
      elapsed_s                Wall-clock between t_start and t_end
                               (monotonic), bracketed by cuda.synchronize()
                               so timing is not racing kernel launches.

    Power & energy (null if NVML unavailable)
      avg_power_w              Time-weighted average GPU power across the
                               window. Trapezoidal rule on consecutive
                               (t_i, P_i) samples: integral / total_dt.
                               Time-weighted, not arithmetic mean, so
                               unevenly spaced polls do not skew the result.
      energy_j                 avg_power_w * elapsed_s — the mean rate above
                               carried across the FULL window. The raw
                               trapezoid spans first sample to last sample,
                               which is up to two sample periods short of the
                               window; see `_benchmark/metrics.py` for why the
                               difference matters only at short windows.
      n_power_samples          Count of samples where NVML returned a power
                               reading (~ elapsed_s / sample_period_s).
      sampled_span_s           Seconds between first and last power sample.
      window_coverage          sampled_span_s / elapsed_s. 1.0 means the polls
                               covered the window; well below 1 means energy
                               rests on extrapolating a handful of samples, and
                               the cell wants a longer window.

    NOTE ON SHORT WINDOWS. NVML power on Ampere and newer is a rolling ~1 s
    average, so with the default 3 warmup steps a window of a few seconds
    reports power partly accumulated during warmup. Keep the window well above
    a second. Some cells in the archived benchmark collections do have windows
    of only a few seconds -- the smallest models at the smallest batch sizes
    finish 15 steps quickly; they are identified from `elapsed_s` (with
    `window_coverage` showing how much of the window the polls spanned) and
    the downstream analyses substitute a longer-window re-measurement for
    them, so no published energy or throughput number rests on a short window.

    Memory (all four are reported — see "similar metrics" below)
      steady_mem_allocated_mb  Mean of torch.cuda.memory_allocated() across
                               in-window samples. Live tensor bytes.
      steady_mem_reserved_mb   Mean of torch.cuda.memory_reserved() across
                               in-window samples. Allocator footprint
                               (live tensors + cached free blocks).
      peak_mem_allocated_mb    torch.cuda.max_memory_allocated(), read at
                               window end after a reset at window start.
                               Catches transient peaks polls would miss.
      peak_mem_reserved_mb     torch.cuda.max_memory_reserved(), same.
      n_mem_samples            Number of memory samples taken in the window
                               (== total sampler ticks).

    Throughput
      steps_per_s              measured_steps / elapsed_s
      samples_per_s            (measured_steps * batch_size) / elapsed_s
      real_tokens_per_s        real_tokens / elapsed_s
      padded_tokens_per_s      padded_tokens / elapsed_s

    Token totals over the window (raw counts, not rates)
      real_tokens              Sum of attention_mask.sum() per measured
                               batch — non-pad positions only.
      padded_tokens            measured_steps * batch_size * seq_len —
                               every position including pads.

    Energy efficiency (null if power unavailable)
      joules_per_step          energy_j / measured_steps
      joules_per_sample        energy_j / (measured_steps * batch_size)
      joules_per_real_token    energy_j / real_tokens
      joules_per_padded_token  energy_j / padded_tokens

--------------------------------------------------------------------------------
SIMILAR METRICS — WHAT'S THE DIFFERENCE
--------------------------------------------------------------------------------

steady_mem_* vs peak_mem_*
    Steady is the *average* footprint across the window — what `nvidia-smi`
    would show if you watched it. Peak is the *worst-case* spike during the
    window. Peak comes from PyTorch's max-tracker (which sees every alloc,
    not just every poll), so peak is the reliable upper bound. Use peak to
    size a GPU; use steady to compare configurations apples-to-apples.

mem_allocated vs mem_reserved
    Allocated = bytes belonging to live tensors right now.
    Reserved  = bytes the PyTorch caching allocator currently holds — live
                tensors + free cached blocks waiting for reuse. Always
                reserved >= allocated.
    Reserved is the "real" VRAM footprint that constrains other GPU users.
    Allocated is the cleaner number for reasoning about model + activation
    size since it ignores allocator slack.

real_tokens vs padded_tokens (and the *_per_s and joules_per_*_token pairs)
    Real counts only non-pad positions (attention_mask == 1). Padded counts
    the whole (B, seq_len) tensor. With seq_len=256 and ~236-AA GFP they are
    close but not identical. Real is "useful work done"; padded reflects the
    FLOPs the GPU actually spent (the model processes pad positions too).
    For energy-per-token: joules_per_real_token rewards models that don't
    waste energy on padding; joules_per_padded_token is more directly
    comparable across runs whose real/pad ratios differ.

avg_power_w vs energy_j
    avg_power is the trapezoidal integral over (t, power) samples divided by
    the span those samples cover; energy is that mean multiplied by the full
    window length. avg_power describes intensity (how hard the GPU was
    running); energy describes total cost over the window. The identity
    energy_j == avg_power_w * elapsed_s holds exactly, by construction.

steps_per_s vs samples_per_s
    With grad_accum=1, one step == one optimizer update == one fwd+bwd on
    one batch. samples_per_s = steps_per_s * batch_size. Use steps when you
    care about per-update latency; use samples (or tokens) when comparing
    across batch sizes.

--------------------------------------------------------------------------------
SUBROUTINES
--------------------------------------------------------------------------------

_parse_args   CLI surface. Model, method, batch size and seed are required;
              the window parameters and max length default to
              `_constants/run_defaults.py` and the learning rate to the
              per-model value in `_benchmark/config.py`.
main          Resolves the collection name and measures the one cell through
              `_benchmark.runner.run_one`.

--------------------------------------------------------------------------------
EXAMPLES
--------------------------------------------------------------------------------

    # One smoke cell. Raise --measured-steps for a cell that would otherwise
    # finish in a second; see NOTE ON SHORT WINDOWS above.
    python3 src/benchmark.py -mn esm2_t6_8m -m full -bs 8 -s 4 -cn smoke
"""

import argparse

from _benchmark.config import MODEL_LEARNING_RATES, MODEL_NAMES, METHODS
from _benchmark.runner import run_one
from _constants.run_defaults import (
    BENCHMARK_MAX_LENGTH,
    BENCHMARK_MEASURED_STEPS,
    BENCHMARK_SAMPLE_PERIOD_S,
    BENCHMARK_WARMUP_STEPS,
    resolve_collection_name,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("-mn", "--model-name", type=str.lower, required=True, choices=MODEL_NAMES)
    p.add_argument("-m", "--method", type=str.lower, required=True, choices=METHODS)
    p.add_argument("-bs", "--batch-size", type=int, required=True)
    p.add_argument("-s", "--seed", type=int, required=True)
    p.add_argument("-cn", "--collection-name", type=str, default=None,
                   help="Collection folder under resources/output/. Default: fresh datetime.")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="Override; defaults to the per-model LR from MODEL_LEARNING_RATES.")
    p.add_argument("--warmup-steps", type=int, default=BENCHMARK_WARMUP_STEPS)
    p.add_argument("--measured-steps", type=int, default=BENCHMARK_MEASURED_STEPS)
    p.add_argument("--sample-period-s", type=float, default=BENCHMARK_SAMPLE_PERIOD_S)
    p.add_argument("--max-length", type=int, default=BENCHMARK_MAX_LENGTH)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    lr = args.learning_rate if args.learning_rate is not None else MODEL_LEARNING_RATES[args.model_name]
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[benchmark] Collection: {collection_name}")
    run_one(
        model_name=args.model_name,
        method=args.method,
        batch_size=args.batch_size,
        seed=args.seed,
        collection_name=collection_name,
        learning_rate=lr,
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
        sample_period_s=args.sample_period_s,
        max_length=args.max_length,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
