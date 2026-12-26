"""
Single-cell runner for the unconditional-generation compute benchmark.

Owns one (model, method, seed) generation cell end-to-end:
  * load one generative model (full or 4-bit quantized) on the current device
  * run `n_warmup_seqs` untimed generate() calls so weights, allocator, and
    per-model JIT/cuDNN paths settle
  * open a measurement window (sampler.start, cuda sync, peak-mem reset, t_start)
  * run `n_measured_seqs` timed generate() calls; record AA count and (for the
    four HF causal LMs) new-token count per call
  * close the window (cuda sync, sampler.stop, t_end, read peak mem)
  * write JSON summary to `<collection>/benchmark/gen_<model>_<method>_seed<S>.json`

OOM and other exceptions are caught and written as status="oom" / status="error"
so the orchestrator can keep sweeping.

--------------------------------------------------------------------------------
JSON SCHEMA — `benchmark` block (status == "ok")
--------------------------------------------------------------------------------

  Time
    elapsed_s              Wall time between t_start and t_end (monotonic),
                           bracketed by cuda.synchronize() so kernel launches
                           do not race the timer.

  Throughput  (PRIMARY speed metric is aa_per_s — see headline below)
    n_seqs                 Measured generate() calls in the window.
    total_aa               Sum of len(returned_seq) across measured calls. For
                           ProLlama this is len of the substring between '<' and
                           '>'; if the markers are missing on a given call the
                           sequence contributes 0 AAs but its wall time still
                           counts (consistent with the cost the user pays).
    total_new_tokens       Sum of (out.shape[1] - in.shape[1]) across measured
                           calls for the four HF causal LMs. NULL for ESM3.
    aa_per_s               total_aa / elapsed_s.
    tokens_per_s           total_new_tokens / elapsed_s (NULL for ESM3).
    s_per_seq              elapsed_s / n_seqs.

  Why aa_per_s, not tokens_per_s, is the cross-model speed metric
    ESM3 isn't autoregressive — one generate() call runs `num_steps` full
    forward passes that fill in masked positions over a fixed scaffold. Treating
    "AA in returned string" as "tokens" would inflate ESM3's tokens/s by the
    factor of num_steps relative to the four left-to-right HF models. The four
    HF models also disagree among themselves on what a "token" is (BPE in
    ProGen2 / ProteinGLM packs multiple AAs per token), so cross-model token
    rates are ill-defined regardless. AA/s normalises both away.

  Power & energy (NULL if NVML unavailable)
    avg_power_w            Trapezoidal time-weighted mean of NVML power samples.
    energy_j               Same trapezoidal integral, not divided by elapsed.
    n_power_samples        Count of samples where NVML returned a reading.

  Memory  (same conventions as src/benchmark.py)
    steady_mem_allocated_mb / steady_mem_reserved_mb
                           Sample-mean of torch.cuda.memory_{allocated,reserved}.
    peak_mem_allocated_mb  / peak_mem_reserved_mb
                           torch.cuda.max_memory_*, read at window end after a
                           reset at window start. Catches transient spikes that
                           polling would miss.
    n_mem_samples          Total sampler ticks in the window.

  Energy efficiency (NULL if power unavailable)
    joules_per_aa          energy_j / total_aa
    joules_per_seq         energy_j / n_seqs
    joules_per_token       energy_j / total_new_tokens (NULL for ESM3)

  Per-sequence detail
    per_seq_aa             [int, ...]  — AA count per measured generate() call
    per_seq_s              [float, ...] — wall time per measured generate() call
    per_seq_new_tokens     [int, ...]  — new tokens per call (NULL for ESM3)

--------------------------------------------------------------------------------
PER-MODEL NOTES
--------------------------------------------------------------------------------

  prollama / protgpt2 / progen2 / proteinglm
    All four expose model_class.generate(model_instance, length) and ultimately
    call model_instance.generate(...) (HF AutoModelForCausalLM). Before the
    measurement window we monkey-patch model_instance.generate with a wrapper
    that records the new-token count after every call (parallels the existing
    TokenCountingCollator pattern in callback.py).

  esm3
    ESM3 isn't on the HF path. model_class.generate runs a masked-iterative
    refinement loop and returns the final ESMProtein.sequence string. Token
    counting is not meaningful here (see "Why aa_per_s..." above), so
    total_new_tokens / tokens_per_s / joules_per_token are null in the JSON.

  prollama specifically
    ProLlama wraps real sequences inside a `<...>` block; the extraction can
    fail on a noisy generate. We extract the substring between '<' and '>' if
    both markers are present, else record AA count 0 for that call. This keeps
    one-call == one-sample timing semantics consistent across all five models.
"""

from __future__ import annotations

import gc
import os
import time
import traceback
from typing import Any

import torch

from _constants.paths import stage_dir
from _utils.deterministic import set_seed

from .metrics import (
    bytes_to_mb,
    steady_memory,
    time_weighted_power,
    write_result,
)
from .sampler import PowerMemorySampler


# ---------------------------------------------------------------------------
# Model dispatch
# ---------------------------------------------------------------------------

def _build_model_class(model_name: str):
    """Return a fresh model_class instance for `model_name` (no model loaded yet)."""
    if model_name == "prollama":
        from _models.prollama import ProLlama
        return ProLlama()
    if model_name == "protgpt2":
        from _models.protgpt2 import ProtGPT2
        return ProtGPT2()
    if model_name == "esm3":
        from _models.esm3 import ESM3
        return ESM3()
    if model_name == "progen2":
        from _models.progen2 import ProGen2
        return ProGen2()
    if model_name == "proteinglm":
        from _models.proteinglm import ProteinGLM
        return ProteinGLM()
    raise ValueError(f"Unknown generative model {model_name!r}")


def _is_esm3(model_class) -> bool:
    from _models.esm3 import ESM3
    return isinstance(model_class, ESM3)


def _is_prollama(model_class) -> bool:
    from _models.prollama import ProLlama
    return isinstance(model_class, ProLlama)


# ---------------------------------------------------------------------------
# New-token counting wrapper
# ---------------------------------------------------------------------------

class _NewTokenCounter:
    """Wraps `model_instance.generate` to record new-token counts per call.

    Mirrors the TokenCountingCollator pattern in callback.py: same lightweight
    side-channel for stats the framework boundary doesn't otherwise expose.

    HF causal LMs return a tensor of shape (batch, prefix_len + new_tokens);
    the prefix length is read from the input_ids passed in (positional or kwarg).
    """

    def __init__(self, original):
        self._original = original
        self.counts: list[int] = []

    def __call__(self, *args, **kwargs):
        out = self._original(*args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is not None and hasattr(out, "shape") and hasattr(input_ids, "shape"):
            self.counts.append(int(out.shape[1] - input_ids.shape[1]))
        return out


# ---------------------------------------------------------------------------
# One generate() call
# ---------------------------------------------------------------------------

def _extract_aa(seq: str, model_class) -> str:
    """Apply model-specific post-extraction. ProLlama wraps in `<...>`; if the
    markers are missing the call yielded no usable AAs (return '')."""
    if _is_prollama(model_class):
        start = seq.find('<')
        end = seq.find('>')
        if start == -1 or end == -1 or end <= start:
            return ""
        return seq[start + 1:end]
    return seq


def _generate_one(model_class, model_instance, max_new_tokens: int) -> str:
    if _is_esm3(model_class):
        return model_class.generate(model_instance, max_new_tokens, num_steps=20, temp=2.0)
    return _extract_aa(model_class.generate(model_instance, max_new_tokens), model_class)


# ---------------------------------------------------------------------------
# Result path / hw / config blocks
# ---------------------------------------------------------------------------

def _result_path(collection_name: str, model_name: str, method: str,
                 seed: int, output_dir: str | None = None) -> str:
    base = output_dir or str(stage_dir("benchmark", collection_name))
    return os.path.join(base, f"gen_{model_name}_{method}_seed{seed}.json")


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
    model_name: str, method: str, seed: int,
    n_warmup_seqs: int, n_measured_seqs: int,
    max_new_tokens: int, sample_period_s: float,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "method": method,
        "seed": seed,
        "n_warmup_seqs": n_warmup_seqs,
        "n_measured_seqs": n_measured_seqs,
        "max_new_tokens": max_new_tokens,
        "sample_period_s": sample_period_s,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _summarize(
    elapsed_s: float,
    per_seq_aa: list[int],
    per_seq_s: list[float],
    per_seq_new_tokens: list[int] | None,
    samples,
    peak_alloc_b: int,
    peak_res_b: int,
) -> dict[str, Any]:
    avg_power, energy, n_power, sampled_span = time_weighted_power(
        samples, elapsed_s=elapsed_s,
    )
    steady_alloc_b, steady_res_b = steady_memory(samples)

    n_seqs = len(per_seq_aa)
    total_aa = int(sum(per_seq_aa))
    total_new_tokens = int(sum(per_seq_new_tokens)) if per_seq_new_tokens else None

    aa_per_s = total_aa / elapsed_s if elapsed_s > 0 else 0.0
    tokens_per_s = (
        total_new_tokens / elapsed_s
        if (total_new_tokens is not None and elapsed_s > 0)
        else None
    )
    s_per_seq = elapsed_s / n_seqs if n_seqs > 0 else None

    def _safe_div(num, den):
        if num is None or den in (None, 0):
            return None
        return num / den

    return {
        "elapsed_s": elapsed_s,
        "n_seqs": n_seqs,
        "total_aa": total_aa,
        "total_new_tokens": total_new_tokens,
        "aa_per_s": aa_per_s,
        "tokens_per_s": tokens_per_s,
        "s_per_seq": s_per_seq,
        "avg_power_w": avg_power,
        "energy_j": energy,
        "steady_mem_allocated_mb": bytes_to_mb(steady_alloc_b),
        "steady_mem_reserved_mb": bytes_to_mb(steady_res_b),
        "peak_mem_allocated_mb": bytes_to_mb(peak_alloc_b),
        "peak_mem_reserved_mb": bytes_to_mb(peak_res_b),
        "joules_per_aa": _safe_div(energy, total_aa),
        "joules_per_seq": _safe_div(energy, n_seqs),
        "joules_per_token": _safe_div(energy, total_new_tokens),
        "n_power_samples": n_power,
        "sampled_span_s": sampled_span,
        "window_coverage": (sampled_span / elapsed_s) if (sampled_span and elapsed_s > 0) else None,
        "n_mem_samples": len(samples),
        "per_seq_aa": list(per_seq_aa),
        "per_seq_s": list(per_seq_s),
        "per_seq_new_tokens": list(per_seq_new_tokens) if per_seq_new_tokens is not None else None,
    }


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def run_one(
    model_name: str,
    method: str,
    seed: int,
    collection_name: str,
    n_warmup_seqs: int,
    n_measured_seqs: int,
    max_new_tokens: int,
    sample_period_s: float,
    output_dir: str | None = None,
) -> str:
    """Run one generation-benchmark cell. Returns the path to the written JSON."""
    from _models.prot_model import ModelMethod, Task

    if method not in ("full", "q"):
        raise ValueError(f"method must be 'full' or 'q', got {method!r}")

    device_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    device = torch.device("cuda", device_index) if torch.cuda.is_available() else torch.device("cpu")
    out_path = _result_path(collection_name, model_name, method, seed, output_dir)
    config = _config_block(
        model_name, method, seed,
        n_warmup_seqs, n_measured_seqs, max_new_tokens, sample_period_s,
    )

    sampler = PowerMemorySampler(device_index=device_index, period_s=sample_period_s)
    hw = _hw_info(device_index, sampler.nvml_ok)

    model_class = None
    model_instance = None
    counter: _NewTokenCounter | None = None
    status = "ok"
    error_message: str | None = None

    per_seq_aa: list[int] = []
    per_seq_s: list[float] = []
    elapsed_s = 0.0
    peak_alloc_b = 0
    peak_res_b = 0
    samples: list = []

    try:
        set_seed(seed)
        model_class = _build_model_class(model_name)
        model_method = ModelMethod.Q if method == "q" else ModelMethod.FULL
        model_instance = model_class.init_model(Task.CAUSAL, model_method)
        # Mirrors compare_generation in src/_generate/generate.py: HF q-config
        # models load via device_map=0 and ESM3 needs the explicit move; .to(...)
        # is a no-op on already-placed modules so this is safe across both.
        model_instance.to(device)

        # Wrap model_instance.generate so we can count new tokens for HF models.
        # ESM3's generate signature differs (takes ESMProtein) and token counting
        # isn't meaningful there — skip the wrap.
        if not _is_esm3(model_class):
            counter = _NewTokenCounter(model_instance.generate)
            model_instance.generate = counter

        # Warmup — discard outputs, no sampling, no timing.
        for _ in range(n_warmup_seqs):
            _generate_one(model_class, model_instance, max_new_tokens)

        # Reset the per-call recorder so warmup tokens don't bleed into stats.
        if counter is not None:
            counter.counts.clear()

        # Open the measurement window.
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        sampler.start()
        t_start = time.monotonic()

        for _ in range(n_measured_seqs):
            torch.cuda.synchronize(device_index)
            t0 = time.monotonic()
            seq = _generate_one(model_class, model_instance, max_new_tokens)
            torch.cuda.synchronize(device_index)
            t1 = time.monotonic()
            per_seq_aa.append(len(seq))
            per_seq_s.append(t1 - t0)

        torch.cuda.synchronize(device_index)
        t_end = time.monotonic()
        samples = sampler.stop()
        elapsed_s = t_end - t_start
        peak_alloc_b = int(torch.cuda.max_memory_allocated(device_index))
        peak_res_b = int(torch.cuda.max_memory_reserved(device_index))

    except torch.cuda.OutOfMemoryError as e:
        status = "oom"
        error_message = repr(e)
    except Exception as e:
        status = "error"
        error_message = f"{e!r}\n{traceback.format_exc()}"

    benchmark_block: dict[str, Any] | None = None
    if status == "ok":
        per_seq_new_tokens = counter.counts if counter is not None else None
        benchmark_block = _summarize(
            elapsed_s=elapsed_s,
            per_seq_aa=per_seq_aa,
            per_seq_s=per_seq_s,
            per_seq_new_tokens=per_seq_new_tokens,
            samples=samples,
            peak_alloc_b=peak_alloc_b,
            peak_res_b=peak_res_b,
        )

    payload = {
        "status": status,
        "error": error_message,
        "config": config,
        "benchmark": benchmark_block,
        "hw": hw,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_result(out_path, payload)
    print(f"[gen_benchmark] {status}: {out_path}")

    # Cleanup
    try:
        if model_instance is not None:
            del model_instance
        if model_class is not None and hasattr(model_class, "_model"):
            del model_class._model
        if model_class is not None:
            del model_class
    except Exception:
        pass
    sampler.stop()
    sampler.shutdown()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return out_path
