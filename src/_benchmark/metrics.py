"""
Aggregate sampler output + window stats into the JSON schema defined in
this module.

Power is time-weighted via the trapezoidal rule across consecutive samples.
Energy is that average power carried across the FULL measurement window (see
`time_weighted_power`). Steady memory is the sample-mean inside the window;
peak memory comes straight from torch.cuda.max_memory_* (read by the callback)
— more accurate than the sampler max because transient peaks between polls
would otherwise be missed.

Energy and the measurement window
--------------------------------------------
The trapezoidal integral spans first sample to last sample, which is SHORTER
than the window by up to two sample periods: the sampler thread's first poll
lands after `t_start`, and the window closes after the final poll. The lost
span is bounded by `sample_period_s` (0.2 s default) and is therefore
negligible for a long window and severe for a short one: 0.08 s at the median
of the archive, but 0.18 s of a 0.28-s window for ESM-2 8M at batch size 1, a
29% underestimate of that cell's energy.

`energy_j` is therefore `avg_power_w * elapsed_s`: the time-weighted mean
power, which is unbiased over the sampled span, carried across the whole
window. That is equivalent to extending the power curve to the window edges at
the window's own mean rate, and it makes `energy_j == avg_power_w * elapsed_s`
hold exactly, by construction. `energy_j` is this module's own integral of the
sampled power curve; NVML's integrated energy counter
(`nvmlDeviceGetTotalEnergyConsumption`) is never read.

A separate limitation remains: on Ampere and newer hardware NVML's
`power.draw` is a rolling ~1 s average, so a window that is itself only a few
seconds long reports power partly accumulated BEFORE the window opened. No
arithmetic recovers that; a cell measured in a window of a few seconds must be
re-measured with a longer warmup and a longer window.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from .callback import WindowStats
from .sampler import Sample


def time_weighted_power(
    samples: list[Sample], elapsed_s: float | None = None,
) -> tuple[float | None, float | None, int, float | None]:
    """
    Returns (avg_power_w, energy_j, n_power_samples, sampled_span_s).

    Returns (None, None, n, None) when fewer than two samples carry a power
    reading, which is what happens when NVML is unavailable.

    `avg_power_w` is the trapezoidal time-weighted mean over the sampled span.
    `energy_j` is that mean carried across `elapsed_s`, the full measurement
    window — see this module's docstring for why the sampled span is shorter
    than the window and why that matters at short windows. When `elapsed_s` is
    None or non-positive the sampled span is used instead, so a caller that
    does not track the window gets the sampled-span energy rather than None.

    `sampled_span_s` is reported so the caller can record how much of the
    window the samples actually covered; a ratio far below 1 marks a cell whose
    energy rests on extrapolation.
    """
    power_samples = [s for s in samples if s.power_w is not None]
    n = len(power_samples)
    if n < 2:
        return None, None, n, None
    integral = 0.0
    span = 0.0
    for a, b in zip(power_samples[:-1], power_samples[1:]):
        dt = b.t - a.t
        if dt <= 0:
            continue
        integral += 0.5 * (a.power_w + b.power_w) * dt
        span += dt
    if span == 0:
        return None, None, n, None
    avg_power = integral / span
    window = elapsed_s if (elapsed_s is not None and elapsed_s > 0) else span
    return avg_power, avg_power * window, n, span


def steady_memory(samples: list[Sample]) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    n = len(samples)
    return (
        sum(s.mem_allocated for s in samples) / n,
        sum(s.mem_reserved for s in samples) / n,
    )


def bytes_to_mb(x: float) -> float:
    return x / (1024 * 1024)


def summarize(window: WindowStats, batch_size: int,
              token_counts_valid: bool = True) -> dict[str, Any]:
    elapsed = window.elapsed_s
    avg_power, energy, n_power, sampled_span = time_weighted_power(
        window.samples, elapsed_s=elapsed,
    )
    steady_alloc_b, steady_res_b = steady_memory(window.samples)

    n_steps = window.measured_steps
    real_tokens = window.real_tokens
    padded_tokens = window.padded_tokens

    steps_per_s = n_steps / elapsed if elapsed > 0 else 0.0
    samples_per_s = (n_steps * batch_size) / elapsed if elapsed > 0 else 0.0

    # Token counts are recorded by a collator that may run in a dataloader worker
    # process, where its writes never reach this process. When that is the case the
    # counts are not zero -- they are unknown -- and every token-denominated figure
    # must be absent rather than a misleading 0.0 or a division by zero.
    if not token_counts_valid:
        real_tokens = None
        padded_tokens = None
        real_tokens_per_s = None
        padded_tokens_per_s = None
    else:
        real_tokens_per_s = real_tokens / elapsed if elapsed > 0 else 0.0
        padded_tokens_per_s = padded_tokens / elapsed if elapsed > 0 else 0.0

    def _safe_div(num, den):
        if energy is None or den is None or den == 0:
            return None
        return num / den

    return {
        "elapsed_s": elapsed,
        "avg_power_w": avg_power,
        "energy_j": energy,
        "steady_mem_allocated_mb": bytes_to_mb(steady_alloc_b),
        "steady_mem_reserved_mb": bytes_to_mb(steady_res_b),
        "peak_mem_allocated_mb": bytes_to_mb(window.peak_mem_allocated),
        "peak_mem_reserved_mb": bytes_to_mb(window.peak_mem_reserved),
        "steps_per_s": steps_per_s,
        "samples_per_s": samples_per_s,
        "real_tokens_per_s": real_tokens_per_s,
        "padded_tokens_per_s": padded_tokens_per_s,
        "joules_per_step": _safe_div(energy, n_steps) if energy is not None else None,
        "joules_per_sample": _safe_div(energy, n_steps * batch_size) if energy is not None else None,
        "joules_per_real_token": _safe_div(energy, real_tokens) if energy is not None else None,
        "joules_per_padded_token": _safe_div(energy, padded_tokens) if energy is not None else None,
        "n_power_samples": n_power,
        "sampled_span_s": sampled_span,
        "window_coverage": (sampled_span / elapsed) if (sampled_span and elapsed > 0) else None,
        "n_mem_samples": len(window.samples),
        "real_tokens": real_tokens,
        "padded_tokens": padded_tokens,
        "token_counts_valid": token_counts_valid,
    }


def write_result(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
