"""
Background sampler for GPU power and memory during the benchmark window.

Runs on its own thread, polling at a fixed period (default 5 Hz). Power comes
from NVML (mW -> W); memory from torch.cuda.memory_{allocated,reserved}. If
NVML init fails for any reason (e.g. container without device perms), power
samples are recorded as None and the consumer treats energy/avg_power as
unavailable — memory and throughput still come through cleanly.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import torch

try:
    import pynvml
    _PYNVML_IMPORT_OK = True
except Exception:
    pynvml = None
    _PYNVML_IMPORT_OK = False


@dataclass
class Sample:
    t: float                # seconds, time.monotonic()
    power_w: float | None   # None if NVML unavailable
    mem_allocated: int      # bytes
    mem_reserved: int       # bytes


def _nvml_handle_for_torch_device(device_index: int):
    """Map a torch device index to the matching NVML device handle.

    Respects CUDA_VISIBLE_DEVICES: torch sees devices as 0..N-1 in the masked
    view; NVML sees absolute PCI order. We translate.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        try:
            absolute = [int(x) for x in visible.split(",") if x.strip() != ""]
            nvml_index = absolute[device_index]
        except (ValueError, IndexError):
            nvml_index = device_index
    else:
        nvml_index = device_index
    return pynvml.nvmlDeviceGetHandleByIndex(nvml_index)


class PowerMemorySampler:
    def __init__(self, device_index: int, period_s: float = 0.2):
        self.device_index = device_index
        self.period_s = period_s
        self.samples: list[Sample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self.nvml_ok = False

        if _PYNVML_IMPORT_OK:
            try:
                pynvml.nvmlInit()
                self._handle = _nvml_handle_for_torch_device(device_index)
                _ = pynvml.nvmlDeviceGetPowerUsage(self._handle)  # probe
                self.nvml_ok = True
            except Exception:
                self.nvml_ok = False
                self._handle = None

    def _read_power_w(self) -> float | None:
        if not self.nvml_ok:
            return None
        try:
            return pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
        except Exception:
            return None

    def _loop(self):
        device = torch.device("cuda", self.device_index)
        while not self._stop.is_set():
            t = time.monotonic()
            p = self._read_power_w()
            a = torch.cuda.memory_allocated(device)
            r = torch.cuda.memory_reserved(device)
            self.samples.append(Sample(t=t, power_w=p, mem_allocated=a, mem_reserved=r))
            self._stop.wait(self.period_s)

    def start(self):
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._loop, name="BenchmarkSampler", daemon=True)
        self._thread.start()

    def stop(self) -> list[Sample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.samples

    def shutdown(self):
        if self.nvml_ok:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self.nvml_ok = False
