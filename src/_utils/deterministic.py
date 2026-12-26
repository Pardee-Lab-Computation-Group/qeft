"""
Seed every RNG a training run touches.

`set_seed` seeds torch (CPU and all CUDA devices), Python's `random` and NumPy
from one value, and optionally asks cuDNN for deterministic kernels.

Implementation details
----------------------
- `cudnn_deterministic=True` sets `cudnn.deterministic` AND leaves
  `cudnn.benchmark` on. Benchmark mode autotunes the convolution algorithm per
  shape, so algorithm selection stays timing-dependent and a run is
  reproducible in distribution rather than bit-for-bit. Turning benchmark off
  costs throughput on the fixed shapes used here, and the recorded runs were
  measured with it on, so it stays on by default: flipping the default would make
  new runs non-comparable with the ones already recorded.
- `torch.use_deterministic_algorithms` is deliberately NOT called. It raises on
  several ops in the transformer stack rather than substituting a slower
  deterministic kernel, which would make the sweeps unrunnable.
- 4-bit inference is not bit-deterministic regardless of these settings, so a
  QLoRA cell re-derives to about 1e-4 rather than exactly.
"""


import random

import torch
import numpy as np


def set_seed(seed: int, cudnn_deterministic: bool = True) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True