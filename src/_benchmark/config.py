"""Sweep configuration for the benchmark: the model, batch-size and method axes.

The constants that overlap with other pipelines (model list, learning rates,
seeds) are defined in `_constants.run_defaults` and re-exported here, so the
benchmark and the fine-tuning pipelines cannot drift apart.
"""

from _constants.run_defaults import (
    ALL_MODELS,
    BENCHMARK_BATCH_SIZES,
    BENCHMARK_METHODS,
    MODEL_LEARNING_RATES,
    SEEDS,
)


# Models that participate in the benchmark sweep.
MODEL_NAMES = list(ALL_MODELS)
BATCH_SIZES = list(BENCHMARK_BATCH_SIZES)
METHODS = list(BENCHMARK_METHODS)

__all__ = [
    "MODEL_NAMES", "BATCH_SIZES", "METHODS", "SEEDS", "MODEL_LEARNING_RATES",
]
