"""
Training-compute benchmark sweep runner: one `src/benchmark.py` subprocess per cell.

Sweeps the (model, method, batch_size, seed) grid, with the run list controlled
entirely from the command line -- no file edit is needed to change what a sweep
covers. Defaults cover the whole grid: `_benchmark.config.MODEL_NAMES`,
`.METHODS` and `.BATCH_SIZES`, and `run_defaults.SEEDS`. Cells whose output JSON
already holds a *successful* measurement are skipped, so an interrupted sweep
resumes cheaply while failed cells are retried.

Subprocess isolation means an OOM or a crash in one cell cannot poison the next
(CUDA context, allocator fragmentation, bitsandbytes state, ...).

Subroutines
-----------
_cell_path      : the output JSON path for one
                  (collection, model, method, batch_size, seed).
_cell_is_done   : the resume predicate. True only for an existing, parseable
                  JSON whose `status` is `"ok"`.
parse_args      : CLI surface. Every dimension of the grid is a flag.
main            : iterates the grid, skipping done cells and running the rest as
                  isolated subprocesses.

Non-obvious implementation details
----------------------------------
- RESUME REQUIRES status == "ok", NOT MERE EXISTENCE. `benchmark.py` (via
  `_benchmark/runner.py`) always writes a JSON, including on failure
  (`status: "oom"` after a CUDA OOM, `status: "error"` after anything else,
  with `benchmark: null`). A resume check on `path.exists()` would therefore
  treat a failed cell as finished and skip it on every subsequent relaunch:
  failures would become permanent, and the operator would have to delete the
  error JSONs by hand before each retry. No hand-deletion is needed here.
- The flip side is that a cell already reading `ok` cannot be forced to
  re-measure. A deliberate re-measurement needs a fresh `--collection-name`.
- A JSON that is unreadable or truncated (an interrupted write) counts as NOT
  done, so the cell is re-run and the partial file overwritten. Treating an
  unparseable file as done would be the same sticky-failure bug by another route.
- Only the `status` field is read; the file is not otherwise validated. A cell
  whose measurement is `ok` but contaminated -- a co-tenant process on the same
  GPU, since NVML power is whole-device -- still counts as done. Contamination
  triage stays an explicit, out-of-band decision, made by deleting the affected
  JSONs before relaunching.
- All three methods are swept by default. `full` against `qlora` is the
  quantization contrast; `lora` (bf16 base, LoRA adapters) separates the memory
  saved by low-rank adaptation, which keeps optimizer state small, from the
  memory saved by 4-bit weight storage. Pass `--methods` to measure one arm.
- The default collection name is a fresh datetime string
  (`run_defaults.resolve_collection_name`), so an unnamed sweep never writes into
  an existing collection.

Examples
--------
    # the whole grid: every model, method, batch size and seed
    python3 src/benchmark_batch.py --collection-name my_sweep

    # one arm, one model, a few batch sizes
    python3 src/benchmark_batch.py --collection-name my_sweep \
        --models esm2_t6_8m --methods qlora --batch-sizes 8 16 32

    # retry whatever failed in an earlier pass: relaunch the same command. Cells
    # with status "oom"/"error" are re-run; cells with status "ok" are not.
    python3 src/benchmark_batch.py --collection-name my_sweep
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from _benchmark.config import BATCH_SIZES, METHODS, MODEL_NAMES, SEEDS
from _constants.paths import stage_dir
from _constants.run_defaults import resolve_collection_name


def _cell_path(collection_name: str, model_name: str, method: str,
               batch_size: int, seed: int) -> Path:
    return stage_dir("benchmark", collection_name) / (
        f"{model_name}_{method}_bs{batch_size}_seed{seed}.json"
    )


def _cell_is_done(collection_name: str, model_name: str, method: str,
                  batch_size: int, seed: int) -> bool:
    """
    True only when this cell has a *successful* result on disk.

    `benchmark.py` writes a JSON for failures too (`status` "oom"/"error",
    `benchmark: null`), so existence alone would make a failed cell
    permanently unrunnable. An unreadable or truncated JSON is reported as
    not-done so the cell is re-run and the partial file replaced.
    """
    path = _cell_path(collection_name, model_name, method, batch_size, seed)
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()).get("status") == "ok"
    except (OSError, ValueError):
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark batch runner.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder; default is a fresh datetime string.")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"Models to measure. Default: all {len(MODEL_NAMES)} of "
                        "_benchmark.config.MODEL_NAMES.")
    p.add_argument("--methods", nargs="+", default=None, choices=METHODS,
                   help=f"Methods to measure. Default: all of {METHODS}. 'lora' is "
                        "the unquantized counterpart of qlora: it separates the "
                        "memory saved by low-rank adaptation from the memory saved "
                        "by 4-bit weight storage.")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None,
                   help=f"Batch sizes to measure. Default: {BATCH_SIZES}.")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Seeds to measure. Default: {list(SEEDS)}.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    collection_name = resolve_collection_name(args.collection_name)
    models = args.models or MODEL_NAMES
    methods = args.methods or METHODS
    batch_sizes = args.batch_sizes or BATCH_SIZES
    seeds = args.seeds or list(SEEDS)

    print(f"[benchmark_batch] collection={collection_name}")
    print(f"[benchmark_batch] models={models}")
    print(f"[benchmark_batch] methods={methods}")
    print(f"[benchmark_batch] batch_sizes={batch_sizes}")
    print(f"[benchmark_batch] seeds={seeds}")

    total = len(models) * len(methods) * len(batch_sizes) * len(seeds)
    done = 0
    skipped = 0

    for model_name in models:
        for method in methods:
            for batch_size in batch_sizes:
                for seed in seeds:
                    done += 1
                    if _cell_is_done(collection_name, model_name, method, batch_size, seed):
                        skipped += 1
                        print(f"[{done}/{total}] skip (status=ok): "
                              f"{model_name} {method} bs={batch_size} seed={seed}")
                        continue

                    cmd = [
                        sys.executable, "src/benchmark.py",
                        "-mn", model_name,
                        "-m", method,
                        "-bs", str(batch_size),
                        "-s", str(seed),
                        "-cn", collection_name,
                    ]
                    print(f"[{done}/{total}] run: {' '.join(cmd)}")
                    subprocess.run(cmd)

    print(f"--- Batch complete. {done} cells, {skipped} skipped (already ok). "
          f"Cells with a non-ok JSON were retried, not skipped.")


if __name__ == "__main__":
    main()
