"""
Generation-benchmark sweep runner: one `src/gen_benchmark.py` subprocess per cell.

Sweeps the (model, method, seed) grid for generation throughput and latency,
with the run list controlled entirely from the command line -- no file edit is
needed to change what a sweep covers. Defaults cover the whole grid:
`run_defaults.GENERATIVE_MODELS`, `.GEN_BENCHMARK_METHODS` and `.SEEDS`. Cells
whose output JSON already holds a *successful* measurement are skipped, so an
interrupted sweep resumes cheaply while failed cells are retried.

Subprocess isolation means an OOM or crash in one cell cannot poison the next
(CUDA context, allocator fragmentation, bitsandbytes state, ...). This matters
even more here than for the fine-tuning sweep -- two ~7B models in adjacent
cells will fragment VRAM badly if they share a process.

Subroutines
-----------
_cell_path      : the output JSON path for one (collection, model, method, seed).
_cell_is_done   : the resume predicate. True only for an existing, parseable
                  JSON whose `status` is `"ok"`.
parse_args      : CLI surface; `--n-measured-seqs` / `--n-warmup-seqs` are
                  passed through to `gen_benchmark.py` only when overridden.
main            : iterates the (model, method, seed) grid, skipping done cells
                  and running the rest as isolated subprocesses.

Non-obvious implementation details
----------------------------------
- RESUME REQUIRES status == "ok", NOT MERE EXISTENCE. `gen_benchmark.py`
  always writes a JSON, including on failure (`status: "oom"` after a CUDA OOM,
  `status: "error"` after anything else, with `benchmark: null`). A resume check
  on `path.exists()` would therefore treat a failed cell as finished and skip it
  on every subsequent relaunch, making failures permanent: a sweep that lost
  cells to OOM or to a dead hub id would report them as already done on the next
  pass instead of retrying them.
- The flip side is that a cell already reading `ok` cannot be forced to
  re-measure. A deliberate re-measurement needs a fresh `--collection-name`.
- A JSON that is unreadable or truncated (an interrupted write) counts as NOT
  done, so the cell is re-run and the partial file overwritten. Treating an
  unparseable file as done would be the same sticky-failure bug by another route.
- Only the `status` field is read; the file is not otherwise validated. A cell
  whose measurement is `ok` but contaminated -- a co-tenant process on the same
  GPU -- still counts as done. Contamination triage is a separate, out-of-band
  decision, made by deleting the affected JSONs before relaunching. Latency is
  especially sensitive to a co-tenant, so run this sweep on an idle device.
- `--n-measured-seqs` and `--n-warmup-seqs` are forwarded only when given, so a
  default sweep keeps producing cells directly comparable with earlier ones.
  Raising the measured count dampens latency noise but makes the cells a
  different measurement, which belongs in its own collection.
- The default collection name is a fresh datetime string
  (`run_defaults.resolve_collection_name`), so an unnamed sweep never writes into
  an existing collection.

Examples
--------
    # the whole grid: every generative model, both methods, every seed
    python3 src/gen_benchmark_batch.py --collection-name my_sweep

    # one subset
    python3 src/gen_benchmark_batch.py --collection-name my_sweep \
        --models protgpt2 progen2 --methods q

    # more measured sequences per cell, into its own collection so the cells are
    # not confused with the shorter measurement
    python3 src/gen_benchmark_batch.py --collection-name my_sweep_n50 \
        --n-measured-seqs 50
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from _constants.paths import stage_dir
from _constants.run_defaults import (
    GEN_BENCHMARK_METHODS,
    GENERATIVE_MODELS,
    SEEDS,
    resolve_collection_name,
)


def _cell_path(collection_name: str, model_name: str, method: str, seed: int) -> Path:
    return stage_dir("benchmark", collection_name) / f"gen_{model_name}_{method}_seed{seed}.json"


def _cell_is_done(collection_name: str, model_name: str, method: str, seed: int) -> bool:
    """
    True only when this cell has a *successful* result on disk.

    `gen_benchmark.py` writes a JSON for failures too (`status` "oom"/"error",
    `benchmark: null`), so existence alone would make a failed cell permanently
    unrunnable. An unreadable or truncated JSON is reported as not-done so the
    cell is re-run and the partial file replaced.
    """
    path = _cell_path(collection_name, model_name, method, seed)
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()).get("status") == "ok"
    except (OSError, ValueError):
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generation-benchmark batch runner.")
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection folder; default is a fresh datetime string.")
    p.add_argument("--models", nargs="+", default=None, choices=GENERATIVE_MODELS,
                   help=f"Models to measure. Default: all {len(GENERATIVE_MODELS)}.")
    p.add_argument("--methods", nargs="+", default=None, choices=GEN_BENCHMARK_METHODS,
                   help=f"Methods to measure. Default: {GEN_BENCHMARK_METHODS}.")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help=f"Seeds to measure. Default: {list(SEEDS)}.")
    p.add_argument("--n-measured-seqs", type=int, default=None,
                   help="Measured sequences per cell. Default: the value in "
                        "run_defaults (GEN_BENCHMARK_N_MEASURED_SEQS). Raise it "
                        "to dampen latency noise; use a fresh collection when "
                        "you do, since the cells are no longer comparable.")
    p.add_argument("--n-warmup-seqs", type=int, default=None,
                   help="Untimed sequences before the measurement window opens.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    collection_name = resolve_collection_name(args.collection_name)
    models = args.models or GENERATIVE_MODELS
    methods = args.methods or GEN_BENCHMARK_METHODS
    seeds = args.seeds or list(SEEDS)

    print(f"[gen_benchmark_batch] collection={collection_name}")
    print(f"[gen_benchmark_batch] models={models}")
    print(f"[gen_benchmark_batch] methods={methods}")
    print(f"[gen_benchmark_batch] seeds={seeds}")

    total = len(models) * len(methods) * len(seeds)
    done = 0
    skipped = 0

    for model_name in models:
        for method in methods:
            for seed in seeds:
                done += 1
                if _cell_is_done(collection_name, model_name, method, seed):
                    skipped += 1
                    print(f"[{done}/{total}] skip (status=ok): "
                          f"{model_name} {method} seed={seed}")
                    continue

                cmd = [
                    sys.executable, "src/gen_benchmark.py",
                    "-mn", model_name,
                    "-m", method,
                    "-s", str(seed),
                    "-cn", collection_name,
                ]
                # Passed through only when overridden, so the default sweep
                # keeps producing cells directly comparable with the archive.
                if args.n_measured_seqs is not None:
                    cmd += ["--n-measured-seqs", str(args.n_measured_seqs)]
                if args.n_warmup_seqs is not None:
                    cmd += ["--n-warmup-seqs", str(args.n_warmup_seqs)]
                print(f"[{done}/{total}] run: {' '.join(cmd)}")
                subprocess.run(cmd)

    print(f"--- Batch complete. {done} cells, {skipped} skipped (already ok). "
          f"Cells with a non-ok JSON were retried, not skipped.")


if __name__ == "__main__":
    main()
