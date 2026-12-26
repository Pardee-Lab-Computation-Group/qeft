"""
Per-run provenance sidecars for fine-tuning.

A manifest is written next to every fine-tuning run's outputs as
`<run_name>.manifest.json`, recording the hardware, library versions, git state and
resolved configuration that produced the run. It is the fine-tuning counterpart of the
`hw` block the benchmark runner writes per cell. It is descriptive only -- nothing
reads it back to drive behaviour -- so a missing or stale manifest can never change a
result. Coverage is partial: only runs produced after this sidecar was wired in carry
a manifest, and any hardware or library claim about the archived runs is reconstructed
rather than recorded.

Recorded
--------
hardware     GPU name, capability, total memory, CUDA/driver versions, and the number
             of *visible* devices. The device count matters: with more than one GPU
             visible, HuggingFace `Trainer` wraps the model in `DataParallel`, which
             silently changes the effective per-device batch size (and breaks 4-bit
             outright). A run whose `visible_device_count` is not 1 should not be
             compared against one whose count is.
versions     torch, transformers, peft, bitsandbytes, accelerate, datasets, numpy.
git          commit, branch, and whether the tree was dirty at launch.
config       the resolved hyperparameters actually handed to `TrainingArguments`,
             including the effective batch size (batch x accumulation x devices).
dtype_audit  the base-parameter dtype histogram, so the quantized and unquantized
             LoRA arms can be told apart after the fact.

Subroutines
-----------
collect_manifest(...)  Build the manifest dict. Never raises: any field that cannot be
                       determined is recorded as None with the reason, because a run
                       must not die over its own bookkeeping.
write_manifest(...)    Serialise it beside the run outputs.

Usage
-----
    from _utils.run_manifest import collect_manifest, write_manifest

    manifest = collect_manifest(
        run_name=run_name, model_name="esm2_t6_8m", dataset_name="gfp",
        method="lora", config={"learning_rate": 5e-5, "batch_size": 32, ...},
    )
    write_manifest(manifest, output_dir, run_name)
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LIBRARIES = (
    "torch", "transformers", "peft", "bitsandbytes",
    "accelerate", "datasets", "numpy", "scipy", "scikit-learn",
)


def _safe(fn, default=None):
    """Run `fn`, returning `default` if it raises. Bookkeeping must not kill a run."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 -- deliberately broad; see docstring
        return default if default is not None else f"<unavailable: {exc}>"


def _git_info() -> dict[str, Any]:
    def _run(*args: str) -> str:
        return subprocess.run(
            args, capture_output=True, text=True, check=True, timeout=10,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()

    return {
        "commit": _safe(lambda: _run("git", "rev-parse", "HEAD")),
        "branch": _safe(lambda: _run("git", "rev-parse", "--abbrev-ref", "HEAD")),
        "dirty": _safe(lambda: bool(_run("git", "status", "--porcelain"))),
    }


def _hardware_info() -> dict[str, Any]:
    import torch  # noqa: PLC0415 -- deferred; this module is imported early

    if not torch.cuda.is_available():
        return {"cuda_available": False, "visible_device_count": 0}

    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {
        "cuda_available": True,
        "visible_device_count": torch.cuda.device_count(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_index": index,
        "gpu_name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "total_memory_mb": round(props.total_memory / 1024**2, 1),
        "cuda": _safe(lambda: torch.version.cuda),
        "cudnn": _safe(lambda: torch.backends.cudnn.version()),
        "driver": _safe(_nvidia_driver_version),
    }


def _nvidia_driver_version() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout.strip().splitlines()[0]


def _library_versions() -> dict[str, Any]:
    from importlib.metadata import version  # noqa: PLC0415

    return {lib: _safe(lambda l=lib: version(l)) for lib in _LIBRARIES}


def collect_manifest(
    run_name: str,
    model_name: str,
    dataset_name: str,
    method: str,
    config: dict[str, Any] | None = None,
    dtype_audit: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble the provenance record for one run. Does not raise."""
    config = dict(config or {})

    hardware = _safe(_hardware_info, {})
    devices = hardware.get("visible_device_count", 0) if isinstance(hardware, dict) else 0
    batch = config.get("batch_size")
    accum = config.get("gradient_accumulation_steps", 1)
    if isinstance(batch, int) and isinstance(accum, int):
        config["effective_batch_size"] = batch * accum * max(devices, 1)

    return {
        "run_name": run_name,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "dataset": dataset_name,
        "method": method,
        "config": config,
        "dtype_audit": dtype_audit,
        "hardware": hardware,
        "versions": _safe(_library_versions, {}),
        "git": _safe(_git_info, {}),
        "python": platform.python_version(),
        "host": _safe(platform.node),
    }


def write_manifest(
    manifest: dict[str, Any],
    output_dir: str | os.PathLike,
    run_name: str,
) -> Path | None:
    """Write `<output_dir>/<run_name>.manifest.json`. Returns the path, or None on failure."""
    try:
        path = Path(output_dir) / f"{run_name}.manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1, default=str)
        return path
    except Exception as exc:  # noqa: BLE001
        print(f"[manifest] WARNING: could not write manifest for {run_name}: {exc}")
        return None


def warn_if_multi_gpu() -> int:
    """
    Print a prominent warning when more than one GPU is visible, and return the count.

    `Trainer` auto-wraps in `DataParallel` whenever it sees several devices. For 4-bit
    models that raises inside `parallel_apply`; for full fine-tuning it succeeds while
    quietly halving the per-device batch, which makes the run incomparable to a
    single-GPU one. Launches should set `CUDA_VISIBLE_DEVICES` to exactly one device.
    """
    import torch  # noqa: PLC0415

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count > 1:
        print(
            "\n" + "!" * 78,
            f"\n[manifest] WARNING: {count} GPUs are visible to this process.",
            "\n           HuggingFace Trainer will wrap the model in DataParallel,",
            "\n           which changes the effective batch size and breaks 4-bit runs.",
            "\n           Pin a single device, e.g.  CUDA_VISIBLE_DEVICES=0\n",
            "!" * 78 + "\n",
        )
    return count
