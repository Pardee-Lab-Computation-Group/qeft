"""
Hyperparameters every archived fine-tuning run was trained with.

`archived_run_configs.json` records the hyperparameters of each archived fine-tuning
cell, extracted from the `training_args.bin` written inside the 504 checkpoint
directories under `resources/output/finetuning/`. It is a record, not a setting:
regenerate it with `extract_archived_configs()` if the archive changes, but do not
hand-edit it. `run_defaults.MODEL_LEARNING_RATES` and `MODEL_BATCH_SIZES` describe
what the code would choose today; this table describes what the archived runs used,
so a new arm can be held to the archived configuration instead of to the defaults. The
two currently agree on all 168 combinations: a divergence means one of them changed,
and nothing else in the repository checks that agreement.

The archive holds 168 (model, dataset, method) combinations at 3 seeds each, and a
combination carries one configuration across its seeds.

Constant across all 504 runs: grad accum 4, 20 epochs, weight decay 0.0, no warmup,
linear schedule, adamw_torch, max_grad_norm 1.0, bf16 on, gradient checkpointing on,
eval and save per epoch, load-best-at-end on.
Varying: learning rate (5e-5 or 5e-6, per model), batch size (8/16/32, per model),
and `metric_for_best_model` (spearmanr for the five regression tasks, accuracy for
secondary structure).

Subroutines
-----------
get_run_config(model, dataset, method)
    The archived config for one cell. The `lora` arm has no archived run, so it
    resolves to the paired **qlora** config, which is what makes the two arms differ
    only in base-weight storage. Raises KeyError with an actionable message if the
    cell is unknown.
extract_archived_configs(root)
    Re-derive the JSON from a checkpoint archive. Used to regenerate, not at runtime.

Usage
-----
    from _constants.archived_run_configs import get_run_config

    cfg = get_run_config("esm2_t36_3b", "gfp", "lora")
    #  -> {'learning_rate': 5e-06, 'batch_size': 8, 'gradient_accumulation_steps': 4,
    #      'epochs': 20, 'patience': 3, 'metric_for_best_model': 'spearmanr', ...}

    # regenerate after adding runs to the archive
    python -m _constants.archived_run_configs resources/output/finetuning
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_HERE = Path(__file__).parent
_JSON_PATH = _HERE / "archived_run_configs.json"

_METHOD_ALIASES = {"lora": "qlora"}

with open(_JSON_PATH, encoding="utf-8") as _f:
    ARCHIVED_RUN_CONFIGS: dict[str, dict[str, Any]] = json.load(_f)


def get_run_config(model: str, dataset: str, method: str) -> dict[str, Any]:
    """
    Return the archived hyperparameters for one (model, dataset, method) cell.

    `method="lora"` resolves to the paired `qlora` configuration: the unquantized
    LoRA arm must hold learning rate, batch size, accumulation, epochs, patience and
    model-selection metric fixed so that base-weight storage is the only difference.
    """
    resolved = _METHOD_ALIASES.get(method, method)
    key = f"{model}|{dataset}|{resolved}"
    try:
        cfg = ARCHIVED_RUN_CONFIGS[key]
    except KeyError:
        known = sorted({k.split("|")[0] for k in ARCHIVED_RUN_CONFIGS})
        raise KeyError(
            f"No archived run config for model={model!r} dataset={dataset!r} "
            f"method={method!r} (looked up {key!r}).\n"
            f"Known models: {', '.join(known)}\n"
            "If this is a genuinely new cell, run it once and regenerate with:\n"
            "    python -m _constants.archived_run_configs resources/output/finetuning"
        ) from None
    return dict(cfg)


def extract_archived_configs(root: str | os.PathLike) -> dict[str, dict[str, Any]]:
    """
    Rebuild the config map by reading `training_args.bin` from every run directory
    under `root`. Import of torch is deferred so that merely reading the committed
    JSON costs nothing.
    """
    import torch  # noqa: PLC0415  -- deferred on purpose; see docstring

    datasets = "gfp|stability|secondary_structure|gb1|solubility|polya"
    pattern = re.compile(
        rf"^(?P<model>.+?)-(?P<ds>{datasets})-(?P<method>full|qlora|lora)"
        rf"-e-(?P<epochs>\d+)-p-(?P<patience>\d+)-lr-.+?-bs-\d+"
        rf"-seeds-[\d_]+-seed-(?P<seed>\d+)$"
    )

    out: dict[str, dict[str, Any]] = {}
    for entry in sorted(os.listdir(root)):
        match = pattern.match(entry)
        if match is None:
            continue
        args_path = Path(root) / entry / "training_args.bin"
        if not args_path.exists():
            continue
        args = torch.load(args_path, weights_only=False, map_location="cpu")
        key = f"{match['model']}|{match['ds']}|{match['method']}"
        cfg = {
            "learning_rate": args.learning_rate,
            "batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "epochs": int(args.num_train_epochs),
            "patience": int(match["patience"]),
            "metric_for_best_model": args.metric_for_best_model,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "lr_scheduler_type": str(args.lr_scheduler_type).split(".")[-1].lower(),
            "optim": str(args.optim).split(".")[-1].lower(),
            "max_grad_norm": args.max_grad_norm,
            "bf16": args.bf16,
            "gradient_checkpointing": args.gradient_checkpointing,
        }
        if key in out and out[key] != cfg:
            raise ValueError(
                f"Archived runs for {key} disagree across seeds:\n"
                f"  {out[key]}\n  {cfg}\n"
                "Resolve this before trusting any comparison that uses them."
            )
        out[key] = cfg
    return out


if __name__ == "__main__":
    import sys

    archive = sys.argv[1] if len(sys.argv) > 1 else "resources/output/finetuning"
    configs = extract_archived_configs(archive)
    with open(_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(configs, fh, indent=1, sort_keys=True)
    print(f"wrote {_JSON_PATH} with {len(configs)} run configurations")
