"""
Generate the manuscript's derivable tables from the code and data that produced them.

What this is for
----------------
Three of the paper's tables restate configuration that already exists in this
repository:

  * the fine-tuning hyperparameter table -- learning rate, batch size and effective
    batch size for every fine-tuned model;
  * the quantization and LoRA adapter table -- what the quantizer skips and what the
    adapter targets, by model family;
  * the dataset table -- record counts, split sizes, sequence lengths and how many
    sequences exceed the 512-token cap.

Every number is read out of `_constants/archived_run_configs.json` (itself extracted
from the `training_args.bin` of all 504 archived runs), out of the model loaders' own
source, or out of the dataset classes and the split code. The output is a `tabular`
block that drops straight into the `.tex`, plus the same table as Markdown.

Captions stay in the `.tex`. They are prose, they contain cross-references, and they
are not data; what the script emits instead is a block of `%` comment lines carrying
every constant the caption asserts (20 epochs, patience 3, accumulation 4, the
model-selection metric per task, the adapter rank, the NF4 settings), so the caption
can be checked against the runs without opening a checkpoint.

Subroutines
-----------
`build_hyperparameter_table`
    One row per fine-tuned model: learning rate, per-device batch size, effective
    batch size. Reads every archived (model, dataset, method) cell, asserts the
    configuration is constant within a model -- the manuscript's one-row-per-model
    shape is only valid if it is -- and raises naming the offending cells if not.
`build_quantization_table`
    One row per model family: the modules the quantizer skips and the modules the
    LoRA adapter targets, read from the `super().__init__` call of each model class.
`build_dataset_table`
    One row per task: N, train/validation/test sizes at the published split seed,
    min/median/max sequence length, and the count above 512 aa.
`split_sizes`
    Train/validation/test sizes for a record count under the published split seed.
    Importable on its own; nothing else in the tree computes them without tokenizing.
`render_markdown` / `render_latex`
    The two output formats for a `Table`. LaTeX emits `tabular` only, with the notes
    as `%` comments above it.
`main`
    CLI: selects tables, renders them, writes them into the collection (or stdout).

Non-obvious implementation details
----------------------------------
* **Model labels are the manuscript's, not `run_defaults.MODEL_MAP`'s.** The two
  disagree on three models (`ESM C 300M` vs `ESMC 300M`, `ProtBERT` vs `ProtBert`,
  `ProtT5 Half` vs `ProtT5 XL`). This file is a drop-in replacement for what the
  paper prints, so the paper's spelling wins here; `MODEL_MAP` stays the right thing
  for figures.
* **Split sizes are computed from N alone.** `prepare_dataset_for_training` splits by
  two nested `Dataset.train_test_split(shuffle=True, seed=...)` calls, which permute
  positional indices -- the sizes therefore depend only on the record count and the
  seed, not on any column. The split is reproduced here on an index-only dataset so
  that no tokenizer runs: tokenization is the expensive half of that function and
  cannot change a split size.
* **Adapter targets are read from source with `ast`, never by importing the model
  classes.** Constructing any `ProtModel` subclass downloads a tokenizer, and some
  need `trust_remote_code`. Parsing the `super().__init__` call costs nothing, works
  offline, and reports exactly what the published runs were configured with.
* **An absent `lora_target_modules` is not "no adapter".** ProtT5, Ankh and Ankh3
  pass none, so PEFT falls back to its per-architecture default; all three are T5
  encoders, so the default is `['q', 'v']`. That default is read out of the installed
  PEFT rather than hardcoded, so an upgrade that changes it shows up here.
* **ESM3 does not use the `BitsAndBytesConfig` skip list.** `ESM3.init_model`
  quantizes by calling `_utils.quantization.swap_linear_to_4bit`, which walks the
  module tree and replaces *every* `nn.Linear`, ignoring `q_config` entirely. Any
  class whose body calls that function is reported as skipping nothing, which is what
  actually happens.
* **Dataset `Source` strings are citation labels, not derived values.** They name the
  upstream publication or benchmark and have no machine-readable form in the loaders;
  the counts beside them are derived. They are the only hand-written cells left.
* Constructing the dataset classes downloads their source archives into
  `resources/datasets/` on first use, exactly as the fine-tuning entry points do, so
  `--only datasets` needs those files (or network access) while the other two tables
  need neither.

Examples
--------
    # All three tables, both formats, into the published collection's tables/ dir
    python3 src/manuscript_tables.py

    # Just the hyperparameter table, LaTeX, to stdout
    python3 src/manuscript_tables.py --only hyperparameters --format latex --out -

    # Markdown copies somewhere scratch, to diff against an earlier run
    python3 src/manuscript_tables.py --format markdown --out /tmp/tables

    # Everything but the dataset table (which needs resources/datasets/ present)
    python3 src/manuscript_tables.py --only hyperparameters --only quantization
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _constants.archived_run_configs import ARCHIVED_RUN_CONFIGS  # noqa: E402
from _constants.paths import collection_root  # noqa: E402
from _constants.run_defaults import ALL_MODELS, DATASET_SPLIT_SEED  # noqa: E402

_MODELS_DIR = Path(__file__).resolve().parent / "_models"

#: Model labels as the manuscript prints them. Deliberately not `MODEL_MAP`; see the
#: module docstring.
MANUSCRIPT_MODEL_LABELS: dict[str, str] = {
    "esm2_t6_8m": "ESM-2 8M",
    "esm2_t12_35m": "ESM-2 35M",
    "esm2_t30_150m": "ESM-2 150M",
    "esm2_t33_650m": "ESM-2 650M",
    "esm2_t36_3b": "ESM-2 3B",
    "esmc_small": "ESM C 300M",
    "esmc_large": "ESM C 600M",
    "protbert": "ProtBERT",
    "prott5_half": "ProtT5 Half",
    "ankh_base": "Ankh Base",
    "ankh3_large": "Ankh3 Large",
    "profluent_e1_150m": "Profluent-E1 150M",
    "profluent_e1_300m": "Profluent-E1 300M",
    "profluent_e1_600m": "Profluent-E1 600M",
}


@dataclass(frozen=True)
class Cell:
    """A cell whose LaTeX form is not its plain-text form.

    Only needed where the manuscript uses a LaTeX control sequence inside a value --
    the inter-word space in `Sarkisyan et al.\\ 2016` is the only case today. `latex`
    is emitted verbatim, so it is written already escaped.
    """

    text: str
    latex: str


@dataclass
class Table:
    """One rendered table: a title, column headers, rows of cells, notes.

    Cells hold plain text (or a `Cell` when the two formats must differ). Escaping
    happens in the renderers, so a `>` or a `_` is written once and comes out right
    in both Markdown and LaTeX.
    """

    key: str
    title: str
    headers: list[str]
    rows: list[list[str | Cell]]
    latex_colspec: str
    notes: list[str] = field(default_factory=list)
    #: Emit `\addlinespace` between rows, as the wide manuscript tables do.
    latex_row_gaps: bool = False


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _latex_escape(text: str) -> str:
    """Escape a plain-text cell for LaTeX, including `>` as inline math."""
    out = text.replace("\\", r"\textbackslash{}")
    for char in ("&", "%", "#", "_"):
        out = out.replace(char, "\\" + char)
    out = out.replace(">", "$>$").replace("~", r"\textasciitilde{}")
    return out


def render_markdown(table: Table) -> str:
    """Render a `Table` as a GitHub-flavoured Markdown pipe table plus its notes."""
    def row(cells: list[str | Cell]) -> str:
        return "| " + " | ".join(
            (c.text if isinstance(c, Cell) else c).replace("|", r"\|") for c in cells
        ) + " |"

    lines = [f"### {table.title}", ""]
    lines.append(row(table.headers))
    lines.append("|" + "|".join("---" for _ in table.headers) + "|")
    lines.extend(row(r) for r in table.rows)
    if table.notes:
        lines.append("")
        lines.extend(f"- {note}" for note in table.notes)
    lines.append("")
    lines.append(f"_Generated by `src/manuscript_tables.py --only {table.key}`._")
    return "\n".join(lines) + "\n"


def render_latex(table: Table) -> str:
    """Render a `Table` as a bare `tabular`, with the notes as `%` comments.

    The surrounding `\\begin{table}`, caption, label and any `\\small` /
    `\\tabcolsep` tuning stay in the manuscript: this block replaces the `tabular`
    and nothing else.
    """
    lines = [
        f"% {table.title}",
        f"% Generated by src/manuscript_tables.py --only {table.key} -- do not hand-edit.",
    ]
    lines.extend(f"% {note}" for note in table.notes)
    lines.append(f"\\begin{{tabular}}{{{table.latex_colspec}}}")
    lines.append("    \\toprule")
    header = " & ".join(f"\\textbf{{{_latex_escape(h)}}}" for h in table.headers)
    lines.append(f"    {header} \\\\")
    lines.append("    \\midrule")
    for index, cells in enumerate(table.rows):
        if table.latex_row_gaps and index:
            lines.append("    \\addlinespace")
        body = " & ".join(
            c.latex if isinstance(c, Cell) else _latex_escape(c) for c in cells
        )
        lines.append(f"    {body} \\\\")
    lines.append("    \\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Table 1 -- fine-tuning hyperparameters
# ---------------------------------------------------------------------------

#: Fields of an archived run that the manuscript asserts are constant everywhere.
#: Checked rather than assumed, and reported in the notes so the caption can be
#: verified against the runs.
_CONSTANT_FIELDS = (
    "epochs",
    "patience",
    "gradient_accumulation_steps",
    "optim",
    "weight_decay",
    "lr_scheduler_type",
    "warmup_steps",
    "max_grad_norm",
    "bf16",
    "gradient_checkpointing",
)

#: Fields that define a row of the hyperparameter table.
_ROW_FIELDS = ("learning_rate", "batch_size", "gradient_accumulation_steps")


def build_hyperparameter_table() -> Table:
    """Learning rate, batch size and effective batch size for every fine-tuned model.

    Raises `RuntimeError` if a model's archived runs disagree with one another on any
    row field: the manuscript prints one row per model and says the values are
    constant across tasks and regimes, so a disagreement makes the table's shape
    wrong, not just a cell.
    """
    per_model: dict[str, dict[tuple, list[str]]] = {}
    for key, cfg in ARCHIVED_RUN_CONFIGS.items():
        model, dataset, method = key.split("|")
        signature = tuple(cfg[f] for f in _ROW_FIELDS)
        per_model.setdefault(model, {}).setdefault(signature, []).append(
            f"{dataset}/{method}"
        )

    conflicts = []
    for model, signatures in per_model.items():
        if len(signatures) > 1:
            detail = "; ".join(
                f"{dict(zip(_ROW_FIELDS, sig))} in {sorted(cells)}"
                for sig, cells in sorted(signatures.items())
            )
            conflicts.append(f"  {model}: {detail}")
    if conflicts:
        raise RuntimeError(
            "Archived runs disagree within a model, so a one-row-per-model table "
            "cannot be correct:\n" + "\n".join(conflicts)
        )

    ordered = [m for m in ALL_MODELS if m in per_model]
    unknown = sorted(set(per_model) - set(ordered))
    if unknown:
        raise RuntimeError(
            f"Archived runs exist for models not in ALL_MODELS: {unknown}"
        )

    rows = []
    for model in ordered:
        learning_rate, batch_size, accumulation = next(iter(per_model[model]))
        rows.append([
            MANUSCRIPT_MODEL_LABELS.get(model, model),
            f"{learning_rate:.0E}",
            str(batch_size),
            str(batch_size * accumulation),
        ])

    notes = _hyperparameter_notes(len(ARCHIVED_RUN_CONFIGS))
    return Table(
        key="hyperparameters",
        title="Batch size and learning rate for every fine-tuned model",
        headers=["Model", "Learning rate", "Batch size", "Effective batch size"],
        rows=rows,
        latex_colspec="@{}lccc@{}",
        notes=notes,
    )


def _hyperparameter_notes(n_cells: int) -> list[str]:
    """Constants and per-task metrics behind the caption, read from the archive."""
    notes = [
        f"Derived from {n_cells} archived (model, dataset, method) configurations "
        "extracted from training_args.bin.",
    ]
    for field_name in _CONSTANT_FIELDS:
        values = {cfg[field_name] for cfg in ARCHIVED_RUN_CONFIGS.values()}
        if len(values) == 1:
            notes.append(f"Constant across all runs: {field_name} = {values.pop()}.")
        else:
            notes.append(
                f"NOT constant across runs: {field_name} takes {sorted(map(str, values))} "
                "-- the caption may not claim it is constant."
            )

    by_metric: dict[str, set[str]] = {}
    for key, cfg in ARCHIVED_RUN_CONFIGS.items():
        by_metric.setdefault(cfg["metric_for_best_model"], set()).add(key.split("|")[1])
    for metric, datasets in sorted(by_metric.items()):
        notes.append(
            f"Model selection on {metric} for: {', '.join(sorted(datasets))}."
        )
    return notes


# ---------------------------------------------------------------------------
# Table 2 -- quantization and LoRA adapter configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ModelSource:
    """One model class to read a configuration out of."""

    label: str
    module: str
    class_name: str


@dataclass(frozen=True)
class _Family:
    """A row of the quantization table: the models it covers and how they were used.

    `adapted` is False for the generative models. They are run for inference only, so
    their classes carry a `lora_target_modules` list that no published run ever
    instantiated; printing it would claim an adapter that was never trained.
    """

    label: str
    members: tuple[_ModelSource, ...]
    adapted: bool = True


#: Families in the order the manuscript prints them.
_FAMILIES: tuple[_Family, ...] = (
    _Family("ESM-2, Profluent-E1", (
        _ModelSource("ESM-2", "esm2", "ESM2"),
        _ModelSource("Profluent-E1", "profluent", "Profluent"),
    )),
    _Family("ProtBERT", (_ModelSource("ProtBERT", "protbert", "ProtBERT"),)),
    _Family("ProtT5, Ankh, Ankh3", (
        _ModelSource("ProtT5", "prott5", "ProtT5"),
        _ModelSource("Ankh", "ankh", "Ankh"),
        _ModelSource("Ankh3", "ankh3", "Ankh3"),
    )),
    _Family("ESMC", (_ModelSource("ESMC", "esmc", "ESMC"),)),
    _Family("ProLLaMA, ProtGPT2 (generation)", (
        _ModelSource("ProLLaMA", "prollama", "ProLlama"),
        _ModelSource("ProtGPT2", "protgpt2", "ProtGPT2"),
    ), adapted=False),
    _Family("ESM3 (generation)", (_ModelSource("ESM3", "esm3", "ESM3"),), adapted=False),
)

#: PEFT's architecture key for the model classes that pass no `lora_target_modules`.
#: All three wrap `T5EncoderModel` (see `_models/t5.py`), so PEFT's `t5` default
#: applies. Kept here rather than in the loaders because it is a fact about PEFT's
#: fallback, not about the checkpoint.
_PEFT_FALLBACK_ARCH: dict[str, str] = {
    "prott5": "t5",
    "ankh": "t5",
    "ankh3": "t5",
}


def _init_keywords(module: str, class_name: str) -> dict[str, ast.expr]:
    """Return the keyword arguments of `super().__init__(...)` in a model class.

    Static parse on purpose: importing the class downloads a tokenizer and, for three
    of them, executes remote code.
    """
    source = (_MODELS_DIR / f"{module}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name == class_name):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if not (isinstance(func, ast.Attribute) and func.attr == "__init__"):
                continue
            inner = func.value
            if isinstance(inner, ast.Call) and getattr(inner.func, "id", "") == "super":
                return {kw.arg: kw.value for kw in sub.keywords if kw.arg}
        raise LookupError(f"{class_name} in _models/{module}.py calls no super().__init__")
    raise LookupError(f"No class {class_name} in _models/{module}.py")


def _calls_function(module: str, class_name: str, function: str) -> bool:
    """True if the named class's body calls `function` anywhere."""
    source = (_MODELS_DIR / f"{module}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return any(
                isinstance(sub, ast.Call) and getattr(sub.func, "id", "") == function
                for sub in ast.walk(node)
            )
    return False


def _literal_list(value: ast.expr | None) -> list[str] | None:
    """`ast.literal_eval` a list-of-strings keyword, or None if it was not passed."""
    if value is None:
        return None
    return list(ast.literal_eval(value))


def _peft_default_targets(arch: str) -> list[str]:
    """PEFT's own default LoRA targets for an architecture key."""
    from peft.utils.constants import (  # noqa: PLC0415  -- import costs a second
        TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING as MAPPING,
    )

    targets = MAPPING.get(arch)
    if targets is None:
        raise LookupError(f"PEFT declares no default LoRA targets for {arch!r}")
    return list(targets)


def _per_member(values: dict[str, list[str] | str]) -> str:
    """Join one value per family member, annotating only when they differ."""
    distinct = {tuple(v) if isinstance(v, list) else v for v in values.values()}
    if len(distinct) == 1:
        only = next(iter(values.values()))
        return ", ".join(only) if isinstance(only, list) else only
    parts = []
    for label, value in values.items():
        rendered = ", ".join(value) if isinstance(value, list) else value
        parts.append(f"{rendered} ({label})")
    return "; ".join(parts)


def build_quantization_table() -> Table:
    """Modules skipped by the quantizer and targeted by the adapter, by family."""
    rows = []
    for family in _FAMILIES:
        skipped: dict[str, list[str] | str] = {}
        targeted: dict[str, list[str] | str] = {}
        for member in family.members:
            keywords = _init_keywords(member.module, member.class_name)
            skip = _literal_list(keywords.get("qlora_skip_modules")) or []
            if _calls_function(member.module, member.class_name, "swap_linear_to_4bit"):
                # The generic path feeds `qlora_skip_modules` to BitsAndBytesConfig;
                # this one bypasses it and replaces every nn.Linear in the tree, so
                # the declared skip list has no effect at runtime.
                skipped[member.label] = "none (every nn.Linear replaced)"
            else:
                skipped[member.label] = skip

            if not family.adapted:
                targeted[member.label] = "not adapted (inference only)"
                continue
            targets = _literal_list(keywords.get("lora_target_modules"))
            if targets is None:
                arch = _PEFT_FALLBACK_ARCH.get(member.module)
                if arch is None:
                    raise LookupError(
                        f"{member.class_name} passes no lora_target_modules and no "
                        "PEFT fallback architecture is recorded for it"
                    )
                targets = _peft_default_targets(arch)
            targeted[member.label] = targets

        rows.append([family.label, _per_member(skipped), _per_member(targeted)])

    return Table(
        key="quantization",
        title="Quantization and LoRA adapter configuration by model family",
        headers=[
            "Family",
            "Modules skipped by the quantizer",
            "LoRA target modules",
        ],
        rows=rows,
        latex_colspec=(
            "@{}>{\\RaggedRight\\arraybackslash}p{3.0cm}"
            ">{\\RaggedRight\\arraybackslash}p{4.6cm}"
            ">{\\RaggedRight\\arraybackslash}p{4.6cm}@{}"
        ),
        notes=_quantization_notes(),
        latex_row_gaps=True,
    )


def _quantization_notes() -> list[str]:
    """Adapter and quantizer settings shared by every model, read from the base class."""
    source = (_MODELS_DIR / "prot_model.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    settings: dict[str, dict[str, str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", "")
        if name not in ("LoraConfig", "BitsAndBytesConfig"):
            continue
        settings[name] = {
            kw.arg: ast.unparse(kw.value)
            for kw in node.keywords
            if kw.arg and kw.arg not in ("target_modules", "llm_int8_skip_modules")
        }

    notes = ["Module names are the identifiers in the model loaders, verbatim."]
    for name in ("LoraConfig", "BitsAndBytesConfig"):
        values = settings.get(name)
        if values:
            rendered = ", ".join(f"{k}={v}" for k, v in values.items())
            notes.append(f"{name} (_models/prot_model.py): {rendered}.")
    notes.append(
        "Target modules for ProtT5, Ankh and Ankh3 are PEFT's t5 default; the loaders "
        "pass none."
    )
    notes.append(
        "ESM3 is quantized by _utils/quantization.swap_linear_to_4bit, which replaces "
        "every nn.Linear and ignores the configured skip list."
    )
    return notes


# ---------------------------------------------------------------------------
# Table 3 -- dataset sizes, partitions and lengths
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _DatasetSpec:
    """One task of the benchmark: how to construct it and how to cite it.

    `source` is a citation label, the only hand-written cell in this table; every
    count beside it is computed.
    """

    key: str
    label: str
    source: str | Cell
    construct: Callable[[], object]


def _dataset_specs() -> tuple[_DatasetSpec, ...]:
    """The six published tasks, constructed exactly as `_finetune/prep.py` does."""
    from _protein_datasets.gb1_four_mutations import Gb1  # noqa: PLC0415
    from _protein_datasets.gfp_dataset import GFPDataset  # noqa: PLC0415
    from _protein_datasets.polya_dataset import PolyADataset  # noqa: PLC0415
    from _protein_datasets.secondary_structure_dataset import (  # noqa: PLC0415
        SecondaryStructureDataset,
    )
    from _protein_datasets.solubility_dataset import SolubilityDataset  # noqa: PLC0415
    from _protein_datasets.stability_dataset import StabilityDataset  # noqa: PLC0415

    return (
        _DatasetSpec(
            "gfp", "GFP",
            Cell("Sarkisyan et al. 2016", r"Sarkisyan et al.\ 2016"),
            GFPDataset,
        ),
        _DatasetSpec("stability", "Stability", "TAPE (train split)",
                     lambda: StabilityDataset("train")),
        _DatasetSpec("secondary_structure", "Secondary structure", "TAPE (train split)",
                     lambda: SecondaryStructureDataset("train")),
        _DatasetSpec("gb1", "GB1", "FLIP four-mutation set", Gb1),
        _DatasetSpec("solubility", "Solubility", "DeepSol (train+valid+test)",
                     SolubilityDataset),
        _DatasetSpec("polya", "PolyA", "ProteinGym DMS_sub_122", PolyADataset),
    )


#: Token cap applied by `ProtModel.encode`; the manuscript's final column counts the
#: sequences that exceed it and are therefore right-truncated.
MAX_SEQUENCE_LENGTH = 512


def split_sizes(n_records: int, seed: int = DATASET_SPLIT_SEED) -> tuple[int, int, int]:
    """Train/validation/test sizes for `n_records` under the published split.

    Reproduces `_finetune/processing.prepare_dataset_for_training`'s two nested
    `train_test_split` calls on an index-only dataset. The split permutes positional
    indices, so the sizes depend on the record count and the seed alone -- running it
    without the tokenizer map is exact, not an approximation.
    """
    from datasets import Dataset  # noqa: PLC0415  -- heavy import, only needed here

    index_only = Dataset.from_dict({"index": list(range(n_records))})
    outer = index_only.train_test_split(test_size=0.2, shuffle=True, seed=seed)
    inner = outer["test"].train_test_split(test_size=0.5, shuffle=True, seed=seed)
    return len(outer["train"]), len(inner["train"]), len(inner["test"])


def build_dataset_table(seed: int = DATASET_SPLIT_SEED) -> Table:
    """Record counts, split sizes, sequence lengths and over-cap counts per task."""
    import numpy as np  # noqa: PLC0415

    rows = []
    for spec in _dataset_specs():
        dataset = spec.construct()
        frame = dataset.data  # type: ignore[attr-defined]
        lengths = frame[dataset.input_col_name].astype(str).str.len().to_numpy()  # type: ignore[attr-defined]
        n_records = len(frame)
        train, validation, test = split_sizes(n_records, seed)
        median = float(np.median(lengths))
        median_text = f"{int(median):,}" if median.is_integer() else f"{median:,.1f}"
        rows.append([
            spec.label,
            spec.source,
            f"{n_records:,}",
            f"{train:,}",
            f"{validation:,}",
            f"{test:,}",
            f"{int(lengths.min()):,} / {median_text} / {int(lengths.max()):,}",
            f"{int((lengths > MAX_SEQUENCE_LENGTH).sum()):,}",
        ])

    notes = [
        f"Split sizes are produced by the split code at seed {seed}, not by nominal "
        "80/10/10 arithmetic.",
        f"The final column counts sequences longer than {MAX_SEQUENCE_LENGTH} aa, "
        "which are right-truncated.",
        "Source names the upstream dataset and is the one hand-written field here.",
    ]
    return Table(
        key="datasets",
        title="Dataset sizes, partitions and sequence lengths",
        headers=[
            "Task", "Source", "N", "Train", "Val", "Test",
            "Length (min/med/max)", ">512 aa",
        ],
        rows=rows,
        latex_colspec="@{}llrrrrlr@{}",
        notes=notes,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

#: Table id -> builder. `--only` takes these ids.
BUILDERS: dict[str, Callable[[], Table]] = {
    "hyperparameters": build_hyperparameter_table,
    "quantization": build_quantization_table,
    "datasets": build_dataset_table,
}

_SUFFIX = {"markdown": ".md", "latex": ".tex"}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the manuscript's derivable tables as Markdown and LaTeX.",
    )
    parser.add_argument(
        "--collection-name", default=".",
        help="Collection whose tables/ directory receives the output (default: '.', "
             "the published archive at the output root). The tables themselves are "
             "derived from the code and the dataset sources, not from the collection.",
    )
    parser.add_argument(
        "--format", choices=("markdown", "latex", "both"), default="both",
        help="Output format (default: both).",
    )
    parser.add_argument(
        "--out", default=None,
        help="Directory to write into, or '-' for stdout. "
             "Default: <collection>/tables/.",
    )
    parser.add_argument(
        "--only", action="append", choices=sorted(BUILDERS), default=None,
        help="Build only this table; repeatable. Default: all three.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the selected tables and write them, returning a process exit status."""
    args = _parse_args(argv)
    selected = args.only or list(BUILDERS)
    formats = ("markdown", "latex") if args.format == "both" else (args.format,)

    to_stdout = args.out == "-"
    out_dir = None
    if not to_stdout:
        out_dir = Path(args.out) if args.out else collection_root(args.collection_name) / "tables"
        out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for key in selected:
        table = BUILDERS[key]()
        for fmt in formats:
            text = render_markdown(table) if fmt == "markdown" else render_latex(table)
            if to_stdout:
                print(text)
                continue
            assert out_dir is not None
            path = out_dir / f"table_{key}{_SUFFIX[fmt]}"
            path.write_text(text, encoding="utf-8")
            written.append(path)

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
