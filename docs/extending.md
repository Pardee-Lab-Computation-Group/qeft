# Adding a model or a dataset

What to write and what to register so that a new model or task is picked up by the
fine-tuning entry points, the sweep drivers and the figures. The registries are
parallel dictionaries keyed by a short name and nothing checks them at import, so a
missing entry surfaces only once a sweep reaches that name, as a `KeyError`.
`tests/test_registries.py` checks them against each other.

## Adding a model

**Filename**: `model_name_with_underscores.py` in `src/_models/`.

### The class

Extend `ProtModel` (`src/_models/prot_model.py`), which holds the shared methods and
declares the abstract ones to override, and set the class properties.

`ProtModel.__init__` resolves `revision=None` against `MODEL_REVISIONS` and passes the
resolved SHA to `from_pretrained` as both `revision` and `code_revision`, so no loader
rides a branch head. Constructing a loader for a repository absent from that table
raises, so no loader can run unpinned. Pass `revision` explicitly only when one class
can load several repositories.

The module docstring gives the model name, a link to its paper, a link to its code or
weights, its parameter count, and its input and output shapes. Put any test script in
an `if __name__ == "__main__":` block.

### The registries

All of these live in `src/_constants/run_defaults.py` and are keyed by the model's
short name, except `MODEL_REVISIONS`, which is keyed by Hugging Face repository id.

| Registry | Entry | Enforced by |
|---|---|---|
| `ALL_MODELS` | the short name; what the per-model dicts are checked against | the test suite |
| `MODEL_MAP` | display name used in tables and figure labels | the test suite |
| `MODEL_SIZE_MAP` | parameter count, in millions | the test suite |
| `MODEL_BATCH_SIZES` | per-device fine-tuning batch size | the test suite |
| `MODEL_LEARNING_RATES` | fine-tuning learning rate | the test suite |
| `FAMILY_MAP` | the family the model is grouped under | the test suite |
| `MODEL_REVISIONS` | a pinned commit SHA per repository loaded | `model_revision`, at construction |
| `HEATMAP_MODEL_MAP` | two-line axis label for the heatmaps | nothing; `KeyError` at draw time |

"The test suite" is `tests/test_registries.py`, which checks that the five per-model
dicts cover `ALL_MODELS` exactly, in both directions.

A *generative* model is registered separately and does not go in `ALL_MODELS` at all:
the two sets are disjoint, and `tests/test_registries.py` checks that. `ALL_MODELS`
holds the encoders fine-tuned on the six downstream tasks; `GENERATIVE_MODELS` holds
the models used for unconditional generation, with `CAUSAL_MODELS` as its decoder-only
subset. Those also need `MODEL_COLORS` and `GEN_MODEL_DISPLAY_NAMES`, which the
generation figures read.

### The dispatch

`prep_model_and_dataset` in `src/_finetune/prep.py` maps the short name to the class
and is the only place that imports it; `finetune.py` validates `-mn` against
`ALL_MODELS` and passes the name straight through.

See `src/_models/esm2.py` for an encoder whose one class covers several
repositories, and `src/_models/protgpt2.py` for a causal generator.

## Adding a dataset

**Filename**: `dataset_name_with_underscores.py` in `src/_protein_datasets/`.

### The class

Extend `torch.utils.data.Dataset`. `__init__` retrieves and prepares the data as a
pandas dataframe and sets `input_col_name` and `target_col_name`; implement
`__getitem__` and `__len__`. The module docstring describes the source, its licence,
the target, and any caveat a reader of the scores would need. Put any test script in
an `if __name__ == "__main__":` block.

Two constraints, both documented in full in `datasets.md`:

* **Row order determines the split.** The 80/10/10 partition is drawn on positional
  index at seed 11235, so two copies of the same rows in a different order give
  different test sets. Impose an order in the loader rather than inheriting the
  source's.
* **Pin the source.** Fetch from a DOI or a commit SHA, not from a branch head or a
  "publish to web" spreadsheet. `datasets.md` records which of the existing loaders
  fetch from an unpinned source.

### The registries

| Registry | Entry |
|---|---|
| `DATASET_NAMES` (`run_defaults.py`) | the short name; the canonical task list |
| `DATASET_MAP` (`run_defaults.py`) | display name used in tables and figure labels |
| `ACCURACY_DATASETS` (`run_defaults.py`) | only if scored by accuracy, not Spearman |
| `prep_model_and_dataset` (`_finetune/prep.py`) | name -> class dispatch, and the `Task` |

`finetune.py` validates `-dn` against `DATASET_NAMES` and imports no dataset class, so
nothing there needs touching. `DATASET_COLORS` is deliberately partial — it colours
only the tasks one figure draws — and a new task needs an entry only if that figure
should cover it.

## The docstring convention

Every module carries a module docstring with a high-level summary, a short note on
each subroutine, and whatever non-obvious implementation detail a maintainer would
otherwise have to rediscover. Every module that is a direct entry point also ends its
docstring with usage examples for the common cases.

Two rules apply to the examples:

- **An example must run.** `tests/test_documentation.py` parses every example, resolves
  the script or module against the tree and checks each flag against that module's
  argparse, so a renamed flag fails the suite.
- **An example must not overwrite a published artefact.** Write to a scratch path and
  diff against the archive; the in-place regeneration, where it exists, is shown
  separately and labelled as such.

## Checking the result

Both procedures are checked by the CPU-only smoke suite. Neither command needs a GPU,
the datasets or the deposit, and neither writes anything:

```bash
# registry coverage: the new name is in every parallel dict, and no strays
pytest tests/test_registries.py

# the new module carries a docstring, and any example in it names real flags
pytest tests/test_documentation.py
```
