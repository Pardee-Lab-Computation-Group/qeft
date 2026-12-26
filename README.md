# Analysis of Quantized and Efficiently Adapted Protein Language Models

Code, analysis and figure generation for a benchmark study of 4-bit quantization with
low-rank adaptation (QLoRA) across protein language models.

The study covers four things, each with its own entry point:

1. **Fine-tuning performance** on six downstream tasks, comparing full fine-tuning,
   QLoRA, and a full-precision LoRA control that separates the effect of quantization
   from the effect of low-rank adaptation.
2. **Representation similarity** between arms (CKA and a kNN probe, layer by layer).
3. **Unconditional generation** from five generative PLMs, with structural and
   sequence-level evaluation.
4. **Training compute** — peak memory, throughput, power and energy — on a fixed grid of
   14 models x 9 batch sizes x 3 seeds.

Neither model weights nor datasets are redistributed, here or in the data record; each
is fetched from its own distributor on first use. See `THIRD_PARTY_NOTICES.md`, because
several model licences are not permissive. The published *results* are a separate Zenodo
deposit — see [Get the data](#get-the-data).

### Model revisions

Every loader in `src/_models/` resolves a 40-character Hugging Face commit SHA from
`MODEL_REVISIONS` in `src/_constants/run_defaults.py`, so no model is loaded from a
moving branch head.

Read the provenance column before trusting a pin. **The SHAs were recorded at release
time, not captured during the published runs**, which recorded no model revision at
all. Each entry is marked `cache` (the revision present in the release machine's
Hugging Face cache) or `hub-today` (the branch head at the time of recording, for a
model with no local snapshot). A `cache` SHA is therefore not evidence of what a
published run resolved; the archived fine-tuning runs carry no revision to check it
against. What a pin buys is that every rerun loads the same weights, instead of
whatever `main` points at that day.

ESM3 is a further exception: it loads through the ESM SDK, which accepts no `revision`
argument, so its SHA is recorded but not enforced. Five repositories carry only
`pytorch_model.bin` at the pinned revision, and that file is what loads — no loader
sets `use_safetensors`, so `transformers` 4.48.1 asks for `model.safetensors`, finds
none at the pinned SHA, and falls back to the `.bin` at that same SHA. Those entries
also record an SFconvertbot conversion commit, which is bookkeeping for a stray
`refs/pr/*` cache snapshot that no load ever reads.

```bash
# print the whole table, with provenance and per-repository caveats
python3 -c "import sys; sys.path.insert(0, 'src'); \
from _constants.run_defaults import format_model_revisions; print(format_model_revisions())"
```

## Hardware and runtime

Two very different requirements, depending on what you want to do.

**Analysis only** — every figure and every table, from the deposited data. No GPU, no
checkpoints, no external tools. Unpacked deposit is ~170 MB; a full re-render adds
~100 MB of figures. Host RAM and wall clock were not recorded.

**Re-running the experiments** — one GPU per run (see the warning in
`src/finetune.py`'s docstring: several visible devices make `Trainer` wrap the model in
`DataParallel`, which crashes 4-bit runs and silently changes the per-device batch size
for full runs). Peak VRAM at the published per-model batch sizes, measured on the
compute-benchmark grid:

| Stage | Device of record | Peak VRAM (GiB) | Scale | Measured wall clock |
|---|---|---|---|---|
| Fine-tuning, QLoRA arm | not recorded | 1.1 – 3.5 | 252 runs | not recorded |
| Fine-tuning, full arm | not recorded | 1.0 – 54.3 | 252 runs | not recorded |
| Representation analysis | not recorded | model-load only | 504 checkpoint dirs | not recorded |
| Unconditional generation | not recorded | not recorded | 5 models x 3 seeds | not recorded |
| Generation latency | RTX 5090 | 3.5 – 27.7 | 30 cells | 1.3 h |
| Training-compute sweep | NVIDIA GB10 | up to 81.4 | 756 cells | 29.9 h |

Each fine-tuning arm is 84 cells (14 models x 6 tasks) x 3 seeds = 252 runs; the two
arms together are the 504 checkpoint directories the representation analysis reads.

Notes on those numbers:

- The VRAM figures are `peak_mem_reserved` from
  `resources/output/benchmark/compute_benchmark_dgx_spark.csv`, at the batch size each
  model actually trained with and at the benchmark's fixed sequence length of 256,
  converted from MB to GiB. They give the order of magnitude for a fine-tuning run
  rather than a guaranteed ceiling for one.
- The 54.3 GiB upper bound on the full arm is ESM-2 3B at batch size 8; it needs an
  80 GB-class accelerator. Everything else in the full arm fits in 24 GB. The whole
  QLoRA arm fits in 4 GB.
- The two measured wall clocks are sums of the measurement windows only, excluding
  model load and warmup. The archived fine-tuning runs recorded no duration and no
  hardware, so those rows say "not recorded" rather than carrying an estimate.
- **The compute-benchmark figures are device-bound and cannot be reproduced on other
  hardware.** `compute_benchmark_dgx_spark.csv` is a measurement taken on one NVIDIA
  GB10; re-running `benchmark_batch.py` elsewhere produces a new measurement, not a
  reproduction of this one. The same is true of the generation-latency figure on the
  RTX 5090.

Peak disk, if you re-run everything: ~707 GB of outputs (643 GB of it fine-tuning
checkpoints), ~20 GB of generated structures and MSAs, and ~737 GB of model weights in
the Hugging Face cache. None of that is in the deposit.

## Install

The conda environment is the supported route and pins the exact stack the published
results were produced with (torch 2.11.0+cu128, transformers 4.48.1, peft 0.18.1,
bitsandbytes 0.49.2). Python 3.12 or newer is required.

```bash
micromamba create -y -p /opt/conda/envs/qeft -f env.yaml
micromamba activate /opt/conda/envs/qeft
pip install -e . --no-deps          # registers the package; resolves nothing
```

Two dependency files, which are not interchangeable:

| File | What it is |
|---|---|
| `env.yaml` | **Intent.** The direct dependencies, pinned, with a note on why each pin is what it is. Install this. |
| `requirements.lock.txt` | **Exact.** The complete transitive freeze, 176 pins. Installable on its own, and the one to cite for reproduction. |

There is no `requirements.txt`. The lock is generated with
`pip list --format=freeze` rather than `pip freeze`: the latter renders a
conda-built package as a local build path that exists on no other machine.

### Container

```bash
docker build -f docker/Dockerfile -t qeft:runtime .
```

`docker/Dockerfile` is the authoritative image: CUDA 12.8 with the `env.yaml`
environment, plus `fonts-liberation`. The figure code renders in Arial or Liberation
Sans only, because the layout helpers size and position from measured text extents.
Every figure entry point checks the family matplotlib resolves before rendering
anything and, if it is neither, raises a message naming the fix, so no figure is
silently rasterised in a fallback face. Installing Arial on the host does not help:
the compose file mounts only the repository into the container, so host fonts are
invisible to matplotlib inside it.

## Get the data

Nothing under `resources/output/` is in version control. Every command in the next two
sections reads that tree, so without the deposit the first one fails with
`FileNotFoundError`.

The data record is **https://doi.org/10.5281/zenodo.25641616**.

Download the archives, unpack them into one directory, and point the code at it:

```bash
mkdir -p /data/qeft-archive
# one tar.zst per top-level collection, from the Zenodo data record
for a in *.tar.zst; do tar --zstd -xf "$a" -C /data/qeft-archive; done

export QEFT_OUTPUT_ROOT=/data/qeft-archive
```

The archives unpack to collection names verbatim; **do not reorganise them**, because
five collection names, plus `.`, are hardcoded in the analysis code. The result:

```
/data/qeft-archive/
  artefact_index.csv          per-artefact provenance: writer, regeneration command, SHA-256
  benchmark/                  training-compute sweep          \
  figures/                    published renders                |  the flat collection,
  finetuning/                 per-run CSVs and predictions     |  selected by `--collection .`
  kl_divergence/                                               |
  unconditional/                                              /
  benchmark_longwin/          named collections, each selected by its own name
  benchmark_lora/
  gen_benchmark_n50/
  rep_corrected/
  lora_arm/
  splits/                     train/val/test membership per task, keyed by sequence SHA-256
  tables/                     the manuscript table sources
```

`QEFT_OUTPUT_ROOT` is read on every call, and everything written during a run lands
under it, so the checkout's own `resources/output/` is never touched. If you would
rather relocate the whole `resources/` tree (datasets included), use
`QEFT_RESOURCES_PATH` instead.

### Collections

Every run writes into a *collection* — a named directory under the output root holding
`finetuning/`, `benchmark/`, `rep_analysis/` and `figures/` stages. Pass
`--collection-name <name>`; omit it and a fresh datetime-stamped name is used.

The collection name `.` resolves to the flat archive at the output root, which is where
the published results live. Most analysis commands are run against `.`.

## Reproduce the analysis

These read the deposit. No GPU, no checkpoints, no external tools.

```bash
# Every publication figure (all 23 stems, five processes, .svg and .png each)
python3 src/make_all_figures.py --collection .

# ...or see the five commands it would run, without running them
python3 src/make_all_figures.py --collection . --dry-run

# The three derivable manuscript tables, as LaTeX and Markdown
python3 src/manuscript_tables.py --collection-name . --format both

# Fine-tuning performance: rebuild the aggregate CSV, then Figures 2, 3, S1
python3 src/perf_analysis.py --collection-name .

# Representation analysis without the checkpoint tree: Figures 4, 5, S2, S3.
# Under --from-cache the read and write collections are separate: --collection-name
# is read, --out-collection written. The figure code reads rep_corrected, so name it.
python3 src/rep_analysis.py --from-cache --collection-name rep_corrected \
    --out-collection rep_corrected

# Top-k ranking metrics (supplementary)
python3 src/topk_analysis.py --collection-name .

# Compute benchmark figures and the dispersion table (Figures 8, 9)
cd src && python3 -m _analysis.figure_publication --collection . --only compute

# Generation latency (Figure 10)
python3 src/gen_perf_analysis.py --collection-name gen_benchmark_n50
```

`src/make_all_figures.py` is the driver to use for "everything": four of the 23 stems
are written by standalone scripts rather than by the figure registry, so
`python3 -m _analysis.figure_publication --collection .` on its own produces 19 of them
and exits 0.

`--from-cache` on `rep_analysis.py` re-aggregates and re-renders from the per-slice
CSVs in the deposit — 1,506 small files, about 1 MB of data — instead of loading both
checkpoints of every slice. Without it the command needs the full fine-tuning tree
(504 run directories, ~643 GB), which is not deposited. It imports no model and touches
no GPU.

Omit `--out-collection` and the summaries land in a fresh datetime collection, which
the figure code does not read; that default exists so a partial re-aggregation cannot
replace the deposited summary arrays. `--out-collection rep_corrected` regenerates
those arrays in place, and a subset run (`--models`, `--datasets`, `--seeds`) is
refused there, because each summary array is rewritten whole.

## Verify

```bash
# Registry, path and contract smoke tests. No GPU, no data, seconds.
pip install pytest numpy pandas scipy matplotlib
pytest

# Every deposited artefact present, with its recorded SHA-256. Writes nothing.
python3 src/artefact_index.py --check
```

The smoke suite checks registry consistency, path resolution, the external-tool error
contract and the shared statistical helpers; see `tests/README.md`. It does not test
the science.

`artefact_index.py` honours `QEFT_OUTPUT_ROOT`, so it checks an unpacked copy of the
data record in place without the record having to sit inside the checkout.

## Reproduce the experiments

These need GPUs, and the fine-tuning ones need one visible GPU per run. Each entry
point documents its own common invocations at the bottom of its module docstring; the
examples below are the shapes, not the full matrix.

```bash
# One fine-tuning cell. Epochs, learning rate, batch size, patience and the
# model-selection metric all default to what that cell actually trained with.
CUDA_VISIBLE_DEVICES=0 python3 src/finetune.py \
    -mn esm2_t6_8m -dn gfp -m qlora -cn my_run --skip-wandb

# A sweep (--dry-run prints the run list and exits)
python3 src/finetune_batch.py --methods full qlora lora --datasets gfp \
    --collection-name my_run --gpus 0 1 --dry-run

# Representation analysis from checkpoints (CKA + kNN probe)
python3 src/rep_analysis.py --collection-name my_run

# Training compute benchmark (device-bound; see Hardware and runtime)
python3 src/benchmark_batch.py --collection-name my_sweep

# Generation latency benchmark
python3 src/gen_benchmark_batch.py --collection-name my_gen_sweep

# Unconditional generation and its evaluation (needs the external tools)
python3 src/generate_eval.py --all-models -s 4 20 11235
```

Every hyperparameter `finetune.py` resolves is printed at startup with its source —
archived run, fallback default, or explicit flag — so it is never ambiguous which was
used. A cell with no archived run falls back to `MODEL_LEARNING_RATES`,
`MODEL_BATCH_SIZES`, `DEFAULT_EPOCHS` and `DEFAULT_PATIENCE`.

### Seeds

Three training seeds throughout: **4, 20, 11235**. The train/validation/test split uses
a separate fixed seed, **11235**, for every model, task and training seed, so all arms
see an identical partition — which is what makes the paired comparison valid. See
`docs/datasets.md`.

## External tools

**Only `src/generate_eval.py` needs any of these.** Fine-tuning, representation
analysis, KL divergence and the compute benchmarks run with none of them installed.

Each is resolved through an environment variable and has **no default**, because no
path is right on any machine but the one the tool was installed on. Unset, each
constant is a sentinel that raises `FileNotFoundError` naming the variable and what it
is for, rather than failing with an opaque error from inside a subprocess.

| Variable | Tool |
|---|---|
| `FOLDSEEK_DB_PATH` | Foldseek PDB database (`foldseek databases PDB pdb tmp`) |
| `COLABFOLD_BIN_PATH` | LocalColabFold conda prefix (provides `colabfold_search`) |
| `COLABFOLD_DB_PATH` | ColabFold/MMseqs2 databases (UniRef30 + ColabFoldDB) |
| `S4PRED_PATH` | S4Pred checkout containing `run_model.py` |
| `AIUPRED_PATH` | AIUPred checkout providing the `aiupred` package |

```bash
export FOLDSEEK_DB_PATH=/path/to/foldseek/db
export COLABFOLD_BIN_PATH=/path/to/localcolabfold/colabfold-conda
export COLABFOLD_DB_PATH=/path/to/mmseqs2/db
export S4PRED_PATH=/path/to/s4pred
export AIUPRED_PATH=/path/to/aiupred
```

Where exporting is inconvenient, copy `src/_constants/custom_paths.template.py` to
`custom_paths.py` in the same directory and edit it; that file is gitignored and
overrides the environment.

Boltz-2 is the exception: it is a pinned pip dependency in `env.yaml`
(`boltz[cuda]==2.2.1`) and needs no path variable.

Install instructions for the other four are upstream:
[LocalColabFold](https://github.com/YoshitakaMo/localcolabfold),
[Foldseek](https://github.com/steineggerlab/foldseek),
[s4pred](https://github.com/psipred/s4pred),
[AIUPred](https://aiupred.elte.hu/) (free for academic use, but requires a request to
its authors and may not be redistributed).

## Scope of this deposit

Three tiers:

**Self-contained.** Every figure and every derivable table regenerates from the data
record alone, on CPU: the 23 publication stems, the three manuscript tables, the
fine-tuning aggregates and per-sample predictions, the representation sweep via
`--from-cache`, the KL divergence results, the unconditional-generation summaries, and
the compute and generation benchmark CSVs.

The per-sample predictions cover the three ranking tasks only -- GFP, GB1 and PolyA --
which is 251 of the 504 seed-level runs. Secondary structure is token-level, where
ranking metrics do not apply and `_save_test_predictions` writes nothing; solubility and
stability were never dumped. A published score can therefore be re-derived from archived
predictions for those 251 values and for no others; the remaining 253 are available only
as the aggregated scores in the fine-tuning CSVs.

**Needs the network, or an external tool.** Re-running any experiment: model weights
come from the Hugging Face Hub, datasets from their own distributors (one exception,
below), and unconditional-generation evaluation needs Foldseek, ColabFold, s4pred and
AIUPred installed and pointed at.

**Excluded, deliberately.** No model weights — 737 GB, and Ankh/Ankh3/ProteinGLM are
CC-BY-NC-SA while ProtT5/ProtBERT declare no licence, so a derivative deposit would be
a licence problem independent of the size. No fine-tuning checkpoints (643 GB); nothing
in the verification path reads one. No bulk Boltz-2 structures or MSAs (~20 GB).

Two deposited artefacts are measurements, not derivable outputs:

- `resources/output/benchmark/compute_benchmark_dgx_spark.csv` is a **measurement of
  record**, not a derivable artefact. The per-cell JSONs behind it are not in this
  tree. The CSV plus its `hw` columns is the primary record, and no script in `src/`
  rebuilds it.
- `finetuning/finetuning-perfs-last-block.csv` is likewise a **measurement of record**.
  It is the aggregate Figs. 2, 3, S1 and `pub_arm_decomposition` read, and no script in
  `src/` rebuilds it.

No dataset is carried in the deposit. The record instead carries the train/validation/
test membership tables for all six tasks, keyed by the SHA-256 of each sequence, so the
published partition is recoverable from any copy of a source dataset regardless of row
order. The solubility task's PEER S3 mirror no longer resolves; its canonical source is
the DeepSol release at https://doi.org/10.5281/zenodo.1162886. See `docs/datasets.md`.

## Datasets

Six tasks: GFP, stability, secondary structure, GB1, solubility and PolyA. Sizes,
splits, label distributions, mutational composition and two task-definition caveats
that affect how the scores should be read are documented in **`docs/datasets.md`**.

Two properties govern how the scores should be read: the splits are **uniformly
random, not homology-aware**, and the canonical published splits (CASP12, CB513, TS115,
FLIP, TAPE test) are **not** used, so absolute numbers are not comparable to
leaderboards. The paired within-cell comparison the study makes is unaffected.

## Extending the code

Adding a model or a dataset means touching several registries that the smoke suite
checks against each other, so the step-by-step is kept in **`docs/extending.md`** rather
than here. It covers the file layout, the base classes to extend, and the full set of
registry entries a new model needs -- including `MODEL_REVISIONS`, without which the
loader raises rather than silently tracking a branch head.

## Repository layout

```
src/                    entry points (one concern each; see each docstring)
  _models/              per-model loaders, all extending ProtModel
  _protein_datasets/    per-dataset torch Datasets
  _finetune/            training loop, metrics, split construction
  _generate/            unconditional generation and the KL divergence pipeline
  _benchmark/           compute and generation benchmark runners
  _analysis/            figure and statistics modules
  _external_tools/      s4pred, AIUPred and Boltz-2 subprocess wrappers
  _utils/               determinism, quantization config, run manifests
  _constants/           paths, run defaults, shared literals
tests/                  CPU-only smoke suite
docs/                   dataset and split documentation
docker/                 the authoritative container image
```

## License

MIT, see `LICENSE`. This covers the code in this repository only — not the model
weights or datasets it downloads, several of which carry non-permissive terms. See
`THIRD_PARTY_NOTICES.md`. The accompanying data record is CC BY 4.0; see
`LICENSE-data`.

## Citation

See `CITATION.cff`, and `CHANGELOG.md` for what changed between released versions.
