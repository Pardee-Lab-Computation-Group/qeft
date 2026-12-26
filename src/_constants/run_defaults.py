"""
Single source of truth for defaults shared across the analysis pipelines.

Anything that would otherwise be copy-pasted between `finetune_batch.py`,
`benchmark_batch.py`, `_benchmark/config.py`, `rep_analysis.py`,
`_analysis/finetuning_perf_analysis.py`, `_analysis/gen_analysis.py`,
`_analysis/kl_analysis_figures.py`, `kl_analysis.py`, and `generate_eval.py`
lives here.

Conventions:
  - Default seeds are [4, 20, 11235] in this repository's seed-list ordering.
    The `seed_1`, `seed_2`, `seed_3` columns in `finetuning-perfs.csv` map
    1:1 to seeds 4, 20, 11235 respectively.
  - `ALL_MODELS` is every model wired into the codebase and rendered in the
    analysis figures.
  - Palette: a single per-model line colour is used in KL line plots, the
    radar, and any other figure where a model is one curve.
  - `MODEL_REVISIONS` is the one place a Hugging Face commit SHA is written
    down. Every `_models/` loader resolves its revision from it, so no model
    is ever loaded from a moving branch head.

Subroutines
-----------
resolve_collection_name  : run-name helper; returns the given name or a fresh
                           `YYYY_MM_DD_HH_MM_SS` stamp.
ModelRevision            : one pinned Hugging Face repository — the SHA, how
                           that SHA was obtained, and any per-repo caveat.
model_revision_entry     : look up the `ModelRevision` for a hub repo id.
model_revision           : look up the SHA alone; what the loaders call.
format_model_revisions   : render the whole table as fixed-width text, for
                           release documentation and for eyeballing the pins.
"""

from dataclasses import dataclass
from datetime import datetime

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Seeds and run knobs
# ---------------------------------------------------------------------------

SEEDS: list[int] = [4, 20, 11235]

#: Seed for the 80/10/10 train/validation/test partition built by
#: `_finetune.processing.prepare_dataset_for_training`. This is NOT a training seed:
#: it fixes *which sequences land in which split*, and every result in this
#: repository is produced under this value.
#:
#: It lives here so that training and analysis cannot disagree about it. Anything
#: that needs the evaluation split must import this constant: a second literal
#: elsewhere silently changes which sequences are held out.
DATASET_SPLIT_SEED: int = 11235
DEFAULT_EPOCHS: int = 20
DEFAULT_PATIENCE: int = 3

# Generation defaults
DEFAULT_LENGTH_BINS: list[tuple[int, int]] = [(100, 150), (150, 200), (200, 300)]
DEFAULT_N_SEQS_PER_BIN: int = 250

# KL defaults
DEFAULT_KL_N_PER_BIN: int = 500

# Benchmark defaults
BENCHMARK_BATCH_SIZES: list[int] = [1, 2, 4, 8, 16, 32, 64, 128, 256]
#: Methods swept by the compute benchmark. Three arms rather than two: the
#: full-vs-qlora contrast conflates the memory saved by *low-rank adaptation* (few
#: optimizer states) with the memory saved by *4-bit storage*, and "lora" separates
#: the two. The archived benchmark collection carries the full and qlora arms only;
#: the lora cells sit in the separate `benchmark_lora` collection, read by
#: `src/lora_compute_analysis.py --lora-collection benchmark_lora`.
BENCHMARK_METHODS: list[str] = ["full", "qlora", "lora"]

BENCHMARK_MAX_LENGTH: int = 256
BENCHMARK_WARMUP_STEPS: int = 3
BENCHMARK_MEASURED_STEPS: int = 15
BENCHMARK_SAMPLE_PERIOD_S: float = 0.2

# Generation-benchmark defaults (compute throughput, not output quality —
# see src/gen_benchmark.py for the surrounding measurement pipeline).
GEN_BENCHMARK_METHODS: list[str] = ["full", "q"]
GEN_BENCHMARK_N_WARMUP_SEQS: int = 2
GEN_BENCHMARK_N_MEASURED_SEQS: int = 10
GEN_BENCHMARK_MAX_NEW_TOKENS: int = 200
GEN_BENCHMARK_SAMPLE_PERIOD_S: float = 0.2


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

ALL_MODELS: list[str] = [
    "esm2_t6_8m",
    "esm2_t12_35m",
    "esm2_t30_150m",
    "esm2_t33_650m",
    "esm2_t36_3b",
    "esmc_small",
    "esmc_large",
    "protbert",
    "prott5_half",
    "ankh_base",
    "ankh3_large",
    "profluent_e1_150m",
    "profluent_e1_300m",
    "profluent_e1_600m",
]

# Generative models for unconditional generation evaluation
GENERATIVE_MODELS: list[str] = ["prollama", "protgpt2", "esm3", "progen2", "proteinglm"]

# Subset of generative models that are autoregressive (used by KL analysis)
CAUSAL_MODELS: list[str] = ["prollama", "protgpt2", "progen2", "proteinglm"]

DATASET_NAMES: list[str] = [
    "gfp",
    "stability",
    "secondary_structure",
    "gb1",
    "solubility",
    "polya",
]

DATASET_MAP: dict[str, str] = {
    "gfp": "GFP",
    "stability": "Stability",
    "secondary_structure": "Secondary Structure",
    "gb1": "GB1",
    "solubility": "Solubility",
    "polya": "PolyA",
}

MODEL_MAP: dict[str, str] = {
    "esm2_t6_8m":          "ESM-2 8M",
    "esm2_t12_35m":        "ESM-2 35M",
    "esm2_t30_150m":       "ESM-2 150M",
    "esm2_t33_650m":       "ESM-2 650M",
    "esm2_t36_3b":         "ESM-2 3B",
    "esmc_small":          "ESMC 300M",
    "esmc_large":          "ESMC 600M",
    "protbert":            "ProtBert",
    "prott5_half":         "ProtT5 XL",
    "ankh_base":           "Ankh Base",
    "ankh3_large":         "Ankh3 Large",
    "profluent_e1_150m":   "Profluent-E1 150M",
    "profluent_e1_300m":   "Profluent-E1 300M",
    "profluent_e1_600m":   "Profluent-E1 600M",
}

# Two-line display labels for heatmap column and row headers.
# Derived from MODEL_MAP but with \n breaks; short names stay single-line.
HEATMAP_MODEL_MAP: dict[str, str] = {
    "esm2_t6_8m":          "ESM-2\n8M",
    "esm2_t12_35m":        "ESM-2\n35M",
    "esm2_t30_150m":       "ESM-2\n150M",
    "esm2_t33_650m":       "ESM-2\n650M",
    "esm2_t36_3b":         "ESM-2\n3B",
    "esmc_small":          "ESMC\n300M",
    "esmc_large":          "ESMC\n600M",
    "protbert":            "ProtBert",
    "prott5_half":         "ProtT5 XL",
    "ankh_base":           "Ankh\nBase",
    "ankh3_large":         "Ankh3\nLarge",
    "profluent_e1_150m":   "Profluent-E1\n150M",
    "profluent_e1_300m":   "Profluent-E1\n300M",
    "profluent_e1_600m":   "Profluent-E1\n600M",
}

# Parameter counts in millions
MODEL_SIZE_MAP: dict[str, int] = {
    "esm2_t6_8m":          8,
    "esm2_t12_35m":        35,
    "esm2_t30_150m":       150,
    "esm2_t33_650m":       650,
    "esm2_t36_3b":         3000,
    "esmc_small":          300,
    "esmc_large":          600,
    "protbert":            420,
    "prott5_half":         3000,
    "ankh_base":           726,
    "ankh3_large":         1880,
    "profluent_e1_150m":   150,
    "profluent_e1_300m":   300,
    "profluent_e1_600m":   600,
}

MODEL_BATCH_SIZES: dict[str, int] = {
    "esm2_t6_8m":          32,
    "esm2_t12_35m":        32,
    "esm2_t30_150m":       32,
    "esm2_t33_650m":       16,
    "esm2_t36_3b":         8,
    "esmc_small":          32,
    "esmc_large":          32,
    "protbert":            32,
    "prott5_half":         8,
    "ankh_base":           8,
    "ankh3_large":         8,
    "profluent_e1_150m":   32,
    "profluent_e1_300m":   16,
    "profluent_e1_600m":   16,
}

MODEL_LEARNING_RATES: dict[str, float] = {
    "esm2_t6_8m":          5e-5,
    "esm2_t12_35m":        5e-5,
    "esm2_t30_150m":       5e-5,
    "esm2_t33_650m":       5e-5,
    "esm2_t36_3b":         5e-6,
    "esmc_small":          5e-5,
    "esmc_large":          5e-5,
    "protbert":            5e-6,
    "prott5_half":         5e-6,
    "ankh_base":           5e-5,
    "ankh3_large":         5e-5,
    "profluent_e1_150m":   5e-5,
    "profluent_e1_300m":   5e-5,
    "profluent_e1_600m":   5e-5,
}

# Family groupings — members within a family are connected by a dashed line in
# scatter plots. `profluent_e1_*` is one connected family. ProtBert vs ProtT5
# are kept separate (encoder-only vs encoder-
# decoder), and Ankh vs Ankh3 likewise (different generations / arch details).
FAMILY_MAP: dict[str, str] = {
    "esm2_t6_8m":          "ESM-2",
    "esm2_t12_35m":        "ESM-2",
    "esm2_t30_150m":       "ESM-2",
    "esm2_t33_650m":       "ESM-2",
    "esm2_t36_3b":         "ESM-2",
    "esmc_small":          "ESMC",
    "esmc_large":          "ESMC",
    "protbert":            "ProtBert",
    "prott5_half":         "ProtT5",
    "ankh_base":           "Ankh",
    "ankh3_large":         "Ankh3",
    "profluent_e1_150m":   "Profluent-E1",
    "profluent_e1_300m":   "Profluent-E1",
    "profluent_e1_600m":   "Profluent-E1",
}

# Datasets where the eval metric is accuracy rather than spearmanr
ACCURACY_DATASETS: set[str] = {"secondary_structure"}


# ---------------------------------------------------------------------------
# Pinned Hugging Face revisions
# ---------------------------------------------------------------------------

#: Date the `hub-today` SHAs below were read from the Hub metadata API.
#: Only the repository metadata was fetched; no weights were downloaded.
MODEL_REVISIONS_OBSERVED: str = "2026-12-25"


@dataclass(frozen=True)
class ModelRevision:
    """One pinned Hugging Face repository.

    Attributes
    ----------
    repo_id
        The hub id, exactly as a loader in `_models/` passes it to
        `from_pretrained`.
    sha
        Full 40-character commit SHA. Short SHAs are not used: the hub accepts
        them, but they are ambiguous in a provenance record.
    provenance
        How the SHA was obtained. See `PROVENANCE_CACHE` /
        `PROVENANCE_HUB_TODAY`.
    note
        Per-repository caveat, where one exists.
    safetensors_ref, safetensors_sha
        The SFconvertbot conversion pull request whose `model.safetensors` sits
        in the local Hugging Face cache beside the pinned snapshot. The weights
        loaded at `sha` are the `.bin`; these two fields identify the
        conversion snapshot so it is not mistaken for them.
        `format_model_revisions` renders them as their own row. See the note
        under `MODEL_REVISIONS` on safetensors auto-conversion.
    """

    repo_id: str
    sha: str
    provenance: str
    note: str = ""
    safetensors_ref: str | None = None
    safetensors_sha: str | None = None


#: The SHA was taken from a local Hugging Face snapshot, as the
#: `models--<org>--<name>/refs/main` entry under `MODELS_PATH`. It states that
#: this is the revision present in that cache, not that a previous run resolved
#: it: the archived fine-tuning runs recorded no model revision. What the pin
#: buys is that a rerun loads the same weights the cache holds, instead of
#: whatever `main` points at that day.
PROVENANCE_CACHE: str = "cache"

#: No local snapshot exists for this repository, so the SHA is the branch head
#: as of `MODEL_REVISIONS_OBSERVED`. It pins future runs; it does not establish
#: the revision an earlier run resolved.
PROVENANCE_HUB_TODAY: str = "hub-today"

#: Hub repository id -> pinned revision, for every repository any `_models/`
#: loader can ask for. `ProtModel.__init__` resolves against this table, so a
#: loader that is not represented here raises rather than silently riding
#: `main`.
#:
#: Several of these repositories have moved since the weights in the local cache
#: were fetched, and the pin is what keeps the loaders off those newer heads:
#:
#:   - The three `Synthyra/Profluent-E1-*` repositories were restructured onto
#:     a "FastPLMs" runtime on 2026-07-23. That runtime imports
#:     `AttentionInterface` / `AttentionMaskInterface` from `transformers`,
#:     names that do not exist in the 4.48.1 this project pins, so every
#:     revision from that date onward raises ImportError on load. The pins
#:     below are the last pre-restructure revisions (2026-06-17); their
#:     `auto_map` resolves to `modeling_e1.E1ForSequenceClassification`, which
#:     is what the archived `config.json` files record. Do not bump without
#:     re-training, or at minimum re-validating, the 54 Profluent prediction
#:     cells.
#:   - `Synthyra/ESMplusplus_{small,large}` likewise moved on 2026-10-09; the
#:     pins are the pre-move revisions, which is what the local cache holds
#:     and what the ESM-C loader therefore keeps loading.
#:   - ProteinGLM is pinned under the `proteinglm/` organisation. It was
#:     originally published under `Bo1015/proteinglm-*`, and that namespace now
#:     returns HTTP 401, so the old ids no longer load. All three `proteinglm/`
#:     repositories report `lastModified` 2024-11-20: the transfer was a
#:     rename, not a re-release.
#:   - `EvolutionaryScale/esm3-sm-open-v1` has had main at 8a058b34 since
#:     2026-12-07; the pin is the earlier snapshot the cache holds.
#:
#: Every other repository reports a `main` that has not moved (`lastModified`
#: checked against the Hub on `MODEL_REVISIONS_OBSERVED`), so for those the
#: pinned SHA is also the current branch head.
#:
#: SAFETENSORS AUTO-CONVERSION. Five repositories here carry only
#: `pytorch_model.bin` at the pinned revision, and the weights still come from
#: that pin. No loader sets `use_safetensors`, so `transformers` 4.48.1 asks
#: for `model.safetensors`, then `model.safetensors.index.json`, finds neither
#: at the pinned SHA, and falls back to `pytorch_model.bin` at that same SHA
#: (`modeling_utils.PreTrainedModel.from_pretrained`). The SFconvertbot pull
#: request can only supply weights when a caller passes
#: `use_safetensors=True` *and* leaves `revision` at `"main"`, which pinning a
#: SHA rules out.
#:
#: Having loaded a `.bin` from a repository with no safetensors on it,
#: `from_pretrained` starts a background `Thread-auto_conversion`
#: (`transformers.safetensors_conversion.auto_conversion`) that resolves the
#: conversion pull request and downloads its `model.safetensors`. The thread's
#: return value is discarded -- the model in memory is the `.bin` -- so its
#: only trace is a `refs/pr/*` snapshot in the local cache holding
#: `model.safetensors` and nothing else, not even a `config.json`.
#: The five repositories concerned are `Rostlab/prot_bert`,
#: `Rostlab/prot_t5_xl_half_uniref50-enc`, `ElnaggarLab/ankh-base`,
#: `ElnaggarLab/ankh3-large` and `nferruz/ProtGPT2`; their `safetensors_ref` /
#: `safetensors_sha` record which commit that snapshot is, so it is not
#: mistaken for the pinned weights.
MODEL_REVISIONS: dict[str, ModelRevision] = {
    # --- ESM-2 (facebook) -------------------------------------------------
    "facebook/esm2_t6_8M_UR50D": ModelRevision(
        "facebook/esm2_t6_8M_UR50D",
        "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
        PROVENANCE_CACHE,
    ),
    "facebook/esm2_t12_35M_UR50D": ModelRevision(
        "facebook/esm2_t12_35M_UR50D",
        "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
        PROVENANCE_CACHE,
    ),
    "facebook/esm2_t30_150M_UR50D": ModelRevision(
        "facebook/esm2_t30_150M_UR50D",
        "a695f6045e2e32885fa60af20c13cb35398ce30c",
        PROVENANCE_CACHE,
    ),
    "facebook/esm2_t33_650M_UR50D": ModelRevision(
        "facebook/esm2_t33_650M_UR50D",
        "08e4846e537177426273712802403f7ba8261b6c",
        PROVENANCE_CACHE,
    ),
    "facebook/esm2_t36_3B_UR50D": ModelRevision(
        "facebook/esm2_t36_3B_UR50D",
        "476b639933c8baad5ad09a60ac1a87f987b656fc",
        PROVENANCE_CACHE,
    ),
    "facebook/esm2_t48_15B_UR50D": ModelRevision(
        "facebook/esm2_t48_15B_UR50D",
        "5fbca39631164edc1d402a5aa369f982f72ee282",
        PROVENANCE_HUB_TODAY,
        note="ESM2ModelVersion.T48_15B. No local snapshot, so the SHA is the Hub head.",
    ),

    # --- ESM-C / ESMplusplus (Synthyra re-host) ---------------------------
    "Synthyra/ESMplusplus_small": ModelRevision(
        "Synthyra/ESMplusplus_small",
        "8f5693f6f09ed042163d671ecf379137d0869652",
        PROVENANCE_CACHE,
        note="main moved to 37b1a0f7 on 2026-10-09; the pin is the "
             "pre-move revision held in the local cache.",
    ),
    "Synthyra/ESMplusplus_large": ModelRevision(
        "Synthyra/ESMplusplus_large",
        "4e2bd99e9466f97d52deffc51e178afb771cc037",
        PROVENANCE_CACHE,
        note="main moved to 04bf383f on 2026-10-09; the pin is the "
             "pre-move revision held in the local cache.",
    ),

    # --- Profluent-E1 (Synthyra re-host) ----------------------------------
    "Synthyra/Profluent-E1-150M": ModelRevision(
        "Synthyra/Profluent-E1-150M",
        "7c5f3bbf697226a2e0900db7a100f9201774a907",
        PROVENANCE_CACHE,
        note="Last pre-FastPLMs revision; main (0a9c112f) will not import.",
    ),
    "Synthyra/Profluent-E1-300M": ModelRevision(
        "Synthyra/Profluent-E1-300M",
        "5ef52c0ad2ae2578f40622696b763523810e8e26",
        PROVENANCE_CACHE,
        note="Last pre-FastPLMs revision; main (b7c5e0e7) will not import.",
    ),
    "Synthyra/Profluent-E1-600M": ModelRevision(
        "Synthyra/Profluent-E1-600M",
        "6c8bf0ec83b0e0178677c528b101efffd0677742",
        PROVENANCE_CACHE,
        note="Last pre-FastPLMs revision; main (b7343aad) will not import.",
    ),

    # --- Rostlab encoders -------------------------------------------------
    "Rostlab/prot_bert": ModelRevision(
        "Rostlab/prot_bert",
        "7a894481acdc12202f0a415dd567f6cfdb698908",
        PROVENANCE_CACHE,
        safetensors_ref="refs/pr/7",
        safetensors_sha="ebb451a407f24e5c29515ae3393608a087567880",
    ),
    "Rostlab/prot_t5_xl_half_uniref50-enc": ModelRevision(
        "Rostlab/prot_t5_xl_half_uniref50-enc",
        "94a6abc029ae13029317b140b7424e012bf8dfbf",
        PROVENANCE_CACHE,
        safetensors_ref="refs/pr/1",
        safetensors_sha="d53b8ce63df74def1726cc2ca4582fb0f3f42a9d",
    ),
    "Rostlab/prot_t5_xl_uniref50": ModelRevision(
        "Rostlab/prot_t5_xl_uniref50",
        "973be27c52ee6474de9c945952a8008aeb2a1a73",
        PROVENANCE_HUB_TODAY,
        note="ProtT5ModelVersion.FULL. No local snapshot, so the SHA is the Hub head.",
    ),

    # --- Ankh / Ankh3 -----------------------------------------------------
    "ElnaggarLab/ankh-base": ModelRevision(
        "ElnaggarLab/ankh-base",
        "d99cb6b966530dfc2ae96bc69d9255c2a07308b0",
        PROVENANCE_CACHE,
        safetensors_ref="refs/pr/2",
        safetensors_sha="9766e6974e0d15fefa640467ff6cde9b9218074d",
    ),
    "ElnaggarLab/ankh-large": ModelRevision(
        "ElnaggarLab/ankh-large",
        "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6",
        PROVENANCE_HUB_TODAY,
        note="AnkhModelVersion.LARGE. No local snapshot, so the SHA is the Hub head.",
    ),
    "ElnaggarLab/ankh3-large": ModelRevision(
        "ElnaggarLab/ankh3-large",
        "2be091622e8a393f0ef21735070084123c874b6e",
        PROVENANCE_CACHE,
        safetensors_ref="refs/pr/5",
        safetensors_sha="0ccbf43802c44eb5edfb6ce1fcb98959382ed9cf",
    ),
    "ElnaggarLab/ankh3-xl": ModelRevision(
        "ElnaggarLab/ankh3-xl",
        "e00113df5c95ef71df7ea3f5a73d56bd00e473a4",
        PROVENANCE_HUB_TODAY,
        note="Ankh3ModelVersion.XL. No local snapshot, so the SHA is the Hub head.",
    ),

    # --- Generative models ------------------------------------------------
    "GreatCaptainNemo/ProLLaMA_Stage_1": ModelRevision(
        "GreatCaptainNemo/ProLLaMA_Stage_1",
        "a0c8f583ad2cf8f0b7d1273963a15e075e04d11a",
        PROVENANCE_CACHE,
    ),
    "nferruz/ProtGPT2": ModelRevision(
        "nferruz/ProtGPT2",
        "ff981fc96771d6f6d3b6453f94772d3cb6c7b90b",
        PROVENANCE_CACHE,
        safetensors_ref="refs/pr/58",
        safetensors_sha="d5d62b49072e0190d641a5d499225f4dbb4ec0b3",
    ),
    "hugohrban/progen2-small": ModelRevision(
        "hugohrban/progen2-small",
        "43237a0b733c6629226a079266d2985c9fdce9b7",
        PROVENANCE_HUB_TODAY,
        note="ProGen2ModelVersion.SMALL. No local snapshot, so the SHA is the Hub head.",
    ),
    "hugohrban/progen2-medium": ModelRevision(
        "hugohrban/progen2-medium",
        "6f022f76b5db11142dc8f446cfab111fe75422d6",
        PROVENANCE_HUB_TODAY,
        note="ProGen2ModelVersion.MEDIUM. No local snapshot, so the SHA is the Hub head.",
    ),
    "hugohrban/progen2-large": ModelRevision(
        "hugohrban/progen2-large",
        "ac9681ecdc991414dca8ce71fb988c257a2552e8",
        PROVENANCE_HUB_TODAY,
        note="ProGen2ModelVersion.LARGE. No local snapshot, so the SHA is the Hub head.",
    ),
    "hugohrban/progen2-xlarge": ModelRevision(
        "hugohrban/progen2-xlarge",
        "0662d4e64360ee385cb8a34f6d5fbc18089ee4d1",
        PROVENANCE_CACHE,
    ),
    "proteinglm/proteinglm-1b-clm": ModelRevision(
        "proteinglm/proteinglm-1b-clm",
        "b2f3672df9f5d911ae1d6306ed7457892efccbe0",
        PROVENANCE_HUB_TODAY,
        note="No local snapshot; repo content unchanged since 2024-11-20.",
    ),
    "proteinglm/proteinglm-3b-clm": ModelRevision(
        "proteinglm/proteinglm-3b-clm",
        "175246e91adbf5261673bc9f4e034be8fab6d042",
        PROVENANCE_HUB_TODAY,
        note="No local snapshot; repo content unchanged since 2024-11-20.",
    ),
    "proteinglm/proteinglm-7b-clm": ModelRevision(
        "proteinglm/proteinglm-7b-clm",
        "c358c5685d2816d9c15cd0a75c73d19b6dbe81de",
        PROVENANCE_CACHE,
    ),
    "EvolutionaryScale/esm3-sm-open-v1": ModelRevision(
        "EvolutionaryScale/esm3-sm-open-v1",
        "2feda652c51c57f9797fc1b01f8d6181b38fb488",
        PROVENANCE_CACHE,
        note=(
            "Recorded, not enforced: ESM3 loads through the ESM SDK "
            "(`ESM3.from_pretrained('esm3-open')`), which takes no revision "
            "argument. This SHA is the snapshot held in the local cache; main "
            "has since moved to 8a058b34 (2026-12-07)."
        ),
    ),
}


def model_revision_entry(repo_id: str) -> ModelRevision:
    """Return the `ModelRevision` pinned for `repo_id`.

    Raises `KeyError` with a directive message rather than falling back to
    `main`: an unpinned load is the defect this table exists to prevent, so a
    new loader must add its repository here before it can run at all.
    """
    try:
        return MODEL_REVISIONS[repo_id]
    except KeyError:
        raise KeyError(
            f"No pinned revision for Hugging Face repository '{repo_id}'. "
            "Add it to MODEL_REVISIONS in _constants/run_defaults.py, with the "
            "SHA taken from the local snapshot directory where one exists "
            f"('{PROVENANCE_CACHE}') or from the Hub metadata API otherwise "
            f"('{PROVENANCE_HUB_TODAY}'). Never invent one."
        ) from None


def model_revision(repo_id: str) -> str:
    """Return the pinned commit SHA for `repo_id`. See `model_revision_entry`."""
    return model_revision_entry(repo_id).sha


def format_model_revisions() -> str:
    """Render `MODEL_REVISIONS` as a fixed-width table.

    One row per repository, carrying the SHA, its provenance and any
    per-repository caveat. Used by the release documentation and as a quick way
    to eyeball the table:

        python3 -c "from _constants.run_defaults import format_model_revisions; \\
                    print(format_model_revisions())"
    """
    width = max(len(r) for r in MODEL_REVISIONS)
    lines = [
        f"{'repository'.ljust(width)}  {'revision'.ljust(40)}  provenance",
        f"{'-' * width}  {'-' * 40}  {'-' * 10}",
    ]
    for repo_id, entry in MODEL_REVISIONS.items():
        lines.append(f"{repo_id.ljust(width)}  {entry.sha}  {entry.provenance}")
        if entry.safetensors_sha:
            lines.append(
                f"{' ' * width}  cached conversion PR (not loaded): "
                f"{entry.safetensors_ref} "
                f"{entry.safetensors_sha}"
            )
        if entry.note:
            lines.append(f"{' ' * width}  {entry.note}")
    lines.append("")
    lines.append(
        f"provenance '{PROVENANCE_CACHE}': read from the local Hugging Face "
        "cache; it pins reruns, and does not establish the revision an earlier "
        "run used."
    )
    lines.append(
        f"provenance '{PROVENANCE_HUB_TODAY}': branch head read from the Hub "
        f"metadata API on {MODEL_REVISIONS_OBSERVED}; no local snapshot exists."
    )
    lines.append(
        "'cached conversion PR': a safetensors snapshot the hub's background "
        "conversion thread leaves in the local cache beside the pin. The "
        "weights loaded at the pinned SHA are `pytorch_model.bin`."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Palette — single source of truth used by every figure
# ---------------------------------------------------------------------------

# THE ARM PAIR. Blue is the full-precision / full fine-tuning arm and green is
# the 4-bit arm, whether it is called "quantized" (generation) or "QLoRA"
# (fine-tuning), in every figure. The two names denote one thing -- a 4-bit
# base -- so they take one colour.
# The green is a saturated mid-green rather than a pale yellow-green: a pale
# green has almost the same lightness as the blue, which is not separable on a
# dense scatter of semi-transparent overlapping points. The darker green
# separates the pair by lightness as well as hue, which is what carries it
# through greyscale and the common colour-vision deficiencies, where blue/green
# is the weak pair.
FULL_COLOR: str = "#4e95d9"   # cool blue
QLORA_COLOR: str = "#2f9e44"  # mid green

# Parity / grid neutrals
PARITY_LINE_COLOR: str = "#cccccc"
NEUTRAL_GRID_COLOR: str = "#d8d8d8"

# Secondary palette colours (used in 2nd-axis bars, etc.)
ACCENT_GREEN: str = QLORA_COLOR
ACCENT_PURPLE: str = "#c77dba"

#: The three contrasts of the compute decomposition. Each is a RATIO of two
#: arms, so no arm colour describes one, and borrowing blue or green would
#: collide with the arm pair above: this figure's blue line is not the full
#: arm. The combined effect takes the dark neutral, and the two halves it
#: decomposes into take a hue each.
CONTRAST_COLORS: dict[str, str] = {
    "QLoRA / Full": "#3f4a56",   # combined effect
    "LoRA / Full":  "#7e4bb5",   # adaptation alone
    "QLoRA / LoRA": "#e8963c",   # quantization alone
}

# Task-as-colour, needed only where two tasks share one axes — the
# quantization-vs-adaptation decomposition. Figures that separate datasets by
# POSITION (heatmap rows, scatter subplots, bar groups) do not use this map.
#
# These deliberately avoid the arm colours above — FULL_COLOR (blue) and
# ACCENT_GREEN (green, the QLoRA bar colour in `figure_publication`) — because
# those carry a fixed meaning throughout the paper and reusing them for a task
# would collide with it. Extend this map here, not in figure code, if another
# task ever needs a colour.
DATASET_COLORS: dict[str, str] = {
    "gfp": ACCENT_PURPLE,
    "secondary_structure": "#2a9d8f",  # teal: far from blue/orange/green in both
                                       # hue and lightness, so it survives
                                       # greyscale and the common CVD types
}

# Colours for the ordered k series of the top-k contrast panel (k = 10, 50,
# 100). Three DISTINCT hues rather than three tints of one neutral: at the
# 2.6 pt marker size that panel uses, a lightness ramp is not separable on the
# page, which would leave marker shape alone to carry the distinction. They avoid
# FULL_COLOR (blue) and ACCENT_GREEN, which name the two fine-tuning arms
# everywhere else in the paper, and they differ in lightness
# as well as hue so the ordering of k survives greyscale printing.
K_SERIES_COLORS: list[str] = ["#7e4bb5", "#2a9d8f", "#d1495b"]

# Marker colour for a statistic pooled ACROSS the categories a figure is
# otherwise split by — the summary diamond at the foot of a forest plot. Dark
# neutral by forest-plot convention, and never a category colour.
POOLED_COLOR: str = "#333333"

# Per-family line/scatter colours used in finetuning_perf scatter plots and
# anywhere a family is a single curve.
_tab10 = plt.cm.tab10.colors  # type: ignore[attr-defined]
FAMILY_COLORS: dict[str, tuple] = {
    "ESM-2":        _tab10[0],
    "ESMC":        _tab10[1],
    "ProtBert":     _tab10[2],
    "ProtT5":       _tab10[3],
    "Ankh":         _tab10[4],
    "Ankh3":        _tab10[5],
    "Profluent-E1": _tab10[6],
}

# Per-model line colours used in the KL line plots, ECDF, and the radar.
# Order is significant: the unconditional/causal models share this dict so
# colours stay stable across the radar, KL line plots, hexbin titles, etc.
#: None of these is FULL_COLOR or QLORA_COLOR. Model identity is a different
#: dimension from the arm, and these figures sit beside the arm-coloured ones in
#: the same paper, so a model must not take the blue that means "full precision"
#: or the green that means "4-bit".
MODEL_COLORS: dict[str, str] = {
    "prollama":    "#e07b54",  # orange
    "protgpt2":    "#2a9d8f",  # teal
    "progen2":     "#8c6d31",  # olive
    "proteinglm":  "#c77dba",  # pink
    "esm3":        "#5d6d7e",  # slate
}

# Pretty display names for the generative models (used in radar / KL / hexbin).
# Spelling follows the papers the models are cited by, so that a figure reads
# the same as the manuscript text beside it (e.g. "ProLLaMA", not "ProLlama").
GEN_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "prollama":    "ProLLaMA",
    "protgpt2":    "ProtGPT2",
    "esm3":        "ESM3",
    "progen2":     "ProGen2",
    "proteinglm":  "ProteinGLM",
}


# ---------------------------------------------------------------------------
# Collection-name helper
# ---------------------------------------------------------------------------

def resolve_collection_name(arg: str | None) -> str:
    """Return the collection name for a run.

    If `arg` is given, use it. Otherwise generate a fresh datetime string of
    the form `YYYY_MM_DD_HH_MM_SS`. The resolved value is what scripts should
    print at startup so the user knows where outputs went.
    """
    if arg:
        return arg
    return datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
