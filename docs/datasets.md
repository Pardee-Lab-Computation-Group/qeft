# Datasets and splits

The six downstream tasks, where each comes from, how it is split, and the properties a
reader needs in order to interpret the reported scores. Every count and statistic here
is derived from the dataset files themselves, not from the source publications.

Dataset classes live in `src/_protein_datasets/`; each downloads its own source archive
into `resources/datasets/` on first construction. **No dataset is redistributed, here or
in the accompanying data record.** The record carries the train/validation/test
membership tables instead, keyed by the SHA-256 of each sequence, so the published
partition is recoverable from any copy of a source dataset whatever order its rows
arrive in.

## Where the data comes from

The six tasks, plus Swiss-Prot, which is not a downstream task: it is the held-out
corpus the token-level KL analysis draws from, in `src/_generate/kl_dataset.py`.

| Task | Canonical source | Licence | Primary citation |
|---|---|---|---|
| GFP | figshare DOI 10.6084/m9.figshare.3102154 | none declared | Sarkisyan et al. 2016 |
| Stability | TAPE | BSD-3-Clause, code only | Rao et al. 2019, arXiv:1906.08230 |
| Secondary structure | TAPE | BSD-3-Clause, code only | Rao et al. 2019, arXiv:1906.08230 |
| GB1 | FLIP, `github.com/J-SNACKKB/FLIP` | AFL-3.0 | Dallago et al. 2021 |
| Solubility | DeepSol, 10.5281/zenodo.1162886 | MIT | Khurana et al. 2018 |
| PolyA | ProteinGym `DMS_sub_122`, `PABP_YEAST_Melamed_2013` | MIT | Melamed et al. 2013, *RNA* |
| Swiss-Prot | UniProt knowledgebase | CC-BY-4.0 | The UniProt Consortium |

| Task | How the loader obtains it | What the data record carries |
|---|---|---|
| GFP | anonymous Google Sheet CSV export | the split membership table |
| Stability | `stability.tar.gz` over HTTPS, live | nothing; fetched from source |
| Secondary structure | `secondary_structure.tar.gz` over HTTPS, live | nothing; fetched from source |
| GB1 | zip under `refs/heads/main`, a moving ref | the split membership table |
| Solubility | PEER S3 bucket, returns `NoSuchBucket` | the split membership table |
| PolyA | anonymous Google Sheet CSV export | the split membership table |
| Swiss-Prot | `current_release` FASTA, a rolling path | nothing; the per-token KL records |

Six points behind those tables:

* **The TAPE licence covers TAPE's code, not the labels.** Stability labels derive
  from Rocklin et al. 2017 and secondary-structure labels from NetSurfP-2.0, CB513,
  CASP12 and the PDB; each carries its own terms, which are not BSD-3-Clause.
* **GFP and PolyA are fetched from "publish to web" Google Sheet exports** on an
  anonymous account; the canonical sources are the figshare record
  (DOI 10.6084/m9.figshare.3102154) and ProteinGym `DMS_sub_122` respectively.
  Repointing a loader at its canonical source is safe: the deposited split tables
  identify the partition by sequence digest, not by row position.
* **The GB1 URL tracks a branch head.** `refs/heads/main` moves, so the fetch is
  reproducible only once it is pinned to a commit SHA.
* **Solubility cannot be fetched from the URL the loader holds.** The
  `miladeepgraphlearningproteindata` bucket (the PEER redistribution) returns
  `NoSuchBucket`. The canonical source is the DeepSol release, archived under
  MIT at <https://doi.org/10.5281/zenodo.1162886>; repoint the loader there. The
  deposited split table identifies the published partition by sequence digest, so it
  applies to any copy.
* **The Swiss-Prot URL does not identify a release.** `current_release` rolls forward,
  so a re-run samples a different held-out set. The per-token KL records in the data
  record are the published measurement; the sampled bins are not deposited, because
  the corpus is UniProt's to distribute.
* **The split membership tables are our own derived artefact**, not a redistribution
  of anyone's data. Each row is `sha256(sequence), split, index, length`, so the
  partition is recoverable from any copy of a source dataset, in any row order.

## How splits are constructed

All six tasks use the same procedure, in
`src/_finetune/processing.py::prepare_dataset_for_training`: a uniformly random
80 / 10 / 10 train / validation / test hold-out.

**The effective split seed is 11235 for every model, task and training seed.** It is
passed by `finetune_model` as `dataset_seed`; `processing.py`'s own default of `42` is
never used on the published path. The three *training* seeds (4, 20, 11235) govern
weight initialisation, data order and dropout, never the split, so every model sees an
identical partition, which is what the paired QLoRA-versus-full comparison requires.

The split seed is a caller-supplied parameter, with two consequences:

* A caller that does not pass `dataset_seed` partitions at seed 42 instead, which is a
  different partition from the fine-tuning one and overlaps the fine-tuning training
  data. Anything that evaluates against the fine-tuned checkpoints must pass 11235;
  the representation analysis does, and its reported values are computed on that
  split.
* `src/_benchmark/runner.py` passes the *training* seed as the split seed, so each
  benchmark cell measures a different subset. That does not affect throughput or
  memory, which is all those cells report, but the cells are not measured on the same
  data.

### Two properties that limit how the numbers should be read

**The split is not homology-aware.** No sequence-identity clustering, MMseqs2
partitioning or site-wise hold-out was applied. For the three mutational libraries
(GFP, GB1, PolyA) every variant derives from one parent, so near-identical sequences
appear in both train and test by construction — a four-point GB1 mutant in the test set
has training neighbours at Hamming distance 1–2. **These tasks measure interpolation
within a mutational library, not generalisation to distant variants.** This is the
standard setting for these benchmarks, and it caps how the absolute correlations should
be read.

**Published benchmark splits were not used.** For stability and secondary structure the
code loads only the TAPE *train* split and re-partitions it; the canonical CASP12,
CB513, TS115 and TAPE-test sets are never evaluated. GB1 re-partitions the full FLIP
four-mutation CSV rather than using a FLIP split. Solubility concatenates the DeepSol
train, valid and test LMDBs and re-partitions the union. **Absolute numbers here are
therefore not comparable to published leaderboards.** The study is a paired within-cell
comparison of quantized against full-precision fine-tuning, and that comparison is
unaffected.

## Sizes and composition

Split sizes are the counts produced by actually running `prepare_dataset_for_training`
at seed 11235, not nominal 80/10/10 arithmetic.

| Task | Source | N | Train | Val | Test | Length (min/med/max) | > 512 aa |
|---|---|---|---|---|---|---|---|
| GFP | Sarkisyan 2016 | 54,024 | 43,219 | 5,402 | 5,403 | 238 / 238 / 238 | 0 |
| Stability | TAPE, **train split only** | 53,614 | 42,891 | 5,361 | 5,362 | 43 / 43 / 50 | 0 |
| Secondary structure | TAPE, **train split only** | 8,678 | 6,942 | 868 | 868 | 20 / 219 / 1,632 | 563 |
| GB1 | FLIP four-mutation set | 149,361 | 119,488 | 14,936 | 14,937 | 265 / 265 / 265 | 0 |
| Solubility | DeepSol train+valid+test | 71,419 | 57,135 | 7,142 | 7,142 | 19 / 275 / 1,200 | 5,740 |
| PolyA | ProteinGym DMS_sub_122 | 37,708 | 30,166 | 3,771 | 3,771 | 577 / 577 / 577 | 37,708 |

### Labels

| Task | min | max | mean | sd | Note |
|---|---|---|---|---|---|
| GFP | 1.283 | 4.123 | 2.627 | 1.060 | log brightness, strongly bimodal |
| Stability | −1.970 | 3.400 | 0.179 | 0.566 | |
| GB1 | 0.000 | 8.762 | 0.081 | 0.395 | **heavily zero-inflated** |
| Solubility | 0.000 | 1.000 | 0.420 | 0.494 | **binary** — see below |
| PolyA | 0.002 | 2.869 | 0.524 | 0.392 | |

Secondary structure is the one classification task: three per-residue classes in
proportions 0.360 / 0.214 / 0.426, so the **majority-class floor is 42.6%** and the
reported accuracy should be read against that floor. It is plain per-residue accuracy,
not balanced accuracy.

### Mutational composition

All three mutational sets are single-parent libraries: same length throughout, no
indels.

* **GFP** — 238 aa, 54,024 unique variants, no exact wild-type entry. 1,114 single
  mutants and 52,910 multiple mutants, up to 15 substitutions. By mutation count:
  1,114 / 13,010 / 12,683 / 9,759 / 7,215 / 4,643 / 2,783 / 1,526 / 714 / 352 for 1–10.
* **GB1** — 265 aa construct, 149,361 variants: 1 wild-type, 76 single, 2,163 double,
  26,840 triple and **120,281 quadruple**. The quadruple mutants dominate, and with a
  label mean of 0.08 against a maximum of 8.76 the target is near zero for most of the
  library.
* **PolyA** — 577 aa, 37,708 variants: 1,187 single and 36,521 double mutants.
  Substitutions occur only at residues 126–200, so 75 positions vary.

## Two task-definition caveats

**Solubility is scored as Spearman on a binary target.** The labels are 0/1 but the task
is configured as regression with a single output unit. Spearman on a binary target is a
valid rank statistic — it is a linear rescaling of AUROC via the Mann–Whitney U — but it
is not comparable to the continuous-target tasks and it mechanically compresses the
achievable range.

**PolyA sequences are truncated.** Every sequence is 577 aa and every one is cut to 512
tokens by `ProtModel.encode(max_length=512, truncation_side="right")`. All mutated
positions (126–200) survive and all 37,708 sequences remain distinct after truncation;
65 C-terminal residues of context are dropped from every sequence. Secondary structure
(563 sequences) and solubility (5,740 sequences) are affected by the same 512-token
cap.
