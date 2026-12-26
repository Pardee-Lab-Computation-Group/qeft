# Third-party notices

The MIT license in `LICENSE` covers **only the code in this repository**. It does not
relicense anything this code downloads, wraps or evaluates. Everything below
is fetched at run time from its own distributor under its own terms; none of it is
redistributed here.

## Model weights

No model weights are stored in this repository. Each model is downloaded from the
Hugging Face Hub at a pinned revision resolved from `MODEL_REVISIONS` in
`src/_constants/run_defaults.py`; the loaders live in `src/_models/`.

Ankh/Ankh3 and ProteinGLM are non-commercial, Rostlab's ProtT5 and ProtBERT declare no
licence, and Profluent-E1 is behind a clickthrough agreement. None of those weights, nor
any derivative of them, may be redistributed, which is why the data deposit carries no
checkpoints. Read the model card before any use beyond reproducing this study.

| Family | Hub repositories | Loader | Licence | Notes |
|---|---|---|---|---|
| ESM-2 | `facebook/esm2_*` | `esm2.py` | per model card | |
| ESM-C | `Synthyra/ESMplusplus_small`, `_large` | `esmc.py` | per model card | **Community re-host.** Loaded from Synthyra, not from EvolutionaryScale, who published the model. Loads remote code |
| ESM3 | `EvolutionaryScale/esm3-sm-open-v1` | `esm3.py` | per model card | The Hub repository may be access-gated: accept EvolutionaryScale's terms on the Hub, and be authenticated to it, before the first download, which otherwise fails with a 401. Loads through the ESM SDK, which takes no `revision` argument, so the recorded SHA is provenance rather than an enforced pin |
| ProtT5, ProtBERT | `Rostlab/prot_t5_*`, `Rostlab/prot_bert` | `prott5.py`, `protbert.py` | **none declared upstream** | No licence on the model cards, so no redistribution right is granted |
| Ankh, Ankh3 | `ElnaggarLab/ankh-*`, `ankh3-*` | `ankh.py`, `ankh3.py` | **CC BY-NC-SA 4.0** | Non-commercial, share-alike |
| Profluent-E1 | `Synthyra/Profluent-E1-150M`, `-300M`, `-600M` | `profluent.py` | **clickthrough agreement** | Accept Profluent's terms before download. Also a **community re-host**: loaded from Synthyra, not from Profluent. Pinned to the last pre-FastPLMs revision, because `main` will not import |
| ProtGPT2 | `nferruz/ProtGPT2` | `protgpt2.py` | per model card | |
| ProGen2 | `hugohrban/progen2-*` | `progen2.py` | per model card | **Community re-host.** Loaded from `hugohrban`, not from Salesforce, who published ProGen2. Loads remote code |
| ProLLaMA | `GreatCaptainNemo/ProLLaMA_Stage_1` | `prollama.py` | inherits Llama terms | Meta's Llama community licence applies downstream |
| ProteinGLM | `proteinglm/proteinglm-*-clm` | `proteinglm.py` | **CC BY-NC 4.0** | Non-commercial. Loads remote code |

Four of these load **remote code** from the Hub (ESM-C, Profluent-E1, ProGen2,
ProteinGLM): `trust_remote_code=True` executes the repository author's Python in your
process. Each is pinned to a specific commit SHA rather than to a branch.

## Datasets

Downloaded at run time by `src/_protein_datasets/`, each under the licence of its
original publication. `docs/datasets.md` documents provenance, sizes, licences and
splits for all six tasks.

Nothing is redistributed, including the solubility task, whose PEER S3 mirror no longer
resolves. Its canonical source is the DeepSol release (MIT), archived at
https://doi.org/10.5281/zenodo.1162886. The data record carries the
train/validation/test membership tables instead; each row is keyed by the SHA-256 of the
sequence, so the published partition is recoverable from any copy of a source dataset
whatever order its rows arrive in. See `docs/datasets.md`.

## External tools

Each is under its own licence and none is vendored here.

**Boltz-2 is installed by `env.yaml`**, pinned as `boltz[cuda]==2.2.1`. It needs
no path variable.

The other four are not installed by `env.yaml` and are resolved through the environment
variables documented in `README.md`: LocalColabFold, Foldseek (and its PDB database),
s4pred, AIUPred.

**AIUPred is free for academic use but requires a request to its authors and is not
redistributable.**
