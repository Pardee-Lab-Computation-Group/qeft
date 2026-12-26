# Changelog

Each released version is archived on Zenodo under its own version DOI. Versions
follow [semantic versioning](https://semver.org/); dates are ISO 8601.

## [1.0.0] - 2026-12-25

As submitted. The state of the code and of the data record that produced every
number, table and figure in "Analysis of Quantized and Efficiently Adapted Protein
Language Models".

- Fine-tuning, representation-similarity, unconditional-generation and
  training-compute pipelines, with their entry points under `src/`.
- `artefact_index.{csv,md}` in the deposited data record: every manuscript-cited
  artefact with its SHA-256, the script that wrote it and the command that
  regenerates it.
- Pinned environment (`env.yaml`, `requirements.lock.txt`) and the CUDA 12.8 container
  in `docker/`.
- Release metadata: `CITATION.cff`, `.zenodo.json`, `LICENSE` (MIT, code),
  `LICENSE-data` (CC BY 4.0, data record), `THIRD_PARTY_NOTICES.md`.

[1.0.0]: https://github.com/Pardee-Lab-Computation-Group/qeft/releases/tag/v1.0.0
