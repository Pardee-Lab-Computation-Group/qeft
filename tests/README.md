# Smoke tests

CPU-only smoke tests over the breakages that a multi-hour GPU run would otherwise be
the first to expose: registry consistency, path resolution, the external-tool error
contract, the documentation convention, and the two statistical helpers every figure
depends on. They do not check the scientific results.

## Constraints these tests are written to

* **No GPU.** Nothing here imports `torch`, `transformers`, `peft` or `bitsandbytes`.
* **No external tools.** No Foldseek, ColabFold, s4pred, AIUPred or Boltz.
* **No network, no datasets, no checkpoints.** Nothing reads `resources/`.
* **Seconds, not minutes.** The whole suite runs on a free CI runner.

`src/_analysis/rep_analysis.py` is the one analysis module that does import torch, so it
is out of scope here by construction.

## Running

```bash
pip install pytest numpy pandas scipy matplotlib
pytest
```

`pythonpath = ["src"]` in `pyproject.toml` puts the source tree on the path, so no
install of the package itself is required.
