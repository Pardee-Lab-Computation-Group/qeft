"""
Run the smoke suite with the GPU stack hard-blocked, and fail if anything reaches for it.

The smoke suite has to run with no GPU and no model stack installed, and torch being
importable locally hides a new dependency on it. This script installs a `sys.meta_path`
hook that refuses the heavy packages, then runs pytest under it, so a test that grows a
transitive dependency on one of them fails here with a message naming the module, at the
point the dependency appears.

Usage
-----
    python tests/run_cpu_only_check.py          # from the repository root
    python tests/run_cpu_only_check.py -k paths # extra args go to pytest

Exit code is pytest's, so it drops straight into CI (`.github/workflows/smoke.yml`).
"""

import sys

#: Blocked outright. Everything here needs the CUDA stack, a model download, or both.
HEAVY = {
    "torch", "transformers", "peft", "bitsandbytes",
    "deepspeed", "esm", "boltz", "lmdb", "wandb",
}


class _BlockHeavyImports:
    """A `sys.meta_path` finder that refuses the heavy packages and nothing else."""

    def find_spec(self, name, path=None, target=None):   # modern API
        if name.split(".")[0] in HEAVY:
            raise ImportError(
                f"BLOCKED: {name!r} must not be imported by the smoke suite. "
                f"tests/ is required to run on a CPU-only runner with no model stack; "
                f"see tests/README.md."
            )
        return None


def main(argv):
    sys.meta_path.insert(0, _BlockHeavyImports())
    import pytest
    return pytest.main(["-q", "tests/", *argv])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
