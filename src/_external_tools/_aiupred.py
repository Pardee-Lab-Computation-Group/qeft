"""
Thin wrapper over AIUPred's disorder predictor.

AIUPred is an external checkout, not a pip dependency: it is located through
`AIUPRED_PATH` (see `_constants.paths`) and added to `sys.path` on first use.

Why the models are loaded lazily
--------------------------------
`aiupred_lib.init_models()` allocates two torch models on the GPU. Calling it at
module import would mean that merely importing `_generate.generate` -- which imports
this module -- pulls AIUPred onto the device and fails outright on any machine
without the checkout. Initialisation therefore happens on the first `calc_disorder`
call and is cached, so importing the module costs nothing and machines that never
compute disorder never need AIUPred at all.

Note that putting the checkout on `PYTHONPATH` globally is actively harmful: if the
directory is unreadable (a read-only or permission-mismatched mount), every `pip`
invocation in the environment fails while walking `sys.path`. Hence lookup here.

Subroutines
-----------
calc_disorder(seq)  Per-residue disorder propensity for one sequence.

Usage
-----
    from _external_tools._aiupred import calc_disorder
    scores = calc_disorder("MKTAYIAKQRQISFVKSHFSRQ")   # NDArray, one value per residue
"""

import sys
from pathlib import Path
from functools import lru_cache

from numpy.typing import NDArray

from _constants.paths import require_external_tool


@lru_cache(maxsize=1)
def _models():
    """Locate AIUPred, import it, and initialise its models once."""
    root = Path(require_external_tool("AIUPRED_PATH"))

    # AIUPred is a src-layout project: the importable package sits at
    # `<root>/src/aiupred`, not `<root>/aiupred`. Where the checkout has been
    # `pip install -e`'d the package resolves without any of this, which is why
    # putting the root alone on `sys.path` appeared to work -- the editable
    # install was doing it. In a container that only bind-mounts the checkout
    # there is no install, and the bare root yields `ModuleNotFoundError`.
    candidates = [root / "src", root]
    for candidate in candidates:
        if (candidate / "aiupred" / "aiupred_lib.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            break
    else:
        raise ModuleNotFoundError(
            f"AIUPred not found under {root}. Expected the package at "
            f"{root / 'src' / 'aiupred'} or {root / 'aiupred'}; AIUPRED_PATH "
            f"should name the checkout root."
        )

    from aiupred import aiupred_lib  # noqa: PLC0415 -- only importable once located

    embedding_model, regression_model, device = aiupred_lib.init_models()
    return aiupred_lib, embedding_model, regression_model, device


def calc_disorder(seq: str) -> NDArray:
    """Per-residue disorder propensity. Initialises AIUPred on first call."""
    aiupred_lib, embedding_model, regression_model, device = _models()
    return aiupred_lib.predict_disorder(seq, embedding_model, regression_model, device)
