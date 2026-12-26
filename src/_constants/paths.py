"""
Path constants and collection-rooted output helpers.

Three kinds of path live here
-----------------------------
1. **Repository-internal paths** (`MODELS_PATH`, `DATASETS_PATH`, ...)
   are derived from this file's location and always resolve. Nothing to configure.
   `QEFT_RESOURCES_PATH` relocates the whole `resources/` tree if the repository
   checkout and the working data live on different filesystems.

2. **The output root** (`OUTPUT_PATH`) is where every result tree is read from and
   written to. It defaults to `<resources>/output`, and `QEFT_OUTPUT_ROOT`
   points it anywhere else -- in particular at an unpacked copy of the published
   data archive, which therefore does not have to be placed inside the checkout.
   The published results sit flat at the top of that archive, which is what
   `--collection .` selects:

       export QEFT_OUTPUT_ROOT=/data/qeft-archive
       python3 src/make_all_figures.py --collection . --dry-run
       cd src && python3 -m _analysis.figure_publication --collection .

   Everything written during such a run lands under `$QEFT_OUTPUT_ROOT`, so the
   checkout's own `resources/output` is left untouched.

3. **External-tool paths** (`FOLDSEEK_DB_PATH`, `COLABFOLD_BIN_PATH`,
   `COLABFOLD_DB_PATH`, `S4PRED_PATH`, `AIUPRED_PATH`) point at large,
   separately-licensed tools that are NOT redistributed with this repository.
   They have no default, because no path is right anywhere but the machine the
   tool was installed on. Unset, each constant is an `_UnsetExternalTool`
   sentinel: falsy, importable, and raising `FileNotFoundError` with a message
   naming the variable as soon as it is used as a path -- whether the caller
   goes through `require_external_tool` or interpolates the constant straight
   into a command line. See the README for installation instructions.

   Only `src/generate_eval.py` (unconditional-generation evaluation) needs these.
   Fine-tuning, representation analysis, KL divergence and the compute benchmarks
   need nothing beyond this repository and the conda environment.

   Set them with environment variables:

       export FOLDSEEK_DB_PATH=/path/to/foldseek/db
       export COLABFOLD_BIN_PATH=/path/to/localcolabfold/colabfold-conda
       export COLABFOLD_DB_PATH=/path/to/mmseqs2/db
       export S4PRED_PATH=/path/to/s4pred
       export AIUPRED_PATH=/path/to/aiupred

   ...or by creating `src/_constants/custom_paths.py` (gitignored; see
   `custom_paths.template.py`), which is star-imported at the bottom of this module
   and therefore wins over both the environment and the defaults.

All experiment outputs (models, data, figures) live under a single
collection-rooted tree, below the output root:

    <output root>/<collection_name>/
      finetuning/...
      kl_divergence/...
      unconditional/...
      rep_analysis/...
      benchmark/...
      figures/
        ft_perf/<files prefixed with ft_perf_*>
        ft_rep/<files prefixed with ft_rep_*>
        ft_compute/<files prefixed with ft_compute_*>
        uncon_kl_div/<files prefixed with uncon_kl_div_*>
        uncon_characteristics/<files prefixed with uncon_characteristics_*>
        uncon_compute/<files prefixed with uncon_compute_*>

The helper functions `collection_root`, `stage_dir`, and `figures_dir` are
the single way to construct paths inside the collection. They accept an
optional collection name; if omitted, callers are expected to pre-resolve it
via `_constants.run_defaults.resolve_collection_name(...)`. They resolve the
output root through `output_root()` on every call, so `QEFT_OUTPUT_ROOT` takes
effect even when it is set after this module is imported.

Contents
--------
* module constants       -- `resources_path` and the `*_PATH` family.
* `output_root`          -- the output root, resolved at call time.
* `_UnsetExternalTool`   -- sentinel for an unconfigured external tool.
* `require_external_tool`-- external-tool lookup with an actionable error.
* `collection_root` / `stage_dir` / `figures_dir` / `fig_path`
                         -- the only supported way to build an output path.
"""

import os
from pathlib import Path


#: In-repo location of `resources/`, used when `QEFT_RESOURCES_PATH` is unset.
_DEFAULT_RESOURCES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../resources"))

resources_path = os.environ.get("QEFT_RESOURCES_PATH") or _DEFAULT_RESOURCES_PATH

#: The output root as it would be without an output-specific override; `output_root()`
#: compares against this to tell "nobody has touched `OUTPUT_PATH`" from "something
#: has". It is derived from the effective `resources_path`, so relocating `resources/`
#: with `QEFT_RESOURCES_PATH` moves the default output root with it instead of looking
#: like a deliberate `OUTPUT_PATH` override.
_DEFAULT_OUTPUT_PATH = resources_path + "/output"

MODELS_PATH = resources_path + "/models"
DATASETS_PATH = resources_path + "/datasets"

OUTPUT_PATH = os.environ.get("QEFT_OUTPUT_ROOT") or _DEFAULT_OUTPUT_PATH

FOLDSEEK_PATH = resources_path + "/foldseek"

WANDB_PATH = resources_path


def output_root() -> Path:
    """Return the directory that holds every collection, resolved at call time.

    Precedence is the same as for every other constant here: `custom_paths.py`
    beats the environment, which beats the default under `resources_path`.
    `OUTPUT_PATH` differing from `_DEFAULT_OUTPUT_PATH` means it was set
    deliberately -- by `custom_paths.py`, by `QEFT_OUTPUT_ROOT` at import time,
    or by a test -- and is then authoritative and returned as-is. Only when it
    still holds the default is `QEFT_OUTPUT_ROOT` re-read, which is what lets a
    value exported (or monkeypatched) after import take effect.
    """
    if OUTPUT_PATH != _DEFAULT_OUTPUT_PATH:
        return Path(OUTPUT_PATH)
    return Path(os.environ.get("QEFT_OUTPUT_ROOT") or OUTPUT_PATH)


# ---------------------------------------------------------------------------
# External tools (not redistributed; see module docstring)
# ---------------------------------------------------------------------------

#: Environment variable -> human-readable description, used for error messages.
EXTERNAL_TOOLS: dict[str, str] = {
    "FOLDSEEK_DB_PATH": "foldseek PDB database (`foldseek databases PDB pdb tmp`)",
    "FOLDSEEK_BIN_PATH": "foldseek executable (omit if `foldseek` is already on PATH)",
    "COLABFOLD_BIN_PATH": "LocalColabFold conda prefix (provides `colabfold_search`)",
    "COLABFOLD_DB_PATH": "ColabFold/MMseqs2 sequence databases (UniRef30 + ColabFoldDB)",
    "S4PRED_PATH": "S4Pred checkout containing `run_model.py`",
    "AIUPRED_PATH": "AIUPred checkout providing the `aiupred` package",
}

def _external_tool_error(var_name: str, problem: str) -> FileNotFoundError:
    """Build the one actionable error used for every unusable external tool.

    `problem` is the first line (unset, or set but absent); the rest names the
    tool, both ways of configuring it, and the fact that only one entry point
    needs any of this.
    """
    return FileNotFoundError(
        f"{problem}\n"
        f"  Needed for: {EXTERNAL_TOOLS[var_name]}\n"
        f"  Set it with:  export {var_name}=/path/to/tool\n"
        f"  or define it in src/_constants/custom_paths.py "
        f"(see custom_paths.template.py).\n"
        f"  Only src/generate_eval.py requires external tools; fine-tuning, "
        f"representation analysis, KL divergence and the compute benchmarks "
        f"do not."
    )


class _UnsetExternalTool:
    """The value of an external-tool constant whose variable is not set.

    An empty string would be worse than no value at all: consumers interpolate
    these constants straight into argv, so `f"{FOLDSEEK_DB_PATH}/pdb"` would
    become the absolute path `/pdb` and the run would fail unrecognisably deep
    inside a subprocess. This sentinel keeps the constant importable and falsy,
    so `require_external_tool` and `if not TOOL_PATH` work as before, but raises
    the same actionable `FileNotFoundError` the instant anything tries to use it
    as a path: string interpolation (`__str__`/`__format__`), concatenation, the
    os.PathLike protocol (`os.path`, `open`, `pathlib`, `subprocess`), and `/`
    joining. `repr` deliberately does not raise, so debuggers, logs and pytest
    assertion output can still show what the object is.
    """

    __slots__ = ("var_name",)

    def __init__(self, var_name: str) -> None:
        self.var_name = var_name

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"<{self.var_name} unset: no external tool configured>"

    def _unusable(self, *_args, **_kwargs):
        raise _external_tool_error(self.var_name, f"{self.var_name} is not set.")

    __str__ = _unusable
    __format__ = _unusable
    __fspath__ = _unusable
    __add__ = _unusable
    __radd__ = _unusable
    __truediv__ = _unusable
    __rtruediv__ = _unusable


def _external_tool(var_name: str) -> str | _UnsetExternalTool:
    """Return the configured path for `var_name`, or the fail-fast sentinel."""
    return os.environ.get(var_name) or _UnsetExternalTool(var_name)


FOLDSEEK_DB_PATH = _external_tool("FOLDSEEK_DB_PATH")
FOLDSEEK_BIN_PATH = _external_tool("FOLDSEEK_BIN_PATH")
COLABFOLD_BIN_PATH = _external_tool("COLABFOLD_BIN_PATH")
COLABFOLD_DB_PATH = _external_tool("COLABFOLD_DB_PATH")
S4PRED_PATH = _external_tool("S4PRED_PATH")
AIUPRED_PATH = _external_tool("AIUPRED_PATH")


def require_external_tool(var_name: str) -> str:
    """Return the configured path for an external tool, or raise a clear error.

    Preferred over reading the constant directly, because it also checks that the
    path exists; an unset constant fails with the same message either way.

    >>> db = require_external_tool("FOLDSEEK_DB_PATH")   # doctest: +SKIP
    """
    if var_name not in EXTERNAL_TOOLS:
        raise KeyError(
            f"{var_name!r} is not an external tool; expected one of "
            f"{sorted(EXTERNAL_TOOLS)}"
        )
    value = globals()[var_name]
    if not value:
        raise _external_tool_error(var_name, f"{var_name} is not set.")
    if not os.path.exists(value):
        raise _external_tool_error(
            var_name, f"{var_name} points at {value!r}, which does not exist.")
    return value


# ---------------------------------------------------------------------------
# Collection-rooted helpers
# ---------------------------------------------------------------------------

VALID_STAGES = {"finetuning", "kl_divergence", "unconditional", "rep_analysis", "benchmark"}
VALID_FIG_CATEGORIES = {"ft_perf", "ft_rep", "ft_compute", "uncon_kl_div", "uncon_characteristics", "uncon_compute"}


def _ensure_collection(collection_name: str | None) -> str:
    if collection_name:
        return collection_name
    # Lazy import to avoid circulars at module-load time.
    from _constants.run_defaults import resolve_collection_name
    return resolve_collection_name(None)


def collection_root(collection_name: str | None = None) -> Path:
    """Return `<output root>/<collection_name>` as a Path."""
    return output_root() / _ensure_collection(collection_name)


def stage_dir(stage: str, collection_name: str | None = None) -> Path:
    """Return `<output root>/<collection_name>/<stage>` as a Path.

    `stage` must be one of `VALID_STAGES`. Directory is NOT auto-created here;
    callers create it when they're about to write.
    """
    if stage not in VALID_STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(VALID_STAGES)}")
    return collection_root(collection_name) / stage


def figures_dir(category: str, collection_name: str | None = None) -> Path:
    """Return `<output root>/<collection_name>/figures/<category>` as a Path.

    `category` must be one of `VALID_FIG_CATEGORIES`.
    """
    if category not in VALID_FIG_CATEGORIES:
        raise ValueError(
            f"Unknown figure category {category!r}; expected one of {sorted(VALID_FIG_CATEGORIES)}"
        )
    return collection_root(collection_name) / "figures" / category


def fig_path(category: str, filename: str, collection_name: str | None = None) -> Path:
    """Return the absolute path for a figure, prefixing `<category>_` if missing.

    Callers may pass the bare descriptor (e.g. `heatmap.png`); this helper
    automatically prepends `<category>_` when the filename does not already
    start with it. This is the single enforcement point for the per-folder
    filename-prefix convention.
    """
    base = figures_dir(category, collection_name)
    expected_prefix = f"{category}_"
    if not filename.startswith(expected_prefix):
        filename = expected_prefix + filename
    return base / filename


try:
    from .custom_paths import *  # noqa: F401,F403
except ImportError:
    pass
