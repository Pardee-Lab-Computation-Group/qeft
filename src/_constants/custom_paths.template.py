"""
Local path overrides -- template.

Copy to `custom_paths.py` (same directory) and edit. That file is gitignored and is
star-imported at the bottom of `paths.py`, so anything defined here overrides both
the environment variables and the built-in defaults.

Prefer environment variables (see the `paths.py` docstring) when you can; this file
exists for machines where exporting them is inconvenient.

Two groups of override
----------------------
* **External tools** -- one constant per entry of `paths.EXTERNAL_TOOLS`. The
  placeholder values below are not real paths; edit them to the checkouts on this
  machine, or delete the lines for tools you have not installed. Deleting is the
  safer of the two: `paths.py` ships no defaults, so a deleted line leaves the
  fail-fast sentinel in place, whereas an unedited placeholder is only caught
  where the path is checked for existence (`require_external_tool`).

  Only `src/generate_eval.py` needs any of these. Everything else in this
  repository runs with no external tools at all.

* **Output root** -- commented out, because the in-repo default is correct unless
  the result tree lives elsewhere, for instance an unpacked copy of the published
  data archive. Uncomment and edit to relocate it.
"""

# External tools. Example of a shared, machine-wide installation layout:
#     FOLDSEEK_DB_PATH   = "/path/to/external-tools/foldseek/db"
#     FOLDSEEK_BIN_PATH  = "/path/to/external-tools/foldseek/bin/foldseek"
#     COLABFOLD_BIN_PATH = "/path/to/external-tools/localcolabfold/colabfold-conda"
#     COLABFOLD_DB_PATH  = "/path/to/external-tools/mmseqs2_18/db_gpu"
#     S4PRED_PATH        = "/path/to/external-tools/s4pred"
#     AIUPRED_PATH       = "/path/to/external-tools/aiupred"
# Uncomment and edit the ones you need. These are LIVE assignments: this file is
# star-imported AFTER the environment is read, so anything set here overrides
# `FOLDSEEK_DB_PATH` and friends from the environment. Leaving a placeholder
# uncommented silently points the tools at a directory that does not exist.
# FOLDSEEK_DB_PATH = "/some/other/dir/foldseek/db"
# FOLDSEEK_BIN_PATH = "/some/other/dir/foldseek/bin/foldseek"
# COLABFOLD_BIN_PATH = "/some/other/dir/localcolabfold/colabfold-conda"
# COLABFOLD_DB_PATH = "/some/other/dir/mmseqs2/db"
# S4PRED_PATH = "/some/other/dir/s4pred"
# AIUPRED_PATH = "/some/other/dir/aiupred"

# Output root (equivalently: `export QEFT_OUTPUT_ROOT=...`). Every collection,
# stage directory and figure directory is resolved below this.
# OUTPUT_PATH = "/data/qeft-archive"

# Whole `resources/` tree (equivalently: `export QEFT_RESOURCES_PATH=...`).
# Note that `OUTPUT_PATH` and the other `*_PATH` constants are derived from
# `resources_path` inside `paths.py` before this file is imported, so setting
# `resources_path` here moves nothing; set the constants you actually need.
# MODELS_PATH = "/data/qeft-resources/models"
# DATASETS_PATH = "/data/qeft-resources/datasets"
