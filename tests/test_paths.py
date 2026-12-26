"""
Collection-rooted path resolution and the external-tool contract
(`_constants.paths`).

Every stage writes through `stage_dir` / `fig_path`, so a wrong collection name does not
fail: it silently writes a correct-looking tree in the wrong place, and the mistake only
surfaces when a figure is rebuilt from data that is not there. These tests pin the
resolution rules, including the `.` convention for the flat archive.

`require_external_tool` is tested because its whole purpose is the quality of its error.
Only `src/generate_eval.py` needs external tools; if that message degrades, a reader
gets an opaque `FileNotFoundError` from inside a subprocess instead.

`QEFT_OUTPUT_ROOT` is tested because it is the only thing that lets a third party
use the published data archive without unpacking it inside their clone. It has to
reach `stage_dir` and `figures_dir`, not just `OUTPUT_PATH`, since nothing outside
this module builds an output path by hand. `QEFT_RESOURCES_PATH` is tested with it
because the two interact: the default output root is derived from the effective
resources path, and if that derivation slips, relocating `resources/` looks to
`output_root()` like a deliberate `OUTPUT_PATH` override. That one needs a fresh
interpreter, since both are read at import time.

The template is tested against `EXTERNAL_TOOLS` because the two have to name the
same set of tools in both directions: a declared tool with no template line makes a
copied template a silently incomplete config, and a template line for a name that is
not declared is dead configuration.

Contents
--------
* `test_stage_dir_*`          -- stage resolution, including the `.` archive.
* `test_*_rejects_*`          -- unknown stages and figure categories raise.
* `test_output_root_*`        -- the `QEFT_OUTPUT_ROOT` override reaches the helpers.
* `test_resources_path_*`     -- `QEFT_RESOURCES_PATH` moves the default output root.
* `test_require_external_*`   -- actionable failure, and the key check.
* `test_unset_external_tool_*`-- the sentinel raises instead of yielding `""`.
* `test_template_*`           -- the template covers exactly the declared tools.
* `test_resolve_collection_*` -- `None` becomes a fresh datetime name.
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from _constants import paths
from _constants.run_defaults import resolve_collection_name

#: Names the template may define besides the external tools: documented, optional
#: overrides that are commented out there by default.
_OPTIONAL_TEMPLATE_NAMES = {"OUTPUT_PATH", "RESOURCES_PATH", "resources_path",
                            "MODELS_PATH", "DATASETS_PATH"}


def _template_names() -> set[str]:
    """Return every constant the template offers, commented or live.

    The template ships its assignments commented out, so an `ast` walk of the
    live body sees nothing: `custom_paths.py` is star-imported after the
    environment is read, so a live placeholder in a copied template silently
    overrides a correctly set environment variable and points a tool at a
    directory that does not exist.

    The property tested is therefore coverage -- that the template offers a line
    for every declared tool -- not that the lines are active. Matching is on a
    leading `NAME =` at the start of a line, with an optional comment marker,
    which is exactly the shape a user uncomments.
    """
    template = Path(paths.__file__).with_name("custom_paths.template.py")
    pattern = re.compile(r"^\s*#?\s*([A-Z][A-Z0-9_]*)\s*=", re.M)
    return set(pattern.findall(template.read_text(encoding="utf-8")))


def _template_live_assignments() -> set[str]:
    """Return the names the template assigns for real, which should be none."""
    template = Path(paths.__file__).with_name("custom_paths.template.py")
    tree = ast.parse(template.read_text(encoding="utf-8"))
    return {
        target.id
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }


def test_stage_dir_is_under_the_named_collection():
    d = paths.stage_dir("benchmark", "my_collection")
    assert d.parts[-2:] == ("my_collection", "benchmark")


def test_dot_collection_resolves_to_the_flat_archive(monkeypatch):
    """`.` means the archive at the output root, not a directory literally named `.`.

    The published results live flat under `resources/output/`, so every entry point
    accepts `--collection .` to read them. If this ever resolved to `output/./…` the
    archive would still be found; the risk is the reverse, a named collection being
    flattened into the archive and overwriting it.

    The in-repo default root is pinned so that a developer's gitignored
    `custom_paths.py` cannot change what the assertions see.
    """
    monkeypatch.setattr(paths, "OUTPUT_PATH", paths._DEFAULT_OUTPUT_PATH)

    archive = paths.stage_dir("benchmark", ".")
    named = paths.stage_dir("benchmark", "something")
    assert archive != named
    assert archive.name == "benchmark"
    assert archive.parent.name == "output"


@pytest.mark.parametrize("stage", sorted(paths.VALID_STAGES))
def test_every_valid_stage_resolves(stage):
    assert paths.stage_dir(stage, "c").name == stage


def test_stage_dir_rejects_an_unknown_stage():
    with pytest.raises((ValueError, KeyError, AssertionError, SystemExit)):
        paths.stage_dir("not_a_stage", "c")


@pytest.mark.parametrize("category", sorted(paths.VALID_FIG_CATEGORIES))
def test_every_valid_figure_category_resolves(category):
    assert paths.figures_dir(category, "c").name == category


def test_figures_dir_rejects_an_unknown_category():
    with pytest.raises((ValueError, KeyError, AssertionError, SystemExit)):
        paths.figures_dir("not_a_category", "c")


def test_fig_path_prefixes_the_category():
    """Figure files are prefixed with their category, so stems stay unique on disk."""
    p = paths.fig_path("ft_perf", "heatmap.png", "c")
    assert p.name.startswith("ft_perf")
    assert p.name.endswith(".png")


def test_output_root_relocates_stage_and_figure_directories(monkeypatch, tmp_path):
    """A downloaded archive is usable in place: the override reaches the helpers.

    `OUTPUT_PATH` alone is not enough -- every caller goes through `stage_dir` and
    `figures_dir`, so the override has to be read where they resolve the root.

    `OUTPUT_PATH` is reset to the in-repo default first: an explicit value, such as
    one a developer's gitignored `custom_paths.py` sets, outranks the environment,
    and this test is about the environment override.
    """
    monkeypatch.setattr(paths, "OUTPUT_PATH", paths._DEFAULT_OUTPUT_PATH)
    monkeypatch.setenv("QEFT_OUTPUT_ROOT", str(tmp_path))

    assert paths.output_root() == tmp_path
    assert paths.stage_dir("benchmark", "c") == tmp_path / "c" / "benchmark"
    assert paths.figures_dir("ft_perf", "c") == tmp_path / "c" / "figures" / "ft_perf"


def test_output_root_defaults_into_the_repository(monkeypatch):
    """Unset, nothing moves: existing clones keep writing to `resources/output`."""
    monkeypatch.delenv("QEFT_OUTPUT_ROOT", raising=False)
    monkeypatch.setattr(paths, "OUTPUT_PATH", paths._DEFAULT_OUTPUT_PATH)

    assert paths.output_root() == Path(paths._DEFAULT_OUTPUT_PATH)
    assert paths.output_root().name == "output"


def test_an_explicit_output_path_beats_the_environment(monkeypatch, tmp_path):
    """`custom_paths.py` overrides the environment; it sets `OUTPUT_PATH` directly."""
    monkeypatch.setenv("QEFT_OUTPUT_ROOT", str(tmp_path / "from_env"))
    monkeypatch.setattr(paths, "OUTPUT_PATH", str(tmp_path / "from_custom_paths"))

    assert paths.output_root() == tmp_path / "from_custom_paths"


#: Probe run in the fresh interpreter: ignore any local `custom_paths.py`, then
#: report the resolved output root.
_OUTPUT_ROOT_PROBE = (
    "import sys; sys.modules['_constants.custom_paths'] = None\n"
    "from _constants.paths import output_root; print(output_root())\n"
)

#: Source directory to put on a subprocess' `PYTHONPATH`; tests may run from any cwd.
_SRC_DIR = str(Path(paths.__file__).resolve().parents[1])


def _output_root_in_fresh_interpreter(env_overrides: dict[str, str]) -> str:
    """Return `str(paths.output_root())` from a new interpreter with `env_overrides`.

    `resources_path` and `OUTPUT_PATH` are both computed at import time, so an
    environment override only has its real effect in a process that has not yet
    imported the module. Keys mapped to `""` are removed from the environment.

    The child blocks the gitignored `custom_paths.py` so that a developer's local
    `OUTPUT_PATH` cannot decide the result: a `None` entry in `sys.modules` makes
    the star-import at the bottom of `paths` raise `ImportError`, which that
    module already treats as "no custom paths".
    """
    env = {k: v for k, v in os.environ.items() if k not in env_overrides}
    env.update({k: v for k, v in env_overrides.items() if v})
    env["PYTHONPATH"] = _SRC_DIR
    result = subprocess.run(
        [sys.executable, "-c", _OUTPUT_ROOT_PROBE],
        capture_output=True, text=True, check=True, env=env, cwd=_SRC_DIR,
    )
    return result.stdout.strip()


def test_resources_path_override_moves_the_default_output_root(tmp_path):
    """Relocating `resources/` must relocate the output root under it.

    The default output root is derived from the effective resources path. If it
    were derived from the in-repo one instead, setting only `QEFT_RESOURCES_PATH`
    would make `OUTPUT_PATH` differ from the default for an unrelated reason, and
    every later `QEFT_OUTPUT_ROOT` export would be ignored.
    """
    root = _output_root_in_fresh_interpreter(
        {"QEFT_RESOURCES_PATH": str(tmp_path), "QEFT_OUTPUT_ROOT": ""})

    assert Path(root) == tmp_path / "output"


def test_output_root_beats_resources_path_when_both_are_set(tmp_path):
    """`QEFT_OUTPUT_ROOT` is the more specific override and wins outright."""
    root = _output_root_in_fresh_interpreter({
        "QEFT_RESOURCES_PATH": str(tmp_path / "resources"),
        "QEFT_OUTPUT_ROOT": str(tmp_path / "archive"),
    })

    assert Path(root) == tmp_path / "archive"


def test_require_external_tool_rejects_a_name_that_is_not_a_tool():
    with pytest.raises(KeyError):
        paths.require_external_tool("PATH")


def test_require_external_tool_names_the_variable_and_the_fix(monkeypatch, tmp_path):
    """The error must say which variable to set and what the tool is for."""
    missing = tmp_path / "definitely-absent"
    monkeypatch.setattr(paths, "FOLDSEEK_DB_PATH", str(missing))

    with pytest.raises(FileNotFoundError) as exc:
        paths.require_external_tool("FOLDSEEK_DB_PATH")

    message = str(exc.value)
    assert "FOLDSEEK_DB_PATH" in message
    assert "export FOLDSEEK_DB_PATH=" in message
    assert paths.EXTERNAL_TOOLS["FOLDSEEK_DB_PATH"] in message


def test_require_external_tool_returns_a_path_that_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "S4PRED_PATH", str(tmp_path))
    assert paths.require_external_tool("S4PRED_PATH") == str(tmp_path)


def test_every_external_tool_constant_exists():
    """`EXTERNAL_TOOLS` is the documented contract; each key must be a real constant."""
    for var in paths.EXTERNAL_TOOLS:
        assert hasattr(paths, var), f"{var} is documented but not defined"


def test_external_tool_values_come_from_the_environment():
    """The environment is the supported route; there are no built-in defaults.

    Unset, the constant is the fail-fast sentinel rather than a string, so the
    assertion splits on whether the variable is exported in this process.
    """
    for var in paths.EXTERNAL_TOOLS:
        value = getattr(paths, var)
        if os.environ.get(var):
            assert value == os.environ[var]
        else:
            assert isinstance(value, paths._UnsetExternalTool)
            assert not value


@pytest.mark.parametrize("var", sorted(paths.EXTERNAL_TOOLS))
def test_unset_external_tool_raises_when_used_as_a_path(var):
    """An unset tool must not quietly interpolate; `""` would build `/pdb`.

    Consumers build argv with `f"{FOLDSEEK_DB_PATH}/pdb"` and
    `conda run -p {COLABFOLD_BIN_PATH}`, so the failure has to happen at the
    first use of the value, not inside the subprocess it is handed to.
    """
    unset = paths._UnsetExternalTool(var)

    for use in (lambda: f"{unset}/pdb",
                lambda: str(unset),
                lambda: unset + "/pdb",
                lambda: "prefix" + unset,
                lambda: os.fspath(unset),
                lambda: os.path.join(unset, "pdb")):
        with pytest.raises(FileNotFoundError) as exc:
            use()
        assert f"{var} is not set" in str(exc.value)
        assert f"export {var}=" in str(exc.value)


def test_unset_external_tool_repr_does_not_raise():
    """Debuggers, logs and pytest assertion output must stay usable."""
    assert "FOLDSEEK_DB_PATH" in repr(paths._UnsetExternalTool("FOLDSEEK_DB_PATH"))


def test_require_external_tool_reports_an_unset_sentinel(monkeypatch):
    """`require_external_tool` keeps working on the sentinel, without rendering it."""
    monkeypatch.setattr(paths, "S4PRED_PATH", paths._UnsetExternalTool("S4PRED_PATH"))

    with pytest.raises(FileNotFoundError) as exc:
        paths.require_external_tool("S4PRED_PATH")

    assert "S4PRED_PATH is not set" in str(exc.value)


def test_require_external_tool_says_which_variable_is_unset(monkeypatch):
    """An unset tool must name the variable, not report an empty path."""
    monkeypatch.setattr(paths, "AIUPRED_PATH", "")

    with pytest.raises(FileNotFoundError) as exc:
        paths.require_external_tool("AIUPRED_PATH")

    message = str(exc.value)
    assert "AIUPRED_PATH is not set" in message
    assert "export AIUPRED_PATH=" in message
    assert paths.EXTERNAL_TOOLS["AIUPRED_PATH"] in message


def test_template_defines_every_declared_external_tool():
    """Copying the template must give a complete configuration.

    The template's lines and `EXTERNAL_TOOLS` must cover each other: a tool
    declared with no template line leaves a copied config incomplete, and a
    template line for a name that is not declared is dead configuration. The two
    set comparisons below catch drift in either direction.
    """
    offered = _template_names()
    declared = set(paths.EXTERNAL_TOOLS)

    assert not declared - offered, "declared in EXTERNAL_TOOLS, missing from template"
    assert not offered - declared - _OPTIONAL_TEMPLATE_NAMES, (
        "template offers a name that is not an external tool")


def test_template_ships_no_live_assignments():
    """A copied template must change nothing until the user edits it.

    `custom_paths.py` is star-imported after `paths.py` has read the
    environment, so any live assignment here takes precedence over a correctly
    exported variable. Uncommented placeholder paths would therefore override
    the environment of any user who follows the documented "copy the template"
    instruction.
    """
    assert not _template_live_assignments(), (
        "custom_paths.template.py must ship every assignment commented out")


def test_resolve_collection_name_passes_an_explicit_name_through():
    assert resolve_collection_name("final") == "final"
    assert resolve_collection_name(".") == "."


def test_resolve_collection_name_invents_a_datetime_when_given_none():
    name = resolve_collection_name(None)
    assert re.search(r"\d{4}", name), f"expected a datetime-like name, got {name!r}"
