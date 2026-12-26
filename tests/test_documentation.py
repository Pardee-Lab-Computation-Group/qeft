"""
Enforcement of this repository's documentation convention (`docs/extending.md`,
"The docstring convention"), and of the agreement between the documented commands
and the code that has to accept them.

The rule: every file carries a module docstring with a high-level summary and notes on
anything non-obvious, and every file that is a direct entry point also carries usage
examples for the common cases. The module docstrings are the only documentation of the
pipeline a reader of the deposit gets.

The second half checks more than presence. Every command in a module docstring and every
command in a fenced block of `README.md` is parsed, resolved to the script or module it
invokes, and checked flag by flag against that module's own `add_argument` calls, so an
example naming a script or a flag that no longer exists fails here rather than in the
hands of a reader who copies it.

Everything here is static: the source is read with `ast` and never imported, so the
suite keeps running on a CPU-only runner with no plotting or model stack installed
(see `tests/run_cpu_only_check.py`).

Contents
--------
* `test_entry_point_has_a_module_docstring`   -- every `src/*.py`.
* `test_entry_point_documents_how_to_run_it`  -- and a runnable example in it.
* `test_module_has_a_module_docstring`        -- every file in the subpackages.
* `test_docstring_command_*`                  -- examples name a real script and real
                                                 flags.
* `test_readme_command_*`                     -- and so do the commands in `README.md`.

Deliberately exempt, listed rather than pattern-matched so each exemption is a decision:
`_constants/custom_paths.py` is a gitignored, per-machine override that ships empty, and
`_benchmark/__init__.py` is a zero-byte package marker with nothing to describe.
"""

import ast
import pathlib
import re
import shlex
import zlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
README = ROOT / "README.md"

#: Per-machine override, gitignored, ships empty. See `custom_paths.template.py`.
#: The `_benchmark` package marker is zero bytes; there is nothing for it to say.
EXEMPT = {"_constants/custom_paths.py", "_benchmark/__init__.py"}

SUBPACKAGES = [
    "_analysis",
    "_benchmark",
    "_constants",
    "_finetune",
    "_generate",
    "_models",
    "_external_tools",
    "_protein_datasets",
    "_utils",
]

def _rel(path):
    return path.relative_to(SRC).as_posix()


def _docstring(path):
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))


ENTRY_POINTS = sorted(SRC.glob("*.py"))
MODULES = sorted(
    p for sub in SUBPACKAGES for p in (SRC / sub).glob("*.py")
    if _rel(p) not in EXEMPT
)


def test_the_entry_point_list_is_not_empty():
    """Guards against the glob silently matching nothing and vacuously passing."""
    assert len(ENTRY_POINTS) > 20
    assert len(MODULES) > 20


@pytest.mark.parametrize("path", ENTRY_POINTS, ids=_rel)
def test_entry_point_has_a_module_docstring(path):
    doc = _docstring(path)
    assert doc, f"{_rel(path)} has no module docstring"
    assert len(doc.splitlines()) >= 3, f"{_rel(path)} docstring is a single line"


@pytest.mark.parametrize("path", ENTRY_POINTS, ids=_rel)
def test_entry_point_documents_how_to_run_it(path):
    """A top-level script must show how to invoke it, not only what it does.

    Accepts any of the headings in use ("Examples", "Usage", "Sample run commands") or
    a literal invocation line, so the test pins the requirement rather than one wording.
    """
    doc = (_docstring(path) or "").lower()
    assert any(
        marker in doc
        for marker in ("example", "usage", "sample run", "python src/", "python3 src/", "-m _analysis")
    ), f"{_rel(path)} is an entry point but shows no run command"


@pytest.mark.parametrize("path", MODULES, ids=_rel)
def test_module_has_a_module_docstring(path):
    doc = _docstring(path)
    assert doc, (
        f"{_rel(path)} has no module docstring. Add one, or add the file to EXEMPT "
        f"in this test with a stated reason."
    )


# ---------------------------------------------------------------------------
# Documented commands must match the argparse they are run against
# ---------------------------------------------------------------------------

#: A line counts as a command only if it invokes a script or a `-m` module. The script
#: or module is part of the pattern so that prose mentioning "python" is not matched as
#: a command.
_INVOCATION = re.compile(
    r"\bpython3?\s+(?:-[A-Za-z]+\s+)*(?:-m\s+[\w.]+|[\w./-]+\.py)\b"
)

#: Interpreter flags consumed by `python` itself, before the script name.
_INTERPRETER_FLAGS = re.compile(r"-[A-Za-z]+")

#: A negative number is an argument value, not a short flag: `-5e-5`, `-1`.
_NEGATIVE_NUMBER = re.compile(r"-\d")


def _commands(text):
    """Pull shell invocations out of a docstring or a fenced README block.

    Backslash line continuations are joined, because every multi-line example in this
    repository is wrapped that way and a half-command would be checked against the
    wrong flags.
    """
    found, pending = [], None
    for raw in text.splitlines():
        line = raw.strip()
        if pending is not None:
            pending += " " + line.rstrip("\\").strip()
            if not line.endswith("\\"):
                found.append(pending)
                pending = None
            continue
        if not _INVOCATION.search(line):
            continue
        line = line.lstrip("$# ").strip()
        if line.endswith("\\"):
            pending = line.rstrip("\\").strip()
        else:
            found.append(line)
    if pending is not None:
        found.append(pending)
    return found


def _split_invocation(command):
    """Split a command into (kind, target, remaining tokens).

    `kind` is "module" for `python -m pkg.mod` and "script" for `python path/to.py`.
    Everything before the interpreter (an env prefix such as `CUDA_VISIBLE_DEVICES=0`,
    or a `cd src &&`) is skipped, and interpreter flags are consumed so that the `-m`
    of `python -m` is never confused with a script's own `-m` (the method flag).
    """
    tokens = shlex.split(command)
    start = next(
        (i for i, t in enumerate(tokens) if re.fullmatch(r"python3?", t)), None
    )
    if start is None:
        return None, None, []
    i = start + 1
    while i < len(tokens):
        token = tokens[i]
        if token == "-m":
            return "module", tokens[i + 1], tokens[i + 2:]
        if token.startswith("-") and _INTERPRETER_FLAGS.fullmatch(token):
            i += 1
            continue
        return "script", token, tokens[i + 1:]
    return None, None, []


def _resolve(kind, target, origin):
    """Find the file a documented command runs, or `None` if there is no such file.

    Commands are written from several working directories -- the repository root, `src`,
    or the module's own directory -- so all three are tried before giving up.
    """
    if kind == "module":
        candidates = [SRC / (target.replace(".", "/") + ".py")]
    else:
        candidates = [ROOT / target, SRC / target, origin.parent / target]
    return next((c for c in candidates if c.is_file()), None)


def _argparse_options(path):
    """Every option string passed to an `add_argument` call anywhere in a module."""
    options = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and str(arg.value).startswith("-"):
                options.add(arg.value)
    return options


def _flags(tokens):
    """The option strings a command passes, with any `--flag=value` split."""
    return [
        token.split("=")[0] for token in tokens
        if token.startswith("-") and token != "-"
        and not _NEGATIVE_NUMBER.match(token)
    ]


def _collect(source_path, text):
    """Build one check case per command found in `text`."""
    cases = []
    for command in _commands(text):
        kind, target, rest = _split_invocation(command)
        if kind is None:
            continue
        cases.append((source_path, command, kind, target, rest))
    return cases


DOCSTRING_COMMANDS = [
    case
    for path in ENTRY_POINTS + MODULES
    for case in _collect(path, _docstring(path) or "")
]

README_COMMANDS = [
    case
    for block in re.findall(r"```.*?\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    for case in _collect(README, block)
]


def _case_id(case):
    """A stable, readable id per command.

    The command text is hashed with `crc32` rather than `hash`, which is salted per
    process: ids have to survive between runs for `-k` and for a failure report to
    mean anything the next time the suite is run.
    """
    source, command, _kind, target, _rest = case
    name = source.name if source == README else _rel(source)
    return f"{name}::{target}::{zlib.crc32(command.encode()) % 10000:04d}"


def _assert_command_is_runnable(case):
    source, command, kind, target, rest = case
    resolved = _resolve(kind, target, source)
    assert resolved is not None, (
        f"{source.name} documents `{command}`, but {target!r} does not exist"
    )
    options = _argparse_options(resolved)
    unknown = sorted(set(_flags(rest)) - options)
    assert not unknown, (
        f"{source.name} documents `{command}`, but {_rel(resolved)} defines no "
        f"{unknown} ; it accepts {sorted(options)}"
    )


def test_documented_commands_were_found():
    """The parsers must actually match something, or every case below is vacuous."""
    assert len(DOCSTRING_COMMANDS) > 40
    assert len(README_COMMANDS) > 5


@pytest.mark.parametrize("case", DOCSTRING_COMMANDS, ids=_case_id)
def test_docstring_command_names_a_real_script_and_real_flags(case):
    """Each usage example in a docstring runs a file that exists, with flags it has.

    Catches the two ways an example rots: the script is renamed or removed, and a flag
    is renamed in `argparse` while the example that names it is left behind. Both are
    invisible until a reader copies the line and gets `unrecognized arguments`.
    """
    _assert_command_is_runnable(case)


@pytest.mark.parametrize("case", README_COMMANDS, ids=_case_id)
def test_readme_command_names_a_real_script_and_real_flags(case):
    """Every command in a fenced `README.md` block runs a real file with real flags.

    The same check as for docstrings, applied to every fenced block of the reproduction
    recipe a reader of the deposit copies from.
    """
    _assert_command_is_runnable(case)
