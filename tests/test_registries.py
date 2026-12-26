"""
Internal consistency of the model, dataset and colour registries in
`_constants.run_defaults`.

The registries are parallel dicts keyed by model or dataset name. Adding a model means
touching each of them, and omitting one does not raise at import: it raises later,
inside a sweep, as a `KeyError`. These tests check that the dicts cover `ALL_MODELS`
and the canonical dataset list with no strays.

Contents
--------
* `test_every_model_has_*`   -- the per-model dicts cover `ALL_MODELS` with no strays.
* `test_causal_models_*`     -- the derived model lists stay consistent with it.
* `test_dataset_map_*`       -- display names cover the canonical dataset list.
* `test_*_hex`               -- colours parse, so a figure cannot fail at save time.
* `test_seeds_*`             -- the seed convention the whole study is keyed to.
* `test_figure_registry_*`   -- every figure target declares the return contract.

`FIGURE_REGISTRY` is checked by parsing `_analysis/figure_publication.py` with `ast`
rather than importing it: the smoke suite runs on a CPU-only runner with no plotting
or model stack (see `tests/run_cpu_only_check.py`), and the contract being checked is
a static property of the source anyway.
"""

import ast
import pathlib
import re

import pytest

from _constants import run_defaults as rd

SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
FIGURE_PUBLICATION = SRC / "_analysis" / "figure_publication.py"

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

PER_MODEL_DICTS = [
    "MODEL_MAP",
    "MODEL_SIZE_MAP",
    "MODEL_BATCH_SIZES",
    "MODEL_LEARNING_RATES",
    "FAMILY_MAP",
]


@pytest.mark.parametrize("dict_name", PER_MODEL_DICTS)
def test_every_model_has_an_entry(dict_name):
    """Each per-model dict covers every model in `ALL_MODELS`."""
    mapping = getattr(rd, dict_name)
    missing = [m for m in rd.ALL_MODELS if m not in mapping]
    assert not missing, f"{dict_name} is missing: {missing}"


@pytest.mark.parametrize("dict_name", PER_MODEL_DICTS)
def test_no_stray_models(dict_name):
    """No per-model dict carries a key that is not a known model.

    A stray key is usually a rename that was applied in one place and not the others;
    it is silent, because nothing ever looks the stale name up.
    """
    mapping = getattr(rd, dict_name)
    strays = [m for m in mapping if m not in rd.ALL_MODELS]
    assert not strays, f"{dict_name} has unknown models: {strays}"


def test_the_two_model_universes_stay_disjoint():
    """`ALL_MODELS` and `GENERATIVE_MODELS` are separate registries, not nested.

    `ALL_MODELS` holds the encoders that are fine-tuned on the six downstream tasks;
    `GENERATIVE_MODELS` holds the decoders used for unconditional generation. Nothing
    enforces the split at import, and code that assumed one contained the other would
    fail only for the models in the gap. Pinned here so the distinction is explicit.
    """
    overlap = set(rd.ALL_MODELS) & set(rd.GENERATIVE_MODELS)
    assert not overlap, f"a model is in both registries: {sorted(overlap)}"


def test_causal_models_are_generative():
    """Every causal model generates; the reverse need not hold (ESM3 is masked)."""
    extra = [m for m in rd.CAUSAL_MODELS if m not in rd.GENERATIVE_MODELS]
    assert not extra, f"CAUSAL_MODELS not in GENERATIVE_MODELS: {extra}"


def test_no_duplicate_models():
    """One registry of fine-tuned models, each named once."""
    assert len(rd.ALL_MODELS) == len(set(rd.ALL_MODELS))


def test_dataset_map_covers_dataset_names():
    missing = [d for d in rd.DATASET_NAMES if d not in rd.DATASET_MAP]
    assert not missing, f"DATASET_MAP is missing display names for: {missing}"


def test_accuracy_datasets_are_known():
    """`ACCURACY_DATASETS` selects the metric, so a typo silently picks Spearman."""
    extra = [d for d in rd.ACCURACY_DATASETS if d not in rd.DATASET_NAMES]
    assert not extra, f"ACCURACY_DATASETS contains unknown datasets: {extra}"


def test_dataset_colours_are_known_datasets():
    """`DATASET_COLORS` is deliberately partial, but every key must be a real dataset.

    It colours only the two tasks the full-precision LoRA arm covers, which is all the
    arm-decomposition figure needs. A missing key is therefore not an error; a key that
    is not a dataset name is, because nothing would ever look it up.
    """
    strays = [d for d in rd.DATASET_COLORS if d not in rd.DATASET_NAMES]
    assert not strays, f"DATASET_COLORS has unknown datasets: {strays}"


def test_dataset_colours_and_markers_describe_the_same_tasks():
    """Colour and marker are redundant encodings of one variable, for greyscale and CVD.

    If the two maps disagree the figure raises a `KeyError` at draw time, which is late.
    """
    from _analysis.figure_publication import ARM_DATASET_MARKERS

    assert set(rd.DATASET_COLORS) == set(ARM_DATASET_MARKERS)


@pytest.mark.parametrize(
    "name",
    ["FULL_COLOR", "PARITY_LINE_COLOR", "NEUTRAL_GRID_COLOR",
     "ACCENT_GREEN", "ACCENT_PURPLE"],
)
def test_colours_are_six_digit_hex(name):
    value = getattr(rd, name)
    assert HEX.match(value), f"{name} = {value!r} is not a #rrggbb colour"


def test_dataset_colour_values_are_hex():
    bad = {k: v for k, v in rd.DATASET_COLORS.items() if not HEX.match(v)}
    assert not bad, f"non-hex dataset colours: {bad}"


def test_seeds_are_the_published_three():
    """The published results are keyed to these three seeds in this order."""
    assert rd.SEEDS == [4, 20, 11235]
    assert len(set(rd.SEEDS)) == 3


def test_split_seed_is_distinct_from_run_seeds():
    """`DATASET_SPLIT_SEED` is pinned at 11235.

    The 80/10/10 partition every published result is scored on is drawn with this
    seed, so changing it changes which sequences are held out in every split. It is a
    constant separate from the per-run training seeds, and fixed across all runs,
    even though its value also appears in `SEEDS`. Anything that scores the
    evaluation split must import this constant: a second literal elsewhere silently
    changes which sequences are held out. Pinned here so that a drift onto another
    seed is loud.
    """
    assert rd.DATASET_SPLIT_SEED == 11235


def test_benchmark_batch_sizes_are_powers_of_two_ascending():
    sizes = rd.BENCHMARK_BATCH_SIZES
    assert sizes == sorted(sizes)
    assert all(s & (s - 1) == 0 for s in sizes), f"not all powers of two: {sizes}"


def test_benchmark_methods_cover_the_three_arms():
    assert set(rd.BENCHMARK_METHODS) == {"full", "qlora", "lora"}


# ---------------------------------------------------------------------------
# _constants.values
# ---------------------------------------------------------------------------

def test_amino_acid_alphabet_is_the_canonical_twenty():
    """Exactly the 20 standard residues, each once.

    Both call sites (`progen2.py`, `proteinglm.py`) wrap the list in `set(...)` to
    filter sampled tokens, so a duplicate entry would change no result -- but it
    would make `len(AMINO_ACIDS)` wrong, and a future call site that counted rather
    than set-ified would inherit the error.
    """
    from _constants.values import AMINO_ACIDS

    assert len(AMINO_ACIDS) == 20, f"expected 20 residues, got {len(AMINO_ACIDS)}"
    assert len(set(AMINO_ACIDS)) == 20, "AMINO_ACIDS contains a duplicate"
    assert set(AMINO_ACIDS) == set("ACDEFGHIKLMNPQRSTVWY")


def test_amino_acid_alphabet_excludes_ambiguity_codes():
    """B, Z, X, J and the non-standard residues U and O are not residues to sample."""
    from _constants.values import AMINO_ACIDS

    assert not set(AMINO_ACIDS) & set("BZXJUO")


# ---------------------------------------------------------------------------
# _analysis.figure_publication.FIGURE_REGISTRY
# ---------------------------------------------------------------------------

#: The return contract stated above `FIGURE_REGISTRY` in `figure_publication.py`.
#: A target returns the path or paths it wrote, or `None` when its input is absent
#: from the collection, or raises. The driver decides wrote / skipped / failed from
#: that value, so a target returning anything else is reported wrongly rather than
#: loudly: a bare `Path` where the driver expected a list, or a `Path(".")` standing
#: in for a skip, both read as success and the missing figure is noticed in the PDF.
PERMITTED_RETURN_ALTERNATIVES = {"Path", "list[Path]", "List[Path]", "None"}


def _figure_publication_ast():
    return ast.parse(FIGURE_PUBLICATION.read_text(encoding="utf-8"))


def _return_alternatives(annotation):
    """Flatten a return annotation to the set of types it permits.

    `Path | None` and `Optional[Path]` both reduce to `{"Path", "None"}`, so the
    contract can be checked without caring which spelling a target happens to use.
    """
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return (_return_alternatives(annotation.left)
                | _return_alternatives(annotation.right))
    if (isinstance(annotation, ast.Subscript)
            and ast.unparse(annotation.value) in ("Optional", "typing.Optional")):
        return _return_alternatives(annotation.slice) | {"None"}
    return {ast.unparse(annotation)}


def _figure_registry_targets():
    """Map each registry key to the `ast` node of the function it names.

    Read statically so the test runs with no plotting stack installed. Values are
    expected to be bare names of module-level functions; anything else (a lambda, a
    `functools.partial`, an attribute) has no checkable annotation and is flagged.
    """
    tree = _figure_publication_ast()
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    registry = next(
        (node.value for node in tree.body
         if isinstance(node, ast.Assign)
         and any(getattr(t, "id", None) == "FIGURE_REGISTRY" for t in node.targets)),
        None,
    )
    assert registry is not None, "FIGURE_REGISTRY is not a module-level assignment"
    assert isinstance(registry, ast.Dict), "FIGURE_REGISTRY is not a dict literal"
    return [
        (key.value, value, functions.get(getattr(value, "id", None)))
        for key, value in zip(registry.keys, registry.values)
    ]


FIGURE_TARGETS = _figure_registry_targets()


def test_the_figure_registry_is_not_empty():
    """Guards against the static lookup silently finding nothing and passing."""
    assert len(FIGURE_TARGETS) > 10


@pytest.mark.parametrize(
    "name,value,function", FIGURE_TARGETS, ids=[t[0] for t in FIGURE_TARGETS]
)
def test_figure_registry_target_resolves_to_a_module_level_function(name, value, function):
    assert isinstance(value, ast.Name), (
        f"FIGURE_REGISTRY[{name!r}] is not a plain function name; the return "
        f"contract cannot be checked statically"
    )
    assert function is not None, (
        f"FIGURE_REGISTRY[{name!r}] names {value.id!r}, which is not defined at "
        f"module level in {FIGURE_PUBLICATION.name}"
    )


@pytest.mark.parametrize(
    "name,value,function", FIGURE_TARGETS, ids=[t[0] for t in FIGURE_TARGETS]
)
def test_figure_registry_target_declares_the_return_contract(name, value, function):
    """Every target returns `Path`, `list[Path]` or `None`, and says so.

    The annotation is the contract. Requiring it is what makes the mismatch that
    the driver cannot detect -- a target writing several files but annotated (and
    coded) to return one -- a test failure rather than a missing panel.
    """
    assert function is not None and function.returns is not None, (
        f"{name}: {getattr(value, 'id', '?')} has no return annotation; it must "
        f"declare Path, list[Path] or None"
    )
    alternatives = _return_alternatives(function.returns)
    unexpected = sorted(alternatives - PERMITTED_RETURN_ALTERNATIVES)
    assert not unexpected, (
        f"{name}: {function.name} -> {ast.unparse(function.returns)} is outside the "
        f"registry contract; offending alternatives: {unexpected}"
    )
    assert alternatives - {"None"}, (
        f"{name}: {function.name} is annotated as returning only None, so it can "
        f"never report a written figure"
    )
