"""
Small shared literals: the amino-acid alphabet and the dataframe input column name.

`AMINO_ACIDS`
-------------
The 20 standard proteinogenic amino acids as one-letter codes, in alphabetical order.
Used by the causal generative models (`progen2.py`, `proteinglm.py`) to filter sampled
tokens down to residues before a sequence is scored.

Both call sites wrap this list in `set(...)`, so order does not affect behaviour;
`tests/test_registries.py` pins the length and the absence of duplicates so that
`len(AMINO_ACIDS)` stays meaningful for a call site that counts rather than
set-ifies.

Selenocysteine (U), pyrrolysine (O) and the ambiguity codes (B, Z, X, J) are
deliberately excluded: a generated residue outside the standard 20 is filtered out.

`INPUT_NAME`
------------
The column name every dataset class writes its input sequence to, so downstream code
can address it without knowing which dataset produced the frame.
"""

AMINO_ACIDS = [
    "A",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "V",
    "W",
    "Y",
]

INPUT_NAME = "input_value"
