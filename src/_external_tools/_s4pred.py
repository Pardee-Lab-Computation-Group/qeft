"""
Secondary-structure prediction through the s4pred command-line tool.

s4pred is a separate checkout, not a Python dependency; it is invoked as a
subprocess and resolved through `S4PRED_PATH`.

Subroutines
-----------
`save_fasta_file`           Write a list of sequences to FASTA with generated
                            `>Sequence_<i>` headers.
`calc_secondary_structure`  Run s4pred over one or many sequences and return a
                            `SecondaryStructure` per input: the three-state
                            string plus the per-residue helix/sheet/coil
                            fractions.

Implementation details
----------------------
- Input and output go through a temporary directory, so concurrent callers do
  not collide on a shared scratch file.
- Sequence order is preserved by header index rather than by output order,
  because s4pred does not guarantee it echoes inputs in order.
- `calc_secondary_structure` is overloaded on str vs list input so a single
  sequence returns a single result rather than a one-element list.
"""


import subprocess
import os
import tempfile
from typing import NamedTuple, cast, overload

from _constants.paths import S4PRED_PATH

def save_fasta_file(sequences: list[str], file_path: str):
    with open(file_path, "w") as fasta_file:
        for i, sequence in enumerate(sequences):
            fasta_file.write(">Sequence_" + str(i) + "\n")
            fasta_file.write(sequence + "\n")

class SecondaryStructure(NamedTuple):
    pred: str
    filtered_pred: str
    threshold: int | float
    n_helix: int
    n_sheet: int
    n_coil: int
    f_helix: float
    f_sheet: float
    f_coil: float

@overload
def calc_secondary_structure(
    seq: str | list[str],
    *,
    threshold: int | float = ...
) -> list[SecondaryStructure]: ...
@overload
def calc_secondary_structure(
    *,
    fasta_path: str,
    threshold: int | float = ...
) -> list[SecondaryStructure]: ...
def calc_secondary_structure(
    seq = None,
    fasta_path = None,
    threshold: int | float = 5
) -> list[SecondaryStructure]:
    owned_tmp = False
    if seq is not None:
        if isinstance(seq, str):
            seq = [seq]
        # Use a process-unique temp file to avoid collisions when multiple
        # workers run concurrently (delete=False so s4pred subprocess can open it)
        fd, fasta_path = tempfile.mkstemp(suffix=".fasta")
        try:
            with os.fdopen(fd, "w") as f:
                for i, sequence in enumerate(seq):
                    f.write(f">Sequence_{i}\n{sequence}\n")
        except Exception:
            os.unlink(fasta_path)
            raise
        owned_tmp = True
    fasta_path = cast(str, fasta_path)

    # Run s4pred in horiz mode
    try:
        output = subprocess.run([
            "python",
            f"{S4PRED_PATH}/run_model.py",
            "-t",
            "horiz",
            fasta_path,
        ], capture_output=True, check=True)
    finally:
        if owned_tmp:
            os.unlink(fasta_path)
    output = output.stdout.decode()

    # Convert the output str into confidence and predicted for each set
    ss_sets = output.split('#')[1:]
    secondary_structures = []
    for ss_str in ss_sets:
        res = ss_str.split('\n')
        conf = res[2].split(' ')[-1]
        pred = res[3].split(' ')[-1]

        # Filter the prediction by respective position above confidence threshold
        filtered_pred = ""
        for i, c in enumerate(conf):
            if int(c) >= threshold:
                filtered_pred += pred[i]

        # Create counts for each type
        n_h = filtered_pred.count('H')
        n_e = filtered_pred.count('E')
        n_c = filtered_pred.count('C')
        n = len(filtered_pred)

        # Construct the SS tuple
        ss = SecondaryStructure(
            pred=pred,
            filtered_pred=filtered_pred,
            threshold=threshold,
            n_helix=n_h,
            n_sheet=n_e,
            n_coil=n_c,
            f_helix=n_h / n,
            f_sheet=n_e / n,
            f_coil=n_c / n,
        )
        secondary_structures.append(ss)

    return secondary_structures


if __name__ == "__main__":
    seq = "ARG" * 10
    ss_1 = calc_secondary_structure(seq)

    seq_arr = [seq] * 2
    ss_2 = calc_secondary_structure(seq_arr)

    save_fasta_file(seq_arr, "./tmp.fasta")
    ss_3 = calc_secondary_structure(fasta_path="./tmp.fasta")

    os.remove("./tmp.fasta")

    assert set(ss_1) == set(ss_2) == set(ss_3)