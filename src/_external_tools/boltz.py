"""
Boltz2 structure prediction wrapper.

Replaces ColabFold/AF2 for protein structure prediction in the
unconditional generation evaluation pipeline.

Pipeline:
1. Write all sequences to a combined FASTA for colabfold_search (batch MSA)
2. Run colabfold_search locally to produce .a3m files
3. Write individual Boltz FASTA files with MSA paths in headers
4. Run boltz predict (no --use_msa_server)

All batch steps are resumable: existing .a3m and CIF outputs are
detected and only missing items are processed. Pass clean=True to
run_boltz_and_return_filepaths to force a full rerun.

Boltz input FASTA format with local MSA:
    >CHAIN_ID|ENTITY_TYPE|/abs/path/to/msa.a3m
    SEQUENCE

Output structure (for input file named `seq_0000.fasta`):
    <out_dir>/boltz_results_seqs/predictions/seq_0000/seq_0000_model_0.cif
    <out_dir>/boltz_results_seqs/predictions/seq_0000/confidence_seq_0000_model_0.json
    <out_dir>/boltz_results_seqs/predictions/seq_0000/plddt_seq_0000_model_0.npz
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _constants.paths import COLABFOLD_BIN_PATH, COLABFOLD_DB_PATH

DUMB_OUT_DIR = "boltz_results_boltz_input"


def write_combined_fasta(
    sequences: list[str],
    names: list[str],
    output_path: str | Path,
    filename: str = "combined.fasta",
) -> Path:
    """Write sequences to a single FASTA file.

    Returns path to the written FASTA file.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    fasta_path = output_path / filename
    with open(fasta_path, "w") as f:
        for name, seq in zip(names, sequences):
            f.write(f">{name}\n{seq}\n")
    return fasta_path


def run_colabfold_search(
    fasta_path: str | Path,
    msa_output_dir: str | Path,
) -> None:
    """Run colabfold_search locally to generate .a3m MSA files.

    Produces one .a3m file per sequence in msa_output_dir.
    """
    msa_output_dir = Path(msa_output_dir)
    msa_output_dir.mkdir(parents=True, exist_ok=True)

    # Invoke the binary inside the LocalColabFold prefix directly, with that
    # prefix's `bin/` prepended to PATH for the subprocess.
    #
    # Both halves are load-bearing. Going through `conda run -p <prefix>` needs a
    # `conda` executable, which the published image does not have -- it is built
    # on micromamba -- so the structure path fails there before it starts. But
    # `conda run` was not only indirection: it also put the prefix on PATH, and
    # `colabfold_search` itself shells out to `mmseqs` by bare name. Calling the
    # binary without fixing PATH therefore trades a missing `conda` for a missing
    # `mmseqs` one layer deeper. The prefix is prepended rather than replacing
    # PATH so the tool keeps whatever else it expects to find.
    prefix_bin = Path(COLABFOLD_BIN_PATH) / "bin"
    search_bin = prefix_bin / "colabfold_search"
    if not search_bin.is_file():
        raise FileNotFoundError(
            f"colabfold_search not found at {search_bin}. COLABFOLD_BIN_PATH must "
            f"point at the LocalColabFold conda PREFIX (the directory containing "
            f"bin/), not at the binary itself."
        )

    env = {**os.environ, "PATH": f"{prefix_bin}{os.pathsep}{os.environ.get('PATH', '')}"}

    cmd = [
        str(search_bin),
        str(fasta_path),
        str(COLABFOLD_DB_PATH),
        str(msa_output_dir),
        "--gpu",
        "1"
    ]
    print(f"Running colabfold_search: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


def write_boltz_fasta(
    sequence: str,
    name: str,
    output_path: str | Path,
    msa_path: str | Path,
    chain_id: str = "A",
) -> Path:
    """Write a single-chain protein FASTA for Boltz2 input with local MSA path.

    Format: >CHAIN_ID|protein|/abs/path/to/msa.a3m

    Returns path to the written FASTA file.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    fasta_path = output_path / f"{name}.fasta"
    abs_msa_path = Path(msa_path).resolve()
    fasta_path.write_text(f">{chain_id}|protein|{abs_msa_path}\n{sequence}\n")
    return fasta_path


def run_boltz_predict(
    input_dir: str | Path,
    output_dir: str | Path,
) -> None:
    """Call `boltz predict` via subprocess on a directory of FASTA files.

    Boltz2 processes all FASTA files in the input directory and writes
    predictions to <output_dir>/predictions/<name>/.
    No --use_msa_server since we provide precomputed local MSAs.
    """
    cmd = [
        "boltz", "predict",
        str(input_dir),
        "--out_dir", str(output_dir),
    ]
    subprocess.run(cmd, check=True)


def _cif_path_for(output_dir: Path, name: str) -> Path:
    """Return the expected CIF output path for a given sequence name."""
    return output_dir / DUMB_OUT_DIR / "predictions" / name / f"{name}_model_0.cif"


def parse_boltz_outputs(
    output_dir: str | Path,
    sequence_names: list[str],
) -> dict[int, str]:
    """Parse Boltz2 output directory to find CIF structure file paths.

    Returns dict mapping sequence index to CIF filepath.
    """
    output_dir = Path(output_dir)
    filepaths: dict[int, str] = {}
    for i, name in enumerate(sequence_names):
        cif_path = _cif_path_for(output_dir, name)
        if cif_path.exists():
            filepaths[i] = str(cif_path)
        else:
            print(f"WARNING: Boltz2 output not found for {name}: {cif_path}")
    return filepaths


def extract_boltz_confidence(
    output_dir: str | Path,
    sequence_names: list[str],
) -> tuple[list[float], list[float]]:
    """Extract pLDDT and pTM from Boltz2 output files.

    pLDDT: mean of per-residue values from plddt_<name>_model_0.npz
    pTM: from confidence_<name>_model_0.json["ptm"]

    Returns (plddts, ptms) matching the ColabFold extraction interface.
    """
    output_dir = Path(output_dir)
    plddts: list[float] = []
    ptms: list[float] = []

    for name in sequence_names:
        pred_dir = output_dir / DUMB_OUT_DIR / "predictions" / name

        # Per-residue pLDDT from npz
        plddt_path = pred_dir / f"plddt_{name}_model_0.npz"
        if plddt_path.exists():
            data = np.load(plddt_path)
            arr = data[list(data.keys())[0]]
            plddts.append(float(np.mean(arr)))
        else:
            print(f"WARNING: pLDDT file not found: {plddt_path}")
            plddts.append(float("nan"))

        # pTM from confidence JSON
        conf_path = pred_dir / f"confidence_{name}_model_0.json"
        if conf_path.exists():
            with open(conf_path) as f:
                conf = json.load(f)
            ptms.append(float(conf["ptm"]))
        else:
            print(f"WARNING: Confidence file not found: {conf_path}")
            ptms.append(float("nan"))

    return plddts, ptms


def run_boltz_and_return_filepaths(
    sequences: list[str],
    output_dir: str | Path,
    clean: bool = False,
) -> dict[int, str]:
    """High-level wrapper: generate MSAs, write Boltz FASTAs, predict, return structure paths.

    Resumable by default — skips sequences that already have .a3m / CIF outputs.
    Pass clean=True to regenerate everything from scratch.

    Pipeline:
    1. Check which .a3m files are missing, run colabfold_search only for those
    2. Check which CIF outputs are missing, run boltz predict only for those
    3. Return CIF filepaths for all sequences
    """
    output_dir = Path(output_dir)
    seqs_dir = output_dir / "seqs"
    msa_dir = output_dir / "msas"
    boltz_input_dir = output_dir / "boltz_input"

    sequence_names: list[str] = [f"seq_{i:04d}" for i in range(len(sequences))]

    # --- Step 1: MSA generation (colabfold_search) ---
    msa_dir.mkdir(parents=True, exist_ok=True)

    if clean:
        missing_msa_indices = list(range(len(sequences)))
    else:
        missing_msa_indices = [
            i for i, name in enumerate(sequence_names)
            if not (msa_dir / f"{name}.a3m").exists()
        ]

    if missing_msa_indices:
        n_existing = len(sequences) - len(missing_msa_indices)
        print(f"MSA: {n_existing}/{len(sequences)} already exist, generating {len(missing_msa_indices)} remaining...")

        missing_seqs = [sequences[i] for i in missing_msa_indices]
        missing_names = [sequence_names[i] for i in missing_msa_indices]

        # Write combined FASTA for only the missing sequences
        seqs_dir.mkdir(parents=True, exist_ok=True)
        combined_fasta = write_combined_fasta(missing_seqs, missing_names, seqs_dir, "missing_msa.fasta")
        run_colabfold_search(combined_fasta, msa_dir)
    else:
        print(f"MSA: All {len(sequences)} .a3m files already exist, skipping colabfold_search.")

    # --- Step 2: Boltz structure prediction ---
    if clean:
        missing_boltz_indices = list(range(len(sequences)))
    else:
        missing_boltz_indices = [
            i for i, name in enumerate(sequence_names)
            if not _cif_path_for(output_dir, name).exists()
        ]

    if missing_boltz_indices:
        n_existing = len(sequences) - len(missing_boltz_indices)
        print(f"Boltz2: {n_existing}/{len(sequences)} structures already exist, predicting {len(missing_boltz_indices)} remaining...")

        # Write individual Boltz FASTAs (with MSA paths) only for missing predictions
        boltz_input_dir.mkdir(parents=True, exist_ok=True)
        # Clear the input dir so boltz only processes what we put in it
        for old_fasta in boltz_input_dir.glob("*.fasta"):
            old_fasta.unlink()

        for i in missing_boltz_indices:
            name = sequence_names[i]
            seq = sequences[i]
            a3m_path = msa_dir / f"{name}.a3m"
            if not a3m_path.exists():
                print(f"WARNING: MSA file not found for {name}: {a3m_path}")
            write_boltz_fasta(seq, name, boltz_input_dir, a3m_path)

        run_boltz_predict(boltz_input_dir, output_dir)
    else:
        print(f"Boltz2: All {len(sequences)} structures already exist, skipping prediction.")

    # --- Step 3: Return all structure filepaths ---
    return parse_boltz_outputs(output_dir, sequence_names)
