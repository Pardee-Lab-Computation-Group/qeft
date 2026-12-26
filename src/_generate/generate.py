"""
Unconditional generation and its structural evaluation.

Generates sequences from a generative PLM in full precision and in 4 bits, then
scores each set: secondary structure with s4pred, disorder with AIUPred,
structure with Boltz-2, and structural novelty with a Foldseek search against
the PDB.

Subroutines
-----------
`generate_seqs`         Sample sequences in a length band, resuming from any
                        already written for that (model, condition, seed).
`generate_structures`   Fold the sequences with Boltz-2, reusing the MSAs
                        `colabfold_search` produced.
`calc_structure_scores` Foldseek the predicted structures and return lDDT,
                        alignment TM-score and match probability.
`compare_generation`    Drive the whole comparison for one model and write the
                        per-sequence and summary CSVs.
`calc_seq_length_stats` Min, max and mean length of a sequence set.

Implementation details
----------------------
- Every stage caches to disk and resumes: sequences, secondary structure and
  disorder each have their own cache file, keyed by model, condition, seed and
  length band. A cache is accepted only when it holds exactly the expected
  number of entries, so a partial write is recomputed rather than trusted.
- This is the only module that needs the external tools. Each is resolved
  through `_constants.paths`, which fails with a message naming the variable
  rather than with an error from inside a subprocess.
- Generation runs under `torch.no_grad` with an explicit cache clear between
  models, because the 4-bit and full-precision copies are held in turn rather
  than together.
"""


import csv
import gc
from dataclasses import dataclass
import json
import os
import shutil
import subprocess
import tempfile
from statistics import mean
import random

import torch
import numpy as np
from numpy.typing import NDArray

from _models.esm3 import ESM3
from _models.progen2 import ProGen2
from _models.prollama import ProLlama
from _models.prot_model import ModelMethod, Task
from _models.proteinglm import ProteinGLM
from _models.protgpt2 import ProtGPT2
from _constants.paths import FOLDSEEK_PATH, FOLDSEEK_DB_PATH, FOLDSEEK_BIN_PATH
from _external_tools._s4pred import SecondaryStructure, calc_secondary_structure
from _external_tools._aiupred import calc_disorder
from _external_tools.boltz import (
    run_boltz_and_return_filepaths,
    extract_boltz_confidence,
)

GenerativeModel = ProLlama | ProtGPT2 | ESM3 | ProGen2 | ProteinGLM


def _seq_file_path(output_dir: str, model_name: str, condition: str, seed: int, bin_suffix: str) -> str:
    """Return the path to a sequence text file."""
    return f"{output_dir}/{model_name}_{condition}_seqs_seed-{seed}{bin_suffix}.txt"


def _load_existing_seqs(path: str, length_range: tuple[int, int]) -> list[str]:
    """Load existing sequences from a text file, validating they're in range."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        seqs = [line.strip() for line in f if line.strip()]
    # Only keep sequences that are within the expected length range
    valid = [s for s in seqs if length_range[0] <= len(s) <= length_range[1]]
    if len(valid) < len(seqs):
        print(f"  WARNING: Dropped {len(seqs) - len(valid)} out-of-range sequences from {path}")
    return valid


def _ss_cache_path(output_dir: str, model_name: str, condition: str, seed: int, bin_suffix: str) -> str:
    return f"{output_dir}/{model_name}_{condition}_ss_seed-{seed}{bin_suffix}.json"


def _disorder_cache_path(output_dir: str, model_name: str, condition: str, seed: int, bin_suffix: str) -> str:
    return f"{output_dir}/{model_name}_{condition}_disorder_seed-{seed}{bin_suffix}.json"


def _save_ss_cache(path: str, ss_list: list[SecondaryStructure]) -> None:
    data = [ss._asdict() for ss in ss_list]
    with open(path, "w") as f:
        json.dump(data, f)


def _load_ss_cache(path: str, n_seqs: int) -> list[SecondaryStructure] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        if len(data) != n_seqs:
            return None
        return [SecondaryStructure(**d) for d in data]
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def _save_disorder_cache(path: str, scores: list[NDArray]) -> None:
    data = [arr.tolist() for arr in scores]
    with open(path, "w") as f:
        json.dump(data, f)


def _load_disorder_cache(path: str, n_seqs: int) -> list[NDArray] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        if len(data) != n_seqs:
            return None
        return [np.array(arr) for arr in data]
    except (json.JSONDecodeError, TypeError):
        return None


def calc_seq_length_stats(seqs: list[str]) -> tuple[int, int, float]:
    lengths = [len(x) for x in seqs]
    return min(lengths), max(lengths), mean(lengths)


def generate_seqs(
    model_class: GenerativeModel,
    model_instance: torch.nn.Module,
    n_seqs: int,
    length_range: tuple[int, int],
    existing_seqs: list[str] | None = None,
) -> list[str]:
    seqs: list[str] = list(existing_seqs) if existing_seqs else []

    if len(seqs) >= n_seqs:
        print(f"\nAlready have {len(seqs)}/{n_seqs} sequences, skipping generation.")
        return seqs[:n_seqs]

    if seqs:
        print(f"\nResuming generation: {len(seqs)}/{n_seqs} sequences already exist...")
    else:
        print(f"\nGenerating sequences...")

    while len(seqs) < n_seqs:
        length = random.randint(*length_range)

        if isinstance(model_class, (ProLlama, ProtGPT2, ProGen2, ProteinGLM)):
            seq = model_class.generate(model_instance, length)

            if isinstance(model_class, ProLlama):
                start_pos = seq.find('<')
                end_pos = seq.find('>')

                if -1 in (start_pos, end_pos):
                    continue

                seq = seq[start_pos+1:end_pos]

        elif isinstance(model_class, ESM3):
            seq = model_class.generate(model_instance, length, num_steps=20, temp=2.0)
        else:
            raise ValueError(f"Unsupported model {type(model_class)}")

        if len(seq) < length_range[0] or len(seq) > length_range[1]:
            continue

        seqs.append(seq)
        print(f"Generated sequence {len(seqs)} for {model_class.name} ({model_instance.model_method})")
        print(seq)

    assert len(seqs) == n_seqs
    assert all([length_range[0] <= len(seq) <= length_range[1] for seq in seqs])

    return seqs


def generate_structures(
    sequences: list[str],
    output_dir: str,
    clean: bool = False,
) -> dict[int, str]:
    """Fold sequences with Boltz2 and return CIF filepaths."""
    return run_boltz_and_return_filepaths(sequences, output_dir, clean=clean)


@dataclass
class StructureScores:
    passed: float
    scores: list[tuple[float, float, float]]



def _foldseek_binary() -> str:
    """Resolve the foldseek executable.

    `FOLDSEEK_BIN_PATH` wins; otherwise `foldseek` is taken from PATH. The
    database variable does NOT imply the binary: on the reference workstation
    foldseek is installed beside its database but is not on the container's
    PATH, so calling it by bare name raised `FileNotFoundError: 'foldseek'`
    after the MSA and folding stages had already run.
    """
    if FOLDSEEK_BIN_PATH:
        return str(FOLDSEEK_BIN_PATH)
    found = shutil.which("foldseek")
    if found:
        return found
    raise FileNotFoundError(
        "foldseek not found: set FOLDSEEK_BIN_PATH to the executable, or put "
        "`foldseek` on PATH. FOLDSEEK_DB_PATH points at the database and does "
        "not supply the binary."
    )


def _parse_foldseek_output(output_path: str) -> tuple[float, float, float] | None:
    """Parse a foldseek output file. Returns (lddt, alntmscore, prob) or None."""
    try:
        with open(output_path, mode="r") as f:
            reader = csv.reader(f, delimiter="\t")
            score = next(reader)
        _, _, lddt, alntmscore, prob = score
        return (float(lddt), float(alntmscore), float(prob))
    except:
        return None


def calc_structure_scores(filepaths: dict, foldseek_output_dir: str = "") -> StructureScores:
    """Run foldseek on structure files. Skips sequences with existing output.

    Uses foldseek_output_dir (if provided) to store per-sequence .out files
    with stable names, enabling resume. Falls back to FOLDSEEK_PATH with
    index-based names if not provided.
    """
    scores: list[tuple[float, float, float]] = []
    out_dir = foldseek_output_dir or FOLDSEEK_PATH
    os.makedirs(out_dir, exist_ok=True)

    passed: int = 0
    for i, p in enumerate(filepaths.values()):
        output_path = f"{out_dir}/foldseek_{i:04d}.out"

        # Skip if we already have a valid result
        if os.path.exists(output_path):
            result = _parse_foldseek_output(output_path)
            if result is not None:
                scores.append(result)
                passed += 1
                continue

        # foldseek's scratch directory must be WRITABLE, so it goes beside the
        # output rather than inside the database tree. Passing
        # `{FOLDSEEK_DB_PATH}/tmp` only works where the database happens to be
        # writable by the caller; against a shared, read-only database -- which
        # is how it should be mounted -- foldseek fails with "Cannot create
        # temporary subfolder" for every structure.
        with tempfile.TemporaryDirectory(dir=foldseek_output_dir,
                                         prefix=".fstmp_") as tmp_dir:
            completed = subprocess.run([
                _foldseek_binary(),
                "easy-search",
                p,
                f"{FOLDSEEK_DB_PATH}/pdb",
                output_path,
                tmp_dir,
                "--format-output",
                "query,target,lddt,alntmscore,prob"
            ], check=False)
        if completed.returncode != 0:
            # Not fatal -- a structure with no PDB hit is a real outcome and the
            # caller counts it. But a non-zero exit is REPORTED, because an
            # unresolvable binary, an unreadable database or an unwritable
            # scratch directory otherwise looks identical to "this protein
            # matched nothing", and the score lands as NaN either way.
            print(f"[foldseek] exit {completed.returncode} on {p}")

        result = _parse_foldseek_output(output_path)
        if result is not None:
            scores.append(result)
            passed += 1
        else:
            scores.append((np.nan, np.nan, np.nan))

    return StructureScores(
        passed=passed / len(filepaths),
        scores=scores
    )


def _extract_boltz_sequence_names(n_seqs: int) -> list[str]:
    """Return the sequence names used by the boltz wrapper (seq_0000, etc.)."""
    return [f"seq_{i:04d}" for i in range(n_seqs)]


def compare_generation(
    model_class: GenerativeModel,
    q_model_class: GenerativeModel,
    n_seqs: int,
    length_range: tuple[int, int],
    seed: int,
    output_dir: str,
    length_bin_label: str = "",
    skip_structure: bool = False,
    clean: bool = False,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bin_suffix = f"_bin-{length_bin_label}" if length_bin_label else ""

    # --- Skip if final CSVs already exist for this (model, seed, bin) ---
    summary_csv = f"{output_dir}/{model_class.name}_results_seed-{seed}{bin_suffix}.csv"
    detail_csv = f"{output_dir}/{model_class.name}_all_results_seed-{seed}{bin_suffix}.csv"
    if not clean and os.path.exists(summary_csv) and os.path.exists(detail_csv):
        print(f"Results already exist for {model_class.name} seed={seed} bin={length_bin_label}, skipping.")
        return

    full_seq_path = _seq_file_path(output_dir, model_class.name, "full", seed, bin_suffix)
    q_seq_path = _seq_file_path(output_dir, model_class.name, "q", seed, bin_suffix)

    # --- Full model ---
    existing_full = [] if clean else _load_existing_seqs(full_seq_path, length_range)
    if len(existing_full) >= n_seqs:
        print(f"Full model: {len(existing_full)}/{n_seqs} sequences already exist, skipping model load.")
        full_model_seqs = existing_full[:n_seqs]
    else:
        model_class.init_model(Task.CAUSAL, ModelMethod.FULL)
        model_instance = model_class._model
        model_instance.to(device)
        full_model_seqs = generate_seqs(model_class, model_instance, n_seqs, length_range, existing_full)
        del model_instance
        del model_class._model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # Save sequences (always overwrite with the complete set)
    with open(full_seq_path, mode="w", newline="") as f:
        f.writelines([seq + "\n" for seq in full_model_seqs])

    if not skip_structure:
        boltz_dir_full = f"{output_dir}/boltz_{model_class.name}_full_seed-{seed}{bin_suffix}"
        full_model_structures = generate_structures(full_model_seqs, boltz_dir_full, clean=clean)
        seq_names_full = _extract_boltz_sequence_names(len(full_model_seqs))
        full_model_plddts, full_model_ptms = extract_boltz_confidence(boltz_dir_full, seq_names_full)
        full_model_scores = calc_structure_scores(full_model_structures, f"{boltz_dir_full}/foldseek")
    else:
        full_model_plddts = [float("nan")] * n_seqs
        full_model_ptms = [float("nan")] * n_seqs
        full_model_scores = StructureScores(passed=float("nan"), scores=[(np.nan, np.nan, np.nan)] * n_seqs)

    full_ss_path = _ss_cache_path(output_dir, model_class.name, "full", seed, bin_suffix)
    full_sec_structs = _load_ss_cache(full_ss_path, n_seqs)
    if full_sec_structs is None:
        full_sec_structs = calc_secondary_structure(full_model_seqs)
        _save_ss_cache(full_ss_path, full_sec_structs)
    else:
        print(f"Loaded cached secondary structure for {model_class.name} full.")

    full_disorder_path = _disorder_cache_path(output_dir, model_class.name, "full", seed, bin_suffix)
    full_disorder_scores = _load_disorder_cache(full_disorder_path, n_seqs)
    if full_disorder_scores is None:
        full_disorder_scores = [calc_disorder(s) for s in full_model_seqs]
        _save_disorder_cache(full_disorder_path, full_disorder_scores)
    else:
        print(f"Loaded cached disorder scores for {model_class.name} full.")

    # --- Quantized model ---
    existing_q = [] if clean else _load_existing_seqs(q_seq_path, length_range)
    if len(existing_q) >= n_seqs:
        print(f"Quantized model: {len(existing_q)}/{n_seqs} sequences already exist, skipping model load.")
        q_model_seqs = existing_q[:n_seqs]
    else:
        q_model_class.init_model(Task.CAUSAL, ModelMethod.Q)
        q_model_instance = q_model_class._model
        q_model_instance.to(device)
        q_model_seqs = generate_seqs(q_model_class, q_model_instance, n_seqs, length_range, existing_q)
        del q_model_instance
        del q_model_class._model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # Save sequences (always overwrite with the complete set)
    with open(q_seq_path, mode="w", newline="") as f:
        f.writelines([seq + "\n" for seq in q_model_seqs])

    if not skip_structure:
        boltz_dir_q = f"{output_dir}/boltz_{model_class.name}_q_seed-{seed}{bin_suffix}"
        q_model_structures = generate_structures(q_model_seqs, boltz_dir_q, clean=clean)
        seq_names_q = _extract_boltz_sequence_names(len(q_model_seqs))
        q_model_plddts, q_model_ptms = extract_boltz_confidence(boltz_dir_q, seq_names_q)
        q_model_scores = calc_structure_scores(q_model_structures, f"{boltz_dir_q}/foldseek")
    else:
        q_model_plddts = [float("nan")] * n_seqs
        q_model_ptms = [float("nan")] * n_seqs
        q_model_scores = StructureScores(passed=float("nan"), scores=[(np.nan, np.nan, np.nan)] * n_seqs)

    q_ss_path = _ss_cache_path(output_dir, model_class.name, "q", seed, bin_suffix)
    q_sec_structs = _load_ss_cache(q_ss_path, n_seqs)
    if q_sec_structs is None:
        q_sec_structs = calc_secondary_structure(q_model_seqs)
        _save_ss_cache(q_ss_path, q_sec_structs)
    else:
        print(f"Loaded cached secondary structure for {model_class.name} quantized.")

    q_disorder_path = _disorder_cache_path(output_dir, model_class.name, "q", seed, bin_suffix)
    q_disorder_scores = _load_disorder_cache(q_disorder_path, n_seqs)
    if q_disorder_scores is None:
        q_disorder_scores = [calc_disorder(s) for s in q_model_seqs]
        _save_disorder_cache(q_disorder_path, q_disorder_scores)
    else:
        print(f"Loaded cached disorder scores for {model_class.name} quantized.")

    # --- Prepare summary scores ---
    def prepare_scores(
        model_scores: StructureScores,
        sec_structs: list[SecondaryStructure],
        disorder_scores: list[NDArray]
    ) -> tuple[float, float, float, float, float, float, float, float]:
        passed = model_scores.passed
        if passed > 0 and not np.isnan(passed):
            clean_scores = np.array([x for x in model_scores.scores if not np.isnan(x[0])])
            if len(clean_scores) > 0:
                avg_lddt, avg_alntmscore, avg_prob = [clean_scores[:, i].mean() for i in range(clean_scores.shape[1])]
            else:
                avg_lddt, avg_alntmscore, avg_prob = [np.nan] * 3
        else:
            avg_lddt, avg_alntmscore, avg_prob = [np.nan] * 3
        avg_f_helix = mean([ss.f_helix for ss in sec_structs])
        avg_f_sheet = mean([ss.f_sheet for ss in sec_structs])
        avg_f_coil = mean([ss.f_coil for ss in sec_structs])
        avg_disorder = np.mean([x.mean() for x in disorder_scores]).astype(float)

        return passed, avg_lddt, avg_alntmscore, avg_prob, avg_f_helix, avg_f_sheet, avg_f_coil, avg_disorder

    full_data = [
        model_class.name,
        "full",
        length_bin_label,
        *calc_seq_length_stats(full_model_seqs),
        *prepare_scores(full_model_scores, full_sec_structs, full_disorder_scores),
        mean(full_model_plddts) if not all(np.isnan(full_model_plddts)) else float("nan"),
        mean(full_model_ptms) if not all(np.isnan(full_model_ptms)) else float("nan"),
    ]

    q_data = [
        model_class.name,
        "quantized",
        length_bin_label,
        *calc_seq_length_stats(q_model_seqs),
        *prepare_scores(q_model_scores, q_sec_structs, q_disorder_scores),
        mean(q_model_plddts) if not all(np.isnan(q_model_plddts)) else float("nan"),
        mean(q_model_ptms) if not all(np.isnan(q_model_ptms)) else float("nan"),
    ]

    # --- Write summary CSV ---
    summary_headers = (
        "model", "type", "length_bin", "min_length", "max_length", "mean_length",
        "foldseek_passed", "avg_lddt", "avg_alntmscore", "avg_prob",
        "avg_helix", "avg_sheet", "avg_coil", "avg_disorder",
        "boltz_avg_plddt", "boltz_avg_ptm"
    )
    with open(f"{output_dir}/{model_class.name}_results_seed-{seed}{bin_suffix}.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(summary_headers)
        writer.writerows((full_data, q_data))

    # --- Write per-sequence detailed CSV ---
    detail_headers = (
        "model", "type", "length_bin", "sequence", "seq_length",
        "lddt", "alntmscore", "prob", "helix", "sheet", "coil", "avg_disorder",
        "boltz_plddt", "boltz_ptm"
    )
    with open(f"{output_dir}/{model_class.name}_all_results_seed-{seed}{bin_suffix}.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(detail_headers)

        def _write_rows(seqs, label, scores, sec_structs, disorder_scores, plddts, ptms):
            scores_arr = np.array(scores.scores)
            rows = zip(
                [model_class.name] * len(seqs),
                [label] * len(seqs),
                [length_bin_label] * len(seqs),
                seqs,
                [len(s) for s in seqs],
                scores_arr[:, 0],
                scores_arr[:, 1],
                scores_arr[:, 2],
                [ss.f_helix for ss in sec_structs],
                [ss.f_sheet for ss in sec_structs],
                [ss.f_coil for ss in sec_structs],
                [x.mean() for x in disorder_scores],
                plddts,
                ptms,
            )
            for row in rows:
                writer.writerow(row)

        _write_rows(full_model_seqs, "full", full_model_scores, full_sec_structs, full_disorder_scores, full_model_plddts, full_model_ptms)
        _write_rows(q_model_seqs, "quantized", q_model_scores, q_sec_structs, q_disorder_scores, q_model_plddts, q_model_ptms)
