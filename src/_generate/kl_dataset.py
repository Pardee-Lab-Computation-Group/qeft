"""
Held-out dataset preparation for token-level KL divergence analysis.

Downloads Swiss-Prot FASTA, filters to canonical amino acids within
target length ranges, bins by length, and samples a fixed number per bin.
Results are cached to disk for reproducibility.
"""

import gzip
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

import wget

from _constants.paths import DATASETS_PATH

CANONICAL_AAS = set("ACDEFGHIKLMNPQRSTVWY")

LENGTH_BINS = {
    "100-150": (100, 150),
    "150-200": (150, 200),
    "200-300": (200, 300),
}

KL_DATASET_CACHE_DIR = Path(DATASETS_PATH) / "kl_held_out"

SWISSPROT_FASTA_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/uniprot_sprot.fasta.gz"
)


def download_swissprot_fasta(cache_dir: Path) -> Path:
    """Download Swiss-Prot FASTA if not already cached.

    Returns path to the gunzipped FASTA file.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    gz_path = cache_dir / "uniprot_sprot.fasta.gz"
    fasta_path = cache_dir / "uniprot_sprot.fasta"

    if fasta_path.exists():
        print(f"Using cached Swiss-Prot FASTA: {fasta_path}")
        return fasta_path

    if not gz_path.exists():
        print(f"Downloading Swiss-Prot FASTA from UniProt...")
        wget.download(SWISSPROT_FASTA_URL, out=str(gz_path))
        print()

    print("Decompressing...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(fasta_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    return fasta_path


def parse_fasta_sequences(fasta_path: Path) -> list[str]:
    """Parse a FASTA file and return sequence strings only."""
    sequences: list[str] = []
    current_seq_parts: list[str] = []

    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_seq_parts:
                    sequences.append("".join(current_seq_parts))
                    current_seq_parts = []
            else:
                current_seq_parts.append(line)

    if current_seq_parts:
        sequences.append("".join(current_seq_parts))

    return sequences


def filter_sequences(
    sequences: list[str],
    min_length: int = 100,
    max_length: int = 300,
) -> list[str]:
    """Filter to canonical amino acids only, within length range."""
    filtered: list[str] = []
    for seq in sequences:
        if min_length <= len(seq) <= max_length:
            if all(aa in CANONICAL_AAS for aa in seq):
                filtered.append(seq)
    return filtered


def bin_and_sample(
    sequences: list[str],
    n_per_bin: int = 500,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Bin sequences by length and sample n_per_bin from each bin.

    Bins: 100-150, 150-200, 200-300 (boundaries are inclusive on both sides).
    """
    rng = random.Random(seed)

    binned: dict[str, list[str]] = {label: [] for label in LENGTH_BINS}
    for seq in sequences:
        length = len(seq)
        for label, (lo, hi) in LENGTH_BINS.items():
            if lo <= length <= hi:
                binned[label].append(seq)
                break

    result: dict[str, list[str]] = {}
    for label, seqs in binned.items():
        if len(seqs) < n_per_bin:
            print(f"WARNING: Bin {label} has only {len(seqs)} sequences (requested {n_per_bin})")
            result[label] = seqs
        else:
            result[label] = rng.sample(seqs, n_per_bin)

    return result


def prepare_kl_dataset(
    n_per_bin: int = 500,
    cache_dir: Path = KL_DATASET_CACHE_DIR,
    force_rebuild: bool = False,
) -> dict[str, list[str]]:
    """Prepare or load cached KL held-out dataset.

    If cached files exist for all bins, loads from cache.
    Otherwise: downloads Swiss-Prot, filters, bins, samples, and caches.

    Cache format: one sequence per line in {cache_dir}/{bin_label}.txt
    Also saves {cache_dir}/metadata.json for provenance.

    Returns {"100-150": [seq, ...], "150-200": [...], "200-300": [...]}.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Check cache
    if not force_rebuild:
        cached = {}
        all_cached = True
        for label in LENGTH_BINS:
            bin_file = cache_dir / f"{label}.txt"
            if bin_file.exists():
                seqs = bin_file.read_text().strip().split("\n")
                cached[label] = [s for s in seqs if s]
            else:
                all_cached = False
                break

        if all_cached:
            cached_size = min(len(seqs) for seqs in cached.values())
            if cached_size < n_per_bin:
                print(
                    f"Cached dataset has {cached_size} sequences/bin "
                    f"but {n_per_bin} requested — rebuilding."
                )
            else:
                if cached_size > n_per_bin:
                    cached = {label: seqs[:n_per_bin] for label, seqs in cached.items()}
                print(f"Loaded cached KL dataset from {cache_dir}")
                for label, seqs in cached.items():
                    print(f"  {label}: {len(seqs)} sequences")
                return cached

    # Build from scratch
    print("Building KL held-out dataset from Swiss-Prot...")
    fasta_path = download_swissprot_fasta(cache_dir)
    all_seqs = parse_fasta_sequences(fasta_path)
    print(f"Parsed {len(all_seqs)} sequences from Swiss-Prot")

    filtered = filter_sequences(all_seqs, min_length=100, max_length=300)
    print(f"After filtering (canonical AAs, 100-300 length): {len(filtered)} sequences")

    dataset = bin_and_sample(filtered, n_per_bin=n_per_bin)

    # Cache to disk
    for label, seqs in dataset.items():
        bin_file = cache_dir / f"{label}.txt"
        bin_file.write_text("\n".join(seqs) + "\n")

    metadata = {
        "created": datetime.now().isoformat(),
        "source": "UniProt Swiss-Prot",
        "n_per_bin": n_per_bin,
        "total_parsed": len(all_seqs),
        "total_filtered": len(filtered),
        "bins": {label: len(seqs) for label, seqs in dataset.items()},
    }
    (cache_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("KL dataset cached to disk:")
    for label, seqs in dataset.items():
        print(f"  {label}: {len(seqs)} sequences")

    return dataset
