"""
MSA depth, Neff and coverage for the generated sequences.

The structural evaluation folds every generated sequence with Boltz-2 against
an MSA built locally by `colabfold_search`, which supplies evolutionary
information the generative models never saw. These statistics quantify how
much of it each MSA carries, so that a pLDDT can be read against the depth of
the alignment behind it; they are computed from the `.a3m` files already on
disk, with no refolding.

What is measured, per generated sequence
----------------------------------------
depth       number of homologues retrieved, i.e. records in the `.a3m` minus
            the query. ColabFold writes the query once per database searched
            (UniRef30 and ColabFoldDB), so the query copies are detected by
            sequence identity to the first record rather than assumed to be
            exactly one.
neff        effective number of sequences at the conventional 80% identity
            threshold: `sum_i 1 / |{j : identity(i, j) >= 0.8}|`, the query
            included, so a homologue-free MSA scores exactly 1.0. Identity is
            computed over the query columns of the a3m (insertions, which a3m
            writes in lower case, are dropped) and the denominator is the number
            of ungapped query columns shared by the pair.
coverage    mean fraction of query columns aligned (not a gap) across the
            homologues; NaN when there are none.

Subroutines
-----------
`parse_a3m`         read one `.a3m` into (query, aligned block), dropping a3m
                    insertion columns so every row has the query's length.
`msa_statistics`    depth, Neff and coverage for one parsed MSA.
`analyse_directory` walk one `boltz_<model>_<cond>_seed-<s>_bin-<b>/msas/`
                    folder and return one record per sequence.
`collect`           walk every such folder under a collection, in a process
                    pool, and return the per-sequence table.
`summarise`         per (model, condition, length bin) aggregate, plus the
                    headline fraction with no homologues at all.

Implementation details
----------------------
- Neff is computed on a uniform random subsample of at most `NEFF_MAX_SEQS`
  rows when an MSA is deeper than that. The deepest MSA here holds 32,074
  rows, where the exact pairwise computation is ~3e11 character comparisons;
  the subsample makes the sweep minutes rather than days. The subsample seed
  is fixed, so the numbers are reproducible.
- **The reported Neff is therefore the Neff OF THAT SUBSAMPLE, and is right-
  censored at `NEFF_MAX_SEQS`.** Both the cluster sizes and the weights are
  measured inside the subsample, so the sum cannot exceed its row count: the
  observed maximum is exactly 512.0 and 4,682 of 22,500 sequences (21%) have
  a deeper MSA than the subsample and are censored. Do not read the upper
  tail as a full-MSA Neff, and do not rescale it to one -- the scaling is not
  a constant factor, because subsampling shrinks cluster sizes and inflates
  per-row weights by amounts that depend on the cluster structure.
  The censoring is confined to the deep end, which is the end the analysis
  does not turn on: the question is how many generated sequences have too
  FEW homologues for a co-evolution signal, and depth and the no-homologue
  fraction answer that exactly and without censoring.
- Identity is computed as a matrix operation over a uint8 view of the aligned
  block; the pairwise matrix is built in row blocks so a deep MSA cannot
  exhaust memory.

Usage
-----
    # whole collection, 22,500 MSAs, written under <collection>/unconditional/
    python3 src/msa_analysis.py --collection-name .

    # one model, to check the parse before committing to the sweep
    python3 src/msa_analysis.py --collection-name . --models esm3 --workers 4
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

#: Identity at or above which two aligned sequences count as the same cluster.
#: 80% is the conventional threshold for Neff in the structure-prediction
#: literature, and is what makes this number comparable to published MSA depths.
NEFF_IDENTITY = 0.80

#: Rows sampled for the Neff estimate. See the module docstring.
NEFF_MAX_SEQS = 512

#: Seed for that subsample. Fixed so the table is reproducible.
NEFF_SEED = 11235

#: Rows per block in the pairwise identity computation, bounding peak memory to
#: roughly BLOCK x NEFF_MAX_SEQS x length bytes.
_ID_BLOCK = 64

#: `boltz_<model>_<full|q>_seed-<seed>_bin-<lo>-<hi>`
_DIR_RE = re.compile(
    r"^boltz_(?P<model>.+?)_(?P<condition>full|q)_seed-(?P<seed>-?\d+)_bin-(?P<bin>.+)$"
)


def parse_a3m(path: Path) -> tuple[str, np.ndarray] | None:
    """
    Read an `.a3m` into its query and an aligned block of query-length rows.

    a3m marks insertions relative to the query with lower-case letters; those
    columns exist in some rows and not others, so they are dropped and every
    remaining row is exactly the query's length. Returns None for a file that
    is empty or whose rows do not align, which is reported rather than raised:
    one malformed MSA must not abandon a 22,500-file sweep.
    """
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None

    seqs: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if current:
                seqs.append("".join(current))
                current = []
        elif line:
            current.append(line.strip())
    if current:
        seqs.append("".join(current))
    if not seqs:
        return None

    # Drop a3m insertion columns (lower case). Gaps and upper case are the
    # query columns and are kept.
    cleaned = ["".join(c for c in s if not c.islower()) for s in seqs]
    query = cleaned[0]
    width = len(query)
    rows = [s for s in cleaned if len(s) == width]
    if not rows:
        return None
    arr = np.frombuffer("".join(rows).encode("ascii", "replace"),
                        dtype=np.uint8).reshape(len(rows), width)
    return query, arr


def _pairwise_cluster_sizes(block: np.ndarray) -> np.ndarray:
    """
    For each row, how many rows (itself included) are >= NEFF_IDENTITY to it.

    Identity is matches divided by the number of columns ungapped in BOTH rows,
    which is the usual definition and keeps a short local hit from scoring 1.0
    against the whole query. Computed in row blocks to bound memory.
    """
    gap = ord("-")
    n = block.shape[0]
    ungapped = block != gap
    counts = np.zeros(n, dtype=np.int64)
    for start in range(0, n, _ID_BLOCK):
        stop = min(start + _ID_BLOCK, n)
        chunk = block[start:stop]
        chunk_ung = ungapped[start:stop]
        both = chunk_ung[:, None, :] & ungapped[None, :, :]
        matches = ((chunk[:, None, :] == block[None, :, :]) & both).sum(axis=2)
        denom = both.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            ident = np.where(denom > 0, matches / np.maximum(denom, 1), 0.0)
        counts[start:stop] = (ident >= NEFF_IDENTITY).sum(axis=1)
    return np.maximum(counts, 1)


def msa_statistics(query: str, block: np.ndarray) -> dict:
    """
    Depth, Neff and coverage for one parsed MSA.

    The query is written once per searched database, so leading duplicates of
    row 0 are counted as query copies rather than as homologues -- detected by
    comparing rows, not by assuming how many databases were searched.
    """
    gap = ord("-")
    n_rows = block.shape[0]
    same_as_query = (block == block[0]).all(axis=1)
    query_copies = int(same_as_query.sum())
    depth = int(n_rows - query_copies)

    # Deduplicate the query copies before the Neff computation: three identical
    # rows would otherwise form a cluster of three and contribute 1.0 between
    # them, which is right, but they would also displace real homologues from
    # the subsample.
    keep = np.ones(n_rows, dtype=bool)
    keep[np.flatnonzero(same_as_query)[1:]] = False
    unique_block = block[keep]

    if unique_block.shape[0] > NEFF_MAX_SEQS:
        rng = np.random.default_rng(NEFF_SEED)
        idx = np.sort(rng.choice(unique_block.shape[0], NEFF_MAX_SEQS,
                                 replace=False))
        sample = unique_block[idx]
        subsampled = True
    else:
        sample = unique_block
        subsampled = False

    if sample.shape[0] <= 1:
        neff = 1.0
    else:
        neff = float((1.0 / _pairwise_cluster_sizes(sample)).sum())

    if depth > 0:
        homologues = block[~same_as_query] if query_copies < n_rows else block[0:0]
        query_cols = np.frombuffer(query.encode("ascii", "replace"),
                                   dtype=np.uint8) != gap
        n_query_cols = int(query_cols.sum()) or 1
        coverage = float(
            ((homologues[:, query_cols] != gap).sum(axis=1) / n_query_cols).mean()
        )
    else:
        coverage = float("nan")

    return {
        "query_length": int((np.frombuffer(query.encode("ascii", "replace"),
                                           dtype=np.uint8) != gap).sum()),
        "depth": depth,
        "neff": round(neff, 4),
        "neff_subsampled": subsampled,
        "coverage": round(coverage, 4) if coverage == coverage else float("nan"),
    }


def analyse_directory(msa_dir: Path) -> list[dict]:
    """One record per `.a3m` in a single run's `msas/` folder."""
    meta = _DIR_RE.match(msa_dir.parent.name)
    base = meta.groupdict() if meta else {
        "model": msa_dir.parent.name, "condition": "", "seed": "", "bin": ""
    }
    if base.get("condition") == "q":
        base["condition"] = "quantized"

    out: list[dict] = []
    for path in sorted(msa_dir.glob("*.a3m")):
        parsed = parse_a3m(path)
        if parsed is None:
            out.append({**base, "sequence": path.stem, "depth": np.nan,
                        "neff": np.nan, "coverage": np.nan,
                        "query_length": np.nan, "neff_subsampled": False,
                        "parse_failed": True})
            continue
        stats = msa_statistics(*parsed)
        out.append({**base, "sequence": path.stem, "parse_failed": False, **stats})
    return out


def collect(unconditional_dir: Path, models: list[str] | None = None,
            workers: int = 8) -> pd.DataFrame:
    """Per-sequence MSA statistics across every Boltz run directory."""
    dirs = []
    for run_dir in sorted(unconditional_dir.glob("boltz_*")):
        msa_dir = run_dir / "msas"
        if not msa_dir.is_dir():
            continue
        meta = _DIR_RE.match(run_dir.name)
        if models and (meta is None or meta.group("model") not in models):
            continue
        dirs.append(msa_dir)
    if not dirs:
        raise FileNotFoundError(f"No boltz_*/msas directories under {unconditional_dir}")

    records: list[dict] = []
    if workers <= 1:
        for d in dirs:
            records.extend(analyse_directory(d))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(analyse_directory, dirs):
                records.extend(chunk)
    return pd.DataFrame.from_records(records)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per (model, condition, length bin) aggregate of depth, Neff and coverage."""
    ok = df[~df["parse_failed"]]
    g = ok.groupby(["model", "condition", "bin"], dropna=False)
    out = g.agg(
        n_sequences=("depth", "size"),
        no_homologues=("depth", lambda s: int((s == 0).sum())),
        depth_median=("depth", "median"),
        depth_p90=("depth", lambda s: float(np.nanpercentile(s, 90))),
        neff_median=("neff", "median"),
        neff_p90=("neff", lambda s: float(np.nanpercentile(s, 90))),
        coverage_mean=("coverage", "mean"),
    ).reset_index()
    out["pct_no_homologues"] = (
        out["no_homologues"] / out["n_sequences"] * 100).round(1)
    return out
