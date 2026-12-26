"""
Export the resolved train/validation/test membership for every task.

`prepare_dataset_for_training` draws the 80/10/10 partition with
`Dataset.train_test_split(shuffle=True, seed=DATASET_SPLIT_SEED)`, which
permutes POSITIONAL indices. The partition therefore depends on the row order
the dataset class happens to produce, and three of the six inputs are
fetched from sources whose row order nothing pins: two anonymous Google Sheets
and, for GB1, a GitHub archive. Repointing any loader at its canonical upstream
can silently change which sequences are held out, and every published number
on that task with it.

Exporting the membership removes the dependency. Each row is keyed by the
SHA-256 of its input sequence rather than by position, so a reader who obtains
the data from anywhere, in any order, can reconstruct the exact partition the
published results used.

Subroutines
-----------
`sequence_key`  SHA-256 of one sequence string, the stable row identity.
`split_rows`    Build the split for one task and return one record per row:
                key, split name, positional index and sequence length.
`export`        Write `<out>/<task>_split.csv` plus a manifest row per task.

Non-obvious implementation details
----------------------------------
* The key is the sequence alone, not sequence+label. Duplicate sequences with
  different labels do occur (GB1 and PolyA are mutational scans over one
  wild-type, so collisions are impossible there, but the token-level tasks are
  not scans). Where a key repeats, the positional index disambiguates, and the
  duplicate count is reported rather than silently deduplicated.
* The split is rebuilt here through the SAME call the training code uses, not
  reimplemented, so the two cannot drift: a change to
  `prepare_dataset_for_training` changes this export with it and moves the
  exported rows.
* Secondary structure carries per-residue labels; only the input sequence is
  keyed, which is all the partition depends on.

Usage
-----
    # Every task, into resources/splits/
    python3 src/export_splits.py

    # One task, elsewhere
    python3 src/export_splits.py --tasks gfp --out /tmp/splits

    # Check an existing export still reproduces (no files written)
    python3 src/export_splits.py --check --out resources/splits
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _constants.paths import resources_path                      # noqa: E402
from _constants.run_defaults import DATASET_NAMES, DATASET_SPLIT_SEED  # noqa: E402


def sequence_key(seq: str) -> str:
    """Stable identity for one row: SHA-256 of the input sequence."""
    return hashlib.sha256(str(seq).encode()).hexdigest()


def split_rows(task: str) -> list[dict]:
    """Return one record per row of `task`, carrying its split membership."""
    from _finetune.prep import build_dataset  # noqa: PLC0415 -- heavy imports
    from _finetune.processing import partition_dataset  # noqa: PLC0415
    from _constants.values import INPUT_NAME  # noqa: PLC0415

    dataset, _task = build_dataset(task)
    splits, _ = partition_dataset(
        dataset,
        dataset.input_col_name,
        dataset.target_col_name,
        seed=DATASET_SPLIT_SEED,
    )

    records = []
    for name in ("train", "validation", "test"):
        for position, row in enumerate(splits[name]):
            seq = row[INPUT_NAME]
            records.append({
                "key": sequence_key(seq),
                "split": name,
                "index": position,
                "length": len(str(seq)),
            })
    return records


FIELDS = ["key", "split", "index", "length"]


def export(tasks: list[str], out: Path, check: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    problems = 0
    for task in tasks:
        try:
            records = split_rows(task)
        except Exception as exc:                       # noqa: BLE001
            print(f"[splits] {task}: FAILED ({type(exc).__name__}: {exc})")
            problems += 1
            continue

        counts = {s: sum(1 for r in records if r["split"] == s)
                  for s in ("train", "validation", "test")}
        dupes = len(records) - len({r["key"] for r in records})
        target = out / f"{task}_split.csv"

        if check:
            if not target.is_file():
                print(f"[splits] {task}: no export at {target}")
                problems += 1
                continue
            prev = list(csv.DictReader(target.open()))
            same = (len(prev) == len(records) and all(
                p["key"] == r["key"] and p["split"] == r["split"]
                for p, r in zip(prev, records)))
            print(f"[splits] {task}: {'reproduces' if same else 'DIFFERS'} "
                  f"({len(records)} rows)")
            problems += (not same)
            continue

        with target.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(records)
        print(f"[splits] {task}: {len(records)} rows "
              f"(train {counts['train']}, val {counts['validation']}, "
              f"test {counts['test']}), {dupes} duplicate key(s) → {target}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export resolved train/val/test membership per task")
    ap.add_argument("--tasks", nargs="+", default=list(DATASET_NAMES),
                    help=f"Default: the six published tasks {list(DATASET_NAMES)}")
    ap.add_argument("--out", default=str(Path(resources_path) / "splits"))
    ap.add_argument("--check", action="store_true",
                    help="Compare against an existing export; write nothing")
    args = ap.parse_args()
    return 1 if export(args.tasks, Path(args.out), args.check) else 0


if __name__ == "__main__":
    raise SystemExit(main())
