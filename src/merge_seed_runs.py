"""
Merge per-seed result CSVs produced on different machines into one canonical CSV.

`finetune.py` runs every seed of a configuration in a single process and writes one
CSV holding all of them. That is the shape the analysis reads, but it serialises the
seeds: for the largest models a single seed takes hours, so a three-seed
configuration occupies one GPU for a day.

Running each seed on its own machine with `--seed-label` makes every machine write a
canonically *named* CSV containing only its own seed's columns. This script stitches
those partial files back into the file the analysis expects.

How it works
------------
Partial CSVs are matched by *configuration* across the source collections -- the
filename with its `-seeds-<label>` field stripped -- so both layouts merge:

  per-seed sharding   one file per seed, named `...-seeds-4.csv`, `...-seeds-20.csv`
                      (what `finetune_batch.py --per-seed`, the default, writes)
  per-machine seeds   one file per machine, all named `...-seeds-4_20_11235.csv`
                      (what `--no-per-seed --seeds <one> --seed-label 4_20_11235` writes)

The merged file is always written under the canonical name, `-seeds-` plus every seed
present joined by `_` in numeric order, which is the exact filename
`_analysis.finetuning_perf_analysis` looks for. Per-seed columns are taken from
whichever file carries them and epoch rows are aligned by epoch number. Seeds that
stopped early are padded, so every seed's test row lands on the single final `test`
line -- the same alignment `finetune.py` writes directly.

A seed appearing in more than one source is an error rather than something to
average: two sources ran the same work, and neither can be preferred over the
other.

Subroutines
-----------
merge_run(paths, out_dir, stem)
                             Merge the partial CSVs of one configuration and write it
                             under the canonical multi-seed name.
merge_collections(...)       Walk several source collections and merge everything.

Usage
-----
    # after copying each worker's collection back to this machine
    python3 src/merge_seed_runs.py \
        --sources run_a run_b run_c --target run_merged

    # check what would be written, without writing it
    python3 src/merge_seed_runs.py --sources run_a run_b \
        --target run_merged --dry-run
"""

from __future__ import annotations

import argparse
import io
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from _constants.paths import stage_dir

_SEED_COL = re.compile(r"^(?P<kind>.+)_seed_(?P<seed>\d+)$")


def _last_block(path: Path) -> pd.DataFrame:
    """Read the final header block of a result CSV (a config may be appended to)."""
    lines = path.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("epoch,")]
    if not starts:
        raise ValueError(f"{path}: no header row")
    return pd.read_csv(io.StringIO("\n".join(lines[starts[-1]:])), dtype=str)


def _seeds_in(df: pd.DataFrame) -> set[str]:
    return {m["seed"] for c in df.columns if (m := _SEED_COL.match(c))}


#: `<stem>-seeds-<label>.csv` -- the seed label is the only part that differs between
#: partial files of the same configuration.
_SEEDS_FIELD = re.compile(r"^(?P<stem>.+)-seeds-(?P<label>[0-9_]+)\.csv$")


def config_stem(name: str) -> str | None:
    """The configuration a partial CSV belongs to: its name without the seed field."""
    m = _SEEDS_FIELD.match(name)
    return m["stem"] if m else None


def merge_run(paths: list[Path], out_dir: Path, stem: str,
              dry_run: bool = False) -> dict:
    """Merge the partial CSVs of one configuration under its canonical name."""
    frames = [(p, _last_block(p)) for p in paths]

    owner: dict[str, Path] = {}
    for path, df in frames:
        for seed in _seeds_in(df):
            if seed in owner:
                raise ValueError(
                    f"Seed {seed} appears in two sources for {stem}:\n"
                    f"  {owner[seed]}\n  {path}\n"
                    "Two machines ran the same seed; decide which is authoritative "
                    "and remove the other before merging."
                )
            owner[seed] = path

    seeds = sorted(owner, key=int)
    # Canonical name: every seed present, numerically ordered, joined by `_`. This is
    # the filename the analysis reconstructs from run_defaults.SEEDS, so a merge that
    # covers all three seeds lands exactly where it is looked for.
    out_path = out_dir / f"{stem}-seeds-{'_'.join(seeds)}.csv"
    kinds: list[str] = []
    for _, df in frames:
        for col in df.columns:
            m = _SEED_COL.match(col)
            if m and m["kind"] not in kinds:
                kinds.append(m["kind"])

    # Per seed: the epoch rows, then its test row (the row where its own
    # train_loss column holds the literal "test").
    per_seed: dict[str, tuple[pd.DataFrame, pd.Series | None]] = {}
    for seed in seeds:
        df = dict(frames)[owner[seed]]
        marker = f"train_loss_seed_{seed}"
        if marker not in df.columns:
            raise ValueError(f"{owner[seed]}: no {marker} column")
        is_test = df[marker].astype(str).str.strip() == "test"
        test_row = df[is_test].iloc[-1] if is_test.any() else None
        epoch_rows = df[~is_test & df[marker].astype(str).str.strip().ne("")]
        per_seed[seed] = (epoch_rows.reset_index(drop=True), test_row)

    n_epochs = max((len(e) for e, _ in per_seed.values()), default=0)
    header = ["epoch"] + [f"{k}_seed_{s}" for k in kinds for s in seeds]

    lines = [header]
    for i in range(n_epochs):
        row = [str(i + 1)]
        for kind in kinds:
            for seed in seeds:
                epoch_rows, _ = per_seed[seed]
                col = f"{kind}_seed_{seed}"
                val = epoch_rows.iloc[i][col] if i < len(epoch_rows) and col in epoch_rows else ""
                row.append("" if pd.isna(val) else str(val))
        lines.append(row)

    test_line = ["test"]
    for kind in kinds:
        for seed in seeds:
            _, test_row = per_seed[seed]
            col = f"{kind}_seed_{seed}"
            val = test_row[col] if test_row is not None and col in test_row else ""
            test_line.append("" if pd.isna(val) else str(val))
    lines.append(test_line)

    info = {"out": out_path, "seeds": seeds, "epochs": n_epochs,
            "sources": [p.name for p in paths]}
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(",".join(c) for c in lines) + "\n")
    return info


def merge_collections(sources: list[str], target: str, dry_run: bool = False) -> int:
    by_config: dict[str, list[Path]] = defaultdict(list)
    for source in sources:
        src_dir = stage_dir("finetuning", source)
        if not src_dir.exists():
            print(f"[merge] WARNING: {src_dir} does not exist, skipping")
            continue
        for csv in sorted(src_dir.glob("*-seeds-*.csv")):
            if csv.name == "finetuning-perfs.csv":
                continue
            stem = config_stem(csv.name)
            if stem is None:
                print(f"[merge] WARNING: unparseable name, skipping {csv.name}")
                continue
            by_config[stem].append(csv)

    out_dir = stage_dir("finetuning", target)
    merged = 0
    for stem, paths in sorted(by_config.items()):
        try:
            info = merge_run(paths, out_dir, stem, dry_run=dry_run)
        except ValueError as exc:
            print(f"[merge] SKIPPED {stem}: {exc}")
            continue
        flag = "would write" if dry_run else "wrote"
        print(f"[merge] {flag} {info['out'].name}  seeds={info['seeds']} "
              f"epochs={info['epochs']} from {len(paths)} file(s)")
        merged += 1
    print(f"[merge] {merged} configurations merged into {out_dir}")
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description="Merge per-seed result CSVs across collections.")
    p.add_argument("--sources", nargs="+", required=True,
                   help="Collections to merge from, e.g. run_a run_b")
    p.add_argument("--target", required=True, help="Collection to write merged CSVs into.")
    p.add_argument("--dry-run", action="store_true", help="Report without writing.")
    args = p.parse_args()
    merge_collections(args.sources, args.target, args.dry_run)


if __name__ == "__main__":
    main()
