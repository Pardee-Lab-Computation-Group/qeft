"""
Audit what is actually inside every archived fine-tuning checkpoint.

Nothing else in this project inspects the STRUCTURE of a saved run: the figures
read `finetuning-perfs.csv`, which holds scores and nothing else, and the
training code only ever writes checkpoints. A run trained with the wrong model
class, or under a different library version, therefore yields an ordinary-looking
number that no other part of the pipeline can question.

This audits every archived checkpoint's architecture, parameter count,
decoder-tensor count, writing transformers version and adapter
`modules_to_save`, reading metadata only, so that class of defect is reported
without loading any weights.

Subroutines
-----------
`read_run`        One run directory -> a record: model, dataset, method, seed,
                  architecture, parameter count, decoder tensor count, the
                  transformers version that wrote it, and the adapter's
                  `modules_to_save` where the run is an adapter run. Reads
                  tensor metadata through `safetensors.safe_open`, so nothing
                  is materialised and a 3 B checkpoint costs no more than an
                  8 M one.
`collect`         Every run directory under a collection, in parallel.
`find_anomalies`  The checks worth failing a release over:
                    A1  one (model, method) using more than one architecture
                        across tasks, beyond the expected sequence-vs-token
                        classification split
                    A2  the two ARMS of a cell disagreeing on architecture
                        family, so the cell's ratio would divide two different
                        architectures
                    A3  seeds of one cell disagreeing with each other
                    A4  more than one transformers version in the archive
                    A5  a run directory with no loadable weights at all
`write_markdown`  The findings plus the full table, as Markdown.

Implementation details
----------------------
- An adapter run stores no base weights, so its architecture is read from
  `adapter_config.json` (`base_model_name_or_path`, `task_type`) and its shape
  from the adapter's own key prefixes. Comparing a full arm against an adapter
  arm therefore compares what each one says about the BASE it wrapped, which is
  exactly the comparison that catches A2.
- Sharded checkpoints are read through `model.safetensors.index.json`; both
  names come from `transformers.utils` rather than being written out.
- A2 compares architecture FAMILY (encoder-only vs encoder-decoder), not the
  exact class name, because `T5EncoderForSequenceClassification` and
  `T5EncoderForTokenClassification` are the same base wearing different heads
  and differ legitimately by task.
- Known state of the published archive: the `ankh_base` x `polya` full arm was
  trained as an encoder-decoder `T5ForSequenceClassification` (736.9 M
  parameters, 338 decoder tensors), while every other `ankh_base` full cell and
  that cell's own QLoRA arm are encoder-only T5 (453.8 M, 453.2 M for the
  token-classification head, no decoder tensors). Those checkpoints are in the
  archive as deposited, so a `--strict` audit of the deposit exits non-zero and
  reports [A1] and [A2] for that cell; both are expected, and the published
  `resources/output/finetuning/checkpoint_manifest.md` carries them.

Examples
--------
    # Audit the published archive (which sits at the output root, collection ".")
    python3 src/checkpoint_manifest.py --collection-name .

    # Fail with a non-zero exit if any anomaly is found, for CI
    python3 src/checkpoint_manifest.py --collection-name . --strict

    # One model, printed to the terminal only
    python3 src/checkpoint_manifest.py --collection-name . --models ankh_base
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from safetensors import safe_open
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _constants.paths import stage_dir  # noqa: E402
from _constants.run_defaults import resolve_collection_name  # noqa: E402

RUN_RE = re.compile(
    r"^(?P<model>.+?)-(?P<dataset>gfp|stability|secondary_structure|gb1|"
    r"solubility|polya)-(?P<method>full|qlora|lora)-.*seed-(?P<seed>-?\d+)$"
)

MANIFEST_CSV = "checkpoint_manifest.csv"
MANIFEST_MD = "checkpoint_manifest.md"


def _tensor_names_and_params(run_dir: Path):
    """(names, total parameters) without materialising any tensor."""
    single = run_dir / SAFE_WEIGHTS_NAME
    adapter = run_dir / "adapter_model.safetensors"
    index = run_dir / SAFE_WEIGHTS_INDEX_NAME

    if single.is_file():
        files = [single]
    elif adapter.is_file():
        files = [adapter]
    elif index.is_file():
        with index.open() as fh:
            weight_map = json.load(fh)["weight_map"]
        files = [run_dir / s for s in sorted(set(weight_map.values()))]
    else:
        return [], 0

    names, total = [], 0
    for f in files:
        with safe_open(f, framework="pt") as handle:
            for k in handle.keys():
                names.append(k)
                shape = handle.get_slice(k).get_shape()
                n = 1
                for d in shape:
                    n *= d
                total += n
    return names, total


def _family(architecture: str, n_decoder: int) -> str:
    """Encoder-only vs encoder-decoder, ignoring which head is bolted on."""
    if n_decoder > 0:
        return "encoder-decoder"
    return "encoder-only"


def read_run(run_dir: Path) -> dict | None:
    m = RUN_RE.match(run_dir.name)
    if m is None:
        return None
    rec = {**m.groupdict(), "run": run_dir.name,
           "architecture": None, "transformers_version": None,
           "params": 0, "n_tensors": 0, "n_decoder": 0,
           "modules_to_save": None, "sharded": False,
           "weights_present": False, "read_error": None}

    cfg = run_dir / "config.json"
    if cfg.is_file():
        try:
            d = json.loads(cfg.read_text())
            rec["architecture"] = (d.get("architectures") or [None])[0]
            rec["transformers_version"] = d.get("transformers_version")
        except json.JSONDecodeError:
            pass

    acfg = run_dir / "adapter_config.json"
    if acfg.is_file():
        try:
            d = json.loads(acfg.read_text())
            rec["modules_to_save"] = ",".join(sorted(set(d.get("modules_to_save") or [])))
            if rec["architecture"] is None:
                rec["architecture"] = f"adapter:{d.get('task_type')}"
        except json.JSONDecodeError:
            pass

    rec["sharded"] = (run_dir / SAFE_WEIGHTS_INDEX_NAME).is_file()
    # Caught here, inside the worker: `safetensors_rust.SafetensorError` is not
    # importable in the parent, so letting it escape kills the whole pool with
    # an unpicklable exception instead of reporting one bad run.
    try:
        names, params = _tensor_names_and_params(run_dir)
    except Exception as exc:
        rec["read_error"] = f"{type(exc).__name__}: {exc}"[:160]
        names, params = [], 0
    rec["weights_present"] = bool(names)
    rec["n_tensors"] = len(names)
    rec["params"] = params
    rec["n_decoder"] = sum(1 for k in names if ".decoder." in k)
    rec["family"] = _family(rec["architecture"] or "", rec["n_decoder"])
    return rec


def collect(collection_name: str, models: list[str] | None,
            workers: int) -> pd.DataFrame:
    root = stage_dir("finetuning", collection_name)
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if models:
        dirs = [p for p in dirs if any(p.name.startswith(f"{m}-") for m in models)]
    print(f"[manifest] reading {len(dirs)} run directories from {root}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = [r for r in pool.map(read_run, dirs, chunksize=4) if r is not None]
    return pd.DataFrame(recs)


def find_anomalies(df: pd.DataFrame) -> list[str]:
    out: list[str] = []
    if df.empty:
        return ["[A0] no run directories matched the expected naming."]

    full = df[df.method == "full"]

    # A1 — one (model, method) spanning several architectures across tasks.
    for (mdl, meth), g in df.groupby(["model", "method"]):
        archs = {a for a in g.architecture.dropna().unique()}
        fams = {f for f in g.family.dropna().unique()}
        if len(fams) > 1:
            out.append(
                f"[A1] {mdl} ({meth}) spans architecture FAMILIES {sorted(fams)} "
                f"across tasks: {sorted(archs)}. Sequence-vs-token heads are "
                f"expected; a family split is not.")

    # A2 — the two arms of one cell disagreeing. The Ankh-base PolyA defect.
    for (mdl, ds), g in df.groupby(["model", "dataset"]):
        fams = {meth: set(gg.family) for meth, gg in g.groupby("method")}
        if "full" in fams and "qlora" in fams:
            f_full = fams["full"] - {None}
            # An adapter stores no base weights, so compare against the base
            # the adapter wrapped, inferred from its own key prefixes.
            adapter_rows = g[g.method == "qlora"]
            adapter_dec = int(adapter_rows.n_decoder.max() or 0)
            f_q = {"encoder-decoder" if adapter_dec > 0 else "encoder-only"}
            if f_full and f_full != f_q:
                out.append(
                    f"[A2] {mdl} x {ds}: the FULL arm is {sorted(f_full)} but the "
                    f"QLoRA arm wrapped an {sorted(f_q)[0]} base. The published "
                    f"ratio for this cell divides two different architectures.")

    # A3 — seeds of one cell disagreeing with each other.
    for (mdl, ds, meth), g in df.groupby(["model", "dataset", "method"]):
        if g.architecture.nunique(dropna=True) > 1:
            out.append(
                f"[A3] {mdl} x {ds} ({meth}): seeds disagree on architecture "
                f"{sorted(g.architecture.dropna().unique())}.")
        sizes = {int(p) for p in g.params if p}
        if len(sizes) > 1:
            out.append(
                f"[A3] {mdl} x {ds} ({meth}): seeds disagree on parameter count "
                f"{sorted(sizes)}.")

    # A4 — more than one library version in one archive.
    vers = full.transformers_version.dropna().value_counts().to_dict()
    if len(vers) > 1:
        out.append(
            f"[A4] the archive spans several transformers versions {vers}. "
            f"Methods must not name a single one.")

    # A5 — a run directory with no loadable weights.
    empty = df[~df.weights_present]
    if len(empty):
        errs = sorted({e for e in empty.read_error.dropna().unique()})[:3]
        out.append(f"[A5] {len(empty)} run(s) carry no loadable weights: "
                   f"{sorted(empty.run)[:5]}"
                   + (f" | errors: {errs}" if errs else ""))
    return out


def write_markdown(df: pd.DataFrame, anomalies: list[str], path: Path) -> None:
    lines = ["# Checkpoint manifest", "",
             f"{len(df)} run directories audited.", ""]
    lines += ["## Anomalies", ""]
    lines += ([f"- {a}" for a in anomalies] if anomalies
              else ["None. Every cell's two arms agree on architecture, every "
                    "cell's seeds agree with each other, and one library "
                    "version wrote the archive."])
    lines += ["", "## Architecture by model and task (full arm)", "",
              "| model | dataset | architecture | params (M) | decoder tensors | tfm |",
              "|---|---|---|---|---|---|"]
    full = df[df.method == "full"].sort_values(["model", "dataset"])
    seen = set()
    for _, r in full.iterrows():
        key = (r.model, r.dataset, r.architecture, int(r.params))
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"| {r.model} | {r.dataset} | {r.architecture} | "
            f"{r.params / 1e6:.1f} | {r.n_decoder} | {r.transformers_version} |")
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved → {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection-name", type=str.lower, default=None,
                   help="Collection under resources/output/. Use '.' for the "
                        "published archive at the output root.")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--strict", action="store_true",
                   help="Exit non-zero when any anomaly is found.")
    args = p.parse_args()

    collection = resolve_collection_name(args.collection_name)
    df = collect(collection, args.models, args.workers)
    anomalies = find_anomalies(df)

    out_dir = stage_dir("finetuning", collection)
    df.to_csv(out_dir / MANIFEST_CSV, index=False)
    print(f"Saved → {out_dir / MANIFEST_CSV}")
    write_markdown(df, anomalies, out_dir / MANIFEST_MD)

    print()
    if anomalies:
        print(f"[manifest] {len(anomalies)} ANOMALY(S):")
        for a in anomalies:
            print(f"  {a}")
    else:
        print("[manifest] no anomalies.")
    if args.strict and anomalies:
        sys.exit(1)


if __name__ == "__main__":
    main()
