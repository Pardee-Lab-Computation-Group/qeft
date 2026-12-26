"""
Top-k ranking metrics for the mutation-effect tasks.

Spearman's rho weights the whole test set equally, while a variant-effect
predictor is used by ranking a library and ordering the top few dozen. The
metrics here score the top of the ranking instead, and are reported alongside
the correlation: a model can hold a high global correlation while misordering
the head of the list, where the label variance is smallest.

Metrics, at each k
------------------
precision@k   fraction of the model's top k that are also in the TRUE top k.
              This is the symmetric top-k overlap; with |pred top k| = |true
              top k| = k it equals recall@k, so only one of the two is reported.
enrichment@k  precision@k divided by k/N, the precision a random ranking would
              get. 1.0 is chance; 10 means ten times better than picking at
              random. Reported because precision@k at k=10 out of 14,937 is a
              tiny number whose scale is not obvious.
ndcg@k        normalised discounted cumulative gain on the raw labels, which
              unlike precision@k is sensitive to the ORDER inside the top k and
              to how good the near-misses are.
top_k_mean    mean TRUE label of the model's top k (`top_k_mean_label`), emitted
              with `test_max_label` and `test_mean_label` beside it, so the value
              is read in the label's own units against the test set's ceiling and
              its mean.

Implementation details
----------------------
- Ties in the prediction are broken by `np.argsort`'s stable order, which is
  the test-split row order and therefore arbitrary but reproducible. With
  continuous regression outputs exact ties are vanishingly rare; the choice
  matters only for a degenerate model that predicts one constant, where
  precision@k then correctly collapses to roughly chance.
- Every arm is scored on the SAME test rows: the split seed is fixed at 11235
  independently of the training seed, so predictions from different runs join
  on `row_index` (see `_finetune/finetune.py::_save_test_predictions`).
- Uncertainty is over the three training seeds, as a t-interval with df=2 --
  the same convention as the fine-tuning ratios. With three seeds the
  intervals are correspondingly wide.
- Not every cell has all three seeds in both arms. A seed missing from one arm
  drops out of the PAIRED contrast (the difference is NaN) while its surviving
  run still counts towards that arm's mean in `summary`, so `summary.n_seeds`
  and `contrasts.n_pairs` can disagree for the same cell. Both are written out.

Subroutines
-----------
`topk_metrics`        all four metrics for one prediction vector at one k.
`score_predictions`   every (model, dataset, method, seed) prediction file in a
                      collection, long-form, one row per (cell, k).
`aggregate`           seed means with 95% t-intervals, and the paired
                      QLoRA-minus-full contrast per (model, dataset, k). The
                      contrast table reports `n_pairs`, the number of COMPLETE
                      seed pairs behind each difference, and omits cells that
                      have no complete pair at all.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: The k values reported: 10, 50 and 100.
DEFAULT_KS = (10, 50, 100)

#: Prediction files are written by `_save_test_predictions` beside the
#: checkpoint, named `<run_name>.predictions.csv` where the run name ends in
#: `-seed-<s>`.
_PRED_SUFFIX = ".predictions.csv"


def topk_metrics(pred: np.ndarray, label: np.ndarray, k: int) -> dict:
    """Precision@k, enrichment@k, NDCG@k and the mean true label of the top k."""
    n = pred.shape[0]
    k = min(k, n)
    # Descending order; `argsort` on the negated array keeps the stable tie order.
    pred_top = np.argsort(-pred, kind="stable")[:k]
    true_top = np.argsort(-label, kind="stable")[:k]
    hits = len(set(pred_top.tolist()) & set(true_top.tolist()))
    precision = hits / k
    chance = k / n
    gains = label[pred_top]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * discounts).sum())
    idcg = float((label[true_top] * discounts).sum())
    return {
        "k": k,
        "precision_at_k": precision,
        "enrichment_at_k": precision / chance if chance > 0 else np.nan,
        "ndcg_at_k": dcg / idcg if idcg > 0 else np.nan,
        "top_k_mean_label": float(gains.mean()),
        "test_mean_label": float(label.mean()),
        "test_max_label": float(label.max()),
        "n_test": int(n),
    }


def _parse_pred_name(name: str, models: list[str], datasets: list[str]) -> dict | None:
    """(model, dataset, method, seed) from a prediction filename."""
    stem = name[: -len(_PRED_SUFFIX)]
    model = next((m for m in sorted(models, key=len, reverse=True)
                  if stem.startswith(m + "-")), None)
    if model is None:
        return None
    rest = stem[len(model) + 1:]
    dataset = next((d for d in sorted(datasets, key=len, reverse=True)
                    if rest.startswith(d + "-")), None)
    if dataset is None:
        return None
    rest = rest[len(dataset) + 1:]
    method = next((m for m in ("qlora", "full", "lora") if rest.startswith(m + "-")),
                  None)
    if method is None:
        return None
    m = re.search(r"-seed-(\d+)$", stem)
    if m is None:
        return None
    return {"model": model, "dataset": dataset, "method": method,
            "seed": int(m.group(1))}


def score_predictions(pred_dir: Path, models: list[str], datasets: list[str],
                      ks: tuple[int, ...] = DEFAULT_KS) -> pd.DataFrame:
    """One row per (model, dataset, method, seed, k)."""
    rows = []
    for path in sorted(pred_dir.glob(f"*{_PRED_SUFFIX}")):
        meta = _parse_pred_name(path.name, models, datasets)
        if meta is None:
            continue
        try:
            df = pd.read_csv(path)
        except (OSError, pd.errors.ParserError):
            print(f"[topk] unreadable: {path}")
            continue
        if not {"prediction", "label"}.issubset(df.columns) or df.empty:
            print(f"[topk] malformed: {path}")
            continue
        pred = df["prediction"].to_numpy(dtype=float)
        label = df["label"].to_numpy(dtype=float)
        finite = np.isfinite(pred) & np.isfinite(label)
        pred, label = pred[finite], label[finite]
        if pred.size == 0:
            continue
        spearman = float(stats.spearmanr(pred, label).statistic)
        for k in ks:
            rows.append({**meta, "spearman": spearman,
                         **topk_metrics(pred, label, k)})
    return pd.DataFrame.from_records(rows)


def _ci_halfwidth(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, df=v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))


def aggregate(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Seed means with 95% t-intervals, and the paired QLoRA-minus-full contrast.

    The contrast is paired BY SEED: a QLoRA run and a full run at the same seed
    share their data order and their split, so their difference removes that
    source of variation. Unpaired means would hide it.

    `n_pairs` counts COMPLETE pairs, not seeds. A seed count would be the union
    of the seeds seen in either arm: a cell whose full arm is missing a seed
    (ESM-2 3B x GFP) would report n = 3 when only 2 differences entered its
    mean, and a cell with one arm missing entirely (Ankh-base x PolyA, whose
    full arm has no predictions) would emit an all-NaN row still claiming
    n = 3. Cells with no complete pair are dropped, so every row in the
    contrast table carries at least one real difference.
    """
    metrics = ["spearman", "precision_at_k", "enrichment_at_k", "ndcg_at_k",
               "top_k_mean_label"]
    g = long.groupby(["model", "dataset", "method", "k"])
    agg = g.agg(n_seeds=("seed", "nunique"),
                **{f"{m}_mean": (m, "mean") for m in metrics},
                **{f"{m}_ci": (m, _ci_halfwidth) for m in metrics}).reset_index()

    wide = long.pivot_table(index=["model", "dataset", "k", "seed"],
                            columns="method", values=metrics)
    contrasts = []
    if {"full", "qlora"}.issubset(set(long["method"])):
        for (model, dataset, k), cell in wide.groupby(level=[0, 1, 2]):
            row = {}
            n_pairs = 0
            for m in metrics:
                try:
                    d = (cell[(m, "qlora")] - cell[(m, "full")]).to_numpy(dtype=float)
                except KeyError:
                    continue
                d = d[np.isfinite(d)]
                if d.size == 0:
                    continue
                n_pairs = max(n_pairs, int(d.size))
                row[f"d_{m}"] = float(d.mean())
                row[f"d_{m}_ci"] = _ci_halfwidth(d)
            if n_pairs == 0:
                continue
            contrasts.append({"model": model, "dataset": dataset, "k": int(k),
                              "n_pairs": n_pairs, **row})
    return agg, pd.DataFrame(contrasts)
