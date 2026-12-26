"""
Metric functions for the fine-tuning loop.

Subroutines
-----------
`compute_metric_spearmanr`    Spearman's rho, the metric for the regression
                              tasks (GFP, GB1, PolyA, stability, solubility).
`compute_metrics_accuracy`    Token-level accuracy, the metric for secondary
                              structure.
`preprocess_logits_for_metrics`
                              Reduce logits to predictions BEFORE they are
                              accumulated, so the evaluation loop never holds
                              the full logit tensor.

Implementation details
----------------------
- `preprocess_logits_for_metrics` exists for memory, not for speed: without it
  Trainer concatenates per-batch logits over the whole eval split, which on the
  token-level task is a tensor of (sequences x residues x classes).
- The Spearman and accuracy metrics are loaded once at import through
  `evaluate.load`, which reaches the network on a cold cache.
"""


from typing import Sequence

import numpy as np
import evaluate

spearman_metric = evaluate.load("spearmanr")
accuracy_metric = evaluate.load("accuracy")


def compute_metric_spearmanr(eval_pred):
    preds, labels = eval_pred
    preds = np.array(preds).squeeze()
    labels = np.array(labels).squeeze()
    return spearman_metric.compute(predictions=preds, references=labels)


def compute_metrics_accuracy(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    # Remove any -100 masks
    preds = preds[labels != -100]
    labels = labels[labels != -100]

    return accuracy_metric.compute(predictions=preds, references=labels)


def preprocess_logits_for_metrics(logits, labels):
    # Unwrap if sequence
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    # If shape (N, 1), squeeze to (N,)
    try:
        logits = np.asarray(logits)
        if logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits[:, 0]
    except Exception:
        pass

    return logits

