"""
Layerwise representation analysis for protein language model finetuning variants.

This module implements two complementary representation analysis methods to
compare model variants (base pretrained, full finetuning, and QLoRA
finetuning) at each transformer layer.

Linear Centered Kernel Alignment (CKA)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Measures geometric similarity between the internal representations of two
model variants at each layer.  For a pair of models (A, B) and a shared
evaluation set, token-level hidden states are extracted at each layer,
projected to a lower dimension via a fixed random projection
(d → rp_dim, default 512) for memory efficiency, then compared using
linear CKA [Kornblith et al., 2019]:

    CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F · ||Y^T Y||_F)

where X, Y ∈ ℝ^{N×d'} are mean-centered token representations from each
model.  Representations are sampled up to a configurable per-layer token
budget (default 40 000) to control memory usage.  CKA is computed
per-layer across three comparison pairs: (base, full FT), (base, QLoRA),
and (full FT, QLoRA).

kNN task probe
~~~~~~~~~~~~~~
Evaluates how much task-relevant information is encoded at each layer of
a *single* model variant, without training a classifier head.  For each
layer, hidden states are mean-pooled across tokens (weighted by attention
mask) to produce one embedding per sequence.  A leave-one-out kNN
classifier/regressor (k = 10, cosine similarity) then predicts each
held-out sample's label from the mean of its k nearest neighbors' labels
(regression) or majority vote (classification).

  Regression tasks (GFP, Stability, GB1, Solubility, PolyA) — evaluated
  with Spearman rank correlation between predicted and true values.

  Classification tasks (Secondary Structure) — the per-residue labels are
  reduced to a single majority-class label per sequence, then evaluated
  with macro-averaged F1-score.

The probe is evaluated independently per model variant (base, full FT,
QLoRA), producing per-layer accuracy curves that reveal where
task-relevant geometry emerges or is preserved/disrupted by finetuning.

Aggregation and visualization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Per-slice results (one model × dataset × seed combination) are stored as
CSV files.  Subsequent runs skip recomputation for any slice whose CSV
already exists.  For visualization, per-layer curves with varying native
layer counts (due to different model architectures) are linearly
interpolated onto a common normalized-depth grid in [0, 1] and rendered
as heatmaps:

  CKA heatmaps — rows = models (in fixed order), columns = normalized
  depth, cells = mean CKA across datasets and seeds.  One heatmap per
  comparison pair, plus per-model breakdowns by dataset.

  Probe heatmaps — rows = models, columns = normalized depth, cells =
  mean probe score.  One heatmap per variant (base / full FT / QLoRA),
  plus per-model breakdowns by dataset.
"""

import math, gc, csv
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from transformers import (
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
)
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from _constants.paths import OUTPUT_PATH, fig_path, figures_dir, stage_dir

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

plt.rcParams["figure.dpi"] = 140
#: Savefig rcParams must NOT be written globally here. `figure_publication`
#: imports this module, so a module-level `savefig.bbox = "tight"` applies to
#: every publication figure saved in the same process and overrides
#: `_save_dual`'s exact-size export. Each savefig below asks for tight
#: cropping itself.


LABEL_MAP = {
    "base_full": "Full vs. Base",
    "base_qlora": "QLoRA vs. Base",
    "full_qlora": "QLoRA vs. Full"
}

VARIANT_MAP = {
    "base": "Base",
    "full": "Full FT",
    "qlora": "QLoRA"
}


# ----------------------------
# Utilities
# ----------------------------

def normalize_depth(idx: int, n_layers: int) -> float:
    return idx / max(1, n_layers - 1)

@torch.no_grad()
def linear_cka_centered(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear CKA on CPU tensors X,Y (N,d):
      CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    """
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    xtx = X.T @ X
    yty = Y.T @ Y
    ytx = Y.T @ X
    num = (ytx * ytx).sum().item()
    den = (xtx.norm("fro") * yty.norm("fro")).item() + 1e-12
    return num / den


# ----------------------------
# Cache loading
# ----------------------------

def load_cached_cka_csv(csv_path: Path) -> dict:
    """Load a cached per-slice CKA CSV into the dict format used by aggregation."""
    layers, depths, cka_vals = [], [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layers.append(int(row["layer_index"]))
            depths.append(float(row["normalized_depth"]))
            cka_vals.append(float(row["cka"]))
    return {
        "layer_indices": layers,
        "normalized_depths": depths,
        "cka": cka_vals,
    }


def load_cached_probe_csv(csv_path: Path) -> dict:
    """Load a cached per-slice kNN probe CSV into the dict format used by aggregation."""
    layers, depths, scores = [], [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layers.append(int(row["layer_index"]))
            depths.append(float(row["normalized_depth"]))
            scores.append(float(row["probe_score"]))
    return {
        "layer_indices": layers,
        "normalized_depths": depths,
        "probe_scores": scores,
    }


# ----------------------------
# Core per-slice CKA routine
# ----------------------------

def _forward_kwargs(batch: dict, ids: torch.Tensor, device: str) -> dict:
    """Build model forward kwargs, passing Profluent positional IDs when present."""
    kwargs: dict = {"input_ids": ids, "attention_mask": batch["attention_mask"].to(device), "output_hidden_states": True}
    if "sequence_ids" in batch:
        kwargs["sequence_ids"] = batch["sequence_ids"].to(device)
        kwargs["within_seq_position_ids"] = batch["within_seq_position_ids"].to(device)
        kwargs["global_position_ids"] = batch["global_position_ids"].to(device)
    return kwargs


@torch.no_grad()
def run_representation_similarity(
    model_class,
    full_model,
    approx_model,
    task,
    test_sequences_or_ds: List[str] | Dataset,
    *,
    run_id: str = "modelX_datasetY_seedZ",
    batch_size: int = 16,
    max_length: int = 1024,
    rp_dim: int = 512,
    sample_tokens_per_layer: int = 40000,
    every_other_layer: bool = True,
    add_seqlevel_cosine: bool = True,
    collect_probe_embeddings: bool = True,
    device: str | None = None,
    collection_name: str | None = None,
) -> dict:
    """
    One-pass slice for a given (model pair, dataset, seed):
      - forwards both models on the SAME test set
      - collects masked token states per selected layer
      - immediately moves tokens to CPU, applies per-layer RP (CPU), appends up to budget
      - computes CKA (CPU)
      - optionally collects mean-pooled per-layer embeddings + labels for kNN probes
      - saves per-slice CSV + CKA depth figure

    IMPORTANT: pass the identical test set for the pair (full, approx) within a seed.
    """
    device = device or DEVICE
    full_model.eval(); approx_model.eval()
    full_model.to(device); approx_model.to(device)

    if not getattr(full_model.config, "output_hidden_states", False):
        full_model.config.output_hidden_states = True
    if not getattr(approx_model.config, "output_hidden_states", False):
        approx_model.config.output_hidden_states = True

    if task == "token":
        data_collator = DataCollatorForTokenClassification(
            tokenizer=model_class.tokenizer,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
            return_tensors="pt",
            max_length=max_length
        )
    else:
        data_collator = DataCollatorWithPadding(
            tokenizer=model_class.tokenizer,
            pad_to_multiple_of=8
        )

    dl = DataLoader(test_sequences_or_ds, batch_size=batch_size, shuffle=False, collate_fn=data_collator)

    # Discover number of layers
    it = next(iter(dl))
    ids0 = it["input_ids"].to(device)
    out0 = full_model(**_forward_kwargs(it, ids0, device))
    n_layers = len(out0.hidden_states) - 1  # exclude embeddings (index 0)
    del out0; torch.cuda.empty_cache() if device == "cuda" else None

    layer_idxs = list(range(1, n_layers + 1))
    if every_other_layer:
        layer_idxs = layer_idxs[::2]
    norm_depths = [normalize_depth(i-1, n_layers) for i in layer_idxs]

    # Per-layer random projection (CPU) — fixed for this slice
    rp_mats: Dict[int, torch.Tensor] = {}

    # CPU buffers for CKA (lists of np.float32 arrays)
    buf_full: Dict[int, List[np.ndarray]] = {i: [] for i in layer_idxs}
    buf_aprx: Dict[int, List[np.ndarray]] = {i: [] for i in layer_idxs}
    counts = {i: 0 for i in layer_idxs}

    # Optional: sequence-level pooled embeddings (CPU) — diagnostic
    seq_cos_samples_full: List[np.ndarray] = []
    seq_cos_samples_aprx: List[np.ndarray] = []

    # Probe embedding buffers
    probe_emb_full: Dict[int, List[np.ndarray]] = {i: [] for i in layer_idxs} if collect_probe_embeddings else {}
    probe_emb_approx: Dict[int, List[np.ndarray]] = {i: [] for i in layer_idxs} if collect_probe_embeddings else {}
    probe_labels_list: List[float] = [] if collect_probe_embeddings else []
    is_token_task = (task == "token")

    # Pass through data and collect
    cka_budget_met = False
    for batch in dl:
        ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out_f = full_model(**_forward_kwargs(batch, ids, device))
        out_a = approx_model(**_forward_kwargs(batch, ids, device))

        # A non-finite hidden state is silent all the way down this file: linear
        # CKA computes nan/nan and writes the literal string `nan` to the CSV;
        # the kNN probe's `np.argpartition` on an all-NaN similarity matrix
        # returns a deterministic arbitrary neighbour set, so it reports the
        # SAME plausible-looking score at every remaining layer; and `np.nanmean`
        # plus `np.interp` in the renderers below then paint the corrupted
        # region as if it were data. The last layer is therefore checked on every
        # batch -- one cheap reduction -- and the stack is walked to name the
        # first bad layer only when something is actually wrong.
        for _tag, _out in (("model_1 (full/base)", out_f), ("model_2 (approx)", out_a)):
            if not torch.isfinite(_out.hidden_states[-1]).all():
                _first = next(i for i, h in enumerate(_out.hidden_states)
                              if not torch.isfinite(h).all())
                _n_bad = int((~torch.isfinite(_out.hidden_states[_first])).sum())
                raise RuntimeError(
                    f"{run_id}: {_tag} produced {_n_bad} non-finite values at "
                    f"hidden_states[{_first}] of {len(_out.hidden_states) - 1}. "
                    "CKA and the kNN probe both degrade silently on NaN, so this "
                    "stops here rather than writing a CSV that looks fine. First "
                    "thing to check is the storage dtype of the tensors the 4-bit "
                    "quantizer did not convert: a quantized load with no "
                    "torch_dtype leaves them in fp16, and an encoder whose "
                    "residual stream exceeds 65504 then overflows. "
                    "`ProtModel._assert_base_dtype` prints that histogram."
                )

        mask = attn.bool()  # (B, T)

        # Sequence-level cosine (diagnostic)
        if add_seqlevel_cosine:
            last_f = out_f.hidden_states[-1]
            last_a = out_a.hidden_states[-1]
            m = attn.unsqueeze(-1)
            emb_f = ((last_f * m).sum(1) / m.sum(1).clamp_min(1)).float().cpu().numpy()
            emb_a = ((last_a * m).sum(1) / m.sum(1).clamp_min(1)).float().cpu().numpy()
            seq_cos_samples_full.append(emb_f)
            seq_cos_samples_aprx.append(emb_a)

        # Collect probe embeddings (mean-pooled, full dimensionality)
        if collect_probe_embeddings:
            batch_labels = batch.get("labels", None)
            if batch_labels is not None:
                if is_token_task:
                    for i in range(ids.shape[0]):
                        valid = batch_labels[i][batch_labels[i] != -100]
                        majority = torch.mode(valid).values.item() if len(valid) > 0 else -1
                        probe_labels_list.append(int(majority))
                else:
                    for i in range(ids.shape[0]):
                        probe_labels_list.append(float(batch_labels[i].item()))

            m_float = attn.unsqueeze(-1).float()  # (B, T, 1)
            denom = m_float.sum(1).clamp_min(1)  # (B, 1)
            for ell in layer_idxs:
                pooled_f = (out_f.hidden_states[ell].float() * m_float).sum(1) / denom  # (B, d)
                pooled_a = (out_a.hidden_states[ell].float() * m_float).sum(1) / denom
                probe_emb_full[ell].append(pooled_f.cpu().numpy())
                probe_emb_approx[ell].append(pooled_a.cpu().numpy())

        # Per-layer masked tokens → CPU + RP (append up to budget)
        if not cka_budget_met:
            for ell in layer_idxs:
                Hf = out_f.hidden_states[ell][mask].float().cpu()  # (N_tok, d)
                Ha = out_a.hidden_states[ell][mask].float().cpu()
                if Hf.numel() == 0:
                    continue
                if ell not in rp_mats:
                    d = Hf.shape[-1]
                    rp_mats[ell] = torch.randn(d, rp_dim) / math.sqrt(d)  # CPU
                W = rp_mats[ell]

                need = sample_tokens_per_layer - counts[ell]
                if need <= 0:
                    continue
                n_take = min(need, Hf.shape[0])
                idx = torch.randperm(Hf.shape[0])[:n_take]
                Hf_rp = (Hf[idx] @ W).numpy().astype(np.float32)
                Ha_rp = (Ha[idx] @ W).numpy().astype(np.float32)
                buf_full[ell].append(Hf_rp)
                buf_aprx[ell].append(Ha_rp)
                counts[ell] += n_take

            if all(counts[i] >= sample_tokens_per_layer for i in layer_idxs):
                cka_budget_met = True
                if not collect_probe_embeddings:
                    break

        # free GPU batch asap
        del out_f, out_a
        torch.cuda.empty_cache() if device == "cuda" else None

    # Compute CKA metrics on CPU
    cka_vals: List[float] = []
    for ell in layer_idxs:
        Xf = np.concatenate(buf_full[ell], axis=0) if len(buf_full[ell]) else np.zeros((0, rp_dim), np.float32)
        Xa = np.concatenate(buf_aprx[ell], axis=0) if len(buf_aprx[ell]) else np.zeros((0, rp_dim), np.float32)
        N = min(sample_tokens_per_layer, Xf.shape[0], Xa.shape[0])
        if N == 0:
            cka_vals.append(float("nan")); continue

        sel = np.random.permutation(N)
        Xf = Xf[:N][sel]; Xa = Xa[:N][sel]

        Xt = torch.from_numpy(Xf)
        Yt = torch.from_numpy(Xa)
        cka_vals.append(linear_cka_centered(Xt, Yt))
        del Xt, Yt; gc.collect()

    # Sequence-level cosine (diagnostic only; not plotted)
    seq_cos_hist = None
    if add_seqlevel_cosine and len(seq_cos_samples_full) > 0:
        Xf = np.concatenate(seq_cos_samples_full, axis=0)
        Xa = np.concatenate(seq_cos_samples_aprx, axis=0)
        Xf = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-12)
        Xa = Xa / (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-12)
        seq_cos = (Xf * Xa).sum(1)
        hist, bins = np.histogram(seq_cos, bins=30, range=(-1, 1), density=True)
        seq_cos_hist = {"bins": bins.tolist(), "density": hist.tolist(), "mean": float(seq_cos.mean()), "std": float(seq_cos.std())}

    # ----------------------------
    # Outputs (figure + CSV)
    # ----------------------------
    figs_dir = figures_dir("ft_rep", collection_name) / "per_slice"
    outs_dir = stage_dir("rep_analysis", collection_name) / "per_slice"
    figs_dir.mkdir(parents=True, exist_ok=True)
    outs_dir.mkdir(parents=True, exist_ok=True)

    # CKA vs normalized depth figure
    fig, ax = plt.subplots(1, 1, figsize=(7, 2.6))
    ax.plot(norm_depths, cka_vals, marker="o")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Normalized depth")
    ax.set_ylabel("Linear CKA (token states)")
    ax.set_title("Representation similarity across depth")
    fig_cka_path = figs_dir / f"ft_rep_{run_id}_cka_depth.png"
    fig.savefig(fig_cka_path, bbox_inches="tight")
    plt.close(fig)

    # CSV
    csv_path = outs_dir / f"{run_id}_rep_metrics.csv"
    with open(csv_path, "w") as f:
        f.write("layer_index,normalized_depth,cka\n")
        for li, d, c in zip(layer_idxs, norm_depths, cka_vals):
            f.write(f"{li},{d:.6f},{c:.6f}\n")

    result = {
        "layer_indices": layer_idxs,
        "normalized_depths": norm_depths,
        "cka": cka_vals,
        "seqlevel_cosine_hist": seq_cos_hist,
        "csv_path": str(csv_path),
        "fig_cka_path": str(fig_cka_path),
    }

    # Attach probe embeddings if collected
    if collect_probe_embeddings:
        result["probe_embeddings_model1"] = {
            ell: np.concatenate(probe_emb_full[ell], axis=0) for ell in layer_idxs
        }
        result["probe_embeddings_model2"] = {
            ell: np.concatenate(probe_emb_approx[ell], axis=0) for ell in layer_idxs
        }
        result["probe_labels"] = np.array(probe_labels_list)
        result["probe_task_type"] = "classification" if is_token_task else "regression"

    return result


# ----------------------------
# kNN Task Probe
# ----------------------------

def run_knn_task_probe(
    embeddings: Dict[int, np.ndarray],
    labels: np.ndarray,
    task_type: str,
    *,
    layer_idxs: List[int],
    norm_depths: List[float],
    k: int = 10,
    run_id: str = "variant_model_dataset_seed",
    collection_name: str | None = None,
) -> dict:
    """
    Leave-one-out kNN task probe evaluated per layer.

    Args:
        embeddings: {layer_idx: np.ndarray of shape (N, d)} mean-pooled hidden states
        labels: (N,) array — float for regression, int for classification
        task_type: "regression" or "classification"
        layer_idxs: layer indices to evaluate
        norm_depths: corresponding normalized depth values
        k: number of nearest neighbors
        run_id: identifier for caching
        collection_name: collection name (default: fresh datetime)
    """
    outs_dir = stage_dir("rep_analysis", collection_name) / "per_slice"
    outs_dir.mkdir(parents=True, exist_ok=True)

    N = labels.shape[0]
    actual_k = min(k, N - 1)
    probe_scores: List[float] = []

    for ell in layer_idxs:
        emb = embeddings[ell]  # (N, d)
        # L2 normalize for cosine similarity
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb_norm = emb / (norms + 1e-12)
        # Pairwise cosine similarity
        sim = emb_norm @ emb_norm.T  # (N, N)
        # Exclude self
        np.fill_diagonal(sim, -np.inf)
        # Top-k nearest neighbors per sample
        topk_idx = np.argpartition(-sim, kth=actual_k, axis=1)[:, :actual_k]

        if task_type == "regression":
            # Mean of neighbors' labels → Spearman correlation
            preds = labels[topk_idx].mean(axis=1)
            corr = spearmanr(labels, preds).correlation
            probe_scores.append(float(corr) if np.isfinite(corr) else 0.0)
        else:
            # Majority vote → macro F1
            neighbor_labels = labels[topk_idx].astype(int)
            preds = np.array([
                np.bincount(row[row >= 0]).argmax() if np.any(row >= 0) else 0
                for row in neighbor_labels
            ])
            score = f1_score(labels.astype(int), preds, average="macro", zero_division=0)
            probe_scores.append(float(score))

        del sim; gc.collect()

    # Save CSV
    csv_path = outs_dir / f"{run_id}_knn_probe.csv"
    with open(csv_path, "w") as f:
        f.write("layer_index,normalized_depth,probe_score\n")
        for li, d, s in zip(layer_idxs, norm_depths, probe_scores):
            f.write(f"{li},{d:.6f},{s:.6f}\n")

    return {
        "layer_indices": layer_idxs,
        "normalized_depths": norm_depths,
        "probe_scores": probe_scores,
        "csv_path": str(csv_path),
    }


# ----------------------------
# Aggregation
# ----------------------------

def add_to_model_aggregates(
    model_key: str,
    slice_result: dict,
    aggregates: Dict[str, Dict],
    value_key: str = "cka",
):
    """
    Accumulate per-slice metric curves for a model (across datasets×seeds).
    Use the depths from the first slice as the reference grid.
    """
    if model_key not in aggregates:
        aggregates[model_key] = {
            "depths": np.array(slice_result["normalized_depths"], dtype=np.float32),
            "vals": [],
        }
    aggregates[model_key]["vals"].append(
        np.array(slice_result[value_key], dtype=np.float32)
    )


def add_to_dataset_aggregates(
    dataset_key: str,
    slice_result: dict,
    aggregates: Dict[str, Dict],
    value_key: str = "cka",
):
    """
    Accumulate per-slice metric curves for a single model across datasets×seeds.
    Each entry corresponds to one dataset (row in the dataset heatmap).
    """
    if dataset_key not in aggregates:
        aggregates[dataset_key] = {
            "depths": np.array(slice_result["normalized_depths"], dtype=np.float32),
            "vals": [],
        }
    aggregates[dataset_key]["vals"].append(
        np.array(slice_result[value_key], dtype=np.float32)
    )


# ----------------------------
# Rendering — CKA heatmaps
# ----------------------------

def render_main_heatmap(
    label: str,
    aggregates: Dict[str, Dict],
    collection_name: str | None = None,
    grid_size: int = 21,
    overlay_points: bool = False,
    model_map: dict[str, str] | None = None,
) -> str:
    """
    Rows=models (MODEL_MAP order), Cols=global normalized depth grid in [0,1],
    Cell=mean CKA over all slices.
    """
    main_dir = figures_dir("ft_rep", collection_name)
    sum_dir = stage_dir("rep_analysis", collection_name) / "summary"
    main_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    # Preserve MODEL_MAP insertion order
    models = [m for m in model_map if m in aggregates] if model_map else sorted(aggregates.keys())
    grid = np.linspace(0.0, 1.0, grid_size)

    H_rows = []
    summary = {}
    for m in models:
        depths_m = np.asarray(aggregates[m]["depths"], dtype=np.float32)
        vals = np.stack(aggregates[m]["vals"], axis=0)
        mean = np.nanmean(vals, axis=0)
        std  = np.nanstd(vals, axis=0)

        order = np.argsort(depths_m)
        x = depths_m[order]
        y_mean = mean[order]
        y_std  = std[order]

        finite = np.isfinite(x) & np.isfinite(y_mean)
        if finite.sum() < 2:
            mean_i = np.full_like(grid, np.nan, dtype=np.float32)
            std_i = np.full_like(grid, np.nan, dtype=np.float32)
        else:
            x = x[finite]
            y_mean = y_mean[finite]
            y_std = y_std[finite] if y_std.size else np.array([], dtype=np.float32)
            mean_i = np.interp(grid, x, y_mean)
            std_i = np.interp(grid, x, y_std) if y_std.size >= 2 else np.full_like(grid, np.nan, dtype=np.float32)

        H_rows.append(mean_i)
        summary[m] = {"depths": grid.tolist(), "mean": mean_i.tolist(), "std": std_i.tolist()}

    H = np.stack(H_rows, axis=0)
    H_masked = np.ma.array(H, mask=~np.isfinite(H))

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                             0.5 * (grid[:-1] + grid[1:]),
                             [grid[-1] + 0.5 * dx]))

    M = len(models)
    y_edges = np.arange(0, M+1, 1.0)

    fig, ax = plt.subplots(1,1, figsize=(9, 0.45*M+1.6))
    pc = ax.pcolormesh(x_edges, y_edges, H_masked, vmin=0.0, vmax=1.0, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, M)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_yticks(np.arange(M) + 0.5)
    model_names = [model_map[m] for m in models] if model_map else models
    ax.set_yticklabels(model_names)
    ax.set_xticks([0,0.5,1.0]); ax.set_xlabel("Normalized depth")
    cbar = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(f"Mean CKA ({LABEL_MAP[label]})")
    ax.set_title("CKA Similarity Across Datasets")

    if overlay_points:
        for r, m in enumerate(models):
            depths_m = np.asarray(aggregates[m]["depths"], dtype=np.float32)
            vals = np.stack(aggregates[m]["vals"], axis=0)
            mean = np.nanmean(vals, axis=0)
            ok = np.isfinite(depths_m) & np.isfinite(mean)
            ax.plot(depths_m[ok], np.full(ok.sum(), r+0.5), ".", ms=3, alpha=0.8)

    heatmap_path = main_dir / f"ft_rep_{label}_cka_heatmap_models_by_depth.png"
    fig.savefig(heatmap_path, bbox_inches="tight"); plt.close(fig)

    np.save(sum_dir / f"{label}_cka_depth_mean_std.npy", summary, allow_pickle=True)
    return str(heatmap_path)


def render_dataset_heatmap(
    label: str,
    model: str,
    dataset_aggregates: Dict[str, Dict],
    *,
    collection_name: str | None = None,
    grid_size: int = 31,
    overlay_points: bool = False,
    model_map: dict[str, str] | None = None,
    ds_map: dict[str, str] | None = None
) -> str:
    """
    For a *single model*, visualize mean CKA across normalized depth,
    with one row per dataset (DATASET_MAP order).
    """
    main_dir = figures_dir("ft_rep", collection_name)
    sum_dir = stage_dir("rep_analysis", collection_name) / "summary"
    main_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    # Preserve DATASET_MAP insertion order
    datasets = [d for d in ds_map if d in dataset_aggregates] if ds_map else sorted(dataset_aggregates.keys())
    grid = np.linspace(0.0, 1.0, grid_size)

    H_rows = []
    summary = {}
    for ds in datasets:
        depths = np.asarray(dataset_aggregates[ds]["depths"], dtype=np.float32)
        vals   = np.stack(dataset_aggregates[ds]["vals"], axis=0)
        mean   = np.nanmean(vals, axis=0)
        std    = np.nanstd(vals, axis=0)

        order = np.argsort(depths)
        x = depths[order]
        y_mean = mean[order]
        y_std  = std[order]

        finite = np.isfinite(x) & np.isfinite(y_mean)
        if finite.sum() < 2:
            mean_i = np.full_like(grid, np.nan, dtype=np.float32)
            std_i  = np.full_like(grid, np.nan, dtype=np.float32)
        else:
            x = x[finite]
            y_mean = y_mean[finite]
            y_std  = y_std[finite] if y_std.size else np.array([], dtype=np.float32)
            mean_i = np.interp(grid, x, y_mean)
            std_i  = np.interp(grid, x, y_std) if y_std.size >= 2 else np.full_like(grid, np.nan, dtype=np.float32)

        H_rows.append(mean_i)
        summary[ds] = {"depths": grid.tolist(), "mean": mean_i.tolist(), "std": std_i.tolist()}

    H = np.stack(H_rows, axis=0)
    H_masked = np.ma.array(H, mask=~np.isfinite(H))

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                              0.5 * (grid[:-1] + grid[1:]),
                              [grid[-1] + 0.5 * dx]))
    D = len(datasets)
    y_edges = np.arange(0, D + 1, 1.0)

    fig, ax = plt.subplots(1, 1, figsize=(9, 0.45 * D + 1.6))
    pc = ax.pcolormesh(x_edges, y_edges, H_masked, vmin=0.0, vmax=1.0, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, D)
    ax.set_yticks(np.arange(D) + 0.5)
    dataset_names = [ds_map[d] for d in datasets] if ds_map else datasets
    ax.set_yticklabels(dataset_names)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel("Normalized depth")
    cbar = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02); cbar.set_label(f"Mean CKA ({LABEL_MAP[label]})")
    model_name = model_map[model] if model_map else model
    ax.set_title(f"CKA Similarity ({model_name})")

    if overlay_points:
        for r, ds in enumerate(datasets):
            depths = np.asarray(dataset_aggregates[ds]["depths"], dtype=np.float32)
            vals   = np.stack(dataset_aggregates[ds]["vals"], axis=0)
            mean   = np.nanmean(vals, axis=0)
            ok = np.isfinite(depths) & np.isfinite(mean)
            ax.plot(depths[ok], np.full(ok.sum(), r + 0.5), ".", ms=3, alpha=0.8)

    descriptor = f"{label}_cka_heatmap_{model}_datasets_by_depth"
    fname: str = f"ft_rep_{descriptor}.png"
    heatmap_path = main_dir / fname
    fig.savefig(heatmap_path, bbox_inches="tight"); plt.close(fig)

    np.save(sum_dir / f"{descriptor}_mean_std.npy", summary, allow_pickle=True)
    return str(heatmap_path)


# ----------------------------
# Rendering — Probe heatmaps
# ----------------------------

def render_probe_heatmap(
    variant: str,
    aggregates: Dict[str, Dict],
    collection_name: str | None = None,
    grid_size: int = 21,
    overlay_points: bool = False,
    model_map: dict[str, str] | None = None,
) -> str:
    """
    Rows=models (MODEL_MAP order), Cols=normalized depth,
    Cell=mean kNN probe score over all datasets×seeds.
    """
    main_dir = figures_dir("ft_rep", collection_name)
    sum_dir = stage_dir("rep_analysis", collection_name) / "summary"
    main_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    models = [m for m in model_map if m in aggregates] if model_map else sorted(aggregates.keys())
    grid = np.linspace(0.0, 1.0, grid_size)

    H_rows = []
    summary = {}
    for m in models:
        depths_m = np.asarray(aggregates[m]["depths"], dtype=np.float32)
        vals = np.stack(aggregates[m]["vals"], axis=0)
        mean = np.nanmean(vals, axis=0)
        std  = np.nanstd(vals, axis=0)

        order = np.argsort(depths_m)
        x = depths_m[order]
        y_mean = mean[order]
        y_std  = std[order]

        finite = np.isfinite(x) & np.isfinite(y_mean)
        if finite.sum() < 2:
            mean_i = np.full_like(grid, np.nan, dtype=np.float32)
            std_i = np.full_like(grid, np.nan, dtype=np.float32)
        else:
            x = x[finite]
            y_mean = y_mean[finite]
            y_std = y_std[finite] if y_std.size else np.array([], dtype=np.float32)
            mean_i = np.interp(grid, x, y_mean)
            std_i = np.interp(grid, x, y_std) if y_std.size >= 2 else np.full_like(grid, np.nan, dtype=np.float32)

        H_rows.append(mean_i)
        summary[m] = {"depths": grid.tolist(), "mean": mean_i.tolist(), "std": std_i.tolist()}

    H = np.stack(H_rows, axis=0)
    H_masked = np.ma.array(H, mask=~np.isfinite(H))

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                             0.5 * (grid[:-1] + grid[1:]),
                             [grid[-1] + 0.5 * dx]))

    M = len(models)
    y_edges = np.arange(0, M+1, 1.0)

    fig, ax = plt.subplots(1,1, figsize=(9, 0.45*M+1.6))
    pc = ax.pcolormesh(x_edges, y_edges, H_masked, vmin=0.0, vmax=1.0, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, M)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_yticks(np.arange(M) + 0.5)
    model_names = [model_map[m] for m in models] if model_map else models
    ax.set_yticklabels(model_names)
    ax.set_xticks([0,0.5,1.0]); ax.set_xlabel("Normalized depth")
    cbar = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean Probe Score")
    variant_name = VARIANT_MAP.get(variant, variant)
    ax.set_title(f"kNN Task Probe ({variant_name})")

    if overlay_points:
        for r, m in enumerate(models):
            depths_m = np.asarray(aggregates[m]["depths"], dtype=np.float32)
            vals = np.stack(aggregates[m]["vals"], axis=0)
            mean = np.nanmean(vals, axis=0)
            ok = np.isfinite(depths_m) & np.isfinite(mean)
            ax.plot(depths_m[ok], np.full(ok.sum(), r+0.5), ".", ms=3, alpha=0.8)

    heatmap_path = main_dir / f"ft_rep_{variant}_probe_heatmap_models_by_depth.png"
    fig.savefig(heatmap_path, bbox_inches="tight"); plt.close(fig)

    np.save(sum_dir / f"{variant}_probe_depth_mean_std.npy", summary, allow_pickle=True)
    return str(heatmap_path)


def render_probe_dataset_heatmap(
    variant: str,
    model: str,
    dataset_aggregates: Dict[str, Dict],
    *,
    collection_name: str | None = None,
    grid_size: int = 31,
    overlay_points: bool = False,
    model_map: dict[str, str] | None = None,
    ds_map: dict[str, str] | None = None
) -> str:
    """
    For a *single model variant*, visualize mean probe score across normalized depth,
    with one row per dataset (DATASET_MAP order).
    """
    main_dir = figures_dir("ft_rep", collection_name)
    sum_dir = stage_dir("rep_analysis", collection_name) / "summary"
    main_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    datasets = [d for d in ds_map if d in dataset_aggregates] if ds_map else sorted(dataset_aggregates.keys())
    grid = np.linspace(0.0, 1.0, grid_size)

    H_rows = []
    summary = {}
    for ds in datasets:
        depths = np.asarray(dataset_aggregates[ds]["depths"], dtype=np.float32)
        vals   = np.stack(dataset_aggregates[ds]["vals"], axis=0)
        mean   = np.nanmean(vals, axis=0)
        std    = np.nanstd(vals, axis=0)

        order = np.argsort(depths)
        x = depths[order]
        y_mean = mean[order]
        y_std  = std[order]

        finite = np.isfinite(x) & np.isfinite(y_mean)
        if finite.sum() < 2:
            mean_i = np.full_like(grid, np.nan, dtype=np.float32)
            std_i  = np.full_like(grid, np.nan, dtype=np.float32)
        else:
            x = x[finite]
            y_mean = y_mean[finite]
            y_std  = y_std[finite] if y_std.size else np.array([], dtype=np.float32)
            mean_i = np.interp(grid, x, y_mean)
            std_i  = np.interp(grid, x, y_std) if y_std.size >= 2 else np.full_like(grid, np.nan, dtype=np.float32)

        H_rows.append(mean_i)
        summary[ds] = {"depths": grid.tolist(), "mean": mean_i.tolist(), "std": std_i.tolist()}

    H = np.stack(H_rows, axis=0)
    H_masked = np.ma.array(H, mask=~np.isfinite(H))

    dx = (grid[1] - grid[0]) if grid.size > 1 else 1.0
    x_edges = np.concatenate(([grid[0] - 0.5 * dx],
                              0.5 * (grid[:-1] + grid[1:]),
                              [grid[-1] + 0.5 * dx]))
    D = len(datasets)
    y_edges = np.arange(0, D + 1, 1.0)

    fig, ax = plt.subplots(1, 1, figsize=(9, 0.45 * D + 1.6))
    pc = ax.pcolormesh(x_edges, y_edges, H_masked, vmin=0.0, vmax=1.0, shading="flat")
    pc.cmap.set_bad(color="#e6e6e6")
    ax.set_ylim(0, D)
    ax.set_yticks(np.arange(D) + 0.5)
    dataset_names = [ds_map[d] for d in datasets] if ds_map else datasets
    ax.set_yticklabels(dataset_names)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel("Normalized depth")
    cbar = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02)
    variant_name = VARIANT_MAP.get(variant, variant)
    cbar.set_label(f"Mean Probe Score ({variant_name})")
    model_name = model_map[model] if model_map else model
    ax.set_title(f"kNN Task Probe ({model_name})")

    if overlay_points:
        for r, ds in enumerate(datasets):
            depths = np.asarray(dataset_aggregates[ds]["depths"], dtype=np.float32)
            vals   = np.stack(dataset_aggregates[ds]["vals"], axis=0)
            mean   = np.nanmean(vals, axis=0)
            ok = np.isfinite(depths) & np.isfinite(mean)
            ax.plot(depths[ok], np.full(ok.sum(), r + 0.5), ".", ms=3, alpha=0.8)

    descriptor = f"{variant}_probe_heatmap_{model}_datasets_by_depth"
    fname = f"ft_rep_{descriptor}.png"
    heatmap_path = main_dir / fname
    fig.savefig(heatmap_path, bbox_inches="tight"); plt.close(fig)

    np.save(sum_dir / f"{descriptor}_mean_std.npy", summary, allow_pickle=True)
    return str(heatmap_path)
