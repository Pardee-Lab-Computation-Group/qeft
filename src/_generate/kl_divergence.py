"""
Token-level KL divergence computation engine.

Computes KL(P_full || P_quant) at each token position under teacher forcing
on held-out real protein sequences. This measures how much the quantized
model's next-token distribution diverges from the full-precision model
when both see identical prefix contexts.

Only supports autoregressive (causal) models: ProLlama, ProtGPT2, ProGen2, ProteinGLM.
ESM3 is excluded (uses masked iterative generation, not autoregressive).
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from _models.prollama import ProLlama
from _models.protgpt2 import ProtGPT2
from _models.progen2 import ProGen2
from _models.proteinglm import ProteinGLM

CausalModel = ProLlama | ProtGPT2 | ProGen2 | ProteinGLM


@dataclass
class KLResult:
    """Results from KL divergence computation for one model on one length bin."""
    model_name: str
    length_bin: str
    seed: int
    per_token_kl: list[NDArray]       # len = n_seqs, each shape (seq_len,)
    per_token_entropy: list[NDArray]  # len = n_seqs, each shape (seq_len,)
    sequence_lengths: list[int]
    mean_kl: float = field(init=False)
    mean_entropy: float = field(init=False)

    def __post_init__(self):
        all_kl = np.concatenate(self.per_token_kl)
        all_entropy = np.concatenate(self.per_token_entropy)
        self.mean_kl = float(np.mean(all_kl))
        self.mean_entropy = float(np.mean(all_entropy))


def tokenize_for_forward_pass(
    model_class: CausalModel,
    sequence: str,
    device: torch.device,
) -> torch.Tensor:
    """Tokenize a protein sequence for teacher-forced forward pass.

    Handles ProGen2's custom tokenizers.Tokenizer separately from
    the standard HuggingFace tokenizers used by other models.

    Returns input_ids tensor of shape (1, seq_len).
    """
    if isinstance(model_class, ProGen2):
        encoding = model_class.tokenizer.encode(sequence)
        input_ids = torch.tensor([encoding.ids], dtype=torch.long, device=device)
    else:
        enc = model_class.tokenizer(sequence, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
    return input_ids


@torch.no_grad()
def get_teacher_forced_logits(
    model_class: CausalModel,
    model_instance: torch.nn.Module,
    sequence: str,
    device: torch.device,
) -> torch.Tensor:
    """Run a single sequence through the model and return shifted logits.

    Teacher-forced: the model sees the ground-truth token at every position.
    Returns logits for predicting each next token: logits[i] predicts
    token at position i+1 given tokens 0..i.

    Returns tensor of shape (seq_len - 1, vocab_size).
    """
    input_ids = tokenize_for_forward_pass(model_class, sequence, device)
    model_instance.eval()
    outputs = model_instance(input_ids=input_ids)
    logits = outputs.logits  # (1, seq_len, vocab_size)
    # Shift: logits[:-1] predicts tokens[1:]
    return logits[0, :-1, :]


def compute_token_kl(
    logits_full: torch.Tensor,
    logits_quant: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token KL(P_full || P_quant) and entropy H(P_full).

    Both inputs: shape (seq_len, vocab_size)

    Returns:
        kl_per_token: shape (seq_len,)
        entropy_per_token: shape (seq_len,)
    """
    log_p_full = F.log_softmax(logits_full.float(), dim=-1)
    log_p_quant = F.log_softmax(logits_quant.float(), dim=-1)
    p_full = log_p_full.exp()

    # KL(P || Q) = sum_v P(v) * (log P(v) - log Q(v))
    kl_per_token = (p_full * (log_p_full - log_p_quant)).sum(dim=-1)

    # H(P) = -sum_v P(v) * log P(v)
    entropy_per_token = -(p_full * log_p_full).sum(dim=-1)

    return kl_per_token, entropy_per_token


@torch.no_grad()
def collect_logits_for_sequences(
    model_class: CausalModel,
    model_instance: torch.nn.Module,
    sequences: list[str],
    device: torch.device,
    label: str = "",
) -> list[torch.Tensor]:
    """Run teacher-forced forward passes and return logits stored on CPU (float16).

    Storing float16 on CPU rather than float32 on GPU allows the caller to unload
    the model before running the second (quantized) model, avoiding having both
    models resident in VRAM simultaneously.

    Returns a list of tensors, each shape (seq_len - 1, vocab_size), on CPU.
    """
    logits_list: list[torch.Tensor] = []
    tag = f" [{label}]" if label else ""
    for i, seq in enumerate(sequences):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Collecting logits{tag}: {i+1}/{len(sequences)}")
        logits = get_teacher_forced_logits(model_class, model_instance, seq, device)
        logits_list.append(logits.cpu().half())  # float16 to limit CPU RAM usage
    return logits_list


def compute_kl_from_logit_lists(
    model_class: CausalModel,
    quant_model: torch.nn.Module,
    sequences: list[str],
    full_logits_cpu: list[torch.Tensor],
    length_bin: str,
    seed: int,
    device: torch.device,
) -> KLResult:
    """Compute KL divergence using pre-collected full model logits.

    Runs only the quantized model on GPU; full model logits are loaded
    from CPU for each sequence.  This keeps peak VRAM to one model at a time.

    Processes one sequence at a time because sequences have different lengths.
    """
    per_token_kl: list[NDArray] = []
    per_token_entropy: list[NDArray] = []
    sequence_lengths: list[int] = []

    for i, (seq, logits_full_cpu) in enumerate(zip(sequences, full_logits_cpu)):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  KL computation: {i+1}/{len(sequences)} (bin {length_bin})")

        logits_full = logits_full_cpu.to(device).float()
        logits_quant = get_teacher_forced_logits(model_class, quant_model, seq, device)

        min_len = min(logits_full.shape[0], logits_quant.shape[0])
        logits_full = logits_full[:min_len]
        logits_quant = logits_quant[:min_len]

        kl, entropy = compute_token_kl(logits_full, logits_quant)

        per_token_kl.append(kl.cpu().numpy())
        per_token_entropy.append(entropy.cpu().numpy())
        sequence_lengths.append(len(seq))

    return KLResult(
        model_name=str(model_class.name),
        length_bin=length_bin,
        seed=seed,
        per_token_kl=per_token_kl,
        per_token_entropy=per_token_entropy,
        sequence_lengths=sequence_lengths,
    )


def save_kl_results(
    result: KLResult,
    output_dir: str | Path,
) -> Path:
    """Save KL results to a flat CSV.

    Each row is one token position from one sequence.
    Columns: seq_idx, position, normalized_position, kl_divergence,
             entropy, seq_length, length_bin

    File: {output_dir}/{model_name}_kl_seed-{seed}_bin-{bin}.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{result.model_name}_kl_seed-{result.seed}_bin-{result.length_bin}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seq_idx", "position", "normalized_position",
            "kl_divergence", "entropy", "seq_length", "length_bin",
        ])
        for seq_idx, (kl_arr, ent_arr, seq_len) in enumerate(
            zip(result.per_token_kl, result.per_token_entropy, result.sequence_lengths)
        ):
            n_tokens = len(kl_arr)
            for pos in range(n_tokens):
                norm_pos = pos / max(1, n_tokens - 1)
                writer.writerow([
                    seq_idx, pos, f"{norm_pos:.6f}",
                    f"{kl_arr[pos]:.8f}", f"{ent_arr[pos]:.8f}",
                    seq_len, result.length_bin,
                ])

    print(f"  Saved KL results to {csv_path}")
    return csv_path


