"""
Profluent-E1 (150M / 300M / 600M), wrapped as a `ProtModel`.

https://huggingface.co/Synthyra/Profluent-E1-150M
https://huggingface.co/Synthyra/Profluent-E1-300M
https://huggingface.co/Synthyra/Profluent-E1-600M

Encoder (masked-LM) architecture shipped as remote code
(`trust_remote_code=True`). Input is an amino acid sequence.

Subroutines
-----------
ProfluentModelVersion      : the three sizes; `_PROFLUENT_HF_IDS` maps each to
                             its hub repository.
_stage_e1_tokenizer        : copies `tokenizer.json` next to the downloaded
                             remote-code module so the 300M and 600M models can
                             resolve it. See that function.
ProfluentTokenizerAdapter  : the minimum of `PreTrainedTokenizer` that the
                             HuggingFace data collators call -- essentially
                             `pad()` over E1's positional tensors.
_patch_4bit_autocast       : wraps `forward` in bf16 autocast under NF4. See
                             that function.
Profluent                  : the `ProtModel` subclass. `_get_model_for_seq_cls`
                             repairs an uninitialised LayerNorm in the head;
                             `_get_model_for_token_cls` replaces E1's
                             wrongly-shaped token head and then loads
                             fine-tuned weights on top of the corrected
                             architecture.
encode / decode            : truncate to 510 residues (BOS + EOS take two
                             positions), strip characters outside `[A-Z?]`,
                             and align per-residue labels through
                             `within_seq_position_ids`.

Non-obvious implementation details
----------------------------------
- Tokenization is done by `E1BatchPreparer` (`model.prep_tokens`), which
  returns `sequence_ids`, `within_seq_position_ids` and `global_position_ids`
  instead of an `attention_mask`. The model derives the mask internally as
  `(sequence_ids != -1).long()`, so the positional tensors are passed through
  as-is.
- The revision pin cannot be relaxed. On 2026-07-23 these repositories were
  restructured onto a "FastPLMs" runtime that is shipped as a base85 archive
  and unpacked at import time, and whose `attention/interfaces.py` does
      from transformers import AttentionInterface, AttentionMaskInterface
  Those names do not exist in transformers 4.48.1, which this project pins, so
  every revision from 2026-07-23 onwards raises ImportError on load. The pinned
  revisions in `MODEL_REVISIONS` (`_constants/run_defaults.py`) are the last
  ones before that restructure, and their `auto_map` resolves to
  `modeling_e1.E1ForSequenceClassification`, the class the published
  checkpoints were trained with. Do not bump without re-training, or at minimum
  re-validating, those cells.
"""

import functools
import re
from enum import StrEnum
from pathlib import Path
from typing import cast

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    BatchEncoding,
    BitsAndBytesConfig,
    PreTrainedTokenizer,
)

from _constants.paths import MODELS_PATH
from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel

_VALID_AA = re.compile(r'[^A-Z?]')


class ProfluentModelVersion(StrEnum):
    E1_150M = "e1_150m"
    E1_300M = "e1_300m"
    E1_600M = "e1_600m"


_PROFLUENT_HF_IDS = {
    ProfluentModelVersion.E1_150M: "Synthyra/Profluent-E1-150M",
    ProfluentModelVersion.E1_300M: "Synthyra/Profluent-E1-300M",
    ProfluentModelVersion.E1_600M: "Synthyra/Profluent-E1-600M",
}

#: All three repositories' remote code fetches the shared E1 tokenizer from the
#: 150M repository, hardcoded as `E1_TOKENIZER_REPO_ID` in `modeling_e1.py`.
_E1_TOKENIZER_REPO = "Synthyra/Profluent-E1-150M"


def _stage_e1_tokenizer(model_version: ProfluentModelVersion) -> Path | None:
    """
    Put `tokenizer.json` beside the model's remote-code module, once.

    `modeling_e1.get_tokenizer` resolves the tokenizer in three steps: a local
    directory, then the directory holding `modeling_e1.py` itself, then
    `hf_hub_download`. The download is issued against the 150M repository for
    all three models, but `revision` is whatever was passed to
    `from_pretrained`, so loading the 300M or 600M model asks the 150M
    repository for a commit that only exists in a different repository, and the
    404 surfaces as `FileNotFoundError: E1 tokenizer.json was not found
    locally and could not be loaded from Synthyra/Profluent-E1-150M`. The 150M
    model is unaffected: for it the pinned revision and the tokenizer
    repository agree.

    Staging the file into the dynamic-module directory makes step two succeed,
    so no download is attempted on any later load, for any of the three models.
    The tokenizer is identical across the family and is not versioned with the
    weights, so fetching it from the repository's default branch is correct
    rather than a loosening of the pin.

    Returns the staged path, or None when the module directory does not exist
    yet (first ever load, before the remote code has been downloaded) or the
    fetch fails offline. Both are non-fatal: the caller proceeds and the
    remote code's own resolution order still applies.
    """
    from huggingface_hub import hf_hub_download
    try:
        from transformers.utils import HF_MODULES_CACHE
    except ImportError:
        return None

    repo = _PROFLUENT_HF_IDS[model_version]
    module_root = Path(HF_MODULES_CACHE) / "transformers_modules" / repo.replace("/", "/")
    if not module_root.exists():
        return None

    staged = None
    for rev_dir in module_root.iterdir():
        if not rev_dir.is_dir():
            continue
        target = rev_dir / "tokenizer.json"
        if target.exists():
            staged = target
            continue
        try:
            source = hf_hub_download(repo_id=_E1_TOKENIZER_REPO,
                                     filename="tokenizer.json")
        except Exception:
            return staged
        target.write_bytes(Path(source).read_bytes())
        staged = target
    return staged


class ProfluentTokenizerAdapter:
    """
    Adapts E1BatchPreparer to satisfy DataCollatorWithPadding /
    DataCollatorForTokenClassification, both of which call tokenizer.pad().
    Implements only the subset of PreTrainedTokenizer needed for collation.
    """

    def __init__(self, prep_tokens) -> None:
        self.prep_tokens = prep_tokens
        self.padding_side = "right"
        self.pad_token_id = self._find_pad_token_id(prep_tokens)
        self.model_input_names = [
            "input_ids",
            "sequence_ids",
            "within_seq_position_ids",
            "global_position_ids",
        ]

    @staticmethod
    def _find_pad_token_id(prep_tokens) -> int:
        tok = getattr(prep_tokens, "tokenizer", None)
        if tok is None:
            return 0
        for candidate in ("<pad>", "[PAD]", "<PAD>", "PAD"):
            try:
                pid = tok.token_to_id(candidate)
                if pid is not None:
                    return int(pid)
            except Exception:
                pass
        return 0

    def pad(
        self,
        features,
        padding=True,
        max_length: int | None = None,
        pad_to_multiple_of: int | None = 8,
        return_attention_mask: bool | None = None,
        return_tensors: str = "pt",
        **kwargs,
    ) -> dict:
        if isinstance(features, dict):
            features = [features]

        lengths = [len(f["input_ids"]) for f in features]
        target_len = max(lengths)
        if max_length is not None:
            target_len = max(target_len, max_length)
        if pad_to_multiple_of:
            target_len = (
                (target_len + pad_to_multiple_of - 1) // pad_to_multiple_of
            ) * pad_to_multiple_of

        batched: dict = {
            k: [] for k in (
                "input_ids",
                "sequence_ids",
                "within_seq_position_ids",
                "global_position_ids",
            )
        }
        has_labels = "labels" in features[0]
        if has_labels:
            batched["labels"] = []

        for f in features:
            pad = target_len - len(f["input_ids"])
            batched["input_ids"].append(
                list(f["input_ids"]) + [self.pad_token_id] * pad
            )
            batched["sequence_ids"].append(list(f["sequence_ids"]) + [-1] * pad)
            batched["within_seq_position_ids"].append(
                list(f["within_seq_position_ids"]) + [-1] * pad
            )
            batched["global_position_ids"].append(
                list(f["global_position_ids"]) + [-1] * pad
            )
            if has_labels:
                lbl = f["labels"]
                if isinstance(lbl, list):
                    batched["labels"].append(lbl + [-100] * pad)
                else:
                    batched["labels"].append(lbl)

        seq_ids_t = torch.tensor(batched["sequence_ids"], dtype=torch.long)
        output: dict = {
            "input_ids": torch.tensor(batched["input_ids"], dtype=torch.long),
            "attention_mask": (seq_ids_t != -1).long(),
            "sequence_ids": seq_ids_t,
            "within_seq_position_ids": torch.tensor(
                batched["within_seq_position_ids"], dtype=torch.long
            ),
            "global_position_ids": torch.tensor(
                batched["global_position_ids"], dtype=torch.long
            ),
        }
        if has_labels:
            is_tok_cls = isinstance(features[0]["labels"], list)
            output["labels"] = torch.tensor(
                batched["labels"],
                dtype=torch.long if is_tok_cls else torch.float,
            )
        return output

    def save_pretrained(self, path, **kwargs) -> None:
        pass

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        tok = getattr(self.prep_tokens, "tokenizer", None)
        if tok and hasattr(tok, "decode"):
            return tok.decode(token_ids)
        return ""


def _patch_4bit_autocast(model: torch.nn.Module) -> torch.nn.Module:
    """Wrap a 4-bit NF4 quantized Profluent model's forward with bfloat16 autocast.

    E1's forward picks the hidden-state dtype from q_proj.weight.dtype.  With
    bitsandbytes NF4, that dtype is torch.uint8 (packed storage), which poisons
    all downstream ops.  E1 has an escape hatch: if autocast is active it uses
    torch.get_autocast_gpu_dtype() instead, so we bake the context in here.
    """
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def _forward(*args, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig_forward(*args, **kwargs)

    model.forward = _forward
    return model


class Profluent(ProtModel):
    """
    Profluent-E1 protein language model family (150M, 300M, 600M).
    Uses E1BatchPreparer for tokenization; passes sequence_ids,
    within_seq_position_ids, and global_position_ids to the model.
    """

    def __init__(
        self,
        model_version: ProfluentModelVersion = ProfluentModelVersion.E1_150M,
    ) -> None:
        self.model_version = model_version
        # Must run before the first `from_pretrained`: see `_stage_e1_tokenizer`.
        _stage_e1_tokenizer(model_version)
        super().__init__(
            _PROFLUENT_HF_IDS[model_version],
            ModelName.PROFLUENT,
            lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            qlora_skip_modules=["classifier", "pre-classifier"],
            trust_remote_code=True,
            # Revision comes from MODEL_REVISIONS; see the module docstring.
        )

    def _get_tokenizer(self) -> PreTrainedTokenizer:
        _model = self._get_model()
        adapter = ProfluentTokenizerAdapter(_model.prep_tokens)
        return cast(PreTrainedTokenizer, adapter)

    def _get_model_for_seq_cls(
        self,
        q_config: BitsAndBytesConfig | None = None,
    ) -> torch.nn.Module:
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir or self.model_id,
            device_map=0,
            quantization_config=q_config,
            num_labels=1,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs(),
        )
        # E1PreTrainedModel._init_weights handles nn.Linear / nn.Embedding /
        # custom RMSNorm but not nn.LayerNorm. The classifier head contains an
        # nn.LayerNorm that ends up with uninitialized CUDA memory (NaN/Inf),
        # which poisons logits and produces NaN loss. Reset to defaults.
        for m in model.classifier.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
        if q_config is not None:
            _patch_4bit_autocast(model)
        return model

    def _get_model_for_token_cls(
        self,
        q_config: BitsAndBytesConfig | None = None,
    ) -> torch.nn.Module:
        # Always init from the base model_id so the architecture is consistent.
        # Fine-tuned checkpoints (model_dir) were saved with our custom classifier,
        # not the buggy E1 Linear(h*2 → h*4) head, so loading model_dir directly
        # causes a shape mismatch that leaves meta tensors behind.
        model = AutoModelForTokenClassification.from_pretrained(
            self.model_id,
            device_map=0,
            quantization_config=q_config,
            num_labels=3,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs(),
        )
        # E1ForTokenClassification.classifier is Linear(hidden_size*2 → hidden_size*4),
        # but last_hidden_state has hidden_size dimensions — the model has a shape bug.
        # Replace the classifier with a correctly-sized head.
        h = model.config.hidden_size
        n = model.config.num_labels
        new_cls = nn.Sequential(
            nn.Linear(h, h * 2),
            nn.GELU(),
            nn.LayerNorm(h * 2),
            nn.Linear(h * 2, n),
        )
        # Match the device and dtype of the existing (non-quantized) classifier weights
        try:
            ref = next(
                p for p in model.classifier.parameters()
                if not getattr(p, "is_meta", False)
            )
            new_cls = new_cls.to(device=ref.device, dtype=ref.dtype)
        except StopIteration:
            new_cls = new_cls.to(device=0, dtype=torch.bfloat16)
        model.classifier = new_cls
        # Load fine-tuned weights on top of the corrected architecture.
        if self.model_dir is not None:
            ckpt = Path(self.model_dir)
            sf = ckpt / "model.safetensors"
            if sf.exists():
                from safetensors.torch import load_file
                state_dict = load_file(sf, device="cpu")
            else:
                state_dict = torch.load(ckpt / "pytorch_model.bin", map_location="cpu")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys loading {self.model_dir}: {unexpected}")
        if q_config is not None:
            _patch_4bit_autocast(model)
        return model

    def encode(self, inputs, trunc_side: str = "right") -> BatchEncoding:
        seq = inputs[INPUT_NAME]
        labels = inputs["labels"]

        # Reserve 2 positions for BOS + EOS special tokens
        max_aa = 510
        seq_trunc = seq[:max_aa] if trunc_side == "right" else seq[-max_aa:]

        # Profluent only accepts [A-Z?]; strip stop codons (*), gaps (-/.), etc.
        # For token classification, drop the labels at the same removed positions.
        if isinstance(labels, (list, tuple)):
            lbl_trunc = (
                list(labels)[:max_aa] if trunc_side == "right" else list(labels)[-max_aa:]
            )
            valid_idx = [i for i, c in enumerate(seq_trunc) if not _VALID_AA.match(c)]
            seq_trunc = "".join(seq_trunc[i] for i in valid_idx)
            lbl_trunc = [lbl_trunc[i] for i in valid_idx if i < len(lbl_trunc)]
        else:
            lbl_trunc = labels
            seq_trunc = _VALID_AA.sub("", seq_trunc)

        # get_batch_kwargs returns: input_ids, sequence_ids, within_seq_position_ids,
        # global_position_ids, labels (MLM), context, context_len.
        # We take the positional tensor fields and replace labels with our own.
        batch = self.tokenizer.prep_tokens.get_batch_kwargs([seq_trunc], device="cpu")

        enc = BatchEncoding({
            "input_ids": batch["input_ids"][0].tolist(),
            "sequence_ids": batch["sequence_ids"][0].tolist(),
            "within_seq_position_ids": batch["within_seq_position_ids"][0].tolist(),
            "global_position_ids": batch["global_position_ids"][0].tolist(),
        })

        # Regression: scalar label
        if not isinstance(labels, (list, tuple)):
            enc["labels"] = float(labels)
            return enc

        # Token classification: align per-residue labels to tokenized positions.
        # within_seq_position_ids for residue tokens is 0-indexed (0..N-1);
        # special tokens (BOS/EOS) get positions outside this range or -1.
        # lbl_trunc already has invalid characters removed (same positions as seq_trunc).
        within_pos = enc["within_seq_position_ids"]
        aligned = [
            int(lbl_trunc[p]) if 0 <= p < len(lbl_trunc) else -100
            for p in within_pos
        ]
        enc["labels"] = aligned
        return enc

    def decode(self, outputs: torch.Tensor) -> list[str] | str:
        return self.tokenizer.decode(outputs, skip_special_tokens=True)
