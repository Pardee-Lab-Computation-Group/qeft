"""
ProtT5, wrapped as a `ProtModel`.

https://arxiv.org/abs/2007.06225
https://github.com/agemagician/ProtTrans
Two checkpoints: the fp16 encoder-only XL (3B) and the full XL. Input is a
protein sequence, one token id per residue; encoder output is
[batch, sequence length, hidden size].

Subroutines
-----------
ProtT5ModelVersion : the two checkpoints; the enum value is the second half of
                     the hub id `Rostlab/<version>`.
__init__           : hands the hub id to `ProtModel`, keeping the classifier
                     heads out of 4-bit quantization.
_get_tokenizer     : `T5Tokenizer` (sentencepiece), loaded at the pinned
                     revision.
encode             : space-separates the residues and repairs the special
                     tokens that separation broke apart, as ProtBert does.
decode             : passthrough to the tokenizer.

Non-obvious implementation details
----------------------------------
- No LoRA target modules are declared, so PEFT falls back to its own T5
  defaults. The published runs use the encoder-only heads in `_models.t5`, not
  the Auto classes; see that module for why the encoder-decoder path is not
  equivalent.
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
  Only the half-precision encoder has a local snapshot -- `FULL`
  (`Rostlab/prot_t5_xl_uniref50`) is selectable but was never run, so its
  files are not inspected and nothing here describes them. The pinned
  `prot_t5_xl_half_uniref50-enc` snapshot holds `config.json` and
  `pytorch_model.bin` and no safetensors, so the `.bin` is what loads:
  transformers falls back to it when no safetensors file exists at the
  requested revision. The `refs/pr/*` conversion commit recorded beside the
  pin is a cached by-product of the hub's background conversion thread and is
  never loaded.
"""

from enum import StrEnum
from typing import cast

import torch
from transformers import (
    BatchEncoding, 
    T5Tokenizer,
    PreTrainedTokenizer
)

from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel



# Published ProtT5 checkpoints
class ProtT5ModelVersion(StrEnum):
    HALF = "prot_t5_xl_half_uniref50-enc"
    FULL = "prot_t5_xl_uniref50"


class ProtT5(ProtModel):
    """
    ProtT5 Protein Model. Comes in different sizes:
     - xl_half_uniref50-enc
     - prot_t5_xl_uniref50
    """


    def __init__(
        self, 
        model_version: ProtT5ModelVersion=ProtT5ModelVersion.HALF,
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"Rostlab/{model_version}", 
            ModelName.PROTT5, 
            # Not specified since model arch specifies default
            qlora_skip_modules=["classification_head", "classifier"]
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = T5Tokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
        )
        tokenizer = cast(PreTrainedTokenizer, tokenizer)
        return tokenizer


    def encode(self, inputs, **kwargs) -> BatchEncoding:
        inputs[INPUT_NAME] = " ".join(list(inputs[INPUT_NAME]))
        inputs[INPUT_NAME] = inputs[INPUT_NAME].replace("[ M A S K ]", "[MASK]")
        inputs[INPUT_NAME] = inputs[INPUT_NAME].replace("[ U N K ]", "[UNK]")
        inputs[INPUT_NAME] = inputs[INPUT_NAME].replace("[ P A D ]", "[PAD]")
        inputs[INPUT_NAME] = inputs[INPUT_NAME].replace("[ S E P ]", "[SEP]")
        inputs[INPUT_NAME] = inputs[INPUT_NAME].replace("[ C L S ]", "[CLS]")
        return super().encode(inputs, **kwargs)
    

    def decode(self, outputs: torch.Tensor) -> list[str] | str:
        return self.tokenizer.decode(
            outputs,
            skip_special_tokens=True
        )