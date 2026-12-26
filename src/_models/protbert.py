"""
ProtBert, wrapped as a `ProtModel`.

https://www.biorxiv.org/content/10.1101/2020.07.12.199554v3
https://huggingface.co/Rostlab/prot_bert
419,931,136 parameters. Input is n x (m+2) for batch size n and sequence
length m; output is n x (m+1) x 1024.

Subroutines
-----------
__init__       : hands the hub id to `ProtModel`, targeting query/key/value
                 with LoRA and keeping the classifier out of 4-bit.
_get_tokenizer : the stock `AutoTokenizer`, loaded at the pinned revision.
encode         : space-separates the residues, then repairs the special tokens
                 that separation broke apart. See below.
decode         : passthrough to the tokenizer.

Non-obvious implementation details
----------------------------------
- ProtBert's vocabulary is one token per residue separated by spaces, so
  `encode` joins the sequence with spaces first. That also splits any literal
  special token (`[MASK]` becomes `[ M A S K ]`), which the following
  `replace` calls undo.
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
  The pinned revision carries only
  `pytorch_model.bin`, and that is what loads: transformers falls back to the
  `.bin` when no safetensors file exists at the requested revision. The
  `refs/pr/*` conversion commit recorded beside the pin is a cached by-product
  of the hub's background conversion thread and is never loaded.
"""

from typing import cast

import torch
from transformers import (
    BatchEncoding, 
    AutoTokenizer,
    PreTrainedTokenizer
)

from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel




class ProtBERT(ProtModel):
    """
    ProtBERT model.
    """


    def __init__(self) -> None:
        super().__init__(
            "Rostlab/prot_bert", 
            ModelName.PROTBERT,
            lora_target_modules=["query", "key", "value"],
            qlora_skip_modules=["classifier"]
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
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