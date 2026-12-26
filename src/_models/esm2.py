"""
ESM-2, wrapped as a `ProtModel`.

https://www.science.org/doi/10.1126/science.ade2574
https://github.com/facebookresearch/esm
8M, 35M, 150M, 650M, 3B or 15B parameters. Input is an amino acid sequence.
Base output is [1, L, H] `last_hidden_state` plus [1, H] `pooler_output`;
the masked-LM head emits [1, L, 33].

Subroutines
-----------
ESM2ModelVersion : the six published sizes; the enum value is spliced into the
                   hub id `facebook/esm2_<version>_UR50D`.
__init__         : hands the hub id to `ProtModel`, targeting query/key/value
                   with LoRA and keeping the classifier heads out of 4-bit.
_get_tokenizer   : the stock `AutoTokenizer`, loaded at the pinned revision.
encode / decode  : passthrough to the base implementation.

Non-obvious implementation details
----------------------------------
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA so
  the tokenizer cannot drift away from the weights. Only the five sizes up to
  3B have a local snapshot -- 15B is selectable but was never run.
"""

from enum import StrEnum
from typing import cast

import torch
from transformers import (
    BatchEncoding, 
    AutoTokenizer,
    PreTrainedTokenizer
)

from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel



# Specify ESM model size versions
class ESM2ModelVersion(StrEnum):
    T6_8M = "t6_8M"
    T12_35M = "t12_35M"
    T30_150M = "t30_150M"
    T33_650M = "t33_650M"
    T36_3B = "t36_3B"
    T48_15B = "t48_15B"


class ESM2(ProtModel):
    """
    ESM Protein Model. Comes in different sizes:
     - t6_8M
     - t12_35M
     - t30_150M
     - t33_650M
     - t36_3B
     - t48_15B
    """


    def __init__(
        self, 
        model_version: ESM2ModelVersion=ESM2ModelVersion.T6_8M,
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"facebook/esm2_{self.model_version}_UR50D", 
            ModelName.ESM2, 
            lora_target_modules=["query", "key", "value"],
            qlora_skip_modules=["classifier", "pre-classifier"]
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
        )
        tokenizer = cast(PreTrainedTokenizer, tokenizer)
        return tokenizer


    def encode(self, inputs, **kwargs) -> BatchEncoding:
        return super().encode(inputs, **kwargs)
    

    def decode(self, outputs: torch.Tensor) -> list[str] | str:
        return self.tokenizer.decode(
            outputs,
            skip_special_tokens=True
        )