"""
Ankh, wrapped as a `ProtModel`.

https://huggingface.co/ElnaggarLab/ankh-base
726M (base) | 1.9B (large). Input is an amino acid sequence.

Subroutines
-----------
AnkhModelVersion : the two published sizes; the enum value is spliced into the
                   hub id `ElnaggarLab/ankh-<version>`.
__init__         : hands the hub id to `ProtModel`, keeping the classifier
                   heads out of 4-bit quantization.
_get_tokenizer   : the stock `AutoTokenizer`, loaded at the pinned revision.
encode / decode  : passthrough to the base implementation.

Non-obvious implementation details
----------------------------------
- Ankh is a T5 encoder-decoder on the hub, but every task here reads the
  encoder alone. `ProtModel` routes this family through
  `_models.t5.T5EncoderFor*` rather than the Auto classes; loading the full
  encoder-decoder changes the parameter count, the memory profile and the set
  of modules LoRA targets.
- No LoRA target modules are declared, so PEFT falls back to its own T5
  defaults (`q` / `v`).
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
  Only `ankh-base` has a local snapshot -- `ankh-large` is selectable but was
  never run, so its files are not inspected and nothing here describes them.
  The pinned `ankh-base` snapshot holds `config.json` and `pytorch_model.bin`
  and no safetensors, so the `.bin` is what loads: transformers falls back to
  it when no safetensors file exists at the requested revision. The
  `refs/pr/*` conversion commit recorded beside the pin is a cached by-product
  of the hub's background conversion thread and is never loaded.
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



# Published Ankh sizes
class AnkhModelVersion(StrEnum):
    BASE = "base"
    LARGE = "large"

class Ankh(ProtModel):
    """
    AnkhProtein Model. Comes in different sizes:
        - 726M (Base)
        - 1.9B (Large)
    """


    def __init__(
        self, 
        model_version: AnkhModelVersion=AnkhModelVersion.BASE,
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"ElnaggarLab/ankh-{model_version}", 
            ModelName.ANKH, 
            qlora_skip_modules=["classification_head", "classifier"]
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