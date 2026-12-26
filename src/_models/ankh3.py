"""
Ankh3, wrapped as a `ProtModel`.

https://huggingface.co/ElnaggarLab/ankh3-large
Large: ~1.88B parameters | XL: ~5.73B parameters. Input is an amino acid
sequence.

Subroutines
-----------
Ankh3ModelVersion : the two published sizes; the enum value is spliced into
                    the hub id `ElnaggarLab/ankh3-<version>`. Named apart from
                    `ankh.AnkhModelVersion`, which carries different members
                    ({base, large}) for the first-generation repositories.
__init__         : hands the hub id to `ProtModel`, keeping the classifier
                   heads out of 4-bit quantization.
_get_tokenizer   : the stock `AutoTokenizer`, loaded at the pinned revision.
encode / decode  : passthrough to the base implementation.

Non-obvious implementation details
----------------------------------
- Ankh3 reports as `ModelName.ANKH`, not a separate name, because
  `ProtModel`'s family switches (encoder-only T5 heads, `code_revision`
  handling) apply identically to both generations.
- Like Ankh, this is a T5 encoder-decoder on the hub and is loaded through
  `_models.t5.T5EncoderFor*`; see `ankh.py` for why the encoder-decoder path
  is not equivalent.
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
  Only `ankh3-large` has a local snapshot -- `ankh3-xl` is selectable but was
  never run. The pinned revision carries only
  `pytorch_model.bin`, and that is what loads: transformers falls back to the
  `.bin` when no safetensors file exists at the requested revision. The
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


# Published Ankh3 sizes
class Ankh3ModelVersion(StrEnum):
    LARGE = "large"
    XL = "xl"


class Ankh3(ProtModel):
    """
    Ankh3Protein Model. Comes in different sizes:
        - (Large)
    """

    def __init__(
        self,
        model_version: Ankh3ModelVersion = Ankh3ModelVersion.LARGE,
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"ElnaggarLab/ankh3-{model_version}",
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
