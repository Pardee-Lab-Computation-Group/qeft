"""
ESMC, wrapped as a `ProtModel`.

https://www.evolutionaryscale.ai/blog/esm-cambrian
https://github.com/evolutionaryscale/esm
300M (small) and 600M (large) parameters. Input is an amino acid sequence.

Subroutines
-----------
ESMCModelVersion : the two published sizes; the enum value is spliced into the
                   hub id.
__init__         : hands the hub id to `ProtModel`. The MLM head
                   (`sequence_head`) and the classifier are excluded from
                   4-bit quantization.
_get_tokenizer   : ESMC's tokenizer is an attribute of the model object rather
                   than a separate hub artefact, so the model is constructed to
                   reach it.
encode / decode  : passthrough to the base implementation.

Non-obvious implementation details
----------------------------------
- These are the Synthyra "ESMplusplus" re-hosts, not EvolutionaryScale's own
  repositories, and they carry their own modelling code
  (`trust_remote_code=True`). Their `main` moved on 2026-10-09, after the
  published runs; the revision the published runs used is pinned in
  `MODEL_REVISIONS` (`_constants/run_defaults.py`) and resolved by
  `ProtModel.__init__`. Nothing here passes a revision explicitly.
- `ESMplusplusForSequenceClassification` subclasses the masked-LM class, so a
  classification model still carries an unused `sequence_head`. That is why the
  head appears in `qlora_skip_modules`, and why reloading archived adapters
  needs `ProtModel.restrict_modules_to_save`.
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
class ESMCModelVersion(StrEnum):
    SMALL = "small"
    LARGE = "large"


class ESMC(ProtModel):
    """
    ESMC Protein Model. Comes in different sizes:
        - Small: 300M
        - Large: 600M
    """


    def __init__(
        self, 
        model_version: ESMCModelVersion=ESMCModelVersion.SMALL,
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"Synthyra/ESMplusplus_{self.model_version}", 
            ModelName.ESMC, 
            lora_target_modules=["layernorm_qkv.1", "out_proj", "ffn.1", "ffn.3"],
            qlora_skip_modules=["sequence_head", "classifier"],
            trust_remote_code=True,
            # Revision comes from MODEL_REVISIONS; see the module docstring.
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        _model = self._get_model()
        tokenizer = _model.tokenizer
        tokenizer = cast(PreTrainedTokenizer, tokenizer)
        return tokenizer


    def encode(self, inputs, **kwargs) -> BatchEncoding:
        return super().encode(inputs, **kwargs)
    

    def decode(self, outputs: torch.Tensor) -> list[str] | str:
        return self.tokenizer.decode(
            outputs,
            skip_special_tokens=True
        )