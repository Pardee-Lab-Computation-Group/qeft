"""
ProteinGLM (decoder-only CLM arm), wrapped as a `ProtModel`.

https://huggingface.co/proteinglm/proteinglm-7b-clm
7B params. Used by the unconditional-generation and generation-latency
benchmarks; `trust_remote_code` is required because the architecture ships as
custom modelling code in the repo rather than in `transformers`.

Subroutines
-----------
ProteinGLMModelVersion : the three published CLM sizes (1b / 3b / 7b). The
                         enum value is spliced straight into the hub id.
__init__                : builds the hub id and hands it to `ProtModel`. The
                         classifier head is excluded from 4-bit quantization
                         (`qlora_skip_modules`) so the head stays in fp.
get_model               : after the base factory loads the model, forces every
                         `LayerNorm` to the model dtype. The custom modelling
                         code leaves LayerNorms in fp32 while the rest of the
                         graph is bf16/4-bit, which raises a dtype mismatch on
                         the first forward.
_get_tokenizer          : `use_fast=False` -- the repo ships only a
                         sentencepiece `tokenizer.model` plus custom Python
                         tokenizer code; there is no fast tokenizer.json.
encode                  : passthrough to the base implementation.
decode                  : the chat-template wrapper emits prose around the
                         sequence, so decoding keeps only characters in
                         `AMINO_ACIDS` and truncates to the requested length.
generate                : seeds generation from the empty chat template with a
                         generation prompt; nucleus sampling at T=1.0, p=0.95.

Non-obvious implementation details
----------------------------------
- The hub id changed upstream. This model was published under
  `Bo1015/proteinglm-*`, which is the id the archived results in
  `resources/output/benchmark/` were produced with, and that namespace now
  returns HTTP 401 (`RepositoryNotFoundError`). The repositories were
  transferred to the `proteinglm/` organisation; all three report
  `lastModified` 2024-11-20, so their content predates the archived runs. The
  move was a rename, not a re-release, and the current ids serve the same
  content.
- The three revisions are pinned in `MODEL_REVISIONS`
  (`_constants/run_defaults.py`) and resolved by `ProtModel.__init__`, which
  threads them into both `revision` and `code_revision`. Only the 7B has a
  local snapshot; the 1B and 3B pins are branch heads read from the hub
  metadata API, and the table records that distinction.
"""


from enum import StrEnum
from typing import cast

import torch
from transformers import (
    BatchEncoding, 
    AutoTokenizer,
    PreTrainedTokenizer,
    GenerationConfig
)

from _constants.values import AMINO_ACIDS, INPUT_NAME
from _models.prot_model import ModelName, ProtModel


class ProteinGLMModelVersion(StrEnum):
    CLM_1B = "1b-clm"
    CLM_3B = "3b-clm"
    CLM_7B = "7b-clm"



class ProteinGLM(ProtModel):

    def __init__(
        self,
        model_version: ProteinGLMModelVersion = ProteinGLMModelVersion.CLM_7B
    ) -> None:
        self.model_version = model_version
        super().__init__(
            # Namespace moved from `Bo1015/`; see the module docstring.
            f"proteinglm/proteinglm-{self.model_version}",
            ModelName.PROTEINGLM,
            qlora_skip_modules=["classifier"],
            trust_remote_code=True
        )


    def get_model(self, *args, **kwargs):
        model = super().get_model(*args, **kwargs)
        for _, m in model.named_modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.to(dtype=model.dtype)
        return model
    

    def _get_tokenizer(self) -> PreTrainedTokenizer:
        return AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            use_fast=False,
            revision=self.revision,
        )
    

    def encode(self, inputs):
        return super().encode(inputs)


    def decode(self, ids, length: int):
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        aas = set(AMINO_ACIDS)
        seq = "".join([c for c in text if c in aas])
        return seq[:length]


    def generate(
        self,
        model_instance: torch.nn.Module,
        length: int
    ) -> str:
        inputs = self.tokenizer.apply_chat_template(
            "",
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt"
        )
        inputs = inputs.to("cuda")

        gen_out = model_instance.generate(
            inputs.repeat(1, 1),
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            max_new_tokens=length,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True
        )

        seq = self.decode(gen_out[0], length)
        return seq
